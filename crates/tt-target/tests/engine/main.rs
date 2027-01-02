//! Traces a real llama.cpp server that runs a model whose expert selection is known in advance.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]

mod adapters;
mod drafts;
mod encoders;
mod files;
mod gpu;
mod idle;
mod loads;
mod mapped;
mod next;
mod pages;

use std::{
    fs::{self, File},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::{
    Routed, Server, delay_engine_searches, is_ik_llama_cpp, routed, routed_with_biases,
};
use tt_model::{Model, TensorKind};
use tt_session::{
    Access, ComputeGraph, Location, Observation, PassBegan, PassEnded, Reason, Session, Source,
    UsedExperts,
    recording::{Reader, Writer},
};
use tt_target::{Engine, Error, StopSignal};

use crate::next::MAX_WAIT;

fn engine(server: &Server) -> Engine {
    Engine::open(server.pid(), &[], true).unwrap()
}

/// The observations of one trace.
struct Trace {
    all: Vec<Observation>,
    /// Number of observations before the test's own work started.
    warm_up: usize,
    /// Prevents other tests from loading pages of the model file until the test has checked them.
    _no_searches: File,
}

/// Stops tracing on drop, even if the test panics. Otherwise the test would wait for its threads
/// forever and never print the panic message.
struct StopOnDrop<'a>(&'a StopSignal);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.trigger();
    }
}

/// Waits until each trace has reported a pass and then nothing more for 100 ms. If the engine loads
/// its model during the first request, the passes are reported late, because the page cache probes
/// are set up first. Returns the number of observations in each trace.
fn wait_until_quiet(logs: &[Mutex<Vec<Observation>>]) -> Vec<usize> {
    let started = Instant::now();
    let is_pass = |observation: &Observation| matches!(observation, Observation::PassBegan(_));
    let mut before = Vec::new();
    loop {
        let logs = logs.iter().map(|log| log.lock().unwrap());
        let (count, has_pass): (Vec<usize>, Vec<bool>) =
            logs.map(|log| (log.len(), log.iter().any(is_pass))).unzip();
        if count == before && !has_pass.contains(&false) {
            return count;
        }
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "no pass was reported within 20 seconds"
        );
        before = count;
        thread::sleep(Duration::from_millis(100));
    }
}

/// Waits until the observations so far fulfill a condition.
fn wait_until(log: &Mutex<Vec<Observation>>, reached: impl Fn(&[Observation]) -> bool) {
    let started = Instant::now();
    while !reached(&log.lock().unwrap()) {
        assert!(started.elapsed() < MAX_WAIT, "no report");
        thread::sleep(Duration::from_millis(5));
    }
}

/// Traces the engine with all of `engines` at the same time while `callback` runs. A short request
/// comes first, because a pass of these small models takes less than a millisecond, which is too
/// short to read the first compute graph or to catch the end of the first pass.
fn trace(server: &Server, engines: Vec<Engine>, callback: impl FnOnce()) -> Vec<Trace> {
    trace_with_logs(server, engines, |_| callback())
}

/// The same, but `callback` gets the observations of each engine so far.
fn trace_with_logs(
    server: &Server,
    engines: Vec<Engine>,
    callback: impl FnOnce(&[Mutex<Vec<Observation>>]),
) -> Vec<Trace> {
    let no_searches = delay_engine_searches().unwrap();
    let stop = StopSignal::new().unwrap();
    let logs: Vec<Mutex<Vec<Observation>>> = engines.iter().map(|_| Mutex::default()).collect();
    let before = thread::scope(|scope| {
        let end = StopOnDrop(&stop);
        let handles: Vec<_> = engines
            .into_iter()
            .zip(&logs)
            .map(|(engine, log)| {
                let stop = &stop;
                let push = |observation| {
                    log.lock().unwrap().push(observation);
                    ControlFlow::Continue(())
                };
                scope.spawn(move || engine.trace(stop, push))
            })
            .collect();
        // The start is reported once all probes are attached.
        while logs.iter().any(|log| log.lock().unwrap().is_empty()) {
            assert!(
                !handles.iter().any(|handle| handle.is_finished()),
                "a trace ended early"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
        let before = wait_until_quiet(&logs);
        callback(&logs);
        // The end of the last pass may still be on its way.
        thread::sleep(Duration::from_millis(200));
        drop(end);
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        before
    });
    let all = logs.into_iter().map(|log| log.into_inner().unwrap());
    all.zip(before)
        .map(|(all, before)| Trace {
            all,
            warm_up: before,
            _no_searches: no_searches.try_clone().unwrap(),
        })
        .collect()
}

/// Traces an engine until its process exits, which `callback` has to cause. It gets the
/// observations so far.
fn trace_until_exit(engine: Engine, callback: impl FnOnce(&Mutex<Vec<Observation>>)) -> Trace {
    let no_searches = delay_engine_searches().unwrap();
    let stop = StopSignal::new().unwrap();
    let all: Mutex<Vec<Observation>> = Mutex::default();
    let push = |observation| {
        all.lock().unwrap().push(observation);
        ControlFlow::Continue(())
    };
    thread::scope(|scope| {
        let end = StopOnDrop(&stop);
        let handle = scope.spawn(|| engine.trace(&stop, push));
        while all.lock().unwrap().is_empty() {
            assert!(!handle.is_finished(), "the trace ended early");
            thread::sleep(Duration::from_millis(5));
        }
        callback(&all);
        handle.join().unwrap().unwrap();
        drop(end);
    });
    Trace {
        all: all.into_inner().unwrap(),
        warm_up: 0,
        _no_searches: no_searches,
    }
}

impl Trace {
    fn work(&self) -> &[Observation] {
        &self.all[self.warm_up..]
    }

    /// Number of passes that were reported as lost after the warm-up. On a busy machine, a compute
    /// graph can be read too late if the pass only takes a millisecond.
    fn lost_passes(&self) -> usize {
        let lost = self.work().iter().map(|observation| match observation {
            Observation::Lost { source, count, .. } if *source == Source::Tensors => {
                usize::try_from(*count).unwrap()
            }
            _ => 0,
        });
        lost.sum()
    }

    /// The compute graph, the begin and the end of each pass after the warm-up.
    fn passes(&self) -> Vec<(&ComputeGraph, &PassBegan, Option<&PassEnded>)> {
        let graph = |begin: &PassBegan| {
            self.all.iter().find_map(|observation| match observation {
                Observation::Graph(graph) if graph.graph == begin.graph => Some(graph),
                _ => None,
            })
        };
        let end = |begin: &PassBegan| {
            self.all.iter().find_map(|observation| match observation {
                Observation::PassEnded(end) if end.call == begin.call => Some(end),
                _ => None,
            })
        };
        let begins = self
            .work()
            .iter()
            .filter_map(|observation| match observation {
                Observation::PassBegan(begin) => Some(begin),
                _ => None,
            });
        begins
            .map(|begin| (graph(begin).unwrap(), begin, end(begin)))
            .collect()
    }
}

/// Creates a model with six layers in a directory with this name.
fn model(name: &str) -> Routed {
    routed(&model_dir(name), 6).unwrap()
}

/// The same with the architecture of gpt-oss, whose experts also have biases.
fn model_with_biases(name: &str) -> Routed {
    routed_with_biases(&model_dir(name), 6).unwrap()
}

fn model_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("routed-{name}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Delays each pass of an engine that builds a new graph for most of them. With such small models, a
/// pass would otherwise be over before tensortop has read its graph. This has no effect on llama.cpp
/// from Ubuntu's packages, because their libraries are linked with `-Bsymbolic-functions`.
const DELAY: (&str, &str) = ("DELAY_MS", "5");

/// Starts the engine with a preloaded library that does something in the middle of every pass,
/// depending on this environment variable.
fn start_with_library(model: &Path, options: &[&str], variable: (&str, &str)) -> Server {
    let library = build_library(model);
    let variables = [("LD_PRELOAD", library.to_str().unwrap()), variable];
    Server::start(model, options, &variables).unwrap()
}

/// Builds the library in the directory of this model file.
fn build_library(model: &Path) -> PathBuf {
    let library = model.with_file_name("in_a_pass.so");
    let built = Command::new("c++")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&library)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/in_a_pass.cpp"))
        .status();
    assert!(built.unwrap().success());
    library
}

/// Lets the server process a short prompt in a single pass. If the attention of the model has a
/// sliding window, the last four tokens would otherwise get their own pass, so that the server can
/// save its state before them.
// ENGINE(llama.cpp b13710): tools/server/server-context.cpp checkpoint_offsets
const NO_CHECKPOINTS: [&str; 2] = ["--ctx-checkpoints", "0"];

/// Returns the experts that a pass over these tokens uses in each layer. The last layer is only
/// computed for tokens with logits, which is the last one.
fn expected_experts(model: &Routed, tokens: &[u32]) -> Vec<UsedExperts> {
    let layer = |layer: u32| match layer + 1 == model.layers {
        true => experts_in_layer(model, &tokens[tokens.len() - 1..], layer),
        false => experts_in_layer(model, tokens, layer),
    };
    (0..model.layers).map(layer).collect()
}

fn experts_in_layer(model: &Routed, tokens: &[u32], layer: u32) -> UsedExperts {
    let experts = tokens.iter().flat_map(|t| model.experts(*t, layer));
    let mut experts: Vec<u32> = experts.collect();
    experts.sort_unstable();
    experts.dedup();
    UsedExperts {
        experts,
        ..UsedExperts::default()
    }
}

/// Compares the observations of an engine on the CPU with the known routing.
fn trace_a_known_model(options: &[&str], prompt: usize, written: usize) {
    let routed = model(&format!("{prompt}-{}", options.len()));
    let server = Server::start(&routed.file, options, &[]).unwrap();
    let prompt: Vec<u32> = (0..prompt)
        .map(|i| u32::try_from(i * 7 % 128).unwrap())
        .collect();
    compare_with_known_routing(&routed, &server, &prompt, written);
}

/// Lets the engine process a prompt and generate `written` tokens, and compares the observations
/// with what the model must have done, except for the content of the expert cache. Returns the
/// observations.
fn compare_with_known_routing(
    routed: &Routed,
    server: &Server,
    prompt: &[u32],
    written: usize,
) -> Trace {
    let mut traces = trace(server, vec![engine(server)], || {
        assert!(server.complete(prompt, written).unwrap());
    });
    let trace = traces.remove(0);

    let is_problem = |observation: &&Observation| {
        matches!(
            observation,
            Observation::Lost { .. } | Observation::SourceChanged { .. }
        )
    };
    assert_eq!(trace.work().iter().find(is_problem), None);
    let passes = trace.passes();
    assert_eq!(
        passes.len(),
        written,
        "one pass for the prompt, and one per token except the last"
    );
    let mut token = *prompt.last().unwrap();
    for (i, (graph, begin, end)) in passes.iter().enumerate() {
        let tokens = if i == 0 { prompt } else { &[token] };
        assert_eq!(
            (begin.tokens as usize, begin.outputs),
            (tokens.len(), 1),
            "pass {i}"
        );
        let end = end.unwrap();
        let mut experts = end.experts.clone();
        experts.iter_mut().for_each(|experts| experts.cached = None);
        assert_eq!(experts, expected_experts(routed, tokens), "pass {i}");
        assert_eq!(end.text, None, "text wasn't requested");
        assert_eq!(end.rows.len(), 1, "pass {i}");
        assert_eq!(end.rows[0].rows, u64::from(begin.tokens), "pass {i}");
        assert_eq!(
            graph.matched, routed.tensors,
            "the graph contains every tensor of the file"
        );
        // If a GPU is used at all, it also computes the output layer.
        let mut locations = graph.reads.iter().map(|read| read.location);
        let uses_gpu = locations.any(|location| location == Location::Gpu);
        assert_eq!(graph.ends_on_gpu, uses_gpu, "pass {i}");
        token = routed.next(token);
    }

    // The session accepts all observations, and exactly the expert tensors are read by expert.
    let mut session = Session::new(64 << 20);
    for observation in &trace.all {
        session.observe(observation.clone()).unwrap();
    }
    let table = trace.all.iter().find_map(|observation| match observation {
        Observation::ModelFound { table, .. } => Some(table.clone()),
        _ => None,
    });
    let model = Model::new(table.unwrap()).unwrap();
    for read in passes.iter().flat_map(|(graph, ..)| &graph.reads) {
        let tensor = model.tensor(read.tensor).unwrap();
        assert_eq!(
            read.access == Access::Experts,
            tensor.kind == TensorKind::Experts,
            "{}",
            tensor.name
        );
    }

    // Writing the observations to a recording and reading them back doesn't change them.
    let mut recording = Writer::new(Vec::new()).unwrap();
    for observation in &trace.all {
        recording.write(observation).unwrap();
    }
    let recording = recording.finish().unwrap();
    let read = Reader::new(&recording[..]).unwrap();
    let read: Vec<Observation> = read.map(Result::unwrap).collect();
    assert!(read == trace.all, "{read:#?}");
    trace
}

#[test]
#[ignore = "needs root and the engine"]
fn root_all_passes_and_experts_are_reported() {
    trace_a_known_model(&[], 40, 200);
}

/// Without repacking, the engine uses a different function to multiply the experts. ik_llama.cpp can
/// also merge tensors, and then the graph contains tensors that aren't in the file.
#[test]
#[ignore = "needs root and the engine"]
fn root_experts_are_reported_with_other_load_options() {
    trace_a_known_model(&["--no-repack"], 512, 20);
    if is_ik_llama_cpp().unwrap() {
        trace_a_known_model(&["-muge", "-mqkv"], 40, 20);
        trace_a_known_model(&["-muge", "-mqkv", "-rtr"], 40, 20);
    }
}

#[test]
#[ignore = "needs root and the engine"]
fn root_experts_with_biases_are_reported() {
    let routed = model_with_biases("biases");
    let trace_with = |options: &[&str]| {
        let options = [&NO_CHECKPOINTS, options].concat();
        let server = Server::start(&routed.file, &options, &[]).unwrap();
        compare_with_known_routing(&routed, &server, &[3, 50, 101, 7], 20);
    };
    trace_with(&[]);
    if is_ik_llama_cpp().unwrap() {
        trace_with(&["-muge"]);
    }
}

/// An engine with several CPU libraries loads all of them to find the best one. glibc never unloads
/// a library that was the first to define certain C++ symbols, so one of the others can stay mapped
/// without being used. Here, the second library is a preloaded copy, which then does all the work.
#[test]
#[ignore = "needs root and the engine"]
fn root_experts_are_reported_if_an_unused_cpu_library_is_mapped() {
    if is_ik_llama_cpp().unwrap() {
        return println!("ik_llama.cpp has no separate CPU library");
    }
    let routed = model("two_libraries");
    let libraries = |server: &Server| {
        let maps = fs::read_to_string(format!("/proc/{}/maps", server.pid())).unwrap();
        let paths = maps
            .lines()
            .filter_map(|line| line.split_ascii_whitespace().nth(5));
        let mut found: Vec<PathBuf> = paths.map(PathBuf::from).collect();
        let is_cpu_library = |path: &PathBuf| path.to_string_lossy().contains("libggml-cpu");
        found.retain(is_cpu_library);
        found.dedup();
        found
    };
    let library = libraries(&Server::start(&routed.file, &[], &[]).unwrap()).remove(0);
    let copy = routed.file.with_file_name("libggml-cpu-copy.so");
    let (mut bytes, name) = (fs::read(&library).unwrap(), b"libggml-cpu");
    // With the same SONAME, the loader would use the copy instead of the original.
    while let Some(at) = bytes.windows(name.len()).position(|part| part == name) {
        bytes[at] = b'L';
    }
    fs::write(&copy, bytes).unwrap();
    let variables = [
        ("LD_PRELOAD", copy.to_str().unwrap()),
        // The copy can't find the other libraries relative to its own path.
        (
            "LD_LIBRARY_PATH",
            library.parent().unwrap().to_str().unwrap(),
        ),
    ];
    let server = Server::start(&routed.file, &[], &variables).unwrap();
    assert_eq!(libraries(&server).len(), 2);
    compare_with_known_routing(&routed, &server, &[3, 50, 101, 7], 20);
}

/// Lets the engine process a prompt that is longer than the micro-batch size and generate 40
/// tokens. Checks the experts, and returns the tokens of each pass and the reported texts.
fn trace_a_long_prompt(name: &str, has_text: bool) -> (Vec<Vec<u32>>, Vec<Option<String>>) {
    let routed = model(name);
    let server = Server::start(&routed.file, &["-ub", "300"], &[]).unwrap();
    let prompt: Vec<u32> = (0..700).map(|i| i * 7 % 128).collect();
    let mut engine = engine(&server);
    if has_text {
        engine.enable_text().unwrap();
    }
    let trace = trace(&server, vec![engine], || {
        assert!(server.complete(&prompt, 40).unwrap());
    })
    .remove(0);
    let mut passes = vec![prompt[..300].to_vec(), prompt[300..600].to_vec()];
    passes.push(prompt[600..].to_vec());
    let mut token = *prompt.last().unwrap();
    for _ in 1..40 {
        token = routed.next(token);
        passes.push(vec![token]);
    }
    let reported = trace.passes();
    let reported: Vec<_> = reported.iter().map(|(.., end)| end.unwrap()).collect();
    assert_eq!(reported.len(), passes.len());
    // Logits are only needed at the end of the prompt, so the last layer isn't computed in the
    // passes before that.
    for (index, (end, tokens)) in reported.iter().zip(&passes).enumerate() {
        let layers = if index < 2 { 5 } else { 6 };
        assert_eq!(end.experts, expected_experts(&routed, tokens)[..layers]);
    }
    let texts = reported.iter().map(|end| end.text.clone()).collect();
    (passes, texts)
}

#[test]
#[ignore = "needs root and the engine"]
fn root_prompt_longer_than_the_micro_batch_takes_several_passes() {
    let (_, texts) = trace_a_long_prompt("long", false);
    assert!(texts.iter().all(Option::is_none));
}

#[test]
#[ignore = "needs root and the engine"]
fn root_text_of_each_pass_is_reported() {
    let (passes, texts) = trace_a_long_prompt("words", true);
    let text = |tokens: &Vec<u32>| tokens.iter().map(|t| format!("tok_{t}")).collect();
    let expected: Vec<Option<String>> = passes.iter().map(|pass| Some(text(pass))).collect();
    assert_eq!(texts, expected);
}

/// To compute an embedding, the engine requests an output for every token, as if it had generated
/// them.
#[test]
#[ignore = "needs root and the engine"]
fn root_embeddings_do_not_count_as_generated_text() {
    let routed = model("embeddings");
    let options = ["--embeddings", "--pooling", "mean"];
    let server = Server::start(&routed.file, &options, &[]).unwrap();
    let tokens = [5, 7, 9];
    let traces = trace(&server, vec![engine(&server)], || {
        assert!(server.embed(&tokens).unwrap());
        assert!(server.embed(&[5]).unwrap());
        assert!(server.complete(&[5], 2).unwrap());
    });
    let passes = traces[0].passes();
    let outputs = passes
        .iter()
        .map(|(graph, pass, _)| (pass.tokens, pass.outputs, graph.computes_logits));
    let (embedding, generated) = ([(3, 1, false), (1, 1, false)], [(1, 1, true); 2]);
    assert_eq!(
        outputs.collect::<Vec<_>>(),
        [&embedding[..], &generated[..]].concat()
    );
    // The last layer also computes all tokens.
    let experts = (0..routed.layers).map(|layer| experts_in_layer(&routed, &tokens, layer));
    let end = passes[0].2.unwrap();
    assert_eq!(end.experts, experts.collect::<Vec<_>>());
}

/// If tracing stops during a pass, the experts of its last layers can't be traced anymore. The pass
/// then has no end instead of too few experts.
#[test]
#[ignore = "needs root and the engine"]
fn root_ended_passes_have_all_experts_if_tracing_stops_in_between() {
    let routed = model("stopped");
    let server = Server::start(&routed.file, &[], &[]).unwrap();
    // A pass over these tokens takes about 25 ms.
    let prompt: Vec<u32> = (0..512).map(|i| i * 7 % 128).collect();
    let expected = expected_experts(&routed, &prompt);
    for _ in 0..4 {
        let is_over = StopSignal::new().unwrap();
        let trace = thread::scope(|scope| {
            let _end = StopOnDrop(&is_over);
            let work = || {
                while !is_over.wait(Duration::ZERO) {
                    assert!(server.complete(&prompt, 1).unwrap());
                }
            };
            let start = || {
                // `trace` stops shortly after this, and on a slow machine no other pass may end.
                for _ in 0..2 {
                    assert!(server.complete(&prompt, 1).unwrap());
                }
                scope.spawn(work);
            };
            trace(&server, vec![engine(&server)], start).remove(0)
        });
        let passes = trace.passes();
        let ends: Vec<&PassEnded> = passes.iter().filter_map(|(.., end)| *end).collect();
        println!("{} of {} passes have an end", ends.len(), passes.len());
        assert!(ends.len() > 1);
        for end in ends {
            assert_eq!(end.experts, expected);
        }
    }
}

/// Two traces don't disturb each other, even if one of them runs without experts.
#[test]
#[ignore = "needs root and the engine"]
fn root_two_simultaneous_traces_report_the_same_passes() {
    let routed = model("two");
    let server = Server::start(&routed.file, &[], &[]).unwrap();
    let engines = vec![engine(&server), engine(&server).without_experts()];
    let traces = trace(&server, engines, || {
        assert!(server.complete(&[4, 5, 6], 50).unwrap())
    });
    let passes: Vec<_> = traces.iter().map(Trace::passes).collect();
    for (trace, passes) in traces.iter().zip(&passes) {
        let lost = trace.lost_passes();
        assert_eq!(passes.len() + lost, 50);
        assert!(lost <= 5, "{lost} of 50 passes were lost");
    }
    let nothing = UsedExperts {
        incomplete: Some(Reason::Disabled),
        ..UsedExperts::default()
    };
    for (_, first, first_end) in &passes[0] {
        // Both count the calls from the same starting point.
        let same = passes[1]
            .iter()
            .find(|(_, second, _)| second.call == first.call);
        let Some((_, second, second_end)) = same else {
            continue;
        };
        assert_eq!(
            (first.tokens, first.outputs),
            (second.tokens, second.outputs)
        );
        assert!(
            first_end
                .unwrap()
                .experts
                .iter()
                .all(|e| e.experts.len() >= 2 && e.incomplete.is_none())
        );
        assert_eq!(second_end.unwrap().experts, vec![nothing.clone(); 6]);
    }
}

/// If the engine exits while the probes are being attached, any of a dozen steps can fail. All of
/// them must be reported as an exit, not as an error.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_exit_during_attach_is_reported() {
    let model = model("ending");
    for wait in (0..12).map(|step| Duration::from_millis(step * 20)) {
        let server = Server::start(&model.file, &[], &[]).unwrap();
        let (engine, stop, mut observations) =
            (engine(&server), StopSignal::new().unwrap(), Vec::new());
        let result = thread::scope(|scope| {
            // It computes until it is killed.
            scope.spawn(|| server.complete(&[1, 2, 3], 4000));
            scope.spawn(|| {
                thread::sleep(wait);
                let pid = server.pid().to_string();
                Command::new("kill").args(["-KILL", &pid]).status().unwrap()
            });
            engine.trace(&stop, |observation| {
                observations.push(observation);
                ControlFlow::Continue(())
            })
        });
        let last = observations.last();
        match result {
            Ok(()) => assert!(
                matches!(last, Some(Observation::TargetExited { .. })),
                "after {wait:?}: {last:?}"
            ),
            Err(error) => assert_eq!(
                (error, last),
                (Error::ProcessExited, None),
                "after {wait:?}"
            ),
        }
    }
}

/// A C++ exception in a compute call skips the probe on the return address. The engine catches the
/// exception and continues.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_survives_an_exception_while_traced() {
    let routed = model("error");
    // Pass 40 is after its two warm-up passes and the request before `work`.
    let server = start_with_library(&routed.file, &[], ("THROW_AT", "40"));
    let mut answers = Vec::new();
    let traces = trace(&server, vec![engine(&server)], || {
        answers = (0..5)
            .map(|_| server.complete(&[4, 5, 6], 10).unwrap())
            .collect();
    });
    assert_eq!(
        answers.iter().filter(|answer| !**answer).count(),
        1,
        "{answers:?}"
    );
    let passes = traces[0].passes();
    assert!((41..=50).contains(&passes.len()), "{} passes", passes.len());
    assert_eq!(passes.iter().filter(|(.., end)| end.is_none()).count(), 1);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_code_is_unchanged_after_100_attachments() {
    let routed = model("hundred");
    let server = Server::start(&routed.file, &[], &[]).unwrap();
    let maps = || fs::read_to_string(format!("/proc/{}/maps", server.pid())).unwrap();
    let before = maps();
    server.busy_during(|| {
        for _ in 0..100 {
            // Detach right after the start was reported.
            let report = |_| ControlFlow::Break(());
            let stop = StopSignal::new().unwrap();
            engine(&server).trace(&stop, report).unwrap();
        }
    });
    assert_eq!(server.modified_code().unwrap(), [""; 0]);
    // The kernel keeps one page for out-of-line execution of the probed instructions.
    let after = maps();
    let new: Vec<&str> = after
        .lines()
        .filter(|line| line.ends_with("[uprobes]"))
        .collect();
    assert!(new.len() <= 1 && !before.contains("[uprobes]"), "{new:?}");
}
