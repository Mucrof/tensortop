//! Traces a real llama.cpp server that runs a model whose expert selection is known in advance.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]

mod files;
mod idle;
mod loads;
mod next;
mod pages;

use std::{
    fs,
    ops::ControlFlow,
    path::Path,
    process::Command,
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::{Routed, Server, routed};
use tt_model::{Kind, Model};
use tt_session::{
    ChosenExperts, How, Observation, PassBegan, PassEnded, Reason, Session, WorkList,
    recording::{Reader, Writer},
};
use tt_target::{Engine, Error, Stop};

fn engine(server: &Server) -> Engine {
    Engine::open(server.pid(), &[]).unwrap()
}

/// The observations of one trace.
struct Seen {
    all: Vec<Observation>,
    /// Number of observations before the test's own work started.
    before: usize,
}

/// Stops tracing on drop, even if the test panics. Otherwise the test would wait for its threads
/// forever and never print the panic message.
struct EndOfWork<'a>(&'a Stop);

impl Drop for EndOfWork<'_> {
    fn drop(&mut self) {
        self.0.now();
    }
}

/// Waits until each trace has reported a pass and then nothing more for 100 ms. If the engine loads
/// its model during the first request, the passes are reported late, because the page cache probes
/// are set up first. Returns the number of observations in each trace.
fn wait_until_quiet(seen: &[Mutex<Vec<Observation>>]) -> Vec<usize> {
    let started = Instant::now();
    let is_pass = |o: &Observation| matches!(o, Observation::PassBegan(_));
    let mut before = Vec::new();
    loop {
        let seen = seen.iter().map(|seen| seen.lock().unwrap());
        let (count, has_pass): (Vec<usize>, Vec<bool>) = seen
            .map(|seen| (seen.len(), seen.iter().any(is_pass)))
            .unzip();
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

/// Traces the engine with all of `engines` at the same time while `work` runs. A short request
/// comes first, because a pass of these small models takes less than a millisecond, which is too
/// short to read the first compute graph or to catch the end of the first pass.
fn follow(server: &Server, engines: Vec<Engine>, work: impl FnOnce()) -> Vec<Seen> {
    let stop = Stop::new().unwrap();
    let seen: Vec<Mutex<Vec<Observation>>> = engines.iter().map(|_| Mutex::default()).collect();
    let before = thread::scope(|scope| {
        let end = EndOfWork(&stop);
        let followers: Vec<_> = engines
            .into_iter()
            .zip(&seen)
            .map(|(engine, seen)| {
                let stop = &stop;
                let push = |o| {
                    seen.lock().unwrap().push(o);
                    ControlFlow::Continue(())
                };
                scope.spawn(move || engine.follow(stop, push))
            })
            .collect();
        // The start is reported once all probes are attached.
        while seen.iter().any(|seen| seen.lock().unwrap().is_empty()) {
            assert!(
                !followers.iter().any(|f| f.is_finished()),
                "a trace ended early"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
        let before = wait_until_quiet(&seen);
        work();
        // The end of the last pass may still be on its way.
        thread::sleep(Duration::from_millis(200));
        drop(end);
        for follower in followers {
            follower.join().unwrap().unwrap();
        }
        before
    });
    let all = seen.into_iter().map(|seen| seen.into_inner().unwrap());
    all.zip(before)
        .map(|(all, before)| Seen { all, before })
        .collect()
}

impl Seen {
    fn work(&self) -> &[Observation] {
        &self.all[self.before..]
    }

    /// The compute graph, the begin and the end of each pass during `work`.
    fn passes(&self) -> Vec<(&WorkList, &PassBegan, Option<&PassEnded>)> {
        let list = |begin: &PassBegan| {
            self.all.iter().find_map(|o| match o {
                Observation::List(list) if list.list == begin.list => Some(list),
                _ => None,
            })
        };
        let end = |begin: &PassBegan| {
            self.all.iter().find_map(|o| match o {
                Observation::PassEnded(end) if end.call == begin.call => Some(end),
                _ => None,
            })
        };
        let begins = self.work().iter().filter_map(|o| match o {
            Observation::PassBegan(begin) => Some(begin),
            _ => None,
        });
        begins
            .map(|begin| (list(begin).unwrap(), begin, end(begin)))
            .collect()
    }
}

/// Creates a model with six layers in a directory with this name.
fn made(name: &str) -> Routed {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("routed-{name}"));
    fs::create_dir_all(&dir).unwrap();
    routed(&dir, 6).unwrap()
}

/// Starts the engine with a preloaded library that does something in the middle of every pass,
/// depending on this environment variable.
fn start_with(made: &Routed, variable: (&str, &str)) -> Server {
    let library = made.file.with_file_name("in_a_pass.so");
    let built = Command::new("c++")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&library)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/in_a_pass.cpp"))
        .status();
    assert!(built.unwrap().success());
    let variables = [("LD_PRELOAD", library.to_str().unwrap()), variable];
    Server::start(&made.file, &[], &variables).unwrap()
}

/// Returns the experts that a pass over these tokens uses in each layer. The last layer is only
/// computed for tokens with logits, which is the last one.
fn expected_experts(model: &Routed, tokens: &[u32]) -> Vec<ChosenExperts> {
    let layer = |layer: u32| {
        let last = layer + 1 == model.layers;
        let tokens = if last {
            &tokens[tokens.len() - 1..]
        } else {
            tokens
        };
        let mut seen: Vec<u32> = tokens
            .iter()
            .flat_map(|t| model.experts(*t, layer))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        ChosenExperts {
            seen,
            missing: None,
        }
    };
    (0..model.layers).map(layer).collect()
}

/// Lets the engine process a prompt and generate `written` tokens, and compares the observations
/// with what the model must have done.
fn trace_a_known_model(options: &[&str], prompt: usize, written: usize) {
    let made = made(&format!("{prompt}-{}", options.len()));
    let server = Server::start(&made.file, options, &[]).unwrap();
    let prompt: Vec<u32> = (0..prompt)
        .map(|i| u32::try_from(i * 7 % 128).unwrap())
        .collect();
    let mut seen = follow(&server, vec![engine(&server)], || {
        assert!(server.complete(&prompt, written).unwrap());
    });
    let seen = seen.remove(0);

    let strange = |o: &&Observation| {
        matches!(
            o,
            Observation::Lost { .. } | Observation::SourceChanged { .. }
        )
    };
    assert_eq!(seen.work().iter().find(strange), None);
    let passes = seen.passes();
    assert_eq!(
        passes.len(),
        written,
        "one pass for the prompt, and one per token except the last"
    );
    let mut token = *prompt.last().unwrap();
    for (i, (list, begin, end)) in passes.iter().enumerate() {
        let tokens = if i == 0 { prompt.clone() } else { vec![token] };
        assert_eq!(
            (begin.tokens as usize, begin.outputs),
            (tokens.len(), 1),
            "pass {i}"
        );
        let end = end.unwrap();
        assert_eq!(end.experts, expected_experts(&made, &tokens), "pass {i}");
        assert_eq!(end.text, None, "text wasn't requested");
        assert_eq!(end.rows.len(), 1, "pass {i}");
        assert_eq!(end.rows[0].rows, u64::from(begin.tokens), "pass {i}");
        assert_eq!(
            list.matched,
            3 + 6 * 12,
            "the graph contains every tensor of the file"
        );
        token = made.next(token);
    }

    // The session accepts all observations, and exactly the expert tensors are read by expert.
    let mut session = Session::new(64 << 20);
    for observation in &seen.all {
        session.observe(observation.clone()).unwrap();
    }
    let table = seen.all.iter().find_map(|o| match o {
        Observation::ModelFound { table, .. } => Some(table.clone()),
        _ => None,
    });
    let model = Model::new(table.unwrap()).unwrap();
    for read in passes.iter().flat_map(|(list, ..)| &list.reads) {
        let tensor = model.tensor(read.tensor).unwrap();
        assert_eq!(
            read.how == How::Experts,
            tensor.kind == Kind::Experts,
            "{}",
            tensor.name
        );
    }

    // Writing the observations to a recording and reading them back doesn't change them.
    let mut recording = Writer::new(Vec::new()).unwrap();
    for observation in &seen.all {
        recording.write(observation).unwrap();
    }
    let recording = recording.finish().unwrap();
    let read = Reader::new(&recording[..]).unwrap();
    let read: Vec<Observation> = read.map(Result::unwrap).collect();
    assert!(read == seen.all, "{read:#?}");
}

#[test]
#[ignore = "needs root and the engine"]
fn root_all_passes_and_experts_are_reported() {
    trace_a_known_model(&[], 40, 200);
}

/// Without repacking, the engine uses a different function to multiply the experts.
#[test]
#[ignore = "needs root and the engine"]
fn root_experts_are_reported_without_repacking() {
    trace_a_known_model(&["--no-repack"], 512, 20);
}

/// A prompt that is longer than the micro-batch size takes several passes.
#[test]
#[ignore = "needs root and the engine"]
fn root_text_of_each_pass_is_reported() {
    let made = made("words");
    let server = Server::start(&made.file, &["-ub", "300"], &[]).unwrap();
    let prompt: Vec<u32> = (0..700).map(|i| i * 7 % 128).collect();
    let mut engine = engine(&server);
    engine.read_text().unwrap();
    let seen = follow(&server, vec![engine], || {
        assert!(server.complete(&prompt, 40).unwrap());
    })
    .remove(0);
    let mut passes = vec![prompt[..300].to_vec(), prompt[300..600].to_vec()];
    passes.push(prompt[600..].to_vec());
    let mut token = *prompt.last().unwrap();
    for _ in 1..40 {
        token = made.next(token);
        passes.push(vec![token]);
    }
    let text = |tokens: &Vec<u32>| tokens.iter().map(|t| format!("tok_{t}")).collect();
    let expected: Vec<Option<String>> = passes.iter().map(|pass| Some(text(pass))).collect();
    let came = seen.passes();
    let came: Vec<_> = came.iter().map(|(.., end)| end.unwrap()).collect();
    let texts: Vec<_> = came.iter().map(|end| end.text.clone()).collect();
    assert_eq!(texts, expected);
    // Experts are reported as usual. Logits are only needed at the end of the prompt, so the last
    // layer isn't computed in the passes before that.
    for (no, (end, tokens)) in came.iter().zip(&passes).enumerate() {
        let layers = if no < 2 { 5 } else { 6 };
        assert_eq!(end.experts, expected_experts(&made, tokens)[..layers]);
    }
}

/// Two traces don't disturb each other, even if one of them runs without experts. On a busy
/// machine, a compute graph can be read too late if the pass only takes a millisecond. That pass is
/// then reported as lost.
#[test]
#[ignore = "needs root and the engine"]
fn root_two_simultaneous_traces_report_the_same_passes() {
    let made = made("two");
    let server = Server::start(&made.file, &[], &[]).unwrap();
    let engines = vec![engine(&server), engine(&server).without_experts()];
    let seen = follow(&server, engines, || {
        assert!(server.complete(&[4, 5, 6], 50).unwrap())
    });
    let passes: Vec<_> = seen.iter().map(Seen::passes).collect();
    for (seen, passes) in seen.iter().zip(&passes) {
        let lost = seen.work().iter().map(|o| match o {
            Observation::Lost { count, .. } => usize::try_from(*count).unwrap(),
            _ => 0,
        });
        let lost: usize = lost.sum();
        assert_eq!(passes.len() + lost, 50);
        assert!(lost <= 5, "{lost} of 50 passes were lost");
    }
    let nothing = ChosenExperts {
        seen: Vec::new(),
        missing: Some(Reason::NotAsked),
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
                .all(|e| e.seen.len() >= 2 && e.missing.is_none())
        );
        assert_eq!(second_end.unwrap().experts, vec![nothing.clone(); 6]);
    }
}

/// If the engine exits while the probes are being attached, any of a dozen steps can fail. All of
/// them must be reported as an exit, not as an error.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_exit_during_attach_is_reported() {
    let model = made("ending");
    for wait in (0..12).map(|step| Duration::from_millis(step * 20)) {
        let server = Server::start(&model.file, &[], &[]).unwrap();
        let (engine, stop, mut told) = (engine(&server), Stop::new().unwrap(), Vec::new());
        let followed = thread::scope(|scope| {
            // It computes until it is killed.
            scope.spawn(|| server.complete(&[1, 2, 3], 4000));
            scope.spawn(|| {
                thread::sleep(wait);
                let pid = server.pid().to_string();
                Command::new("kill").args(["-KILL", &pid]).status().unwrap()
            });
            engine.follow(&stop, |observation| {
                told.push(observation);
                ControlFlow::Continue(())
            })
        });
        let last = told.last();
        match followed {
            Ok(()) => assert!(
                matches!(last, Some(Observation::TargetGone { .. })),
                "after {wait:?}: {last:?}"
            ),
            Err(why) => assert_eq!((why, last), (Error::Ended, None), "after {wait:?}"),
        }
    }
}

/// A C++ exception in a compute call skips the probe on the return address. The engine catches the
/// exception and continues.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_survives_an_exception_while_traced() {
    let made = made("error");
    // Pass 40 is after its two warm-up passes and the request before `work`.
    let server = start_with(&made, ("THROW_AT", "40"));
    let mut answers = Vec::new();
    let seen = follow(&server, vec![engine(&server)], || {
        answers = (0..5)
            .map(|_| server.complete(&[4, 5, 6], 10).unwrap())
            .collect();
    });
    assert_eq!(
        answers.iter().filter(|answer| !**answer).count(),
        1,
        "{answers:?}"
    );
    let passes = seen[0].passes();
    assert!((41..=50).contains(&passes.len()), "{} passes", passes.len());
    assert_eq!(passes.iter().filter(|(.., end)| end.is_none()).count(), 1);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_code_is_unchanged_after_100_attachments() {
    let made = made("hundred");
    let server = Server::start(&made.file, &[], &[]).unwrap();
    let maps = || fs::read_to_string(format!("/proc/{}/maps", server.pid())).unwrap();
    let before = maps();
    server.busy_during(|| {
        for _ in 0..100 {
            // Detach right after the start was reported.
            let tell = |_| ControlFlow::Break(());
            let stop = Stop::new().unwrap();
            engine(&server).follow(&stop, tell).unwrap();
        }
    });
    assert_eq!(server.changed_code().unwrap(), [""; 0]);
    // The kernel keeps one page for out-of-line execution of the probed instructions.
    let after = maps();
    let new: Vec<&str> = after
        .lines()
        .filter(|line| line.ends_with("[uprobes]"))
        .collect();
    assert!(new.len() <= 1 && !before.contains("[uprobes]"), "{new:?}");
}
