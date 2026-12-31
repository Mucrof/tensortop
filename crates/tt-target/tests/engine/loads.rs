//! An engine that unloads its model and loads the same or another one later.

use std::{
    collections::HashSet,
    fs::File,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::{Server, engine_directory, routed, routed_with_biases};
use tt_model::{Piece, TensorId};
use tt_session::{ModelId, Observation, Pass, PassBegan, SchedulerId, Session};
use tt_target::Engine;

use crate::{
    engine, expected_experts, model, model_dir,
    pages::{
        PAGE, assert_same_as_kernel, drop_cached_pages, in_ram, other_reads, read_bytes,
        reported_direct_bytes, reported_read_bytes, session,
    },
    trace, trace_until_exit,
};

/// The pass over these 255 tokens takes about 12 ms. After a load, a debug build of tensortop needs
/// up to 6 ms to evaluate the first graph, and it would miss the pass of a short prompt that follows.
const PROMPT: &[u32] = [[4, 5, 6]; 85].as_flattened();

/// The warm-up after a load has two tokens, and all other passes have one.
fn is_prompt(begin: &PassBegan) -> bool {
    usize::try_from(begin.tokens).unwrap() == PROMPT.len()
}

/// The engine answers, goes to sleep, and answers again. The pages of its file are evicted in
/// between, so it has to read the whole file from disk.
fn sleep_and_wake(name: &str, options: &[&str]) -> Session {
    let routed = model(name);
    let file = File::open(&routed.file).unwrap();
    let options = [options, &["--sleep-idle-seconds", "1"]].concat();
    let server = Server::start(&routed.file, &options, &[]).unwrap();
    let mut read = 0;
    let mut traces = trace(&server, vec![engine(&server)], || {
        assert!(server.complete(PROMPT, 5).unwrap());
        server.wait_until_asleep().unwrap();
        // Loaded models are checked once per second.
        thread::sleep(Duration::from_millis(1200));
        drop_cached_pages(&file);
        assert!(!in_ram(&file).contains(&true));
        let before = read_bytes(server.pid());
        assert!(server.complete(PROMPT, 5).unwrap());
        read = read_bytes(server.pid()) - before;
    });
    let trace = traces.remove(0);

    let is_model =
        |observation: &&Observation| matches!(observation, Observation::ModelFound { .. });
    assert_eq!(trace.all.iter().filter(is_model).count(), 1);
    let is_unload =
        |observation: &&Observation| matches!(observation, Observation::ModelUnloaded { .. });
    assert_eq!(trace.work().iter().filter(is_unload).count(), 1);

    // The model continues with the same number and the same experts, and the disk reads of the load
    // are reported.
    let mut prompts = 0;
    for (graph, begin, end) in trace.passes() {
        assert_eq!(graph.scheduler, SchedulerId(1));
        if is_prompt(begin) {
            assert_eq!(end.unwrap().experts, expected_experts(&routed, PROMPT));
            prompts += 1;
        }
    }
    assert_eq!(prompts, 2, "{} passes were lost", trace.lost_passes());
    let (reread_bytes, other_bytes) = other_reads(&trace);
    let file_bytes = file.metadata().unwrap().len().next_multiple_of(PAGE);
    assert_eq!(reported_read_bytes(&trace, ModelId(1)), file_bytes);
    let direct_bytes = reported_direct_bytes(&trace, ModelId(1));
    if options.contains(&"dio") {
        // The engine reads the metadata through the page cache, and each tensor with a separate
        // request. Two tensors in the same page mean that it is read twice.
        assert!((1..file_bytes).contains(&direct_bytes) && reread_bytes > 0);
    } else {
        assert_eq!((direct_bytes, reread_bytes), (0, 0));
    }
    // Loading the model again may need a part of the engine's code that isn't in RAM yet, and some
    // kernels count that read. It must be reported as well, but not as a read of the model.
    let model_bytes = file_bytes + reread_bytes;
    let all_bytes = model_bytes + other_bytes;
    assert!(
        (model_bytes..=all_bytes).contains(&read),
        "{read} of {all_bytes}"
    );
    let session = session(&trace);
    assert_same_as_kernel(&session, &[file]);
    session
}

#[test]
#[ignore = "needs root and the engine"]
fn root_reloaded_model_keeps_its_number() {
    sleep_and_wake("asleep", &["--no-repack"]);
}

/// While it sleeps, there is no sign from the outside of which model it is going to load.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_without_a_model_is_traced_until_it_loads_one() {
    let routed = model("unnamed");
    let options = ["--no-repack", "--sleep-idle-seconds", "1"];
    let server = Server::start_unnamed(&routed.file, &options).unwrap();
    server.wait_until_asleep().unwrap();
    let engine = engine(&server);
    assert_eq!(engine.models().count(), 0);

    let mut traces = trace(&server, vec![engine], || {
        assert!(server.complete(PROMPT, 5).unwrap());
    });
    let trace = traces.remove(0);
    let word = |observation: &Observation| match observation {
        Observation::ModelFound { .. } => Some("found"),
        Observation::ModelUnloaded { .. } => Some("gone"),
        Observation::PassBegan(_) => Some("pass"),
        Observation::SourceChanged { .. } => Some("changed"),
        _ => None,
    };
    let mut words: Vec<&str> = trace.all.iter().filter_map(word).collect();
    words.dedup();
    // The model is so small that loading it is over before the next check.
    assert_eq!(words, ["found", "pass"]);

    let passes = trace.passes();
    let end = passes.iter().find(|(_, begin, _)| is_prompt(begin));
    let experts = &end.unwrap().2.unwrap().experts;
    assert_eq!(*experts, expected_experts(&routed, PROMPT));
    assert_same_as_kernel(&session(&trace), &[File::open(&routed.file).unwrap()]);
}

/// The engine's allocator can keep the memory of such a small copy after the model is unloaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_reloaded_copy_keeps_its_number() {
    assert_is_copied(&sleep_and_wake("asleep-copy", &["--load-mode", "none"]));
}

/// The allocator can give the next model the memory of the last one, including the structs of its
/// buffers.
#[test]
#[ignore = "needs root and the engine"]
fn root_models_loaded_in_turn_have_separate_passes() {
    // The small model isn't a subset of the large one, because its experts have biases.
    let large = routed(&model_dir("in-turn-large"), 12).unwrap();
    let small = routed_with_biases(&model_dir("in-turn-small"), 4).unwrap();
    let in_turn = [&large, &small, &large, &small];
    let mut bench = Command::new(engine_directory().unwrap().join("llama-bench"));
    // Each model processes the prompt nine times, starting one second after it was loaded.
    bench.args(["--load-mode", "none", "--delay", "1", "-r", "8"]);
    bench.args(["-t", "2", "-p", "8", "-n", "0"]);
    for model in in_turn {
        bench.arg("-m").arg(&model.file);
    }
    let bench = bench.stdout(Stdio::null()).stderr(Stdio::null());
    let mut bench = bench.spawn().unwrap();
    let begin = Instant::now();
    let engine = loop {
        // The program loads the engine's libraries when it starts.
        let engine = Engine::open(bench.id(), &[], true).ok();
        if let Some(engine) = engine.filter(|engine| engine.passes_error().is_none()) {
            break engine;
        }
        assert!(begin.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_millis(5));
    };
    let trace = trace_until_exit(engine, |_| assert!(bench.wait().unwrap().success()));

    let layers_of = |of: ModelId| {
        let table = trace.all.iter().find_map(|observation| match observation {
            Observation::ModelFound { model, table, .. } if *model == of => Some(table),
            _ => None,
        });
        let names = table.unwrap().entries.iter().map(|entry| &entry.name);
        names
            .filter(|name| name.ends_with(".attn_q.weight"))
            .count()
    };
    let passes = trace.passes();
    let in_turn_with_tensors = passes.iter().map(|(graph, ..)| {
        let tensors: HashSet<TensorId> = graph.reads.iter().map(|read| read.tensor).collect();
        assert_eq!(tensors.len(), usize::try_from(graph.matched).unwrap());
        layers_of(graph.model)
    });
    let mut traced: Vec<usize> = in_turn_with_tensors.collect();
    traced.dedup();
    let expected = in_turn.map(|model| usize::try_from(model.layers).unwrap());
    assert_eq!(traced, expected, "{} passes", passes.len());
}

/// With direct I/O, only the metadata gets into the page cache, but the disk reads are the same.
#[test]
#[ignore = "needs root and the engine"]
fn root_load_with_direct_io_is_reported() {
    let session = sleep_and_wake("asleep-direct", &["--load-mode", "dio"]);
    assert_is_copied(&session);
    let id = session.models()[0];
    let now = session.current(id).unwrap();
    let mut only_direct = 0;
    for (tensor, info) in session.model(id).unwrap().tensors() {
        let tensor = [Piece::Tensor(tensor)];
        // The read-ahead for the metadata can include the first tensors, which are then read twice.
        if now.stats(&tensor).unused_cache.bytes() > 0 {
            continue;
        }
        let read_after = |pass: &Pass| {
            let after = session.at_pass(id, pass.number).unwrap();
            let reads = after.reads_after_pass(&tensor);
            reads.map_or(0, |reads| reads.read_bytes)
        };
        let read: u64 = session.passes(id).map(read_after).sum();
        assert_eq!(read, info.range.len_bytes(), "{}", info.name);
        only_direct += 1;
    }
    assert!(only_direct > 0);
}

/// Checks that all tensors are in anonymous memory. Some of them were repacked during the load.
fn assert_is_copied(session: &Session) {
    let id = session.models()[0];
    let tensors = session.model(id).unwrap().tensors();
    let tensors: Vec<Piece> = tensors.map(|(id, _)| Piece::Tensor(id)).collect();
    let stats = session.current(id).unwrap().stats(&tensors);
    let [converted, copied] =
        [stats.locations.repacked, stats.locations.copied].map(|at| at.in_ram_bytes);
    assert!(converted > 0 && copied > 0);
    assert_eq!(converted + copied, stats.size_bytes);
}
