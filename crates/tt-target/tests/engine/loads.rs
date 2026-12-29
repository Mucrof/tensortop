//! An engine that unloads its idle model and loads it again later.

use std::{fs::File, thread, time::Duration};

use tt_fixtures::Server;
use tt_model::Piece;
use tt_session::{ModelId, Observation, Pass, PassBegan, SchedulerId, Session};

use crate::{
    engine, expected_experts, model,
    pages::{
        PAGE, assert_same_as_kernel, drop_cached_pages, in_ram, other_reads, read_bytes,
        reported_direct_bytes, reported_read_bytes, session,
    },
    trace,
};

/// The engine answers, goes to sleep, and answers again. The pages of its file are evicted in
/// between, so it has to read the whole file from disk.
fn sleep_and_wake(name: &str, options: &[&str]) -> Session {
    let routed = model(name);
    let file = File::open(&routed.file).unwrap();
    let options = [options, &["--sleep-idle-seconds", "1"]].concat();
    let server = Server::start(&routed.file, &options, &[]).unwrap();
    let (prompt, mut read) = ([4, 5, 6], 0);
    let mut traces = trace(&server, vec![engine(&server)], || {
        assert!(server.complete(&prompt, 5).unwrap());
        server.wait_until_asleep().unwrap();
        // Loaded models are checked once per second.
        thread::sleep(Duration::from_millis(1200));
        drop_cached_pages(&file);
        assert!(!in_ram(&file).contains(&true));
        let before = read_bytes(server.pid());
        assert!(server.complete(&prompt, 5).unwrap());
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
        if begin.tokens == 3 {
            assert_eq!(end.unwrap().experts, expected_experts(&routed, &prompt));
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

    let prompt = [4, 5, 6];
    let mut traces = trace(&server, vec![engine], || {
        assert!(server.complete(&prompt, 5).unwrap());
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
    let is_prompt = |begin: &PassBegan| begin.tokens == 3;
    let end = passes.iter().find(|(_, begin, _)| is_prompt(begin));
    let experts = &end.unwrap().2.unwrap().experts;
    assert_eq!(*experts, expected_experts(&routed, &prompt));
    assert_same_as_kernel(&session(&trace), &[File::open(&routed.file).unwrap()]);
}

/// The engine's allocator can keep the memory of such a small copy after the model is unloaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_reloaded_copy_keeps_its_number() {
    assert_is_copied(&sleep_and_wake("asleep-copy", &["--load-mode", "none"]));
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
