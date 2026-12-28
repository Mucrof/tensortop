//! An engine that unloads its idle model and loads it again later.

#![allow(unsafe_code, reason = "std has no API for evicting pages")]

use std::{fs::File, os::fd::AsRawFd, thread, time::Duration};

use tt_fixtures::Server;
use tt_model::Piece;
use tt_session::{Observation, PassBegan, SchedulerId, Session};

use crate::{
    engine, expected_experts, model,
    pages::{
        PAGE, assert_same_as_kernel, in_ram, other_reads, read_bytes, reported_read_bytes, session,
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
        file.sync_all().unwrap();
        // SAFETY: the file is open, and all other arguments are numbers.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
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
    let (model_bytes, (reread_bytes, other_bytes)) =
        (reported_read_bytes(&trace), other_reads(&trace));
    let file_bytes = file.metadata().unwrap().len().next_multiple_of(PAGE);
    assert_eq!((model_bytes, reread_bytes), (file_bytes, 0));
    // Loading the model again may need a part of the engine's code that isn't in RAM yet, and some
    // kernels count that read. It must be reported as well, but not as a read of the model.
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
    let session = sleep_and_wake("asleep-copy", &["--load-mode", "none"]);
    let id = session.models()[0];
    let tensors = session.model(id).unwrap().tensors();
    let tensors: Vec<Piece> = tensors.map(|(id, _)| Piece::Tensor(id)).collect();
    let stats = session.current(id).unwrap().stats(&tensors);
    // Some of the tensors were repacked during the load.
    let [converted, copied] =
        [stats.locations.repacked, stats.locations.copied].map(|at| at.in_ram_bytes);
    assert!(converted > 0 && copied > 0);
    assert_eq!(converted + copied, stats.size_bytes);
}
