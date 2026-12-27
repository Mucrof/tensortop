//! An engine that unloads its idle model and loads it again later.

#![allow(unsafe_code, reason = "std has no API for evicting pages")]

use std::{fs::File, os::fd::AsRawFd, thread, time::Duration};

use tt_fixtures::Server;
use tt_model::Piece;
use tt_session::{Observation, PassBegan, SchedulerNo, Session};

use crate::{
    engine, expected_experts, follow, made,
    pages::{assert_same_as_kernel, in_ram, read_bytes, reported_read_bytes, session},
};

/// The engine answers, goes to sleep, and answers again. The pages of its file are evicted in
/// between, so it has to read the whole file from disk.
fn sleep_and_wake(name: &str, options: &[&str]) -> Session {
    let made = made(name);
    let file = File::open(&made.file).unwrap();
    let options = [options, &["--sleep-idle-seconds", "1"]].concat();
    let server = Server::start(&made.file, &options, &[]).unwrap();
    let (prompt, mut read) = ([4, 5, 6], 0);
    let mut seen = follow(&server, vec![engine(&server)], || {
        assert!(server.complete(&prompt, 5).unwrap());
        server.falls_asleep().unwrap();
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
    let seen = seen.remove(0);

    let is_model = |o: &&Observation| matches!(o, Observation::ModelFound { .. });
    assert_eq!(seen.all.iter().filter(is_model).count(), 1);
    let is_gone = |o: &&Observation| matches!(o, Observation::ModelGone { .. });
    assert_eq!(seen.work().iter().filter(is_gone).count(), 1);

    // The model continues with the same number and the same experts, and the disk reads of the load
    // are reported.
    let mut prompts = 0;
    for (list, begin, end) in seen.passes() {
        assert_eq!(list.scheduler, SchedulerNo(1));
        if begin.tokens == 3 {
            assert_eq!(end.unwrap().experts, expected_experts(&made, &prompt));
            prompts += 1;
        }
    }
    assert_eq!(prompts, 2);
    assert!(read >= file.metadata().unwrap().len());
    assert_eq!(reported_read_bytes(&seen), read);
    let session = session(&seen);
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
    let made = made("unnamed");
    let options = ["--no-repack", "--sleep-idle-seconds", "1"];
    let server = Server::start_unnamed(&made.file, &options).unwrap();
    server.falls_asleep().unwrap();
    let engine = engine(&server);
    assert_eq!(engine.models().count(), 0);

    let prompt = [4, 5, 6];
    let mut seen = follow(&server, vec![engine], || {
        assert!(server.complete(&prompt, 5).unwrap());
    });
    let seen = seen.remove(0);
    let word = |o: &Observation| match o {
        Observation::ModelFound { .. } => Some("found"),
        Observation::ModelGone { .. } => Some("gone"),
        Observation::PassBegan(_) => Some("pass"),
        Observation::SourceChanged { .. } => Some("changed"),
        _ => None,
    };
    let mut words: Vec<&str> = seen.all.iter().filter_map(word).collect();
    words.dedup();
    // The model is so small that loading it is over before the next check.
    assert_eq!(words, ["found", "pass"]);

    let passes = seen.passes();
    let is_prompt = |begin: &PassBegan| begin.tokens == 3;
    let end = passes.iter().find(|(_, begin, _)| is_prompt(begin));
    let experts = &end.unwrap().2.unwrap().experts;
    assert_eq!(*experts, expected_experts(&made, &prompt));
    assert_same_as_kernel(&session(&seen), &[File::open(&made.file).unwrap()]);
}

/// The engine's allocator can keep the memory of such a small copy after the model is unloaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_reloaded_copy_keeps_its_number() {
    let session = sleep_and_wake("asleep-copy", &["--load-mode", "none"]);
    let no = session.models()[0];
    let tensors = session.model(no).unwrap().tensors();
    let tensors: Vec<Piece> = tensors.map(|(no, _)| Piece::Tensor(no)).collect();
    let facts = session.now(no).unwrap().facts(&tensors);
    // Some of the tensors were repacked during the load.
    let [converted, copied] = [facts.homes.converted, facts.homes.copied].map(|at| at.in_ram_bytes);
    assert!(converted > 0 && copied > 0);
    assert_eq!(converted + copied, facts.size_bytes);
}
