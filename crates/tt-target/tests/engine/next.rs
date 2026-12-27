//! Switching to another engine when the current one is idle or has exited.

use std::{
    fs,
    ops::ControlFlow,
    process::{self, Command},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::Server;
use tt_session::Observation;
use tt_target::{EngineSearch, IdleReason, StopSignal, find_engines};

use crate::{StopOnDrop, model};

/// Returns the engine that replaces the current one within two seconds, which is at least three
/// scans.
fn next_pid(next: &mut EngineSearch, traced: Option<(u32, IdleReason)>) -> Option<u32> {
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_secs(2) {
        match next.poll(traced) {
            Ok((pid, _)) => return Some(pid),
            Err(pause) => thread::sleep(pause),
        }
    }
    None
}

fn send(signal: &str, pid: u32) {
    let sent = Command::new("kill")
        .args([signal, &pid.to_string()])
        .status();
    assert!(sent.unwrap().success());
}

/// An engine can come with several CPU libraries and tries them one by one when it starts. Here it
/// is stopped in the middle of that, so the library with the function that shows the experts is
/// loaded after we have attached.
#[test]
#[ignore = "needs root and the engine"]
fn root_experts_are_reported_if_traced_from_engine_start() {
    let routed = model("from_its_start");
    let name = format!("llama-server-new-{}", process::id());
    let (stop, passes) = (StopSignal::new().unwrap(), Mutex::new(Vec::new()));
    let trace_pages = || {
        let begin = Instant::now();
        let (pid, engine) = loop {
            assert!(begin.elapsed() < Duration::from_secs(10));
            let found = find_engines(Some(&name), &[]).into_iter().next();
            if let Some((pid, Ok(engine))) = found.map(|process| (process.pid, process.engine)) {
                break (pid, engine);
            }
        };
        send("-STOP", pid);
        engine.trace(&stop, |observation| {
            match observation {
                // All probes are attached.
                Observation::Start(_) => send("-CONT", pid),
                Observation::PassEnded(pass) => passes.lock().unwrap().push(pass),
                _ => {}
            }
            ControlFlow::Continue(())
        })
    };
    thread::scope(|scope| {
        let _end = StopOnDrop(&stop);
        let tracing = scope.spawn(trace_pages);
        let server = Server::start_called(&name, &["-m", routed.file.to_str().unwrap()]).unwrap();
        // Wait for the next check for new libraries. The first of these passes are over before
        // their compute graph is read.
        thread::sleep(Duration::from_millis(1200));
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
        thread::sleep(Duration::from_millis(200));
        passes.lock().unwrap().clear();
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        thread::sleep(Duration::from_millis(200));
        stop.trigger();
        tracing.join().unwrap().unwrap();
    });
    let passes = passes.into_inner().unwrap();
    assert!(passes.len() >= 5, "{passes:?}");
    for pass in passes {
        let experts = &pass.experts;
        assert!(
            !experts.is_empty() && experts.iter().all(|used| used.incomplete.is_none()),
            "{pass:?}"
        );
    }
}

#[test]
#[ignore = "needs root and the engine"]
fn root_next_engine_is_a_busy_or_new_one() {
    let routed = model("next");
    let name = format!("llama-server-{}", process::id());
    let start = |options: &[&str]| Server::start_called(&name, options).unwrap();
    let with_model = ["-m", routed.file.to_str().unwrap()];
    let mut next = EngineSearch::new(Some(&name), &[]);
    let _without_model = start(&[]);
    assert_eq!(next_pid(&mut next, None), None, "it has no model");
    let first = start(&with_model);
    assert_eq!(
        next_pid(&mut next, None),
        Some(first.pid()),
        "it has just been started"
    );
    let second = start(&with_model);
    let idle = |server: &Server| Some((server.pid(), IdleReason::Idle));
    let without = |server: &Server| Some((server.pid(), IdleReason::NoModel));
    assert_eq!(next_pid(&mut next, idle(&first)), Some(second.pid()));
    let back = next_pid(&mut next, idle(&second));
    assert_eq!(
        back, None,
        "the first one is new as well, but was started earlier"
    );

    // By now, neither of them is new anymore.
    for traced in [None, idle(&first), without(&first)] {
        assert_eq!(next_pid(&mut next, traced), None, "{traced:?}");
    }
    second.busy_during(|| {
        for traced in [None, idle(&first), without(&first)] {
            assert_eq!(next_pid(&mut next, traced), Some(second.pid()));
        }
        // Its passes aren't traced here, but it uses CPU time.
        for traced in [idle(&second), without(&second)] {
            assert_eq!(next_pid(&mut next, traced), None, "{traced:?}");
        }
        first.busy_during(|| {
            // Give the first engine time to use some CPU time before the next scan.
            thread::sleep(Duration::from_millis(100));
            assert_eq!(next_pid(&mut next, idle(&first)), None);
            // Both are busy from the first scan on.
            thread::sleep(Duration::from_millis(1500));
            assert_eq!(
                next_pid(&mut next, None),
                Some(second.pid()),
                "it was started later"
            );
        });
        // The user selected no other engine than this one.
        let number = first.pid().to_string();
        for which in [None, Some(&*number)] {
            assert_eq!(
                next_pid(&mut EngineSearch::new(which, &[]), idle(&first)),
                None
            );
        }
    });
    // Both have computed since the last scan, but that was too long ago.
    assert_eq!(next_pid(&mut next, None), None, "no engine is busy");
}

/// A server that has unloaded its model loads it again at the next request. Here it is stopped in
/// the middle of that.
#[test]
#[ignore = "needs root and the engine"]
fn root_next_engine_can_be_one_that_reloads_its_model() {
    let routed = model("loads_again");
    let name = format!("llama-server-again-{}", process::id());
    let model = routed.file.to_str().unwrap();
    let server = Server::start_called(&name, &["-m", model, "--sleep-idle-seconds", "1"]).unwrap();
    server.wait_until_asleep().unwrap();
    let next = || next_pid(&mut EngineSearch::new(Some(&name), &[]), None);
    while next().is_some() {}
    let is_open = || {
        let mut files = fs::read_dir(format!("/proc/{}/fd", server.pid())).unwrap();
        files.any(|file| fs::read_link(file.unwrap().path()).is_ok_and(|to| to == routed.file))
    };
    thread::scope(|scope| {
        let request = scope.spawn(|| server.complete(&[1, 2, 3], 1).unwrap());
        let begin = Instant::now();
        loop {
            while !is_open() {
                assert!(begin.elapsed() < Duration::from_secs(10));
            }
            send("-STOP", server.pid());
            thread::sleep(Duration::from_millis(20));
            // While loading, it closes the file and opens it again.
            if is_open() {
                break;
            }
            send("-CONT", server.pid());
        }
        let found = next();
        send("-CONT", server.pid());
        assert_eq!(found, Some(server.pid()));
        assert!(request.join().unwrap());
    });
}
