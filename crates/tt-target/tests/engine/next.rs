//! Switching to another engine when the current one is idle or has exited.

#![allow(unsafe_code, reason = "std has no API for sending signals")]

use std::{
    fs, io,
    ops::ControlFlow,
    process,
    sync::Mutex,
    thread::{self, ScopedJoinHandle},
    time::{Duration, Instant},
};

use tt_fixtures::Server;
use tt_session::{Observation, PassEnded};
use tt_target::{Engine, EngineSearch, IdleReason, StopSignal, find_engines};

use crate::{StopOnDrop, model};

/// Normally enough time for three scans.
pub const THREE_SCANS: Duration = Duration::from_secs(2);
/// How long to wait for an engine that has to be found. On a busy machine a scan can take half a
/// second, the next one is delayed by 20 times as long, and it can take two of them to notice that
/// an engine is busy.
pub const MAX_WAIT: Duration = Duration::from_secs(60);

/// Returns the engine that replaces the current one, or `None` if there is none within this time.
pub fn next_engine(
    next: &mut EngineSearch,
    traced: Option<(u32, IdleReason)>,
    timeout: Duration,
) -> Option<(u32, Engine)> {
    let begin = Instant::now();
    while begin.elapsed() < timeout {
        match next.poll(traced) {
            Ok(found) => return Some(found),
            Err(pause) => thread::sleep(pause),
        }
    }
    None
}

fn next_pid(
    next: &mut EngineSearch,
    traced: Option<(u32, IdleReason)>,
    timeout: Duration,
) -> Option<u32> {
    next_engine(next, traced, timeout).map(|(pid, _)| pid)
}

#[track_caller]
fn assert_next(
    next: &mut EngineSearch,
    traced: Option<(u32, IdleReason)>,
    expected: Option<&Server>,
) {
    let timeout = if expected.is_some() {
        MAX_WAIT
    } else {
        THREE_SCANS
    };
    let found = next_pid(next, traced, timeout);
    assert_eq!(found, expected.map(Server::pid), "traced: {traced:?}");
}

/// Starts an engine while the search continues, as in the program, and returns it. The search has to
/// find it. On a busy machine, an engine can need more than two seconds to start. If the search only
/// continued after that, the engine wouldn't count as new anymore.
#[track_caller]
fn start_and_find(
    next: &mut EngineSearch,
    traced: Option<(u32, IdleReason)>,
    start: impl FnOnce() -> Server + Send,
) -> Server {
    let (found, server) = thread::scope(|scope| {
        let start = scope.spawn(start);
        (next_pid(next, traced, MAX_WAIT), start.join().unwrap())
    });
    assert_eq!(found, Some(server.pid()), "traced: {traced:?}");
    server
}

/// Starting the program `kill` instead would take longer than the engine needs to load the model.
fn send(signal: i32, pid: u32) {
    // SAFETY: this only passes numbers to the kernel.
    let result = unsafe { libc::kill(pid.try_into().unwrap(), signal) };
    assert_eq!(result, 0, "{}", io::Error::last_os_error());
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
    let has_experts = |pass: &PassEnded| {
        let is_complete = pass.experts.iter().all(|used| used.incomplete.is_none());
        is_complete && !pass.experts.is_empty()
    };
    let trace_pages = || {
        let begin = Instant::now();
        let (pid, engine) = loop {
            assert!(begin.elapsed() < Duration::from_secs(10));
            let found = find_engines(Some(&name), &[]).into_iter().next();
            if let Some((pid, Ok(engine))) = found.map(|process| (process.pid, process.engine)) {
                break (pid, engine);
            }
        };
        send(libc::SIGSTOP, pid);
        engine.trace(&stop, |observation| {
            match observation {
                // All probes are attached.
                Observation::Start(_) => send(libc::SIGCONT, pid),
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
        // The next check for new libraries attaches the probe. There is one every second, and on a
        // busy machine it takes longer.
        let begin = Instant::now();
        while !passes.lock().unwrap().last().is_some_and(has_experts) {
            assert!(begin.elapsed() < Duration::from_secs(20), "no experts");
            assert!(server.complete(&[1, 2, 3], 20).unwrap());
            thread::sleep(Duration::from_millis(200));
        }
        passes.lock().unwrap().clear();
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        thread::sleep(Duration::from_millis(200));
        stop.trigger();
        tracing.join().unwrap().unwrap();
    });
    let passes = passes.into_inner().unwrap();
    assert!(passes.len() >= 5, "{passes:?}");
    for pass in passes {
        assert!(has_experts(&pass), "{pass:?}");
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
    assert_next(&mut next, None, None);
    let idle = |server: &Server| Some((server.pid(), IdleReason::Idle));
    let without = |server: &Server| Some((server.pid(), IdleReason::NoModel));
    let first = start_and_find(&mut next, None, || start(&with_model));
    let second = start_and_find(&mut next, idle(&first), || start(&with_model));
    // The first one is new as well, but was started earlier.
    assert_next(&mut next, idle(&second), None);

    // An engine counts as new if it was started less than two seconds before the last scan. After a
    // pause of more than a second, the end of the pause counts instead of the last scan, so neither
    // of them is new anymore.
    thread::sleep(Duration::from_secs(1));
    for traced in [None, idle(&first), without(&first)] {
        assert_next(&mut next, traced, None);
    }
    second.busy_during(|| {
        for traced in [None, idle(&first), without(&first)] {
            assert_next(&mut next, traced, Some(&second));
        }
        // Its passes aren't traced here, but it uses CPU time.
        for traced in [idle(&second), without(&second)] {
            assert_next(&mut next, traced, None);
        }
        first.busy_during(|| {
            // Give the first engine time to use some CPU time before the next scan.
            thread::sleep(Duration::from_millis(100));
            assert_next(&mut next, idle(&first), None);
            // Both are busy from the first scan on. The second one was started later.
            thread::sleep(Duration::from_millis(1500));
            assert_next(&mut next, None, Some(&second));
        });
        // The user selected no other engine than this one.
        let number = first.pid().to_string();
        for which in [None, Some(&*number)] {
            assert_next(&mut EngineSearch::new(which, &[]), idle(&first), None);
        }
    });
    // An engine without OpenMP polls for new work for some milliseconds after a pass, which also uses
    // CPU time.
    // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute_poll_for_work
    thread::sleep(Duration::from_secs(1));
    // Both have computed since the last scan, but that was too long ago.
    assert_next(&mut next, None, None);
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
    let next = |timeout| next_pid(&mut EngineSearch::new(Some(&name), &[]), None, timeout);
    while next(THREE_SCANS).is_some() {}
    let is_open = || {
        let mut files = fs::read_dir(format!("/proc/{}/fd", server.pid())).unwrap();
        files.any(|file| fs::read_link(file.unwrap().path()).is_ok_and(|to| to == routed.file))
    };
    // Returns false if the server finishes the request before it could be stopped.
    let stop_while_loading = |request: &ScopedJoinHandle<bool>| {
        while !request.is_finished() {
            if !is_open() {
                continue;
            }
            send(libc::SIGSTOP, server.pid());
            thread::sleep(Duration::from_millis(20));
            // While loading, it closes the file and opens it again.
            if is_open() {
                return true;
            }
            send(libc::SIGCONT, server.pid());
        }
        false
    };
    thread::scope(|scope| {
        // Loading only takes a few milliseconds, so many attempts can be necessary on a busy machine.
        let request = (0..30).find_map(|_| {
            server.wait_until_asleep().unwrap();
            let request = scope.spawn(|| server.complete(&[1, 2, 3], 1).unwrap());
            stop_while_loading(&request).then_some(request)
        });
        let request = request.expect("the server should be stopped while it loads the model");
        let found = next(MAX_WAIT);
        send(libc::SIGCONT, server.pid());
        assert_eq!(found, Some(server.pid()));
        assert!(request.join().unwrap());
    });
}
