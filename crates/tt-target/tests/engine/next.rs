//! An engine that is followed from its start on.

use std::{
    ops::ControlFlow,
    process::{self, Command},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::Server;
use tt_session::Observation;
use tt_target::{Stop, find};

use crate::{EndOfWork, made};

fn send(signal: &str, pid: u32) {
    let sent = Command::new("kill")
        .args([signal, &pid.to_string()])
        .status();
    assert!(sent.unwrap().success());
}

/// An engine can bring several libraries for the processor, and tries them when it starts. Here it stands
/// still in the middle of that, and the one that shows the experts comes only later.
#[test]
#[ignore = "needs root and the engine"]
fn root_an_engine_shows_its_experts_also_when_it_is_followed_from_its_start() {
    let made = made("from_its_start");
    let name = format!("llama-server-new-{}", process::id());
    let (stop, passes) = (Stop::new().unwrap(), Mutex::new(Vec::new()));
    let follow = || {
        let begin = Instant::now();
        let (pid, engine) = loop {
            assert!(begin.elapsed() < Duration::from_secs(10));
            let found = find(Some(&name), &[]).into_iter().next();
            if let Some((pid, Ok(engine))) = found.map(|found| (found.pid, found.engine)) {
                break (pid, engine);
            }
        };
        send("-STOP", pid);
        engine.follow(&stop, |observation| {
            match observation {
                // Everything is attached.
                Observation::Start(_) => send("-CONT", pid),
                Observation::PassEnded(pass) => passes.lock().unwrap().push(pass),
                _ => {}
            }
            ControlFlow::Continue(())
        })
    };
    thread::scope(|scope| {
        let _end = EndOfWork(&stop);
        let follower = scope.spawn(follow);
        let server = Server::start_called(&name, &["-m", made.file.to_str().unwrap()]).unwrap();
        // Then everybody has looked again. The first of these passes are over before their list is read.
        thread::sleep(Duration::from_millis(1200));
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
        thread::sleep(Duration::from_millis(200));
        passes.lock().unwrap().clear();
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        thread::sleep(Duration::from_millis(200));
        stop.now();
        follower.join().unwrap().unwrap();
    });
    let passes = passes.into_inner().unwrap();
    assert!(passes.len() >= 5, "{passes:?}");
    for pass in passes {
        let experts = &pass.experts;
        assert!(
            !experts.is_empty() && experts.iter().all(|of| of.missing.is_none()),
            "{pass:?}"
        );
    }
}
