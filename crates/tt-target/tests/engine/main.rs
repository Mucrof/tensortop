//! Follows a real engine while it computes a model whose experts are known beforehand.

#![allow(clippy::unwrap_used, reason = "a test may stop where it stands")]

mod files;
mod idle;
mod loads;
mod next;
mod pages;

use std::{
    fs, ops::ControlFlow, path::Path, process::Command, sync::Mutex, thread, time::Duration,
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

/// What was observed, from the start on.
struct Seen {
    all: Vec<Observation>,
    /// How much of it came before the work of the test.
    before: usize,
}

/// Ends the following also when the work does not do what a test expects. The test would wait for its
/// threads for ever, and never say what went wrong.
struct EndOfWork<'a>(&'a Stop);

impl Drop for EndOfWork<'_> {
    fn drop(&mut self) {
        self.0.now();
    }
}

/// Follows the engine once for each of `engines` while it works. A few passes go before the work: one
/// of these small models is over in less than a millisecond, and that is not enough to read the
/// first list, nor to see the end of the first pass.
fn follow(server: &Server, engines: Vec<Engine>, work: impl FnOnce()) -> Vec<Seen> {
    let stop = Stop::new().unwrap();
    let seen: Vec<Mutex<Vec<Observation>>> = engines.iter().map(|_| Mutex::default()).collect();
    let count = || {
        seen.iter()
            .map(|seen| seen.lock().unwrap().len())
            .collect::<Vec<usize>>()
    };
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
        // The start is told when everything is attached.
        while count().contains(&0) {
            assert!(
                !followers.iter().any(|f| f.is_finished()),
                "somebody could not follow"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
        thread::sleep(Duration::from_millis(100));
        let before = count();
        work();
        // The end of the last pass is on its way.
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

    /// The passes of the work: the list, the beginning and the end of each.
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

/// A model with six layers, in a directory of this name.
fn made(name: &str) -> Routed {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("routed-{name}"));
    fs::create_dir_all(&dir).unwrap();
    routed(&dir, 6).unwrap()
}

/// Starts the engine with a library that does what this variable says in the middle of every pass.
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

/// The experts that a pass over these tokens uses in each layer. The last layer is computed only
/// for the token whose score is asked for.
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

/// Lets the engine compute a prompt and then `written` tokens, and compares what was observed with
/// what the model has to do.
fn follow_a_known_model(options: &[&str], prompt: usize, written: usize) {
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
        "one for the prompt, and one for each token but the last"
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
        assert_eq!(end.text, None, "nobody has asked for it");
        assert_eq!(end.rows.len(), 1, "pass {i}");
        assert_eq!(end.rows[0].rows, u64::from(begin.tokens), "pass {i}");
        assert_eq!(list.matched, 3 + 6 * 12, "every tensor of the file");
        token = made.next(token);
    }

    // The session believes all of it, and the experts are those that the file calls so.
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

    // A recording says the same again, so a session that is fed with it knows the same after every
    // pass.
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
fn root_every_pass_and_expert_is_seen() {
    follow_a_known_model(&[], 40, 200);
}

/// Another function of the engine multiplies the experts then.
#[test]
#[ignore = "needs root and the engine"]
fn root_experts_that_stay_in_the_file_are_seen() {
    follow_a_known_model(&["--no-repack"], 512, 20);
}

/// A prompt goes in as several passes when it is longer than the engine computes at once.
#[test]
#[ignore = "needs root and the engine"]
fn root_the_words_of_every_pass_are_seen() {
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
    // The experts are seen as ever. A score is asked for at the end of the prompt, and before that the
    // last layer has nothing to compute.
    for (no, (end, tokens)) in came.iter().zip(&passes).enumerate() {
        let layers = if no < 2 { 5 } else { 6 };
        assert_eq!(end.experts, expected_experts(&made, tokens)[..layers]);
    }
}

/// The two do not disturb each other, and one of them does not look at the experts. On a busy machine
/// a list can come too late when a pass is over in a millisecond. Then the pass is reported as lost.
#[test]
#[ignore = "needs root and the engine"]
fn root_two_who_follow_it_see_the_same_passes() {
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
        assert!(lost <= 5, "{lost} of 50 passes are lost");
    }
    let nothing = ChosenExperts {
        seen: Vec::new(),
        missing: Some(Reason::NotAsked),
    };
    for (_, first, first_end) in &passes[0] {
        // Both have counted the calls from the same one on.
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

/// An error that jumps out of a compute call jumps over the probe at its end. The engine catches it
/// and goes on.
/// While the probes are set, a dozen steps fail when the engine is gone. None of them is a fault.
#[test]
#[ignore = "needs root and the engine"]
fn root_an_engine_can_end_at_any_moment() {
    let model = made("ending");
    for wait in (0..12).map(|step| Duration::from_millis(step * 20)) {
        let server = Server::start(&model.file, &[], &[]).unwrap();
        let (engine, stop, mut told) = (engine(&server), Stop::new().unwrap(), Vec::new());
        let followed = thread::scope(|scope| {
            // It computes until it is gone.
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

#[test]
#[ignore = "needs root and the engine"]
fn root_survives_an_error_while_it_is_followed() {
    let made = made("error");
    // Its own two passes at the start and the ones before the work are fewer.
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
fn root_a_hundred_attachments_leave_its_code_as_it_was() {
    let made = made("hundred");
    let server = Server::start(&made.file, &[], &[]).unwrap();
    let maps = || fs::read_to_string(format!("/proc/{}/maps", server.pid())).unwrap();
    let before = maps();
    server.busy_during(|| {
        for _ in 0..100 {
            // The start is enough.
            let tell = |_| ControlFlow::Break(());
            let stop = Stop::new().unwrap();
            engine(&server).follow(&stop, tell).unwrap();
        }
    });
    assert_eq!(server.changed_code().unwrap(), [""; 0]);
    // The kernel keeps one page for the instructions that it had to carry out elsewhere.
    let after = maps();
    let new: Vec<&str> = after
        .lines()
        .filter(|line| line.ends_with("[uprobes]"))
        .collect();
    assert!(new.len() <= 1 && !before.contains("[uprobes]"), "{new:?}");
}
