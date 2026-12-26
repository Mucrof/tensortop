//! Follows a real engine while it computes a model whose experts are known beforehand.

#![allow(clippy::unwrap_used, reason = "a test may stop where it stands")]

mod pages;

use std::{
    fs,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
    time::Duration,
};

use tt_fixtures::{Routed, Server, routed};
use tt_model::{Kind, Model};
use tt_session::{
    ChosenExperts, How, Observation, PassBegan, PassEnded, Reason, Session, WorkList,
};
use tt_target::{Engine, Stop};

fn engine(server: &Server) -> Engine {
    Engine::open(server.pid(), &[]).unwrap()
}

/// What was observed, from the start on.
struct Seen {
    all: Vec<Observation>,
    /// How much of it came before the work of the test.
    before: usize,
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
        let followers: Vec<_> = engines
            .into_iter()
            .zip(&seen)
            .map(|(engine, seen)| {
                let stop = &stop;
                scope.spawn(move || engine.follow(stop, |o| seen.lock().unwrap().push(o)))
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
        stop.now();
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

/// The experts that a pass over these tokens uses in each layer. The last layer is computed only
/// for the token whose score is asked for.
fn expected(model: &Routed, tokens: &[u32]) -> Vec<ChosenExperts> {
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
        assert_eq!(end.experts, expected(&made, &tokens), "pass {i}");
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
        Observation::ModelLoaded { table, .. } => Some(table.clone()),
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
#[test]
#[ignore = "needs root and the engine"]
fn root_survives_an_error_while_it_is_followed() {
    let made = made("error");
    let library = made.file.with_file_name("throw_once.so");
    let built = Command::new("c++")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&library)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/throw_once.cpp"))
        .status();
    assert!(built.unwrap().success());
    // Its own two passes at the start and the ones before the work are fewer.
    let variables = [
        ("LD_PRELOAD", library.to_str().unwrap()),
        ("THROW_AT", "40"),
    ];
    let server = Server::start(&made.file, &[], &variables).unwrap();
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

/// The code of the engine as it lies in its memory, and as it is in the files.
fn code(pid: u32) -> Vec<(PathBuf, bool)> {
    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    let memory = fs::File::open(format!("/proc/{pid}/mem")).unwrap();
    let of_line = |line: &str| {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [place, rights, offset, _, _, path] = parts.as_slice() else {
            return None;
        };
        if !rights.contains('x') || !path.contains("ggml") {
            return None;
        }
        let number = |text: &str| u64::from_str_radix(text, 16).unwrap();
        let (start, end) = place.split_once('-').unwrap();
        let (start, end) = (number(start), number(end));
        let (mut there, mut here) = (
            vec![0; (end - start) as usize],
            vec![0; (end - start) as usize],
        );
        memory.read_exact_at(&mut there, start).unwrap();
        // The last page of the memory goes on behind the end of the file.
        let bytes = fs::File::open(path)
            .unwrap()
            .read_at(&mut here, number(offset))
            .unwrap();
        Some((PathBuf::from(path), there[..bytes] == here[..bytes]))
    };
    maps.lines().filter_map(of_line).collect()
}

#[test]
#[ignore = "needs root and the engine"]
fn root_a_hundred_attachments_leave_its_code_as_it_was() {
    let made = made("hundred");
    let server = Server::start(&made.file, &[], &[]).unwrap();
    let maps = || fs::read_to_string(format!("/proc/{}/maps", server.pid())).unwrap();
    let before = maps();
    let done = Mutex::new(false);
    thread::scope(|scope| {
        let busy = scope.spawn(|| {
            let mut requests = 0;
            while !*done.lock().unwrap() {
                assert!(server.complete(&[1, 2, 3], 100).unwrap());
                requests += 1;
            }
            requests
        });
        for _ in 0..100 {
            let stop = Stop::new().unwrap();
            let end_at_start = |o| {
                if let Observation::Start(_) = o {
                    stop.now();
                }
            };
            engine(&server).follow(&stop, end_at_start).unwrap();
        }
        *done.lock().unwrap() = true;
        assert!(busy.join().unwrap() > 0);
    });
    let code = code(server.pid());
    assert!(
        code.len() >= 2 && code.iter().all(|(_, same)| *same),
        "{code:?}"
    );
    // The kernel keeps one page for the instructions that it had to carry out elsewhere.
    let after = maps();
    let new: Vec<&str> = after
        .lines()
        .filter(|line| line.ends_with("[uprobes]"))
        .collect();
    assert!(new.len() <= 1 && !before.contains("[uprobes]"), "{new:?}");
}
