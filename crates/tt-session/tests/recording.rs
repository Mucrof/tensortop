//! What is written into a recording can be read again, and a file that is damaged or cut off does no
//! harm.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use tt_model::{Piece, SetNo};
use tt_session::recording::{ReadError, Reader, Writer, from_line, to_line};
use tt_session::{Observation, PassNo, Session};

/// The observations of every recording that was made by hand.
fn recordings() -> Vec<(String, Vec<Observation>)> {
    let made = tt_fixtures::recordings();
    assert!(!made.is_empty(), "there are no recordings to test with");
    made.into_iter()
        .map(|recording| {
            let lines = Reader::new(recording.text.as_bytes()).unwrap();
            let read: Result<Vec<_>, ReadError> = lines.collect();
            let read = read.unwrap_or_else(|why| panic!("{}: {why}", recording.label));
            assert!(!read.is_empty(), "{} holds nothing", recording.label);
            (recording.label, read)
        })
        .collect()
}

#[test]
fn every_observation_survives_a_line() {
    for (label, observations) in recordings() {
        for observation in observations {
            let line = to_line(&observation);
            assert!(!line.contains('\n'), "{label}: {line}");
            // Somebody else's reader finds the same form: an object on one line.
            let value: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert!(value.is_object(), "{label}: {line}");
            assert_eq!(from_line(&line), Ok(Some(observation)), "{label}: {line}");
        }
    }
}

/// A file whose bytes can be looked at while it is written.
#[derive(Clone, Default)]
struct Shared(Arc<Mutex<Vec<u8>>>);

impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_file_that_was_cut_off_is_read_up_to_the_last_flush() {
    let (_, observations) = recordings().swap_remove(0);
    let file = Shared::default();
    let mut writer = Writer::new(file.clone()).unwrap();
    // How many bytes the file had after each observation.
    let mut lengths = Vec::new();
    for observation in &observations {
        writer.write(observation).unwrap();
        writer.flush().unwrap();
        lengths.push(file.0.lock().unwrap().len());
    }
    writer.finish().unwrap();
    let bytes = file.0.lock().unwrap().clone();
    // The first four bytes tell a compressed file from plain text.
    for cut in 4..=bytes.len() {
        let mut reader = Reader::new(&bytes[..cut]).unwrap();
        let read: Result<Vec<_>, ReadError> = reader.by_ref().collect();
        let read = read.unwrap_or_else(|why| panic!("cut at {cut}: {why}"));
        let flushed = lengths.iter().filter(|length| **length <= cut).count();
        assert!(read.len() >= flushed, "cut at {cut}: {} lines", read.len());
        assert_eq!(read, observations[..read.len()], "cut at {cut}");
        assert_eq!(reader.cut_off(), cut < bytes.len(), "cut at {cut}");
    }
}

/// The line with a mistake in one place. It is most often a number, because then the line still has
/// its form and the mistake gets further.
fn damaged(line: &str, next: &mut impl FnMut(usize) -> usize) -> String {
    let is_digit = |at: &usize| line.as_bytes()[*at].is_ascii_digit();
    let is_first = |at: &usize| is_digit(at) && (*at == 0 || !is_digit(&(at - 1)));
    let numbers: Vec<usize> = (0..line.len()).filter(is_first).collect();
    if !numbers.is_empty() && next(4) > 0 {
        let start = numbers[next(numbers.len())];
        let end = (start..line.len()).find(|at| !is_digit(at));
        let powers = [0, 1, 8, 16, 31, 32, 40, 53, 60, 63];
        let number = (1u64 << powers[next(powers.len())]) - u64::from(next(2) == 0);
        return format!(
            "{}{number}{}",
            &line[..start],
            &line[end.unwrap_or(line.len())..]
        );
    }
    let mut bytes = line.as_bytes().to_vec();
    let at = next(bytes.len());
    match next(3) {
        0 => bytes[at] = b' ' + u8::try_from(next(95)).unwrap(),
        1 => _ = bytes.remove(at),
        _ => bytes.truncate(at),
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Asks for everything, now and after two passes.
fn ask(session: &Session) {
    session.engine();
    for no in session.models() {
        let model = session.model(no).unwrap();
        let mut pieces: Vec<Piece> = model.tensors().map(|(no, _)| Piece::Tensor(no)).collect();
        for (set, of) in (0..).zip(model.expert_sets()) {
            pieces.extend((0..of.experts.min(4)).map(|expert| Piece::Expert {
                set: SetNo(set),
                expert,
            }));
        }
        let kept: Vec<PassNo> = session.passes(no).map(|pass| pass.no).collect();
        let some = [kept.first(), kept.get(kept.len() / 2)];
        let after = some
            .into_iter()
            .flatten()
            .map(|pass| session.after(no, *pass));
        for after in after.chain([session.now(no)]).flatten() {
            after.facts(&pieces);
            after.read_afterwards(&pieces);
            after.read_of_no_piece_afterwards();
            after.read_of_no_piece();
            for piece in &pieces {
                after.facts(&[*piece]);
            }
            for run in [after.window(64), after.prompt()] {
                run.uses(&pieces);
                run.working_set(&pieces);
            }
        }
    }
}

/// Every line of every recording comes twice, first with a mistake. None may stop the program or
/// make it take memory for something that is not there.
#[test]
fn a_damaged_recording_does_no_harm() {
    let mut number = 1u64;
    let mut next = |most: usize| {
        number = number
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(number >> 33).unwrap() % most
    };
    let (mut lines, mut read, mut taken) = (0, 0, 0);
    for recording in tt_fixtures::recordings() {
        for _ in 0..6 {
            let mut session = Session::new(1 << 20);
            for line in recording.text.lines() {
                lines += 1;
                if let Ok(Some(observation)) = from_line(&damaged(line, &mut next)) {
                    read += 1;
                    if session.observe(observation).is_ok() {
                        taken += 1;
                        if next(8) == 0 {
                            ask(&session);
                        }
                    }
                }
                if let Ok(Some(observation)) = from_line(line) {
                    // It does not have to fit any more.
                    _ = session.observe(observation);
                }
            }
            ask(&session);
        }
    }
    // Otherwise the mistakes would be of the wrong kind.
    assert!(
        read * 2 > lines && taken * 10 > lines,
        "{lines} {read} {taken}"
    );
}

#[test]
fn a_line_is_read_as_the_form_says() {
    // Lines of the end of a target, and the time that each brings. None for a line of an unknown
    // kind, and an error for one that is wrong.
    let table = [
        (r#"{"ended":7}"#, Ok(Some(7))),
        (
            r#" { "ended" : 7 , "a later key" : [ {"x":-1.5e3} , null ] } "#,
            Ok(Some(7)),
        ),
        (r#"{"a later kind":7}"#, Ok(None)),
        (r#"{"ended":18446744073709551615}"#, Ok(Some(u64::MAX))),
        (r#"{"ended":18446744073709551616}"#, Err(())),
        (r#"{"ended":-7}"#, Err(())),
        (r#"{"ended":7.0}"#, Err(())),
        (r#"{"ended":07}"#, Err(())),
        (r#"{"ended":"7"}"#, Err(())),
        (r#"{"ended":7"#, Err(())),
        (r#"{"ended":7}}"#, Err(())),
        (r#"{}"#, Err(())),
        ("", Err(())),
    ];
    for (line, expected) in table {
        let expected = expected.map(|time| {
            time.map(|at| Observation::TargetGone {
                at: tt_session::Time(at),
            })
        });
        assert_eq!(from_line(line).map_err(|_| ()), expected, "{line}");
    }
    // Every other kind needs all of its keys.
    for line in [
        r#"{"alive":1,"cpu":2,"read":3}"#,
        r#"{"begin":1,"at":0,"list":7,"tokens":1}"#,
    ] {
        assert!(from_line(line).is_err(), "{line}");
    }
}

#[test]
fn a_recording_with_impossible_pages_is_refused() {
    let head = |page: u64| {
        from_line(&format!(
            r#"{{"tensortop":1,"version":"0.1.0","page":{page},"sources":{{}}}}"#
        ))
    };
    for page in [512, 4096, 1 << 30] {
        assert!(head(page).is_ok(), "{page}");
    }
    for page in [0, 4097, 1 << 31, 1 << 63] {
        let why = head(page).unwrap_err().to_string();
        let wanted = format!(
            "the recording says that a page has {page} bytes, and no computer has such pages"
        );
        assert_eq!(why, wanted);
    }
}

/// The lines that the description of the form shows, in their order.
fn examples() -> Vec<String> {
    let description = include_str!("../src/recording.rs");
    let mut lines = Vec::new();
    let (mut shown, mut line) = (false, String::new());
    for text in description
        .lines()
        .filter_map(|text| text.strip_prefix("//!"))
    {
        match text.trim() {
            "```json" => shown = true,
            "```" => shown = false,
            // A long line is broken for the reader.
            part if shown => {
                line.push_str(part);
                if serde_json::from_str::<serde_json::Value>(&line).is_ok() {
                    lines.push(std::mem::take(&mut line));
                }
            }
            _ => {}
        }
    }
    assert_eq!(line, "", "an example is no JSON");
    lines
}

#[test]
fn the_examples_in_the_description_are_right() {
    let mut kinds = std::collections::HashSet::new();
    let mut session = Session::new(1 << 20);
    for line in examples() {
        let observation = match from_line(&line) {
            Ok(Some(observation)) => observation,
            other => panic!("{line}: {other:?}"),
        };
        assert_eq!(
            from_line(&to_line(&observation)),
            Ok(Some(observation.clone())),
            "{line}"
        );
        kinds.insert(std::mem::discriminant(&observation));
        if let Err(why) = session.observe(observation) {
            panic!("{line}: {why}");
        }
    }
    assert_eq!(kinds.len(), 12, "every kind of line has an example");
}
