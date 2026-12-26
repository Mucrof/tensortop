//! What is written into a recording can be read again, and a file that is damaged or cut off does no
//! harm.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use tt_session::Observation;
use tt_session::recording::{ReadError, Reader, Writer, from_line, to_line};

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
