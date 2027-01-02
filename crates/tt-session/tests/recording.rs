//! Tests that recordings can be written and read back, and that damaged or truncated files are
//! handled safely.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod queries;

use std::fs;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use queries::run_queries;
use tt_model::Model;
use tt_session::recording::{ReadError, Reader, VERSION, Writer, from_line, to_line};
use tt_session::{ExpertMask, Observation, Session, Source, SourceState};

/// The observations of all fixture recordings.
fn recordings() -> Vec<(String, Vec<Observation>)> {
    let recordings = tt_fixtures::recordings();
    assert!(!recordings.is_empty(), "there are no fixture recordings");
    recordings
        .into_iter()
        .map(|recording| {
            let lines = Reader::new(recording.text.as_bytes()).unwrap();
            let read: Result<Vec<_>, ReadError> = lines.collect();
            let read = read.unwrap_or_else(|error| panic!("{}: {error}", recording.label));
            assert!(!read.is_empty(), "{} is empty", recording.label);
            (recording.label, read)
        })
        .collect()
}

#[test]
fn observations_round_trip_through_lines() {
    for (label, observations) in recordings() {
        for observation in observations {
            let line = to_line(&observation);
            assert!(!line.contains('\n'), "{label}: {line}");
            // Check with an independent parser that the line is a valid JSON object.
            let value: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert!(value.is_object(), "{label}: {line}");
            assert_eq!(from_line(&line), Ok(Some(observation)), "{label}: {line}");
        }
    }
}

#[test]
fn size_of_a_model_in_a_llamafile_does_not_include_the_program() {
    let line = r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["tiny.gguf",12288,8192]],"tensors":[["output.weight",0,[512],0,8192,2048]]}"#;
    let observation = from_line(line).unwrap().unwrap();
    assert_eq!(to_line(&observation), line);
    let Observation::ModelFound { table, .. } = observation else {
        panic!("{observation:?}");
    };
    assert_eq!(Model::new(table).unwrap().size_bytes(), 4096);
}

/// A file whose content can be inspected while it's being written.
#[derive(Clone, Default)]
struct SharedFile(Arc<Mutex<Vec<u8>>>);

impl Write for SharedFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn truncated_file_is_read_up_to_last_flush() {
    let (_, observations) = recordings().swap_remove(0);
    let file = SharedFile::default();
    let mut writer = Writer::new(file.clone()).unwrap();
    // Size of the file after each observation.
    let mut lengths = Vec::new();
    for observation in &observations {
        writer.write(observation).unwrap();
        writer.flush().unwrap();
        lengths.push(file.0.lock().unwrap().len());
    }
    writer.finish().unwrap();
    let bytes = file.0.lock().unwrap().clone();
    // The first four bytes are needed to recognize a compressed file.
    for cut in 4..=bytes.len() {
        let mut reader = Reader::new(&bytes[..cut]).unwrap();
        let read: Result<Vec<_>, ReadError> = reader.by_ref().collect();
        let read = read.unwrap_or_else(|error| panic!("cut at {cut}: {error}"));
        let flushed = lengths.iter().filter(|length| **length <= cut).count();
        assert!(read.len() >= flushed, "cut at {cut}: {} lines", read.len());
        assert_eq!(read, observations[..read.len()], "cut at {cut}");
        assert_eq!(reader.is_truncated(), cut < bytes.len(), "cut at {cut}");
    }
}

/// Returns the line with an error in it. Usually this is a wrong number, so that the line is still
/// valid JSON and gets past the parser.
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

/// Reads each line of every recording twice, first with an error in it and then without. This must
/// neither cause a panic nor allocate memory for data that doesn't exist.
#[test]
fn damaged_lines_cause_no_panic() {
    let mut number = 1u64;
    let mut next = |max: usize| {
        number = number
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(number >> 33).unwrap() % max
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
                            run_queries(&session);
                        }
                    }
                }
                if let Ok(Some(observation)) = from_line(line) {
                    // Because of the damaged line, this one may no longer be valid.
                    _ = session.observe(observation);
                }
            }
            run_queries(&session);
        }
    }
    // Check that enough errors get past the parser and into the session.
    assert!(
        read * 2 > lines && taken * 10 > lines,
        "{read} of {lines} damaged lines could be parsed, {taken} were accepted"
    );
}

/// Each expert set that the engine looks up has a number, whose bits are the experts that were in the
/// expert cache.
#[test]
fn cached_experts_have_one_entry_per_expert_set() {
    let pass = |cached: &str| {
        let line = format!(r#"{{"pass":1,"ns":1,"experts":[[1,3],[2]]{cached},"rows":[]}}"#);
        let read = from_line(&line).map(Option::unwrap);
        if let Ok(observation) = &read {
            assert_eq!(to_line(observation), line);
        }
        read.map(|observation| match observation {
            Observation::PassEnded(pass) => pass.experts.into_iter().map(|e| e.cached).collect(),
            other => panic!("{other:?}"),
        })
    };
    let mask = |experts: &[u32]| Some(experts.iter().copied().collect::<ExpertMask>());
    assert_eq!(pass(""), Ok(vec![None, None]));
    let one_set = vec![mask(&[0, 1]), None];
    assert_eq!(pass(r#","cached":["3",null]"#), Ok(one_set));
    let empty = vec![mask(&[]), mask(&[1, 3, 4, 10, 67])];
    assert_eq!(pass(r#","cached":["0","8000000000000041a"]"#), Ok(empty));
    for wrong in [
        r#"["3"]"#,
        r#"["3",3]"#,
        r#"["3",nul]"#,
        r#"["3",""]"#,
        r#"["3","g"]"#,
        r#"["3","+3"]"#,
        "null",
    ] {
        let result = pass(&format!(r#","cached":{wrong}"#));
        assert!(result.is_err(), "{wrong}: {result:?}");
    }
}

#[test]
fn from_line_accepts_only_valid_lines() {
    // Each line with its expected result: the time in an `ended` line, `None` for an unknown kind
    // of line, or an error if the line is invalid.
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
            time.map(|at| Observation::TargetExited {
                at: tt_session::Time(at),
            })
        });
        assert_eq!(from_line(line).map_err(|_| ()), expected, "{line}");
    }
    // A line without all of its required keys is invalid.
    for line in [
        r#"{"alive":1,"cpu":2,"read":3}"#,
        r#"{"begin":1,"at":0,"list":7,"tokens":1}"#,
    ] {
        assert!(from_line(line).is_err(), "{line}");
    }
}

/// This list takes 15 MB in a recording, but 400 MB in memory.
#[test]
fn list_that_needs_too_much_memory_is_rejected() {
    let experts = vec!["[]"; 5_000_000].join(",");
    let line = format!(r#"{{"pass":1,"ns":1,"rows":[],"experts":[{experts}]}}"#);
    let error = from_line(&line).unwrap_err().to_string();
    assert!(error.starts_with("too many entries in a list"), "{error}");
}

/// A compressed recording of a few kilobytes can contain a line of 64 MiB that repeats the same value.
/// If skipping a value took much longer than reading it, such a line would block the program.
#[test]
fn values_are_skipped_as_fast_as_they_are_read() {
    const VALUES: usize = 2_000_000;
    // The elapsed time would depend on what else is running.
    let cpu_time = || {
        let times = fs::read_to_string("/proc/thread-self/schedstat").unwrap();
        Duration::from_nanos(times.split(' ').next().unwrap().parse().unwrap())
    };
    let time = |line: String| {
        let before = cpu_time();
        assert!(from_line(&line).is_ok());
        cpu_time() - before
    };
    let numbers = vec!["0"; VALUES].join(",");
    let read = time(format!(
        r#"{{"disk":[{numbers}],"at":0,"model":1,"read":[],"gone":[],"tables":[]}}"#
    ));
    let skipped = time(format!(r#"{{"a later kind":[{numbers}]}}"#));
    let escapes = r"\n".repeat(VALUES);
    let escaped = time(format!(r#"{{"a later kind":"{escapes}"}}"#));
    assert!(
        skipped < 4 * read && escaped < 4 * read,
        "{read:?} for numbers, {skipped:?} if they are skipped, {escaped:?} for escape sequences"
    );
}

#[test]
fn invalid_page_size_is_rejected() {
    let head = |page: u64| {
        from_line(&format!(
            r#"{{"tensortop":1,"version":"0.1.0","page":{page},"sources":{{}}}}"#
        ))
    };
    for page in [512, 4096, 1 << 30] {
        assert!(head(page).is_ok(), "{page}");
    }
    for page in [0, 4097, 1 << 31, 1 << 63] {
        let reason = head(page).unwrap_err().to_string();
        let wanted = format!("invalid page size: {page} bytes");
        assert_eq!(reason, wanted);
    }
}

#[test]
fn earlier_format_versions_are_accepted_and_later_ones_rejected() {
    let head = |version: u64| {
        from_line(&format!(
            r#"{{"tensortop":{version},"version":"0.1.0","page":4096,"sources":{{}}}}"#
        ))
    };
    assert_eq!(VERSION, 4);
    for version in [1, 2, 3, 4] {
        assert!(head(version).is_ok(), "{version}");
    }
    for version in [0, 5] {
        let reason = head(version).unwrap_err().to_string();
        let wanted = format!(
            "the recording has format version {version}, but only versions 1 to 4 are supported"
        );
        assert_eq!(reason, wanted);
    }
}

/// In version 1, the source of the accessed bits has a different name. It was always off.
#[test]
fn version_1_recording_has_no_accessed_source() {
    let mut session = Session::new(1 << 20);
    let start = r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"disk":"working","touched":"off"}}"#;
    session.observe(from_line(start).unwrap().unwrap()).unwrap();
    let state = |source| session.sources().get(&source);
    assert_eq!(state(Source::Disk), Some(&SourceState::Working));
    assert_eq!(state(Source::Accessed), Some(&SourceState::Off));
}

/// Returns the example lines from the documentation of the format, in order.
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
            // Long lines are wrapped in the documentation.
            part if shown => {
                line.push_str(part);
                if serde_json::from_str::<serde_json::Value>(&line).is_ok() {
                    lines.push(std::mem::take(&mut line));
                }
            }
            _ => {}
        }
    }
    assert_eq!(line, "", "an example isn't valid JSON");
    lines
}

#[test]
fn documented_examples_are_valid() {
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
        if let Err(error) = session.observe(observation) {
            panic!("{line}: {error}");
        }
    }
    assert_eq!(kinds.len(), 16, "every kind of line needs an example");
}
