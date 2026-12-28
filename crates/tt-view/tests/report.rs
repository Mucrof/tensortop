//! Compares the text of `tensortop report` with the known answers of the synthetic recordings.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use tt_fixtures::{
    ExpectedPass, ExpectedStats, ExpectedUsage, Part, SyntheticRecording, recordings,
};
use tt_session::Session;
use tt_session::recording::Reader;
use tt_view::report::reports;

fn reports_of(text: &str) -> Vec<String> {
    let mut session = Session::new(64 << 20);
    for observation in Reader::new(text.as_bytes()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
    }
    reports(&session)
}

fn recording(label: &str) -> SyntheticRecording {
    let mut all = recordings().into_iter();
    all.find(|recording| recording.label == label).unwrap()
}

/// Compares a number of the report, which is rounded, with the exact number of bytes.
#[track_caller]
fn assert_rounded(number: &str, unit: &str, expected_bytes: u64, context: &str) {
    let unit = match unit {
        "B" => 1.0,
        "KiB" => 1024.0,
        "MiB" => 1024.0 * 1024.0,
        other => panic!("{other:?} in {context}"),
    };
    let decimals = number.split('.').nth(1).map_or(0, str::len);
    let rounding_error = 0.500_001 / 10_f64.powi(i32::try_from(decimals).unwrap());
    let shown: f64 = number.parse().unwrap();
    let expected = f64::from(u32::try_from(expected_bytes).unwrap()) / unit;
    assert!(
        (shown - expected).abs() <= rounding_error,
        "{number}, but expected {expected} in {context}"
    );
}

/// Undoes the line breaks.
fn unwrapped(report: &str) -> String {
    report.split_whitespace().collect::<Vec<&str>>().join(" ")
}

#[test]
fn reports_fit_into_80_columns() {
    let mut count = 0;
    for recording in recordings() {
        for report in reports_of(&recording.text) {
            let context = format!("{}:\n{report}", recording.label);
            assert!(report.ends_with('\n'), "{context}");
            assert!(!report.ends_with("\n\n"), "{context}");
            assert!(!report.contains("\n\n\n"), "{context}");
            for line in report.lines() {
                assert!(line.chars().count() <= 80, "{line:?} in {context}");
                assert_eq!(line, line.trim_end(), "{context}");
                assert!(line.is_empty() || line.starts_with(' '), "{context}");
            }
            count += 1;
        }
    }
    assert!(count > 10, "{count}");
}

/// Compares the amount in RAM, the disk reads per pass and the first row of the working sets, which
/// contains the median and the maximum of what single passes used. The recordings contain the exact
/// numbers for each pass, except for the longest ones.
#[test]
fn numbers_match_the_expected_answers() {
    let (mut compared, mut compared_disk) = (0, 0);
    for recording in recordings() {
        let mut models: Vec<u32> = Vec::new();
        let generating = recording.passes.iter().filter(|pass| pass.generates);
        for pass in generating {
            if !models.contains(&pass.model) {
                models.push(pass.model);
            }
        }
        models.sort_unstable();
        let reports = reports_of(&recording.text);
        assert_eq!(reports.len(), models.len(), "{}", recording.label);
        for (model, report) in models.into_iter().zip(reports) {
            let context = format!("{}, model {model}:\n{report}", recording.label);
            let of_model = recording.passes.iter().filter(|pass| pass.model == model);
            let passes: Vec<&ExpectedPass> = of_model.filter(|pass| pass.generates).collect();
            let answers = passes.iter().map(|pass| {
                let is_answer = |answer: &&ExpectedStats| {
                    (answer.model, answer.pass) == (model, pass.pass)
                        && answer.part == Part::WholeModel
                };
                recording.answers.iter().find(is_answer)
            });
            let Some(answers) = answers.collect::<Option<Vec<&ExpectedStats>>>() else {
                continue;
            };

            // The state after the last pass, including prompts. GPU memory doesn't count as RAM.
            let of_model = recording.answers.iter().filter(|answer| {
                answer.model == model && answer.pass > 0 && answer.part == Part::WholeModel
            });
            let last = of_model.max_by_key(|answer| answer.pass).unwrap();
            let [file, repacked, copied, _gpu, unknown] = last.locations;
            let in_ram = [file, repacked, copied, unknown].map(|at| at.in_ram_bytes);
            let text = unwrapped(&report);
            let text = text.split(" in RAM ").nth(1).unwrap();
            let words: Vec<&str> = text.trim_start_matches("At least ").split(' ').collect();
            assert_rounded(words[0], words[1], in_ram.iter().sum(), &context);

            let known = passes.iter().zip(&answers).filter_map(|(pass, answer)| {
                let traffic = answer.traffic.filter(|traffic| !traffic.is_partial)?;
                Some(traffic.read_bytes + pass.unattributed_reads?.reread_bytes)
            });
            let reads: Vec<u64> = known.collect();
            let shares_reads = passes.iter().any(|pass| !pass.disk_shared_with.is_empty());
            if !shares_reads && !reads.is_empty() {
                let average = reads.iter().sum::<u64>() / u64::try_from(reads.len()).unwrap();
                let text = unwrapped(&report);
                let text = text.split("from disk ").nth(1).unwrap();
                let text = text.trim_start_matches("At most ");
                let words: Vec<&str> = text.split(' ').take(2).collect();
                match words[..] {
                    ["Nothing.", _] => assert_eq!(average, 0, "{context}"),
                    [number, unit] => assert_rounded(number, unit, average, &context),
                    _ => panic!("{context}"),
                }
                compared_disk += 1;
            }

            let exact = answers.iter().filter_map(|answer| match answer.usage {
                ExpectedUsage::Yes {
                    bytes,
                    at_least: false,
                } => Some(bytes),
                _ => None,
            });
            let mut sizes: Vec<u64> = exact.collect();
            sizes.sort_unstable();
            let row = report.lines().find(|line| line.starts_with("       1 "));
            let Some(largest) = sizes.last() else {
                assert_eq!(row, None, "{context}");
                continue;
            };
            let cells: Vec<&str> = row.unwrap().split_whitespace().collect();
            let unit = &report.split("used, ").nth(1).unwrap()[..3];
            for (cell, expected) in [(1, sizes[sizes.len() / 2]), (4, *largest)] {
                assert_rounded(cells[cell], unit, expected, &context);
                compared += 1;
            }
        }
    }
    let enough = compared > 20 && compared_disk > 8;
    assert!(enough, "{compared} sizes, {compared_disk} disk reads");
}

/// The file has 537 pages, and the passes use experts and a tensor in the last 88 of them. These
/// pages are in two folios of 256 KiB, the second of which has only 25 pages, or in two folios of
/// 2 MiB, which contain the whole file.
#[test]
fn larger_folios_need_more_ram() {
    let report = &reports_of(&recording("units").text)[0];
    let row = report.lines().find(|line| line.starts_with("       1 "));
    let cells: Vec<&str> = row.unwrap().split_whitespace().collect();
    assert_eq!(cells[5..], ["0.35", "0.35", "2.10", "2.10"], "{report}");
}

#[test]
fn missing_results_are_explained() {
    let cases = [
        (
            "states",
            0,
            "1 pass is not included, because its end was not recorded.",
        ),
        (
            "passes",
            0,
            "2 passes are not included, because their end was not recorded.",
        ),
        (
            "reasons",
            0,
            "13 passes are not included, because the recording doesn't contain all of the used \
             experts: they are computed on the GPU, events were lost, root is required,",
        ),
        (
            "example",
            0,
            "Unknown, because the recording doesn't contain all of the used experts: they are \
             computed on the GPU and events were lost.",
        ),
        (
            "example",
            1,
            "The model has no experts, so every pass uses the same 8.0 KiB.",
        ),
        (
            "sleep",
            0,
            "from the mapped file, for example llama.cpp with --no-repack.",
        ),
        (
            "locations",
            0,
            "llama.cpp with --no-repack, --load-mode mmap and --n-gpu-layers 0.",
        ),
        (
            "units",
            0,
            "Unknown. This needs a recording with more than 16 passes that generate text.",
        ),
    ];
    for (label, report, expected) in cases {
        let report = &reports_of(&recording(label).text)[report];
        assert!(unwrapped(report).contains(expected), "{label}:\n{report}");
    }
}

/// If the kernel evicts a page and reads it again during the same pass, both reads count, but only
/// one of them can have been useful.
#[test]
fn pages_that_were_read_twice_count_twice() {
    let text = recording("long").text;
    let read_once = &reports_of(&text)[0];
    assert!(read_once.contains(" 105 B per pass, 105 B of it used."));
    // Pass 10 reads one page. The recording has 78 generating passes.
    let line = text.lines().find(|line| line.starts_with("{\"disk\":[10]"));
    let line = line.unwrap();
    let again = line.replace("\"tables\"", "\"again\":78000,\"tables\"");
    assert_ne!(line, again);
    let report = &reports_of(&text.replace(line, &again))[0];
    let expected = " 1.1 KiB per pass, 105 B of it used.";
    assert!(report.contains(expected), "{report}");
}

#[test]
fn models_without_generated_text_have_no_report() {
    for label in ["waiting", "idle"] {
        assert_eq!(reports_of(&recording(label).text), Vec::<String>::new());
    }
}

#[test]
fn unavailable_sources_are_named_with_the_reason() {
    let recording = recording("long");
    let without_disk: Vec<&str> = recording
        .text
        .lines()
        .filter(|line| !line.starts_with("{\"disk\""))
        .collect();
    let working = "\"disk\":\"working\"";
    let text = without_disk.join("\n");
    assert_eq!(text.matches(working).count(), 1);
    let text = text.replace(working, "\"disk\":{\"why\":\"needs_root\"}");
    let report = &reports_of(&(text + "\n"))[0];
    let expected = "from disk   Unknown: root is required.";
    assert!(report.contains(expected), "{report}");
}
