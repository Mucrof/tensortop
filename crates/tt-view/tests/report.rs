//! Compares the text of `tensortop report` with the known answers of the synthetic recordings.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::ops::Range;

use tt_fixtures::{
    ExpectedPass, ExpectedStats, ExpectedUsage, Part, RamBytes, SyntheticRecording, recordings,
};
use tt_model::TensorId;
use tt_session::recording::Reader;
use tt_session::{Location, ModelId, Observation, Reason, Session};
use tt_view::report::reports;

fn session_of(text: &str) -> Session {
    session_with_changes(text, |_| {})
}

/// Plays a recording after changing its observations.
fn session_with_changes(text: &str, mut change: impl FnMut(&mut Observation)) -> Session {
    let mut session = Session::new(64 << 20);
    for observation in Reader::new(text.as_bytes()).unwrap() {
        let mut observation = observation.unwrap();
        change(&mut observation);
        session.observe(observation).unwrap();
    }
    session
}

fn reports_of(text: &str) -> Vec<String> {
    reports(&session_of(text))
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

/// Returns the reports of a recording with the numbers of their models. Only models that have
/// computed a pass have one.
fn reports_by_model(recording: &SyntheticRecording) -> Vec<(u32, String)> {
    let mut models: Vec<u32> = recording.passes.iter().map(|pass| pass.model).collect();
    models.sort_unstable();
    models.dedup();
    let reports = reports_of(&recording.text);
    assert_eq!(reports.len(), models.len(), "{}", recording.label);
    models.into_iter().zip(reports).collect()
}

/// Returns the passes of a model that its report is about, and then the prompts that aren't among
/// them.
fn reported_passes(
    recording: &SyntheticRecording,
    model: u32,
) -> (Vec<&ExpectedPass>, Vec<&ExpectedPass>) {
    let of_model = recording.passes.iter().filter(|pass| pass.model == model);
    let (generating, prompts): (Vec<_>, Vec<_>) = of_model.partition(|pass| pass.generates);
    match generating.is_empty() {
        true => (prompts, generating),
        false => (generating, prompts),
    }
}

/// Returns the state of the whole model after each of these passes. `None` if the recording doesn't
/// contain all of these answers, which is the case for the longest ones.
fn answers_after<'a>(
    recording: &'a SyntheticRecording,
    passes: &[&ExpectedPass],
) -> Option<Vec<&'a ExpectedStats>> {
    let answers = passes.iter().map(|pass| {
        let is_answer = |answer: &&ExpectedStats| {
            (answer.model, answer.pass) == (pass.model, pass.pass)
                && answer.part == Part::WholeModel
        };
        recording.answers.iter().find(is_answer)
    });
    answers.collect()
}

/// Whether the engine only has the tensor in GPU memory. `answer` is about a single tensor.
fn is_only_on_gpu(answer: &ExpectedStats) -> bool {
    let [file, repacked, copied, gpu, unknown] = answer.locations;
    let others = [file, repacked, copied, unknown];
    gpu != RamBytes::default() && others == [RamBytes::default(); 4]
}

/// Returns what a pass used, without tensors that are only on the GPU. `None` if it isn't completely
/// known. `answer` is about the whole model.
fn used_without_gpu(recording: &SyntheticRecording, answer: &ExpectedStats) -> Option<u64> {
    let exactly = |usage: &ExpectedUsage| match usage {
        ExpectedUsage::No => Some(0),
        ExpectedUsage::Yes { bytes, at_least } => (!at_least).then_some(*bytes),
        ExpectedUsage::Unknown(_) => None,
    };
    let of_pass = recording.answers.iter().filter(|other| {
        (other.model, other.pass) == (answer.model, answer.pass)
            && matches!(other.part, Part::Tensor(_))
    });
    let on_gpu = of_pass.filter(|other| is_only_on_gpu(other));
    let on_gpu: u64 = on_gpu.map(|other| exactly(&other.usage).unwrap()).sum();
    Some(exactly(&answer.usage)? - on_gpu)
}

/// Returns what each of these passes read from disk, without those for which that's unknown. `None`
/// if some of them share their disk reads, or if the recording doesn't contain the answers.
fn disk_reads(recording: &SyntheticRecording, passes: &[&ExpectedPass]) -> Option<Vec<u64>> {
    if passes.iter().any(|pass| !pass.disk_shared_with.is_empty()) {
        return None;
    }
    let answers = answers_after(recording, passes)?;
    let known = passes.iter().zip(&answers).filter_map(|(pass, answer)| {
        let traffic = answer.traffic.filter(|traffic| !traffic.is_partial)?;
        Some(traffic.read_bytes + pass.unattributed_reads?.reread_bytes)
    });
    Some(known.collect())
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

/// Compares the amount in RAM and the first row of the working sets, which contains the median and
/// the maximum of what single passes used.
#[test]
fn numbers_match_the_expected_answers() {
    let mut compared = 0;
    for recording in recordings() {
        for (model, report) in reports_by_model(&recording) {
            let context = format!("{}, model {model}:\n{report}", recording.label);
            let (passes, _) = reported_passes(&recording, model);
            let Some(answers) = answers_after(&recording, &passes) else {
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

            let exact = answers
                .iter()
                .filter_map(|answer| used_without_gpu(&recording, answer));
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
    assert!(compared > 20, "{compared}");
}

/// The average doesn't include the prompts, whose disk reads are shown separately.
#[test]
fn disk_reads_match_the_expected_answers() {
    let (mut averages, mut totals) = (0, 0);
    for recording in recordings() {
        for (model, report) in reports_by_model(&recording) {
            let context = format!("{}, model {model}:\n{report}", recording.label);
            let (passes, prompts) = reported_passes(&recording, model);
            let reads = disk_reads(&recording, &passes);
            let prompt_reads = disk_reads(&recording, &prompts);
            let (Some(reads), Some(prompt_reads)) = (reads, prompt_reads) else {
                continue;
            };
            let text = unwrapped(&report);
            let text = text.split(" from disk ").nth(1).unwrap();
            let text = text.split(" location ").next().unwrap();
            let words = |text: &str| -> Vec<String> {
                let text = text.trim_start_matches("At most ");
                text.split(' ').take(3).map(str::to_owned).collect()
            };
            // The recordings contain no prompt with unknown disk reads.
            assert_eq!(prompt_reads.len(), prompts.len(), "{context}");
            let prompt_bytes: u64 = prompt_reads.iter().sum();
            let sentence = text.split("The prompts read ").nth(1).map(words);
            assert_eq!(sentence.is_some(), prompt_bytes > 0, "{context}");
            if let Some(words) = sentence {
                assert_rounded(&words[0], &words[1], prompt_bytes, &context);
                totals += 1;
            }

            if !reads.is_empty() {
                let average = reads.iter().sum::<u64>() / u64::try_from(reads.len()).unwrap();
                let words = words(text);
                match words[0].as_str() {
                    "Nothing" => assert!(average == 0 && prompt_bytes > 0, "{context}"),
                    "Nothing." => assert!(average == 0 && prompt_bytes == 0, "{context}"),
                    number => assert_rounded(number, &words[1], average, &context),
                }
                averages += 1;
            }
        }
    }
    assert!(averages > 8 && totals > 5, "{averages}, {totals}");
}

/// The disk reads of a pass are unknown if it began before tensortop was attached, for example.
#[test]
fn unknown_or_uncertain_disk_reads_of_prompts_are_mentioned() {
    let without_reads_of = |calls: &[u64], label: &str| {
        let text = recording(label).text;
        let is_disk_line = |line: &str| {
            let of_call = |call: &u64| line.starts_with(&format!("{{\"disk\":[{call}]"));
            calls.iter().any(of_call)
        };
        let lines = text.lines().filter(|line| !is_disk_line(line));
        let text: String = lines.map(|line| format!("{line}\n")).collect();
        unwrapped(&reports_of(&text)[0])
    };
    // Call 2 is one of four prompts, which read 92 KiB together. It read 12 KiB.
    let report = without_reads_of(&[2], "passes");
    let expected = " The prompts read at least 80 KiB in total.";
    assert!(report.contains(expected), "{report}");
    // This recording only has one prompt, in two passes.
    let report = without_reads_of(&[1, 2], "asked");
    let expected = " Nothing for generated tokens. It's unknown how much the prompts read.";
    assert!(report.contains(expected), "{report}");
    // Another process may have read a part of it.
    let text = recording("asked").text;
    let text = text.replace("{\"disk\":[1],", "{\"disk\":[1],\"uncertain\":true,");
    let report = unwrapped(&reports_of(&text)[0]);
    let expected = " The prompts read at most 256 B in total.";
    assert!(report.contains(expected), "{report}");
}

/// tensortop doesn't record such numbers, but a damaged file can contain them.
#[test]
fn huge_numbers_cause_no_overflow() {
    for recording in recordings() {
        for key in ["\"rows\":[[0,", "\"count\":", "\"again\":"] {
            let mut parts = recording.text.split(key);
            let mut text = parts.next().unwrap().to_owned();
            for part in parts {
                let rest = part.trim_start_matches(|character: char| character.is_ascii_digit());
                text += &format!("{key}{}{rest}", u64::MAX);
            }
            reports_of(&text);
        }
    }
}

/// Returns the group of a tensor in the table of disk reads. The report derives it from the kind of
/// the tensor instead of its name.
fn group_of(tensor: &str, has_output_matrix: bool) -> &'static str {
    let rules = [
        ("norm", "other"),
        ("gate_inp", "other"),
        ("_exps.", "experts"),
        ("_shexp.", "shared experts"),
        ("attn_", "attention"),
        ("ffn_", "feed-forward"),
        ("output.", "output"),
    ];
    let rule = rules.iter().find(|(part, _)| tensor.contains(part));
    match rule {
        Some((_, group)) => group,
        None if tensor != "token_embd.weight" => "other",
        None if has_output_matrix => "embedding table",
        None => "output",
    }
}

/// The columns of the table of disk reads: how much the passes used outside the GPU, how much they
/// read from disk, and how much of that they used. The second number can be an upper bound, the
/// others can be lower bounds.
type Totals = [(u64, bool); 3];

/// Adds up the known answers for the tensors of each group, and returns them with the number of
/// passes. `None` for a group if there aren't answers for all of its tensors.
fn totals_by_group(
    recording: &SyntheticRecording,
    model: u32,
    tensors: &[String],
) -> (BTreeMap<&'static str, Option<Totals>>, u64) {
    let has_output_matrix = tensors.iter().any(|name| name == "output.weight");
    let (mut groups, mut passes) = (BTreeMap::new(), 0);
    for pass in reported_passes(recording, model).0 {
        let is_known = pass
            .unattributed_reads
            .is_some_and(|reads| !reads.is_partial);
        if !is_known {
            continue;
        }
        passes += 1;
        for name in tensors {
            let totals = groups.entry(group_of(name, has_output_matrix));
            let totals: &mut Option<Totals> = totals.or_insert_with(|| Some(Totals::default()));
            let answer = recording.answers.iter().find(|answer| {
                (answer.model, answer.pass) == (model, pass.pass)
                    && matches!(&answer.part, Part::Tensor(tensor) if tensor == name)
            });
            let answer = answer.and_then(|answer| Some((answer, answer.traffic?)));
            let Some((sums, (answer, read))) = totals.as_mut().zip(answer) else {
                *totals = None;
                continue;
            };
            let used = match &answer.usage {
                _ if is_only_on_gpu(answer) => (0, false),
                ExpectedUsage::No => (0, false),
                ExpectedUsage::Yes { bytes, at_least } => (*bytes, *at_least),
                ExpectedUsage::Unknown(_) => (0, true),
            };
            let used_of_it = (read.used_bytes, read.at_least);
            let read = (read.read_bytes, read.uncertain);
            for (sum, (bytes, is_bound)) in sums.iter_mut().zip([used, read, used_of_it]) {
                sum.0 += bytes;
                sum.1 |= is_bound;
            }
        }
    }
    (groups, passes)
}

#[test]
fn disk_reads_of_each_group_match_the_expected_answers() {
    let mut compared = BTreeMap::new();
    for recording in recordings() {
        // An interval that several passes share would count several times here.
        if recording
            .passes
            .iter()
            .any(|pass| !pass.disk_shared_with.is_empty())
        {
            continue;
        }
        for (model, report) in reports_by_model(&recording) {
            let context = format!("{}, model {model}:\n{report}", recording.label);
            let session = session_of(&recording.text);
            let tensors = session.model(ModelId(model)).unwrap().tensors();
            let tensors: Vec<String> = tensors.map(|(_, tensor)| tensor.name.clone()).collect();
            let (mut groups, passes) = totals_by_group(&recording, model, &tensors);
            for line in report.lines() {
                let line: Vec<char> = line.chars().collect();
                let cell = |columns: Range<usize>| {
                    let cell: String = line.get(columns).unwrap_or_default().iter().collect();
                    cell.trim().to_owned()
                };
                let row = groups.remove_entry(cell(2..19).as_str());
                let Some((group, Some(totals))) = row else {
                    continue;
                };
                let columns = [(19..36, "≥ "), (36..53, "≤ "), (53..66, "≥ ")];
                for ((columns, sign), (total, is_bound)) in columns.into_iter().zip(totals) {
                    let cell = cell(columns);
                    assert_eq!(cell.starts_with(sign), is_bound, "{group} in {context}");
                    let number = cell.trim_start_matches(sign);
                    let (number, unit) = number.split_once(' ').unwrap_or((number, "B"));
                    assert_rounded(number, unit, total / passes, &context);
                }
                *compared.entry(group).or_insert(0) += 1;
            }
            // Groups of which nothing was read have no row.
            let mut missing = groups.into_values().flatten();
            assert!(
                missing.all(|[_, (read_bytes, _), _]| read_bytes == 0),
                "{context}"
            );
        }
    }
    // Every group of the table.
    assert_eq!(compared.len(), 7, "{compared:?}");
}

/// The averages of three passes. The recording has a fourth one, but its disk reads are unknown.
/// Experts of the second pass are missing, and the third one may not have caused the disk reads,
/// which are all from the attention matrix.
#[test]
fn table_of_disk_reads_contains_every_kind_of_tensor() {
    let report = &reports_of(&recording("kinds").text)[0];
    let table = report.split("Disk reads by kind of tensor").nth(1).unwrap();
    let table = table.split("\n\n").nth(2).unwrap();
    let expected = "
                      used by a pass   read from disk   of it used
  embedding table              170 B          1.3 KiB         42 B
  attention                    8 KiB        ≤ 5.3 KiB      5.3 KiB
  feed-forward                 8 KiB          2.7 KiB      2.7 KiB
  shared experts               8 KiB          2.7 KiB      2.7 KiB
  experts                    ≥ 8 KiB          6.7 KiB      ≥ 4 KiB
  output                       8 KiB          2.7 KiB      2.7 KiB
  other                        640 B            213 B        213 B";
    assert_eq!(table, expected.trim_start_matches('\n'), "{report}");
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

/// If a single pass needs 32 KiB and all others 16 KiB, a cache of 24 KiB still helps the others.
#[test]
fn predicted_reads_begin_at_the_median_working_set() {
    let text = recording("long").text;
    let line = text.lines().find(|line| line.starts_with("{\"pass\":2,"));
    let line = line.unwrap();
    let larger = line.replace("[0,4]", "[0,1,2,3,4,5]");
    assert_ne!(line, larger);
    let report = &reports_of(&text.replace(line, &larger))[0];
    let single_passes = "       1     16.1    34 %     32.1 ";
    assert!(report.contains(single_passes), "{report}");
    let is_heading = |line: &&str| line.starts_with("  page cache");
    let mut table = report.lines().skip_while(|line| !is_heading(line));
    let first = table.nth(1).unwrap();
    assert!(first.starts_with("      24 KiB "), "{report}");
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
            "14 passes are not included, because the recording doesn't contain all of the used \
             experts: they are computed on the GPU, events were lost, root is required,",
        ),
        // The experts of some layers are computed on the GPU. They don't matter for the RAM.
        (
            "example",
            0,
            "1 pass is not included, because the recording doesn't contain all of the used \
             experts: events were lost.",
        ),
        (
            "example",
            0,
            "The location of 16 KiB is unknown. The numbers include them as if the engine read \
             them from the file.",
        ),
        (
            "example",
            1,
            "The model has no experts, and every pass used the same 8.0 KiB.",
        ),
        (
            "sleep",
            0,
            "from the mapped file, for example llama.cpp with --no-repack.",
        ),
        (
            "locations",
            0,
            "to one in which the engine reads all tensors that aren't on the GPU from the mapped \
             file, for example llama.cpp with --no-repack and --load-mode mmap.",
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

/// Every pass of the main model uses the same tensors. The draft model uses its encoder when it
/// processes the tokens of the main model, but not when it generates the next one.
#[test]
fn passes_can_differ_without_experts() {
    let [main, draft] = &reports_of(&recording("encoder").text)[..] else {
        panic!("there is one report per model");
    };
    assert!(
        draft.contains(" generated   2 tokens in 2 passes"),
        "{draft}"
    );
    let expected =
        "Disk reads with less RAM The model has no experts, and every pass used the same";
    assert!(unwrapped(main).contains(expected), "{main}");
    let expected = "Disk reads with less RAM Unknown. This needs a recording with more than 16";
    assert!(unwrapped(draft).contains(expected), "{draft}");
}

/// Returns the report about the recording `long` as if the engine had computed the tensors whose
/// names contain one of these texts on a GPU. Each of its passes uses two of eight experts with 4 KiB
/// each, the output matrix with 8 KiB, and a row of the embedding table with 128 B.
fn report_with_gpu(on_gpu: &[&str]) -> String {
    let names = ["token_embd", "ffn_down_exps", "output"];
    let is_on_gpu = |tensor: TensorId| on_gpu.contains(&names[usize::try_from(tensor.0).unwrap()]);
    let session = session_with_changes(&recording("long").text, |observation| match observation {
        Observation::Graph(graph) => {
            let reads = graph.reads.iter_mut();
            let on_gpu = reads.filter(|read| is_on_gpu(read.tensor));
            on_gpu.for_each(|read| read.location = Location::Gpu);
        }
        // tensortop can't see which experts a GPU uses.
        Observation::PassEnded(pass) if on_gpu.contains(&"ffn_down_exps") => {
            pass.experts[0].experts.clear();
            pass.experts[0].incomplete = Some(Reason::ComputedOnGpu);
        }
        _ => {}
    });
    let [report] = &reports(&session)[..] else {
        panic!("the recording has one model");
    };
    report.clone()
}

#[test]
fn tensors_on_the_gpu_are_not_included() {
    // For example with --cpu-moe.
    let report = report_with_gpu(&["output"]);
    let text = unwrapped(&report);
    for expected in [
        " A prompt used up to 29 KiB (71 %) of the part that isn't on the GPU. ",
        " location 40 KiB mapped from the file, 8.0 KiB on the GPU. ",
        " Tensors that are only on the GPU (8 KiB) are not included. The percentages refer to \
         the other 40 KiB. ",
    ] {
        assert!(text.contains(expected), "{report}");
    }
    // The file has 52 KiB, which are in a single folio. So 40 KiB of RAM are only enough with folios
    // of 4 KiB.
    let single_passes =
        "\n       1      8.1    20 %      8.1     52.1     52.1     52.1     52.1\n";
    assert!(report.contains(single_passes), "{report}");
    let last_rows = "
      40 KiB           0      52 KiB      52 KiB
      48 KiB           0      52 KiB      52 KiB
      56 KiB           0           0           0
";
    assert!(report.ends_with(last_rows), "{report}");
}

#[test]
fn disk_reads_without_experts_in_ram_are_the_same_for_every_pass() {
    let report = report_with_gpu(&["ffn_down_exps"]);
    let expected = "Disk reads with less RAM The experts are on the GPU, and every pass used the \
                    same 8.1 KiB.";
    assert!(unwrapped(&report).contains(expected), "{report}");
}

#[test]
fn only_rows_are_read_from_ram_if_everything_else_is_on_the_gpu() {
    let report = report_with_gpu(&["ffn_down_exps", "output"]);
    let expected = " contain data that isn't used. The passes read nothing from RAM except rows of \
                    the embedding table, at most 128 B each. All other tensors that they used are \
                    on the GPU.";
    assert!(unwrapped(&report).ends_with(expected), "{report}");
}

/// "At least 0" would say nothing.
#[test]
fn nothing_is_said_about_prompts_that_only_read_from_the_gpu() {
    let report = report_with_gpu(&["token_embd", "ffn_down_exps", "output"]);
    assert!(report.contains(" prompts     "), "{report}");
    assert!(!report.contains("A prompt used"), "{report}");
}

/// The folios of 2 MiB that contain tensors need more RAM than those of 256 KiB. The largest cache in
/// the table has to hold all of them.
#[test]
fn last_predicted_reads_are_those_of_a_cache_for_the_whole_model() {
    let session = session_with_changes(&recording("long").text, |observation| {
        if let Observation::ModelFound { table, .. } = observation {
            // This tensor is in the middle of the second folio of 2 MiB, and the others are in the
            // first one.
            let last = table.entries.last_mut().unwrap();
            last.offset_bytes = 3 << 20;
            table.files[0].size_bytes = last.offset_bytes + last.size_bytes;
        }
    });
    let report = &reports(&session)[0];
    let last_row: Vec<&str> = report.lines().last().unwrap().split_whitespace().collect();
    // They have 3.02 MiB, and the table has one row for every 0.5 MiB.
    assert_eq!(last_row, ["3.5", "MiB", "0", "0", "0"], "{report}");
}

#[test]
fn experts_in_the_expert_cache_are_mentioned() {
    let session = session_with_changes(&recording("long").text, |observation| {
        if let Observation::Graph(graph) = observation {
            graph.uses_expert_cache = true;
        }
    });
    let report = &reports(&session)[0];
    let expected = " The numbers include all used experts, as if the engine read each of them from \
                    RAM. ";
    assert!(unwrapped(report).contains(expected), "{report}");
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
    // It's unknown which tensor the page belongs to.
    assert!(!read_once.contains("read again"), "{read_once}");
    let row = report.lines().find(|line| line.starts_with("  read again"));
    let cells: Vec<&str> = row.unwrap().split_whitespace().collect();
    assert_eq!(cells, ["read", "again", "1000", "B"], "{report}");
}

/// The report only contains the passes of the main context. Draft passes are a part of them.
#[test]
fn passes_of_another_context_are_mentioned() {
    for (label, passes) in [
        ("contexts", Some("3 passes")),
        ("smaller", Some("2 passes")),
        ("back", Some("67 passes")),
        ("passes", None),
    ] {
        let report = unwrapped(&reports_of(&recording(label).text)[0]);
        let found = report.split_once(" of another llama.cpp context are not included. ");
        let found = found.map(|(before, _)| before.rsplit_once(" left out ").unwrap().1);
        assert_eq!(found, passes, "{report}");
    }
}

#[test]
fn models_without_passes_have_no_report() {
    for label in ["waiting", "idle"] {
        assert_eq!(reports_of(&recording(label).text), Vec::<String>::new());
    }
}

/// An encoder reads the same tensors for each image, and never from the page cache. So its report
/// doesn't contain the tables about disk reads and RAM.
#[test]
fn report_about_an_encoder_contains_its_passes() {
    let text = r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","experts":"working","ram":"working","disk":"working"}}
{"model":1,"at":0,"name":"Encoders","architecture":"clip","experts_used":[],"value_experts_used":[],"files":[["mmproj.gguf",135168]],"tensors":[["v.blk.0.attn_q.weight",0,[128,128],0,4096,65536],["a.blk.0.attn_q.weight",0,[128,128],0,69632,65536]]}
{"list":1,"model":1,"scheduler":1,"reads":[[0,"whole","copied"]],"experts":[],"matched":1}
{"list":2,"model":1,"scheduler":1,"reads":[[1,"whole","copied"]],"experts":[],"matched":1}
{"begin":1,"at":1000,"list":1,"tokens":0,"outputs":0}
{"pass":1,"ns":1500000000,"experts":[],"rows":[]}
{"begin":2,"at":3000000000,"list":1,"tokens":0,"outputs":0}
{"pass":2,"ns":2500000000,"experts":[],"rows":[]}
{"ram":1,"at":6000000000,"pages":[[0,1,32,0]],"copies":[[0,0,65536],[1,0,65536]],"tables":[]}
{"begin":3,"at":9000000000,"list":2,"tokens":0,"outputs":0}
{"pass":3,"ns":40000000,"experts":[],"rows":[]}
"#;
    // The file is also in the page cache, but its folio sizes don't matter for the copies.
    let expected = " Encoders   128 KiB

 recorded    by tensortop 0.1.0
 images      2 passes, 2.0 s on average.
 audio       1 pass, 0.040 s on average.
 location    128 KiB copied to RAM.
 in RAM      128 KiB (100 %) after the last pass.
";
    assert_eq!(reports_of(text), [expected]);
}

/// An engine that only computes embeddings, for example.
#[test]
fn report_without_generated_text_is_about_all_passes() {
    let text = recording("units").text;
    let prompts = text.replace("\"outputs\":1", "\"outputs\":0");
    assert_ne!(text, prompts);
    let mut expected = unwrapped(&reports_of(&text)[0]);
    for (generated, prompt) in [
        (
            "generated 4 tokens in 4 passes, 1,111 tokens/s.",
            "prompts 4 tokens in 4 passes.",
        ),
        ("the passes that generated text", "all passes"),
        ("passes that generate text.", "passes."),
    ] {
        assert!(expected.contains(generated), "{expected}");
        expected = expected.replace(generated, prompt);
    }
    assert_eq!(unwrapped(&reports_of(&prompts)[0]), expected);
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
