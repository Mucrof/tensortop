//! Mutations for recordings. Random changes of bytes rarely produce a line that the reader accepts,
//! and even more rarely lines that refer to each other correctly. So most mutations work on whole
//! lines and on whole JSON values, and new ones are copied from the fixture recordings.

use std::ops::Range;
use std::sync::OnceLock;

use libfuzzer_sys::fuzzer_mutate;

/// Strings that are difficult to print: escape sequences for the terminal, characters that change
/// the direction of the text or combine with the one before, wide ones, and a long word.
const TEXTS: [&str; 9] = [
    r#""""#,
    r#""\u001b[31m\u001b]0;title\u0007""#,
    r#""\r\n\t\u0000""#,
    "\"\u{9b}31m\u{85}\"",
    "\"\u{202e}\u{2066}\u{200f}\"",
    "\"e\u{301}\u{20dd}\u{200d}\u{feff}\"",
    "\"\u{6f22}\u{5b57}\u{1f600}\"",
    r#""\ud83d\ude00""#,
    r#""blk.0.ffn_gate_exps.weight_and_a_name_that_is_far_too_long_for_a_line_of_eighty_characters""#,
];

/// Pseudorandom numbers (SplitMix64).
pub struct Random(pub u64);

impl Random {
    /// Returns a number less than `max`.
    pub fn below(&mut self, max: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((mixed ^ (mixed >> 31)) % max.max(1) as u64) as usize
    }

    fn pick<'a, T>(&mut self, all: &'a [T]) -> Option<&'a T> {
        all.get(self.below(all.len()))
    }
}

/// An entry of a list or an object in a line. Entries of an object include their key.
#[derive(Clone)]
struct Entry {
    range: Range<usize>,
    is_keyed: bool,
}

/// Changes a recording of `size` bytes in place and returns its new size. An empty input becomes one
/// of the fixture recordings, so no seed files are needed.
pub fn mutate(data: &mut [u8], size: usize, max_size: usize, seed: u32) -> usize {
    let mut random = Random(u64::from(seed));
    if size > 0 && random.below(10) == 0 {
        return fuzzer_mutate(data, size, max_size);
    }
    let text = String::from_utf8_lossy(&data[..size]).into_owned();
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    for _ in 0..=random.below(3) {
        if lines.len() < 2 {
            lines = random.pick(fixtures()).cloned().unwrap_or_default();
            continue;
        }
        match random.below(12) {
            0..4 => change_lines(&mut lines, &mut random),
            4 => change_everywhere(&mut lines, &mut random),
            _ => change_line(&mut lines, &mut random),
        }
    }
    // Keep only whole lines, because a truncated one would end the recording.
    let mut text = String::new();
    for line in lines {
        if text.len() + line.len() + 1 > max_size {
            break;
        }
        text.push_str(&line);
        text.push('\n');
    }
    data[..text.len()].copy_from_slice(text.as_bytes());
    text.len()
}

fn fixtures() -> &'static [Vec<String>] {
    static FIXTURES: OnceLock<Vec<Vec<String>>> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        let recordings = tt_fixtures::recordings().into_iter();
        let lines = recordings.map(|recording| recording.text.lines().map(str::to_owned).collect());
        lines.collect()
    })
}

/// Removes, copies, moves or inserts a line.
fn change_lines(lines: &mut Vec<String>, random: &mut Random) {
    let (at, to) = (random.below(lines.len()), random.below(lines.len()));
    match random.below(5) {
        0 => _ = lines.remove(at),
        1 => lines.insert(to, lines[at].clone()),
        2 => lines.swap(at, to),
        3 => {
            let copied = random.pick(fixtures()).and_then(|all| random.pick(all));
            lines.insert(to, copied.cloned().unwrap_or_default());
        }
        _ => lines.truncate(at + 1),
    }
}

/// Replaces a number everywhere in the recording. Some numbers only make sense if they are the same
/// in several places, such as the number of experts in a layer.
fn change_everywhere(lines: &mut [String], random: &mut Random) {
    let line = &lines[random.below(lines.len())];
    let Some(entry) = random.pick(&entries(line)).cloned() else {
        return;
    };
    let old = line[value_range(line, &entry)].to_owned();
    let Some(new) = changed(&old, random).filter(|_| old.parse::<u64>().is_ok()) else {
        return;
    };
    for line in lines {
        for entry in entries(line).iter().rev() {
            let range = value_range(line, entry);
            if line[range.clone()] == old {
                line.replace_range(range, &new);
            }
        }
    }
}

/// Returns the range of a value without its key.
fn value_range(line: &str, entry: &Entry) -> Range<usize> {
    let Range { start, end } = entry.range;
    let key = line[start..end].find("\":").filter(|_| entry.is_keyed);
    start + key.map_or(0, |end| end + 2)..end
}

/// Changes one value in a line.
fn change_line(lines: &mut [String], random: &mut Random) {
    let at = random.below(lines.len());
    let entries = entries(&lines[at]);
    let Some(entry) = random.pick(&entries).cloned() else {
        return;
    };
    let other = match random.below(3) {
        0 => random.pick(fixtures()).and_then(|all| random.pick(all)),
        1 => random.pick(lines),
        _ => lines.get(at),
    };
    let other = other.cloned().unwrap_or_default();
    let mut others = self::entries(&other);
    others.retain(|other| other.is_keyed == entry.is_keyed);
    let other = random
        .pick(&others)
        .map(|entry| &other[entry.range.clone()]);
    let line = &mut lines[at];
    let value = line[entry.range.clone()].to_owned();
    match random.below(6) {
        0 => remove(line, &entry),
        1 => line.insert_str(entry.range.end, &format!(",{value}")),
        2 => line.replace_range(entry.range, other.unwrap_or("0")),
        3 => line.insert_str(entry.range.end, &format!(",{}", other.unwrap_or("0"))),
        _ => {
            let range = value_range(line, &entry);
            if let Some(new) = changed(&line[range.clone()], random) {
                line.replace_range(range, &new);
            }
        }
    }
}

fn remove(line: &mut String, entry: &Entry) {
    let Range { start, end } = entry.range;
    if line[end..].starts_with(',') {
        line.replace_range(start..end + 1, "");
    } else if line[..start].ends_with(',') {
        line.replace_range(start - 1..end, "");
    } else {
        line.replace_range(start..end, "");
    }
}

/// Returns a different number or string. `None` for other values.
fn changed(value: &str, random: &mut Random) -> Option<String> {
    if value.starts_with('"') {
        return random.pick(&TEXTS).map(|text| (*text).to_owned());
    }
    let old: u64 = value.parse().ok()?;
    let power = 1u64 << random.below(64);
    let new = match random.below(9) {
        0 => 0,
        1 => 1,
        2 => old.wrapping_add(1),
        3 => old.wrapping_sub(1),
        4 => old.wrapping_mul(2),
        5 => old / 2,
        6 => power,
        7 => power - 1,
        _ => u64::MAX - random.below(3) as u64,
    };
    Some(new.to_string())
}

/// Returns all entries of the lists and objects in a line. The line may be damaged.
fn entries(line: &str) -> Vec<Entry> {
    let mut entries = Vec::new();
    // The open lists and objects, each with the start of the current entry.
    let mut open: Vec<(usize, bool)> = Vec::new();
    let (mut in_string, mut is_escaped) = (false, false);
    for (at, byte) in line.bytes().enumerate() {
        if in_string {
            in_string = is_escaped || byte != b'"';
            is_escaped = !is_escaped && byte == b'\\';
            continue;
        }
        if matches!(byte, b',' | b']' | b'}')
            && let Some((start, is_keyed)) = open.last_mut()
        {
            if *start < at {
                entries.push(Entry {
                    range: *start..at,
                    is_keyed: *is_keyed,
                });
            }
            *start = at + 1;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => open.push((at + 1, byte == b'{')),
            b']' | b'}' => _ = open.pop(),
            _ => {}
        }
    }
    entries
}
