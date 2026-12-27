//! What the program says when something goes wrong: one line on the error output.

use std::io::{self, ErrorKind, Write};
use std::path::Path;

/// Prints one line. Nobody can be told when that fails.
pub fn say(line: &str) {
    let _ = writeln!(io::stderr(), "{}", plain(line));
}

/// The text without anything that a terminal would obey instead of showing it. Such characters are
/// written out as codes, a line break as well.
pub fn plain(text: &str) -> String {
    let mut plain = String::new();
    for c in text.chars() {
        // These are escaped in source code only.
        if ['"', '\'', '\\'].contains(&c) {
            plain.push(c);
        } else {
            plain.extend(c.escape_debug());
        }
    }
    plain
}

/// A file name in a sentence.
pub fn name(file: &Path) -> String {
    plain(&file.to_string_lossy())
}

/// Why a file could not be opened or read: words that go on after its name and a colon.
pub fn why(error: &io::Error) -> String {
    match error.kind() {
        ErrorKind::NotFound => "there is no such file".into(),
        ErrorKind::PermissionDenied => "you are not allowed to read it".into(),
        ErrorKind::IsADirectory => "it is a directory".into(),
        _ => format!("it cannot be read: {}", reason(error)),
    }
}

/// What the system says about an error.
pub fn reason(error: &io::Error) -> String {
    without_numbers(&error.to_string())
}

/// The standard library puts a number behind what the system says, and it helps nobody.
pub fn without_numbers(text: &str) -> String {
    let mut parts = text.split(" (os error ");
    let mut words = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        words.push_str(part.split_once(')').map_or("", |(_, behind)| behind));
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_cannot_command_the_terminal() {
        assert_eq!(
            plain("a\u{1b}[31m\r\nb\u{202e}\u{9b}"),
            r"a\u{1b}[31m\r\nb\u{202e}\u{9b}"
        );
    }

    #[test]
    fn ordinary_names_stay_as_they_are() {
        for name in ["OLMoE-1B-7B Q4_K_M.gguf", "it's \"mine\" \\o/", "模型 ü"] {
            assert_eq!(plain(name), name);
        }
    }

    #[test]
    fn a_reason_has_no_number_in_it() {
        let why = why(&io::Error::from_raw_os_error(5));
        assert_eq!(why, "it cannot be read: Input/output error");
        for (text, words) in [
            ("a: b (os error 5)", "a: b"),
            ("a (os error 5): b (os error 28), c", "a: b, c"),
            ("a (b)", "a (b)"),
            ("", ""),
        ] {
            assert_eq!(without_numbers(text), words);
        }
    }
}
