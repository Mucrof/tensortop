//! Messages on stderr.

use std::io::{self, ErrorKind, Write};
use std::path::Path;

/// Prints one line to stderr. Write errors are ignored.
pub fn say(line: &str) {
    let _ = writeln!(io::stderr(), "{}", plain(line));
}

/// Escapes control characters, including line breaks, so that untrusted text can't control the
/// terminal.
pub fn plain(text: &str) -> String {
    let mut plain = String::new();
    for c in text.chars() {
        // `escape_debug` escapes these as well, which only makes sense in source code.
        if ['"', '\'', '\\'].contains(&c) {
            plain.push(c);
        } else {
            plain.extend(c.escape_debug());
        }
    }
    plain
}

/// Escapes a file name for use in a message.
pub fn name(file: &Path) -> String {
    plain(&file.to_string_lossy())
}

/// Explains why a file could not be opened or read. Meant to follow the file name and a colon.
pub fn why(error: &io::Error) -> String {
    match error.kind() {
        ErrorKind::NotFound => "no such file".into(),
        ErrorKind::PermissionDenied => "permission denied".into(),
        ErrorKind::IsADirectory => "it is a directory".into(),
        _ => reason(error),
    }
}

/// The error message of the system, without the error number.
pub fn reason(error: &io::Error) -> String {
    without_numbers(&error.to_string())
}

/// Removes the "(os error 5)" that the standard library appends to system errors.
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
    fn control_characters_are_escaped() {
        assert_eq!(
            plain("a\u{1b}[31m\r\nb\u{202e}\u{9b}"),
            r"a\u{1b}[31m\r\nb\u{202e}\u{9b}"
        );
    }

    #[test]
    fn printable_names_are_unchanged() {
        for name in ["OLMoE-1B-7B Q4_K_M.gguf", "it's \"mine\" \\o/", "模型 ü"] {
            assert_eq!(plain(name), name);
        }
    }

    #[test]
    fn error_numbers_are_removed() {
        let why = why(&io::Error::from_raw_os_error(5));
        assert_eq!(why, "Input/output error");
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
