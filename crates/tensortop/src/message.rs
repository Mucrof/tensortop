//! Messages on stderr.

use std::io::{self, ErrorKind, Write};
use std::path::Path;

/// Prints one line to stderr. Write errors are ignored.
pub fn print_message(line: &str) {
    let _ = writeln!(io::stderr(), "{}", escape(line));
}

/// Escapes control characters, including line breaks, so that untrusted text can't control the
/// terminal.
pub fn escape(text: &str) -> String {
    let mut text_only = String::new();
    for c in text.chars() {
        // `escape_debug` escapes these as well, which only makes sense in source code.
        if ['"', '\'', '\\'].contains(&c) {
            text_only.push(c);
        } else {
            text_only.extend(c.escape_debug());
        }
    }
    text_only
}

/// Escapes a file name for use in a message.
pub fn file_name(file: &Path) -> String {
    escape(&file.to_string_lossy())
}

/// Explains why a file could not be opened or read. Meant to follow the file name and a colon.
pub fn file_error(error: &io::Error) -> String {
    match error.kind() {
        ErrorKind::NotFound => "no such file".into(),
        ErrorKind::PermissionDenied => "permission denied".into(),
        ErrorKind::IsADirectory => "it is a directory".into(),
        _ => system_error(error),
    }
}

/// The error message of the system, without the error number.
pub fn system_error(error: &io::Error) -> String {
    without_error_number(&error.to_string())
}

/// Removes the "(os error 5)" that the standard library appends to system errors.
pub fn without_error_number(text: &str) -> String {
    let mut parts = text.split(" (os error ");
    let mut text = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        text.push_str(part.split_once(')').map_or("", |(_, rest)| rest));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_characters_are_escaped() {
        assert_eq!(
            escape("a\u{1b}[31m\r\nb\u{202e}\u{9b}"),
            r"a\u{1b}[31m\r\nb\u{202e}\u{9b}"
        );
    }

    #[test]
    fn printable_names_are_unchanged() {
        for name in ["OLMoE-1B-7B Q4_K_M.gguf", "it's \"mine\" \\o/", "模型 ü"] {
            assert_eq!(escape(name), name);
        }
    }

    #[test]
    fn error_numbers_are_removed() {
        let reason = file_error(&io::Error::from_raw_os_error(5));
        assert_eq!(reason, "Input/output error");
        for (text, expected) in [
            ("a: b (os error 5)", "a: b"),
            ("a (os error 5): b (os error 28), c", "a: b, c"),
            ("a (b)", "a (b)"),
            ("", ""),
        ] {
            assert_eq!(without_error_number(text), expected);
        }
    }
}
