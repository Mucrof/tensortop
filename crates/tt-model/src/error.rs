//! The error type, and formatting of untrusted names for messages.

/// Reason why a model can't be read. The message doesn't contain the file name, so print it after
/// the name.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Error(String);

impl Error {
    pub(crate) fn new(why: impl Into<String>) -> Error {
        Error(why.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Formats a name from a model file for an error message. Control characters are escaped, because
/// the name could contain terminal escape sequences, and very long names are truncated.
pub(crate) fn shown(name: &str) -> String {
    const LONGEST: usize = 80;
    if name.is_empty() {
        return "(unnamed)".to_owned();
    }
    let mut chars = name.chars();
    let mut shown: String = chars
        .by_ref()
        .take(LONGEST)
        .flat_map(char::escape_debug)
        .collect();
    if chars.next().is_some() {
        shown.push_str("...");
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::shown;

    #[test]
    fn shown_escapes_control_characters_and_truncates_long_names() {
        assert_eq!(shown("blk.0.attn_q.weight"), "blk.0.attn_q.weight");
        assert_eq!(shown("a\u{1b}[2Jb\nc"), "a\\u{1b}[2Jb\\nc");
        assert_eq!(shown(""), "(unnamed)");
        assert_eq!(shown(&"x".repeat(81)), format!("{}...", "x".repeat(80)));
    }
}
