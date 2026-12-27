//! The vocabulary of a model, which maps token IDs to text.

use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

use crate::Error;
use crate::header;
use crate::input::{Input, unreadable};
use crate::settings::each;

/// Stands for a space in vocabularies that store tokens as plain text.
const BLANK: &str = "\u{2581}";
/// Maximum number of tokens, far more than any real vocabulary has.
const MOST_WORDS: u64 = 1 << 22;
// ENGINE(llama.cpp b13710): include/llama.h LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_BYTE
const ORDINARY: u32 = 1;
/// Type of a token that stands for a single byte, such as `<0x0A>`.
const ONE_BYTE: u32 = 6;

/// The vocabulary of a model. Tokens are stored as bytes, because a token can be an incomplete
/// UTF-8 sequence.
pub struct Words {
    /// All tokens, concatenated.
    bytes: Vec<u8>,
    /// End of each token in `bytes`.
    ends: Vec<usize>,
}

impl Words {
    /// Reads the vocabulary from a model file. In a split model, only the first part has it.
    pub fn read(path: &Path) -> Result<Words, Error> {
        let file = File::open(path).map_err(|why| unreadable(&why))?;
        Words::of_file(&file)
    }

    /// Like [`Words::read`], but for a file that is already open. Its path may no longer exist.
    pub fn of_file(mut file: &File) -> Result<Words, Error> {
        // The caller may have read the header already.
        file.rewind().map_err(|why| unreadable(&why))?;
        let about = file.metadata().map_err(|why| unreadable(&why))?;
        Written::read(file, about.len())?.words()
    }

    /// Returns the bytes of a token, or `None` if there is no such token.
    pub fn get(&self, token: u32) -> Option<&[u8]> {
        let no = usize::try_from(token).ok()?;
        let start = match no.checked_sub(1) {
            Some(before) => *self.ends.get(before)?,
            None => 0,
        };
        self.bytes.get(start..*self.ends.get(no)?)
    }
}

/// The vocabulary as stored in the file.
#[derive(Default)]
struct Written {
    /// Type of the tokenizer, such as `gpt2`.
    kind: String,
    words: Vec<String>,
    /// Type of each token. Empty if the file doesn't have the types.
    types: Vec<u32>,
}

impl Written {
    fn read<R: Read + Seek>(from: R, size_bytes: u64) -> Result<Written, Error> {
        let mut input = Input::new(from, size_bytes);
        let settings = header::begin(&mut input)?.settings;
        let mut written = Written::default();
        each(&mut input, settings, |input, setting| {
            match setting.key.as_str() {
                "tokenizer.ggml.model" => written.kind = setting.texts(input, 1)?.concat(),
                "tokenizer.ggml.tokens" => written.words = setting.texts(input, MOST_WORDS)?,
                "tokenizer.ggml.token_type" => {
                    written.types = setting.numbers(input, MOST_WORDS)?
                }
                _ => setting.skip(input)?,
            }
            Ok(())
        })?;
        Ok(written)
    }

    // ENGINE(llama.cpp b13710): src/llama-vocab.cpp llama_vocab::impl::token_to_piece
    fn words(self) -> Result<Words, Error> {
        if self.kind == "rwkv" {
            return Err(Error::new("unsupported vocabulary format"));
        }
        if self.words.is_empty() {
            return Err(Error::new("it has no vocabulary"));
        }
        let of = |no: usize| self.types.get(no).copied().unwrap_or(ORDINARY);
        let mut ordinary = self
            .words
            .iter()
            .enumerate()
            .filter(|(no, _)| of(*no) == ORDINARY);
        // Tokens are stored either as plain text, with `BLANK` for spaces, or with one character
        // per byte (gpt2). `BLANK` isn't one of those characters, so it reveals a vocabulary that
        // is marked as gpt2 but stored as plain text.
        let as_they_are = self.kind != "gpt2" || ordinary.any(|(_, word)| word.contains(BLANK));
        let bytes = |(no, word): (usize, &String)| {
            let bytes = match of(no) {
                ONE_BYTE => one_byte(word).map(|byte| vec![byte]),
                ORDINARY if as_they_are => Some(word.replace(BLANK, " ").into_bytes()),
                ORDINARY => letters(word),
                _ => None,
            };
            bytes.unwrap_or_else(|| word.clone().into_bytes())
        };
        Ok(self.words.iter().enumerate().map(bytes).collect())
    }
}

/// Builds a vocabulary from tokens in the order of their IDs.
impl FromIterator<Vec<u8>> for Words {
    fn from_iter<I: IntoIterator<Item = Vec<u8>>>(words: I) -> Words {
        let (mut bytes, mut ends) = (Vec::new(), Vec::new());
        for word in words {
            bytes.extend(word);
            ends.push(bytes.len());
        }
        Words { bytes, ends }
    }
}

/// Parses a token such as `<0x0A>`.
fn one_byte(word: &str) -> Option<u8> {
    let digits = word.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(digits, 16).ok()
}

/// Decodes a gpt2 token. Returns `None` if one of its characters doesn't stand for a byte.
fn letters(word: &str) -> Option<Vec<u8>> {
    word.chars().map(letter).collect()
}

/// Returns the byte that a character stands for in a gpt2 vocabulary. A byte that is a printable
/// character in Latin-1 is stored as that character. The others are numbered from U+0100.
// ENGINE(llama.cpp b13710): src/unicode.cpp unicode_byte_to_utf8_map
fn letter(letter: char) -> Option<u8> {
    let number = u32::from(letter);
    let low = match number {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => number,
        0x100..=0x120 => number - 0x100,
        0x121..=0x142 => number - 0x121 + 0x7f,
        0x143 => 0xad,
        _ => return None,
    };
    u8::try_from(low).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(kind: &str, words: &[(&str, u32)]) -> Vec<String> {
        let written = Written {
            kind: kind.to_owned(),
            words: words.iter().map(|(word, _)| (*word).to_owned()).collect(),
            types: words.iter().map(|(_, ty)| *ty).collect(),
        };
        let all = written.words().unwrap();
        let text = |no| String::from_utf8_lossy(all.get(no).unwrap()).into_owned();
        (0..u32::try_from(words.len()).unwrap()).map(text).collect()
    }

    #[test]
    fn gpt2_byte_encoding_covers_every_byte_once() {
        let mut bytes: Vec<u8> = ('\0'..='\u{200}').filter_map(letter).collect();
        assert_eq!(letters("\u{120}\u{10a}"), Some(vec![b' ', b'\n']));
        bytes.sort_unstable();
        assert_eq!(bytes, (0..=255).collect::<Vec<u8>>());
    }

    #[test]
    fn tokens_are_decoded_for_byte_level_and_plain_vocabularies() {
        // "\u{c4}\u{ae}" stands for the two UTF-8 bytes of U+012E. Tokens of type 3 (control) and 4
        // (user-defined) are not decoded.
        let by_byte = [
            ("\u{120}the", 1),
            ("\u{c4}\u{ae}", 1),
            ("\u{120}", 4),
            ("<|end|>", 3),
        ];
        assert_eq!(
            words("gpt2", &by_byte),
            [" the", "\u{12e}", "\u{120}", "<|end|>"]
        );
        let as_it_is = [("\u{2581}the", 1), ("\u{e9}", 1), ("<0x0A>", 6), ("<s>", 3)];
        for kind in ["llama", "gpt2", "gemma4"] {
            assert_eq!(
                words(kind, &as_it_is),
                [" the", "\u{e9}", "\n", "<s>"],
                "{kind}"
            );
        }
    }

    #[test]
    fn token_id_out_of_range_returns_none() {
        let written = Written {
            words: vec!["a".to_owned(), String::new()],
            ..Written::default()
        };
        let words = written.words().unwrap();
        let get = |no| words.get(no);
        assert_eq!(
            [get(0), get(1), get(2), get(u32::MAX)],
            [Some(&b"a"[..]), Some(b""), None, None]
        );
    }
}
