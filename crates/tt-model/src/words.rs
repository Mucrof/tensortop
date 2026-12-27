//! The words of a model: which text stands behind the number of a token.

use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

use crate::Error;
use crate::header;
use crate::input::{Input, unreadable};
use crate::settings::each;

/// How a file writes the blank at the start of a word, when it writes words as they are.
const BLANK: &str = "\u{2581}";
/// Far more than any model has.
const MOST_WORDS: u64 = 1 << 22;
// ENGINE(llama.cpp b13710): include/llama.h LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_BYTE
const ORDINARY: u32 = 1;
/// A word for a single byte, such as `<0x0A>`.
const ONE_BYTE: u32 = 6;

/// All words of a model. A word can be a part of a letter, so each is a row of bytes.
pub struct Words {
    /// One behind the other.
    bytes: Vec<u8>,
    /// Where each of them ends.
    ends: Vec<usize>,
}

impl Words {
    /// Reads the words from a model file. Of a split model only the first part has them.
    pub fn read(path: &Path) -> Result<Words, Error> {
        let file = File::open(path).map_err(|why| unreadable(&why))?;
        Words::of_file(&file)
    }

    /// The same for a file that is open, whatever became of its path.
    pub fn of_file(mut file: &File) -> Result<Words, Error> {
        // Its header may have been read before.
        file.rewind().map_err(|why| unreadable(&why))?;
        let about = file.metadata().map_err(|why| unreadable(&why))?;
        Written::read(file, about.len())?.words()
    }

    /// None when the model has no such token.
    pub fn get(&self, token: u32) -> Option<&[u8]> {
        let no = usize::try_from(token).ok()?;
        let start = match no.checked_sub(1) {
            Some(before) => *self.ends.get(before)?,
            None => 0,
        };
        self.bytes.get(start..*self.ends.get(no)?)
    }
}

/// The words as they stand in the file.
#[derive(Default)]
struct Written {
    /// The name of the kind of vocabulary.
    kind: String,
    words: Vec<String>,
    /// What each of them is. Empty when the file does not say it.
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
            return Err(Error::new(
                "its words are written in a way that is not known here",
            ));
        }
        if self.words.is_empty() {
            return Err(Error::new("it has no words"));
        }
        let of = |no: usize| self.types.get(no).copied().unwrap_or(ORDINARY);
        let mut ordinary = self
            .words
            .iter()
            .enumerate()
            .filter(|(no, _)| of(*no) == ORDINARY);
        // There are two ways to write a word: as it is, with a sign for a blank, or byte by byte, with
        // a letter for each. That sign is none of these letters.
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

/// The words in the order of their numbers.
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

/// `<0x0A>`
fn one_byte(word: &str) -> Option<u8> {
    let digits = word.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(digits, 16).ok()
}

/// The bytes behind the letters of a word. None when a letter stands for no byte.
fn letters(word: &str) -> Option<Vec<u8>> {
    word.chars().map(letter).collect()
}

/// A byte that is a visible sign in Latin-1 is written as this sign. The others have the letters
/// from U+0100 on, in their order.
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
    fn every_byte_has_a_letter_of_its_own() {
        let mut bytes: Vec<u8> = ('\0'..='\u{200}').filter_map(letter).collect();
        assert_eq!(letters("\u{120}\u{10a}"), Some(vec![b' ', b'\n']));
        bytes.sort_unstable();
        assert_eq!(bytes, (0..=255).collect::<Vec<u8>>());
    }

    #[test]
    fn words_are_written_in_two_ways() {
        // "\u{c4}\u{ae}" are the two bytes of U+012E. The words that are not ordinary stay as they are.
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
    fn a_number_beyond_the_last_word_has_none() {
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
