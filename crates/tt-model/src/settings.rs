//! The settings in the header of a GGUF file: names with a number, a text or a list.

use std::collections::HashMap;
use std::io::{Read, Seek};

use crate::Error;
use crate::error::shown;
use crate::input::Input;

/// One setting of a file, whose value has not been read yet.
pub(crate) struct Setting {
    pub key: String,
    storage: Storage,
    /// How many values it has.
    count: u64,
}

/// The settings that somebody asks for. The others, such as the list of words, are passed over
/// without being kept.
pub(crate) struct Settings(HashMap<String, Value>);

enum Value {
    /// One number, or a list of them.
    Numbers(Vec<u64>),
    Text(String),
    /// Anything else, such as a fraction, and why it cannot be used as a number.
    Other(&'static str),
}

/// How a value is stored, or each value of a list.
#[derive(Clone, Copy)]
enum Storage {
    Whole {
        bytes: u8,
        signed: bool,
    },
    /// A fraction, or a yes or no.
    Other {
        bytes: u8,
    },
    Text,
}

/// More than any name that is kept. Engines allow 63 bytes for the name of a tensor.
pub(crate) const LONGEST_NAME_BYTES: usize = 1024;
/// More than a list with one number for each layer needs: the engine stops at 512 layers.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_LAYERS
const LONGEST_LIST: u64 = 1024;
/// Files have a few dozen settings. One made for it could otherwise keep its reader busy with
/// millions of them.
const MOST: u64 = 1 << 16;
/// Many more than one model has. A file made for it could otherwise state thousands of such lists,
/// which take up to eight times as much memory as room in the file.
const MOST_KEPT: usize = 64;
/// The length of the name, the kind of the value, and a value of one byte.
pub(crate) const LEAST_SETTING_BYTES: u64 = 8 + 4 + 1;

/// Whether anybody asks for this setting. A new question has to be added here.
fn wanted(key: &str) -> bool {
    const KEYS: [&str; 8] = [
        "general.alignment",
        "general.architecture",
        "general.file_type",
        "general.name",
        "general.type",
        "split.no",
        "split.count",
        "split.tensors.count",
    ];
    // These begin with the name of the architecture, which can stand anywhere in the file.
    const ENDINGS: [&str; 2] = [".expert_used_count", ".attention.value_expert_used_count"];
    KEYS.contains(&key) || ENDINGS.iter().any(|ending| key.ends_with(ending))
}

/// Hands over so many settings, one after the other. Each has to be read or skipped.
pub(crate) fn each<R: Read + Seek>(
    input: &mut Input<R>,
    count: u64,
    mut take: impl FnMut(&mut Input<R>, Setting) -> Result<(), Error>,
) -> Result<(), Error> {
    if count > MOST {
        return Err(Error::new(format!(
            "it states {count} settings, which is more than any model needs"
        )));
    }
    (0..count).try_for_each(|_| {
        let key = input.text(LONGEST_NAME_BYTES)?.unwrap_or_default();
        let (storage, count) = read_storage(input, &key)?;
        let setting = Setting {
            key,
            storage,
            count,
        };
        take(input, setting)
    })
}

impl Setting {
    pub(crate) fn skip<R: Read + Seek>(&self, input: &mut Input<R>) -> Result<(), Error> {
        skip(input, self.storage, self.count)
    }

    /// The texts of a list. One that is far too long for a word or a name is empty.
    pub(crate) fn texts<R: Read + Seek>(
        &self,
        input: &mut Input<R>,
        most: u64,
    ) -> Result<Vec<String>, Error> {
        match self.storage {
            Storage::Text if self.count <= most => (0..self.count)
                .map(|_| Ok(input.text(LONGEST_NAME_BYTES)?.unwrap_or_default()))
                .collect(),
            _ => Err(unusable(&self.key, "is no list of words")),
        }
    }

    /// The numbers of a list, as four bytes each, whatever their sign.
    pub(crate) fn numbers<R: Read + Seek>(
        &self,
        input: &mut Input<R>,
        most: u64,
    ) -> Result<Vec<u32>, Error> {
        match self.storage {
            Storage::Whole { bytes: 4, .. } if self.count <= most => {
                (0..self.count).map(|_| input.u32()).collect()
            }
            _ => Err(unusable(&self.key, "is no list of numbers")),
        }
    }

    fn value<R: Read + Seek>(&self, input: &mut Input<R>) -> Result<Value, Error> {
        match self.storage {
            Storage::Whole { bytes, signed } => read_numbers(input, self.count, bytes, signed),
            Storage::Text if self.count == 1 => Ok(Value::Text(
                input.text(LONGEST_NAME_BYTES)?.unwrap_or_default(),
            )),
            _ => {
                self.skip(input)?;
                Ok(Value::Other("is no whole number"))
            }
        }
    }
}

impl Settings {
    pub(crate) fn read<R: Read + Seek>(input: &mut Input<R>, count: u64) -> Result<Self, Error> {
        let mut kept = HashMap::new();
        each(input, count, |input, setting| {
            if !wanted(&setting.key) {
                return setting.skip(input);
            }
            let value = setting.value(input)?;
            if kept.insert(setting.key.clone(), value).is_some() {
                let key = shown(&setting.key);
                return Err(Error::new(format!("it states {key} twice")));
            }
            if kept.len() > MOST_KEPT {
                return Err(Error::new("it has the settings of too many models"));
            }
            Ok(())
        })?;
        Ok(Settings(kept))
    }

    /// Empty when the file does not state it.
    pub(crate) fn numbers(&self, key: &str) -> Result<&[u64], Error> {
        match self.get(key) {
            None => Ok(&[]),
            Some(Value::Numbers(numbers)) => Ok(numbers),
            Some(Value::Text(_)) => Err(unusable(key, "is no whole number")),
            Some(Value::Other(why)) => Err(unusable(key, why)),
        }
    }

    /// None when the file does not state it.
    pub(crate) fn number(&self, key: &str) -> Result<Option<u64>, Error> {
        match self.numbers(key)? {
            [] => Ok(None),
            [number] => Ok(Some(*number)),
            _ => Err(unusable(key, "is a list")),
        }
    }

    /// None when the file does not state it, or when it is empty or far too long.
    pub(crate) fn text(&self, key: &str) -> Result<Option<&str>, Error> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Text(text)) => Ok(Some(text.trim()).filter(|text| !text.is_empty())),
            Some(_) => Err(unusable(key, "is no text")),
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        debug_assert!(wanted(key), "{key} is not kept");
        self.0.get(key)
    }
}

fn unusable(key: &str, why: &str) -> Error {
    Error::new(format!("its setting {} {why}", shown(key)))
}

/// How the values are stored, and how many there are. Fails for a kind that is not known, because
/// nobody knows then where the next setting begins.
// ENGINE(llama.cpp b13710): ggml/include/gguf.h enum gguf_type
fn read_storage<R: Read + Seek>(input: &mut Input<R>, key: &str) -> Result<(Storage, u64), Error> {
    const LIST: u32 = 9;
    let mut number = input.u32()?;
    let is_list = number == LIST;
    if is_list {
        number = input.u32()?;
    }
    let whole = |bytes, signed| Storage::Whole { bytes, signed };
    let (storage, least_bytes) = match number {
        0 => (whole(1, false), 1),
        1 => (whole(1, true), 1),
        2 => (whole(2, false), 2),
        3 => (whole(2, true), 2),
        4 => (whole(4, false), 4),
        5 => (whole(4, true), 4),
        6 => (Storage::Other { bytes: 4 }, 4),
        7 => (Storage::Other { bytes: 1 }, 1),
        // The length of an empty text.
        8 => (Storage::Text, 8),
        // The format has them, but no engine reads them.
        LIST => return Err(unusable(key, "is a list of lists")),
        10 => (whole(8, false), 8),
        11 => (whole(8, true), 8),
        12 => (Storage::Other { bytes: 8 }, 8),
        _ => {
            return Err(unusable(
                key,
                &format!("is of the unknown kind {number}, so nothing behind it can be read"),
            ));
        }
    };
    let count = if is_list {
        input.count(&format!("values of {}", shown(key)), least_bytes)?
    } else {
        1
    };
    Ok((storage, count))
}

/// The numbers, or why nobody can use them. A model can be read without this setting when nobody
/// asks for it.
fn read_numbers<R: Read + Seek>(
    input: &mut Input<R>,
    count: u64,
    bytes: u8,
    signed: bool,
) -> Result<Value, Error> {
    if count > LONGEST_LIST {
        input.skip(count * u64::from(bytes))?;
        return Ok(Value::Other("has more numbers than a model has layers"));
    }
    let mut numbers = Vec::new();
    for _ in 0..count {
        let mut number = [0; 8];
        input.fill(&mut number[..usize::from(bytes)])?;
        numbers.push(u64::from_le_bytes(number));
    }
    let highest_bit = u32::from(bytes) * 8 - 1;
    if signed && numbers.iter().any(|number| number >> highest_bit == 1) {
        return Ok(Value::Other("is negative"));
    }
    Ok(Value::Numbers(numbers))
}

fn skip<R: Read + Seek>(input: &mut Input<R>, storage: Storage, count: u64) -> Result<(), Error> {
    match storage {
        // The count was compared with the rest of the file.
        Storage::Whole { bytes, .. } | Storage::Other { bytes } => {
            input.skip(count * u64::from(bytes))
        }
        Storage::Text => (0..count).try_for_each(|_| {
            let bytes = input.u64()?;
            input.skip(bytes)
        }),
    }
}
