//! Parses the JSON text of one line from left to right.
//!
//! Values are parsed directly into an observation, without building a tree first. A tree would lose
//! the order of the keys, which matters because the first one determines the kind of the line. It
//! would also need about ten times as much memory as the line, which can contain millions of
//! numbers.

use std::borrow::Cow;

use super::LineError;

/// Maximum nesting depth of lists and objects. Recordings only need a few levels. Without a limit,
/// a malicious file could overflow the stack.
const MOST_LEVELS: u32 = 32;

/// Position in the text of a line. Reading a value moves it past that value.
#[derive(Clone, Copy)]
pub(super) struct Json<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Json<'a> {
    pub(super) fn new(text: &'a str) -> Json<'a> {
        Json { text, at: 0 }
    }

    /// Returns the first key of the object that starts here, without moving the position.
    pub(super) fn first_key(&self) -> Result<Cow<'a, str>, LineError> {
        let mut ahead = *self;
        ahead.expect(b'{')?;
        ahead.string()
    }

    /// Calls `entry` for every key. It has to read the value or skip it.
    pub(super) fn object(
        &mut self,
        mut entry: impl FnMut(&mut Json<'a>, &str) -> Result<(), LineError>,
    ) -> Result<(), LineError> {
        self.expect(b'{')?;
        if self.take(b'}') {
            return Ok(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            entry(self, &key)?;
            if !self.take(b',') {
                return self.expect(b'}');
            }
        }
    }

    pub(super) fn list<T>(
        &mut self,
        mut entry: impl FnMut(&mut Json<'a>) -> Result<T, LineError>,
    ) -> Result<Vec<T>, LineError> {
        let mut list = Vec::new();
        self.expect(b'[')?;
        if self.take(b']') {
            return Ok(list);
        }
        loop {
            list.push(entry(self)?);
            if !self.take(b',') {
                self.expect(b']')?;
                return Ok(list);
            }
        }
    }

    /// Starts a list whose entries have different types. The caller reads them one by one, with
    /// [`Json::comma`] in between and [`Json::close`] after the last one.
    pub(super) fn open(&mut self) -> Result<(), LineError> {
        self.expect(b'[')
    }

    pub(super) fn comma(&mut self) -> Result<(), LineError> {
        self.expect(b',')
    }

    pub(super) fn close(&mut self) -> Result<(), LineError> {
        self.expect(b']')
    }

    /// Reads a list of exactly `N` numbers.
    pub(super) fn numbers<const N: usize>(&mut self) -> Result<[u64; N], LineError> {
        let mut numbers = [0; N];
        self.expect(b'[')?;
        for (place, number) in numbers.iter_mut().enumerate() {
            if place > 0 {
                self.expect(b',')?;
            }
            *number = self.number()?;
        }
        self.expect(b']')?;
        Ok(numbers)
    }

    pub(super) fn number(&mut self) -> Result<u64, LineError> {
        self.pass_spaces();
        let rest = &self.text[self.at..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let number = rest[..digits].parse().map_err(|_| {
            self.wrong(if digits == 0 {
                "expected a number"
            } else {
                "number too large"
            })
        })?;
        if digits > 1 && rest.starts_with('0') {
            return Err(self.wrong("number with leading zeros"));
        }
        self.at += digits;
        // A fraction or an exponent would change the value of the digits before it.
        if self.rest().starts_with(['.', 'e', 'E']) {
            return Err(self.wrong("expected an integer"));
        }
        Ok(number)
    }

    /// Reads a number that has to fit into a smaller type.
    pub(super) fn small<T: TryFrom<u64>>(&mut self) -> Result<T, LineError> {
        let before = *self;
        let number = self.number()?;
        T::try_from(number).map_err(|_| before.wrong("number too large"))
    }

    /// Reads a string that has to be one of a few known words. `known` returns the value of a word.
    pub(super) fn word<T>(
        &mut self,
        known: impl FnOnce(&str) -> Option<T>,
    ) -> Result<T, LineError> {
        let before = *self;
        let word = self.string()?;
        known(&word).ok_or_else(|| before.wrong("unknown value"))
    }

    pub(super) fn boolean(&mut self) -> Result<bool, LineError> {
        self.pass_spaces();
        for (word, value) in [("true", true), ("false", false)] {
            if self.rest().starts_with(word) {
                self.at += word.len();
                return Ok(value);
            }
        }
        Err(self.wrong("expected true or false"))
    }

    pub(super) fn string(&mut self) -> Result<Cow<'a, str>, LineError> {
        self.expect(b'"')?;
        let mut decoded = String::new();
        loop {
            let rest = self.rest();
            let end = rest
                .find(|c: char| c == '"' || c == '\\' || c < ' ')
                .ok_or_else(|| self.wrong("unterminated string"))?;
            let plain = &rest[..end];
            self.at += end;
            match self.text.as_bytes()[self.at] {
                b'"' => {
                    self.at += 1;
                    if decoded.is_empty() {
                        return Ok(Cow::Borrowed(plain));
                    }
                    decoded.push_str(plain);
                    return Ok(Cow::Owned(decoded));
                }
                b'\\' => {
                    decoded.push_str(plain);
                    self.at += 1;
                    decoded.push(self.escaped()?);
                }
                _ => return Err(self.wrong("unescaped control character")),
            }
        }
    }

    /// Reads the part of an escape sequence that follows the backslash.
    fn escaped(&mut self) -> Result<char, LineError> {
        let letter = self.rest().chars().next();
        let wrong = self.wrong("invalid escape sequence");
        self.at += letter.map_or(0, char::len_utf8);
        match letter {
            Some(same @ ('"' | '\\' | '/')) => Ok(same),
            Some('b') => Ok('\u{8}'),
            Some('f') => Ok('\u{c}'),
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some('u') => {
                let wrong = self.wrong("invalid unicode escape");
                let first = self.code()?;
                let code = if (0xd800..0xdc00).contains(&first) && self.rest().starts_with("\\u") {
                    // Characters above U+FFFF are written as a surrogate pair.
                    self.at += 2;
                    let second = self.code()?;
                    if !(0xdc00..0xe000).contains(&second) {
                        return Err(wrong);
                    }
                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                } else {
                    first
                };
                char::from_u32(code).ok_or(wrong)
            }
            _ => Err(wrong),
        }
    }

    fn code(&mut self) -> Result<u32, LineError> {
        let digits = self.rest().get(..4);
        let code = digits
            .filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|d| u32::from_str_radix(d, 16).ok())
            .ok_or_else(|| self.wrong("expected four hex digits"))?;
        self.at += 4;
        Ok(code)
    }

    /// Skips a value of any type.
    pub(super) fn skip(&mut self) -> Result<(), LineError> {
        self.skip_within(MOST_LEVELS)
    }

    fn skip_within(&mut self, levels: u32) -> Result<(), LineError> {
        let Some(inner) = levels.checked_sub(1) else {
            return Err(self.wrong("too many nested values"));
        };
        match self.next() {
            Some(b'{') => self.object(|json, _| json.skip_within(inner)),
            Some(b'[') => {
                self.expect(b'[')?;
                if self.take(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_within(inner)?;
                    if !self.take(b',') {
                        return self.expect(b']');
                    }
                }
            }
            Some(b'"') => self.string().map(|_| ()),
            Some(b't' | b'f') => self.boolean().map(|_| ()),
            Some(b'n') if self.rest().starts_with("null") => {
                self.at += 4;
                Ok(())
            }
            _ => self.skip_number(),
        }
    }

    /// Skips any number that is valid in JSON. The format only uses non-negative integers, but
    /// later versions could add keys with other numbers.
    fn skip_number(&mut self) -> Result<(), LineError> {
        let wrong = self.wrong("expected a value");
        self.take(b'-');
        let zero = self.rest().starts_with('0');
        let digits = self.skip_digits();
        if digits == 0 || (zero && digits > 1) {
            return Err(wrong);
        }
        if self.rest().starts_with('.') {
            self.at += 1;
            if self.skip_digits() == 0 {
                return Err(wrong);
            }
        }
        if self.rest().starts_with(['e', 'E']) {
            self.at += 1;
            if self.rest().starts_with(['+', '-']) {
                self.at += 1;
            }
            if self.skip_digits() == 0 {
                return Err(wrong);
            }
        }
        Ok(())
    }

    fn skip_digits(&mut self) -> usize {
        let digits = self.rest().bytes().take_while(u8::is_ascii_digit).count();
        self.at += digits;
        digits
    }

    /// Fails if anything but whitespace follows.
    pub(super) fn end(&mut self) -> Result<(), LineError> {
        match self.next() {
            None => Ok(()),
            Some(_) => Err(self.wrong("expected the end of the line")),
        }
    }

    pub(super) fn begins_with(&mut self, byte: u8) -> bool {
        self.next() == Some(byte)
    }

    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    fn pass_spaces(&mut self) {
        let spaces = |b: &u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        self.at += self.rest().bytes().take_while(spaces).count();
    }

    /// Skips whitespace and returns the next byte without consuming it.
    fn next(&mut self) -> Option<u8> {
        self.pass_spaces();
        self.text.as_bytes().get(self.at).copied()
    }

    fn take(&mut self, byte: u8) -> bool {
        let there = self.next() == Some(byte);
        self.at += usize::from(there);
        there
    }

    fn expect(&mut self, byte: u8) -> Result<(), LineError> {
        if self.take(byte) {
            Ok(())
        } else {
            Err(self.wrong(&format!("expected {}", char::from(byte))))
        }
    }

    /// Creates an error that contains the current position.
    pub(super) fn wrong(&self, what: &str) -> LineError {
        LineError(format!("{what} at byte {}", self.at + 1))
    }
}
