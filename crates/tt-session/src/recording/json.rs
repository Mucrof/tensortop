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
const MAX_DEPTH: u32 = 32;
/// Maximum amount of memory for the entries of a list. This is enough for a line full of page runs,
/// which are the longest lists in practice. The text of other entries can be much shorter than what
/// they need in memory. For example, `[]` stands for an empty list of experts, which has 80 bytes.
pub(super) const MAX_LIST_BYTES: usize = 160 << 20;

/// Position in the text of a line. Reading a value moves it past that value.
#[derive(Clone, Copy)]
pub(super) struct Json<'a> {
    text: &'a str,
    position: usize,
}

impl<'a> Json<'a> {
    pub(super) fn new(text: &'a str) -> Json<'a> {
        Json { text, position: 0 }
    }

    /// Returns the first key of the object that starts here, without moving the position.
    pub(super) fn first_key(&self) -> Result<Cow<'a, str>, LineError> {
        let mut lookahead = *self;
        lookahead.expect(b'{')?;
        lookahead.string()
    }

    /// Calls `entry` for every key. It has to read the value or skip it.
    pub(super) fn object(
        &mut self,
        mut entry: impl FnMut(&mut Json<'a>, &str) -> Result<(), LineError>,
    ) -> Result<(), LineError> {
        self.expect(b'{')?;
        if self.consume_if(b'}') {
            return Ok(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            entry(self, &key)?;
            if !self.consume_if(b',') {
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
        if self.consume_if(b']') {
            return Ok(list);
        }
        loop {
            if size_of_val(&*list) >= MAX_LIST_BYTES {
                return Err(self.error("too many entries in a list"));
            }
            list.push(entry(self)?);
            if !self.consume_if(b',') {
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
        for (index, number) in numbers.iter_mut().enumerate() {
            if index > 0 {
                self.expect(b',')?;
            }
            *number = self.number()?;
        }
        self.expect(b']')?;
        Ok(numbers)
    }

    pub(super) fn number(&mut self) -> Result<u64, LineError> {
        self.skip_whitespace();
        let rest = &self.text[self.position..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let number = rest[..digits].parse().map_err(|_| {
            self.error(if digits == 0 {
                "expected a number"
            } else {
                "number too large"
            })
        })?;
        if digits > 1 && rest.starts_with('0') {
            return Err(self.error("number with leading zeros"));
        }
        self.position += digits;
        // A fraction or an exponent would change the value of the digits before it.
        if self.rest().starts_with(['.', 'e', 'E']) {
            return Err(self.error("expected an integer"));
        }
        Ok(number)
    }

    /// Reads a number that has to fit into a smaller type.
    pub(super) fn small<T: TryFrom<u64>>(&mut self) -> Result<T, LineError> {
        let before = *self;
        let number = self.number()?;
        T::try_from(number).map_err(|_| before.error("number too large"))
    }

    /// Reads a string that has to be one of a few known words. `known` returns the value of a word.
    pub(super) fn word<T>(
        &mut self,
        known: impl FnOnce(&str) -> Option<T>,
    ) -> Result<T, LineError> {
        let before = *self;
        let word = self.string()?;
        known(&word).ok_or_else(|| before.error("unknown value"))
    }

    pub(super) fn boolean(&mut self) -> Result<bool, LineError> {
        self.skip_whitespace();
        for (word, value) in [("true", true), ("false", false)] {
            if self.rest().starts_with(word) {
                self.position += word.len();
                return Ok(value);
            }
        }
        Err(self.error("expected true or false"))
    }

    pub(super) fn null(&mut self) -> Result<(), LineError> {
        self.skip_whitespace();
        if !self.rest().starts_with("null") {
            return Err(self.error("expected null"));
        }
        self.position += 4;
        Ok(())
    }

    pub(super) fn string(&mut self) -> Result<Cow<'a, str>, LineError> {
        self.expect(b'"')?;
        let mut decoded = String::new();
        loop {
            let rest = self.rest();
            let end = rest
                .find(|c: char| c == '"' || c == '\\' || c < ' ')
                .ok_or_else(|| self.error("unterminated string"))?;
            let plain = &rest[..end];
            self.position += end;
            match self.text.as_bytes()[self.position] {
                b'"' => {
                    self.position += 1;
                    if decoded.is_empty() {
                        return Ok(Cow::Borrowed(plain));
                    }
                    decoded.push_str(plain);
                    return Ok(Cow::Owned(decoded));
                }
                b'\\' => {
                    decoded.push_str(plain);
                    self.position += 1;
                    decoded.push(self.escaped()?);
                }
                _ => return Err(self.error("unescaped control character")),
            }
        }
    }

    /// Reads the part of an escape sequence that follows the backslash.
    fn escaped(&mut self) -> Result<char, LineError> {
        let before = *self;
        let letter = self.rest().chars().next();
        self.position += letter.map_or(0, char::len_utf8);
        match letter {
            Some(same @ ('"' | '\\' | '/')) => Ok(same),
            Some('b') => Ok('\u{8}'),
            Some('f') => Ok('\u{c}'),
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some('u') => {
                let before = *self;
                let wrong = || before.error("invalid unicode escape");
                let first = self.code()?;
                let code = if (0xd800..0xdc00).contains(&first) && self.rest().starts_with("\\u") {
                    // Characters above U+FFFF are written as a surrogate pair.
                    self.position += 2;
                    let second = self.code()?;
                    if !(0xdc00..0xe000).contains(&second) {
                        return Err(wrong());
                    }
                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                } else {
                    first
                };
                char::from_u32(code).ok_or_else(wrong)
            }
            _ => Err(before.error("invalid escape sequence")),
        }
    }

    fn code(&mut self) -> Result<u32, LineError> {
        let digits = self.rest().get(..4);
        let code = digits
            .filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|d| u32::from_str_radix(d, 16).ok())
            .ok_or_else(|| self.error("expected four hex digits"))?;
        self.position += 4;
        Ok(code)
    }

    /// Skips a value of any type.
    pub(super) fn skip(&mut self) -> Result<(), LineError> {
        self.skip_within(MAX_DEPTH)
    }

    fn skip_within(&mut self, levels: u32) -> Result<(), LineError> {
        let Some(inner) = levels.checked_sub(1) else {
            return Err(self.error("too many nested values"));
        };
        match self.peek() {
            Some(b'{') => self.object(|json, _| json.skip_within(inner)),
            Some(b'[') => {
                self.expect(b'[')?;
                if self.consume_if(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_within(inner)?;
                    if !self.consume_if(b',') {
                        return self.expect(b']');
                    }
                }
            }
            Some(b'"') => self.string().map(|_| ()),
            Some(b't' | b'f') => self.boolean().map(|_| ()),
            Some(b'n') if self.rest().starts_with("null") => self.null(),
            _ => self.skip_number(),
        }
    }

    /// Skips any number that is valid in JSON. The format only uses non-negative integers, but
    /// later versions could add keys with other numbers.
    fn skip_number(&mut self) -> Result<(), LineError> {
        let before = *self;
        let wrong = || before.error("expected a value");
        self.consume_if(b'-');
        let zero = self.rest().starts_with('0');
        let digits = self.skip_digits();
        if digits == 0 || (zero && digits > 1) {
            return Err(wrong());
        }
        if self.rest().starts_with('.') {
            self.position += 1;
            if self.skip_digits() == 0 {
                return Err(wrong());
            }
        }
        if self.rest().starts_with(['e', 'E']) {
            self.position += 1;
            if self.rest().starts_with(['+', '-']) {
                self.position += 1;
            }
            if self.skip_digits() == 0 {
                return Err(wrong());
            }
        }
        Ok(())
    }

    fn skip_digits(&mut self) -> usize {
        let digits = self.rest().bytes().take_while(u8::is_ascii_digit).count();
        self.position += digits;
        digits
    }

    /// Fails if anything but whitespace follows.
    pub(super) fn end(&mut self) -> Result<(), LineError> {
        match self.peek() {
            None => Ok(()),
            Some(_) => Err(self.error("expected the end of the line")),
        }
    }

    pub(super) fn begins_with(&mut self, byte: u8) -> bool {
        self.peek() == Some(byte)
    }

    fn rest(&self) -> &'a str {
        &self.text[self.position..]
    }

    fn skip_whitespace(&mut self) {
        let spaces = |b: &u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        self.position += self.rest().bytes().take_while(spaces).count();
    }

    /// Skips whitespace and returns the next byte without consuming it.
    fn peek(&mut self) -> Option<u8> {
        self.skip_whitespace();
        self.text.as_bytes().get(self.position).copied()
    }

    fn consume_if(&mut self, byte: u8) -> bool {
        let there = self.peek() == Some(byte);
        self.position += usize::from(there);
        there
    }

    fn expect(&mut self, byte: u8) -> Result<(), LineError> {
        if self.consume_if(byte) {
            Ok(())
        } else {
            Err(self.error(&format!("expected {}", char::from(byte))))
        }
    }

    /// Creates an error that contains the current position.
    pub(super) fn error(&self, what: &str) -> LineError {
        LineError(format!("{what} at byte {}", self.position + 1))
    }
}
