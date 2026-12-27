//! What the programs send.

use crate::programs::types::{tt_event, tt_kind, tt_numbers, tt_room};

/// One record of a program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Event<'a> {
    /// `CLOCK_MONOTONIC`.
    pub at_ns: u64,
    pub thread: u32,
    /// How many compute calls had begun. At the beginning of a call this is its number.
    pub call: u64,
    /// The stack pointer: on entry to a function, or just after the return from it.
    pub stack: u64,
    /// How many records had found no room by then. Those with numbers are not in it.
    pub lost: u32,
    pub what: What<'a>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum What<'a> {
    /// The engine has entered its compute function. `resets` says how many times a scheduler had
    /// been reset by then, see [`Resets`](crate::Resets). `period` is the first period of page events
    /// that belongs to this call, and `switched` says that the call has ended the one before.
    Begin {
        scheduler: u64,
        list: u64,
        returns_to: u64,
        resets: u32,
        period: u64,
        switched: bool,
    },
    /// It is at an address that a compute call returns to. `period` is the one that runs.
    Back {
        address: u64,
        status: i32,
        period: u64,
    },
    /// It has entered the function that resets a scheduler.
    Reset { scheduler: u64 },
    /// It is about to look up rows: the weights of experts that it has chosen, or, when somebody has
    /// asked for the text, anything else. The words of the text are among that.
    LookUp(Numbers<'a>),
}

/// The numbers of the rows that some tokens need. A look-up for many tokens comes in several of
/// these.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Numbers<'a> {
    /// Which row look-up of its compute call it was, from 1.
    pub look_up: u32,
    /// The tensor record that holds the numbers.
    pub record: u64,
    /// How many one token has, and for how many tokens the whole look-up has numbers. A token has
    /// one for each of its experts, and in every other look-up one alone.
    pub used: u32,
    pub tokens: u32,
    /// The first token that has its numbers here.
    pub first: u32,
    numbers: &'a [[u8; 4]],
}

impl<'a> Numbers<'a> {
    /// So many experts for one token can be followed.
    pub const MOST_USED: usize = tt_room::TT_USED.0 as usize;

    /// For tests: `numbers` holds [`Numbers::MOST_USED`] of them for each token, of which only the
    /// first `used` count.
    pub fn new(
        (look_up, record): (u32, u64),
        (used, tokens, first): (u32, u32, u32),
        numbers: &'a [[u8; 4]],
    ) -> Numbers<'a> {
        Numbers {
            look_up,
            record,
            used,
            tokens,
            first,
            numbers,
        }
    }

    /// Those of each token that is here, in the order in which the engine holds them. Nothing comes
    /// when one token uses more experts than can be followed.
    pub fn of_tokens(&self) -> impl Iterator<Item = impl Iterator<Item = i32> + use<'a>> + use<'a> {
        let used = usize::try_from(self.used).unwrap_or(usize::MAX);
        let tokens = if used <= Self::MOST_USED {
            self.numbers
        } else {
            &[]
        };
        const EACH: usize = Numbers::MOST_USED;
        let numbers =
            move |token: &'a [[u8; 4]; EACH]| token[..used].iter().map(|n| i32::from_le_bytes(*n));
        tokens.as_chunks::<EACH>().0.iter().map(numbers)
    }
}

const _: () = assert!(
    size_of::<tt_event>() == 80,
    "the programs send records of 80 bytes"
);
const _: () = assert!(
    size_of::<tt_numbers>() == 104,
    "and heads of 104 bytes before the experts"
);

/// The value at the start of these bytes.
#[allow(unsafe_code, reason = "the kernel sends plain bytes")]
fn head<T: Plain>(bytes: &[u8]) -> Option<(T, &[u8])> {
    let (head, rest) = bytes.split_at_checked(size_of::<T>())?;
    // SAFETY: there are enough bytes, and every value of them is a T.
    let value = unsafe { std::ptr::read_unaligned(head.as_ptr().cast()) };
    Some((value, rest))
}

/// A type made of whole numbers only, without gaps, so that any bytes are a value of it.
trait Plain {}
impl Plain for tt_event {}
impl Plain for tt_numbers {}

/// Reads one record. A kind that is not known, or a record that is too short, gives nothing.
pub(crate) fn read(bytes: &[u8]) -> Option<Event<'_>> {
    let (e, _) = head::<tt_event>(bytes)?;
    let what = match e.kind {
        tt_kind::TT_BEGIN => {
            let (scheduler, list, returns_to) = (e.sched, e.record, e.address);
            What::Begin {
                scheduler,
                list,
                returns_to,
                resets: e.resets,
                period: e.period,
                switched: e.switched != 0,
            }
        }
        tt_kind::TT_BACK => What::Back {
            address: e.address,
            status: e.status,
            period: e.period,
        },
        tt_kind::TT_RESET => What::Reset { scheduler: e.sched },
        tt_kind::TT_NUMBERS => {
            let (n, rest) = head::<tt_numbers>(bytes)?;
            let numbers = usize::try_from(n.tokens)
                .ok()?
                .checked_mul(Numbers::MOST_USED)?;
            What::LookUp(Numbers {
                look_up: n.look_up,
                record: e.record,
                used: n.n_used,
                tokens: n.n_tokens,
                first: n.first,
                numbers: rest.as_chunks().0.get(..numbers)?,
            })
        }
        _ => return None,
    };
    Some(Event {
        at_ns: e.t_ns,
        thread: e.thread,
        call: e.call,
        stack: e.stack,
        lost: e.lost,
        what,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(record: &[u8]) -> Vec<Vec<i32>> {
        match read(record).unwrap().what {
            What::LookUp(numbers) => numbers.of_tokens().map(Iterator::collect).collect(),
            other => panic!("{other:?}"),
        }
    }

    /// A record as the kernel lays it out: 80 bytes of an event, 24 more of a look-up, the numbers.
    fn record(used: u32, tokens: u32, numbers: &[i32]) -> Vec<u8> {
        let mut bytes = vec![0; 80];
        bytes[56..60].copy_from_slice(&3_u32.to_le_bytes());
        for n in [2, used, 7, 1, tokens, 0] {
            bytes.extend(n.to_le_bytes());
        }
        numbers.iter().for_each(|n| bytes.extend(n.to_le_bytes()));
        bytes
    }

    #[test]
    fn only_the_numbers_that_a_token_uses_count() {
        let mut room = [99; 2 * Numbers::MOST_USED];
        (room[0], room[1]) = (5, 3);
        (room[Numbers::MOST_USED], room[Numbers::MOST_USED + 1]) = (6, 0);
        assert_eq!(numbers(&record(2, 2, &room)), [[5, 3], [6, 0]]);
        // The room behind the last token holds what an older record has left there.
        assert_eq!(numbers(&record(2, 1, &room)), [[5, 3]]);
        assert_eq!(numbers(&record(17, 2, &room)), Vec::<Vec<i32>>::new());
    }

    #[test]
    fn a_record_that_is_too_short_is_none() {
        let whole = record(2, 1, &[0; Numbers::MOST_USED]);
        assert!(read(&whole).is_some());
        for length in 0..whole.len() {
            assert_eq!(read(&whole[..length]), None, "{length} bytes");
        }
    }
}
