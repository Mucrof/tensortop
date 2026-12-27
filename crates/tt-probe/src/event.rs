//! The events that the eBPF programs send.

use crate::programs::types::{tt_event, tt_kind, tt_numbers, tt_room};

/// One event of an eBPF program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Event<'a> {
    /// `CLOCK_MONOTONIC`.
    pub at_ns: u64,
    pub thread: u32,
    /// Number of compute calls so far. In a [`What::Begin`] event, this is the number of the call.
    pub call: u64,
    /// Stack pointer at the function entry, or right after the return.
    pub stack: u64,
    /// Number of events dropped so far because the buffer was full, not counting [`What::LookUp`].
    pub lost: u32,
    pub what: What<'a>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum What<'a> {
    /// The engine has entered the compute function. `resets` is the number of scheduler resets so
    /// far, see [`Resets`](crate::Resets). `period` is the first interval of page events that
    /// belongs to this call, and `switched` is set if the call ended the previous interval.
    Begin {
        scheduler: u64,
        list: u64,
        returns_to: u64,
        resets: u32,
        period: u64,
        switched: bool,
    },
    /// The engine is at the return address of a compute call. `period` is the running interval.
    Back {
        address: u64,
        status: i32,
        period: u64,
    },
    /// The engine has entered the function that resets a scheduler.
    Reset { scheduler: u64 },
    /// The engine is about to run a `GET_ROWS` with the IDs of selected experts. With text enabled,
    /// every other `GET_ROWS` is reported too, including the one with the token IDs.
    LookUp(Numbers<'a>),
}

/// Row indices of a `GET_ROWS` for some of its tokens. An operation with many tokens is split into
/// several events.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Numbers<'a> {
    /// Number of the `GET_ROWS` within its compute call, starting at 1.
    pub look_up: u32,
    /// Address of the `ggml_tensor` with the row indices.
    pub record: u64,
    /// Indices per token, and tokens in the whole operation. There is one index per selected
    /// expert, or exactly one if this isn't about experts.
    pub used: u32,
    pub tokens: u32,
    /// First token in this event.
    pub first: u32,
    numbers: &'a [[u8; 4]],
}

impl<'a> Numbers<'a> {
    /// Maximum number of experts per token that the probe can report.
    pub const MOST_USED: usize = tt_room::TT_USED.0 as usize;

    /// For tests. `numbers` has [`Numbers::MOST_USED`] entries per token, of which the first `used`
    /// are valid.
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

    /// Returns the indices of each token in this event, in the engine's order. Empty if a token
    /// uses more than [`Numbers::MOST_USED`] experts.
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
    "the eBPF programs send events of 80 bytes"
);
const _: () = assert!(
    size_of::<tt_numbers>() == 104,
    "the row indices start at byte 104 of an event"
);

/// Reads a value from the start of `bytes`. Also returns the remaining bytes.
#[allow(unsafe_code, reason = "events are structs in raw bytes")]
fn head<T: Plain>(bytes: &[u8]) -> Option<(T, &[u8])> {
    let (head, rest) = bytes.split_at_checked(size_of::<T>())?;
    // SAFETY: there are enough bytes, and every bit pattern is a valid T.
    let value = unsafe { std::ptr::read_unaligned(head.as_ptr().cast()) };
    Some((value, rest))
}

/// A type that consists of integers without padding, so that every bit pattern is valid.
trait Plain {}
impl Plain for tt_event {}
impl Plain for tt_numbers {}

/// Parses an event. Returns `None` if it is too short or its kind is unknown.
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

    /// Builds an event as the probe sends it: 80 bytes of `tt_event`, 24 more bytes of
    /// `tt_numbers`, and the row indices.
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
    fn unused_slots_and_leftovers_are_ignored() {
        let mut room = [99; 2 * Numbers::MOST_USED];
        (room[0], room[1]) = (5, 3);
        (room[Numbers::MOST_USED], room[Numbers::MOST_USED + 1]) = (6, 0);
        assert_eq!(numbers(&record(2, 2, &room)), [[5, 3], [6, 0]]);
        // The space after the last token contains leftovers of an older event.
        assert_eq!(numbers(&record(2, 1, &room)), [[5, 3]]);
        assert_eq!(numbers(&record(17, 2, &room)), Vec::<Vec<i32>>::new());
    }

    #[test]
    fn truncated_event_returns_none() {
        let whole = record(2, 1, &[0; Numbers::MOST_USED]);
        assert!(read(&whole).is_some());
        for length in 0..whole.len() {
            assert_eq!(read(&whole[..length]), None, "{length} bytes");
        }
    }
}
