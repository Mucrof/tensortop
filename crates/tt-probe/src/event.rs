//! The events that the eBPF programs send.

use crate::programs::types::{tt_event, tt_event_kind, tt_limits, tt_row_lookup};

/// One event of an eBPF program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Event<'a> {
    /// `CLOCK_MONOTONIC`.
    pub at_ns: u64,
    pub thread: u32,
    /// Number of compute calls so far. In a [`EventKind::Begin`] event, this is the number of the
    /// call.
    pub call: u64,
    /// Stack pointer at the function entry, or right after the return.
    pub stack: u64,
    /// Number of events dropped so far because the buffer was full, not counting
    /// [`EventKind::RowLookup`], [`EventKind::Expert`] and [`EventKind::SlotMap`].
    pub lost_events: u32,
    /// Number of lookups of expert IDs so far with a dropped event, plus the dropped
    /// [`EventKind::Expert`] and [`EventKind::SlotMap`] events.
    pub lost_lookups: u32,
    pub kind: EventKind<'a>,
}

/// A `ggml_backend_sched` of the engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Scheduler {
    pub address: u64,
    /// Address of the first `ggml_backend` that it uses. 0 if unknown.
    pub first_backend: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EventKind<'a> {
    /// The engine has entered the compute function. `resets` is the number of scheduler resets so
    /// far, see [`ResetCounter`](crate::ResetCounter). `interval` is the first interval of page
    /// events that belongs to this call, and `ended_interval` is set if the call ended the previous
    /// interval.
    Begin {
        scheduler: Scheduler,
        graph: u64,
        returns_to: u64,
        resets: u32,
        interval: u64,
        ended_interval: bool,
    },
    /// The engine is at the return address of a compute call or a [`EventKind::Wait`]. `interval` is
    /// the running interval of page events.
    Return {
        address: u64,
        status: i32,
        interval: u64,
    },
    /// The engine has entered the function that resets a scheduler.
    Reset { scheduler: Scheduler },
    /// The engine starts to wait until the GPU has finished all work of this scheduler. Not sent if
    /// the scheduler only uses the CPU.
    Wait {
        scheduler: Scheduler,
        returns_to: u64,
    },
    /// The engine is about to run a `GET_ROWS` with the IDs of selected experts, or to compute
    /// experts that a GPU has selected. With text enabled, every other `GET_ROWS` is reported too,
    /// including the one with the token IDs.
    RowLookup(RowIds<'a>),
    /// ik_llama.cpp is about to multiply the matrix of an expert with the inputs that have chosen
    /// this expert. Every compute thread can send this.
    Expert { matrix: u64, inputs: u32 },
    /// The engine is about to look up the chosen experts of a layer in its expert cache. It hasn't
    /// uploaded the missing ones yet.
    SlotMap(SlotMap<'a>),
}

/// The slot of each expert of a layer in the expert cache. The number of an expert that isn't in the
/// cache is at least as high as the number of slots.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SlotMap<'a> {
    /// Address of the `ggml_tensor` in the compute graph that gets a copy of these numbers.
    pub copy: u64,
    /// Whether the CPU may compute some of the experts that aren't in the cache
    /// (`--moe-cache-cpu-share`). Their numbers are also at least as high as the number of slots.
    pub has_cpu_share: bool,
    slots: &'a [[u8; 4]],
}

impl<'a> SlotMap<'a> {
    /// For tests.
    pub fn new(copy: u64, has_cpu_share: bool, slots: &'a [[u8; 4]]) -> SlotMap<'a> {
        SlotMap {
            copy,
            has_cpu_share,
            slots,
        }
    }

    /// Returns the slot of each expert. Empty if the engine's memory couldn't be read.
    pub fn slots(&self) -> impl ExactSizeIterator<Item = i32> + use<'a> {
        self.slots.iter().map(|slot| i32::from_le_bytes(*slot))
    }
}

/// Row indices of a `GET_ROWS` for some of its tokens, or the IDs of their experts or LoRA adapters. An
/// operation with many tokens is split into several events.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowIds<'a> {
    /// Number within the compute call, starting at 1.
    pub lookup: u32,
    /// Address of the `ggml_tensor` with these numbers.
    pub tensor: u64,
    /// Indices per token, and tokens in the whole operation. There is one index per selected
    /// expert, or exactly one if this isn't about experts.
    pub ids_per_token: u32,
    pub tokens: u32,
    /// First token in this event.
    pub first_token: u32,
    ids: &'a [[u8; 4]],
}

impl<'a> RowIds<'a> {
    /// If a token uses more experts than this, none are reported.
    pub const MAX_EXPERTS_PER_TOKEN: u32 = tt_limits::TT_MAX_USED.0;
    /// Maximum number of tokens per pass. The last event can contain a few more.
    pub const MAX_TOKENS: u32 = tt_limits::TT_MAX_TOKENS.0;

    /// Returns the maximum number of tokens in one event. If they fit into a smaller event, all
    /// tokens are in a single one.
    pub fn tokens_per_event(ids_per_token: u32) -> u32 {
        let tokens = tt_limits::TT_LARGE_EVENT_IDS.0 / ids_per_token.max(1);
        tokens.min(tt_limits::TT_MAX_EVENT_TOKENS.0)
    }

    /// For tests. `ids` has `ids_per_token` entries per token.
    pub fn new(
        (lookup, tensor): (u32, u64),
        (ids_per_token, tokens, first_token): (u32, u32, u32),
        ids: &'a [[u8; 4]],
    ) -> RowIds<'a> {
        RowIds {
            lookup,
            tensor,
            ids_per_token,
            tokens,
            first_token,
            ids,
        }
    }

    /// Returns the indices of each token in this event, in the engine's order.
    pub fn by_token(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = i32> + Clone + use<'a>> + use<'a> {
        let used = usize::try_from(self.ids_per_token).unwrap_or(usize::MAX);
        let tokens = self.ids.chunks_exact(used.max(1));
        tokens.map(|token| token.iter().map(|n| i32::from_le_bytes(*n)))
    }
}

const _: () = assert!(
    size_of::<tt_event>() == 96,
    "the eBPF programs send events of 96 bytes"
);
const _: () = assert!(
    size_of::<tt_row_lookup>() == 120,
    "the row indices start at byte 120 of an event"
);

/// Reads a value from the start of `bytes`. Also returns the remaining bytes.
#[allow(unsafe_code, reason = "events are structs in raw bytes")]
fn split_value<T: Pod>(bytes: &[u8]) -> Option<(T, &[u8])> {
    let (head, rest) = bytes.split_at_checked(size_of::<T>())?;
    // SAFETY: there are enough bytes, and every bit pattern is a valid T.
    let value = unsafe { std::ptr::read_unaligned(head.as_ptr().cast()) };
    Some((value, rest))
}

/// A type that consists of integers without padding, so that every bit pattern is valid.
trait Pod {}
impl Pod for tt_event {}
impl Pod for tt_row_lookup {}

/// Parses an event. Returns `None` if it is too short or its kind is unknown.
pub(crate) fn read(bytes: &[u8]) -> Option<Event<'_>> {
    let (e, rest) = split_value::<tt_event>(bytes)?;
    let scheduler = Scheduler {
        address: e.scheduler,
        first_backend: e.first_backend,
    };
    let kind = match e.kind {
        tt_event_kind::TT_BEGIN => EventKind::Begin {
            scheduler,
            graph: e.object,
            returns_to: e.address,
            resets: e.resets,
            interval: e.interval,
            ended_interval: e.ended_interval != 0,
        },
        tt_event_kind::TT_RETURN => EventKind::Return {
            address: e.address,
            status: e.status,
            interval: e.interval,
        },
        tt_event_kind::TT_RESET => EventKind::Reset { scheduler },
        tt_event_kind::TT_WAIT => EventKind::Wait {
            scheduler,
            returns_to: e.address,
        },
        tt_event_kind::TT_ROW_LOOKUP => {
            let (lookup, rest) = split_value::<tt_row_lookup>(bytes)?;
            let ids = lookup.tokens_read.checked_mul(lookup.ids_per_token)?;
            let ids = usize::try_from(ids).ok()?;
            EventKind::RowLookup(RowIds {
                lookup: lookup.lookup,
                tensor: e.object,
                ids_per_token: lookup.ids_per_token,
                tokens: lookup.n_tokens,
                first_token: lookup.first_token,
                ids: rest.as_chunks().0.get(..ids)?,
            })
        }
        tt_event_kind::TT_EXPERT => EventKind::Expert {
            matrix: e.object,
            inputs: e.status.cast_unsigned(),
        },
        tt_event_kind::TT_SLOT_MAP => {
            let experts = usize::try_from(e.status).ok()?;
            EventKind::SlotMap(SlotMap {
                copy: e.object,
                has_cpu_share: e.has_cpu_share != 0,
                slots: rest.as_chunks().0.get(..experts)?,
            })
        }
        _ => return None,
    };
    Some(Event {
        at_ns: e.time_ns,
        thread: e.thread,
        call: e.call,
        stack: e.stack,
        lost_events: e.lost_events,
        lost_lookups: e.lost_lookups,
        kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(record: &[u8]) -> Vec<Vec<i32>> {
        match read(record).unwrap().kind {
            EventKind::RowLookup(ids) => ids.by_token().map(Iterator::collect).collect(),
            other => panic!("{other:?}"),
        }
    }

    /// Builds an event as the probe sends it: 96 bytes of `tt_event`, 24 more bytes of
    /// `tt_row_lookup`, and the row indices.
    fn record(used: u32, tokens: u32, ids: &[i32]) -> Vec<u8> {
        let mut bytes = vec![0; 96];
        bytes[64..68].copy_from_slice(&3_u32.to_le_bytes());
        for n in [2, used, 7, 1, tokens, 0] {
            bytes.extend(n.to_le_bytes());
        }
        ids.iter().for_each(|n| bytes.extend(n.to_le_bytes()));
        bytes
    }

    /// The space after the last token contains leftovers of an older event.
    #[test]
    fn leftovers_after_the_last_token_are_ignored() {
        let ids = [5, 3, 6, 0, 99, 99];
        assert_eq!(numbers(&record(2, 2, &ids)), [[5, 3], [6, 0]]);
        assert_eq!(numbers(&record(2, 1, &ids)), [[5, 3]]);
        assert_eq!(numbers(&record(3, 1, &ids)), [[5, 3, 6]]);
        let nothing = Vec::<Vec<i32>>::new();
        assert_eq!(numbers(&record(2, 0, &ids)), nothing);
        assert_eq!(numbers(&record(0, 2, &ids)), nothing);
    }

    #[test]
    fn truncated_event_returns_none() {
        let whole = record(2, 1, &[5, 3]);
        assert!(read(&whole).is_some());
        for length in 0..whole.len() {
            assert_eq!(read(&whole[..length]), None, "{length} bytes");
        }
    }
}
