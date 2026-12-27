//! Tests the engine probes with this process as the engine. It calls its own functions, which have
//! the same arguments as the engine's, with tensors made by the test, so the expected events are
//! known.
//!
//! These tests need root: `./check --root`. After changing the eBPF programs, run them in a virtual
//! machine first.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]

mod common;

use std::{cell::RefCell, hint::black_box};

use common::attach;
use tt_probe::{Counts, Event, Fields, Numbers, Program, Text, What, with};

/// Different from the real offsets, to catch hard-coded ones.
const FIELDS: Fields = Fields {
    sources: 40,
    sizes: 8,
    strides: 72,
    data: 104,
};
const ROOM_BYTES: u32 = 1 << 20;

/// A `ggml_tensor` of 128 bytes with the layout above.
#[repr(C)]
struct Tensor([u64; 16]);

impl Tensor {
    fn new(sizes: [u64; 2], stride: u64, data: u64) -> Tensor {
        let mut words = [0; 16];
        (words[1], words[2]) = (sizes[0], sizes[1]);
        (words[10], words[13]) = (stride, data);
        Tensor(words)
    }

    /// Sets the distance between the values of a row, in bytes.
    fn with_stride(mut self, stride: u64) -> Tensor {
        self.0[9] = stride;
        self
    }

    fn with_sources(mut self, sources: [&Tensor; 2]) -> Tensor {
        (self.0[5], self.0[6]) = (sources[0].address(), sources[1].address());
        self
    }

    fn address(&self) -> u64 {
        std::ptr::from_ref(self) as u64
    }
}

/// Stands in for `ggml_compute_params`. The first field is the index of the compute thread.
#[repr(C)]
struct Parameters {
    thread: i32,
    threads: i32,
}

#[inline(never)]
extern "C" fn look_up_rows(parameters: &Parameters, result: &Tensor) -> u64 {
    black_box(result.address() + u64::from(parameters.threads.unsigned_abs()))
}

#[inline(never)]
extern "C" fn reset(scheduler: u64) -> u64 {
    black_box(scheduler + 1)
}

/// The `GET_ROWS` operations of a pass, with the thread that runs them.
struct LookUps<'a>(&'a [(Parameters, &'a Tensor)]);

#[inline(never)]
extern "C" fn compute(scheduler: u64, list: u64, look_ups: &LookUps<'_>) -> i32 {
    for (parameters, result) in look_ups.0 {
        look_up_rows(parameters, result);
    }
    black_box(scheduler + list);
    -3
}

/// Calls the compute function from the same place in every pass, like an engine.
#[inline(never)]
fn pass(look_ups: &[(Parameters, &Tensor)]) {
    black_box(compute(5, 6, &LookUps(look_ups)));
}

/// Formats an event, including the experts of each token.
fn describe(event: &Event<'_>) -> String {
    match event.what {
        What::LookUp(e) => {
            let numbers: Vec<Vec<i32>> = e.of_tokens().map(Iterator::collect).collect();
            let shape = (e.used, e.tokens, e.first);
            format!(
                "call {} look-up {} {shape:?} {numbers:?}",
                event.call, e.look_up
            )
        }
        What::Back { status, .. } => format!("call {} back {status}", event.call),
        What::Begin {
            scheduler,
            list,
            resets,
            ..
        } => {
            format!(
                "call {} {scheduler} {list} after {resets} resets",
                event.call
            )
        }
        What::Reset { scheduler } => format!("reset {scheduler}"),
    }
}

/// Row indices for `tokens` tokens with two experts each. The rows are four values apart, like in
/// an engine that has sorted all four experts of each token.
fn chosen(tokens: i32) -> Vec<i32> {
    (0..tokens)
        .flat_map(|t| [t % 4, (t + 1) % 4, 80, 90])
        .collect()
}

const FIRST: Parameters = Parameters {
    thread: 0,
    threads: 2,
};
const SECOND: Parameters = Parameters {
    thread: 1,
    threads: 2,
};

#[test]
#[ignore = "needs root"]
fn root_passes_and_their_experts_are_reported() {
    let (few, many) = (chosen(1), chosen(300));
    let gates = Tensor::new([1, 4], 4, 0);
    let words = Tensor::new([64, 1000], 256, 0);
    let one = Tensor::new([2, 1], 16, few.as_ptr() as u64);
    let prompt = Tensor::new([2, 300], 16, many.as_ptr() as u64);
    let result =
        |from: &Tensor, numbers: &Tensor| Tensor::new([1, 1], 4, 0).with_sources([from, numbers]);
    let (word, one, prompt) = (
        result(&words, &one),
        result(&gates, &one),
        result(&gates, &prompt),
    );

    let (seen, back) = (RefCell::new(Vec::new()), RefCell::new(0));
    let counts = with(FIELDS, Text::Unread, ROOM_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            if let What::Begin { returns_to, .. } = event.what {
                *back.borrow_mut() = returns_to;
            }
            seen.borrow_mut().push(describe(&event));
        });
        let reader = reader.unwrap();
        let mut attached = vec![
            attach(
                programs,
                Program::RowLookUp,
                look_up_rows as *const () as u64,
            ),
            attach(programs, Program::Reset, reset as *const () as u64),
            attach(programs, Program::Compute, compute as *const () as u64),
        ];
        pass(&[
            (FIRST, &word),
            (SECOND, &one),
            (FIRST, &one),
            (SECOND, &prompt),
        ]);
        reader.read().unwrap();
        // Now the return address of the compute call is known.
        attached.push(attach(programs, Program::Return, *back.borrow()));
        let resets = programs.resets().unwrap();
        assert!(resets.still(0));
        black_box(reset(5));
        assert!(resets.still(1) && !resets.still(0));
        pass(&[(FIRST, &prompt)]);
        drop(attached);
        pass(&[(FIRST, &one)]);
        reader.read().unwrap();
        programs.counts()
    });

    let seen = seen.into_inner();
    let one = "call 1 look-up 2 (2, 1, 0) [[0, 1]]";
    let begin = [
        "call 1 5 6 after 0 resets",
        one,
        "reset 5",
        "call 2 5 6 after 1 resets",
    ];
    assert_eq!(seen[..4], begin);
    // 300 tokens are split into three events. Together they contain all of the engine's indices.
    let pieces: Vec<&str> = seen[4..7]
        .iter()
        .map(|s| s.split(") ").next().unwrap())
        .collect();
    assert_eq!(
        pieces,
        [0, 128, 256].map(|first| format!("call 2 look-up 1 (2, 300, {first}"))
    );
    let arrived: Vec<&str> = seen[4..7]
        .iter()
        .map(|s| s.split(") ").nth(1).unwrap())
        .collect();
    let arrived = arrived.join("").replace("]][[", "], [");
    let known: Vec<[i32; 2]> = many.chunks(4).map(|t| [t[0], t[1]]).collect();
    assert_eq!(arrived, format!("{known:?}"));
    assert_eq!(seen[7..], ["call 2 back -3"]);
    let known = Counts {
        compute_calls: 2,
        look_ups: 3,
        other_look_ups: 1,
        ..Counts::default()
    };
    assert_eq!(counts.unwrap(), known);
}

/// Token IDs are one row index per token. They are only sent with text enabled.
#[test]
#[ignore = "needs root"]
fn root_token_ids_are_only_sent_with_text_enabled() {
    let words: Vec<i32> = (1000..1300).collect();
    let table = Tensor::new([64, 32000], 4, 0);
    let ids = Tensor::new([300, 1], 1200, words.as_ptr() as u64).with_stride(4);
    let look_up = Tensor::new([64, 300], 4, 0).with_sources([&table, &ids]);
    let arrived = |text| {
        let arrived = RefCell::new(Vec::new());
        with(FIELDS, text, ROOM_BYTES, |programs| {
            let events = programs.events().unwrap();
            let reader = events.reader(|event| {
                if let What::LookUp(numbers) = event.what {
                    assert_eq!((numbers.record, numbers.tokens), (ids.address(), 300));
                    arrived.borrow_mut().extend(numbers.of_tokens().flatten());
                }
            });
            let rows = look_up_rows as *const () as u64;
            let rows = attach(programs, Program::RowLookUp, rows);
            pass(&[(SECOND, &look_up), (FIRST, &look_up)]);
            reader.unwrap().read().unwrap();
            drop(rows);
        })
        .unwrap();
        arrived.into_inner()
    };
    assert_eq!(arrived(Text::Unread), []);
    assert_eq!(arrived(Text::Read), words);
}

#[test]
#[ignore = "needs root"]
fn root_events_dropped_from_a_full_buffer_are_counted() {
    let numbers = chosen(1);
    let gates = Tensor::new([1, 4], 4, 0);
    let one = Tensor::new([2, 1], 16, numbers.as_ptr() as u64);
    let one = Tensor::new([1, 1], 4, 0).with_sources([&gates, &one]);
    let arrived = RefCell::new((0, 0, 0));
    // The smallest possible ring buffer: one page.
    let counts = with(FIELDS, Text::Unread, 4096, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            let mut arrived = arrived.borrow_mut();
            match event.what {
                What::LookUp(_) => arrived.0 += 1,
                _ => arrived.1 += 1,
            }
            arrived.2 = event.lost;
        });
        let reader = reader.unwrap();
        let rows = attach(
            programs,
            Program::RowLookUp,
            look_up_rows as *const () as u64,
        );
        let calls = attach(programs, Program::Compute, compute as *const () as u64);
        for _ in 0..100 {
            pass(&[(FIRST, &one)]);
        }
        reader.read().unwrap();
        // Now there is room again, and the next event contains the number of lost ones.
        pass(&[]);
        reader.read().unwrap();
        drop((rows, calls));
        programs.counts()
    });
    let (counts, (experts, begun, lost)) = (counts.unwrap(), arrived.into_inner());
    assert!(counts.lost > 0 && counts.lost_look_ups > 0, "{counts:?}");
    assert_eq!((counts.compute_calls, counts.look_ups), (101, 100));
    assert_eq!(counts.lost_look_ups, 100 - experts);
    assert_eq!((counts.lost, u64::from(lost)), (101 - begun, 101 - begun));
}

#[test]
#[ignore = "needs root"]
fn root_expert_events_leave_room_for_call_events() {
    const PASSES: u64 = 40;
    const LAYERS: u64 = 8;
    let numbers = chosen(1);
    let gates = Tensor::new([1, 4], 4, 0);
    let ids = Tensor::new([2, 1], 16, numbers.as_ptr() as u64);
    let layer = Tensor::new([1, 1], 4, 0).with_sources([&gates, &ids]);
    let arrived = RefCell::new((0, 0));
    // The buffer is too small for the experts of all these passes, and it isn't read until the end.
    let counts = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            let mut arrived = arrived.borrow_mut();
            match event.what {
                What::LookUp(_) => arrived.0 += 1,
                _ => arrived.1 += 1,
            }
        });
        let reader = reader.unwrap();
        let rows = look_up_rows as *const () as u64;
        let rows = attach(programs, Program::RowLookUp, rows);
        let calls = attach(programs, Program::Compute, compute as *const () as u64);
        let layers: Vec<_> = (0..LAYERS).map(|_| (FIRST, &layer)).collect();
        for _ in 0..PASSES {
            pass(&layers);
        }
        reader.read().unwrap();
        drop((rows, calls));
        programs.counts()
    });
    let (counts, (experts, begun)) = (counts.unwrap(), arrived.into_inner());
    assert_eq!((begun, counts.lost), (PASSES, 0));
    assert!(counts.lost_look_ups > 0, "{counts:?}");
    assert_eq!(experts + counts.lost_look_ups, PASSES * LAYERS);
}

#[test]
fn loading_without_root_returns_not_allowed() {
    // As root, the programs load successfully, which is fine too.
    if let Err(why) = with(FIELDS, Text::Unread, ROOM_BYTES, |_| ()) {
        assert_eq!(why, tt_probe::Error::NotAllowed);
    }
    assert_eq!(Numbers::MOST_USED, 16);
}
