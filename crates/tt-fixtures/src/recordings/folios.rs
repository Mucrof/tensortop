//! Pages in folios of different sizes.

use super::{
    Header, RecordingBuilder, Scenario, expert_tensor, idle_interval, known_experts, pages,
    pages_in_folios, reads, tensor,
};
use crate::Part;
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// One expert tensor with eight experts of ten pages each. Pages 0 to 511 are in one folio, pages
/// 512 to 527 in another, and all others in folios of one page.
pub(super) fn units() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
        name: "Units",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: Some(128 << 10),
        files: vec![("units.gguf", 2199552)],
        tensors: vec![
            // Pages 1 to 8. They are never listed, so the first folio appears to have a hole.
            tensor("token_embd.weight", &[128, 64], 4096),
            // Pages 9 to 448. They make the hole larger, because no graph contains this tensor.
            tensor("blk.1.nextn.eh_proj.weight", &[1024, 440], 36864),
            // Pages 449 to 528. Expert 3 starts at page 479, expert 4 at 489, expert 5 at 499,
            // expert 6 at 509, and expert 7 at 519.
            expert_tensor(STACK, [1024, 10], 8, 1839104),
            // Pages 529 to 536.
            tensor("output.weight", &[128, 64], 2166784),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };

    let mut recording = RecordingBuilder::new();
    recording.model(model);
    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (2, Access::Experts, Location::File),
            (3, Access::Whole, Location::File),
        ]),
        selections: vec![ExpertSelection {
            tensors: vec![2],
            used_per_token: 2,
        }],
        cache_bytes: None,
    });
    let everything = RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![
            pages_in_folios(0, 1, 9),
            pages_in_folios(449, 63, 9),
            pages_in_folios(512, 16, 4),
            pages(528, 9),
        ],
        copies: Vec::new(),
        tables: vec![(0, 32768), (1, 1802240)],
    };
    recording.ram(everything.clone());
    // Expert 6 is in both folios.
    let one = recording.begin(1, 1, 1);
    recording.end(one, vec![known_experts(&[0, 6])], vec![(0, 1)]);
    // The large folio is evicted as a whole. The parts that the second pass needs are read back in
    // folios of 16 pages. So the first pass needed 512 pages for the start of expert 6, but from
    // now on those three pages are in a smaller folio.
    let two = recording.begin(1, 1, 1);
    recording.disk(DiskInterval {
        evicted: vec![pages_in_folios(0, 1, 9), pages_in_folios(449, 63, 9)],
        tables: vec![(0, 0, 32768), (1, 0, 1802240)],
        ..idle_interval(1, &[one])
    });
    recording.end(two, vec![known_experts(&[4, 5])], vec![(0, 1)]);
    // One page of expert 3 is missing. It's read as a folio of one page.
    let three = recording.begin(1, 1, 1);
    recording.disk(DiskInterval {
        read: vec![pages_in_folios(0, 1, 4), pages_in_folios(480, 32, 4)],
        tables: vec![(0, 32768, 0), (1, 28672, 0)],
        ..idle_interval(1, &[two])
    });
    recording.end(three, vec![known_experts(&[3, 6])], vec![(0, 1)]);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(479, 1)],
        ..idle_interval(1, &[three])
    });
    // The kernel has merged the pages into one large folio again, which causes no event.
    recording.ram(everything);
    let four = recording.begin(1, 1, 1);
    recording.end(four, vec![known_experts(&[5, 7])], vec![(0, 1)]);
    recording.disk(idle_interval(1, &[four]));
    Scenario {
        label: "units",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts())],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

fn parts() -> Vec<Part> {
    let expert = |expert| Part::Expert {
        tensors: vec![STACK.to_owned()],
        expert,
    };
    vec![
        Part::WholeModel,
        Part::Tensor("token_embd.weight".to_owned()),
        Part::Tensor(STACK.to_owned()),
        expert(0),
        expert(4),
        expert(6),
        // A few bytes of expert 4.
        Part::Bytes {
            tensor: STACK.to_owned(),
            start: 4 * 40960 + 100,
            end: 4 * 40960 + 200,
        },
    ]
}
