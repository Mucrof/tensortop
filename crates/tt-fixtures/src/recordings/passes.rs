//! All kinds of passes and intervals.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::Part;
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

/// Two layers with four experts each. An expert has one and a half pages, so experts 0 and 1 share
/// a page, and so do experts 2 and 3. All tensors are read from the file.
pub(super) fn passes() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
        name: "Passes",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("passes.gguf", 119040)],
        tensors: vec![
            // Pages 1 to 4. A row has 256 bytes.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Pages 5 to 8.
            tensor("blk.0.attn_output.weight", &[64, 64], 20480),
            // Pages 9 to 14.
            expert_tensor("blk.0.ffn_down_exps.weight", [32, 48], 4, 36864),
            // Pages 15 to 18.
            tensor("blk.1.attn_output.weight", &[64, 64], 61440),
            // Pages 19 to 24.
            expert_tensor("blk.1.ffn_down_exps.weight", [32, 48], 4, 77824),
            // The start of page 25.
            tensor("output_norm.weight", &[64], 102400),
            // The rest of page 25, pages 26 to 28, and the start of page 29.
            tensor("output.weight", &[64, 64], 102656),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };
    let sets: Vec<ExpertSelection> = [2, 4]
        .map(|stack| ExpertSelection {
            tensors: vec![stack],
            used_per_token: 2,
        })
        .to_vec();
    let mut parts = all_parts(&model, &sets);
    parts.push(Part::Rows {
        tensor: "token_embd.weight".to_owned(),
        first: 0,
        rows: 16,
    });
    // Expert 0 of both layers.
    parts.push(Part::Union(vec![parts[8].clone(), parts[12].clone()]));

    let without_output = [
        (0, Access::Rows, Location::File),
        (1, Access::Whole, Location::File),
        (2, Access::Experts, Location::File),
        (3, Access::Whole, Location::File),
        (4, Access::Experts, Location::File),
    ];
    let last_two = [
        (5, Access::Whole, Location::File),
        (6, Access::Whole, Location::File),
    ];
    let with_output = [&without_output[..], &last_two[..]].concat();
    let graph = |number, accesses: &[_]| Graph {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(accesses),
        selections: sets.clone(),
        cache_bytes: None,
    };

    let mut recording = RecordingBuilder::new();
    recording.model(model);
    recording.graph(graph(1, &without_output));
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 8), pages(15, 4)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });

    // A prompt in three passes. Only the last one requests logits. In the other two, the experts of
    // the last layer have nothing to compute.
    let one = recording.begin(1, 4, 0);
    recording.end(
        one,
        vec![known_experts(&[0, 1]), known_experts(&[])],
        vec![(0, 4)],
    );
    let two = recording.begin(1, 4, 0);
    recording.disk(DiskInterval {
        tables: vec![(0, 4096, 0)],
        ..idle_interval(1, &[one])
    });
    // Expert 2 needs page 13, and the kernel's read-ahead also reads page 14.
    recording.end(
        two,
        vec![known_experts(&[0, 1, 2]), known_experts(&[])],
        vec![(0, 4)],
    );
    recording.graph(graph(2, &with_output));
    // This pass is slow, so it has three intervals. In the second and in the third one, a page of
    // the embedding table is read, but the pass only looks up two rows in total. Memory is so short
    // that three pages of the model are read twice.
    let three = recording.begin(2, 2, 1);
    recording.disk(DiskInterval {
        read: vec![pages(13, 2)],
        tables: vec![(0, 4096, 0)],
        ..idle_interval(1, &[two])
    });
    // This graph contains two more tensors. Their pages are listed from this snapshot on.
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 10), pages(15, 4)],
        copies: Vec::new(),
        tables: vec![(0, 16384)],
    });
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(19, 5)],
        evicted: vec![pages(5, 2)],
        tables: vec![(0, 0, 8192)],
        ..idle_interval(1, &[three])
    });
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(24, 6)],
        tables: vec![(0, 4096, 0)],
        reread_bytes: 8192,
        ..idle_interval(1, &[three])
    });
    recording.end(
        three,
        vec![known_experts(&[1, 3]), known_experts(&[0, 2])],
        vec![(0, 2)],
    );

    // Pages 5 and 6 are needed again. The second of these two passes begins before the interval of
    // the pass before them has been reported, so both of them share the next one. Page 24 is read
    // for expert 3 of the last layer, which only the second pass uses. The engine also reads three
    // of its own pages back from swap.
    let four = recording.begin(2, 1, 1);
    recording.disk(DiskInterval {
        evicted: vec![pages(24, 1)],
        tables: vec![(0, 4096, 0)],
        reread_bytes: 4096,
        ..idle_interval(1, &[three])
    });
    recording.end(
        four,
        vec![known_experts(&[0, 1]), known_experts(&[0, 1])],
        vec![(0, 1)],
    );
    let five = recording.begin(2, 1, 1);
    recording.end(
        five,
        vec![known_experts(&[2, 3]), known_experts(&[2, 3])],
        vec![(0, 1)],
    );

    // This pass fails. It has read page 9, but it's unknown whether it used it. Because its end is
    // missing, everything until the start of the next pass counts for it, including the evicted
    // pages and the 512 bytes that the engine reads from another file.
    let six = recording.begin(2, 1, 1);
    recording.disk(DiskInterval {
        read: vec![pages(5, 2), pages(24, 1)],
        evicted: vec![pages(9, 1)],
        other_bytes: 12288,
        ..idle_interval(1, &[four, five])
    });
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(9, 1)],
        ..idle_interval(1, &[six])
    });

    // Another prompt. Page 28 is read, used and evicted right away. Page 7 is evicted and then read
    // again because the pass needs it, so it's in RAM before and after.
    let seven = recording.begin(2, 3, 1);
    recording.disk(DiskInterval {
        evicted: vec![pages(26, 3)],
        other_bytes: 512,
        ..idle_interval(1, &[six])
    });
    recording.end(
        seven,
        vec![known_experts(&[0, 2]), known_experts(&[1, 3])],
        vec![(0, 3)],
    );
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(7, 1), pages(26, 3)],
        evicted: vec![pages(28, 1)],
        ..idle_interval(1, &[seven])
    });
    // Before the next pass, other programs need memory. One of them reads page 10 of the model
    // file, and reads it again after it was evicted. What the engine itself reads from elsewhere in
    // this time doesn't belong to a pass.
    recording.wait();
    recording.disk(DiskInterval {
        evicted: vec![pages(10, 2)],
        other_bytes: 8192,
        ..idle_interval(1, &[])
    });

    // The interval of this pass is lost, so a new snapshot is taken.
    let eight = recording.begin(2, 1, 1);
    recording.disk(DiskInterval {
        read: vec![pages(10, 1)],
        reread_bytes: 4096,
        uncertain: true,
        ..idle_interval(1, &[])
    });
    recording.end(
        eight,
        vec![known_experts(&[1, 2]), known_experts(&[0, 3])],
        vec![(0, 1)],
    );
    recording.wait();
    recording.lost("disk", 1);
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages(10, 20)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });

    // Another program reads the file during this pass. The pass needs page 9 but not page 0.
    let nine = recording.begin(2, 1, 1);
    recording.end(
        nine,
        vec![known_experts(&[0, 3]), known_experts(&[1, 2])],
        vec![(0, 1)],
    );
    // The last pass is still running.
    let ten = recording.begin(2, 2, 2);
    recording.disk(DiskInterval {
        read: vec![pages(9, 1)],
        evicted: vec![pages(0, 1), pages(13, 1)],
        uncertain: true,
        ..idle_interval(1, &[nine])
    });
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(13, 1)],
        evicted: vec![pages(21, 1)],
        reread_bytes: 4096,
        ..idle_interval(1, &[ten])
    });
    Scenario {
        label: "passes",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}
