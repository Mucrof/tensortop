//! All kinds of passes and intervals.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// Two layers with four experts each. An expert has one and a half pages, so experts 0 and 1 share
/// a page, and so do experts 2 and 3. All tensors are read from the file.
pub(super) fn passes() -> Story {
    let model = Model {
        number: 1,
        at: 0,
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
            stack("blk.0.ffn_down_exps.weight", [32, 48], 4, 36864),
            // Pages 15 to 18.
            tensor("blk.1.attn_output.weight", &[64, 64], 61440),
            // Pages 19 to 24.
            stack("blk.1.ffn_down_exps.weight", [32, 48], 4, 77824),
            // The start of page 25.
            tensor("output_norm.weight", &[64], 102400),
            // The rest of page 25, pages 26 to 28, and the start of page 29.
            tensor("output.weight", &[64, 64], 102656),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };
    let sets: Vec<Set> = [2, 4]
        .map(|stack| Set {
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
    parts.push(Part::Several(vec![parts[8].clone(), parts[12].clone()]));

    let without_output = [
        (0, How::Rows, Home::File),
        (1, How::Whole, Home::File),
        (2, How::Experts, Home::File),
        (3, How::Whole, Home::File),
        (4, How::Experts, Home::File),
    ];
    let last_two = [(5, How::Whole, Home::File), (6, How::Whole, Home::File)];
    let with_output = [&without_output[..], &last_two[..]].concat();
    let list = |number, ways: &[_]| List {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(ways),
        sets: sets.clone(),
        cache_bytes: None,
    };

    let mut tell = Teller::new();
    tell.model(model);
    tell.list(list(1, &without_output));
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 8), pages(15, 4)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });

    // A prompt in three passes. Only the last one requests logits. In the other two, the experts of
    // the last layer have nothing to compute.
    let one = tell.begin(1, 4, 0);
    tell.end(one, vec![known(&[0, 1]), known(&[])], vec![(0, 4)]);
    let two = tell.begin(1, 4, 0);
    tell.disk(Disk {
        tables: vec![(0, 4096, 0)],
        ..quiet(1, &[one])
    });
    // Expert 2 needs page 13, and the kernel's read-ahead also reads page 14.
    tell.end(two, vec![known(&[0, 1, 2]), known(&[])], vec![(0, 4)]);
    tell.list(list(2, &with_output));
    // This pass is slow, so it has three intervals. In the second and in the third one, a page of
    // the embedding table is read, but the pass only looks up two rows in total. Memory is so short
    // that three pages of the model are read twice.
    let three = tell.begin(2, 2, 1);
    tell.disk(Disk {
        read: vec![pages(13, 2)],
        tables: vec![(0, 4096, 0)],
        ..quiet(1, &[two])
    });
    // This graph contains two more tensors. Their pages are listed from this snapshot on.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 10), pages(15, 4)],
        copies: Vec::new(),
        tables: vec![(0, 16384)],
    });
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(19, 5)],
        gone: vec![pages(5, 2)],
        tables: vec![(0, 0, 8192)],
        ..quiet(1, &[three])
    });
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(24, 6)],
        tables: vec![(0, 4096, 0)],
        again_bytes: 8192,
        ..quiet(1, &[three])
    });
    tell.end(three, vec![known(&[1, 3]), known(&[0, 2])], vec![(0, 2)]);

    // Pages 5 and 6 are needed again. The second of these two passes begins before the interval of
    // the pass before them has been reported, so both of them share the next one. Page 24 is read
    // for expert 3 of the last layer, which only the second pass uses. The engine also reads three
    // of its own pages back from swap.
    let four = tell.begin(2, 1, 1);
    tell.disk(Disk {
        gone: vec![pages(24, 1)],
        tables: vec![(0, 4096, 0)],
        again_bytes: 4096,
        ..quiet(1, &[three])
    });
    tell.end(four, vec![known(&[0, 1]), known(&[0, 1])], vec![(0, 1)]);
    let five = tell.begin(2, 1, 1);
    tell.end(five, vec![known(&[2, 3]), known(&[2, 3])], vec![(0, 1)]);

    // This pass fails. It has read page 9, but it's unknown whether it used it. Because its end is
    // missing, everything until the start of the next pass counts for it, including the evicted
    // pages and the 512 bytes that the engine reads from another file.
    let six = tell.begin(2, 1, 1);
    tell.disk(Disk {
        read: vec![pages(5, 2), pages(24, 1)],
        gone: vec![pages(9, 1)],
        other_bytes: 12288,
        ..quiet(1, &[four, five])
    });
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(9, 1)],
        ..quiet(1, &[six])
    });

    // Another prompt. Page 28 is read, used and evicted right away. Page 7 is evicted and then read
    // again because the pass needs it, so it's in RAM before and after.
    let seven = tell.begin(2, 3, 1);
    tell.disk(Disk {
        gone: vec![pages(26, 3)],
        other_bytes: 512,
        ..quiet(1, &[six])
    });
    tell.end(seven, vec![known(&[0, 2]), known(&[1, 3])], vec![(0, 3)]);
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(7, 1), pages(26, 3)],
        gone: vec![pages(28, 1)],
        ..quiet(1, &[seven])
    });
    // Before the next pass, other programs need memory. One of them reads page 10 of the model
    // file, and reads it again after it was evicted. What the engine itself reads from elsewhere in
    // this time doesn't belong to a pass.
    tell.wait();
    tell.disk(Disk {
        gone: vec![pages(10, 2)],
        other_bytes: 8192,
        ..quiet(1, &[])
    });

    // The interval of this pass is lost, so a new snapshot is taken.
    let eight = tell.begin(2, 1, 1);
    tell.disk(Disk {
        read: vec![pages(10, 1)],
        again_bytes: 4096,
        uncertain: true,
        ..quiet(1, &[])
    });
    tell.end(eight, vec![known(&[1, 2]), known(&[0, 3])], vec![(0, 1)]);
    tell.wait();
    tell.lose("disk", 1);
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages(10, 20)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });

    // Another program reads the file during this pass. The pass needs page 9 but not page 0.
    let nine = tell.begin(2, 1, 1);
    tell.end(nine, vec![known(&[0, 3]), known(&[1, 2])], vec![(0, 1)]);
    // The last pass is still running.
    let ten = tell.begin(2, 2, 2);
    tell.disk(Disk {
        read: vec![pages(9, 1)],
        gone: vec![pages(0, 1), pages(13, 1)],
        uncertain: true,
        ..quiet(1, &[nine])
    });
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(13, 1)],
        gone: vec![pages(21, 1)],
        again_bytes: 4096,
        ..quiet(1, &[ten])
    });
    Story {
        label: "passes",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}
