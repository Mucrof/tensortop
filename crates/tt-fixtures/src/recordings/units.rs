//! Pages that the kernel keeps in units of different sizes.

use super::{Head, Story, Teller, known, pages, pages_in_units, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// One stack with eight experts of ten pages each. The kernel keeps pages 0 to 511 as one unit,
/// pages 512 to 527 as another one, and the rest one by one.
pub(super) fn units() -> Story {
    let model = Model {
        number: 1,
        at: 0,
        name: "Units",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: Some(128 << 10),
        files: vec![("units.gguf", 2199552)],
        tensors: vec![
            // Pages 1 to 8. No line lists them, so the first unit seems to have a hole.
            tensor("token_embd.weight", &[128, 64], 4096),
            // Pages 9 to 448. They make the hole larger, because no list names this tensor.
            tensor("blk.1.nextn.eh_proj.weight", &[1024, 440], 36864),
            // Pages 449 to 528. Expert 3 starts at page 479, expert 4 at 489, expert 5 at 499,
            // expert 6 at 509, and expert 7 at 519.
            stack(STACK, [1024, 10], 8, 1839104),
            // Pages 529 to 536.
            tensor("output.weight", &[128, 64], 2166784),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };

    let mut tell = Teller::new();
    tell.model(model);
    tell.list(List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (2, How::Experts, Home::File),
            (3, How::Whole, Home::File),
        ]),
        sets: vec![Set {
            tensors: vec![2],
            used_per_token: 2,
        }],
        cache_bytes: None,
    });
    let everything = Ram {
        model: 1,
        at: 0,
        pages: vec![
            pages_in_units(0, 1, 9),
            pages_in_units(449, 63, 9),
            pages_in_units(512, 16, 4),
            pages(528, 9),
        ],
        copies: Vec::new(),
        tables: vec![(0, 32768), (1, 1802240)],
    };
    tell.ram(everything.clone());
    // Expert 6 lies in both units.
    let one = tell.begin(1, 1, 1);
    tell.end(one, vec![known(&[0, 6])], vec![(0, 1)]);
    // The large unit is dropped as a whole. What the second pass needs of it comes in units of 16
    // pages. So the first pass has held 512 pages for expert 6, and three pages of it are held in
    // a smaller unit from now on.
    let two = tell.begin(1, 1, 1);
    tell.disk(Disk {
        gone: vec![pages_in_units(0, 1, 9), pages_in_units(449, 63, 9)],
        tables: vec![(0, 0, 32768), (1, 0, 1802240)],
        ..quiet(1, &[one])
    });
    tell.end(two, vec![known(&[4, 5])], vec![(0, 1)]);
    // Of expert 3 one page is missing, and it comes alone.
    let three = tell.begin(1, 1, 1);
    tell.disk(Disk {
        read: vec![pages_in_units(0, 1, 4), pages_in_units(480, 32, 4)],
        tables: vec![(0, 32768, 0), (1, 28672, 0)],
        ..quiet(1, &[two])
    });
    tell.end(three, vec![known(&[3, 6])], vec![(0, 1)]);
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(479, 1)],
        ..quiet(1, &[three])
    });
    // The kernel has joined the pages to one large unit again, without telling anybody.
    tell.ram(everything);
    let four = tell.begin(1, 1, 1);
    tell.end(four, vec![known(&[5, 7])], vec![(0, 1)]);
    tell.disk(quiet(1, &[four]));
    Story {
        label: "units",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts())],
        after: Vec::new(),
        odd_keys: false,
    }
}

fn parts() -> Vec<Part> {
    let expert = |expert| Part::Expert {
        tensors: vec![STACK.to_owned()],
        expert,
    };
    vec![
        Part::Everything,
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
