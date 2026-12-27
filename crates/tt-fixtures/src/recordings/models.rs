//! Several models in one recording, and all kinds of lines that the other recordings don't have.

use super::{Head, Story, Teller, pages, quiet, reads, tensor};
use crate::story::{Disk, Event, Home, How, List, Model, Ram, Run, Tensor};
use crate::{MadeState, Part, Why};

/// The first model is split into two files and has a draft model. Both get unloaded. Then the
/// engine loads a copy of the first one, which counts as another model. This time an MTP head
/// proposes the tokens: a second scheduler that reads the same files.
pub(super) fn models() -> Story {
    let mut tell = Teller::new();
    tell.alive(1_000_000, 0, 0);
    tell.model(main_model(1, 1));
    tell.model(Model {
        number: 2,
        at: 0,
        name: "Helper",
        architecture: "llama",
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("helper.gguf", 16384)],
        tensors: vec![
            // One page each, pages 1 to 3.
            tensor("token_embd.weight", &[16, 64], 4096),
            tensor("blk.0.ffn_down.weight", &[32, 32], 8192),
            tensor("output.weight", &[16, 64], 12288),
        ],
        scheduler: 2,
        later: Vec::new(),
        helps: true,
    });
    tell.list(list(1, 1, 1, &[1, 2, 3]));
    tell.list(list(2, 2, 2, &[1, 2]));
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), second(0, 5)],
        copies: Vec::new(),
        // No pass reads the last tensor. One of its pages is in RAM.
        tables: vec![(0, 16384), (4, 4096)],
    });
    tell.ram(Ram {
        model: 2,
        at: 0,
        pages: vec![pages(0, 1), pages(2, 1)],
        copies: Vec::new(),
        tables: vec![(0, 4096)],
    });
    // Both models process the prompt. Then the draft model proposes two tokens, and the main model
    // checks them together with the token that it has sampled itself.
    let prompt = tell.begin(1, 3, 1);
    tell.end(prompt, Vec::new(), vec![(0, 3)]);
    let helper = tell.begin(2, 3, 1);
    tell.disk(Disk {
        read: vec![second(5, 4)],
        ..quiet(1, &[prompt])
    });
    tell.end(helper, Vec::new(), vec![(0, 3)]);
    let proposal = tell.begin(2, 1, 1);
    tell.disk(Disk {
        read: vec![pages(3, 1)],
        ..quiet(2, &[helper])
    });
    tell.end(proposal, Vec::new(), vec![(0, 1)]);
    let next_proposal = tell.begin(2, 1, 1);
    // Page 5 of the main model is evicted to make room for the draft model.
    tell.disk(Disk {
        gone: vec![pages(5, 1)],
        ..quiet(1, &[proposal])
    });
    tell.disk(quiet(2, &[proposal]));
    tell.end(next_proposal, Vec::new(), vec![(0, 1)]);
    // This pass shares an interval with the last draft pass.
    let check = tell.begin(1, 3, 3);
    tell.end(check, Vec::new(), vec![(0, 3)]);
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(5, 1)],
        ..quiet(1, &[next_proposal, check])
    });
    tell.disk(quiet(2, &[next_proposal, check]));
    tell.alive(9_000_000, 24576, 0);

    // There are no requests for a while, so the engine unloads both models.
    tell.wait();
    tell.gone(2);
    tell.gone(1);
    tell.alive(9_000_000, 24576, 4096);
    tell.wait();
    tell.model(main_model(3, 3));
    tell.list(list(3, 3, 3, &[1, 2, 3]));
    // The graph of the MTP head is also known before the snapshot, so the pages of its tensor are
    // listed instead of being reported as a total.
    tell.list(list(4, 3, 4, &[3, 4]));
    tell.ram(Ram {
        model: 3,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), second(0, 9)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });
    let again = tell.begin(3, 2, 1);
    tell.end(again, Vec::new(), vec![(0, 2)]);
    tell.text("\"\\ \u{1}\r\n\t\u{7f}/ µ \u{2028}\u{1f600}");
    // The head shares an interval with the pass before it, so their disk reads can't be told apart.
    let head = tell.begin(4, 1, 1);
    tell.end(head, Vec::new(), vec![(0, 1)]);
    let both = tell.begin(3, 2, 2);
    tell.disk(Disk {
        read: vec![second(9, 2)],
        tables: vec![(0, 4096, 0)],
        ..quiet(3, &[again, head])
    });
    tell.end(both, Vec::new(), vec![(0, 2)]);
    // This time the head has an interval of its own, between two passes of the model.
    let head = tell.begin(4, 1, 1);
    tell.disk(Disk {
        gone: vec![second(9, 1)],
        ..quiet(3, &[both])
    });
    tell.end(head, Vec::new(), vec![(0, 1)]);
    tell.wait();
    tell.disk(Disk {
        read: vec![second(9, 1)],
        ..quiet(3, &[head])
    });

    // Disk events are unavailable during one pass.
    tell.lose("disk", 2);
    tell.lose("tensors", 1);
    tell.source(
        "disk",
        MadeState::Missing(Why::KernelLacks("mm_filemap_add_to_page_cache".to_owned())),
    );
    let blind = tell.begin(3, 1, 1);
    tell.end(blind, Vec::new(), vec![(0, 1)]);
    tell.wait();
    tell.source("disk", MadeState::Working);
    tell.lose("disk", 3);
    tell.story.push(Event::Strange(
        r#"{"temperature":61,"where":["processor",0]}"#,
    ));
    tell.ram(Ram {
        model: 3,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), second(0, 11)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
    let last = tell.begin(3, 1, 1);
    tell.end(last, Vec::new(), vec![(0, 1)]);
    // The next pass begins before that interval has been reported, and it takes long. The line of
    // the interval that they share therefore comes before the end of the second pass, and only that
    // end shows how many rows it has looked up.
    let slow = tell.begin(3, 2, 1);
    tell.wait();
    tell.disk(Disk {
        tables: vec![(0, 4096, 0)],
        ..quiet(3, &[last, slow])
    });
    tell.wait();
    tell.end(slow, Vec::new(), vec![(0, 2)]);
    tell.disk(quiet(3, &[slow]));
    tell.alive(15_000_000, 36864, 4096);
    tell.ended();

    let parts = |tensors: &[Tensor]| -> Vec<Part> {
        let each = tensors
            .iter()
            .map(|tensor| Part::Tensor(tensor.name.clone()));
        std::iter::once(Part::Everything).chain(each).collect()
    };
    let main_parts = parts(&main_model(1, 1).tensors);
    Story {
        label: "models",
        head: head_with_everything(),
        parts: vec![
            (1, main_parts.clone()),
            (
                2,
                vec![Part::Everything, Part::Tensor("output.weight".to_owned())],
            ),
            (3, main_parts),
        ],
        events: tell.story,
        engine: tell.engine,
        after: Vec::new(),
        odd_keys: true,
    }
}

/// A header with everything that a recording can contain about the machine and the engine. One
/// source isn't listed, so it's off.
fn head_with_everything() -> Head {
    let mut head = Head::with_text();
    head.sources.retain(|(source, _)| *source != "touched");
    // An unknown source, as a later version might add one.
    head.sources.push(("weather", MadeState::Working));
    Head {
        about: concat!(
            r#""date":"1970-01-01T00:00:00Z","#,
            r#""machine":{"kernel":"7.0.0","processor":"a name","memory":137438953472,"gpu":0},"#,
            r#""target":{"program":"llama-server","pid":4711},"#,
            r#""engine":{"name":"llama.cpp","version":"b13710","#,
            r#""options":[["--threads","7"],["--api-key"]]},"#,
        ),
        ..head
    }
}

fn main_model(number: u32, scheduler: u32) -> Model {
    let in_second = |tensor| Tensor { file: 1, ..tensor };
    Model {
        number,
        at: 0,
        name: "Main",
        architecture: "llama",
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![
            ("main-00001-of-00002.gguf", 36864),
            ("main-00002-of-00002.gguf", 45056),
        ],
        tensors: vec![
            // Pages 1 to 4, and pages 5 to 8.
            tensor("token_embd.weight", &[64, 64], 4096),
            tensor("blk.0.attn_output.weight", &[64, 64], 20480),
            // The same pages of the second file, and pages 9 and 10 for the MTP head.
            in_second(tensor("blk.0.ffn_down.weight", &[64, 64], 4096)),
            in_second(tensor("output.weight", &[64, 64], 20480)),
            in_second(tensor("blk.1.nextn.eh_proj.weight", &[64, 32], 36864)),
        ],
        scheduler,
        later: Vec::new(),
        helps: false,
    }
}

/// Pages of the second file.
fn second(first: u64, count: u64) -> Run {
    Run {
        file: 1,
        ..pages(first, count)
    }
}

/// A graph that reads the embedding table by row, and all of these tensors.
fn list(number: u32, model: u32, scheduler: u32, whole: &[usize]) -> List {
    let whole = whole.iter().map(|tensor| (*tensor, How::Whole, Home::File));
    let table = std::iter::once((0, How::Rows, Home::File));
    List {
        number,
        model,
        scheduler,
        reads: reads(&table.chain(whole).collect::<Vec<_>>()),
        sets: Vec::new(),
        cache_bytes: None,
    }
}
