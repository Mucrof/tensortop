//! Several models in one recording, and all kinds of lines that the other recordings don't have.

use super::{Header, RecordingBuilder, Scenario, idle_interval, pages, reads, tensor};
use crate::event::{
    Access, DiskInterval, Event, Graph, Location, Model, PageRun, RamSnapshot, Tensor,
};
use crate::{ExpectedSourceState, Part, UnknownReason};

/// The first model is split into two files and has a draft model. Both get unloaded. Then the
/// engine loads a copy of the first one, which counts as another model. This time an MTP head
/// proposes the tokens: a second scheduler that reads the same files.
pub(super) fn models() -> Scenario {
    let mut recording = RecordingBuilder::new();
    recording.counters(1_000_000, 0, 0);
    recording.model(main_model(1, 1));
    recording.model(Model {
        number: 2,
        found_ns: 0,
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
        scheduler_changes: Vec::new(),
        is_draft: true,
    });
    recording.graph(graph(1, 1, 1, &[1, 2, 3]));
    recording.graph(graph(2, 2, 2, &[1, 2]));
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages_of_second_file(0, 5)],
        copies: Vec::new(),
        // No pass reads the last tensor. One of its pages is in RAM.
        tables: vec![(0, 16384), (4, 4096)],
    });
    recording.ram(RamSnapshot {
        model: 2,
        at: 0,
        pages: vec![pages(0, 1), pages(2, 1)],
        copies: Vec::new(),
        tables: vec![(0, 4096)],
    });
    // Both models process the prompt. Then the draft model proposes two tokens, and the main model
    // checks them together with the token that it has sampled itself.
    let prompt = recording.begin(1, 3, 1);
    recording.end(prompt, Vec::new(), vec![(0, 3)]);
    let helper = recording.begin(2, 3, 1);
    recording.disk(DiskInterval {
        read: vec![pages_of_second_file(5, 4)],
        ..idle_interval(1, &[prompt])
    });
    recording.end(helper, Vec::new(), vec![(0, 3)]);
    let proposal = recording.begin(2, 1, 1);
    recording.disk(DiskInterval {
        read: vec![pages(3, 1)],
        ..idle_interval(2, &[helper])
    });
    recording.end(proposal, Vec::new(), vec![(0, 1)]);
    let next_proposal = recording.begin(2, 1, 1);
    // Page 5 of the main model is evicted to make room for the draft model.
    recording.disk(DiskInterval {
        evicted: vec![pages(5, 1)],
        ..idle_interval(1, &[proposal])
    });
    recording.disk(idle_interval(2, &[proposal]));
    recording.end(next_proposal, Vec::new(), vec![(0, 1)]);
    // This pass shares an interval with the last draft pass.
    let check = recording.begin(1, 3, 3);
    recording.end(check, Vec::new(), vec![(0, 3)]);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(5, 1)],
        ..idle_interval(1, &[next_proposal, check])
    });
    recording.disk(idle_interval(2, &[next_proposal, check]));
    recording.counters(9_000_000, 24576, 0);

    // There are no requests for a while, so the engine unloads both models.
    recording.wait();
    recording.unloaded(2);
    recording.unloaded(1);
    recording.counters(9_000_000, 24576, 4096);
    recording.wait();
    recording.model(main_model(3, 3));
    recording.graph(graph(3, 3, 3, &[1, 2, 3]));
    // The graph of the MTP head is also known before the snapshot, so the pages of its tensor are
    // listed instead of being reported as a total.
    recording.graph(graph(4, 3, 4, &[3, 4]));
    recording.ram(RamSnapshot {
        model: 3,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages_of_second_file(0, 9)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });
    let reread_pages = recording.begin(3, 2, 1);
    recording.end(reread_pages, Vec::new(), vec![(0, 2)]);
    recording.text("\"\\ \u{1}\r\n\t\u{7f}/ µ \u{2028}\u{1f600}");
    // The head shares an interval with the pass before it, so their disk reads can't be told apart.
    let head = recording.begin(4, 1, 1);
    recording.end(head, Vec::new(), vec![(0, 1)]);
    let both = recording.begin(3, 2, 2);
    recording.disk(DiskInterval {
        read: vec![pages_of_second_file(9, 2)],
        tables: vec![(0, 4096, 0)],
        ..idle_interval(3, &[reread_pages, head])
    });
    recording.end(both, Vec::new(), vec![(0, 2)]);
    // This time the head has an interval of its own, between two passes of the model.
    let head = recording.begin(4, 1, 1);
    recording.disk(DiskInterval {
        evicted: vec![pages_of_second_file(9, 1)],
        ..idle_interval(3, &[both])
    });
    recording.end(head, Vec::new(), vec![(0, 1)]);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages_of_second_file(9, 1)],
        ..idle_interval(3, &[head])
    });

    // Disk events are unavailable during one pass.
    recording.lost("disk", 2);
    recording.lost("tensors", 1);
    recording.source(
        "disk",
        ExpectedSourceState::Unavailable(UnknownReason::KernelLacks(
            "mm_filemap_add_to_page_cache".to_owned(),
        )),
    );
    let blind = recording.begin(3, 1, 1);
    recording.end(blind, Vec::new(), vec![(0, 1)]);
    recording.wait();
    recording.source("disk", ExpectedSourceState::Working);
    recording.lost("disk", 3);
    recording.events.push(Event::Unknown(
        r#"{"temperature":61,"where":["processor",0]}"#,
    ));
    recording.ram(RamSnapshot {
        model: 3,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages_of_second_file(0, 11)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
    let last = recording.begin(3, 1, 1);
    recording.end(last, Vec::new(), vec![(0, 1)]);
    // The next pass begins before that interval has been reported, and it takes long. The line of
    // the interval that they share therefore comes before the end of the second pass, and only that
    // end shows how many rows it has looked up.
    let slow = recording.begin(3, 2, 1);
    recording.wait();
    recording.disk(DiskInterval {
        tables: vec![(0, 4096, 0)],
        ..idle_interval(3, &[last, slow])
    });
    recording.wait();
    recording.end(slow, Vec::new(), vec![(0, 2)]);
    recording.disk(idle_interval(3, &[slow]));
    recording.counters(15_000_000, 36864, 4096);
    recording.exited();

    let parts = |tensors: &[Tensor]| -> Vec<Part> {
        let each = tensors
            .iter()
            .map(|tensor| Part::Tensor(tensor.name.clone()));
        std::iter::once(Part::WholeModel).chain(each).collect()
    };
    let main_parts = parts(&main_model(1, 1).tensors);
    Scenario {
        label: "models",
        header: complete_header(),
        parts: vec![
            (1, main_parts.clone()),
            (
                2,
                vec![Part::WholeModel, Part::Tensor("output.weight".to_owned())],
            ),
            (3, main_parts),
        ],
        events: recording.events,
        engine_states: recording.engine_states,
        after: Vec::new(),
        add_unknown_keys: true,
    }
}

/// A header with everything that a recording can contain about the machine and the engine. One
/// source isn't listed, so it's off.
fn complete_header() -> Header {
    let mut head = Header::header_with_text();
    head.sources.retain(|(source, _)| *source != "accessed");
    // An unknown source, as a later version might add one.
    head.sources.push(("weather", ExpectedSourceState::Working));
    Header {
        json_fields: concat!(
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
        found_ns: 0,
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
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}

/// Pages of the second file.
fn pages_of_second_file(first: u64, count: u64) -> PageRun {
    PageRun {
        file: 1,
        ..pages(first, count)
    }
}

/// A graph that reads the embedding table by row, and all of these tensors.
fn graph(number: u32, model: u32, scheduler: u32, tensors: &[usize]) -> Graph {
    let tensors = tensors
        .iter()
        .map(|tensor| (*tensor, Access::Whole, Location::File));
    let table = std::iter::once((0, Access::Rows, Location::File));
    Graph {
        number,
        model,
        scheduler,
        reads: reads(&table.chain(tensors).collect::<Vec<_>>()),
        selections: Vec::new(),
        cache_bytes: None,
    }
}
