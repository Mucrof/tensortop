//! Draws all views with simulated data, so no engine is needed. Useful for changing the look.
//!
//! `cargo run -p tt-view --example pictures` prints all pictures, or only those whose names are
//! given after `--`. `--list` prints the names. `--into DIRECTORY` writes each picture into two
//! files, with and without colors, and an index.

// Panicking is fine in an example.
#![allow(clippy::unwrap_used)]

#[path = "../tests/synthetic/mod.rs"]
mod synthetic;

use std::io::{self, Write};
use std::path::Path;

use ratatui::buffer::Buffer;
use synthetic::{Scene, models, scenes};
use tt_session::Session;
use tt_session::recording::Reader;
use tt_view::{ColorSupport, FileScreen, Key, Origin, Page, Screen, ViewSettings, draw, terminal};

struct Drawing {
    name: &'static str,
    description: &'static str,
    content: Content,
    size: (u16, u16),
    colors: ColorSupport,
}

enum Content {
    /// A running model, and changes to what is shown.
    Running(fn() -> Scene, fn(&mut ViewSettings)),
    /// A model file, and the keys to press.
    File(fn() -> tt_model::Model, &'static [Key]),
    /// The example recording of tt-session, after its last line.
    Recording,
}

const SYNTHETIC: &str = "\
The models are real, but the usage is simulated: experts are chosen at random, and the contents of
the RAM follow from that. None of these numbers were measured.
";

const SMALL: (u16, u16) = (80, 24);

const fn small(name: &'static str, description: &'static str, content: Content) -> Drawing {
    Drawing {
        name,
        description,
        content,
        size: SMALL,
        colors: ColorSupport::Full,
    }
}

fn map(_: &mut ViewSettings) {}

fn window(settings: &mut ViewSettings) {
    settings.window = true;
}

fn half_rows(settings: &mut ViewSettings) {
    settings.half_rows = true;
}

/// Selects the eighth layer.
fn selected_layer(settings: &mut ViewSettings) {
    settings.selected_layer = Some(7);
}

fn layer(settings: &mut ViewSettings) {
    selected_layer(settings);
    settings.page = Page::Layer;
    settings.selected_tensor = 9;
}

fn tensor(settings: &mut ViewSettings) {
    layer(settings);
    settings.page = Page::Tensor;
}

fn end(settings: &mut ViewSettings) {
    layer(settings);
    settings.selected_layer = Some(usize::MAX);
}

fn passes(settings: &mut ViewSettings) {
    settings.page = Page::Passes;
}

fn sources(settings: &mut ViewSettings) {
    settings.page = Page::Sources;
}

fn help(settings: &mut ViewSettings) {
    settings.page = Page::Help;
}

const DRAWINGS: &[Drawing] = &[
    small(
        "low-memory",
        "One token of OLMoE on a machine with less RAM than the model needs, so some of the experts are read from disk.",
        Content::Running(scenes::low_memory, map),
    ),
    Drawing {
        name: "text",
        description: "The same model with its input and output text. The token of the shown pass is highlighted.",
        content: Content::Running(scenes::text, map),
        size: (80, 36),
        colors: ColorSupport::Full,
    },
    small(
        "last-64-passes",
        "The same model. Shows how many of the last 64 passes used each expert.",
        Content::Running(scenes::low_memory, window),
    ),
    small(
        "two-layers-per-row",
        "DeepSeek-V3 with two layers per row. The brightness shows the usage, the color the location.",
        Content::Running(scenes::deepseek, half_rows),
    ),
    small(
        "four-experts-per-cell",
        "DeepSeek-V3 in a small window. Each cell represents four of its 256 experts.",
        Content::Running(scenes::deepseek, map),
    ),
    Drawing {
        name: "deepseek-large-window",
        description: "DeepSeek-V3 (380 GiB) on a machine with 150 GiB of free RAM: 61 layers and 15,000 experts on one screen.",
        content: Content::Running(scenes::deepseek, map),
        size: (150, 71),
        colors: ColorSupport::Full,
    },
    small(
        "repacked-tensors",
        "OLMoE with default options. The engine reads repacked copies, while the file is still in the page cache.",
        Content::Running(scenes::repacked, map),
    ),
    small(
        "dense-model",
        "Llama 3.1 8B, a dense model, with the location of each layer.",
        Content::Running(scenes::dense, map),
    ),
    small(
        "adapters",
        "Granite Switch 4.1 8B, a dense model that contains several LoRA adapters.",
        Content::Running(scenes::adapters, map),
    ),
    small(
        "all-on-gpu",
        "gpt-oss-120b on a machine with 64 GiB of GPU memory. The locations are known, the expert usage isn't.",
        Content::Running(scenes::on_the_gpu, map),
    ),
    small(
        "experts-on-cpu",
        "The same model with --cpu-moe. The CPU computes the experts, so their usage is known.",
        Content::Running(scenes::experts_on_the_cpu, map),
    ),
    small(
        "prompt",
        "A pass that processes 512 prompt tokens uses nearly every expert.",
        Content::Running(scenes::prompt, map),
    ),
    small(
        "draft-model",
        "Speculative decoding: a small model drafts tokens, and the large one verifies four of them per pass.",
        Content::Running(scenes::draft_model, map),
    ),
    small(
        "shared-disk-reads",
        "Two passes ran in such quick succession that their disk reads can't be told apart.",
        Content::Running(scenes::shared_interval, map),
    ),
    small(
        "shared-disk-reads-incomplete",
        "The same, but the end of the second pass is missing, so it's unknown how much of the data was used.",
        Content::Running(scenes::shared_interval_without_end, map),
    ),
    small(
        "selected-layer",
        "The arrow keys select a layer, and the map scrolls with the selection.",
        Content::Running(scenes::low_memory, selected_layer),
    ),
    small(
        "layer",
        "Enter opens the selected layer: its tensors, and how often each expert was used.",
        Content::Running(scenes::low_memory, layer),
    ),
    small(
        "layer-with-copies",
        "The same layer when most of it is repacked.",
        Content::Running(scenes::repacked, layer),
    ),
    small(
        "layer-with-many-tensors",
        "A layer of gpt-oss-120b with more tensors than the window has rows.",
        Content::Running(scenes::experts_on_the_cpu, layer),
    ),
    small(
        "tensor",
        "Enter opens the selected tensor. The strip shows which of its pages are in RAM, separately for each expert.",
        Content::Running(scenes::low_memory, tensor),
    ),
    small(
        "tensor-with-128-experts",
        "With this many experts in a small window, each cell represents one expert.",
        Content::Running(scenes::experts_on_the_cpu, tensor),
    ),
    small(
        "tensor-without-experts",
        "A repacked attention matrix.",
        Content::Running(scenes::dense, tensor),
    ),
    small(
        "non-layer-tensors",
        "Tensors that don't belong to a layer have their own page.",
        Content::Running(scenes::low_memory, end),
    ),
    small(
        "pass-list",
        "The p key opens the list of passes with the time, usage and disk reads of each one.",
        Content::Running(scenes::low_memory, passes),
    ),
    small(
        "sources",
        "The s key shows where the data comes from, and why some of it may be unavailable.",
        Content::Running(scenes::repacked, sources),
    ),
    small(
        "help",
        "The ? key explains all symbols, colors, columns and keys.",
        Content::Running(scenes::low_memory, help),
    ),
    small(
        "waiting",
        "Attached to an engine that hasn't processed a request yet.",
        Content::Running(scenes::waiting, map),
    ),
    small(
        "file-only",
        "The passes of this engine can't be traced, so the map only shows RAM usage and disk reads.",
        Content::Running(scenes::file_only, map),
    ),
    small(
        "file-only-half-height",
        "The same with two layers per row.",
        Content::Running(scenes::file_only, half_rows),
    ),
    small(
        "file-only-layer",
        "One layer of the same model.",
        Content::Running(scenes::file_only, layer),
    ),
    small(
        "file-only-tensor",
        "One tensor of the same model.",
        Content::Running(scenes::file_only, tensor),
    ),
    small(
        "file-only-passes",
        "The list of passes explains why there are none.",
        Content::Running(scenes::file_only, passes),
    ),
    small(
        "file-only-help",
        "The help for this engine leaves out everything about passes.",
        Content::Running(scenes::file_only, help),
    ),
    small(
        "accessed-bits",
        "The passes can't be traced, but the accessed bits are checked. This engine reads many \
         tensors from a copy.",
        Content::Running(scenes::accessed_bits, map),
    ),
    small(
        "accessed-bits-half-height",
        "The same with two layers per row.",
        Content::Running(scenes::accessed_bits, half_rows),
    ),
    small(
        "accessed-bits-layer",
        "One layer of the same model.",
        Content::Running(scenes::accessed_bits, layer),
    ),
    small(
        "accessed-bits-tensor",
        "One tensor of the same model.",
        Content::Running(scenes::accessed_bits, tensor),
    ),
    small(
        "accessed-bits-sources",
        "The sources page says how reliable the accessed bits are.",
        Content::Running(scenes::accessed_bits, sources),
    ),
    small(
        "accessed-bits-help",
        "The help for this engine.",
        Content::Running(scenes::accessed_bits, help),
    ),
    small(
        "accessed-huge-pages",
        "If experts share a huge page, it's unknown which of them was accessed.",
        Content::Running(scenes::accessed_huge_pages, map),
    ),
    small(
        "working",
        "A long prompt is being processed. The numbers grow until the pass ends.",
        Content::Running(scenes::working, map),
    ),
    small(
        "idle",
        "The engine is waiting for a request.",
        Content::Running(scenes::idle, map),
    ),
    small(
        "missing-pass-end",
        "The end of this pass wasn't recorded, which can happen right after attaching.",
        Content::Running(scenes::missing_end, map),
    ),
    small(
        "no-passes",
        "The engine uses the CPU, but no pass was detected.",
        Content::Running(scenes::no_passes, map),
    ),
    small(
        "no-model",
        "The engine is running without a model.",
        Content::Running(scenes::no_model, map),
    ),
    small(
        "loading",
        "The engine is loading a model.",
        Content::Running(scenes::loading, map),
    ),
    small(
        "ended",
        "The engine has exited. Its last passes are still available.",
        Content::Running(scenes::exited, map),
    ),
    small(
        "paused",
        "Paused at an earlier pass while the engine continues.",
        Content::Running(scenes::paused, map),
    ),
    small(
        "truncated-recording",
        "A recording that ends in the middle.",
        Content::Running(scenes::truncated_recording, map),
    ),
    small(
        "detached",
        "Tracing stopped because of an error, while the engine is still running.",
        Content::Running(scenes::detached, map),
    ),
    small(
        "missing-sources",
        "The data structures of this engine are unknown, so its expert usage is unavailable.",
        Content::Running(scenes::sources_missing, map),
    ),
    small(
        "missing-sources-page",
        "The sources page of the same engine.",
        Content::Running(scenes::sources_missing, sources),
    ),
    small(
        "lost-events",
        "Some events were lost. This engine also has a second model.",
        Content::Running(scenes::losses, map),
    ),
    small(
        "all-locations",
        "The synthetic example recording, replayed through a real session. It has tensors in the file, in copies and on the GPU.",
        Content::Recording,
    ),
    small(
        "file-with-experts",
        "The file of OLMoE without an engine: what one token reads, and how much is repacked at load.",
        Content::File(models::olmoe, &[]),
    ),
    small(
        "file-layer",
        "The tensors of its second layer and their offsets in the file.",
        Content::File(
            models::olmoe,
            &[Key::Down, Key::Down, Key::Enter, Key::Down],
        ),
    ),
    small(
        "file-tensor",
        "One of these tensors, and its neighbors in the file.",
        Content::File(models::olmoe, &[Key::Enter, Key::Down, Key::Enter]),
    ),
    small(
        "file-without-experts",
        "The file of Llama 3.1 8B.",
        Content::File(models::dense, &[]),
    ),
    small(
        "file-of-a-large-model",
        "The file of DeepSeek-V3. The map scrolls through its layers.",
        Content::File(models::deepseek, &[]),
    ),
    Drawing {
        name: "256-colors",
        description: "The first picture on a terminal with 256 colors.",
        content: Content::Running(scenes::low_memory, map),
        size: SMALL,
        colors: ColorSupport::Ansi256,
    },
    Drawing {
        name: "16-colors",
        description: "The first picture on a terminal with 16 colors.",
        content: Content::Running(scenes::low_memory, map),
        size: SMALL,
        colors: ColorSupport::Ansi16,
    },
    Drawing {
        name: "no-colors",
        description: "The repacked model without colors. A letter at the start of a row shows where most of it is.",
        content: Content::Running(scenes::repacked, map),
        size: SMALL,
        colors: ColorSupport::None,
    },
    Drawing {
        name: "window-too-small",
        description: "A window that is too small for the map.",
        content: Content::Running(scenes::low_memory, map),
        size: (60, 20),
        colors: ColorSupport::Full,
    },
];

impl Drawing {
    fn draw(&self) -> Buffer {
        let (width, height) = self.size;
        match self.content {
            Content::Running(scene, choose) => {
                let mut settings = ViewSettings::default();
                choose(&mut settings);
                draw(
                    &scene().frame_data(),
                    &mut settings,
                    self.colors,
                    width,
                    height,
                )
            }
            Content::File(model, keys) => {
                let (model, mut screen) = (model(), FileScreen::new(self.colors));
                for key in keys {
                    screen.handle_key(*key, &model);
                }
                screen.draw_frame(&model, width, height)
            }
            Content::Recording => {
                let mut screen = Screen::new(self.colors, Origin::Recording);
                screen.draw_frame(&recorded(), width, height)
            }
        }
    }
}

/// Replays the example recording into a session. The other pictures don't need a session.
fn recorded() -> Session {
    let text = include_bytes!("../../tt-session/tests/example.ttrec");
    let mut session = Session::new(64 << 20);
    for observation in Reader::new(text.as_slice()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
    }
    session
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = io::stdout().lock();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--list"] => {
            for drawing in DRAWINGS {
                writeln!(out, "{}: {}", drawing.name, drawing.description)?;
            }
        }
        ["--into", directory] => write_all(Path::new(directory))?,
        [] => {
            write!(out, "{SYNTHETIC}")?;
            for drawing in DRAWINGS {
                writeln!(out, "\n{}: {}\n", drawing.name, drawing.description)?;
                terminal::print(&drawing.draw(), drawing.colors, &mut out)?;
            }
        }
        ref names => {
            for name in names {
                let drawing = DRAWINGS.iter().find(|drawing| drawing.name == *name);
                let drawing = drawing.ok_or_else(|| {
                    io::Error::other(format!("There is no picture named {name}."))
                })?;
                terminal::print(&drawing.draw(), drawing.colors, &mut out)?;
            }
        }
    }
    out.flush()
}

fn write_all(directory: &Path) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let mut index = format!(
        "{SYNTHETIC}NAME.txt contains the picture as plain text, NAME.ansi with colors for a terminal.\n\n"
    );
    for drawing in DRAWINGS {
        let Drawing {
            name, description, ..
        } = drawing;
        let picture = drawing.draw();
        for (ending, colors) in [("txt", ColorSupport::None), ("ansi", drawing.colors)] {
            let mut file = Vec::new();
            terminal::print(&picture, colors, &mut file)?;
            std::fs::write(directory.join(format!("{name}.{ending}")), file)?;
        }
        index.push_str(&format!("{name}: {description}\n"));
    }
    std::fs::write(directory.join("index.txt"), index)
}
