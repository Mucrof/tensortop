//! Draws all views with simulated data, so no engine is needed. Useful for changing the look.
//!
//! `cargo run -p tt-view --example pictures` prints all pictures, or only those whose names are
//! given after `--`. `--list` prints the names. `--into DIRECTORY` writes each picture into two
//! files, with and without colors, and an index.

// Panicking is fine in an example.
#![allow(clippy::unwrap_used)]

#[path = "../tests/made_up/mod.rs"]
mod made_up;

use std::io::{self, Write};
use std::path::Path;

use made_up::{Scene, models, scenes};
use ratatui::buffer::Buffer;
use tt_session::Session;
use tt_session::recording::Reader;
use tt_view::{Colours, FileScreen, Key, Look, Origin, Page, Screen, picture, terminal};

struct Drawing {
    name: &'static str,
    about: &'static str,
    of: Of,
    size: (u16, u16),
    colours: Colours,
}

enum Of {
    /// A running model, and changes to what is shown.
    Running(fn() -> Scene, fn(&mut Look)),
    /// A model file, and the keys to press.
    File(fn() -> tt_model::Model, &'static [Key]),
    /// The example recording of tt-session, after its last line.
    Recording,
}

const MADE_UP: &str = "\
The models are real, but the usage is simulated: experts are chosen at random, and the contents of
the RAM follow from that. None of these numbers were measured.
";

const SMALL: (u16, u16) = (80, 24);

const fn small(name: &'static str, about: &'static str, of: Of) -> Drawing {
    Drawing {
        name,
        about,
        of,
        size: SMALL,
        colours: Colours::Full,
    }
}

fn map(_: &mut Look) {}

fn window(look: &mut Look) {
    look.window = true;
}

fn halves(look: &mut Look) {
    look.halves = true;
}

/// Selects the eighth layer.
fn chosen(look: &mut Look) {
    look.chosen = Some(7);
}

fn layer(look: &mut Look) {
    chosen(look);
    look.page = Page::Layer;
    look.tensor = 9;
}

fn tensor(look: &mut Look) {
    layer(look);
    look.page = Page::Tensor;
}

fn end(look: &mut Look) {
    layer(look);
    look.chosen = Some(usize::MAX);
}

fn passes(look: &mut Look) {
    look.page = Page::Passes;
}

fn sources(look: &mut Look) {
    look.page = Page::Sources;
}

fn help(look: &mut Look) {
    look.page = Page::Help;
}

const DRAWINGS: &[Drawing] = &[
    small(
        "low-memory",
        "One token of OLMoE on a machine with less RAM than the model needs, so some of the experts are read from disk.",
        Of::Running(scenes::low_memory, map),
    ),
    Drawing {
        name: "text",
        about: "The same model with its input and output text. The token of the shown pass is highlighted.",
        of: Of::Running(scenes::text, map),
        size: (80, 36),
        colours: Colours::Full,
    },
    small(
        "last-64-passes",
        "The same model. Shows how many of the last 64 passes used each expert.",
        Of::Running(scenes::low_memory, window),
    ),
    small(
        "two-layers-per-row",
        "DeepSeek-V3 with two layers per row. The brightness shows the usage, the color the location.",
        Of::Running(scenes::deepseek, halves),
    ),
    small(
        "four-experts-per-cell",
        "DeepSeek-V3 in a small window. Each cell represents four of its 256 experts.",
        Of::Running(scenes::deepseek, map),
    ),
    Drawing {
        name: "deepseek-large-window",
        about: "DeepSeek-V3 (380 GiB) on a machine with 150 GiB of free RAM: 61 layers and 15,000 experts on one screen.",
        of: Of::Running(scenes::deepseek, map),
        size: (150, 71),
        colours: Colours::Full,
    },
    small(
        "repacked-tensors",
        "OLMoE with default options. The engine reads repacked copies, while the file is still in the page cache.",
        Of::Running(scenes::copies, map),
    ),
    small(
        "dense-model",
        "Llama 3.1 8B, a dense model, with the location of each layer.",
        Of::Running(scenes::dense, map),
    ),
    small(
        "all-on-gpu",
        "gpt-oss-120b on a machine with 64 GiB of GPU memory. The locations are known, the expert usage isn't.",
        Of::Running(scenes::on_the_gpu, map),
    ),
    small(
        "experts-on-cpu",
        "The same model with --cpu-moe. The CPU computes the experts, so their usage is known.",
        Of::Running(scenes::experts_on_the_cpu, map),
    ),
    small(
        "prompt",
        "A pass that processes 512 prompt tokens uses nearly every expert.",
        Of::Running(scenes::prompt, map),
    ),
    small(
        "draft-model",
        "Speculative decoding: a small model drafts tokens, and the large one verifies four of them per pass.",
        Of::Running(scenes::helper, map),
    ),
    small(
        "shared-disk-reads",
        "Two passes ran in such quick succession that their disk reads can't be told apart.",
        Of::Running(scenes::shared_disk, map),
    ),
    small(
        "shared-disk-reads-incomplete",
        "The same, but the end of the second pass is missing, so it's unknown how much of the data was used.",
        Of::Running(scenes::shared_without_an_end, map),
    ),
    small(
        "selected-layer",
        "The arrow keys select a layer, and the map scrolls with the selection.",
        Of::Running(scenes::low_memory, chosen),
    ),
    small(
        "layer",
        "Enter opens the selected layer: its tensors, and how often each expert was used.",
        Of::Running(scenes::low_memory, layer),
    ),
    small(
        "layer-with-copies",
        "The same layer when most of it is repacked.",
        Of::Running(scenes::copies, layer),
    ),
    small(
        "layer-with-many-tensors",
        "A layer of gpt-oss-120b with more tensors than the window has rows.",
        Of::Running(scenes::experts_on_the_cpu, layer),
    ),
    small(
        "tensor",
        "Enter opens the selected tensor. The strip shows which of its pages are in RAM, separately for each expert.",
        Of::Running(scenes::low_memory, tensor),
    ),
    small(
        "tensor-with-128-experts",
        "With this many experts in a small window, each cell represents one expert.",
        Of::Running(scenes::experts_on_the_cpu, tensor),
    ),
    small(
        "tensor-without-experts",
        "A repacked attention matrix.",
        Of::Running(scenes::dense, tensor),
    ),
    small(
        "non-layer-tensors",
        "Tensors that don't belong to a layer have their own page.",
        Of::Running(scenes::low_memory, end),
    ),
    small(
        "pass-list",
        "The p key opens the list of passes with the time, usage and disk reads of each one.",
        Of::Running(scenes::low_memory, passes),
    ),
    small(
        "sources",
        "The s key shows where the data comes from, and why some of it may be unavailable.",
        Of::Running(scenes::copies, sources),
    ),
    small(
        "help",
        "The ? key explains all symbols, colors, columns and keys.",
        Of::Running(scenes::low_memory, help),
    ),
    small(
        "waiting",
        "Attached to an engine that hasn't processed a request yet.",
        Of::Running(scenes::waiting, map),
    ),
    small(
        "working",
        "A long prompt is being processed. The numbers grow until the pass ends.",
        Of::Running(scenes::working, map),
    ),
    small(
        "idle",
        "The engine is waiting for a request.",
        Of::Running(scenes::idle, map),
    ),
    small(
        "missing-pass-end",
        "The end of this pass wasn't recorded, which can happen right after attaching.",
        Of::Running(scenes::end_not_seen, map),
    ),
    small(
        "no-passes",
        "The engine uses the CPU, but no pass was detected.",
        Of::Running(scenes::no_passes, map),
    ),
    small(
        "no-model",
        "The engine is running without a model.",
        Of::Running(scenes::no_model, map),
    ),
    small(
        "loading",
        "The engine is loading a model.",
        Of::Running(scenes::loading, map),
    ),
    small(
        "ended",
        "The engine has exited. Its last passes are still available.",
        Of::Running(scenes::ended, map),
    ),
    small(
        "paused",
        "Paused at an earlier pass while the engine continues.",
        Of::Running(scenes::paused, map),
    ),
    small(
        "truncated-recording",
        "A recording that ends in the middle.",
        Of::Running(scenes::cut_recording, map),
    ),
    small(
        "detached",
        "Tracing stopped because of an error, while the engine is still running.",
        Of::Running(scenes::not_followed, map),
    ),
    small(
        "missing-sources",
        "The data structures of this engine are unknown, so its expert usage is unavailable.",
        Of::Running(scenes::sources_missing, map),
    ),
    small(
        "missing-sources-page",
        "The sources page of the same engine.",
        Of::Running(scenes::sources_missing, sources),
    ),
    small(
        "lost-events",
        "Some events were lost. This engine also has a second model.",
        Of::Running(scenes::losses, map),
    ),
    small(
        "all-locations",
        "The synthetic example recording, replayed through a real session. It has tensors in the file, in copies and on the GPU.",
        Of::Recording,
    ),
    small(
        "file-with-experts",
        "The file of OLMoE without an engine: what one token reads, and how much is repacked at load.",
        Of::File(models::olmoe, &[]),
    ),
    small(
        "file-layer",
        "The tensors of its second layer and their offsets in the file.",
        Of::File(
            models::olmoe,
            &[Key::Down, Key::Down, Key::Enter, Key::Down],
        ),
    ),
    small(
        "file-tensor",
        "One of these tensors, and its neighbors in the file.",
        Of::File(models::olmoe, &[Key::Enter, Key::Down, Key::Enter]),
    ),
    small(
        "file-without-experts",
        "The file of Llama 3.1 8B.",
        Of::File(models::dense, &[]),
    ),
    small(
        "file-of-a-large-model",
        "The file of DeepSeek-V3. The map scrolls through its layers.",
        Of::File(models::deepseek, &[]),
    ),
    Drawing {
        name: "256-colors",
        about: "The first picture on a terminal with 256 colors.",
        of: Of::Running(scenes::low_memory, map),
        size: SMALL,
        colours: Colours::Of256,
    },
    Drawing {
        name: "16-colors",
        about: "The first picture on a terminal with 16 colors.",
        of: Of::Running(scenes::low_memory, map),
        size: SMALL,
        colours: Colours::Of16,
    },
    Drawing {
        name: "no-colors",
        about: "The repacked model without colors. A letter at the start of a row shows where most of it is.",
        of: Of::Running(scenes::copies, map),
        size: SMALL,
        colours: Colours::None,
    },
    Drawing {
        name: "window-too-small",
        about: "A window that is too small for the map.",
        of: Of::Running(scenes::low_memory, map),
        size: (60, 20),
        colours: Colours::Full,
    },
];

impl Drawing {
    fn draw(&self) -> Buffer {
        let (width, height) = self.size;
        match self.of {
            Of::Running(scene, choose) => {
                let mut look = Look::default();
                choose(&mut look);
                picture(&scene().moment(), &mut look, self.colours, width, height)
            }
            Of::File(model, keys) => {
                let (model, mut screen) = (model(), FileScreen::new(self.colours));
                for key in keys {
                    screen.press(*key, &model);
                }
                screen.picture(&model, width, height)
            }
            Of::Recording => {
                let mut screen = Screen::new(self.colours, Origin::Recording);
                screen.picture(&recorded(), width, height)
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
                writeln!(out, "{}: {}", drawing.name, drawing.about)?;
            }
        }
        ["--into", directory] => write_all(Path::new(directory))?,
        [] => {
            write!(out, "{MADE_UP}")?;
            for drawing in DRAWINGS {
                writeln!(out, "\n{}: {}\n", drawing.name, drawing.about)?;
                terminal::print(&drawing.draw(), drawing.colours, &mut out)?;
            }
        }
        ref names => {
            for name in names {
                let drawing = DRAWINGS.iter().find(|drawing| drawing.name == *name);
                let drawing = drawing.ok_or_else(|| {
                    io::Error::other(format!("There is no picture named {name}."))
                })?;
                terminal::print(&drawing.draw(), drawing.colours, &mut out)?;
            }
        }
    }
    out.flush()
}

fn write_all(directory: &Path) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let mut index = format!(
        "{MADE_UP}NAME.txt contains the picture as plain text, NAME.ansi with colors for a terminal.\n\n"
    );
    for drawing in DRAWINGS {
        let Drawing { name, about, .. } = drawing;
        let picture = drawing.draw();
        for (ending, colours) in [("txt", Colours::None), ("ansi", drawing.colours)] {
            let mut file = Vec::new();
            terminal::print(&picture, colours, &mut file)?;
            std::fs::write(directory.join(format!("{name}.{ending}")), file)?;
        }
        index.push_str(&format!("{name}: {about}\n"));
    }
    std::fs::write(directory.join("index.txt"), index)
}
