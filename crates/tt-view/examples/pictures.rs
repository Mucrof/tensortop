//! Draws the views of the program, from facts that nobody measured.
//!
//! `cargo run -p tt-view --example pictures` prints all of them, and with names behind `--` only
//! those. `--list` prints the names. `--into DIRECTORY` writes each into two files, with colours
//! and without, and a list of them all. Whoever wants another look changes the crate and draws them
//! again: no engine is needed.

// Whoever draws with this wants to see at once what is wrong.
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
    /// A model at work, and what the user has chosen to see of it.
    Running(fn() -> Scene, fn(&mut Look)),
    /// A model file, and the keys that somebody has pressed.
    File(fn() -> tt_model::Model, &'static [Key]),
    /// The recording that lies beside the tests of the session, after its last line.
    Recording,
}

const MADE_UP: &str = "\
The models are real ones, and what they do here is made up: chance chose the experts, and the
memory follows from that. Nobody measured any of these numbers.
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

/// Someone has pressed the arrow until the mark stood here.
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
        "less-memory-than-the-model",
        "One token of OLMoE with less memory than it wants: which experts it used, and which of them had to come from the disk.",
        Of::Running(scenes::low_memory, map),
    ),
    Drawing {
        name: "the-text",
        about: "The same model, and the text that it reads and writes. The word of this token stands out.",
        of: Of::Running(scenes::text, map),
        size: (80, 36),
        colours: Colours::Full,
    },
    small(
        "last-64-passes",
        "The same model: how many of the last 64 tokens used each expert.",
        Of::Running(scenes::low_memory, window),
    ),
    small(
        "two-layers-in-a-row",
        "DeepSeek-V3 with two layers in each row: the brightness says what was used, the colour where it is.",
        Of::Running(scenes::deepseek, halves),
    ),
    small(
        "four-experts-in-a-cell",
        "DeepSeek-V3 in a small window, with four of its 256 experts in each cell.",
        Of::Running(scenes::deepseek, map),
    ),
    Drawing {
        name: "deepseek-in-a-large-window",
        about: "DeepSeek-V3, 380 GiB, on a machine with 150 GiB for it: all 61 layers and 15,000 experts at once.",
        of: Of::Running(scenes::deepseek, map),
        size: (150, 71),
        colours: Colours::Full,
    },
    small(
        "copies-beside-the-file",
        "OLMoE with the usual options: the engine reads copies, and the file lies in RAM unused beside them.",
        Of::Running(scenes::copies, map),
    ),
    small(
        "no-experts",
        "Llama 3.1 8B, a model without experts: where each layer lies.",
        Of::Running(scenes::dense, map),
    ),
    small(
        "all-on-the-gpu",
        "gpt-oss-120b on a machine whose GPU has 64 GiB: the place of everything is known, the choice of the experts is not.",
        Of::Running(scenes::on_the_gpu, map),
    ),
    small(
        "experts-on-the-cpu",
        "The same model with --cpu-moe: the GPU has the rest, and the experts can be seen.",
        Of::Running(scenes::experts_on_the_cpu, map),
    ),
    small(
        "reading-a-prompt",
        "A pass that reads 512 tokens of a prompt uses nearly every expert.",
        Of::Running(scenes::prompt, map),
    ),
    small(
        "with-a-helper-model",
        "A small model proposes tokens, and the large one checks four of them in each pass.",
        Of::Running(scenes::helper, map),
    ),
    small(
        "two-passes-share-a-number",
        "Two passes were too quick to tell apart what each had read from the disk.",
        Of::Running(scenes::shared_disk, map),
    ),
    small(
        "nobody-saw-what-was-used",
        "The same, and the second one has no end. So nobody knows how much of it was used.",
        Of::Running(scenes::shared_without_an_end, map),
    ),
    small(
        "a-chosen-layer",
        "The arrows choose a layer, and the map moves along.",
        Of::Running(scenes::low_memory, chosen),
    ),
    small(
        "layer",
        "The key enter: the tensors of the chosen layer, and how often each of its experts was used.",
        Of::Running(scenes::low_memory, layer),
    ),
    small(
        "layer-with-copies",
        "The same layer when the engine reads most of it from copies.",
        Of::Running(scenes::copies, layer),
    ),
    small(
        "layer-of-many-tensors",
        "A layer of gpt-oss-120b, whose list is longer than the window.",
        Of::Running(scenes::experts_on_the_cpu, layer),
    ),
    small(
        "tensor",
        "The key enter once more: which pages of the chosen tensor are in RAM, expert by expert.",
        Of::Running(scenes::low_memory, tensor),
    ),
    small(
        "tensor-with-128-experts",
        "Too many experts for so small a window: every cell stands for one of them.",
        Of::Running(scenes::experts_on_the_cpu, tensor),
    ),
    small(
        "tensor-without-experts",
        "A copy that the engine has made of a matrix.",
        Of::Running(scenes::dense, tensor),
    ),
    small(
        "outside-the-layers",
        "What belongs to no layer has such a page as well.",
        Of::Running(scenes::low_memory, end),
    ),
    small(
        "list-of-passes",
        "The key p: every pass with its time, what it used, and what it read from the disk.",
        Of::Running(scenes::low_memory, passes),
    ),
    small(
        "sources",
        "The key s: what can be told about this engine, from where, and why not more.",
        Of::Running(scenes::copies, sources),
    ),
    small(
        "help",
        "The key ?: every sign, colour, column and key.",
        Of::Running(scenes::low_memory, help),
    ),
    small(
        "waiting",
        "Attached, and the engine has not worked yet.",
        Of::Running(scenes::waiting, map),
    ),
    small(
        "working",
        "A long prompt is being read, and the numbers grow while it is.",
        Of::Running(scenes::working, map),
    ),
    small(
        "idle",
        "The engine waits for a request.",
        Of::Running(scenes::idle, map),
    ),
    small(
        "end-not-seen",
        "Nobody saw the end of this pass, as of the first ones after attaching.",
        Of::Running(scenes::end_not_seen, map),
    ),
    small(
        "busy-without-passes",
        "The engine computes something, but no pass.",
        Of::Running(scenes::no_passes, map),
    ),
    small(
        "no-model",
        "The program runs and has no model loaded.",
        Of::Running(scenes::no_model, map),
    ),
    small(
        "loading",
        "Another model is being loaded.",
        Of::Running(scenes::loading, map),
    ),
    small(
        "ended",
        "The engine is gone, and its last passes can still be looked at.",
        Of::Running(scenes::ended, map),
    ),
    small(
        "looking-back",
        "Paused at a pass that is over, while the engine works on.",
        Of::Running(scenes::paused, map),
    ),
    small(
        "recording-breaks-off",
        "A recording whose end is missing.",
        Of::Running(scenes::cut_recording, map),
    ),
    small(
        "not-followed",
        "tensortop had to stop looking, and says so.",
        Of::Running(scenes::not_followed, map),
    ),
    small(
        "less-is-known",
        "An engine whose structures are not the known ones: everything else still works.",
        Of::Running(scenes::sources_missing, map),
    ),
    small(
        "less-is-known-sources",
        "The same engine under the key s.",
        Of::Running(scenes::sources_missing, sources),
    ),
    small(
        "something-was-lost",
        "Some observations are missing, and there is a second model.",
        Of::Running(scenes::losses, map),
    ),
    small(
        "every-place-at-once",
        "A small made-up recording, played through the real session: parts in the file, in copies and on the GPU.",
        Of::Recording,
    ),
    small(
        "file-with-experts",
        "OLMoE as a file, without an engine: what one token reads, and what is copied at load.",
        Of::File(models::olmoe, &[]),
    ),
    small(
        "layer-of-a-file",
        "The tensors of its second layer, and where each begins in the file.",
        Of::File(
            models::olmoe,
            &[Key::Down, Key::Down, Key::Enter, Key::Down],
        ),
    ),
    small(
        "tensor-of-a-file",
        "One of these tensors, and what stands before and behind it.",
        Of::File(models::olmoe, &[Key::Enter, Key::Down, Key::Enter]),
    ),
    small(
        "file-without-experts",
        "Llama 3.1 8B as a file.",
        Of::File(models::dense, &[]),
    ),
    small(
        "file-of-a-large-model",
        "DeepSeek-V3 as a file. The map moves through its layers.",
        Of::File(models::deepseek, &[]),
    ),
    Drawing {
        name: "256-colours",
        about: "The first picture on a terminal with 256 colours.",
        of: Of::Running(scenes::low_memory, map),
        size: SMALL,
        colours: Colours::Of256,
    },
    Drawing {
        name: "16-colours",
        about: "The first picture with the 16 colours that every terminal has.",
        of: Of::Running(scenes::low_memory, map),
        size: SMALL,
        colours: Colours::Of16,
    },
    Drawing {
        name: "no-colours",
        about: "Copies without any colours: a letter at the start of a row says where most of it is.",
        of: Of::Running(scenes::copies, map),
        size: SMALL,
        colours: Colours::None,
    },
    Drawing {
        name: "window-too-small",
        about: "A window without room for a map.",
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

/// Everything that the recording holds, in a session. The pictures above need none.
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
                let drawing =
                    drawing.ok_or_else(|| io::Error::other(format!("There is no {name}")))?;
                terminal::print(&drawing.draw(), drawing.colours, &mut out)?;
            }
        }
    }
    out.flush()
}

fn write_all(directory: &Path) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let mut index = format!(
        "{MADE_UP}Each picture is a text (NAME.txt), and the same with its colours for a terminal:\n\
         cat NAME.ansi\n\n"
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
