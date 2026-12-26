//! What a key does, and which picture is drawn.

use ratatui::buffer::Buffer;
use tt_model::Model;
use tt_session::{Pass, PassNo, Session};

use crate::file;
use crate::live::{Look, Page, picture};
use crate::moment::{Around, Choice, Moment};
use crate::notes::Notes;
use crate::{help, passes};

/// How many colours the terminal has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Colours {
    /// 24 bits for each.
    Full,
    Of256,
    Of16,
    None,
}

/// A key as the screen understands it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    End,
    Enter,
    Escape,
    /// Any printed character, the space included.
    Character(char),
}

/// What the screen wants after a key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Wish {
    GoOn,
    Quit,
}

/// Where the observations come from. The screen says so.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Origin {
    Live,
    Recording,
}

/// The screen that follows a session.
#[derive(Debug)]
pub struct Screen {
    colours: Colours,
    origin: Origin,
    choice: Choice,
    look: Look,
    notes: Notes,
}

impl Screen {
    pub fn new(colours: Colours, origin: Origin) -> Screen {
        Screen {
            colours,
            origin,
            choice: Choice::default(),
            look: Look::default(),
            notes: Notes::default(),
        }
    }

    /// For sentences that do not come from the session, such as that a recording breaks off. The
    /// screen is given away when it begins to run, so take this before, and use it from any thread.
    pub fn notes(&self) -> Notes {
        self.notes.clone()
    }

    /// Shows this pass until a key or another call changes that. When it is not kept, the oldest one
    /// after it is shown.
    pub fn stay_at(&mut self, pass: PassNo) {
        self.choice.pass = Some(pass);
    }

    pub fn press(&mut self, key: Key, session: &Session) -> Wish {
        match key {
            Key::Character('q') => return Wish::Quit,
            Key::Character('?') => self.turn_to(Page::Help),
            Key::Character('s') => self.turn_to(Page::Sources),
            Key::Character('p') => self.turn_to(Page::Passes),
            Key::Escape | Key::Enter => self.look.page = Page::Map,
            Key::Character(' ') => {
                self.choice.pass = match self.choice.pass {
                    Some(_) => None,
                    None => self.shown(session).map(|pass| pass.no),
                };
            }
            Key::Left => self.step(session, Step::Back),
            Key::Right => self.step(session, Step::Forward),
            Key::End => self.choice.pass = None,
            // The latest pass stands at the top of the list.
            Key::Up if self.look.page == Page::Passes => self.step(session, Step::Forward),
            Key::Down if self.look.page == Page::Passes => self.step(session, Step::Back),
            _ if self.look.page != Page::Map => {}
            Key::Up => self.look.top = self.look.top.saturating_sub(self.look.layers_in_a_row()),
            Key::Down => self.look.top = self.look.top.saturating_add(self.look.layers_in_a_row()),
            Key::Character('w') => self.look.window = !self.look.window,
            Key::Character('m') => self.next_model(session),
            Key::Character('h') if self.has_halves() => self.look.halves = !self.look.halves,
            Key::Character(_) => {}
        }
        Wish::GoOn
    }

    /// The caller holds the session only while this runs, and writes the picture to the terminal
    /// afterwards.
    pub fn picture(&mut self, session: &Session, width: u16, height: u16) -> Buffer {
        let around = match self.look.page {
            Page::Passes => passes::around(height),
            Page::Map | Page::Sources | Page::Help => Around::for_bars(width),
        };
        let moment = Moment::of(
            session,
            self.origin,
            self.choice,
            around,
            self.notes.noted(),
        );
        picture(&moment, &mut self.look, self.colours, width, height)
    }

    /// Opens a page, or leaves it when it is open.
    fn turn_to(&mut self, page: Page) {
        self.look.page = if self.look.page == page {
            Page::Map
        } else {
            page
        };
    }

    fn shown<'a>(&self, session: &'a Session) -> Option<&'a Pass> {
        let (model, ..) = self.choice.model(session)?;
        self.choice.pass(session, model)
    }

    /// Goes to the pass before or behind the one that is shown, and stays there.
    fn step(&mut self, session: &Session, step: Step) {
        let model = self.choice.model(session).map(|(model, ..)| model);
        let Some((model, shown)) = model.zip(self.shown(session)) else {
            return;
        };
        let mut passes = session.passes(model);
        let next = match step {
            Step::Back => passes.rfind(|pass| pass.no < shown.no),
            Step::Forward if self.choice.pass.is_none() => None,
            Step::Forward => passes.find(|pass| pass.no > shown.no),
        };
        self.choice.pass = Some(next.unwrap_or(shown).no);
    }

    /// Passes are counted for every model on its own, so the pass that was chosen means nothing to
    /// the next one.
    fn next_model(&mut self, session: &Session) {
        let models = session.models();
        let next = self.choice.model(session).map(|(_, place, _)| place + 1);
        let next = next.and_then(|next| models.get(next)).or(models.first());
        self.choice = Choice {
            model: next.copied(),
            pass: None,
        };
        self.look.forget_the_map();
    }

    /// Two layers in a row need colours that differ in their brightness.
    fn has_halves(&self) -> bool {
        matches!(self.colours, Colours::Full | Colours::Of256)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    Back,
    Forward,
}

/// The screen that shows a model file without an engine.
#[derive(Debug)]
pub struct FileScreen {
    /// The place of the first layer that is shown.
    top: usize,
    help: bool,
}

impl FileScreen {
    /// This map needs no colours: bright and dim say what there is to say.
    pub fn new(_: Colours) -> FileScreen {
        FileScreen {
            top: 0,
            help: false,
        }
    }

    pub fn press(&mut self, key: Key, _model: &Model) -> Wish {
        match key {
            Key::Character('q') => return Wish::Quit,
            Key::Character('?') => self.help = !self.help,
            Key::Escape | Key::Enter => self.help = false,
            _ if self.help => {}
            Key::Up => self.top = self.top.saturating_sub(1),
            Key::Down => self.top = self.top.saturating_add(1),
            _ => {}
        }
        Wish::GoOn
    }

    pub fn picture(&mut self, model: &Model, width: u16, height: u16) -> Buffer {
        if self.help {
            help::of_a_file(model, width, height)
        } else {
            file::picture(model, &mut self.top, width, height)
        }
    }

    /// All of the map with the words around it, and no keys: for an output that is no terminal.
    pub fn printed(&self, model: &Model, width: u16) -> Buffer {
        file::printed(model, width)
    }
}
