//! What a key does, and which picture is drawn.

use ratatui::buffer::Buffer;
use tt_model::Model;
use tt_session::{ModelNo, Pass, PassNo, Session};

use crate::file;
use crate::live::{Look, Page, picture, printed};
use crate::moment::{Around, Choice, Moment, Told, find};
use crate::notes::Notes;
use crate::{passes, text};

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
    /// The model that the look is about.
    model: Option<ModelNo>,
    look: Look,
    notes: Notes,
    told: Told,
    /// Another engine has come, and the user still looks back at this one.
    has_next: bool,
}

impl Screen {
    pub fn new(colours: Colours, origin: Origin) -> Screen {
        Screen {
            colours,
            origin,
            choice: Choice::default(),
            model: None,
            look: Look::default(),
            notes: Notes::default(),
            told: Told::default(),
            has_next: false,
        }
    }

    /// For sentences that do not come from the session, such as that a recording breaks off. The
    /// screen is given away when it begins to run, so take this before, and use it from any thread.
    pub fn notes(&self) -> Notes {
        self.notes.clone()
    }

    /// Shows this pass until a key or another call changes that, also when the engine gives the model
    /// back meanwhile. When it is not kept, the oldest one after it is shown.
    pub fn stay_at(&mut self, model: ModelNo, pass: PassNo) {
        self.choice.pass = Some((model, pass));
    }

    /// There is a session about another engine. The answer says whether that one is shown from now on.
    /// What was chosen and counted in the last one means nothing there. As long as the user looks back at
    /// a pass, the last one stays.
    pub fn turns_to_next(&mut self) -> bool {
        self.has_next = self.choice.pass.is_some();
        if !self.has_next {
            self.choice = Choice::default();
            self.model = None;
            self.told = Told::default();
        }
        !self.has_next
    }

    pub fn press(&mut self, key: Key, session: &Session) -> Wish {
        self.catch_up(session);
        match key {
            Key::Character('q') => return Wish::Quit,
            Key::Character('?') => self.look.turn_to(Page::Help),
            Key::Character('s') => self.look.turn_to(Page::Sources),
            Key::Character('p') => self.look.turn_to(Page::Passes),
            Key::Character(' ') => {
                self.choice.pass = match self.choice.pass {
                    Some(_) => None,
                    None => self.shown(session).map(|pass| (pass.model, pass.no)),
                };
            }
            Key::Left => self.step(session, Step::Back),
            Key::Right => self.step(session, Step::Forward),
            Key::End => self.choice.pass = None,
            // The latest pass stands at the top of the list.
            Key::Up if self.look.page == Page::Passes => self.step(session, Step::Forward),
            Key::Down if self.look.page == Page::Passes => self.step(session, Step::Back),
            Key::Up | Key::Down | Key::Enter | Key::Escape => self.look.go(key),
            _ if self.look.page != Page::Map => {}
            Key::Character('w') => self.look.window = !self.look.window,
            Key::Character('t') => {
                let is_shown = text::is_shown(&self.look, session.sources());
                self.look.text = Some(!is_shown);
            }
            Key::Character('m') => self.next_model(session),
            Key::Character('h') if self.has_halves() => self.look.halves = !self.look.halves,
            Key::Character(_) => {}
        }
        Wish::GoOn
    }

    /// The caller holds the session only while this runs, and writes the picture to the terminal
    /// afterwards. It has to be the same session every time, until [`Screen::turns_to_next`] says
    /// otherwise: what an old pass read is asked once.
    pub fn picture(&mut self, session: &Session, width: u16, height: u16) -> Buffer {
        self.draw(session, (width, height), |moment, look, colours| {
            picture(&moment, look, colours, width, height)
        })
    }

    /// All of the map with the words around it, and no keys: for an output that is no terminal.
    pub fn printed(&mut self, session: &Session, width: u16) -> Buffer {
        self.draw(session, (width, 0), |mut moment, look, colours| {
            moment.printed = true;
            printed(&moment, look, colours, width)
        })
    }

    fn draw(
        &mut self,
        session: &Session,
        (width, height): (u16, u16),
        draw: impl FnOnce(Moment, &mut Look, Colours) -> Buffer,
    ) -> Buffer {
        self.catch_up(session);
        let around = match self.look.page {
            Page::Passes => passes::around(height),
            Page::Map if text::is_shown(&self.look, session.sources()) => Around {
                before: text::PASSES_BEFORE,
                behind: 0,
            },
            _ => Around::for_bars(width),
        };
        let noted = self.notes.noted();
        let mut moment = Moment::of(session, self.origin, self.choice, around, noted, &self.told);
        moment.has_next = self.has_next;
        draw(moment, &mut self.look, self.colours)
    }

    fn shown<'a>(&self, session: &'a Session) -> Option<&'a Pass> {
        self.choice.pass(session, self.choice.model(session)?)
    }

    /// Goes to the pass before or behind the one that is shown, and stays there.
    fn step(&mut self, session: &Session, step: Step) {
        let Some(shown) = self.shown(session) else {
            return;
        };
        let model = shown.model;
        let next = match step {
            Step::Back => shown.no.0.checked_sub(1),
            Step::Forward if self.choice.pass.is_none() => None,
            Step::Forward => shown.no.0.checked_add(1),
        };
        let next = next.and_then(|next| find(session, model, PassNo(next)));
        self.choice.pass = Some((model, next.unwrap_or(shown).no));
    }

    /// From a model that is not loaded any more this leads to the first of those that are.
    fn next_model(&mut self, session: &Session) {
        let models = session.models();
        let shown = self.choice.model(session);
        let place = models.iter().position(|model| Some(*model) == shown);
        let next = place.and_then(|place| models.get(place + 1));
        self.choice = Choice {
            model: next.or(models.first()).copied(),
            pass: None,
        };
    }

    /// Models come and go between two keys and between two pictures. Another one has other layers,
    /// and other signs on its map.
    fn catch_up(&mut self, session: &Session) {
        self.choice = self.choice.as_far_as_known(session);
        let model = self.choice.model(session);
        if self.model != model {
            self.model = model;
            self.look.forget_the_map();
        }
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
    look: Look,
}

impl FileScreen {
    /// This map needs no colours: bright and dim say what there is to say.
    pub fn new(_: Colours) -> FileScreen {
        FileScreen {
            look: Look::default(),
        }
    }

    pub fn press(&mut self, key: Key, _model: &Model) -> Wish {
        match key {
            Key::Character('q') => return Wish::Quit,
            Key::Character('?') => self.look.turn_to(Page::Help),
            _ => self.look.go(key),
        }
        Wish::GoOn
    }

    pub fn picture(&mut self, model: &Model, width: u16, height: u16) -> Buffer {
        file::picture(model, &mut self.look, width, height)
    }

    /// All of the map with the words around it, and no keys: for an output that is no terminal.
    pub fn printed(&self, model: &Model, width: u16) -> Buffer {
        file::printed(model, width)
    }
}
