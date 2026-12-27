//! The state of the screen: handles keys and decides which picture to draw.

use ratatui::buffer::Buffer;
use tt_model::Model;
use tt_session::{ModelNo, Pass, PassNo, Session};

use crate::file;
use crate::live::{Look, Page, picture, printed};
use crate::moment::{Around, Choice, Moment, Told, find};
use crate::notes::Notes;
use crate::{passes, text};

/// How many colors the terminal supports.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Colours {
    /// 24-bit color.
    Full,
    Of256,
    Of16,
    None,
}

/// A key press, independent of the terminal library.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    End,
    Enter,
    Escape,
    /// Any printable character, including space.
    Character(char),
}

/// What to do after a key press.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Wish {
    GoOn,
    Quit,
}

/// Where the observations come from. The title shows this.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Origin {
    Live,
    Recording,
}

/// The screen for a session, either live or from a recording.
#[derive(Debug)]
pub struct Screen {
    colours: Colours,
    origin: Origin,
    choice: Choice,
    /// The model that `look` refers to.
    model: Option<ModelNo>,
    look: Look,
    notes: Notes,
    told: Told,
    /// Another engine has started, but the user has selected a pass of this one.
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

    /// Returns a handle for messages that don't come from the session, such as that a recording
    /// breaks off. It can be used from any thread. Get it before the screen starts to run, because
    /// that takes ownership of the screen.
    pub fn notes(&self) -> Notes {
        self.notes.clone()
    }

    /// Shows this pass until a key or another call changes that, even if the engine unloads the
    /// model in the meantime. If the pass is no longer kept, the oldest one after it is shown.
    pub fn stay_at(&mut self, model: ModelNo, pass: PassNo) {
        self.choice.pass = Some((model, pass));
    }

    /// Call this when there is a session for another engine. Returns whether to show that one from
    /// now on. If the user has selected a pass, the current session stays on the screen. Otherwise
    /// the selection and the cached numbers are reset, because they belong to the old session.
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
            // The latest pass is at the top of the list, so up means forward in time.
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

    /// The caller only needs to lock the session during this call, not while it writes the picture
    /// to the terminal. It must always pass the same session until [`Screen::turns_to_next`]
    /// returns true, because the disk reads of old passes are cached.
    pub fn picture(&mut self, session: &Session, width: u16, height: u16) -> Buffer {
        self.draw(session, (width, height), |moment, look, colours| {
            picture(&moment, look, colours, width, height)
        })
    }

    /// Draws the whole map and the text around it, without key hints, for output that isn't a
    /// terminal.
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

    /// Selects the pass before or after the shown one. If there is none, selects the shown one.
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

    /// Switches to the next model. If the shown model is the last one or no longer loaded, this is
    /// the first one.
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

    /// Models can be loaded and unloaded between two keys or two pictures. If a different model is
    /// shown now, this resets the selected layer, the scroll position and the legend.
    fn catch_up(&mut self, session: &Session) {
        self.choice = self.choice.as_far_as_known(session);
        let model = self.choice.model(session);
        if self.model != model {
            self.model = model;
            self.look.forget_the_map();
        }
    }

    /// Half-height rows show usage by brightness, which takes a terminal with many colors.
    fn has_halves(&self) -> bool {
        matches!(self.colours, Colours::Full | Colours::Of256)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    Back,
    Forward,
}

/// The screen for a model file, without an engine.
#[derive(Debug)]
pub struct FileScreen {
    look: Look,
}

impl FileScreen {
    /// The argument is ignored, because this map only uses bright and dim text.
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

    /// Draws the whole map and the text around it, without key hints, for output that isn't a
    /// terminal.
    pub fn printed(&self, model: &Model, width: u16) -> Buffer {
        file::printed(model, width)
    }
}
