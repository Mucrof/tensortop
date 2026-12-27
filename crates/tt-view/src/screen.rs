//! The state of the screen: handles keys and decides which picture to draw.

use ratatui::buffer::Buffer;
use tt_model::Model;
use tt_session::{ModelId, Pass, PassNumber, Session};

use crate::file;
use crate::frame_data::{DiskReadCache, FrameData, Neighbors, Selection, find_pass};
use crate::live::{Page, ViewSettings, draw, draw_full};
use crate::notes::Notes;
use crate::{passes, text};

/// How many colors the terminal supports.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ColorSupport {
    /// 24-bit color.
    Full,
    Ansi256,
    Ansi16,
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
pub enum Action {
    Continue,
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
    colors: ColorSupport,
    origin: Origin,
    selection: Selection,
    /// The model that `settings` refers to.
    model: Option<ModelId>,
    settings: ViewSettings,
    notes: Notes,
    disk_reads: DiskReadCache,
    /// Another engine has started, but the user has selected a pass of this one.
    has_next: bool,
}

impl Screen {
    pub fn new(colors: ColorSupport, origin: Origin) -> Screen {
        Screen {
            colors,
            origin,
            selection: Selection::default(),
            model: None,
            settings: ViewSettings::default(),
            notes: Notes::default(),
            disk_reads: DiskReadCache::default(),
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
    pub fn select_pass(&mut self, model: ModelId, pass: PassNumber) {
        self.selection.pass = Some((model, pass));
    }

    /// Call this when there is a session for another engine. Returns whether to show that one from
    /// now on. If the user has selected a pass, the current session stays on the screen. Otherwise
    /// the selection and the cached numbers are reset, because they belong to the old session.
    pub fn switch_to_next_engine(&mut self) -> bool {
        self.has_next = self.selection.pass.is_some();
        if !self.has_next {
            self.selection = Selection::default();
            self.model = None;
            self.disk_reads = DiskReadCache::default();
        }
        !self.has_next
    }

    pub fn handle_key(&mut self, key: Key, session: &Session) -> Action {
        self.update_selection(session);
        match key {
            Key::Character('q') => return Action::Quit,
            Key::Character('?') => self.settings.toggle_page(Page::Help),
            Key::Character('s') => self.settings.toggle_page(Page::Sources),
            Key::Character('p') => self.settings.toggle_page(Page::Passes),
            Key::Character(' ') => {
                self.selection.pass = match self.selection.pass {
                    Some(_) => None,
                    None => self
                        .shown_pass(session)
                        .map(|pass| (pass.model, pass.number)),
                };
            }
            Key::Left => self.step(session, Step::Back),
            Key::Right => self.step(session, Step::Forward),
            Key::End => self.selection.pass = None,
            // The latest pass is at the top of the list, so up means forward in time.
            Key::Up if self.settings.page == Page::Passes => self.step(session, Step::Forward),
            Key::Down if self.settings.page == Page::Passes => self.step(session, Step::Back),
            Key::Up | Key::Down | Key::Enter | Key::Escape => self.settings.navigate(key),
            _ if self.settings.page != Page::Map => {}
            Key::Character('w') => self.settings.window = !self.settings.window,
            Key::Character('t') => {
                let is_shown = text::is_shown(&self.settings, session.sources());
                self.settings.show_text = Some(!is_shown);
            }
            Key::Character('m') => self.next_model(session),
            Key::Character('h') if self.supports_half_rows() => {
                self.settings.half_rows = !self.settings.half_rows
            }
            Key::Character(_) => {}
        }
        Action::Continue
    }

    /// The caller only needs to lock the session during this call, not while it writes the picture
    /// to the terminal. It must always pass the same session until
    /// [`Screen::switch_to_next_engine`] returns true, because the disk reads of old passes are
    /// cached.
    pub fn draw_frame(&mut self, session: &Session, width: u16, height: u16) -> Buffer {
        self.draw(session, (width, height), |frame, settings, colors| {
            draw(&frame, settings, colors, width, height)
        })
    }

    /// Draws the whole map and the text around it, without key hints, for output that isn't a
    /// terminal.
    pub fn draw_full(&mut self, session: &Session, width: u16) -> Buffer {
        self.draw(session, (width, 0), |mut frame, settings, colors| {
            frame.printed = true;
            draw_full(&frame, settings, colors, width)
        })
    }

    fn draw(
        &mut self,
        session: &Session,
        (width, height): (u16, u16),
        draw: impl FnOnce(FrameData, &mut ViewSettings, ColorSupport) -> Buffer,
    ) -> Buffer {
        self.update_selection(session);
        let around = match self.settings.page {
            Page::Passes => passes::neighbors(height),
            Page::Map if text::is_shown(&self.settings, session.sources()) => Neighbors {
                before: text::PREVIOUS_PASSES,
                after: 0,
            },
            _ => Neighbors::for_bars(width),
        };
        let notes = self.notes.state();
        let mut frame = FrameData::of(
            session,
            self.origin,
            self.selection,
            around,
            notes,
            &self.disk_reads,
        );
        frame.has_next = self.has_next;
        draw(frame, &mut self.settings, self.colors)
    }

    fn shown_pass<'a>(&self, session: &'a Session) -> Option<&'a Pass> {
        self.selection.pass(session, self.selection.model(session)?)
    }

    /// Selects the pass before or after the shown one. If there is none, selects the shown one.
    fn step(&mut self, session: &Session, step: Step) {
        let Some(shown) = self.shown_pass(session) else {
            return;
        };
        let model = shown.model;
        let next = match step {
            Step::Back => shown.number.0.checked_sub(1),
            Step::Forward if self.selection.pass.is_none() => None,
            Step::Forward => shown.number.0.checked_add(1),
        };
        let next = next.and_then(|next| find_pass(session, model, PassNumber(next)));
        self.selection.pass = Some((model, next.unwrap_or(shown).number));
    }

    /// Switches to the next model. If the shown model is the last one or no longer loaded, this is
    /// the first one.
    fn next_model(&mut self, session: &Session) {
        let models = session.models();
        let shown = self.selection.model(session);
        let index = models.iter().position(|model| Some(*model) == shown);
        let next = index.and_then(|index| models.get(index + 1));
        self.selection = Selection {
            model: next.or(models.first()).copied(),
            pass: None,
        };
    }

    /// Models can be loaded and unloaded between two keys or two pictures. If a different model is
    /// shown now, this resets the selected layer, the scroll position and the legend.
    fn update_selection(&mut self, session: &Session) {
        self.selection = self.selection.validated(session);
        let model = self.selection.model(session);
        if self.model != model {
            self.model = model;
            self.settings.reset_map();
        }
    }

    /// Half-height rows show usage by brightness, which takes a terminal with many colors.
    fn supports_half_rows(&self) -> bool {
        matches!(self.colors, ColorSupport::Full | ColorSupport::Ansi256)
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
    settings: ViewSettings,
}

impl FileScreen {
    /// The argument is ignored, because this map only uses bright and dim text.
    pub fn new(_: ColorSupport) -> FileScreen {
        FileScreen {
            settings: ViewSettings::default(),
        }
    }

    pub fn handle_key(&mut self, key: Key, _model: &Model) -> Action {
        match key {
            Key::Character('q') => return Action::Quit,
            Key::Character('?') => self.settings.toggle_page(Page::Help),
            _ => self.settings.navigate(key),
        }
        Action::Continue
    }

    pub fn draw_frame(&mut self, model: &Model, width: u16, height: u16) -> Buffer {
        file::draw_page(model, &mut self.settings, width, height)
    }

    /// Draws the whole map and the text around it, without key hints, for output that isn't a
    /// terminal.
    pub fn draw_full(&self, model: &Model, width: u16) -> Buffer {
        file::draw_full(model, width)
    }
}
