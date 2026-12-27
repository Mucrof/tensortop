//! The terminal UI and the printed reports: the map of a model, the text around it, and the pages
//! about passes and data sources.
//!
//! A picture is drawn in three steps. First, a layout lists the cells, each with its position and
//! the pieces of the model that it covers. Then the session is queried for facts about these
//! pieces. Finally, the view turns the facts into a symbol and a color. A table in `signs` defines
//! the priority, the character and the description of every symbol. The same input always produces
//! the same picture. Only [`terminal`] deals with a real terminal.

#![forbid(unsafe_code)]

mod below;
mod beside;
pub mod doctor;
pub mod engines;
mod file;
#[cfg(test)]
mod generated;
mod head;
mod help;
mod layer;
mod layout;
mod legend;
mod live;
mod map;
mod moment;
mod notes;
mod palette;
mod paper;
mod passes;
mod screen;
mod seen;
mod sessions;
pub mod show;
mod signs;
mod sources;
mod state;
mod strip;
mod tensor;
pub mod terminal;
mod text;
mod words;

pub use live::{Look, Page, picture};
pub use moment::{Ask, AskPass, Loaded, Moment, ReadByPass, Total, everything};
pub use notes::Notes;
pub use screen::{Colours, FileScreen, Key, Origin, Screen, Wish};
pub use sessions::Sessions;
pub use state::sees_nothing;
