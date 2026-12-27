//! Everything that a person reads: the map of a model, the words around it, and the printed
//! reports.
//!
//! A picture is made in three steps. A layout lists the cells, each with its place, its pieces of
//! the model and its pass. The session gives the facts about them. One function for each view makes
//! a sign and a colour of the facts, with one table that holds the rank, the character and the
//! words of every sign. The same input always gives the same picture. Only [`terminal`] knows that
//! there is a terminal.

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
