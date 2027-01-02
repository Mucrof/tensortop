//! The terminal UI and the printed reports: the map of a model, the text around it, and the pages
//! about passes and data sources.
//!
//! A picture is drawn in three steps. First, a layout lists the cells, each with its position and
//! the pieces of the model that it covers. Then the session is queried for facts about these
//! pieces. Finally, the view turns the facts into a symbol and a color. A table in `symbols`
//! defines the priority, the character and the description of every symbol. The same input always
//! produces the same picture. Only [`terminal`] deals with a real terminal.

#![forbid(unsafe_code)]

mod canvas;
pub mod doctor;
pub mod engines;
mod file;
mod footer;
mod format;
mod frame_data;
#[cfg(test)]
mod generated;
mod header;
mod help;
mod layer;
mod layout;
mod legend;
mod live;
mod map;
mod map_cells;
mod map_text;
mod notes;
mod palette;
mod passes;
pub mod report;
mod screen;
mod sessions;
pub mod show;
mod sources;
mod state;
mod strip;
mod symbols;
mod tensor;
pub mod terminal;
mod text;

pub use frame_data::{
    DiskReads, FrameData, PassQuery, PieceQuery, RangeUsage, ShownModel, all_tensors,
};
pub use live::{Page, ViewSettings, draw};
pub use notes::Notes;
pub use screen::{Action, ColorSupport, FileScreen, Key, Origin, Screen};
pub use sessions::Sessions;
pub use state::{no_accesses_message, no_encoders_message, no_tensors_message, recording_messages};
