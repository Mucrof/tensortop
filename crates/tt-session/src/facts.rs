//! The answers of a session.

use crate::{CallNo, Home, ModelNo, Reason, Time};

/// The number of a pass, counted from 1 for every scheduler of a model.
///
/// Of every model, the passes of one scheduler count, the main one. The others are taken for helpers
/// that propose tokens, as a prediction head does. When an engine makes a new context over the same
/// model and does not come back to the old one, the new scheduler becomes the main one, and from
/// then on all of its passes count and none of the old one. That is so
///
/// - with its first pass since the last one of the main scheduler, when it reads more;
/// - with the second, when it reads as much, because two contexts can also work in turns;
/// - with the 65th, when it reads less, because no helper has so many passes in a row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PassNo(pub u64);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassKind {
    /// Every token asks for an output, as when an answer is generated.
    Generating,
    /// Reads a prompt.
    Prompt,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassEnd {
    /// It has not ended as far as anybody knows.
    Running,
    Took {
        ns: u64,
    },
    /// Nobody saw its end, but it is over: the next pass began, its model went away or was loaded
    /// again, or the engine ended or has done nothing for some seconds. An error can have ended the
    /// pass, or the record of its end was lost.
    BrokenOff,
}

/// What is known about a pass itself.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Pass {
    pub no: PassNo,
    pub call: CallNo,
    pub model: ModelNo,
    pub kind: PassKind,
    pub began: Time,
    pub end: PassEnd,
    pub tokens: u32,
    pub outputs: u32,
    /// So many passes of helpers have begun since the pass before this one, which is one of the same
    /// scheduler or of the one that was the main one then. 0 for a pass of a model that helps.
    pub helpers: u32,
    /// Other passes whose reading from the disk cannot be told apart from that of this one, helper
    /// passes not included.
    pub disk_shared_with: Vec<PassNo>,
    pub text: Option<String>,
}

/// An amount that is known, or of which only a lower bound is known.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Amount {
    Exactly(u64),
    AtLeast(u64),
}

impl Amount {
    /// So many bytes are known, and perhaps it was more.
    pub(crate) fn known(bytes: u64, may_be_more: bool) -> Amount {
        match may_be_more {
            true => Amount::AtLeast(bytes),
            false => Amount::Exactly(bytes),
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            Amount::Exactly(bytes) | Amount::AtLeast(bytes) => bytes,
        }
    }
}

impl Default for Amount {
    fn default() -> Amount {
        Amount::Exactly(0)
    }
}

/// Bytes that the engine reads from one place, by whether they are in RAM. What lies in a buffer of
/// the GPU counts as in RAM. Of what lies at an unknown place nobody knows it.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct AtHome {
    pub in_ram_bytes: u64,
    pub not_in_ram_bytes: u64,
    pub unknown_bytes: u64,
}

impl AtHome {
    pub fn bytes(&self) -> u64 {
        self.in_ram_bytes + self.not_in_ram_bytes + self.unknown_bytes
    }
}

/// The bytes at every home. A tensor that the engine reads in two places counts at both.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Homes {
    pub file: AtHome,
    pub converted: AtHome,
    pub copied: AtHome,
    pub gpu: AtHome,
    pub unknown: AtHome,
    /// So many bytes count at the file only because nobody knows yet where the engine keeps their
    /// tensors.
    pub unnamed_bytes: u64,
    /// So many bytes count where somebody has seen their tensors in the engine's memory. No work list
    /// has named these yet, so nobody knows whether the engine ever reads them.
    pub only_placed_bytes: u64,
}

impl Homes {
    pub fn all(&self) -> [(Home, AtHome); 5] {
        [
            (Home::File, self.file),
            (Home::Converted, self.converted),
            (Home::Copied, self.copied),
            (Home::Gpu, self.gpu),
            (Home::Unknown, self.unknown),
        ]
    }
}

/// Whether a pass used something: whether the engine ran an operation that reads it. The work list
/// and the end of the pass say so. A pass that has no end may have used whatever its list names.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Use {
    No,
    /// With the bytes that it read, each counted once. Rows of a table count with their size, though
    /// nobody says which rows. The numbers of the experts can be unknown and the bytes known all the
    /// same: a pass over one token uses a fixed number of them, and all have the same size.
    Yes(Amount),
    Unknown(Reason),
}

/// Bytes of the model file that came from the disk or left RAM again.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct FromDisk {
    /// What was read in two periods counts twice, and what came twice within one period counts once.
    /// So what a pass read of the model is the sum of this over all of its pieces, plus the
    /// `again_bytes` of [`OfNoPiece`].
    pub read_bytes: u64,
    /// How many of these the same pass, or one of those that share the numbers, used from the file.
    /// Of a table that is read by row, at most the bytes of the rows that were looked up. A lower
    /// bound when one of these passes has no end, or when the experts or rows that it used are not
    /// all known.
    pub used: Amount,
    pub dropped_bytes: u64,
    /// Some of it may have been read for something else: for another program, or for a pass that
    /// nobody knows, because its records were lost or its list fits no model.
    pub uncertain: bool,
    /// The numbers can still grow: a pass runs, or its last period is not told yet. A pass that
    /// takes long reads in several periods, and the last one is told after the end of the pass. Of
    /// a pass whose end nobody saw this is not known, and of the time between two passes it is never
    /// said.
    pub so_far: bool,
}

/// Bytes that came from the disk and belong to no piece of the model: those that a pass read, or one
/// of those that share its periods, or those that were read between two passes.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OfNoPiece {
    /// Pages of the model that were dropped and read again within one period. Every time after the
    /// first one counts here, and nobody knows which pages these are.
    pub again_bytes: u64,
    /// What the engine itself read that was not from the files of a model: from swap, or from
    /// another file.
    pub other_bytes: u64,
    /// The numbers can still grow, as in [`FromDisk`].
    pub so_far: bool,
}

/// Everything about some pieces of the model, taken together, as it was after one pass.
///
/// Of a table that is read by row nobody says which rows were read, are in RAM or came from the
/// disk. So a question about some of its rows is answered with "unknown", unless all rows are alike.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Facts {
    pub size_bytes: u64,
    pub homes: Homes,
    /// Bytes of the file that are in RAM although the engine reads a copy instead. A lower bound when
    /// nobody knows it of some of them, or from where the engine reads them.
    pub beside_copy: Amount,
    /// Whether this pass used any of the pieces. No when there was no pass yet.
    pub used: Use,
    /// What this pass read from the disk, in all of its periods together that were reported. None
    /// when there was none, because then nobody knows it.
    pub disk: Option<FromDisk>,
    /// The latest pass, up to this one, that is known to have used any of the pieces. Passes that
    /// are not kept any more do not count.
    pub last_use: Option<PassNo>,
}

/// How far the work list of a pass agrees with the model file.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Matched {
    /// How many different tensors the pass reads.
    pub tensors: u32,
    /// How many of these have a record of the same name, type and size in the model file.
    pub matched: u32,
}

/// In how many passes of a run any of some pieces was used.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Uses {
    pub used: u32,
    /// In so many further passes nobody knows it.
    pub unknown: u32,
}

/// The bytes used in at least one pass of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WorkingSet {
    /// Rows of a table count as if none came twice.
    pub used: Amount,
    /// So much RAM it takes to keep them all: the size of the kernel's units in which the used bytes
    /// of the file lie, and of the used bytes elsewhere. A unit is the one in which its pages were
    /// last seen, and no page counts twice. A table counts with the bytes that were used, and so does
    /// a tensor whose pages are not listed yet, because nobody says in which units they lie. None when
    /// no source told the size of the units. When `used` is a lower bound, this is one too.
    pub need_bytes: Option<u64>,
}

/// Whether the engine has a model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Presence {
    /// It reads the model in.
    Loading,
    Loaded,
    /// It has given back the memory of the model. What was seen of it is still known.
    Gone,
}

/// What the engine is doing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EngineState {
    /// No pass was seen since the model was loaded.
    Waiting,
    /// Passes arrive.
    Live,
    /// A pass began some seconds ago and has not ended, and the target computes, reads from the
    /// disk, or uses a GPU.
    Working,
    /// The last pass is over and none has begun for some seconds. When nobody saw its end, that is
    /// known from the target, which has done nothing for some seconds.
    Idle,
    /// The target has used the processor for some seconds, and no pass has begun.
    NoPasses,
    /// The target has no model, as far as anybody knows, and does nothing.
    NoModel,
    /// It reads a model in, and no pass of another one runs.
    Loading,
    Ended,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Engine {
    pub state: EngineState,
    /// Since when that is so. It takes some seconds to see that an engine idles, but it idles since
    /// the end of its last pass.
    pub since: Time,
    /// The latest time that any observation brought.
    pub now: Time,
    /// How much of its memory is swapped out, as its counters said last. None before they have said
    /// anything.
    pub swap_bytes: Option<u64>,
}
