//! Reasons why an engine can't be traced. Each message completes the sentence "Cannot attach to
//! process 4711: ...".

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// The process doesn't exist or has exited.
    Gone,
    /// The process exited while the probes were being attached.
    Ended,
    /// The process belongs to another user, or the kernel only lets root read its memory or attach
    /// probes.
    NeedsRoot,
    /// The main thread has exited, but other threads are still running. Probes don't fire then.
    FirstThreadEnded,
    /// Neither the program nor its libraries contain the ggml functions we need.
    NoEngine,
    /// More than one loaded library contains the ggml functions.
    SeveralEngines(usize),
    /// The ggml structs don't have the expected layout. Contains the first mismatch.
    UnknownLayout(String),
    /// A model file named by the user can't be read, or none of the engine's own model files can.
    BadModel(String),
    /// The text was requested, but no model has a readable vocabulary.
    NoWords(String),
    /// A probe can't be set safely, for example because the code in memory differs from the file.
    NoPlace(String),
    Kernel(tt_probe::Error),
    /// Any other failure, for example of a system call that should always work.
    System(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Gone => f.write_str("no such process"),
            Error::Ended => f.write_str("it has exited"),
            Error::NeedsRoot => f.write_str("root is required, run tensortop with sudo"),
            Error::FirstThreadEnded => {
                f.write_str("its main thread has exited, so the kernel can't report its events")
            }
            Error::NoEngine => f.write_str("it doesn't use ggml, the library of llama.cpp"),
            Error::SeveralEngines(n) => {
                write!(f, "it has loaded ggml {n} times, which is not supported")
            }
            Error::UnknownLayout(what) => {
                write!(f, "its ggml version is not supported: {what}")
            }
            Error::BadModel(why) => write!(f, "cannot read the model file: {why}"),
            Error::NoWords(why) => {
                write!(f, "its vocabulary can't be read: {why}. Try without --text")
            }
            Error::NoPlace(why) => write!(f, "no safe address for a probe: {why}"),
            Error::Kernel(why) => write!(f, "{why}"),
            Error::System(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Error {}

impl From<tt_probe::Error> for Error {
    fn from(why: tt_probe::Error) -> Error {
        match why {
            tt_probe::Error::NotAllowed => Error::NeedsRoot,
            why => Error::Kernel(why),
        }
    }
}
