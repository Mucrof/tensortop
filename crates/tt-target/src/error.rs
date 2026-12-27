//! Why an engine cannot be followed. Each is a sentence that goes on after "tensortop cannot
//! follow process 4711: ".

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// There is no such process, or it has ended.
    Gone,
    /// It has ended while the probes were set.
    Ended,
    /// Another user's process, or a kernel that lets nobody but root do this.
    NeedsRoot,
    /// Its first thread has ended while others go on. Probes would stay silent.
    FirstThreadEnded,
    /// It has loaded nothing that computes like the engines that are known.
    NoEngine,
    /// Several libraries in it have the engine's functions.
    SeveralEngines(usize),
    /// The engine's structures are not the ones that are known.
    UnknownLayout(String),
    /// It has neither a model file open nor one on its command line.
    NoModel,
    /// A model file that the user named, or the only one that it has, cannot be read.
    BadModel(String),
    /// The text was asked for, and none of the models has words that can be read.
    NoWords(String),
    /// A probe has no safe place.
    NoPlace(String),
    Kernel(tt_probe::Error),
    /// Something that every Linux has did not work.
    System(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Gone => f.write_str("there is no such process"),
            Error::Ended => f.write_str("it has ended just now"),
            Error::NeedsRoot => {
                f.write_str("only root may look into it, so start tensortop with sudo")
            }
            Error::FirstThreadEnded => f.write_str(
                "its first thread has ended, and the kernel would report nothing from it",
            ),
            Error::NoEngine => f.write_str(
                "it has not loaded ggml, on which llama.cpp and its relatives are built",
            ),
            Error::SeveralEngines(n) => write!(f, "it has loaded ggml {n} times"),
            Error::UnknownLayout(what) => {
                write!(
                    f,
                    "its version of ggml is not one that tensortop knows, because {what}"
                )
            }
            Error::NoModel => {
                f.write_str("no model file was found in it. Name the file with --model")
            }
            Error::BadModel(why) => write!(f, "the model file cannot be read: {why}"),
            Error::NoWords(why) => write!(
                f,
                "the words of its model cannot be read: {why}. Leave out --text to follow it"
            ),
            Error::NoPlace(why) => write!(f, "there is no safe place for a probe: {why}"),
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
