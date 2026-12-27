//! Reports which data sources work on this machine.

use tt_session::Source;
use tt_target::{Error, Trials, is_root, trials};
use tt_view::doctor::{Tried, page};

use crate::engines;

/// Tries every data source and returns the results, followed by the list of running engines.
pub fn doctor() -> String {
    let Trials {
        kernel,
        sources,
        said,
    } = trials();
    let sources = sources.map(|(source, tried)| {
        let tried = match tried {
            Ok(()) => Tried::Works,
            Err(Error::NeedsRoot) => Tried::NeedsRoot,
            Err(why) => Tried::Fails(why.to_string()),
        };
        (source, tried)
    });
    // Engines can't be traced without this source. Without root it is not tried.
    let is_missing = |tried: &Tried| match tried {
        Tried::Works => false,
        Tried::NeedsRoot => is_root(),
        Tried::Fails(_) => true,
    };
    let lacks = sources
        .iter()
        .any(|(source, tried)| *source == Source::Tensors && is_missing(tried));
    let versions = (env!("CARGO_PKG_VERSION"), kernel.as_str());
    let tried = page(versions, &sources, &said, is_root());
    format!("{tried}\n{}", engines::all(lacks))
}
