//! Reports which data sources work on this machine.

use tt_session::Source;
use tt_target::{Error, SourceTests, is_root, test_sources};
use tt_view::doctor::{TestResult, page};

use crate::engines;

/// Tries every data source and returns the results, followed by the list of running engines.
pub fn doctor() -> String {
    let SourceTests {
        kernel,
        sources,
        kernel_log,
    } = test_sources();
    let sources = sources.map(|(source, tried)| {
        let tried = match tried {
            Ok(()) => TestResult::Works,
            Err(Error::NeedsRoot) => TestResult::NeedsRoot,
            Err(error) => TestResult::Failed(error.to_string()),
        };
        (source, tried)
    });
    // Engines can't be traced without this source. Without root it is not tried.
    let is_missing = |tried: &TestResult| match tried {
        TestResult::Works => false,
        TestResult::NeedsRoot => is_root(),
        TestResult::Failed(_) => true,
    };
    let is_source_missing = sources
        .iter()
        .any(|(source, tried)| *source == Source::Tensors && is_missing(tried));
    let versions = (env!("CARGO_PKG_VERSION"), kernel.as_str());
    let tried = page(versions, &sources, &kernel_log, is_root());
    format!("{tried}\n{}", engines::all(is_source_missing))
}
