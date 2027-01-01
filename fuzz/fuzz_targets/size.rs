//! Limits the size of the models in a fuzz target.

use tt_model::ReadPattern;
use tt_session::Session;

/// Returns whether the models of a session are small enough to run all queries. Some of them go
/// through the experts of all tensors for each pass, which takes seconds for a huge model.
pub fn is_small(session: &Session) -> bool {
    const MAX_EXPERTS: u64 = 1 << 16;
    let models = session
        .known_models()
        .into_iter()
        .filter_map(|id| session.model(id));
    let patterns = models
        .flat_map(|model| model.tensors())
        .map(|(_, tensor)| tensor.read_pattern);
    let experts = patterns.map(|pattern| match pattern {
        ReadPattern::ByExpert { experts } => u64::from(experts),
        _ => 1,
    });
    experts.sum::<u64>() <= MAX_EXPERTS
}
