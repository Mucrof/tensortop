//! Runs the queries of a session, to check that no answer causes a panic even if a damaged recording
//! contains absurd numbers.

use tt_model::{Piece, SetId};
use tt_session::{PassKind, PassNumber, Session};

/// Runs all queries, for the current state and as of two earlier passes.
pub fn run_queries(session: &Session) {
    session.engine();
    for id in session.models() {
        let all = session.model(id).unwrap().tensors();
        let all: Vec<Piece> = all.map(|(id, _)| Piece::Tensor(id)).collect();
        session.accessed(id, &all);
        let model = session.model(id).unwrap();
        let mut pieces: Vec<Piece> = model.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
        for (set, info) in (0..).zip(model.expert_sets()) {
            pieces.extend((0..info.experts.min(4)).map(|expert| Piece::Expert {
                set: SetId(set),
                expert,
            }));
        }
        let kept: Vec<PassNumber> = session.passes(id).map(|pass| pass.number).collect();
        let some = [kept.first(), kept.get(kept.len() / 2)];
        let after = some
            .into_iter()
            .flatten()
            .map(|pass| session.at_pass(id, *pass));
        for after in after.chain([session.current(id)]).flatten() {
            after.stats(&pieces);
            after.reads_after_pass(&pieces);
            after.unattributed_reads_after_pass();
            after.unattributed_reads();
            for piece in &pieces {
                after.stats(&[*piece]);
            }
            for run in [after.window(PassKind::Generating, 64), after.prompt()] {
                run.use_count(&pieces);
                run.working_set(&pieces);
                let usage = run.run_usage();
                usage.working_sets(&[1, 2], None);
                usage.predicted_reads(&[4096, 65536], None);
            }
        }
    }
}
