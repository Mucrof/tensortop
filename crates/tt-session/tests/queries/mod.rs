//! Runs every query of a session. The tests and the fuzz target use it to check that no answer
//! causes a panic, even if a damaged recording contains absurd numbers.

use tt_model::{Piece, SetId};
use tt_session::{ModelId, ModelView, PassKind, PassNumber, Session};

/// Runs all queries, for the current state and as of two earlier passes.
pub fn run_queries(session: &Session) {
    session.engine();
    session.known_models();
    for id in session.models() {
        let model = session.model(id).unwrap();
        let mut pieces: Vec<Piece> = model.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
        for (set, info) in (0..).zip(model.expert_sets()) {
            pieces.extend((0..info.experts.min(4)).map(|expert| Piece::Expert {
                set: SetId(set),
                expert,
            }));
        }
        let some = pieces.iter().take(4);
        let slices = some.clone().flat_map(|piece| match piece {
            Piece::Tensor(tensor) => vec![
                Piece::Slice {
                    tensor: *tensor,
                    expert: 1,
                },
                Piece::Rows {
                    tensor: *tensor,
                    first: 1,
                    count: 2,
                },
                Piece::Bytes {
                    tensor: *tensor,
                    start: 1,
                    end: u64::MAX,
                },
            ],
            _ => Vec::new(),
        });
        let parts: Vec<Piece> = slices.collect();
        session.accessed(id, &pieces);
        session.accessed(id, &parts);
        for slice_ns in [0, 1_000_000_000, u64::MAX] {
            session.latest_reads(id, slice_ns, &pieces);
            session.reads_by_time(id, slice_ns, 20);
        }
        let kept: Vec<PassNumber> = session.passes(id).map(|pass| pass.number).collect();
        let some = [kept.first(), kept.get(kept.len() / 2)];
        let after = some.into_iter().flatten();
        let after = after.map(|pass| session.at_pass(id, *pass));
        for after in after.chain([session.current(id)]).flatten() {
            query_view(&after, &pieces);
            query_view(&after, &parts);
            for piece in &pieces {
                after.stats(&[*piece]);
            }
        }
    }
    // A number that no model has.
    session.current(ModelId(u32::MAX));
}

fn query_view(after: &ModelView, pieces: &[Piece]) {
    after.stats(pieces);
    after.usage(pieces);
    after.disk(pieces);
    after.reads_after_pass(pieces);
    after.unattributed_reads_after_pass();
    after.unattributed_reads();
    after.cache_lookups(pieces);
    after.folio_sizes();
    after.graph_match();
    let runs = [
        after.window(PassKind::Generating, 64),
        after.window(PassKind::Prompt, u32::MAX),
        after.prompt(),
    ];
    for run in runs {
        run.use_count(pieces);
        run.total_usage_without_gpu(pieces);
        run.working_set(pieces);
        run.disk(pieces);
        run.unattributed_reads();
        let usage = run.run_usage();
        usage.all_passes_use_the_same();
        for folio_bytes in [None, Some(4096), Some(2 << 20)] {
            usage.working_sets(&[0, 1, 2, u32::MAX], folio_bytes);
            usage.predicted_reads(&[0, 4096, 65536, u64::MAX], folio_bytes);
        }
        run.with_known_reads().disk(pieces);
    }
}
