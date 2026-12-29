//! Which tensors and experts were accessed in the latest time window.

use crate::layout::{ModelLayout, Query};
use crate::numbers::index;
use crate::{Accessed, AccessedWindow, PieceList, Time, UncheckedReason};

/// What the window shows about one tensor or expert, unless no access was seen.
#[derive(Clone, Copy, Debug)]
enum Finding {
    Accessed,
    Unchecked(UncheckedReason),
}

/// The latest window of a model, stored so that single tensors and experts can be looked up.
#[derive(Debug)]
pub(crate) struct AccessedState {
    start: Time,
    end: Time,
    /// By tensor number. The tensors of an expert set are normally only checked by expert.
    tensors: Vec<Option<Finding>>,
    /// The index of an expert is the position of its bit in the expert bitmap of a pass.
    experts: Vec<Option<Finding>>,
}

impl AccessedState {
    /// Fails if the window contains something that the model doesn't have.
    pub(crate) fn new(
        window: &AccessedWindow,
        layout: &ModelLayout,
    ) -> Result<AccessedState, &'static str> {
        if window.start > window.end {
            return Err("the time window ends before it starts");
        }
        let mut state = AccessedState {
            start: window.start,
            end: window.end,
            tensors: vec![None; layout.tensors.len()],
            experts: vec![None; layout.words * 64],
        };
        state.add(&window.accessed, Finding::Accessed, layout)?;
        for (reason, pieces) in &window.unchecked {
            state.add(pieces, Finding::Unchecked(*reason), layout)?;
        }
        Ok(state)
    }

    fn add(
        &mut self,
        pieces: &PieceList,
        finding: Finding,
        layout: &ModelLayout,
    ) -> Result<(), &'static str> {
        const TWICE: &str = "a tensor or expert is listed twice";
        for tensor in &pieces.tensors {
            let entry = self.tensors.get_mut(index(tensor.0));
            if entry.ok_or("unknown tensor")?.replace(finding).is_some() {
                return Err(TWICE);
            }
        }
        for (tensor, experts) in &pieces.experts {
            let tensor = layout.tensors.get(index(tensor.0));
            let set = tensor.ok_or("unknown tensor")?.set;
            let set = set.and_then(|set| layout.sets.get(set));
            let set = set.ok_or("not an expert tensor")?;
            for expert in experts {
                let entry = self.experts.get_mut(set.words.0 * 64 + index(*expert));
                let entry = entry.filter(|_| *expert < set.experts);
                if entry
                    .ok_or("invalid expert numbers")?
                    .replace(finding)
                    .is_some()
                {
                    return Err(TWICE);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn accessed(&self, query: &Query, layout: &ModelLayout) -> Accessed {
        let mut sum = Accessed {
            start: self.start,
            end: self.end,
            ..Accessed::default()
        };
        for tensor in query.tensors(layout) {
            let finding = self.tensors.get(tensor.index).copied().flatten();
            let set = tensor.layout.set.and_then(|set| layout.sets.get(set));
            let Some(set) = set.filter(|_| finding.is_none()) else {
                sum.add(finding, tensor.bytes);
                continue;
            };
            let slice = tensor.layout.slice_bytes;
            for part in tensor.parts {
                for expert in part.experts.0..=part.experts.1 {
                    let finding = usize::try_from(expert)
                        .ok()
                        .and_then(|expert| self.experts.get(set.words.0 * 64 + expert));
                    let (start, end) = (expert * slice, (expert + 1) * slice);
                    let bytes = part.end.min(end).saturating_sub(part.start.max(start));
                    sum.add(finding.copied().flatten(), bytes);
                }
            }
        }
        sum
    }
}

impl Accessed {
    fn add(&mut self, finding: Option<Finding>, bytes: u64) {
        let sum = match finding {
            None => &mut self.not_seen_bytes,
            Some(Finding::Accessed) => &mut self.accessed_bytes,
            Some(Finding::Unchecked(reason)) => match reason {
                UncheckedReason::RowsRevealText => &mut self.table_bytes,
                UncheckedReason::SharedEntry => &mut self.shared_bytes,
                UncheckedReason::Changed => &mut self.changed_bytes,
                UncheckedReason::NotMapped => &mut self.not_mapped_bytes,
            },
        };
        *sum += bytes;
    }
}
