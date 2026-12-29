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
    /// Tensors and expert sets to which any window since the load showed an access, or couldn't rule
    /// one out.
    ever_tensors: Vec<bool>,
    ever_sets: Vec<bool>,
}

impl AccessedState {
    /// `previous` is the window before this one, unless the model was loaded again in between. Fails
    /// if the window contains something that the model doesn't have.
    pub(crate) fn new(
        window: &AccessedWindow,
        previous: Option<&AccessedState>,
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
            ever_tensors: previous.map_or_else(
                || vec![false; layout.tensors.len()],
                |previous| previous.ever_tensors.clone(),
            ),
            ever_sets: previous.map_or_else(
                || vec![false; layout.sets.len()],
                |previous| previous.ever_sets.clone(),
            ),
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
            if let Some(ever) = self.ever_tensors.get_mut(index(tensor.0)) {
                *ever |= finding.may_be_access();
            }
        }
        for (tensor, experts) in &pieces.experts {
            let tensor = layout.tensors.get(index(tensor.0));
            let number = tensor.ok_or("unknown tensor")?.set;
            let set = number.and_then(|set| layout.sets.get(set));
            let set = set.ok_or("not an expert tensor")?;
            if let Some(ever) = number.and_then(|set| self.ever_sets.get_mut(set)) {
                *ever |= finding.may_be_access() && !experts.is_empty();
            }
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
            let ever = |list: &[bool], index: usize| list.get(index).copied().unwrap_or(false);
            let ever = ever(&self.ever_tensors, tensor.index)
                || tensor
                    .layout
                    .set
                    .is_some_and(|set| ever(&self.ever_sets, set));
            let set = tensor.layout.set.and_then(|set| layout.sets.get(set));
            let Some(set) = set.filter(|_| finding.is_none()) else {
                sum.add(finding, ever, tensor.bytes);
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
                    sum.add(finding.copied().flatten(), ever, bytes);
                }
            }
        }
        sum
    }
}

impl Finding {
    /// Whether this is an access, or could be one. When RAM gets scarce, the kernel evicts the pages
    /// of a tensor that the engine only reads from a copy, so an eviction doesn't count.
    fn may_be_access(self) -> bool {
        use UncheckedReason::{NotMapped, RemovedEntry};
        !matches!(self, Finding::Unchecked(RemovedEntry | NotMapped))
    }
}

impl Accessed {
    /// `ever` is whether any window since the load may have contained an access.
    fn add(&mut self, finding: Option<Finding>, ever: bool, bytes: u64) {
        if finding.is_none() && !ever {
            self.never_seen_bytes += bytes;
        }
        let sum = match finding {
            None => &mut self.not_seen_bytes,
            Some(Finding::Accessed) => &mut self.accessed_bytes,
            Some(Finding::Unchecked(reason)) => match reason {
                UncheckedReason::RowsRevealText => &mut self.table_bytes,
                UncheckedReason::SharedEntry => &mut self.shared_bytes,
                UncheckedReason::RemovedEntry | UncheckedReason::Changed => &mut self.changed_bytes,
                UncheckedReason::NotMapped => &mut self.not_mapped_bytes,
            },
        };
        *sum += bytes;
    }
}
