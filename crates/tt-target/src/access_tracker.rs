//! Selects the pages that stand for the tensors and experts of the loaded models, requests checks
//! of their accessed bits, and converts the results back.
//!
//! One page stands for a whole tensor or expert. Checking more pages would slow the engine down,
//! because their bits have to be cleared.

use std::sync::mpsc::Sender;

use tt_model::{ByteRange, Model, PageRange, PageSize, Piece, ReadPattern, SetId, TensorId};
use tt_session::{AccessedWindow, ModelId, PieceList, Time, UncheckedReason};

use crate::{
    accessed::{CheckRequest, CheckedPage, CheckedWindow, PageAccess},
    files::ModelOnDisk,
    memory::FileId,
};

/// Number of pages to check in an embedding table that is also the output matrix.
const PAGES_PER_TABLE: u64 = 4;

/// A part of the model that is checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Subject {
    Tensor(TensorId),
    /// A tensor whose rows are looked up. It can also be the output matrix.
    Table(TensorId),
    /// An expert, and the first tensor of its set.
    Expert(TensorId, u32),
}

/// The subjects of a model in the order of their pages, and the number of pages of each.
type Subjects = Vec<(Subject, usize)>;

/// Requests checks of the loaded models from the thread that checks the accessed bits.
pub struct AccessTracker {
    page: PageSize,
    huge_page: PageSize,
    requests: Sender<CheckRequest>,
    /// Number of the last request.
    last_request: u64,
    /// The files and models of the last request.
    files: Vec<Option<FileId>>,
    models: Vec<(ModelId, Subjects)>,
}

impl AccessTracker {
    /// `huge_page` is the size of a huge page, or the same as `page` if the kernel has none.
    pub fn new(
        page: PageSize,
        huge_page: PageSize,
        requests: Sender<CheckRequest>,
    ) -> AccessTracker {
        AccessTracker {
            page,
            huge_page,
            requests,
            last_request: 0,
            files: Vec::new(),
            models: Vec::new(),
        }
    }

    /// Requests a check of the loaded models, unless the last request was about the same ones.
    pub fn update(&mut self, loaded: &[(ModelId, &ModelOnDisk)]) {
        let files = loaded.iter().flat_map(|(_, on_disk)| on_disk.file_ids());
        let files: Vec<Option<FileId>> = files.collect();
        let is_same = |((id, _), (known, _)): (&(ModelId, _), &(ModelId, _))| id == known;
        if files == self.files
            && loaded.len() == self.models.len()
            && loaded.iter().zip(&self.models).all(is_same)
        {
            return;
        }
        let mut pages = Vec::new();
        let mut first_file = 0;
        self.models.clear();
        for (id, on_disk) in loaded {
            let subjects = select_pages(&on_disk.model, self.page, self.huge_page, |page| {
                let file = first_file + page.file;
                pages.push(CheckedPage { file, ..page });
            });
            self.models.push((*id, subjects));
            first_file += on_disk.file_ids().count();
        }
        self.last_request += 1;
        self.files.clone_from(&files);
        // Sending only fails if the thread has ended. If that was because of an error, its message
        // is still queued.
        let _ = self.requests.send(CheckRequest {
            id: self.last_request,
            files,
            pages,
        });
    }

    /// Converts a result to one window per model. Returns nothing if the result belongs to an
    /// earlier request, because the models or their files have changed since then.
    pub fn windows(&self, result: &CheckedWindow, start: Time, end: Time) -> Vec<AccessedWindow> {
        if result.request != self.last_request {
            return Vec::new();
        }
        let mut accesses = &result.accesses[..];
        let windows = self.models.iter().map(|(model, subjects)| {
            let (accessed, unchecked) = pieces(subjects, &mut accesses);
            AccessedWindow {
                model: *model,
                start,
                end,
                accessed,
                unchecked,
            }
        });
        windows.collect()
    }
}

/// Selects the pages to check, passes them to `add`, and returns what they stand for. The files are
/// numbered as in the model.
fn select_pages(
    model: &Model,
    page: PageSize,
    huge_page: PageSize,
    mut add: impl FnMut(CheckedPage),
) -> Subjects {
    let mut subjects = Subjects::new();
    let mut select = |subject, bytes: &ByteRange, pages: Vec<u64>| {
        subjects.push((subject, pages.len()));
        for number in pages {
            add(CheckedPage {
                file: usize::try_from(bytes.file.0).unwrap_or(usize::MAX),
                page: number,
                own: page.contained(bytes),
            });
        }
    };
    for (id, tensor) in model.tensors() {
        let bytes = &tensor.range;
        if bytes.is_empty() || tensor.expert_set.is_some() {
            continue;
        }
        match tensor.read_pattern {
            ReadPattern::ByRow { .. } => select(Subject::Table(id), bytes, Vec::new()),
            ReadPattern::ByRowAndWhole { .. } => {
                select(
                    Subject::Table(id),
                    bytes,
                    spread_pages(page.contained(bytes)),
                );
            }
            ReadPattern::Whole | ReadPattern::ByExpert { .. } => {
                let number = middle_page(bytes, page, huge_page);
                select(Subject::Tensor(id), bytes, vec![number]);
            }
        }
    }
    for (number, set) in (0..).zip(model.expert_sets()) {
        let Some(first) = set.tensors.first() else {
            continue;
        };
        for expert in 0..set.experts {
            // The engine reads an expert's slices of all tensors, so one of them is enough. Take
            // the largest one: on x86, llama.cpp repacks types with up to 4 bits and then reads
            // them from anonymous memory, but not the larger ones. If several slices have the same
            // size, prefer one that contains a whole huge page.
            // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/repack.cpp
            // ggml_repack_get_optimal_repack_type
            let set = SetId(number);
            let slices = model.ranges(Piece::Expert { set, expert }).into_iter();
            let has_huge_page = |bytes: &ByteRange| !huge_page.contained(bytes).is_empty();
            let largest = slices.max_by_key(|bytes| (bytes.len_bytes(), has_huge_page(bytes)));
            if let Some(bytes) = largest {
                let number = middle_page(&bytes, page, huge_page);
                select(Subject::Expert(*first, expert), &bytes, vec![number]);
            }
        }
    }
    subjects
}

/// Takes the results for the pages of these subjects from the start of `accesses`. Returns the
/// tensors and experts that were accessed, and those for which that is unknown.
fn pieces(
    subjects: &Subjects,
    accesses: &mut &[PageAccess],
) -> (PieceList, Vec<(UncheckedReason, PieceList)>) {
    let mut accessed = PieceList::default();
    let mut unchecked: Vec<(UncheckedReason, PieceList)> = Vec::new();
    for (subject, pages) in subjects {
        let (own, others) = accesses.split_at_checked(*pages).unwrap_or_default();
        *accesses = others;
        let access = match (subject, own) {
            // If all pages were accessed, the engine has read the whole table to compute logits.
            // Otherwise, an accessed page contains a row that was looked up, and reporting that
            // would reveal a part of the text.
            (Subject::Table(_), [first, others @ ..])
                if *first == PageAccess::Accessed && others.iter().all(|other| other == first) =>
            {
                PageAccess::Accessed
            }
            (Subject::Table(_), _) => PageAccess::Unknown(UncheckedReason::RowsRevealText),
            (_, own) => own.first().copied().unwrap_or(PageAccess::NotSeen),
        };
        let list = match access {
            PageAccess::NotSeen => continue,
            PageAccess::Accessed => &mut accessed,
            PageAccess::Unknown(reason) => list_for(&mut unchecked, reason),
        };
        match *subject {
            Subject::Tensor(tensor) | Subject::Table(tensor) => list.tensors.push(tensor),
            Subject::Expert(tensor, expert) => match list.experts.last_mut() {
                Some((last, experts)) if *last == tensor => experts.push(expert),
                _ => list.experts.push((tensor, vec![expert])),
            },
        }
    }
    (accessed, unchecked)
}

/// Returns the list for a reason, and adds it if there is none yet.
fn list_for(
    unchecked: &mut Vec<(UncheckedReason, PieceList)>,
    reason: UncheckedReason,
) -> &mut PieceList {
    let index = unchecked.iter().position(|(other, _)| *other == reason);
    let index = index.unwrap_or_else(|| {
        unchecked.push((reason, PieceList::default()));
        unchecked.len() - 1
    });
    &mut unchecked[index].1
}

/// Returns a page from the middle of these bytes. If they contain a whole huge page, the page is
/// inside it, so that a huge page table entry for it belongs to these bytes alone. The kernel can
/// only map aligned ranges of a file with such an entry.
/// KERNEL(7.0, 7.4): include/linux/huge_mm.h thp_vma_suitable_order
fn middle_page(bytes: &ByteRange, page: PageSize, huge_page: PageSize) -> u64 {
    let middle = |size: PageSize| {
        let pages = size.contained(bytes);
        let number = pages.start + (pages.end - pages.start) / 2;
        (!pages.is_empty()).then(|| number * size.bytes() + size.bytes() / 2)
    };
    // The bytes of a small tensor may not contain any page completely.
    let middle_byte = bytes.start + bytes.len_bytes() / 2;
    let byte = middle(huge_page).or_else(|| middle(page));
    byte.unwrap_or(middle_byte) / page.bytes()
}

/// Returns a few pages that are spread evenly over the range, or none if it's too small.
fn spread_pages(pages: PageRange) -> Vec<u64> {
    let count = pages.end - pages.start;
    if count < PAGES_PER_TABLE {
        return Vec::new();
    }
    let middle = |part| pages.start + count * (2 * part + 1) / (2 * PAGES_PER_TABLE);
    (0..PAGES_PER_TABLE).map(middle).collect()
}

#[cfg(test)]
mod tests {
    use tt_model::{FileIndex, ModelFile, TableEntry, TensorTable, TensorType};

    use super::*;

    const PAGE: u64 = 4096;
    const HUGE_PAGE: u64 = 512 * PAGE;
    const F32: TensorType = TensorType(0);
    const F16: TensorType = TensorType(1);

    /// Builds a model from the name, type, shape and offset of each tensor.
    fn model(tensors: &[(&str, TensorType, &[u64], u64)]) -> Model {
        let entries = tensors.iter().map(|(name, ty, shape, offset_bytes)| {
            let number_bytes = if *ty == F32 { 4 } else { 2 };
            TableEntry {
                name: (*name).to_owned(),
                ty: *ty,
                shape: shape.to_vec(),
                file: FileIndex(0),
                offset_bytes: *offset_bytes,
                size_bytes: number_bytes * shape.iter().product::<u64>(),
            }
        });
        let entries: Vec<TableEntry> = entries.collect();
        let ends = entries
            .iter()
            .map(|entry| entry.offset_bytes + entry.size_bytes);
        let file = ModelFile {
            name: "model.gguf".to_owned(),
            size_bytes: ends.max().unwrap(),
            model_start: 0,
        };
        Model::new(TensorTable {
            name: "Tiny".to_owned(),
            architecture: "llama".to_owned(),
            files: vec![file],
            entries,
            experts_used: vec![2],
            value_experts_used: Vec::new(),
        })
        .unwrap()
    }

    /// Returns the selected pages, the pages that they stand for, and their subjects.
    fn select(model: &Model) -> (Vec<(u64, [u64; 2])>, Subjects) {
        let size = |bytes| PageSize::new(bytes).unwrap();
        let mut pages = Vec::new();
        let subjects = select_pages(model, size(PAGE), size(HUGE_PAGE), |page| {
            pages.push((page.page, [page.own.start, page.own.end]));
        });
        (pages, subjects)
    }

    fn tensors(ids: &[u32]) -> PieceList {
        PieceList {
            tensors: ids.iter().copied().map(TensorId).collect(),
            experts: Vec::new(),
        }
    }

    #[test]
    fn tensor_is_represented_by_the_page_in_its_middle() {
        let model = model(&[
            // Pages 1 to 7.
            ("blk.0.attn_q.weight", F32, &[7 * 1024], PAGE),
            // Starts and ends inside a page, and contains pages 9 to 11.
            ("blk.0.attn_k.weight", F32, &[4 * 1024], 8 * PAGE + 512),
            // Smaller than a page, on the same page as the end of the previous tensor.
            ("blk.0.attn_norm.weight", F32, &[64], 12 * PAGE + 1024),
            // On both sides of a page boundary.
            ("blk.0.ffn_norm.weight", F32, &[16], 13 * PAGE - 32),
        ]);
        let (pages, subjects) = select(&model);
        let expected = [(4, [1, 8]), (10, [9, 12]), (12, [13, 13]), (13, [13, 13])];
        assert_eq!(pages, expected);
        let tensor = |number| (Subject::Tensor(TensorId(number)), 1);
        assert_eq!(subjects, [tensor(0), tensor(1), tensor(2), tensor(3)]);
    }

    #[test]
    fn page_is_inside_a_huge_page_if_the_tensor_contains_one() {
        // Both start 8 pages before a huge page. The first one contains three huge pages. The
        // second one has the size of a huge page, but doesn't contain a whole one.
        let model = model(&[
            (
                "blk.0.attn_q.weight",
                F32,
                &[1024, 7 * 256],
                HUGE_PAGE - 8 * PAGE,
            ),
            (
                "blk.0.attn_k.weight",
                F32,
                &[1024, 512],
                5 * HUGE_PAGE - 8 * PAGE,
            ),
        ]);
        let pages: Vec<u64> = select(&model).0.iter().map(|(page, _)| *page).collect();
        assert_eq!(pages, [2 * 512 + 256, 5 * 512 - 8 + 256]);
    }

    /// The first tensor of each set has the smaller slices, with a page for each expert, and the
    /// second one has two pages for each.
    #[test]
    fn expert_is_represented_by_its_largest_slice() {
        let model = model(&[
            ("blk.0.ffn_gate_exps.weight", F16, &[64, 32, 3], 10 * PAGE),
            ("blk.0.ffn_down_exps.weight", F32, &[32, 64, 3], 20 * PAGE),
            ("blk.1.ffn_gate_exps.weight", F32, &[64, 32, 2], 30 * PAGE),
            ("blk.1.ffn_down_exps.weight", F16, &[32, 64, 2], 40 * PAGE),
            ("output_norm.weight", F32, &[1024], 50 * PAGE),
        ]);
        let (pages, subjects) = select(&model);
        let expected = [
            (50, [50, 51]),
            (21, [20, 22]),
            (23, [22, 24]),
            (25, [24, 26]),
            (31, [30, 32]),
            (33, [32, 34]),
        ];
        assert_eq!(pages, expected);

        let accesses = [
            PageAccess::NotSeen,
            PageAccess::Accessed,
            PageAccess::NotSeen,
            PageAccess::Accessed,
            PageAccess::Unknown(UncheckedReason::SharedEntry),
            PageAccess::Accessed,
        ];
        let mut left = &accesses[..];
        let (accessed, unchecked) = pieces(&subjects, &mut left);
        assert!(left.is_empty());
        let experts = |experts| PieceList {
            tensors: Vec::new(),
            experts,
        };
        let expected = vec![(TensorId(0), vec![0, 2]), (TensorId(2), vec![1])];
        assert_eq!(accessed, experts(expected));
        let expected = experts(vec![(TensorId(2), vec![0])]);
        assert_eq!(unchecked, [(UncheckedReason::SharedEntry, expected)]);
    }

    /// Without `output.weight`, the embedding table is also the output matrix.
    #[test]
    fn embedding_table_is_only_accessed_if_all_of_its_pages_were() {
        const TABLE: UncheckedReason = UncheckedReason::RowsRevealText;
        let table = ("token_embd.weight", F32, &[64_u64, 640][..], 100 * PAGE);
        let norm = ("output_norm.weight", F32, &[1024_u64][..], 150 * PAGE);
        let tied = model(&[table, norm]);
        let (pages, subjects) = select(&tied);
        let own = [100, 140];
        let expected = [
            (105, own),
            (115, own),
            (125, own),
            (135, own),
            (150, [150, 151]),
        ];
        assert_eq!(pages, expected);

        let (yes, no) = (PageAccess::Accessed, PageAccess::NotSeen);
        let changed = PageAccess::Unknown(UncheckedReason::Changed);
        let pieces = |accesses: &[PageAccess]| pieces(&subjects, &mut &accesses[..]);
        let hidden = |others: &[u32]| (tensors(others), vec![(TABLE, tensors(&[0]))]);
        assert_eq!(
            pieces(&[yes, yes, yes, yes, yes]),
            (tensors(&[0, 1]), vec![])
        );
        assert_eq!(pieces(&[yes, yes, yes, yes, no]), (tensors(&[0]), vec![]));
        assert_eq!(pieces(&[yes, no, yes, yes, yes]), hidden(&[1]));
        assert_eq!(pieces(&[yes, yes, yes, changed, no]), hidden(&[]));
        assert_eq!(pieces(&[no, no, no, no, no]), hidden(&[]));

        // With a separate output matrix, the table is never checked.
        let output = ("output.weight", F32, &[64_u64, 640][..], 200 * PAGE);
        let (pages, subjects) = select(&model(&[table, norm, output]));
        assert_eq!(pages.len(), 2);
        assert_eq!(subjects[0], (Subject::Table(TensorId(0)), 0));

        // Neither is one that is smaller than four pages.
        let small = ("token_embd.weight", F32, &[64_u64, 48][..], 100 * PAGE);
        assert_eq!(select(&model(&[small, norm])).0.len(), 1);
    }
}
