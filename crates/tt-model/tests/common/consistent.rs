//! Checks that must hold for every model that opens, even if the file is malicious.

use std::path::Path;

use tt_model::{
    ByteRange, Error, Model, PageSize, Piece, ReadPattern, SetId, Tensor, TensorId, TensorKind,
    Vocabulary,
};

/// Calls all query functions of a model, and checks that the results agree with each other.
pub fn check(model: &Model) {
    let mut all_bytes = 0;
    let mut before: Option<ByteRange> = None;
    for (id, tensor) in model.tensors() {
        let context = &tensor.name;
        let range = tensor.range;
        let file = &model.files()[usize::try_from(range.file.0).unwrap()];
        assert!(range.start <= range.end, "{context:?}");
        assert!(range.end <= file.size_bytes, "{context:?}");
        if let Some(before) = before.filter(|before| before.file == range.file) {
            assert!(before.end <= range.start, "{context:?} overlaps");
        }
        before = Some(range);
        all_bytes += range.len_bytes();

        assert_eq!(model.find(context), Some(id), "{context:?}");
        assert!(!tensor.shape.is_empty(), "{context:?}");
        assert_eq!(model.piece_bytes(Piece::Tensor(id)), range.len_bytes());
        check_parts(model, id, tensor);
        check_pages(&range);
    }
    check_layers(model);
    check_sets(model);

    let token = model.one_token_reads();
    assert!(token.total_bytes() <= all_bytes);
    assert!(all_bytes <= model.size_bytes());
    for id in model.repacked_at_load() {
        assert!(!model.tensor(id).unwrap().skipped);
    }
    // Recordings only contain the table, so it has to be enough to rebuild the model.
    assert_eq!(Model::new(model.table().clone()).as_ref(), Ok(model));
}

/// Checks that the expert slices or the rows of a tensor are contiguous and cover all of it.
fn check_parts(model: &Model, id: TensorId, tensor: &Tensor) {
    let context = &tensor.name;
    let (count, part): (u64, Box<dyn Fn(u64) -> Piece>) = match tensor.read_pattern {
        ReadPattern::Whole => return,
        ReadPattern::ByExpert { experts } => (
            u64::from(experts),
            Box::new(move |expert| Piece::Slice {
                tensor: id,
                expert: u32::try_from(expert).unwrap(),
            }),
        ),
        ReadPattern::ByRow { rows } | ReadPattern::ByRowAndWhole { rows } => (
            rows,
            Box::new(move |first| Piece::Rows {
                tensor: id,
                first,
                count: 1,
            }),
        ),
    };
    assert_eq!(
        matches!(tensor.kind, TensorKind::Experts | TensorKind::Adapters),
        tensor.expert_set.is_some()
    );
    // Only check the first and the last few, because a malicious file can have billions of rows.
    let some = (0..count.min(3)).chain(count.saturating_sub(3)..count);
    for number in some {
        let [range] = model.ranges(part(number))[..] else {
            panic!("{context:?}: slice or row {number} isn't a single byte range");
        };
        let each = tensor.range.len_bytes() / count;
        assert_eq!(range.file, tensor.range.file, "{context:?}");
        assert_eq!(
            range.start,
            tensor.range.start + number * each,
            "{context:?}"
        );
        assert_eq!(range.len_bytes(), each, "{context:?}");
        if number == count - 1 {
            assert_eq!(range.end, tensor.range.end, "{context:?}");
        }
    }
    if count < u64::from(u32::MAX) {
        assert!(model.ranges(part(count)).is_empty(), "{context:?}");
    }
}

/// Checks that every tensor with a layer number is listed in that layer and in no other.
fn check_layers(model: &Model) {
    let numbers = model.layers().iter().map(|layer| layer.number);
    assert!(numbers.is_sorted_by(|one, next| one < next));
    let mut found = 0;
    for layer in model.layers() {
        assert!(layer.tensors.is_sorted_by(|one, next| one < next));
        for tensor in &layer.tensors {
            assert_eq!(model.tensor(*tensor).unwrap().layer, Some(layer.number));
            found += 1;
        }
        for set in &layer.expert_sets {
            assert_eq!(model.expert_set(*set).unwrap().layer, Some(layer.number));
        }
    }
    let with_layer = |(_, tensor): &(TensorId, &Tensor)| tensor.layer.is_some();
    assert_eq!(model.tensors().filter(with_layer).count(), found);
}

fn check_sets(model: &Model) {
    let mut found = 0;
    for (id, set) in (0..).map(SetId).zip(model.expert_sets()) {
        assert!(set.experts > 0);
        assert!(!set.tensors.is_empty());
        if let Some(used) = set.used_per_token {
            assert!(0 < used && used <= set.experts);
        }
        for tensor in &set.tensors {
            let tensor = model.tensor(*tensor).unwrap();
            assert_eq!(tensor.expert_set, Some(id), "{:?}", tensor.name);
            assert_eq!(tensor.layer, set.layer, "{:?}", tensor.name);
            let experts = set.experts;
            assert_eq!(tensor.read_pattern, ReadPattern::ByExpert { experts });
            found += 1;
        }
        let last = Piece::Expert {
            set: id,
            expert: set.experts - 1,
        };
        assert_eq!(model.ranges(last).len(), set.tensors.len());
    }
    let with_set = |(_, tensor): &(TensorId, &Tensor)| tensor.expert_set.is_some();
    assert_eq!(model.tensors().filter(with_set).count(), found);
}

fn check_pages(range: &ByteRange) {
    let size = PageSize::new(4096).unwrap();
    let touched = size.overlapping(range);
    let filled = size.contained(range);
    assert_eq!(size.shared_bytes(touched, range), range.len_bytes());
    assert_eq!(touched.is_empty(), range.is_empty());
    if !filled.is_empty() {
        assert!(touched.start <= filled.start && filled.end <= touched.end);
        let bytes = (filled.end - filled.start) * size.bytes();
        assert_eq!(size.shared_bytes(filled, range), bytes);
    }
}

/// Reads the vocabulary of a file and checks its size. It can be up to three times larger than the
/// file, because an invalid byte is replaced with U+FFFD, which has three bytes in UTF-8.
pub fn check_vocabulary(path: &Path) {
    match Vocabulary::read(path) {
        Ok(vocabulary) => {
            let all = (0..).map_while(|number| vocabulary.get(number));
            let bytes = all.map(<[u8]>::len).sum::<usize>();
            assert!(u64::try_from(bytes).unwrap() <= 3 * path.metadata().unwrap().len());
        }
        Err(error) => check_message(&error),
    }
}

/// Checks that an error message is safe to print: a single line of limited length without control
/// characters.
pub fn check_message(error: &Error) {
    let reason = error.to_string();
    assert!(!reason.is_empty());
    assert!(!reason.chars().any(char::is_control), "{reason:?}");
    assert!(reason.chars().count() < 1000, "{reason:?}");
}
