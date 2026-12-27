//! What holds for every model that opens, also when its file was made to do harm.

use std::path::Path;

use tt_model::{
    ByteRange, Error, Kind, Model, PageSize, Piece, Reading, SetNo, Tensor, TensorNo, Words,
};

/// Asks the model everything that one can ask, and compares the answers with each other.
pub fn check(model: &Model) {
    let mut all_bytes = 0;
    let mut before: Option<ByteRange> = None;
    for (no, tensor) in model.tensors() {
        let what = &tensor.name;
        let range = tensor.range;
        let file = &model.files()[usize::try_from(range.file.0).unwrap()];
        assert!(range.start <= range.end, "{what:?}");
        assert!(range.end <= file.size_bytes, "{what:?}");
        if let Some(before) = before.filter(|before| before.file == range.file) {
            assert!(before.end <= range.start, "{what:?} overlaps");
        }
        before = Some(range);
        all_bytes += range.len_bytes();

        assert_eq!(model.find(what), Some(no), "{what:?}");
        assert!(!tensor.shape.is_empty(), "{what:?}");
        assert_eq!(model.piece_bytes(Piece::Tensor(no)), range.len_bytes());
        check_parts(model, no, tensor);
        check_pages(&range);
    }
    check_layers(model);
    check_sets(model);

    let token = model.one_token();
    assert!(token.total_bytes() <= all_bytes);
    assert!(all_bytes <= model.size_bytes());
    for no in model.converted_at_load() {
        assert!(!model.tensor(no).unwrap().skipped);
    }
    // A recording keeps nothing but the table.
    assert_eq!(Model::new(model.table().clone()).as_ref(), Ok(model));
}

/// The slices of all experts, or all rows, are the tensor: they lie side by side, and nothing is
/// left over.
fn check_parts(model: &Model, no: TensorNo, tensor: &Tensor) {
    let what = &tensor.name;
    let (count, part): (u64, Box<dyn Fn(u64) -> Piece>) = match tensor.reading {
        Reading::Whole => return,
        Reading::ByExpert { experts } => (
            u64::from(experts),
            Box::new(move |expert| Piece::Slice {
                tensor: no,
                expert: u32::try_from(expert).unwrap(),
            }),
        ),
        Reading::ByRow { rows } | Reading::ByRowAndWhole { rows } => (
            rows,
            Box::new(move |first| Piece::Rows {
                tensor: no,
                first,
                count: 1,
            }),
        ),
    };
    assert_eq!(tensor.kind == Kind::Experts, tensor.expert_set.is_some());
    // A file can have more rows than anybody can wait for.
    let some = (0..count.min(3)).chain(count.saturating_sub(3)..count);
    for number in some {
        let [range] = model.ranges(part(number))[..] else {
            panic!("{what:?}: {number} is not one stretch of bytes");
        };
        let each = tensor.range.len_bytes() / count;
        assert_eq!(range.file, tensor.range.file, "{what:?}");
        assert_eq!(range.start, tensor.range.start + number * each, "{what:?}");
        assert_eq!(range.len_bytes(), each, "{what:?}");
        if number == count - 1 {
            assert_eq!(range.end, tensor.range.end, "{what:?}");
        }
    }
    if count < u64::from(u32::MAX) {
        assert!(model.ranges(part(count)).is_empty(), "{what:?}");
    }
}

/// Every tensor that has a layer stands in the list of this one, and in no other.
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
    let with_layer = |(_, tensor): &(TensorNo, &Tensor)| tensor.layer.is_some();
    assert_eq!(model.tensors().filter(with_layer).count(), found);
}

fn check_sets(model: &Model) {
    let mut found = 0;
    for (no, set) in (0..).map(SetNo).zip(model.expert_sets()) {
        assert!(set.experts > 0);
        assert!(!set.tensors.is_empty());
        if let Some(used) = set.used_per_token {
            assert!(0 < used && used <= set.experts);
        }
        for tensor in &set.tensors {
            let tensor = model.tensor(*tensor).unwrap();
            assert_eq!(tensor.expert_set, Some(no), "{:?}", tensor.name);
            assert_eq!(tensor.layer, set.layer, "{:?}", tensor.name);
            let experts = set.experts;
            assert_eq!(tensor.reading, Reading::ByExpert { experts });
            found += 1;
        }
        let last = Piece::Expert {
            set: no,
            expert: set.experts - 1,
        };
        assert_eq!(model.ranges(last).len(), set.tensors.len());
    }
    let with_set = |(_, tensor): &(TensorNo, &Tensor)| tensor.expert_set.is_some();
    assert_eq!(model.tensors().filter(with_set).count(), found);
}

fn check_pages(range: &ByteRange) {
    let size = PageSize::new(4096).unwrap();
    let touched = size.touched(range);
    let filled = size.filled(range);
    assert_eq!(size.shared_bytes(touched, range), range.len_bytes());
    assert_eq!(touched.is_empty(), range.is_empty());
    if !filled.is_empty() {
        assert!(touched.start <= filled.start && filled.end <= touched.end);
        let bytes = (filled.end - filled.start) * size.bytes();
        assert_eq!(size.shared_bytes(filled, range), bytes);
    }
}

/// Reads the words of a file. Each of its bytes stands for at most three: a wrong one becomes the
/// sign for a letter that nobody can read.
pub fn check_words(path: &Path) {
    match Words::read(path) {
        Ok(words) => {
            let all = (0..).map_while(|no| words.get(no));
            let bytes = all.map(<[u8]>::len).sum::<usize>();
            assert!(u64::try_from(bytes).unwrap() <= 3 * path.metadata().unwrap().len());
        }
        Err(why) => check_sentence(&why),
    }
}

/// The reason can be printed as it is: one line that a terminal does not obey, and not endless.
pub fn check_sentence(why: &Error) {
    let why = why.to_string();
    assert!(!why.is_empty());
    assert!(!why.chars().any(char::is_control), "{why:?}");
    assert!(why.chars().count() < 1000, "{why:?}");
}
