//! The model, and the questions that can be asked about it.

use std::collections::{BTreeMap, HashMap};

use crate::error::shown;
use crate::header::check_count;
use crate::kind::{Family, Name, family, guesses_ahead, never_loaded, scores_with_token_table};
use crate::{ByteRange, Error, Kind, ModelFile, Reading, SetNo, Table, Tensor, TensorNo};

/// The tensors that share a block number.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layer {
    pub number: u32,
    /// In the order of the files.
    pub tensors: Vec<TensorNo>,
    pub expert_sets: Vec<SetNo>,
}

/// The stacked tensors of one layer that are read by the same expert numbers. A layer can have two
/// such sets with different numbers of experts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExpertSet {
    pub layer: Option<u32>,
    /// Read from the shape of the tensors, never from the settings in the file, which can speak of
    /// another set.
    pub experts: u32,
    /// None when the file does not say it. Never more than there are.
    pub used_per_token: Option<u32>,
    pub tensors: Vec<TensorNo>,
}

/// A part of the model that one can ask about.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Piece {
    Tensor(TensorNo),
    /// One expert with its slice of every tensor of the set.
    Expert {
        set: SetNo,
        expert: u32,
    },
    /// One expert's slice of one tensor.
    Slice {
        tensor: TensorNo,
        expert: u32,
    },
    /// Rows of a table.
    Rows {
        tensor: TensorNo,
        first: u64,
        count: u64,
    },
    /// Bytes of a tensor, counted from its start.
    Bytes {
        tensor: TensorNo,
        start: u64,
        end: u64,
    },
}

/// What a pass over one token reads, as far as the file says it. Tensors that the engine skips do
/// not count.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OneToken {
    /// Tensors that every token reads from end to end.
    pub whole_bytes: u64,
    /// The slices of the chosen experts.
    pub expert_bytes: u64,
    /// One row of every table that is read by row.
    pub row_bytes: u64,
    /// The file does not say how many experts of some set are used, or where the bytes of each one
    /// are. So the true number is higher.
    pub incomplete: bool,
}

impl OneToken {
    pub fn total_bytes(&self) -> u64 {
        self.whole_bytes + self.expert_bytes + self.row_bytes
    }
}

/// A model: its files, its tensors, its layers and its sets of experts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Model {
    table: Table,
    tensors: Vec<Tensor>,
    layers: Vec<Layer>,
    expert_sets: Vec<ExpertSet>,
    by_name: HashMap<String, TensorNo>,
}

impl Model {
    /// Fails when the table lists more tensors than any engine can load, or contradicts itself: a
    /// tensor outside of its file, two tensors that share a byte, a name that stands twice, tensors
    /// that are not in the order of the files.
    pub fn new(table: Table) -> Result<Model, Error> {
        check_count(u64::try_from(table.entries.len()).unwrap_or(u64::MAX))?;
        let places = table.places()?;
        let mut by_name = HashMap::new();
        for (no, entry) in (0..).map(TensorNo).zip(&table.entries) {
            if by_name.insert(entry.name.clone(), no).is_some() {
                let name = shown(&entry.name);
                return Err(Error::new(format!("it lists the tensor {name} twice")));
            }
        }
        let scores_with_table =
            !by_name.contains_key("output.weight") && scores_with_token_table(&table.architecture);
        let mut tensors: Vec<Tensor> = table
            .entries
            .iter()
            .zip(places)
            .map(|(entry, place)| {
                let scores_too = scores_with_table && entry.name == "token_embd.weight";
                Tensor::new(entry, place, &table.architecture, scores_too)
            })
            .collect();
        mark_skipped(&mut tensors);
        let expert_sets = join_experts(&mut tensors, &table);
        let layers = join_layers(&tensors, &expert_sets);
        Ok(Model {
            table,
            tensors,
            layers,
            expert_sets,
            by_name,
        })
    }

    /// The table that this model was made of.
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub fn name(&self) -> &str {
        &self.table.name
    }

    pub fn files(&self) -> &[ModelFile] {
        &self.table.files
    }

    /// The size of all files together.
    pub fn size_bytes(&self) -> u64 {
        self.table.files.iter().map(|file| file.size_bytes).sum()
    }

    pub fn tensors(&self) -> impl Iterator<Item = (TensorNo, &Tensor)> {
        (0..).map(TensorNo).zip(&self.tensors)
    }

    /// None when the model has no tensor with this number. Numbers can come from a recording, so
    /// this is no fault of the caller.
    pub fn tensor(&self, no: TensorNo) -> Option<&Tensor> {
        self.tensors.get(usize::try_from(no.0).ok()?)
    }

    pub fn find(&self, name: &str) -> Option<TensorNo> {
        self.by_name.get(name).copied()
    }

    /// In the order of their numbers. A number can be missing.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn expert_sets(&self) -> &[ExpertSet] {
        &self.expert_sets
    }

    pub fn expert_set(&self, no: SetNo) -> Option<&ExpertSet> {
        self.expert_sets.get(usize::try_from(no.0).ok()?)
    }

    /// The bytes of the model files that belong to a piece. Empty when the model has no such piece.
    pub fn ranges(&self, piece: Piece) -> Vec<ByteRange> {
        let one = |range: Option<ByteRange>| range.into_iter().collect();
        match piece {
            Piece::Tensor(tensor) => one(self.tensor(tensor).map(|t| t.range)),
            Piece::Expert { set, expert } => self
                .expert_set(set)
                .into_iter()
                .flat_map(|set| &set.tensors)
                .filter_map(|tensor| self.tensor(*tensor)?.slice(expert))
                .collect(),
            Piece::Slice { tensor, expert } => {
                one(self.tensor(tensor).and_then(|t| t.slice(expert)))
            }
            Piece::Rows {
                tensor,
                first,
                count,
            } => one(self.tensor(tensor).and_then(|t| t.rows(first, count))),
            Piece::Bytes { tensor, start, end } => {
                one(self.tensor(tensor).and_then(|t| t.part(start, end)))
            }
        }
    }

    pub fn piece_bytes(&self, piece: Piece) -> u64 {
        self.ranges(piece).iter().map(ByteRange::len_bytes).sum()
    }

    /// What a pass over one token reads. A table that is the output matrix as well is read from end
    /// to end.
    pub fn one_token(&self) -> OneToken {
        let mut sum = OneToken::default();
        for tensor in self.tensors.iter().filter(|tensor| !tensor.skipped) {
            let bytes = tensor.range.len_bytes();
            match tensor.reading {
                Reading::Whole if tensor.kind == Kind::Experts => sum.incomplete = true,
                Reading::Whole | Reading::ByRowAndWhole { .. } => sum.whole_bytes += bytes,
                Reading::ByRow { rows } => sum.row_bytes += bytes / rows,
                Reading::ByExpert { experts } => {
                    let used = tensor
                        .expert_set
                        .and_then(|set| self.expert_set(set)?.used_per_token);
                    sum.expert_bytes += bytes / u64::from(experts) * u64::from(used.unwrap_or(1));
                    sum.incomplete |= used.is_none();
                }
            }
        }
        sum
    }
}

/// Marks what the engine does not load with default options.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn mark_skipped(tensors: &mut [Tensor]) {
    // The layers that guess the tokens after the next one are the last of the model. A file that
    // holds nothing else is a helper of its own, and then the engine loads them.
    let first = tensors.iter().filter_map(|tensor| tensor.layer).min();
    let first_guessing = tensors
        .iter()
        .filter(|tensor| guesses_ahead(Name::parse(&tensor.name)))
        .filter_map(|tensor| tensor.layer)
        .min()
        .filter(|layer| Some(*layer) != first);
    for tensor in tensors {
        let guesses = first_guessing.is_some_and(|first| tensor.layer >= Some(first));
        tensor.skipped = guesses || never_loaded(Name::parse(&tensor.name).base);
    }
}

/// Joins the stacked tensors that share expert numbers, and tells each tensor its set.
fn join_experts(tensors: &mut [Tensor], table: &Table) -> Vec<ExpertSet> {
    let mut sets: Vec<ExpertSet> = Vec::new();
    let mut known: BTreeMap<(Option<u32>, Family, u32), usize> = BTreeMap::new();
    for (no, tensor) in (0..).map(TensorNo).zip(tensors) {
        let Reading::ByExpert { experts } = tensor.reading else {
            continue;
        };
        let Some(family) = family(Name::parse(&tensor.name).base) else {
            continue;
        };
        let place = *known
            .entry((tensor.layer, family, experts))
            .or_insert(sets.len());
        // There are at most as many sets as tensors, and those were counted.
        tensor.expert_set = u32::try_from(place).ok().map(SetNo);
        if let Some(set) = sets.get_mut(place) {
            set.tensors.push(no);
            continue;
        }
        let stated = match family {
            Family::FeedForward => used_in(&table.experts_used, tensor.layer),
            Family::AttentionValue => used_in(&table.value_experts_used, tensor.layer),
            // Two chosen experts can lie in one group, so the number of groups in use is not known
            // beforehand.
            Family::Grouped => None,
        };
        sets.push(ExpertSet {
            layer: tensor.layer,
            experts,
            used_per_token: stated.map(|used| used.min(experts)),
            tensors: vec![no],
        });
    }
    sets
}

/// A list has one number for each layer, and zero for a layer without experts. So a zero for a
/// layer that has some says nothing.
// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::load_hparams
fn used_in(stated: &[u32], layer: Option<u32>) -> Option<u32> {
    let used = match stated {
        [one] => Some(*one),
        several => several.get(usize::try_from(layer?).ok()?).copied(),
    };
    used.filter(|used| *used > 0)
}

fn join_layers(tensors: &[Tensor], sets: &[ExpertSet]) -> Vec<Layer> {
    let mut layers: BTreeMap<u32, Layer> = BTreeMap::new();
    for (no, tensor) in (0..).map(TensorNo).zip(tensors) {
        if let Some(number) = tensor.layer {
            let layer = layers.entry(number).or_insert_with(|| Layer {
                number,
                tensors: Vec::new(),
                expert_sets: Vec::new(),
            });
            layer.tensors.push(no);
        }
    }
    for (no, set) in (0..).map(SetNo).zip(sets) {
        // The layer of a set is the layer of its tensors, so it is there.
        if let Some(layer) = set.layer.and_then(|number| layers.get_mut(&number)) {
            layer.expert_sets.push(no);
        }
    }
    layers.into_values().collect()
}
