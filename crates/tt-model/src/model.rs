//! The model with its layers and expert sets, and the byte ranges of its pieces.

use std::collections::{BTreeMap, HashMap};

use crate::error::shown;
use crate::header::check_count;
use crate::kind::{Family, Name, family, guesses_ahead, never_loaded, scores_with_token_table};
use crate::{ByteRange, Error, Kind, ModelFile, Reading, SetNo, Table, Tensor, TensorNo};

/// Tensors with the same block number (`blk.N.`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layer {
    pub number: u32,
    /// In file order.
    pub tensors: Vec<TensorNo>,
    pub expert_sets: Vec<SetNo>,
}

/// Stacked tensors of one layer that are indexed by the same expert IDs. A layer can have several
/// sets with different numbers of experts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExpertSet {
    pub layer: Option<u32>,
    /// Number of experts. It comes from the tensor shapes, because the number in the metadata may
    /// be that of another set.
    pub experts: u32,
    /// Number of experts selected per token, at most `experts`. `None` if the file doesn't specify
    /// it.
    pub used_per_token: Option<u32>,
    pub tensors: Vec<TensorNo>,
}

/// Part of a model whose byte ranges can be looked up with [`Model::ranges`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Piece {
    Tensor(TensorNo),
    /// One expert: its slice of every tensor in the set.
    Expert {
        set: SetNo,
        expert: u32,
    },
    /// One expert's slice of a single tensor.
    Slice {
        tensor: TensorNo,
        expert: u32,
    },
    /// Rows of a tensor that is read by row.
    Rows {
        tensor: TensorNo,
        first: u64,
        count: u64,
    },
    /// Bytes of a tensor, relative to its start.
    Bytes {
        tensor: TensorNo,
        start: u64,
        end: u64,
    },
}

/// Number of bytes that a pass over one token reads, predicted from the file. Tensors that the
/// engine doesn't load are not counted.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OneToken {
    /// Tensors that every pass reads completely.
    pub whole_bytes: u64,
    /// Slices of the selected experts.
    pub expert_bytes: u64,
    /// One row of each tensor that is read by row.
    pub row_bytes: u64,
    /// Set if the file doesn't specify how many experts are selected, or if the slices of the
    /// experts can't be located. The numbers above are then a lower bound.
    pub incomplete: bool,
}

impl OneToken {
    pub fn total_bytes(&self) -> u64 {
        self.whole_bytes + self.expert_bytes + self.row_bytes
    }
}

/// A model with its files, tensors, layers and expert sets.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Model {
    table: Table,
    tensors: Vec<Tensor>,
    layers: Vec<Layer>,
    expert_sets: Vec<ExpertSet>,
    by_name: HashMap<String, TensorNo>,
}

impl Model {
    /// Builds a model from its tensor table.
    ///
    /// Fails if the table has too many tensors or is inconsistent: a tensor outside its file,
    /// overlapping tensors, duplicate names, or tensors that are not in file order.
    pub fn new(table: Table) -> Result<Model, Error> {
        check_count(u64::try_from(table.entries.len()).unwrap_or(u64::MAX))?;
        let places = table.places()?;
        let mut by_name = HashMap::new();
        for (no, entry) in (0..).map(TensorNo).zip(&table.entries) {
            if by_name.insert(entry.name.clone(), no).is_some() {
                let name = shown(&entry.name);
                return Err(Error::new(format!("duplicate tensor {name}")));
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

    /// The table that the model was built from.
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub fn name(&self) -> &str {
        &self.table.name
    }

    pub fn files(&self) -> &[ModelFile] {
        &self.table.files
    }

    /// Total size of all files.
    pub fn size_bytes(&self) -> u64 {
        self.table.files.iter().map(|file| file.size_bytes).sum()
    }

    pub fn tensors(&self) -> impl Iterator<Item = (TensorNo, &Tensor)> {
        (0..).map(TensorNo).zip(&self.tensors)
    }

    /// Returns `None` if there is no such tensor. The number may come from a recording, so this
    /// isn't necessarily a bug in the caller.
    pub fn tensor(&self, no: TensorNo) -> Option<&Tensor> {
        self.tensors.get(usize::try_from(no.0).ok()?)
    }

    pub fn find(&self, name: &str) -> Option<TensorNo> {
        self.by_name.get(name).copied()
    }

    /// Layers sorted by number. There can be gaps in the numbers.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn expert_sets(&self) -> &[ExpertSet] {
        &self.expert_sets
    }

    pub fn expert_set(&self, no: SetNo) -> Option<&ExpertSet> {
        self.expert_sets.get(usize::try_from(no.0).ok()?)
    }

    /// Returns the byte ranges of a piece. Empty if the model doesn't have it.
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

    /// Predicts how much a pass over one token reads. An embedding table that is also the output
    /// matrix is counted completely.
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

/// Marks the tensors that llama.cpp doesn't load with default options.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn mark_skipped(tensors: &mut [Tensor]) {
    // MTP layers come after all other layers and are not loaded by default. If a file has no other
    // layers, it is a draft model, and then they are loaded.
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

/// Groups the stacked tensors into expert sets, and stores the number of its set in each tensor.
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
        // This always fits: there are no more sets than tensors, and `check_count` limits those.
        tensor.expert_set = u32::try_from(place).ok().map(SetNo);
        if let Some(set) = sets.get_mut(place) {
            set.tensors.push(no);
            continue;
        }
        let stated = match family {
            Family::FeedForward => used_in(&table.experts_used, tensor.layer),
            Family::AttentionValue => used_in(&table.value_experts_used, tensor.layer),
            // Two selected experts can share a chunk expert, so the number in use varies.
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

/// Returns how many experts a layer uses. `stated` has one number for all layers or one per layer,
/// with 0 for layers without experts. If the layer does have experts, 0 means that the number is
/// unknown.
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
        // The layer always exists, because the set got its number from one of the layer's tensors.
        if let Some(layer) = set.layer.and_then(|number| layers.get_mut(&number)) {
            layer.expert_sets.push(no);
        }
    }
    layers.into_values().collect()
}
