//! The model with its layers and expert sets, and the byte ranges of its pieces.

use std::collections::{BTreeMap, HashMap};

use crate::error::escape_name;
use crate::header::check_count;
use crate::kind::{ExpertFamily, TensorName, family, has_tied_output, is_mtp_tensor, never_loaded};
use crate::ollama::{ENCODER, is_outside_text_model};
use crate::{
    ByteRange, Error, ModelFile, ReadPattern, SetId, Tensor, TensorId, TensorKind, TensorTable,
};

/// Tensors with the same block number (`blk.N.`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layer {
    pub number: u32,
    /// In file order.
    pub tensors: Vec<TensorId>,
    pub expert_sets: Vec<SetId>,
}

/// Stacked tensors of one layer that are indexed by the same expert IDs. A layer can have several
/// sets with different numbers of experts.
///
/// The LoRA adapters of Granite Switch are stored and selected in the same way, so those of a layer
/// are a set too. Its experts are the adapter slots.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExpertSet {
    pub layer: Option<u32>,
    /// Whether this set contains adapters instead of experts.
    pub is_adapters: bool,
    /// Number of experts. It comes from the tensor shapes, because the number in the metadata may
    /// be that of another set.
    pub experts: u32,
    /// Number of experts selected per token, at most `experts`. `None` if the file doesn't specify
    /// it.
    pub used_per_token: Option<u32>,
    pub tensors: Vec<TensorId>,
}

/// Part of a model whose byte ranges can be looked up with [`Model::ranges`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Piece {
    Tensor(TensorId),
    /// One expert: its slice of every tensor in the set.
    Expert {
        set: SetId,
        expert: u32,
    },
    /// One expert's slice of a single tensor.
    Slice {
        tensor: TensorId,
        expert: u32,
    },
    /// Rows of a tensor that is read by row.
    Rows {
        tensor: TensorId,
        first: u64,
        count: u64,
    },
    /// Bytes of a tensor, relative to its start.
    Bytes {
        tensor: TensorId,
        start: u64,
        end: u64,
    },
}

/// Number of bytes that a pass over one token reads, predicted from the file. Tensors that the
/// engine doesn't load are not counted.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OneTokenReads {
    /// Tensors that every pass reads completely.
    pub whole_bytes: u64,
    /// Slices of the selected experts and adapters.
    pub expert_bytes: u64,
    /// One row of each tensor that is read by row.
    pub row_bytes: u64,
    /// Set if the file doesn't specify how many experts are selected, or if the slices of the
    /// experts can't be located. The numbers above are then a lower bound.
    pub incomplete: bool,
}

impl OneTokenReads {
    pub fn total_bytes(&self) -> u64 {
        self.whole_bytes + self.expert_bytes + self.row_bytes
    }
}

/// A model with its files, tensors, layers and expert sets.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Model {
    table: TensorTable,
    tensors: Vec<Tensor>,
    layers: Vec<Layer>,
    expert_sets: Vec<ExpertSet>,
    by_name: HashMap<String, TensorId>,
}

impl Model {
    /// Builds a model from its tensor table.
    ///
    /// Fails if the table has too many tensors or is inconsistent: a tensor outside its file,
    /// overlapping tensors, duplicate names, or tensors that are not in file order.
    pub fn new(table: TensorTable) -> Result<Model, Error> {
        check_count(u64::try_from(table.entries.len()).unwrap_or(u64::MAX))?;
        let ranges = table.byte_ranges()?;
        let mut by_name = HashMap::new();
        for (id, entry) in (0..).map(TensorId).zip(&table.entries) {
            if by_name.insert(entry.name.clone(), id).is_some() {
                let name = escape_name(&entry.name);
                return Err(Error::new(format!("duplicate tensor {name}")));
            }
        }
        let scores_with_table =
            !by_name.contains_key("output.weight") && has_tied_output(&table.architecture);
        let mut tensors: Vec<Tensor> = table
            .entries
            .iter()
            .zip(ranges)
            .map(|(entry, range)| {
                let is_tied_output = scores_with_table && entry.name == "token_embd.weight";
                Tensor::new(entry, range, &table.architecture, is_tied_output)
            })
            .collect();
        for (id, tensor) in (0..).map(TensorId).zip(&tensors) {
            // If the file has a tensor with this name, the name belongs to that one.
            let name = tensor.engine_name().to_owned();
            by_name.entry(name).or_insert(id);
        }
        mark_skipped(&mut tensors, &table.architecture);
        let expert_sets = group_experts(&mut tensors, &table);
        let layers = group_layers(&tensors, &expert_sets);
        Ok(Model {
            table,
            tensors,
            layers,
            expert_sets,
            by_name,
        })
    }

    /// The table that the model was built from.
    pub fn table(&self) -> &TensorTable {
        &self.table
    }

    pub fn name(&self) -> &str {
        &self.table.name
    }

    pub fn files(&self) -> &[ModelFile] {
        &self.table.files
    }

    /// Total size of all files. Only the model itself counts if it's inside a llamafile.
    pub fn size_bytes(&self) -> u64 {
        let files = self.table.files.iter();
        let of_model = |file: &ModelFile| file.size_bytes.saturating_sub(file.model_start);
        files.map(of_model).sum()
    }

    pub fn tensors(&self) -> impl Iterator<Item = (TensorId, &Tensor)> {
        (0..).map(TensorId).zip(&self.tensors)
    }

    /// Returns `None` if there is no such tensor. The number may come from a recording, so this
    /// isn't necessarily a bug in the caller.
    pub fn tensor(&self, id: TensorId) -> Option<&Tensor> {
        self.tensors.get(usize::try_from(id.0).ok()?)
    }

    /// Whether this is an mmproj file. It contains encoders for images or audio, whose results are the
    /// input of a text model in another file. It can also contain a model that generates audio from
    /// the output of the text model.
    // ENGINE(llama.cpp b13710): gguf-py/gguf/constants.py MODEL_ARCH.MMPROJ
    pub fn is_encoder(&self) -> bool {
        self.table.architecture == ENCODER
    }

    /// Whether the tensor of an mmproj file processes audio. The same file can also contain an encoder
    /// for images, which the engine computes separately.
    // ENGINE(llama.cpp b13710): tools/mtmd/mtmd-impl.h TN_CONV1D, TN_MM_AUDIO_MLP
    pub fn is_audio_tensor(&self, id: TensorId) -> bool {
        let is_audio = |name: &str| name.starts_with("a.") || name.starts_with("mm.a.");
        self.tensor(id).is_some_and(|tensor| is_audio(&tensor.name))
    }

    /// Whether the tensor of an mmproj file generates audio, for example speech. Such a file doesn't
    /// have to contain an encoder.
    // ENGINE(llama.cpp b13710): tools/mtmd/mtmd-impl.h TN_A_GEN_CODE_HEAD, TN_A_GEN_WAV_PRE_CONV
    pub fn is_audio_output_tensor(&self, id: TensorId) -> bool {
        self.tensor(id)
            .is_some_and(|tensor| tensor.name.starts_with("a.gen."))
    }

    /// Finds a tensor by its name in the file or in the engine.
    pub fn find(&self, name: &str) -> Option<TensorId> {
        self.by_name.get(name).copied()
    }

    /// Layers sorted by number. There can be gaps in the numbers.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn expert_sets(&self) -> &[ExpertSet] {
        &self.expert_sets
    }

    pub fn expert_set(&self, id: SetId) -> Option<&ExpertSet> {
        self.expert_sets.get(usize::try_from(id.0).ok()?)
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
                one(self.tensor(tensor).and_then(|t| t.sub_range(start, end)))
            }
        }
    }

    pub fn piece_bytes(&self, piece: Piece) -> u64 {
        self.ranges(piece).iter().map(ByteRange::len_bytes).sum()
    }

    /// Predicts how much a pass over one token reads. An embedding table that is also the output
    /// matrix is counted completely.
    pub fn one_token_reads(&self) -> OneTokenReads {
        let mut sum = OneTokenReads::default();
        for tensor in self.tensors.iter().filter(|tensor| !tensor.skipped) {
            let bytes = tensor.range.len_bytes();
            match tensor.read_pattern {
                ReadPattern::Whole
                    if matches!(tensor.kind, TensorKind::Experts | TensorKind::Adapters) =>
                {
                    sum.incomplete = true;
                }
                ReadPattern::Whole | ReadPattern::ByRowAndWhole { .. } => sum.whole_bytes += bytes,
                ReadPattern::ByRow { rows } => sum.row_bytes += bytes / rows,
                ReadPattern::ByExpert { experts } => {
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

/// Marks the tensors that a pass doesn't use with default options.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn mark_skipped(tensors: &mut [Tensor], architecture: &str) {
    // MTP layers come after all other layers and are not loaded by default. If a file has no other
    // layers, it is a draft model, and then they are loaded.
    let first = tensors.iter().filter_map(|tensor| tensor.layer).min();
    let first_mtp_layer = tensors
        .iter()
        .filter(|tensor| is_mtp_tensor(TensorName::parse(tensor.engine_name())))
        .filter_map(|tensor| tensor.layer)
        .min()
        .filter(|layer| Some(*layer) != first);
    for tensor in tensors {
        let is_mtp = first_mtp_layer.is_some_and(|first| tensor.layer >= Some(first));
        tensor.skipped = is_mtp
            || is_outside_text_model(architecture, &tensor.name)
            || never_loaded(TensorName::parse(tensor.engine_name()).base);
    }
}

/// Groups the stacked tensors into expert sets, and stores the number of its set in each tensor.
fn group_experts(tensors: &mut [Tensor], table: &TensorTable) -> Vec<ExpertSet> {
    let mut sets: Vec<ExpertSet> = Vec::new();
    let mut known: BTreeMap<(Option<u32>, ExpertFamily, u32), usize> = BTreeMap::new();
    for (id, tensor) in (0..).map(TensorId).zip(tensors) {
        let ReadPattern::ByExpert { experts } = tensor.read_pattern else {
            continue;
        };
        let family = match tensor.kind {
            TensorKind::Adapters => Some(ExpertFamily::Adapters),
            _ => family(TensorName::parse(tensor.engine_name()).base),
        };
        let Some(family) = family else {
            continue;
        };
        let index = *known
            .entry((tensor.layer, family, experts))
            .or_insert(sets.len());
        // This always fits: there are no more sets than tensors, and `check_count` limits those.
        tensor.expert_set = u32::try_from(index).ok().map(SetId);
        if let Some(set) = sets.get_mut(index) {
            set.tensors.push(id);
            continue;
        }
        let specified = match family {
            ExpertFamily::FeedForward => experts_used_in_layer(&table.experts_used, tensor.layer),
            ExpertFamily::AttentionValue => {
                experts_used_in_layer(&table.value_experts_used, tensor.layer)
            }
            // Two selected experts can share a chunk expert, so the number in use varies.
            ExpertFamily::Grouped => None,
            ExpertFamily::Adapters => Some(1),
        };
        sets.push(ExpertSet {
            layer: tensor.layer,
            is_adapters: family == ExpertFamily::Adapters,
            experts,
            used_per_token: specified.map(|used| used.min(experts)),
            tensors: vec![id],
        });
    }
    sets
}

/// Returns how many experts a layer uses. `specified` has one number for all layers or one per
/// layer, with 0 for layers without experts. If the layer does have experts, 0 means that the
/// number is unknown.
// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::load_hparams
fn experts_used_in_layer(specified: &[u32], layer: Option<u32>) -> Option<u32> {
    let used = match specified {
        [one] => Some(*one),
        several => several.get(usize::try_from(layer?).ok()?).copied(),
    };
    used.filter(|used| *used > 0)
}

fn group_layers(tensors: &[Tensor], sets: &[ExpertSet]) -> Vec<Layer> {
    let mut layers: BTreeMap<u32, Layer> = BTreeMap::new();
    for (id, tensor) in (0..).map(TensorId).zip(tensors) {
        if let Some(number) = tensor.layer {
            let layer = layers.entry(number).or_insert_with(|| Layer {
                number,
                tensors: Vec::new(),
                expert_sets: Vec::new(),
            });
            layer.tensors.push(id);
        }
    }
    for (id, set) in (0..).map(SetId).zip(sets) {
        // The layer always exists, because the set got its number from one of the layer's tensors.
        if let Some(layer) = set.layer.and_then(|number| layers.get_mut(&number)) {
            layer.expert_sets.push(id);
        }
    }
    layers.into_values().collect()
}
