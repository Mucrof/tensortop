//! A compute graph, stored so that single tensors can be looked up quickly.

use std::collections::BTreeSet;

use tt_model::{Model, TensorId};

use crate::layout::ModelLayout;
use crate::numbers::index;
use crate::{Access, ComputeGraph, GraphMatch, Location, PassKind};

/// Bits for the ways of reading a tensor. Each way has one bit per location.
pub(crate) const WHOLE: u16 = 0b11111;
pub(crate) const ROWS: u16 = WHOLE << 5;
pub(crate) const EXPERTS: u16 = WHOLE << 10;
/// Set if no graph has named the tensor and its location is only known from a memory search. The
/// location is stored in the bits of [`WHOLE`], although it's unknown how the tensor is read.
pub(crate) const SCAN_ONLY: u16 = 1 << 15;

/// The bits of repacked and copied tensors, for all ways of reading.
pub(crate) const COPY: u16 = location_bits(Location::Repacked) | location_bits(Location::Copied);
/// The bits of all locations.
pub(crate) const ALL_LOCATIONS: u16 = WHOLE | ROWS | EXPERTS;
/// The same without GPU memory. What a pass reads from there needs no RAM for the page cache.
pub(crate) const WITHOUT_GPU: u16 = ALL_LOCATIONS & !location_bits(Location::Gpu);

/// Returns the bits of one location, for all ways of reading.
pub(crate) const fn location_bits(location: Location) -> u16 {
    let nth = match location {
        Location::File => 0,
        Location::Repacked => 1,
        Location::Copied => 2,
        Location::Gpu => 3,
        Location::Unknown => 4,
    };
    0b1_00001_00001 << nth
}

#[derive(PartialEq, Eq, Debug)]
pub(crate) struct Graph {
    /// How a pass reads each tensor of the model, and from which location.
    pub access: Vec<u16>,
    /// Index of each expert set with the number of experts that a token uses (0 if unknown), in the
    /// order in which the engine computes them.
    pub expert_sets: Vec<(usize, u32)>,
    /// Indices of the expert sets that the engine doesn't only read from GPU memory.
    pub sets_without_gpu: BTreeSet<usize>,
    /// Indices of the tensors that are read by row, in ascending order.
    pub tables: Vec<usize>,
    pub matched: GraphMatch,
    pub cache_bytes: Option<u64>,
    pub uses_expert_cache: bool,
    /// Total size of the tensors in the graph.
    pub bytes: u64,
    /// Whether the engine can wait for another device without using the CPU. That is also possible
    /// if the location of a tensor is unknown, for example because it's on another machine.
    pub may_wait_for_gpu: bool,
    pub computes_logits: bool,
    /// The kind of its passes if the model is an encoder. `None` for a text model, where the kind
    /// depends on the tokens of each pass.
    pub encoder_kind: Option<PassKind>,
}

impl Graph {
    /// Fails if the graph contains something that the model doesn't have.
    pub(crate) fn new(
        graph: &ComputeGraph,
        model: &Model,
        layout: &ModelLayout,
    ) -> Result<Graph, &'static str> {
        let mut expert_sets: Vec<(usize, u32)> = Vec::new();
        for selection in &graph.selections {
            let tensor = model.tensor(selection.tensor).ok_or("unknown tensor")?;
            let set = tensor.expert_set.ok_or("not an expert tensor")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            let set = index(set.0);
            if expert_sets.iter().any(|(other, _)| *other == set)
                || selection.used_per_token > experts
            {
                return Err("invalid expert set");
            }
            expert_sets.push((set, selection.used_per_token));
        }
        // One bit for each combination of access and location, for every tensor.
        let mut access = vec![0; layout.tensors.len()];
        for read in &graph.reads {
            let bits = match read.access {
                Access::Whole => WHOLE,
                Access::Rows => ROWS,
                Access::Experts => EXPERTS,
            };
            let tensor = access.get_mut(index(read.tensor.0));
            *tensor.ok_or("unknown tensor")? |= bits & location_bits(read.location);
        }
        let mut sets_without_gpu = BTreeSet::new();
        for (access, tensor) in access.iter().zip(&layout.tensors) {
            if access & EXPERTS == 0 {
                continue;
            }
            if access & EXPERTS & WITHOUT_GPU != 0 {
                sets_without_gpu.extend(tensor.set);
            }
            if access & ROWS != 0 {
                return Err("a tensor is read both by row and by expert");
            }
            if !expert_sets.iter().any(|(set, _)| Some(*set) == tensor.set) {
                return Err("a tensor is read by expert without an expert set");
            }
        }
        let read = || (0..).zip(&access).filter(|(_, access)| **access != 0);
        let tensors = u32::try_from(read().count()).unwrap_or(u32::MAX);
        if graph.matched > tensors {
            return Err("more tensors matched than read");
        }
        let layouts = read().filter_map(|(tensor, _): (usize, _)| layout.tensors.get(tensor));
        let encoder_kind = model.is_encoder().then(|| {
            let reads_any = |is_one: fn(&Model, TensorId) -> bool| {
                let mut reads = graph.reads.iter();
                reads.any(|read| is_one(model, read.tensor))
            };
            if reads_any(Model::is_audio_output_tensor) {
                PassKind::AudioOutput
            } else if reads_any(Model::is_audio_tensor) {
                PassKind::Audio
            } else {
                PassKind::Image
            }
        });
        Ok(Graph {
            expert_sets,
            sets_without_gpu,
            tables: read()
                .filter(|(_, access)| **access & ROWS != 0)
                .map(|(tensor, _)| tensor)
                .collect(),
            matched: GraphMatch {
                tensors,
                matched: graph.matched,
            },
            cache_bytes: graph.cache_bytes,
            uses_expert_cache: graph.uses_expert_cache,
            bytes: layouts.map(|tensor| tensor.size_bytes).sum(),
            may_wait_for_gpu: graph.ends_on_gpu
                || graph
                    .reads
                    .iter()
                    .any(|read| matches!(read.location, Location::Gpu | Location::Unknown)),
            computes_logits: graph.computes_logits,
            encoder_kind,
            access,
        })
    }

    /// Returns how a pass reads a tensor, and from which location.
    pub(crate) fn access(&self, tensor: usize) -> u16 {
        self.access.get(tensor).copied().unwrap_or(0)
    }

    /// Returns how many experts of a set one token uses. 0 if unknown.
    pub(crate) fn used_per_token(&self, set: Option<usize>) -> u32 {
        let entry = self.expert_sets.iter().find(|(id, _)| Some(*id) == set);
        entry.map_or(0, |(_, per_token)| *per_token)
    }
}
