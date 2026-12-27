//! A compute graph, stored so that single tensors can be looked up quickly.

use tt_model::Model;

use crate::numbers::place;
use crate::places::Places;
use crate::{Home, How, Matched, Read, WorkList};

/// Bits for the ways of reading a tensor. Each way has one bit per location.
pub(crate) const WHOLE: u16 = 0b11111;
pub(crate) const ROWS: u16 = WHOLE << 5;
pub(crate) const EXPERTS: u16 = WHOLE << 10;
/// Set if no graph has named the tensor and its location is only known from a memory search. The
/// location is stored in the bits of [`WHOLE`], although it's unknown how the tensor is read.
pub(crate) const ONLY_PLACED: u16 = 1 << 15;

/// The bits of repacked and copied tensors, for all ways of reading.
pub(crate) const COPY: u16 = at(Home::Converted) | at(Home::Copied);

/// Returns the bits of one location, for all ways of reading.
pub(crate) const fn at(home: Home) -> u16 {
    let nth = match home {
        Home::File => 0,
        Home::Converted => 1,
        Home::Copied => 2,
        Home::Gpu => 3,
        Home::Unknown => 4,
    };
    0b1_00001_00001 << nth
}

#[derive(PartialEq, Eq, Debug)]
pub(crate) struct List {
    /// How a pass reads each tensor of the model, and from which location.
    pub ways: Vec<u16>,
    /// Index of each expert set with the number of experts that a token uses (0 if unknown), in the
    /// order in which the engine computes them.
    pub products: Vec<(usize, u32)>,
    /// Indices of the tensors that are read by row, in ascending order.
    pub tables: Vec<usize>,
    pub matched: Matched,
    pub cache_bytes: Option<u64>,
    /// Total size of the tensors in the graph.
    pub bytes: u64,
    pub uses_gpu: bool,
}

impl List {
    /// Fails if the graph contains something that the model doesn't have.
    pub(crate) fn new(
        told: &WorkList,
        model: &Model,
        places: &Places,
    ) -> Result<List, &'static str> {
        let mut products: Vec<(usize, u32)> = Vec::new();
        for product in &told.experts {
            let tensor = model.tensor(product.tensor).ok_or("unknown tensor")?;
            let set = tensor.expert_set.ok_or("not an expert tensor")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            let set = place(set.0);
            if products.iter().any(|(other, _)| *other == set) || product.used_per_token > experts {
                return Err("invalid expert set");
            }
            products.push((set, product.used_per_token));
        }
        let mut ways = vec![0; places.tensors.len()];
        for Read { tensor, how, home } in &told.reads {
            let way = match how {
                How::Whole => WHOLE,
                How::Rows => ROWS,
                How::Experts => EXPERTS,
            };
            let tensor = ways.get_mut(place(tensor.0)).ok_or("unknown tensor")?;
            *tensor |= way & at(*home);
        }
        for (ways, of) in ways.iter().zip(&places.tensors) {
            if ways & EXPERTS == 0 {
                continue;
            }
            if ways & ROWS != 0 {
                return Err("a tensor is read both by row and by expert");
            }
            if !products.iter().any(|(set, _)| Some(*set) == of.set) {
                return Err("a tensor is read by expert without an expert set");
            }
        }
        let read = || (0..).zip(&ways).filter(|(_, ways)| **ways != 0);
        let tensors = u32::try_from(read().count()).unwrap_or(u32::MAX);
        if told.matched > tensors {
            return Err("more tensors matched than read");
        }
        let bytes = read().filter_map(|(no, _): (usize, _)| places.tensors.get(no));
        Ok(List {
            products,
            tables: read()
                .filter(|(_, ways)| **ways & ROWS != 0)
                .map(|(no, _)| no)
                .collect(),
            matched: Matched {
                tensors,
                matched: told.matched,
            },
            cache_bytes: told.cache_bytes,
            bytes: bytes.map(|of| of.size_bytes).sum(),
            uses_gpu: ways.iter().any(|ways| ways & at(Home::Gpu) != 0),
            ways,
        })
    }

    /// Returns how a pass reads a tensor, and from which location.
    pub(crate) fn ways(&self, tensor: usize) -> u16 {
        self.ways.get(tensor).copied().unwrap_or(0)
    }

    /// Returns how many experts of a set one token uses. 0 if unknown.
    pub(crate) fn per_token(&self, set: Option<usize>) -> u32 {
        let product = self.products.iter().find(|(of, _)| Some(*of) == set);
        product.map_or(0, |(_, per_token)| *per_token)
    }
}
