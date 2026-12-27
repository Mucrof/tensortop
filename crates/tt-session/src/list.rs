//! A work list, laid out for questions about single tensors.

use tt_model::Model;

use crate::numbers::place;
use crate::places::Places;
use crate::{Home, How, Matched, Read, WorkList};

/// The ways of reading a tensor. Each has one bit for every home.
pub(crate) const WHOLE: u16 = 0b11111;
pub(crate) const ROWS: u16 = WHOLE << 5;
pub(crate) const EXPERTS: u16 = WHOLE << 10;
/// Beside these bits it says that no list has named the tensor. Somebody has seen where it is, and that
/// is noted as if it were read whole.
pub(crate) const ONLY_PLACED: u16 = 1 << 15;

/// The bits of both kinds of copies in all ways.
pub(crate) const COPY: u16 = at(Home::Converted) | at(Home::Copied);

/// The bits of one home in all ways.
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
    /// For every tensor of the model the ways in which a pass reads it, and from where.
    pub ways: Vec<u16>,
    /// The sets of experts in the order in which the engine computes them, each with the number of
    /// experts that a token uses. That is 0 when nobody knows it.
    pub products: Vec<(usize, u32)>,
    /// The tensors that are read by row, in ascending order.
    pub tables: Vec<usize>,
    pub matched: Matched,
    pub cache_bytes: Option<u64>,
    /// The size of all tensors that it names.
    pub bytes: u64,
    pub uses_gpu: bool,
}

impl List {
    /// Fails when the list names something that the model does not have.
    pub(crate) fn new(
        told: &WorkList,
        model: &Model,
        places: &Places,
    ) -> Result<List, &'static str> {
        let mut products: Vec<(usize, u32)> = Vec::new();
        for product in &told.experts {
            let tensor = model.tensor(product.tensor).ok_or("no such tensor")?;
            let set = tensor.expert_set.ok_or("a product without experts")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            let set = place(set.0);
            if products.iter().any(|(other, _)| *other == set) || product.used_per_token > experts {
                return Err("a product that cannot be");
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
            let tensor = ways.get_mut(place(tensor.0)).ok_or("no such tensor")?;
            *tensor |= way & at(*home);
        }
        for (ways, of) in ways.iter().zip(&places.tensors) {
            if ways & EXPERTS == 0 {
                continue;
            }
            if ways & ROWS != 0 {
                return Err("read by row and by expert");
            }
            if !products.iter().any(|(set, _)| Some(*set) == of.set) {
                return Err("experts without a product");
            }
        }
        let read = || (0..).zip(&ways).filter(|(_, ways)| **ways != 0);
        let tensors = u32::try_from(read().count()).unwrap_or(u32::MAX);
        if told.matched > tensors {
            return Err("more matched than read");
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

    /// How a pass reads a tensor, and from where.
    pub(crate) fn ways(&self, tensor: usize) -> u16 {
        self.ways.get(tensor).copied().unwrap_or(0)
    }

    /// How many experts of a set one token uses. 0 when nobody knows it.
    pub(crate) fn per_token(&self, set: Option<usize>) -> u32 {
        let product = self.products.iter().find(|(of, _)| Some(*of) == set);
        product.map_or(0, |(_, per_token)| *per_token)
    }
}
