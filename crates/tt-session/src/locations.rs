//! Computes how many bytes the engine reads from each location, and how many of them are in RAM.

use crate::graph::{SCAN_ONLY, WHOLE, location_bits};
use crate::history::Line;
use crate::layout::{Query, TensorQuery};
use crate::model_state::{CopyResidency, ModelState};
use crate::{Amount, BytesByLocation, Location, Residency};

impl ModelState {
    /// Returns the bytes per location, and how many bytes of the file are in RAM although the
    /// engine reads a copy instead. `access` contains the location of each tensor. If `ram` is
    /// `None`, it's unknown what is in RAM.
    pub(crate) fn locations(
        &self,
        query: &Query,
        ram: Option<Line>,
        access: &[u16],
    ) -> (BytesByLocation, Amount) {
        let ram = ram.filter(|line| self.first_snapshot.is_some_and(|first| first <= *line));
        let (mut locations, mut cached_original_bytes) = (BytesByLocation::default(), 0);
        let mut may_be_more = false;
        for tensor in query.tensors(&self.layout) {
            let named = access
                .get(tensor.index)
                .copied()
                .filter(|access| *access != 0);
            let access = named.unwrap_or(location_bits(Location::File) & WHOLE);
            if named.is_none() {
                locations.assumed_file_bytes += tensor.bytes;
            } else if access & SCAN_ONLY != 0 {
                locations.scan_only_bytes += tensor.bytes;
            }
            let is_at = |location: Location| access & location_bits(location) != 0;
            let split = |in_ram_bytes: u64, unknown_bytes: u64| Residency {
                in_ram_bytes,
                not_in_ram_bytes: tensor.bytes - in_ram_bytes - unknown_bytes,
                unknown_bytes,
            };
            let (in_ram, unknown) = self.file_in_ram(&tensor, ram);
            if is_at(Location::File) {
                add(&mut locations.file, split(in_ram, unknown));
            } else if is_at(Location::Unknown) {
                // The engine may read them from the file after all.
                may_be_more |= in_ram + unknown > 0;
            } else {
                cached_original_bytes += in_ram;
                may_be_more |= unknown > 0;
            }
            if is_at(Location::Repacked) || is_at(Location::Copied) {
                let (in_ram, unknown) = self.copy_in_ram(&tensor, ram);
                let copy = split(in_ram, unknown);
                if is_at(Location::Repacked) {
                    add(&mut locations.repacked, copy);
                }
                if is_at(Location::Copied) {
                    add(&mut locations.copied, copy);
                }
            }
            if is_at(Location::Gpu) {
                add(&mut locations.gpu, split(tensor.bytes, 0));
            }
            if is_at(Location::Unknown) {
                add(&mut locations.unknown, split(0, tensor.bytes));
            }
        }
        (locations, Amount::new(cached_original_bytes, may_be_more))
    }

    /// Same as `locations`, but experts in the engine's expert cache count as in GPU memory. `cached`
    /// contains one bit per expert. `None` if there's no difference.
    pub(crate) fn locations_with_cache(
        &self,
        query: &Query,
        cached: &[u64],
        ram: Option<Line>,
        access: &[u16],
    ) -> Option<BytesByLocation> {
        let (others, cached_bytes) = query.without_cached(&self.layout, cached)?;
        let (mut locations, _) = self.locations(&others, ram, access);
        locations.gpu.in_ram_bytes += cached_bytes;
        Some(locations)
    }

    /// Returns how many bytes of the file are in RAM, and for how many that's unknown.
    fn file_in_ram(&self, tensor: &TensorQuery, line: Option<Line>) -> (u64, u64) {
        let Some(line) = line else {
            return (0, tensor.bytes);
        };
        let sum_listed = |parts: &mut dyn Iterator<Item = (u64, u64)>| -> u64 {
            parts
                .map(|part| self.listed_bytes_in_ram(tensor, line, part))
                .sum()
        };
        let all = sum_listed(&mut tensor.parts.iter().map(|part| (part.start, part.end)));
        let state = self.tensors.get(tensor.index);
        let unlisted = state
            .and_then(|state| state.own_pages.at(line))
            .map_or(0, |own| own.bytes);
        if unlisted == 0 {
            return (all, 0);
        }
        // Only the total is known for unlisted pages. A query for a part of them can only be
        // answered if all of them are in RAM.
        let own = tensor.layout.own_pages;
        let queried_bytes: u64 = tensor.within(own).map(|(start, end)| end - start).sum();
        if queried_bytes == own.1 - own.0 {
            return ((all + unlisted).min(tensor.bytes), 0);
        }
        let at_the_border = all - sum_listed(&mut tensor.within(own));
        if unlisted == own.1 - own.0 {
            (at_the_border + queried_bytes, 0)
        } else {
            (at_the_border, queried_bytes)
        }
    }

    /// Returns how many of these bytes of a tensor are in RAM according to the listed pages.
    fn listed_bytes_in_ram(
        &self,
        tensor: &TensorQuery,
        line: Line,
        (start, end): (u64, u64),
    ) -> u64 {
        let from = tensor.layout.start;
        self.ram.bytes_in_ram(line, from + start, from + end)
    }

    /// Returns how many bytes of a copy are in RAM, and for how many that's unknown.
    fn copy_in_ram(&self, tensor: &TensorQuery, line: Option<Line>) -> (u64, u64) {
        let state = self.tensors.get(tensor.index).zip(line);
        let copy = state.and_then(|(state, line)| state.copy.at(line));
        match copy.unwrap_or(&CopyResidency::Unknown) {
            CopyResidency::Unknown => (0, tensor.bytes),
            CopyResidency::Ranges(ranges) => {
                let ranges = ranges.iter().flat_map(|range| tensor.within(*range));
                (ranges.map(|(start, end)| end - start).sum(), 0)
            }
            CopyResidency::Total(bytes) if tensor.is_whole() => (*bytes, 0),
            CopyResidency::Total(0) => (0, 0),
            CopyResidency::Total(bytes) if *bytes == tensor.layout.size_bytes => (tensor.bytes, 0),
            CopyResidency::Total(_) => (0, tensor.bytes),
        }
    }
}

fn add(sum: &mut Residency, one: Residency) {
    sum.in_ram_bytes += one.in_ram_bytes;
    sum.not_in_ram_bytes += one.not_in_ram_bytes;
    sum.unknown_bytes += one.unknown_bytes;
}
