//! Computes how many bytes the engine reads from each location, and how many of them are in RAM.

use crate::list::{ONLY_PLACED, WHOLE, at};
use crate::loaded::{InCopy, Loaded};
use crate::past::Line;
use crate::places::{Asked, OfTensor};
use crate::{Amount, AtHome, Home, Homes};

impl Loaded {
    /// Returns the bytes per location, and how many bytes of the file are in RAM although the
    /// engine reads a copy instead. `ways` contains the location of each tensor. If `ram` is
    /// `None`, it's unknown what is in RAM.
    pub(crate) fn homes(&self, asked: &Asked, ram: Option<Line>, ways: &[u16]) -> (Homes, Amount) {
        let ram = ram.filter(|line| self.told_ram.is_some_and(|told| told <= *line));
        let (mut homes, mut beside_copy_bytes) = (Homes::default(), 0);
        let mut may_be_more = false;
        for tensor in asked.tensors(&self.places) {
            let named = ways.get(tensor.no).copied().filter(|ways| *ways != 0);
            let ways = named.unwrap_or(at(Home::File) & WHOLE);
            if named.is_none() {
                homes.unnamed_bytes += tensor.bytes;
            } else if ways & ONLY_PLACED != 0 {
                homes.only_placed_bytes += tensor.bytes;
            }
            let is_at = |home: Home| ways & at(home) != 0;
            let split = |in_ram_bytes: u64, unknown_bytes: u64| AtHome {
                in_ram_bytes,
                not_in_ram_bytes: tensor.bytes - in_ram_bytes - unknown_bytes,
                unknown_bytes,
            };
            let (in_ram, unknown) = self.in_file(&tensor, ram);
            if is_at(Home::File) {
                add(&mut homes.file, split(in_ram, unknown));
            } else if is_at(Home::Unknown) {
                // The engine may read them from the file after all.
                may_be_more |= in_ram + unknown > 0;
            } else {
                beside_copy_bytes += in_ram;
                may_be_more |= unknown > 0;
            }
            if is_at(Home::Converted) || is_at(Home::Copied) {
                let (in_ram, unknown) = self.in_copy(&tensor, ram);
                let copy = split(in_ram, unknown);
                if is_at(Home::Converted) {
                    add(&mut homes.converted, copy);
                }
                if is_at(Home::Copied) {
                    add(&mut homes.copied, copy);
                }
            }
            if is_at(Home::Gpu) {
                add(&mut homes.gpu, split(tensor.bytes, 0));
            }
            if is_at(Home::Unknown) {
                add(&mut homes.unknown, split(0, tensor.bytes));
            }
        }
        (homes, Amount::known(beside_copy_bytes, may_be_more))
    }

    /// Returns how many bytes of the file are in RAM, and for how many that's unknown.
    fn in_file(&self, tensor: &OfTensor, line: Option<Line>) -> (u64, u64) {
        let Some(line) = line else {
            return (0, tensor.bytes);
        };
        let listed = |parts: &mut dyn Iterator<Item = (u64, u64)>| -> u64 {
            parts
                .map(|part| self.listed_in_ram(tensor, line, part))
                .sum()
        };
        let all = listed(&mut tensor.parts.iter().map(|part| (part.start, part.end)));
        let known = self.tensors.get(tensor.no);
        let hidden = known
            .and_then(|known| known.own.at(line))
            .map_or(0, |own| own.bytes);
        if hidden == 0 {
            return (all, 0);
        }
        // Only the total is known for unlisted pages. A query for a part of them can only be
        // answered if all of them are in RAM.
        let own = tensor.place.own_pages;
        let asked: u64 = tensor.within(own).map(|(start, end)| end - start).sum();
        if asked == own.1 - own.0 {
            return ((all + hidden).min(tensor.bytes), 0);
        }
        let at_the_border = all - listed(&mut tensor.within(own));
        if hidden == own.1 - own.0 {
            (at_the_border + asked, 0)
        } else {
            (at_the_border, asked)
        }
    }

    /// Returns how many of these bytes of a tensor are in RAM according to the listed pages.
    fn listed_in_ram(&self, tensor: &OfTensor, line: Line, (start, end): (u64, u64)) -> u64 {
        let from = tensor.place.start;
        self.ram.bytes_in_ram(line, from + start, from + end)
    }

    /// Returns how many bytes of a copy are in RAM, and for how many that's unknown.
    fn in_copy(&self, tensor: &OfTensor, line: Option<Line>) -> (u64, u64) {
        let known = self.tensors.get(tensor.no).zip(line);
        let copy = known.and_then(|(known, line)| known.copy.at(line));
        match copy.unwrap_or(&InCopy::NotKnown) {
            InCopy::NotKnown => (0, tensor.bytes),
            InCopy::These(ranges) => {
                let ranges = ranges.iter().flat_map(|range| tensor.within(*range));
                (ranges.map(|(start, end)| end - start).sum(), 0)
            }
            InCopy::SoMany(bytes) if tensor.is_whole() => (*bytes, 0),
            InCopy::SoMany(0) => (0, 0),
            InCopy::SoMany(bytes) if *bytes == tensor.place.size_bytes => (tensor.bytes, 0),
            InCopy::SoMany(_) => (0, tensor.bytes),
        }
    }
}

fn add(sum: &mut AtHome, one: AtHome) {
    sum.in_ram_bytes += one.in_ram_bytes;
    sum.not_in_ram_bytes += one.not_in_ram_bytes;
    sum.unknown_bytes += one.unknown_bytes;
}
