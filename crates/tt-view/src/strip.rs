//! Layout of the strip that shows the pages of a tensor: which bytes each cell stands for, and its
//! position.

use tt_model::{ByteRange, PageSize, Reading, Tensor};

use crate::layout::border;
use crate::paper::{columns, in_window};
use crate::words::{bytes, count};

/// The pages of a tensor in file order, with as many cells as fit. In a stacked expert tensor, the
/// experts are separated by lines. If there isn't enough room for that, each cell stands for one or
/// more whole experts.
#[derive(Debug)]
pub(crate) struct Strip {
    pub cells: Vec<Cell>,
    /// Column and row of each line between two experts, and of the lines at both ends of the strip.
    pub lines: Vec<(u16, u16)>,
    /// The first expert of each row, and the row.
    pub experts: Vec<(u64, u16)>,
    /// The column after the expert numbers at the start of the rows.
    pub numbers_end: u16,
    pub rows: u16,
    /// Message that explains what a cell stands for.
    pub about: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Cell {
    pub column: u16,
    pub row: u16,
    /// Byte range, relative to the start of the tensor.
    pub start: u64,
    pub end: u64,
}

/// The available space, which doesn't depend on how the bytes are distributed.
struct Room {
    /// Column of the line before the first cell of a row.
    first_line: u16,
    /// Number of columns for the cells of a row.
    cells: u64,
    rows: u64,
}

impl Strip {
    /// `width` and `rows` are the maximum size of the strip.
    pub(crate) fn new(tensor: &Tensor, page: PageSize, width: u16, rows: u16) -> Strip {
        let experts = match tensor.reading {
            Reading::ByExpert { experts } => u64::from(experts),
            _ => 1,
        };
        let numbers_end = match experts {
            1 => 0,
            _ => 1 + columns(&(experts - 1).to_string()),
        };
        let first_line = numbers_end + 1;
        let room = Room {
            first_line,
            // There is a line after the last cell, and the last column of the window stays empty.
            cells: width.saturating_sub(first_line + 3).max(1).into(),
            rows: rows.max(1).into(),
        };
        let mut strip = Strip {
            cells: Vec::new(),
            lines: Vec::new(),
            experts: Vec::new(),
            numbers_end,
            rows: 1,
            about: String::new(),
        };
        let pages_least = (tensor.range.len_bytes() / experts).div_ceil(page.bytes());
        let fits = |cells: &u64| experts.div_ceil(room.experts_in_a_row(*cells)) <= room.rows;
        match (2..=pages_least.min(room.cells)).rev().find(fits) {
            Some(cells) if experts > 1 => strip.between_lines(tensor, page, &room, experts, cells),
            _ => strip.in_a_row(tensor, page, &room, experts),
        }
        strip
    }

    /// Uses `cells` cells for each expert, with lines between the experts.
    fn between_lines(
        &mut self,
        tensor: &Tensor,
        page: PageSize,
        room: &Room,
        experts: u64,
        cells: u64,
    ) {
        let expert_bytes = tensor.range.len_bytes() / experts;
        let in_a_row = room.experts_in_a_row(cells);
        let mut pages = Vec::new();
        for expert in 0..experts {
            let row = narrow(expert / in_a_row);
            let line = room.first_line + narrow(expert % in_a_row * (cells + 1));
            if expert.is_multiple_of(in_a_row) {
                self.experts.push((expert, row));
                self.lines.push((line, row));
            }
            let start = expert_bytes * expert;
            let shared = share(&tensor.range, start, start + expert_bytes, page, cells);
            for (column, (start, end, touched)) in (line + 1..).zip(shared) {
                self.put(column, row, start, end);
                pages.push(touched);
            }
            self.lines.push((line + 1 + narrow(cells), row));
        }
        self.about = format!(
            "Lines separate the experts. Each cell is {}.",
            some_pages(&pages, page)
        );
    }

    /// Places all cells next to each other, without lines between them.
    fn in_a_row(&mut self, tensor: &Tensor, page: PageSize, room: &Room, experts: u64) {
        let place = |no: u64| {
            let column = room.first_line + 1 + narrow(no % room.cells);
            (column, narrow(no / room.cells))
        };
        let whole = tensor.range.len_bytes();
        let most = room.cells * room.rows;
        let mut each = Vec::new();
        self.lines.push((room.first_line, 0));
        if experts > 1 {
            let cells = experts.min(most);
            for no in 0..cells {
                let (first, last) = (border(experts, cells, no), border(experts, cells, no + 1));
                let (column, row) = place(no);
                if no.is_multiple_of(room.cells) {
                    self.experts.push((first, row));
                }
                self.put(column, row, whole / experts * first, whole / experts * last);
                each.push(last - first);
            }
            self.about = format!("Each cell is {}.", some(&each, "expert"));
        } else {
            for (no, (start, end, pages)) in (0..).zip(share(&tensor.range, 0, whole, page, most)) {
                let (column, row) = place(no);
                self.put(column, row, start, end);
                each.push(pages);
            }
            self.about = format!("Each cell is {}.", some_pages(&each, page));
        }
        let last = self.cells.last();
        let behind = last.map_or((room.first_line + 1, 0), |cell| (cell.column + 1, cell.row));
        self.lines.push(behind);
    }

    fn put(&mut self, column: u16, row: u16, start: u64, end: u64) {
        self.cells.push(Cell {
            column,
            row,
            start,
            end,
        });
        self.rows = row + 1;
    }
}

impl Room {
    /// Returns the number of experts per row if each has `cells` cells and a line after them.
    fn experts_in_a_row(&self, cells: u64) -> u64 {
        ((self.cells + 1) / (cells + 1)).max(1)
    }
}

/// Distributes the pages of a byte range over `cells` cells, or over fewer if there aren't enough
/// pages. The numbers of pages per cell differ by at most one. Returns the start, the end and the
/// number of pages of each cell. All positions are relative to the start of the tensor.
fn share(
    tensor: &ByteRange,
    start: u64,
    end: u64,
    page: PageSize,
    cells: u64,
) -> impl Iterator<Item = (u64, u64, u64)> + use<> {
    let bytes = ByteRange {
        file: tensor.file,
        start: tensor.start + start,
        end: tensor.start + end,
    };
    let pages = page.touched(&bytes);
    let count = pages.end - pages.start;
    let cells = cells.min(count);
    let from = tensor.start;
    (0..cells).map(move |no| {
        let (first, last) = (border(count, cells, no), border(count, cells, no + 1));
        let start = ((pages.start + first) * page.bytes()).max(bytes.start);
        let end = ((pages.start + last) * page.bytes()).min(bytes.end);
        (start - from, end - from, last - first)
    })
}

/// `36 pages of 4 KiB`
fn some_pages(each: &[u64], page: PageSize) -> String {
    format!("{} of {}", some(each, "page"), bytes(page.bytes()))
}

/// `one page`, `36 pages`, `35 or 36 pages`. The numbers in `each` differ by at most one, so there
/// are never more than two different ones.
fn some(each: &[u64], one: &str) -> String {
    let least = each.iter().min().copied().unwrap_or(0);
    let most = each.iter().max().copied().unwrap_or(0);
    match (least, most) {
        (1, 1) => format!("one {one}"),
        _ if least == most => format!("{} {one}s", count(most)),
        _ => format!("{} or {} {one}s", count(least), count(most)),
    }
}

/// Converts a position that is known to be inside the window.
fn narrow(place: u64) -> u16 {
    in_window(usize::try_from(place).unwrap_or(usize::MAX))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use tt_model::FileNo;

    use super::*;
    use crate::generated::{model, models};

    fn page(bytes: u64) -> PageSize {
        PageSize::new(bytes).unwrap()
    }

    fn experts(tensor: &Tensor) -> u64 {
        match tensor.reading {
            Reading::ByExpert { experts } => experts.into(),
            _ => 1,
        }
    }

    /// Returns the strips of all generated tensors for several window and page sizes.
    fn strips() -> impl Iterator<Item = (&'static Tensor, u16, u16, Strip)> {
        let tensors = models().iter().flat_map(|(_, model)| model.tensors());
        let sizes = [(80, 6), (80, 1), (150, 24), (400, 24)];
        let sizes = sizes.map(|size| [512, 4096, 16384].map(|page| (size, page)));
        tensors.flat_map(move |(_, tensor)| {
            sizes
                .into_iter()
                .flatten()
                .map(move |((width, rows), bytes)| {
                    let strip = Strip::new(tensor, page(bytes), width, rows);
                    (tensor, width, rows, strip)
                })
        })
    }

    #[test]
    fn cells_cover_all_bytes_in_order() {
        for (tensor, _, _, strip) in strips() {
            let mut end = 0;
            for cell in &strip.cells {
                assert_eq!(cell.start, end, "{}", tensor.name);
                assert!(cell.start < cell.end, "{}", tensor.name);
                end = cell.end;
            }
            assert_eq!(end, tensor.range.len_bytes(), "{}", tensor.name);
            let places = strip.cells.iter().map(|cell| (cell.row, cell.column));
            assert!(places.is_sorted(), "{}", tensor.name);
        }
    }

    #[test]
    fn cells_and_lines_are_inside_the_window_and_do_not_overlap() {
        for (tensor, width, rows, strip) in strips() {
            let cells = strip.cells.iter().map(|cell| (cell.column, cell.row));
            let all: Vec<(u16, u16)> = cells.chain(strip.lines.iter().copied()).collect();
            let places: BTreeSet<_> = all.iter().collect();
            assert_eq!(places.len(), all.len(), "{}", tensor.name);
            for (column, row) in all {
                assert!(column > strip.numbers_end, "{}", tensor.name);
                assert!(
                    column < width - 1 && row < rows,
                    "{}: {column}",
                    tensor.name
                );
                assert!(row < strip.rows);
            }
        }
    }

    /// The cells between two lines belong to one expert. Without lines between the experts, each
    /// cell stands for whole experts.
    #[test]
    fn lines_are_only_drawn_at_expert_boundaries() {
        let mut lines = 0;
        for (tensor, _, _, strip) in strips() {
            let experts = experts(tensor);
            let expert_bytes = tensor.range.len_bytes() / experts;
            for (first, row) in &strip.experts {
                let cell = strip.cells.iter().find(|cell| cell.row == *row).unwrap();
                assert_eq!(cell.start, first * expert_bytes, "{}", tensor.name);
            }
            if experts == 1 {
                assert_eq!((strip.lines.len(), strip.experts.len()), (2, 0));
                continue;
            }
            assert_eq!(
                strip.experts.len(),
                usize::from(strip.rows),
                "{}",
                tensor.name
            );
            let ends = |cell: &&Cell| cell.end.is_multiple_of(expert_bytes);
            if strip.lines.len() == 2 {
                assert!(
                    strip.cells.iter().all(|cell| ends(&cell)),
                    "{}",
                    tensor.name
                );
                continue;
            }
            lines += 1;
            let behind: BTreeSet<(u16, u16)> = strip
                .cells
                .iter()
                .filter(ends)
                .map(|cell| (cell.column + 1, cell.row))
                .collect();
            assert_eq!(
                u64::try_from(behind.len()).unwrap(),
                experts,
                "{}",
                tensor.name
            );
            let starts = strip
                .experts
                .iter()
                .map(|(_, row)| (strip.numbers_end + 1, *row));
            let expected: BTreeSet<(u16, u16)> = behind.into_iter().chain(starts).collect();
            assert_eq!(
                strip.lines.iter().copied().collect::<BTreeSet<_>>(),
                expected
            );
        }
        assert!(lines > 10, "only {lines} strips had lines");
    }

    #[test]
    fn description_states_the_size_of_a_cell() {
        let of = |experts: Option<u32>, start: u64, pages: u64| Tensor {
            range: ByteRange {
                file: FileNo(0),
                start,
                end: start + pages * 4096,
            },
            reading: match experts {
                Some(experts) => Reading::ByExpert { experts },
                None => Reading::Whole,
            },
            ..model("dense").tensors().next().unwrap().1.clone()
        };
        let lines = "Lines separate the experts. Each cell is";
        let every = "Each cell is";
        for (tensor, rows, expected) in [
            // With two experts per row, each has room for 36 cells.
            (
                of(Some(8), 0, 8 * 36),
                6,
                format!("{lines} one page of 4 KiB."),
            ),
            (
                of(Some(8), 0, 8 * 72),
                6,
                format!("{lines} 2 pages of 4 KiB."),
            ),
            // The tensor isn't page-aligned, so every expert touches one more page.
            (
                of(Some(8), 32, 8 * 72),
                6,
                format!("{lines} 2 or 3 pages of 4 KiB."),
            ),
            (
                of(Some(130), 0, 130 * 9),
                1,
                format!("{every} 1 or 2 experts."),
            ),
            (of(Some(130), 0, 130 * 9), 2, format!("{every} one expert.")),
            (of(None, 0, 10), 6, format!("{every} one page of 4 KiB.")),
            // A row has 76 cells.
            (of(None, 0, 7600), 1, format!("{every} 100 pages of 4 KiB.")),
            (
                of(None, 0, 7600),
                7,
                format!("{every} 14 or 15 pages of 4 KiB."),
            ),
        ] {
            assert_eq!(Strip::new(&tensor, page(4096), 80, rows).about, expected);
        }
    }
}
