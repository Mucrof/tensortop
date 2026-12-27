//! The page about one tensor: where its bytes are, and which of its pages are in RAM.

use std::collections::BTreeSet;
use std::slice;

use ratatui::style::Style;
use ratatui::text::Line;
use tt_model::{Model, PageSize, Piece, Reading, Tensor, TensorNo};
use tt_session::{Amount, Facts, Homes, Use};

use crate::below::{Below, always, tensors};
use crate::beside::{Unnamed, homes, in_ram};
use crate::layer::{heading, short};
use crate::layout::Layout;
use crate::live::{Look, above_a_part, hints};
use crate::moment::{Loaded, Moment, everything};
use crate::palette::{Light, Place, of_sign};
use crate::paper::{FAINT, Paper, Part, STRONG, cut};
use crate::signs::{Sign, of_place, place_of};
use crate::state::{Found, sentences};
use crate::strip::Strip;
use crate::words::{self, bytes, count, plain, several};
use crate::{Colours, file, legend};

/// Column of the values, after their labels.
const VALUES: u16 = 13;
/// Number of rows reserved for the legend and the messages below the strip. It's fixed, so that the
/// strip doesn't change when a message appears.
const WORDS: u16 = 5;
/// Maximum height of the strip. Every cell needs a query about its pages, so the strip doesn't fill
/// a very large window.
const ROWS_MOST: u16 = 24;
/// Drawn between two experts, and at both ends of the strip.
const LINE: &str = "|";

/// Shown for embedding tables. One that also serves as the output matrix is treated like the others
/// until a pass has read all of it.
const ROWS_NOT_TOLD: &str =
    "Only the total is shown, because individual rows would reveal the text.";
/// Shown if no pass has used the tensor yet, so that it's unknown how the engine reads it.
const ONLY_THE_SUM: &str =
    "Only the total is shown for now, because this may be an embedding table.";

pub(crate) fn page(
    paper: &mut Paper,
    moment: &Moment,
    loaded: &Loaded,
    look: &mut Look,
    colours: Colours,
) {
    let model = loaded.model;
    let (place, all) = look.open_layer(model);
    let layout = Layout::of_layer(model, paper.width(), place);
    let width = layout.columns.width_of_words(paper.width());
    let whole = (loaded.facts)(&everything(model));
    let mut row = above_a_part(paper, moment, loaded, &whole, colours, width);
    let chosen = all.get(look.tensor).copied();
    let chosen = chosen.and_then(|no| Some((no, model.tensor(no)?)));
    let facts = (loaded.facts)(&chosen.map_or(Vec::new(), |(no, _)| vec![Piece::Tensor(no)]));
    let unknown = match &facts.used {
        Use::Unknown(why) => slice::from_ref(why),
        Use::Yes(_) | Use::No => &[],
    };
    let found = Found {
        whole: &whole,
        unknown_use: unknown,
        // This page describes in its own words how many passes used the tensor.
        counts: false,
    };
    let mut below = Below {
        text: Vec::new(),
        legend: Vec::new(),
        sentences: sentences(moment, Some(found)),
        hints: hints(moment, look, tensors(look, all.len()), colours),
    };
    let Some((no, tensor)) = chosen else {
        return below.draw(paper, row, width);
    };

    title(paper, row, width, tensor, &heading(model, place));
    let mut said = in_file(model, tensor);
    said.extend([
        (
            "read from",
            read_from(&facts.homes, Unnamed::of(loaded, &whole), colours),
        ),
        ("in RAM", Line::from(amount_in_ram(&facts))),
        ("used", Line::from(used(loaded, no, &facts.used))),
        ("from disk", Line::from(from_disk(&facts))),
    ]);
    row = values(paper, row + 1, &said);

    let only_rows = matches!(tensor.reading, Reading::ByRow { .. });
    if only_rows {
        below.sentences.push(ROWS_NOT_TOLD.to_owned());
    }
    if let Some(start) = moment.start.filter(|_| !only_rows) {
        let rows = paper.height().saturating_sub(row + 1 + WORDS + 1);
        let strip = Strip::new(tensor, start.page, width, rows.clamp(1, ROWS_MOST));
        let (signs, places) = pages(paper, row + 1, &strip, loaded, no, colours);
        row += 1 + strip.rows;
        below.legend = legend::of_pages(&signs, &places, colours, width.saturating_sub(1));
        below.sentences.push(strip.about);
        let sum_known = matches!(in_ram(&facts.homes), Some(Amount::Exactly(_)));
        if sum_known && signs.contains(&Sign::PlaceUnknown) {
            let table = matches!(tensor.reading, Reading::ByRowAndWhole { .. });
            let why = if table { ROWS_NOT_TOLD } else { ONLY_THE_SUM };
            below.sentences.push(why.to_owned());
        }
        // This only matters if the engine reads the file. A copy has its own pages.
        if facts.homes.file.bytes() > 0 {
            below.sentences.extend(on_its_pages(model, no, start.page));
        }
    }
    below.draw(paper, row, width);
}

/// Draws the strip. Returns the symbols on it, and the locations whose colors are visible.
fn pages(
    paper: &mut Paper,
    top: u16,
    strip: &Strip,
    loaded: &Loaded,
    tensor: TensorNo,
    colours: Colours,
) -> (BTreeSet<Sign>, BTreeSet<Place>) {
    for (expert, row) in &strip.experts {
        paper.text_before(strip.numbers_end, top + row, &expert.to_string(), FAINT);
    }
    for (column, row) in &strip.lines {
        paper.text(*column, top + row, LINE, FAINT);
    }
    let (mut signs, mut places) = (BTreeSet::new(), BTreeSet::new());
    for cell in &strip.cells {
        let (start, end) = (cell.start, cell.end);
        let facts = [(loaded.facts)(&[Piece::Bytes { tensor, start, end }])];
        let (sign, place) = (of_place(&facts), place_of(&facts));
        let style = Style::new().fg(of_sign(place, Light::Normal, colours));
        let character = sign.entry().character;
        paper.sign(cell.column, top + cell.row, character, style);
        signs.insert(sign);
        // A blank cell has no color.
        if character != ' ' {
            places.insert(place);
        }
    }
    (signs, places)
}

/// Draws the page for a model file without an engine.
pub(crate) fn of_a_file(paper: &mut Paper, model: &Model, look: &mut Look) {
    let (place, all) = look.open_layer(model);
    file::title(paper, model, 80);
    let mut row = 2;
    let chosen = all.get(look.tensor).copied();
    if let Some((no, tensor)) = chosen.and_then(|no| Some((no, model.tensor(no)?))) {
        title(paper, row, 80, tensor, &heading(model, place));
        let mut said = in_file(model, tensor);
        if let Reading::ByExpert { experts } = tensor.reading {
            let each = bytes(tensor.range.len_bytes() / u64::from(experts));
            said.push(("experts", Line::from(format!("{experts}, {each} each"))));
        }
        for (name, other) in ["previous", "next"].into_iter().zip(beside(model, no)) {
            said.extend(other.map(|other| (name, Line::from(plain(&other.name)))));
        }
        row = values(paper, row + 1, &said);
    }
    let mut hints = tensors(look, all.len());
    hints.extend(always());
    let below = Below {
        text: Vec::new(),
        legend: Vec::new(),
        sentences: Vec::new(),
        hints,
    };
    below.draw(paper, row, 80);
}

/// Draws the name of the tensor and the layer it belongs to.
fn title(paper: &mut Paper, row: u16, width: u16, tensor: &Tensor, layer: &str) {
    let name = cut(&plain(&tensor.name), width.saturating_sub(24));
    let parts = [
        Part::next([Line::styled(name, STRONG)]),
        Part::at_end([Line::styled(layer.to_owned(), FAINT)]),
    ];
    paper.parts(row, width, &parts, &[]);
}

/// Draws a label and a value in each row. Returns the first free row.
fn values(paper: &mut Paper, row: u16, said: &[(&'static str, Line)]) -> u16 {
    let mut rows = row..;
    for ((name, value), row) in said.iter().zip(&mut rows) {
        paper.text(1, row, name, FAINT);
        paper.line(VALUES, row, value, u16::MAX);
    }
    rows.start
}

/// `Q4_K, 2048 x 1024 x 64 numbers, 72 MiB` and `from byte 343,293,952 on`
fn in_file(model: &Model, tensor: &Tensor) -> Vec<(&'static str, Line<'static>)> {
    let shape: Vec<String> = tensor.shape.iter().map(u64::to_string).collect();
    let (shape, size) = (shape.join(" x "), bytes(tensor.range.len_bytes()));
    let of_file = match model.files().len() {
        0 | 1 => String::new(),
        files => format!(", file {} of {files}", tensor.range.file.0 + 1),
    };
    let first = count(tensor.range.start);
    vec![
        (
            "stored as",
            format!("{}, {shape}, {size}", tensor.ty).into(),
        ),
        ("in the file", format!("at byte {first}{of_file}").into()),
    ]
}

/// Describes from where the engine reads the tensor, or why that's unknown.
fn read_from(at: &Homes, unnamed: Unnamed, colours: Colours) -> Line<'static> {
    let why = match unnamed {
        _ if at.unnamed_bytes == 0 => return homes(at, unnamed, colours),
        Unnamed::NotLoaded => "not loaded",
        Unnamed::NoPass => "unknown until the first pass",
        Unnamed::NotUsed => "unknown, not used since the model was loaded",
    };
    Line::from(why)
}

fn amount_in_ram(facts: &Facts) -> String {
    match in_ram(&facts.homes) {
        Some(Amount::Exactly(in_ram)) => words::part(in_ram, facts.size_bytes),
        Some(Amount::AtLeast(in_ram)) => {
            format!("at least {}", words::part(in_ram, facts.size_bytes))
        }
        None => "unknown".to_owned(),
    }
}

/// `9.0 MiB 13 % in this pass, and by 64 of the last 64 passes`
fn used(loaded: &Loaded, no: TensorNo, now: &Use) -> String {
    if loaded.pass.is_none() {
        return "no passes yet".to_owned();
    }
    let piece = [Piece::Tensor(no)];
    let whole = loaded.model.piece_bytes(piece[0]);
    let now = match now {
        Use::No => "not in this pass".to_owned(),
        Use::Yes(Amount::Exactly(bytes)) => format!("{} in this pass", words::part(*bytes, whole)),
        Use::Yes(Amount::AtLeast(bytes)) => {
            format!("at least {} in this pass", words::part(*bytes, whole))
        }
        Use::Unknown(_) => "unknown in this pass".to_owned(),
    };
    let uses = (loaded.uses)(&piece);
    let passes = several(loaded.window.passes.into(), "pass", "passes");
    match (loaded.window.passes, uses.used, uses.unknown) {
        (0, ..) => now,
        (_, 0, 1..) => format!("{now}, unknown for the last {passes}"),
        (_, used, 0) => format!("{now}, and in {used} of the last {passes}"),
        (_, used, _) => format!("{now}, and in at least {used} of the last {passes}"),
    }
}

fn from_disk(facts: &Facts) -> String {
    match facts.disk {
        Some(disk) => {
            let so_far = if disk.so_far { " so far" } else { "" };
            format!("{}{so_far} in this pass", bytes(disk.read_bytes))
        }
        None => "unknown".to_owned(),
    }
}

/// Returns the tensors before and after this one in the same file.
fn beside(model: &Model, no: TensorNo) -> [Option<&Tensor>; 2] {
    let file = model.tensor(no).map(|tensor| tensor.range.file);
    [no.0.checked_sub(1), no.0.checked_add(1)].map(|no| {
        let other = model.tensor(TensorNo(no?))?;
        (Some(other.range.file) == file).then_some(other)
    })
}

/// Returns a message if the first or the last page also contains bytes of an adjacent tensor. Such
/// a page may be in RAM because of either tensor.
fn on_its_pages(model: &Model, no: TensorNo, page: PageSize) -> Option<String> {
    let pages = page.touched(&model.tensor(no)?.range);
    let shares = |other: &&Tensor| page.shared_bytes(pages, &other.range) > 0;
    let [before, behind] = beside(model, no).map(|other| other.filter(shares).map(short));
    match (before, behind) {
        (None, None) => None,
        (Some(before), None) => Some(format!("The first page is shared with {before}.")),
        (None, Some(behind)) => Some(format!("The last page is shared with {behind}.")),
        (Some(before), Some(behind)) => Some(format!(
            "The first page is shared with {before}, and the last one with {behind}."
        )),
    }
}
