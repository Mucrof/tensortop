//! The page about one tensor: where its bytes are, and which of its pages are in RAM.

use std::collections::BTreeSet;
use std::slice;

use ratatui::style::Style;
use ratatui::text::Line;
use tt_model::{Model, PageSize, Piece, ReadPattern, Tensor, TensorId, TensorKind};
use tt_session::{Accessed, Amount, BytesByLocation, CacheLookups, Stats, Usage};

use crate::canvas::{BOLD, Canvas, DIM, Segment, truncate};
use crate::footer::{Footer, common_hints, tensor_hints};
use crate::format::{self, bytes, count, escape, plural};
use crate::frame_data::{FrameData, ShownModel, all_tensors};
use crate::layer::{heading, short_name};
use crate::layout::Layout;
use crate::live::{ViewSettings, draw_detail_header, hints};
use crate::map_text::{UnknownLocation, accessed_amount, in_ram, locations};
use crate::palette::{Brightness, DataLocation, symbol_color};
use crate::state::{PageFindings, page_messages, passes_are_unavailable, shows_encoder};
use crate::strip::Strip;
use crate::symbols::{Symbol, main_location, ram_symbol};
use crate::{ColorSupport, file, legend};

/// Column of the values, after their labels.
const VALUE_COLUMN: u16 = 13;
/// Number of rows reserved for the legend and the messages below the strip. It's fixed, so that the
/// strip doesn't change when a message appears.
const TEXT_ROWS: u16 = 5;
/// Maximum height of the strip. Every cell needs a query about its pages, so the strip doesn't fill
/// a very large window.
const MAX_STRIP_ROWS: u16 = 24;
/// Drawn between two experts, and at both ends of the strip.
const SEPARATOR: &str = "|";

/// Shown for embedding tables. One that also serves as the output matrix is treated like the others
/// until a pass has read all of it.
const ROWS_NOT_RECORDED: &str =
    "Only the total is shown, because individual rows would reveal the text.";
/// Shown if no pass has used the tensor yet, so that it's unknown how the engine reads it.
const ONLY_TOTAL_RECORDED: &str =
    "Only the total is shown for now, because this may be an embedding table.";

pub(crate) fn draw_page(
    canvas: &mut Canvas,
    frame: &FrameData,
    shown: &ShownModel,
    settings: &mut ViewSettings,
    colors: ColorSupport,
) {
    let model = shown.model;
    let (index, all) = settings.open_layer(model);
    let layout = Layout::single_layer(model, canvas.width(), index);
    let width = layout.columns.text_width(canvas.width());
    let total = (shown.stats)(&all_tensors(model));
    let mut row = draw_detail_header(canvas, frame, shown, &total, colors, width);
    let selected = all.get(settings.selected_tensor).copied();
    let selected = selected.and_then(|id| Some((id, model.tensor(id)?)));
    let stats = (shown.stats)(&selected.map_or(Vec::new(), |(id, _)| vec![Piece::Tensor(id)]));
    let unknown = match &stats.used {
        Usage::Unknown(reason) => slice::from_ref(reason),
        Usage::Yes(_) | Usage::No => &[],
    };
    let findings = PageFindings {
        total: &total,
        unknown_reasons: unknown,
        // This page describes in its own words how many passes used the tensor.
        shows_use_counts: false,
    };
    let mut footer = Footer {
        text: Vec::new(),
        legend: Vec::new(),
        messages: page_messages(frame, Some(findings)),
        hints: hints(frame, settings, tensor_hints(settings, all.len()), colors),
    };
    let Some((id, tensor)) = selected else {
        return footer.draw(canvas, row, width);
    };

    draw_title(canvas, row, width, tensor, &heading(model, index));
    let unnamed = UnknownLocation::new(frame, shown, &total);
    let (use_label, used) = match &shown.accessed {
        Some(accessed) => {
            let accessed = accessed(&[Piece::Tensor(id)]);
            ("accessed", access_text(&accessed, stats.size_bytes))
        }
        None if passes_are_unavailable(frame) || shows_encoder(frame) => {
            ("used", "unknown".to_owned())
        }
        None => ("used", usage_text(shown, id, &stats.used)),
    };
    let in_cache = (shown.cache_lookups)(&[Piece::Tensor(id)]);
    let in_cache = in_cache.map(|lookups| cache_text(&lookups, stats.size_bytes));
    let mut entries = file_values(model, tensor);
    entries.extend([
        (
            "read from",
            location_text(&stats.locations, unnamed, colors),
        ),
        ("in RAM", Line::from(amount_in_ram(&stats))),
    ]);
    entries.extend(in_cache.map(|text| ("cached", Line::from(text))));
    entries.extend([
        (use_label, Line::from(used)),
        (
            "from disk",
            Line::from(disk_text(&stats, shown.pass.is_some())),
        ),
    ]);
    row = draw_values(canvas, row + 1, &entries);

    let only_rows = matches!(tensor.read_pattern, ReadPattern::ByRow { .. });
    if only_rows {
        footer.messages.push(ROWS_NOT_RECORDED.to_owned());
    }
    if let Some(start) = frame.start.filter(|_| !only_rows) {
        let rows = canvas.height().saturating_sub(row + 1 + TEXT_ROWS + 1);
        let strip = Strip::new(tensor, start.page, width, rows.clamp(1, MAX_STRIP_ROWS));
        let (symbols, locations) = draw_strip(canvas, row + 1, &strip, shown, id, colors);
        row += 1 + strip.rows;
        footer.legend = legend::strip_legend(&symbols, &locations, colors, width.saturating_sub(1));
        footer.messages.push(strip.cell_description);
        let sum_known = matches!(in_ram(&stats.locations), Some(Amount::Exactly(_)));
        if sum_known && symbols.contains(&Symbol::LocationUnknown) {
            let table = matches!(tensor.read_pattern, ReadPattern::ByRowAndWhole { .. });
            let reason = if table {
                ROWS_NOT_RECORDED
            } else {
                ONLY_TOTAL_RECORDED
            };
            footer.messages.push(reason.to_owned());
        }
        // This only matters if the engine reads the file. A copy has its own pages.
        if stats.locations.file.bytes() > 0 {
            footer
                .messages
                .extend(shared_pages_message(model, id, start.page));
        }
    }
    footer.draw(canvas, row, width);
}

/// Draws the strip. Returns the symbols on it, and the locations whose colors are visible.
fn draw_strip(
    canvas: &mut Canvas,
    top: u16,
    strip: &Strip,
    shown: &ShownModel,
    tensor: TensorId,
    colors: ColorSupport,
) -> (BTreeSet<Symbol>, BTreeSet<DataLocation>) {
    for (expert, row) in &strip.experts {
        canvas.text_right(strip.numbers_end, top + row, &expert.to_string(), DIM);
    }
    for (column, row) in &strip.lines {
        canvas.text(*column, top + row, SEPARATOR, DIM);
    }
    let (mut symbols, mut locations) = (BTreeSet::new(), BTreeSet::new());
    for cell in &strip.cells {
        let (start, end) = (cell.start, cell.end);
        let stats = [(shown.stats)(&[Piece::Bytes { tensor, start, end }])];
        let (symbol, location) = (ram_symbol(&stats), main_location(&stats));
        let style = Style::new().fg(symbol_color(location, Brightness::Normal, colors));
        let character = symbol.entry().character;
        canvas.symbol(cell.column, top + cell.row, character, style);
        symbols.insert(symbol);
        // A blank cell has no color.
        if character != ' ' {
            locations.insert(location);
        }
    }
    (symbols, locations)
}

/// Draws the page for a model file without an engine.
pub(crate) fn draw_for_file(canvas: &mut Canvas, model: &Model, settings: &mut ViewSettings) {
    let (index, all) = settings.open_layer(model);
    file::draw_title(canvas, model, 80);
    let mut row = 2;
    let selected = all.get(settings.selected_tensor).copied();
    if let Some((id, tensor)) = selected.and_then(|id| Some((id, model.tensor(id)?))) {
        draw_title(canvas, row, 80, tensor, &heading(model, index));
        let mut entries = file_values(model, tensor);
        if let ReadPattern::ByExpert { experts } = tensor.read_pattern {
            let each = bytes(tensor.range.len_bytes() / u64::from(experts));
            let name = match tensor.kind {
                TensorKind::Adapters => "slots",
                _ => "experts",
            };
            entries.push((name, Line::from(format!("{experts}, {each} each"))));
        }
        for (name, other) in ["previous", "next"]
            .into_iter()
            .zip(adjacent_tensors(model, id))
        {
            entries.extend(other.map(|other| (name, Line::from(escape(&other.name)))));
        }
        row = draw_values(canvas, row + 1, &entries);
    }
    let mut hints = tensor_hints(settings, all.len());
    hints.extend(common_hints());
    let footer = Footer {
        text: Vec::new(),
        legend: Vec::new(),
        messages: Vec::new(),
        hints,
    };
    footer.draw(canvas, row, 80);
}

/// Draws the name of the tensor and the layer it belongs to.
fn draw_title(canvas: &mut Canvas, row: u16, width: u16, tensor: &Tensor, layer: &str) {
    let name = truncate(&escape(&tensor.name), width.saturating_sub(24));
    let parts = [
        Segment::next([Line::styled(name, BOLD)]),
        Segment::at_end([Line::styled(layer.to_owned(), DIM)]),
    ];
    canvas.segments(row, width, &parts, &[]);
}

/// Draws a label and a value in each row. Returns the first free row.
fn draw_values(canvas: &mut Canvas, row: u16, entries: &[(&'static str, Line)]) -> u16 {
    let mut rows = row..;
    for ((name, value), row) in entries.iter().zip(&mut rows) {
        canvas.text(1, row, name, DIM);
        canvas.line(VALUE_COLUMN, row, value, u16::MAX);
    }
    rows.start
}

/// `Q4_K, 2048 x 1024 x 64 numbers, 72 MiB` and `from byte 343,293,952 on`
fn file_values(model: &Model, tensor: &Tensor) -> Vec<(&'static str, Line<'static>)> {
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
fn location_text(
    at: &BytesByLocation,
    unnamed: UnknownLocation,
    colors: ColorSupport,
) -> Line<'static> {
    let reason = match unnamed {
        _ if at.assumed_file_bytes == 0 => return locations(at, unnamed, colors),
        UnknownLocation::Unloaded => "not loaded",
        UnknownLocation::NoPass => "unknown until the first pass",
        UnknownLocation::NotTraced => "unknown",
        UnknownLocation::NotUsed => "unknown, not used since the model was loaded",
    };
    Line::from(reason)
}

fn amount_in_ram(stats: &Stats) -> String {
    match in_ram(&stats.locations) {
        Some(Amount::Exactly(in_ram)) => format::bytes_and_percent(in_ram, stats.size_bytes),
        Some(Amount::AtLeast(in_ram)) => {
            format!(
                "at least {}",
                format::bytes_and_percent(in_ram, stats.size_bytes)
            )
        }
        None => "unknown".to_owned(),
    }
}

/// `21 MiB 29 % in the expert cache, with 6 of the 8 used experts`
fn cache_text(lookups: &CacheLookups, size_bytes: u64) -> String {
    format!(
        "{} in the expert cache, with {} of the {} used experts",
        format::bytes_and_percent(lookups.cached_bytes, size_bytes),
        lookups.hits,
        lookups.used
    )
}

/// `9.0 MiB 13 % in this pass, and by 64 of the last 64 passes`
fn usage_text(shown: &ShownModel, id: TensorId, now: &Usage) -> String {
    if shown.pass.is_none() {
        return "no passes yet".to_owned();
    }
    let piece = [Piece::Tensor(id)];
    let total = shown.model.piece_bytes(piece[0]);
    let now = match now {
        Usage::No => "not in this pass".to_owned(),
        Usage::Yes(Amount::Exactly(bytes)) => {
            format!("{} in this pass", format::bytes_and_percent(*bytes, total))
        }
        Usage::Yes(Amount::AtLeast(bytes)) => {
            format!(
                "at least {} in this pass",
                format::bytes_and_percent(*bytes, total)
            )
        }
        Usage::Unknown(_) => "unknown in this pass".to_owned(),
    };
    let count = (shown.use_count)(&piece);
    let passes = plural(shown.window.passes.into(), "pass", "passes");
    match (shown.window.passes, count.used, count.unknown) {
        (0, ..) => now,
        (_, 0, 1..) => format!("{now}, unknown for the last {passes}"),
        (_, used, 0) => format!("{now}, and in {used} of the last {passes}"),
        (_, used, _) => format!("{now}, and in at least {used} of the last {passes}"),
    }
}

/// `13.5 MiB 19 % in the last 0.25 s`, or why that's unknown. The argument describes one tensor.
fn access_text(accessed: &Accessed, size_bytes: u64) -> String {
    let time = format::duration(accessed.end.0.saturating_sub(accessed.start.0));
    let text = |bytes| {
        let amount = format::bytes_and_percent(bytes, size_bytes);
        format!("{amount} in the last {time}")
    };
    match accessed_amount(accessed, size_bytes) {
        Some(Amount::Exactly(0)) if accessed.never_seen_bytes > 0 => {
            "no access seen so far".to_owned()
        }
        Some(Amount::Exactly(0)) => format!("no access seen in the last {time}"),
        Some(Amount::Exactly(bytes)) => text(bytes),
        Some(Amount::AtLeast(bytes)) => format!("at least {}", text(bytes)),
        None if accessed.not_mapped_bytes > 0 => {
            "impossible, because the engine hasn't mapped this part of the file".to_owned()
        }
        None if accessed.table_bytes > 0 => {
            "not checked, because that would reveal a part of the text".to_owned()
        }
        None if accessed.shared_bytes > 0 => {
            "unknown, because the page contains several tensors or experts".to_owned()
        }
        None => "unknown, because the page was mapped, moved or evicted in that time".to_owned(),
    }
}

fn disk_text(stats: &Stats, has_pass: bool) -> String {
    match stats.disk {
        Some(disk) if has_pass => {
            let suffix = if disk.is_partial { " so far" } else { "" };
            format!("{}{suffix} in this pass", bytes(disk.read_bytes))
        }
        Some(disk) => format!("{} in the last second", bytes(disk.read_bytes)),
        None => "unknown".to_owned(),
    }
}

/// Returns the tensors before and after this one in the same file.
fn adjacent_tensors(model: &Model, id: TensorId) -> [Option<&Tensor>; 2] {
    let file = model.tensor(id).map(|tensor| tensor.range.file);
    [id.0.checked_sub(1), id.0.checked_add(1)].map(|number| {
        let other = model.tensor(TensorId(number?))?;
        (Some(other.range.file) == file).then_some(other)
    })
}

/// Returns a message if the first or the last page also contains bytes of an adjacent tensor. Such
/// a page may be in RAM because of either tensor.
fn shared_pages_message(model: &Model, id: TensorId, page: PageSize) -> Option<String> {
    let pages = page.overlapping(&model.tensor(id)?.range);
    let shares = |other: &&Tensor| page.shared_bytes(pages, &other.range) > 0;
    let [before, after] =
        adjacent_tensors(model, id).map(|other| other.filter(shares).map(short_name));
    match (before, after) {
        (None, None) => None,
        (Some(before), None) => Some(format!("The first page is shared with {before}.")),
        (None, Some(after)) => Some(format!("The last page is shared with {after}.")),
        (Some(before), Some(after)) => Some(format!(
            "The first page is shared with {before}, and the last one with {after}."
        )),
    }
}
