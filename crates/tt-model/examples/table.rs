//! Prints what the reader finds in a model file, one tensor on each line.
//!
//! ```text
//! cargo run -p tt-model --example table -- MODEL.gguf
//! ```
//!
//! Lines that begin with `#` speak of the whole model. The others have these columns, with a tab
//! between them: the number of the file, the first byte in that file, the size in bytes, the type,
//! the shape with the length of a row first, how a pass reads it, what an engine does with it when
//! it loads the model, and the name.

use std::collections::HashSet;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::Path;
use std::process::ExitCode;

use tt_model::{Model, Piece, Reading, Tensor, TensorNo};

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    let (Some(path), None) = (arguments.next(), arguments.next()) else {
        eprintln!("Usage: table MODEL.gguf");
        return ExitCode::from(2);
    };
    let model = match tt_model::open(Path::new(&path)) {
        Ok(model) => model,
        Err(why) => {
            eprintln!("ERROR {}: {why}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match print(&model, &mut BufWriter::new(io::stdout().lock())) {
        // Whoever reads this has seen enough.
        Err(why) if why.kind() != ErrorKind::BrokenPipe => {
            eprintln!("ERROR the table cannot be written: {why}");
            ExitCode::FAILURE
        }
        _ => ExitCode::SUCCESS,
    }
}

/// Names come from the file, so signs that a terminal would obey are written out.
fn print(model: &Model, out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "# name\t{}", model.name().escape_debug())?;
    let architecture = &model.table().architecture;
    writeln!(out, "# architecture\t{}", architecture.escape_debug())?;
    for file in model.files() {
        let name = file.name.escape_debug();
        writeln!(out, "# file\t{}\t{name}", file.size_bytes)?;
    }
    writeln!(out, "# layers\t{}", model.layers().len())?;
    writeln!(out, "# sets of experts\t{}", model.expert_sets().len())?;
    let token = model.one_token();
    let least = if token.incomplete { " or more" } else { "" };
    writeln!(out, "# one token reads\t{}{least}", token.total_bytes())?;
    writeln!(out, "# of these in experts\t{}", token.expert_bytes)?;
    let converted: HashSet<TensorNo> = model.converted_at_load().collect();
    let bytes: u64 = converted
        .iter()
        .map(|tensor| model.piece_bytes(Piece::Tensor(*tensor)))
        .sum();
    writeln!(out, "# converted tensors\t{}", converted.len())?;
    writeln!(out, "# converted bytes\t{bytes}")?;
    for (no, tensor) in model.tensors() {
        let range = tensor.range;
        write!(
            out,
            "{}\t{}\t{}\t",
            range.file.0,
            range.start,
            range.len_bytes()
        )?;
        write!(
            out,
            "{}\t{}\t{}\t",
            tensor.ty,
            shape(tensor),
            reading(tensor)
        )?;
        let load = match tensor.skipped {
            true => "skipped",
            false if converted.contains(&no) => "converted",
            false => "mapped",
        };
        writeln!(out, "{load}\t{}", tensor.name.escape_debug())?;
    }
    out.flush()
}

fn shape(tensor: &Tensor) -> String {
    let lengths: Vec<String> = tensor.shape.iter().map(u64::to_string).collect();
    lengths.join("x")
}

fn reading(tensor: &Tensor) -> &'static str {
    match tensor.reading {
        Reading::Whole => "whole",
        Reading::ByExpert { .. } => "experts",
        Reading::ByRow { .. } => "rows",
        Reading::ByRowAndWhole { .. } => "rows and whole",
    }
}
