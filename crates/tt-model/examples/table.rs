//! Prints the tensors of a model file, one per line.
//!
//! ```text
//! cargo run -p tt-model --example table -- MODEL.gguf
//! ```
//!
//! Lines that start with `#` describe the whole model. The other lines have these columns,
//! separated by tabs: file number, offset in that file, size in bytes, type, shape (row length
//! first), what a pass reads of the tensor, what llama.cpp does with it at load, and name.

use std::collections::HashSet;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::Path;
use std::process::ExitCode;

use tt_model::{Model, Piece, ReadPattern, Tensor, TensorId};

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    let (Some(path), None) = (arguments.next(), arguments.next()) else {
        eprintln!("Usage: table MODEL.gguf");
        return ExitCode::from(2);
    };
    let model = match tt_model::open(Path::new(&path)) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("ERROR {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match print(&model, &mut BufWriter::new(io::stdout().lock())) {
        // A broken pipe is not an error: `head`, for example, exits as soon as it has enough lines.
        Err(error) if error.kind() != ErrorKind::BrokenPipe => {
            eprintln!("ERROR cannot write the table: {error}");
            ExitCode::FAILURE
        }
        _ => ExitCode::SUCCESS,
    }
}

/// Names come from the file and could contain terminal escape sequences, so they are escaped.
fn print(model: &Model, out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "# name\t{}", model.name().escape_debug())?;
    let architecture = &model.table().architecture;
    writeln!(out, "# architecture\t{}", architecture.escape_debug())?;
    for file in model.files() {
        let name = file.name.escape_debug();
        writeln!(out, "# file\t{}\t{name}", file.size_bytes)?;
    }
    writeln!(out, "# layers\t{}", model.layers().len())?;
    writeln!(out, "# expert sets\t{}", model.expert_sets().len())?;
    let token = model.one_token_reads();
    let least = if token.incomplete { " or more" } else { "" };
    writeln!(out, "# one token reads\t{}{least}", token.total_bytes())?;
    writeln!(out, "# of that in experts\t{}", token.expert_bytes)?;
    let repacked: HashSet<TensorId> = model.repacked_at_load().collect();
    let bytes: u64 = repacked
        .iter()
        .map(|tensor| model.piece_bytes(Piece::Tensor(*tensor)))
        .sum();
    writeln!(out, "# repacked tensors\t{}", repacked.len())?;
    writeln!(out, "# repacked bytes\t{bytes}")?;
    for (id, tensor) in model.tensors() {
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
            read_pattern(tensor)
        )?;
        let load = match tensor.skipped {
            true => "skipped",
            false if repacked.contains(&id) => "repacked",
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

fn read_pattern(tensor: &Tensor) -> &'static str {
    match tensor.read_pattern {
        ReadPattern::Whole => "whole",
        ReadPattern::ByExpert { .. } => "experts",
        ReadPattern::ByRow { .. } => "rows",
        ReadPattern::ByRowAndWhole { .. } => "rows and whole",
    }
}
