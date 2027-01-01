//! Writes ZIP archives that begin with a program, like a llamafile, and the symbol table of such a
//! program.

/// A file in an [`archive`].
#[derive(Clone, Copy, Debug)]
pub struct ArchivedFile<'a> {
    pub name: &'a str,
    /// The data, which has been compressed with this method: 0 for none, 8 for DEFLATE.
    pub data: &'a [u8],
    pub method: u16,
    /// Size of the file without compression.
    pub size_bytes: usize,
}

impl<'a> ArchivedFile<'a> {
    /// A file without compression.
    pub fn stored(name: &'a str, data: &'a [u8]) -> ArchivedFile<'a> {
        ArchivedFile {
            name,
            data,
            method: 0,
            size_bytes: data.len(),
        }
    }
}

/// Files without compression begin at a multiple of this, so that an engine can map them.
/// ENGINE(llamafile 0.10.7): zipalign.c flag_alignment
const ALIGNMENT: usize = 65536;

/// Stands for a number that is in the ZIP64 field instead.
const IN_ZIP64_FIELD: u32 = u32::MAX;

/// Appends an archive with these files to a program. Returns the result, and the offset where the
/// data of each file begins.
///
/// With `is_zip64`, all sizes and offsets are written in the format for large archives, even if they
/// are small. The tool that adds models to a llamafile always does this.
pub fn archive(
    program: &[u8],
    files: &[ArchivedFile<'_>],
    is_zip64: bool,
) -> (Vec<u8>, Vec<usize>) {
    let mut archive = program.to_vec();
    let (mut directory, mut starts) = (Vec::new(), Vec::new());
    for file in files {
        let sizes = [file.data.len(), file.size_bytes];
        // The ZIP64 field has the sizes in a different order. In the directory, the offset follows.
        let wide = [file.size_bytes, file.data.len()].map(wide).concat();
        let extra = if is_zip64 { zip64_field(&wide) } else { vec![] };
        let header_bytes = 30 + file.name.len() + extra.len();
        if file.method == 0 {
            let start = (archive.len() + header_bytes).next_multiple_of(ALIGNMENT);
            archive.resize(start - header_bytes, 0);
        }
        let header_start = archive.len();
        archive.extend(b"PK\x03\x04");
        archive.extend(common_fields(file, sizes, &extra, is_zip64));
        archive.extend(file.name.as_bytes());
        archive.extend(extra);
        starts.push(archive.len());
        archive.extend(file.data);

        let extra = match is_zip64 {
            true => zip64_field(&[wide, self::wide(header_start).to_vec()].concat()),
            false => vec![],
        };
        directory.extend(b"PK\x01\x02");
        // The version of the program that has written it.
        directory.extend(45_u16.to_le_bytes());
        directory.extend(common_fields(file, sizes, &extra, is_zip64));
        // No comment, the first disk, and no attributes.
        directory.extend([0; 10]);
        directory.extend(narrow(header_start, is_zip64));
        directory.extend(file.name.as_bytes());
        directory.extend(extra);
    }

    let (start, count) = (archive.len(), files.len());
    let directory_bytes = directory.len();
    archive.extend(directory);
    if is_zip64 {
        let end = archive.len();
        archive.extend(b"PK\x06\x06");
        // The size of the rest of this record, two versions, and two disk numbers.
        archive.extend(wide(44));
        archive.extend([45, 0, 45, 0]);
        archive.extend([0; 8]);
        archive.extend([count, count, directory_bytes, start].map(wide).concat());
        // The number of the disk with that record, its offset, and the number of disks.
        archive.extend(b"PK\x06\x07\0\0\0\0");
        archive.extend(wide(end));
        archive.extend(1_u32.to_le_bytes());
    }
    archive.extend(b"PK\x05\x06\0\0\0\0");
    archive.extend([count, count].map(short).concat());
    archive.extend(narrow(directory_bytes, false));
    archive.extend(narrow(start, is_zip64));
    // The length of the comment.
    archive.extend([0; 2]);
    (archive, starts)
}

/// Returns the symbol table of a llamafile with these names and addresses. The addresses count from
/// `base`, and every symbol has 16 bytes.
/// COSMOPOLITAN(4.0.2): libc/runtime/symbols.internal.h struct SymbolTable
pub fn symbol_table(base: u64, symbols: &[(&str, u32)]) -> Vec<u8> {
    let (mut ranges, mut names, mut text) = (Vec::new(), Vec::new(), vec![0]);
    for (name, start) in symbols {
        ranges.extend([*start, start + 15].map(u32::to_le_bytes).concat());
        names.extend(narrow(text.len(), false));
        text.extend(name.as_bytes());
        text.push(0);
    }
    let names_at = 72 + ranges.len();
    let text_at = names_at + names.len();
    let size = wide(text_at + text.len());
    [
        b"SYMT\x01\0\0\0",
        &wide(symbols.len())[..],
        &size,
        &size,
        &base.to_le_bytes(),
        // The last address, and two pointers that are only valid in memory.
        &[0; 24],
        &narrow(names_at, false),
        &narrow(text_at, false),
        &ranges,
        &names,
        &text,
    ]
    .concat()
}

/// The fields that both headers of a file have: from the version that is needed to extract it to the
/// size of the extra fields. `sizes` contains the one in the archive and the one without compression.
fn common_fields(
    file: &ArchivedFile<'_>,
    sizes: [usize; 2],
    extra: &[u8],
    is_zip64: bool,
) -> Vec<u8> {
    let (version, flags) = ([45, 0], [0; 2]);
    // No time, no date and no checksum. Engines don't check it either.
    let rest = [0; 8];
    [
        &version[..],
        &flags,
        &file.method.to_le_bytes(),
        &rest,
        &sizes.map(|size| narrow(size, is_zip64)).concat(),
        &short(file.name.len()),
        &short(extra.len()),
    ]
    .concat()
}

/// An extra field with the ID of ZIP64.
fn zip64_field(content: &[u8]) -> Vec<u8> {
    [&[1, 0], &short(content.len())[..], content].concat()
}

fn short(number: usize) -> [u8; 2] {
    u16::try_from(number).unwrap_or(u16::MAX).to_le_bytes()
}

fn narrow(number: usize, is_zip64: bool) -> [u8; 4] {
    let number = u32::try_from(number).ok().filter(|_| !is_zip64);
    number.unwrap_or(IN_ZIP64_FIELD).to_le_bytes()
}

fn wide(number: usize) -> [u8; 8] {
    u64::try_from(number).unwrap_or(u64::MAX).to_le_bytes()
}
