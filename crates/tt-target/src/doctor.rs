//! Lists the running engines, and tests which data sources work on this machine.

use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    env,
    fs::{self, File, OpenOptions},
    hint::black_box,
    io::{self, Read},
    mem::offset_of,
    ops::RangeInclusive,
    os::unix::{fs::MetadataExt, process::parent_id},
    path::PathBuf,
    process,
    sync::atomic::AtomicBool,
    time::Duration,
};

use tt_probe::{
    EngineLayout, EventKind, MappedFile, PageProbes, PageTables, Probe, Programs, TokenIds,
};
use tt_session::{Reason, Source};

use crate::{
    Engine, Error,
    accessed::AccessChecker,
    engine::{COMPUTE_FUNCTION, has_engine_name, has_engine_program, is_unreadable},
    files::{Files, ModelOnDisk},
    find::FoundProcess,
    memory::{Address, Mappings, Process},
    probe_location::{self, ProbeLocation},
    query::{QueryRunner, RamQuery, RamResult},
    system::{self, FileMapping, now_ns},
};

/// A running engine.
pub struct RunningEngine {
    pub pid: u32,
    pub program: String,
    /// Names of its models and their sizes in bytes.
    pub models: Vec<(String, u64)>,
    /// Why it can't be traced, or `None` if it can.
    pub error: Option<Error>,
    /// Why its passes can't be traced, if only its model file can.
    pub limitation: Option<Error>,
}

/// Whether we run as root. In a container, root may still lack the capabilities that we need.
/// KERNEL(7.0, 7.4): fs/proc/base.c task_dump_owner
pub fn is_root() -> bool {
    fs::metadata("/proc/self").is_ok_and(|own| own.uid() == 0)
}

/// Returns the engines among these processes. Engines of other users are only included if we run as
/// root.
pub fn engines(found: &[FoundProcess]) -> Vec<RunningEngine> {
    found.iter().filter_map(running_engine).collect()
}

/// Returns `None` if there is no engine in this process, or if we can't tell.
fn running_engine(found: &FoundProcess) -> Option<RunningEngine> {
    let limitation = found.engine.as_ref().ok().and_then(Engine::passes_error);
    let process = Process(i32::try_from(found.pid).ok()?);
    let (models, error) = match &found.engine {
        Ok(engine) => (model_names(&engine.files), None),
        Err(Error::NoEngine | Error::NoProcess | Error::MainThreadExited) => return None,
        // Such an error can occur with any program, for example if it has very many libraries.
        Err(Error::System(_)) if !has_engine_program(process) => return None,
        Err(error) => {
            let maps = process.mappings().ok()?;
            let mut files = Files::new(process, &[]).ok()?;
            files.scan(&maps);
            // NeedsRoot only means that we can't read the memory, so search the files for a
            // function of the engine. That's slow, and most processes aren't engines. Unless there
            // is a model file, only files with a typical name are searched.
            let may_be = |path: &str| !files.models.is_empty() || has_engine_name(path);
            if *error == Error::NeedsRoot && !contains_engine(process, &maps, may_be) {
                return None;
            }
            (model_names(&files), Some(error.clone()))
        }
    };
    Some(RunningEngine {
        pid: found.pid,
        program: found.program.clone(),
        models,
        error,
        limitation: limitation.cloned(),
    })
}

fn model_names(files: &Files) -> Vec<(String, u64)> {
    let name = |model: &ModelOnDisk| (model.model.name().to_owned(), model.model.size_bytes());
    files.models.iter().map(name).collect()
}

/// Whether the program or a library of this process contains the name of the function that every
/// pass calls. Unlike the memory, the files can be read without root. `may_be` selects the files
/// that are worth reading.
fn contains_engine(process: Process, maps: &Mappings, may_be: impl Fn(&str) -> bool) -> bool {
    let mut seen = HashSet::new();
    let code = maps
        .iter()
        .filter(|mapping| mapping.executable && mapping.file.is_some());
    code.filter(|mapping| may_be(&mapping.path) && seen.insert(&mapping.path))
        .any(|mapping| {
            let path = process
                .file("root")
                .join(mapping.path.trim_start_matches('/'));
            system::open_file(&path)
                .is_ok_and(|file| contains_text(file, COMPUTE_FUNCTION, 1 << 20).unwrap_or(false))
        })
}

/// Whether a file contains this text. The file is read in pieces of this size.
fn contains_text(mut file: impl Read, text: &str, piece_bytes: u64) -> io::Result<bool> {
    let mut bytes = Vec::new();
    loop {
        // Keep the end of the previous piece, because the text can start there.
        let read_before = bytes.len().saturating_sub(text.len() - 1);
        bytes.drain(..read_before);
        if file.by_ref().take(piece_bytes).read_to_end(&mut bytes)? == 0 {
            return Ok(false);
        }
        if bytes.windows(text.len()).any(|w| w == text.as_bytes()) {
            return Ok(true);
        }
    }
}

/// Result of a single test.
type TestResult = Result<(), Error>;

/// Results of testing the data sources.
pub struct SourceTests {
    /// Kernel release, as printed by `uname -r`.
    pub kernel: String,
    pub sources: [(Source, TestResult); 6],
    /// The kernel's messages about eBPF programs that it rejected. Can have many lines.
    pub kernel_log: String,
}

/// Tests every data source on our own process. It stands in for an engine: it has functions with
/// the same arguments and a file in place of a model, so the expected results are known.
pub fn test_sources() -> SourceTests {
    let results = test_memory_access().and_then(|()| {
        let tried = tt_probe::with_programs(LAYOUT, TokenIds::Ignore, 1 << 20, |programs| {
            let both =
                temporary_file().and_then(|(file, bytes)| test_pages(programs, &file, bytes));
            let (ram, disk) = both.unwrap_or_else(|error| (Err(error.clone()), Err(error)));
            [test_tensors(programs), test_experts(programs), ram, disk]
        });
        let [tensors, experts, ram, disk] = tried?;
        // With text enabled, the kernel verifies different code, so this is a separate test.
        let text = tt_probe::with_programs(LAYOUT, TokenIds::Read, 1 << 20, test_text);
        let text = text.unwrap_or_else(|error| Err(error.into()));
        Ok([tensors, experts, ram, disk, test_accessed_bits(), text])
    });
    let [tensors, experts, ram, disk, accessed, text] =
        results.unwrap_or_else(|error| [(); 6].map(|()| Err(error.clone())));
    let sources = [
        (Source::Tensors, tensors),
        (Source::Experts, experts),
        (Source::Ram, ram),
        (Source::Disk, disk),
        (Source::Accessed, accessed),
        (Source::Text, text),
    ];
    let mut kernel_log = String::new();
    for (_, result) in &sources {
        if let Err(Error::Kernel(tt_probe::Error::Rejected { log, .. })) = result
            && !kernel_log.contains(log.as_str())
        {
            kernel_log.push_str(log);
        }
    }
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    SourceTests {
        kernel: kernel.trim_end().to_owned(),
        sources,
        kernel_log,
    }
}

fn own_process() -> Process {
    Process(i32::try_from(process::id()).unwrap_or_default())
}

/// Checks that we may read the memory of another process, using our parent process as an example.
fn test_memory_access() -> TestResult {
    let parent = Process(i32::try_from(parent_id()).unwrap_or_default());
    if is_unreadable(parent) {
        Err(Error::NeedsRoot)
    } else {
        Ok(())
    }
}

fn failed(detail: &str) -> impl Fn(io::Error) -> Error {
    move |error| Error::System(format!("{detail}: {error}"))
}

/// The part of a `ggml_tensor` struct that the eBPF programs read.
#[repr(C)]
#[derive(Default)]
struct TestTensor {
    sources: [u64; 2],
    sizes: [u64; 4],
    strides: [u64; 4],
    data: u64,
}

const LAYOUT: EngineLayout = EngineLayout {
    sources: 0,
    sizes: 16,
    strides: 48,
    data: 80,
    // Not used by the programs that are tested here.
    name: 0,
    tensor_distance: 0,
    operation: 0,
    none: 0,
    mul_mat_id: 0,
    nodes: 0,
    n_nodes: 0,
    n_backends: 0,
    backends: None,
};
const _: () = assert!(
    offset_of!(TestTensor, sources) == 0
        && offset_of!(TestTensor, sizes) == 16
        && offset_of!(TestTensor, strides) == 48
        && offset_of!(TestTensor, data) == 80
);

impl TestTensor {
    fn address(&self) -> u64 {
        address(self)
    }
}

/// Returns the address of a value. `black_box` keeps the compiler from optimizing the value away,
/// because it can't know that an eBPF program reads it.
fn address<T>(value: &T) -> u64 {
    let pointer = std::ptr::from_ref(black_box(value));
    pointer.addr().try_into().unwrap_or(0)
}

/// Stand-ins for the three engine functions that get probes. Their bodies are different because the
/// compiler would merge identical functions. The arguments go through `black_box`, or the compiler
/// could call a specialized copy of the function, which has no probe.
#[inline(never)]
extern "C" fn look_up_rows(thread: &i32, result: &TestTensor) -> u64 {
    black_box(result.address() + u64::from(thread.unsigned_abs()))
}

#[inline(never)]
extern "C" fn reset(scheduler: u64) -> u64 {
    black_box(scheduler ^ 1)
}

#[inline(never)]
extern "C" fn compute(scheduler: u64, graph: u64, results: &[TestTensor; 2]) -> i32 {
    let looked_up = |result| look_up_rows(black_box(&0), black_box(result));
    black_box(
        results
            .iter()
            .map(looked_up)
            .fold(scheduler + graph, u64::wrapping_add),
    );
    -3
}

/// Simulates a pass over two tokens. For the last one, two of 64 experts are selected.
#[inline(never)]
fn simulate_pass() {
    let table = |values| TestTensor {
        sizes: [values, 64, 1, 1],
        ..TestTensor::default()
    };
    let ids = |ids: &[i32; 2]| TestTensor {
        sizes: [2, 1, 1, 1],
        strides: [4, 8, 8, 8],
        data: address(ids),
        ..TestTensor::default()
    };
    let result = |table: &TestTensor, ids: &TestTensor| TestTensor {
        sources: [table.address(), ids.address()],
        ..TestTensor::default()
    };
    let (tokens, experts) = ([3, 60], [41, 7]);
    let (token_ids, expert_ids) = (ids(&tokens), ids(&experts));
    // The eBPF program recognizes the expert selection by its table, which has one value per row.
    let (eight_values, one_value) = (table(8), table(1));
    let results = [
        result(&eight_values, &token_ids),
        result(&one_value, &expert_ids),
    ];
    let (scheduler, graph) = black_box((5, 6));
    black_box(reset(scheduler));
    black_box(compute(scheduler, graph, black_box(&results)));
}

/// Attaches the eBPF programs to these functions, runs two passes and returns the events. As with a
/// real engine, the end of a call is only reported from the second pass on.
fn traced_events(programs: &Programs<'_>, on: &[(Probe, *const ())]) -> Result<Vec<String>, Error> {
    let maps = own_process()
        .mappings()
        .map_err(failed("cannot read our own memory map"))?;
    let attach = |program, found: Result<ProbeLocation, String>| {
        let location = found.map_err(Error::NoProbeLocation)?;
        location
            .attach(programs, program, own_process())
            .map_err(Error::from)
    };
    let (log, returns_to) = (RefCell::new(Vec::new()), Cell::new(None));
    let events = programs.events()?;
    let reader = events.reader(|event| {
        log.borrow_mut().push(match event.kind {
            EventKind::Begin {
                scheduler,
                graph,
                returns_to: address,
                ..
            } => {
                returns_to.set(Some(Address(address)));
                format!("call {} {graph}", scheduler.address)
            }
            EventKind::Return { status, .. } => format!("return {status}"),
            EventKind::Reset { scheduler } => format!("reset {}", scheduler.address),
            EventKind::Wait { scheduler, .. } => format!("wait {}", scheduler.address),
            EventKind::RowLookup(ids) => {
                let ids: Vec<Vec<i32>> = ids.by_token().map(Iterator::collect).collect();
                format!("rows {ids:?}")
            }
            EventKind::Expert { matrix, inputs } => format!("expert {matrix} {inputs}"),
            EventKind::SlotMap(map) => format!("slots {}", map.copy),
        });
    })?;
    let mut attached = Vec::new();
    for (program, function) in on {
        let address = Address(function.addr().try_into().unwrap_or(0));
        attached.push(attach(
            *program,
            probe_location::function_entry(own_process(), &maps, address),
        )?);
    }
    simulate_pass();
    reader.read()?;
    if let Some(address) = returns_to.get() {
        let location = probe_location::return_address(own_process(), &maps, address);
        attached.push(attach(Probe::Return, location)?);
    }
    simulate_pass();
    reader.read()?;
    drop(reader);
    Ok(log.into_inner())
}

fn compare(actual: &[String], expected: &[&str]) -> TestResult {
    if actual == expected {
        return Ok(());
    }
    Err(Error::System(format!(
        "the probes reported {actual:?} instead of {expected:?}"
    )))
}

const LOOKUPS: [(Probe, *const ()); 1] = [(Probe::RowLookup, look_up_rows as *const ())];

/// The end of the first call is missing, because the probe at its return address can only be
/// attached after that call.
const CALLS: [&str; 5] = ["reset 5", "call 5 6", "reset 5", "call 5 6", "return -3"];

fn test_tensors(programs: &Programs<'_>) -> TestResult {
    let on = [
        (Probe::Reset, reset as *const ()),
        (Probe::Compute, compute as *const ()),
    ];
    compare(&traced_events(programs, &on)?, &CALLS)
}

fn test_experts(programs: &Programs<'_>) -> TestResult {
    compare(&traced_events(programs, &LOOKUPS)?, &["rows [[41, 7]]"; 2])
}

fn test_text(programs: &Programs<'_>) -> TestResult {
    let pass_lines = ["rows [[3], [60]]", "rows [[41, 7]]"];
    compare(
        &traced_events(programs, &LOOKUPS)?,
        &[pass_lines, pass_lines].concat(),
    )
}

/// Number of pages in the test file, which is one block of a query, and the page that is read.
const PAGES: u64 = PageProbes::PAGES_PER_BLOCK;
const PAGE: u64 = PAGES / 2 + 7;

/// Tests the RAM and disk sources with this file. The page events, `mincore` and the page cache's
/// XArray must all report the same pages. Returns the results for RAM and for disk.
fn test_pages(
    programs: &Programs<'_>,
    file: &File,
    page_bytes: u64,
) -> Result<(TestResult, TestResult), Error> {
    let size = |pages: u64| usize::try_from(pages * page_bytes).unwrap_or(usize::MAX);
    let mapped = FileMapping::new(file, size(PAGES)).map_err(failed("cannot map the test file"))?;
    let metadata = file
        .metadata()
        .map_err(failed("cannot read the metadata of the test file"))?;
    let files = [MappedFile {
        address: mapped.address().0,
        pages: PAGES,
        traced: (0, PAGES),
        device: metadata.dev(),
    }];
    let pages = programs.page_probes(own_process().0, page_bytes)?;
    pages.add_files(&files)?;
    // The counter of missed events must be readable, too.
    pages.lost_events()?;
    system::load_mapped_page(file, size(PAGE)).map_err(failed("cannot read the test file"))?;
    pages.end_interval(now_ns());
    let events = programs.events()?;
    let interval = events.reader(|_| ())?.take_interval(&pages)?;
    let interval = interval.unwrap_or_default();
    let words = interval.files.iter().flat_map(|file| &file.words);
    let event_pages = page_ranges(words.map(|word| (word.index, word.read)));
    let is_recorded = event_pages.iter().any(|pages| pages.contains(&PAGE));

    let runner = QueryRunner {
        process: own_process(),
        pages: &pages,
        page_bytes,
        cancelled: &AtomicBool::new(false),
    };
    let ram = match runner.run(&RamQuery::Pages {
        blocks: vec![(0, 0)],
        delay: Duration::ZERO,
        wait_for_rcu: true,
    }) {
        Some(RamResult::Pages(blocks)) => {
            let pages = || {
                blocks
                    .iter()
                    .flat_map(|(_, words)| words.iter().enumerate())
            };
            let from_mincore = page_ranges(pages().map(|(at, word)| (at, word.resident)));
            let from_page_cache = page_ranges(pages().map(|(at, word)| (at, word.present)));
            if is_recorded && event_pages == from_mincore && event_pages == from_page_cache {
                test_anonymous_memory(&runner, page_bytes)
            } else {
                Err(Error::System(format!(
                    "page {PAGE} of a file was read, but the page cache events contain {event_pages:?}, \
                     mincore {from_mincore:?} and the page cache tree {from_page_cache:?}"
                )))
            }
        }
        Some(RamResult::Unknown(reason @ Reason::KernelLacks(_))) => Err(reason_error(reason)),
        _ => Err(timeout("file pages")),
    };
    let disk = if is_recorded {
        Ok(())
    } else {
        Err(Error::System(format!(
            "page {PAGE} of a file was read, but the page cache events contain {event_pages:?}"
        )))
    };
    Ok((ram, disk))
}

/// Converts the reason why a source is unavailable.
fn reason_error(reason: Reason) -> Error {
    match reason {
        Reason::NeedsRoot => Error::NeedsRoot,
        Reason::KernelLacks(what) => Error::System(format!("this kernel has no {what}")),
        Reason::KernelRejected(what) => Error::System(format!("the kernel rejected {what}")),
        reason => Error::System(format!("{reason:?}")),
    }
}

fn timeout(description: &str) -> Error {
    Error::System(format!("wrong result from the query for {description}"))
}

/// Returns the pages whose bits are set. Each word covers 64 pages. These are ranges because an error
/// message contains them, and the kernel can read ahead a thousand pages.
fn page_ranges(words: impl Iterator<Item = (usize, u64)>) -> Vec<RangeInclusive<u64>> {
    let pages = words.flat_map(|(at, bits)| {
        let first = 64 * u64::try_from(at).unwrap_or(0);
        (0..64)
            .filter(move |i| bits >> i & 1 == 1)
            .map(move |i| first + i)
    });
    let mut ranges: Vec<RangeInclusive<u64>> = Vec::new();
    for page in pages {
        match ranges.last_mut() {
            Some(last) if *last.end() + 1 == page => *last = *last.start()..=page,
            _ => ranges.push(page..=page),
        }
    }
    ranges
}

/// Tests the query for anonymous memory, where an engine keeps its copies of the weights.
fn test_anonymous_memory(runner: &QueryRunner<'_>, page_bytes: u64) -> TestResult {
    let written = vec![1_u8; usize::try_from(3 * page_bytes).unwrap_or(0)];
    let start = Address(written.as_ptr().addr().try_into().unwrap_or(0));
    let pieces = vec![(start, 3 * page_bytes)];
    let result = runner.run(&RamQuery::Copies { id: 0, pieces });
    black_box(written);
    match result {
        Some(RamResult::Copies {
            in_ram: Some(in_ram),
            ..
        }) if in_ram == [[(0, 3 * page_bytes)]] => Ok(()),
        _ => Err(timeout("anonymous memory")),
    }
}

/// Checks that the accessed bits of our own pages can be read and cleared.
fn test_accessed_bits() -> TestResult {
    let page_bytes = page_bytes()?;
    let checker = AccessChecker::new(own_process(), page_bytes, PageTables::load()?);
    let mut checker = checker.map_err(reason_error)?;
    let written = vec![1_u8; usize::try_from(256 * page_bytes).unwrap_or(0)];
    let start = u64::try_from(written.as_ptr().addr()).unwrap_or(0);
    // A CPU collects some new pages before it adds them to an LRU list, and until then the kernel
    // can't clear their bits. If we were moved to another CPU while writing, that can be the case
    // for one of these pages, but not for all of them.
    let pages = [1, 65, 129].map(|page| Address(start + page * page_bytes));
    let has_worked = checker.test(&pages).map_err(reason_error)?;
    black_box(written);
    match has_worked {
        true => Ok(()),
        false => Err(Error::System(
            "the accessed bits of pages that were just written are not set, or can't be cleared"
                .to_owned(),
        )),
    }
}

fn page_bytes() -> Result<u64, Error> {
    system::page_bytes().ok_or_else(|| Error::System("the page size is unknown".to_owned()))
}

/// Creates an unlinked file on a disk and returns it with the page size. The file is sparse, and
/// none of its pages is in the page cache yet.
fn temporary_file() -> Result<(File, u64), Error> {
    let page_bytes = page_bytes()?;
    let mut error = io::Error::other("they are in RAM");
    for dir in [
        PathBuf::from("/var/tmp"),
        env::temp_dir(),
        PathBuf::from("."),
    ] {
        let path = dir.join(format!("tensortop-{}", process::id()));
        let mut new = OpenOptions::new();
        let file = new.read(true).write(true).create_new(true).open(&path);
        let file = file.and_then(|file| {
            fs::remove_file(&path)?;
            file.set_len(PAGES * page_bytes)?;
            // Not every file system supports `mmap`.
            FileMapping::new(&file, 1)?;
            Ok(file)
        });
        match file {
            Ok(file) if !system::is_in_memory(&file) => return Ok((file, page_bytes)),
            Ok(_) => {}
            Err(other) => error = other,
        }
    }
    let detail = "cannot create a test file on a disk in /var/tmp, the temporary directory or the \
                  current directory";
    Err(failed(detail)(error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_found_across_piece_boundaries() {
        for before in 0..40 {
            for extra_bytes in 0..10 {
                let file = [
                    "g".repeat(before),
                    "ggml_go".to_owned(),
                    "g".repeat(extra_bytes),
                ]
                .concat();
                for piece in 1..12 {
                    let finds = |text| contains_text(file.as_bytes(), text, piece).unwrap();
                    assert!(finds("ggml_go"), "{file} in pieces of {piece}");
                    assert!(!finds("ggml_got") && !finds("gml_ggo"));
                }
            }
        }
        assert!(!contains_text(io::empty(), "ggml_go", 5).unwrap());
    }

    #[test]
    fn ranges_of_pages_continue_across_words() {
        let words = [(0, 0b1011), (1, 1 << 63), (2, 0b11)];
        assert_eq!(page_ranges(words.into_iter()), [0..=1, 3..=3, 127..=129]);
        assert_eq!(page_ranges([(0, 0)].into_iter()), []);
    }

    /// Two tests that must fail: one with a file that is never read from a disk, and one with a
    /// missing probe.
    #[test]
    #[ignore = "needs root"]
    fn root_failed_source_tests_are_reported() {
        let page_bytes = system::page_bytes().unwrap();
        let path = format!("/dev/shm/tensortop-{}", process::id());
        let mut new = OpenOptions::new();
        let file = new.read(true).write(true).create_new(true).open(&path);
        fs::remove_file(&path).unwrap();
        let file = file.unwrap();
        file.set_len(PAGES * page_bytes).unwrap();
        let (ram, disk, calls) =
            tt_probe::with_programs(LAYOUT, TokenIds::Ignore, 1 << 20, |programs| {
                let (ram, disk) = test_pages(programs, &file, page_bytes).unwrap();
                let compute = [(Probe::Compute, compute as *const ())];
                (ram, disk, traced_events(programs, &compute).unwrap())
            })
            .unwrap();
        for tried in [ram, disk] {
            let reason = tried.unwrap_err().to_string();
            assert!(
                reason.contains("the page cache events contain []"),
                "{reason}"
            );
        }
        assert_eq!(calls, ["call 5 6", "call 5 6", "return -3"]);
        assert!(compare(&calls, &CALLS).is_err());
    }
}
