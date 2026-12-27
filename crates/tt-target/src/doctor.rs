//! What can be found out before anything is followed: which engines run here, and what this machine
//! lets us see of an engine.

use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    env,
    fs::{self, File, OpenOptions},
    hint::black_box,
    io::{self, Read},
    mem::offset_of,
    os::unix::{
        fs::{FileExt, MetadataExt},
        process::parent_id,
    },
    path::PathBuf,
    process,
    sync::atomic::AtomicBool,
    time::Duration,
};

use tt_probe::{Fields, Loaded, MappedFile, Pages, Program, Text, What};
use tt_session::{Reason, Source};

use crate::{
    Error,
    ask::{Answer, Asker, Question},
    engine::{COMPUTE, is_closed},
    files::{Files, OnDisk},
    find::Found,
    memory::{Address, Mappings, Process},
    place::{self, Place},
    system::{self, Mapped, now_ns},
};

/// An engine that runs.
pub struct Running {
    pub pid: u32,
    pub program: String,
    /// The names of its models, and their sizes in bytes.
    pub models: Vec<(String, u64)>,
    /// None when it can be followed.
    pub why_not: Option<Error>,
}

/// Whether we run as root. In a container root can lack the rights that make the difference.
/// KERNEL(7.0, 7.4): fs/proc/base.c task_dump_owner
pub fn is_root() -> bool {
    fs::metadata("/proc/self").is_ok_and(|own| own.uid() == 0)
}

/// The engines among these processes. An engine of another user is among them only when we are root.
pub fn engines(found: &[Found]) -> Vec<Running> {
    found.iter().filter_map(running).collect()
}

/// None when no engine runs in this process, or when nobody can tell from here.
fn running(found: &Found) -> Option<Running> {
    let (models, why_not) = match &found.engine {
        Ok(engine) => (names(&engine.files), None),
        Err(Error::NoEngine | Error::Gone | Error::FirstThreadEnded | Error::System(_)) => {
            return None;
        }
        Err(why) => {
            let process = Process(i32::try_from(found.pid).ok()?);
            let maps = process.mappings().ok()?;
            let mut files = Files::new(process, &[]).ok()?;
            files.look(&maps);
            // Its memory has not been looked at then. Most processes are no engine, and to read all the
            // libraries of one without a model would take long.
            let may_be = |path: &str| !files.found.is_empty() || is_called_like_an_engine(path);
            if *why == Error::NeedsRoot && !runs_an_engine(process, &maps, may_be) {
                return None;
            }
            (names(&files), Some(why.clone()))
        }
    };
    Some(Running {
        pid: found.pid,
        program: found.program.clone(),
        models,
        why_not,
    })
}

fn names(files: &Files) -> Vec<(String, u64)> {
    let name = |of: &OnDisk| (of.model.name().to_owned(), of.model.size_bytes());
    files.found.iter().map(name).collect()
}

/// The library that schedules the work, and the programs that have it built in, are named after ggml
/// or llama.cpp in most engines.
fn is_called_like_an_engine(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    ["ggml", "llama"].iter().any(|part| name.contains(part))
}

/// Whether one of the libraries of this process, or its program, names the function that every pass
/// goes through. Their files can be read without root, and the memory cannot. `may_be` says of which
/// ones that is worth the time.
fn runs_an_engine(process: Process, maps: &Mappings, may_be: impl Fn(&str) -> bool) -> bool {
    let mut seen = HashSet::new();
    let code = maps.iter().filter(|m| m.executable && m.file.is_some());
    code.filter(|m| may_be(&m.path) && seen.insert(&m.path))
        .any(|m| {
            let path = process.file("root").join(m.path.trim_start_matches('/'));
            system::open_file(&path)
                .is_ok_and(|file| holds(file, COMPUTE, 1 << 20).unwrap_or(false))
        })
}

/// Whether this text stands somewhere in a file, of which so many bytes are read at once.
fn holds(mut file: impl Read, text: &str, piece_bytes: u64) -> io::Result<bool> {
    let mut bytes = Vec::new();
    loop {
        // The end of the piece before can be the beginning of the text.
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

/// What came of trying one thing.
type Tried = Result<(), Error>;

/// What came of trying the sources.
pub struct Trials {
    /// How the kernel names itself.
    pub kernel: String,
    pub sources: [(Source, Tried); 5],
    /// Everything that was said when the kernel refused something. Can have many lines.
    pub said: String,
}

/// Tries every source on this process, which plays the engine for that. It has functions with the
/// engine's arguments, and a file in the place of a model. So the right answers are known.
pub fn trials() -> Trials {
    let results = may_look().and_then(|()| {
        let tried = tt_probe::with(FIELDS, Text::Unread, 1 << 20, |programs| {
            let both = own_file().and_then(|(file, bytes)| pages(programs, &file, bytes));
            let (ram, disk) = both.unwrap_or_else(|why| (Err(why.clone()), Err(why)));
            [tensors(programs), experts(programs), ram, disk]
        });
        let [tensors, experts, ram, disk] = tried?;
        // For the kernel, the programs that also read the words are others.
        let text = tt_probe::with(FIELDS, Text::Read, 1 << 20, text);
        let text = text.unwrap_or_else(|why| Err(why.into()));
        Ok([tensors, experts, ram, disk, text])
    });
    let [tensors, experts, ram, disk, text] =
        results.unwrap_or_else(|why| [(); 5].map(|()| Err(why.clone())));
    let sources = [
        (Source::Tensors, tensors),
        (Source::Experts, experts),
        (Source::Ram, ram),
        (Source::Disk, disk),
        (Source::Text, text),
    ];
    let mut said = String::new();
    for (_, result) in &sources {
        if let Err(Error::Kernel(tt_probe::Error::Refused { log, .. })) = result
            && !said.contains(log.as_str())
        {
            said.push_str(log);
        }
    }
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    Trials {
        kernel: kernel.trim_end().to_owned(),
        sources,
        said,
    }
}

fn own() -> Process {
    Process(i32::try_from(process::id()).unwrap_or_default())
}

/// The memory of an engine has to be read. The process that has started us will do for a trial.
fn may_look() -> Tried {
    let parent = Process(i32::try_from(parent_id()).unwrap_or_default());
    if is_closed(parent) {
        Err(Error::NeedsRoot)
    } else {
        Ok(())
    }
}

fn failed(what: &str) -> impl Fn(io::Error) -> Error {
    move |why| Error::System(format!("{what}: {why}"))
}

/// As much of a tensor record as the programs read.
#[repr(C)]
#[derive(Default)]
struct Record {
    sources: [u64; 2],
    sizes: [u64; 4],
    strides: [u64; 4],
    data: u64,
}

const FIELDS: Fields = Fields {
    sources: 0,
    sizes: 16,
    strides: 48,
    data: 80,
};
const _: () = assert!(
    offset_of!(Record, sources) == 0
        && offset_of!(Record, sizes) == 16
        && offset_of!(Record, strides) == 48
        && offset_of!(Record, data) == 80
);

impl Record {
    fn address(&self) -> u64 {
        address(self)
    }
}

/// The compiler does not know that somebody reads what lies there, and could leave it out.
fn address<T>(of: &T) -> u64 {
    let of = std::ptr::from_ref(black_box(of));
    of.addr().try_into().unwrap_or(0)
}

/// The three functions of the engine that carry probes. Each does something else, because the
/// compiler makes one function of several that are the same. Their arguments go through
/// `black_box`, or it may call a copy of a function that is made for these values and has no probe.
#[inline(never)]
extern "C" fn look_up_rows(thread: &i32, result: &Record) -> u64 {
    black_box(result.address() + u64::from(thread.unsigned_abs()))
}

#[inline(never)]
extern "C" fn reset(scheduler: u64) -> u64 {
    black_box(scheduler ^ 1)
}

#[inline(never)]
extern "C" fn compute(scheduler: u64, list: u64, results: &[Record; 2]) -> i32 {
    let looked_up = |result| look_up_rows(black_box(&0), black_box(result));
    black_box(
        results
            .iter()
            .map(looked_up)
            .fold(scheduler + list, u64::wrapping_add),
    );
    -3
}

/// A pass of an engine over two words. For the last one of them it has chosen two experts of 64.
#[inline(never)]
fn pass() {
    let table = |values| Record {
        sizes: [values, 64, 1, 1],
        ..Record::default()
    };
    let numbers = |numbers: &[i32; 2]| Record {
        sizes: [2, 1, 1, 1],
        strides: [4, 8, 8, 8],
        data: address(numbers),
        ..Record::default()
    };
    let result = |table: &Record, numbers: &Record| Record {
        sources: [table.address(), numbers.address()],
        ..Record::default()
    };
    let (words, experts) = ([3, 60], [41, 7]);
    let (of_words, of_experts) = (numbers(&words), numbers(&experts));
    // Only the table from which experts are chosen has one value in each row.
    let (eight_values, one_value) = (table(8), table(1));
    let results = [
        result(&eight_values, &of_words),
        result(&one_value, &of_experts),
    ];
    let (scheduler, list) = black_box((5, 6));
    black_box(reset(scheduler));
    black_box(compute(scheduler, list, black_box(&results)));
}

/// What the programs report of two passes when they stand on these functions. The end of a call can
/// be seen from the second pass on, as in an engine.
fn reports(programs: &Loaded<'_>, on: &[(Program, *const ())]) -> Result<Vec<String>, Error> {
    let maps = own().mappings().map_err(failed("our own memory"))?;
    let attach = |program, place: Result<Place, String>| {
        let place = place.map_err(Error::NoPlace)?;
        programs
            .attach(program, own().0, &place.file, place.offset)
            .map_err(Error::from)
    };
    let (seen, returns_to) = (RefCell::new(Vec::new()), Cell::new(None));
    let events = programs.events()?;
    let reader = events.reader(|event| {
        seen.borrow_mut().push(match event.what {
            What::Begin {
                scheduler,
                list,
                returns_to: address,
                ..
            } => {
                returns_to.set(Some(Address(address)));
                format!("call {scheduler} {list}")
            }
            What::Back { status, .. } => format!("back {status}"),
            What::Reset { scheduler } => format!("reset {scheduler}"),
            What::LookUp(numbers) => {
                let numbers: Vec<Vec<i32>> = numbers.of_tokens().map(Iterator::collect).collect();
                format!("numbers {numbers:?}")
            }
        });
    })?;
    let mut attached = Vec::new();
    for (program, function) in on {
        let address = Address(function.addr().try_into().unwrap_or(0));
        attached.push(attach(*program, place::of_function(own(), &maps, address))?);
    }
    pass();
    reader.read()?;
    if let Some(address) = returns_to.get() {
        let place = place::of_return(own(), &maps, address);
        attached.push(attach(Program::Return, place)?);
    }
    pass();
    reader.read()?;
    drop(reader);
    Ok(seen.into_inner())
}

fn compare(came: &[String], expected: &[&str]) -> Tried {
    if came == expected {
        return Ok(());
    }
    Err(Error::System(format!(
        "the probes report {came:?} and not {expected:?}"
    )))
}

const LOOK_UPS: [(Program, *const ()); 1] = [(Program::RowLookUp, look_up_rows as *const ())];

/// The first call goes back unseen, because its return address is only known then.
const CALLS: [&str; 5] = ["reset 5", "call 5 6", "reset 5", "call 5 6", "back -3"];

fn tensors(programs: &Loaded<'_>) -> Tried {
    let on = [
        (Program::Reset, reset as *const ()),
        (Program::Compute, compute as *const ()),
    ];
    compare(&reports(programs, &on)?, &CALLS)
}

fn experts(programs: &Loaded<'_>) -> Tried {
    compare(&reports(programs, &LOOK_UPS)?, &["numbers [[41, 7]]"; 2])
}

fn text(programs: &Loaded<'_>) -> Tried {
    let of_a_pass = ["numbers [[3], [60]]", "numbers [[41, 7]]"];
    compare(
        &reports(programs, &LOOK_UPS)?,
        &[of_a_pass, of_a_pass].concat(),
    )
}

/// So many pages has the file of the trial, one block of a question, and this one of them is read.
const PAGES: u64 = Pages::IN_BLOCK;
const PAGE: u64 = PAGES / 2 + 7;

/// What is in RAM, and what is read from the disk, tried with this file. The kernel tells both in
/// events, and it answers when it is asked. The two have to agree.
fn pages(programs: &Loaded<'_>, file: &File, page_bytes: u64) -> Result<(Tried, Tried), Error> {
    let bytes = usize::try_from(PAGES * page_bytes).unwrap_or(usize::MAX);
    let mapped = Mapped::new(file, bytes).map_err(failed("a file to try it with"))?;
    let files = [MappedFile {
        address: mapped.address().0,
        pages: PAGES,
    }];
    let pages = programs.pages(own().0)?;
    pages.follow(&files)?;
    // Whether events were lost has to be known as well.
    pages.missed()?;
    file.read_exact_at(&mut [0; 1], PAGE * page_bytes)
        .map_err(failed("a file to try it with"))?;
    pages.end_period(now_ns());
    let events = programs.events()?;
    let taken = events.reader(|_| ())?.take_period(&pages)?;
    let taken = taken.unwrap_or_default();
    let words = taken.files.iter().flat_map(|file| &file.words);
    let told = numbers(words.map(|word| (word.at, word.read)));

    let asker = Asker {
        process: own(),
        pages: &pages,
        page_bytes,
        leaving: &AtomicBool::new(false),
    };
    let ram = match asker.answer(&Question::Pages {
        blocks: vec![(0, 0)],
        after: Duration::ZERO,
        settle: true,
    }) {
        Some(Answer::Pages(blocks)) => {
            let seen = || {
                blocks
                    .iter()
                    .flat_map(|(_, words)| words.iter().enumerate())
            };
            let of_mincore = numbers(seen().map(|(at, word)| (at, word.ram)));
            let in_table = numbers(seen().map(|(at, word)| (at, word.present)));
            if told.contains(&PAGE) && told == of_mincore && told == in_table {
                memory(&asker, page_bytes)
            } else {
                Err(Error::System(format!(
                    "page {PAGE} of a file was read, and the kernel's events name {told:?}, \
                     mincore {of_mincore:?} and its table of pages {in_table:?}"
                )))
            }
        }
        Some(Answer::Unknown(Reason::KernelLacks(what))) => {
            Err(Error::System(format!("this kernel has no {what}")))
        }
        _ => Err(no_answer("the pages of a file")),
    };
    let disk = if told.contains(&PAGE) {
        Ok(())
    } else {
        Err(Error::System(format!(
            "page {PAGE} of a file was read, and the kernel's events name {told:?}"
        )))
    };
    Ok((ram, disk))
}

fn no_answer(about: &str) -> Error {
    Error::System(format!("the kernel gives no right answer about {about}"))
}

/// The numbers of the pages of which a bit is set, 64 in each word.
fn numbers(words: impl Iterator<Item = (usize, u64)>) -> Vec<u64> {
    let pages = words.flat_map(|(at, bits)| {
        let first = 64 * u64::try_from(at).unwrap_or(0);
        (0..64)
            .filter(move |i| bits >> i & 1 == 1)
            .map(move |i| first + i)
    });
    pages.collect()
}

/// Ordinary memory, where an engine keeps its copies of the weights.
fn memory(asker: &Asker<'_>, page_bytes: u64) -> Tried {
    let written = vec![1_u8; usize::try_from(3 * page_bytes).unwrap_or(0)];
    let start = Address(written.as_ptr().addr().try_into().unwrap_or(0));
    let pieces = vec![(start, 3 * page_bytes)];
    let answer = asker.answer(&Question::Copies { round: 0, pieces });
    black_box(written);
    match answer {
        Some(Answer::Copies {
            in_ram: Some(in_ram),
            ..
        }) if in_ram == [[(0, 3 * page_bytes)]] => Ok(()),
        _ => Err(no_answer("the memory of a process")),
    }
}

/// A file that lies on a disk and has no name, so that nothing is left of it, and the size of a page.
/// The file is one hole: nothing was written, and no byte of it is in RAM.
fn own_file() -> Result<(File, u64), Error> {
    let page_bytes = system::page_bytes()
        .ok_or_else(|| Error::System("the size of a page is not known".to_owned()))?;
    let mut why = io::Error::other("no directory for it lies on a disk");
    for place in [
        PathBuf::from("/var/tmp"),
        env::temp_dir(),
        PathBuf::from("."),
    ] {
        let path = place.join(format!("tensortop-{}", process::id()));
        let mut new = OpenOptions::new();
        let file = new.read(true).write(true).create_new(true).open(&path);
        let file = file.and_then(|file| {
            fs::remove_file(&path)?;
            file.set_len(PAGES * page_bytes)?;
            // Not every file system can map a file.
            Mapped::new(&file, 1)?;
            Ok(file)
        });
        match file {
            Ok(file) if !system::lies_in_memory(&file) => return Ok((file, page_bytes)),
            Ok(_) => {}
            Err(other) => why = other,
        }
    }
    Err(failed("a file to try it with")(why))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_found_wherever_it_stands_in_a_file() {
        for before in 0..40 {
            for behind in 0..10 {
                let file = ["g".repeat(before), "ggml_go".to_owned(), "g".repeat(behind)].concat();
                for piece in 1..12 {
                    let held = |text| holds(file.as_bytes(), text, piece).unwrap();
                    assert!(held("ggml_go"), "{file} in pieces of {piece}");
                    assert!(!held("ggml_got") && !held("gml_ggo"));
                }
            }
        }
        assert!(!holds(io::empty(), "ggml_go", 5).unwrap());
    }

    /// Two trials that have to go wrong: with a file that never comes from a disk, and with one probe
    /// less than there should be.
    #[test]
    #[ignore = "needs root"]
    fn root_a_trial_that_goes_wrong_says_so() {
        let page_bytes = system::page_bytes().unwrap();
        let path = format!("/dev/shm/tensortop-{}", process::id());
        let mut new = OpenOptions::new();
        let file = new.read(true).write(true).create_new(true).open(&path);
        fs::remove_file(&path).unwrap();
        let file = file.unwrap();
        file.set_len(PAGES * page_bytes).unwrap();
        let (ram, disk, calls) = tt_probe::with(FIELDS, Text::Unread, 1 << 20, |programs| {
            let (ram, disk) = pages(programs, &file, page_bytes).unwrap();
            let compute = [(Program::Compute, compute as *const ())];
            (ram, disk, reports(programs, &compute).unwrap())
        })
        .unwrap();
        for tried in [ram, disk] {
            let why = tried.unwrap_err().to_string();
            assert!(why.contains("the kernel's events name []"), "{why}");
        }
        assert_eq!(calls, ["call 5 6", "call 5 6", "back -3"]);
        assert!(compare(&calls, &CALLS).is_err());
    }
}
