//! Brings the programs into the kernel and puts them on the functions of an engine.
//!
//! Nothing is pinned, and everything hangs on descriptors of this process. So the kernel takes the
//! programs and their probes away when it ends, also when it is killed. There is one exception: a
//! probe that is being taken away at the moment when the process ends stays in the engine.
//! KERNEL(7.0, 7.4): mm/gup.c gives up with a deadly signal, and then kernel/events/uprobes.c
//! uprobe_unregister_nosync leaves the probe where it is

use std::{
    mem::MaybeUninit,
    os::fd::{AsFd, BorrowedFd},
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use libbpf_rs::{
    AsRawLibbpf, Link, MapHandle, PrintLevel, RingBuffer, RingBufferBuilder, UprobeOpts,
    libbpf_sys,
    skel::{OpenSkel, SkelBuilder},
};

use crate::{
    event::{self, Event},
    programs::{EngineSkel, EngineSkelBuilder},
};

/// Why the programs do not run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// Only a privileged user may load them.
    NotAllowed,
    /// The kernel refused something. `log` is all that was said about it, and can have many lines.
    Refused {
        what: &'static str,
        why: String,
        log: String,
    },
    /// This has not come to an end within ten seconds.
    NotFinished(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotAllowed => f.write_str("the kernel lets only root load programs"),
            Error::Refused { what, why, .. } => write!(f, "the kernel refused {what}: {why}"),
            Error::NotFinished(who) => write!(f, "{who} does not come to an end"),
        }
    }
}

impl std::error::Error for Error {}

/// What libbpf says while it works. It has one ear for the whole process.
static SAID: Mutex<String> = Mutex::new(String::new());

fn listen(_: PrintLevel, text: String) {
    if let Ok(mut said) = SAID.lock() {
        said.push_str(&text);
    }
}

pub(crate) fn refused(what: &'static str) -> impl Fn(libbpf_rs::Error) -> Error {
    move |why| {
        let log = SAID
            .lock()
            .map(|mut said| std::mem::take(&mut *said))
            .unwrap_or_default();
        // The kernel gives the same answer to somebody without the right and for a program that breaks
        // its rules. But only in the second case it has looked at the program, and says so.
        let was_read = log.contains("PROG LOAD LOG");
        if why.kind() == libbpf_rs::ErrorKind::PermissionDenied && !was_read {
            return Error::NotAllowed;
        }
        Error::Refused {
            what,
            why: why.to_string(),
            log,
        }
    }
}

/// Where the fields of a tensor record lie in this engine, in bytes from its start.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fields {
    pub sources: u32,
    /// The four sizes, and the four distances from one element of a dimension to the next.
    pub sizes: u32,
    pub strides: u32,
    pub data: u32,
}

/// Whether the numbers of the words are read that go into a pass. They are the text itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Text {
    /// The kernel then loads no instruction that would read them.
    Unread,
    Read,
}

/// One of the programs, by the place where it belongs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Program {
    /// The start of the function that computes a work list.
    Compute,
    /// An address that this function returns to.
    Return,
    /// The start of the function that resets a scheduler.
    Reset,
    /// The start of the function that looks up rows.
    RowLookUp,
}

/// How often something happened since the programs were loaded.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Counts {
    pub compute_calls: u64,
    /// Records that found no room, without those of row look-ups.
    pub lost: u64,
    /// Row look-ups, those of them that choose no experts, and those of which a record found no room.
    pub look_ups: u64,
    pub other_look_ups: u64,
    pub lost_look_ups: u64,
}

/// The programs, loaded and not yet attached.
pub struct Loaded<'a> {
    programs: EngineSkel<'a>,
}

/// Keeps one program where it was put. Dropping it takes the program away again.
pub struct Attached(#[allow(dead_code, reason = "it works by being dropped")] pub(crate) Link);

/// Takes these away, all at the same time. For each one the kernel first waits until none of its
/// programs runs any more, which takes some 40 ms, and only then changes an engine back. When this
/// program is killed before that, a probe stays in the engine.
/// KERNEL(7.0, 7.4): kernel/trace/bpf_trace.c perf_event_detach_bpf_prog
pub fn take_out(probes: impl IntoIterator<Item = Attached>) {
    thread::scope(|scope| {
        for probe in probes {
            // When there is no thread for it, it is taken out here.
            let _ = thread::Builder::new().spawn_scoped(scope, move || drop(probe));
        }
    });
}

/// Loads the programs, does the work with them, and takes them away. `room_bytes` is the size of the
/// buffer in which their records wait: a power of two, and whole pages.
pub fn with<R>(
    fields: Fields,
    text: Text,
    room_bytes: u32,
    work: impl FnOnce(&Loaded<'_>) -> R,
) -> Result<R, Error> {
    libbpf_rs::set_print(Some((PrintLevel::Info, listen)));
    let mut storage = MaybeUninit::uninit();
    let mut open = EngineSkelBuilder::default()
        .open(&mut storage)
        .map_err(refused("the programs"))?;
    open.maps
        .events
        .set_max_entries(room_bytes)
        .map_err(refused("the size of the buffer"))?;
    if let Some(known) = open.maps.rodata_data.as_deref_mut() {
        (known.at_sources, known.at_ne) = (fields.sources, fields.sizes);
        (known.at_nb, known.at_data) = (fields.strides, fields.data);
        known.with_text = text == Text::Read;
        // The rest is room for what arrives until the reader is awake.
        known.wake_bytes = u64::from(room_bytes / 4);
        known.numbers_bytes = u64::from(room_bytes - room_bytes / 16);
    }
    let programs = open.load().map_err(refused("the programs"))?;
    Ok(work(&Loaded { programs }))
}

impl Loaded<'_> {
    /// Puts a program on this place of a file, for one process and all its threads. Where the place
    /// is, and that an instruction begins there, is for the caller to make sure of.
    pub fn attach(
        &self,
        program: Program,
        pid: i32,
        file: &Path,
        offset: usize,
    ) -> Result<Attached, Error> {
        let all = &self.programs.progs;
        let (program, what) = match program {
            Program::Compute => (&all.on_compute, "a probe on the compute function"),
            Program::Return => (&all.on_return, "a probe behind a compute call"),
            Program::Reset => (&all.on_reset, "a probe on the reset of a scheduler"),
            Program::RowLookUp => (&all.on_rows, "a probe on the row look-up"),
        };
        let link = program.attach_uprobe_with_opts(pid, file, offset, UprobeOpts::default());
        link.map(Attached).map_err(refused(what))
    }

    /// The periods of page events, for the programs that are loaded later.
    pub(crate) fn periods(&self) -> Result<MapHandle, Error> {
        MapHandle::try_from(&self.programs.maps.periods).map_err(refused("the periods"))
    }

    /// The buffer with the records. It can go to another thread.
    pub fn events(&self) -> Result<Events, Error> {
        MapHandle::try_from(&self.programs.maps.events)
            .map(Events)
            .map_err(refused("the buffer"))
    }

    /// Reads the counters. They lie in memory that is shared with the kernel, because a system call
    /// for them would make it skip other programs at that moment.
    pub fn counts(&self) -> Counts {
        let Some(all) = self.programs.maps.bss_data.as_deref() else {
            return Counts::default();
        };
        let read = |counter| shared(counter).load(Ordering::Relaxed);
        Counts {
            compute_calls: read(&all.calls),
            lost: read(&all.lost),
            look_ups: read(&all.look_ups),
            other_look_ups: read(&all.others),
            lost_look_ups: read(&all.look_ups_lost),
        }
    }

    /// The counter of resets, for the thread that copies lists.
    pub fn resets(&self) -> Option<Resets<'_>> {
        self.programs
            .maps
            .bss_data
            .as_deref()
            .map(|all| Resets(shared(&all.resets)))
    }
}

/// How many times the engine has reset a scheduler, at this moment.
///
/// It does that before it writes a new list over an old one. So a list that was copied during a
/// call is whole when the counter still has the value that the beginning of the call reported.
#[derive(Clone, Copy)]
pub struct Resets<'a>(&'a AtomicU64);

impl Resets<'_> {
    /// Whether nothing was reset since the counter had this value. What was read from the engine
    /// before this question was read before the answer.
    pub fn still(&self, value: u32) -> bool {
        // The records hold the lower half. It comes round after four thousand million lists.
        self.0.load(Ordering::Acquire) & u64::from(u32::MAX) == u64::from(value)
    }
}

#[allow(unsafe_code, reason = "the kernel changes this memory at any time")]
fn shared(counter: &u64) -> &AtomicU64 {
    let place = std::ptr::from_ref(counter).cast_mut();
    // SAFETY: the place is aligned and stays as long as the reference. The programs change it only
    // with atomic operations, and nobody writes to it here.
    unsafe { AtomicU64::from_ptr(place) }
}

/// The buffer in which the records of the programs wait.
pub struct Events(MapHandle);

impl Events {
    /// Hands every record to `take`, whenever [`Reader::read`] is called.
    pub fn reader<'t>(&self, mut take: impl FnMut(Event<'_>) + 't) -> Result<Reader<'t>, Error> {
        let mut builder = RingBufferBuilder::new();
        let one = move |bytes: &[u8]| {
            if let Some(event) = event::read(bytes) {
                take(event);
            }
            0
        };
        builder
            .add(&self.0, one)
            .map_err(refused("reading the buffer"))?;
        builder
            .build()
            .map(Reader)
            .map_err(refused("reading the buffer"))
    }
}

/// Can be waited for. It wakes when a compute call begins, or when much is waiting.
impl AsFd for Events {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

pub struct Reader<'t>(RingBuffer<'t>);

impl Reader<'_> {
    /// Takes out what is there now, in the order in which it happened.
    pub fn read(&self) -> Result<(), Error> {
        self.0.consume().map_err(refused("reading the buffer"))
    }

    /// How far the buffer has been read, and how far it has been reserved.
    #[allow(unsafe_code, reason = "the library has no other way")]
    pub(crate) fn positions(&self) -> (u64, u64) {
        // SAFETY: the pointer belongs to `self`, and there is one ring in it.
        let ring = unsafe { libbpf_sys::ring_buffer__ring(self.0.as_libbpf_object().as_ptr(), 0) };
        // SAFETY: `ring` stays as long as `self`.
        let read = unsafe { libbpf_sys::ring__consumer_pos(ring) };
        // SAFETY: as above.
        let reserved = unsafe { libbpf_sys::ring__producer_pos(ring) };
        (read, reserved)
    }
}
