//! Loads the engine probes and attaches them to the functions of an engine.
//!
//! Nothing is pinned. The programs and probes are tied to file descriptors of this process, so the
//! kernel removes them when it exits, even if it is killed. There is one exception: a probe that is
//! being removed at the moment the process is killed stays in the engine.
//! KERNEL(7.0, 7.4): mm/gup.c gives up if a fatal signal is pending, and kernel/events/uprobes.c
//! uprobe_unregister_nosync then leaves the breakpoint in place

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

/// Why the eBPF programs couldn't be used.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// Only a privileged user may load them.
    NotAllowed,
    /// The kernel rejected something. `log` contains all messages of libbpf and the verifier and
    /// can have many lines.
    Refused {
        what: &'static str,
        why: String,
        log: String,
    },
    /// This didn't finish within ten seconds.
    NotFinished(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotAllowed => f.write_str("loading eBPF programs requires root"),
            Error::Refused { what, why, .. } => write!(f, "the kernel rejected {what}: {why}"),
            Error::NotFinished(who) => write!(f, "timeout while waiting for {who}"),
        }
    }
}

impl std::error::Error for Error {}

/// Messages of libbpf. It only supports one callback per process.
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
        // The kernel returns the same error if we lack the privileges and if the verifier rejects a
        // program. Only in the second case libbpf prints a verifier log.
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

/// Byte offsets of the fields of `ggml_tensor` in this engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fields {
    pub sources: u32,
    /// `ne`, the four dimensions, and `nb`, their strides in bytes.
    pub sizes: u32,
    pub strides: u32,
    pub data: u32,
}

/// Whether to read the token IDs of each pass. They reveal the text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Text {
    /// The verifier removes the code that reads them.
    Unread,
    Read,
}

/// A probe, named after the location where it belongs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Program {
    /// Entry of the function that computes a graph.
    Compute,
    /// Return address of that function.
    Return,
    /// Entry of the function that resets a scheduler.
    Reset,
    /// Entry of the function that computes a `GET_ROWS`.
    RowLookUp,
}

/// Event counts since the programs were loaded.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Counts {
    pub compute_calls: u64,
    /// Events dropped because the buffer was full, not counting `GET_ROWS`.
    pub lost: u64,
    /// `GET_ROWS` operations, how many of them have nothing to do with experts, and how many had a
    /// dropped event.
    pub look_ups: u64,
    pub other_look_ups: u64,
    pub lost_look_ups: u64,
}

/// The loaded programs, before they are attached.
pub struct Loaded<'a> {
    programs: EngineSkel<'a>,
}

/// An attached probe. Dropping it detaches the probe.
pub struct Attached(#[allow(dead_code, reason = "only held for its Drop")] pub(crate) Link);

/// Detaches all these probes in parallel. For each one, the kernel waits about 40 ms until no
/// program is running any more, and only then restores the engine's code. If this process is killed
/// before that, the breakpoint stays in the engine.
/// KERNEL(7.0, 7.4): kernel/trace/bpf_trace.c perf_event_detach_bpf_prog
pub fn take_out(probes: impl IntoIterator<Item = Attached>) {
    thread::scope(|scope| {
        for probe in probes {
            // If no thread can be created, the closure is dropped, which detaches the probe right
            // here.
            let _ = thread::Builder::new().spawn_scoped(scope, move || drop(probe));
        }
    });
}

/// Loads the programs, calls `work` with them, and unloads them. `room_bytes` is the size of the
/// ring buffer: a power of two and a multiple of the page size.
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
        .map_err(refused("the engine probes"))?;
    open.maps
        .events
        .set_max_entries(room_bytes)
        .map_err(refused("the ring buffer size"))?;
    if let Some(known) = open.maps.rodata_data.as_deref_mut() {
        (known.at_sources, known.at_ne) = (fields.sources, fields.sizes);
        (known.at_nb, known.at_data) = (fields.strides, fields.data);
        known.with_text = text == Text::Read;
        // The rest is headroom for events that arrive before the reader wakes up.
        known.wake_bytes = u64::from(room_bytes / 4);
        known.numbers_bytes = u64::from(room_bytes - room_bytes / 16);
    }
    let programs = open.load().map_err(refused("the engine probes"))?;
    Ok(work(&Loaded { programs }))
}

impl Loaded<'_> {
    /// Attaches a program at an offset of a file, for one process and all of its threads. The
    /// caller has to make sure that an instruction starts there.
    pub fn attach(
        &self,
        program: Program,
        pid: i32,
        file: &Path,
        offset: usize,
    ) -> Result<Attached, Error> {
        let all = &self.programs.progs;
        let (program, what) = match program {
            Program::Compute => (&all.on_compute, "the probe on the compute function"),
            Program::Return => (&all.on_return, "the probe on its return address"),
            Program::Reset => (&all.on_reset, "the probe on the scheduler reset"),
            Program::RowLookUp => (&all.on_rows, "the probe on GET_ROWS"),
        };
        let link = program.attach_uprobe_with_opts(pid, file, offset, UprobeOpts::default());
        link.map(Attached).map_err(refused(what))
    }

    /// The map with the intervals of page events, for programs that are loaded later.
    pub(crate) fn periods(&self) -> Result<MapHandle, Error> {
        MapHandle::try_from(&self.programs.maps.periods).map_err(refused("the interval map"))
    }

    /// The ring buffer. It can be sent to another thread.
    pub fn events(&self) -> Result<Events, Error> {
        MapHandle::try_from(&self.programs.maps.events)
            .map(Events)
            .map_err(refused("the ring buffer"))
    }

    /// Reads the counters through mmap, because the kernel skips tracepoint programs on a CPU that
    /// is executing a map syscall.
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

    /// The reset counter, for the thread that copies compute graphs.
    pub fn resets(&self) -> Option<Resets<'_>> {
        self.programs
            .maps
            .bss_data
            .as_deref()
            .map(|all| Resets(shared(&all.resets)))
    }
}

/// Number of times the engine has reset a scheduler.
///
/// The engine does this before it overwrites an old graph with a new one. A graph that was copied
/// during a call is therefore intact if the counter still has the value from the begin event of
/// that call.
#[derive(Clone, Copy)]
pub struct Resets<'a>(&'a AtomicU64);

impl Resets<'_> {
    /// Returns whether nothing has been reset since the counter had this value. Everything that was
    /// read from the engine before this call was read before the counter.
    pub fn still(&self, value: u32) -> bool {
        // The events contain the lower 32 bits. They wrap around after four billion graphs.
        self.0.load(Ordering::Acquire) & u64::from(u32::MAX) == u64::from(value)
    }
}

#[allow(unsafe_code, reason = "the kernel can change this memory at any time")]
fn shared(counter: &u64) -> &AtomicU64 {
    let place = std::ptr::from_ref(counter).cast_mut();
    // SAFETY: the pointer is aligned and valid as long as the reference. The eBPF programs only
    // change the counter atomically, and user space never writes to it.
    unsafe { AtomicU64::from_ptr(place) }
}

/// The ring buffer with the events of the programs.
pub struct Events(MapHandle);

impl Events {
    /// Returns a reader that passes every event to `take` when [`Reader::read`] is called.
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
            .map_err(refused("a ring buffer reader"))?;
        builder
            .build()
            .map(Reader)
            .map_err(refused("a ring buffer reader"))
    }
}

/// For `poll`. The descriptor becomes readable when a compute call begins or when the buffer fills
/// up.
impl AsFd for Events {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

pub struct Reader<'t>(RingBuffer<'t>);

impl Reader<'_> {
    /// Processes all available events in order.
    pub fn read(&self) -> Result<(), Error> {
        self.0.consume().map_err(refused("a ring buffer read"))
    }

    /// Returns how far the buffer has been read, and how far space has been reserved in it.
    #[allow(unsafe_code, reason = "libbpf-rs has no safe API for this")]
    pub(crate) fn positions(&self) -> (u64, u64) {
        // SAFETY: the pointer belongs to `self`, and the ring buffer manager has exactly one ring.
        let ring = unsafe { libbpf_sys::ring_buffer__ring(self.0.as_libbpf_object().as_ptr(), 0) };
        // SAFETY: `ring` is valid as long as `self`.
        let read = unsafe { libbpf_sys::ring__consumer_pos(ring) };
        // SAFETY: as above.
        let reserved = unsafe { libbpf_sys::ring__producer_pos(ring) };
        (read, reserved)
    }
}
