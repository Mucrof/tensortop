//! Loads the engine probes and attaches them to the functions of an engine.
//!
//! Nothing is pinned. The programs and probes are tied to file descriptors of this process, so the
//! kernel removes them when it exits, even if it is killed. There is one exception: a probe that is
//! being removed at the moment the process is killed stays in the engine.
//! KERNEL(7.0, 7.4): mm/gup.c gives up if a fatal signal is pending, and kernel/events/uprobes.c
//! uprobe_unregister_nosync then leaves the breakpoint in place

use std::{
    fs, io,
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
    AsRawLibbpf, Link, MapCore, MapHandle, Object, PrintLevel, ProgramInput, RingBuffer,
    RingBufferBuilder, UprobeOpts, libbpf_sys,
    skel::{OpenSkel, SkelBuilder},
};

use crate::{
    event::{self, Event},
    programs::{EngineSkel, EngineSkelBuilder},
    shared::{Shared, Words},
};

/// Why the eBPF programs couldn't be used.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// Only a privileged user may load them.
    PermissionDenied,
    /// The kernel rejected something. `log` contains all messages of libbpf and the verifier and
    /// can have many lines. It is empty if the reason is known.
    Rejected {
        subject: &'static str,
        reason: String,
        log: String,
    },
    /// This didn't finish within ten seconds.
    Timeout(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PermissionDenied => f.write_str("loading eBPF programs requires root"),
            Error::Rejected {
                subject, reason, ..
            } => write!(f, "the kernel rejected {subject}: {reason}"),
            Error::Timeout(subject) => write!(f, "timeout while waiting for {subject}"),
        }
    }
}

impl std::error::Error for Error {}

/// Messages of libbpf. It only supports one callback per process.
static LOG: Mutex<String> = Mutex::new(String::new());

fn collect_log(_: PrintLevel, text: String) {
    if let Ok(mut log) = LOG.lock() {
        log.push_str(&text);
    }
}

pub(crate) fn rejected(subject: &'static str) -> impl Fn(libbpf_rs::Error) -> Error {
    move |error| {
        let log = LOG
            .lock()
            .map(|mut log| std::mem::take(&mut *log))
            .unwrap_or_default();
        // The kernel returns the same error if we lack the privileges and if the verifier rejects a
        // program. Only in the second case libbpf prints a verifier log.
        let was_read = log.contains("PROG LOAD LOG");
        if error.kind() == libbpf_rs::ErrorKind::PermissionDenied && !was_read {
            return Error::PermissionDenied;
        }
        let lockdown = fs::read_to_string("/sys/kernel/security/lockdown").unwrap_or_default();
        let (reason, log) = match known_reason(&log, &lockdown) {
            Some(reason) => (reason.to_owned(), String::new()),
            None => (error.to_string(), log),
        };
        Error::Rejected {
            subject,
            reason,
            log,
        }
    }
}

/// Returns why this system can't run our programs, if the messages of libbpf or the kernel's
/// lockdown mode show that. The error that libbpf returns is only EINVAL, ESRCH or ENOENT.
fn known_reason(log: &str, lockdown: &str) -> Option<&'static str> {
    if log.contains("failed to find valid kernel BTF") {
        return Some("it has no type information (CONFIG_DEBUG_INFO_BTF)");
    }
    // The functions behind `bpf_for` exist since 6.4. libbpf only reports the first function that is
    // missing, and on 6.1 that is another one.
    // KERNEL(6.1, 6.3, 6.4): kernel/bpf/helpers.c BTF_ID_FLAGS
    let lacks = |name| log.contains(&format!("extern (func ksym) '{name}': not found"));
    if lacks("bpf_rcu_read_lock") || lacks("bpf_iter_num_new") {
        return Some("it is too old (this needs Linux 6.4, or 6.10 for --accessed-bits)");
    }
    // Syscall programs can call this function since 6.10.
    // KERNEL(6.9, 6.10): kernel/bpf/helpers.c kfunc_init
    if log.contains("calling kernel function bpf_task_from_pid is not allowed") {
        return Some("it is too old (this needs Linux 6.10)");
    }
    // The file lists all modes, with the active one in brackets. "integrity", which distributions
    // use with Secure Boot, has no effect on us.
    // KERNEL(7.0, 7.4): kernel/bpf/helpers.c bpf_base_func_proto
    if lockdown.contains("[confidentiality]") {
        return Some(
            "its lockdown mode \"confidentiality\" doesn't let eBPF programs read kernel memory",
        );
    }
    // If tracefs is mounted, the kernel lacks this tracepoint.
    let is_mounted = Path::new("/sys/kernel/tracing/events").exists();
    (log.contains("failed to determine tracepoint") && !is_mounted)
        .then_some("tracefs is not mounted at /sys/kernel/tracing")
}

pub(crate) fn map_error(error: io::Error) -> Error {
    rejected("mapping an eBPF map")(error.into())
}

/// Maps the values of an array map into this process.
pub(crate) fn open_map<T: Words>(programs: &Object, name: &str) -> Result<Shared<T>, Error> {
    let map = programs.maps().find(|map| map.name() == name);
    let map = map.ok_or(io::Error::from(io::ErrorKind::NotFound));
    map.and_then(|map| Shared::new(&map)).map_err(map_error)
}

/// Runs one of the syscall programs and returns its result. The kernel doesn't skip other programs
/// while it runs.
pub(crate) fn run_program(
    programs: &Object,
    name: &str,
    arguments: &mut [u8],
) -> Result<i32, Error> {
    let unavailable = || Error::Rejected {
        subject: "a syscall program",
        reason: name.to_owned(),
        log: String::new(),
    };
    let input = ProgramInput {
        context_in: Some(arguments),
        ..ProgramInput::default()
    };
    let program = programs.progs_mut().find(|program| program.name() == name);
    let output = program.ok_or_else(unavailable)?.test_run(input);
    let output = output.map_err(rejected("a syscall program"))?;
    Ok(output.return_value.cast_signed())
}

/// What the eBPF programs have to know about the structs of this engine. Except for the numbers of the
/// operations, these are byte offsets of fields.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct EngineLayout {
    /// `src` in `ggml_tensor`.
    pub sources: u32,
    /// `ne`, the four dimensions, and `nb`, their strides in bytes.
    pub sizes: u32,
    pub strides: u32,
    pub data: u32,
    pub name: u32,
    /// Distance between two structs that were created one after the other in the same `ggml_context`.
    pub tensor_distance: u32,
    /// `op`, and the numbers of `GGML_OP_NONE` and `GGML_OP_MUL_MAT_ID`.
    pub operation: u32,
    pub none: u32,
    pub mul_mat_id: u32,
    /// `nodes` and `n_nodes` in `ggml_cgraph`.
    pub nodes: u32,
    pub n_nodes: u32,
    /// `n_backends` in `ggml_backend_sched`. Only used by [`Probe::Synchronize`].
    pub n_backends: u32,
    /// `backends` in the same struct. If this is `None`, no event has a
    /// [`first_backend`](crate::Scheduler::first_backend).
    pub backends: Option<u32>,
}

/// Whether to read the token IDs of each pass. They reveal the text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TokenIds {
    /// The verifier removes the code that reads them.
    Ignore,
    Read,
}

/// A probe, named after the location where it belongs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Probe {
    /// Entry of the function that computes a graph.
    Compute,
    /// Return address of a function.
    Return,
    /// Entry of the function that resets a scheduler.
    Reset,
    /// Entry of the function that waits for the GPU. The program for its return address is
    /// [`Probe::Return`] as well.
    Synchronize,
    /// Entry of the function that computes a `GET_ROWS`.
    RowLookup,
    /// Entry of the function that computes a graph, or a part of one, on the CPU. It reports the
    /// experts if a GPU has selected them.
    CpuGraph,
    /// Entry of the function that copies a tensor from GPU memory to main memory. The engine calls
    /// it for the expert IDs before it uploads experts.
    Download,
    /// Entry of the function that copies data from main memory to GPU memory, or of another one that
    /// the engine calls after a download of expert IDs from the same function. It reports these
    /// experts.
    Upload,
    /// Entry of the function with which ik_llama.cpp multiplies a part of an expert's matrix.
    ExpertMatrix,
    /// Entry of the function that looks up experts in the expert cache and uploads the missing ones. It
    /// reports which ones were in the cache before.
    SlotMap,
}

/// Where a program finds the value that the stack pointer had at the start of the probed function.
/// The return address and the arguments that aren't in registers are there.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum EntryStack {
    /// It hasn't changed.
    #[default]
    Rsp,
    /// The function has already realigned its stack, and `r10` contains the old value plus 8.
    R10,
}

/// Event counts since the programs were loaded.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct EventCounts {
    pub compute_calls: u64,
    /// Events dropped because the buffer was full, not counting the ones below.
    pub lost: u64,
    /// `GET_ROWS` operations, how many of them have nothing to do with experts, and how many of the
    /// others had a dropped event. The experts that [`Probe::CpuGraph`], [`Probe::Upload`] and
    /// [`Probe::ExpertMatrix`] report are counted here too.
    pub lookups: u64,
    pub other_lookups: u64,
    /// Includes the dropped events of [`Probe::SlotMap`].
    pub lost_lookups: u64,
}

/// The loaded programs, before they are attached.
pub struct Programs<'a> {
    skeleton: EngineSkel<'a>,
}

/// An attached probe. Dropping it detaches the probe.
pub struct AttachedProbe(#[allow(dead_code, reason = "only held for its Drop")] pub(crate) Link);

/// Detaches all these probes in parallel. For each one, the kernel waits about 40 ms until no
/// program is running anymore, and only then restores the engine's code. If this process is killed
/// before that, the breakpoint stays in the engine.
/// KERNEL(7.0, 7.4): kernel/trace/bpf_trace.c perf_event_detach_bpf_prog
pub fn detach_all(probes: impl IntoIterator<Item = AttachedProbe>) {
    thread::scope(|scope| {
        for probe in probes {
            // If no thread can be created, the closure is dropped, which detaches the probe right
            // here.
            let _ = thread::Builder::new().spawn_scoped(scope, move || drop(probe));
        }
    });
}

/// Loads the programs, calls `callback` with them, and unloads them. `room_bytes` is the size of
/// the ring buffer: a power of two and a multiple of the page size.
pub fn with_programs<R>(
    layout: EngineLayout,
    text: TokenIds,
    buffer_bytes: u32,
    callback: impl FnOnce(&Programs<'_>) -> R,
) -> Result<R, Error> {
    libbpf_rs::set_print(Some((PrintLevel::Info, collect_log)));
    let mut storage = MaybeUninit::uninit();
    let mut open = EngineSkelBuilder::default()
        .open(&mut storage)
        .map_err(rejected("the engine probes"))?;
    open.maps
        .events
        .set_max_entries(buffer_bytes)
        .map_err(rejected("the ring buffer size"))?;
    if let Some(constants) = open.maps.rodata_data.as_deref_mut() {
        constants.src_offset = layout.sources;
        constants.ne_offset = layout.sizes;
        constants.nb_offset = layout.strides;
        constants.data_offset = layout.data;
        constants.name_offset = layout.name;
        constants.tensor_distance = layout.tensor_distance;
        constants.op_offset = layout.operation;
        constants.op_none = layout.none;
        constants.op_mul_mat_id = layout.mul_mat_id;
        constants.nodes_offset = layout.nodes;
        constants.n_nodes_offset = layout.n_nodes;
        constants.n_backends_offset = layout.n_backends;
        constants.backends_offset = layout.backends.unwrap_or(0);
        constants.with_text = text == TokenIds::Read;
        // The rest is headroom for events that arrive before the reader wakes up.
        constants.wakeup_bytes = u64::from(buffer_bytes / 4);
        constants.max_lookup_bytes = u64::from(buffer_bytes - buffer_bytes / 16);
    }
    let programs = open.load().map_err(rejected("the engine probes"))?;
    Ok(callback(&Programs { skeleton: programs }))
}

impl Programs<'_> {
    /// Attaches a program at an offset of a file, for one process and all of its threads. The
    /// caller has to make sure that an instruction starts there, and that the arguments of the
    /// function are still in their registers.
    pub fn attach(
        &self,
        program: Probe,
        pid: i32,
        file: &Path,
        offset: usize,
        stack: EntryStack,
    ) -> Result<AttachedProbe, Error> {
        let all = &self.skeleton.progs;
        let (program, what) = match program {
            Probe::Compute => (&all.on_compute, "the probe on the compute function"),
            Probe::Return => (&all.on_return, "the probe on a return address"),
            Probe::Reset => (&all.on_reset, "the probe on the scheduler reset"),
            Probe::Synchronize => (&all.on_synchronize, "the probe on the wait for the GPU"),
            Probe::RowLookup => (&all.on_get_rows, "the probe on GET_ROWS"),
            Probe::CpuGraph => (&all.on_cpu_graph, "the probe on graphs on the CPU"),
            Probe::Download => (&all.on_download, "the probe on copies from the GPU"),
            Probe::Upload => (&all.on_upload, "the probe on copies to the GPU"),
            Probe::ExpertMatrix => (&all.on_expert_matrix, "the probe on the expert matrices"),
            Probe::SlotMap => (&all.on_slot_map, "the probe on the expert cache"),
        };
        let options = UprobeOpts {
            cookie: u64::from(stack == EntryStack::R10),
            ..UprobeOpts::default()
        };
        let link = program.attach_uprobe_with_opts(pid, file, offset, options);
        link.map(AttachedProbe).map_err(rejected(what))
    }

    /// The map with the intervals of page events, for programs that are loaded later.
    pub(crate) fn intervals(&self) -> Result<MapHandle, Error> {
        MapHandle::try_from(&self.skeleton.maps.intervals).map_err(rejected("the interval map"))
    }

    /// The ring buffer. It can be sent to another thread.
    pub fn events(&self) -> Result<EventBuffer, Error> {
        MapHandle::try_from(&self.skeleton.maps.events)
            .map(EventBuffer)
            .map_err(rejected("the ring buffer"))
    }

    /// Reads the counters through mmap, because the kernel skips tracepoint programs on a CPU that
    /// is executing a map syscall.
    pub fn counts(&self) -> EventCounts {
        let Some(all) = self.skeleton.maps.bss_data.as_deref() else {
            return EventCounts::default();
        };
        let read = |counter| as_atomic(counter).load(Ordering::Relaxed);
        EventCounts {
            compute_calls: read(&all.calls),
            lost: read(&all.lost_events),
            lookups: read(&all.lookups),
            other_lookups: read(&all.other_lookups),
            lost_lookups: read(&all.lost_lookups),
        }
    }

    /// The reset counter, for the thread that copies compute graphs.
    pub fn resets(&self) -> Option<ResetCounter<'_>> {
        self.skeleton
            .maps
            .bss_data
            .as_deref()
            .map(|all| ResetCounter(as_atomic(&all.resets)))
    }
}

/// Number of times the engine has reset a scheduler.
///
/// The engine does this before it overwrites an old graph with a new one. A graph that was copied
/// during a call is therefore intact if the counter still has the value from the begin event of
/// that call.
#[derive(Clone, Copy)]
pub struct ResetCounter<'a>(&'a AtomicU64);

impl ResetCounter<'_> {
    /// Returns whether nothing has been reset since the counter had this value. Everything that was
    /// read from the engine before this call was read before the counter.
    pub fn is_unchanged_since(&self, value: u32) -> bool {
        // The events contain the lower 32 bits. They wrap around after four billion graphs.
        self.0.load(Ordering::Acquire) & u64::from(u32::MAX) == u64::from(value)
    }
}

#[allow(unsafe_code, reason = "the kernel can change this memory at any time")]
fn as_atomic(counter: &u64) -> &AtomicU64 {
    let pointer = std::ptr::from_ref(counter).cast_mut();
    // SAFETY: the pointer is aligned and valid as long as the reference. The eBPF programs only
    // change the counter atomically, and user space never writes to it.
    unsafe { AtomicU64::from_ptr(pointer) }
}

/// The ring buffer with the events of the programs.
pub struct EventBuffer(MapHandle);

impl EventBuffer {
    /// Returns a reader that passes every event to `handle_event` when [`EventReader::read`] is
    /// called.
    pub fn reader<'t>(
        &self,
        mut handle_event: impl FnMut(Event<'_>) + 't,
    ) -> Result<EventReader<'t>, Error> {
        let mut builder = RingBufferBuilder::new();
        let one = move |bytes: &[u8]| {
            if let Some(event) = event::read(bytes) {
                handle_event(event);
            }
            0
        };
        builder
            .add(&self.0, one)
            .map_err(rejected("a ring buffer reader"))?;
        builder
            .build()
            .map(EventReader)
            .map_err(rejected("a ring buffer reader"))
    }
}

/// For `poll`. The descriptor becomes readable when a compute call begins or when the buffer fills
/// up.
impl AsFd for EventBuffer {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

pub struct EventReader<'t>(RingBuffer<'t>);

impl EventReader<'_> {
    /// Processes all available events in order.
    pub fn read(&self) -> Result<(), Error> {
        self.0.consume().map_err(rejected("a ring buffer read"))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lockdown_is_only_a_reason_if_it_forbids_reading_kernel_memory() {
        let log = "program of this type cannot use helper bpf_probe_read#4";
        for harmless in [
            "",
            "[none] integrity confidentiality\n",
            "none [integrity] confidentiality\n",
        ] {
            assert_eq!(known_reason(log, harmless), None);
        }
        let reason = known_reason(log, "none integrity [confidentiality]\n").unwrap();
        assert!(reason.contains("lockdown mode"), "{reason}");
    }

    #[test]
    fn old_kernels_are_recognized_by_their_messages() {
        // From Ubuntu's 6.8.0-166 and from mainline 6.1.
        let on_6_8 = "calling kernel function bpf_task_from_pid is not allowed\nprocessed 72 insns";
        let on_6_1 = "libbpf: extern (func ksym) 'bpf_rcu_read_lock': not found in kernel or module \
                      BTFs\n";
        for (log, needed) in [(on_6_8, "needs Linux 6.10"), (on_6_1, "needs Linux 6.4")] {
            let reason = known_reason(log, "[none] integrity confidentiality\n").unwrap();
            assert!(reason.contains(needed), "{reason}");
        }
    }
}
