/*
 * The page cache events of the model files are collected in intervals. Normally every compute call
 * of the engine starts a new one. There are two sets of events: the eBPF programs write to the set
 * of the running interval while user space reads the other one.
 *
 * A program is registered as a writer of its set until it has finished, and a set is only
 * collected once its interval has ended and it has no writers left. So no bit and no event can
 * arrive too late.
 *
 * Both sides access this memory through mmap, because the kernel skips tracepoint programs on a CPU
 * that is executing a map syscall. All fields have 64 bits, so that both sides can use atomic
 * operations.
 */
#pragma once

struct tt_interval_set {
	__u64 writers;    /* programs that are writing to this set right now */
	__u64 ended_ns;   /* end of the interval, set by the side that ended it */
	__u64 padding[6]; /* keeps the two sets in different cache lines */
};

struct tt_intervals {
	/* Twice the number of the running interval, plus 1 once the set of the previous interval has
	 * been collected. An interval can only end while this is odd. Stays 0 until the first files
	 * are traced. */
	__u64 current;
	__u64 missed_events; /* events that could not be recorded */
	/* PID of the traced process in its own PID namespace, and the numbers that identify the
	 * namespace. User space can't determine the PID in the initial namespace if it runs in a
	 * container. */
	__u64 target_pid;
	__u64 pid_ns_device;
	__u64 pid_ns_inode;
	__u64 page_bytes; /* page size, set by user space */
	/* Bytes of the traced files that the target has read with direct I/O. A read that hasn't
	 * ended counts with the size of the request, so this is never too low. */
	__u64 direct_bytes;
	__u64 padding;
	struct tt_interval_set sets[2];
};

/* The engine probes are loaded first. The page cache programs then reuse their map. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_intervals);
} intervals SEC(".maps");

#define READ_ONCE(x) (*(const volatile typeof(x) *)&(x))

static __always_inline struct tt_intervals *get_intervals(void)
{
	__u32 key = 0;

	return bpf_map_lookup_elem(&intervals, &key);
}

/* Atomic add that is ordered with the reads and writes around it. On arm64 only the atomics that
 * return the old value are, and the compiler uses the unordered form if that value is unused. */
static __always_inline void add_ordered(__u64 *counter, __s64 value)
{
	__u64 old = __sync_fetch_and_add(counter, value);

	barrier_var(old);
}

/*
 * Registers the caller as a writer of the running interval. The interval can end between reading
 * "current" and registering, so "current" is read again: either it has changed, or the side that
 * collects the set sees this writer and waits for it.
 */
static __always_inline bool begin_write(struct tt_intervals *state, __u64 *interval)
{
	int i;

	/* An attempt only fails if the interval ends during it. The next interval can't end before a
	 * set has been collected, so a few attempts are plenty. */
	for (i = 0; i < 16; i++) {
		*interval = READ_ONCE(state->current) >> 1;
		add_ordered(&state->sets[*interval & 1].writers, 1);
		if (READ_ONCE(state->current) >> 1 == *interval)
			return true;
		add_ordered(&state->sets[*interval & 1].writers, -1);
	}
	__sync_fetch_and_add(&state->missed_events, 1);
	return false;
}

static __always_inline void end_write(struct tt_intervals *state, __u64 interval)
{
	add_ordered(&state->sets[interval & 1].writers, -1);
}
