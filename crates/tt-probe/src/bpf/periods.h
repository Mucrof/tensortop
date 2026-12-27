/*
 * The page cache events of the model files are collected in intervals, which the code calls
 * periods. Normally every compute call of the engine starts a new one. There are two sets of
 * events: the eBPF programs write to the set of the running interval while user space reads the
 * other one.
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

struct tt_set {
	__u64 writers;    /* programs that are writing to this set right now */
	__u64 ended_ns;   /* end of the interval, set by the side that ended it */
	__u64 padding[6]; /* keeps the two sets in different cache lines */
};

struct tt_periods {
	/* Twice the number of the running interval, plus 1 once the set of the previous interval has
	 * been collected. An interval can only end while this is odd. Stays 0 until the first files
	 * are traced. */
	__u64 now;
	__u64 missed; /* events that could not be recorded */
	/* PID of the traced process. User space sets the PID that it knows, and the first compute call
	 * replaces it with the one in the initial PID namespace. */
	__u64 target;
	__u64 padding[5];
	struct tt_set sets[2];
};

/* The engine probes are loaded first. The page cache programs then reuse their map. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_periods);
} periods SEC(".maps");

#define READ_ONCE(x) (*(const volatile typeof(x) *)&(x))

static __always_inline struct tt_periods *the_periods(void)
{
	__u32 only = 0;

	return bpf_map_lookup_elem(&periods, &only);
}

/* Atomic add that is ordered with the reads and writes around it. On arm64 only the atomics that
 * return the old value are, and the compiler uses the unordered form if that value is unused. */
static __always_inline void add_in_order(__u64 *where, __s64 much)
{
	__u64 before = __sync_fetch_and_add(where, much);

	barrier_var(before);
}

/*
 * Registers the caller as a writer of the running interval. The interval can end between reading
 * "now" and registering, so "now" is read again: either it has changed, or the side that collects
 * the set sees this writer and waits for it.
 */
static __always_inline bool enter(struct tt_periods *p, __u64 *period)
{
	int i;

	/* An attempt only fails if the interval ends during it. The next interval can't end before a
	 * set has been collected, so a few attempts are plenty. */
	for (i = 0; i < 16; i++) {
		*period = READ_ONCE(p->now) >> 1;
		add_in_order(&p->sets[*period & 1].writers, 1);
		if (READ_ONCE(p->now) >> 1 == *period)
			return true;
		add_in_order(&p->sets[*period & 1].writers, -1);
	}
	__sync_fetch_and_add(&p->missed, 1);
	return false;
}

static __always_inline void leave(struct tt_periods *p, __u64 period)
{
	add_in_order(&p->sets[period & 1].writers, -1);
}
