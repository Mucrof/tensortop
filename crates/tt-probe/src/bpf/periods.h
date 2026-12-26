/*
 * What happens to the pages of the model files is collected in periods, and each pass of the engine begins a new one. What
 * belongs to a period stands in one of two sets: the running period writes into one while user space takes the other. No bit and
 * no record comes late: a program is counted as a writer of its set until it has finished, and a set is taken only when its
 * period is over and that count is zero.
 *
 * Both sides read and change this through a mapping, because a system call on a map makes the kernel skip the programs for page
 * events. It consists of 64-bit words, so that both can use atomic operations.
 */
#pragma once

struct tt_set {
	__u64 writers;         /* the programs that write into this set at this moment */
	__u64 added;           /* how many pages were added */
	__u64 added_by_others; /* and how many of them by another process than the target */
	__u64 ended_ns;        /* when the period ended. Written by whoever ended it */
	__u64 padding[4];      /* so that processors which write into different sets do not slow each other down */
};

struct tt_periods {
	/* The number of the running period, times two, plus one when the older set has been taken. The taking adds one, and so does
	 * the switch to the next period. As long as nobody takes, it stays 0 and nobody switches. */
	__u64 now;
	__u64 missed; /* events that could not be noted */
	__u64 target; /* the process that is followed */
	__u64 padding[5];
	struct tt_set sets[2];
};

/* The programs on the engine and those for the page cache are loaded one after the other. The second ones are given the map of
 * the first. */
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

/* An addition that keeps its place among the reads and writes around it. On arm64 only the operations that return the old value
 * do, and the compiler takes the other form when nobody looks at that value. */
static __always_inline void add_in_order(__u64 *where, __s64 much)
{
	__u64 before = __sync_fetch_and_add(where, much);

	barrier_var(before);
}

/*
 * Counts the caller as a writer of the running period. The period can end between the look at "now" and the counting. Therefore
 * the second look: either it shows the new number here, or whoever takes the set sees this writer and waits for it.
 */
static __always_inline bool enter(struct tt_periods *p, __u64 *period)
{
	int i;

	/* Between two turns a whole period has to be taken, so a few turns are plenty. */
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
