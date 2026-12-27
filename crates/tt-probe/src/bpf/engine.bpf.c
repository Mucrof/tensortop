/*
 * Probes that report when the engine computes and which experts it uses. With text enabled, they
 * also report the token IDs of each pass.
 *
 * A program may use at most 48 bytes of stack, including the functions it calls. From 64 bytes on,
 * kernels 6.13 to 7.4 give it one stack per CPU instead. If one engine thread then preempts another
 * in the middle of the program, both use the same stack. Events are therefore built directly in the
 * ring buffer. The compiler enforces the limit, see build.rs.
 *
 * There is no PID filter, because each probe is attached to a single process and only runs for its
 * threads.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "event.h"
#include "periods.h"

/* A pass over one token sends two or three events of 88 bytes, including the ring buffer's header,
 * and one of 368 bytes per layer with experts. A pass over 2,048 tokens sends 16 events of 8,304
 * bytes per layer. User space sets the size. */
struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 4 * 1024 * 1024);
} events SEC(".maps");

#define MOST_PIECES 128 /* 16,384 tokens per pass */

/* User space reads these counters through mmap, because the kernel skips tracepoint programs on a
 * CPU that is executing a map syscall. */
__u64 calls = 0; /* compute calls since the probes were attached */
__u64 lost = 0;  /* events dropped because the buffer was full, not counting GET_ROWS */
/* Scheduler resets. The engine resets a scheduler before it overwrites an old graph with a new one.
 * A copied graph is therefore intact if this counter still has the value from the event of its
 * call. */
__u64 resets = 0;

/* GET_ROWS operations, counted on the first compute thread only. */
__u64 look_ups = 0;
__u64 in_call = 0;       /* since the last compute call began */
__u64 others = 0;        /* those that have nothing to do with experts */
__u64 look_ups_lost = 0; /* those with a dropped event */

/* Set before loading: the offsets of some ggml_tensor fields, the amount of unread data at which
 * the reader is woken up, and the amount above which no more row indices are sent. */
const volatile __u32 at_sources = 0, at_ne = 0, at_nb = 0, at_data = 0;
const volatile __u64 wake_bytes = 0, numbers_bytes = 0;
/* Whether to send token IDs. If not, the verifier removes the code that reads them. */
const volatile bool with_text = false;

/* Unused variables that make libbpf-cargo generate the Rust types. */
struct tt_event *event_type_for_rust = 0;
struct tt_numbers *numbers_type_for_rust = 0;
enum tt_room *room_type_for_rust = 0;

static __always_inline struct tt_event *reserve(struct pt_regs *ctx, enum tt_kind kind)
{
	struct tt_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);

	if (!e) {
		__sync_fetch_and_add(&lost, 1);
		return 0;
	}
	e->t_ns = bpf_ktime_get_ns();
	e->call = calls;
	e->sched = 0;
	e->record = 0;
	e->address = 0;
	/* A probe at a function entry is hit before endbr64 and the first push, so this points to
	 * the return address. */
	e->stack = PT_REGS_SP(ctx);
	e->period = 0;
	e->kind = kind;
	e->thread = (__u32)bpf_get_current_pid_tgid();
	e->status = 0;
	e->lost = (__u32)lost;
	e->resets = (__u32)resets;
	e->switched = 0;
	return e;
}

/*
 * Ends the running interval of page events if the set of the previous one has been collected, which
 * an odd "now" indicates. Otherwise this call shares the running interval.
 *
 * If the exchange fails, another compute call or user space has changed "now". That happens at most
 * twice, because the interval after the next one can't start while the caller is registered as a
 * writer.
 */
static __always_inline bool next_period(struct tt_periods *p, __u64 t_ns, __u64 *period)
{
	__u64 now = 0;
	int i;

	for (i = 0; i < 3; i++) {
		now = READ_ONCE(p->now);
		if (!(now & 1))
			break;
		if (__sync_val_compare_and_swap(&p->now, now, now + 1) == now) {
			p->sets[now >> 1 & 1].ended_ns = t_ns;
			*period = (now >> 1) + 1;
			return true;
		}
	}
	*period = now >> 1;
	return false;
}

/* ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_graph_compute_async(sched, graph) */
SEC("uprobe")
int on_compute(struct pt_regs *ctx)
{
	/* Count the call first, so that a dropped event leaves a gap in the call numbers. */
	__u64 call = __sync_fetch_and_add(&calls, 1) + 1, period, first = 0;
	struct tt_periods *p = the_periods();
	bool switched = false, counted;
	struct tt_event *e;
	void *bell;

	/* Register as a writer of the interval that this call may end. Its event is then in the
	 * buffer before that interval is collected. */
	counted = p && enter(p, &period);
	if (counted) {
		/* This is the PID in the initial namespace. User space may run in a PID namespace,
		 * where the engine has a different one. */
		p->target = bpf_get_current_pid_tgid() >> 32;
		switched = next_period(p, bpf_ktime_get_ns(), &first);
	}
	in_call = 0;
	e = reserve(ctx, TT_BEGIN);
	if (e) {
		e->call = call;
		e->sched = PT_REGS_PARM1(ctx);
		e->record = PT_REGS_PARM2(ctx);
		if (bpf_probe_read_user(&e->address, sizeof(e->address), (void *)PT_REGS_SP(ctx)))
			e->address = 0;
		e->period = first;
		e->switched = switched;
		bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	}
	if (counted)
		leave(p, period);
	/*
	 * Wake the reader immediately, because it has to copy the compute graph before the call
	 * ends. This has to be the last step: the reader has a higher priority than normal threads
	 * and can preempt this program at once. If the program were still registered as a writer,
	 * the two would wait for each other.
	 */
	bell = bpf_ringbuf_reserve(&events, 8, 0);
	if (bell)
		bpf_ringbuf_discard(bell, BPF_RB_FORCE_WAKEUP);
	return 0;
}

/* The other events are not urgent. The reader gets to them when the next compute call wakes it. */

/* ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_reset(sched) */
SEC("uprobe")
int on_reset(struct pt_regs *ctx)
{
	struct tt_event *e;

	__sync_fetch_and_add(&resets, 1);
	e = reserve(ctx, TT_RESET);
	if (!e)
		return 0;
	e->sched = PT_REGS_PARM1(ctx);
	bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	return 0;
}

/*
 * A normal uprobe at the return address of a compute call. A uretprobe would replace the return
 * address on the engine's stack. A C++ exception that passes through the function would then
 * terminate the engine, even if the engine catches it further up.
 */
SEC("uprobe")
int on_return(struct pt_regs *ctx)
{
	struct tt_periods *p = the_periods();
	struct tt_event *e;
	__u64 period = 0;
	bool counted;

	counted = p && enter(p, &period);
	e = reserve(ctx, TT_BACK);
	if (e) {
		e->address = PT_REGS_IP(ctx);
		e->status = (__s32)PT_REGS_RC(ctx);
		e->period = period;
		bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	}
	if (counted)
		leave(p, period);
	return 0;
}

/* Data for all events of one GET_ROWS. Its 48 bytes are all the stack that a program may use. */
struct look_up {
	__u64 table;  /* the ggml_tensor whose rows are read */
	__u64 ids;    /* the ggml_tensor with the row indices */
	__u64 data;   /* address of the row indices */
	__u64 stride; /* distance between the indices of two tokens in bytes */
	__u32 n_used;
	__u32 n_tokens;
	__u32 number;
	__u32 lost;
};

struct few {
	struct tt_numbers head;
	__s32 numbers[TT_FEW][TT_USED];
};

struct many {
	struct tt_numbers head;
	__s32 numbers[TT_MANY][TT_USED];
};

/*
 * Reserves an event with row indices. These are the only large events, and during a long prompt
 * they can fill the buffer if the reader is delayed. The last part of the buffer is kept free for
 * the events of compute calls, because a missing call is worse than one with unknown experts.
 */
static __always_inline void *reserve_numbers(__u64 bytes)
{
	if (bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) + bytes > numbers_bytes)
		return 0;
	return bpf_ringbuf_reserve(&events, bytes, 0);
}

/* Fills an event with the row indices of the tokens from `first` on, and sends it. The space after
 * the last token isn't cleared. */
static __always_inline void send(struct tt_numbers *n, __s32 (*numbers)[TT_USED], __u32 most, const struct look_up *l, __u32 first)
{
	struct tt_event *e = &n->event;
	__u32 bytes = l->n_used * sizeof(__s32), i = 0;

	e->t_ns = bpf_ktime_get_ns();
	e->call = calls;
	e->sched = 0;
	e->record = l->ids;
	e->address = 0;
	e->stack = 0;
	e->period = 0;
	e->kind = TT_NUMBERS;
	e->thread = (__u32)bpf_get_current_pid_tgid();
	e->status = 0;
	e->lost = (__u32)lost;
	e->resets = (__u32)resets;
	e->switched = 0;
	n->look_up = l->number;
	n->n_used = l->n_used;
	n->n_tokens = l->n_tokens;
	n->first = first;
	n->unused = 0;
	if (bytes <= sizeof(numbers[0]))
		for (; i < most && first + i < l->n_tokens; i++)
			if (bpf_probe_read_user(numbers[i], bytes, (void *)l->data + (__u64)(first + i) * l->stride))
				break;
	n->tokens = i;
	/* The reader gets to them when the next compute call wakes it. Don't wait for that if a lot
	 * of data is unread. */
	bpf_ringbuf_submit(n, bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) > wake_bytes ? BPF_RB_FORCE_WAKEUP : BPF_RB_NO_WAKEUP);
}

static __noinline int send_few(struct look_up *l)
{
	struct few *few = reserve_numbers(sizeof(*few));

	if (few)
		send(&few->head, few->numbers, TT_FEW, l, 0);
	else
		l->lost++;
	return 0;
}

static long send_many(__u64 piece, struct look_up *l)
{
	__u32 first = (__u32)piece * TT_MANY;
	struct many *many;

	if (first >= l->n_tokens)
		return 1;
	many = reserve_numbers(sizeof(*many));
	if (many)
		send(&many->head, many->numbers, TT_MANY, l, first);
	else
		l->lost++;
	return 0;
}

/*
 * Reads the shape of the row indices from their ggml_tensor. For experts it is [n_used, n_tokens].
 * Token IDs are a vector with one number per token.
 */
static __always_inline bool read_shape(struct look_up *l, bool experts)
{
	__u32 behind = experts ? 8 : 0;

	l->n_used = 1;
	/* Both sizes are far below 2^32, so the lower halves are enough. */
	return !(experts && bpf_probe_read_user(&l->n_used, sizeof(l->n_used), (void *)l->ids + at_ne)) &&
	       !bpf_probe_read_user(&l->n_tokens, sizeof(l->n_tokens), (void *)l->ids + at_ne + behind) &&
	       !bpf_probe_read_user(&l->stride, sizeof(l->stride), (void *)l->ids + at_nb + behind) &&
	       !bpf_probe_read_user(&l->data, sizeof(l->data), (void *)l->ids + at_data);
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_get_rows(params, dst)
 *
 * After selecting the experts of each token, the engine reads their router probabilities with a
 * GET_ROWS, right before it uses the experts. The expert IDs are overwritten two layers later.
 */
SEC("uprobe")
int on_rows(struct pt_regs *ctx)
{
	void *result = (void *)PT_REGS_PARM2(ctx);
	struct look_up l;
	bool experts;

	/* All compute threads run this function. The first field of `params` is the thread index,
	 * and thread 0 is the one that called the compute function.
	 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu-impl.h struct ggml_compute_params */
	if (bpf_probe_read_user(&l.number, sizeof(l.number), (void *)PT_REGS_PARM1(ctx)) || l.number)
		return 0;
	__sync_fetch_and_add(&look_ups, 1);
	l.number = (__u32)__sync_fetch_and_add(&in_call, 1) + 1;
	l.lost = 0;
	/* Router probabilities have one value per row, which identifies the GET_ROWS of the
	 * experts. All others stop here, including the one that reads the token embeddings, so
	 * token IDs are never read unless text is enabled.
	 * ENGINE(llama.cpp b13710): src/llama-graph.cpp build_moe_ffn, "[1, n_expert, n_tokens]" */
	experts = !bpf_probe_read_user(&l.table, sizeof(l.table) + sizeof(l.ids), result + at_sources) &&
		  !bpf_probe_read_user(&l.data, sizeof(l.data), (void *)l.table + at_ne) && l.data == 1;
	if (!experts) {
		__sync_fetch_and_add(&others, 1);
		if (!with_text)
			return 0;
	}
	if (!read_shape(&l, experts))
		l.n_tokens = l.stride = 0; /* user space notices that the event has no tokens */
	if (l.n_tokens <= TT_FEW)
		send_few(&l);
	else
		bpf_loop(MOST_PIECES, send_many, &l, 0);
	if (l.lost)
		__sync_fetch_and_add(&look_ups_lost, 1);
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
