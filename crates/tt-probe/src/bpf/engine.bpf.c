/*
 * Small programs that report when the engine computes, and which experts it uses. When somebody asks for it, they report too which
 * words go in.
 *
 * They sit on functions of the engine, so each of them, and whatever it calls, uses at most 48 bytes of stack. A deeper one
 * gets one stack per processor on kernels 6.13 to 7.4, and two threads of the engine can be in it at once. A record is
 * therefore reserved in the ring buffer and filled there. The compiler refuses a deeper function, see build.rs.
 *
 * Nobody filters here: every probe is attached for one process, and the kernel runs the program for its threads only.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "event.h"
#include "periods.h"

/* A pass that writes one token sends two or three records of 88 bytes, header included, and one of 368 for each layer with
 * experts. A pass over 2,048 tokens sends 16 of 8,304 bytes for each. User space sets the size. */
struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 4 * 1024 * 1024);
} events SEC(".maps");

#define MOST_PIECES 128 /* 16,384 tokens in one pass */

/* User space reads these through a mapping: a system call on a map makes the kernel skip tracepoint programs. */
__u64 calls = 0; /* compute calls that have begun since the probes were set */
__u64 lost = 0;  /* records that found no room */
/* How many times a scheduler has been reset. The engine does that before it writes a new list over an old one. So a list that
 * was copied is whole when this number is still the one that the record of its call has. */
__u64 resets = 0;

/* The same for the row look-ups that the first compute thread begins. */
__u64 look_ups = 0;
__u64 in_call = 0;       /* those since the last compute call began */
__u64 others = 0;        /* those that choose no experts */
__u64 look_ups_lost = 0; /* those of which a record found no room */

/* Set before the programs are loaded: where the fields of a tensor record lie, how many bytes may wait before the reader is
 * woken, and how many before no numbers are sent any more. */
const volatile __u32 at_sources = 0, at_ne = 0, at_nb = 0, at_data = 0;
const volatile __u64 wake_bytes = 0, numbers_bytes = 0;
/* Whether somebody has asked for the text. Otherwise the kernel's checker throws away what would read it. */
const volatile bool with_text = false;

/* Make the generator write the Rust types. */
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
	/* Neither endbr64 nor the push behind it has moved the stack pointer when a probe on an entry is hit. */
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
 * Ends the running period of page events, unless the older set has not been taken yet: then this call shares the period. An odd
 * number says that it has. When the exchange fails, somebody else has changed the number. That happens twice at most, because the
 * period after the next cannot begin while the caller is counted as a writer.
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
	/* Counted first, so that a record that finds no room leaves a gap in the numbers. */
	__u64 call = __sync_fetch_and_add(&calls, 1) + 1, period, first = 0;
	struct tt_periods *p = the_periods();
	bool switched = false, counted;
	struct tt_event *e;
	void *bell;

	/* Counted in the period that this call may end. So its record is there before that period is taken. */
	counted = p && enter(p, &period);
	if (counted) {
		/* User space can live among other process numbers, where the engine has another one. This is the kernel's own. */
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
	 * The copy of the work list has to end before the call does: wake the reader now, whatever else is waiting. This comes last. The
	 * reader goes before all ordinary threads and can take this processor at once, and were this program still counted as a writer,
	 * the two would wait for each other.
	 */
	bell = bpf_ringbuf_reserve(&events, 8, 0);
	if (bell)
		bpf_ringbuf_discard(bell, BPF_RB_FORCE_WAKEUP);
	return 0;
}

/* The other records are not urgent. They are read when the next compute call begins. */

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
 * An ordinary probe on the instruction that a compute call returns to. A return probe would replace the return address on the
 * engine's stack, and an error that the engine throws through the function, and catches further up, would then end it.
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

/* What the pieces of one row look-up have in common. This is all the stack that a program may use. */
struct look_up {
	__u64 table;  /* what is looked up in */
	__u64 ids;    /* the tensor record that holds the numbers */
	__u64 data;   /* the numbers */
	__u64 stride; /* bytes from the numbers of one token to those of the next */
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
 * Room for one record with numbers. They are the only large records, and a long prompt can fill the buffer with them while the
 * reader is held up. The end of the buffer is left to the calls, because a call that nobody has seen is worse than one whose
 * experts are not known.
 */
static __always_inline void *reserve_numbers(__u64 bytes)
{
	if (bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) + bytes > numbers_bytes)
		return 0;
	return bpf_ringbuf_reserve(&events, bytes, 0);
}

/* Fills one record with the numbers from token `first` on, and sends it. The room behind the last token stays as it was. */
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
	/* They are read when the next compute call begins, or when there are many. */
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
 * What stands in the record of the numbers. For experts it has a column for each token. The words of the text stand in one column,
 * so there each token has one number.
 */
static __always_inline bool read_shape(struct look_up *l, bool experts)
{
	__u32 behind = experts ? 8 : 0;

	l->n_used = 1;
	/* The numbers of experts and tokens are far below 2^32, so the lower halves are enough. */
	return !(experts && bpf_probe_read_user(&l->n_used, sizeof(l->n_used), (void *)l->ids + at_ne)) &&
	       !bpf_probe_read_user(&l->n_tokens, sizeof(l->n_tokens), (void *)l->ids + at_ne + behind) &&
	       !bpf_probe_read_user(&l->stride, sizeof(l->stride), (void *)l->ids + at_nb + behind) &&
	       !bpf_probe_read_user(&l->data, sizeof(l->data), (void *)l->ids + at_data);
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_get_rows(params, dst)
 * The engine looks up the weights of the experts that it has chosen for each token, just before it uses them. Two layers
 * later it writes over the numbers.
 */
SEC("uprobe")
int on_rows(struct pt_regs *ctx)
{
	void *result = (void *)PT_REGS_PARM2(ctx);
	struct look_up l;
	bool experts;

	/* Every compute thread comes here. The first field of `params` is the number of the thread, and the first thread is the
	 * one that has called the compute function.
	 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu-impl.h struct ggml_compute_params */
	if (bpf_probe_read_user(&l.number, sizeof(l.number), (void *)PT_REGS_PARM1(ctx)) || l.number)
		return 0;
	__sync_fetch_and_add(&look_ups, 1);
	l.number = (__u32)__sync_fetch_and_add(&in_call, 1) + 1;
	l.lost = 0;
	/* Experts are chosen from a table whose rows hold one value each. Every other look-up ends here, the one of the words
	 * of the text among them, so these are never read unless somebody has asked for the text.
	 * ENGINE(llama.cpp b13710): src/llama-graph.cpp build_moe_ffn, "[1, n_expert, n_tokens]" */
	experts = !bpf_probe_read_user(&l.table, sizeof(l.table) + sizeof(l.ids), result + at_sources) &&
		  !bpf_probe_read_user(&l.data, sizeof(l.data), (void *)l.table + at_ne) && l.data == 1;
	if (!experts) {
		__sync_fetch_and_add(&others, 1);
		if (!with_text)
			return 0;
	}
	if (!read_shape(&l, experts))
		l.n_tokens = l.stride = 0; /* said in the record, and noticed there */
	if (l.n_tokens <= TT_FEW)
		send_few(&l);
	else
		bpf_loop(MOST_PIECES, send_many, &l, 0);
	if (l.lost)
		__sync_fetch_and_add(&look_ups_lost, 1);
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
