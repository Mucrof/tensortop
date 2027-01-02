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
#include "intervals.h"

/* A pass over one token sends two or three events of 104 bytes, including the ring buffer's header,
 * and one of 376 bytes per layer with experts. With a GPU, it sends about 14 more small events, and if
 * the engine has an expert cache, one of 616 bytes per layer, or 4,200 for more than 128 experts. A
 * pass over 2,048 tokens with 8 experts each sends 8 events of 8,440 bytes per layer. User space sets
 * the size. */
struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 4 * 1024 * 1024);
} events SEC(".maps");

/* Number of nodes at the start of a graph that are checked for a MUL_MAT_ID. In a part of a graph that
 * begins with experts, at most two views come before it. */
#define MAX_CHECKED_NODES 16

/* A table with more rows than this can't contain the router probabilities of experts. The limit is
 * higher than the engine's, in case a later version allows more experts.
 * ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS, which is 1024 */
#define MAX_EXPERTS 4096

/* The file format uses the same number, so it doesn't change.
 * ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_type */
#define GGML_TYPE_I32 26

/* User space reads these counters through mmap, because the kernel skips tracepoint programs on a
 * CPU that is executing a map syscall. */
__u64 calls = 0;       /* compute calls since the probes were attached */
__u64 lost_events = 0; /* events dropped because the buffer was full, not counting experts */
/* Scheduler resets. The engine resets a scheduler before it overwrites an old graph with a new one.
 * A copied graph is therefore intact if this counter still has the value from the event of its
 * call. */
__u64 resets = 0;

/* GET_ROWS operations, counted on the first compute thread only, layers whose experts a GPU has
 * chosen, and experts of ik_llama.cpp. */
__u64 lookups = 0;
__u64 lookups_in_call = 0; /* since the last compute call began */
__u64 other_lookups = 0;   /* those that have nothing to do with experts */
__u64 lost_lookups = 0;    /* the others with a dropped event */

/* A tensor that the engine copies from GPU memory to main memory. */
struct download {
	__u64 tensor; /* the ggml_tensor, or 0 if the copy isn't needed anymore */
	__u64 shape;  /* the ggml_tensor with the shape [n_used, n_tokens], usually the same one */
	__u64 data;   /* address of the copy */
	__u64 stack;  /* stack pointer at the start of the function that copies it */
};

/* The last download of each thread that may contain expert IDs. */
struct {
	__uint(type, BPF_MAP_TYPE_TASK_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct download);
} downloads SEC(".maps");

/* The last compute call after which the engine has started to wait for the GPU. */
__u64 last_waited_call = 0;

/* Set before loading: the offsets of some fields in ggml_tensor, ggml_cgraph and ggml_backend_sched,
 * the numbers of two operations, the amount of unread data at which the reader is woken up, and the
 * amount above which no more row lookups are sent. backends_offset is 0 if it's unknown. */
const volatile __u32 src_offset = 0, ne_offset = 0, nb_offset = 0, data_offset = 0, op_offset = 0;
const volatile __u32 name_offset = 0;
/* Distance between two structs that the engine created one after the other in the same context. */
const volatile __u32 tensor_distance = 0;
const volatile __u32 nodes_offset = 0, n_nodes_offset = 0;
const volatile __u32 n_backends_offset = 0, backends_offset = 0;
const volatile __u32 op_none = 0, op_mul_mat_id = 0;
const volatile __u64 wakeup_bytes = 0, max_lookup_bytes = 0;
/* Whether to send token IDs. If not, the verifier removes the code that reads them. */
const volatile bool with_text = false;

/* Unused variables that make libbpf-cargo generate the Rust types. */
struct tt_event *event_type_for_rust = 0;
struct tt_row_lookup *lookup_type_for_rust = 0;
enum tt_limits *limits_type_for_rust = 0;

/*
 * Returns the stack pointer from the start of the probed function, which points to the return
 * address. Usually no instruction has changed it when the probe fires. If the function has already
 * realigned its stack, the probe has a cookie, and r10 contains the old value plus 8.
 */
static __always_inline __u64 entry_stack(struct pt_regs *ctx)
{
	return bpf_get_attach_cookie(ctx) ? ctx->r10 - 8 : PT_REGS_SP(ctx);
}

static __always_inline void fill_event(struct pt_regs *ctx, struct tt_event *e,
				       enum tt_event_kind kind)
{
	e->time_ns = bpf_ktime_get_ns();
	e->call = calls;
	e->scheduler = 0;
	e->first_backend = 0;
	e->object = 0;
	e->address = 0;
	e->stack = entry_stack(ctx);
	e->interval = 0;
	e->kind = kind;
	e->thread = (__u32)bpf_get_current_pid_tgid();
	e->status = 0;
	e->lost_events = (__u32)lost_events;
	e->lost_lookups = (__u32)lost_lookups;
	e->resets = (__u32)resets;
	e->ended_interval = 0;
	e->has_cpu_share = 0;
}

static __always_inline struct tt_event *reserve_event(struct pt_regs *ctx, enum tt_event_kind kind)
{
	struct tt_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);

	if (e)
		fill_event(ctx, e, kind);
	else
		__sync_fetch_and_add(&lost_events, 1);
	return e;
}

/* Adds the scheduler to an event. It is the first argument of all probed functions that use one. Not
 * inlined, because the callers need their stack for other values. */
static __noinline void add_scheduler(struct pt_regs *ctx, struct tt_event *e)
{
	e->scheduler = PT_REGS_PARM1(ctx);
	if (backends_offset &&
	    bpf_probe_read_user(&e->first_backend, sizeof(e->first_backend),
				(void *)(e->scheduler + backends_offset)))
		e->first_backend = 0;
}

/*
 * Ends the running interval of page events if the set of the previous one has been collected, which
 * an odd "current" indicates. Otherwise this call shares the running interval.
 *
 * If the exchange fails, another compute call or user space has changed "current". That happens at
 * most twice, because the interval after the next one can't start while the caller is registered as
 * a writer.
 */
static __always_inline bool end_interval(struct tt_intervals *state, __u64 time_ns, __u64 *interval)
{
	__u64 current = 0;
	int i;

	for (i = 0; i < 3; i++) {
		current = READ_ONCE(state->current);
		if (!(current & 1))
			break;
		if (__sync_val_compare_and_swap(&state->current, current, current + 1) == current) {
			state->sets[current >> 1 & 1].ended_ns = time_ns;
			*interval = (current >> 1) + 1;
			return true;
		}
	}
	*interval = current >> 1;
	return false;
}

static __always_inline void forget_download(void)
{
	struct download *download =
		bpf_task_storage_get(&downloads, bpf_get_current_task_btf(), 0, 0);

	if (download)
		download->tensor = 0;
}

/* ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp
 * ggml_backend_sched_graph_compute_async(sched, graph) */
SEC("uprobe")
int on_compute(struct pt_regs *ctx)
{
	/* Count the call first, so that a dropped event leaves a gap in the call numbers. */
	__u64 call = __sync_fetch_and_add(&calls, 1) + 1, interval, first_interval = 0;
	struct tt_intervals *state = get_intervals();
	bool ended_interval = false, is_writer;
	struct tt_event *e;
	void *wakeup;

	/* Register as a writer of the interval that this call may end. Its event is then in the
	 * buffer before that interval is collected. */
	is_writer = state && begin_write(state, &interval);
	if (is_writer)
		ended_interval = end_interval(state, bpf_ktime_get_ns(), &first_interval);
	lookups_in_call = 0;
	forget_download();
	e = reserve_event(ctx, TT_BEGIN);
	if (e) {
		e->call = call;
		add_scheduler(ctx, e);
		e->object = PT_REGS_PARM2(ctx);
		if (bpf_probe_read_user(&e->address, sizeof(e->address), (void *)entry_stack(ctx)))
			e->address = 0;
		e->interval = first_interval;
		e->ended_interval = ended_interval;
		bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	}
	if (is_writer)
		end_write(state, interval);
	/*
	 * Wake the reader immediately, because it has to copy the compute graph before the call
	 * ends. This has to be the last step: the reader has a higher priority than normal threads
	 * and can preempt this program at once. If the program were still registered as a writer,
	 * the two would wait for each other.
	 */
	wakeup = bpf_ringbuf_reserve(&events, 8, 0);
	if (wakeup)
		bpf_ringbuf_discard(wakeup, BPF_RB_FORCE_WAKEUP);
	return 0;
}

/* The other events are not urgent. The reader gets to them when the next compute call wakes it. */

/* ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_reset(sched) */
SEC("uprobe")
int on_reset(struct pt_regs *ctx)
{
	struct tt_event *e;

	__sync_fetch_and_add(&resets, 1);
	e = reserve_event(ctx, TT_RESET);
	if (!e)
		return 0;
	add_scheduler(ctx, e);
	bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	return 0;
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_synchronize(sched)
 *
 * With a GPU, a compute call can return before the pass is over, and this function waits for the
 * rest. The engine calls it several times per pass.
 */
SEC("uprobe")
int on_synchronize(struct pt_regs *ctx)
{
	void *scheduler = (void *)PT_REGS_PARM1(ctx);
	__u32 backends = 0;
	struct tt_event *e;
	bool is_first;

	/* The CPU has a backend as well. If it is the only one, there is nothing to wait for. */
	if (bpf_probe_read_user(&backends, sizeof(backends), scheduler + n_backends_offset) ||
	    backends < 2)
		return 0;
	e = reserve_event(ctx, TT_WAIT);
	if (!e)
		return 0;
	add_scheduler(ctx, e);
	if (bpf_probe_read_user(&e->address, sizeof(e->address), (void *)entry_stack(ctx)))
		e->address = 0;
	/* Wake the reader in time to attach a probe at the return address if it is a new one. Only
	 * the first wait after a compute call takes long and matters. */
	is_first = last_waited_call != calls;
	last_waited_call = calls;
	bpf_ringbuf_submit(e, is_first ? BPF_RB_FORCE_WAKEUP : BPF_RB_NO_WAKEUP);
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
	struct tt_intervals *state = get_intervals();
	struct tt_event *e;
	__u64 interval = 0;
	bool is_writer;

	is_writer = state && begin_write(state, &interval);
	e = reserve_event(ctx, TT_RETURN);
	if (e) {
		e->address = PT_REGS_IP(ctx);
		e->status = (__s32)PT_REGS_RC(ctx);
		e->interval = interval;
		bpf_ringbuf_submit(e, BPF_RB_NO_WAKEUP);
	}
	if (is_writer)
		end_write(state, interval);
	return 0;
}

/* Data for all events of one GET_ROWS, or of the expert IDs that a GPU has chosen. Its 48 bytes are all
 * the stack that a program may use. */
struct lookup {
	union {
		__u64 table; /* the ggml_tensor whose rows are read, until it has been checked */
		__u64 shape; /* the ggml_tensor with the shape of the row indices, usually `ids` */
	};
	__u64 ids; /* the ggml_tensor with the row indices */
	union {
		__u64 table_sizes[2]; /* values per row and number of rows, until they have been checked */
		struct {
			__u64 data;   /* address of the row indices, or 0 to read it from `ids` */
			__u64 stride; /* distance between the indices of two tokens in bytes */
		};
	};
	union {
		__u32 field; /* a field of a ggml_tensor, while the table is checked */
		__u32 ids_per_token;
	};
	__u32 n_tokens;
	__u32 index;            /* number within the compute call, starting at 1 */
	__u16 lost_events;      /* how many of its events were dropped */
	__u16 tokens_per_event; /* in a full event */
};

/* The additional elements are never used, but the verifier requires them. It only knows the limits of
 * the position and of the length of a token's indices, not that both never reach them together. */
struct small_event {
	struct tt_row_lookup head;
	__s32 ids[TT_SMALL_EVENT_IDS + TT_MAX_USED];
};

struct large_event {
	struct tt_row_lookup head;
	__s32 ids[TT_LARGE_EVENT_IDS + TT_MAX_USED];
};

/*
 * Reserves an event with row indices or an expert. During a long prompt, these can fill the buffer
 * if the reader is delayed. The last part of the buffer is kept free for the events of compute
 * calls, because a missing call is worse than one with unknown experts.
 */
static __always_inline void *reserve_lookup(__u64 bytes)
{
	if (bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) + bytes > max_lookup_bytes)
		return 0;
	return bpf_ringbuf_reserve(&events, bytes, 0);
}

/* The reader gets to these events when the next compute call wakes it. Doesn't wait for that if a
 * lot of data is unread. */
static __always_inline void submit_lookup(void *event)
{
	bpf_ringbuf_submit(event, bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) > wakeup_bytes
					  ? BPF_RB_FORCE_WAKEUP
					  : BPF_RB_NO_WAKEUP);
}

/* Fills an event with the row indices of the tokens from `first_token` on, and sends it. The space
 * after the last token isn't cleared. */
static __always_inline void send_ids(struct tt_row_lookup *event, __s32 *ids, __u32 max_ids,
				     const struct lookup *lookup, __u32 first_token)
{
	__u32 used = lookup->ids_per_token, i, at = 0;
	struct tt_event *header = &event->event;

	header->time_ns = bpf_ktime_get_ns();
	header->call = calls;
	header->scheduler = 0;
	header->object = lookup->ids;
	header->address = 0;
	header->stack = 0;
	header->interval = 0;
	header->kind = TT_ROW_LOOKUP;
	header->thread = (__u32)bpf_get_current_pid_tgid();
	header->status = 0;
	header->lost_events = (__u32)lost_events;
	header->lost_lookups = (__u32)lost_lookups;
	header->resets = (__u32)resets;
	header->ended_interval = 0;
	header->has_cpu_share = 0;
	event->lookup = lookup->index;
	event->ids_per_token = lookup->ids_per_token;
	event->n_tokens = lookup->n_tokens;
	event->first_token = first_token;
	event->padding = 0;
	for (i = 0; i < max_ids && i < TT_MAX_EVENT_TOKENS; i++) {
		if (i >= lookup->tokens_per_event || first_token + i >= lookup->n_tokens)
			break;
		barrier_var(at);
		if (at >= max_ids || used > TT_MAX_USED ||
		    bpf_probe_read_user(ids + at, used * sizeof(*ids),
					(void *)lookup->data +
						(__u64)(first_token + i) * lookup->stride))
			break;
		at += used;
	}
	event->tokens_read = i;
	submit_lookup(event);
}

static __noinline int send_small(struct lookup *lookup)
{
	struct small_event *event = reserve_lookup(sizeof(*event));

	if (event)
		send_ids(&event->head, event->ids, TT_SMALL_EVENT_IDS, lookup, 0);
	else
		lookup->lost_events++;
	return 0;
}

static long send_large(__u64 index, struct lookup *lookup)
{
	__u32 first_token = (__u32)index * lookup->tokens_per_event;
	struct large_event *event;

	if (first_token >= lookup->n_tokens || first_token >= TT_MAX_TOKENS)
		return 1;
	event = reserve_lookup(sizeof(*event));
	if (event)
		send_ids(&event->head, event->ids, TT_LARGE_EVENT_IDS, lookup, first_token);
	else
		lookup->lost_events++;
	return 0;
}

/*
 * Reads the shape of the row indices, and their address if it is unknown. For experts, the shape is
 * [n_used, n_tokens]. Token IDs are a vector with one number per token.
 */
static __always_inline bool read_shape(struct lookup *lookup, bool experts)
{
	void *shape = (void *)lookup->shape;
	__u32 skip = experts ? 8 : 0;

	lookup->ids_per_token = 1;
	/* Both sizes are far below 2^32, so the lower halves are enough. */
	return !(experts && bpf_probe_read_user(&lookup->ids_per_token, sizeof(lookup->ids_per_token),
						shape + ne_offset)) &&
	       !bpf_probe_read_user(&lookup->n_tokens, sizeof(lookup->n_tokens),
				    shape + ne_offset + skip) &&
	       !bpf_probe_read_user(&lookup->stride, sizeof(lookup->stride),
				    shape + nb_offset + skip) &&
	       (lookup->data || !bpf_probe_read_user(&lookup->data, sizeof(lookup->data),
						     (void *)lookup->ids + data_offset));
}

static __always_inline void count_lookup(struct lookup *lookup)
{
	__sync_fetch_and_add(&lookups, 1);
	lookup->index = (__u32)__sync_fetch_and_add(&lookups_in_call, 1) + 1;
	lookup->lost_events = 0;
}

static __always_inline void send_lookup(struct lookup *lookup, bool experts)
{
	__u32 used, tokens;

	if (!read_shape(lookup, experts))
		lookup->n_tokens = lookup->stride = 0; /* user space notices that the event has no tokens */
	used = lookup->ids_per_token;
	lookup->tokens_per_event = TT_SMALL_EVENT_IDS;
	/* If a token has too many experts, nothing is sent. User space knows this from the graph. */
	if ((__u64)lookup->n_tokens * used <= TT_SMALL_EVENT_IDS) {
		send_small(lookup);
	} else if (used <= TT_MAX_USED) {
		/* This isn't calculated for each event, because the verifier would check the loop in
		 * send_ids separately for every possible case. */
		tokens = TT_LARGE_EVENT_IDS / used;
		lookup->tokens_per_event = tokens < TT_MAX_EVENT_TOKENS ? tokens : TT_MAX_EVENT_TOKENS;
		bpf_loop(TT_MAX_TOKENS / (TT_LARGE_EVENT_IDS / TT_MAX_USED), send_large, lookup, 0);
	}
	/* Without its token IDs, a pass has no text. That needs no counter. */
	if (experts && lookup->lost_events)
		__sync_fetch_and_add(&lost_lookups, 1);
}

/*
 * Returns whether this table contains the LoRA adapter of each token. Granite Switch selects the
 * adapters before the first layer. In the last one, it looks up those of the tokens that request
 * logits. So the table consists of integers that an operation has computed, and the rows are an input.
 * A sampler can look up token IDs in the same way, but an operation has computed its rows, too.
 * ENGINE(llama.cpp b13710): src/models/granite-switch.cpp, src/llama-sampler.cpp
 */
static __always_inline bool contains_adapters(struct lookup *lookup)
{
	/* The type is the first field.
	 * ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor */
	return !bpf_probe_read_user(&lookup->field, sizeof(lookup->field), (void *)lookup->table) &&
	       lookup->field == GGML_TYPE_I32 &&
	       !bpf_probe_read_user(&lookup->field, sizeof(lookup->field),
				    (void *)lookup->table + op_offset) &&
	       lookup->field != op_none &&
	       !bpf_probe_read_user(&lookup->field, sizeof(lookup->field),
				    (void *)lookup->ids + op_offset) &&
	       lookup->field == op_none;
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_get_rows(params, dst)
 *
 * After selecting the experts of each token, the engine reads their router probabilities with a
 * GET_ROWS, right before it uses the experts. The expert IDs are overwritten two layers later.
 */
SEC("uprobe")
int on_get_rows(struct pt_regs *ctx)
{
	void *result = (void *)PT_REGS_PARM2(ctx);
	struct lookup lookup;
	bool experts;

	/* All compute threads run this function. The first field of `params` is the thread index,
	 * and thread 0 is the one that called the compute function.
	 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu-impl.h struct ggml_compute_params */
	if (bpf_probe_read_user(&lookup.index, sizeof(lookup.index), (void *)PT_REGS_PARM1(ctx)) ||
	    lookup.index)
		return 0;
	count_lookup(&lookup);
	/* Router probabilities have one value per row, which identifies the GET_ROWS of the
	 * experts. The logits can have this shape as well. If a sampler or a draft model looks up
	 * some of them, the rows are token IDs. Unless the vocabulary is tiny, it has more tokens
	 * than there can be experts, so these lookups stop here. So does the one that reads the
	 * token embeddings, because token IDs are only read if text is enabled.
	 * ENGINE(llama.cpp b13710): src/llama-graph.cpp build_moe_ffn, "[1, n_expert, n_tokens]",
	 * src/llama-sampler.cpp llama_sampler_top_k_backend_apply, src/models/dflash2.cpp */
	experts = !bpf_probe_read_user(&lookup.table, sizeof(lookup.table) + sizeof(lookup.ids),
				       result + src_offset) &&
		  !bpf_probe_read_user(lookup.table_sizes, sizeof(lookup.table_sizes),
				       (void *)lookup.table + ne_offset) &&
		  lookup.table_sizes[0] == 1;
	if (experts) {
		if (contains_adapters(&lookup))
			lookup.ids = lookup.table;
		else
			experts = lookup.table_sizes[1] <= MAX_EXPERTS;
	}
	if (!experts) {
		__sync_fetch_and_add(&other_lookups, 1);
		if (!with_text)
			return 0;
	}
	lookup.shape = lookup.ids;
	lookup.data = 0;
	send_lookup(&lookup, experts);
	return 0;
}

/*
 * Returns the address of the ggml_tensor with the expert IDs for the first MUL_MAT_ID in this graph.
 * Returns 0 if there is none among the first nodes, or if the IDs are the result of an operation,
 * because they may not have been computed yet.
 *
 * ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_mul_mat_id(ctx, as, b, ids)
 */
static __noinline __u64 find_expert_ids(void *graph)
{
	__u64 nodes = 0, tensor = 0;
	__u32 n_nodes = 0, operation = 0, i;

	if (bpf_probe_read_user(&n_nodes, sizeof(n_nodes), graph + n_nodes_offset) ||
	    bpf_probe_read_user(&nodes, sizeof(nodes), graph + nodes_offset))
		return 0;
	for (i = 0; i < MAX_CHECKED_NODES && i < n_nodes; i++) {
		if (bpf_probe_read_user(&tensor, sizeof(tensor), (void *)nodes + i * sizeof(tensor)) ||
		    bpf_probe_read_user(&operation, sizeof(operation), (void *)tensor + op_offset))
			return 0;
		if (operation != op_mul_mat_id)
			continue;
		if (bpf_probe_read_user(&tensor, sizeof(tensor),
					(void *)tensor + src_offset + 2 * sizeof(tensor)) ||
		    bpf_probe_read_user(&operation, sizeof(operation), (void *)tensor + op_offset))
			return 0;
		return operation == op_none ? tensor : 0;
	}
	return 0;
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute(cgraph, cplan)
 *
 * If a GPU chooses the experts and the CPU computes them (--cpu-moe), the GPU also executes the
 * GET_ROWS above. The scheduler then copies the expert IDs of a layer to main memory and lets the CPU
 * compute the next part of the graph, which begins with the experts of this layer.
 * ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits
 */
SEC("uprobe")
int on_cpu_graph(struct pt_regs *ctx)
{
	struct lookup lookup;

	/* The CPU can overwrite its inputs from now on, including those that were downloaded. */
	forget_download();
	lookup.ids = find_expert_ids((void *)PT_REGS_PARM1(ctx));
	if (!lookup.ids)
		return 0;
	lookup.shape = lookup.ids;
	lookup.data = 0;
	count_lookup(&lookup);
	send_lookup(&lookup, true);
	return 0;
}

/*
 * Returns the address of the ggml_tensor with the shape [n_used, n_tokens] if this tensor can contain
 * expert IDs, and 0 if not. They have few numbers per token, unlike most other tensors that the
 * engine downloads, such as the logits. With an expert cache (--moe-cache-mib), the tensor is a
 * vector with the IDs of all tokens. The one that it was made from has the shape.
 * ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp build_lookup
 */
static __always_inline __u64 find_id_shape(__u64 tensor)
{
	__u64 source = 0, sizes[2] = {}, total;

	if (bpf_probe_read_user(sizes, sizeof(sizes), (void *)tensor + ne_offset))
		return 0;
	total = sizes[0];
	if (sizes[1] == 1 &&
	    !bpf_probe_read_user(&source, sizeof(source), (void *)tensor + src_offset) &&
	    !bpf_probe_read_user(sizes, sizeof(sizes), (void *)source + ne_offset) &&
	    sizes[0] <= TT_MAX_USED && sizes[0] * sizes[1] == total)
		return source;
	return total <= TT_MAX_USED ? tensor : 0;
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp
 * ggml_backend_tensor_get_async(backend, tensor, data, offset, size)
 *
 * Copies a tensor from GPU memory to main memory.
 */
SEC("uprobe")
int on_download(struct pt_regs *ctx)
{
	__u64 tensor = PT_REGS_PARM2(ctx);
	__u64 shape = PT_REGS_PARM4(ctx) ? 0 : find_id_shape(tensor);
	struct download *download;

	if (!shape)
		return 0;
	download = bpf_task_storage_get(&downloads, bpf_get_current_task_btf(), 0,
					BPF_LOCAL_STORAGE_GET_F_CREATE);
	/* If there is no memory for it, the experts of this layer are unknown. */
	if (!download)
		return 0;
	download->tensor = tensor;
	download->shape = shape;
	download->data = PT_REGS_PARM3(ctx);
	download->stack = entry_stack(ctx);
	return 0;
}

/*
 * ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp
 * ggml_backend_tensor_set_async(backend, tensor, data, offset, size)
 *
 * If a GPU computes experts that are in main memory, the engine uploads only those that the pass
 * uses. To find them, it downloads the expert IDs of the layer and waits until they have arrived.
 * They are complete at the first upload.
 * ENGINE(llama.cpp b13710): src/llama-context.cpp sched_copy_experts, src/llama-moe-cache.cpp copy
 *
 * If the engine has an expert cache, it doesn't upload anything if the cache contains all experts, or
 * leaves the uploads to another function. This program is therefore also attached to a function that
 * is always called at the end:
 * ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache::flush_uploads(this, backend)
 *
 * Both calls come from the same function, so the stack pointer is the same. The scheduler also
 * downloads the inputs of the CPU ahead of time. These may not have arrived at the next upload, but
 * their stack pointer is different.
 * ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_prefetch_inputs
 */
SEC("uprobe")
int on_upload(struct pt_regs *ctx)
{
	struct download *download =
		bpf_task_storage_get(&downloads, bpf_get_current_task_btf(), 0, 0);
	struct lookup lookup;

	if (!download || !download->tensor || download->stack != entry_stack(ctx))
		return 0;
	lookup.shape = download->shape;
	lookup.ids = download->tensor;
	lookup.data = download->data;
	/* The next uploads belong to the same experts. */
	download->tensor = 0;
	count_lookup(&lookup);
	send_lookup(&lookup, true);
	return 0;
}

/*
 * ENGINE(ik_llama.cpp 34eb4f67): ggml/src/iqk/iqk_mul_mat.h iqk_mul_mat_moe(Nx, Ny, ne00, ne11,
 * typeA, A, strideA, typeB, B, strideB, C, nb1, nb2, vrow_mapping, ith, nth)
 *
 * This fork computes the GET_ROWS above together with the router, so the experts have to be
 * observed where they are used: A is the matrix of one expert, and Ny is the number of inputs that
 * have chosen this expert. The threads divide the matrix into nth parts. Only the first part is
 * reported, whichever thread computes it.
 */
SEC("uprobe")
int on_expert_matrix(struct pt_regs *ctx)
{
	struct tt_event *e;
	__u32 part;

	/* The first six arguments are in registers. The others are on the stack, after the return
	 * address, with 8 bytes each. */
	if (bpf_probe_read_user(&part, sizeof(part), (void *)(entry_stack(ctx) + 72)) || part)
		return 0;
	__sync_fetch_and_add(&lookups, 1);
	e = reserve_lookup(sizeof(*e));
	if (!e) {
		__sync_fetch_and_add(&lost_lookups, 1);
		return 0;
	}
	fill_event(ctx, e, TT_EXPERT);
	e->object = PT_REGS_PARM6(ctx);
	e->status = (__s32)PT_REGS_PARM2(ctx);
	submit_lookup(e);
	return 0;
}

struct small_slot_map {
	struct tt_event event;
	__s32 slots[TT_SMALL_SLOT_MAP];
};

struct large_slot_map {
	struct tt_event event;
	__s32 slots[TT_LARGE_SLOT_MAP];
};

/* Fills an event with a slot map and sends it. `max` is the size of `slots`. */
static __always_inline void send_slot_map(struct pt_regs *ctx, struct tt_event *event, __s32 *slots,
					  __u32 max, __u32 experts, __u64 data, bool has_cpu_share)
{
	fill_event(ctx, event, TT_SLOT_MAP);
	event->object = PT_REGS_PARM4(ctx);
	event->has_cpu_share = has_cpu_share;
	barrier_var(experts);
	if (experts <= max && !bpf_probe_read_user(slots, experts * sizeof(*slots), (void *)data))
		event->status = (__s32)experts;
	submit_lookup(event);
}

/* Whether the name of this ggml_tensor is "moe_cache.slot_map_cpu-LAYER". */
static __always_inline bool is_cpu_slot_map(const void *tensor)
{
	const void *end = tensor + name_offset + sizeof("moe_cache.slot_") - 1;
	char name[8];

	return !bpf_probe_read_user(name, sizeof(name), end) &&
	       !__builtin_memcmp(name, "map_cpu-", sizeof(name));
}

/*
 * ENGINE(llama.cpp b13710, b13885): src/llama-moe-cache.cpp
 * llama_moe_cache::copy(this, backend, source, copy, graph)
 *
 * If the engine has an expert cache, the graph of a short pass reads the slot of each chosen expert from
 * the slot map of the layer, which is in main memory. The scheduler calls this function to copy it to the
 * GPU. Before that, the function uploads the missing experts and enters their slots. So at its entry, the
 * slot map still shows which experts were in the cache.
 *
 * The scheduler calls it for all weights in main memory that a GPU needs. Only the slot maps have a
 * single integer per row.
 *
 * With --moe-cache-cpu-share, each layer has a second slot map, which the engine creates right after the
 * first one. A graph that lets the CPU compute some of the missing experts reads the second one, but the
 * slots are always in the first one. The option also changes the size of the matrices in the cache, so
 * user space has to know about it even if the graph reads the first one.
 */
SEC("uprobe")
int on_slot_map(struct pt_regs *ctx)
{
	void *map = (void *)PT_REGS_PARM3(ctx);
	__u64 sizes[2], data;
	struct small_slot_map *small;
	struct large_slot_map *large;
	bool has_cpu_share;
	__u32 type;

	/* The type is the first field.
	 * ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor */
	if (bpf_probe_read_user(&type, sizeof(type), map) || type != GGML_TYPE_I32 ||
	    bpf_probe_read_user(sizes, sizeof(sizes), map + ne_offset) || sizes[0] != 1 ||
	    sizes[1] > TT_LARGE_SLOT_MAP)
		return 0;
	has_cpu_share = is_cpu_slot_map(map);
	if (has_cpu_share)
		map -= tensor_distance;
	else
		has_cpu_share = is_cpu_slot_map(map + tensor_distance);
	if (bpf_probe_read_user(&data, sizeof(data), map + data_offset))
		return 0;
	if (sizes[1] <= TT_SMALL_SLOT_MAP) {
		small = reserve_lookup(sizeof(*small));
		if (small) {
			send_slot_map(ctx, &small->event, small->slots, TT_SMALL_SLOT_MAP, sizes[1], data,
				      has_cpu_share);
			return 0;
		}
	} else {
		large = reserve_lookup(sizeof(*large));
		if (large) {
			send_slot_map(ctx, &large->event, large->slots, TT_LARGE_SLOT_MAP, sizes[1], data,
				      has_cpu_share);
			return 0;
		}
	}
	__sync_fetch_and_add(&lost_lookups, 1);
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
