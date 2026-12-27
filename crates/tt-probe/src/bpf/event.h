/* Events that the eBPF programs send. The build script generates the Rust types from this file. */
#pragma once

enum tt_kind {
	TT_BEGIN = 0,   /* the engine has entered the compute function */
	TT_BACK = 1,    /* a compute call has returned */
	TT_RESET = 2,   /* the engine resets a scheduler before it writes a new graph */
	TT_NUMBERS = 3, /* row indices of a GET_ROWS, see tt_numbers */
};

enum tt_room {
	TT_USED = 16,  /* maximum number of experts per token */
	TT_FEW = 4,    /* tokens in a small event. A pass over one token sends one per layer */
	TT_MANY = 128, /* tokens in a large event */
};

struct tt_event {
	__u64 t_ns;    /* CLOCK_MONOTONIC */
	__u64 call;    /* begin: number of this compute call, starting at 1. Others: calls so far */
	__u64 sched;   /* begin, reset: address of the scheduler */
	__u64 record;  /* begin: the compute graph. numbers: the ggml_tensor with the row indices */
	__u64 address; /* begin: return address of the call. back: instruction pointer */
	__u64 stack;   /* stack pointer at the function entry or right after the return */
	__u64 period;  /* begin: first interval of page events for this call. back: the last one */
	enum tt_kind kind;
	__u32 thread;
	__s32 status;   /* back: return value of the call */
	__u32 lost;     /* events dropped so far, not counting tt_numbers */
	__u32 resets;   /* scheduler resets so far */
	__u32 switched; /* begin: whether this call ended the previous interval */
};

/*
 * Row indices of a GET_ROWS for some of its tokens: either the IDs of the experts selected for each
 * token, or the token IDs themselves, with one number per token. The struct is followed by TT_USED
 * numbers per token, of which the first n_used are valid.
 */
struct tt_numbers {
	struct tt_event event;
	__u32 look_up;  /* number of the GET_ROWS within its compute call, starting at 1 */
	__u32 n_used;   /* experts per token, or 1 for token IDs */
	__u32 n_tokens; /* tokens in the whole operation */
	__u32 first;    /* first token in this event */
	__u32 tokens;   /* tokens in this event, up to the first one that could not be read */
	__u32 unused;
};
