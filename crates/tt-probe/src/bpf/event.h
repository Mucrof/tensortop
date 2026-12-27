/* The records that the programs send. The build writes the Rust side of them from here. */
#pragma once

enum tt_kind {
	TT_BEGIN = 0,   /* a compute call begins */
	TT_BACK = 1,    /* the engine is where a compute call returns to */
	TT_RESET = 2,   /* the engine is about to write a new work list */
	TT_NUMBERS = 3, /* which experts some tokens use, or which words they are: a tt_numbers */
};

enum tt_room {
	TT_USED = 16,  /* the most experts for one token that are copied */
	TT_FEW = 4,    /* the tokens in a small record. A pass over one token sends one of these per layer */
	TT_MANY = 128, /* the tokens in a large one */
};

struct tt_event {
	__u64 t_ns;    /* CLOCK_MONOTONIC */
	__u64 call;    /* begin: the number of this compute call, from 1. Otherwise how many have begun */
	__u64 sched;   /* begin, reset: the scheduler */
	__u64 record;  /* begin: the work list. numbers: the tensor record that holds them */
	__u64 address; /* begin: where the call will return to. back: where the engine is */
	__u64 stack;   /* the stack pointer, on entry to the function or just after the return */
	__u64 period;  /* begin: the first period of page events that belongs to the call. back: the last one */
	enum tt_kind kind;
	__u32 thread;
	__s32 status;  /* back: what the call has returned */
	__u32 lost;    /* how many records without experts have found no room before this one */
	__u32 resets;  /* how many times a scheduler has been reset */
	__u32 switched; /* begin: whether this call has ended the period before */
};

/* The experts that some tokens use, from one row look-up. Behind it stand TT_USED numbers for each token. The words of the text come
 * in the same form, with one number for each token. */
struct tt_numbers {
	struct tt_event event;
	__u32 look_up;  /* which look-up of this call it was, from 1 */
	__u32 n_used;   /* how many experts one token uses */
	__u32 n_tokens; /* for how many tokens the look-up has numbers */
	__u32 first;    /* the first token in this record */
	__u32 tokens;   /* how many tokens could be read into it */
	__u32 unused;
};
