/* Events that the eBPF programs send. The build script generates the Rust types from this file. */
#pragma once

enum tt_event_kind {
	TT_BEGIN = 0,      /* the engine has entered the compute function */
	TT_RETURN = 1,     /* a compute call or a wait has returned */
	TT_RESET = 2,      /* the engine resets a scheduler before it writes a new graph */
	TT_ROW_LOOKUP = 3, /* row indices of a GET_ROWS or expert IDs, see tt_row_lookup */
	TT_EXPERT = 4,     /* ik_llama.cpp multiplies the matrix of an expert */
	TT_WAIT = 5,       /* the engine starts to wait until the GPU has finished */
	TT_SLOT_MAP = 6,   /* the engine looks up experts in its expert cache */
};

enum tt_limits {
	TT_MAX_USED = 32, /* maximum number of experts per token */
	/* Row indices per event. A pass over one token sends one small event per layer. */
	TT_SMALL_EVENT_IDS = 32,
	TT_LARGE_EVENT_IDS = 2048,
	TT_MAX_EVENT_TOKENS = 256, /* maximum number of tokens per event, each read separately */
	TT_MAX_TOKENS = 16384,     /* the rest of a longer pass isn't traced */
	/* Experts in an event with a slot map. If a layer has more, its slot map isn't sent. The second
	 * limit is that of the engine.
	 * ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS */
	TT_SMALL_SLOT_MAP = 128,
	TT_LARGE_SLOT_MAP = 1024,
};

struct tt_event {
	__u64 time_ns;   /* CLOCK_MONOTONIC */
	__u64 call;      /* begin: number of this compute call, starting at 1. Others: calls so far */
	__u64 scheduler; /* begin, reset, wait: address of the scheduler */
	__u64 first_backend; /* the same: address of the scheduler's first backend, 0 if unknown */
	/* Begin: address of the compute graph. Row lookup: address of the ggml_tensor with the row
	 * indices. Expert: address of the matrix. Slot map: address of its copy in the graph. */
	__u64 object;
	__u64 address;  /* begin, wait: return address of the call. Return: instruction pointer */
	__u64 stack;    /* stack pointer at the function entry or right after the return */
	__u64 interval; /* begin: first interval of page events for this call. Return: the last one */
	enum tt_event_kind kind;
	__u32 thread;
	/* Return: return value of the call. Expert: number of its inputs. Slot map: number of experts. The
	 * slot of each expert follows after the struct, as an integer. */
	__s32 status;
	__u32 lost_events;    /* events dropped so far, not counting row lookups and experts */
	__u32 lost_lookups;   /* expert lookups so far with a dropped event */
	__u32 resets;         /* scheduler resets so far */
	__u32 ended_interval; /* begin: whether this call ended the previous interval */
	__u32 has_cpu_share;  /* slot map: whether the CPU may compute some of the missing experts */
};

/*
 * Row indices of a GET_ROWS for some of its tokens: either the IDs of the experts selected for each
 * token, or the token IDs themselves, with one number per token. If a GPU has selected the experts,
 * their IDs are sent without a GET_ROWS. For the LoRA adapters of Granite Switch, the numbers are the
 * content of the table instead: the adapter of each token. The struct is followed by ids_per_token
 * numbers for each token that was read.
 */
struct tt_row_lookup {
	struct tt_event event;
	__u32 lookup;        /* number within the compute call, starting at 1 */
	__u32 ids_per_token; /* experts per token, or 1 for token IDs */
	__u32 n_tokens;      /* tokens in the whole operation */
	__u32 first_token;   /* first token in this event */
	__u32 tokens_read;   /* tokens in this event, up to the first one that could not be read */
	__u32 padding;
};
