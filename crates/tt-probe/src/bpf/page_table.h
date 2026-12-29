/*
 * Data that the page table program shares with user space. The Rust side is in src/shared.rs,
 * except for the argument, which src/page_table.rs builds as an array of 64-bit words.
 */
#pragma once

/* Maximum number of addresses per request. Has to be a power of two. */
#define TT_MAX_ADDRESSES 512

/* How an address is mapped. User space sets the address, and read_page_table the rest. */
struct tt_page_entry {
	__u64 address;
	__u64 pages;       /* number of pages that the entry maps. 0 if the address isn't mapped */
	__u64 empty;       /* 1 if there is no entry */
	__u64 frame;       /* page frame number of the page at this address */
	__u64 folio;       /* page frame number of the first page of its folio */
	__u64 folio_pages; /* number of pages of its folio */
	__u64 accessed;    /* 1 if the accessed bit is set */
};

struct tt_page_entries {
	/* Number of TLB flushes of the process before the first entry was read, and after the last
	 * one. The second number includes flushes that are still pending. */
	__u64 flushes_before;
	__u64 flushes_after;
	struct tt_page_entry entry[TT_MAX_ADDRESSES];
};

/* Argument of read_page_table. */
struct tt_page_table_request {
	__u64 pid;
	__u64 count; /* number of addresses */
};
