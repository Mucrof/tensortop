/*
 * Data that the page cache programs share with user space, in addition to intervals.h. The Rust
 * side is in src/shared.rs, except for the arguments of the syscall programs, which src/pages.rs
 * builds as arrays of 64-bit words.
 */
#pragma once

/*
 * Page events are stored in blocks of 4,096 pages. A folio has at most 2^11 pages and is aligned to
 * its size, so it never crosses a block boundary.
 * KERNEL(7.0, 7.4): include/linux/pagemap.h MAX_PAGECACHE_ORDER
 */
#define TT_BLOCK_PAGES 4096
#define TT_BLOCK_WORDS 64
#define TT_MAX_ORDER 11

/* Events of one interval for the pages of a block, one bit per page. */
struct tt_page_bits {
	__u64 read[TT_BLOCK_WORDS];         /* page was added in this interval */
	__u64 evicted[TT_BLOCK_WORDS];      /* its last event in this interval was its removal */
	__u64 folio_starts[TT_BLOCK_WORDS]; /* first page of a folio. Only valid if "read" is set */
	__u64 direct[TT_BLOCK_WORDS];       /* page was read with direct I/O */
};

struct tt_block {
	struct tt_page_bits set[2];
};

/* One bit per block, for 64 blocks: set if the block has any events. User space skips the other
 * blocks when it collects a set. */
struct tt_dirty_blocks {
	__u64 set[2];
};

/* How much of a file was read. What was read twice in the same interval counts twice. */
struct tt_read_counts {
	__u64 added;            /* pages that were added to the page cache */
	__u64 added_by_others;  /* how many of them by a process other than the target */
	__u64 direct_bytes;     /* bytes that were read with direct I/O */
	__u64 direct_by_others; /* how many of them by another process or asynchronously */
};

struct tt_page_counts {
	struct tt_read_counts set[2];
};

/* A read with direct I/O that has begun. */
struct tt_direct_read {
	__u64 requested;   /* the bytes that were added to tt_intervals.direct_bytes */
	__u64 done_before; /* bytes that earlier attempts of the same request have read */
};

/* State of a block's pages in the kernel's page cache. Filled by query_pages. */
struct tt_query_result {
	__u64 present[TT_BLOCK_WORDS];      /* page is cached, but may still be being read */
	__u64 uptodate[TT_BLOCK_WORDS];     /* page has been read completely */
	__u64 folio_starts[TT_BLOCK_WORDS]; /* first page of a folio */
};

/* Identifies a file in the page cache events. */
struct tt_file_id {
	__u64 ino;
	__u64 dev;
};

/* A traced file, and where its data is in the "blocks" and "page_counts" maps. */
struct tt_file {
	__u64 first_block;
	__u64 blocks;
	__u64 first_page; /* page cache events of other pages are ignored */
	__u64 end_page;   /* exclusive */
	__u64 index;
	__u64 mapping; /* address of the file's struct address_space, set by find_file */
};

/* Argument of find_file and forget_file, which only needs the first two fields. */
struct tt_find_file_args {
	__u64 address; /* where user space has mapped the file */
	__u64 device;  /* its device number according to stat(), in the kernel's format */
	struct tt_file file;
	__u64 read_ahead; /* read-ahead window in pages, set by find_file */
	__u64 file_system; /* number of the file system as in statfs, set by find_file */
};

/* Argument of find_page_structs. */
struct tt_known_page {
	__u64 address; /* where user space has mapped it. It is the only page of its file */
	__u64 pfn;     /* its page frame number */
};

/* Argument of query_pages. */
struct tt_query {
	__u64 mapping;
	__u64 block; /* relative to the start of the file */
};
