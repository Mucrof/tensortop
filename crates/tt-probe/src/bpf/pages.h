/*
 * Data that the page cache programs share with user space, in addition to periods.h. The Rust side
 * is in src/shared.rs, except for the arguments of find_file and read_table, which src/pages.rs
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
#define TT_LARGEST_ORDER 11

/* Events of one interval for the pages of a block, one bit per page. */
struct tt_bits {
	__u64 read[TT_BLOCK_WORDS];  /* page was added in this interval */
	__u64 gone[TT_BLOCK_WORDS];  /* last event of the page in this interval was its removal */
	__u64 first[TT_BLOCK_WORDS]; /* first page of a folio. Only valid where "read" is set */
};

struct tt_block {
	struct tt_bits set[2];
};

/* One bit per block, for 64 blocks: set if the block has any events. User space skips the other
 * blocks when it collects a set. */
struct tt_touched {
	__u64 set[2];
};

/* Number of pages of a file that were added. A page that was evicted and read again in the same
 * interval counts twice. */
struct tt_added {
	__u64 pages;
	__u64 by_others; /* how many of them were added by a process other than the target */
};

struct tt_counts {
	struct tt_added set[2];
};

/* State of a block's pages in the kernel's page cache. Filled by read_table. */
struct tt_table {
	__u64 present[TT_BLOCK_WORDS]; /* page is cached, but its read may still be in progress */
	__u64 ready[TT_BLOCK_WORDS];   /* page has been read completely */
	__u64 first[TT_BLOCK_WORDS];   /* first page of a folio */
};

/* Identifies a file in the page cache events. */
struct tt_file_id {
	__u64 ino;
	__u64 dev;
};

/* Where the data of a file is in the "blocks" and "counts" maps. */
struct tt_file {
	__u64 first_block;
	__u64 blocks;
	__u64 number;
	__u64 table; /* address of the file's struct address_space, set by find_file */
};

/* Argument of find_file. */
struct tt_mapped {
	__u64 address; /* where user space has mapped the file */
	struct tt_file file;
	__u64 read_ahead; /* read-ahead window in pages, set by find_file */
};

/* Argument of read_table. */
struct tt_question {
	__u64 table;
	__u64 block; /* relative to the start of the file */
};
