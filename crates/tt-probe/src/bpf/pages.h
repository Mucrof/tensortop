/* What the programs for the page cache and user space share, besides the periods. User space has the same in src/pages.rs. */
#pragma once

/*
 * The largest unit in which the kernel keeps pages has 2^11 of them, and a unit begins at a multiple of its size. So no unit
 * crosses the border between two blocks.
 * KERNEL(7.0, 7.4): include/linux/pagemap.h MAX_PAGECACHE_ORDER
 */
#define TT_BLOCK_PAGES 4096
#define TT_BLOCK_WORDS 64
#define TT_LARGEST_ORDER 11

/* What one set says about the pages of one block: one bit per page. */
struct tt_bits {
	__u64 read[TT_BLOCK_WORDS];  /* the page was added in this period */
	__u64 gone[TT_BLOCK_WORDS];  /* the last thing that happened to the page in this period was its removal */
	__u64 first[TT_BLOCK_WORDS]; /* the page is the first of its unit. Holds only where "read" is set */
};

struct tt_block {
	struct tt_bits set[2];
};

/* Of 64 blocks those in which something was noted. All others need not be looked at when a set is taken. */
struct tt_touched {
	__u64 set[2];
};

/* How many pages of a file were added. One that was dropped and added again in the same period counts twice. */
struct tt_added {
	__u64 pages;
	__u64 by_others; /* how many of these by another process than the target */
};

struct tt_counts {
	struct tt_added set[2];
};

/* What the kernel's own table of a file's pages says about one block. Filled on request. */
struct tt_table {
	__u64 present[TT_BLOCK_WORDS]; /* the table holds the page. Its bytes may still be on their way */
	__u64 ready[TT_BLOCK_WORDS];   /* and its bytes have arrived */
	__u64 first[TT_BLOCK_WORDS];   /* the page is the first of its unit */
};

/* A file, as the events name it. */
struct tt_file_id {
	__u64 ino;
	__u64 dev;
};

/* Where its pages stand among the blocks, and its counts among those of all files. */
struct tt_file {
	__u64 first_block;
	__u64 blocks;
	__u64 number;
	__u64 table; /* the address of the kernel's table of its pages. This is the answer of find_file */
};

/* What find_file is asked. */
struct tt_mapped {
	__u64 address; /* where user space has mapped the file */
	struct tt_file file;
	__u64 read_ahead; /* how many pages the kernel reads ahead in it. This is an answer too */
};

/* What read_table is asked. */
struct tt_question {
	__u64 table;
	__u64 block; /* counted from the start of the file */
};
