/* The kernel types that the programs need, written by hand instead of a generated vmlinux.h of 3.5 MB. */
#pragma once
#define __VMLINUX_H__ /* libbpf's macros then use the kernel's names of the registers */

typedef unsigned char __u8;
typedef unsigned short __u16;
typedef unsigned int __u32;
typedef unsigned long long __u64;
typedef signed char __s8;
typedef short __s16;
typedef int __s32;
typedef long long __s64;
typedef _Bool bool;
enum { false = 0, true = 1 };
/* libbpf's list of helpers names these three. */
typedef __u16 __be16;
typedef __u32 __be32;
typedef __u32 __wsum;

/* KERNEL(7.0, 7.4): include/uapi/linux/bpf.h enum bpf_map_type, BPF_NOEXIST, BPF_F_MMAPABLE, BPF_RB_NO_WAKEUP, BPF_RB_FORCE_WAKEUP,
 * BPF_RB_AVAIL_DATA, struct bpf_iter_num */
enum bpf_map_type { BPF_MAP_TYPE_HASH = 1, BPF_MAP_TYPE_ARRAY = 2, BPF_MAP_TYPE_RINGBUF = 27 };
enum { BPF_NOEXIST = 1 };
enum { BPF_F_MMAPABLE = 1 << 10 };
enum { BPF_RB_NO_WAKEUP = 1, BPF_RB_FORCE_WAKEUP = 2 };
enum { BPF_RB_AVAIL_DATA = 0 };

struct bpf_iter_num {
	__u64 __opaque[1];
} __attribute__((aligned(8)));

/* The loader puts the real place of every field into the programs, so only names and kinds have to be right from here on. When a
 * field is gone, it refuses. */
#pragma clang attribute push(__attribute__((preserve_access_index)), apply_to = record)

/* KERNEL(7.0, 7.4): arch/x86/include/asm/ptrace.h struct pt_regs */
struct pt_regs {
	unsigned long di, si, ax, sp, ip;
};

/* KERNEL(7.0, 7.4): include/trace/events/filemap.h mm_filemap_op_page_cache. The order of the fields differs between the two. */
struct trace_event_raw_mm_filemap_op_page_cache {
	unsigned long pfn;
	unsigned long i_ino;
	unsigned long index;
	__u32 s_dev;
	unsigned char order;
};

/* KERNEL(7.0, 7.4): include/linux/xarray.h. The table of pages of a file. */
struct xarray {
	void *xa_head;
};

struct xa_node {
	unsigned char shift;
	void *slots[64];
};

/* KERNEL(7.0, 7.4): include/linux/fs.h, include/linux/mm_types.h. How to get from a mapping of ours to the file's pages. */
struct super_block {
	__u32 s_dev;
};

struct inode {
	unsigned long i_ino;
	struct super_block *i_sb;
};

struct address_space {
	struct xarray i_pages;
};

struct file_ra_state {
	unsigned int ra_pages;
};

struct file {
	struct address_space *f_mapping;
	struct inode *f_inode;
	struct file_ra_state f_ra;
};

struct vm_area_struct {
	struct file *vm_file;
};

struct task_struct {
	int pid;
};

/* KERNEL(7.0, 7.4): include/linux/mm_types.h struct folio, memdesc_flags_t */
typedef struct {
	unsigned long f;
} memdesc_flags_t;

struct folio {
	memdesc_flags_t flags;
	struct address_space *mapping;
	unsigned long index;
};

/* KERNEL(7.0, 7.4): include/linux/mm_types.h. Only its size counts. */
struct page {
	unsigned long flags;
};

/* KERNEL(6.12): include/linux/mm_types.h struct folio. The same field is a plain number there. For the loader a name ends before
 * three underscores. */
struct folio___with_a_number {
	unsigned long flags;
};

#pragma clang attribute pop

/* KERNEL(7.0, 7.4): include/linux/page-flags.h enum pageflags. The loader puts in the kernel's own number. */
enum pageflags { PG_uptodate = 3 };
