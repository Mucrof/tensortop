/* The kernel types that the eBPF programs use. They are written by hand, because a generated
 * vmlinux.h would have 3.5 MB. */
#pragma once
#define __VMLINUX_H__ /* makes libbpf's macros use the kernel's register names */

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
/* Used by libbpf's helper declarations. */
typedef __u16 __be16;
typedef __u32 __be32;
typedef __u32 __wsum;

/* KERNEL(7.0, 7.4): include/uapi/linux/bpf.h enum bpf_map_type, BPF_ANY, BPF_NOEXIST,
 * BPF_F_NO_PREALLOC, BPF_F_MMAPABLE, BPF_LOCAL_STORAGE_GET_F_CREATE, BPF_RB_NO_WAKEUP,
 * BPF_RB_FORCE_WAKEUP, BPF_RB_AVAIL_DATA, struct bpf_iter_num, struct bpf_pidns_info */
enum bpf_map_type {
	BPF_MAP_TYPE_HASH = 1,
	BPF_MAP_TYPE_ARRAY = 2,
	BPF_MAP_TYPE_RINGBUF = 27,
	BPF_MAP_TYPE_TASK_STORAGE = 29,
};
enum { BPF_ANY = 0, BPF_NOEXIST = 1 };
enum { BPF_F_NO_PREALLOC = 1 << 0, BPF_F_MMAPABLE = 1 << 10 };
enum { BPF_LOCAL_STORAGE_GET_F_CREATE = 1 << 0 };
enum { BPF_RB_NO_WAKEUP = 1, BPF_RB_FORCE_WAKEUP = 2 };
enum { BPF_RB_AVAIL_DATA = 0 };

struct bpf_iter_num {
	__u64 __opaque[1];
} __attribute__((aligned(8)));

struct bpf_pidns_info {
	__u32 pid;
	__u32 tgid;
};

/* From here on, only the names and types of the fields have to be right: libbpf adjusts every
 * access to the struct layout of the running kernel (CO-RE). A program that uses a missing field
 * fails to load. */
#pragma clang attribute push(__attribute__((preserve_access_index)), apply_to = record)

/* KERNEL(7.0, 7.4): arch/x86/include/asm/ptrace.h struct pt_regs */
struct pt_regs {
	unsigned long di, si, dx, cx, r9, r10, ax, sp, ip;
};

/* KERNEL(7.0, 7.4): include/trace/events/filemap.h mm_filemap_op_page_cache.
 * The order of the fields differs between the two. */
struct trace_event_raw_mm_filemap_op_page_cache {
	unsigned long pfn;
	unsigned long i_ino;
	unsigned long index;
	__u32 s_dev;
	unsigned char order;
};

/* KERNEL(7.0, 7.4): fs/iomap/trace.h iomap_dio_rw_begin, iomap_dio_complete */
struct trace_event_raw_iomap_dio_rw_begin {
	__u32 dev;
	unsigned long ino;
	__s64 isize;
	__s64 pos;
	unsigned long count;
	unsigned long done_before;
	int ki_flags;
	bool aio;
};

struct trace_event_raw_iomap_dio_complete {
	__u32 dev;
	unsigned long ino;
	__s64 isize;
	__s64 pos;
	int ki_flags;
	bool aio;
	__s64 ret;
};

/* KERNEL(7.0, 7.4): include/linux/xarray.h. The index of a file's cached pages. */
struct xarray {
	void *xa_head;
};

struct xa_node {
	unsigned char shift;
	void *slots[64];
};

/* KERNEL(7.0, 7.4): include/linux/fs.h, include/linux/mm_types.h.
 * The path from a mapping to the cached pages of its file. */
struct super_block {
	__u32 s_dev;
	unsigned long s_magic;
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

/* KERNEL(7.0, 7.4): include/linux/types.h atomic_t, atomic64_t */
typedef struct {
	int counter;
} atomic_t;

typedef struct {
	__s64 counter;
} atomic64_t;

/* KERNEL(7.0, 7.4): arch/x86/include/asm/mmu.h mm_context_t */
typedef struct {
	atomic64_t tlb_gen;
} mm_context_t;

/* The path from a process to its top page table. */
struct mm_struct {
	void *pgd;
	atomic_t tlb_flush_pending;
	mm_context_t context;
};

struct task_struct {
	int pid;
	struct mm_struct *mm;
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

/* KERNEL(7.4): include/linux/mm_types.h struct page */
struct page {
	unsigned long compound_info;
};

/* KERNEL(6.12, 7.0): the field has another name there. libbpf ignores the part of a type name that
 * starts with three underscores. */
struct page___compound_head {
	unsigned long compound_head;
};

/* KERNEL(6.12): include/linux/mm_types.h struct folio. There the field is a plain integer. */
struct folio___plain_flags {
	unsigned long flags;
};

#pragma clang attribute pop

/* KERNEL(7.0, 7.4): include/linux/page-flags.h enum pageflags.
 * libbpf inserts the value of the running kernel. */
enum pageflags { PG_uptodate = 3 };
