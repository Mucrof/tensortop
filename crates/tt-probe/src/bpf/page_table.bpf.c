/*
 * Reads page table entries of the traced process. The CPU sets the accessed bit of an entry when it
 * loads the entry into its TLB, so the bit shows whether the page has been read or written since
 * the bit was last cleared. No file in /proc contains it: pagemap leaves it out, and smaps only has
 * a total for each mapping.
 *
 * This only reads, so it doesn't clear any bits. It works on x86-64, where the pages and page tables
 * have 4 KiB. On other architectures, the kernel doesn't have the variables that find_tables needs.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "page_table.h"

/* KERNEL(7.0, 7.4): kernel/bpf/helpers.c bpf_task_from_vpid, bpf_task_from_pid, bpf_task_release,
 * bpf_rcu_read_lock */
extern struct task_struct *bpf_task_from_vpid(__s32 vpid) __ksym __weak;
extern struct task_struct *bpf_task_from_pid(__s32 pid) __ksym;
extern void bpf_task_release(struct task_struct *task) __ksym;
extern void bpf_rcu_read_lock(void) __ksym;
extern void bpf_rcu_read_unlock(void) __ksym;

/* KERNEL(7.0, 7.4): include/uapi/asm-generic/errno-base.h */
#define ENOENT 2
#define ESRCH 3

/* KERNEL(7.0, 7.4): arch/x86/include/asm/pgtable_types.h _PAGE_PRESENT, _PAGE_ACCESSED, _PAGE_PSE */
#define IS_PRESENT 0x01ULL
#define IS_ACCESSED 0x20ULL
#define IS_HUGE_PAGE 0x80ULL /* only in the upper levels: maps memory instead of another table */

#define PAGE_SHIFT 12
#define TABLE_SHIFT 9 /* a table has 2^9 entries */
#define MAX_LEVELS 5

/* Only one request runs at a time. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_page_entries);
} page_entries SEC(".maps");

/* Values that the kernel sets during boot: the start of its mapping of all RAM, the start of its
 * array of struct page, the number of page frames, and the bits of an entry that contain an
 * address. */
static __u64 direct_map, vmemmap, frame_count, address_bits;
/* Position of the index into the top table within an address: 48 with five levels, otherwise 39. */
static __u32 top_shift;

/* Returns 0 or the error. Writes the address of the variable to the local variable "symbol". */
#define READ_KERNEL_VARIABLE(name, value)                                                          \
	(bpf_kallsyms_lookup_name(name, sizeof(name), 0, &symbol) ?:                               \
		 bpf_probe_read_kernel(&(value), sizeof(value), (void *)symbol))

/* Returns 0 if everything was found, -EPERM if the kernel hides its addresses from us, and -ENOENT
 * if this kernel isn't supported.
 * KERNEL(7.0, 7.4): arch/x86/kernel/head64.c page_offset_base, vmemmap_base, pgdir_shift,
 * mm/memblock.c max_pfn, arch/x86/mm/pgtable.c physical_mask,
 * kernel/bpf/syscall.c bpf_kallsyms_lookup_name */
static __noinline int find_tables(void)
{
	__u64 symbol = 0; /* Linux 6.7 doesn't accept a pointer to an uninitialized variable. */
	long error;

	if (address_bits)
		return 0;
	error = READ_KERNEL_VARIABLE("page_offset_base", direct_map) ?:
		READ_KERNEL_VARIABLE("vmemmap_base", vmemmap) ?:
		READ_KERNEL_VARIABLE("max_pfn", frame_count) ?:
		READ_KERNEL_VARIABLE("pgdir_shift", top_shift);
	if (error)
		return error;
	/* Excludes the bit that marks encrypted memory. A kernel without memory encryption doesn't
	 * have this variable. */
	if (READ_KERNEL_VARIABLE("physical_mask", address_bits))
		address_bits = (1ULL << 52) - 1;
	address_bits &= ~((1ULL << PAGE_SHIFT) - 1);
	return 0;
}

/* Returns whether a page belongs to a folio but isn't its first page. Bit 0 has the same meaning in
 * both versions of the field.
 * KERNEL(7.0, 7.4): include/linux/page-flags.h PageTail */
static __always_inline bool is_tail_page(__u64 frame)
{
	void *page = (void *)(vmemmap + frame * bpf_core_type_size(struct page));
	unsigned long value = 0;

	if (bpf_core_field_exists(((struct page *)0)->compound_info))
		bpf_core_read(&value, sizeof(value), &((struct page *)page)->compound_info);
	else
		bpf_core_read(&value, sizeof(value),
			      &((struct page___compound_head *)page)->compound_head);
	return value & 1;
}

/* State of the loops below. The verifier doesn't track the contents of global variables, so it
 * doesn't check the loops again for every possible value. "volatile" keeps the compiler from
 * holding a value in a register. */
static __u64 top_table, entry;
static volatile __u64 table, folio, folio_pages;
static volatile __u32 shift;

/*
 * Walks down the page tables to the entry that maps an address. The kernel can change or free a
 * table meanwhile, so the result can be wrong. Nothing depends on that here: reading a wrong address
 * fails or returns garbage, and every address is in the direct map, where reading has no side
 * effects, because it is checked against the number of page frames.
 *
 * Not static, so the verifier checks this function only once, on its own.
 */
__noinline int read_entry(struct tt_page_entries *entries, __u32 index)
{
	struct tt_page_entry *result;
	__u64 pages;
	int i;

	if (!entries)
		return 0;
	result = &entries->entry[index & (TT_MAX_ADDRESSES - 1)];
	result->pages = result->empty = result->frame = 0;
	result->folio = result->folio_pages = result->accessed = 0;
	table = top_table;
	shift = top_shift;
	entry = 0;
	bpf_for(i, 0, MAX_LEVELS) {
		__u64 slot = result->address >> shift & ((1 << TABLE_SHIFT) - 1);

		if (bpf_probe_read_kernel(&entry, sizeof(entry), (void *)(table + slot * 8)))
			return 0;
		if (!entry)
			result->empty = 1;
		if (!(entry & IS_PRESENT) || (entry & address_bits) >> PAGE_SHIFT >= frame_count)
			return 0;
		if (shift <= PAGE_SHIFT || entry & IS_HUGE_PAGE)
			break;
		table = direct_map + (entry & address_bits);
		shift -= TABLE_SHIFT;
	}
	pages = 1ULL << (shift - PAGE_SHIFT);
	/* The lowest address bit in the entry of a huge page has another meaning. */
	folio = ((entry & address_bits) >> PAGE_SHIFT & ~(pages - 1)) |
		(result->address >> PAGE_SHIFT & (pages - 1));
	result->pages = pages;
	result->frame = folio;
	result->accessed = !!(entry & IS_ACCESSED);
	/* A folio with 2^n pages starts at a multiple of 2^n. So clearing the lowest bit that is set
	 * leads to the first page, and only visits pages of the same folio before that. */
	bpf_for(i, 0, 32) {
		if (!is_tail_page(folio))
			break;
		folio &= folio - 1;
	}
	result->folio = folio;
	/* For the same reason, the page after a folio is never a tail page. The folio has at least as
	 * many pages as the entry. */
	folio_pages = pages;
	bpf_for(i, 0, 32) {
		if (!is_tail_page(folio + folio_pages))
			break;
		folio_pages <<= 1;
	}
	result->folio_pages = folio_pages;
	return 0;
}

/* Called by user space. Returns -ESRCH if the process has exited, or an error of find_tables. */
SEC("syscall")
int read_page_table(struct tt_page_table_request *request)
{
	struct tt_page_entries *entries;
	struct mm_struct *mm = 0;
	struct task_struct *task;
	__u32 key = 0, pending = 0;
	int i, error;

	entries = bpf_map_lookup_elem(&page_entries, &key);
	if (!entries)
		return -ENOENT;
	error = find_tables();
	if (error)
		return error;
	/* The first one uses the PID namespace of the caller, the second one the initial namespace.
	 * They only differ in a container. Linux 6.12 doesn't have the first one. */
	if (bpf_ksym_exists(bpf_task_from_vpid))
		task = bpf_task_from_vpid((__s32)request->pid);
	else
		task = bpf_task_from_pid((__s32)request->pid);
	if (!task)
		return -ESRCH;
	/* The kernel frees page tables only after an RCU grace period, except for the top one.
	 * KERNEL(7.0, 7.4): mm/mmu_gather.c tlb_remove_table */
	bpf_rcu_read_lock();
	error = bpf_core_read(&mm, sizeof(mm), &task->mm) || !mm ||
		bpf_core_read(&top_table, sizeof(top_table), &mm->pgd);
	if (!error) {
		/* The kernel raises this number whenever it removes entries. When it unmaps a
		 * range, it only does so after it has released the lock of the table, so another
		 * thread can already have created an entry again.
		 * KERNEL(7.0, 7.4): arch/x86/include/asm/tlbflush.h inc_mm_tlb_gen,
		 * mm/mmu_gather.c tlb_gather_mmu */
		bpf_core_read(&entries->flushes_before, sizeof(__u64),
			      &mm->context.tlb_gen.counter);
		bpf_for(i, 0, (int)request->count)
			read_entry(entries, i);
		bpf_core_read(&pending, sizeof(pending), &mm->tlb_flush_pending.counter);
		bpf_core_read(&entries->flushes_after, sizeof(__u64),
			      &mm->context.tlb_gen.counter);
		entries->flushes_after += pending;
	}
	bpf_rcu_read_unlock();
	bpf_task_release(task);
	return error ? -ESRCH : 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
