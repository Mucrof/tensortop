/*
 * Traces the page cache events of the model files. Each event sets bits for its pages in one of two
 * sets, see periods.h.
 *
 * These programs are loaded after the engine probes and share the "periods" map with them. Like the
 * probes, they use at most 48 bytes of stack, see build.rs.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "pages.h"
#include "periods.h"

/* KERNEL(7.0, 7.4): kernel/bpf/helpers.c bpf_rcu_read_lock */
extern void bpf_rcu_read_lock(void) __ksym;
extern void bpf_rcu_read_unlock(void) __ksym;

/* User space sets the number of entries: one per 4,096 pages of each file. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_block);
} blocks SEC(".maps");

/* One entry per 64 blocks. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_touched);
} touched SEC(".maps");

/* One entry per file. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_counts);
} counts SEC(".maps");

/* One entry per file. Only find_file writes to this map. */
struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 1);
	__type(key, struct tt_file_id);
	__type(value, struct tt_file);
} files SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_table);
} answer SEC(".maps");

/*
 * Records an event for some pages of one word.
 *
 * Events of the same page never overlap, because the kernel holds the folio lock or the i_pages
 * lock while it reports them. So the bits always show the latest event of a page, and it is safe to
 * test them before changing them. Other pages of the same word can have events at the same time,
 * which is why every change is an atomic operation.
 * KERNEL(7.0, 7.4): mm/filemap.c __filemap_add_folio, filemap_add_folio, __filemap_remove_folio, delete_from_page_cache_batch
 */
static __always_inline void note(struct tt_bits *bits, __u32 word, __u64 pages, __u64 first, bool added)
{
	word &= TT_BLOCK_WORDS - 1;
	if (!added) {
		__sync_fetch_and_or(&bits->gone[word], pages);
		return;
	}
	__sync_fetch_and_or(&bits->read[word], pages);
	if (bits->gone[word] & pages)
		__sync_fetch_and_and(&bits->gone[word], ~pages);
	if (bits->first[word] & pages & ~first)
		__sync_fetch_and_and(&bits->first[word], ~pages | first);
	if (first)
		__sync_fetch_and_or(&bits->first[word], first);
}

/* This function and the next one are not inlined, because the caller has no stack space left. */
static __noinline void count_added(__u32 file, __u64 target, __u64 period, __u64 pages)
{
	struct tt_counts *of = bpf_map_lookup_elem(&counts, &file);

	if (!of)
		return;
	__sync_fetch_and_add(&of->set[period & 1].pages, pages);
	if (bpf_get_current_pid_tgid() >> 32 != target)
		__sync_fetch_and_add(&of->set[period & 1].by_others, pages);
}

static __noinline void touch(__u32 block, __u64 period)
{
	__u32 at = block / 64;
	__u64 bit = 1ULL << (block & 63);
	struct tt_touched *of = bpf_map_lookup_elem(&touched, &at);

	/* The bit is already set for most events. */
	if (of && !(READ_ONCE(of->set[period & 1]) & bit))
		__sync_fetch_and_or(&of->set[period & 1], bit);
}

/* Start of the kernel's array of struct page (vmemmap). 0 if unknown. */
static __u64 frames;

/*
 * Returns whether a page belongs to a different file with the same inode and device number. This
 * happens on btrfs, where every subvolume has its own inode numbers, but the events contain the
 * device number of the whole file system.
 *
 * The address of a folio follows from the page frame number, and the folio points to the
 * address_space of its file. If the index in the folio doesn't match the event, the array of struct
 * page isn't where we expect it, and the inode and device number have to be enough.
 * KERNEL(7.0, 7.4): include/asm-generic/memory_model.h __pfn_to_page
 */
static __always_inline bool is_another(__u64 table, __u64 frame, __u64 index)
{
	struct folio *unit = (struct folio *)(frames + frame * bpf_core_type_size(struct page));
	__u64 value = 0;

	if (!frames || bpf_core_read(&value, sizeof(value), &unit->index) || value != index)
		return false;
	return !bpf_core_read(&value, sizeof(value), &unit->mapping) && value != table;
}

/* Returns the traced file that a page belongs to, or null. This runs for the pages of all files on
 * the system. Not inlined, because the caller has no stack space left. */
static __noinline struct tt_file *the_file(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	struct tt_file_id id = { ctx->i_ino, ctx->s_dev };
	struct tt_file *file = bpf_map_lookup_elem(&files, &id);

	return file && !is_another(file->table, ctx->pfn, ctx->index) ? file : 0;
}

static __always_inline int changed(struct trace_event_raw_mm_filemap_op_page_cache *ctx, bool added)
{
	struct tt_file *file = the_file(ctx);
	struct tt_periods *p;
	struct tt_block *block;
	__u64 index, period;
	__u32 order, key, i;

	if (!file)
		return 0;
	p = the_periods();
	if (!p)
		return 0;
	index = ctx->index;
	order = ctx->order;
	key = (__u32)(file->first_block + index / TT_BLOCK_PAGES);
	/* The event can't be recorded if the folio is too large or misaligned, or if the page is
	 * beyond the end that the file had when tracing started. */
	block = order > TT_LARGEST_ORDER || index & ((1ULL << order) - 1) || index / TT_BLOCK_PAGES >= file->blocks
			? 0
			: bpf_map_lookup_elem(&blocks, &key);
	if (!block) {
		__sync_fetch_and_add(&p->missed, 1);
		return 0;
	}
	if (!enter(p, &period))
		return 0;
	if (added)
		count_added((__u32)file->number, p->target, period, 1ULL << order);
	touch(key, period);
	/* A folio with fewer than 64 pages is within one word. A larger one covers whole words. */
	if (order < 6) {
		note(&block->set[period & 1], index >> 6, ((1ULL << (1U << order)) - 1) << (index & 63), 1ULL << (index & 63), added);
	} else {
		for (i = 0; i < 1U << (TT_LARGEST_ORDER - 6) && i < 1U << (order - 6); i++)
			note(&block->set[period & 1], (__u32)(index >> 6) + i, ~0ULL, i == 0, added);
	}
	leave(p, period);
	return 0;
}

/* These are classic tracepoint programs, which run with preemption disabled. Raw tracepoint
 * programs can be preempted, and the kernel then skips an event that triggers the same program on
 * that CPU. */
SEC("tp/filemap/mm_filemap_add_to_page_cache")
int on_added(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	return changed(ctx, true);
}

SEC("tp/filemap/mm_filemap_delete_from_page_cache")
int on_removed(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	return changed(ctx, false);
}

/* Results of the callback below. Only one find_file request runs at a time. */
static struct tt_file_id found;
static __u64 table_of_found;
static __u64 read_ahead_of_found;

static long look(struct task_struct *task, struct vm_area_struct *vma, void *ctx)
{
	struct file *file = vma->vm_file;

	(void)task;
	(void)ctx;
	if (!file)
		return 0;
	found.ino = file->f_inode->i_ino;
	found.dev = file->f_inode->i_sb->s_dev;
	table_of_found = (__u64)file->f_mapping;
	/* The read-ahead setting that the disk had when the file was opened, unless posix_fadvise
	 * has changed it since.
	 * KERNEL(7.0, 7.4): mm/readahead.c file_ra_state_init, mm/fadvise.c generic_fadvise */
	read_ahead_of_found = file->f_ra.ra_pages;
	return 0;
}

/*
 * Called by user space, once per file. Finds out which inode and device number the page cache
 * events contain for the file that is mapped at this address, and starts tracing it. This also
 * works on file systems where stat() returns other numbers. Two files with the same numbers can't
 * both be traced.
 */
SEC("syscall")
int find_file(struct tt_mapped *mapped)
{
	/* A copy, because bpf_map_update_elem doesn't accept a pointer into the argument. */
	struct tt_file file = mapped->file;
	__u64 at;
	long failed;

	table_of_found = 0;
	failed = bpf_find_vma(bpf_get_current_task_btf(), mapped->address, look, 0, 0);
	if (failed)
		return failed;
	mapped->file.table = file.table = table_of_found;
	mapped->read_ahead = read_ahead_of_found;
	if (!file.table)
		return 0;
	/* KERNEL(7.0, 7.4): arch/x86/kernel/head64.c vmemmap_base.
	 * Other architectures don't have this variable. */
	if (!frames && !bpf_kallsyms_lookup_name("vmemmap_base", sizeof("vmemmap_base"), 0, &at))
		bpf_probe_read_kernel(&frames, sizeof(frames), (void *)at);
	return bpf_map_update_elem(&files, &found, &file, BPF_NOEXIST);
}

/*
 * The two lowest bits of an xarray entry contain its type. The first entry of a folio points to it,
 * and the others are siblings that refer to the first one. When the folio is evicted, the siblings
 * stay, and the first entry becomes a shadow entry.
 * KERNEL(7.0, 7.4): include/linux/xarray.h xa_is_value, xa_is_internal, xa_is_node, xa_to_node, xa_is_sibling
 * KERNEL(7.0, 7.4): mm/filemap.c page_cache_delete, lib/xarray.c xas_store
 */
#define IS_INTERNAL(entry) (((entry) & 3) == 2)
#define IS_NODE(entry) (IS_INTERNAL(entry) && (entry) > 4096)
#define NODE(entry) ((struct xa_node *)((entry) - 2))
#define IS_UNIT(entry) ((entry) && ((entry) & 3) == 0)
#define IS_SAME_AS_BEFORE(entry) (IS_INTERNAL(entry) && (entry) < (63 << 2 | 2))

/* Copies of the slots of two nodes, and the shift of the node that go_down returns: each of its
 * slots covers 2^level pages. Only one read_table request runs at a time. */
static __u64 upper[64], lower[64], level;

/*
 * State of the last entry that wasn't a sibling: whether it was a folio, and whether that folio was
 * up to date. Each is either 0 or has all bits set.
 *
 * These are global variables because of the verifier. It tracks the possible values of registers
 * and stack slots, and the loops below would then exceed its limit of one million instructions on
 * kernel 6.12. It doesn't track the contents of global variables.
 */
static volatile __u64 present, ready;
static unsigned long flags;

static __always_inline void look_at(__u64 entry)
{
	present = ready = 0;
	if (!IS_UNIT(entry))
		return;
	present = ~0ULL;
	if (bpf_core_field_exists(((struct folio *)0)->flags.f))
		bpf_core_read(&flags, sizeof(flags), &((struct folio *)entry)->flags.f);
	else
		bpf_core_read(&flags, sizeof(flags), &((struct folio___with_a_number *)entry)->flags);
	if (flags >> bpf_core_enum_value(enum pageflags, PG_uptodate) & 1)
		ready = ~0ULL;
}

/* Walks down to the node that has one slot per word of the block, or as far as the tree goes. */
static __noinline __u64 go_down(struct address_space *file, __u64 index)
{
	__u64 entry = 0;
	__u8 shift = 0;
	int i;

	bpf_core_read(&entry, sizeof(entry), &file->i_pages.xa_head);
	bpf_for(i, 0, 11) {
		if (!IS_NODE(entry))
			break;
		bpf_core_read(&shift, sizeof(shift), &NODE(entry)->shift);
		/* Pages beyond the range of the root node are not cached. */
		if (shift > 58 || (i == 0 && index >> shift > 63))
			return 0;
		if (shift <= 6)
			break;
		bpf_core_read(&entry, sizeof(entry), &NODE(entry)->slots[index >> shift & 63]);
	}
	level = shift;
	return entry;
}

/*
 * Reads the 64 pages of a word from the node that has one slot per page.
 *
 * This function and the next one are not static, so the verifier checks each of them once, on its
 * own. It would check a static function again for every state of the caller.
 */
__noinline int read_word(struct tt_table *table, __u32 word, __u64 node)
{
	int i;

	word &= TT_BLOCK_WORDS - 1;
	if (!table || bpf_core_read(lower, sizeof(lower), &NODE(node)->slots))
		return 0;
	look_at(0);
	bpf_for(i, 0, 64) {
		__u64 entry = lower[i & 63], page = 1ULL << (i & 63);

		if (!IS_SAME_AS_BEFORE(entry)) {
			look_at(entry);
			table->first[word] |= present & page;
		}
		table->present[word] |= present & page;
		table->ready[word] |= ready & page;
	}
	return 0;
}

/* Reads the words of a block from the node that has one slot per word. */
__noinline int read_words(struct tt_table *table, __u64 node)
{
	int i;

	if (!table || bpf_core_read(upper, sizeof(upper), &NODE(node)->slots))
		return 0;
	look_at(0);
	bpf_for(i, 0, 64) {
		__u64 entry = upper[i & 63];

		if (IS_NODE(entry)) {
			read_word(table, i, entry);
			/* A node has no siblings. */
			look_at(0);
			continue;
		}
		if (!IS_SAME_AS_BEFORE(entry)) {
			look_at(entry);
			table->first[i & 63] = present & 1;
		}
		table->present[i & 63] = present;
		table->ready[i & 63] = ready;
	}
	return 0;
}

/*
 * Called by user space. Reads which pages of a block are in the page cache, and in which folios,
 * without changing anything. mincore() isn't enough for this, because it doesn't distinguish a
 * missing page from one that is still being read, and doesn't report folios.
 */
SEC("syscall")
int read_table(struct tt_question *question)
{
	__u64 block = question->block, entry;
	struct tt_table *table;
	__u32 only = 0;
	int i;

	table = bpf_map_lookup_elem(&answer, &only);
	/* This code only works with 64 slots per node. Kernels with CONFIG_BASE_SMALL have 16. */
	if (!table || bpf_core_field_size(((struct xa_node *)0)->slots) != sizeof(upper))
		return 1;
	bpf_for(i, 0, TT_BLOCK_WORDS) {
		table->present[i & 63] = 0;
		table->ready[i & 63] = 0;
		table->first[i & 63] = 0;
	}
	bpf_rcu_read_lock();
	entry = go_down((struct address_space *)question->table, block * TT_BLOCK_PAGES);
	if (IS_NODE(entry)) {
		if (level == 6)
			read_words(table, entry);
		else if (level == 0)
			read_word(table, 0, entry); /* the tree covers at most 64 pages */
	} else if (IS_UNIT(entry) && block == 0) {
		/* If only the first page is cached, there is no node, and the root entry points to
		 * its folio. */
		look_at(entry);
		table->present[0] = present & 1;
		table->first[0] = present & 1;
		table->ready[0] = ready & 1;
	}
	bpf_rcu_read_unlock();
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
