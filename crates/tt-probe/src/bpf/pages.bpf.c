/*
 * Follows some files through the kernel's page cache. What happens to a page becomes a bit in one of two sets, see periods.h.
 *
 * The programs are loaded after those that sit on the engine and share the periods with them. Like these, they use at most 48
 * bytes of stack, see build.rs.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "pages.h"
#include "periods.h"

/* KERNEL(7.0, 7.4): kernel/bpf/helpers.c bpf_rcu_read_lock */
extern void bpf_rcu_read_lock(void) __ksym;
extern void bpf_rcu_read_unlock(void) __ksym;

/* User space sets the number of entries: one for every 4,096 pages of each file. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_block);
} blocks SEC(".maps");

/* One for every 64 of those. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_touched);
} touched SEC(".maps");

/* One for each file. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_counts);
} counts SEC(".maps");

/* And here again. Only find_file writes into it. */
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
 * Notes what has happened to the pages of one word. For one page the events come one after the other, and the program of one has
 * ended before the next begins, because the kernel holds the lock of the unit, or that of the table, in between. So the bits of a
 * page always show the last event. Neighbours in the same word can change at the same time, therefore every change of a bit is an
 * atomic operation. A look before the change is safe: nobody else changes the bits of these pages now.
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

/* This function and the next one have a stack of their own, because that of their caller is full. */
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

	/* Most events hit a block that others have hit in the same period. */
	if (of && !(READ_ONCE(of->set[period & 1]) & bit))
		__sync_fetch_and_or(&of->set[period & 1], bit);
}

/* Where the kernel's records of all page frames begin. Zero when it does not say so. */
static __u64 frames;

/*
 * Whether a page belongs to another file than the one with this table. On btrfs every subvolume counts its files anew, and the
 * events name them all by the device of the whole file system. But the record of a unit says which file it belongs to, and where
 * it lies follows from the number of its first page frame. When the record has another place in the file than the event, the
 * records are not where they were looked for, and then the numbers of the file have to do.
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

/* The file that a page belongs to, when it is one of those that are followed. The pages of all files come by here. This function
 * has a stack of its own, because that of its caller is full. */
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
	/* A unit that is too large or lies crooked, or a page behind the end that the file had at the start. */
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
	/* A unit of fewer than 64 pages lies inside one word. A larger one fills whole words. */
	if (order < 6) {
		note(&block->set[period & 1], index >> 6, ((1ULL << (1U << order)) - 1) << (index & 63), 1ULL << (index & 63), added);
	} else {
		for (i = 0; i < 1U << (TT_LARGEST_ORDER - 6) && i < 1U << (order - 6); i++)
			note(&block->set[period & 1], (__u32)(index >> 6) + i, ~0ULL, i == 0, added);
	}
	leave(p, period);
	return 0;
}

/* The oldest kind of tracepoint program. The newer ones can be interrupted by themselves, and the kernel then drops the second
 * run. */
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

/* What was found out about the file at an address. Only one thread asks at a time. */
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
	/* What the disk was set to when the file was opened, unless somebody has given advice about it since.
	 * KERNEL(7.0, 7.4): mm/readahead.c file_ra_state_init, mm/fadvise.c generic_fadvise */
	read_ahead_of_found = file->f_ra.ra_pages;
	return 0;
}

/*
 * Runs on request, once for each file. Finds out how the page events name the file that user space has mapped at this address, and
 * from then on it is followed. Asked this way it also fits file systems on which "stat" gives other numbers. Two files with the
 * same numbers cannot both be followed.
 */
SEC("syscall")
int find_file(struct tt_mapped *mapped)
{
	/* The kernel does not take the question itself as the value of a map. */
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
	/* KERNEL(7.0, 7.4): arch/x86/kernel/head64.c vmemmap_base. Other processors have no such variable. */
	if (!frames && !bpf_kallsyms_lookup_name("vmemmap_base", sizeof("vmemmap_base"), 0, &at))
		bpf_probe_read_kernel(&frames, sizeof(frames), (void *)at);
	return bpf_map_update_elem(&files, &found, &file, BPF_NOEXIST);
}

/*
 * The entries of the kernel's table are pointers whose two lowest bits say what they are. The first entry of a unit points to it.
 * The others only say where the first one is, and they stay when the unit is evicted: then the first one is a note about that.
 * KERNEL(7.0, 7.4): include/linux/xarray.h xa_is_value, xa_is_internal, xa_is_node, xa_to_node, xa_is_sibling
 * KERNEL(7.0, 7.4): mm/filemap.c page_cache_delete, lib/xarray.c xas_store
 */
#define IS_INTERNAL(entry) (((entry) & 3) == 2)
#define IS_NODE(entry) (IS_INTERNAL(entry) && (entry) > 4096)
#define NODE(entry) ((struct xa_node *)((entry) - 2))
#define IS_UNIT(entry) ((entry) && ((entry) & 3) == 0)
#define IS_SAME_AS_BEFORE(entry) (IS_INTERNAL(entry) && (entry) < (63 << 2 | 2))

/* One node of the table, copied, and how many pages an entry in it stands for, as a power of two. Only one thread asks at a time. */
static __u64 upper[64], lower[64], level;

/*
 * What the last entry said that did not only repeat the one before: whether it was a unit, and whether its bytes had arrived. All
 * bits are set for yes. These stand in memory because of the kernel's checker. It goes through a program, and every value that a
 * register or a place on the stack can have is a case of its own. A loop then has so many cases that kernel 6.12 gives up after a
 * million steps. About memory it assumes nothing.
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

/* Down to the node that has one entry for each word of the block, or as far as the table goes. */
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
		/* The uppermost node ends the table: the pages behind it are not there. */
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
 * The 64 pages of one word, from the node that holds one entry for each. This function and the next one are not static, so the
 * kernel checks each of them once and by itself. A static one it checks anew for every case that its caller can be in.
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

/* The words of a block, from the node that holds one entry for each. */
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
			/* Only what is no node is ever repeated. */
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
 * Runs on request. Reads from the kernel's own table which pages of one block it holds, and in which units. It changes nothing. The
 * page cache can be asked about its pages by a system call too. But that answer does not tell a page that is absent from one whose
 * read has not ended, and it says nothing about the units.
 */
SEC("syscall")
int read_table(struct tt_question *question)
{
	__u64 block = question->block, entry;
	struct tt_table *table;
	__u32 only = 0;
	int i;

	table = bpf_map_lookup_elem(&answer, &only);
	/* Another number of places in a node would mean another table. */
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
			read_word(table, 0, entry); /* a table of at most 64 pages */
	} else if (IS_UNIT(entry) && block == 0) {
		/* A table that holds nothing but the first page has no node. */
		look_at(entry);
		table->present[0] = present & 1;
		table->first[0] = present & 1;
		table->ready[0] = ready & 1;
	}
	bpf_rcu_read_unlock();
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
