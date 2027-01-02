/*
 * Traces the page cache events of the model files, and their reads with direct I/O, which bypass
 * the page cache. Each event sets bits for its pages in one of two sets, see intervals.h.
 *
 * These programs are loaded after the engine probes and share the "intervals" map with them. Like
 * the probes, they use at most 48 bytes of stack, see build.rs.
 */
#include "kernel_types.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "pages.h"
#include "intervals.h"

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
	__type(value, struct tt_dirty_blocks);
} dirty_blocks SEC(".maps");

/* One entry per file. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_page_counts);
} page_counts SEC(".maps");

/* One or two entries per file, see find_file. Only find_file and forget_file write to this map. */
struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 1);
	__type(key, struct tt_file_id);
	__type(value, struct tt_file);
} files SEC(".maps");

/* The read with direct I/O that a thread of the target has begun. If it ends without an event, the
 * next read of the thread replaces it. This isn't an LRU map, because with more than eight CPUs,
 * kernels before 6.16 replace entries that are still in use.
 * KERNEL(6.12): kernel/bpf/bpf_lru_list.c bpf_common_lru_pop_free */
struct {
	__uint(type, BPF_MAP_TYPE_TASK_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct tt_direct_read);
} direct_reads SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(map_flags, BPF_F_MMAPABLE);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct tt_query_result);
} query_result SEC(".maps");

/*
 * Records an event for some pages of one word.
 *
 * Events of the same page never overlap, because the kernel holds the folio lock or the i_pages
 * lock while it reports them. So the bits always show the latest event of a page, and it is safe to
 * test them before changing them. Other pages of the same word can have events at the same time,
 * which is why every change is an atomic operation.
 * KERNEL(7.0, 7.4): mm/filemap.c __filemap_add_folio, filemap_add_folio, __filemap_remove_folio,
 * delete_from_page_cache_batch
 */
static __always_inline void record_pages(struct tt_page_bits *bits, __u32 word, __u64 pages,
					 __u64 folio_starts, bool added)
{
	word &= TT_BLOCK_WORDS - 1;
	if (!added) {
		__sync_fetch_and_or(&bits->evicted[word], pages);
		return;
	}
	__sync_fetch_and_or(&bits->read[word], pages);
	if (bits->evicted[word] & pages)
		__sync_fetch_and_and(&bits->evicted[word], ~pages);
	if (bits->folio_starts[word] & pages & ~folio_starts)
		__sync_fetch_and_and(&bits->folio_starts[word], ~pages | folio_starts);
	if (folio_starts)
		__sync_fetch_and_or(&bits->folio_starts[word], folio_starts);
}

/* This function and the next two are not inlined, because the caller has no stack space left. */

/* Returns whether the current thread belongs to the traced process. */
static __noinline bool is_target(struct tt_intervals *state)
{
	struct bpf_pidns_info ids;

	/* This fails for threads in other PID namespaces.
	 * KERNEL(7.0, 7.4): kernel/bpf/helpers.c bpf_get_ns_current_pid_tgid */
	return !bpf_get_ns_current_pid_tgid(state->pid_ns_device, state->pid_ns_inode, &ids,
					    sizeof(ids)) &&
	       ids.tgid == state->target_pid;
}

static __noinline void count_added(__u32 index, struct tt_intervals *state, __u64 interval,
				   __u64 pages)
{
	struct tt_page_counts *count = bpf_map_lookup_elem(&page_counts, &index);

	if (!count)
		return;
	__sync_fetch_and_add(&count->set[interval & 1].added, pages);
	if (!is_target(state))
		__sync_fetch_and_add(&count->set[interval & 1].added_by_others, pages);
}

static __noinline void mark_dirty(__u32 block, __u64 interval)
{
	__u32 index = block / 64;
	__u64 bit = 1ULL << (block & 63);
	struct tt_dirty_blocks *dirty = bpf_map_lookup_elem(&dirty_blocks, &index);

	/* The bit is already set for most events. */
	if (dirty && !(READ_ONCE(dirty->set[interval & 1]) & bit))
		__sync_fetch_and_or(&dirty->set[interval & 1], bit);
}

/* Start of the kernel's array of struct page (vmemmap). 0 if unknown. */
static __u64 vmemmap;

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
static __always_inline bool is_other_file(__u64 mapping, __u64 pfn, __u64 index)
{
	struct folio *folio = (struct folio *)(vmemmap + pfn * bpf_core_type_size(struct page));
	__u64 value = 0;

	if (!vmemmap || bpf_core_read(&value, sizeof(value), &folio->index) || value != index)
		return false;
	return !bpf_core_read(&value, sizeof(value), &folio->mapping) && value != mapping;
}

/* Returns the traced file that a page belongs to, or null. This runs for the pages of all files on
 * the system. Not inlined, because the caller has no stack space left. */
static __noinline struct tt_file *
find_traced_file(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	struct tt_file_id id = { ctx->i_ino, ctx->s_dev };
	struct tt_file *file = bpf_map_lookup_elem(&files, &id);

	return file && !is_other_file(file->mapping, ctx->pfn, ctx->index) ? file : 0;
}

static __always_inline int
handle_event(struct trace_event_raw_mm_filemap_op_page_cache *ctx, bool added)
{
	struct tt_file *file = find_traced_file(ctx);
	struct tt_intervals *state;
	struct tt_block *block;
	__u64 index, interval;
	__u32 order, key, i;

	if (!file)
		return 0;
	state = get_intervals();
	if (!state)
		return 0;
	index = ctx->index;
	order = ctx->order;
	key = (__u32)(file->first_block + index / TT_BLOCK_PAGES);
	/* The event can't be recorded if the folio is too large or misaligned, or if the page is
	 * beyond the end that the file had when tracing started. */
	block = order > TT_MAX_ORDER || index & ((1ULL << order) - 1) ||
				index / TT_BLOCK_PAGES >= file->blocks
			? 0
			: bpf_map_lookup_elem(&blocks, &key);
	if (!block) {
		__sync_fetch_and_add(&state->missed_events, 1);
		return 0;
	}
	if (index + (1ULL << order) <= file->first_page || index >= file->end_page)
		return 0;
	if (!begin_write(state, &interval))
		return 0;
	if (added)
		count_added((__u32)file->index, state, interval, 1ULL << order);
	mark_dirty(key, interval);
	/* A folio with fewer than 64 pages is within one word. A larger one covers whole words. */
	if (order < 6) {
		record_pages(&block->set[interval & 1], index >> 6,
			     ((1ULL << (1U << order)) - 1) << (index & 63), 1ULL << (index & 63),
			     added);
	} else {
		for (i = 0; i < 1U << (TT_MAX_ORDER - 6) && i < 1U << (order - 6); i++)
			record_pages(&block->set[interval & 1], (__u32)(index >> 6) + i, ~0ULL,
				     i == 0, added);
	}
	end_write(state, interval);
	return 0;
}

/* These are classic tracepoint programs, which run with preemption disabled. Raw tracepoint
 * programs can be preempted, and the kernel then skips an event that triggers the same program on
 * that CPU. */
SEC("tp/filemap/mm_filemap_add_to_page_cache")
int on_added(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	return handle_event(ctx, true);
}

SEC("tp/filemap/mm_filemap_delete_from_page_cache")
int on_removed(struct trace_event_raw_mm_filemap_op_page_cache *ctx)
{
	return handle_event(ctx, false);
}

/*
 * Direct I/O has two events. The first one is reported before the kernel submits any I/O, and it
 * contains the size of the request. How much was read is only known at the end: btrfs stops at the
 * first page of the buffer that isn't in memory. If it has read something until then, it continues
 * with another pair of events. Otherwise it reads through the page cache. So the pages are recorded
 * at the end, and the first event is only used for tt_intervals.direct_bytes. Linux 7.4 doesn't
 * report the end if a read of at most one block fails.
 *
 * File systems that don't use iomap, such as FAT and FUSE, have no such events. On btrfs, a file
 * with the same inode number in another subvolume can't be distinguished here.
 * KERNEL(7.0, 7.4): fs/iomap/direct-io.c __iomap_dio_rw, iomap_dio_complete
 * KERNEL(7.4): fs/iomap/direct-io.c __iomap_dio_read_simple
 * KERNEL(7.0, 7.4): fs/btrfs/direct-io.c btrfs_direct_read, btrfs_dio_iomap_end
 */

/* KERNEL(7.0, 7.4): include/linux/fs.h IOCB_WRITE */
#define IOCB_WRITE (1 << 18)

static __always_inline __u64 round_up(__u64 bytes, __u64 page_bytes)
{
	return (bytes + page_bytes - 1) & ~(page_bytes - 1);
}

SEC("tp/iomap/iomap_dio_rw_begin")
int on_direct_read_begin(struct trace_event_raw_iomap_dio_rw_begin *ctx)
{
	struct tt_intervals *state = get_intervals();
	__u64 left, requested, failed = 0;
	struct tt_direct_read *read;
	struct tt_file_id id;

	/* These events exist since Linux 6.4, but an older kernel with backported BPF features can lack
	 * them. The other programs must load there. */
	if (!bpf_core_type_exists(struct trace_event_raw_iomap_dio_rw_begin))
		return 0;
	id.ino = ctx->ino;
	id.dev = ctx->dev;
	if (!state || !bpf_map_lookup_elem(&files, &id) || ctx->ki_flags & IOCB_WRITE ||
	    ctx->pos >= ctx->isize || !is_target(state))
		return 0;
	/* The last block of the file is read completely. */
	left = round_up(ctx->isize, state->page_bytes) - ctx->pos;
	requested = ctx->count < left ? ctx->count : left;
	/* The end of an asynchronous read is reported in any thread. */
	if (!ctx->aio) {
		read = bpf_task_storage_get(&direct_reads, bpf_get_current_task_btf(), 0,
					    BPF_LOCAL_STORAGE_GET_F_CREATE);
		/* If there is no memory for it, the read only counts when it ends. */
		if (!read)
			return 0;
		failed = read->requested;
		read->requested = requested;
		read->done_before = ctx->done_before;
	}
	add_ordered(&state->direct_bytes, requested - failed);
	return 0;
}

static __noinline void record_direct_word(__u64 first_block, __u64 interval, __u32 word,
					  __u64 pages)
{
	__u32 key = (__u32)first_block + word / TT_BLOCK_WORDS;
	struct tt_block *block = bpf_map_lookup_elem(&blocks, &key);

	if (!block)
		return;
	mark_dirty(key, interval);
	__sync_fetch_and_or(&block->set[interval & 1].direct[word & (TT_BLOCK_WORDS - 1)], pages);
}

/* Records that the pages from "first" to "end" (exclusive) of a file were read. */
static __noinline void record_direct_pages(__u64 first_block, __u64 interval, __u64 first,
					   __u64 end)
{
	int word;

	bpf_for(word, (int)(first / 64), (int)((end + 63) / 64)) {
		__u64 pages = ~0ULL;

		if (word == (int)(first / 64))
			pages <<= first & 63;
		if (word == (int)(end / 64))
			pages &= (1ULL << (end & 63)) - 1;
		record_direct_word(first_block, interval, word, pages);
	}
}

static __noinline void count_direct(__u32 index, __u64 interval, __u64 bytes, bool by_target)
{
	struct tt_page_counts *count = bpf_map_lookup_elem(&page_counts, &index);

	if (!count)
		return;
	__sync_fetch_and_add(&count->set[interval & 1].direct_bytes, bytes);
	if (!by_target)
		__sync_fetch_and_add(&count->set[interval & 1].direct_by_others, bytes);
}

/* Handles the end of a read by the target. "bytes" is its result, and "rest" is how much was read
 * after the end of the file. Returns how many bytes were read since the last event. */
static __noinline __u64 finish_direct_read(struct tt_intervals *state, __u64 bytes, __u64 rest)
{
	struct tt_direct_read *read =
		bpf_task_storage_get(&direct_reads, bpf_get_current_task_btf(), 0, 0);
	__u64 requested = 0;

	/* Both values are 0 if the read began before it was traced. */
	if (read) {
		requested = read->requested;
		/* The result contains what earlier attempts have read. */
		bytes -= bytes < read->done_before ? bytes : read->done_before;
		read->requested = read->done_before = 0;
	}
	add_ordered(&state->direct_bytes, (bytes ? bytes + rest : 0) - requested);
	return bytes;
}

SEC("tp/iomap/iomap_dio_complete")
int on_direct_read_end(struct trace_event_raw_iomap_dio_complete *ctx)
{
	struct tt_intervals *state = get_intervals();
	__u64 end, bytes, rest, interval;
	struct tt_file_id id;
	struct tt_file *file;
	bool by_target;

	if (!bpf_core_type_exists(struct trace_event_raw_iomap_dio_complete))
		return 0;
	id.ino = ctx->ino;
	id.dev = ctx->dev;
	file = bpf_map_lookup_elem(&files, &id);
	if (!file || !state || ctx->ki_flags & IOCB_WRITE)
		return 0;
	end = ctx->pos;
	bytes = ctx->ret;
	if ((__s64)bytes <= 0)
		bytes = 0;
	/* The last block of the file is read completely. */
	rest = end >= (__u64)ctx->isize ? round_up(end, state->page_bytes) - end : 0;
	/* The current thread has nothing to do with an asynchronous read. */
	by_target = !ctx->aio && is_target(state);
	if (by_target)
		bytes = finish_direct_read(state, bytes, rest);
	if (!bytes)
		return 0;
	/* The file has grown since tracing started. */
	if (end > file->blocks * TT_BLOCK_PAGES * state->page_bytes) {
		__sync_fetch_and_add(&state->missed_events, 1);
		return 0;
	}
	if (!begin_write(state, &interval))
		return 0;
	count_direct((__u32)file->index, interval, bytes + rest, by_target);
	record_direct_pages(file->first_block, interval, (end - bytes) / state->page_bytes,
			    round_up(end, state->page_bytes) / state->page_bytes);
	end_write(state, interval);
	return 0;
}

/* Results of the callback below. Only one request that uses them runs at a time. */
static struct tt_file_id found_id;
static __u64 found_mapping;
static __u64 found_read_ahead;
static __u64 found_file_system;
/* The entry that find_file adds. There is no space for it on the stack. */
static struct tt_file new_file;

static long read_vma_file(struct task_struct *task, struct vm_area_struct *vma, void *ctx)
{
	struct file *file = vma->vm_file;

	(void)task;
	(void)ctx;
	if (!file)
		return 0;
	found_id.ino = file->f_inode->i_ino;
	found_id.dev = file->f_inode->i_sb->s_dev;
	found_mapping = (__u64)file->f_mapping;
	/* The read-ahead setting that the disk had when the file was opened, unless posix_fadvise
	 * has changed it since.
	 * KERNEL(7.0, 7.4): mm/readahead.c file_ra_state_init, mm/fadvise.c generic_fadvise */
	found_read_ahead = file->f_ra.ra_pages;
	/* For a file on overlayfs, vm_file is the file on the file system below it.
	 * KERNEL(7.0, 7.4): fs/overlayfs/file.c ovl_mmap, fs/backing-file.c backing_file_mmap */
	found_file_system = file->f_inode->i_sb->s_magic;
	return 0;
}

/*
 * Called by user space, once per file. Finds out which inode and device number the page cache
 * events contain for the file that is mapped at this address, and starts tracing it. This also
 * works on file systems where stat() returns other numbers. Two files with the same numbers can't
 * both be traced.
 *
 * On btrfs, stat() returns the device number of the subvolume. In the kernels of SUSE, the page
 * cache events contain this number as well, but the events of direct I/O contain the one of the file
 * system. So the file gets an entry for each. In other kernels, no event contains the number of the
 * subvolume.
 * github.com/openSUSE/kernel-source patches.suse/vfs-add-super_operations-get_inode_dev
 */
SEC("syscall")
int find_file(struct tt_find_file_args *args)
{
	long error;

	found_mapping = 0;
	error = bpf_find_vma(bpf_get_current_task_btf(), args->address, read_vma_file, 0, 0);
	if (error)
		return error;
	args->file.mapping = found_mapping;
	args->read_ahead = found_read_ahead;
	args->file_system = found_file_system;
	if (!found_mapping)
		return 0;
	/* A copy, because bpf_map_update_elem doesn't accept a pointer into the argument. */
	new_file = args->file;
	error = bpf_map_update_elem(&files, &found_id, &new_file, BPF_NOEXIST);
	if (error || found_id.dev == args->device)
		return error;
	found_id.dev = args->device;
	/* On overlayfs, two files can have the same numbers here, but no event contains them. */
	return bpf_map_update_elem(&files, &found_id, &new_file, BPF_ANY);
}

/* Called by user space. Stops tracing the file that is mapped at this address. An event that is
 * being handled at this moment can still be recorded. */
SEC("syscall")
int forget_file(struct tt_find_file_args *args)
{
	long error = bpf_find_vma(bpf_get_current_task_btf(), args->address, read_vma_file, 0, 0);

	if (error)
		return error;
	error = bpf_map_delete_elem(&files, &found_id);
	found_id.dev = args->device;
	bpf_map_delete_elem(&files, &found_id); /* fails if the file has only one entry */
	return error;
}

/*
 * The two lowest bits of an xarray entry contain its type. The first entry of a folio points to it,
 * and the others are siblings that refer to the first one. When the folio is evicted, the siblings
 * stay, and the first entry becomes a shadow entry.
 * KERNEL(7.0, 7.4): include/linux/xarray.h xa_is_value, xa_is_internal, xa_is_node, xa_to_node,
 * xa_is_sibling
 * KERNEL(7.0, 7.4): mm/filemap.c page_cache_delete, lib/xarray.c xas_store
 */
#define IS_INTERNAL(entry) (((entry) & 3) == 2)
#define IS_NODE(entry) (IS_INTERNAL(entry) && (entry) > 4096)
#define NODE(entry) ((struct xa_node *)((entry) - 2))
#define IS_FOLIO(entry) ((entry) && ((entry) & 3) == 0)
#define IS_SIBLING(entry) (IS_INTERNAL(entry) && (entry) < (63 << 2 | 2))

/* Copies of the slots of two nodes, and the shift of the node that find_node returns: each of its
 * slots covers 2^level pages. Only one query_pages request runs at a time. */
static __u64 upper[64], lower[64], level;

/*
 * State of the last entry that wasn't a sibling: whether it was a folio, and whether that folio was
 * up to date. Each is either 0 or has all bits set.
 *
 * These are global variables because of the verifier. It tracks the possible values of registers
 * and stack slots, and the loops below would then exceed its limit of one million instructions on
 * kernel 6.12. It doesn't track the contents of global variables.
 */
static volatile __u64 present, uptodate;
static unsigned long flags;

static __always_inline void read_entry(__u64 entry)
{
	present = uptodate = 0;
	if (!IS_FOLIO(entry))
		return;
	present = ~0ULL;
	if (bpf_core_field_exists(((struct folio *)0)->flags.f))
		bpf_core_read(&flags, sizeof(flags), &((struct folio *)entry)->flags.f);
	else
		bpf_core_read(&flags, sizeof(flags), &((struct folio___plain_flags *)entry)->flags);
	if (flags >> bpf_core_enum_value(enum pageflags, PG_uptodate) & 1)
		uptodate = ~0ULL;
}

/*
 * Walks down to the node that has one slot per word of the block, or as far as the tree goes.
 *
 * This function and the next two are not static, so the verifier checks each of them once, on its
 * own. It would check a static function again for every state of the caller. And until 6.8, it
 * rejects a static function that returns while the RCU read lock is held.
 * KERNEL(6.8): kernel/bpf/verifier.c do_check
 */
__noinline __u64 find_node(__u64 mapping, __u64 index)
{
	const struct address_space *file = (const struct address_space *)mapping;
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

/* Reads the 64 pages of a word from the node that has one slot per page. */
__noinline int read_word(struct tt_query_result *result, __u32 word, __u64 node)
{
	int i;

	word &= TT_BLOCK_WORDS - 1;
	if (!result || bpf_core_read(lower, sizeof(lower), &NODE(node)->slots))
		return 0;
	read_entry(0);
	bpf_for(i, 0, 64) {
		__u64 entry = lower[i & 63], page = 1ULL << (i & 63);

		if (!IS_SIBLING(entry)) {
			read_entry(entry);
			result->folio_starts[word] |= present & page;
		}
		result->present[word] |= present & page;
		result->uptodate[word] |= uptodate & page;
	}
	return 0;
}

/* Reads the words of a block from the node that has one slot per word. */
__noinline int read_words(struct tt_query_result *result, __u64 node)
{
	int i;

	if (!result || bpf_core_read(upper, sizeof(upper), &NODE(node)->slots))
		return 0;
	read_entry(0);
	bpf_for(i, 0, 64) {
		__u64 entry = upper[i & 63];

		if (IS_NODE(entry)) {
			read_word(result, i, entry);
			/* A node has no siblings. */
			read_entry(0);
			continue;
		}
		if (!IS_SIBLING(entry)) {
			read_entry(entry);
			result->folio_starts[i & 63] = present & 1;
		}
		result->present[i & 63] = present;
		result->uptodate[i & 63] = uptodate;
	}
	return 0;
}

/*
 * Called by user space, with a page whose page frame number it knows. This number is also the index
 * of the page's struct page, and we can read the address of this struct from the page cache. The
 * difference is the start of the array.
 *
 * The variable vmemmap_base contains it as well. But with kernel.kptr_restrict=2, the kernel hides
 * the addresses of its variables from everyone.
 * KERNEL(7.0, 7.4): kernel/ksyms_common.c kallsyms_show_value
 */
SEC("syscall")
int find_page_structs(struct tt_known_page *page)
{
	__u64 entry = 0;
	long error;

	found_mapping = 0;
	error = bpf_find_vma(bpf_get_current_task_btf(), page->address, read_vma_file, 0, 0);
	if (error)
		return error;
	/* If only the first page is cached, the root entry points to its folio. */
	bpf_core_read(&entry, sizeof(entry),
		      &((struct address_space *)found_mapping)->i_pages.xa_head);
	if (IS_FOLIO(entry))
		vmemmap = entry - page->pfn * bpf_core_type_size(struct page);
	return 0;
}

/*
 * Called by user space. Reads which pages of a block are in the page cache, and in which folios,
 * without changing anything. mincore() isn't enough for this, because it doesn't distinguish a
 * missing page from one that is still being read, and doesn't report folios.
 */
SEC("syscall")
int query_pages(struct tt_query *query)
{
	__u64 block = query->block, entry;
	struct tt_query_result *result;
	__u32 key = 0;
	int i;

	result = bpf_map_lookup_elem(&query_result, &key);
	/* This code only works with 64 slots per node. Kernels with CONFIG_BASE_SMALL have 16. */
	if (!result || bpf_core_field_size(((struct xa_node *)0)->slots) != sizeof(upper))
		return 1;
	bpf_for(i, 0, TT_BLOCK_WORDS) {
		result->present[i & 63] = 0;
		result->uptodate[i & 63] = 0;
		result->folio_starts[i & 63] = 0;
	}
	bpf_rcu_read_lock();
	entry = find_node(query->mapping, block * TT_BLOCK_PAGES);
	if (IS_NODE(entry)) {
		if (level == 6)
			read_words(result, entry);
		else if (level == 0)
			read_word(result, 0, entry); /* the tree covers at most 64 pages */
	} else if (IS_FOLIO(entry) && block == 0) {
		/* If only the first page is cached, there is no node, and the root entry points to
		 * its folio. */
		read_entry(entry);
		result->present[0] = present & 1;
		result->folio_starts[0] = present & 1;
		result->uptodate[0] = uptodate & 1;
	}
	bpf_rcu_read_unlock();
	return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
