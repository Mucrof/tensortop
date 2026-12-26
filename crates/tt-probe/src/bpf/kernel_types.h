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
/* libbpf's list of helpers names these three. */
typedef __u16 __be16;
typedef __u32 __be32;
typedef __u32 __wsum;

/* KERNEL(7.0, 7.4): include/uapi/linux/bpf.h enum bpf_map_type, BPF_RB_NO_WAKEUP, BPF_RB_FORCE_WAKEUP,
 * BPF_RB_AVAIL_DATA */
enum bpf_map_type { BPF_MAP_TYPE_RINGBUF = 27 };
enum { BPF_RB_NO_WAKEUP = 1, BPF_RB_FORCE_WAKEUP = 2 };
enum { BPF_RB_AVAIL_DATA = 0 };

/* KERNEL(7.0, 7.4): arch/x86/include/asm/ptrace.h struct pt_regs. The loader fills in the real places of the fields. */
#pragma clang attribute push(__attribute__((preserve_access_index)), apply_to = record)
struct pt_regs {
	unsigned long di, si, ax, sp, ip;
};
#pragma clang attribute pop
