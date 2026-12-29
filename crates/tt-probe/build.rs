//! Compiles the eBPF programs and generates the Rust types of their events.

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=src/bpf");
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        println!("cargo::error=OUT_DIR is not set");
        return;
    };
    // Kernels 6.13 to 7.4 give a program one stack per CPU if it uses 64 bytes of stack or more. If
    // one engine thread then preempts another in the middle of the program, both use the same
    // stack. So the compiler rejects every function that needs more than 48 bytes.
    // KERNEL(7.0, 7.4): kernel/bpf/verifier.c BPF_PRIV_STACK_MIN_SIZE
    let arguments = [
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wframe-larger-than=48",
        "-mcpu=v3",
    ];
    let builder = |name: &str| {
        let mut builder = libbpf_cargo::SkeletonBuilder::new();
        builder
            .source(format!("src/bpf/{name}.bpf.c"))
            .obj(out.join(format!("{name}.o")))
            .clang_args(arguments)
            // The generated code isn't meant to be read, and rustfmt may not be installed.
            .rustfmt("");
        builder
    };
    let built = builder("engine")
        .build_and_generate(out.join("engine.skel.rs"))
        .and_then(|()| builder("pages").build())
        .and_then(|()| builder("page_table").build());
    if let Err(error) = built {
        // Compiler errors have several lines, but cargo::error only takes one.
        for line in format!("cannot compile the eBPF programs: {error:?}").lines() {
            println!("cargo::error={line}");
        }
    }
}
