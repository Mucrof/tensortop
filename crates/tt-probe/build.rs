//! Compiles the programs for the kernel, and writes the Rust side of their records.

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=src/bpf");
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        println!("cargo::error=cargo has not set OUT_DIR");
        return;
    };
    // From 64 bytes of stack on, kernels 6.13 to 7.4 give a program one stack per processor. Two
    // threads of the engine can be in the program at once, and then one overwrites what the other
    // has there. So the compiler refuses every function that needs more than 48 bytes.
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
            // Nobody reads what is generated, and not every installation of Rust has rustfmt.
            .rustfmt("");
        builder
    };
    let built = builder("engine")
        .build_and_generate(out.join("engine.skel.rs"))
        .and_then(|()| builder("pages").build());
    if let Err(why) = built {
        // The compiler's words come over several lines, and cargo shows one for each.
        for line in format!("the programs for the kernel do not compile: {why:?}").lines() {
            println!("cargo::error={line}");
        }
    }
}
