//! Collects the description of the machine, the traced process and its engine for a session.

use std::{fs, path::Path};

use tt_session::{EngineInfo, Machine, Target};

use crate::memory::Process;

/// Options whose values are recorded. They affect where the weights are and how a pass is computed,
/// and their values can't contain anything private.
/// ENGINE(llama.cpp b13710): common/arg.cpp
const RECORDED_VALUES: [&str; 24] = [
    "-lm",
    "--load-mode",
    "-t",
    "--threads",
    "-tb",
    "--threads-batch",
    "-c",
    "--ctx-size",
    "-b",
    "--batch-size",
    "-ub",
    "--ubatch-size",
    "-ngl",
    "--gpu-layers",
    "--n-gpu-layers",
    "-ncmoe",
    "--n-cpu-moe",
    "-np",
    "--parallel",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
    "--sleep-idle-seconds",
];
/// Flags whose short name has more than one letter.
const SHORT_FLAGS: [&str; 4] = ["-nr", "-cmoe", "-kvu", "-no-kvu"];

/// Returns the names of all options, and the values of those in [`RECORDED_VALUES`]. Other values
/// are dropped because they can be private, such as a prompt or an API key. Unknown short options
/// with several letters are dropped entirely, because a value may be attached, as in `-pSECRET`.
fn options(arguments: &[String]) -> Vec<(String, Option<String>)> {
    let mut options = Vec::new();
    let mut arguments = arguments.iter().skip(1).peekable();
    while let Some(argument) = arguments.next() {
        let (name, mut value) = match argument.split_once('=') {
            Some((name, value)) => (name, Some(value.to_owned())),
            None => (argument.as_str(), None),
        };
        let harmless = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
        let long = name
            .strip_prefix("--")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(harmless));
        let one_letter = matches!(name.as_bytes(), [b'-', letter] if letter.is_ascii_alphabetic());
        let with_value = RECORDED_VALUES.contains(&name);
        if !(with_value || long || one_letter || SHORT_FLAGS.contains(&name)) {
            continue;
        }
        if with_value && value.is_none() {
            value = arguments.next_if(|next| !next.starts_with("--")).cloned();
        }
        options.push((name.to_owned(), value.filter(|_| with_value)));
    }
    options
}

pub fn target(process: Process) -> Option<Target> {
    let short = process.read_text("comm").ok()?;
    Some(Target {
        program: process.program_name(short.trim_end()),
        pid: u32::try_from(process.0).ok()?,
    })
}

/// `library` is the path of the library that contains the compute function, and `version` is what
/// that library reports.
pub fn engine(process: Process, library: &str, version: Option<String>) -> EngineInfo {
    let library = Path::new(library)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    let forks = ["koboldcpp", "llamafile"];
    let name = forks.into_iter().find(|name| library.contains(name));
    let options = options(&process.arguments());
    EngineInfo {
        name: name.unwrap_or("llama.cpp").to_owned(),
        version: version.unwrap_or_default(),
        options,
    }
}

pub fn machine() -> Option<Machine> {
    let read = |path: &str| fs::read_to_string(path).ok();
    let field = |text: &str, name: &str| {
        let line = text.lines().find(|line| line.starts_with(name))?;
        line.split_once(':')
            .map(|(_, value)| value.trim().to_owned())
    };
    let kernel = read("/proc/sys/kernel/osrelease")?.trim().to_owned();
    let processor = field(&read("/proc/cpuinfo")?, "model name").unwrap_or_default();
    // MemTotal excludes memory that the kernel reserves for itself, so add up the memory blocks in
    // sysfs and only use MemTotal as a fallback.
    let blocks = fs::read_dir("/sys/devices/system/memory")
        .into_iter()
        .flatten()
        .flatten();
    let is_block = |name: &str| {
        name.strip_prefix("memory")
            .is_some_and(|n| n.parse::<u32>().is_ok())
    };
    let blocks = blocks
        .filter(|entry| entry.file_name().to_str().is_some_and(is_block))
        .count();
    let block = read("/sys/devices/system/memory/block_size_bytes");
    let block = block.and_then(|text| u64::from_str_radix(text.trim(), 16).ok());
    let installed = block.and_then(|block| block.checked_mul(u64::try_from(blocks).ok()?));
    let usable = || {
        let kib = field(&read("/proc/meminfo")?, "MemTotal")?;
        kib.strip_suffix(" kB")?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    };
    let memory_bytes = installed.filter(|bytes| *bytes > 0).or_else(usable)?;
    Some(Machine {
        kernel,
        processor,
        memory_bytes,
        gpu_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_option_values_are_not_recorded() {
        let line = "llama-server -m /home/me/a.gguf -t 7 --no-repack --api-key SECRET --api-key=SECRET \
                    -pSECRET --ctx-size=4096 -c --port 80 --alias=SECRET SECRET -nr -ngl -1";
        let line: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let kept: Vec<String> = options(&line)
            .into_iter()
            .map(|(name, value)| value.map_or(name.clone(), |value| format!("{name} {value}")))
            .collect();
        let expected = [
            "-m",
            "-t 7",
            "--no-repack",
            "--api-key",
            "--api-key",
            "--ctx-size 4096",
            "-c",
            "--port",
            "--alias",
            "-nr",
            "-ngl -1",
        ];
        assert_eq!(kept, expected);
    }

    #[test]
    fn machine_has_a_kernel_version_and_memory_size() {
        let machine = machine().unwrap();
        assert!(machine.memory_bytes > 1 << 28 && !machine.kernel.is_empty());
    }
}
