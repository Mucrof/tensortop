//! Finding the engine's model files, even if they were renamed, replaced or deleted since.

#![allow(unsafe_code, reason = "std has no API for namespaces")]

use std::{
    env,
    fs::{self, File},
    io::Write,
    os::unix::fs::{MetadataExt, chroot, symlink},
    path::{Path, PathBuf},
    process::Command,
    slice, thread,
    time::Duration,
};

use tt_fixtures::{Server, routed};
use tt_session::{ModelId, Observation};
use tt_target::{Engine, find_engines};

use crate::{
    engine, model,
    pages::{
        assert_same_as_kernel, cached_bytes, drop_cached_pages, has_uncertain_reads,
        reported_read_bytes, request_after_eviction, session,
    },
    trace,
};

/// Replaces the file at this path with a new copy of itself.
fn replace(path: &Path) {
    let newer = path.with_extension("newer");
    fs::copy(path, &newer).unwrap();
    fs::rename(newer, path).unwrap();
}

/// Checks that these are the files of the engine's only model: the reported page states and disk
/// reads must match what the kernel says about them.
fn assert_it_has(server: &Server, files: &[File]) {
    let mut read = 0;
    let mut traces = trace(server, vec![engine(server)], || {
        read = request_after_eviction(server, files, &[1, 2, 3], 5);
    });
    let trace = traces.remove(0);
    assert!(read > 0);
    assert_eq!(reported_read_bytes(&trace, ModelId(1)), read);
    assert!(!has_uncertain_reads(&trace));
    assert_same_as_kernel(&session(&trace), files);
}

/// Creates a model in three files with the standard names, in a new directory with this name.
fn split(name: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("split-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    tt_fixtures::model(&dir, "split").unwrap().files
}

/// Splits a model into two files. Tensors whose names start with `prefix` go to the second one,
/// which has no metadata.
fn cut(model: &Path, prefix: &str, outputs: [&Path; 2]) {
    let bytes = fs::read(model).unwrap();
    let known = tt_model::open(model).unwrap();
    let count = |count: usize| u64::try_from(count).unwrap().to_le_bytes();
    let text = |text: &str| [&count(text.len())[..], text.as_bytes()].concat();
    let index_of = |entry: u64| usize::try_from(entry).unwrap();
    // The metadata ends where the first tensor info starts.
    let entries = &known.table().entries;
    let first = text(&entries[0].name);
    let end = bytes.windows(first.len()).position(|part| part == first);
    let metadata = &bytes[16..end.unwrap()];
    // The first file keeps the alignment from the metadata. Without metadata it is 32.
    let gaps = [(outputs[0], metadata, 4096), (outputs[1], &[0; 8], 32)];
    let (second, first): (Vec<_>, Vec<_>) =
        (entries.iter()).partition(|entry| entry.name.starts_with(prefix));
    for ((path, metadata, align), entries) in gaps.into_iter().zip([first, second]) {
        let mut file = [b"GGUF\x03\0\0\0", &count(entries.len())[..], metadata].concat();
        let mut data = Vec::new();
        for entry in entries {
            file.extend(text(&entry.name));
            file.extend(u32::try_from(entry.shape.len()).unwrap().to_le_bytes());
            file.extend(entry.shape.iter().flat_map(|size| size.to_le_bytes()));
            file.extend(entry.ty.0.to_le_bytes());
            file.extend(count(data.len()));
            let start = index_of(entry.offset_bytes);
            data.extend(&bytes[start..start + index_of(entry.size_bytes)]);
            data.resize(data.len().next_multiple_of(align), 0);
        }
        file.resize(file.len().next_multiple_of(align), 0);
        fs::write(path, [file, data].concat()).unwrap();
    }
}

/// Changes the type of a tensor in the header of a model file.
fn set_type(file: &mut [u8], tensor: &str, ty: u32) {
    let mut parts = file.windows(tensor.len());
    let name = parts.position(|part| part == tensor.as_bytes());
    let end = name.unwrap() + tensor.len();
    let dimensions = u32::from_le_bytes(file[end..end + 4].try_into().unwrap());
    let at = end + 4 + 8 * usize::try_from(dimensions).unwrap();
    file[at..at + 4].copy_from_slice(&ty.to_le_bytes());
}

/// The engine has copied the model, and its file isn't on the command line. Its memory contains the
/// paths of other models as well.
#[test]
#[ignore = "needs root and the engine"]
fn root_copied_model_is_identified_by_its_tensors() {
    const F16: u32 = 1;
    let routed = model("identified");
    let other = |name| routed.file.with_file_name(name);
    let [finetune, quantization, copy] =
        ["finetune.gguf", "quantization.gguf", "copy.gguf"].map(other);
    let _ = fs::remove_file(&copy);
    let mut bytes = fs::read(&routed.file).unwrap();
    // All tensors except one are the same.
    set_type(&mut bytes, "token_embd.weight", F16);
    fs::write(&quantization, &bytes).unwrap();
    // The same tensors with other data.
    let mut bytes = fs::read(&routed.file).unwrap();
    let known = tt_model::open(&routed.file).unwrap();
    let starts = known.table().entries.iter().map(|entry| entry.offset_bytes);
    let data = usize::try_from(starts.min().unwrap()).unwrap();
    bytes[data..].iter_mut().for_each(|byte| *byte = !*byte);
    fs::write(&finetune, &bytes).unwrap();

    let others = [&finetune, &quantization, &copy].map(|path| path.to_str().unwrap());
    let others: Vec<_> = ["FIRST", "SECOND", "THIRD"]
        .into_iter()
        .zip(others)
        .collect();
    let options = ["--load-mode", "none"];
    let server = Server::start_unnamed(&routed.file, &options, &others).unwrap();
    let find = || {
        let mut found = find_engines(Some(&server.pid().to_string()), &[]);
        found.remove(0).engine.unwrap()
    };
    let paths = |engine: &Engine| -> Vec<PathBuf> {
        engine.models().map(|(path, _)| path.to_owned()).collect()
    };
    let engine = find();
    assert_eq!(paths(&engine), slice::from_ref(&routed.file));
    let mut traces = trace(&server, vec![engine], || {
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
    });
    let passes = traces.remove(0);
    let passes = passes.passes();
    let ended = passes.iter().filter(|(_, _, end)| end.is_some()).count();
    assert!(ended >= 5, "{ended} passes");

    // Now there are two files that the engine could have loaded.
    fs::copy(&routed.file, &copy).unwrap();
    assert_eq!(paths(&find()), Vec::<PathBuf>::new());

    // Now there is none.
    fs::remove_file(&copy).unwrap();
    fs::remove_file(&routed.file).unwrap();
    assert_eq!(paths(&find()), Vec::<PathBuf>::new());
}

/// `--shard` adds the tensors of a second file to the model.
#[test]
#[ignore = "needs root and the engine"]
fn root_shard_option_adds_tensors_to_the_model() {
    let whole = model("added").file;
    let paths = ["model.gguf", "last-layer.gguf"].map(|name| whole.with_file_name(name));
    cut(&whole, "blk.5.", [&paths[0], &paths[1]]);
    let files = paths.each_ref().map(|path| File::open(path).unwrap());
    let size: u64 = files.iter().map(|f| f.metadata().unwrap().len()).sum();
    for load_mode in ["none", "mmap"] {
        let added = ["--shard", paths[1].to_str().unwrap()];
        let options = [&["--no-repack", "--load-mode", load_mode][..], &added].concat();
        let server = Server::start(&paths[0], &options, &[]).unwrap();
        let models: Vec<(PathBuf, u64)> = (engine(&server).models())
            .map(|(path, size)| (path.to_owned(), size))
            .collect();
        assert_eq!(models, [(paths[0].clone(), size)], "{load_mode}");
        if load_mode == "mmap" {
            assert_it_has(&server, &files);
        }
    }
}

/// The path of the model then leads to a newer file, which the engine hasn't loaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_model_is_traced_after_its_files_were_replaced() {
    for paths in [vec![model("replaced").file], split("replaced")] {
        let files: Vec<File> = paths.iter().map(|p| File::open(p).unwrap()).collect();
        let server = Server::start(&paths[0], &["--no-repack"], &[]).unwrap();
        paths.iter().for_each(|path| replace(path));
        let engine = engine(&server);
        let models: Vec<&Path> = engine.models().map(|(path, _)| path).collect();
        assert_eq!(models, [&paths[0]]);
        assert_it_has(&server, &files);
    }
}

/// llama.cpp's download cache stores each part under its hash, and opens it through symlinks with
/// the standard names. Other programs do the same with hard links, and delete them right away.
#[test]
#[ignore = "needs root and the engine"]
fn root_parts_are_found_through_links_and_deleted_names() {
    for (way, links, delete) in [
        ("links", true, false),
        ("links-that-are-gone", true, true),
        ("names-that-are-gone", false, true),
    ] {
        let names = split(way);
        let numbers = ["3", "1", "2"].map(|number| names[0].with_file_name(number));
        for (name, number) in names.iter().zip(&numbers) {
            fs::rename(name, number).unwrap();
            if links {
                symlink(number, name).unwrap();
            } else {
                fs::hard_link(number, name).unwrap();
            }
        }
        let files: Vec<File> = names.iter().map(|n| File::open(n).unwrap()).collect();
        let server = Server::start(&names[0], &["--no-repack"], &[]).unwrap();
        if delete {
            names.iter().for_each(|name| fs::remove_file(name).unwrap());
        }
        let sizes: Vec<u64> = engine(&server).models().map(|(_, bytes)| bytes).collect();
        let size = |file: &File| file.metadata().unwrap().len();
        assert_eq!(sizes, [files.iter().map(size).sum::<u64>()], "{way}");
        assert_it_has(&server, &files);
    }
}

/// The engine unloads its idle model, and then loads a newer file from the same path. We must find
/// that file and report its pages just like those of the first one.
#[test]
#[ignore = "needs root and the engine"]
fn root_newer_file_loaded_from_the_same_path_is_a_new_model() {
    let routed = model("newer");
    let options = ["--no-repack", "--sleep-idle-seconds", "2"];
    let server = Server::start(&routed.file, &options, &[]).unwrap();
    let (mut read, mut newer) = (0, Vec::new());
    let mut traces = trace(&server, vec![engine(&server)], || {
        thread::sleep(Duration::from_millis(3500));
        replace(&routed.file);
        newer.push(File::open(&routed.file).unwrap());
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        // Its first pass leads to the file, and it takes a moment until its pages are traced.
        thread::sleep(Duration::from_millis(700));
        read = request_after_eviction(&server, &newer, &[1, 2, 3], 5);
    });
    let trace = traces.remove(0);
    let is_model =
        |observation: &&Observation| matches!(observation, Observation::ModelFound { .. });
    assert_eq!(trace.all.iter().filter(is_model).count(), 2);
    assert!(read > 0);
    assert_eq!(reported_read_bytes(&trace, ModelId(2)), read);
    assert_same_as_kernel(&session(&trace), &newer);
}

/// Returns the same model with 64 KiB more metadata, so that every tensor moves.
fn with_more_metadata(bytes: &[u8]) -> Vec<u8> {
    const ADDED: usize = 1 << 16;
    let number = |number: usize| u64::try_from(number).unwrap().to_le_bytes();
    let key = b"test.padding";
    let value = vec![b'x'; ADDED - 8 - key.len() - 4 - 8];
    // The number of metadata entries comes after the magic, the version and the number of tensors.
    let (count, rest) = bytes[16..].split_first_chunk().unwrap();
    let count = (u64::from_le_bytes(*count) + 1).to_le_bytes();
    let text_type = 8_u32.to_le_bytes();
    let entry = [
        &number(key.len())[..],
        key,
        &text_type,
        &number(value.len()),
        &value,
    ];
    [&bytes[..16], &count, &entry.concat(), rest].concat()
}

/// While a server sleeps, its model is overwritten in place, or deleted and then copied to the same
/// path. A large file takes longer than the time between two checks, so one of them happens in the
/// middle.
fn write_while_asleep(name: &str, delete: bool) {
    let path = &model(name).file;
    let bytes = with_more_metadata(&fs::read(path).unwrap());
    let options = ["--no-repack", "--sleep-idle-seconds", "1"];
    let server = Server::start(path, &options, &[]).unwrap();
    let inode = fs::metadata(path).unwrap().ino();
    let next_check = || thread::sleep(Duration::from_millis(1200));
    let mut read = 0;
    let mut traces = trace(&server, vec![engine(&server)], || {
        server.wait_until_asleep().unwrap();
        next_check();
        if delete {
            fs::remove_file(path).unwrap();
            next_check();
            let maps = fs::read_to_string("/proc/self/maps").unwrap();
            let is_mapped = maps.contains(path.to_str().unwrap());
            assert!(!is_mapped, "the deleted file still uses disk space");
        }
        let mut file = File::create(path).unwrap();
        let (first, rest) = bytes.split_at(bytes.len() / 2);
        file.write_all(first).unwrap();
        next_check();
        file.write_all(rest).unwrap();
        drop_cached_pages(&file);
        next_check();
        // Its header is in RAM already, because the last check has read it.
        let file = File::open(path).unwrap();
        let before = cached_bytes(&file);
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        read = cached_bytes(&file) - before;
    });
    assert!(delete || fs::metadata(path).unwrap().ino() == inode);
    let trace = traces.remove(0);
    let is_model =
        |observation: &&Observation| matches!(observation, Observation::ModelFound { .. });
    assert_eq!(trace.all.iter().filter(is_model).count(), 2);
    let changed =
        |observation: &&Observation| matches!(observation, Observation::SourceChanged { .. });
    assert_eq!(trace.all.iter().find(changed), None);
    let last = trace.passes().last().map(|(graph, ..)| graph.model.0);
    assert_eq!(last, Some(2), "{} passes were lost", trace.lost_passes());
    assert!(read > 0);
    // The pages that this test writes can count for the first model until the next check.
    assert_eq!(reported_read_bytes(&trace, ModelId(2)), read);
    assert_same_as_kernel(&session(&trace), &[File::open(path).unwrap()]);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_overwritten_file_is_a_new_model() {
    write_while_asleep("overwritten", false);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_file_copied_again_is_a_new_model() {
    write_while_asleep("copied-again", true);
}

/// Runs a command and checks that it succeeds.
fn run(program: &str, arguments: &[&Path]) {
    let status = Command::new(program).args(arguments).status().unwrap();
    assert!(status.success(), "{program} {arguments:?}");
}

/// An engine in a container has its own root directory, so the same path can lead to a different
/// file than outside. This one has copied its model, so only the command line leads to the file.
#[test]
#[ignore = "needs root and the engine"]
fn root_paths_are_resolved_inside_the_engines_container() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("container");
    let [data, inside, jail] = ["data", "inside", "jail"].map(|name| dir.join(name));
    let _ = fs::remove_dir_all(&dir);
    for dir in [&data, &inside, &jail] {
        fs::create_dir_all(dir).unwrap();
    }
    let create_model = |layers, dir: &Path| {
        let made = routed(dir, layers).unwrap().file;
        fs::rename(made, dir.join("model.gguf")).unwrap();
    };
    create_model(1, &data);
    create_model(6, &inside);
    symlink(data.join("model.gguf"), dir.join("current.gguf")).unwrap();
    // A thread can have its own root directory and mounts, and its child processes inherit them.
    let server = thread::scope(|scope| {
        let start = || {
            // SAFETY: the call only takes an integer, and only affects this thread.
            assert_eq!(unsafe { libc::unshare(libc::CLONE_NEWNS) }, 0);
            run("mount", &["--make-rprivate", "/"].map(Path::new));
            run("mount", &[Path::new("--rbind"), Path::new("/"), &jail]);
            let data = jail.join(data.strip_prefix("/").unwrap());
            run("mount", &[Path::new("--bind"), &inside, &data]);
            chroot(&jail).unwrap();
            env::set_current_dir(&dir).unwrap();
            Server::start(
                Path::new("current.gguf"),
                &["--no-repack", "--load-mode", "none"],
                &[],
            )
        };
        scope.spawn(start).join().unwrap().unwrap()
    });
    let engine = engine(&server);
    let sizes: Vec<u64> = engine.models().map(|(_, bytes)| bytes).collect();
    let expected = inside.join("model.gguf").metadata().unwrap().len();
    assert_eq!(sizes, [expected]);
}
