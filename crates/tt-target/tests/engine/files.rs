//! Which files an engine has loaded, whatever became of their names since.

#![allow(unsafe_code, reason = "the standard library cannot make a container")]

use std::{
    env,
    fs::{self, File},
    os::unix::fs::{chroot, symlink},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::Duration,
};

use tt_fixtures::{Server, routed};
use tt_model::Piece;
use tt_session::Observation;

use crate::{
    engine, follow, made,
    pages::{assert_same_as_kernel, read_for_an_answer, session, told_as_read},
};

/// Puts a newer file under this path, with the same contents.
fn replace(path: &Path) {
    let newer = path.with_extension("newer");
    fs::copy(path, &newer).unwrap();
    fs::rename(newer, path).unwrap();
}

/// These are the files of the only model that the engine has loaded. What is told of its pages is what
/// the kernel says about them.
fn assert_it_has(server: &Server, files: &[File]) {
    let mut read = 0;
    let mut seen = follow(server, vec![engine(server)], || {
        read = read_for_an_answer(server, files, &[1, 2, 3], 5);
    });
    let seen = seen.remove(0);
    assert!(read > 0);
    assert_eq!(told_as_read(&seen), read);
    assert_same_as_kernel(&session(&seen), files);
}

/// A model in three files with the usual names, in a new directory of this name.
fn split(name: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("split-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    tt_fixtures::model(&dir, "split").unwrap().files
}

/// Writes the tensors of a model into two files. The second one gets those whose names begin like this,
/// and says nothing else.
fn cut(model: &Path, beginning: &str, into: [&Path; 2]) {
    let bytes = fs::read(model).unwrap();
    let known = tt_model::open(model).unwrap();
    let count = |count: usize| u64::try_from(count).unwrap().to_le_bytes();
    let text = |text: &str| [&count(text.len())[..], text.as_bytes()].concat();
    let place = |place: u64| usize::try_from(place).unwrap();
    // The settings end where the first tensor is described.
    let entries = &known.table().entries;
    let first = text(&entries[0].name);
    let end = bytes.windows(first.len()).position(|part| part == first);
    let settings = &bytes[16..end.unwrap()];
    // The first file keeps what the settings say about gaps. Without settings it is the usual number.
    let gaps = [(into[0], settings, 4096), (into[1], &[0; 8], 32)];
    let (second, first): (Vec<_>, Vec<_>) =
        (entries.iter()).partition(|entry| entry.name.starts_with(beginning));
    for ((path, settings, align), entries) in gaps.into_iter().zip([first, second]) {
        let mut file = [b"GGUF\x03\0\0\0", &count(entries.len())[..], settings].concat();
        let mut data = Vec::new();
        for entry in entries {
            file.extend(text(&entry.name));
            file.extend(u32::try_from(entry.shape.len()).unwrap().to_le_bytes());
            file.extend(entry.shape.iter().flat_map(|size| size.to_le_bytes()));
            file.extend(entry.ty.0.to_le_bytes());
            file.extend(count(data.len()));
            let start = place(entry.offset_bytes);
            data.extend(&bytes[start..start + place(entry.size_bytes)]);
            data.resize(data.len().next_multiple_of(align), 0);
        }
        file.resize(file.len().next_multiple_of(align), 0);
        fs::write(path, [file, data].concat()).unwrap();
    }
}

/// The engine can be told to take the tensors of a second file for its model.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_file_that_is_added_to_a_model_belongs_to_it() {
    let whole = made("added").file;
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

/// The path of a model leads to a newer file then, which the engine has not loaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_model_is_followed_after_its_files_were_replaced() {
    for paths in [vec![made("replaced").file], split("replaced")] {
        let files: Vec<File> = paths.iter().map(|p| File::open(p).unwrap()).collect();
        let server = Server::start(&paths[0], &["--no-repack"], &[]).unwrap();
        paths.iter().for_each(|path| replace(path));
        let engine = engine(&server);
        let models: Vec<&Path> = engine.models().map(|(path, _)| path).collect();
        assert_eq!(models, [&paths[0]]);
        assert_it_has(&server, &files);
    }
}

/// An engine that has downloaded a model itself keeps each part under a number, and loads it through
/// links with the usual names. Other programs do the same with second names, and delete them at once.
#[test]
#[ignore = "needs root and the engine"]
fn root_the_parts_of_a_model_are_found_whatever_their_names() {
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

/// While nobody asks it anything, the engine lets its model go. It loads the newer file afterwards.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_newer_file_that_is_loaded_later_is_not_taken_for_the_older_one() {
    let made = made("newer");
    let server = Server::start(
        &made.file,
        &["--no-repack", "--sleep-idle-seconds", "1"],
        &[],
    )
    .unwrap();
    let mut read = 0;
    let mut seen = follow(&server, vec![engine(&server)], || {
        thread::sleep(Duration::from_millis(2500));
        replace(&made.file);
        assert!(server.complete(&[1, 2, 3], 5).unwrap());
        let newer = [File::open(&made.file).unwrap()];
        read = read_for_an_answer(&server, &newer, &[1, 2, 3], 5);
    });
    let seen = seen.remove(0);
    let is_model = |o: &&Observation| matches!(o, Observation::ModelLoaded { .. });
    assert_eq!(seen.all.iter().filter(is_model).count(), 2);
    let session = session(&seen);
    let [no] = session.models()[..] else {
        panic!("the older model is gone");
    };
    let pass = session.passes(no).next_back().unwrap().no;
    let after = session.after(no, pass).unwrap();
    let all: Vec<Piece> = after
        .model()
        .tensors()
        .map(|(tensor, _)| Piece::Tensor(tensor))
        .collect();
    // It is not known, or it is right.
    let told = after.disk(&all).map(|disk| disk.read_bytes);
    assert!(read > 0 && told.is_none_or(|told| told == read), "{told:?}");
}

/// Runs a command that has to work.
fn run(program: &str, arguments: &[&Path]) {
    let status = Command::new(program).args(arguments).status().unwrap();
    assert!(status.success(), "{program} {arguments:?}");
}

/// An engine in a container has a root directory of its own, and under one path another file can lie in
/// it than outside. It has copied its model, so nothing but the command line leads to the file.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_path_of_an_engine_in_a_container_leads_to_its_own_file() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("container");
    let [data, inside, jail] = ["data", "inside", "jail"].map(|name| dir.join(name));
    let _ = fs::remove_dir_all(&dir);
    for dir in [&data, &inside, &jail] {
        fs::create_dir_all(dir).unwrap();
    }
    let place = |layers, dir: &Path| {
        let made = routed(dir, layers).unwrap().file;
        fs::rename(made, dir.join("model.gguf")).unwrap();
    };
    place(1, &data);
    place(6, &inside);
    symlink(data.join("model.gguf"), dir.join("current.gguf")).unwrap();
    // A thread can have its own root directory and mounts, and hands them on to what it starts.
    let server = thread::scope(|scope| {
        let start = || {
            // SAFETY: the call takes a number, and changes nothing but this thread.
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
