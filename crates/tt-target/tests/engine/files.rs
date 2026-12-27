//! Which files an engine has loaded, whatever became of their names since.

use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use tt_fixtures::Server;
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

/// A model in three files with the usual names, in a directory of this name.
fn split(name: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("split-{name}"));
    fs::create_dir_all(&dir).unwrap();
    tt_fixtures::model(&dir, "split").unwrap().files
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
