//! A process that has mapped a model file but doesn't contain ggml.

use std::{ffi::OsStr, fs::File};

use tt_fixtures::{Mapper, engine_directory, server_command};
use tt_session::{ModelId, Observation, Reason, Source, SourceState};
use tt_target::{Engine, EngineSearch, Error, IdleReason};

use crate::{
    model,
    next::{MAX_WAIT, THREE_SCANS, next_engine},
    pages::{
        assert_same_as_kernel, drop_cached_pages, in_ram, loaded_bytes, reported_read_bytes,
        session,
    },
    trace_until_exit,
};

#[test]
#[ignore = "needs root"]
fn root_model_file_of_a_process_without_ggml_is_traced() {
    let routed = model("mapped");
    let file = File::open(&routed.file).unwrap();
    let bytes = file.metadata().unwrap().len();
    let mut process = Mapper::start(&routed.file, &[]).unwrap();
    let pid = process.pid();

    // Any program can map a model file, so this isn't an engine unless the user selects it.
    let unselected = Engine::open(pid, &[], false);
    assert_eq!(unselected.err(), Some(Error::NoEngine));
    // It never replaces an engine whose passes can be traced.
    let search = || EngineSearch::new(Some(&pid.to_string()), &[]);
    assert!(search().poll(Some((1, IdleReason::NoModel))).is_err());
    let (found, engine) = search().poll(None).ok().unwrap();
    assert_eq!(
        (found, engine.passes_error()),
        (pid, Some(&Error::NoEngine))
    );

    let trace = trace_until_exit(engine, || {
        // The header was read to find out whether this is a model file.
        drop_cached_pages(&file);
        assert!(!in_ram(&file).contains(&true));
        process.read(bytes / 4, bytes / 2).unwrap();
        process.exit().unwrap();
    });
    assert!(matches!(
        trace.all.last(),
        Some(Observation::TargetExited { .. })
    ));
    // The file is still open, but that doesn't mean that the model is being loaded.
    let is_loading =
        |observation: &&Observation| matches!(observation, Observation::ModelLoading { .. });
    assert_eq!(trace.all.iter().find(is_loading), None);
    let read = loaded_bytes(&file, &vec![false; in_ram(&file).len()]);
    assert!(read >= bytes / 4);
    assert_eq!(reported_read_bytes(&trace, ModelId(1)), read);
    let session = session(&trace);
    let reason = Reason::UnsupportedEngine(Error::NoEngine.to_string());
    assert_eq!(
        session.sources()[&Source::Tensors],
        SourceState::Unavailable(reason)
    );
    assert_same_as_kernel(&session, &[file]);
}

/// For example, a Python program can read the metadata of a model before it loads llama.cpp.
#[test]
#[ignore = "needs root and the engine"]
fn root_process_is_opened_again_when_it_has_loaded_ggml() {
    let routed = model("loads_ggml");
    let mut process = Mapper::start(&routed.file, &[]).unwrap();
    let pid = process.pid();
    let traced = Some((pid, IdleReason::NoPasses { has_model: true }));
    let mut search = EngineSearch::new(None, &[]);
    let mut poll = || {
        let found = search.poll(traced).ok();
        found.map(|(found, engine)| (found, engine.passes_error().is_none()))
    };
    assert_eq!([poll(), poll(), poll()], [None; 3]);

    // In older versions of ggml, everything is in one library.
    let directory = engine_directory().unwrap();
    let libraries = ["libggml-base.so", "libggml.so"].map(|name| directory.join(name));
    let library = libraries.iter().find(|library| library.exists());
    process.load_library(library.unwrap()).unwrap();
    // The first poll only notices that there is a new library.
    assert_eq!([poll(), poll()], [None, Some((pid, true))]);

    // If the user has selected the process, its children are searched as well.
    let mut search = EngineSearch::new(Some(&pid.to_string()), &[]);
    let (found, engine) = next_engine(&mut search, traced, MAX_WAIT).unwrap();
    assert_eq!((found, engine.passes_error()), (pid, None));
}

/// The user has selected a program that maps the model file and then starts an engine.
#[test]
#[ignore = "needs root and the engine"]
fn root_child_with_ggml_replaces_its_parent_without() {
    let routed = model("parent");
    let (server, options, client) = server_command().unwrap();
    let mut child: Vec<&OsStr> = vec![server.as_os_str()];
    child.extend(options.iter().map(OsStr::new));
    child.extend([OsStr::new("-m"), routed.file.as_os_str()]);
    let mut process = Mapper::start(&routed.file, &child).unwrap();
    let pid = process.pid();
    let mut selected = EngineSearch::new(Some(&pid.to_string()), &[]);
    let (found, engine) = selected.poll(None).ok().unwrap();
    assert!(found == pid && engine.passes_error().is_some());

    process.start_child().unwrap();
    client.wait_until_ready().unwrap();
    client.busy_during(|| {
        let traced = |has_model| Some((pid, IdleReason::NoPasses { has_model }));
        let (child, engine) = next_engine(&mut selected, traced(true), MAX_WAIT).unwrap();
        assert!(child != pid && engine.passes_error().is_none());

        // If nothing was selected, tensortop has chosen this process because of its model, and
        // stays with it as long as it has one.
        let mut search = EngineSearch::new(None, &[]);
        assert!(next_engine(&mut search, traced(true), THREE_SCANS).is_none());
        let next = next_engine(&mut search, traced(false), MAX_WAIT);
        assert_eq!(next.map(|(found, _)| found), Some(child));
    });
}
