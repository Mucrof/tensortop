//! A process that has mapped a model file but doesn't contain ggml.

use std::fs::File;

use tt_fixtures::Mapper;
use tt_session::{ModelId, Observation, Reason, Source, SourceState};
use tt_target::{Engine, EngineSearch, Error, IdleReason};

use crate::{
    model,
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
    let mut process = Mapper::start(&routed.file).unwrap();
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
