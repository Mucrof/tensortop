//! A process that has mapped a model file but doesn't contain ggml.

use std::{
    collections::BTreeSet,
    ffi::OsStr,
    fs::{self, File},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::{Mapper, Routed, engine_directory, lock_engine_search, server_command};
use tt_model::{Model, Piece, SetId};
use tt_session::{ModelId, Observation, PieceList, Reason, Source, SourceState, UncheckedReason};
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

/// Waits until the observations so far fulfill a condition.
fn wait_until(log: &Mutex<Vec<Observation>>, reached: impl Fn(&[Observation]) -> bool) {
    let started = Instant::now();
    while !reached(&log.lock().unwrap()) {
        assert!(started.elapsed() < Duration::from_secs(20), "no report");
        thread::sleep(Duration::from_millis(5));
    }
}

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

    let trace = trace_until_exit(engine, |log| {
        // The header was read to find out whether this is a model file.
        drop_cached_pages(&file);
        assert!(!in_ram(&file).contains(&true));
        process.read(bytes / 4, bytes / 2).unwrap();
        // Until the first query of the page cache has finished, the state of the pages is unknown.
        wait_until(log, |all| {
            all.iter().any(|one| matches!(one, Observation::Ram(_)))
        });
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

/// The names of the tensors, and the set and number of each expert.
type Pieces = (BTreeSet<String>, BTreeSet<(SetId, u32)>);

fn add_pieces(pieces: &mut Pieces, list: &PieceList, model: &Model) {
    let tensor = |id| model.tensor(id).unwrap();
    let names = list.tensors.iter().map(|id| tensor(*id).name.clone());
    pieces.0.extend(names);
    for (id, experts) in &list.experts {
        let set = tensor(*id).expert_set.unwrap();
        pieces.1.extend(experts.iter().map(|expert| (set, *expert)));
    }
}

/// Returns how many pages the kernel has evicted, or moved to other page frames, since the machine
/// was started. Some are counted twice.
/// KERNEL(7.0, 7.4): mm/vmstat.c vmstat_text
fn evicted_or_moved_pages() -> u64 {
    let counters = fs::read_to_string("/proc/vmstat").unwrap();
    let counters = counters.lines().filter_map(|line| line.split_once(' '));
    let counters = counters
        .filter(|(name, _)| name.starts_with("pgsteal_") || *name == "pgmigrate_success")
        .map(|(_, count)| count.parse::<u64>().unwrap());
    counters.sum()
}

/// If the kernel evicts or moves pages of a process, it removes page table entries, and tensortop
/// reports that it doesn't know whether some of the pages were accessed. The test is then repeated.
#[test]
#[ignore = "needs root"]
fn root_accessed_tensors_and_experts_are_reported() {
    let _lock = tt_fixtures::lock_idle_page_tracking().unwrap();
    let routed = model("accessed");
    for _ in 0..5 {
        let before = evicted_or_moved_pages();
        let Err(unknown) = compare_accessed_pieces(&routed) else {
            return;
        };
        assert_ne!(evicted_or_moved_pages(), before, "{unknown}");
    }
    panic!("the kernel has evicted or moved pages during every attempt");
}

/// Checks that exactly the tensors and experts that a process reads are reported. Returns an error
/// if some of them are unknown because a page table entry was removed.
fn compare_accessed_pieces(routed: &Routed) -> Result<(), String> {
    let model = tt_model::open(&routed.file).unwrap();
    let file = File::open(&routed.file).unwrap();
    // The kernel skips pages that are being written to disk when it clears accessed bits.
    file.sync_all().unwrap();
    let mut process = Mapper::start(&routed.file, &[]).unwrap();
    // The bit of a new page table entry is already set, so create all of them now.
    process.read(0, file.metadata().unwrap().len()).unwrap();
    process.flush().unwrap();

    // Every tensor starts at a page boundary. The norm is smaller than a page. An expert has 4.5
    // KiB in each tensor, so expert 0 has the first page for itself and shares the second one with
    // expert 1. Expert 8 has the tenth page, and shares the next one with expert 9.
    let tensor = |name: &str| model.tensor(model.find(name).unwrap()).unwrap();
    let set = tensor("blk.4.ffn_up_exps.weight").expert_set.unwrap();
    let (matrix, norm) = ("blk.1.attn_k.weight", "blk.2.attn_norm.weight");
    let mut ranges = vec![tensor(matrix).range, tensor(norm).range];
    ranges.extend(
        [0, 8]
            .map(|expert| model.ranges(Piece::Expert { set, expert }))
            .concat(),
    );

    let engine = Engine::open(process.pid(), &[], true).unwrap();
    let trace = trace_until_exit(engine.with_accessed_bits(), |log| {
        let window_count = |all: &[Observation]| {
            let is_window = |one: &&Observation| matches!(one, Observation::Accessed(_));
            all.iter().filter(is_window).count()
        };
        let wait_for_windows = |count| {
            let before = window_count(&log.lock().unwrap());
            wait_until(log, |all| window_count(all) >= before + count);
        };
        wait_for_windows(1);
        process.fill_tlb().unwrap();
        for range in &ranges {
            process.read(range.start, range.end).unwrap();
        }
        // The first one can have started before the accesses.
        wait_for_windows(2);
        // llama.cpp does this when it has loaded a model, so the accesses until now don't count.
        process.close_file().unwrap();
        let is_loaded = |one: &Observation| matches!(one, Observation::ModelLoaded { .. });
        wait_until(log, |all| all.iter().any(is_loaded));
        wait_for_windows(2);
        process.exit().unwrap();
    });
    let (mut accessed, mut shared) = (Pieces::default(), Pieces::default());
    for observation in &trace.all {
        let Observation::Accessed(window) = observation else {
            continue;
        };
        add_pieces(&mut accessed, &window.accessed, &model);
        for (reason, list) in &window.unchecked {
            let mut pieces = Pieces::default();
            add_pieces(&mut pieces, list, &model);
            match reason {
                UncheckedReason::RowsRevealText => {
                    let table = "token_embd.weight".to_owned();
                    assert_eq!(pieces, (BTreeSet::from([table]), BTreeSet::new()));
                }
                UncheckedReason::SharedEntry => add_pieces(&mut shared, list, &model),
                UncheckedReason::RemovedEntry | UncheckedReason::Changed => {
                    return Err(format!("{reason:?}: {pieces:?}"));
                }
                UncheckedReason::NotMapped => panic!("{pieces:?}"),
            }
        }
    }
    let pieces = |name: &str, experts: [u32; 2]| {
        let experts = experts.map(|expert| (set, expert));
        (BTreeSet::from([name.to_owned()]), BTreeSet::from(experts))
    };
    assert_eq!(accessed, pieces(matrix, [0, 8]));
    assert_eq!(shared, pieces(norm, [1, 9]));

    let session = session(&trace);
    let all: Vec<Piece> = model.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
    let after_load = session.accessed(ModelId(1), &all).unwrap();
    assert_eq!(after_load.accessed_bytes, 0);
    assert_eq!(after_load.never_seen_bytes, after_load.not_seen_bytes);
    assert_eq!(session.sources()[&Source::Accessed], SourceState::Working);
    Ok(())
}

/// For example, a Python program can read the metadata of a model before it loads llama.cpp.
#[test]
#[ignore = "needs root and the engine"]
fn root_process_is_opened_again_when_it_has_loaded_ggml() {
    let routed = model("loads_ggml");
    let mut process = Mapper::start(&routed.file, &[]).unwrap();
    let pid = process.pid();
    let traced = Some((pid, IdleReason::NoPasses { has_model: true }));
    let _lock = lock_engine_search().unwrap();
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
        let _lock = lock_engine_search().unwrap();
        let mut search = EngineSearch::new(None, &[]);
        assert!(next_engine(&mut search, traced(true), THREE_SCANS).is_none());
        // This search covers the whole machine and returns the engine that was started last, which
        // can be one of another test for a while.
        let begin = Instant::now();
        while next_engine(&mut search, traced(false), MAX_WAIT).unwrap().0 != child {
            assert!(begin.elapsed() < MAX_WAIT);
        }
    });
}
