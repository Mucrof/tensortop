//! Short hand-written recordings, with the expected state after some of their lines.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use tt_model::{Piece, SetId, TensorId};
use tt_session::recording::from_line;
use tt_session::{
    Accessed, Amount, BytesByLocation, BytesRead, CacheLookups, DiskActivity, EngineState,
    LoadState, ModelId, ModelView, PassEnd, PassKind, PassNumber, Reason, Residency, Session, Time,
    Usage, WindowSize,
};

const START: &str = r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","experts":"working","ram":"working","disk":"working"}}"#;

/// An embedding table on pages 1 to 8, a router on page 9, a stacked tensor of four experts on
/// pages 9 to 17, and a norm on page 17.
const MODEL: &str = r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[2],"value_experts_used":[],"files":[["tiny.gguf",73728]],"tensors":[["token_embd.weight",0,[64,128],0,4096,32768],["blk.0.ffn_gate_inp.weight",0,[64,4],0,36864,1024],["blk.0.ffn_up_exps.weight",0,[64,32,4],0,37888,32768],["output_norm.weight",0,[64],0,70656,256]]}"#;

const GRAPH: &str = r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"rows","file"],[1,"whole","file"],[2,"experts","file"],[3,"whole","file"]],"experts":[[2,2]],"matched":4}"#;

const THIS_PASS: ModelId = ModelId(1);

fn play(session: &mut Session, line: &str) {
    let parsed = from_line(line).unwrap_or_else(|error| panic!("{error}: {line}"));
    let observation = parsed.expect("a known kind of line");
    session
        .observe(observation)
        .unwrap_or_else(|error| panic!("{error}: {line}"));
}

fn session_after(lines: &[&str]) -> Session {
    let mut session = Session::new(usize::MAX);
    lines.iter().for_each(|line| play(&mut session, line));
    session
}

fn whole_model() -> Vec<Piece> {
    (0..4)
        .map(|number| Piece::Tensor(TensorId(number)))
        .collect()
}

/// A location from a graph takes precedence over one that a memory search has found, even if the
/// search came later. A model that isn't loaded has no locations.
#[test]
fn graph_locations_take_precedence_over_memory_search() {
    let mut session = session_after(&[
        START,
        MODEL,
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[1,"whole","copied"]],"experts":[],"matched":1}"#,
        r#"{"placed":1,"at":1000,"tensors":[[1,"file"],[3,"copied"]]}"#,
        r#"{"ram":1,"at":2000,"pages":[],"copies":[[3,0,256]],"tables":[]}"#,
    ]);
    let bytes_at = |session: &Session, tensor| {
        let stats = session
            .current(THIS_PASS)
            .unwrap()
            .stats(&[Piece::Tensor(TensorId(tensor))]);
        let bytes = stats.locations.all().map(|(_, at)| at.bytes());
        (
            bytes,
            stats.locations.scan_only_bytes,
            stats.locations.copied.in_ram_bytes,
        )
    };
    assert_eq!(bytes_at(&session, 1), ([0, 0, 1024, 0, 0], 0, 0));
    assert_eq!(bytes_at(&session, 3), ([0, 0, 256, 0, 0], 256, 256));
    for wrong in [
        r#"{"placed":2,"at":3000,"tensors":[]}"#,
        r#"{"placed":1,"at":3000,"tensors":[[4,"file"]]}"#,
    ] {
        let observation = from_line(wrong).unwrap().unwrap();
        assert!(session.observe(observation).is_err(), "{wrong}");
    }
    for without in ["model_loading", "model_gone"] {
        play(&mut session, &format!(r#"{{"{without}":1,"at":4000}}"#));
        assert_eq!(bytes_at(&session, 3), ([256, 0, 0, 0, 0], 0, 0));
        let observation = from_line(r#"{"placed":1,"at":5000,"tensors":[[3,"file"]]}"#);
        assert!(
            session.observe(observation.unwrap().unwrap()).is_err(),
            "{without}"
        );
    }
}

/// A pass uses the experts 1 and 3, and finds 0 and 1 in the engine's expert cache. While it runs, the
/// kernel reads all four experts from the disk and evicts them again.
const PASS_WITH_CACHE: [&str; 4] = [
    r#"{"ram":1,"at":500,"pages":[],"copies":[],"tables":[]}"#,
    r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
    r#"{"pass":1,"ns":1000,"experts":[[1,3]],"cached":["3"],"rows":[[0,1]]}"#,
    r#"{"disk":[1],"at":3000,"model":1,"read":[[0,9,9,0]],"gone":[[0,9,9,0]],"tables":[]}"#,
];
const EXPERT_BYTES: u64 = 8192;

fn expert(expert: u32) -> [Piece; 1] {
    let set = SetId(0);
    [Piece::Expert { set, expert }]
}

#[test]
fn experts_in_the_expert_cache_count_as_gpu_memory_in_their_pass() {
    let mut session = session_after(&[&[START, MODEL, GRAPH], &PASS_WITH_CACHE[..]].concat());
    let now = session.current(THIS_PASS).unwrap();
    let lookups = |pieces: &[Piece]| now.cache_lookups(pieces);
    let expected = |experts, used, hits, cached| {
        Some(CacheLookups {
            experts,
            used,
            hits,
            cached,
            cached_bytes: cached * EXPERT_BYTES,
        })
    };
    assert_eq!(lookups(&whole_model()), expected(4, 2, 1, 2));
    assert_eq!(lookups(&expert(0)), expected(1, 0, 0, 1));
    assert_eq!(lookups(&expert(1)), expected(1, 1, 1, 1));
    assert_eq!(lookups(&expert(2)), expected(1, 0, 0, 0));
    assert_eq!(lookups(&expert(3)), expected(1, 1, 0, 0));
    assert_eq!(lookups(&[Piece::Tensor(TensorId(1))]), None);

    let evicted = BytesByLocation {
        file: Residency {
            not_in_ram_bytes: EXPERT_BYTES,
            ..Residency::default()
        },
        ..BytesByLocation::default()
    };
    let on_gpu = BytesByLocation {
        gpu: Residency {
            in_ram_bytes: EXPERT_BYTES,
            ..Residency::default()
        },
        ..BytesByLocation::default()
    };
    // The engine didn't read the experts in the cache from the file.
    for (number, with_cache, used) in [
        (0, on_gpu, 0),
        (1, on_gpu, 0),
        (2, evicted, 0),
        (3, evicted, EXPERT_BYTES),
    ] {
        let stats = now.stats(&expert(number));
        assert_eq!(stats.locations, evicted, "{number}");
        assert_eq!(stats.locations_with_cache, with_cache, "{number}");
        let disk = stats.disk.unwrap();
        assert_eq!(disk.read_bytes, EXPERT_BYTES, "{number}");
        assert_eq!(disk.used, Amount::Exactly(used), "{number}");
    }

    // The cache is freed together with the model.
    play(&mut session, r#"{"model_gone":1,"at":4000}"#);
    let now = session.current(THIS_PASS).unwrap().stats(&expert(0));
    assert_eq!(now.locations_with_cache, now.locations);
    let after_pass = session.at_pass(THIS_PASS, PassNumber(1)).unwrap();
    assert_eq!(after_pass.stats(&expert(0)).locations_with_cache, on_gpu);
}

/// Older recordings don't contain what was in the cache, and it can be unknown for some passes.
#[test]
fn unknown_content_of_the_expert_cache_is_not_counted_as_misses() {
    let mut session = session_after(&[
        START,
        MODEL,
        GRAPH,
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"pass":1,"ns":1000,"experts":[[1,3]],"rows":[[0,1]]}"#,
    ]);
    let now = session.current(THIS_PASS).unwrap();
    assert_eq!(now.cache_lookups(&whole_model()), None);
    let stats = now.stats(&expert(0));
    assert_eq!(stats.locations_with_cache, stats.locations);

    // Some of the used experts are unknown, so the number of misses is as well.
    for line in [
        r#"{"begin":2,"at":4000,"list":7,"tokens":2,"outputs":1}"#,
        r#"{"pass":2,"ns":1000,"experts":[{"seen":[1],"why":"lost","records":1}],"cached":["3"],"rows":[[0,2]]}"#,
    ] {
        play(&mut session, line);
    }
    let now = session.current(THIS_PASS).unwrap();
    assert_eq!(now.cache_lookups(&whole_model()), None);
    let gpu = now.stats(&expert(0)).locations_with_cache.gpu;
    assert_eq!(gpu.in_ram_bytes, EXPERT_BYTES);
}

/// The layer has four experts, so their numbers need four bits.
#[test]
fn cached_experts_that_the_layer_does_not_have_are_rejected() {
    for (cached, is_valid) in [("f", true), ("10", false)] {
        let mut session = session_after(&[START, MODEL, GRAPH, PASS_WITH_CACHE[1]]);
        let end = PASS_WITH_CACHE[2].replace(r#"["3"]"#, &format!(r#"["{cached}"]"#));
        let result = session.observe(from_line(&end).unwrap().unwrap());
        assert_eq!(result.is_ok(), is_valid, "{cached}: {result:?}");
    }
}

/// The window lists the router and expert 0 as accessed. The norm shares a page table entry with
/// expert 3, so both are uncertain, and no access was seen to experts 1 and 2.
#[test]
fn accessed_bytes_are_divided_by_result() {
    const WINDOW: &str = r#"{"accessed":1,"from":2000,"at":5000,"tensors":[1],"experts":[[2,[0]]],"unchecked":[["rows_are_text",[0],[]],["shared",[3],[[2,[3]]]]]}"#;
    let accessed = |session: &Session, pieces: &[Piece]| session.accessed(THIS_PASS, pieces);
    let at = Accessed {
        start: Time(2000),
        end: Time(5000),
        ..Accessed::default()
    };
    let expert = |expert| Piece::Expert {
        set: SetId(0),
        expert,
    };
    let start = START.replace(r#""disk":"working""#, r#""accessed":"working""#);
    let mut session = session_after(&[&start, MODEL]);
    assert_eq!(accessed(&session, &whole_model()), None);
    play(&mut session, WINDOW);
    let all = Accessed {
        accessed_bytes: 1024 + 8192,
        not_seen_bytes: 2 * 8192,
        table_bytes: 32768,
        shared_bytes: 256 + 8192,
        ..at
    };
    assert_eq!(accessed(&session, &whole_model()), Some(all));
    // Half of expert 0, and a quarter of expert 1.
    let bytes = Piece::Bytes {
        tensor: TensorId(2),
        start: 4096,
        end: 10240,
    };
    let of_two = Accessed {
        accessed_bytes: 4096,
        not_seen_bytes: 2048,
        ..at
    };
    assert_eq!(accessed(&session, &[bytes]), Some(of_two));

    // Only the latest window counts. An expert can be named by any reason.
    play(
        &mut session,
        r#"{"accessed":1,"from":5000,"at":9000,"tensors":[],"experts":[],"unchecked":[["changed",[],[[2,[1]]]],["not_mapped",[],[[2,[2]]]]]}"#,
    );
    let at = Accessed {
        start: Time(5000),
        end: Time(9000),
        ..Accessed::default()
    };
    for (number, expected) in [
        (
            0,
            Accessed {
                not_seen_bytes: 8192,
                ..at
            },
        ),
        (
            1,
            Accessed {
                changed_bytes: 8192,
                ..at
            },
        ),
        (
            2,
            Accessed {
                not_mapped_bytes: 8192,
                ..at
            },
        ),
    ] {
        assert_eq!(accessed(&session, &[expert(number)]), Some(expected));
    }

    // If the source fails, its last window says nothing about the present.
    let failed = r#"{"source":"accessed","state":{"why":"needs_root"},"at":9500}"#;
    play(&mut session, failed);
    assert_eq!(accessed(&session, &whole_model()), None);
    let works = r#"{"source":"accessed","state":"working","at":9600}"#;
    play(&mut session, works);
    assert!(accessed(&session, &whole_model()).is_some());
    // The engine can map a reloaded model somewhere else.
    play(&mut session, r#"{"model_loading":1,"at":10000}"#);
    assert_eq!(accessed(&session, &whole_model()), None);
    play(&mut session, r#"{"model_loaded":1,"at":11000}"#);
    assert_eq!(accessed(&session, &whole_model()), None);
}

/// A tensor that the engine reads from a copy never shows an access.
#[test]
fn bytes_without_any_access_are_counted_since_the_load() {
    const ALL_BUT_TABLE: u64 = 1024 + 4 * 8192 + 256;
    let start = START.replace(r#""disk":"working""#, r#""accessed":"working""#);
    let mut session = session_after(&[&start, MODEL]);
    let mut never_seen = |at: u64, pieces: &str| {
        let line = format!(r#"{{"accessed":1,"from":{at},"at":{at},{pieces}}}"#);
        play(&mut session, &line);
        let accessed = session.accessed(THIS_PASS, &whole_model()).unwrap();
        assert!(accessed.never_seen_bytes <= accessed.not_seen_bytes);
        accessed.never_seen_bytes
    };
    let nothing = r#""tensors":[],"experts":[],"unchecked":[["rows_are_text",[0],[]]]"#;
    assert_eq!(never_seen(1000, nothing), ALL_BUT_TABLE);
    // An expert that isn't mapped can't have been accessed, so the other three still count.
    let router = r#""tensors":[1],"experts":[],"unchecked":[["rows_are_text",[0],[]],["not_mapped",[],[[2,[2]]]]]"#;
    assert_eq!(never_seen(2000, router), 3 * 8192 + 256);
    assert_eq!(never_seen(3000, nothing), ALL_BUT_TABLE - 1024);
    // The kernel has evicted pages, which doesn't mean that the engine has read them before.
    let evicted = r#""tensors":[],"experts":[],"unchecked":[["rows_are_text",[0],[]],["removed",[3],[[2,[1]]]]]"#;
    assert_eq!(never_seen(3100, evicted), 3 * 8192);
    assert_eq!(never_seen(3200, nothing), ALL_BUT_TABLE - 1024);
    // One expert is enough for its set, even if it's unknown whether it was accessed.
    let possible = r#""tensors":[],"experts":[],"unchecked":[["rows_are_text",[0],[]],["changed",[],[[2,[3]]]]]"#;
    assert_eq!(never_seen(4000, possible), 256);
    assert_eq!(never_seen(5000, nothing), 256);

    for line in [
        r#"{"model_loading":1,"at":6000}"#,
        r#"{"model_loaded":1,"at":7000}"#,
    ] {
        play(&mut session, line);
    }
    let line = format!(r#"{{"accessed":1,"from":7000,"at":8000,{nothing}}}"#);
    play(&mut session, &line);
    let accessed = session.accessed(THIS_PASS, &whole_model()).unwrap();
    assert_eq!(accessed.never_seen_bytes, ALL_BUT_TABLE);
}

/// It's uncertain when an unknown engine has finished loading a model, so the model counts as loaded
/// from the start. Until the end of the load, the engine reads tensors that it only copies.
#[test]
fn accesses_before_the_end_of_a_load_are_ignored() {
    let start = START.replace(r#""disk":"working""#, r#""accessed":"working""#);
    let mut session = session_after(&[&start, MODEL]);
    let window = |start: u64, end: u64, tensors: &str| {
        format!(
            r#"{{"accessed":1,"from":{start},"at":{end},"tensors":[{tensors}],"experts":[],"unchecked":[]}}"#
        )
    };
    let all = |session: &Session| session.accessed(THIS_PASS, &whole_model());
    play(&mut session, &window(1000, 2000, "1,3"));
    assert_eq!(all(&session).unwrap().accessed_bytes, 1024 + 256);
    play(&mut session, r#"{"model_loaded":1,"at":2500}"#);
    assert_eq!(all(&session), None);
    // This window began before the end of the load.
    play(&mut session, &window(2000, 3000, "1,3"));
    assert_eq!(all(&session), None);
    play(&mut session, &window(3000, 4000, "3"));
    let accessed = all(&session).unwrap();
    assert_eq!(accessed.accessed_bytes, 256);
    assert_eq!(accessed.never_seen_bytes, accessed.not_seen_bytes);
    // An invalid window is still an error.
    play(&mut session, r#"{"model_loaded":1,"at":5000}"#);
    let invalid = from_line(&window(4000, 5000, "99")).unwrap().unwrap();
    assert!(session.observe(invalid).is_err());
}

#[test]
fn accessed_window_with_unknown_or_repeated_pieces_is_rejected() {
    let window = |rest: &str| format!(r#"{{"accessed":1,"from":2000,"at":5000,{rest}}}"#);
    let mut session = session_after(&[START, MODEL]);
    for (wrong, reason) in [
        (
            window(r#""tensors":[4],"experts":[],"unchecked":[]"#),
            "unknown tensor",
        ),
        (
            window(r#""tensors":[],"experts":[[4,[0]]],"unchecked":[]"#),
            "unknown tensor",
        ),
        (
            window(r#""tensors":[],"experts":[[1,[0]]],"unchecked":[]"#),
            "not an expert tensor",
        ),
        (
            window(r#""tensors":[],"experts":[[2,[4]]],"unchecked":[]"#),
            "invalid expert numbers",
        ),
        (
            window(r#""tensors":[1],"experts":[],"unchecked":[["shared",[1],[]]]"#),
            "a tensor or expert is listed twice",
        ),
        (
            window(r#""tensors":[],"experts":[[2,[3]],[2,[3]]],"unchecked":[]"#),
            "a tensor or expert is listed twice",
        ),
        (
            r#"{"accessed":1,"from":2,"at":1,"tensors":[],"experts":[],"unchecked":[]}"#.to_owned(),
            "the time window ends before it starts",
        ),
        (
            r#"{"accessed":2,"from":1,"at":2,"tensors":[],"experts":[],"unchecked":[]}"#.to_owned(),
            "unknown model",
        ),
    ] {
        let observation = from_line(&wrong).unwrap().unwrap();
        let error = session.observe(observation).unwrap_err();
        assert_eq!(error.to_string(), reason, "{wrong}");
    }
    let valid = window(r#""tensors":[],"experts":[],"unchecked":[]"#);
    play(&mut session, &valid);
    for without in ["model_loading", "model_gone"] {
        play(&mut session, &format!(r#"{{"{without}":1,"at":6000}}"#));
        let error = session.observe(from_line(&valid).unwrap().unwrap());
        let error = error.unwrap_err().to_string();
        assert_eq!(error, "accesses to a model that is not loaded");
    }
}

/// What is read before the first pass has no pass to belong to, so it's reported by time. The
/// intervals have different lengths: 1 s, 0.5 s twice, and 4 s.
#[test]
fn reads_without_a_pass_are_divided_by_time() {
    const SECOND: u64 = 1_000_000_000;
    let mut session = session_after(&[START, MODEL]);
    let by_second = |session: &Session, count| -> Vec<u64> {
        let reads = session.reads_by_time(THIS_PASS, SECOND, count);
        reads.iter().map(|read| read.model).collect()
    };
    let latest = |session: &Session, pieces: &[Piece]| {
        let reads = session.latest_reads(THIS_PASS, SECOND, pieces);
        reads.map(|disk| disk.read_bytes)
    };
    assert_eq!(by_second(&session, 9), []);
    assert_eq!(latest(&session, &whole_model()), None);

    // The first page contains nothing of the model, so only one of the two counts.
    play(
        &mut session,
        r#"{"disk":[],"at":1000000000,"model":1,"read":[[0,0,1,0],[0,10,1,0]],"gone":[],"tables":[]}"#,
    );
    assert_eq!(by_second(&session, 9), [4096]);
    for line in [
        r#"{"disk":[],"at":1500000000,"model":1,"read":[[0,11,2,0]],"gone":[],"tables":[]}"#,
        r#"{"disk":[],"at":2000000000,"model":1,"read":[[0,13,1,0]],"gone":[],"tables":[]}"#,
    ] {
        play(&mut session, line);
    }
    assert_eq!(by_second(&session, 9), [3 * 4096, 4096]);
    assert_eq!(latest(&session, &whole_model()), Some(3 * 4096));

    play(
        &mut session,
        r#"{"disk":[],"at":6000000000,"model":1,"read":[[0,14,2,0]],"gone":[],"tables":[[0,8192,0]],"again":8192,"other":400}"#,
    );
    assert_eq!(
        by_second(&session, 9),
        [6144, 6144, 6144, 6144, 12288, 4096]
    );
    assert_eq!(by_second(&session, 2), [6144, 6144]);
    let first = session.reads_by_time(THIS_PASS, SECOND, 1);
    let first_second = BytesRead {
        model: 6144,
        other: 100,
    };
    assert_eq!(first, [first_second]);
    // A part of an interval can't be assigned to pieces of the model, so all of it counts.
    let table = [Piece::Tensor(TensorId(0))];
    assert_eq!(latest(&session, &table), Some(8192));
    assert_eq!(latest(&session, &whole_model()), Some(4 * 4096));

    // The engine is idle for two seconds. The slices only move when an interval ends, because its
    // report arrives after the other observations of the same second.
    for at in [7, 8] {
        let before = by_second(&session, 9);
        let counters = format!(r#"{{"alive":{at}000000000,"cpu":0,"read":0,"swap":0}}"#);
        play(&mut session, &counters);
        assert_eq!(by_second(&session, 9), before);
        let interval = format!(
            r#"{{"disk":[],"at":{at}000000000,"model":1,"read":[],"gone":[],"tables":[]}}"#
        );
        play(&mut session, &interval);
    }
    assert_eq!(by_second(&session, 4), [0, 0, 6144, 6144]);
    assert_eq!(by_second(&session, 1), [0]);
    assert_eq!(latest(&session, &whole_model()), Some(0));

    // If tracing fails, no interval follows, and the last one gets older and older.
    let failed = r#"{"source":"disk","state":{"why":"needs_root"},"at":8000000000}"#;
    play(&mut session, failed);
    assert_eq!(by_second(&session, 9), []);
    assert_eq!(latest(&session, &whole_model()), None);
    play(
        &mut session,
        r#"{"source":"disk","state":"working","at":8000000000}"#,
    );
    assert_eq!(by_second(&session, 1), [0]);

    // The reads of a pass belong to the pass.
    play(&mut session, GRAPH);
    play(
        &mut session,
        r#"{"begin":1,"at":9100000000,"list":7,"tokens":1,"outputs":1}"#,
    );
    play(
        &mut session,
        r#"{"disk":[1],"at":9200000000,"model":1,"read":[[0,10,1,0]],"gone":[],"tables":[]}"#,
    );
    assert_eq!(by_second(&session, 9), []);
    assert_eq!(latest(&session, &whole_model()), Some(0));
}

/// The engine loads the model with direct I/O. It reads the first page of the experts, which also
/// contains the gate, once more through the page cache.
#[test]
fn direct_io_counts_as_read_but_not_as_cached() {
    let mut session = session_after(&[START, MODEL]);
    for line in [
        r#"{"ram":1,"at":0,"pages":[],"copies":[],"tables":[]}"#,
        r#"{"disk":[],"at":1000000000,"model":1,"read":[],"gone":[],"tables":[],"direct":[[0,9,9,0]],"direct_tables":[[0,32768]]}"#,
        r#"{"disk":[],"at":2000000000,"model":1,"read":[[0,9,1,0]],"gone":[],"tables":[],"direct":[[0,9,2,0]]}"#,
    ] {
        play(&mut session, line);
    }
    let read_bytes = |pieces: &[Piece]| {
        let reads = session.latest_reads(THIS_PASS, 1_000_000_000, pieces);
        reads.unwrap().read_bytes
    };
    let experts = [Piece::Tensor(TensorId(2))];
    // Page 9 is in both lists, but it counts once.
    assert_eq!(read_bytes(&whole_model()), 2 * 4096);
    assert_eq!(read_bytes(&experts), 2 * 4096 - 1024);
    let slices = session.reads_by_time(THIS_PASS, 1_000_000_000, 2);
    let slices: Vec<u64> = slices.iter().map(|slice| slice.model).collect();
    // The last page also contains 2816 bytes after the end of the model.
    assert_eq!(slices, [2 * 4096, 17 * 4096 - 2816]);
    let in_ram = |pieces: &[Piece]| {
        let stats = session.current(THIS_PASS).unwrap().stats(pieces);
        stats.locations.file.in_ram_bytes
    };
    assert_eq!(in_ram(&whole_model()), 4096);
    assert_eq!(in_ram(&[Piece::Tensor(TensorId(0))]), 0);
    assert_eq!(in_ram(&experts), 4096 - 1024);
}

/// A pass of five seconds with two intervals. The first one ends after three seconds, and the
/// second one is reported after the next pass has begun.
#[test]
fn disk_reads_are_partial_until_last_interval_is_reported() {
    let mut session = session_after(&[START, MODEL, GRAPH]);
    play(
        &mut session,
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
    );
    let reads = |session: &Session| {
        let disk = session
            .at_pass(THIS_PASS, PassNumber(1))
            .unwrap()
            .disk(&whole_model());
        disk.map(|disk| (disk.read_bytes, disk.is_partial))
    };
    assert_eq!(reads(&session), None);
    for (line, wanted) in [
        (
            r#"{"disk":[1],"at":3000001000,"model":1,"read":[[0,9,2,0]],"gone":[],"tables":[]}"#,
            (8192, true),
        ),
        (
            r#"{"pass":1,"ns":5000000000,"experts":[[0,2]],"rows":[[0,1]]}"#,
            (8192, true),
        ),
        (
            r#"{"begin":2,"at":5000002000,"list":7,"tokens":1,"outputs":1}"#,
            (8192, true),
        ),
        (
            r#"{"disk":[1],"at":5000001900,"model":1,"read":[[0,11,2,0]],"gone":[],"tables":[]}"#,
            (16384, false),
        ),
    ] {
        play(&mut session, line);
        assert_eq!(reads(&session), Some(wanted), "after {line}");
    }
    // The sum of both passes is partial while the second one is running.
    play(
        &mut session,
        r#"{"disk":[2],"at":5000002500,"model":1,"read":[],"gone":[],"tables":[]}"#,
    );
    let both = session
        .current(THIS_PASS)
        .unwrap()
        .window(PassKind::Generating, 64)
        .disk(&whole_model());
    let wanted = DiskActivity {
        read_bytes: 16384,
        // The router and expert 0. Expert 2 is on later pages.
        used: Amount::Exactly(1024 + 8192),
        is_partial: true,
        ..DiskActivity::default()
    };
    assert_eq!(both, Some(wanted));
}

/// If it's unknown when a pass ended, its disk reads are complete when an interval without this pass
/// has been reported.
#[test]
fn disk_reads_without_a_duration_are_partial_until_next_interval() {
    let mut session = session_after(&[START, MODEL, GRAPH]);
    for (line, wanted) in [
        (
            r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
            None,
        ),
        (
            r#"{"disk":[1],"at":3000001000,"model":1,"read":[[0,9,2,0]],"gone":[],"tables":[]}"#,
            Some((8192, true)),
        ),
        (
            r#"{"pass":1,"experts":[[0,2]],"rows":[[0,1]]}"#,
            Some((8192, true)),
        ),
        (
            r#"{"begin":2,"at":5000002000,"list":7,"tokens":1,"outputs":1}"#,
            Some((8192, true)),
        ),
        (
            r#"{"disk":[1],"at":5000001900,"model":1,"read":[[0,11,2,0]],"gone":[],"tables":[]}"#,
            Some((16384, true)),
        ),
        (
            r#"{"disk":[2],"at":5000002500,"model":1,"read":[],"gone":[],"tables":[]}"#,
            Some((16384, false)),
        ),
    ] {
        play(&mut session, line);
        let pass = session.at_pass(THIS_PASS, PassNumber(1)).unwrap();
        let disk = pass.disk(&whole_model());
        let reads = disk.map(|disk| (disk.read_bytes, disk.is_partial));
        assert_eq!(reads, wanted, "after {line}");
    }
}

/// The engine reads the rows of the embedding table from a copy. At first it's unknown how much of
/// the table is also in the page cache. After a snapshot, only the total is known.
#[test]
fn page_cache_bytes_beside_a_copy_can_be_unknown() {
    let graph = GRAPH.replace(r#"[0,"rows","file"]"#, r#"[0,"rows","copied"]"#);
    assert_ne!(graph, GRAPH);
    let mut session = session_after(&[
        START,
        MODEL,
        &graph,
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"pass":1,"ns":500,"experts":[[0,2]],"rows":[[0,1]]}"#,
    ]);
    let unused_cache = |session: &Session| {
        let half = Piece::Rows {
            tensor: TensorId(0),
            first: 0,
            count: 64,
        };
        [Piece::Tensor(TensorId(0)), half]
            .map(|piece| session.current(THIS_PASS).unwrap().stats(&[piece]))
            .map(|stats| stats.unused_cache)
    };
    assert_eq!(
        unused_cache(&session),
        [Amount::AtLeast(0), Amount::AtLeast(0)]
    );
    for (bytes, half) in [
        (0, Amount::Exactly(0)),
        (12288, Amount::AtLeast(0)),
        (32768, Amount::Exactly(16384)),
    ] {
        let ram = format!(
            r#"{{"ram":1,"at":2000,"pages":[],"copies":[[0,0,32768]],"tables":[[0,{bytes}]]}}"#
        );
        play(&mut session, &ram);
        assert_eq!(unused_cache(&session), [Amount::Exactly(bytes), half]);
    }
}

/// Contexts A and B read the whole model, C leaves out one tensor. Each case contains the contexts
/// of consecutive passes, and the main context after each of them. It also contains how many passes
/// are neither shown nor draft passes, before and after the engine exits.
#[test]
fn new_context_becomes_main_when_old_one_is_abandoned() {
    let reads = r#"[1,"whole","file"],[2,"experts","file"]"#;
    let graph = |number: u32, reads: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":{number},"reads":[{reads}],"experts":[[2,2]],"matched":1}}"#
        )
    };
    let whole = format!(r#"{reads},[3,"whole","file"]"#);
    let lists = [graph(1, &whole), graph(2, &whole), graph(3, reads)];
    let repeat = |context: &str, passes: usize| context.repeat(passes);
    let (sixty_four, all_a) = (repeat("C", 64), repeat("A", 65));
    for (passes, counted, left_out) in [
        // They take turns, then B runs twice in a row.
        ("AABABBBAA".to_owned(), "AAAAABBBA".to_owned(), [3, 3]),
        // Draft passes in between make no difference.
        ("ACBCCBCACA".to_owned(), "AAAAABBBBA".to_owned(), [2, 2]),
        // C runs before the first pass of A, as if to read the prompt, and after it.
        ("CCAC".to_owned(), "CCAA".to_owned(), [2, 3]),
        // The last pass could be a draft pass of the next one until the engine exits.
        ("AAB".to_owned(), "AAA".to_owned(), [0, 1]),
        // Until now, C has only computed draft passes.
        ("ACAC".to_owned(), "AAAA".to_owned(), [0, 0]),
        (format!("A{sixty_four}C"), format!("{all_a}C"), [1, 1]),
        (
            format!("A{sixty_four}A{sixty_four}CCA"),
            format!("{all_a}{all_a}CCA"),
            [66, 66],
        ),
    ] {
        let mut session = session_after(&[START, MODEL]);
        for graph in &lists {
            play(&mut session, graph);
        }
        let started = passes.char_indices().zip(counted.chars());
        for ((index, context), counted) in started {
            let call = index + 1;
            let graph = u32::from(context) - u32::from('A') + 1;
            let at = 1000 * call;
            play(
                &mut session,
                &format!(r#"{{"begin":{call},"at":{at},"list":{graph},"tokens":1,"outputs":1}}"#),
            );
            let calls = session.passes(THIS_PASS).map(|pass| pass.call.0);
            let numbered = (1..).zip(passes[..call].chars());
            let wanted = numbered.filter(|(_, context)| *context == counted);
            assert_eq!(
                calls.collect::<Vec<u64>>(),
                wanted.map(|(call, _)| call).collect::<Vec<u64>>(),
                "{counted} is the main context after pass {call} of {passes}"
            );
        }
        let before = session.passes_left_out(THIS_PASS);
        play(&mut session, r#"{"ended":1000000}"#);
        let after = session.passes_left_out(THIS_PASS);
        assert_eq!([before, after], left_out, "left out of {passes}");
    }
}

/// A prediction head proposes tokens. It's the only one that reads the norm. Its passes are a part
/// of the next pass of the main context, even if they end after that one has begun.
#[test]
fn draft_passes_are_a_part_of_the_next_pass() {
    fn pass(session: &Session, number: u64) -> ModelView<'_> {
        session.at_pass(THIS_PASS, PassNumber(number)).unwrap()
    }
    let (table, norm) = (Piece::Tensor(TensorId(0)), Piece::Tensor(TensorId(3)));
    let mut session = session_after(&[
        START,
        MODEL,
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"rows","file"],[1,"whole","file"],[2,"experts","file"]],"experts":[[2,2]],"matched":3}"#,
        r#"{"list":8,"model":1,"scheduler":2,"reads":[[0,"rows","file"],[3,"whole","file"]],"experts":[],"matched":2}"#,
        r#"{"begin":1,"at":1000,"list":7,"tokens":3,"outputs":1}"#,
        r#"{"pass":1,"ns":900,"experts":[[0,2]],"rows":[[0,3]]}"#,
        r#"{"disk":[1],"at":1950,"model":1,"read":[],"gone":[],"tables":[]}"#,
        r#"{"begin":2,"at":2000,"list":8,"tokens":1,"outputs":1}"#,
        r#"{"pass":2,"ns":900,"experts":[],"rows":[[0,1]]}"#,
        r#"{"disk":[2],"at":2950,"model":1,"read":[[0,17,1,0]],"gone":[],"tables":[]}"#,
    ]);
    // The next pass hasn't begun yet. Page 17 contains the norm and the last 1024 bytes of expert 3.
    let first = pass(&session, 1);
    assert_eq!(first.usage(&[norm]), Usage::No);
    let read = DiskActivity {
        read_bytes: 1024 + 256,
        used: Amount::Exactly(256),
        ..DiskActivity::default()
    };
    assert_eq!(first.reads_after_pass(&whole_model()), Some(read));

    play(
        &mut session,
        r#"{"begin":3,"at":3000,"list":7,"tokens":2,"outputs":2}"#,
    );
    assert_eq!(pass(&session, 1).reads_after_pass(&whole_model()), None);
    let second = pass(&session, 2);
    assert_eq!(second.usage(&[norm]), Usage::Yes(Amount::Exactly(256)));
    let disk = second.disk(&whole_model()).unwrap();
    assert_eq!((disk.read_bytes, disk.is_partial), (1024 + 256, true));

    for line in [
        r#"{"pass":3,"ns":900,"experts":[[0,2]],"rows":[[0,2]]}"#,
        r#"{"disk":[3],"at":3950,"model":1,"read":[[0,9,1,0]],"gone":[],"tables":[]}"#,
    ] {
        play(&mut session, line);
    }
    let second = pass(&session, 2);
    // The head has looked up one row, and the main context two.
    assert_eq!(second.usage(&[table]), Usage::Yes(Amount::Exactly(3 * 256)));
    // Page 9 contains the router and the first 3072 bytes of expert 0.
    let read = DiskActivity {
        read_bytes: 1024 + 256 + 4096,
        used: Amount::Exactly(256 + 4096),
        ..DiskActivity::default()
    };
    assert_eq!(second.disk(&whole_model()), Some(read));

    // On a GPU, the end of a draft pass can be reported after the next pass.
    for line in [
        r#"{"begin":4,"at":4000,"list":8,"tokens":1,"outputs":1}"#,
        r#"{"begin":5,"at":5000,"list":7,"tokens":2,"outputs":2}"#,
        r#"{"pass":5,"ns":900,"experts":[[0,2]],"rows":[[0,2]]}"#,
    ] {
        play(&mut session, line);
    }
    let last_use = |session: &Session| pass(session, 3).stats(&[norm]).last_use;
    let unknown = Usage::Unknown(Reason::NotEnded);
    assert_eq!(pass(&session, 3).usage(&[norm]), unknown);
    assert_eq!(last_use(&session), Some(PassNumber(2)));
    play(
        &mut session,
        r#"{"pass":4,"ns":1500,"experts":[],"rows":[[0,1]]}"#,
    );
    let third = pass(&session, 3);
    assert_eq!(third.usage(&[norm]), Usage::Yes(Amount::Exactly(256)));
    assert_eq!(last_use(&session), Some(PassNumber(3)));
    let generating = third.window(PassKind::Generating, 64);
    assert_eq!(generating.use_count(&[norm]).used, 2);
}

/// Checks the kinds of these passes: the graph, which is 7 for the main model and 8 for the draft
/// model, the number of tokens and outputs, and the expected kind.
fn check_kinds(passes: &[(u32, u32, u32, PassKind)]) {
    let draft = MODEL.replace(r#""model":1"#, r#""model":2"#);
    let graph = r#"{"list":8,"model":2,"scheduler":2,"reads":[[3,"whole","file"]],"experts":[],"matched":1}"#;
    let mut session = session_after(&[START, MODEL, &draft, GRAPH, graph]);
    let mut expected = Vec::new();
    for (call, (list, tokens, outputs, kind)) in (1..).zip(passes.iter().copied()) {
        let at = 1000 * call;
        let begin = format!(
            r#"{{"begin":{call},"at":{at},"list":{list},"tokens":{tokens},"outputs":{outputs}}}"#
        );
        play(&mut session, &begin);
        expected.push((ModelId(list - 6), kind));
    }
    for model in [THIS_PASS, ModelId(2)] {
        let kinds = session.passes(model).map(|pass| (model, pass.kind));
        let expected = expected.iter().filter(|(of, _)| *of == model).copied();
        assert_eq!(kinds.collect::<Vec<_>>(), expected.collect::<Vec<_>>());
    }
}

/// After every pass of the main model, a draft model processes the same tokens with a single output,
/// or without the last token. Then it drafts one token per pass.
#[test]
fn draft_model_processes_generated_tokens_again() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        (7, 5, 1, Prompt),
        (8, 4, 1, Prompt),
        (8, 1, 1, Generating),
        (7, 4, 4, Generating),
        (8, 4, 1, Generating),
        (8, 1, 1, Generating),
        (7, 3, 3, Generating),
        (8, 2, 1, Generating),
        // More tokens than the main model has just generated
        (8, 4, 1, Prompt),
        // The next request
        (7, 2, 1, Prompt),
        (8, 2, 1, Prompt),
    ]);
}

/// With several requests at a time, the engine can split their tokens into several passes. The draft
/// model repeats all of them in the same order.
#[test]
fn draft_passes_have_the_kind_of_the_pass_that_they_repeat() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        // Three tokens of two requests each, and two more tokens of one of them
        (7, 6, 6, Generating),
        (7, 2, 2, Generating),
        (8, 6, 0, Generating),
        (8, 2, 1, Generating),
        (8, 2, 2, Generating),
        // The first pass also contains the end of a prompt.
        (7, 6, 5, Prompt),
        (7, 6, 6, Generating),
        (8, 6, 0, Prompt),
        (8, 6, 1, Generating),
        // EAGLE3 omits the last token of each request, so nothing is left of the first pass.
        (7, 3, 2, Prompt),
        (7, 4, 4, Generating),
        (8, 4, 1, Generating),
    ]);
}

/// The main model and the draft model can have different physical batch sizes. Then the same tokens
/// are split into other passes.
#[test]
fn draft_passes_can_be_smaller_or_larger_than_those_they_repeat() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        // Each pass of the draft model has at most 8 tokens. The first pass contains generated
        // tokens of two requests and a part of two prompts.
        (7, 16, 8, Prompt),
        (7, 1, 1, Generating),
        (7, 8, 1, Prompt),
        (7, 27, 1, Prompt),
        (8, 8, 0, Prompt),
        (8, 8, 0, Prompt),
        (8, 1, 0, Generating),
        (8, 8, 0, Prompt),
        (8, 8, 0, Prompt),
        (8, 8, 0, Prompt),
        (8, 8, 0, Prompt),
        (8, 3, 1, Prompt),
        (8, 2, 2, Generating),
        // Each pass of the main model has at most 8 tokens.
        (7, 8, 4, Prompt),
        (7, 2, 1, Prompt),
        (7, 8, 4, Prompt),
        (7, 2, 1, Prompt),
        (7, 8, 0, Prompt),
        (7, 5, 1, Prompt),
        (8, 10, 0, Prompt),
        (8, 10, 0, Prompt),
        (8, 13, 1, Prompt),
        (7, 8, 8, Generating),
        (7, 4, 4, Generating),
        (7, 8, 0, Prompt),
        (7, 8, 1, Prompt),
        (8, 12, 0, Generating),
        (8, 16, 1, Prompt),
    ]);
}

/// The number of outputs is unknown for an EAGLE3 model, so a single one is reported.
#[test]
fn drafts_for_several_requests_are_generated_text() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        (7, 40, 2, Prompt),
        (8, 38, 1, Prompt),
        (8, 2, 1, Generating),
        (8, 2, 1, Generating),
        (7, 6, 6, Generating),
        (8, 4, 1, Generating),
        (8, 2, 1, Generating),
        // The main model has processed parts of two prompts. The draft model needs more passes for
        // them, because its maximum batch size is smaller.
        (7, 40, 1, Prompt),
        (8, 20, 0, Prompt),
        (8, 20, 1, Prompt),
    ]);
}

/// A prompt of 33 tokens, of which each pass can process 16. The draft model is a prediction head in
/// a separate file. It requests no logits for the prompt, and then drafts one token per pass.
#[test]
fn last_token_of_a_prompt_can_be_in_its_own_pass() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        (7, 16, 0, Prompt),
        (7, 16, 0, Prompt),
        (7, 1, 1, Prompt),
        (8, 16, 0, Prompt),
        (8, 16, 0, Prompt),
        (8, 1, 0, Prompt),
        (8, 1, 1, Generating),
        (7, 2, 2, Generating),
        (8, 2, 0, Generating),
        (8, 1, 1, Generating),
        (7, 1, 1, Generating),
        // The next prompt has 16 tokens, so the pass after it is a draft.
        (7, 16, 1, Prompt),
        (8, 16, 0, Prompt),
        (8, 1, 1, Generating),
    ]);
}

/// With parallel requests, the next pass after a part of a prompt can contain the generated tokens of
/// another request. It isn't the end of the prompt if it has several tokens, or if the part before it
/// wasn't a full pass.
#[test]
fn generated_tokens_can_follow_a_part_of_a_prompt() {
    use PassKind::{Generating, Prompt};
    check_kinds(&[
        (7, 16, 0, Prompt),
        (7, 2, 2, Generating),
        (7, 9, 0, Prompt),
        (7, 1, 1, Generating),
        (7, 5, 1, Prompt),
    ]);
}

/// Some models have no token for the end of a text, so the pass that warms them up has a single
/// token, like a pass that generates text.
#[test]
fn embedding_of_a_single_token_is_a_prompt() {
    let graph = GRAPH.replace(r#""matched":4"#, r#""matched":4,"logits":false"#);
    let begin = r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#;
    for (graph, kind) in [(GRAPH, PassKind::Generating), (&graph, PassKind::Prompt)] {
        let session = session_after(&[START, MODEL, graph, begin]);
        let kinds = session.passes(THIS_PASS).map(|pass| pass.kind);
        assert_eq!(kinds.collect::<Vec<_>>(), [kind]);
    }
}

/// If the input isn't text, no rows of the embedding table are looked up, and the graph reads it as
/// a whole. Still, only the total is used for its copy. For the norm, the ranges are used.
#[test]
fn copy_of_embedding_table_is_only_counted() {
    let mut session = session_after(&[
        START,
        MODEL,
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"whole","copied"],[3,"whole","copied"]],"experts":[],"matched":2}"#,
    ]);
    for (table, norm, wanted) in [
        ("[0,0,8192],", "[3,0,128]", [0, 0, 8192]),
        ("[0,0,32768],", "[3,0,128]", [8192, 0, 0]),
        ("", "[3,0,128]", [0, 8192, 0]),
    ] {
        let ram = format!(r#"{{"ram":1,"at":0,"pages":[],"copies":[{table}{norm}],"tables":[]}}"#);
        play(&mut session, &ram);
        let copied = |piece| {
            let stats = session.current(THIS_PASS).unwrap().stats(&[piece]);
            let copied = stats.locations.copied;
            [
                copied.in_ram_bytes,
                copied.not_in_ram_bytes,
                copied.unknown_bytes,
            ]
        };
        let bytes = |tensor, start, end| Piece::Bytes {
            tensor: TensorId(tensor),
            start,
            end,
        };
        assert_eq!(copied(bytes(0, 0, 8192)), wanted, "{ram}");
        assert_eq!(copied(bytes(3, 0, 64)), [64, 0, 0]);
        assert_eq!(copied(bytes(3, 128, 256)), [0, 128, 0]);
    }
}

/// Two graphs with different locations for the router take turns. Without memory for history, it's
/// unknown what was in RAM after the older passes, but the location from which each of them read
/// the router must stay the same.
#[test]
fn kept_passes_remember_their_tensor_locations() {
    let graph = |number: u64, name: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":1,"reads":[[1,"whole","{name}"]],"experts":[],"matched":1}}"#
        )
    };
    let mut session = Session::new(0);
    for line in [START, MODEL, &graph(0, "file"), &graph(1, "converted")] {
        play(&mut session, line);
    }
    for call in 1..=10 {
        let (at, graph) = (1000 * call, call % 2);
        play(
            &mut session,
            &format!(r#"{{"begin":{call},"at":{at},"list":{graph},"tokens":1,"outputs":1}}"#),
        );
        for pass in 1..=call {
            let after = session.at_pass(THIS_PASS, PassNumber(pass)).unwrap();
            let locations = after.stats(&[Piece::Tensor(TensorId(1))]).locations;
            let wanted = if pass % 2 == 0 { [1024, 0] } else { [0, 1024] };
            let bytes = [locations.file.bytes(), locations.repacked.bytes()];
            assert_eq!(bytes, wanted, "pass {pass} after pass {call}");
        }
    }
}

/// A stacked expert tensor is never an embedding table, so its pages are listed even before a graph
/// has named it.
#[test]
fn expert_pages_can_be_listed_before_any_graph() {
    let mut session = session_after(&[START, MODEL]);
    for line in [
        r#"{"ram":1,"at":0,"pages":[[0,9,2,0]],"copies":[],"tables":[]}"#,
        r#"{"disk":[],"at":1000,"model":1,"read":[[0,11,3,0]],"gone":[],"tables":[]}"#,
    ] {
        play(&mut session, line);
    }
    // The first expert ends on page 11, the second one on page 13.
    let expert = |expert| {
        let slice = [Piece::Slice {
            tensor: TensorId(2),
            expert,
        }];
        let file = session
            .current(THIS_PASS)
            .unwrap()
            .stats(&slice)
            .locations
            .file;
        (file.in_ram_bytes, file.not_in_ram_bytes, file.unknown_bytes)
    };
    assert_eq!(
        [0, 1, 2, 3].map(expert),
        [(8192, 0, 0), (8192, 0, 0), (3072, 5120, 0), (0, 8192, 0)]
    );
}

/// The first snapshot comes before any graph, so it only contains a total for the tensor without
/// experts. This applies until the next snapshot, even if a graph names the tensor in between.
#[test]
fn listing_pages_of_a_counted_tensor_is_rejected() {
    let without_experts = |line: &str| {
        let line = line.replace(
            r#"ffn_up_exps.weight",0,[64,32,4]"#,
            r#"attn_q.weight",0,[64,128]"#,
        );
        line.replace(r#"[2,"experts","file"]"#, r#"[2,"whole","file"]"#)
            .replace(r#""experts":[[2,2]]"#, r#""experts":[]"#)
    };
    let mut session = session_after(&[
        START,
        &without_experts(MODEL),
        r#"{"ram":1,"at":0,"pages":[[0,9,1,0]],"copies":[],"tables":[[2,16384]]}"#,
        &without_experts(GRAPH),
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
    ]);
    let line = |read: &str, evicted: &str| {
        format!(
            r#"{{"disk":[1],"at":2000,"model":1,"read":[{read}],"gone":[{evicted}],"tables":[]}}"#
        )
    };
    let is_refused = |session: &mut Session, read: &str, evicted: &str| {
        let observation = from_line(&line(read, evicted)).unwrap().unwrap();
        let reason = session.observe(observation).unwrap_err().to_string();
        assert_eq!(
            reason,
            "it lists pages of a tensor that may only have a total"
        );
    };
    let in_ram = |session: &Session| {
        let matrix = [Piece::Tensor(TensorId(2))];
        let file = session
            .current(THIS_PASS)
            .unwrap()
            .stats(&matrix)
            .locations
            .file;
        assert_eq!(file.unknown_bytes, 0);
        file.in_ram_bytes
    };
    // Pages 10 to 16 only contain this matrix.
    for (read, evicted) in [
        ("[0,10,1,0]", ""),
        ("", "[0,10,7,0]"),
        ("[0,9,2,0]", ""),
        ("", "[0,16,2,1]"),
        ("[0,0,18,0]", "[0,9,1,0]"),
    ] {
        is_refused(&mut session, read, evicted);
        assert_eq!(in_ram(&session), 3072 + 16384);
    }
    // Pages 9 and 17 are shared with other tensors.
    play(&mut session, &line("[0,17,1,0]", "[0,9,1,0]"));
    assert_eq!(in_ram(&session), 16384 + 1024);
    // At the next snapshot, it's known how the matrix is read. The embedding table still only has a
    // total.
    play(
        &mut session,
        r#"{"ram":1,"at":2000,"pages":[[0,9,3,0]],"copies":[],"tables":[]}"#,
    );
    assert_eq!(in_ram(&session), 3072 + 2 * 4096);
    play(&mut session, &line("[0,16,1,0]", "[0,10,1,0]"));
    assert_eq!(in_ram(&session), 3072 + 2 * 4096);
    is_refused(&mut session, "[0,8,1,0]", "");
}

/// An engine can create a new context for every request and never use the old ones again. With this
/// many experts, a pass needs 3.6 kB. The limit leaves room for 80 passes: the last 16, which are
/// always kept, and 64 draft passes of the oldest one.
#[test]
fn abandoned_contexts_are_freed() {
    const KEEP_BYTES: usize = 290_000;
    let mut session = Session::new(KEEP_BYTES);
    play(&mut session, START);
    let many_experts = MODEL.replace("[64,32,4]", "[1,1,8192]");
    play(&mut session, &many_experts.replace("[64,4]", "[1,256]"));
    let mut call = 0;
    let mut pass = |session: &mut Session, context: u32| {
        call += 1;
        let graph = GRAPH.replace(r#""list":7"#, &format!(r#""list":{context}"#));
        let number = format!(r#""scheduler":{context}"#);
        play(session, &graph.replace(r#""scheduler":1"#, &number));
        let at = 1000 * call;
        for line in [
            format!(r#"{{"begin":{call},"at":{at},"list":{context},"tokens":1,"outputs":1}}"#),
            format!(r#"{{"pass":{call},"ns":900,"experts":[[0,{context}]],"rows":[[0,1]]}}"#),
        ] {
            play(session, &line);
            let kept = session.history_bytes();
            assert!(kept <= KEEP_BYTES, "{kept} bytes after pass {call}");
        }
    };
    let counted = |session: &Session| -> Vec<(u64, u64)> {
        let passes = session.passes(THIS_PASS);
        passes.map(|pass| (pass.number.0, pass.call.0)).collect()
    };
    for context in 1..=100 {
        pass(&mut session, context);
    }
    assert_eq!(counted(&session), [(1, 1)]);
    // Call 5 has been dropped, but its context still can't begin it again.
    let again = r#"{"begin":5,"at":200000,"list":5,"tokens":1,"outputs":1}"#;
    let observation = from_line(again).unwrap().unwrap();
    assert!(session.observe(observation).is_err());
    // The second context is used again and becomes the main one. Its first pass has been dropped
    // but still counts.
    pass(&mut session, 2);
    assert_eq!(counted(&session), [(2, 101)]);
    pass(&mut session, 2);
    assert_eq!(counted(&session), [(2, 101), (3, 102)]);
    let expert = |expert| Piece::Expert {
        set: SetId(0),
        expert,
    };
    let now = session.current(THIS_PASS).unwrap();
    assert_eq!(now.stats(&[expert(2)]).last_use, Some(PassNumber(3)));
    assert_eq!(
        now.window(PassKind::Generating, 64)
            .use_count(&[expert(2), expert(3)])
            .used,
        2
    );
    assert_eq!(
        now.window(PassKind::Generating, 64)
            .use_count(&[expert(3)])
            .used,
        0
    );
    // The first pass of context 1 was kept while that was the main one. Now it's dropped.
    for _ in 0..40 {
        pass(&mut session, 3);
    }
    pass(&mut session, 1);
    pass(&mut session, 1);
    assert_eq!(counted(&session), [(2, 143), (3, 144)]);
}

/// A second context runs a pass that reads little, and much later one that reads more than the
/// first context. This makes it the main one, so its early pass counts as well. That pass is older
/// than all kept passes of the first context, but it must still be known what was in RAM after it.
#[test]
fn history_covers_passes_of_all_contexts() {
    let graph = |number: u32, context: u32, reads: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":{context},"reads":[{reads}],"experts":[],"matched":1}}"#
        )
    };
    let router = r#"[1,"whole","file"]"#;
    let play_until_the_last = |keep_bytes: usize| {
        let mut session = Session::new(keep_bytes);
        for line in [
            START,
            MODEL,
            &graph(1, 1, &format!(r#"{router},[2,"whole","file"]"#)),
            &graph(2, 2, router),
            r#"{"ram":1,"at":0,"pages":[[0,9,9,0]],"copies":[],"tables":[]}"#,
        ] {
            play(&mut session, line);
        }
        for call in 1..=20 {
            let (at, graph) = (1000 * call, if call == 2 { 2 } else { 1 });
            // The first pass needs more memory than the others.
            let text = "a".repeat(if call == 1 { 1_000 } else { 1 });
            let evicted = if call == 3 { "[0,9,1,0]" } else { "" };
            for line in [
                format!(r#"{{"begin":{call},"at":{at},"list":{graph},"tokens":1,"outputs":1}}"#),
                format!(r#"{{"pass":{call},"ns":900,"experts":[],"rows":[],"text":"{text}"}}"#),
                format!(
                    r#"{{"disk":[{call}],"at":{},"model":1,"read":[],"gone":[{evicted}],"tables":[]}}"#,
                    at + 900
                ),
            ] {
                play(&mut session, &line);
            }
        }
        session
    };
    let all = play_until_the_last(usize::MAX).history_bytes();
    let mut session = play_until_the_last(all - 500);
    let oldest = |session: &Session| session.passes(THIS_PASS).next().map(|pass| pass.call.0);
    assert_eq!(oldest(&session), Some(3), "only the first pass is dropped");
    let all_of_it = format!(r#"{router},[2,"whole","file"],[3,"whole","file"]"#);
    play(&mut session, &graph(3, 2, &all_of_it));
    play(
        &mut session,
        r#"{"begin":21,"at":21000,"list":3,"tokens":1,"outputs":1}"#,
    );
    assert_eq!(oldest(&session), Some(2));
    let in_ram = |pass| {
        let after = session.at_pass(THIS_PASS, PassNumber(pass)).unwrap();
        after.stats(&[Piece::Tensor(TensorId(1))]).locations.file
    };
    assert_eq!(in_ram(1).in_ram_bytes, 1024);
    assert_eq!(in_ram(2).not_in_ram_bytes, 1024);
}

/// The engine loads another model while the first one is running passes. Its state is `Loading`
/// only as long as no pass is running.
#[test]
fn passes_take_precedence_over_loading_another_model() {
    let mut session = session_after(&[START, MODEL, GRAPH]);
    let other = MODEL.replace(r#""model":1"#, r#""model":2"#);
    for (line, state, since) in [
        (
            r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
            EngineState::Live,
            1000,
        ),
        (&*other, EngineState::Live, 1000),
        (r#"{"model_loading":2,"at":2000}"#, EngineState::Live, 1000),
        (
            r#"{"pass":1,"ns":5000,"experts":[[0,2]],"rows":[[0,1]]}"#,
            EngineState::Live,
            1000,
        ),
        (
            r#"{"alive":3000006000,"cpu":9000000000,"read":0,"swap":0}"#,
            EngineState::Loading,
            2000,
        ),
        (
            r#"{"begin":2,"at":3000007000,"list":7,"tokens":1,"outputs":1}"#,
            EngineState::Live,
            3_000_007_000,
        ),
        (
            r#"{"alive":7000000000,"cpu":18000000000,"read":0,"swap":0}"#,
            EngineState::Working,
            3_000_007_000,
        ),
        (
            r#"{"pass":2,"ns":4000000000,"experts":[[0,2]],"rows":[[0,1]]}"#,
            EngineState::Live,
            3_000_007_000,
        ),
        (
            r#"{"model_loaded":2,"at":8000000000}"#,
            EngineState::Live,
            3_000_007_000,
        ),
        (
            r#"{"alive":10000007000,"cpu":18000000000,"read":0,"swap":0}"#,
            EngineState::Idle,
            7_000_007_000,
        ),
    ] {
        play(&mut session, line);
        let engine = session.engine();
        assert_eq!((engine.state, engine.since), (state, Time(since)), "{line}");
    }
    assert_eq!(session.models(), [THIS_PASS, ModelId(2)]);
}

/// llama-server frees its text model about a second before it exits, and that it has freed the image
/// encoder can't always be detected.
#[test]
fn image_encoder_does_not_replace_the_unloaded_text_model() {
    let encoder = MODEL
        .replace(r#""model":1"#, r#""model":2"#)
        .replace(r#""architecture":"llama""#, r#""architecture":"clip""#);
    // The encoder is larger than the text model.
    let encoder = encoder.replace("[64],0,70656,256]", "[128],0,70656,512]");
    let session = session_after(&[START, &encoder, MODEL]);
    assert_eq!(session.models(), [THIS_PASS, ModelId(2)]);
    assert_eq!(session.engine().state, EngineState::Waiting);

    let mut session = session_after(&[START, &encoder, MODEL, GRAPH]);
    for line in [
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"pass":1,"ns":5000,"experts":[[0,2]],"rows":[[0,1]]}"#,
        r#"{"model_gone":1,"at":9000000000}"#,
    ] {
        play(&mut session, line);
    }
    assert_eq!(session.models(), [THIS_PASS, ModelId(2)]);
    let engine = session.engine();
    assert_eq!(
        (engine.state, engine.since),
        (EngineState::NoModel, Time(9_000_000_000))
    );
    // Without a text model, the encoder is the only thing to show.
    let session = session_after(&[START, &encoder]);
    assert_eq!(session.models(), [ModelId(2)]);
}

/// A file with the encoders for images and audio, and with a model that generates audio.
const MODEL_OF_ENCODERS: &str = r#"{"model":2,"at":0,"name":"Encoders","architecture":"clip","experts_used":[],"value_experts_used":[],"files":[["mmproj.gguf",200000]],"tensors":[["v.blk.0.ln1.weight",0,[16384],0,4096,65536],["a.blk.0.ln1.weight",0,[16384],0,69632,65536],["mm.a.fc.weight",0,[8192],0,135168,32768],["a.gen.wav.head.weight",0,[4096],0,167936,16384]]}"#;
const IMAGE: &str =
    r#"{"list":8,"model":2,"scheduler":2,"reads":[[0,"whole","copied"]],"experts":[],"matched":1}"#;

/// The engine unloads its models after some time without requests. On a GPU, it can't be detected
/// that the encoder is gone as well.
#[test]
fn encoder_with_passes_does_not_hide_that_the_text_model_was_unloaded() {
    let passes = [
        START,
        MODEL,
        MODEL_OF_ENCODERS,
        GRAPH,
        IMAGE,
        r#"{"begin":1,"at":1000,"list":8,"tokens":0,"outputs":0}"#,
        r#"{"pass":1,"ns":500,"experts":[],"rows":[]}"#,
    ];
    let unload = r#"{"model_gone":1,"at":5000000000}"#;
    let now = r#"{"alive":10000000000,"cpu":0,"read":0,"swap":0}"#;
    let state_after = |lines: &[&str]| {
        let engine = session_after(&[&passes[..], lines].concat()).engine();
        (engine.state, engine.since)
    };
    let unloaded = (EngineState::NoModel, Time(5_000_000_000));
    assert_eq!(state_after(&[now]), (EngineState::Idle, Time(1_500)));
    assert_eq!(state_after(&[unload, now]), unloaded);
    // The same if the end of the pass is missing. The CPU time doesn't show whether a GPU still
    // computes it.
    let on_gpu = IMAGE.replace("copied", "gpu");
    let begin = passes[5];
    let lines = [START, MODEL, MODEL_OF_ENCODERS, &on_gpu, begin, unload, now];
    let engine = session_after(&lines).engine();
    assert_eq!((engine.state, engine.since), unloaded);
    // A program without a text model can still use the encoder after it has unloaded another model.
    let next = r#"{"begin":2,"at":6000000000,"list":8,"tokens":0,"outputs":0}"#;
    let end = r#"{"pass":2,"ns":500,"experts":[],"rows":[]}"#;
    let idle = (EngineState::Idle, Time(6_000_000_500));
    assert_eq!(state_after(&[unload, next, end, now]), idle);
}

/// A request contains an image and a recording, and the answer is spoken. The encoders are in the same
/// file, which is larger than the text model, and each of them has its own scheduler.
#[test]
fn passes_of_encoders_are_listed_but_are_not_drafts() {
    const ENCODER: ModelId = ModelId(2);
    const AUDIO: &str = r#"{"list":9,"model":2,"scheduler":3,"reads":[[1,"whole","copied"],[2,"whole","copied"]],"experts":[],"matched":2}"#;
    const SPEECH: &str = r#"{"list":10,"model":2,"scheduler":4,"reads":[[3,"whole","copied"]],"experts":[],"matched":1}"#;
    let models = [START, MODEL, MODEL_OF_ENCODERS, GRAPH, IMAGE, AUDIO, SPEECH];
    let mut session = session_after(&models);
    for (line, state) in [
        (
            r#"{"alive":900,"cpu":0,"read":0,"swap":0}"#,
            EngineState::Waiting,
        ),
        // The text before the image
        (
            r#"{"begin":1,"at":1000,"list":7,"tokens":16,"outputs":0}"#,
            EngineState::Live,
        ),
        (
            r#"{"pass":1,"ns":1000,"experts":[[0,2]],"rows":[[0,9]]}"#,
            EngineState::Live,
        ),
        (
            r#"{"begin":2,"at":3000,"list":8,"tokens":0,"outputs":0}"#,
            EngineState::Live,
        ),
        (
            r#"{"alive":4000003000,"cpu":9000000000,"read":0,"swap":0}"#,
            EngineState::Encoding,
        ),
        (
            r#"{"pass":2,"ns":5000000000,"experts":[],"rows":[]}"#,
            EngineState::Live,
        ),
        // The image, the recording, and the last token of the prompt
        (
            r#"{"begin":3,"at":5000004000,"list":7,"tokens":16,"outputs":0}"#,
            EngineState::Live,
        ),
        (
            r#"{"begin":4,"at":5000005000,"list":9,"tokens":0,"outputs":0}"#,
            EngineState::Live,
        ),
        (
            r#"{"pass":4,"ns":500,"experts":[],"rows":[]}"#,
            EngineState::Live,
        ),
        (
            r#"{"begin":5,"at":5000006000,"list":7,"tokens":1,"outputs":1}"#,
            EngineState::Live,
        ),
        (
            r#"{"begin":6,"at":5000007000,"list":7,"tokens":1,"outputs":1}"#,
            EngineState::Live,
        ),
        (
            r#"{"alive":9000000000,"cpu":18000000000,"read":0,"swap":0}"#,
            EngineState::Working,
        ),
        (
            r#"{"pass":6,"ns":4000000000,"experts":[[0,2]],"rows":[[0,1]]}"#,
            EngineState::Live,
        ),
        // Some models that generate audio have input tokens. This isn't encoding.
        (
            r#"{"begin":7,"at":9000010000,"list":10,"tokens":3,"outputs":0}"#,
            EngineState::Live,
        ),
        (
            r#"{"alive":13000010000,"cpu":27000000000,"read":0,"swap":0}"#,
            EngineState::Working,
        ),
    ] {
        play(&mut session, line);
        assert_eq!(session.engine().state, state, "{line}");
    }
    let passes = |model| {
        let passes = session.passes(model);
        let passes = passes.map(|pass| (pass.number.0, pass.call.0, pass.kind, pass.draft_passes));
        passes.collect::<Vec<_>>()
    };
    assert_eq!(
        passes(THIS_PASS),
        [
            (1, 1, PassKind::Prompt, 0),
            (2, 3, PassKind::Prompt, 0),
            // It would generate text if this were a draft model.
            (3, 5, PassKind::Prompt, 0),
            (4, 6, PassKind::Generating, 0),
        ]
    );
    assert_eq!(
        passes(ENCODER),
        [
            (1, 2, PassKind::Image, 0),
            (2, 4, PassKind::Audio, 0),
            (3, 7, PassKind::AudioOutput, 0),
        ]
    );
    assert_eq!(session.models(), [THIS_PASS, ENCODER]);
    assert_eq!(session.passes_left_out(ENCODER), 0);

    // Each pass of the encoder only used its own part of the file.
    let used = |pass, tensor| {
        let after = session.at_pass(ENCODER, PassNumber(pass)).unwrap();
        after.usage(&[Piece::Tensor(TensorId(tensor))])
    };
    assert_eq!(used(1, 0), Usage::Yes(Amount::Exactly(65536)));
    assert_eq!(used(1, 1), Usage::No);
    assert_eq!(used(2, 0), Usage::No);
    assert_eq!(used(2, 2), Usage::Yes(Amount::Exactly(32768)));
    let latest = session.current(ENCODER).unwrap();
    assert_eq!(latest.window(PassKind::Audio, 64).passes(), 1);
    assert_eq!(latest.window(PassKind::Generating, 64).passes(), 0);
    assert_eq!(latest.prompt().passes(), 0);
}

/// The engine doesn't need the CPU while it waits for a GPU or for another machine. The locations of
/// the tensors don't always show that: with unified memory, a GPU reads them from anonymous memory.
#[test]
fn pass_without_cpu_use_is_over_unless_another_device_computes() {
    let state = |location: &str, more: &str| {
        let graph = format!(
            r#"{{"list":7,"model":1,"scheduler":1,"reads":[[1,"whole","{location}"]],"experts":[],"matched":1{more}}}"#
        );
        let session = session_after(&[
            START,
            MODEL,
            &graph,
            r#"{"alive":1000000,"cpu":0,"read":0,"swap":0}"#,
            r#"{"begin":1,"at":2000000,"list":7,"tokens":512,"outputs":0}"#,
            r#"{"alive":4100000000,"cpu":1000000,"read":0,"swap":0}"#,
        ]);
        let end = session.passes(THIS_PASS).next().unwrap().end;
        (session.engine().state, end)
    };
    let (is_over, runs) = (
        (EngineState::Idle, PassEnd::Missing),
        (EngineState::Working, PassEnd::Running),
    );
    assert_eq!(state("file", ""), is_over);
    assert_eq!(state("copied", ""), is_over);
    assert_eq!(state("copied", r#","ends_on_gpu":true"#), runs);
    assert_eq!(state("gpu", ""), runs);
    // For example on an RPC server
    assert_eq!(state("unknown", ""), runs);
}

/// A pass can be reported after its model was unloaded. That doesn't mean that the model is loaded
/// again, but a pass that begins later does.
#[test]
fn late_pass_event_does_not_mark_model_as_loaded() {
    let mut session = session_after(&[START, MODEL, GRAPH, r#"{"model_gone":1,"at":5000}"#]);
    let begin = |call: u64, at: u64| {
        format!(r#"{{"begin":{call},"at":{at},"list":7,"tokens":1,"outputs":1}}"#)
    };
    let now = |session: &Session| {
        let engine = session.engine();
        let ends: Vec<PassEnd> = session.passes(THIS_PASS).map(|pass| pass.end).collect();
        let load_state = session.load_state(THIS_PASS).unwrap();
        (load_state, engine.state, engine.since.0, ends)
    };
    play(&mut session, &begin(1, 4000));
    let late = vec![PassEnd::Missing];
    let evicted = (LoadState::Unloaded, EngineState::NoModel, 5000, late);
    assert_eq!(now(&session), evicted);
    play(&mut session, &begin(2, 6000));
    let both = vec![PassEnd::Missing, PassEnd::Running];
    let passes_back = (LoadState::Loaded, EngineState::Live, 6000, both);
    assert_eq!(now(&session), passes_back);
}

/// The next load can put the tensors somewhere else, so the locations in the graph of a late pass
/// only apply to that pass.
#[test]
fn late_pass_does_not_restore_locations_from_before_the_unload() {
    let router = [Piece::Tensor(TensorId(1))];
    let mut session = session_after(&[
        START,
        MODEL,
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[1,"whole","converted"]],"experts":[],"matched":1}"#,
        r#"{"model_gone":1,"at":5000}"#,
        r#"{"begin":1,"at":4000,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"model_loaded":1,"at":6000}"#,
        r#"{"placed":1,"at":7000,"tensors":[[1,"copied"]]}"#,
        r#"{"ram":1,"at":7500,"pages":[],"copies":[[1,0,1024]],"tables":[]}"#,
    ]);
    let current = |session: &Session| session.current(THIS_PASS).unwrap().stats(&router).locations;
    assert_eq!(current(&session).copied.in_ram_bytes, 1024);
    let pass = session.at_pass(THIS_PASS, PassNumber(1)).unwrap();
    assert_eq!(pass.stats(&router).locations.repacked.bytes(), 1024);
    // The reporter discards all locations as well if it reports a pass this late.
    play(
        &mut session,
        r#"{"begin":2,"at":4500,"list":7,"tokens":1,"outputs":1}"#,
    );
    let now = current(&session);
    assert_eq!((now.assumed_file_bytes, now.scan_only_bytes), (1024, 0));
}

/// A pass without an end event is over once its model is loaded again, even if the pass is reported
/// late. It must not make the engine look busy after that.
#[test]
fn pass_from_before_reload_counts_as_broken_off() {
    let other_graph = GRAPH.replace(r#""list":7"#, r#""list":8"#);
    let other_graph = other_graph.replace(r#""scheduler":1"#, r#""scheduler":2"#);
    let begin = r#"{"begin":1,"at":4000,"list":7,"tokens":1,"outputs":1}"#;
    let unloaded = r#"{"model_gone":1,"at":5000}"#;
    for order in [[begin, unloaded], [unloaded, begin]] {
        let mut session = session_after(&[START, MODEL, GRAPH, &other_graph]);
        order.iter().for_each(|line| play(&mut session, line));
        play(&mut session, r#"{"model_loaded":1,"at":6000}"#);
        let engine = session.engine();
        assert_eq!((engine.state, engine.since.0), (EngineState::Waiting, 6000));
        let end = |session: &Session| session.passes(THIS_PASS).next().unwrap().end;
        assert_eq!(end(&session), PassEnd::Missing);
        // Run a pass in another context, which doesn't end the first one. Then use the CPU for more
        // than three seconds.
        for line in [
            r#"{"begin":2,"at":7000,"list":8,"tokens":1,"outputs":1}"#,
            r#"{"pass":2,"ns":1000,"experts":[[0,2]],"rows":[[0,1]]}"#,
            r#"{"alive":1000000000,"cpu":0,"read":0,"swap":0}"#,
            r#"{"alive":5000000000,"cpu":4000000000,"read":0,"swap":0}"#,
        ] {
            play(&mut session, line);
        }
        let engine = session.engine();
        let since = 1_000_000_000;
        assert_eq!(
            (engine.state, engine.since.0),
            (EngineState::NoPasses, since)
        );
    }
}

/// A server can load and unload models for months. Only the last 16 unloaded models are kept, and
/// only these can be loaded again.
#[test]
fn only_last_16_unloaded_models_are_kept() {
    let with_number = |line: &str, number: u32| {
        let line = line.replace(r#""list":7"#, &format!(r#""list":{number}"#));
        line.replace(r#""model":1"#, &format!(r#""model":{number}"#))
    };
    let mut session = session_after(&[START]);
    for number in 1..=20 {
        let at = 1000 * number;
        for line in [
            with_number(MODEL, number),
            with_number(GRAPH, number),
            format!(r#"{{"begin":{number},"at":{at},"list":{number},"tokens":1,"outputs":1}}"#),
            format!(r#"{{"model_gone":{number},"at":{at}}}"#),
        ] {
            play(&mut session, &line);
        }
    }
    for number in 1..=20 {
        let (id, is_known) = (ModelId(number), number > 4);
        assert_eq!(session.model(id).is_some(), is_known, "model {number}");
        assert_eq!(session.passes(id).count(), usize::from(is_known));
        assert_eq!(session.at_pass(id, PassNumber(1)).is_some(), is_known);
        assert_eq!(session.current(id).is_some(), is_known);
    }
    // Observations about a dropped model are ignored without an error.
    for line in [
        r#"{"pass":1,"ns":900,"experts":[[0,1]],"rows":[[0,1]]}"#,
        r#"{"disk":[1],"at":21000,"model":1,"read":[[0,9,2,0]],"gone":[],"tables":[]}"#,
        r#"{"ram":1,"at":21000,"pages":[],"copies":[],"tables":[]}"#,
        &with_number(GRAPH, 1),
        &with_number(GRAPH, 1).replace(r#""list":1"#, r#""list":21"#),
        r#"{"begin":21,"at":21000,"list":1,"tokens":1,"outputs":1}"#,
        r#"{"begin":22,"at":22000,"list":21,"tokens":1,"outputs":1}"#,
        r#"{"disk":[21,22],"at":22000,"model":20,"read":[],"gone":[],"tables":[]}"#,
        r#"{"pass":22,"ns":900,"experts":[[0,1]],"rows":[[0,1]]}"#,
    ] {
        play(&mut session, line);
    }
    assert_eq!(session.engine().now, Time(22000));
    // The number of a dropped model can't be reused, and it can't be loaded or unloaded again.
    let is_refused = |session: &mut Session, line: &str| {
        let observation = from_line(line).unwrap().unwrap();
        assert!(session.observe(observation).is_err(), "{line}");
    };
    is_refused(&mut session, &with_number(MODEL, 1));
    for kind in ["model_gone", "model_loading", "model_loaded"] {
        is_refused(&mut session, &format!(r#"{{"{kind}":1,"at":23000}}"#));
    }
    // Model 5 is the oldest one that is kept. Once it has been loaded and unloaded again, it's the
    // newest one.
    play(&mut session, r#"{"model_loading":5,"at":23000}"#);
    is_refused(&mut session, r#"{"model_loading":5,"at":23000}"#);
    play(&mut session, r#"{"model_loaded":5,"at":23000}"#);
    assert_eq!(session.models(), [ModelId(5)]);
    play(&mut session, r#"{"model_gone":5,"at":23000}"#);
    assert_eq!(session.passes(ModelId(5)).count(), 1);
    for (number, is_known) in [(5, true), (6, true), (4, false)] {
        let load_state = session.load_state(ModelId(number));
        assert_eq!(load_state.is_some(), is_known, "model {number}");
    }
    // Loaded models are never dropped, so their number is limited.
    for number in 101..=164 {
        play(&mut session, &with_number(MODEL, number));
    }
    is_refused(&mut session, &with_number(MODEL, 165));
    play(&mut session, r#"{"model_gone":102,"at":23000}"#);
    play(&mut session, &with_number(MODEL, 165));
    is_refused(&mut session, &with_number(MODEL, 166));
}

/// Returns the line for a model with these tensors: their names, shapes and sizes in bytes.
fn model_with_tensors(
    number: u32,
    tensors: impl Iterator<Item = (String, Vec<u32>, u32)>,
) -> String {
    let (mut entries, mut file_bytes) = (Vec::new(), 0);
    for (name, shape, bytes) in tensors {
        entries.push(format!(r#"["{name}",0,{shape:?},0,{file_bytes},{bytes}]"#));
        file_bytes += bytes;
    }
    format!(
        r#"{{"model":{number},"at":0,"name":"","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["f",{file_bytes}]],"tensors":[{}]}}"#,
        entries.join(",")
    )
}

/// A model file can contain tensors without elements. The offset of this one is in the middle of a folio.
#[test]
fn empty_tensor_needs_no_folio() {
    let tensors = [("a", 20_480), ("b", 0), ("c", 4096)];
    let tensors = tensors.map(|(name, bytes)| (name.to_owned(), vec![bytes / 4], bytes));
    let session = session_after(&[
        START,
        &model_with_tensors(1, tensors.into_iter()),
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[1,"whole","file"]],"experts":[],"matched":1}"#,
        r#"{"begin":1,"at":0,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"pass":1,"ns":1000,"experts":[],"rows":[]}"#,
    ]);
    let model = session.current(THIS_PASS).unwrap();
    let passes = model.window(PassKind::Generating, u32::MAX);
    let sizes = passes.run_usage().working_sets(&[1], Some(16_384));
    let expected = WindowSize {
        passes: 1,
        median_bytes: 0,
        max_bytes: 0,
    };
    assert_eq!(sizes, [expected]);
}

/// A damaged recording can contain any number of rows for a pass.
#[test]
fn huge_number_of_rows_does_not_affect_later_passes() {
    let graph = r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"rows","file"]],"experts":[],"matched":1}"#;
    let mut session = session_after(&[START, MODEL, graph]);
    for (call, rows) in [(1, u64::MAX), (2, 1), (3, 1)] {
        let begin = format!(r#"{{"begin":{call},"at":{call},"list":7,"tokens":1,"outputs":1}}"#);
        let end = format!(r#"{{"pass":{call},"ns":0,"experts":[],"rows":[[0,{rows}]]}}"#);
        play(&mut session, &begin);
        play(&mut session, &end);
    }
    let model = session.current(THIS_PASS).unwrap();
    let passes = model.window(PassKind::Generating, u32::MAX);
    let sizes = passes.run_usage().working_sets(&[1], None);
    // The embedding table has 128 rows with 256 bytes each.
    let expected = WindowSize {
        passes: 1,
        median_bytes: 256,
        max_bytes: 32_768,
    };
    assert_eq!(sizes, [expected]);
}

/// Some queries go through all expert sets, and a report needs memory for each expert of each
/// tensor.
#[test]
fn model_with_too_many_experts_is_rejected() {
    const MANY: u32 = 1 << 20;
    for (layers, names, experts, is_accepted) in [
        (4096, &["ffn_up_exps"][..], 2, true),
        (4097, &["ffn_up_exps"], 2, false),
        (1, &["ffn_up_exps", "ffn_down_exps"], MANY, true),
        (
            1,
            &["ffn_up_exps", "ffn_down_exps", "ffn_norm"],
            MANY,
            false,
        ),
    ] {
        let tensors = (0..layers).flat_map(|layer| {
            let name = move |name| format!("blk.{layer}.{name}.weight");
            let tensor = move |base| (name(base), vec![4, 4, experts], experts);
            names.iter().map(tensor)
        });
        let model = from_line(&model_with_tensors(1, tensors)).unwrap();
        let mut session = session_after(&[START]);
        let result = session.observe(model.unwrap());
        let result = result.map_err(|error| error.to_string());
        let expected = match is_accepted {
            true => Ok(()),
            false => Err("the model is too large".to_owned()),
        };
        assert_eq!(result, expected, "{layers} layers with {names:?}");
    }
}

/// Some calculations go through all contexts for every observation. With millions of them, a
/// recording of a few megabytes would keep the session busy for hours.
#[test]
fn number_of_contexts_is_limited() {
    let graph = |number: u32| {
        let line = format!(
            r#"{{"list":{number},"model":1,"scheduler":{number},"reads":[],"experts":[],"matched":0}}"#
        );
        from_line(&line).unwrap().unwrap()
    };
    let mut session = session_after(&[START, MODEL]);
    for number in 1..=16_384 {
        session.observe(graph(number)).unwrap();
    }
    let error = session.observe(graph(16_385)).unwrap_err();
    assert_eq!(error.to_string(), "too many compute graphs");
}

/// A session keeps unloaded models, so their tensors need memory as well.
#[test]
fn tensors_of_unloaded_models_are_limited() {
    let model = |number, tensors: u32| {
        let tensors = (0..tensors).map(|tensor| (format!("t{tensor}"), vec![1], 1));
        let line = model_with_tensors(number, tensors);
        from_line(&line).unwrap().unwrap()
    };
    let mut session = session_after(&[START]);
    for number in 1..=4 {
        session.observe(model(number, 65536)).unwrap();
        let unloaded = format!(r#"{{"model_gone":{number},"at":0}}"#);
        play(&mut session, &unloaded);
    }
    let error = session.observe(model(5, 1)).unwrap_err();
    assert_eq!(error.to_string(), "too many models");
}
