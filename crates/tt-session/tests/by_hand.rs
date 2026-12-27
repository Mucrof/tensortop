//! Short recordings that somebody wrote by hand, and what has to be known after some of their lines.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use tt_model::{Piece, SetNo, TensorNo};
use tt_session::recording::from_line;
use tt_session::{
    Amount, EngineState, FromDisk, ModelNo, PassEnd, PassNo, Presence, Session, Time,
};

const START: &str = r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","experts":"working","ram":"working","disk":"working"}}"#;

/// A token table on pages 1 to 8, a router on page 9, a stack of four experts that begins on page 9
/// and ends on page 17, and a norm on page 17.
const MODEL: &str = r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[2],"value_experts_used":[],"files":[["tiny.gguf",73728]],"tensors":[["token_embd.weight",0,[64,128],0,4096,32768],["blk.0.ffn_gate_inp.weight",0,[64,4],0,36864,1024],["blk.0.ffn_up_exps.weight",0,[64,32,4],0,37888,32768],["output_norm.weight",0,[64],0,70656,256]]}"#;

const LIST: &str = r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"rows","file"],[1,"whole","file"],[2,"experts","file"],[3,"whole","file"]],"experts":[[2,2]],"matched":4}"#;

const THIS: ModelNo = ModelNo(1);

fn play(session: &mut Session, line: &str) {
    let told = from_line(line).unwrap_or_else(|why| panic!("{why}: {line}"));
    let told = told.expect("a known kind of line");
    session
        .observe(told)
        .unwrap_or_else(|why| panic!("{why}: {line}"));
}

fn after(lines: &[&str]) -> Session {
    let mut session = Session::new(usize::MAX);
    lines.iter().for_each(|line| play(&mut session, line));
    session
}

fn everything() -> Vec<Piece> {
    (0..4).map(|no| Piece::Tensor(TensorNo(no))).collect()
}

/// What a list has said since the load counts more than what somebody sees in the engine's memory, also
/// when that comes later. A model that is not loaded lies nowhere.
#[test]
fn only_tensors_that_no_list_names_are_where_they_were_seen() {
    let mut session = after(&[
        START,
        MODEL,
        r#"{"list":7,"model":1,"scheduler":1,"reads":[[1,"whole","copied"]],"experts":[],"matched":1}"#,
        r#"{"placed":1,"at":1000,"tensors":[[1,"file"],[3,"copied"]]}"#,
        r#"{"ram":1,"at":2000,"pages":[],"copies":[[3,0,256]],"tables":[]}"#,
    ]);
    let homes = |session: &Session, tensor| {
        let facts = session
            .now(THIS)
            .unwrap()
            .facts(&[Piece::Tensor(TensorNo(tensor))]);
        let bytes = facts.homes.all().map(|(_, at)| at.bytes());
        (
            bytes,
            facts.homes.only_placed_bytes,
            facts.homes.copied.in_ram_bytes,
        )
    };
    assert_eq!(homes(&session, 1), ([0, 0, 1024, 0, 0], 0, 0));
    assert_eq!(homes(&session, 3), ([0, 0, 256, 0, 0], 256, 256));
    for wrong in [
        r#"{"placed":2,"at":3000,"tensors":[]}"#,
        r#"{"placed":1,"at":3000,"tensors":[[4,"file"]]}"#,
    ] {
        let told = from_line(wrong).unwrap().unwrap();
        assert!(session.observe(told).is_err(), "{wrong}");
    }
    for without in ["model_loading", "model_gone"] {
        play(&mut session, &format!(r#"{{"{without}":1,"at":4000}}"#));
        assert_eq!(homes(&session, 3), ([256, 0, 0, 0, 0], 0, 0));
        let told = from_line(r#"{"placed":1,"at":5000,"tensors":[[3,"file"]]}"#);
        assert!(
            session.observe(told.unwrap().unwrap()).is_err(),
            "{without}"
        );
    }
}

/// A pass of five seconds has a period that ends after three. The other one is told when the next
/// pass has begun.
#[test]
fn what_a_long_pass_read_is_not_complete_before_its_last_period() {
    let mut session = after(&[START, MODEL, LIST]);
    play(
        &mut session,
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
    );
    let told = |session: &Session| {
        let disk = session.after(THIS, PassNo(1)).unwrap().disk(&everything());
        disk.map(|disk| (disk.read_bytes, disk.so_far))
    };
    assert_eq!(told(&session), None);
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
        assert_eq!(told(&session), Some(wanted), "after {line}");
    }
    // Both passes together, as long as the second one runs.
    play(
        &mut session,
        r#"{"disk":[2],"at":5000002500,"model":1,"read":[],"gone":[],"tables":[]}"#,
    );
    let both = session.now(THIS).unwrap().window(64).disk(&everything());
    let wanted = FromDisk {
        read_bytes: 16384,
        // The router and expert 0. Expert 2 lies behind these pages.
        used: Amount::Exactly(1024 + 8192),
        so_far: true,
        ..FromDisk::default()
    };
    assert_eq!(both, Some(wanted));
}

/// The engine reads the rows of the table in a copy. What of the table is in RAM at the file nobody
/// knows at first, and then only how much of it.
#[test]
fn what_lies_unused_beside_a_copy_can_be_unknown() {
    let list = LIST.replace(r#"[0,"rows","file"]"#, r#"[0,"rows","copied"]"#);
    assert_ne!(list, LIST);
    let mut session = after(&[
        START,
        MODEL,
        &list,
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
        r#"{"pass":1,"ns":500,"experts":[[0,2]],"rows":[[0,1]]}"#,
    ]);
    let beside = |session: &Session| {
        let half = Piece::Rows {
            tensor: TensorNo(0),
            first: 0,
            count: 64,
        };
        [Piece::Tensor(TensorNo(0)), half]
            .map(|piece| session.now(THIS).unwrap().facts(&[piece]))
            .map(|facts| facts.beside_copy)
    };
    assert_eq!(beside(&session), [Amount::AtLeast(0), Amount::AtLeast(0)]);
    for (bytes, half) in [
        (0, Amount::Exactly(0)),
        (12288, Amount::AtLeast(0)),
        (32768, Amount::Exactly(16384)),
    ] {
        let ram = format!(
            r#"{{"ram":1,"at":2000,"pages":[],"copies":[[0,0,32768]],"tables":[[0,{bytes}]]}}"#
        );
        play(&mut session, &ram);
        assert_eq!(beside(&session), [Amount::Exactly(bytes), half]);
    }
}

/// Contexts A and B read the whole model, C leaves one tensor out. Beside the passes stands whose
/// passes count once each of them has begun.
#[test]
fn a_context_that_is_not_used_any_more_makes_room_for_another() {
    let reads = r#"[1,"whole","file"],[2,"experts","file"]"#;
    let list = |number: u32, reads: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":{number},"reads":[{reads}],"experts":[[2,2]],"matched":1}}"#
        )
    };
    let whole = format!(r#"{reads},[3,"whole","file"]"#);
    let lists = [list(1, &whole), list(2, &whole), list(3, reads)];
    let of = |context: &str, passes: usize| context.repeat(passes);
    let (sixty_four, all_a) = (of("C", 64), of("A", 65));
    for (passes, counted) in [
        // In turns, and then the second one twice in a row.
        ("AABABBBAA".to_owned(), "AAAAABBBA".to_owned()),
        // What a helper does between them changes nothing.
        ("ACBCCBCACA".to_owned(), "AAAAABBBBA".to_owned()),
        // A helper of the first pass, and one that reads a prompt before it.
        ("CCAC".to_owned(), "CCAA".to_owned()),
        (format!("A{sixty_four}C"), format!("{all_a}C")),
        (
            format!("A{sixty_four}A{sixty_four}CCA"),
            format!("{all_a}{all_a}CCA"),
        ),
    ] {
        let mut session = after(&[START, MODEL]);
        for list in &lists {
            play(&mut session, list);
        }
        let begun = passes.char_indices().zip(counted.chars());
        for ((place, context), counted) in begun {
            let call = place + 1;
            let list = u32::from(context) - u32::from('A') + 1;
            let at = 1000 * call;
            play(
                &mut session,
                &format!(r#"{{"begin":{call},"at":{at},"list":{list},"tokens":1,"outputs":1}}"#),
            );
            let calls = session.passes(THIS).map(|pass| pass.call.0);
            let of_counted = (1..).zip(passes[..call].chars());
            let wanted = of_counted.filter(|(_, context)| *context == counted);
            assert_eq!(
                calls.collect::<Vec<u64>>(),
                wanted.map(|(call, _)| call).collect::<Vec<u64>>(),
                "{counted} counts after pass {call} of {passes}"
            );
        }
    }
}

/// A pass whose input is no text looks up no rows, and still the token table is one. So nobody knows
/// which part of its copy is in RAM. The norm has no rows.
#[test]
fn a_copy_of_a_table_is_only_counted_whatever_a_list_says() {
    let mut session = after(&[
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
            let facts = session.now(THIS).unwrap().facts(&[piece]);
            let copied = facts.homes.copied;
            [
                copied.in_ram_bytes,
                copied.not_in_ram_bytes,
                copied.unknown_bytes,
            ]
        };
        let bytes = |tensor, start, end| Piece::Bytes {
            tensor: TensorNo(tensor),
            start,
            end,
        };
        assert_eq!(copied(bytes(0, 0, 8192)), wanted, "{ram}");
        assert_eq!(copied(bytes(3, 0, 64)), [64, 0, 0]);
        assert_eq!(copied(bytes(3, 128, 256)), [0, 128, 0]);
    }
}

/// Two lists take turns, and one of them has the router in another place. Without room for the past
/// nobody knows any more what was in RAM after the older passes, but where each of them read the router
/// does not change.
#[test]
fn a_pass_that_is_kept_keeps_the_places_of_its_time() {
    let list = |number: u64, home: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":1,"reads":[[1,"whole","{home}"]],"experts":[],"matched":1}}"#
        )
    };
    let mut session = Session::new(0);
    for line in [START, MODEL, &list(0, "file"), &list(1, "converted")] {
        play(&mut session, line);
    }
    for call in 1..=10 {
        let (at, list) = (1000 * call, call % 2);
        play(
            &mut session,
            &format!(r#"{{"begin":{call},"at":{at},"list":{list},"tokens":1,"outputs":1}}"#),
        );
        for pass in 1..=call {
            let after = session.after(THIS, PassNo(pass)).unwrap();
            let homes = after.facts(&[Piece::Tensor(TensorNo(1))]).homes;
            let wanted = if pass % 2 == 0 { [1024, 0] } else { [0, 1024] };
            let bytes = [homes.file.bytes(), homes.converted.bytes()];
            assert_eq!(bytes, wanted, "pass {pass} after pass {call}");
        }
    }
}

/// Whatever holds experts is no table, so its pages are listed before any list has named it.
#[test]
fn the_pages_of_experts_can_be_listed_from_the_start() {
    let mut session = after(&[START, MODEL]);
    for line in [
        r#"{"ram":1,"at":0,"pages":[[0,9,2,0]],"copies":[],"tables":[]}"#,
        r#"{"disk":[],"at":1000,"model":1,"read":[[0,11,3,0]],"gone":[],"tables":[]}"#,
    ] {
        play(&mut session, line);
    }
    // The first expert ends within page 11, and the second one within page 13.
    let expert = |expert| {
        let slice = [Piece::Slice {
            tensor: TensorNo(2),
            expert,
        }];
        let file = session.now(THIS).unwrap().facts(&slice).homes.file;
        (file.in_ram_bytes, file.not_in_ram_bytes, file.unknown_bytes)
    };
    assert_eq!(
        [0, 1, 2, 3].map(expert),
        [(8192, 0, 0), (8192, 0, 0), (3072, 5120, 0), (0, 8192, 0)]
    );
}

/// The first look came before any list, so it only counted the pages of a tensor without experts. That
/// stays so until the next look, also when a list has named it meanwhile.
#[test]
fn pages_that_are_only_counted_cannot_be_listed() {
    let without_experts = |line: &str| {
        let line = line.replace(
            r#"ffn_up_exps.weight",0,[64,32,4]"#,
            r#"attn_q.weight",0,[64,128]"#,
        );
        line.replace(r#"[2,"experts","file"]"#, r#"[2,"whole","file"]"#)
            .replace(r#""experts":[[2,2]]"#, r#""experts":[]"#)
    };
    let mut session = after(&[
        START,
        &without_experts(MODEL),
        r#"{"ram":1,"at":0,"pages":[[0,9,1,0]],"copies":[],"tables":[[2,16384]]}"#,
        &without_experts(LIST),
        r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
    ]);
    let line = |read: &str, gone: &str| {
        format!(r#"{{"disk":[1],"at":2000,"model":1,"read":[{read}],"gone":[{gone}],"tables":[]}}"#)
    };
    let is_refused = |session: &mut Session, read: &str, gone: &str| {
        let told = from_line(&line(read, gone)).unwrap().unwrap();
        let why = session.observe(told).unwrap_err().to_string();
        assert_eq!(why, "listed pages of a tensor that is only counted");
    };
    let in_ram = |session: &Session| {
        let matrix = [Piece::Tensor(TensorNo(2))];
        let file = session.now(THIS).unwrap().facts(&matrix).homes.file;
        assert_eq!(file.unknown_bytes, 0);
        file.in_ram_bytes
    };
    // Pages 10 to 16 hold nothing but this matrix.
    for (read, gone) in [
        ("[0,10,1,0]", ""),
        ("", "[0,10,7,0]"),
        ("[0,9,2,0]", ""),
        ("", "[0,16,2,1]"),
        ("[0,0,18,0]", "[0,9,1,0]"),
    ] {
        is_refused(&mut session, read, gone);
        assert_eq!(in_ram(&session), 3072 + 16384);
    }
    // Pages 9 and 17 belong to others as well.
    play(&mut session, &line("[0,17,1,0]", "[0,9,1,0]"));
    assert_eq!(in_ram(&session), 16384 + 1024);
    // The next look knows how the matrix is read. The token table is still only counted.
    play(
        &mut session,
        r#"{"ram":1,"at":2000,"pages":[[0,9,3,0]],"copies":[],"tables":[]}"#,
    );
    assert_eq!(in_ram(&session), 3072 + 2 * 4096);
    play(&mut session, &line("[0,16,1,0]", "[0,10,1,0]"));
    assert_eq!(in_ram(&session), 3072 + 2 * 4096);
    is_refused(&mut session, "[0,8,1,0]", "");
}

/// An engine can make a new context for every question and never come back to the old ones. Each has a
/// scheduler of its own, and what its last pass chose among this many experts takes some memory. Only
/// the last 16 passes and the one that counts always stay.
#[test]
fn contexts_that_are_not_used_any_more_take_no_memory() {
    const ROOM: usize = 80_000;
    let mut session = Session::new(ROOM);
    play(&mut session, START);
    let many_experts = MODEL.replace("[64,32,4]", "[1,1,8192]");
    play(&mut session, &many_experts.replace("[64,4]", "[1,256]"));
    let mut call = 0;
    let mut pass = |session: &mut Session, context: u32| {
        call += 1;
        let list = LIST.replace(r#""list":7"#, &format!(r#""list":{context}"#));
        let of = format!(r#""scheduler":{context}"#);
        play(session, &list.replace(r#""scheduler":1"#, &of));
        let at = 1000 * call;
        for line in [
            format!(r#"{{"begin":{call},"at":{at},"list":{context},"tokens":1,"outputs":1}}"#),
            format!(r#"{{"pass":{call},"ns":900,"experts":[[0,{context}]],"rows":[[0,1]]}}"#),
        ] {
            play(session, &line);
            let kept = session.kept_bytes();
            assert!(kept <= ROOM, "{kept} bytes after pass {call}");
        }
    };
    let counted = |session: &Session| -> Vec<(u64, u64)> {
        let passes = session.passes(THIS);
        passes.map(|pass| (pass.no.0, pass.call.0)).collect()
    };
    for context in 1..=100 {
        pass(&mut session, context);
    }
    assert_eq!(counted(&session), [(1, 1)]);
    // Everybody has forgotten call 5, and still its context cannot begin it again.
    let again = r#"{"begin":5,"at":200000,"list":5,"tokens":1,"outputs":1}"#;
    let told = from_line(again).unwrap().unwrap();
    assert!(session.observe(told).is_err());
    // The second context comes back and takes the place of the first one. Nobody remembers its first
    // pass, but it was one.
    pass(&mut session, 2);
    assert_eq!(counted(&session), [(2, 101)]);
    pass(&mut session, 2);
    assert_eq!(counted(&session), [(2, 101), (3, 102)]);
    let expert = |expert| Piece::Expert {
        set: SetNo(0),
        expert,
    };
    let now = session.now(THIS).unwrap();
    assert_eq!(now.facts(&[expert(2)]).last_use, Some(PassNo(3)));
    assert_eq!(now.window(64).uses(&[expert(2), expert(3)]).used, 2);
    assert_eq!(now.window(64).uses(&[expert(3)]).used, 0);
    // Now nothing holds the first one any more.
    for _ in 0..40 {
        pass(&mut session, 3);
    }
    pass(&mut session, 1);
    pass(&mut session, 1);
    assert_eq!(counted(&session), [(2, 143), (3, 144)]);
}

/// A context has a pass that reads little, and much later one that reads more than those of the other.
/// So its passes count, also the first one. That one is older than what is kept of the other context,
/// and still everybody knows what was in RAM after it.
#[test]
fn the_past_reaches_back_to_the_oldest_pass_of_any_context() {
    let list = |number: u32, scheduler: u32, reads: &str| {
        format!(
            r#"{{"list":{number},"model":1,"scheduler":{scheduler},"reads":[{reads}],"experts":[],"matched":1}}"#
        )
    };
    let router = r#"[1,"whole","file"]"#;
    let play_until_the_last = |keep_bytes: usize| {
        let mut session = Session::new(keep_bytes);
        for line in [
            START,
            MODEL,
            &list(1, 1, &format!(r#"{router},[2,"whole","file"]"#)),
            &list(2, 2, router),
            r#"{"ram":1,"at":0,"pages":[[0,9,9,0]],"copies":[],"tables":[]}"#,
        ] {
            play(&mut session, line);
        }
        for call in 1..=20 {
            let (at, list) = (1000 * call, if call == 2 { 2 } else { 1 });
            // The first pass takes more memory than any other.
            let text = "a".repeat(if call == 1 { 1_000 } else { 1 });
            let gone = if call == 3 { "[0,9,1,0]" } else { "" };
            for line in [
                format!(r#"{{"begin":{call},"at":{at},"list":{list},"tokens":1,"outputs":1}}"#),
                format!(r#"{{"pass":{call},"ns":900,"experts":[],"rows":[],"text":"{text}"}}"#),
                format!(
                    r#"{{"disk":[{call}],"at":{},"model":1,"read":[],"gone":[{gone}],"tables":[]}}"#,
                    at + 900
                ),
            ] {
                play(&mut session, &line);
            }
        }
        session
    };
    let all = play_until_the_last(usize::MAX).kept_bytes();
    let mut session = play_until_the_last(all - 500);
    let oldest = |session: &Session| session.passes(THIS).next().map(|pass| pass.call.0);
    assert_eq!(
        oldest(&session),
        Some(3),
        "only the first pass is forgotten"
    );
    let all_of_it = format!(r#"{router},[2,"whole","file"],[3,"whole","file"]"#);
    play(&mut session, &list(3, 2, &all_of_it));
    play(
        &mut session,
        r#"{"begin":21,"at":21000,"list":3,"tokens":1,"outputs":1}"#,
    );
    assert_eq!(oldest(&session), Some(2));
    let in_ram = |pass| {
        let after = session.after(THIS, PassNo(pass)).unwrap();
        after.facts(&[Piece::Tensor(TensorNo(1))]).homes.file
    };
    assert_eq!(in_ram(1).in_ram_bytes, 1024);
    assert_eq!(in_ram(2).not_in_ram_bytes, 1024);
}

/// While one model answers, the engine loads another one. That is what the engine does as soon as no
/// pass runs.
#[test]
fn passes_say_more_than_the_load_of_another_model() {
    let mut session = after(&[START, MODEL, LIST]);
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
    assert_eq!(session.models(), [THIS, ModelNo(2)]);
}

/// The record of a pass can arrive when its model has gone already, and then it brings nothing back. A
/// pass that begins later shows that the model is there again.
#[test]
fn a_pass_that_is_told_late_does_not_bring_its_model_back() {
    let mut session = after(&[START, MODEL, LIST, r#"{"model_gone":1,"at":5000}"#]);
    let begin = |call: u64, at: u64| {
        format!(r#"{{"begin":{call},"at":{at},"list":7,"tokens":1,"outputs":1}}"#)
    };
    let now = |session: &Session| {
        let engine = session.engine();
        let ends: Vec<PassEnd> = session.passes(THIS).map(|pass| pass.end).collect();
        let presence = session.presence(THIS).unwrap();
        (presence, engine.state, engine.since.0, ends)
    };
    play(&mut session, &begin(1, 4000));
    let late = vec![PassEnd::BrokenOff];
    let gone = (Presence::Gone, EngineState::NoModel, 5000, late);
    assert_eq!(now(&session), gone);
    play(&mut session, &begin(2, 6000));
    let both = vec![PassEnd::BrokenOff, PassEnd::Running];
    let back = (Presence::Loaded, EngineState::Live, 6000, both);
    assert_eq!(now(&session), back);
}

/// A pass without an end is over when its model is loaded again, also when it was told late. So the
/// engine waits, whatever it computes.
#[test]
fn a_pass_from_before_a_load_does_not_run_any_more() {
    let other_list = LIST.replace(r#""list":7"#, r#""list":8"#);
    let other_list = other_list.replace(r#""scheduler":1"#, r#""scheduler":2"#);
    let begin = r#"{"begin":1,"at":4000,"list":7,"tokens":1,"outputs":1}"#;
    let gone = r#"{"model_gone":1,"at":5000}"#;
    for told in [[begin, gone], [gone, begin]] {
        let mut session = after(&[START, MODEL, LIST, &other_list]);
        told.iter().for_each(|line| play(&mut session, line));
        play(&mut session, r#"{"model_loaded":1,"at":6000}"#);
        let engine = session.engine();
        assert_eq!((engine.state, engine.since.0), (EngineState::Waiting, 6000));
        let end = |session: &Session| session.passes(THIS).next().unwrap().end;
        assert_eq!(end(&session), PassEnd::BrokenOff);
        // A context that does not break it off has a pass. After that the engine computes for more than
        // three seconds.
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

/// A server can load and free models for months. Of those that went away the last 16 are known, and
/// only these can come back.
#[test]
fn models_that_went_away_long_ago_are_forgotten() {
    let of = |line: &str, number: u32| {
        let line = line.replace(r#""list":7"#, &format!(r#""list":{number}"#));
        line.replace(r#""model":1"#, &format!(r#""model":{number}"#))
    };
    let mut session = after(&[START]);
    for number in 1..=20 {
        let at = 1000 * number;
        for line in [
            of(MODEL, number),
            of(LIST, number),
            format!(r#"{{"begin":{number},"at":{at},"list":{number},"tokens":1,"outputs":1}}"#),
            format!(r#"{{"model_gone":{number},"at":{at}}}"#),
        ] {
            play(&mut session, &line);
        }
    }
    for number in 1..=20 {
        let (no, is_known) = (ModelNo(number), number > 4);
        assert_eq!(session.model(no).is_some(), is_known, "model {number}");
        assert_eq!(session.passes(no).count(), usize::from(is_known));
        assert_eq!(session.after(no, PassNo(1)).is_some(), is_known);
        assert_eq!(session.now(no).is_some(), is_known);
    }
    // What is still told about an old one is no mistake.
    for line in [
        r#"{"pass":1,"ns":900,"experts":[[0,1]],"rows":[[0,1]]}"#,
        r#"{"disk":[1],"at":21000,"model":1,"read":[[0,9,2,0]],"gone":[],"tables":[]}"#,
        r#"{"ram":1,"at":21000,"pages":[],"copies":[],"tables":[]}"#,
        &of(LIST, 1),
        &of(LIST, 1).replace(r#""list":1"#, r#""list":21"#),
        r#"{"begin":21,"at":21000,"list":1,"tokens":1,"outputs":1}"#,
        r#"{"begin":22,"at":22000,"list":21,"tokens":1,"outputs":1}"#,
        r#"{"disk":[21,22],"at":22000,"model":20,"read":[],"gone":[],"tables":[]}"#,
        r#"{"pass":22,"ns":900,"experts":[[0,1]],"rows":[[0,1]]}"#,
    ] {
        play(&mut session, line);
    }
    assert_eq!(session.engine().now, Time(22000));
    // Its number is not free, and it cannot go away again.
    let is_refused = |session: &mut Session, line: &str| {
        let told = from_line(line).unwrap().unwrap();
        assert!(session.observe(told).is_err(), "{line}");
    };
    is_refused(&mut session, &of(MODEL, 1));
    for kind in ["model_gone", "model_loading", "model_loaded"] {
        is_refused(&mut session, &format!(r#"{{"{kind}":1,"at":23000}}"#));
    }
    // The fifth is the oldest that is known. When it has come back, another one can go first.
    play(&mut session, r#"{"model_loading":5,"at":23000}"#);
    is_refused(&mut session, r#"{"model_loading":5,"at":23000}"#);
    play(&mut session, r#"{"model_loaded":5,"at":23000}"#);
    assert_eq!(session.models(), [ModelNo(5)]);
    play(&mut session, r#"{"model_gone":5,"at":23000}"#);
    assert_eq!(session.passes(ModelNo(5)).count(), 1);
    for (number, is_known) in [(5, true), (6, true), (4, false)] {
        let presence = session.presence(ModelNo(number));
        assert_eq!(presence.is_some(), is_known, "model {number}");
    }
    // Those that are loaded are never forgotten, so there is an end to it.
    for number in 101..=164 {
        play(&mut session, &of(MODEL, number));
    }
    is_refused(&mut session, &of(MODEL, 165));
    play(&mut session, r#"{"model_gone":102,"at":23000}"#);
    play(&mut session, &of(MODEL, 165));
    is_refused(&mut session, &of(MODEL, 166));
}
