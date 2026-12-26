//! Short recordings that somebody wrote by hand, and what has to be known after some of their lines.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use tt_model::{Piece, TensorNo};
use tt_session::recording::from_line;
use tt_session::{Amount, FromDisk, ModelNo, PassNo, Session};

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
