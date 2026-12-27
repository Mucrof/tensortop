//! What a reader is told in every state of the engine, and what must never be said at once.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod made_up;

use made_up::{Like, ONE_TOKEN, Scene, models, scenes};
use ratatui::buffer::Buffer;
use tt_session::{EngineState, Home, PassKind, Reason, Source, SourceState};
use tt_view::{Colours, Look, Origin, Page, picture};

fn rows(buffer: &Buffer) -> Vec<String> {
    let width = usize::from(buffer.area.width);
    let rows = buffer.content.chunks(width);
    rows.map(|row| {
        row.iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
            .trim_end()
            .to_owned()
    })
    .collect()
}

fn drawn(scene: &Scene) -> Vec<String> {
    shown(scene, &mut Look::default(), 80, 24)
}

fn shown(scene: &Scene, look: &mut Look, width: u16, height: u16) -> Vec<String> {
    rows(&picture(
        &scene.moment(),
        look,
        Colours::Full,
        width,
        height,
    ))
}

/// The word at the right of the first line, and the line above the keys.
fn told(scene: &Scene) -> (String, String) {
    let rows = drawn(scene);
    let (_, word) = rows[0].rsplit_once("  ").unwrap();
    let below = rows[1..23].iter().rev().find(|row| !row.is_empty());
    (word.trim().to_owned(), below.unwrap().trim().to_owned())
}

#[test]
fn every_state_of_the_engine_has_a_word_and_a_sentence_of_its_own() {
    for (scene, word, sentence) in [
        (
            scenes::waiting(),
            "WAITING",
            "Attached. Send the engine a request and the map fills.",
        ),
        (
            scenes::working(),
            "WORKING 12 s",
            "This pass still runs, and its numbers grow until it ends.",
        ),
        (
            scenes::idle(),
            "IDLE 3 min",
            "The engine waits for a request. The map shows the last pass.",
        ),
        (
            scenes::no_passes(),
            "NO PASSES",
            "The engine is busy, but tensortop sees no pass. It may be loading a model.",
        ),
        (
            scenes::no_model(),
            "NO MODEL",
            "ollama has no model loaded. Ask it something and the map appears.",
        ),
        (
            scenes::asleep(),
            "NO MODEL",
            "llama-server has no model loaded. The map shows the last one.",
        ),
        (
            scenes::loading(),
            "LOADING",
            "The engine loads the model. The map shows what is in RAM so far.",
        ),
        (
            scenes::loading_again(),
            "LOADING",
            "The engine loads the model again. The map shows the last pass.",
        ),
        (
            scenes::loaded_again(),
            "WAITING",
            "The engine waits for a request. The map shows the last pass.",
        ),
        (
            scenes::ended(),
            "ENDED",
            "The engine ended after 1,842 passes. You can go back as far as pass 943.",
        ),
        (
            scenes::paused(),
            "PAUSED",
            "12 passes back. Press End to return.",
        ),
        (
            scenes::end_not_seen(),
            "LIVE",
            "Nobody saw the end of this pass, so what it used is not known.",
        ),
        (
            scenes::not_followed(),
            "NOT FOLLOWED",
            "tensortop no longer follows the engine: a program in the kernel ended.",
        ),
        (
            scenes::cut_recording(),
            "REPLAY",
            "The recording breaks off here. Its end is missing.",
        ),
    ] {
        assert_eq!(told(&scene), (word.to_owned(), sentence.to_owned()));
    }
    let (word, legend) = told(&scenes::low_memory());
    assert_eq!(word, "LIVE");
    assert!(legend.starts_with("█ used"), "{legend}");
}

/// Some programs start an engine for every model and end it when nobody has asked for some time.
#[test]
fn a_map_that_goes_on_with_another_engine_says_so() {
    let mut scene = scenes::ended();
    scene.awaits_next = true;
    let sentence = "The engine ended after 1,842 passes. The map goes on with the next one.";
    assert_eq!(told(&scene), ("ENDED".to_owned(), sentence.to_owned()));
    scene.paused = true;
    assert_eq!(
        told(&scene).1,
        "This is the latest pass. Press End to follow the engine again."
    );
    scene.has_next = true;
    let sentence = "Another engine has come. Press End to see it.";
    assert_eq!(
        told(&scene),
        ("PAUSED ENDED".to_owned(), sentence.to_owned())
    );
    // One sentence about the key is enough, however much room there is.
    let text = shown(&scene, &mut Look::default(), 80, 40).join("\n");
    assert_eq!(text.matches("Press End").count(), 1, "{text}");
    // It can end before anybody has asked it anything.
    let mut scene = scenes::no_model();
    scene.state(EngineState::Ended, 1);
    scene.awaits_next = true;
    assert_eq!(
        told(&scene).1,
        "The engine ended. The map goes on with the next one."
    );
}

/// The map can show a model that the engine has already, and nobody has to know what is in RAM.
#[test]
fn a_load_is_only_told_of_the_model_that_loads() {
    let another = scenes::loading_another();
    let text = shown(&another, &mut Look::default(), 80, 40).join("\n");
    for sentence in [
        "The engine loads another model.",
        "Model 1 of 2. Press m to see the other.",
    ] {
        assert!(text.contains(sentence), "{text}");
    }
    let mut scene = scenes::loading();
    let missing = SourceState::Missing(Reason::NeedsRoot);
    scene.sources.insert(Source::Ram, missing);
    let text = drawn(&scene).join("\n");
    assert!(text.contains(" The engine loads the model.\n"), "{text}");
}

#[test]
fn a_recording_and_a_pause_say_so_beside_the_state() {
    let mut scene = scenes::ended();
    scene.origin = Origin::Recording;
    assert_eq!(told(&scene).0, "REPLAY ENDED");
    scene.paused = true;
    scene.start.made_up = true;
    assert_eq!(told(&scene).0, "MADE UP REPLAY PAUSED ENDED");
}

/// The engine of a recording can be gone since long, and nobody can send it a request.
#[test]
fn a_recording_gives_no_advice_about_the_engine() {
    let mut latest = scenes::low_memory();
    latest.paused = true;
    for (mut scene, live, recorded) in [
        (
            scenes::waiting(),
            "Attached. Send the engine a request and the map fills.",
            "No pass has begun yet.",
        ),
        (
            scenes::no_model(),
            "ollama has no model loaded. Ask it something and the map appears.",
            "ollama has no model loaded.",
        ),
        (
            scenes::loaded_again(),
            "The engine waits for a request. The map shows the last pass.",
            "The engine waits for a request. The map shows the last pass.",
        ),
        (
            latest,
            "This is the latest pass. Press End to follow the engine again.",
            "This is the latest pass. Press End to go on.",
        ),
    ] {
        assert_eq!(told(&scene).1, live);
        scene.origin = Origin::Recording;
        assert_eq!(told(&scene).1, recorded);
    }
}

/// Nobody can press a key on paper, and a pass that was chosen is shown as it was, whatever the
/// engine did after it.
#[test]
fn a_printed_picture_names_no_key_and_tells_no_later_state() {
    for scene in scenes::ALL {
        for paused in [false, true] {
            let mut scene = scene();
            scene.origin = Origin::Recording;
            scene.printed = true;
            scene.paused = paused;
            let text = shown(&scene, &mut Look::default(), 80, 60).join("\n");
            for word in ["Press", "PAUSED", "go back", "quit"] {
                assert!(!text.contains(word), "{word} stands in {text}");
            }
        }
    }
    let mut scene = scenes::ended();
    scene.origin = Origin::Recording;
    scene.printed = true;
    let ended = "The engine ended after 1,842 passes.";
    assert_eq!(told(&scene), ("REPLAY ENDED".to_owned(), ended.to_owned()));
    scene.paused = true;
    assert_eq!(told(&scene).0, "REPLAY");
    assert!(!drawn(&scene).join("\n").contains("The engine"));

    // Nor can anybody look up what the signs mean.
    let mut scene = scenes::low_memory();
    for printed in [false, true] {
        scene.printed = printed;
        let text = shown(&scene, &mut Look::default(), 80, 60).join("\n");
        let in_full = text.contains("● used, at least partly from the disk");
        assert_eq!(in_full, printed, "{text}");
    }

    // On a screen a short text has rows left in which it can grow.
    let mut scene = Scene::new(models::olmoe(), 1 << 30).run(3, ONE_TOKEN);
    scene.sources.insert(Source::Text, SourceState::Working);
    for (printed, free) in [(false, true), (true, false)] {
        scene.printed = printed;
        let text = shown(&scene, &mut Look::default(), 80, 60).join("\n");
        let (_, below) = text.split_once(" text ").unwrap();
        let (words, _) = below.split_once('█').unwrap();
        assert_eq!(words.contains("\n\n\n"), free, "{text}");
    }

    // Where a reason cannot be looked up, it stands there, however long it is.
    let mut scene = scenes::sources_missing();
    scene.printed = true;
    let text = shown(&scene, &mut Look::default(), 80, 60).join("\n");
    let words: Vec<&str> = text.split_whitespace().collect();
    let sentence = "Which experts ran is not known: the engine's structures are not the known ones";
    assert!(words.join(" ").contains(sentence), "{text}");
}

/// The map does not grow with the window, and the words below it need not stop where it does.
#[test]
fn a_wide_window_has_room_for_all_words_about_the_signs() {
    let rows = shown(&scenes::low_memory(), &mut Look::default(), 110, 24);
    let map = rows.iter().find(|row| row.starts_with("   0 ")).unwrap();
    assert!(map.chars().count() < 80, "{map}");
    let words = " █ used  ● used, from disk  ○ read, not used  ▒ used lately  · in RAM  \
                 - partly in RAM  blank: not in RAM";
    assert!(rows.iter().any(|row| row == words), "{rows:#?}");
}

/// The first passes after attaching can end before anybody looks for it, and nothing is wrong with
/// them. So no page says that an error ended the pass.
#[test]
fn a_pass_whose_end_nobody_saw_is_not_called_broken() {
    let mut scene = scenes::end_not_seen();
    let head = &drawn(&scene)[1];
    assert!(
        head.starts_with(" pass 122    end not seen  1 token "),
        "{head}"
    );
    assert!(head.contains(" used: not known "), "{head}");
    scene.paused = true;
    let text = shown(&scene, &mut Look::default(), 80, 30).join("\n");
    assert!(text.contains("Nobody saw the end of this pass"), "{text}");
    let mut look = Look::default();
    look.page = Page::Passes;
    let rows = shown(&scene, &mut look, 80, 24);
    let pass = rows.iter().find(|row| row.starts_with(">")).unwrap();
    let words: Vec<&str> = pass.split_whitespace().take(5).collect();
    assert_eq!(words, [">", "122", "not", "seen", "1"], "{pass}");
}

/// What a pass read last is told after its end. Until then nobody knows a share of it either.
#[test]
fn an_amount_that_can_still_grow_is_marked_on_every_page() {
    let mut scene = scenes::low_memory();
    scene.disk_so_far = true;
    let on = |page| {
        let mut look = Look::default();
        look.page = page;
        shown(&scene, &mut look, 80, 24)
    };
    let of_disk = |rows: Vec<String>| -> Vec<String> {
        let rows = rows.into_iter();
        rows.filter(|row| row.starts_with(" from disk  ")).collect()
    };
    let map = of_disk(on(Page::Map));
    assert!(map[0].contains("   85 MiB so far   "), "{map:?}");
    // The first line is about the whole model, and the second one about the tensor.
    let tensor = of_disk(on(Page::Tensor));
    assert_eq!(tensor[0], map[0]);
    assert!(tensor[1].ends_with(" so far in this pass"), "{tensor:?}");

    let list = on(Page::Passes);
    assert!(list[3].starts_with(">    122 "), "{list:#?}");
    assert!(list[3].ends_with(" 18 %     85 MiB   so far"), "{list:#?}");
    // Of the pass before it everything is told.
    assert!(list[4].ends_with(" 18 %     53 MiB      7 %"), "{list:#?}");
}

/// An engine that is swapped out is slow without reading a byte of the model.
#[test]
fn what_the_engine_read_beside_the_model_is_named_when_it_counts() {
    let mut scene = scenes::low_memory();
    for (other_bytes, text) in [
        (0, "85 MiB, 80 MiB of it used"),
        (1 << 20, "85 MiB, 80 MiB of it used"),
        (512 << 20, "85 MiB, 80 MiB used, 512 MiB not of the model"),
    ] {
        scene.other_bytes = other_bytes;
        let line = &drawn(&scene)[2];
        assert!(
            line.starts_with(&format!(" from disk   {text}   ")),
            "{line}"
        );
    }
}

/// The passes that share a zero, and what lies in RAM for nothing meanwhile, stand in one line.
#[test]
fn nothing_from_the_disk_leaves_room_for_the_file_that_nobody_reads() {
    let mut scene = scenes::copies();
    scene.share_the_disk(2);
    let line = &drawn(&scene)[2];
    let start = " from disk   0 in passes 69 and 70  ";
    assert!(line.starts_with(start), "{line}");
    let end = "  2.94 GiB of the file unused in RAM";
    assert!(line.ends_with(end), "{line}");
    scene.beside_at_least = true;
    let line = &drawn(&scene)[2];
    let end = "  ≥ 2.94 GiB of the file unused in RAM";
    assert!(line.ends_with(end), "{line}");
}

/// That a file lies unused is said when nothing comes from the disk, and not when there is no room
/// to show what came.
#[test]
fn a_pass_that_has_read_something_does_not_stand_beside_an_unused_file() {
    let model = models::olmoe();
    let copy = model.converted_at_load().next().unwrap();
    let scene = Scene::new(model, 1 << 30).at_home(Home::Converted, &[copy]);
    let mut scene = scene.counted_from(10_000_000_000).run(3, ONE_TOKEN);
    scene.share_the_disk(2);
    let line = &drawn(&scene)[2];
    assert!(line.contains(", 136 MiB used  "), "{line}");
    assert!(!line.contains("unused"), "{line}");
}

/// What the engine reads elsewhere can be the reason why a pass takes long, so the bars for the
/// passes before give way to it.
#[test]
fn what_else_the_engine_read_is_told_however_little_room_there_is() {
    for sharing in [1, 2, 3, 40] {
        for first in [1, 12_345_678] {
            let scene = Scene::new(models::olmoe(), 1 << 30).counted_from(first);
            let mut scene = scene.run(60, ONE_TOKEN);
            scene.other_bytes = 1010 << 20;
            scene.share_the_disk(sharing);
            let row = &drawn(&scene)[2];
            assert!(row.contains(" 1010 MiB not of the model"), "{row}");
        }
    }
}

/// The engine tells how many rows it looked up. Whether they were different ones it does not tell.
#[test]
fn rows_that_were_looked_up_are_not_told_as_so_many_different_ones() {
    let row = |scene: Scene| drawn(&scene)[21].clone();
    let of_a_prompt = row(scenes::prompt());
    assert!(
        of_a_prompt.contains("  512 rows looked up, "),
        "{of_a_prompt}"
    );
    let of_a_token = row(scenes::low_memory());
    assert!(of_a_token.contains("  1 row looked up, "), "{of_a_token}");
}

/// The smallest window can have room for a single sentence, and another one takes it.
#[test]
fn every_page_of_every_window_says_that_numbers_are_missing() {
    let mut scene = scenes::losses();
    for paused in [false, true] {
        scene.paused = paused;
        for page in [Page::Map, Page::Passes, Page::Sources, Page::Help] {
            for (width, height) in [(80, 24), (120, 60)] {
                let mut look = Look::default();
                look.page = page;
                let title = &shown(&scene, &mut look, width, height)[0];
                assert!(title.ends_with(", NUMBERS MISSING"), "{page:?}: {title}");
            }
        }
    }
    scene.losses = [(Source::Disk, 0)].into();
    let rows = drawn(&scene).join("\n");
    assert!(!rows.contains("MISSING"), "{rows}");
}

/// A sentence that ends in the middle says something else, or nothing.
#[test]
fn a_reason_that_is_too_long_for_the_smallest_window_is_looked_up() {
    let mut scene = scenes::sources_missing();
    let (_, sentence) = told(&scene);
    assert_eq!(
        sentence,
        "Which experts ran is not known. Press s to see why."
    );
    scene.experts_hidden = Some(Reason::NotAsked);
    let (_, sentence) = told(&scene);
    assert_eq!(
        sentence,
        "Which experts ran is not known: they were left out with --no-experts."
    );
}

/// The kernel tells about both in the same way, so one reason is the usual case.
#[test]
fn every_page_about_a_model_says_why_nobody_knows_what_is_in_ram_or_comes_from_the_disk() {
    let root = || SourceState::Missing(Reason::NeedsRoot);
    let kernel = || SourceState::Missing(Reason::KernelLacks("cachestat".into()));
    let both = "What is in RAM and what comes from the disk is not known: that needs root.";
    let ram = "What is in RAM is not known: that needs root.";
    let disk = "What comes from the disk is not known: this kernel has no cachestat.";
    for (in_ram, from_disk, expected) in [
        (root(), root(), vec![both]),
        (root(), SourceState::Working, vec![ram]),
        (SourceState::Working, kernel(), vec![disk]),
        (root(), kernel(), vec![ram, disk]),
        (SourceState::Working, SourceState::Working, vec![]),
    ] {
        let mut scene = scenes::low_memory();
        scene.sources.insert(Source::Ram, in_ram);
        scene.sources.insert(Source::Disk, from_disk);
        for page in [Page::Map, Page::Layer, Page::Tensor] {
            let mut look = Look::default();
            look.page = page;
            let rows = shown(&scene, &mut look, 100, 40);
            let about = rows.iter().map(|row| row.trim());
            let about: Vec<&str> = about.filter(|row| row.starts_with("What ")).collect();
            assert_eq!(about, expected, "{page:?}: {rows:#?}");
        }
    }
}

#[test]
fn without_the_right_to_look_a_waiting_engine_is_not_said_to_be_ready() {
    let mut scene = scenes::waiting();
    let missing = SourceState::Missing(Reason::NeedsRoot);
    scene.sources.insert(Source::Tensors, missing);
    let (_, sentence) = told(&scene);
    assert_eq!(
        sentence,
        "tensortop cannot see what the engine uses: that needs root."
    );
}

/// The engine computes something, and nobody knows from which file. That is so before any model was
/// seen, and after one went away.
#[test]
fn a_model_whose_file_is_unknown_is_not_said_to_be_missing_in_the_engine() {
    let bad = Reason::BadFile("a.gguf: it ends early".into());
    for mut scene in [scenes::no_model(), scenes::no_passes(), scenes::asleep()] {
        let missing = |why| SourceState::Missing(why);
        scene
            .sources
            .insert(Source::Tensors, missing(Reason::NoFile));
        let sentence = "The file of the engine's model was not found. Name it with --model.";
        assert_eq!(told(&scene).1, sentence);
        scene.sources.insert(Source::Tensors, missing(bad.clone()));
        let sentence = "tensortop cannot see what the engine uses. Press s to see why.";
        assert_eq!(told(&scene).1, sentence);
        // Nobody can give a name to what is recorded already.
        scene.origin = Origin::Recording;
        scene
            .sources
            .insert(Source::Tensors, missing(Reason::NoFile));
        let sentence = "tensortop cannot see what the engine uses: its model file was not found.";
        assert_eq!(told(&scene).1, sentence);
    }
}

/// In a large window there is room for all sentences, so all that can meet do.
#[test]
fn sentences_come_in_the_order_of_their_weight() {
    let mut scene = scenes::losses();
    scene.notes = vec!["The disk is full, so the recording ended.".into()];
    let rows = shown(&scene, &mut Look::default(), 100, 40);
    let sentences: Vec<&str> = rows[21..39]
        .iter()
        .map(|row| row.trim())
        .filter(|row| row.ends_with('.'))
        .collect();
    assert_eq!(
        sentences,
        [
            "The disk is full, so the recording ended.",
            "13 observations are missing. Press s to see of what.",
            "Some of what came from the disk may have been read for something else.",
            "Model 1 of 2. Press m to see the other.",
        ]
    );
}

/// A setting of the disk decides how much is read that no pass uses. It is named below the map when it
/// is another one than most have and the pass that is shown read something, and always among the
/// sources.
#[test]
fn how_far_the_kernel_reads_ahead_is_named_when_it_explains_something() {
    let usual = "The disk is set to read 128 KiB ahead, as usual.";
    let far = "The disk is set to read 8 MiB ahead. The usual value is 128 KiB.";
    let not = "The disk is set to read nothing ahead. The usual value is 128 KiB.";
    let told = |scene: &Scene, page| {
        let mut look = Look::default();
        look.page = page;
        let text = shown(scene, &mut look, 100, 40);
        let words: Vec<&str> = text.iter().flat_map(|row| row.split_whitespace()).collect();
        words.join(" ")
    };
    for (bytes, sentence) in [(128 << 10, usual), (8 << 20, far), (0, not)] {
        let mut scene = scenes::low_memory();
        scene.read_ahead_bytes = Some(bytes);
        let below = told(&scene, Page::Map).contains(sentence);
        assert_eq!(below, sentence != usual, "{bytes}");
        assert!(told(&scene, Page::Sources).contains(sentence), "{bytes}");
    }
    // Everything is in RAM, and nothing was read.
    let mut scene = scenes::copies();
    scene.read_ahead_bytes = Some(8 << 20);
    assert!(!told(&scene, Page::Map).contains("ahead"));
    scene.read_ahead_bytes = None;
    assert!(!told(&scene, Page::Sources).contains("ahead"));
}

#[test]
fn a_note_stands_on_every_page_that_can_hide_the_map() {
    let mut next = scenes::paused();
    next.has_next = true;
    for (scene, note) in [
        (
            scenes::not_followed(),
            "tensortop no longer follows the engine",
        ),
        (next, "Another engine has come. Press End to see it."),
    ] {
        for page in [Page::Map, Page::Passes, Page::Sources] {
            let mut look = Look::default();
            look.page = page;
            let text = shown(&scene, &mut look, 80, 24).join("\n");
            assert!(text.contains(note), "{page:?}: {text}");
        }
    }
}

/// When it is over, nobody knows what the engine does, unless it had ended before.
#[test]
fn an_engine_that_is_no_longer_followed_is_not_called_live_or_idle() {
    for state in [
        EngineState::Waiting,
        EngineState::Live,
        EngineState::Working,
        EngineState::Idle,
        EngineState::Loading,
    ] {
        let mut scene = scenes::low_memory();
        scene.state(state, 1);
        scene.over = true;
        assert_eq!(told(&scene).0, "NOT FOLLOWED", "{state:?}");
    }
    let mut scene = scenes::ended();
    scene.over = true;
    assert_eq!(told(&scene).0, "ENDED");
}

#[test]
fn what_is_not_known_is_never_drawn_as_nothing() {
    let rows = drawn(&scenes::sources_missing());
    assert!(rows[1].ends_with("in RAM: not known"), "{}", rows[1]);
    assert_eq!(rows[2], " from disk   not known");
    assert!(rows[3].contains("need ≥ "), "{}", rows[3]);
    // The experts of the first layer, and what is read whole.
    assert_eq!(rows[5], format!("   0 █ ████ {}", "?".repeat(64)));
    assert!(
        rows[21].ends_with("  1 row looked up, in RAM: not known"),
        "{}",
        rows[21]
    );
}

#[test]
fn keys_that_do_nothing_now_are_not_offered() {
    let keys = |scene: &Scene| drawn(scene)[23].clone();
    assert_eq!(keys(&scenes::no_model()), " s sources   ? help   q quit");
    assert!(!keys(&scenes::waiting()).contains("space"));
    assert!(!keys(&scenes::low_memory()).contains("other model"));
    assert!(keys(&scenes::losses()).contains("m other model"));
    assert!(keys(&scenes::paused()).contains("space go on"));
}

/// A number that is cut off at its end is another number.
#[test]
fn no_number_about_a_pass_is_cut_however_much_there_is_to_say() {
    let prompt = Like {
        tokens: 131_072,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let helped = Like {
        tokens: 64,
        helpers: 63,
        ..ONE_TOKEN
    };
    for like in [ONE_TOKEN, prompt, helped] {
        for (hidden, layers_on_gpu) in [(false, 0), (false, 7), (true, 7), (true, 14)] {
            let model = models::olmoe();
            let on_gpu =
                |tensor: &tt_model::Tensor| tensor.layer.is_some_and(|layer| layer < layers_on_gpu);
            let on_gpu: Vec<_> = model
                .tensors()
                .filter(|(_, tensor)| on_gpu(tensor))
                .map(|(no, _)| no)
                .collect();
            let mut scene = Scene::new(model, 1 << 30)
                .counted_from(12_345_678)
                .at_home(Home::Gpu, &on_gpu);
            if hidden {
                scene.experts_hidden = Some(Reason::ComputedOnGpu);
            }
            let scene = scene.run(3, like);
            let row = &drawn(&scene)[1];
            let (_, used) = row.split_once("used ").unwrap_or_else(|| panic!("{row}"));
            let used: Vec<&str> = used
                .split_whitespace()
                .filter(|word| !["≥", "at", "least"].contains(word))
                .collect();
            assert!(used[0].parse::<f64>().is_ok(), "{row}");
            assert!(["GiB", "MiB", "%"].contains(&used[1]), "{row}");
            assert!(row.ends_with(" %"), "{row}");
            assert!(row.contains("in RAM") || row.contains("GPU"), "{row}");
        }
    }
}
