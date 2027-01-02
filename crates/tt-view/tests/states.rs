//! Tests of the messages for every state of the engine, and of combinations that must never be
//! shown together.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod synthetic;

use std::collections::HashSet;

use ratatui::{
    buffer::{Buffer, Cell},
    style::Color,
};
use synthetic::{ONE_TOKEN, PassParams, Scene, models, scenes};
use tt_session::{EngineState, Location, PassEnd, PassKind, Reason, Source, SourceState};
use tt_view::{ColorSupport, Origin, Page, ViewSettings, draw, recording_messages};

/// The bars for the amounts of disk reads.
const BARS: &str = "▁▂▃▄▅▆▇█";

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
    draw_rows(scene, &mut ViewSettings::default(), 80, 24)
}

fn draw_rows(scene: &Scene, settings: &mut ViewSettings, width: u16, height: u16) -> Vec<String> {
    rows(&draw(
        &scene.frame_data(),
        settings,
        ColorSupport::Full,
        width,
        height,
    ))
}

/// Returns the text of a page if the window is high enough for all of it.
fn page_text(scene: &Scene, page: Page) -> String {
    let mut settings = ViewSettings::default();
    settings.page = page;
    draw_rows(scene, &mut settings, 80, 60).join("\n")
}

/// Returns the label at the right end of the title and the message above the key hints.
fn status(scene: &Scene) -> (String, String) {
    let rows = drawn(scene);
    let (_, word) = rows[0].rsplit_once("  ").unwrap();
    let next_row = rows[1..23].iter().rev().find(|row| !row.is_empty());
    (word.trim().to_owned(), next_row.unwrap().trim().to_owned())
}

#[test]
fn every_engine_state_has_a_label_and_a_message() {
    for (scene, word, message) in [
        (
            scenes::waiting(),
            "WAITING",
            "Attached. Send a request to the engine to see its passes.",
        ),
        (
            scenes::file_only(),
            "FILE ONLY",
            "Tensor usage is unavailable. Press s for details.",
        ),
        (
            scenes::accessed_bits(),
            "ACCESSED BITS",
            "No access to 1.81 GiB has been seen so far. The engine may read a copy.",
        ),
        (
            scenes::accessed_huge_pages(),
            "ACCESSED BITS",
            "Experts or tensors in the same page can't be told apart. Press s for details.",
        ),
        (
            scenes::working(),
            "WORKING 12 s",
            "This pass is still running, so its numbers are incomplete.",
        ),
        (
            scenes::idle(),
            "IDLE 3 min",
            "Waiting for a request. The map shows the last pass.",
        ),
        (
            scenes::no_passes(),
            "NO PASSES",
            "No pass was detected. The engine may be loading a model or encoding an image.",
        ),
        (
            scenes::no_model(),
            "NO MODEL",
            "ollama has no model loaded. Send it a request to load one.",
        ),
        (
            scenes::unloaded(),
            "NO MODEL",
            "llama-server has no model loaded. The map shows the last one.",
        ),
        (
            scenes::loading(),
            "LOADING",
            "The engine is loading the model. The map shows what is in RAM so far.",
        ),
        (
            scenes::reloading(),
            "LOADING",
            "The engine is reloading the model. The map shows the last pass.",
        ),
        (
            scenes::reloaded(),
            "WAITING",
            "Waiting for a request. The map shows the last pass.",
        ),
        (
            scenes::exited(),
            "ENDED",
            "The engine exited after 1,842 passes. Passes from 943 on are still available.",
        ),
        (
            scenes::paused(),
            "PAUSED",
            "12 passes back. Press End to return.",
        ),
        (
            scenes::missing_end(),
            "LIVE",
            "The end of this pass was not recorded, so its usage is unknown.",
        ),
        (
            scenes::detached(),
            "DETACHED",
            "Tracing has stopped: the kernel rejected a ring buffer read: EIO.",
        ),
        (
            scenes::truncated_recording(),
            "REPLAY",
            "The recording is truncated here.",
        ),
    ] {
        assert_eq!(status(&scene), (word.to_owned(), message.to_owned()));
    }
    let (word, legend) = status(&scenes::low_memory());
    assert_eq!(word, "LIVE");
    assert!(legend.starts_with("█ used"), "{legend}");
}

const ABOUT_ENCODER: &str = "This multimodal projector only runs for images or audio.";

/// Most requests contain no image. The message about that replaces the request to send one.
#[test]
fn encoder_without_passes_is_explained() {
    let mut scene = scenes::image_encoder();
    for state in [EngineState::Live, EngineState::Waiting, EngineState::Idle] {
        scene.state(state, 60);
        let rows = drawn(&scene);
        assert!(rows[1].starts_with(" pass        none yet "), "{rows:#?}");
        let text = rows.join("\n");
        assert_eq!(text.matches(ABOUT_ENCODER).count(), 1, "{text}");
        assert!(!text.contains("Send a request"), "{text}");
    }
    for page in [Page::Layer, Page::Tensor, Page::Passes] {
        let mut settings = ViewSettings::default();
        settings.page = page;
        let text = draw_rows(&scene, &mut settings, 80, 40).join("\n");
        assert!(text.contains(ABOUT_ENCODER), "{text}");
    }
}

/// Most passes of an encoder have no tokens, so they are named after what it computes.
#[test]
fn passes_of_an_encoder_have_no_tokens_and_no_text() {
    let audio = PassParams {
        tokens: 0,
        kind: PassKind::Audio,
        duration_ns: 1_300_000_000,
        ..ONE_TOKEN
    };
    let mut scene = scenes::encoded_images().run(1, audio);
    // The text of the other model is recorded.
    scene.sources.insert(Source::Text, SourceState::Working);
    let rows = drawn(&scene);
    assert!(
        rows[1].starts_with(" pass 3      1.3 s    audio          used "),
        "{rows:#?}"
    );
    let text = rows.join("\n");
    assert!(text.contains(ABOUT_ENCODER), "{text}");
    assert!(!text.contains("[?]") && !text.contains("token"), "{text}");

    let mut settings = ViewSettings::default();
    settings.page = Page::Passes;
    let rows = draw_rows(&scene, &mut settings, 80, 24);
    let list: Vec<&str> = rows[3..6].iter().map(|row| row[..25].trim_end()).collect();
    assert_eq!(
        list,
        [
            ">      3     1.3 s  audio",
            "       2     1.3 s  image",
            "       1     1.3 s  image"
        ]
    );
}

/// An image can take much longer than the text around it, especially without a GPU.
#[test]
fn title_shows_that_an_image_is_being_encoded() {
    let mut scene = scenes::encoded_images();
    scene.latest().end = PassEnd::Running;
    scene.state(EngineState::Encoding, 9);
    let text = drawn(&scene).join("\n");
    for expected in [
        "  ENCODING 9 s\n",
        " This pass is still running, so its numbers are incomplete.\n",
    ] {
        assert!(text.contains(expected), "{text}");
    }

    // The page of the text model shows its last pass in the meantime.
    let mut scene = scenes::low_memory();
    scene.state(EngineState::Encoding, 9);
    assert_eq!(
        status(&scene),
        (
            "ENCODING 9 s".to_owned(),
            "The engine is encoding an image or audio.".to_owned()
        )
    );
    // The other way round, the page of the encoder shows its last pass.
    scene.state(EngineState::Working, 9);
    assert_eq!(
        status(&scene),
        (
            "WORKING 9 s".to_owned(),
            "The engine is computing another pass.".to_owned()
        )
    );
}

/// The file of an encoder is only found if the engine has it open, if it's on the command line, or if
/// its path is in the engine's memory.
#[test]
fn unknown_encoder_is_mentioned() {
    let mut scene = scenes::low_memory();
    let line = " encoders      ";
    assert!(!page_text(&scene, Page::Sources).contains(line));
    let missing = SourceState::Unavailable(Reason::NoFile);
    scene.sources.insert(Source::Encoders, missing.clone());
    let text = page_text(&scene, Page::Sources);
    let state = " encoders       no   The model file was not found.";
    assert!(text.contains(state), "{text}");
    for (origin, message) in [
        (
            Origin::Live,
            "The encoder's file (mmproj) was not found. Pass its path with --model.",
        ),
        (
            Origin::Recording,
            "Passes for images and audio are unknown: the model file was not found.",
        ),
    ] {
        scene.origin = origin;
        let text = page_text(&scene, Page::Map);
        assert!(text.contains(message), "{text}");
    }
    // One message is enough if nothing can be traced.
    scene.sources.insert(Source::Tensors, missing);
    let text = page_text(&scene, Page::Map);
    assert!(!text.contains("images"), "{text}");
    assert!(!page_text(&scene, Page::Sources).contains(line));
}

/// "No passes yet" would be wrong if the recording was made by a version that ignored them.
#[test]
fn passes_of_encoders_are_unknown_in_older_recordings() {
    let mut scene = scenes::image_encoder();
    scene.origin = Origin::Recording;
    scene.state(EngineState::Waiting, 9);
    let missing = "This recording doesn't contain the passes for images and audio.";
    for (state, first, expected) in [
        (
            SourceState::Working,
            " pass        none yet ",
            ABOUT_ENCODER,
        ),
        (SourceState::Off, " passes      not traced ", missing),
    ] {
        scene.sources.insert(Source::Encoders, state.clone());
        for page in [Page::Map, Page::Passes] {
            let text = page_text(&scene, page);
            assert!(text.contains(expected), "{text}");
            let says_none = text.contains("none yet") || text.contains("No passes yet");
            assert_eq!(says_none, state == SourceState::Working, "{text}");
        }
        assert!(page_text(&scene, Page::Map).contains(first));
    }
    let text = page_text(&scene, Page::Sources);
    let state = " encoders       off  This recording was made by a version of tensortop";
    assert!(text.contains(state), "{text}");
}

/// Some programs start an engine for every model and stop it when it hasn't been used for a while.
#[test]
fn next_engine_is_announced() {
    let mut scene = scenes::exited();
    scene.awaits_next = true;
    let message = "The engine exited after 1,842 passes. Waiting for the next one.";
    assert_eq!(status(&scene), ("ENDED".to_owned(), message.to_owned()));
    scene.paused = true;
    assert_eq!(
        status(&scene).1,
        "This is the latest pass. Press End to resume."
    );
    scene.has_next = true;
    let message = "Another engine is active. Press End to switch to it.";
    assert_eq!(
        status(&scene),
        ("PAUSED ENDED".to_owned(), message.to_owned())
    );
    // The End key is mentioned only once, even if there's room for more.
    let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 40).join("\n");
    assert_eq!(text.matches("Press End").count(), 1, "{text}");
    // The engine can also exit before its first pass.
    let mut scene = scenes::no_model();
    scene.state(EngineState::Ended, 1);
    scene.awaits_next = true;
    assert_eq!(
        status(&scene).1,
        "The engine exited. Waiting for the next one."
    );
}

/// The map may show a different model than the one that is being loaded, and it may be unknown what
/// is in RAM.
#[test]
fn loading_message_matches_what_the_map_shows() {
    let another = scenes::loading_second_model();
    let text = draw_rows(&another, &mut ViewSettings::default(), 80, 40).join("\n");
    for message in [
        "The engine is loading another model.",
        "Model 1 of 2. Press m to switch.",
    ] {
        assert!(text.contains(message), "{text}");
    }
    let mut scene = scenes::loading();
    let missing = SourceState::Unavailable(Reason::NeedsRoot);
    scene.sources.insert(Source::Ram, missing);
    let text = drawn(&scene).join("\n");
    assert!(
        text.contains(" The engine is loading the model.\n"),
        "{text}"
    );
}

#[test]
fn replay_and_pause_are_shown_next_to_the_state() {
    let mut scene = scenes::exited();
    scene.origin = Origin::Recording;
    assert_eq!(status(&scene).0, "REPLAY ENDED");
    scene.paused = true;
    scene.start.is_synthetic = true;
    assert_eq!(status(&scene).0, "SYNTHETIC REPLAY PAUSED ENDED");
}

/// The engine of a recording may be long gone, so the user can't send it a request.
#[test]
fn replay_does_not_suggest_using_the_engine() {
    let mut latest = scenes::low_memory();
    latest.paused = true;
    for (mut scene, live, recorded) in [
        (
            scenes::waiting(),
            "Attached. Send a request to the engine to see its passes.",
            "No passes yet.",
        ),
        (
            scenes::no_model(),
            "ollama has no model loaded. Send it a request to load one.",
            "ollama has no model loaded.",
        ),
        (
            scenes::reloaded(),
            "Waiting for a request. The map shows the last pass.",
            "Waiting for a request. The map shows the last pass.",
        ),
        (
            latest,
            "This is the latest pass. Press End to resume.",
            "This is the latest pass. Press End to resume.",
        ),
    ] {
        assert_eq!(status(&scene).1, live);
        scene.origin = Origin::Recording;
        assert_eq!(status(&scene).1, recorded);
    }
}

/// Printed output can't react to keys. If a single pass was selected, what the engine did later is
/// irrelevant.
#[test]
fn printed_picture_has_no_key_hints_and_no_later_state() {
    for scene in scenes::ALL {
        for paused in [false, true] {
            let mut scene = scene();
            scene.origin = Origin::Recording;
            scene.printed = true;
            scene.paused = paused;
            let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 60).join("\n");
            for word in ["Press", "PAUSED", "still available", "quit"] {
                assert!(!text.contains(word), "found {word} in {text}");
            }
        }
    }
    let mut scene = scenes::exited();
    scene.origin = Origin::Recording;
    scene.printed = true;
    let ended = "The engine exited after 1,842 passes.";
    assert_eq!(
        status(&scene),
        ("REPLAY ENDED".to_owned(), ended.to_owned())
    );
    scene.paused = true;
    assert_eq!(status(&scene).0, "REPLAY");
    assert!(!drawn(&scene).join("\n").contains("The engine"));

    // There's no help page either, so the legend uses the long descriptions.
    let mut scene = scenes::low_memory();
    for printed in [false, true] {
        scene.printed = printed;
        let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 60).join("\n");
        let full_count = text.contains("● used, at least partly read from disk");
        assert_eq!(full_count, printed, "{text}");
    }

    // On a screen, the rows below a short text stay empty, so that it can grow.
    let mut scene = Scene::new(models::olmoe(), 1 << 30).run(3, ONE_TOKEN);
    scene.sources.insert(Source::Text, SourceState::Working);
    for (printed, free) in [(false, true), (true, false)] {
        scene.printed = printed;
        let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 60).join("\n");
        let (_, below) = text.split_once(" text ").unwrap();
        let (before_bar, _) = below.split_once('█').unwrap();
        assert_eq!(before_bar.contains("\n\n\n"), free, "{text}");
    }

    // The sources page isn't available in printed output, so even long reasons are shown in full.
    let mut scene = scenes::sources_missing();
    scene.printed = true;
    let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 60).join("\n");
    let words: Vec<&str> = text.split_whitespace().collect();
    let message = "Expert usage is unknown: unknown layout of the engine's data structures";
    assert!(words.join(" ").contains(message), "{text}");
}

/// The map doesn't get wider with the window, but the legend below it can.
#[test]
fn wide_window_shows_the_full_legend() {
    let rows = draw_rows(&scenes::low_memory(), &mut ViewSettings::default(), 110, 24);
    let map = rows.iter().find(|row| row.starts_with("   0 ")).unwrap();
    assert!(map.chars().count() < 80, "{map}");
    let text = " █ used  ● used, from disk  ○ read, not used  ▒ used recently  · in RAM  \
                 - partly in RAM  blank: not in RAM";
    assert!(rows.iter().any(|row| row == text), "{rows:#?}");
}

/// Right after attaching, a pass can end before the probe for its end is in place. That's not an
/// error, and no page may call it one.
#[test]
fn missed_pass_end_is_not_reported_as_an_error() {
    let mut scene = scenes::missing_end();
    let head = &drawn(&scene)[1];
    assert!(
        head.starts_with(" pass 122    end missing  1 token "),
        "{head}"
    );
    assert!(head.contains(" used: unknown "), "{head}");
    scene.paused = true;
    let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 30).join("\n");
    assert!(
        text.contains("The end of this pass was not recorded"),
        "{text}"
    );
    let mut settings = ViewSettings::default();
    settings.page = Page::Passes;
    let rows = draw_rows(&scene, &mut settings, 80, 24);
    let pass = rows.iter().find(|row| row.starts_with(">")).unwrap();
    let words: Vec<&str> = pass.split_whitespace().take(4).collect();
    assert_eq!(words, [">", "122", "missing", "1"], "{pass}");
}

/// With a GPU, the engine can start the next pass of a long prompt before this one is over. Only the
/// time is unknown then.
#[test]
fn unknown_time_of_a_pass_is_explained() {
    let mut scene = scenes::low_memory();
    let before = drawn(&scene)[1].clone();
    let (_, usage) = before.split_once(" 2.5 tokens/s ").unwrap();
    scene.latest().end = PassEnd::Completed { ns: None };
    let head = &drawn(&scene)[1];
    let words: Vec<&str> = head.split_whitespace().take(6).collect();
    assert_eq!(words, ["pass", "122", "time", "unknown", "1", "token"]);
    assert!(head.ends_with(usage), "{head}");
    for paused in [false, true] {
        scene.paused = paused;
        let text = draw_rows(&scene, &mut ViewSettings::default(), 80, 30).join("\n");
        let message = "The exact start or end of this pass is unknown, so no time is shown.";
        assert!(text.contains(message), "{text}");
    }
    let mut settings = ViewSettings::default();
    settings.page = Page::Passes;
    let rows = draw_rows(&scene, &mut settings, 80, 24);
    let pass = rows.iter().find(|row| row.starts_with(">")).unwrap();
    let words: Vec<&str> = pass.split_whitespace().take(4).collect();
    assert_eq!(words, [">", "122", "unknown", "1"], "{pass}");
}

/// The last disk reads of a pass are reported after its end. Until then, the amount is marked as
/// incomplete, and the list doesn't show a percentage.
#[test]
fn incomplete_disk_reads_are_marked_on_every_page() {
    let mut scene = scenes::low_memory();
    scene.is_disk_partial = true;
    let on = |page| {
        let mut settings = ViewSettings::default();
        settings.page = page;
        draw_rows(&scene, &mut settings, 80, 24)
    };
    let of_disk = |rows: Vec<String>| -> Vec<String> {
        let rows = rows.into_iter();
        rows.filter(|row| row.starts_with(" from disk  ")).collect()
    };
    let map = of_disk(on(Page::Map));
    assert!(map[0].contains("   85 MiB so far   "), "{map:?}");
    // The first line is about the whole model, the second one about the tensor.
    let tensor = of_disk(on(Page::Tensor));
    assert_eq!(tensor[0], map[0]);
    assert!(tensor[1].ends_with(" so far in this pass"), "{tensor:?}");

    let list = on(Page::Passes);
    assert!(list[3].starts_with(">    122 "), "{list:#?}");
    assert!(list[3].ends_with(" 18 %     85 MiB   so far"), "{list:#?}");
    // The disk reads of the pass before it are complete.
    assert!(list[4].ends_with(" 18 %     53 MiB      7 %"), "{list:#?}");
}

/// An engine that was swapped out is slow even if it doesn't read any of the model from disk.
#[test]
fn large_reads_from_outside_the_model_are_shown() {
    let mut scene = scenes::low_memory();
    for (other_bytes, text) in [
        (0, "85 MiB, 80 MiB of it used"),
        (1 << 20, "85 MiB, 80 MiB of it used"),
        (512 << 20, "85 MiB, 80 MiB used, 512 MiB other data"),
    ] {
        scene.other_bytes = other_bytes;
        let line = &drawn(&scene)[2];
        assert!(
            line.starts_with(&format!(" from disk   {text}   ")),
            "{line}"
        );
    }
}

/// If nothing was read from disk, the line has room for how much of the file is in RAM although the
/// engine only reads the copies.
#[test]
fn unused_page_cache_is_shown_if_nothing_was_read_from_disk() {
    let mut scene = scenes::repacked();
    scene.share_disk_reads(2);
    let line = &drawn(&scene)[2];
    let start = " from disk   0 in passes 69 and 70  ";
    assert!(line.starts_with(start), "{line}");
    let end = "  2.94 GiB of the file cached but unused";
    assert!(line.ends_with(end), "{line}");
    scene.unused_cache_at_least = true;
    let line = &drawn(&scene)[2];
    let end = "  ≥ 2.94 GiB of the file cached but unused";
    assert!(line.ends_with(end), "{line}");
}

/// The unused page cache is only shown if nothing was read from disk, not whenever there's no room
/// for the bars.
#[test]
fn unused_page_cache_is_hidden_if_the_pass_read_from_disk() {
    let model = models::olmoe();
    let copy = model.repacked_at_load().next().unwrap();
    let scene = Scene::new(model, 1 << 30).with_location(Location::Repacked, &[copy]);
    let mut scene = scene.starting_at(10_000_000_000).run(3, ONE_TOKEN);
    scene.share_disk_reads(2);
    let line = &drawn(&scene)[2];
    assert!(line.contains(", 136 MiB used  "), "{line}");
    assert!(!line.contains("unused"), "{line}");
}

/// Reads from outside the model can be the reason for a slow pass, so they take precedence over the
/// bars of the previous passes.
#[test]
fn reads_from_outside_the_model_are_never_cut_off() {
    for sharing in [1, 2, 3, 40] {
        for first in [1, 12_345_678] {
            let scene = Scene::new(models::olmoe(), 1 << 30).starting_at(first);
            let mut scene = scene.run(60, ONE_TOKEN);
            scene.other_bytes = 1010 << 20;
            scene.share_disk_reads(sharing);
            let row = &drawn(&scene)[2];
            assert!(row.contains(" 1010 MiB other data"), "{row}");
        }
    }
}

/// We only know how many lookups there were, not whether they were for different rows.
#[test]
fn embedding_lookups_are_counted_per_token() {
    let row = |scene: Scene| drawn(&scene)[21].clone();
    let of_a_prompt = row(scenes::prompt());
    assert!(of_a_prompt.contains("  512 rows used, "), "{of_a_prompt}");
    let of_a_token = row(scenes::low_memory());
    assert!(of_a_token.contains("  1 row used, "), "{of_a_token}");
}

/// The smallest window may only have room for one message, and that can be a different one. The
/// title always has room.
#[test]
fn lost_observations_are_shown_in_the_title_of_every_page() {
    let mut scene = scenes::losses();
    for paused in [false, true] {
        scene.paused = paused;
        for page in [Page::Map, Page::Passes, Page::Sources, Page::Help] {
            for (width, height) in [(80, 24), (120, 60)] {
                let mut settings = ViewSettings::default();
                settings.page = page;
                let title = &draw_rows(&scene, &mut settings, width, height)[0];
                assert!(title.ends_with(", DATA LOST"), "{page:?}: {title}");
            }
        }
    }
    scene.losses = [(Source::Disk, 0)].into();
    let rows = drawn(&scene).join("\n");
    assert!(!rows.contains("DATA LOST"), "{rows}");
}

/// A truncated message could be misleading, so a long reason is only shown on the sources page.
#[test]
fn long_reasons_are_moved_to_the_sources_page() {
    let mut scene = scenes::sources_missing();
    let (_, message) = status(&scene);
    assert_eq!(message, "Expert usage is unknown. Press s for details.");
    scene.experts_hidden = Some(Reason::Disabled);
    let (_, message) = status(&scene);
    assert_eq!(
        message,
        "Expert usage is unknown: disabled by --no-experts."
    );
}

/// Both sources usually fail for the same reason, which is then only mentioned once.
#[test]
fn every_model_page_explains_missing_ram_and_disk_numbers() {
    let root = || SourceState::Unavailable(Reason::NeedsRoot);
    let kernel = || SourceState::Unavailable(Reason::KernelLacks("cachestat".into()));
    let both = "RAM usage and disk reads are unknown: root is required.";
    let ram = "RAM usage is unknown: root is required.";
    let disk = "Disk reads are unknown: this kernel has no cachestat.";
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
            let mut settings = ViewSettings::default();
            settings.page = page;
            let rows = draw_rows(&scene, &mut settings, 100, 40);
            let about = rows.iter().map(|row| row.trim());
            let about: Vec<&str> = about.filter(|row| row.contains(" unknown: ")).collect();
            assert_eq!(about, expected, "{page:?}: {rows:#?}");
        }
    }
}

#[test]
fn missing_permissions_are_reported_while_waiting() {
    let mut scene = scenes::waiting();
    let missing = SourceState::Unavailable(Reason::NeedsRoot);
    scene.sources.insert(Source::Tensors, missing);
    let (_, message) = status(&scene);
    assert_eq!(message, "Tensor usage is unavailable: root is required.");
}

#[test]
fn unsupported_engine_is_explained_on_the_sources_page() {
    let scene = scenes::file_only();
    let mut settings = ViewSettings::default();
    settings.page = Page::Sources;
    let page = draw_rows(&scene, &mut settings, 120, 24).join("\n");
    let expected = "This engine is not supported (it has no symbols of ggml, llama.cpp's library).";
    assert!(page.contains(expected), "{page}");
}

/// If the passes of an engine can't be traced, the pages only show what is known without them. A
/// zero, "not used" or "no passes yet" would be wrong.
#[test]
fn untraceable_engine_is_not_shown_as_unused() {
    for (scene, first, rate) in [
        (
            scenes::file_only(),
            " passes      not traced ",
            "465 MiB/s, ",
        ),
        (
            scenes::accessed_bits(),
            " accessed    0.82 GiB 21 % in the last 0.25 s ",
            "0 in the last 60 s",
        ),
        (
            scenes::accessed_huge_pages(),
            " accessed    at least 0.29 GiB 7 % in the last 0.25 s ",
            "465 MiB/s, ",
        ),
    ] {
        check_pages_without_a_pass(&scene, first, rate);
    }
}

/// `first` and `rate` are the beginning of the first line and of the disk reads.
fn check_pages_without_a_pass(scene: &Scene, first: &str, rate: &str) {
    for page in [
        Page::Map,
        Page::Layer,
        Page::Tensor,
        Page::Passes,
        Page::Help,
    ] {
        // The options about passes have no effect.
        for (window, half_rows) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut settings = ViewSettings::default();
            (settings.page, settings.window, settings.half_rows) = (page, window, half_rows);
            (settings.selected_layer, settings.selected_tensor) = (Some(7), 9);
            let rows = draw_rows(scene, &mut settings, 100, 40);
            let text = rows.join("\n");
            for wrong in [
                "0 of 0",
                "blank: none",
                "in this pass",
                "not used",
                "used recently",
                "none yet",
                "o passes yet",
                "No token",
                "first pass",
            ] {
                assert!(!text.contains(wrong), "{wrong:?} on {page:?}: {text}");
            }
            if matches!(page, Page::Map | Page::Layer | Page::Tensor) {
                assert!(rows[1].starts_with(first), "{text}");
                // The two layers that were read in the last second, if any.
                assert!(
                    rows[2].starts_with(&format!(" from disk   {rate}")),
                    "{text}"
                );
                assert!(rows[2].contains(" in the last 60 s"), "{text}");
            }
        }
    }
}

/// With two layers per row, the brightness normally shows usage. Without a pass, every color on the
/// map must be explained by the legend.
#[test]
fn half_height_map_without_a_pass_only_has_colors_of_the_legend() {
    let mut settings = ViewSettings::default();
    settings.half_rows = true;
    let frame = scenes::file_only();
    let picture = draw(
        &frame.frame_data(),
        &mut settings,
        ColorSupport::Full,
        80,
        24,
    );
    let cells = picture.content.iter();
    let on_map: HashSet<Color> = cells
        .clone()
        .filter(|cell| cell.symbol() == "▀")
        .flat_map(|cell| [cell.fg, cell.bg])
        .collect();
    // The last row of the map and the legend.
    let explained: HashSet<Color> = cells
        .filter(|cell| cell.symbol() == "█")
        .map(|cell| cell.fg)
        .collect();
    assert_eq!(on_map.len(), 3);
    assert_eq!(on_map, explained);
}

/// Returns the messages below the map in a window that has room for all of them.
fn messages(scene: &Scene) -> Vec<String> {
    let rows = draw_rows(scene, &mut ViewSettings::default(), 100, 40);
    let below = rows.iter().skip_while(|row| !row.starts_with(" end"));
    let messages = below.skip(1).filter(|row| row.ends_with('.'));
    messages.map(|row| row.trim().to_owned()).collect()
}

#[test]
fn missing_and_unknown_accesses_are_explained() {
    let untraceable =
        "Passes can't be traced, only accesses to the model file. Press s for details.";
    let copy = "No access to 1.81 GiB has been seen so far. The engine may read a copy.";
    let mut scene = scenes::accessed_bits();
    assert_eq!(messages(&scene), [copy, untraceable]);
    // There is nothing to press in printed output.
    scene.printed = true;
    let printed = messages(&scene);
    assert_eq!(
        printed[1],
        "Passes can't be traced, only accesses to the model file."
    );

    // If tensortop has attached to an idle engine, there was no access to any tensor yet.
    let idle = scenes::accessed_nothing();
    assert_eq!(messages(&idle), [untraceable]);
    let rows = drawn(&idle);
    assert!(
        rows[1].starts_with(" accessed    0 in the last 0.25 s "),
        "{}",
        rows[1]
    );
    let first_layer = format!("   0 · ···· {}", "·".repeat(64));
    assert!(rows.contains(&first_layer), "{rows:#?}");

    assert_eq!(
        messages(&scenes::accessed_huge_pages()),
        [
            "Experts or tensors in the same page can't be told apart. Press s for details.",
            "The kernel evicts pages of the model, so accesses may be missing or unknown.",
            untraceable,
            "The disk read-ahead is 8 MiB. The default is 128 KiB.",
        ]
    );
}

/// With `--moe-cache-mib`, the engine keeps copies of some experts in GPU memory.
#[test]
fn expert_cache_is_explained() {
    let mut scene = scenes::experts_on_the_cpu();
    let without_cache = messages(&scene);
    scene.uses_expert_cache = true;
    let explanation = "Used experts that aren't in RAM can be in the engine's expert cache.";
    let expected = [vec![explanation.to_owned()], without_cache].concat();
    assert_eq!(messages(&scene), expected);
    let text = sources_text(&scene);
    let unknown = "It's unknown which ones are in its expert cache.";
    assert!(text.contains(unknown), "{text}");

    scene.experts_hidden = Some(Reason::ComputedOnGpu);
    let looked_up_by_gpu = [
        "The GPU looks up the experts in its cache, so their usage is unknown.",
        "Set LLAMA_MOE_CACHE_IN_GRAPH=0 to see it. This changes the speed.",
    ];
    assert_eq!(messages(&scene)[..2], looked_up_by_gpu);

    // The experts of some layers are in GPU memory, so the engine doesn't have to look them up.
    let mut scene = scenes::on_the_gpu();
    scene.uses_expert_cache = true;
    let computed_on_gpu = [
        "The GPU computes the experts, so their usage is unknown.",
        "Start the engine with --cpu-moe to see it. This changes the speed.",
    ];
    assert_eq!(messages(&scene)[..2], computed_on_gpu);
}

/// The model has 36 layers with 128 experts each, of which a token uses four. The cache has room for 40
/// experts of each layer. All other tensors of a layer are in GPU memory and have five cells.
#[test]
fn experts_found_in_the_expert_cache_are_counted() {
    let scene = scenes::expert_cache();
    let mut settings = ViewSettings::default();
    // In a window of this width, each expert has its own cell. With 16 colors, the brightness of a
    // color doesn't depend on the symbol.
    let (width, colors) = (160, ColorSupport::Ansi16);
    let buffer = draw(&scene.frame_data(), &mut settings, colors, width, 60);
    let text = rows(&buffer);
    let legend = "█ in GPU memory";
    let row = text.iter().position(|row| row.contains(legend)).unwrap();
    let (before, _) = text[row].split_once(legend).unwrap();
    let gpu = buffer.content[row * usize::from(width) + before.chars().count()].fg;
    let first = text.iter().position(|row| row.starts_with("   0 "));
    let layers = buffer
        .content
        .chunks(usize::from(width))
        .skip(first.unwrap());
    let layers: Vec<&[Cell]> = layers.take(36).collect();
    let count = |layers: &[&[Cell]], is_in_gpu: bool, symbols: &str| {
        let cells = layers.iter().flat_map(|row| &row[5..]);
        let cells = cells.filter(|cell| (cell.fg == gpu) == is_in_gpu);
        cells.filter(|cell| symbols.contains(cell.symbol())).count()
    };

    let hits = count(&layers, true, "█") - 36 * 5;
    let misses = count(&layers, false, "█●");
    assert!(hits > 0 && misses > 0);
    assert_eq!(hits + misses, 36 * 4);
    assert_eq!(count(&layers, true, "█▒·"), 36 * (5 + 40));
    let percent = (100.0 * hits as f64 / 144.0).round();
    let message = format!(
        "Expert cache: {hits} of 144 used experts were in it ({percent} %). It holds 17.7 GiB."
    );
    assert!(text.iter().any(|row| row.trim() == message), "{text:#?}");
    let text = sources_text(&scene);
    let known = "The contents of its expert cache are read before each lookup.";
    assert!(text.contains(known), "{text}");

    // The pages of a layer and of one of its tensors, which has a third of the bytes.
    let layer = (0..36).find(|layer| count(&layers[*layer..=*layer], false, "█●") == 1);
    settings.page = Page::Layer;
    settings.selected_layer = layer;
    settings.selected_tensor = 9;
    let text = draw_rows(&scene, &mut settings, 80, 24).join("\n");
    let message = "Expert cache: 3 of 4 used experts were in it, and 40 of all 128 (504 MiB).";
    assert!(text.contains(message), "{text}");
    settings.page = Page::Tensor;
    let text = draw_rows(&scene, &mut settings, 80, 24).join("\n");
    let row = "cached      168 MiB 31 % in the expert cache, with 3 of the 4 used experts";
    assert!(text.contains(row), "{text}");
}

/// Granite Switch has LoRA adapters, which are selected like experts.
#[test]
fn adapters_are_not_called_experts() {
    let mut scene = scenes::adapters();
    assert_eq!(messages(&scene), Vec::<String>::new());
    let text = sources_text(&scene);
    let adapters = "The model has no experts, but LoRA adapters.";
    assert!(text.contains(adapters), "{text}");
    for (reason, message) in [
        (
            Reason::ComputedOnGpu,
            "The GPU computes the adapters, so their usage is unknown.",
        ),
        (
            Reason::Disabled,
            "Adapter usage is unknown: disabled by --no-experts.",
        ),
    ] {
        scene.experts_hidden = Some(reason);
        assert_eq!(messages(&scene), [message]);
    }
}

/// Returns the words of the sources page.
fn sources_text(scene: &Scene) -> String {
    let mut settings = ViewSettings::default();
    settings.page = Page::Sources;
    let text = draw_rows(scene, &mut settings, 80, 40);
    let words: Vec<&str> = text.iter().flat_map(|row| row.split_whitespace()).collect();
    words.join(" ")
}

/// The sources page says how reliable the accessed bits are, or why they are missing.
#[test]
fn accessed_bits_are_described_on_the_sources_page() {
    let accuracy = "no access was reported wrongly, and 1 to 4 % were missed";
    let advice = "unless transparent huge pages are set to madvise or never";
    let text = sources_text(&scenes::accessed_bits());
    assert!(text.contains(accuracy) && !text.contains(advice), "{text}");
    let text = sources_text(&scenes::accessed_huge_pages());
    assert!(text.contains(accuracy) && text.contains(advice), "{text}");
    let mut traced = scenes::low_memory();
    let accessed = traced.sources.entry(Source::Accessed);
    accessed.insert_entry(SourceState::Working);
    let text = sources_text(&traced);
    assert!(
        text.contains("accessed yes Checked, but not shown"),
        "{text}"
    );

    let missing = Reason::KernelLacks("idle page tracking".into());
    let missing = SourceState::Unavailable(missing);
    let mut scene = scenes::file_only();
    scene.sources.insert(Source::Accessed, missing);
    let text = sources_text(&scene);
    assert!(
        text.contains("accessed no This kernel has no idle page tracking."),
        "{text}"
    );
    let message = "Accessed tensors are unknown: this kernel has no idle page tracking.";
    assert!(messages(&scene).iter().any(|line| line == message));
    assert_eq!(status(&scene).0, "FILE ONLY");
}

/// `tensortop record` prints these messages.
#[test]
fn recording_messages_say_what_is_missing() {
    let engine = SourceState::Unavailable(Reason::UnsupportedEngine("it has no symbols".into()));
    let kernel = SourceState::Unavailable(Reason::KernelLacks("idle page tracking".into()));
    let tensors = "Tensor usage is unavailable: this engine is not supported (it has no symbols).";
    let file = "which parts of the model file are in RAM and what is read from disk";
    let no_accesses = "Accessed tensors are unknown: this kernel has no idle page tracking.";
    for (tensor_state, access_state, expected) in [
        (SourceState::Working, SourceState::Off, vec![]),
        (SourceState::Working, SourceState::Working, vec![]),
        (
            SourceState::Working,
            kernel.clone(),
            vec![no_accesses.to_owned()],
        ),
        (
            engine.clone(),
            SourceState::Off,
            vec![format!(
                "{tensors} The recording will only show {file}. Use --accessed-bits to also record \
                 which tensors the engine accesses."
            )],
        ),
        (
            engine.clone(),
            SourceState::Working,
            vec![format!(
                "{tensors} The recording will show which tensors and experts the engine accesses, \
                 {file}."
            )],
        ),
        (
            engine,
            kernel,
            vec![
                format!("{tensors} The recording will only show {file}."),
                no_accesses.to_owned(),
            ],
        ),
    ] {
        let sources = [
            (Source::Tensors, tensor_state),
            (Source::Accessed, access_state),
        ];
        assert_eq!(recording_messages(&sources), expected);
    }
}

/// It's too late for a recording, and unnecessary if the passes can be traced.
#[test]
fn accessed_bits_option_is_only_mentioned_if_it_would_help() {
    let mut untraceable = scenes::file_only();
    let mut recorded = scenes::file_only();
    recorded.origin = Origin::Recording;
    let mut traced = scenes::low_memory();
    for scene in [&mut untraceable, &mut recorded, &mut traced] {
        scene.sources.insert(Source::Accessed, SourceState::Off);
    }
    let option = "--accessed-bits shows which tensors this engine accesses.";
    for (scene, more) in [(&untraceable, option), (&recorded, ""), (&traced, "")] {
        let expected = format!("accessed off Not enabled. {more} lost").replace("  ", " ");
        let text = sources_text(scene);
        assert!(text.contains(&expected), "{text}");
    }
}

/// Before the first pass of any engine, the disk reads are shown per second.
#[test]
fn disk_reads_are_shown_before_the_first_pass() {
    let mut scene = scenes::waiting().read_without_pass(9);
    scene.disk_uncertain = true;
    let rows = drawn(&scene);
    assert!(rows[0].ends_with("WAITING"), "{rows:#?}");
    assert!(rows[1].starts_with(" pass        none yet "), "{rows:#?}");
    assert!(rows[2].starts_with(" from disk   465 MiB/s, "), "{rows:#?}");
    assert!(rows[2].contains(" GiB in the last 9 s   "), "{rows:#?}");
    assert_eq!(rows[2].chars().filter(|bar| BARS.contains(*bar)).count(), 9);
    let mut settings = ViewSettings::default();
    let rows = draw_rows(&scene, &mut settings, 80, 40);
    for text in [
        "● read from disk  · in RAM  blank: not in RAM",
        "Some of these reads may be for other programs, or ZFS cache hits.",
    ] {
        assert!(rows.iter().any(|row| row.trim() == text), "{rows:#?}");
    }

    // As soon as there is a pass, it's shown instead. The symbol means something else then.
    let mut scene = scene.run(1, ONE_TOKEN);
    scene.disk_uncertain = false;
    let rows = draw_rows(&scene, &mut settings, 80, 40);
    assert!(rows[1].starts_with(" pass 40 "), "{rows:#?}");
    let legend = rows.iter().find(|row| row.contains("█ used")).unwrap();
    assert!(!legend.contains("read from disk"), "{legend}");
}

/// The engine runs a model whose file wasn't found. This can happen before any model was found, and
/// after one was unloaded.
#[test]
fn missing_model_file_is_not_reported_as_no_model() {
    let bad = Reason::BadFile("a.gguf: it ends early".into());
    for mut scene in [scenes::no_model(), scenes::no_passes(), scenes::unloaded()] {
        let unavailable = |reason| SourceState::Unavailable(reason);
        scene
            .sources
            .insert(Source::Tensors, unavailable(Reason::NoFile));
        let message = "The model file was not found. Pass its path with --model.";
        assert_eq!(status(&scene).1, message);
        scene
            .sources
            .insert(Source::Tensors, unavailable(bad.clone()));
        let message = "Tensor usage is unavailable. Press s for details.";
        assert_eq!(status(&scene).1, message);
        // For a recording, it's too late to pass --model.
        scene.origin = Origin::Recording;
        scene
            .sources
            .insert(Source::Tensors, unavailable(Reason::NoFile));
        let message = "Tensor usage is unavailable: the model file was not found.";
        assert_eq!(status(&scene).1, message);
    }
}

/// This window is large enough for all messages.
#[test]
fn messages_are_sorted_by_importance() {
    let mut scene = scenes::losses();
    scene.notes =
        vec!["The recording has stopped: no space left on device. The map continues.".into()];
    let rows = draw_rows(&scene, &mut ViewSettings::default(), 100, 40);
    let messages: Vec<&str> = rows[21..39]
        .iter()
        .map(|row| row.trim())
        .filter(|row| row.ends_with('.'))
        .collect();
    assert_eq!(
        messages,
        [
            "The recording has stopped: no space left on device. The map continues.",
            "13 events were lost. Press s for details.",
            "Some of these reads may be for other passes or programs, or ZFS cache hits.",
            "Model 1 of 2. Press m to switch.",
        ]
    );
}

#[test]
fn passes_of_another_context_are_mentioned() {
    for (passes, message) in [
        (0, None),
        (1, Some("1 pass of another llama.cpp context is not shown.")),
        (
            1_842,
            Some("1,842 passes of another llama.cpp context are not shown."),
        ),
    ] {
        let mut scene = scenes::low_memory();
        scene.passes_left_out = passes;
        for page in [Page::Map, Page::Passes] {
            let mut settings = ViewSettings::default();
            settings.page = page;
            let rows = draw_rows(&scene, &mut settings, 80, 40);
            let mut rows = rows.iter().map(|row| row.trim());
            let found = rows.find(|row| row.contains("context"));
            assert_eq!(found, message, "{page:?}");
        }
    }
}

/// The read-ahead setting of the disk affects how much is read that no pass uses. The sources page
/// always shows it. The map only does if it's not the default and the shown pass read something.
#[test]
fn unusual_read_ahead_setting_is_shown_below_the_map() {
    let explanation = "The disk read-ahead is 128 KiB, the default.";
    let far = "The disk read-ahead is 8 MiB. The default is 128 KiB.";
    let not = "The disk read-ahead is off. The default is 128 KiB.";
    let page_text = |scene: &Scene, page| {
        let mut settings = ViewSettings::default();
        settings.page = page;
        let text = draw_rows(scene, &mut settings, 100, 40);
        let words: Vec<&str> = text.iter().flat_map(|row| row.split_whitespace()).collect();
        words.join(" ")
    };
    for (bytes, message) in [(128 << 10, explanation), (8 << 20, far), (0, not)] {
        let mut scene = scenes::low_memory();
        scene.read_ahead_bytes = Some(bytes);
        let below = page_text(&scene, Page::Map).contains(message);
        assert_eq!(below, message != explanation, "{bytes}");
        assert!(
            page_text(&scene, Page::Sources).contains(message),
            "{bytes}"
        );
    }
    // Everything is in RAM, so nothing was read.
    let mut scene = scenes::repacked();
    scene.read_ahead_bytes = Some(8 << 20);
    assert!(!page_text(&scene, Page::Map).contains("read-ahead"));
    scene.read_ahead_bytes = None;
    assert!(!page_text(&scene, Page::Sources).contains("read-ahead"));
}

#[test]
fn notes_are_also_shown_on_pages_that_hide_the_map() {
    let mut next = scenes::paused();
    next.has_next = true;
    for (scene, note) in [
        (scenes::detached(), "Tracing has stopped"),
        (next, "Another engine is active. Press End to switch to it."),
    ] {
        for page in [Page::Map, Page::Passes, Page::Sources] {
            let mut settings = ViewSettings::default();
            settings.page = page;
            let text = draw_rows(&scene, &mut settings, 80, 24).join("\n");
            assert!(text.contains(note), "{page:?}: {text}");
        }
    }
}

/// After tracing has stopped, the state of the engine is unknown, unless it had already exited.
#[test]
fn engine_is_not_shown_as_live_or_idle_after_tracing_stopped() {
    for state in [
        EngineState::Waiting,
        EngineState::Live,
        EngineState::Working,
        EngineState::Idle,
        EngineState::Loading,
    ] {
        let mut scene = scenes::low_memory();
        scene.state(state, 1);
        scene.is_finished = true;
        assert_eq!(status(&scene).0, "DETACHED", "{state:?}");
    }
    let mut scene = scenes::exited();
    scene.is_finished = true;
    assert_eq!(status(&scene).0, "ENDED");
}

#[test]
fn unknown_values_are_not_shown_as_zero_or_blank() {
    let rows = drawn(&scenes::sources_missing());
    assert!(rows[1].ends_with("in RAM: unknown"), "{}", rows[1]);
    assert_eq!(rows[2], " from disk   unknown");
    assert!(rows[3].contains("need ≥ "), "{}", rows[3]);
    // The experts of the first layer are unknown. Its other tensors are always read completely.
    assert_eq!(rows[5], format!("   0 █ ████ {}", "?".repeat(64)));
    assert!(
        rows[21].ends_with("  1 row used, in RAM: unknown"),
        "{}",
        rows[21]
    );
}

#[test]
fn key_hints_only_list_usable_keys() {
    let keys = |scene: &Scene| drawn(scene)[23].clone();
    assert_eq!(keys(&scenes::no_model()), " s sources   ? help   q quit");
    assert!(!keys(&scenes::waiting()).contains("space"));
    assert!(!keys(&scenes::low_memory()).contains("next model"));
    assert!(keys(&scenes::losses()).contains("m next model"));
    assert!(keys(&scenes::paused()).contains("space resume"));
}

/// A truncated number would look like a different number.
#[test]
fn numbers_in_the_pass_line_are_never_truncated() {
    let prompt = PassParams {
        tokens: 131_072,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let helped = PassParams {
        tokens: 64,
        draft_passes: 63,
        ..ONE_TOKEN
    };
    for like in [ONE_TOKEN, prompt, helped] {
        for (is_hidden, layers_on_gpu) in [(false, 0), (false, 7), (true, 7), (true, 14)] {
            let model = models::olmoe();
            let on_gpu =
                |tensor: &tt_model::Tensor| tensor.layer.is_some_and(|layer| layer < layers_on_gpu);
            let on_gpu: Vec<_> = model
                .tensors()
                .filter(|(_, tensor)| on_gpu(tensor))
                .map(|(id, _)| id)
                .collect();
            let mut scene = Scene::new(model, 1 << 30)
                .starting_at(12_345_678)
                .with_location(Location::Gpu, &on_gpu);
            if is_hidden {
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
