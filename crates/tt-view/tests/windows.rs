//! Draws all generated models in windows of many sizes.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod synthetic;

use std::path::Path;

use ratatui::buffer::Buffer;
use synthetic::{ONE_TOKEN, Scene, models, scenes};
use tt_fixtures::{GeneratedModel, MapPosition, Row};
use tt_model::{FileIndex, Model, ModelFile, PageSize, TableEntry, TensorTable, TensorType};
use tt_session::{ModelId, Observation, Session, Start, Time};
use tt_view::{ColorSupport, FileScreen, Key, Origin, Page, Screen, ViewSettings, draw};

/// Returns every model of the generator, together with the result of reading its file.
fn generated(test: &str) -> Vec<(GeneratedModel, Model)> {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    // Left over from an earlier run.
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let models = tt_fixtures::models(&directory).unwrap();
    let opened = models.into_iter().map(|generated| {
        let model = tt_model::open(&generated.files[0]).unwrap();
        (generated, model)
    });
    opened.collect()
}

fn rows(buffer: &Buffer) -> Vec<String> {
    let rows = buffer.content.chunks(usize::from(buffer.area.width));
    rows.map(|row| {
        row.iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
            .trim_end()
            .to_owned()
    })
    .collect()
}

/// Returns every page and mode that the user can select.
fn all_settings() -> Vec<(ViewSettings, ColorSupport)> {
    let mut variants = Vec::new();
    let pages = [
        Page::Map,
        Page::Layer,
        Page::Tensor,
        Page::Passes,
        Page::Sources,
        Page::Help,
    ];
    for page in pages {
        let mut settings = ViewSettings::default();
        settings.page = page;
        variants.push((settings, ColorSupport::None));
    }
    // With full colors, the help page explains one more key.
    let mut help = ViewSettings::default();
    help.page = Page::Help;
    variants.push((help, ColorSupport::Full));
    let mut text = ViewSettings::default();
    text.show_text = Some(true);
    variants.push((text, ColorSupport::Ansi16));
    let mut window = ViewSettings::default();
    window.window = true;
    variants.push((window.clone(), ColorSupport::Ansi16));
    for (mut settings, colors) in [
        (window, ColorSupport::Full),
        (ViewSettings::default(), ColorSupport::Ansi256),
    ] {
        settings.half_rows = true;
        variants.push((settings, colors));
    }
    variants
}

/// Checks for `#`, which is drawn where two texts would overlap.
fn assert_no_overlap(context: &str, rows: &[String]) {
    let covered = rows.iter().any(|row| row.contains('#'));
    assert!(!covered, "{context}: {rows:#?}");
}

fn check(context: &str, rows: &[String], (width, height): (u16, u16)) {
    assert_no_overlap(context, rows);
    if width < 80 || height < 24 {
        let text = format!("The window is too small ({width}x{height}). The map needs 80x24.");
        let all = rows.join(" ");
        // A narrow window only shows the beginning.
        let first = text.split(' ').next().unwrap();
        let first = &first[..first.len().min(width.into())];
        assert!(all.trim_start().starts_with(first), "{context}: {all}");
        if width >= 60 {
            assert_eq!(rows[0], text, "{context}");
        }
    } else {
        assert!(rows[0].starts_with(" tensortop"), "{context}: {}", rows[0]);
        let last = rows.last().unwrap();
        assert!(last.ends_with("q quit"), "{context}: {last}");
    }
}

#[test]
fn every_window_size_shows_the_map_or_a_size_message() {
    let too_small = [1, 2, 7, 60, 79].map(|width| [1, 23, 100].map(|height| (width, height)));
    let too_low = [(80, 1), (300, 23)];
    let large = [(80, 24), (81, 25), (120, 100), (300, 24), (300, 100)];
    let sizes = [too_small.as_flattened(), &too_low, &large].concat();
    for (generated, model) in generated("sizes") {
        let scene = Scene::new(model, 1 << 20).with_text().run(2, ONE_TOKEN);
        let mut file = FileScreen::new(ColorSupport::None);
        for (width, height) in sizes.iter().copied() {
            let context = format!("{} at {width} by {height}", generated.label);
            for (mut settings, colors) in all_settings() {
                // The user scrolled to the end and then made the window larger.
                settings.first_layer = 1000;
                settings.selected_layer = Some(1000);
                settings.selected_tensor = 1000;
                let previous = draw(&scene.frame_data(), &mut settings, colors, width, height);
                assert_eq!((previous.area.width, previous.area.height), (width, height));
                check(&context, &rows(&previous), (width, height));
            }
            for key in [Key::Enter, Key::Enter, Key::Escape, Key::Escape] {
                check(
                    &context,
                    &rows(&file.draw_frame(&scene.model, width, height)),
                    (width, height),
                );
                file.handle_key(key, &scene.model);
            }
        }
        file.handle_key(Key::Character('?'), &scene.model);
        for (width, height) in sizes.iter().copied() {
            check(
                "help",
                &rows(&file.draw_frame(&scene.model, width, height)),
                (width, height),
            );
        }
    }
}

/// Some generated models only have experts in a single layer.
#[test]
fn number_of_layers_with_experts_is_worded_correctly() {
    let mut single = 0;
    for (generated, model) in generated("one_token") {
        let mut screen = FileScreen::new(ColorSupport::None);
        let head = rows(&screen.draw_frame(&model, 120, 40))[1..3].join(" ");
        assert!(!head.contains(" 1 layers"), "{}: {head}", generated.label);
        single += usize::from(head.contains(" experts in one layer"));
    }
    assert!(single > 0);
}

/// Each layer of Granite Switch has LoRA adapters, of which a token uses one.
#[test]
fn pages_about_a_file_describe_stacked_adapters() {
    let models = generated("adapters");
    let mut models = models.iter();
    let found = models.find(|(generated, _)| generated.label == "stacked-adapters");
    let (_, model) = found.unwrap();
    let mut screen = FileScreen::new(ColorSupport::None);
    let mut drawn_after = |keys: &[Key]| {
        for key in keys {
            screen.handle_key(*key, model);
        }
        rows(&screen.draw_frame(model, 80, 40)).join("\n")
    };
    let map = drawn_after(&[]);
    assert!(map.contains("1 of 3 adapter slots in each layer"), "{map}");
    let help = drawn_after(&[Key::Character('?')]);
    assert!(help.contains("LoRA adapter slots, 0 is for none"), "{help}");
    drawn_after(&[Key::Character('?'), Key::Enter]);
    // The last tensor of the layer contains adapters.
    let tensor = drawn_after(&[&[Key::Down; 20][..], &[Key::Enter]].concat());
    assert!(tensor.contains("ffn_down.lora_b"), "{tensor}");
    assert!(tensor.contains("slots       3, 1 KiB each"), "{tensor}");
}

/// Returns a model with one layer, followed by MTP layers and a projector for images. A pass only
/// uses the first layer. Each tensor has 4 KiB.
fn with_skipped_tensors(mtp_layers: u32, projector_tensors: u32) -> Model {
    let mut names = vec!["blk.0.attn_q.weight".to_owned()];
    names.extend((1..=mtp_layers).map(|layer| format!("blk.{layer}.nextn.enorm.weight")));
    names.extend((0..projector_tensors).map(|number| format!("mm.{number}.weight")));
    let file = ModelFile {
        name: "skipped.gguf".to_owned(),
        size_bytes: 4096 * u64::try_from(names.len()).unwrap(),
        model_start: 0,
    };
    let entries = names
        .into_iter()
        .zip(0..)
        .map(|(name, position)| TableEntry {
            name,
            ty: TensorType(0),
            shape: vec![1024],
            file: FileIndex(0),
            offset_bytes: position * 4096,
            size_bytes: 4096,
        });
    Model::new(TensorTable {
        name: "Skipped".to_owned(),
        architecture: "llama".to_owned(),
        files: vec![file],
        entries: entries.collect(),
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
    })
    .unwrap()
}

/// An encoder for images can have hundreds of tensors, so only a few are listed by name.
#[test]
fn skipped_tensors_are_summarized() {
    let start = "By default, a pass does not use";
    for (mtp_layers, projector_tensors, skipped, size) in [
        (0, 0, "", ""),
        (1, 0, "layer 1", "4 KiB"),
        (2, 0, "layers 1 and 2", "8 KiB"),
        (0, 3, "mm.0, mm.1 and mm.2", "12 KiB"),
        (0, 5, "mm.0 and 4 other tensors", "20 KiB"),
        (1, 5, "layer 1, mm.0 and 4 other tensors", "24 KiB"),
    ] {
        let model = with_skipped_tensors(mtp_layers, projector_tensors);
        let drawn = rows(&FileScreen::new(ColorSupport::None).draw_full(&model, 120));
        let messages: Vec<&str> = drawn.iter().map(|row| row.trim()).collect();
        let message = messages.iter().find(|row| row.starts_with(start));
        let expected = format!("{start} {skipped} ({size} of the file).");
        let expected = (!skipped.is_empty()).then_some(expected);
        assert_eq!(message.map(|row| (*row).to_owned()), expected);
    }
}

/// The smallest window has the least space, and each scene shows different messages.
#[test]
fn texts_do_not_overlap_in_the_smallest_window() {
    // Two passes share their disk reads, and the file is cached in addition to the copies. That
    // makes for a very long line.
    let mut zero = scenes::repacked();
    zero.share_disk_reads(2);
    for scene in scenes::ALL.iter().map(|scene| scene()).chain([zero]) {
        for (mut settings, colors) in all_settings() {
            for selected in [None, Some(1)] {
                settings.selected_layer = selected;
                let drawn = rows(&draw(&scene.frame_data(), &mut settings, colors, 80, 24));
                assert_no_overlap("the smallest window", &drawn);
            }
        }
    }
}

/// The types of ik_llama.cpp's repacked tensors have the longest names.
#[test]
fn long_type_name_does_not_cover_the_size() {
    let mut table = with_skipped_tensors(0, 0).table().clone();
    let size_bytes = 256 << 20;
    table.files[0].size_bytes = size_bytes;
    table.entries[0].size_bytes = size_bytes;
    table.entries[0].ty = TensorType(218);
    let model = Model::new(table).unwrap();
    let mut screen = FileScreen::new(ColorSupport::None);
    let mut drawn_after = |key| {
        screen.handle_key(key, &model);
        rows(&screen.draw_frame(&model, 80, 24)).join("\n")
    };
    let layer = drawn_after(Key::Enter);
    assert!(layer.contains("  IQ3_XXS… 256 MiB  "), "{layer}");
    let tensor = drawn_after(Key::Enter);
    assert!(tensor.contains("IQ3_XXS_R4"), "{tensor}");
}

/// The help page has a fixed layout, so each text has to fit into its half of the page.
#[test]
fn help_texts_are_complete() {
    let mut settings = ViewSettings::default();
    settings.page = Page::Help;
    let scene = scenes::low_memory();
    for colors in [ColorSupport::None, ColorSupport::Ansi16, ColorSupport::Full] {
        let mut page = |width| rows(&draw(&scene.frame_data(), &mut settings, colors, width, 24));
        let small = page(80);
        assert_eq!(small, page(200));
        let lists = small.iter().skip(1);
        for row in lists.take_while(|row| !row.starts_with(" used ")) {
            assert_eq!(row.chars().nth(42).unwrap_or(' '), ' ', "{row}");
        }
    }
}

/// Returns the layer numbers at the left edge of the map. `>` marks the selected one.
fn layers(rows: &[String]) -> Vec<u32> {
    let numbers = rows.iter().filter_map(|row| {
        let number = row.get(..4)?;
        number
            .strip_prefix('>')
            .unwrap_or(number)
            .trim()
            .parse()
            .ok()
    });
    numbers.collect()
}

/// Returns the label of the selected row.
fn selected_row(rows: &[String]) -> Option<String> {
    let selected = rows.iter().find_map(|row| row.strip_prefix('>'))?;
    selected.split_whitespace().next().map(str::to_owned)
}

/// Forty layers don't fit into a small window.
#[test]
fn map_scrolls_with_the_selected_layer() {
    let (_, model) = generated("forty")
        .into_iter()
        .find(|(generated, _)| generated.label == "many-layers")
        .unwrap();
    let mut screen = FileScreen::new(ColorSupport::None);
    let mut drawn = |key: Option<Key>| {
        if let Some(key) = key {
            screen.handle_key(key, &model);
        }
        rows(&screen.draw_frame(&model, 80, 24))
    };
    let at_first = drawn(None);
    assert_eq!(selected_row(&at_first), None);
    let in_window = u32::try_from(layers(&at_first).len()).unwrap();
    assert!((5..30).contains(&in_window), "{at_first:#?}");
    for layer in 0..40_u32 {
        let rows = drawn(Some(Key::Down));
        assert_eq!(selected_row(&rows), Some(layer.to_string()));
        let first = (layer + 1).saturating_sub(in_window);
        assert_eq!(
            layers(&rows),
            (first..first + in_window).collect::<Vec<_>>()
        );
    }
    // The last row is for tensors that don't belong to a layer. It can't be left with the down key.
    for _ in 0..3 {
        assert_eq!(
            selected_row(&drawn(Some(Key::Down))),
            Some("end".to_owned())
        );
    }
    for layer in (0..40).rev() {
        let rows = drawn(Some(Key::Up));
        assert_eq!(selected_row(&rows), Some(layer.to_string()));
        assert_eq!(layers(&rows)[0], layer.min(40 - in_window));
    }
    assert_eq!(selected_row(&drawn(Some(Key::Escape))), None);
}

#[test]
fn cells_represent_several_experts_in_a_narrow_window() {
    let (_, model) = generated("many")
        .into_iter()
        .find(|(generated, _)| generated.label == "many-experts")
        .unwrap();
    let scene = Scene::new(model, 1 << 30).run(2, ONE_TOKEN);
    let text = |width| {
        rows(&draw(
            &scene.frame_data(),
            &mut ViewSettings::default(),
            ColorSupport::None,
            width,
            30,
        ))
    };
    let narrow = text(80);
    assert!(narrow[4].ends_with(" 129"), "{}", narrow[4]);
    assert!(narrow.contains(&" Each cell represents 2 experts.".to_owned()));
    let wide = text(200);
    assert!(wide[4].ends_with(" 129"), "{}", wide[4]);
    assert!(!wide.join("\n").contains("Each cell represents"));
}

/// Creates a session with this model, but without any passes.
fn session_with(model: &Model) -> Session {
    let start = Start {
        version: "0".to_owned(),
        date: None,
        is_synthetic: true,
        page: PageSize::new(4096).unwrap(),
        machine: None,
        target: None,
        engine: None,
        sources: Vec::new(),
    };
    let observation = Observation::ModelFound {
        model: ModelId(1),
        at: Time(0),
        table: model.table().clone(),
        read_ahead_bytes: None,
    };
    let mut session = Session::new(1 << 20);
    session.observe(Observation::Start(start)).unwrap();
    session.observe(observation).unwrap();
    session
}

/// A printed map isn't limited to a window, so it has all layers and no line with keys.
#[test]
fn printed_map_has_a_row_for_every_layer() {
    for (generated, model) in generated("printed") {
        let of_the_file = rows(&FileScreen::new(ColorSupport::None).draw_full(&model, 80));
        let mut screen = Screen::new(ColorSupport::None, Origin::Recording);
        let of_the_session = rows(&screen.draw_full(&session_with(&model), 80));
        let mut written: Vec<u32> = generated
            .tensors
            .iter()
            .filter_map(|tensor| match tensor.row {
                Row::Layer(number) => Some(number),
                Row::NonLayer => None,
            })
            .collect();
        written.sort_unstable();
        written.dedup();
        for rows in [&of_the_file, &of_the_session] {
            assert_eq!(layers(rows), written, "{}: {rows:#?}", generated.label);
            assert!(!rows.join("\n").contains("quit"), "{}", generated.label);
        }
        assert_ne!(of_the_session.last().unwrap(), "", "{}", generated.label);
        let has_table = generated
            .tensors
            .iter()
            .any(|tensor| tensor.position == MapPosition::Table);
        assert_eq!(
            of_the_file.iter().any(|row| row.contains("token_embd")),
            has_table,
            "{}",
            generated.label
        );
    }
}

#[test]
fn example_models_have_the_size_of_the_real_ones() {
    let gib = |model: Model| model.size_bytes() >> 30;
    assert_eq!(
        [
            models::olmoe(),
            models::dense(),
            models::gpt_oss(),
            models::deepseek()
        ]
        .map(gib),
        [3, 4, 58, 379]
    );
}
