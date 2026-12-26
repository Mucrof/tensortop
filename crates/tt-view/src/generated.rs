//! The model files of the generator, for tests that have to look inside of this crate.

use std::fs;
use std::sync::OnceLock;

use tt_fixtures::Made;
use tt_model::Model;

/// Every model that the generator knows, as it was written and as it was read.
pub(crate) fn models() -> &'static [(Made, Model)] {
    static MODELS: OnceLock<Vec<(Made, Model)>> = OnceLock::new();
    MODELS.get_or_init(|| {
        // Beside the program that runs the tests, so that it goes away with it.
        let directory = std::env::current_exe().unwrap().with_extension("models");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let made = tt_fixtures::models(&directory).unwrap();
        let open = |made: Made| {
            let model = tt_model::open(&made.files[0]).unwrap();
            (made, model)
        };
        made.into_iter().map(open).collect()
    })
}

pub(crate) fn model(label: &str) -> &'static Model {
    let found = models().iter().find(|(made, _)| made.label == label);
    found.map(|(_, model)| model).unwrap()
}
