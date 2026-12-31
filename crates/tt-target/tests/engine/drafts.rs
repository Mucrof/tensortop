//! An engine that drafts tokens with a second context, for a draft model or for a prediction head of
//! the main model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use tt_fixtures::{Routed, Server, draft_with_encoder, routed, routed_with_head};
use tt_model::{ExpertSet, Model, Piece, SetId};
use tt_session::{ModelId, Observation, Pass, Session, Usage, UsedExperts};

use crate::{build_library, engine, experts_in_layer, model, model_dir, start_with_library, trace};

/// Number of tokens that the engine drafts before each pass of the main model.
const DRAFTED: usize = 4;
/// The only tensor that the encoder of the draft model reads.
const ENCODER: &str = "fc.weight";

/// The models of an engine that drafts tokens.
struct Models {
    main: Routed,
    draft: Draft,
}

enum Draft {
    Model(Routed),
    /// A draft model with an encoder and without experts.
    WithEncoder(PathBuf),
    /// The prediction head of the main model.
    Head,
}

/// What a compute call of the engine has to do.
struct ExpectedPass {
    drafts: bool,
    /// Empty for the encoder of a draft model.
    tokens: Vec<u32>,
    outputs: usize,
}

impl Models {
    fn with_draft_model(test: &str) -> Models {
        Models {
            main: model(test),
            draft: Draft::Model(routed(&model_dir(test), 5).unwrap()),
        }
    }

    fn with_encoder(test: &str) -> Models {
        Models {
            main: model(test),
            draft: Draft::WithEncoder(draft_with_encoder(&model_dir(test)).unwrap()),
        }
    }

    fn with_head(test: &str) -> Models {
        Models {
            main: routed_with_head(&model_dir(test), 6).unwrap(),
            draft: Draft::Head,
        }
    }

    // ENGINE(llama.cpp b13710): common/speculative.cpp common_speculative_impl_draft_simple,
    // common_speculative_impl_draft_eagle3, common_speculative_impl_draft_mtp
    fn options(&self) -> Vec<&str> {
        let (kind, file) = match &self.draft {
            Draft::Model(draft) => ("draft-simple", Some(&draft.file)),
            Draft::WithEncoder(file) => ("draft-eagle3", Some(file)),
            Draft::Head => ("draft-mtp", None),
        };
        let mut options = vec!["--spec-draft-n-max", "4", "--spec-type", kind];
        options.extend(file.iter().flat_map(|file| ["-md", file.to_str().unwrap()]));
        options
    }

    /// Returns the passes for a prompt and this number of rounds. In each round, the second context
    /// drafts some tokens, and a pass of the main model checks them. All of them are right, because
    /// the draft predicts the same tokens as the main model. After every pass of the main model, the
    /// second context processes its tokens as well.
    fn expected_passes(&self, prompt: &[u32], rounds: usize) -> Vec<ExpectedPass> {
        let main = |tokens: &[u32], outputs| ExpectedPass {
            drafts: false,
            tokens: tokens.to_vec(),
            outputs,
        };
        let second = |tokens: &[u32], outputs| ExpectedPass {
            drafts: true,
            tokens: tokens.to_vec(),
            outputs,
        };
        let process = |tokens: &[u32]| match &self.draft {
            Draft::Model(_) => vec![second(tokens, 1)],
            // The decoder combines the encoder's result for each token with the token after it. It
            // always computes the logits of all tokens, so the graph doesn't show how many of them
            // the engine needs. Such a pass is reported with one output.
            Draft::WithEncoder(_) => vec![second(&[], 0), second(&tokens[1..], 1)],
            Draft::Head => vec![second(tokens, 0)],
        };
        let mut passes = vec![main(prompt, 1)];
        passes.extend(process(prompt));
        let mut token = *prompt.last().unwrap();
        for _ in 0..rounds {
            let next = |_| {
                token = self.main.next(token);
                token
            };
            let tokens: Vec<u32> = (0..=DRAFTED).map(next).collect();
            passes.extend(tokens[..DRAFTED].iter().map(|token| second(&[*token], 1)));
            passes.push(main(&tokens, tokens.len()));
            passes.extend(process(&tokens));
        }
        passes
    }

    /// Returns the experts that this pass uses in each layer that it computes. The last layer of a
    /// model is only computed for tokens with an output. But a prediction head needs the results of
    /// all tokens, and it computes all of them itself.
    fn expected_experts(&self, pass: &ExpectedPass) -> Vec<UsedExperts> {
        let tokens = &pass.tokens[..];
        let with_output = &tokens[tokens.len() - pass.outputs..];
        let (model, layers, in_last_layer) = match (&self.draft, pass.drafts) {
            (Draft::WithEncoder(_), true) => return Vec::new(),
            (Draft::Model(draft), true) => (draft, 0..draft.layers, with_output),
            (Draft::Head, true) => {
                let head = self.main.layers;
                (&self.main, head..head + 1, tokens)
            }
            (Draft::Head, false) => (&self.main, 0..self.main.layers, tokens),
            (_, false) => (&self.main, 0..self.main.layers, with_output),
        };
        let last = layers.end - 1;
        let tokens_in = |layer| if layer == last { in_last_layer } else { tokens };
        let experts = |layer| experts_in_layer(model, tokens_in(layer), layer);
        layers.map(experts).collect()
    }

    /// Returns whether this pass reads this tensor of its model.
    fn is_read(&self, pass: &ExpectedPass, tensor: &str) -> bool {
        let is_in_head = tensor.starts_with(&format!("blk.{}.", self.main.layers));
        match (&self.draft, pass.drafts) {
            (Draft::WithEncoder(_), true) => (tensor == ENCODER) == pass.tokens.is_empty(),
            (Draft::Head, false) => !is_in_head,
            // The head shares the output matrix of the model, but it only computes logits if a token
            // has an output.
            (Draft::Head, true) => is_in_head || tensor == "output.weight" && pass.outputs > 0,
            _ => true,
        }
    }
}

/// Lets the engine process a prompt and generate some tokens, and compares all passes with what it
/// must have done.
fn compare_with_expected_passes(models: &Models, server: &Server, on_gpu: bool) {
    const ROUNDS: usize = 6;
    let prompt = [3, 50, 101, 7];
    let traces = trace(server, vec![engine(server)], || {
        let tokens = 1 + ROUNDS * (DRAFTED + 1);
        assert!(server.complete(&prompt, tokens).unwrap());
    });
    let trace = &traces[0];
    let is_loss = |observation: &&Observation| {
        matches!(
            observation,
            Observation::Lost { .. } | Observation::SourceChanged { .. }
        )
    };
    assert_eq!(trace.work().iter().find(is_loss), None);

    let expected = models.expected_passes(&prompt, ROUNDS);
    let passes = trace.passes();
    let main = passes.first().unwrap().0;
    let found = passes.iter().map(|(graph, begin, _)| {
        let drafts = graph.scheduler != main.scheduler || graph.model != main.model;
        (drafts, begin.tokens as usize, begin.outputs as usize)
    });
    let found: Vec<_> = found.collect();
    let shape = |pass: &ExpectedPass| (pass.drafts, pass.tokens.len(), pass.outputs);
    let shapes: Vec<_> = expected.iter().map(shape).collect();
    assert_eq!(found, shapes);

    let tables = trace
        .all
        .iter()
        .filter_map(|observation| match observation {
            Observation::ModelFound { model, table, .. } => Some((*model, table.clone())),
            _ => None,
        });
    let tables: BTreeMap<ModelId, Model> = tables
        .map(|(id, table)| (id, Model::new(table).unwrap()))
        .collect();
    for (i, ((graph, _, end), expected)) in passes.iter().zip(&expected).enumerate() {
        let model = &tables[&graph.model];
        let name = |tensor| model.tensor(tensor).unwrap().name.as_str();
        let read: BTreeSet<&str> = graph.reads.iter().map(|read| name(read.tensor)).collect();
        let names = model.tensors().map(|(id, _)| name(id));
        let is_read = |name: &&str| models.is_read(expected, name);
        assert_eq!(read, names.filter(is_read).collect(), "pass {i}");
        match end {
            Some(end) => assert_eq!(end.experts, models.expected_experts(expected), "pass {i}"),
            // No token depends on the last draft pass, so the engine doesn't wait for the GPU.
            None => assert_eq!((on_gpu, i + 1), (true, passes.len())),
        }
    }

    // The session counts the drafts for the main model, and doesn't list their passes.
    let mut session = Session::new(64 << 20);
    for observation in &trace.all {
        session.observe(observation.clone()).unwrap();
    }
    let listed: Vec<&Pass> = session.passes(main.model).collect();
    let listed = &listed[listed.len() - 1 - ROUNDS..];
    let numbers = |pass: &&Pass| (pass.tokens as usize, pass.draft_passes as usize);
    let mut shapes = vec![(DRAFTED + 1, DRAFTED + 1); 1 + ROUNDS];
    shapes[0] = (prompt.len(), 1);
    assert_eq!(listed.iter().map(numbers).collect::<Vec<_>>(), shapes);

    let is_used = |pass: &Pass, piece| {
        let view = session.at_pass(pass.model, pass.number).unwrap();
        match view.usage(&[piece]) {
            Usage::Yes(_) => true,
            Usage::No => false,
            Usage::Unknown(reason) => panic!("{:?}, {piece:?}: {reason:?}", pass.number),
        }
    };
    match &models.draft {
        Draft::Model(_) => {}
        // The encoder isn't listed as a pass. It's a part of the next pass of the draft model.
        Draft::WithEncoder(_) => {
            let (encoder, first, _) = passes[1];
            let draft = &tables[&encoder.model];
            let (tensor, _) = draft.tensors().find(|(_, t)| t.name == ENCODER).unwrap();
            let listed = session.passes(encoder.model);
            let listed = listed.filter(|pass| pass.call > first.call);
            let found =
                listed.map(|pass| (pass.tokens as usize, is_used(pass, Piece::Tensor(tensor))));
            let drafts: Vec<&ExpectedPass> = expected.iter().filter(|pass| pass.drafts).collect();
            let with_previous = drafts.windows(2).filter(|pair| !pair[1].tokens.is_empty());
            let wanted =
                with_previous.map(|pair| (pair[1].tokens.len(), pair[0].tokens.is_empty()));
            assert_eq!(found.collect::<Vec<_>>(), wanted.collect::<Vec<_>>());
        }
        // The draft passes of a head are a part of the next pass of the main model. So that pass
        // uses the experts of the head.
        Draft::Head => {
            let head = models.main.layers;
            let sets = tables[&main.model].expert_sets();
            let is_in_head = |set: &ExpertSet| set.layer == Some(head);
            let set = sets.iter().position(is_in_head).unwrap();
            let expert = |expert| Piece::Expert {
                set: SetId(u32::try_from(set).unwrap()),
                expert,
            };
            let rounds = expected[1..].split_inclusive(|pass| !pass.drafts);
            for (pass, parts) in listed[1..].iter().zip(rounds) {
                let drafts = parts.iter().filter(|pass| pass.drafts);
                let tokens: Vec<u32> = drafts.flat_map(|pass| &pass.tokens).copied().collect();
                let wanted = experts_in_layer(&models.main, &tokens, head).experts;
                let experts = 0..sets[set].experts;
                let used: Vec<u32> = experts.filter(|e| is_used(pass, expert(*e))).collect();
                assert_eq!(used, wanted, "{:?}", pass.number);
            }
        }
    }
}

/// The engine builds a new graph for every second pass. With such small models, a pass would be over
/// before tensortop has read it.
const DELAY: (&str, &str) = ("DELAY_MS", "5");

#[test]
#[ignore = "needs root and the engine"]
fn root_passes_of_a_draft_model_are_reported() {
    let models = Models::with_draft_model("draft-model");
    let server = start_with_library(&models.main, &models.options(), DELAY);
    compare_with_expected_passes(&models, &server, false);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_passes_of_a_draft_model_with_an_encoder_are_reported() {
    let models = Models::with_encoder("draft-encoder");
    let server = start_with_library(&models.main, &models.options(), DELAY);
    compare_with_expected_passes(&models, &server, false);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_passes_of_a_prediction_head_are_reported() {
    let models = Models::with_head("draft-head");
    let server = start_with_library(&models.main, &models.options(), DELAY);
    compare_with_expected_passes(&models, &server, false);
}

#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_passes_of_a_draft_model_are_reported() {
    let models = Models::with_draft_model("gpu-draft-model");
    let mut options = models.options();
    options.extend(["--cpu-moe", "--spec-draft-cpu-moe"]);
    let server = Server::start_on_gpu(&models.main.file, &options, &[]).unwrap();
    compare_with_expected_passes(&models, &server, true);
}

#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_passes_of_a_draft_model_with_an_encoder_are_reported() {
    let models = Models::with_encoder("gpu-draft-encoder");
    let mut options = models.options();
    options.push("--cpu-moe");
    // The encoder only takes half a millisecond.
    let library = build_library(&models.main);
    let variables = [("LD_PRELOAD", library.to_str().unwrap()), DELAY];
    let server = Server::start_on_gpu(&models.main.file, &options, &variables).unwrap();
    compare_with_expected_passes(&models, &server, true);
}

#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_passes_of_a_prediction_head_are_reported() {
    let models = Models::with_head("gpu-draft-head");
    let mut options = models.options();
    options.push("--cpu-moe");
    let server = Server::start_on_gpu(&models.main.file, &options, &[]).unwrap();
    compare_with_expected_passes(&models, &server, true);
}
