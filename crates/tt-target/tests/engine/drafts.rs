//! An engine that drafts tokens with a second context, for a draft model or for a prediction head of
//! the main model.

use std::collections::{BTreeMap, BTreeSet};

use tt_fixtures::{Routed, Server, routed, routed_with_head};
use tt_model::{ExpertSet, Model, Piece, SetId};
use tt_session::{ModelId, Observation, Pass, Session, Usage, UsedExperts};

use crate::{engine, experts_in_layer, model, model_dir, start_with_library, trace};

/// Number of tokens that the engine drafts before each pass of the main model.
const DRAFTED: usize = 4;

/// The models of an engine that drafts tokens.
struct Models {
    main: Routed,
    /// `None` if the main model has a prediction head.
    draft: Option<Routed>,
}

/// What a compute call of the engine has to do.
struct ExpectedPass {
    drafts: bool,
    tokens: Vec<u32>,
    outputs: usize,
}

impl Models {
    fn with_draft_model(test: &str) -> Models {
        Models {
            main: model(test),
            draft: Some(routed(&model_dir(test), 5).unwrap()),
        }
    }

    fn with_head(test: &str) -> Models {
        Models {
            main: routed_with_head(&model_dir(test), 6).unwrap(),
            draft: None,
        }
    }

    // ENGINE(llama.cpp b13710): common/speculative.cpp common_speculative_impl_draft_simple,
    // common_speculative_impl_draft_mtp
    fn options(&self) -> Vec<&str> {
        let mut options = vec!["--spec-draft-n-max", "4", "--spec-type"];
        match &self.draft {
            Some(draft) => options.extend(["draft-simple", "-md", draft.file.to_str().unwrap()]),
            None => options.push("draft-mtp"),
        }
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
        let has_output = usize::from(self.draft.is_some());
        let mut passes = vec![main(prompt, 1), second(prompt, has_output)];
        let mut token = *prompt.last().unwrap();
        for _ in 0..rounds {
            let next = |_| {
                token = self.main.next(token);
                token
            };
            let tokens: Vec<u32> = (0..=DRAFTED).map(next).collect();
            passes.extend(tokens[..DRAFTED].iter().map(|token| second(&[*token], 1)));
            passes.push(main(&tokens, tokens.len()));
            passes.push(second(&tokens, has_output));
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
            (Some(draft), true) => (draft, 0..draft.layers, with_output),
            (Some(_), false) => (&self.main, 0..self.main.layers, with_output),
            (None, true) => {
                let head = self.main.layers;
                (&self.main, head..head + 1, tokens)
            }
            (None, false) => (&self.main, 0..self.main.layers, tokens),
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
            (Some(_), _) => true,
            (None, false) => !is_in_head,
            // The head shares the output matrix of the model, but it only computes logits if a token
            // has an output.
            (None, true) => is_in_head || tensor == "output.weight" && pass.outputs > 0,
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

    // The draft passes of a head are a part of the next pass of the main model. So that pass uses
    // the experts of the head.
    if models.draft.is_some() {
        return;
    }
    let head = models.main.layers;
    let sets = tables[&main.model].expert_sets();
    let is_in_head = |set: &ExpertSet| set.layer == Some(head);
    let set = sets.iter().position(is_in_head).unwrap();
    let used_experts = |pass: &Pass| -> Vec<u32> {
        let view = session.at_pass(main.model, pass.number).unwrap();
        let is_used = |expert: &u32| {
            let expert = Piece::Expert {
                set: SetId(u32::try_from(set).unwrap()),
                expert: *expert,
            };
            match view.usage(&[expert]) {
                Usage::Yes(_) => true,
                Usage::No => false,
                Usage::Unknown(reason) => panic!("{:?}, {expert:?}: {reason:?}", pass.number),
            }
        };
        (0..sets[set].experts).filter(is_used).collect()
    };
    let rounds = expected[1..].split_inclusive(|pass| !pass.drafts);
    for (pass, parts) in listed[1..].iter().zip(rounds) {
        let drafts = parts.iter().filter(|pass| pass.drafts);
        let tokens: Vec<u32> = drafts.flat_map(|pass| &pass.tokens).copied().collect();
        let wanted = experts_in_layer(&models.main, &tokens, head).experts;
        assert_eq!(used_experts(pass), wanted, "{:?}", pass.number);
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
fn root_gpu_passes_of_a_prediction_head_are_reported() {
    let models = Models::with_head("gpu-draft-head");
    let mut options = models.options();
    options.push("--cpu-moe");
    let server = Server::start_on_gpu(&models.main.file, &options, &[]).unwrap();
    compare_with_expected_passes(&models, &server, true);
}
