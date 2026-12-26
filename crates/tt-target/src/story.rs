//! Tells the session what the engine does, in the words of the model file: which tensors a pass
//! reads, where each of them is, and which experts it uses.

use std::{collections::HashMap, sync::Arc};

use tt_model::{Model, SetNo, TensorNo, TensorType};
use tt_session::{
    CallNo, ChosenExperts, ExpertProduct, Home, How, ListNo, ModelNo, Observation, PassBegan,
    PassEnded, Read, Reason, SchedulerNo, Source, SourceState, TableRows, Time, WorkList,
};

use crate::{
    calls::Message,
    files::{Files, OnDisk},
    list::{List, News, Weight, WeightNo},
    memory::{Address, Mappings, Process},
};

/// A list in the words of the model file.
#[derive(Clone)]
struct Told {
    list: ListNo,
    /// The weights that are read by row, with their names in the file.
    tables: Vec<(WeightNo, TensorNo)>,
    /// For each product of the engine's list, its place in the list that was told.
    products: Vec<Option<usize>>,
    n_products: usize,
}

/// What is known about one scheduler.
struct Scheduler {
    no: SchedulerNo,
    model: ModelNo,
    /// The place of the model among the files.
    on_disk: usize,
}

/// A call that was told and has not ended.
struct Running {
    list: Arc<List>,
    told: Told,
}

pub struct Story<T> {
    process: Process,
    files: Files,
    tell: T,
    /// When the session began, on the clock of the events.
    began_ns: u64,
    /// Every weight that a list has named, and where it is.
    weights: Vec<(Weight, Home)>,
    maps: Mappings,
    cache_bytes: Option<u64>,
    schedulers: HashMap<Address, Scheduler>,
    models: HashMap<usize, ModelNo>,
    next_scheduler: u32,
    next_model: u32,
    lists: Vec<WorkList>,
    /// The last list of each scheduler, so that it is translated only once.
    last: HashMap<Address, (Arc<List>, Option<Told>)>,
    running: HashMap<u64, Running>,
    /// A check has failed, and nothing about the tensors is believed any more.
    failed: bool,
}

impl<T: FnMut(Observation)> Story<T> {
    pub fn new(process: Process, files: Files, began_ns: u64, tell: T) -> Story<T> {
        Story {
            process,
            files,
            tell,
            began_ns,
            weights: Vec::new(),
            maps: Mappings::default(),
            cache_bytes: None,
            schedulers: HashMap::new(),
            models: HashMap::new(),
            next_scheduler: 1,
            next_model: 1,
            lists: Vec::new(),
            last: HashMap::new(),
            running: HashMap::new(),
            failed: false,
        }
    }

    pub fn tell(&mut self, observation: Observation) {
        (self.tell)(observation);
    }

    pub fn time(&self, at_ns: u64) -> Time {
        Time(at_ns.saturating_sub(self.began_ns))
    }

    /// Takes what the other thread says. `now_ns` is the time of it.
    pub fn take(&mut self, message: Message, now_ns: u64) {
        match message {
            // Whoever sets the probes sees to this one.
            Message::ReturnsTo(_) => {}
            Message::News(news) => self.news(news, now_ns),
            Message::Began {
                call,
                at_ns,
                scheduler,
                list,
            } => {
                if !self.failed {
                    self.began(call, at_ns, scheduler, list);
                }
            }
            Message::Ended {
                call,
                took_ns,
                experts,
            } => self.ended(call, took_ns, &experts),
            Message::Lost { count, at_ns } => {
                let (count, at) = (u64::from(count), self.time(at_ns));
                self.tell(Observation::Lost {
                    source: Source::Tensors,
                    count,
                    at,
                });
            }
        }
    }

    fn news(&mut self, news: News, now_ns: u64) {
        if news.forgotten {
            // The engine has thrown a model away, and what it has loaded since is not known yet.
            let at = self.time(now_ns);
            for (_, model) in std::mem::take(&mut self.models) {
                self.tell(Observation::ModelGone { model, at });
            }
            self.weights.clear();
            self.schedulers.clear();
            self.last.clear();
        }
        self.cache_bytes = news.cache_bytes.or(self.cache_bytes);
        if news.weights.is_empty() {
            return;
        }
        self.maps = self.process.mappings().unwrap_or_default();
        self.files.look(&self.maps);
        for weight in news.weights {
            let home = home(&weight, &self.maps, &self.files);
            self.weights.push((weight, home));
        }
    }

    fn began(&mut self, call: u64, at_ns: u64, scheduler: Address, list: Arc<List>) {
        // Not every call is a pass. One that moves the engine's memory of the text reads no weight,
        // and one without tokens is no step in a text.
        let (false, Some(tokens)) = (list.reads.is_empty(), list.tokens) else {
            return;
        };
        let at = self.time(at_ns);
        let known = self
            .last
            .get(&scheduler)
            .filter(|(last, _)| Arc::ptr_eq(last, &list));
        let told = match known {
            Some((_, told)) => told.clone(),
            None => {
                let told = self.translate(scheduler, &list, at);
                self.last.insert(scheduler, (list.clone(), told.clone()));
                told
            }
        };
        let Some(told) = told else {
            self.tell(Observation::Lost {
                source: Source::Tensors,
                count: 1,
                at,
            });
            return;
        };
        let outputs = list.outputs.unwrap_or(tokens).min(tokens);
        let (call_no, list_no) = (CallNo(call), told.list);
        self.tell(Observation::PassBegan(PassBegan {
            call: call_no,
            at,
            list: list_no,
            tokens,
            outputs,
        }));
        self.running.insert(call, Running { list, told });
    }

    fn ended(&mut self, call: u64, took_ns: u64, experts: &[ChosenExperts]) {
        let Some(run) = self.running.remove(&call) else {
            return;
        };
        // Whatever still seems to run began before this call on the same thread, or runs beside it.
        // It is kept as long as few do.
        if self.running.len() > 64 {
            self.running.clear();
        }
        let mut joined = vec![ChosenExperts::default(); run.told.n_products];
        for (chosen, place) in experts.iter().zip(&run.told.products) {
            if let Some(joined) = place.and_then(|place| joined.get_mut(place)) {
                joined.seen.extend(&chosen.seen);
                joined.seen.sort_unstable();
                joined.seen.dedup();
                joined.missing = joined.missing.take().or_else(|| chosen.missing.clone());
            }
        }
        let mut rows: Vec<TableRows> = Vec::new();
        for (weight, tensor) in &run.told.tables {
            let looked_up = run
                .list
                .rows
                .iter()
                .filter(|r| r.0 == *weight)
                .map(|r| r.1)
                .sum();
            match rows.iter_mut().find(|r| r.tensor == *tensor) {
                Some(known) => known.rows += looked_up,
                None => rows.push(TableRows {
                    tensor: *tensor,
                    rows: looked_up,
                }),
            }
        }
        let call = CallNo(call);
        self.tell(Observation::PassEnded(PassEnded {
            call,
            took_ns,
            experts: joined,
            rows,
            text: None,
        }));
    }

    /// Says a list in the words of the model file, and tells the session when it is a new one. None
    /// when no file fits, or when the file contradicts the list.
    fn translate(&mut self, scheduler: Address, list: &List, at: Time) -> Option<Told> {
        let (scheduler, model_no, on_disk) = self.scheduler(scheduler, list, at)?;
        let model = &self.files.found[on_disk].model;
        if let Some(name) = self.misplaced(list, &self.files.found[on_disk]) {
            self.failed = true;
            let why = Reason::UnknownLayout(format!("the place of {name}"));
            let (source, state) = (Source::Tensors, SourceState::Missing(why));
            self.tell(Observation::SourceChanged { source, state, at });
            return None;
        }

        let mut experts: Vec<(SetNo, ExpertProduct)> = Vec::new();
        let mut products = Vec::new();
        for product in &list.products {
            let tensor = model.find(&self.weights.get(product.weight.0)?.0.name);
            let set = tensor.and_then(|t| Some((t, model.tensor(t)?.expert_set?)));
            products.push(set.map(|(tensor, set)| {
                let known = experts.iter().position(|(other, _)| *other == set);
                known.unwrap_or_else(|| {
                    experts.push((
                        set,
                        ExpertProduct {
                            tensor,
                            used_per_token: product.used,
                        },
                    ));
                    experts.len() - 1
                })
            }));
        }
        let (mut reads, mut tables, mut matched) = (Vec::new(), Vec::new(), Vec::new());
        for (no, how) in &list.reads {
            let (weight, home) = self.weights.get(no.0)?;
            // The engine makes a few tensors itself, and nothing in the file belongs to them.
            let Some(tensor) = model.find(&weight.name) else {
                continue;
            };
            let of_known_set = |(set, _): &(SetNo, ExpertProduct)| {
                model
                    .tensor(tensor)
                    .is_some_and(|t| t.expert_set == Some(*set))
            };
            let how = match how {
                // Nobody knows where the slice of each expert begins.
                How::Experts if !experts.iter().any(of_known_set) => How::Whole,
                how => *how,
            };
            if how == How::Rows {
                tables.push((*no, tensor));
            }
            let read = Read {
                tensor,
                how,
                home: *home,
            };
            if !reads.contains(&read) {
                reads.push(read);
            }
            if is_same(weight, model, tensor) && !matched.contains(&tensor) {
                matched.push(tensor);
            }
        }
        let experts: Vec<ExpertProduct> = experts.into_iter().map(|(_, product)| product).collect();
        let n_products = experts.len();
        let mut new = WorkList {
            list: ListNo(0),
            model: model_no,
            scheduler,
            reads,
            experts,
            matched: u32::try_from(matched.len()).unwrap_or(u32::MAX),
            cache_bytes: self.cache_bytes,
        };
        // A list that comes again keeps its number.
        let same = |old: &&WorkList| {
            WorkList {
                list: old.list,
                ..new.clone()
            } == **old
        };
        let known = self.lists.iter().find(same).map(|old| old.list);
        let list = known.unwrap_or_else(|| {
            new.list = ListNo(u32::try_from(self.lists.len()).unwrap_or(u32::MAX - 1) + 1);
            self.lists.push(new.clone());
            (self.tell)(Observation::List(new.clone()));
            new.list
        });
        Some(Told {
            list,
            tables,
            products,
            n_products,
        })
    }

    /// The model that a scheduler computes. It is told when the first of its lists comes.
    fn scheduler(
        &mut self,
        at: Address,
        list: &List,
        time: Time,
    ) -> Option<(SchedulerNo, ModelNo, usize)> {
        if let Some(known) = self.schedulers.get(&at) {
            return Some((known.no, known.model, known.on_disk));
        }
        let on_disk = self.best_model(list)?;
        let model = self.models.get(&on_disk).copied().unwrap_or_else(|| {
            let model = ModelNo(self.next_model);
            self.next_model += 1;
            self.models.insert(on_disk, model);
            let table = self.files.found[on_disk].model.table().clone();
            (self.tell)(Observation::ModelLoaded {
                model,
                at: time,
                table,
            });
            model
        });
        let no = SchedulerNo(self.next_scheduler);
        self.next_scheduler += 1;
        self.schedulers.insert(at, Scheduler { no, model, on_disk });
        Some((no, model, on_disk))
    }

    /// The model in whose files most of these weights lie, and among equals the one that names most
    /// of them with the same type and size. A helper model has the same names as the main one.
    fn best_model(&self, list: &List) -> Option<usize> {
        let weights = || {
            list.reads
                .iter()
                .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0))
        };
        let score = |on_disk: &OnDisk| {
            let inside = |w: &&Weight| {
                self.maps
                    .at(w.data)
                    .is_some_and(|m| on_disk.file_at(m).is_some())
            };
            let model = &on_disk.model;
            let same = |w: &&Weight| model.find(&w.name).is_some_and(|t| is_same(w, model, t));
            (
                weights().filter(inside).count(),
                weights().filter(same).count(),
            )
        };
        let scores: Vec<(usize, usize)> = self.files.found.iter().map(score).collect();
        let best = scores.iter().max().filter(|best| **best != (0, 0))?;
        // The first of the best: the files stand in the order in which they were found.
        scores.iter().position(|score| score == best)
    }

    /// The first weight that lies in a file of the model, and not where the file has it.
    fn misplaced(&self, list: &List, on_disk: &OnDisk) -> Option<String> {
        let wrong = |weight: &&Weight| {
            let Some(mapping) = self.maps.at(weight.data) else {
                return false;
            };
            let Some(file) = on_disk.file_at(mapping) else {
                return false;
            };
            let tensor = on_disk
                .model
                .find(&weight.name)
                .and_then(|t| on_disk.model.tensor(t));
            !tensor.is_some_and(|t| {
                usize::try_from(t.range.file.0) == Ok(file)
                    && t.range.start == mapping.in_file(weight.data)
            })
        };
        let mut weights = list
            .reads
            .iter()
            .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0));
        weights.find(wrong).map(|weight| weight.name.clone())
    }
}

/// Whether the file has a tensor of the same type and size under this number.
fn is_same(weight: &Weight, model: &Model, tensor: TensorNo) -> bool {
    model
        .tensor(tensor)
        .is_some_and(|t| t.ty == TensorType(weight.ty) && t.range.len_bytes() == weight.size_bytes)
}

/// Decided by the address alone. The names of the engine's buffers are no guide.
fn home(weight: &Weight, maps: &Mappings, files: &Files) -> Home {
    match maps.at(weight.data) {
        Some(m)
            if files
                .found
                .iter()
                .any(|on_disk| on_disk.file_at(m).is_some()) =>
        {
            Home::File
        }
        Some(m) if m.file.is_none() && weight.converted => Home::Converted,
        Some(m) if m.file.is_none() => Home::Copied,
        _ => Home::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::{self, File},
        path::PathBuf,
    };

    use tt_fixtures::Made;

    use super::*;
    use crate::{list::Product, system::Mapped};

    /// A model that this process has mapped. It stands in the place of an engine.
    struct Loaded {
        made: Made,
        mapped: Mapped,
        dir: PathBuf,
    }

    impl Loaded {
        fn new(label: &str, test: &str) -> Loaded {
            let name = format!("tensortop-{}-{test}-{label}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            fs::create_dir_all(&dir).unwrap();
            let made = tt_fixtures::model(&dir, label).unwrap();
            let file = File::open(&made.files[0]).unwrap();
            let bytes = usize::try_from(file.metadata().unwrap().len()).unwrap();
            Loaded {
                made,
                mapped: Mapped::new(&file, bytes).unwrap(),
                dir,
            }
        }

        /// This tensor as the engine describes it when it computes with the bytes in the file.
        fn weight(&self, name: &str) -> Weight {
            let tensor = self.made.tensors.iter().find(|t| t.name == name).unwrap();
            Weight {
                name: name.to_owned(),
                ty: tensor.type_number,
                size_bytes: tensor.size_bytes,
                data: self.mapped.address().plus(tensor.offset_bytes),
                converted: false,
                experts: 0,
            }
        }
    }

    impl Drop for Loaded {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// What is told after these messages. The session begins at 1000 on the clock of the events.
    fn told(messages: Vec<Message>) -> Vec<Observation> {
        let (process, mut told) = (Process::own(), Vec::new());
        let files = Files::new(process, &[]).unwrap();
        let mut story = Story::new(process, files, 1000, |observation| told.push(observation));
        for message in messages {
            story.take(message, 1000);
        }
        drop(story);
        told
    }

    fn news(weights: Vec<Weight>) -> Message {
        Message::News(News {
            weights,
            ..News::default()
        })
    }

    /// A list that reads these weights whole, for one token.
    fn whole(weights: &[usize]) -> List {
        let reads = weights
            .iter()
            .map(|no| (WeightNo(*no), How::Whole))
            .collect();
        List {
            reads,
            tokens: Some(1),
            outputs: Some(1),
            ..List::default()
        }
    }

    fn began(call: u64, scheduler: u64, list: &List) -> Message {
        let list = Arc::new(list.clone());
        Message::Began {
            call,
            at_ns: 1000 + call,
            scheduler: Address(scheduler),
            list,
        }
    }

    fn lists(told: &[Observation]) -> Vec<WorkList> {
        let list = |o: &Observation| match o {
            Observation::List(list) => Some(list.clone()),
            _ => None,
        };
        told.iter().filter_map(list).collect()
    }

    /// The names of the models that were told, by the number of their tensors.
    fn models(told: &[Observation]) -> Vec<(ModelNo, usize)> {
        let model = |o: &Observation| match o {
            Observation::ModelLoaded { model, table, .. } => Some((*model, table.entries.len())),
            _ => None,
        };
        told.iter().filter_map(model).collect()
    }

    #[test]
    fn a_pass_is_told_in_the_words_of_the_file() {
        let loaded = Loaded::new("experts", "words");
        let (table, gate) = ("token_embd.weight", "blk.0.ffn_gate_exps.weight");
        let (up, query) = ("blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight");
        // Memory that belongs to no file.
        let memory = Box::new(0_u8);
        let data = Address(u64::try_from((&raw const *memory).addr()).unwrap());
        let own = Weight {
            name: "made by the engine".to_owned(),
            data,
            ..loaded.weight(query)
        };
        let weights = vec![
            loaded.weight(table),
            Weight {
                data,
                converted: true,
                ..loaded.weight(gate)
            },
            Weight {
                data,
                ..loaded.weight(query)
            },
            loaded.weight(up),
            own,
        ];
        let all = |weight, numbers| Product {
            numbers: Address(numbers),
            weight: WeightNo(weight),
            used: 3,
            experts: 8,
            tokens: 2,
        };
        let ways = [
            How::Rows,
            How::Experts,
            How::Whole,
            How::Experts,
            How::Whole,
        ];
        let list = List {
            reads: (0..).map(WeightNo).zip(ways).collect(),
            // The two stacks belong together, so they are one product for whoever looks at it.
            products: vec![all(1, 0x10), all(3, 0x20)],
            rows: vec![(WeightNo(0), 2)],
            tokens: Some(2),
            outputs: Some(1),
        };
        let chosen = |seen: &[u32]| ChosenExperts {
            seen: seen.to_vec(),
            missing: None,
        };
        let experts = vec![chosen(&[1, 4]), chosen(&[2, 4])];
        let told = told(vec![
            news(weights),
            began(7, 1, &list),
            Message::Ended {
                call: 7,
                took_ns: 300,
                experts,
            },
        ]);

        let model = Model::new(
            tt_model::open(&loaded.made.files[0])
                .unwrap()
                .table()
                .clone(),
        )
        .unwrap();
        let find = |name: &str| model.find(name).unwrap();
        let read = |name: &str, how, home| Read {
            tensor: find(name),
            how,
            home,
        };
        let expected = vec![
            Observation::ModelLoaded {
                model: ModelNo(1),
                at: Time(7),
                table: model.table().clone(),
            },
            Observation::List(WorkList {
                list: ListNo(1),
                model: ModelNo(1),
                scheduler: SchedulerNo(1),
                reads: vec![
                    read(table, How::Rows, Home::File),
                    read(gate, How::Experts, Home::Converted),
                    read(query, How::Whole, Home::Copied),
                    read(up, How::Experts, Home::File),
                ],
                experts: vec![ExpertProduct {
                    tensor: find(gate),
                    used_per_token: 3,
                }],
                matched: 4,
                cache_bytes: None,
            }),
            Observation::PassBegan(PassBegan {
                call: CallNo(7),
                at: Time(7),
                list: ListNo(1),
                tokens: 2,
                outputs: 1,
            }),
            Observation::PassEnded(PassEnded {
                call: CallNo(7),
                took_ns: 300,
                experts: vec![chosen(&[1, 2, 4])],
                rows: vec![TableRows {
                    tensor: find(table),
                    rows: 2,
                }],
                text: None,
            }),
        ];
        assert_eq!(told, expected);
    }

    /// A helper model has the same names as the model that it helps.
    #[test]
    fn the_file_that_holds_the_weights_decides_the_model() {
        let (small, large) = (
            Loaded::new("dense", "two"),
            Loaded::new("many-layers", "two"),
        );
        let name = "blk.1.attn_q.weight";
        let told = told(vec![
            news(vec![large.weight(name), small.weight(name)]),
            began(1, 1, &whole(&[0])),
            began(2, 2, &whole(&[1])),
        ]);
        let tensors = |loaded: &Loaded| loaded.made.tensors.len();
        let expected = [(ModelNo(1), tensors(&large)), (ModelNo(2), tensors(&small))];
        assert_eq!(models(&told), expected);
        let of: Vec<ModelNo> = lists(&told).iter().map(|list| list.model).collect();
        assert_eq!(of, [ModelNo(1), ModelNo(2)]);
    }

    #[test]
    fn a_weight_at_a_wrong_place_ends_the_source() {
        let loaded = Loaded::new("dense", "place");
        let good = loaded.weight("blk.0.attn_q.weight");
        let bad = Weight {
            data: good.data.plus(32),
            ..good.clone()
        };
        let told = told(vec![
            news(vec![good, bad]),
            began(1, 1, &whole(&[1])),
            began(2, 1, &whole(&[0])),
        ]);
        let why = Reason::UnknownLayout("the place of blk.0.attn_q.weight".to_owned());
        let state = SourceState::Missing(why);
        let changed = Observation::SourceChanged {
            source: Source::Tensors,
            state,
            at: Time(1),
        };
        assert!(told.contains(&changed));
        assert_eq!(lists(&told).len(), 0);
    }

    #[test]
    fn a_model_that_the_engine_has_thrown_away_is_gone() {
        let loaded = Loaded::new("dense", "gone");
        let weights = vec![loaded.weight("blk.0.attn_q.weight")];
        let again = News {
            forgotten: true,
            weights: weights.clone(),
            cache_bytes: None,
        };
        let told = told(vec![
            news(weights),
            began(1, 1, &whole(&[0])),
            Message::News(again),
            began(2, 1, &whole(&[0])),
        ]);
        let numbers: Vec<ModelNo> = models(&told).iter().map(|model| model.0).collect();
        assert_eq!(numbers, [ModelNo(1), ModelNo(2)]);
        assert!(told.contains(&Observation::ModelGone {
            model: ModelNo(1),
            at: Time(0)
        }));
    }

    #[test]
    fn a_list_that_comes_again_keeps_its_number() {
        let loaded = Loaded::new("dense", "again");
        let weights =
            ["blk.0.attn_q.weight", "blk.1.attn_q.weight"].map(|name| loaded.weight(name));
        let (one, both) = (whole(&[0]), whole(&[0, 1]));
        // A call without tokens and one without weights are no passes.
        let (no_text, no_weights) = (
            List {
                tokens: None,
                ..one.clone()
            },
            whole(&[]),
        );
        let calls = [&one, &both, &no_text, &no_weights, &one];
        let calls = (1..).zip(calls).map(|(call, list)| began(call, 1, list));
        let told = told([news(weights.to_vec())].into_iter().chain(calls).collect());
        assert_eq!(lists(&told).len(), 2);
        let used = |o: &Observation| {
            if let Observation::PassBegan(p) = o {
                Some(p.list.0)
            } else {
                None
            }
        };
        assert_eq!(
            told.iter().filter_map(used).collect::<Vec<u32>>(),
            [1, 2, 1]
        );
    }
}
