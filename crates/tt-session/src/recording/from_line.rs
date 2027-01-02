//! Parses one line of a recording into an observation.
//!
//! This only checks the format: all required keys must be present, and numbers must fit their
//! types. The session checks whether an observation is consistent with the ones before it.

use tt_model::{
    FileIndex, ModelFile, PageRange, PageSize, TableEntry, TensorId, TensorTable, TensorType,
};

use super::json::Json;
use super::to_line::{source_word, unchecked_word};
use super::{LineError, VERSION};
use crate::{
    Access, AccessedWindow, CallId, ComputeGraph, ContextId, CopyRange, DiskInterval, EngineInfo,
    ExpertMask, ExpertSelection, FoundLocations, GraphId, Location, Machine, ModelId, Observation,
    PageRun, PassBegan, PassEnded, PieceList, ProcessCounters, RamSnapshot, Read, Reason, Source,
    SourceState, Start, TableBytes, TableRows, TableTraffic, Target, Time, UncheckedReason,
    UsedExperts,
};

type Result<T> = std::result::Result<T, LineError>;

/// Parses one line. Returns `Ok(None)` if this version doesn't know that kind of line.
pub fn from_line(line: &str) -> Result<Option<Observation>> {
    let mut json = Json::new(line);
    let kind = json.first_key()?;
    let observation = match &*kind {
        "tensortop" => read_start(&mut json).map(Observation::Start),
        "model" => read_model(&mut json),
        "model_loading" | "model_loaded" | "model_gone" => read_load_state(&mut json, &kind),
        "list" => read_graph(&mut json).map(Observation::Graph),
        "placed" => read_found_locations(&mut json).map(Observation::LocationsFound),
        "ram" => read_ram_snapshot(&mut json).map(Observation::Ram),
        "begin" => read_begin(&mut json).map(Observation::PassBegan),
        "pass" => read_end(&mut json).map(Observation::PassEnded),
        "disk" => read_interval(&mut json).map(Observation::Disk),
        "accessed" => read_accessed_window(&mut json).map(Observation::Accessed),
        "alive" => read_counters(&mut json).map(Observation::Counters),
        "lost" => read_lost(&mut json),
        "source" => read_source_change(&mut json),
        "ended" => read_target_exited(&mut json),
        _ => {
            json.skip()?;
            json.end()?;
            return Ok(None);
        }
    }?;
    json.end()?;
    Ok(Some(observation))
}

/// Returns the value of a required key, or an error if the key is missing.
fn need<T>(value: Option<T>, key: &str) -> Result<T> {
    value.ok_or_else(|| LineError(format!("the key \"{key}\" is missing")))
}

fn read_start(json: &mut Json) -> Result<Start> {
    let (mut version, mut date, mut is_synthetic, mut page) = (None, None, false, None);
    let (mut machine, mut target, mut engine, mut sources) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "tensortop" => {
                let form = json.number()?;
                // The same keys and words may have a different meaning in a later version.
                if !(1..=VERSION).contains(&form) {
                    return Err(LineError(format!(
                        "the recording has format version {form}, but only versions 1 to {VERSION} are supported"
                    )));
                }
            }
            "version" => version = Some(json.string()?.into_owned()),
            "date" => date = Some(json.string()?.into_owned()),
            "made_up" => is_synthetic = json.boolean()?,
            "page" => {
                let bytes = json.number()?;
                let size = PageSize::new(bytes).ok_or_else(|| {
                    LineError(format!(
                        "invalid page size: {bytes} bytes"
                    ))
                });
                page = Some(size?);
            }
            "machine" => machine = Some(read_machine(json)?),
            "target" => target = Some(read_target(json)?),
            "engine" => engine = Some(read_engine(json)?),
            "sources" => sources = Some(read_sources(json)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Start {
        version: need(version, "version")?,
        date,
        is_synthetic,
        page: need(page, "page")?,
        machine,
        target,
        engine,
        sources: need(sources, "sources")?,
    })
}

fn read_machine(json: &mut Json) -> Result<Machine> {
    let (mut kernel, mut processor, mut memory, mut gpu) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "kernel" => kernel = Some(json.string()?.into_owned()),
            "processor" => processor = Some(json.string()?.into_owned()),
            "memory" => memory = Some(json.number()?),
            "gpu" => gpu = Some(json.number()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Machine {
        kernel: need(kernel, "kernel")?,
        processor: need(processor, "processor")?,
        memory_bytes: need(memory, "memory")?,
        gpu_bytes: need(gpu, "gpu")?,
    })
}

fn read_target(json: &mut Json) -> Result<Target> {
    let (mut program, mut pid) = (None, None);
    json.object(|json, key| {
        match key {
            "program" => program = Some(json.string()?.into_owned()),
            "pid" => pid = Some(json.small()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Target {
        program: need(program, "program")?,
        pid: need(pid, "pid")?,
    })
}

fn read_engine(json: &mut Json) -> Result<EngineInfo> {
    let (mut name, mut version, mut options) = (None, None, None);
    json.object(|json, key| {
        match key {
            "name" => name = Some(json.string()?.into_owned()),
            "version" => version = Some(json.string()?.into_owned()),
            "options" => options = Some(json.list(read_option)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(EngineInfo {
        name: need(name, "name")?,
        version: need(version, "version")?,
        options: need(options, "options")?,
    })
}

/// Reads the name of an option, with or without a value.
fn read_option(json: &mut Json) -> Result<(String, Option<String>)> {
    let before = *json;
    let mut words = json
        .list(|json| Ok(json.string()?.into_owned()))?
        .into_iter();
    match (words.next(), words.next(), words.next()) {
        (Some(name), value, None) => Ok((name, value)),
        _ => Err(before.error("expected an option")),
    }
}

fn read_sources(json: &mut Json) -> Result<Vec<(Source, SourceState)>> {
    let mut sources = Vec::new();
    json.object(|json, key| {
        // Skip sources that a later version has added.
        match source_named(key) {
            Some(source) => sources.push((source, read_state(json)?)),
            None => json.skip()?,
        }
        Ok(())
    })?;
    Ok(sources)
}

fn read_model(json: &mut Json) -> Result<Observation> {
    let (mut model, mut at, mut name, mut architecture) = (None, None, None, None);
    let (mut experts_used, mut value_experts_used) = (None, None);
    let (mut files, mut entries, mut read_ahead_bytes) = (None, None, None);
    json.object(|json, key| {
        match key {
            "model" => model = Some(ModelId(json.small()?)),
            "at" => at = Some(Time(json.number()?)),
            "read_ahead" => read_ahead_bytes = Some(json.number()?),
            "name" => name = Some(json.string()?.into_owned()),
            "architecture" => architecture = Some(json.string()?.into_owned()),
            "experts_used" => experts_used = Some(json.list(Json::small)?),
            "value_experts_used" => value_experts_used = Some(json.list(Json::small)?),
            "files" => files = Some(json.list(read_file)?),
            "tensors" => entries = Some(json.list(read_tensor)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Observation::ModelFound {
        model: need(model, "model")?,
        at: need(at, "at")?,
        table: TensorTable {
            name: need(name, "name")?,
            architecture: need(architecture, "architecture")?,
            files: need(files, "files")?,
            entries: need(entries, "tensors")?,
            experts_used: need(experts_used, "experts_used")?,
            value_experts_used: need(value_experts_used, "value_experts_used")?,
        },
        read_ahead_bytes,
    })
}

fn read_file(json: &mut Json) -> Result<ModelFile> {
    json.open()?;
    let name = json.string()?.into_owned();
    json.comma()?;
    let size_bytes = json.number()?;
    let model_start = if json.begins_with(b',') {
        json.comma()?;
        json.number()?
    } else {
        0
    };
    json.close()?;
    Ok(ModelFile {
        name,
        size_bytes,
        model_start,
    })
}

fn read_tensor(json: &mut Json) -> Result<TableEntry> {
    json.open()?;
    let name = json.string()?.into_owned();
    json.comma()?;
    let ty = TensorType(json.small()?);
    json.comma()?;
    let shape = json.list(Json::number)?;
    json.comma()?;
    let file = FileIndex(json.small()?);
    json.comma()?;
    let offset_bytes = json.number()?;
    json.comma()?;
    let size_bytes = json.number()?;
    json.close()?;
    Ok(TableEntry {
        name,
        ty,
        shape,
        file,
        offset_bytes,
        size_bytes,
    })
}

/// Reads a `model_loading`, `model_loaded` or `model_gone` line, depending on `kind`.
fn read_load_state(json: &mut Json, kind: &str) -> Result<Observation> {
    let (mut model, mut at) = (None, None);
    json.object(|json, key| {
        match key {
            "at" => at = Some(Time(json.number()?)),
            _ if key == kind => model = Some(ModelId(json.small()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    let (model, at) = (need(model, kind)?, need(at, "at")?);
    Ok(match kind {
        "model_loading" => Observation::ModelLoading { model, at },
        "model_loaded" => Observation::ModelLoaded { model, at },
        _ => Observation::ModelUnloaded { model, at },
    })
}

fn read_graph(json: &mut Json) -> Result<ComputeGraph> {
    let (mut graph, mut model, mut context) = (None, None, None);
    let (mut reads, mut experts, mut matched, mut cache_bytes) = (None, None, None, None);
    let (mut uses_expert_cache, mut ends_on_gpu, mut computes_logits) = (false, false, true);
    json.object(|json, key| {
        match key {
            "list" => graph = Some(GraphId(json.small()?)),
            "model" => model = Some(ModelId(json.small()?)),
            "scheduler" => context = Some(ContextId(json.small()?)),
            "reads" => reads = Some(json.list(read_access)?),
            "experts" => experts = Some(json.list(read_selection)?),
            "matched" => matched = Some(json.small()?),
            "cache" => cache_bytes = Some(json.number()?),
            "expert_cache" => uses_expert_cache = json.boolean()?,
            "ends_on_gpu" => ends_on_gpu = json.boolean()?,
            "logits" => computes_logits = json.boolean()?,
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(ComputeGraph {
        graph: need(graph, "list")?,
        model: need(model, "model")?,
        context: need(context, "scheduler")?,
        reads: need(reads, "reads")?,
        selections: need(experts, "experts")?,
        matched: need(matched, "matched")?,
        cache_bytes,
        uses_expert_cache,
        ends_on_gpu,
        computes_logits,
    })
}

fn read_access(json: &mut Json) -> Result<Read> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let access = json.word(|word| {
        Some(match word {
            "whole" => Access::Whole,
            "rows" => Access::Rows,
            "experts" => Access::Experts,
            _ => return None,
        })
    })?;
    json.comma()?;
    let location = read_location(json)?;
    json.close()?;
    Ok(Read {
        tensor,
        access,
        location,
    })
}

fn read_location(json: &mut Json) -> Result<Location> {
    json.word(|word| {
        Some(match word {
            "file" => Location::File,
            "converted" => Location::Repacked,
            "copied" => Location::Copied,
            "gpu" => Location::Gpu,
            "unknown" => Location::Unknown,
            _ => return None,
        })
    })
}

fn read_found_locations(json: &mut Json) -> Result<FoundLocations> {
    let (mut model, mut at, mut tensors) = (None, None, None);
    json.object(|json, key| {
        match key {
            "placed" => model = Some(ModelId(json.small()?)),
            "at" => at = Some(Time(json.number()?)),
            "tensors" => tensors = Some(json.list(read_found_location)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(FoundLocations {
        model: need(model, "placed")?,
        at: need(at, "at")?,
        tensors: need(tensors, "tensors")?,
    })
}

fn read_found_location(json: &mut Json) -> Result<(TensorId, Location)> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let location = read_location(json)?;
    json.close()?;
    Ok((tensor, location))
}

fn read_selection(json: &mut Json) -> Result<ExpertSelection> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let used_per_token = json.small()?;
    json.close()?;
    Ok(ExpertSelection {
        tensor,
        used_per_token,
    })
}

fn read_ram_snapshot(json: &mut Json) -> Result<RamSnapshot> {
    let (mut model, mut at) = (None, None);
    let (mut pages, mut copies, mut tables) = (None, None, None);
    json.object(|json, key| {
        match key {
            "ram" => model = Some(ModelId(json.small()?)),
            "at" => at = Some(Time(json.number()?)),
            "pages" => pages = Some(json.list(read_page_run)?),
            "copies" => copies = Some(json.list(read_copy_range)?),
            "tables" => tables = Some(json.list(read_table_bytes)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(RamSnapshot {
        model: need(model, "ram")?,
        at: need(at, "at")?,
        pages: need(pages, "pages")?,
        copies: need(copies, "copies")?,
        tables: need(tables, "tables")?,
    })
}

fn read_page_run(json: &mut Json) -> Result<PageRun> {
    let before = *json;
    let [file, start, pages, folio_order] = json.numbers()?;
    let run = || {
        Some(PageRun {
            file: FileIndex(file.try_into().ok()?),
            pages: PageRange {
                start,
                end: start.checked_add(pages)?,
            },
            folio_order: folio_order.try_into().ok()?,
        })
    };
    run().ok_or_else(|| before.error("expected a page run with smaller numbers"))
}

fn read_copy_range(json: &mut Json) -> Result<CopyRange> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let start = json.number()?;
    json.comma()?;
    let end = json.number()?;
    json.close()?;
    Ok(CopyRange { tensor, start, end })
}

fn read_table_bytes(json: &mut Json) -> Result<TableBytes> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let bytes = json.number()?;
    json.close()?;
    Ok(TableBytes { tensor, bytes })
}

fn read_begin(json: &mut Json) -> Result<PassBegan> {
    let (mut call, mut at, mut graph) = (None, None, None);
    let (mut tokens, mut outputs) = (None, None);
    json.object(|json, key| {
        match key {
            "begin" => call = Some(CallId(json.number()?)),
            "at" => at = Some(Time(json.number()?)),
            "list" => graph = Some(GraphId(json.small()?)),
            "tokens" => tokens = Some(json.small()?),
            "outputs" => outputs = Some(json.small()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(PassBegan {
        call: need(call, "begin")?,
        at: need(at, "at")?,
        graph: need(graph, "list")?,
        tokens: need(tokens, "tokens")?,
        outputs: need(outputs, "outputs")?,
    })
}

fn read_end(json: &mut Json) -> Result<PassEnded> {
    let (mut call, mut took_ns, mut experts) = (None, None, None);
    let (mut cached, mut rows, mut text) = (None, None, None);
    json.object(|json, key| {
        match key {
            "pass" => call = Some(CallId(json.number()?)),
            "ns" => took_ns = Some(json.number()?),
            "experts" => experts = Some(json.list(read_experts)?),
            "cached" => cached = Some(json.list(read_cached_experts)?),
            "rows" => rows = Some(json.list(read_table_rows)?),
            "text" => text = Some(json.string()?.into_owned()),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    let mut experts: Vec<UsedExperts> = need(experts, "experts")?;
    if let Some(cached) = cached {
        if cached.len() != experts.len() {
            return Err(json.error("\"cached\" and \"experts\" have a different number of entries"));
        }
        for (experts, cached) in experts.iter_mut().zip(cached) {
            experts.cached = cached;
        }
    }
    Ok(PassEnded {
        call: need(call, "pass")?,
        duration_ns: took_ns,
        experts,
        rows: need(rows, "rows")?,
        text,
    })
}

/// Reads the experts that were used: a list if all of them are known, otherwise an object with
/// those that were seen and the reason why others may be missing.
fn read_experts(json: &mut Json) -> Result<UsedExperts> {
    if json.begins_with(b'[') {
        return Ok(UsedExperts {
            experts: json.list(Json::small)?,
            ..UsedExperts::default()
        });
    }
    let mut experts = None;
    let unavailable = read_reason(json, |json, key| {
        if key == "seen" {
            experts = Some(json.list(Json::small)?);
        }
        Ok(key == "seen")
    })?;
    Ok(UsedExperts {
        experts: need(experts, "seen")?,
        incomplete: Some(unavailable),
        cached: None,
    })
}

/// Reads the experts of a set that were in the expert cache, or `null` if the engine doesn't use the
/// cache for this set.
fn read_cached_experts(json: &mut Json) -> Result<Option<ExpertMask>> {
    if !json.begins_with(b'"') {
        json.null()?;
        return Ok(None);
    }
    let before = *json;
    let number = json.string()?;
    let invalid = || before.error("expected a hexadecimal number");
    if number.is_empty() {
        return Err(invalid());
    }
    let mut words = Vec::with_capacity(number.len().div_ceil(16));
    for digits in number.as_bytes().rchunks(16) {
        let mut word = 0;
        for digit in digits {
            let digit = char::from(*digit).to_digit(16).ok_or_else(invalid)?;
            word = word << 4 | u64::from(digit);
        }
        words.push(word);
    }
    Ok(Some(ExpertMask::from_words(words)))
}

fn read_table_rows(json: &mut Json) -> Result<TableRows> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let rows = json.number()?;
    json.close()?;
    Ok(TableRows { tensor, rows })
}

fn read_interval(json: &mut Json) -> Result<DiskInterval> {
    let (mut calls, mut at, mut model) = (None, None, None);
    let (mut read, mut evicted, mut tables) = (None, None, None);
    let (mut direct, mut direct_tables) = (Vec::new(), Vec::new());
    let (mut reread_bytes, mut other_bytes, mut uncertain) = (0, 0, false);
    json.object(|json, key| {
        match key {
            "disk" => calls = Some(json.list(|json| Ok(CallId(json.number()?)))?),
            "at" => at = Some(Time(json.number()?)),
            "model" => model = Some(ModelId(json.small()?)),
            "read" => read = Some(json.list(read_page_run)?),
            "gone" => evicted = Some(json.list(read_page_run)?),
            "tables" => tables = Some(json.list(read_table_traffic)?),
            "direct" => direct = json.list(read_page_run)?,
            "direct_tables" => direct_tables = json.list(read_table_bytes)?,
            "again" => reread_bytes = json.number()?,
            "other" => other_bytes = json.number()?,
            "uncertain" => uncertain = json.boolean()?,
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(DiskInterval {
        model: need(model, "model")?,
        calls: need(calls, "disk")?,
        end: need(at, "at")?,
        read: need(read, "read")?,
        evicted: need(evicted, "gone")?,
        tables: need(tables, "tables")?,
        direct,
        direct_tables,
        reread_bytes,
        other_bytes,
        uncertain,
    })
}

fn read_table_traffic(json: &mut Json) -> Result<TableTraffic> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let read_bytes = json.number()?;
    json.comma()?;
    let evicted_bytes = json.number()?;
    json.close()?;
    Ok(TableTraffic {
        tensor,
        read_bytes,
        evicted_bytes,
    })
}

fn read_accessed_window(json: &mut Json) -> Result<AccessedWindow> {
    let (mut model, mut start, mut end) = (None, None, None);
    let (mut tensors, mut experts, mut unchecked) = (None, None, None);
    json.object(|json, key| {
        match key {
            "accessed" => model = Some(ModelId(json.small()?)),
            "from" => start = Some(Time(json.number()?)),
            "at" => end = Some(Time(json.number()?)),
            "tensors" => tensors = Some(read_tensors(json)?),
            "experts" => experts = Some(json.list(read_expert_list)?),
            "unchecked" => unchecked = Some(json.list(read_unchecked)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(AccessedWindow {
        model: need(model, "accessed")?,
        start: need(start, "from")?,
        end: need(end, "at")?,
        accessed: PieceList {
            tensors: need(tensors, "tensors")?,
            experts: need(experts, "experts")?,
        },
        unchecked: need(unchecked, "unchecked")?,
    })
}

fn read_tensors(json: &mut Json) -> Result<Vec<TensorId>> {
    json.list(|json| Ok(TensorId(json.small()?)))
}

/// Reads a tensor and some experts of its set.
fn read_expert_list(json: &mut Json) -> Result<(TensorId, Vec<u32>)> {
    json.open()?;
    let tensor = TensorId(json.small()?);
    json.comma()?;
    let experts = json.list(Json::small)?;
    json.close()?;
    Ok((tensor, experts))
}

fn read_unchecked(json: &mut Json) -> Result<(UncheckedReason, PieceList)> {
    const ALL: [UncheckedReason; 5] = [
        UncheckedReason::RowsRevealText,
        UncheckedReason::RemovedEntry,
        UncheckedReason::SharedEntry,
        UncheckedReason::Changed,
        UncheckedReason::NotMapped,
    ];
    json.open()?;
    let named = |word: &str| {
        ALL.into_iter()
            .find(|reason| unchecked_word(*reason) == word)
    };
    let reason = json.word(named)?;
    json.comma()?;
    let tensors = read_tensors(json)?;
    json.comma()?;
    let experts = json.list(read_expert_list)?;
    json.close()?;
    Ok((reason, PieceList { tensors, experts }))
}

fn read_counters(json: &mut Json) -> Result<ProcessCounters> {
    let (mut at, mut cpu_ns, mut read_bytes, mut swap_bytes) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "alive" => at = Some(Time(json.number()?)),
            "cpu" => cpu_ns = Some(json.number()?),
            "read" => read_bytes = Some(json.number()?),
            "swap" => swap_bytes = Some(json.number()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(ProcessCounters {
        at: need(at, "alive")?,
        cpu_ns: need(cpu_ns, "cpu")?,
        read_bytes: need(read_bytes, "read")?,
        swap_bytes: need(swap_bytes, "swap")?,
    })
}

fn read_lost(json: &mut Json) -> Result<Observation> {
    let (mut source, mut count, mut at) = (None, None, None);
    json.object(|json, key| {
        match key {
            "lost" => source = Some(json.word(source_named)?),
            "count" => count = Some(json.number()?),
            "at" => at = Some(Time(json.number()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Observation::Lost {
        source: need(source, "lost")?,
        count: need(count, "count")?,
        at: need(at, "at")?,
    })
}

fn read_source_change(json: &mut Json) -> Result<Observation> {
    let (mut source, mut state, mut at) = (None, None, None);
    json.object(|json, key| {
        match key {
            "source" => source = Some(json.word(source_named)?),
            "state" => state = Some(read_state(json)?),
            "at" => at = Some(Time(json.number()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Observation::SourceChanged {
        source: need(source, "source")?,
        state: need(state, "state")?,
        at: need(at, "at")?,
    })
}

fn read_target_exited(json: &mut Json) -> Result<Observation> {
    let mut at = None;
    json.object(|json, key| {
        match key {
            "ended" => at = Some(Time(json.number()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Observation::TargetExited {
        at: need(at, "ended")?,
    })
}

fn source_named(word: &str) -> Option<Source> {
    const ALL: [Source; 7] = [
        Source::Tensors,
        Source::Experts,
        Source::Encoders,
        Source::Ram,
        Source::Disk,
        Source::Accessed,
        Source::Text,
    ];
    ALL.into_iter().find(|source| source_word(*source) == word)
}

fn read_state(json: &mut Json) -> Result<SourceState> {
    if json.begins_with(b'{') {
        return read_reason(json, |_, _| Ok(false)).map(SourceState::Unavailable);
    }
    json.word(|word| match word {
        "working" => Some(SourceState::Working),
        "off" => Some(SourceState::Off),
        _ => None,
    })
}

/// Reads a reason. `other` is called first for every key and returns whether it has read the value.
fn read_reason(
    json: &mut Json,
    mut other: impl FnMut(&mut Json, &str) -> Result<bool>,
) -> Result<Reason> {
    let before = *json;
    let (mut reason, mut what, mut traced, mut records) = (None, None, None, None);
    json.object(|json, key| {
        if other(json, key)? {
            return Ok(());
        }
        match key {
            "why" => reason = Some(json.string()?.into_owned()),
            "what" => what = Some(json.string()?.into_owned()),
            "followed" => traced = Some(json.small()?),
            "records" => records = Some(json.number()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(match &*need(reason, "why")? {
        "needs_root" => Reason::NeedsRoot,
        "kernel_lacks" => Reason::KernelLacks(need(what, "what")?),
        "kernel_refused" => Reason::KernelRejected(need(what, "what")?),
        "engine_lacks" => Reason::EngineLacks(need(what, "what")?),
        "unknown_layout" => Reason::UnknownLayout(need(what, "what")?),
        "unsupported_engine" => Reason::UnsupportedEngine(need(what, "what")?),
        "other_file" => Reason::OtherFile(need(what, "what")?),
        "no_file" => Reason::NoFile,
        "bad_file" => Reason::BadFile(need(what, "what")?),
        "on_gpu" => Reason::ComputedOnGpu,
        "long_pass" => Reason::LongPass {
            traced: need(traced, "followed")?,
        },
        "lost" => Reason::Lost {
            events: need(records, "records")?,
        },
        "not_ended" => Reason::NotEnded,
        "rows_are_text" => Reason::RowsRevealText,
        "not_asked" => Reason::Disabled,
        _ => return Err(before.error("unknown reason")),
    })
}
