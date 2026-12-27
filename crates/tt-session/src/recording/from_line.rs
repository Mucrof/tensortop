//! Parses one line of a recording into an observation.
//!
//! This only checks the format: all required keys must be present, and numbers must fit their
//! types. The session checks whether an observation is consistent with the ones before it.

use tt_model::{FileNo, ModelFile, PageRange, PageSize, Table, TableEntry, TensorNo, TensorType};

use super::json::Json;
use super::to_line::source_word;
use super::{LineError, VERSION};
use crate::{
    About, Alive, CallNo, ChosenExperts, Copied, DiskPeriod, ExpertProduct, Home, How, InRam,
    ListNo, Machine, ModelNo, Observation, PageRun, PassBegan, PassEnded, Placed, Read, Reason,
    SchedulerNo, Source, SourceState, Start, TableBytes, TableRows, TableTraffic, Target, Time,
    WorkList,
};

type Result<T> = std::result::Result<T, LineError>;

/// Parses one line. Returns `Ok(None)` if this version doesn't know that kind of line.
pub fn from_line(line: &str) -> Result<Option<Observation>> {
    let mut json = Json::new(line);
    let kind = json.first_key()?;
    let observation = match &*kind {
        "tensortop" => read_start(&mut json).map(Observation::Start),
        "model" => read_model(&mut json),
        "model_loading" | "model_loaded" | "model_gone" => read_presence(&mut json, &kind),
        "list" => read_list(&mut json).map(Observation::List),
        "placed" => read_placed(&mut json).map(Observation::Placed),
        "ram" => read_ram(&mut json).map(Observation::InRam),
        "begin" => read_begin(&mut json).map(Observation::PassBegan),
        "pass" => read_end(&mut json).map(Observation::PassEnded),
        "disk" => read_period(&mut json).map(Observation::Disk),
        "alive" => read_alive(&mut json).map(Observation::Alive),
        "lost" => read_lost(&mut json),
        "source" => read_source_change(&mut json),
        "ended" => read_target_gone(&mut json),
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
    let (mut version, mut date, mut made_up, mut page) = (None, None, false, None);
    let (mut machine, mut target, mut engine, mut sources) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "tensortop" => {
                let form = json.number()?;
                // The same keys and words may have a different meaning in another version.
                if form != VERSION {
                    return Err(LineError(format!(
                        "the recording has format version {form}, but only version {VERSION} is supported"
                    )));
                }
            }
            "version" => version = Some(json.string()?.into_owned()),
            "date" => date = Some(json.string()?.into_owned()),
            "made_up" => made_up = json.boolean()?,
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
        made_up,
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

fn read_engine(json: &mut Json) -> Result<About> {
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
    Ok(About {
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
        _ => Err(before.wrong("expected an option")),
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
            "model" => model = Some(ModelNo(json.small()?)),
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
        table: Table {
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
    json.close()?;
    Ok(ModelFile { name, size_bytes })
}

fn read_tensor(json: &mut Json) -> Result<TableEntry> {
    json.open()?;
    let name = json.string()?.into_owned();
    json.comma()?;
    let ty = TensorType(json.small()?);
    json.comma()?;
    let shape = json.list(Json::number)?;
    json.comma()?;
    let file = FileNo(json.small()?);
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
fn read_presence(json: &mut Json, kind: &str) -> Result<Observation> {
    let (mut model, mut at) = (None, None);
    json.object(|json, key| {
        match key {
            "at" => at = Some(Time(json.number()?)),
            _ if key == kind => model = Some(ModelNo(json.small()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    let (model, at) = (need(model, kind)?, need(at, "at")?);
    Ok(match kind {
        "model_loading" => Observation::ModelLoading { model, at },
        "model_loaded" => Observation::ModelLoaded { model, at },
        _ => Observation::ModelGone { model, at },
    })
}

fn read_list(json: &mut Json) -> Result<WorkList> {
    let (mut list, mut model, mut scheduler) = (None, None, None);
    let (mut reads, mut experts, mut matched, mut cache_bytes) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "list" => list = Some(ListNo(json.small()?)),
            "model" => model = Some(ModelNo(json.small()?)),
            "scheduler" => scheduler = Some(SchedulerNo(json.small()?)),
            "reads" => reads = Some(json.list(read_read)?),
            "experts" => experts = Some(json.list(read_product)?),
            "matched" => matched = Some(json.small()?),
            "cache" => cache_bytes = Some(json.number()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(WorkList {
        list: need(list, "list")?,
        model: need(model, "model")?,
        scheduler: need(scheduler, "scheduler")?,
        reads: need(reads, "reads")?,
        experts: need(experts, "experts")?,
        matched: need(matched, "matched")?,
        cache_bytes,
    })
}

fn read_read(json: &mut Json) -> Result<Read> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let how = json.word(|word| {
        Some(match word {
            "whole" => How::Whole,
            "rows" => How::Rows,
            "experts" => How::Experts,
            _ => return None,
        })
    })?;
    json.comma()?;
    let home = read_home(json)?;
    json.close()?;
    Ok(Read { tensor, how, home })
}

fn read_home(json: &mut Json) -> Result<Home> {
    json.word(|word| {
        Some(match word {
            "file" => Home::File,
            "converted" => Home::Converted,
            "copied" => Home::Copied,
            "gpu" => Home::Gpu,
            "unknown" => Home::Unknown,
            _ => return None,
        })
    })
}

fn read_placed(json: &mut Json) -> Result<Placed> {
    let (mut model, mut at, mut tensors) = (None, None, None);
    json.object(|json, key| {
        match key {
            "placed" => model = Some(ModelNo(json.small()?)),
            "at" => at = Some(Time(json.number()?)),
            "tensors" => tensors = Some(json.list(read_placed_tensor)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Placed {
        model: need(model, "placed")?,
        at: need(at, "at")?,
        tensors: need(tensors, "tensors")?,
    })
}

fn read_placed_tensor(json: &mut Json) -> Result<(TensorNo, Home)> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let home = read_home(json)?;
    json.close()?;
    Ok((tensor, home))
}

fn read_product(json: &mut Json) -> Result<ExpertProduct> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let used_per_token = json.small()?;
    json.close()?;
    Ok(ExpertProduct {
        tensor,
        used_per_token,
    })
}

fn read_ram(json: &mut Json) -> Result<InRam> {
    let (mut model, mut at) = (None, None);
    let (mut pages, mut copies, mut tables) = (None, None, None);
    json.object(|json, key| {
        match key {
            "ram" => model = Some(ModelNo(json.small()?)),
            "at" => at = Some(Time(json.number()?)),
            "pages" => pages = Some(json.list(read_run)?),
            "copies" => copies = Some(json.list(read_copy)?),
            "tables" => tables = Some(json.list(read_table_bytes)?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(InRam {
        model: need(model, "ram")?,
        at: need(at, "at")?,
        pages: need(pages, "pages")?,
        copies: need(copies, "copies")?,
        tables: need(tables, "tables")?,
    })
}

fn read_run(json: &mut Json) -> Result<PageRun> {
    let before = *json;
    let [file, start, pages, unit] = json.numbers()?;
    let run = || {
        Some(PageRun {
            file: FileNo(file.try_into().ok()?),
            pages: PageRange {
                start,
                end: start.checked_add(pages)?,
            },
            unit: unit.try_into().ok()?,
        })
    };
    run().ok_or_else(|| before.wrong("expected a page run with smaller numbers"))
}

fn read_copy(json: &mut Json) -> Result<Copied> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let start = json.number()?;
    json.comma()?;
    let end = json.number()?;
    json.close()?;
    Ok(Copied { tensor, start, end })
}

fn read_table_bytes(json: &mut Json) -> Result<TableBytes> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let bytes = json.number()?;
    json.close()?;
    Ok(TableBytes { tensor, bytes })
}

fn read_begin(json: &mut Json) -> Result<PassBegan> {
    let (mut call, mut at, mut list) = (None, None, None);
    let (mut tokens, mut outputs) = (None, None);
    json.object(|json, key| {
        match key {
            "begin" => call = Some(CallNo(json.number()?)),
            "at" => at = Some(Time(json.number()?)),
            "list" => list = Some(ListNo(json.small()?)),
            "tokens" => tokens = Some(json.small()?),
            "outputs" => outputs = Some(json.small()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(PassBegan {
        call: need(call, "begin")?,
        at: need(at, "at")?,
        list: need(list, "list")?,
        tokens: need(tokens, "tokens")?,
        outputs: need(outputs, "outputs")?,
    })
}

fn read_end(json: &mut Json) -> Result<PassEnded> {
    let (mut call, mut took_ns, mut experts) = (None, None, None);
    let (mut rows, mut text) = (None, None);
    json.object(|json, key| {
        match key {
            "pass" => call = Some(CallNo(json.number()?)),
            "ns" => took_ns = Some(json.number()?),
            "experts" => experts = Some(json.list(read_experts)?),
            "rows" => rows = Some(json.list(read_table_rows)?),
            "text" => text = Some(json.string()?.into_owned()),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(PassEnded {
        call: need(call, "pass")?,
        took_ns: need(took_ns, "ns")?,
        experts: need(experts, "experts")?,
        rows: need(rows, "rows")?,
        text,
    })
}

/// Reads the experts that were used: a list if all of them are known, otherwise an object with
/// those that were seen and the reason why others may be missing.
fn read_experts(json: &mut Json) -> Result<ChosenExperts> {
    if json.begins_with(b'[') {
        return Ok(ChosenExperts {
            seen: json.list(Json::small)?,
            missing: None,
        });
    }
    let mut seen = None;
    let missing = read_reason(json, |json, key| {
        if key == "seen" {
            seen = Some(json.list(Json::small)?);
        }
        Ok(key == "seen")
    })?;
    Ok(ChosenExperts {
        seen: need(seen, "seen")?,
        missing: Some(missing),
    })
}

fn read_table_rows(json: &mut Json) -> Result<TableRows> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let rows = json.number()?;
    json.close()?;
    Ok(TableRows { tensor, rows })
}

fn read_period(json: &mut Json) -> Result<DiskPeriod> {
    let (mut calls, mut at, mut model) = (None, None, None);
    let (mut read, mut gone, mut tables) = (None, None, None);
    let (mut again_bytes, mut other_bytes, mut uncertain) = (0, 0, false);
    json.object(|json, key| {
        match key {
            "disk" => calls = Some(json.list(|json| Ok(CallNo(json.number()?)))?),
            "at" => at = Some(Time(json.number()?)),
            "model" => model = Some(ModelNo(json.small()?)),
            "read" => read = Some(json.list(read_run)?),
            "gone" => gone = Some(json.list(read_run)?),
            "tables" => tables = Some(json.list(read_table_traffic)?),
            "again" => again_bytes = json.number()?,
            "other" => other_bytes = json.number()?,
            "uncertain" => uncertain = json.boolean()?,
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(DiskPeriod {
        model: need(model, "model")?,
        calls: need(calls, "disk")?,
        at: need(at, "at")?,
        read: need(read, "read")?,
        gone: need(gone, "gone")?,
        tables: need(tables, "tables")?,
        again_bytes,
        other_bytes,
        uncertain,
    })
}

fn read_table_traffic(json: &mut Json) -> Result<TableTraffic> {
    json.open()?;
    let tensor = TensorNo(json.small()?);
    json.comma()?;
    let read_bytes = json.number()?;
    json.comma()?;
    let gone_bytes = json.number()?;
    json.close()?;
    Ok(TableTraffic {
        tensor,
        read_bytes,
        gone_bytes,
    })
}

fn read_alive(json: &mut Json) -> Result<Alive> {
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
    Ok(Alive {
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

fn read_target_gone(json: &mut Json) -> Result<Observation> {
    let mut at = None;
    json.object(|json, key| {
        match key {
            "ended" => at = Some(Time(json.number()?)),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(Observation::TargetGone {
        at: need(at, "ended")?,
    })
}

fn source_named(word: &str) -> Option<Source> {
    const ALL: [Source; 6] = [
        Source::Tensors,
        Source::Experts,
        Source::Ram,
        Source::Disk,
        Source::Touched,
        Source::Text,
    ];
    ALL.into_iter().find(|source| source_word(*source) == word)
}

fn read_state(json: &mut Json) -> Result<SourceState> {
    if json.begins_with(b'{') {
        return read_reason(json, |_, _| Ok(false)).map(SourceState::Missing);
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
    let (mut why, mut what, mut followed, mut records) = (None, None, None, None);
    json.object(|json, key| {
        if other(json, key)? {
            return Ok(());
        }
        match key {
            "why" => why = Some(json.string()?.into_owned()),
            "what" => what = Some(json.string()?.into_owned()),
            "followed" => followed = Some(json.small()?),
            "records" => records = Some(json.number()?),
            _ => json.skip()?,
        }
        Ok(())
    })?;
    Ok(match &*need(why, "why")? {
        "needs_root" => Reason::NeedsRoot,
        "kernel_lacks" => Reason::KernelLacks(need(what, "what")?),
        "kernel_refused" => Reason::KernelRefused(need(what, "what")?),
        "engine_lacks" => Reason::EngineLacks(need(what, "what")?),
        "unknown_layout" => Reason::UnknownLayout(need(what, "what")?),
        "other_file" => Reason::OtherFile(need(what, "what")?),
        "no_file" => Reason::NoFile,
        "bad_file" => Reason::BadFile(need(what, "what")?),
        "on_gpu" => Reason::ComputedOnGpu,
        "long_pass" => Reason::LongPass {
            followed: need(followed, "followed")?,
        },
        "lost" => Reason::Lost {
            records: need(records, "records")?,
        },
        "not_ended" => Reason::NotEnded,
        "rows_are_text" => Reason::RowsAreText,
        "not_asked" => Reason::NotAsked,
        _ => return Err(before.wrong("unknown reason")),
    })
}
