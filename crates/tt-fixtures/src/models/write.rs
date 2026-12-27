//! Writes a model to its files and records where every tensor is.

use std::fs;
use std::io;
use std::path::Path;

use super::plan::{Plan, Tensor};
use crate::gguf::{self, Value};
use crate::numbers::Numbers;
use crate::{Made, MadeTensor, Read};

impl Plan {
    /// Writes the files of this model to `dir`.
    pub(super) fn write(&self, dir: &Path) -> io::Result<Made> {
        let parts = self.parts();
        let count = parts.len();
        let mut numbers = Numbers::new();
        let mut files = Vec::new();
        let mut tensors = Vec::new();
        for (file, part) in (0_u16..).zip(parts) {
            let name = match count {
                1 => format!("{}.gguf", self.label),
                // ENGINE(llama.cpp b13710): src/llama.cpp SPLIT_PATH_FORMAT
                _ => format!("{}-{:05}-of-{count:05}.gguf", self.label, file + 1),
            };
            let (bytes, made) = self.file(file, part, &mut numbers)?;
            fs::write(dir.join(&name), bytes)?;
            files.push(dir.join(name));
            tensors.extend(made);
        }
        Ok(Made {
            label: self.label.to_owned(),
            files,
            architecture: self.architecture.to_owned(),
            engine_loads: self.engine_loads,
            one_token_bytes: tensors.iter().map(one_token_bytes).sum(),
            tensors,
        })
    }

    /// The tensors of each file.
    fn parts(&self) -> Vec<&[Tensor]> {
        let mut rest = &self.tensors[..];
        let mut parts = Vec::new();
        for &count in &self.split {
            let (part, behind) = rest.split_at(count);
            parts.push(part);
            rest = behind;
        }
        parts.push(rest);
        parts
    }

    /// Returns the contents of one file and a description of its tensors.
    fn file(
        &self,
        file: u16,
        tensors: &[Tensor],
        numbers: &mut Numbers,
    ) -> io::Result<(Vec<u8>, Vec<MadeTensor>)> {
        let mut data = Vec::new();
        let mut records = Vec::new();
        let mut made = Vec::new();
        for tensor in tensors {
            if self.scattered {
                data.resize(data.len() + 4096, 0);
            }
            let offset_bytes = in_file(data.len())?;
            data.extend(tensor.contents(numbers));
            gguf::pad(&mut data, self.alignment);
            let mut shape = tensor.shape.clone();
            if self.four_lengths {
                shape.resize(4, 1);
            }
            let type_number = tensor.kind.number();
            records.push(gguf::record(
                &tensor.name,
                &shape,
                type_number,
                offset_bytes,
            ));
            made.push(MadeTensor {
                name: tensor.name.clone(),
                type_number,
                size_bytes: tensor.kind.size_bytes(&shape),
                shape,
                file: file.into(),
                offset_bytes,
                row: tensor.row,
                place: tensor.place,
                read: tensor.read,
                loaded: tensor.loaded,
            });
        }
        if self.scattered {
            records.reverse();
        }

        let keys = self.keys_of_file(file)?;
        let mut bytes = gguf::head(self.version, in_file(records.len())?, in_file(keys.len())?);
        bytes.extend(keys.iter().flat_map(|(name, value)| gguf::key(name, value)));
        bytes.extend(records.concat());
        // A file without tensors ends here, without padding.
        if !tensors.is_empty() {
            gguf::pad(&mut bytes, self.alignment);
        }
        let start_bytes = in_file(bytes.len())?;
        for tensor in &mut made {
            tensor.offset_bytes += start_bytes;
        }
        bytes.extend(data);
        bytes.resize(bytes.len() + self.trailing_bytes, 0);
        Ok((bytes, made))
    }

    /// Metadata of one file. Only the first file of a split model describes the model.
    // ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_KV_SPLIT_NO
    fn keys_of_file(&self, file: u16) -> io::Result<Vec<(String, Value)>> {
        let mut keys = Vec::new();
        if file == 0 {
            keys.push(("general.name".to_owned(), Value::text(self.label)));
            keys.extend(self.keys.iter().cloned());
        }
        if self.alignment != gguf::USUAL_ALIGNMENT {
            keys.push(("general.alignment".to_owned(), Value::u32(self.alignment)));
        }
        if !self.split.is_empty() {
            let files = u16::try_from(self.split.len() + 1).map_err(io::Error::other)?;
            let tensors = i32::try_from(self.tensors.len()).map_err(io::Error::other)?;
            keys.push(("split.no".to_owned(), Value::u16(file)));
            keys.push(("split.count".to_owned(), Value::u16(files)));
            keys.push(("split.tensors.count".to_owned(), Value::i32(tensors)));
        }
        Ok(keys)
    }
}

impl Tensor {
    /// Contents of the tensor. All norms are 1, as in an untrained model, because random ones would
    /// make the activations grow from layer to layer.
    fn contents(&self, numbers: &mut Numbers) -> Vec<u8> {
        let blocks = 0..self.kind.blocks(&self.shape);
        if self.name.contains("norm") {
            return blocks.flat_map(|_| 1.0_f32.to_le_bytes()).collect();
        }
        blocks
            .flat_map(|_| self.kind.random_block(numbers))
            .collect()
    }
}

/// Number of bytes that a pass over one token reads from a tensor.
fn one_token_bytes(tensor: &MadeTensor) -> u64 {
    if !tensor.loaded {
        return 0;
    }
    match tensor.read {
        Read::Whole | Read::ByRowAndWhole { .. } => tensor.size_bytes,
        Read::ByExpert { experts, used } => {
            tensor.size_bytes / u64::from(experts) * u64::from(used)
        }
        Read::ByRow { rows } => tensor.size_bytes / rows,
    }
}

fn in_file(length: usize) -> io::Result<u64> {
    u64::try_from(length).map_err(io::Error::other)
}
