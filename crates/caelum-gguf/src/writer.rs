//! GGUF v3 binary writer (for exporting Celestia models, repacking weights, and end-to-end tests).

use crate::reader::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::value::GgufValue;
use caelum_core::{DType, Result};
use std::io::Write;
use std::path::Path;

struct PendingTensor {
    name: String,
    /// Stored in row-major `[outer, ..., inner]`, written reversed as GGML `[ne0, ne1, ...]`.
    row_major_dims: Vec<usize>,
    dtype: DType,
    data: Vec<u8>,
}

/// Header-side descriptor for a tensor whose bytes will be produced later.
pub struct StreamTensor {
    pub name: String,
    /// Row-major `[outer, ..., inner]`.
    pub row_major_dims: Vec<usize>,
    pub dtype: DType,
    pub byte_len: usize,
}

impl StreamTensor {
    pub fn new(name: impl Into<String>, row_major_dims: Vec<usize>, dtype: DType) -> Result<Self> {
        let num_elems: usize = row_major_dims.iter().product();
        let byte_len = dtype.byte_size_for(num_elems)?;
        Ok(Self {
            name: name.into(),
            row_major_dims,
            dtype,
            byte_len,
        })
    }
}

/// Borrowed view used by the header emitter for both in-memory and streaming writers.
struct TensorDesc<'a> {
    name: &'a str,
    row_major_dims: &'a [usize],
    dtype: DType,
    data_len: usize,
}

pub struct GgufWriter {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor>,
    alignment: usize,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
        }
    }

    pub fn add_meta(&mut self, key: impl Into<String>, value: GgufValue) {
        self.metadata.push((key.into(), value));
    }

    pub fn add_tensor_raw(
        &mut self,
        name: impl Into<String>,
        row_major_dims: Vec<usize>,
        dtype: DType,
        data: Vec<u8>,
    ) -> Result<()> {
        let num_elems: usize = row_major_dims.iter().product();
        let expected = dtype.byte_size_for(num_elems)?;
        assert_eq!(
            data.len(),
            expected,
            "tensor byte length mismatch for dims {:?} dtype {}",
            row_major_dims,
            dtype
        );
        self.tensors.push(PendingTensor {
            name: name.into(),
            row_major_dims,
            dtype,
            data,
        });
        Ok(())
    }

    pub fn add_tensor_f32(
        &mut self,
        name: impl Into<String>,
        row_major_dims: Vec<usize>,
        values: &[f32],
    ) -> Result<()> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor_raw(name, row_major_dims, DType::F32, bytes)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let descs: Vec<TensorDesc<'_>> = self
            .tensors
            .iter()
            .map(|t| TensorDesc {
                name: &t.name,
                row_major_dims: &t.row_major_dims,
                dtype: t.dtype,
                data_len: t.data.len(),
            })
            .collect();
        let (mut out, offsets) = build_header(&self.metadata, &descs, self.alignment);
        let data_start = out.len();

        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            let abs_pos = data_start + off;
            if out.len() < abs_pos {
                out.resize(abs_pos, 0);
            }
            out.extend_from_slice(&t.data);
        }

        out
    }

    pub fn write_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let bytes = self.to_bytes();
        let mut f = std::fs::File::create(path)?;
        f.write_all(&bytes)?;
        Ok(())
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

/// Emits magic, metadata and the tensor index (with relative offsets), padded to `alignment`.
///
/// Returns the header bytes and each tensor's offset relative to the data section.
fn build_header(
    metadata: &[(String, GgufValue)],
    tensors: &[TensorDesc<'_>],
    alignment: usize,
) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, v) in metadata {
        write_str(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        write_value(&mut out, v);
    }

    // Compute aligned relative offsets for each tensor
    let mut rel_offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(rel_offset);
        rel_offset = align_up(rel_offset + t.data_len, alignment);
    }

    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_str(&mut out, t.name);
        out.extend_from_slice(&(t.row_major_dims.len() as u32).to_le_bytes());
        // Reverse row-major to GGML order [ne0, ne1, ...]
        for &d in t.row_major_dims.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(t.dtype as u32).to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
    }

    // Pad header to alignment
    let data_start = align_up(out.len(), alignment);
    out.resize(data_start, 0);
    (out, offsets)
}

/// Writes a GGUF v3 file without ever holding the full tensor payload in memory.
///
/// The header is emitted from `tensors` up front (sizes come from `dtype`/`dims`), then
/// `produce(index, tensor)` is called once per tensor in order and its bytes are appended.
/// Use this for requantizing models whose total size exceeds available RAM.
pub fn write_streaming<P, F>(
    path: P,
    metadata: &[(String, GgufValue)],
    tensors: &[StreamTensor],
    mut produce: F,
) -> Result<()>
where
    P: AsRef<Path>,
    F: FnMut(usize, &StreamTensor) -> Result<Vec<u8>>,
{
    let descs: Vec<TensorDesc<'_>> = tensors
        .iter()
        .map(|t| TensorDesc {
            name: &t.name,
            row_major_dims: &t.row_major_dims,
            dtype: t.dtype,
            data_len: t.byte_len,
        })
        .collect();
    let (header, offsets) = build_header(metadata, &descs, GGUF_DEFAULT_ALIGNMENT);
    let data_start = header.len();

    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&header)?;
    let mut pos = data_start;

    for (i, t) in tensors.iter().enumerate() {
        let abs_pos = data_start + offsets[i];
        if pos < abs_pos {
            f.write_all(&vec![0u8; abs_pos - pos])?;
            pos = abs_pos;
        }
        let bytes = produce(i, t)?;
        if bytes.len() != t.byte_len {
            return Err(caelum_core::CaelumError::InvalidFormat(format!(
                "tensor '{}' produced {} bytes, header declared {}",
                t.name,
                bytes.len(),
                t.byte_len
            )));
        }
        f.write_all(&bytes)?;
        pos += bytes.len();
    }
    f.flush()?;
    Ok(())
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::String(s) => write_str(out, s),
        GgufValue::Array(arr) => {
            let elem_type = arr.first().map(GgufValue::type_id).unwrap_or(8);
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                write_value(out, item);
            }
        }
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::GgufFile;

    #[test]
    fn test_streaming_writer_matches_in_memory_layout() {
        let meta = vec![
            ("general.architecture".to_string(), GgufValue::String("celestia".into())),
            ("celestia.embedding_length".to_string(), GgufValue::U32(64)),
        ];
        let a: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..8).map(|i| -(i as f32)).collect();
        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut w = GgufWriter::new();
        for (k, v) in &meta {
            w.add_meta(k.clone(), v.clone());
        }
        w.add_tensor_raw("blk.0.w", vec![4, 16], DType::F32, a_bytes.clone()).unwrap();
        w.add_tensor_raw("blk.0.norm", vec![8], DType::F32, b_bytes.clone()).unwrap();
        let in_memory = w.to_bytes();

        let plan = vec![
            StreamTensor::new("blk.0.w", vec![4, 16], DType::F32).unwrap(),
            StreamTensor::new("blk.0.norm", vec![8], DType::F32).unwrap(),
        ];
        let path = std::env::temp_dir().join(format!("caelum-stream-{}.gguf", std::process::id()));
        let payloads = [a_bytes, b_bytes];
        write_streaming(&path, &meta, &plan, |i, _| Ok(payloads[i].clone())).unwrap();
        let streamed = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(streamed, in_memory, "streaming layout must match to_bytes()");

        let gf = GgufFile::from_bytes(streamed).unwrap();
        assert_eq!(gf.tensor("blk.0.w").unwrap().to_f32_vec().unwrap(), a);
        assert_eq!(gf.tensor("blk.0.norm").unwrap().to_f32_vec().unwrap(), b);
    }

    #[test]
    fn test_streaming_writer_rejects_short_payload() {
        let plan = vec![StreamTensor::new("t", vec![2, 4], DType::F32).unwrap()];
        let path = std::env::temp_dir().join(format!("caelum-stream-bad-{}.gguf", std::process::id()));
        let err = write_streaming(&path, &[], &plan, |_, _| Ok(vec![0u8; 7])).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.to_string().contains("produced 7 bytes"));
    }

    #[test]
    fn test_gguf_write_and_parse_roundtrip() {
        let mut w = GgufWriter::new();
        w.add_meta("general.architecture", GgufValue::String("celestia".into()));
        w.add_meta("celestia.embedding_length", GgufValue::U32(64));
        w.add_tensor_f32("test.weight", vec![4, 8], &(0..32).map(|i| i as f32).collect::<Vec<_>>())
            .unwrap();

        let bytes = w.to_bytes();
        let gf = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(gf.version, 3);
        assert_eq!(gf.architecture(), Some("celestia"));
        assert_eq!(gf.require_usize("celestia.embedding_length").unwrap(), 64);

        let tv = gf.tensor("test.weight").unwrap();
        assert_eq!(tv.dims(), &[4, 8]);
        let vals = tv.to_f32_vec().unwrap();
        assert_eq!(vals.len(), 32);
        assert_eq!(vals[31], 31.0);
    }
}
