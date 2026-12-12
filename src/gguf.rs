use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Result, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

pub struct GgufModel {
    pub version: u32,
    pub tensor_count: u64,
    pub data_offset: u64,
    pub meta_u64: HashMap<String, u64>,
    pub tensors: HashMap<String, TensorInfo>,
    file: File,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b))
}
fn read_str<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_kv_val<R: Read>(r: &mut R, vt: u32) -> Result<Option<u64>> {
    Ok(match vt {
        0 | 7 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Some(b[0] as u64) }
        1 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; None }
        2 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; Some(u16::from_le_bytes(b) as u64) }
        3 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; None }
        4 => Some(read_u32(r)? as u64),
        5 | 6 => { let _ = read_u32(r)?; None }
        10 => Some(read_u64(r)?),
        11 | 12 => { let _ = read_u64(r)?; None }
        8 => { let _ = read_str(r)?; None }
        9 => {
            let et = read_u32(r)?;
            let cnt = read_u64(r)?;
            for _ in 0..cnt { let _ = read_kv_val(r, et)?; }
            None
        }
        other => panic!("Unknown GGUF kv type {other}"),
    })
}

impl GgufModel {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, f.try_clone()?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        assert_eq!(&magic, b"GGUF");
        let version = read_u32(&mut r)?;
        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;
        let mut meta_u64 = HashMap::new();
        for _ in 0..kv_count {
            let k = read_str(&mut r)?;
            let vt = read_u32(&mut r)?;
            if let Some(v) = read_kv_val(&mut r, vt)? {
                meta_u64.insert(k, v);
            }
        }
        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_str(&mut r)?;
            let nd = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd { dims.push(read_u64(&mut r)?); }
            let ggml_type = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            tensors.insert(name.clone(), TensorInfo { name, dims, ggml_type, offset });
        }
        let pos = r.stream_position()?;
        let align = *meta_u64.get("general.alignment").unwrap_or(&32);
        let data_offset = (pos + align - 1) / align * align;
        f.seek(SeekFrom::Start(0))?;
        Ok(Self { version, tensor_count, data_offset, meta_u64, tensors, file: f })
    }

    pub fn read_tensor_bytes(&mut self, name: &str, byte_len: usize) -> Result<Vec<u8>> {
        let t = self.tensors.get(name).expect("tensor not found");
        self.file.seek(SeekFrom::Start(self.data_offset + t.offset))?;
        let mut buf = vec![0u8; byte_len];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Expands a `-00001-of-NNNNN.gguf` split GGUF path into all shard paths in order.
pub fn resolve_shard_paths(first_path: &str) -> Vec<String> {
    if let Some(pos) = first_path.rfind("-00001-of-") {
        let after = &first_path[pos + "-00001-of-".len()..];
        if let Some(digits) = after.strip_suffix(".gguf") {
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(n_shards) = digits.parse::<usize>() {
                    if n_shards >= 2 {
                        let width = digits.len();
                        let prefix = &first_path[..pos];
                        return (1..=n_shards)
                            .map(|i| format!("{prefix}-{i:0width$}-of-{n_shards:0width$}.gguf"))
                            .collect();
                    }
                }
            }
        }
    }
    vec![first_path.to_string()]
}
