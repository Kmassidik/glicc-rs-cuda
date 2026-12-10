use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Result};
use std::path::Path;

pub struct Qwen4Tokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub eos_id: u32,
    pub pad_id: u32,
}

fn r_u32<R: Read>(r: &mut R) -> Result<u32> { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
fn r_u64<R: Read>(r: &mut R) -> Result<u64> { let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
fn r_str<R: Read>(r: &mut R) -> Result<String> {
    let n = r_u64(r)? as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}
fn skip_v<R: Read>(r: &mut R, vt: u32) -> Result<()> {
    match vt {
        0 | 1 | 7 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; }
        2 | 3 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; }
        4 | 5 | 6 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; }
        10 | 11 | 12 => { let mut b = [0u8; 8]; r.read_exact(&mut b)?; }
        8 => { let _ = r_str(r)?; }
        9 => { let et = r_u32(r)?; let cnt = r_u64(r)?; for _ in 0..cnt { skip_v(r, et)?; } }
        _ => panic!("bad kv type {vt}"),
    }
    Ok(())
}

impl Qwen4Tokenizer {
    pub fn from_gguf<P: AsRef<Path>>(path: P) -> Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 4]; r.read_exact(&mut magic)?;
        assert_eq!(&magic, b"GGUF");
        let _ver = r_u32(&mut r)?;
        let _tc = r_u64(&mut r)?;
        let kvc = r_u64(&mut r)?;
        let mut id_to_token = Vec::new();
        let mut eos_id = 248046u32;
        let mut pad_id = 248044u32;

        for _ in 0..kvc {
            let k = r_str(&mut r)?;
            let vt = r_u32(&mut r)?;
            if k == "tokenizer.ggml.tokens" && vt == 9 {
                let et = r_u32(&mut r)?;
                assert_eq!(et, 8);
                let cnt = r_u64(&mut r)? as usize;
                id_to_token.reserve(cnt);
                for _ in 0..cnt { id_to_token.push(r_str(&mut r)?); }
            } else if k == "tokenizer.ggml.eos_token_id" && vt == 4 {
                eos_id = r_u32(&mut r)?;
            } else if k == "tokenizer.ggml.padding_token_id" && vt == 4 {
                pad_id = r_u32(&mut r)?;
            } else {
                skip_v(&mut r, vt)?;
            }
        }
        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, tok) in id_to_token.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }
        Ok(Self { id_to_token, token_to_id, eos_id, pad_id })
    }

    // Standard GPT-2 / Qwen2 / Qwen4 byte-level BPE unicode mapping (256 entries)
    fn byte_to_unicode_table() -> [char; 256] {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' { bs.push(b); }
        for b in 0xA1u8..=0xACu8 { bs.push(b); }
        for b in 0xAEu8..=0xFFu8 { bs.push(b); }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut table = ['\0'; 256];
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            table[b as usize] = char::from_u32(c).unwrap();
        }
        table
    }

    // Greedy longest-match BPE encode over GPT-2/Qwen4 byte-level vocab
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        let mapped = text.replace(' ', "Ġ").replace('\n', "Ċ").replace('\t', "ĉ").replace('\r', "č");
        let bytes = mapped.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let mut best_len = 0usize;
            let mut best_id = None;
            let max_end = (i + 32).min(bytes.len());
            for end in (i + 1..=max_end).rev() {
                if let Ok(sub) = std::str::from_utf8(&bytes[i..end]) {
                    if let Some(&id) = self.token_to_id.get(sub) {
                        best_len = end - i;
                        best_id = Some(id);
                        break;
                    }
                }
            }
            if let Some(id) = best_id {
                out.push(id);
                i += best_len;
            } else {
                i += 1;
            }
        }
        out
    }

    pub fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let table = Self::byte_to_unicode_table();
        let mut rev: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, &ch) in table.iter().enumerate() {
            rev.insert(ch, b as u8);
        }
        if let Some(tok) = self.id_to_token.get(id as usize) {
            if tok.starts_with("<|") && tok.ends_with("|>") {
                out.extend_from_slice(tok.as_bytes());
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = rev.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes = Vec::new();
        for &id in ids {
            self.decode_token_bytes(id, &mut raw_bytes);
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}
