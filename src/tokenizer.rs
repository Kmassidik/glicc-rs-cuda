use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Result};
use std::path::Path;

pub struct MuseTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    /// (left_id, right_id) -> (merge_rank, merged_id) for zero-allocation true BPE
    bpe_ranks: HashMap<(u32, u32), (u32, u32)>,
    byte_to_tok: [u32; 256],
    char_to_byte: HashMap<char, u8>,
    pub chat_template: Option<String>,
    pub bos_token: String,
    pub _eos_id: u32,
    pub _pad_id: u32,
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

impl MuseTokenizer {
    pub fn from_gguf<P: AsRef<Path>>(path: P) -> Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 4]; r.read_exact(&mut magic)?;
        assert_eq!(&magic, b"GGUF");
        let _ver = r_u32(&mut r)?;
        let _tc = r_u64(&mut r)?;
        let kvc = r_u64(&mut r)?;
        let mut id_to_token = Vec::new();
        let mut merges_raw: Vec<String> = Vec::new();
        let mut chat_template: Option<String> = None;
        let mut bos_id: Option<u32> = None;
        let mut eos_id = 200001u32;
        let mut pad_id = 200018u32;

        for _ in 0..kvc {
            let k = r_str(&mut r)?;
            let vt = r_u32(&mut r)?;
            if k == "tokenizer.ggml.tokens" && vt == 9 {
                let et = r_u32(&mut r)?;
                assert_eq!(et, 8);
                let cnt = r_u64(&mut r)? as usize;
                id_to_token.reserve(cnt);
                for _ in 0..cnt { id_to_token.push(r_str(&mut r)?); }
            } else if k == "tokenizer.ggml.merges" && vt == 9 {
                let et = r_u32(&mut r)?;
                assert_eq!(et, 8);
                let cnt = r_u64(&mut r)? as usize;
                merges_raw.reserve(cnt);
                for _ in 0..cnt { merges_raw.push(r_str(&mut r)?); }
            } else if k == "tokenizer.chat_template" && vt == 8 {
                chat_template = Some(r_str(&mut r)?);
            } else if k == "tokenizer.ggml.bos_token_id" && vt == 4 {
                bos_id = Some(r_u32(&mut r)?);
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

        // Build integer-keyed BPE merge table: (left_id, right_id) -> (rank, merged_id)
        let mut bpe_ranks: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_raw.len());
        let mut merged_buf = String::with_capacity(64);
        for (rank, line) in merges_raw.iter().enumerate() {
            if let Some(sp) = line.find(' ') {
                let a = &line[..sp];
                let b = &line[sp + 1..];
                if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                    merged_buf.clear();
                    merged_buf.push_str(a);
                    merged_buf.push_str(b);
                    if let Some(&id_ab) = token_to_id.get(&merged_buf) {
                        bpe_ranks.entry((id_a, id_b)).or_insert((rank as u32, id_ab));
                    }
                }
            }
        }
        let bos_token = bos_id
            .and_then(|i| id_to_token.get(i as usize))
            .cloned()
            .unwrap_or_else(|| "<|begin_of_text|>".to_string());
        println!(
            "[MuseTokenizer] loaded {} vocab tokens, {} BPE merges, chat_template={} bytes",
            id_to_token.len(),
            bpe_ranks.len(),
            chat_template.as_ref().map_or(0, |s| s.len())
        );

        let table = Self::byte_to_unicode_table();
        let mut byte_to_tok = [0u32; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &ch) in table.iter().enumerate() {
            char_to_byte.insert(ch, b as u8);
            let mut s = [0u8; 4];
            let s_str = ch.encode_utf8(&mut s);
            if let Some(&id) = token_to_id.get(s_str) {
                byte_to_tok[b] = id;
            }
        }

        Ok(Self {
            id_to_token,
            token_to_id,
            bpe_ranks,
            byte_to_tok,
            char_to_byte,
            chat_template,
            bos_token,
            _eos_id: eos_id,
            _pad_id: pad_id,
        })
    }

    // Standard GPT-2 / Llama4 byte-level BPE unicode mapping (256 entries)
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

    /// Special-token-aware true Llama-4 BPE encoder.
    /// Control tokens (`<|...|>`) are ALWAYS matched atomically before BPE.
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        const SPECIALS: &[&str] = &[
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|eom|>",
            "<|patch|>",
            "<|video|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|image_pad|>",
        ];
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut rest = text;
        while !rest.is_empty() {
            let mut best_pos = rest.len();
            let mut best_sp: Option<&str> = None;
            for &sp in SPECIALS {
                if let Some(p) = rest.find(sp) {
                    if p < best_pos {
                        best_pos = p;
                        best_sp = Some(sp);
                    }
                }
            }
            if best_pos > 0 {
                self.encode_bpe_plain(&rest[..best_pos], &mut out);
            }
            if let Some(sp) = best_sp {
                if let Some(&id) = self.token_to_id.get(sp) {
                    out.push(id);
                } else {
                    self.encode_bpe_plain(sp, &mut out);
                }
                rest = &rest[best_pos + sp.len()..];
            } else {
                break;
            }
        }
        out
    }

    /// Llama-4 / o200k-style pre-tokenizer + exact rank-ordered BPE merging.
    fn encode_bpe_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut work: Vec<u32> = Vec::with_capacity(64);
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            let chunk_start = i;
            let ch = text[i..].chars().next().unwrap();

            // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
            if ch == '\'' && i + 1 < len {
                let rem = &text[i + 1..];
                let mut matched = 0usize;
                for c2 in ["re", "ve", "ll", "RE", "VE", "LL", "Re", "Ve", "Ll"] {
                    if rem.starts_with(c2) { matched = 3; break; }
                }
                if matched == 0 {
                    let b1 = bytes[i + 1].to_ascii_lowercase();
                    if matches!(b1, b's' | b't' | b'm' | b'd') {
                        matched = 2;
                    }
                }
                if matched > 0 {
                    i += matched;
                    self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                    continue;
                }
            }

            // 2. Letters, or 1 non-letter/non-number/non-newline prefix + letters
            let is_non_ln_rn = |c: char| !c.is_alphabetic() && !c.is_numeric() && c != '\r' && c != '\n';
            if ch.is_alphabetic() {
                i += ch.len_utf8();
                while i < len {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() { i += c.len_utf8(); } else { break; }
                }
                self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                continue;
            }
            if is_non_ln_rn(ch) {
                let next_i = i + ch.len_utf8();
                if next_i < len {
                    let next_c = text[next_i..].chars().next().unwrap();
                    if next_c.is_alphabetic() {
                        i = next_i + next_c.len_utf8();
                        while i < len {
                            let c = text[i..].chars().next().unwrap();
                            if c.is_alphabetic() { i += c.len_utf8(); } else { break; }
                        }
                        self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                        continue;
                    }
                }
            }

            // 3. Numbers: 1 to 3 digits at a time (\p{N}{1,3})
            if ch.is_numeric() {
                let mut cnt = 0;
                while i < len && cnt < 3 {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_numeric() {
                        i += c.len_utf8();
                        cnt += 1;
                    } else {
                        break;
                    }
                }
                self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                continue;
            }

            // 4. Optional single space + punctuation/symbols ([^\s\p{L}\p{N}]+) + trailing [\r\n]*
            if ch == ' ' && i + 1 < len {
                let next_c = text[i + 1..].chars().next().unwrap();
                if !next_c.is_whitespace() && !next_c.is_alphabetic() && !next_c.is_numeric() {
                    i += 1;
                    while i < len {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                        i += 1;
                    }
                    self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                    continue;
                }
            }
            if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                while i < len {
                    let c = text[i..].chars().next().unwrap();
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
                }
                self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                continue;
            }

            // 5. Whitespace & newlines: \s*[\r\n]+ | \s+(?!\S) | \s+
            if ch.is_whitespace() {
                let mut ws_end = i;
                let mut last_nl_end = 0usize;
                while ws_end < len {
                    let c = text[ws_end..].chars().next().unwrap();
                    if c.is_whitespace() {
                        ws_end += c.len_utf8();
                        if c == '\r' || c == '\n' {
                            last_nl_end = ws_end;
                        }
                    } else {
                        break;
                    }
                }
                if last_nl_end > 0 {
                    i = last_nl_end;
                } else if ws_end < len && ws_end - i > 1 {
                    // \s+(?!\S): leave the final whitespace char to attach to the next word/punct
                    let last_c = text[i..ws_end].chars().next_back().unwrap();
                    i = ws_end - last_c.len_utf8();
                } else {
                    i = ws_end;
                }
                self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
                continue;
            }

            // Fallback (unreachable)
            i += ch.len_utf8();
            self.bpe_chunk(&bytes[chunk_start..i], &mut work, out);
        }
    }

    #[inline]
    fn bpe_chunk(&self, chunk: &[u8], work: &mut Vec<u32>, out: &mut Vec<u32>) {
        work.clear();
        for &b in chunk {
            work.push(self.byte_to_tok[b as usize]);
        }
        if work.len() <= 1 || self.bpe_ranks.is_empty() {
            out.extend_from_slice(work);
            return;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for j in 0..work.len() - 1 {
                if let Some(&(rank, merged)) = self.bpe_ranks.get(&(work[j], work[j + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = j;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            work[best_idx] = best_merged;
            work.remove(best_idx + 1);
            if work.len() <= 1 {
                break;
            }
        }
        out.extend_from_slice(work);
    }

    pub fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        if let Some(tok) = self.id_to_token.get(id as usize) {
            if tok.starts_with("<|") && tok.ends_with("|>") {
                out.extend_from_slice(tok.as_bytes());
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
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
