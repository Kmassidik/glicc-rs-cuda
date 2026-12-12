use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

const MAX_CTX: usize = 262144;
static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    format!("call_glicc_{}", TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed))
}

fn b64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    fn fill(&mut self, n: u32) {
        while self.bit_cnt < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.bit_cnt += 8;
            self.pos += 1;
        }
    }
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 { return 0; }
        self.fill(n);
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt = self.bit_cnt.saturating_sub(n);
        v
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 0 && (l as usize) < 16 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        for i in 1..16 {
            offs[i] = total;
            total += counts[i];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 && (l as usize) < 16 {
                let idx = offs[l as usize] as usize;
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Some(Self { counts, symbols })
    }
    fn decode(&self, br: &mut BitReader) -> Option<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0usize;
        for len in 1..16 {
            code |= br.read_bits(1) as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self.symbols.get(idx + (code - first) as usize).copied();
            }
            idx += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn inflate_zlib(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 6 { return None; }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return None;
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReader::new(&data[start..]);
    let mut out = Vec::new();
    let len_base: [u16; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
    let len_ext: [u8; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
    let dist_base: [u16; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
    let dist_ext: [u8; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
    let cl_order: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

    loop {
        let bfinal = br.read_bits(1);
        let btype = br.read_bits(2);
        if btype == 0 {
            br.align_byte();
            let len = br.read_bits(16) as usize;
            let _nlen = br.read_bits(16);
            for _ in 0..len {
                out.push(br.read_bits(8) as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tab, dist_tab) = if btype == 1 {
                let mut ll = vec![8u8; 288];
                for i in 144..256 { ll[i] = 9; }
                for i in 256..280 { ll[i] = 7; }
                let dl = vec![5u8; 32];
                (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
            } else {
                let hlit = br.read_bits(5) as usize + 257;
                let hdist = br.read_bits(5) as usize + 1;
                let hclen = br.read_bits(4) as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[cl_order[i]] = br.read_bits(3) as u8;
                }
                let cl_tab = HuffTable::build(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_tab.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2) as usize + 3;
                            let prev = *lens.last()?;
                            for _ in 0..rep { lens.push(prev); }
                        }
                        17 => {
                            let rep = br.read_bits(3) as usize + 3;
                            for _ in 0..rep { lens.push(0); }
                        }
                        18 => {
                            let rep = br.read_bits(7) as usize + 11;
                            for _ in 0..rep { lens.push(0); }
                        }
                        _ => return None,
                    }
                }
                (HuffTable::build(&lens[..hlit])?, HuffTable::build(&lens[hlit..hlit + hdist])?)
            };
            loop {
                let sym = lit_tab.decode(&mut br)? as usize;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = sym - 257;
                    let length = len_base[li] as usize + br.read_bits(len_ext[li] as u32) as usize;
                    let di = dist_tab.decode(&mut br)? as usize;
                    if di >= 30 { return None; }
                    let dist = dist_base[di] as usize + br.read_bits(dist_ext[di] as u32) as usize;
                    if dist == 0 || dist > out.len() { return None; }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                } else {
                    return None;
                }
            }
        } else {
            return None;
        }
        if bfinal != 0 { break; }
    }
    Some(out)
}

fn classify_rgb_color(r: u8, g: u8, b: u8) -> &'static str {
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;
    let max_c = rf.max(gf).max(bf);
    let min_c = rf.min(gf).min(bf);
    let delta = max_c - min_c;
    if max_c < 35.0 { return "black"; }
    if min_c > 220.0 { return "white"; }
    if delta < 25.0 { return "gray"; }
    if rf >= gf && rf >= bf {
        if gf > 160.0 && bf < 80.0 { "yellow" }
        else if gf > 100.0 && bf < 80.0 { "orange" }
        else if bf > 140.0 { "magenta" }
        else { "red" }
    } else if gf >= rf && gf >= bf {
        if bf > 160.0 && rf < 80.0 { "cyan" }
        else { "green" }
    } else {
        if rf > 140.0 { "purple" }
        else { "blue" }
    }
}

/// Pure-Rust CPU-only PNG Vision analyzer (0 MiB GPU VRAM).
fn analyze_data_url_image(url: &str) -> String {
    let Some(comma) = url.find(',') else {
        return "[Image attached]".to_string();
    };
    let bytes = b64_decode(&url[comma + 1..]);
    if bytes.len() < 33 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return format!("[Image attached ({} bytes)]", bytes.len());
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut color_type = 2u8;
    let mut idat = Vec::new();
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos+1], bytes[pos+2], bytes[pos+3]]) as usize;
        let ctype = &bytes[pos+4..pos+8];
        let dstart = pos + 8;
        let dend = (dstart + len).min(bytes.len());
        if ctype == b"IHDR" && len >= 13 && dend <= bytes.len() {
            width = u32::from_be_bytes([bytes[dstart], bytes[dstart+1], bytes[dstart+2], bytes[dstart+3]]) as usize;
            height = u32::from_be_bytes([bytes[dstart+4], bytes[dstart+5], bytes[dstart+6], bytes[dstart+7]]) as usize;
            color_type = bytes[dstart + 9];
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(&bytes[dstart..dend]);
        } else if ctype == b"IEND" {
            break;
        }
        pos = dstart + len + 4;
    }
    let bpp: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        4 => 2, // Gray+Alpha
        6 => 4, // RGBA
        _ => 3,
    };
    let Some(raw) = inflate_zlib(&idat) else {
        return format!("[Image: {width}x{height} PNG]");
    };
    let stride = width * bpp;
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut sum_r: u64 = 0;
    let mut sum_g: u64 = 0;
    let mut sum_b: u64 = 0;
    let mut count: u64 = 0;
    let mut rpos = 0usize;
    for _y in 0..height {
        if rpos + 1 + stride > raw.len() { break; }
        let filter = raw[rpos];
        rpos += 1;
        let row = &raw[rpos..rpos + stride];
        rpos += stride;
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let recon = match filter {
                0 => row[i],
                1 => row[i].wrapping_add(a),
                2 => row[i].wrapping_add(b),
                3 => row[i].wrapping_add((((a as u16) + (b as u16)) / 2) as u8),
                4 => {
                    let p = a as i32 + b as i32 - c as i32;
                    let pa = (p - a as i32).abs();
                    let pb = (p - b as i32).abs();
                    let pc = (p - c as i32).abs();
                    let pr = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
                    row[i].wrapping_add(pr)
                }
                _ => row[i],
            };
            cur[i] = recon;
        }
        for x in 0..width {
            let base = x * bpp;
            let (r, g, b) = match color_type {
                0 | 4 => (cur[base], cur[base], cur[base]),
                _ => (cur[base], cur[base + 1], cur[base + 2]),
            };
            sum_r += r as u64;
            sum_g += g as u64;
            sum_b += b as u64;
            count += 1;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    if count == 0 {
        return format!("[Image: {width}x{height} PNG]");
    }
    let avg_r = (sum_r / count) as u8;
    let avg_g = (sum_g / count) as u8;
    let avg_b = (sum_b / count) as u8;
    let color = classify_rgb_color(avg_r, avg_g, avg_b);
    format!("[Image: {width}x{height} PNG, dominant color: {color}, average RGB=({avg_r}, {avg_g}, {avg_b})]")
}

/// Encode a `data:image/...;base64,...` URL into bit-exact `[n_tokens, 2048]` f32 vision embeddings
/// using the standalone CPU `glicc-vision-enc` helper (`mmproj-BF16.gguf`, 0 MiB GPU VRAM).
fn encode_data_url_vision(url: &str) -> Option<(Vec<f32>, usize)> {
    let b64 = url.split_once("base64,").map(|(_, b)| b)?;
    let bytes = b64_decode(b64);
    if bytes.len() < 16 {
        return None;
    }
    let bin = "/root/Desktop/selfhostllm/engines/glicc-rs-cuda/glicc-vision-enc";
    let mmproj = std::env::var("GLICC_MMPROJ_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/qwen4-35b-a3b-unsloth/mmproj-BF16.gguf".to_string()
    });
    let model = std::env::var("GLICC_MODEL_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/qwen4-35b-a3b-ora/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf".to_string()
    });
    let in_path = "/tmp/glicc_vis_in.img";
    let out_path = "/tmp/glicc_vis_out.bin";
    std::fs::write(in_path, &bytes).ok()?;
    let status = std::process::Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "0")
        .env("GLICC_VISION_GPU", "1")
        .args([&model, &mmproj, in_path, out_path])
        .status()
        .ok();
    let ok = status.map(|st| st.success()).unwrap_or(false);
    if !ok {
        let fb = std::process::Command::new(bin)
            .args([&model, &mmproj, in_path, out_path])
            .status()
            .ok()?;
        if !fb.success() {
            return None;
        }
    }
    let raw = std::fs::read(out_path).ok()?;
    if raw.len() < 8 {
        return None;
    }
    let n_tokens = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let n_embd = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if n_tokens == 0 || n_embd != 2048 || raw.len() < 8 + n_tokens * n_embd * 4 {
        return None;
    }
    let mut embd = Vec::with_capacity(n_tokens * n_embd);
    for chunk in raw[8..8 + n_tokens * n_embd * 4].chunks_exact(4) {
        embd.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some((embd, n_tokens))
}

fn extract_content_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for part in arr {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                } else if part.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                    let url = part
                        .get("image_url")
                        .and_then(|u| u.get("url").or(Some(u)))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str("__GLICC_IMG_URL__");
                    out.push_str(url);
                    out.push_str("__END_GLICC_IMG_URL__");
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Render OpenAI Chat Completions JSON into Qwen4's exact ChatML + native XML tool template.
fn render_qwen4_chatml(req: &Value) -> String {
    let mut prompt = String::new();
    let tools = req.get("tools").and_then(|v| v.as_array());
    let messages = req.get("messages").and_then(|v| v.as_array());

    // Extract first system message (if any) so we emit a SINGLE <|im_start|>system block
    let mut sys_text = String::new();
    let mut start_idx = 0usize;
    if let Some(msgs) = messages {
        if let Some(first) = msgs.first() {
            if first.get("role").and_then(|v| v.as_str()) == Some("system") {
                sys_text = extract_content_text(first.get("content").unwrap_or(&Value::Null));
                start_idx = 1;
            }
        }
    }

    if !sys_text.is_empty() || tools.map_or(false, |t| !t.is_empty()) {
        prompt.push_str("<|im_start|>system\n");
        if !sys_text.is_empty() {
            prompt.push_str(&sys_text);
        } else {
            prompt.push_str("You are a helpful AI assistant.");
        }
        if let Some(t_arr) = tools {
            if !t_arr.is_empty() {
                prompt.push_str("\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
                for t in t_arr {
                    prompt.push_str(&serde_json::to_string(t).unwrap_or_default());
                    prompt.push('\n');
                }
                prompt.push_str("</tools>\n\nYou MUST ONLY call functions whose exact case-sensitive name appears in <tools> above.\nFor each function call, wrap it in <tool_call></tool_call> XML tags using this exact format:\n<tool_call>\n<function=EXACT_TOOL_NAME>\n<parameter=PARAM_NAME>\nvalue\n</parameter>\n</function>\n</tool_call>");
            }
        }
        prompt.push_str("<|im_end|>\n");
    }

    if let Some(msgs) = messages {
        for msg in msgs.iter().skip(start_idx) {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = extract_content_text(msg.get("content").unwrap_or(&Value::Null));
            match role {
                "tool" => {
                    prompt.push_str("<|im_start|>user\n<tool_response>\n");
                    prompt.push_str(&content);
                    prompt.push_str("\n</tool_response><|im_end|>\n");
                }
                "assistant" => {
                    prompt.push_str("<|im_start|>assistant\n");
                    if !content.is_empty() {
                        prompt.push_str(&content);
                    }
                    // Render previous assistant tool_calls in Qwen4 native XML format!
                    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            if let Some(func) = tc.get("function") {
                                let fname = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                let args_raw = func.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                                if !content.is_empty() {
                                    prompt.push('\n');
                                }
                                prompt.push_str("<tool_call>\n<function=");
                                prompt.push_str(fname);
                                prompt.push_str(">\n");
                                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(args_raw) {
                                    for (k, v) in map {
                                        prompt.push_str("<parameter=");
                                        prompt.push_str(&k);
                                        prompt.push_str(">\n");
                                        match v {
                                            Value::String(s) => prompt.push_str(&s),
                                            other => prompt.push_str(&other.to_string()),
                                        }
                                        prompt.push_str("\n</parameter>\n");
                                    }
                                }
                                prompt.push_str("</function>\n</tool_call>");
                            }
                        }
                    }
                    prompt.push_str("<|im_end|>\n");
                }
                _ => {
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(&content);
                    prompt.push_str("<|im_end|>\n");
                }
            }
        }
    }

    if prompt.is_empty() {
        let p = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("Hello!");
        prompt.push_str(&format!("<|im_start|>user\n{p}<|im_end|>\n"));
    }

    // Multi-turn repeated-tool-call loop breaker: inspect last 4 assistant messages with
    // tool_calls to catch both exact 2x repeats and period-2 / near-duplicate (>=3x) loops.
    if let Some(msgs) = req.get("messages").and_then(|m| m.as_array()) {
        let mut last_four: Vec<(String, String)> = Vec::new();
        for msg in msgs.iter().rev() {
            if msg.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    if let Some(tc0) = tcs.first() {
                        let name = tc0.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let args = tc0.get("function").and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        if !name.is_empty() {
                            last_four.push((name, args));
                            if last_four.len() == 4 { break; }
                        }
                    }
                }
            }
        }
        let exact_dup = last_four.len() >= 2 && last_four[0] == last_four[1];
        let mut near_dup: Option<(String, usize)> = None;
        if !exact_dup && last_four.len() >= 3 {
            let mut counts: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
            for (n, a) in &last_four {
                if n == "write" || n == "edit" {
                    continue;
                }
                let prefix: String = a.chars().take(32).collect();
                let c = counts.entry((n.clone(), prefix)).or_insert(0);
                *c += 1;
                if *c >= 3 {
                    near_dup = Some((n.clone(), *c));
                    break;
                }
            }
        }
        let last_is_user = messages.and_then(|v| v.last()).and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("user");
        if !last_is_user && exact_dup {
            println!("[ToolLoopGuard] Repeated tool_call detected: name={}, injected loop-break nudge", last_four[0].0);
            prompt.push_str("<|im_start|>user\n[System: You already called that exact tool with the same arguments twice and it did not advance the task. Do NOT repeat that tool call — proceed directly to writing the final answer/code.]<|im_end|>\n");
        } else if !last_is_user {
            if let Some((name, count)) = near_dup {
                println!("[ToolLoopGuard] Near-duplicate tool loop detected (count={count}, name={name}), breaking loop");
                prompt.push_str("<|im_start|>user\n[System: You already called that tool with nearly identical arguments 3+ times. Stop calling tools now and immediately output the complete final answer/code.]<|im_end|>\n");
            }
        }
    }

    prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    prompt
}

fn strip_think(text: &str) -> String {
    if let Some(end) = text.find("</think>") {
        text[end + 8..].trim_start().to_string()
    } else {
        text.to_string()
    }
}

/// Escape a string for insertion inside an already-open JSON string literal (RFC 8259 exact).
fn json_escape_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

/// Find `<function=`, `<fuction=`, `<func=`, or `<fn=` tag and return (start_idx, prefix_len).
fn find_func_tag(s: &str) -> Option<(usize, usize)> {
    let tags = ["<function=", "<fuction=", "<func=", "<fn="];
    let mut best: Option<(usize, usize)> = None;
    for tag in tags {
        if let Some(idx) = s.find(tag) {
            if best.map_or(true, |(b, _)| idx < b) {
                best = Some((idx, tag.len()));
            }
        }
    }
    best
}

/// Sanitize a parsed tool name (strip any leading `*= ` prefix) and validate against declared tools.
fn sanitize_tool_name(raw: &str, declared: &[String]) -> Option<String> {
    let mut s = raw.trim().trim_matches('"').trim_matches('\'').trim();
    if let Some(eq) = s.rfind('=') {
        s = s[eq + 1..].trim();
    }
    if s.is_empty() {
        return None;
    }
    if declared.is_empty() {
        return Some(s.to_string());
    }
    if let Some(exact) = declared.iter().find(|d| d.as_str() == s) {
        return Some(exact.clone());
    }
    let sl = s.to_ascii_lowercase();
    if let Some(ci) = declared.iter().find(|d| d.to_ascii_lowercase() == sl) {
        return Some(ci.clone());
    }
    None
}

/// Parse a single `<function=NAME><parameter=KEY>VAL</parameter></function>` XML block.
fn parse_xml_function(block: &str) -> Option<(String, String)> {
    let (f_start, f_len) = find_func_tag(block)?;
    let f_after = &block[f_start + f_len..];
    let f_gt = f_after.find('>')?;
    let raw_name = f_after[..f_gt].trim();
    let fn_name = sanitize_tool_name(raw_name, &[])?;
    let body = &f_after[f_gt + 1..];
    let body = if let Some(f_end) = body.find("</function>") {
        &body[..f_end]
    } else {
        body
    };
    let mut params = serde_json::Map::new();
    let mut p_cur = body;
    while let Some(p_start) = p_cur.find("<parameter=") {
        let p_after = &p_cur[p_start + 11..];
        let Some(p_gt) = p_after.find('>') else { break };
        let p_name = p_after[..p_gt].trim().to_string();
        let v_after = &p_after[p_gt + 1..];
        let (p_val, next_p) = if let Some(p_end) = v_after.find("</parameter>") {
            (v_after[..p_end].trim(), &v_after[p_end + 12..])
        } else {
            (v_after.trim(), "")
        };
        // Typed JSON value if valid boolean/number/null/object/array, else string
        let jv = match serde_json::from_str::<Value>(p_val) {
            Ok(v) if !matches!(v, Value::String(_)) => v,
            _ => Value::String(p_val.to_string()),
        };
        params.insert(p_name, jv);
        p_cur = next_p;
    }
    Some((fn_name, Value::Object(params).to_string()))
}

/// Parse ALL Qwen4 `<tool_call>...</tool_call>`, `<tool_use_block>...</tool_use_block>`,
/// or bare `<function=...>...</function>` blocks.
fn parse_all_tool_calls(text: &str) -> Vec<(String, String)> {
    let normalized = text
        .replace("<tool_use_block>", "<tool_call>")
        .replace("</tool_use_block>", "</tool_call>");
    let mut results = Vec::new();
    let mut rest = normalized.as_str();
    while let Some(s) = rest.find("<tool_call>") {
        let after = &rest[s + 11..];
        let (block, next_rest) = if let Some(e) = after.find("</tool_call>") {
            (after[..e].trim(), &after[e + 12..])
        } else {
            (after.trim(), "")
        };
        rest = next_rest;

        // 1. Native Qwen4 XML: <function=NAME><parameter=KEY>VAL</parameter></function>
        if let Some(parsed) = parse_xml_function(block) {
            results.push(parsed);
            continue;
        }

        // 2. JSON fallback: {"name": "...", "arguments": {...}}
        if let Ok(v) = serde_json::from_str::<Value>(block) {
            if let Some(fn_name) = v.get("name").and_then(|x| x.as_str()) {
                let args_json = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                results.push((fn_name.to_string(), args_json));
            }
        }
    }

    // 3. Bare <function=NAME>...</function> fallback when no <tool_call>/<tool_use_block> wrapper was emitted
    if results.is_empty() {
        let mut bare_rest = normalized.as_str();
        while let Some((f_start, _)) = find_func_tag(bare_rest) {
            let slice = &bare_rest[f_start..];
            let (block, next_rest) = if let Some(f_end) = slice.find("</function>") {
                (&slice[..f_end + 11], &slice[f_end + 11..])
            } else {
                (slice, "")
            };
            bare_rest = next_rest;
            if let Some(parsed) = parse_xml_function(block) {
                results.push(parsed);
            }
        }
    }

    results
}

fn send_sse_chunk(stream: &mut std::net::TcpStream, payload: &Value) -> bool {
    let line = format!("data: {}\n\n", payload);
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn send_sse_content(stream: &mut std::net::TcpStream, sent_role: &mut bool, text: &str) -> bool {
    if text.is_empty() {
        return true;
    }
    let delta = if !*sent_role {
        *sent_role = true;
        json!({"role": "assistant", "content": text})
    } else {
        json!({"content": text})
    };
    send_sse_chunk(
        stream,
        &json!({
            "id": "glicc-1",
            "object": "chat.completion.chunk",
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
        }),
    )
}

fn send_json_response(stream: &mut std::net::TcpStream, status: &str, body: &Value) {
    let s = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
        s.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

#[derive(Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub presence_penalty: f32,
    pub seed: u64,
    pub vision_embd: Option<Vec<f32>>,
    pub vision_n_tokens: usize,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self { temperature: 0.7, top_p: 0.8, top_k: 40, presence_penalty: 0.2, seed: 0, vision_embd: None, vision_n_tokens: 0 }
    }
}

pub fn serve_openai_live<C, F>(bind_addr: &str, count_tokens_fn: C, generate_stream_fn: F)
where
    C: Fn(&str) -> usize + Send + Sync + 'static,
    F: FnMut(&str, usize, SampleParams, &mut dyn FnMut(&str) -> bool) -> (String, usize, usize, f64) + Send + 'static,
{
    let listener = TcpListener::bind(bind_addr).expect("bind failed");
    println!("[glicc-serve] Threaded OpenAI SSE + Tool-Calling server (serde_json, MAX_CTX={MAX_CTX}) on http://{bind_addr}");
    let engine_lock = Arc::new(Mutex::new(generate_stream_fn));
    let token_counter = Arc::new(count_tokens_fn);

    for stream in listener.incoming().flatten() {
        let lock = Arc::clone(&engine_lock);
        let counter = Arc::clone(&token_counter);
        thread::spawn(move || {
            let mut stream = stream;
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 8192];
            let mut header_end = None;
            let mut content_len: usize = 0;

            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr_str = String::from_utf8_lossy(&req_buf[..pos]);
                        for line in hdr_str.lines() {
                            if line.to_ascii_lowercase().starts_with("content-length:") {
                                content_len = line[15..].trim().parse().unwrap_or(0);
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if req_buf.len() >= he + content_len {
                        break;
                    }
                }
            }

            let req_str = String::from_utf8_lossy(&req_buf);
            let first_line = req_str.lines().next().unwrap_or("");

            // Lock-free health & models endpoints
            if first_line.starts_with("GET /health") {
                send_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "status": "ok",
                        "engine": "glicc-rs-cuda",
                        "model": "qwen4-35b-a3b",
                        "gpus": 3,
                        "features": ["cuda-graphs", "cublas-prefill", "q8-kv-cache", "flash-decoding", "mtp-blk40", "engram", "prefix-cache", "live-sse", "tools", "reasoning-guard", "vision-cpu", "serde-json"]
                    }),
                );
                return;
            }
            if first_line.starts_with("GET /v1/models") {
                send_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "object": "list",
                        "data": [{
                            "id": "qwen4-35b-a3b",
                            "object": "model",
                            "owned_by": "glicc-rs-cuda",
                            "meta": {
                                "ftype": "IQ4_XS - 4.25 bpw",
                                "n_ctx": MAX_CTX,
                                "size": 28700000000u64
                            },
                            "architecture": {
                                "input_modalities": ["text", "image"]
                            }
                        }]
                    }),
                );
                return;
            }

            let body_str = if let Some(he) = header_end {
                String::from_utf8_lossy(&req_buf[he..]).to_string()
            } else {
                String::new()
            };

            let req_json: Value = match serde_json::from_str(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    send_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };

            let is_stream = req_json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let max_tok = req_json
                .get("max_tokens")
                .or_else(|| req_json.get("max_completion_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(2048) as usize;
            let has_tools = req_json
                .get("tools")
                .and_then(|v| v.as_array())
                .map_or(false, |a| !a.is_empty());
            let declared_tools: Vec<String> = req_json
                .get("tools")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let now_seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e3779b97f4a7c15);
            let mut sp = SampleParams {
                temperature: req_json.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                top_p: req_json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.8) as f32,
                top_k: req_json.get("top_k").and_then(|v| v.as_i64()).unwrap_or(40) as i32,
                presence_penalty: req_json.get("presence_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                seed: req_json.get("seed").and_then(|v| v.as_u64()).unwrap_or(now_seed),
                vision_embd: None,
                vision_n_tokens: 0,
            };
            let mut prompt = render_qwen4_chatml(&req_json);
            let mut sse_headers_sent = false;
            if is_stream && prompt.contains("__GLICC_IMG_URL__") {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).is_err() {
                    return;
                }
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if !send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": "qwen4-35b-a3b",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                    }),
                ) {
                    return;
                }
                sse_headers_sent = true;
            }
            if let Some(s_idx) = prompt.find("__GLICC_IMG_URL__") {
                if let Some(e_rel) = prompt[s_idx + 17..].find("__END_GLICC_IMG_URL__") {
                    let url = prompt[s_idx + 17..s_idx + 17 + e_rel].to_string();
                    let replacement = if let Some((embd, n_tok)) = encode_data_url_vision(&url) {
                        sp.vision_embd = Some(embd);
                        sp.vision_n_tokens = n_tok;
                        let mut s = String::from("<|vision_start|>");
                        for _ in 0..n_tok {
                            s.push_str("<|image_pad|>");
                        }
                        s.push_str("<|vision_end|>");
                        s
                    } else {
                        analyze_data_url_image(&url)
                    };
                    prompt.replace_range(s_idx..s_idx + 17 + e_rel + 21, &replacement);
                }
            }

            // OpenAI-standard context_length_exceeded guard BEFORE starting SSE or acquiring engine lock
            let prompt_tokens = (counter)(&prompt);
            if prompt_tokens + 256 > MAX_CTX {
                println!(
                    "[glicc-serve] REJECT context_length_exceeded: prompt_tokens={prompt_tokens} max_ctx={MAX_CTX}"
                );
                send_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({
                        "error": {
                            "message": format!("This model's maximum context length is {MAX_CTX} tokens. However, your messages resulted in {prompt_tokens} tokens. Please reduce the length of the messages."),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "context_length_exceeded"
                        }
                    }),
                );
                return;
            }

            println!(
                "[glicc-serve] START prompt_bytes={} prompt_tokens={} max_tok={} stream={} tools={}",
                prompt.len(),
                prompt_tokens,
                max_tok,
                is_stream,
                has_tools
            );

            // BUG-2 fix: send SSE headers + immediate first role chunk BEFORE acquiring engine_lock
            if is_stream && !sse_headers_sent {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).is_err() {
                    return;
                }
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if !send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": "qwen4-35b-a3b",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                    }),
                ) {
                    return;
                }
                if !send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
                    }),
                ) {
                    return;
                }
            }

            // 10-user queue hardening: send empty-delta SSE event every 2s while waiting for engine_lock,
            // resetting OpenAI SDK's first-event/next-event timers AND aborting immediately on disconnect!
            let mut last_ka = std::time::Instant::now();
            let mut gen_fn = loop {
                match lock.try_lock() {
                    Ok(guard) => break guard,
                    Err(std::sync::TryLockError::WouldBlock) => {
                        if is_stream && last_ka.elapsed() >= std::time::Duration::from_secs(2) {
                            if !send_sse_chunk(
                                &mut stream,
                                &json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
                                }),
                            ) {
                                println!("[glicc-serve] ABORTED queued SSE client (disconnected while waiting)");
                                return;
                            }
                            last_ka = std::time::Instant::now();
                        }
                        thread::sleep(std::time::Duration::from_millis(100));
                    }
                    Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                }
            };
            let t_start = std::time::Instant::now();

            if is_stream {
                let mut sent_role = true;
                let mut in_tool = false;
                let mut bare_function = false;
                let mut sent_tool_hdr = false;
                let mut stream_pos: usize = 0;
                let mut in_param = false;
                let mut param_count: usize = 0;
                let mut streamed_args_started = false;
                let mut streamed_args_closed = false;
                let mut streamed_tool_name = String::new();
                let mut pending = String::new();
                let mut tool_buf = String::new();
                let mut ttft_ms: f64 = 0.0;
                let mut last_ev = std::time::Instant::now();
                const TAG: &str = "<tool_call>";

                let mut on_piece = |piece: &str| -> bool {
                    if piece == "\x00" {
                        if last_ev.elapsed() >= std::time::Duration::from_secs(2) {
                            if !send_sse_chunk(
                                &mut stream,
                                &json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
                                }),
                            ) {
                                return false;
                            }
                            last_ev = std::time::Instant::now();
                        } else if stream.write_all(b": keepalive\n\n").is_err() {
                            return false;
                        }
                        return true;
                    }
                    if piece.is_empty() {
                        return true;
                    }
                    if ttft_ms == 0.0 {
                        ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                    }
                    if in_tool {
                        tool_buf.push_str(piece);
                        if last_ev.elapsed() >= std::time::Duration::from_secs(2) {
                            if !send_sse_chunk(
                                &mut stream,
                                &json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
                                }),
                            ) {
                                return false;
                            }
                            last_ev = std::time::Instant::now();
                        }
                        // Emit real tool_calls[0] header with opening "{" as soon as <function=NAME> closes
                        if !sent_tool_hdr {
                            if let Some((fs, flen)) = find_func_tag(&tool_buf) {
                                let after = &tool_buf[fs + flen..];
                                if let Some(gt) = after.find('>') {
                                    if let Some(fname) = sanitize_tool_name(&after[..gt], &declared_tools) {
                                        if !send_sse_chunk(
                                            &mut stream,
                                            &json!({
                                                "id": "glicc-1",
                                                "object": "chat.completion.chunk",
                                                "model": "qwen4-35b-a3b",
                                                "choices": [{
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [{
                                                            "index": 0,
                                                            "id": next_tool_call_id(),
                                                            "type": "function",
                                                            "function": {"name": fname, "arguments": "{"}
                                                        }]
                                                    },
                                                    "finish_reason": null
                                                }]
                                            }),
                                        ) {
                                            return false;
                                        }
                                        sent_tool_hdr = true;
                                        streamed_args_started = true;
                                        streamed_tool_name = fname;
                                        stream_pos = fs + flen + gt + 1;
                                        last_ev = std::time::Instant::now();
                                    }
                                }
                            }
                        }
                        // Incrementally stream <parameter=KEY>VALUE</parameter> as JSON argument deltas!
                        if sent_tool_hdr && !streamed_args_closed {
                            let mut arg_delta = String::new();
                            loop {
                                let rem = &tool_buf[stream_pos..];
                                if !in_param {
                                    if let Some(ps) = rem.find("<parameter=") {
                                        let pa = &rem[ps + 11..];
                                        if let Some(pgt) = pa.find('>') {
                                            let pname = pa[..pgt].trim();
                                            if param_count > 0 { arg_delta.push(','); }
                                            arg_delta.push('"');
                                            arg_delta.push_str(&json_escape_inner(pname));
                                            arg_delta.push_str("\":\"");
                                            param_count += 1;
                                            in_param = true;
                                            stream_pos += ps + 11 + pgt + 1;
                                            if tool_buf[stream_pos..].starts_with('\n') {
                                                stream_pos += 1;
                                            }
                                            continue;
                                        }
                                        break;
                                    } else if rem.contains("</function>") || rem.contains("</tool_call>") || rem.contains("</tool_use_block>") {
                                        arg_delta.push('}');
                                        streamed_args_closed = true;
                                        break;
                                    } else {
                                        break;
                                    }
                                } else {
                                    if let Some(pe) = rem.find("</parameter>") {
                                        let val = rem[..pe].strip_suffix('\n').unwrap_or(&rem[..pe]);
                                        arg_delta.push_str(&json_escape_inner(val));
                                        arg_delta.push('"');
                                        stream_pos += pe + 12;
                                        in_param = false;
                                        continue;
                                    } else if rem.len() > 24 {
                                        let mut cut = rem.len() - 16;
                                        while cut > 0 && !rem.is_char_boundary(cut) { cut -= 1; }
                                        if cut > 0 {
                                            arg_delta.push_str(&json_escape_inner(&rem[..cut]));
                                            stream_pos += cut;
                                        }
                                        break;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            if !arg_delta.is_empty() {
                                if !send_sse_chunk(
                                    &mut stream,
                                    &json!({
                                        "id": "glicc-1",
                                        "object": "chat.completion.chunk",
                                        "model": "qwen4-35b-a3b",
                                        "choices": [{
                                            "index": 0,
                                            "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": arg_delta } }] },
                                            "finish_reason": null
                                        }]
                                    }),
                                ) {
                                    println!("[glicc-serve] ABORTED in_tool generation (client disconnected)");
                                    return false;
                                }
                                last_ev = std::time::Instant::now();
                            }
                        }
                        if tool_buf.contains("</tool_call>")
                            || tool_buf.contains("</tool_use_block>")
                            || (bare_function && tool_buf.contains("</function>"))
                        {
                            return false;
                        }
                        // Send live tool_calls[0] empty-arguments delta every 2s to reset omp's stall timer
                        // AND immediately abort if client disconnects!
                        if last_ev.elapsed() >= std::time::Duration::from_secs(2) {
                            let hb = if sent_tool_hdr {
                                json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ""}}]}, "finish_reason": null}]
                                })
                            } else {
                                json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
                                })
                            };
                            if !send_sse_chunk(&mut stream, &hb) {
                                println!("[glicc-serve] ABORTED in_tool generation (client disconnected)");
                                return false;
                            }
                            last_ev = std::time::Instant::now();
                        }
                        return true;
                    }
                    if has_tools {
                        pending.push_str(piece);
                        let found_tag: Option<(usize, bool)> = [
                            (pending.find(TAG), false),
                            (pending.find("<tool_use_block>"), false),
                            (pending.find("<function="), true),
                        ]
                        .into_iter()
                        .filter_map(|(pos, is_bare)| pos.map(|p| (p, is_bare)))
                        .min_by_key(|(p, _)| *p);
                        if let Some((pos, is_bare)) = found_tag {
                            let before = pending[..pos].to_string();
                            if !send_sse_content(&mut stream, &mut sent_role, &before) {
                                return false;
                            }
                            tool_buf.push_str(&pending[pos..]);
                            pending.clear();
                            in_tool = true;
                            bare_function = is_bare;
                            if tool_buf.contains("</tool_call>")
                                || tool_buf.contains("</tool_use_block>")
                                || (bare_function && tool_buf.contains("</function>"))
                            {
                                return false;
                            }
                            return true;
                        }
                        let mut keep = 0usize;
                        for tag in [TAG, "<tool_use_block>", "<function="] {
                            for k in 1..tag.len().min(pending.len() + 1) {
                                if pending.ends_with(&tag[..k]) {
                                    keep = keep.max(k);
                                }
                            }
                        }
                        let flush_len = pending.len() - keep;
                        if flush_len > 0 {
                            let to_send = pending[..flush_len].to_string();
                            pending = pending[flush_len..].to_string();
                            return send_sse_content(&mut stream, &mut sent_role, &to_send);
                        }
                        return true;
                    }
                    send_sse_content(&mut stream, &mut sent_role, piece)
                };

                let (_full, n_prompt, n_tok, tps) = (gen_fn)(&prompt, max_tok, sp, &mut on_piece);
                if !pending.is_empty() {
                    let _ = send_sse_content(&mut stream, &mut sent_role, &pending);
                }
                println!(
                    "[glicc-serve] DONE SSE prompt_bytes={} -> {} toks @ {:.2} tok/s (tool={})",
                    prompt.len(),
                    n_tok,
                    tps,
                    in_tool
                );

                let mut finish_reason = "stop";
                if in_tool {
                    if streamed_args_started {
                        let mut tail_delta = String::new();
                        if in_param {
                            let rem = &tool_buf[stream_pos..];
                            let val = rem.split("</parameter>").next().unwrap_or(rem);
                            let val = val.strip_suffix('\n').unwrap_or(val);
                            tail_delta.push_str(&json_escape_inner(val));
                            tail_delta.push('"');
                        }
                        if !streamed_args_closed {
                            tail_delta.push('}');
                        }
                        if !tail_delta.is_empty() {
                            let _ = send_sse_chunk(
                                &mut stream,
                                &json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": tail_delta } }] },
                                        "finish_reason": null
                                    }]
                                }),
                            );
                        }
                        println!("[glicc-serve] TOOL_CALL[0] (streamed) name={streamed_tool_name} raw_len={}", tool_buf.len());
                        finish_reason = "tool_calls";
                    } else {
                        let calls: Vec<(String, String)> = parse_all_tool_calls(&tool_buf)
                            .into_iter()
                            .filter_map(|(n, a)| sanitize_tool_name(&n, &declared_tools).map(|ok_n| (ok_n, a)))
                            .collect();
                        if !calls.is_empty() {
                            finish_reason = "tool_calls";
                            for (idx, (fn_name, fn_args)) in calls.iter().enumerate() {
                                println!("[glicc-serve] TOOL_CALL[{idx}] name={fn_name} args_len={} head={:?}", fn_args.len(), &fn_args[..fn_args.len().min(120)]);
                                let tc_obj = json!({
                                    "index": idx,
                                    "id": next_tool_call_id(),
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": fn_args}
                                });
                                let _ = send_sse_chunk(
                                    &mut stream,
                                    &json!({
                                        "id": "glicc-1",
                                        "object": "chat.completion.chunk",
                                        "model": "qwen4-35b-a3b",
                                        "choices": [{
                                            "index": 0,
                                            "delta": { "tool_calls": [tc_obj] },
                                            "finish_reason": null
                                        }]
                                    }),
                                );
                            }
                        } else {
                            let _ = send_sse_content(&mut stream, &mut sent_role, &tool_buf);
                        }
                    }
                }

                let _ = send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                    }),
                );
                let _ = send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": n_prompt,
                            "completion_tokens": n_tok,
                            "total_tokens": n_prompt + n_tok
                        },
                        "timings": {
                            "prompt_n": n_prompt,
                            "predicted_n": n_tok,
                            "prompt_ms": (ttft_ms * 10.0).round() / 10.0,
                            "predicted_per_second": (tps * 100.0).round() / 100.0
                        }
                    }),
                );
                let _ = stream.write_all(b"data: [DONE]\n\n");
            } else {
                let mut noop = |_p: &str| -> bool { true };
                let (full, n_prompt, n_tok, tps) = (gen_fn)(&prompt, max_tok, sp, &mut noop);
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[glicc-serve] DONE JSON prompt_bytes={} -> {} toks @ {:.2} tok/s",
                    prompt.len(),
                    n_tok,
                    tps
                );
                let clean = strip_think(&full);
                let calls: Vec<(String, String)> = if has_tools {
                    parse_all_tool_calls(&clean)
                        .into_iter()
                        .filter_map(|(n, a)| sanitize_tool_name(&n, &declared_tools).map(|ok_n| (ok_n, a)))
                        .collect()
                } else {
                    Vec::new()
                };
                let usage = json!({
                    "prompt_tokens": n_prompt,
                    "completion_tokens": n_tok,
                    "total_tokens": n_prompt + n_tok
                });
                let timings = json!({
                    "prompt_n": n_prompt,
                    "predicted_n": n_tok,
                    "prompt_ms": (ttft_ms * 10.0).round() / 10.0,
                    "predicted_per_second": (tps * 100.0).round() / 100.0
                });

                if !calls.is_empty() {
                    let tc_arr: Vec<Value> = calls
                        .iter()
                        .enumerate()
                        .map(|(idx, (fn_name, fn_args))| {
                            json!({
                                "id": next_tool_call_id(),
                                "type": "function",
                                "function": {"name": fn_name, "arguments": fn_args}
                            })
                        })
                        .collect();
                    send_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "id": "glicc-1",
                            "object": "chat.completion",
                            "model": "qwen4-35b-a3b",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": null, "tool_calls": tc_arr},
                                "finish_reason": "tool_calls"
                            }],
                            "usage": usage,
                            "timings": timings
                        }),
                    );
                } else {
                    send_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "id": "glicc-1",
                            "object": "chat.completion",
                            "model": "qwen4-35b-a3b",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": clean},
                                "finish_reason": "stop"
                            }],
                            "usage": usage,
                            "timings": timings
                        }),
                    );
                }
            }
        });
    }
}
