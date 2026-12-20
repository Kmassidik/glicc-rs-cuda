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
        "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf".to_string()
    });
    let model = std::env::var("GLICC_MODEL_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf".to_string()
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

/// Compiled GGUF `tokenizer.chat_template` executed natively in Rust via `minijinja` + `pycompat`
/// (matching `llama-server --jinja` fidelity with zero C++ template engine dependency).
pub struct GgufJinjaTemplate {
    env: Option<minijinja::Environment<'static>>,
    bos_token: String,
}

impl GgufJinjaTemplate {
    pub fn new(raw_template: Option<&str>, bos_token: &str) -> Self {
        let env = raw_template.and_then(|raw| {
            // Strip Hugging Face training-only `{% generation %}` / `{% endgeneration %}` markers
            let cleaned = raw
                .replace("{%- generation -%}", "")
                .replace("{%- generation %}", "")
                .replace("{% generation -%}", "")
                .replace("{% generation %}", "")
                .replace("{%- endgeneration -%}", "")
                .replace("{%- endgeneration %}", "")
                .replace("{% endgeneration -%}", "")
                .replace("{% endgeneration %}", "");
            let mut e = minijinja::Environment::new();
            e.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            e.add_function(
                "raise_exception",
                |msg: String| -> std::result::Result<String, minijinja::Error> {
                    Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        msg,
                    ))
                },
            );
            match e.add_template_owned("chat".to_string(), cleaned) {
                Ok(()) => {
                    println!(
                        "[MiniJinja] Compiled GGUF tokenizer.chat_template ({} bytes) OK",
                        raw.len()
                    );
                    Some(e)
                }
                Err(err) => {
                    eprintln!("[MiniJinja] Template compile fallback: {err}");
                    None
                }
            }
        });
        Self {
            env,
            bos_token: bos_token.to_string(),
        }
    }

    pub fn render(&self, req: &Value) -> String {
        let Some(ref env) = self.env else {
            return render_muse_chat_template(req);
        };
        let Some(raw_msgs) = req.get("messages").and_then(|v| v.as_array()) else {
            return render_muse_chat_template(req);
        };
        if raw_msgs.is_empty() {
            return render_muse_chat_template(req);
        }

        let tools_arr = req
            .get("tools")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty());
        let has_tools = tools_arr.is_some();

        // 1. Pre-filter empty historical assistant turns + deserialize string tool_call arguments to JSON dicts
        let mut clean_msgs: Vec<Value> = Vec::with_capacity(raw_msgs.len() + 1);
        for msg in raw_msgs {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if role == "assistant" {
                let has_tc = msg
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map_or(false, |a| !a.is_empty());
                if !has_tc {
                    let c = extract_content_text(msg.get("content").unwrap_or(&Value::Null));
                    if c.trim().is_empty() {
                        continue;
                    }
                }
            }
            let mut m_cloned = msg.clone();
            if let Some(obj) = m_cloned.as_object_mut() {
                if obj.get("content").map_or(true, |v| v.is_null()) {
                    obj.insert("content".to_string(), Value::String(String::new()));
                }
                if let Some(Value::Array(tcs)) = obj.get_mut("tool_calls") {
                    for tc in tcs.iter_mut() {
                        if let Some(fn_obj) = tc.get_mut("function").and_then(|f| f.as_object_mut()) {
                            let parsed_args = match fn_obj.get("arguments") {
                                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                                    .ok()
                                    .filter(|v| v.is_object())
                                    .unwrap_or_else(|| json!({})),
                                Some(v) if v.is_object() => v.clone(),
                                _ => json!({}),
                            };
                            fn_obj.insert("arguments".to_string(), parsed_args);
                        }
                    }
                }
            }
            clean_msgs.push(m_cloned);
        }

        // 2. Multi-turn repeated-tool-call loop breaker
        {
            let mut last_four: Vec<(String, String)> = Vec::new();
            for msg in raw_msgs.iter().rev() {
                if msg.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        if let Some(tc0) = tcs.first() {
                            let name = tc0.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let args = tc0.get("function").and_then(|f| f.get("arguments")).map(|v| v.to_string()).unwrap_or_default();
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
                    if n == "write" || n == "edit" { continue; }
                    let prefix: String = a.chars().take(32).collect();
                    let c = counts.entry((n.clone(), prefix)).or_insert(0);
                    *c += 1;
                    if *c >= 3 {
                        near_dup = Some((n.clone(), *c));
                        break;
                    }
                }
            }
            let last_is_user = raw_msgs.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("user");
            if !last_is_user && exact_dup {
                println!("[ToolLoopGuard] Repeated tool_call detected: name={}, injected loop-break nudge", last_four[0].0);
                clean_msgs.push(json!({
                    "role": "user",
                    "content": "[System: You already called that exact tool with the same arguments twice and it did not advance the task. Do NOT repeat that tool call — proceed directly to writing the final answer/code.]"
                }));
            } else if !last_is_user {
                if let Some((name, count)) = near_dup {
                    println!("[ToolLoopGuard] Near-duplicate tool loop detected (count={count}, name={name}), breaking loop");
                    clean_msgs.push(json!({
                        "role": "user",
                        "content": "[System: You already called that tool with nearly identical arguments 3+ times. Stop calling tools now and immediately output the complete final answer/code.]"
                    }));
                }
            }
        }

        let explicit_effort = req.get("reasoning_effort").and_then(|v| v.as_str());
        let reasoning_effort = match explicit_effort {
            Some("low" | "medium" | "high" | "xhigh") => explicit_effort.unwrap(),
            _ => "low",
        };
        let resp_fmt = req.get("response_format");

        if let Ok(tmpl) = env.get_template("chat") {
            match tmpl.render(minijinja::context!(
                messages => clean_msgs,
                tools => tools_arr,
                add_generation_prompt => true,
                bos_token => &self.bos_token,
                reasoning_effort => reasoning_effort,
                response_format => resp_fmt,
            )) {
                Ok(mut rendered) => {
                    // Zero-overhead direct user reply when no tools and no explicit reasoning requested
                    if !has_tools && explicit_effort.is_none() && rendered.ends_with("<|start|>assistant") {
                        rendered.push_str(" to=user<|message|>");
                    }
                    return rendered;
                }
                Err(err) => {
                    eprintln!("[MiniJinja] Render error ({err}), using fallback renderer");
                }
            }
        }
        render_muse_chat_template(req)
    }
}

/// Neutralize literal `<|` in caller-supplied text so user/tool file contents containing
/// `<|eot|>` or `<|start|>` cannot forge Muse-Glimmer special tokens (matches Meta's Jinja `esc()`).
fn esc_muse(s: &str) -> String {
    if s.contains("<|") {
        s.replace("<|", "< |")
    } else {
        s.to_string()
    }
}

/// Render OpenAI Chat Completions JSON into Muse-Glimmer-1.5's exact native chat + ATEM tool template.
fn render_muse_chat_template(req: &Value) -> String {
    let mut prompt = String::new();
    let tools = req.get("tools").and_then(|v| v.as_array());
    let has_tools = tools.map_or(false, |t| !t.is_empty());
    let messages = req.get("messages").and_then(|v| v.as_array());

    // Extract first system/developer message (if any)
    let mut sys_text = String::new();
    let mut start_idx = 0usize;
    if let Some(msgs) = messages {
        if let Some(first) = msgs.first() {
            let r = first.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if r == "system" || r == "developer" {
                sys_text = extract_content_text(first.get("content").unwrap_or(&Value::Null));
                start_idx = 1;
            }
        }
    }

    let reasoning_effort = req
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .unwrap_or("low");
    let reasoning_strength = match reasoning_effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        _ => 8,
    };

    prompt.push_str("<|begin_of_text|><|start|>system<|message|>");
    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if !sys_text.is_empty() {
        let norm_sys = esc_muse(&sys_text)
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        sys_parts.push(norm_sys);
    }
    if let Some(t_arr) = tools {
        if !t_arr.is_empty() {
            let mut td = String::new();
            td.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
            td.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
            td.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
            td.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
            td.push_str("Here are the functions available in JSONSchema format:\n");
            td.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
            for t in t_arr {
                let fn_obj = t.get("function").unwrap_or(t);
                let fname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let fdesc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let params = fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}, "additionalProperties": false}));
                let line = json!({"name": fname, "description": fdesc, "parameters": params});
                td.push('\n');
                td.push_str(&serde_json::to_string(&line).unwrap_or_default());
            }
            td.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
            td.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
            td.push_str("to=example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
            td.push_str("Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
            sys_parts.push(td);
        }
    }
    if !sys_text.to_ascii_lowercase().contains("reasoning strength:") {
        sys_parts.push(format!("Reasoning strength: {reasoning_strength}."));
    }
    // Valid recipients block (exact Muse-Glimmer format)
    let mut rec = String::from("Use the appropriate recipient for each message:\n\n");
    rec.push_str("- \"self\": private reasoning and tool planning.\n");
    rec.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut valid_list = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if has_tools {
        let first_tool = tools
            .and_then(|a| a.first())
            .and_then(|t| t.get("function").unwrap_or(t).get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("tool");
        valid_list.push(format!("\"[func_name] (e.g., {first_tool})\""));
        rec.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    valid_list.push("\"user\"".to_string());
    rec.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n");
    rec.push_str("# Valid recipients: ");
    rec.push_str(&valid_list.join(", "));
    rec.push('.');
    sys_parts.push(rec);

    prompt.push_str(&sys_parts.join("\n\n"));
    prompt.push_str("<|eot|>");

    // Build tool_call_id -> function name map for role="tool" messages
    let mut tcid_to_name: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    if let Some(msgs) = messages {
        for m in msgs {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let (Some(id), Some(name)) = (
                        tc.get("id").and_then(|v| v.as_str()),
                        tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
                    ) {
                        tcid_to_name.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }
    }

    if let Some(msgs) = messages {
        // Pre-filter out broken/aborted empty assistant turns (`content == ""` and no `tool_calls`)
        // so existing OpenCode sessions with earlier thought-only turns never poison multi-turn history!
        let clean_msgs: Vec<&Value> = msgs
            .iter()
            .skip(start_idx)
            .filter(|msg| {
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                if role != "assistant" {
                    return true;
                }
                let has_tc = msg
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map_or(false, |a| !a.is_empty());
                if has_tc {
                    return true;
                }
                let c = extract_content_text(msg.get("content").unwrap_or(&Value::Null));
                !c.trim().is_empty()
            })
            .collect();

        for (idx, msg) in clean_msgs.iter().enumerate() {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = extract_content_text(msg.get("content").unwrap_or(&Value::Null));
            let next_is_assistant = clean_msgs
                .get(idx + 1)
                .and_then(|m| m.get("role"))
                .and_then(|v| v.as_str())
                == Some("assistant");
            match role {
                "tool" => {
                    let tname = msg
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .or_else(|| {
                            msg.get("tool_call_id")
                                .and_then(|v| v.as_str())
                                .and_then(|id| tcid_to_name.get(id).cloned())
                        })
                        .unwrap_or_else(|| "tool".to_string());
                    let safe_tname = esc_muse(&tname).replace('\r', " ").replace('\n', " ");
                    prompt.push_str("<|start|>tool ");
                    prompt.push_str(&safe_tname);
                    prompt.push_str("<|message|><tool_output name=\"");
                    prompt.push_str(&safe_tname);
                    prompt.push_str("\">\n");
                    prompt.push_str(&esc_muse(&content));
                    prompt.push_str("\n</tool_output><|eot|>");
                }
                "assistant" => {
                    let reasoning = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .map(|v| extract_content_text(v))
                        .unwrap_or_default();
                    if !reasoning.trim().is_empty() {
                        prompt.push_str("<|start|>assistant to=self<|message|>");
                        prompt.push_str(&esc_muse(&reasoning));
                        prompt.push_str("<|eom|>");
                    }
                    let tcs = msg.get("tool_calls").and_then(|v| v.as_array());
                    if let Some(tcs) = tcs {
                        if !tcs.is_empty() {
                            if !content.trim().is_empty() {
                                prompt.push_str("<|start|>assistant to=commentary<|message|>");
                                prompt.push_str(&esc_muse(&content));
                                prompt.push_str("<|eom|>");
                            }
                            let tc_end = if next_is_assistant { "<|eom|>" } else { "<|eot|>" };
                            for (i, tc) in tcs.iter().enumerate() {
                                if let Some(func) = tc.get("function") {
                                    let fname = func.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                                    let args_raw = func.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                                    prompt.push_str("<|start|>assistant to=");
                                    prompt.push_str(fname);
                                    prompt.push_str("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                                    prompt.push_str(fname);
                                    prompt.push_str("\">\n");
                                    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(args_raw) {
                                        for (k, v) in map {
                                            prompt.push_str("<atem:parameter name=\"");
                                            prompt.push_str(&k);
                                            prompt.push_str("\">");
                                            match v {
                                                Value::String(s) => prompt.push_str(&esc_muse(&s)),
                                                other => prompt.push_str(&esc_muse(&other.to_string())),
                                            }
                                            prompt.push_str("</atem:parameter>\n");
                                        }
                                    }
                                    prompt.push_str("</atem:invoke>\n</atem:function_calls>");
                                    prompt.push_str(if i + 1 == tcs.len() { tc_end } else { "<|eom|>" });
                                }
                            }
                            continue;
                        }
                    }
                    prompt.push_str("<|start|>assistant to=user<|message|>");
                    prompt.push_str(&esc_muse(&content));
                    prompt.push_str(if next_is_assistant { "<|eom|>" } else { "<|eot|>" });
                }
                _ => {
                    prompt.push_str("<|start|>");
                    prompt.push_str(role);
                    prompt.push_str("<|message|>");
                    prompt.push_str(&esc_muse(&content));
                    prompt.push_str("<|eot|>");
                }
            }
        }
    }

    if messages.map_or(true, |m| m.is_empty()) {
        let p = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("Hello!");
        prompt.push_str(&format!("<|start|>user<|message|>{p}<|eot|>"));
    }

    // Multi-turn repeated-tool-call loop breaker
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
                if n == "write" || n == "edit" { continue; }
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
            prompt.push_str("<|start|>user<|message|>[System: You already called that exact tool with the same arguments twice and it did not advance the task. Do NOT repeat that tool call — proceed directly to writing the final answer/code.]<|eot|>");
        } else if !last_is_user {
            if let Some((name, count)) = near_dup {
                println!("[ToolLoopGuard] Near-duplicate tool loop detected (count={count}, name={name}), breaking loop");
                prompt.push_str("<|start|>user<|message|>[System: You already called that tool with nearly identical arguments 3+ times. Stop calling tools now and immediately output the complete final answer/code.]<|eot|>");
            }
        }
    }

    // Open Muse-Glimmer assistant turn:
    // - With tools: `<|start|>assistant` so Muse freely routes `to=self` -> `to=<tool>` / `to=user`.
    // - Without tools: `<|start|>assistant to=user<|message|>` for instant zero-overhead direct answers (even at max_tokens=16).
    if has_tools {
        prompt.push_str("<|start|>assistant");
    } else {
        prompt.push_str("<|start|>assistant to=user<|message|>");
    }
    prompt
}

/// Split Muse-Glimmer's multi-recipient turn (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`)
/// into `(user_visible_content, tool_call_payload)`.
fn parse_muse_turn(raw: &str) -> (String, String) {
    let mut user_parts: Vec<String> = Vec::new();
    let mut tool_parts: Vec<String> = Vec::new();
    for seg in raw.split("<|eom|>") {
        let seg = seg.trim_start();
        if seg.is_empty() { continue; }
        let seg = seg.strip_prefix("<|start|>assistant").unwrap_or(seg).trim_start();
        if let Some(mpos) = seg.find("<|message|>") {
            let hdr = seg[..mpos].trim();
            let body = seg[mpos + 11..].replace("<|eot|>", "").replace("<|end_of_text|>", "");
            let recipient = hdr.strip_prefix("to=").unwrap_or(hdr).trim();
            if recipient == "self" {
                // Private reasoning: do not leak into user content (unless tool call embedded)
                if body.contains("<atem:function_calls>") || body.contains("<atem:invoke") || body.contains("<tool_call>") {
                    tool_parts.push(body);
                }
            } else if recipient == "user" || recipient == "commentary" || recipient.is_empty() {
                if body.contains("<atem:function_calls>") || body.contains("<atem:invoke") || body.contains("<tool_call>") {
                    tool_parts.push(body.clone());
                }
                user_parts.push(body);
            } else if body.contains("<atem:function_calls>")
                || body.contains("<atem:invoke")
                || body.contains("<tool_call>")
                || body.contains("<function=")
            {
                // Recipient is a tool name (e.g. to=bash, to=read)
                tool_parts.push(body);
            } else {
                user_parts.push(body);
            }
        } else {
            let cleaned = seg.replace("<|eot|>", "").replace("<|end_of_text|>", "");
            if !cleaned.is_empty() {
                if cleaned.contains("<atem:function_calls>") || cleaned.contains("<tool_call>") {
                    tool_parts.push(cleaned.clone());
                }
                user_parts.push(cleaned);
            }
        }
    }
    (user_parts.join("\n").trim().to_string(), tool_parts.join("\n"))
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
    // Single/two-char typo fallback (e.g. "wetfetch" -> "webfetch", "bsh" -> "bash").
    let mut best_match: Option<(usize, String)> = None;
    for d in declared {
        let dl = d.to_ascii_lowercase();
        let max_dist = if dl.len() >= 6 { 2 } else { 1 };
        let dist = edit_distance(&sl, &dl);
        if dist <= max_dist && best_match.as_ref().map_or(true, |(bd, _)| dist < *bd) {
            best_match = Some((dist, d.clone()));
        }
    }
    best_match.map(|(_, name)| name)
}

fn edit_distance(a: &str, b: &str) -> usize {
    // Optimal String Alignment (Damerau-Levenshtein) so adjacent transpositions like "raed"->"read" = 1.
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let m = ab.len();
    let n = bb.len();
    if m == 0 { return n; }
    if n == 0 { return m; }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m { dp[i][0] = i; }
    for j in 0..=n { dp[0][j] = j; }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if ab[i - 1] == bb[j - 1] { 0 } else { 1 };
            let mut v = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && ab[i - 1] == bb[j - 2] && ab[i - 2] == bb[j - 1] {
                v = v.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = v;
        }
    }
    dp[m][n]
}

fn parse_typed_json_scalar(vtrim: &str) -> Option<Value> {
    if vtrim.eq_ignore_ascii_case("true") {
        return Some(Value::Bool(true));
    }
    if vtrim.eq_ignore_ascii_case("false") {
        return Some(Value::Bool(false));
    }
    if vtrim.eq_ignore_ascii_case("null") || vtrim == "None" {
        return Some(Value::Null);
    }
    match serde_json::from_str::<Value>(vtrim) {
        Ok(v) if !matches!(v, Value::String(_)) => Some(v),
        _ => None,
    }
}

/// Extract `(tool_name_lower, param_name)` pairs whose JSON schema type is NOT string
/// (i.e. integer, number, boolean, array, object) — matching llama.cpp qwen3-coder.cpp.
fn extract_non_string_params(req_json: &Value) -> std::collections::HashSet<(String, String)> {
    let mut set = std::collections::HashSet::new();
    let Some(tools) = req_json.get("tools").and_then(|v| v.as_array()) else {
        return set;
    };
    for t in tools {
        let Some(f) = t.get("function") else { continue };
        let Some(fname) = f.get("name").and_then(|v| v.as_str()) else { continue };
        let fl = fname.to_ascii_lowercase();
        let Some(props) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        else {
            continue;
        };
        for (pname, pschema) in props {
            let is_non_string = match pschema.get("type") {
                Some(Value::String(ty)) => ty != "string",
                Some(Value::Array(arr)) => !arr.iter().any(|x| x.as_str() == Some("string")),
                _ => false,
            };
            if is_non_string {
                set.insert((fl.clone(), pname.clone()));
            }
        }
    }
    set
}

/// Strip at most one leading `\r?\n` and one trailing `\r?\n` (preserving code indentation, matching llama.cpp).
fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

/// Parse a single `<function=NAME><parameter=KEY>VAL</parameter></function>` XML block.
fn parse_xml_function(block: &str) -> Option<(String, String)> {
    parse_xml_function_with_schema(block, &std::collections::HashSet::new())
}

fn parse_xml_function_with_schema(
    block: &str,
    non_string_params: &std::collections::HashSet<(String, String)>,
) -> Option<(String, String)> {
    let (f_start, f_len) = find_func_tag(block)?;
    let f_after = &block[f_start + f_len..];
    let f_gt = f_after.find('>')?;
    let raw_name = f_after[..f_gt].trim();
    let fn_name = sanitize_tool_name(raw_name, &[])?;
    let fn_lower = fn_name.to_ascii_lowercase();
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
        let (raw_val, next_p) = if let Some(p_end) = v_after.find("</parameter>") {
            (&v_after[..p_end], &v_after[p_end + 12..])
        } else {
            (v_after, "")
        };
        let p_val = strip_single_edge_newlines(raw_val);
        let jv = if non_string_params.is_empty() || non_string_params.contains(&(fn_lower.clone(), p_name.clone())) {
            parse_typed_json_scalar(p_val.trim()).unwrap_or_else(|| Value::String(p_val.to_string()))
        } else {
            Value::String(p_val.to_string())
        };
        params.insert(p_name, jv);
        p_cur = next_p;
    }
    Some((fn_name, Value::Object(params).to_string()))
}

/// Parse ALL `<tool_call>...</tool_call>`, `<tool_use_block>...</tool_use_block>`,
/// Muse `<atem:function_calls>...</atem:function_calls>`, or bare `<function=...>...</function>` blocks.
fn parse_all_tool_calls(text: &str) -> Vec<(String, String)> {
    // Normalize Muse-Glimmer's native <atem:function_calls> format into canonical <tool_call> XML
    let mut normalized = text
        .replace("<tool_use_block>", "<tool_call>")
        .replace("</tool_use_block>", "</tool_call>")
        .replace("<atem:function_calls>", "<tool_call>")
        .replace("</atem:function_calls>", "</tool_call>")
        .replace("</atem:invoke>", "</function>")
        .replace("</atem:parameter>", "</parameter>");
    while let Some(pos) = normalized.find("<atem:invoke name=\"") {
        let rest = &normalized[pos + 19..];
        if let Some(q) = rest.find("\">") {
            let name = rest[..q].to_string();
            let full_end = pos + 19 + q + 2;
            normalized.replace_range(pos..full_end, &format!("<function={name}>"));
        } else { break; }
    }
    while let Some(pos) = normalized.find("<atem:parameter name=\"") {
        let rest = &normalized[pos + 22..];
        if let Some(q) = rest.find("\">") {
            let pname = rest[..q].to_string();
            let full_end = pos + 22 + q + 2;
            normalized.replace_range(pos..full_end, &format!("<parameter={pname}>"));
        } else { break; }
    }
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
            "model": "muse-glimmer-1.5",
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

pub fn serve_openai_live<C, F>(
    bind_addr: &str,
    jinja_tmpl: Arc<GgufJinjaTemplate>,
    count_tokens_fn: C,
    generate_stream_fn: F,
) where
    C: Fn(&str) -> usize + Send + Sync + 'static,
    F: FnMut(&str, usize, SampleParams, &mut dyn FnMut(&str) -> bool) -> (String, usize, usize, f64) + Send + 'static,
{
    let listener = TcpListener::bind(bind_addr).expect("bind failed");
    println!("[glicc-serve] Threaded OpenAI SSE + Tool-Calling server (minijinja + serde_json, MAX_CTX={MAX_CTX}) on http://{bind_addr}");
    let engine_lock = Arc::new(Mutex::new(generate_stream_fn));
    let token_counter = Arc::new(count_tokens_fn);

    for stream in listener.incoming().flatten() {
        let lock = Arc::clone(&engine_lock);
        let counter = Arc::clone(&token_counter);
        let jinja = Arc::clone(&jinja_tmpl);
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
                        "model": "muse-glimmer-1.5",
                        "gpus": 3,
                        "features": ["tp3_3gpu", "nccl_allreduce", "dflash2_spec", "minijinja_gguf_template", "v1_completions", "kv_snapshots_8slot_pinned", "flash_decoding_splitk", "sm86-int8-mma", "iq4-xs-repacked", "ngram-16k", "live-sse", "tools", "reasoning-stream"]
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
                            "id": "muse-glimmer-1.5",
                            "object": "model",
                            "owned_by": "glicc-rs-cuda",
                            "meta": {
                                "ftype": "IQ4_XS + DFlash-2 Q8_0 (TP=3)",
                                "n_ctx": 32768,
                                "size": 18000000000u64
                            },
                            "architecture": {
                                "input_modalities": ["text"]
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

            // Native OpenAI POST /v1/completions (legacy text completion endpoint)
            if first_line.starts_with("POST /v1/completions") {
                let raw_prompt = match req_json.get("prompt") {
                    Some(Value::String(s)) if !s.is_empty() => s.clone(),
                    Some(Value::Array(arr)) => arr.first().and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    _ => String::new(),
                };
                if raw_prompt.is_empty() {
                    send_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": "prompt must be a non-empty string", "type": "invalid_request_error"}}),
                    );
                    return;
                }
                let max_tok = req_json.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(256).clamp(1, 8192) as usize;
                let stop_seqs: Vec<String> = match req_json.get("stop") {
                    Some(Value::String(s)) => vec![s.clone()],
                    Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect(),
                    _ => vec![],
                };
                let full_prompt = format!("<|begin_of_text|>{raw_prompt}");
                let sp = SampleParams::default();
                let mut eng_guard = lock.lock().unwrap();
                if is_stream {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).is_err() { return; }
                    let mut acc = String::new();
                    let mut stop_hit = false;
                    let (_raw, _np, _ng, _tps) = (&mut *eng_guard)(&full_prompt, max_tok, sp, &mut |piece: &str| -> bool {
                        if piece == "\x00" { return true; }
                        acc.push_str(piece);
                        for st in &stop_seqs {
                            if !st.is_empty() && acc.contains(st.as_str()) {
                                stop_hit = true;
                                return false;
                            }
                        }
                        let chunk = json!({
                            "id": "cmpl-muse-1",
                            "object": "text_completion",
                            "created": 1700000000,
                            "model": "muse-glimmer-1.5",
                            "choices": [{"text": piece, "index": 0, "logprobs": null, "finish_reason": null}]
                        });
                        send_sse_chunk(&mut stream, &chunk)
                    });
                    let fin = json!({
                        "id": "cmpl-muse-1",
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": "muse-glimmer-1.5",
                        "choices": [{"text": "", "index": 0, "logprobs": null, "finish_reason": if stop_hit { "stop" } else { "length" }}]
                    });
                    let _ = send_sse_chunk(&mut stream, &fin);
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                } else {
                    let mut acc = String::new();
                    let mut stop_hit = false;
                    let (_raw, np, ng, tps) = (&mut *eng_guard)(&full_prompt, max_tok, sp, &mut |piece: &str| -> bool {
                        if piece == "\x00" { return true; }
                        acc.push_str(piece);
                        for st in &stop_seqs {
                            if !st.is_empty() {
                                if let Some(idx) = acc.find(st.as_str()) {
                                    acc.truncate(idx);
                                    stop_hit = true;
                                    return false;
                                }
                            }
                        }
                        true
                    });
                    send_json_response(&mut stream, "200 OK", &json!({
                        "id": "cmpl-muse-1",
                        "object": "text_completion",
                        "created": 1700000000,
                        "model": "muse-glimmer-1.5",
                        "choices": [{"text": acc, "index": 0, "logprobs": null, "finish_reason": if stop_hit { "stop" } else if ng >= max_tok { "length" } else { "stop" }}],
                        "usage": {"prompt_tokens": np, "completion_tokens": ng, "total_tokens": np + ng, "tokens_per_second": tps}
                    }));
                }
                return;
            }

            if req_json.get("messages").and_then(|v| v.as_array()).map_or(true, |a| a.is_empty()) {
                send_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": "messages must be a non-empty array", "type": "invalid_request_error", "code": "invalid_messages"}}),
                );
                return;
            }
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
            let non_string_params = extract_non_string_params(&req_json);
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
            let mut prompt = jinja.render(&req_json);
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
                        "model": "muse-glimmer-1.5",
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
                        "model": "muse-glimmer-1.5",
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
                        "model": "muse-glimmer-1.5",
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
                                    "model": "muse-glimmer-1.5",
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
                let mut in_param_is_json = false;
                let mut trim_param_lead = false;
                let mut param_count: usize = 0;
                let mut streamed_args_started = false;
                let mut streamed_args_closed = false;
                let mut streamed_tool_name = String::new();
                let mut pending = String::new();
                let mut tool_buf = String::new();
                // Muse-Glimmer recipient state machine:
                // 0 = Header (accumulating ` to=<recipient><|message|>`),
                // 1 = Thinking (`to=self`, streamed live via delta.reasoning_content until `<|eom|>`),
                // 2 = Content (`to=user` / `to=commentary`, streamed to delta.content)
                let mut muse_phase: u8 = if has_tools { 0 } else { 2 };
                let mut hdr_buf = String::new();
                let mut think_buf = String::new();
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
                                    "model": "muse-glimmer-1.5",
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
                    // Handle Muse-Glimmer recipient framing (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`)
                    let mut piece_owned = piece.to_string();
                    if !in_tool {
                        if muse_phase == 0 {
                            hdr_buf.push_str(&piece_owned);
                            if let Some(mpos) = hdr_buf.find("<|message|>") {
                                let hdr = hdr_buf[..mpos].trim();
                                let rest = hdr_buf[mpos + 11..].to_string();
                                let after_role = hdr
                                    .strip_prefix("<|start|>assistant")
                                    .unwrap_or(hdr)
                                    .trim();
                                let rec = after_role
                                    .strip_prefix("to=")
                                    .unwrap_or(after_role)
                                    .trim();
                                if rec == "self" {
                                    muse_phase = 1;
                                } else if has_tools
                                    && (rec == "tool" || sanitize_tool_name(rec, &declared_tools).is_some())
                                {
                                    // Direct declared tool recipient (e.g. to=bash, to=shell, to=read)
                                    in_tool = true;
                                    muse_phase = 2;
                                } else {
                                    // to=user, to=commentary, empty, or non-tool header -> visible content
                                    muse_phase = 2;
                                }
                                hdr_buf.clear();
                                if rest.is_empty() {
                                    return true;
                                }
                                piece_owned = rest;
                            } else if hdr_buf.len() > 96 {
                                // Fallback if model didn't emit <|message|>
                                muse_phase = 2;
                                piece_owned = std::mem::take(&mut hdr_buf);
                            } else {
                                return true;
                            }
                        }
                        if muse_phase == 1 {
                            think_buf.push_str(&piece_owned);
                            if let Some(epos) = think_buf.find("<|eom|>") {
                                let before = think_buf[..epos].to_string();
                                let after = think_buf[epos + 7..].to_string();
                                think_buf.clear();
                                if !before.is_empty() {
                                    if !send_sse_chunk(
                                        &mut stream,
                                        &json!({
                                            "id": "glicc-1",
                                            "object": "chat.completion.chunk",
                                            "model": "muse-glimmer-1.5",
                                            "choices": [{"index": 0, "delta": {"reasoning_content": before}, "finish_reason": null}]
                                        }),
                                    ) {
                                        return false;
                                    }
                                    last_ev = std::time::Instant::now();
                                }
                                muse_phase = 0;
                                hdr_buf.push_str(&after);
                            } else {
                                let mut keep = 0usize;
                                const EOM_TAG: &str = "<|eom|>";
                                for k in 1..EOM_TAG.len().min(think_buf.len() + 1) {
                                    if think_buf.ends_with(&EOM_TAG[..k]) {
                                        keep = keep.max(k);
                                    }
                                }
                                let flush_len = think_buf.len() - keep;
                                if flush_len > 0 {
                                    let chunk_rc = think_buf[..flush_len].to_string();
                                    think_buf = think_buf[flush_len..].to_string();
                                    if !send_sse_chunk(
                                        &mut stream,
                                        &json!({
                                            "id": "glicc-1",
                                            "object": "chat.completion.chunk",
                                            "model": "muse-glimmer-1.5",
                                            "choices": [{"index": 0, "delta": {"reasoning_content": chunk_rc}, "finish_reason": null}]
                                        }),
                                    ) {
                                        return false;
                                    }
                                    last_ev = std::time::Instant::now();
                                }
                            }
                            return true;
                        }
                        // muse_phase == 2 (Content): check for <|eom|> switching to next recipient message
                        if let Some(epos) = piece_owned.find("<|eom|>") {
                            let before = &piece_owned[..epos];
                            if !before.is_empty() {
                                if !send_sse_content(&mut stream, &mut sent_role, before) {
                                    return false;
                                }
                            }
                            muse_phase = 0;
                            hdr_buf.push_str(&piece_owned[epos + 7..]);
                            return true;
                        }
                    }
                    let piece = piece_owned.as_str();
                    if in_tool {
                        tool_buf.push_str(piece);
                        if last_ev.elapsed() >= std::time::Duration::from_secs(2) {
                            if !send_sse_chunk(
                                &mut stream,
                                &json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "muse-glimmer-1.5",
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
                                                "model": "muse-glimmer-1.5",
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
                                            let is_json = non_string_params.contains(&(streamed_tool_name.to_ascii_lowercase(), pname.to_string()));
                                            if param_count > 0 { arg_delta.push(','); }
                                            arg_delta.push('"');
                                            arg_delta.push_str(&json_escape_inner(pname));
                                            if is_json {
                                                arg_delta.push_str("\":");
                                            } else {
                                                arg_delta.push_str("\":\"");
                                            }
                                            param_count += 1;
                                            in_param = true;
                                            in_param_is_json = is_json;
                                            trim_param_lead = true;
                                            stream_pos += ps + 11 + pgt + 1;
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
                                    if trim_param_lead {
                                        let trimmed = rem.strip_prefix("\r\n").or_else(|| rem.strip_prefix('\n')).unwrap_or(rem);
                                        let skipped = rem.len() - trimmed.len();
                                        if skipped > 0 {
                                            stream_pos += skipped;
                                            trim_param_lead = false;
                                            continue;
                                        }
                                        if rem.is_empty() || rem == "\r" {
                                            break;
                                        }
                                        trim_param_lead = false;
                                        continue;
                                    }
                                    if let Some(pe) = rem.find("</parameter>") {
                                        let val = rem[..pe].strip_suffix("\r\n").or_else(|| rem[..pe].strip_suffix('\n')).unwrap_or(&rem[..pe]);
                                        if in_param_is_json {
                                            if let Some(v) = parse_typed_json_scalar(val.trim()) {
                                                arg_delta.push_str(&v.to_string());
                                            } else {
                                                arg_delta.push('"');
                                                arg_delta.push_str(&json_escape_inner(val));
                                                arg_delta.push('"');
                                            }
                                        } else {
                                            arg_delta.push_str(&json_escape_inner(val));
                                            arg_delta.push('"');
                                        }
                                        stream_pos += pe + 12;
                                        in_param = false;
                                        in_param_is_json = false;
                                        continue;
                                    } else if !in_param_is_json && rem.len() > 24 {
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
                                        "model": "muse-glimmer-1.5",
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
                            || tool_buf.contains("</atem:function_calls>")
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
                                    "model": "muse-glimmer-1.5",
                                    "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ""}}]}, "finish_reason": null}]
                                })
                            } else {
                                json!({
                                    "id": "glicc-1",
                                    "object": "chat.completion.chunk",
                                    "model": "muse-glimmer-1.5",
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
                            (pending.find("<atem:function_calls>"), false),
                            (pending.find("<atem:invoke"), false),
                            (pending.find("<tool_use_block>"), false),
                            (pending.find("<function="), true),
                            (pending.find("<fuction="), true),
                            (pending.find("<func="), true),
                            (pending.find("<fn="), true),
                        ]
                        .into_iter()
                        .filter_map(|(pos, is_bare)| pos.map(|p| (p, is_bare)))
                        .min_by_key(|(p, _)| *p);
                        if let Some((pos, is_bare)) = found_tag {
                            let before = pending[..pos].trim_end_matches('\n').to_string();
                            if !send_sse_content(&mut stream, &mut sent_role, &before) {
                                return false;
                            }
                            tool_buf.push_str(&pending[pos..]);
                            pending.clear();
                            in_tool = true;
                            bare_function = is_bare;
                            if tool_buf.contains("</tool_call>")
                                || tool_buf.contains("</atem:function_calls>")
                                || tool_buf.contains("</tool_use_block>")
                                || (bare_function && tool_buf.contains("</function>"))
                            {
                                return false;
                            }
                            return true;
                        }
                        let mut keep = 0usize;
                        for tag in [TAG, "<atem:function_calls>", "<atem:invoke", "<tool_use_block>", "<function=", "<fuction=", "<func=", "<fn="] {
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
                if !think_buf.is_empty() {
                    let tail_rc = think_buf.replace("<|eom|>", "");
                    if !tail_rc.is_empty() {
                        let _ = send_sse_chunk(
                            &mut stream,
                            &json!({
                                "id": "glicc-1",
                                "object": "chat.completion.chunk",
                                "model": "muse-glimmer-1.5",
                                "choices": [{"index": 0, "delta": {"reasoning_content": tail_rc}, "finish_reason": null}]
                            }),
                        );
                    }
                }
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
                            let val = val.strip_suffix("\r\n").or_else(|| val.strip_suffix('\n')).unwrap_or(val);
                            if in_param_is_json {
                                if let Some(v) = parse_typed_json_scalar(val.trim()) {
                                    tail_delta.push_str(&v.to_string());
                                } else {
                                    tail_delta.push('"');
                                    tail_delta.push_str(&json_escape_inner(val));
                                    tail_delta.push('"');
                                }
                            } else {
                                tail_delta.push_str(&json_escape_inner(val));
                                tail_delta.push('"');
                            }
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
                                    "model": "muse-glimmer-1.5",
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
                                        "model": "muse-glimmer-1.5",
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
                        "model": "muse-glimmer-1.5",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                    }),
                );
                let _ = send_sse_chunk(
                    &mut stream,
                    &json!({
                        "id": "glicc-1",
                        "object": "chat.completion.chunk",
                        "model": "muse-glimmer-1.5",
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
                let (muse_content, muse_tool_text) = parse_muse_turn(&full);
                let clean = strip_think(&muse_content);
                let calls: Vec<(String, String)> = if has_tools {
                    let src = if !muse_tool_text.is_empty() { muse_tool_text.as_str() } else { clean.as_str() };
                    parse_all_tool_calls(src)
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
                        .map(|(_idx, (fn_name, fn_args))| {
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
                            "model": "muse-glimmer-1.5",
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
                            "model": "muse-glimmer-1.5",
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
