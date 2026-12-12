mod gguf;
mod tokenizer;
mod basinkv;
mod prefix_cache;
mod server;
mod loader;

use std::ffi::{c_void, CString};
use std::ptr::null;

#[repr(C)]
struct MtpPtrs {
    enorm: *const c_void,
    hnorm: *const c_void,
    eh_proj: *const c_void,
    hc_attn_norm: *const c_void,
    hc_attn_down_inject: *const c_void,
    hc_attn_up: *const c_void,
    attn_q: *const c_void,
    attn_k: *const c_void,
    attn_v: *const c_void,
    attn_q_norm: *const c_void,
    attn_k_norm: *const c_void,
    attn_output: *const c_void,
    hc_ffn_norm: *const c_void,
    hc_ffn_down_inject: *const c_void,
    hc_ffn_up: *const c_void,
    ffn_gate_inp: *const c_void,
    ffn_gate_inp_shexp: *const c_void,
    ffn_gate_exps: *const c_void,
    ffn_up_exps: *const c_void,
    ffn_down_exps: *const c_void,
    ffn_gate_shexp: *const c_void,
    ffn_up_shexp: *const c_void,
    ffn_down_shexp: *const c_void,
    hc_head_norm: *const c_void,
    hc_head_down: *const c_void,
    hc_head_up: *const c_void,
    mtp_is_q8: i32,
}

#[repr(C)]
struct PlePtrs {
    gguf_path: *const i8,
    ple_table_file_offset: u64,
    ple_key: *const c_void,
    ple_value: *const c_void,
    ple_norm_key: *const c_void,
    ple_norm_query: *const c_void,
    ple_norm_conv: *const c_void,
    ple_conv1d: *const c_void,
    ple_table_type: i32,
    ple_conv1d_is_bf16: i32,
    ple_key_type: i32,
    ple_value_type: i32,
}

#[repr(C)]
struct TrueLayerPtrs {
    dev: i32,
    is_full_attn: i32,
    hc_attn_norm: *const c_void,
    hc_attn_down_inject: *const c_void,
    hc_attn_up: *const c_void,
    attn_qkv_gate: *const c_void,
    ssm_beta_alpha: *const c_void,
    ssm_conv1d: *const c_void,
    ssm_dt: *const c_void,
    ssm_a: *const c_void,
    ssm_norm: *const c_void,
    ssm_out: *const c_void,
    attn_q: *const c_void,
    attn_k: *const c_void,
    attn_v: *const c_void,
    attn_q_norm: *const c_void,
    attn_k_norm: *const c_void,
    attn_output: *const c_void,
    hc_ffn_norm: *const c_void,
    hc_ffn_down_inject: *const c_void,
    hc_ffn_up: *const c_void,
    ffn_gate_inp: *const c_void,
    ffn_gate_inp_shexp: *const c_void,
    ffn_gate_exps: *const c_void,
    ffn_up_exps: *const c_void,
    ffn_down_exps: *const c_void,
    ffn_gate_shexp: *const c_void,
    ffn_up_shexp: *const c_void,
    ffn_down_shexp: *const c_void,
    ffn_gate_exps_type: i32,
    ffn_up_exps_type: i32,
    ffn_down_exps_type: i32,
    ssm_beta_alpha_is_q8: i32,
    attn_qkv_gate_type: i32,
    ssm_out_type: i32,
    attn_q_type: i32,
    attn_k_type: i32,
    attn_v_type: i32,
    attn_output_type: i32,
    ffn_gate_shexp_type: i32,
    ffn_up_shexp_type: i32,
    ffn_down_shexp_type: i32,
}

type GliccTokenCb = extern "C" fn(tok_id: i32, user: *mut c_void) -> i32;

extern "C" {
    fn glicc_engine_create(
        layers: *const TrueLayerPtrs, n_layers: i32,
        ple: *const PlePtrs,
        token_embd_q8: *const c_void,
        output_hc_norm_f32: *const c_void,
        output_hc_down_bf16: *const c_void,
        output_hc_up_bf16: *const c_void,
        output_weight_q8: *const c_void,
        max_ctx: i32,
        output_hc_is_q8: i32,
        token_embd_type: i32,
        output_weight_type: i32,
    ) -> *mut c_void;

    fn glicc_engine_attach_mtp(engine: *mut c_void, mtp: *const MtpPtrs);

    fn glicc_engine_set_vision(
        engine: *mut c_void,
        embd_f32: *const f32,
        start_pos: i32,
        n_tokens: i32,
    );
    fn glicc_engine_set_sampling(
        engine: *mut c_void,
        temperature: f32, top_p: f32, top_k: i32, presence_penalty: f32, seed: u64,
    );

    fn glicc_engine_generate(
        engine: *mut c_void,
        prompt_tokens: *const i32, n_prompt: i32,
        max_gen: i32,
        cb: Option<GliccTokenCb>, cb_user: *mut c_void,
        out_n_gen: *mut i32, out_tps: *mut f64,
    ) -> i32;
}

struct StreamCtx<'a> {
    tok: &'a tokenizer::Qwen4Tokenizer,
    on_piece: &'a mut dyn FnMut(&str) -> bool,
    all_ids: Vec<u32>,
    recent: Vec<u32>,
    utf8_buf: Vec<u8>,
    in_think: bool,
    think_toks: usize,
}

extern "C" fn rust_token_cb(tok_id: i32, user: *mut c_void) -> i32 {
    let ctx = unsafe { &mut *(user as *mut StreamCtx) };
    if tok_id == -1 {
        return if (ctx.on_piece)("\x00") { 1 } else { 0 };
    }
    let id = tok_id as u32;
    ctx.all_ids.push(id);
    ctx.recent.push(id);

    // Anti-loop ReasoningGuard: require total repeated span >= 64 tokens so valid
    // repetitive code/tests never false-trigger early; log (p, reps, n) + snippet.
    let n = ctx.recent.len();
    if n >= 64 {
        let max_p = (n / 3).min(64);
        for p in 1..=max_p {
            let reps = ((64 + p - 1) / p).max(3);
            if n >= p * reps {
                let a = &ctx.recent[n - p..n];
                if (1..reps).all(|k| &ctx.recent[n - (k + 1) * p..n - k * p] == a) {
                    let snippet = ctx.tok.decode(a);
                    println!(
                        "[ReasoningGuard] Anti-loop break: p={p} reps={reps} span={} n={n} snippet={:?}",
                        p * reps,
                        &snippet[..snippet.len().min(80)]
                    );
                    return 0;
                }
            }
        }
    }

    ctx.tok.decode_token_bytes(id, &mut ctx.utf8_buf);
    let piece = match std::str::from_utf8(&ctx.utf8_buf) {
        Ok(s) => {
            let out = s.to_string();
            ctx.utf8_buf.clear();
            out
        }
        Err(e) => {
            let valid = e.valid_up_to();
            let out = if valid > 0 {
                let s = std::str::from_utf8(&ctx.utf8_buf[..valid]).unwrap_or("").to_string();
                ctx.utf8_buf.drain(..valid);
                s
            } else {
                String::new()
            };
            // If error_len is Some, it's an invalid byte sequence (not just incomplete), drop it
            if let Some(bad_len) = e.error_len() {
                ctx.utf8_buf.drain(..bad_len.min(ctx.utf8_buf.len()));
            }
            out
        }
    };
    if piece.is_empty() { return 1; }
    // Hard <think> budget cap (2048 tokens) so [high] thinking never stalls indefinitely
    if piece.contains("<think>") { ctx.in_think = true; ctx.think_toks = 0; }
    if piece.contains("</think>") { ctx.in_think = false; }
    if ctx.in_think {
        ctx.think_toks += 1;
        if ctx.think_toks >= 2048 {
            ctx.in_think = false;
            let _ = (ctx.on_piece)("\n</think>\n\n");
            return 0;
        }
    }
    if (ctx.on_piece)(&piece) { 1 } else { 0 }
}

fn main() {
    println!("=== glicc-rs-cuda: PERSISTENT QWEN4-35B-A3B ENGINE ===");
    let path = std::env::var("GLICC_MODEL_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/qwen4-35b-a3b-atomic-iq4xs/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf".to_string()
    });
    let t0 = std::time::Instant::now();
    let shard_paths = gguf::resolve_shard_paths(&path);
    let mut shard_models: Vec<gguf::GgufModel> = shard_paths
        .iter()
        .map(|p| gguf::GgufModel::open(p).unwrap_or_else(|e| panic!("open {p}: {e}")))
        .collect();
    let loaded = loader::LoadedQwen4::load_from_shards(&mut shard_models);
    let tok = std::sync::Arc::new(tokenizer::Qwen4Tokenizer::from_gguf(&path).expect("tok"));
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[LOADED] {} GPU tensors (GPU0={:.2}G GPU1={:.2}G GPU2={:.2}G, RAM PLE={:.2}G) + 248K vocab in {:.2}s",
        loaded.gpu_tensors.len(),
        gib(loaded.gpu_bytes[0]),
        gib(loaded.gpu_bytes[1]),
        gib(loaded.gpu_bytes[2]),
        gib(loaded.ram_engram_bytes),
        t0.elapsed().as_secs_f64()
    );

    let g = |k: &str| loaded.gpu_tensors.get(k).unwrap_or_else(|| panic!("missing {k}"));
    let mut layers = Vec::with_capacity(40);
    for l in 0..40 {
        let is_full = if (l + 1) % 4 == 0 { 1 } else { 0 };
        let dev = g(&format!("blk.{l}.hc_attn_norm.weight")).dev_id;
        layers.push(TrueLayerPtrs {
            dev,
            is_full_attn: is_full,
            hc_attn_norm:        g(&format!("blk.{l}.hc_attn_norm.weight")).ptr,
            hc_attn_down_inject: g(&format!("blk.{l}.hc_attn_down_inject.weight")).ptr,
            hc_attn_up:          g(&format!("blk.{l}.hc_attn_up.weight")).ptr,
            attn_qkv_gate:  if is_full == 0 { g(&format!("blk.{l}.attn_qkv_gate.weight")).ptr } else { null() },
            ssm_beta_alpha: if is_full == 0 { g(&format!("blk.{l}.ssm_beta_alpha.weight")).ptr } else { null() },
            ssm_conv1d:     if is_full == 0 { g(&format!("blk.{l}.ssm_conv1d.weight")).ptr } else { null() },
            ssm_dt:         if is_full == 0 { g(&format!("blk.{l}.ssm_dt.bias")).ptr } else { null() },
            ssm_a:          if is_full == 0 { g(&format!("blk.{l}.ssm_a")).ptr } else { null() },
            ssm_norm:       if is_full == 0 { g(&format!("blk.{l}.ssm_norm.weight")).ptr } else { null() },
            ssm_out:        if is_full == 0 { g(&format!("blk.{l}.ssm_out.weight")).ptr } else { null() },
            attn_q:         if is_full == 1 { g(&format!("blk.{l}.attn_q.weight")).ptr } else { null() },
            attn_k:         if is_full == 1 { g(&format!("blk.{l}.attn_k.weight")).ptr } else { null() },
            attn_v:         if is_full == 1 { g(&format!("blk.{l}.attn_v.weight")).ptr } else { null() },
            attn_q_norm:    if is_full == 1 { g(&format!("blk.{l}.attn_q_norm.weight")).ptr } else { null() },
            attn_k_norm:    if is_full == 1 { g(&format!("blk.{l}.attn_k_norm.weight")).ptr } else { null() },
            attn_output:    if is_full == 1 { g(&format!("blk.{l}.attn_output.weight")).ptr } else { null() },
            hc_ffn_norm:         g(&format!("blk.{l}.hc_ffn_norm.weight")).ptr,
            hc_ffn_down_inject:  g(&format!("blk.{l}.hc_ffn_down_inject.weight")).ptr,
            hc_ffn_up:           g(&format!("blk.{l}.hc_ffn_up.weight")).ptr,
            ffn_gate_inp:        g(&format!("blk.{l}.ffn_gate_inp.weight")).ptr,
            ffn_gate_inp_shexp:  g(&format!("blk.{l}.ffn_gate_inp_shexp.weight")).ptr,
            ffn_gate_exps:       g(&format!("blk.{l}.ffn_gate_exps.weight")).ptr,
            ffn_up_exps:         g(&format!("blk.{l}.ffn_up_exps.weight")).ptr,
            ffn_down_exps:       g(&format!("blk.{l}.ffn_down_exps.weight")).ptr,
            ffn_gate_shexp:      g(&format!("blk.{l}.ffn_gate_shexp.weight")).ptr,
            ffn_up_shexp:        g(&format!("blk.{l}.ffn_up_shexp.weight")).ptr,
            ffn_down_shexp:      g(&format!("blk.{l}.ffn_down_shexp.weight")).ptr,
            ffn_gate_exps_type:  g(&format!("blk.{l}.ffn_gate_exps.weight")).ggml_type as i32,
            ffn_up_exps_type:    g(&format!("blk.{l}.ffn_up_exps.weight")).ggml_type as i32,
            ffn_down_exps_type:  g(&format!("blk.{l}.ffn_down_exps.weight")).ggml_type as i32,
            ssm_beta_alpha_is_q8: if is_full == 0 {
                let t = g(&format!("blk.{l}.ssm_beta_alpha.weight")).ggml_type;
                if t == 30 { 30 } else if t == 8 { 1 } else { 0 }
            } else { 0 },
            attn_qkv_gate_type:  if is_full == 0 { g(&format!("blk.{l}.attn_qkv_gate.weight")).ggml_type as i32 } else { 8 },
            ssm_out_type:        if is_full == 0 { g(&format!("blk.{l}.ssm_out.weight")).ggml_type as i32 } else { 8 },
            attn_q_type:         if is_full == 1 { g(&format!("blk.{l}.attn_q.weight")).ggml_type as i32 } else { 8 },
            attn_k_type:         if is_full == 1 { g(&format!("blk.{l}.attn_k.weight")).ggml_type as i32 } else { 8 },
            attn_v_type:         if is_full == 1 { g(&format!("blk.{l}.attn_v.weight")).ggml_type as i32 } else { 8 },
            attn_output_type:    if is_full == 1 { g(&format!("blk.{l}.attn_output.weight")).ggml_type as i32 } else { 8 },
            ffn_gate_shexp_type: g(&format!("blk.{l}.ffn_gate_shexp.weight")).ggml_type as i32,
            ffn_up_shexp_type:   g(&format!("blk.{l}.ffn_up_shexp.weight")).ggml_type as i32,
            ffn_down_shexp_type: g(&format!("blk.{l}.ffn_down_shexp.weight")).ggml_type as i32,
        });
    }

    let (ple_path, ple_off, ple_table_type) = shard_paths
        .iter()
        .zip(shard_models.iter())
        .find_map(|(p, m)| {
            m.tensors.get("per_layer_token_embd.weight").map(|t| {
                (p.clone(), m.data_offset + t.offset, t.ggml_type as i32)
            })
        })
        .expect("ple table");
    let c_path = CString::new(ple_path).unwrap();
    let ple = PlePtrs {
        gguf_path: c_path.as_ptr(),
        ple_table_file_offset: ple_off,
        ple_key:        g("blk.1.ple_key.weight").ptr,
        ple_value:      g("blk.1.ple_value.weight").ptr,
        ple_norm_key:   g("blk.1.ple_norm_key.weight").ptr,
        ple_norm_query: g("blk.1.ple_norm_query.weight").ptr,
        ple_norm_conv:  g("blk.1.ple_norm_conv.weight").ptr,
        ple_conv1d:     g("blk.1.ple_conv1d.weight").ptr,
        ple_table_type,
        ple_conv1d_is_bf16: if g("blk.1.ple_conv1d.weight").ggml_type == 30 { 1 } else { 0 },
        ple_key_type:       g("blk.1.ple_key.weight").ggml_type as i32,
        ple_value_type:     g("blk.1.ple_value.weight").ggml_type as i32,
    };

    let engine = unsafe {
        glicc_engine_create(
            layers.as_ptr(), 40, &ple,
            g("token_embd.weight").ptr,
            g("output_hc_norm.weight").ptr,
            g("output_hc_down.weight").ptr,
            g("output_hc_up.weight").ptr,
            g("output.weight").ptr,
            262144,
            if g("output_hc_down.weight").ggml_type == 8 { 1 } else { 0 },
            g("token_embd.weight").ggml_type as i32,
            g("output.weight").ggml_type as i32,
        )
    };
    let mtp = MtpPtrs {
        enorm:               g("blk.40.nextn.enorm.weight").ptr,
        hnorm:               g("blk.40.nextn.hnorm.weight").ptr,
        eh_proj:             g("blk.40.nextn.eh_proj.weight").ptr,
        hc_attn_norm:        g("blk.40.hc_attn_norm.weight").ptr,
        hc_attn_down_inject: g("blk.40.hc_attn_down_inject.weight").ptr,
        hc_attn_up:          g("blk.40.hc_attn_up.weight").ptr,
        attn_q:              g("blk.40.attn_q.weight").ptr,
        attn_k:              g("blk.40.attn_k.weight").ptr,
        attn_v:              g("blk.40.attn_v.weight").ptr,
        attn_q_norm:         g("blk.40.attn_q_norm.weight").ptr,
        attn_k_norm:         g("blk.40.attn_k_norm.weight").ptr,
        attn_output:         g("blk.40.attn_output.weight").ptr,
        hc_ffn_norm:         g("blk.40.hc_ffn_norm.weight").ptr,
        hc_ffn_down_inject:  g("blk.40.hc_ffn_down_inject.weight").ptr,
        hc_ffn_up:           g("blk.40.hc_ffn_up.weight").ptr,
        ffn_gate_inp:        g("blk.40.ffn_gate_inp.weight").ptr,
        ffn_gate_inp_shexp:  g("blk.40.ffn_gate_inp_shexp.weight").ptr,
        ffn_gate_exps:       g("blk.40.ffn_gate_exps.weight").ptr,
        ffn_up_exps:         g("blk.40.ffn_up_exps.weight").ptr,
        ffn_down_exps:       g("blk.40.ffn_down_exps.weight").ptr,
        ffn_gate_shexp:      g("blk.40.ffn_gate_shexp.weight").ptr,
        ffn_up_shexp:        g("blk.40.ffn_up_shexp.weight").ptr,
        ffn_down_shexp:      g("blk.40.ffn_down_shexp.weight").ptr,
        hc_head_norm:        g("blk.40.nextn.hc_head_norm.weight").ptr,
        hc_head_down:        g("blk.40.nextn.hc_head_down.weight").ptr,
        hc_head_up:          g("blk.40.nextn.hc_head_up.weight").ptr,
        mtp_is_q8: {
            let t = g("blk.40.nextn.eh_proj.weight").ggml_type;
            if t == 12 { 12 } else if t == 8 { 1 } else { 0 }
        },
    };
    unsafe { glicc_engine_attach_mtp(engine, &mtp); }
    println!("[ENGINE] Persistent 3-GPU GliccEngine ready (MAX_CTX=262144, AD-IQ4_XS + Dynamic Paged Q8_0 KV + FlashDecoding + Fused MoE+HC + blk.40 MTP + Prefix Cache + ReasoningGuard)");

    struct SendPtr(*mut c_void);
    unsafe impl Send for SendPtr {}
    let eng_ptr = SendPtr(engine);

    let tok_for_count = std::sync::Arc::clone(&tok);
    let count_tokens = move |prompt: &str| -> usize {
        tok_for_count.encode_greedy(prompt).len()
    };

    let run_stream = move |prompt: &str, max_tok: usize, sp: server::SampleParams, on_piece: &mut dyn FnMut(&str) -> bool| -> (String, usize, usize, f64) {
        let eng = &eng_ptr;
        let prompt_u32 = tok.encode_greedy(prompt);
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&x| x as i32).collect();
        let mut ctx = StreamCtx { tok: &tok, on_piece, all_ids: Vec::new(), recent: Vec::new(), utf8_buf: Vec::new(), in_think: false, think_toks: 0 };
        let mut out_n: i32 = 0;
        let mut tps = 0.0f64;
        let image_pad_id = tok.encode_greedy("<|image_pad|>").first().copied().unwrap_or(0) as i32;
        let vis_start: i32 = if sp.vision_n_tokens > 0 && sp.vision_embd.is_some() {
            prompt_i32.iter().position(|&id| id == image_pad_id).map(|p| p as i32).unwrap_or(-1)
        } else {
            -1
        };
        unsafe {
            if vis_start >= 0 {
                if let Some(ref vemb) = sp.vision_embd {
                    glicc_engine_set_vision(eng.0, vemb.as_ptr(), vis_start, sp.vision_n_tokens as i32);
                }
            } else {
                glicc_engine_set_vision(eng.0, std::ptr::null(), -1, 0);
            }
            glicc_engine_set_sampling(eng.0, sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty, sp.seed);
            glicc_engine_generate(
                eng.0,
                prompt_i32.as_ptr(), prompt_i32.len() as i32,
                max_tok as i32,
                Some(rust_token_cb), &mut ctx as *mut StreamCtx as *mut c_void,
                &mut out_n, &mut tps,
            );
            if vis_start >= 0 {
                glicc_engine_set_vision(eng.0, std::ptr::null(), -1, 0);
            }
        }
        (tok.decode(&ctx.all_ids), prompt_i32.len(), out_n as usize, tps)
    };

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--serve") {
        server::serve_openai_live("0.0.0.0:8084", count_tokens, run_stream);
    } else {
        let mut run_stream = run_stream;
        let mut noop = |_p: &str| -> bool { true };
        let (text, _np, n_tok, tps) = run_stream("The capital of France is", 64, server::SampleParams::default(), &mut noop);
        println!("[PERSISTENT ENGINE] {n_tok} tokens @ {tps:.2} tok/s");
        println!("  decoded = {:?}", text);
    }
}
