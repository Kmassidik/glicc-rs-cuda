mod tokenizer;
mod server;

use std::ffi::{c_char, c_void, CString};

type MuseTokenCb = extern "C" fn(tok_id: i32, user: *mut c_void) -> i32;

extern "C" {
    fn muse_tp3_create(main_path: *const c_char, df_path: *const c_char, max_ctx: i32) -> *mut c_void;
    fn muse_tp3_generate_ffi(
        handle: *mut c_void,
        prompt_tokens: *const i32, n_prompt: i32,
        max_gen: i32, draft_block: i32,
        cb: Option<MuseTokenCb>, cb_user: *mut c_void,
        out_n_gen: *mut i32, out_tps: *mut f64,
    ) -> i32;
}

struct StreamCtx<'a> {
    tok: &'a tokenizer::MuseTokenizer,
    on_piece: &'a mut dyn FnMut(&str) -> bool,
    all_ids: Vec<u32>,
    recent: Vec<u32>,
    utf8_buf: Vec<u8>,
}

extern "C" fn rust_token_cb(tok_id: i32, user: *mut c_void) -> i32 {
    let ctx = unsafe { &mut *(user as *mut StreamCtx) };
    if tok_id == -1 {
        return if (ctx.on_piece)("\x00") { 1 } else { 0 };
    }
    let id = tok_id as u32;
    // Stop cleanly on Muse-Glimmer EOS (200001) and EOT (200008).
    // Do NOT stop on EOM (200007): Muse uses <|eom|> between to=self reasoning and to=user / to=<tool>!
    if id == 200001 || id == 200008 {
        return 0;
    }
    ctx.all_ids.push(id);
    ctx.recent.push(id);

    // Anti-loop ReasoningGuard (total repeated span >= 64 tokens)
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
            if let Some(bad_len) = e.error_len() {
                ctx.utf8_buf.drain(..bad_len.min(ctx.utf8_buf.len()));
            }
            out
        }
    };
    if piece.is_empty() { return 1; }
    if (ctx.on_piece)(&piece) { 1 } else { 0 }
}

fn main() {
    println!("=== glicc-rs-cuda: NATIVE 3-GPU TP=3 MUSE-GLIMMER-1.5 + DFLASH-2 ENGINE ===");
    let model_path = std::env::var("GLICC_MODEL_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf".to_string()
    });
    let dflash_path = std::env::var("GLICC_DFLASH_PATH").unwrap_or_else(|_| {
        "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf".to_string()
    });
    let max_ctx: i32 = std::env::var("GLICC_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    let draft_block: i32 = std::env::var("GLICC_DRAFT_BLOCK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);

    let t0 = std::time::Instant::now();
    let tok = std::sync::Arc::new(tokenizer::MuseTokenizer::from_gguf(&model_path).expect("load muse tokenizer"));
    let c_main = CString::new(model_path.as_str()).expect("main path");
    let c_df   = CString::new(dflash_path.as_str()).expect("dflash path");
    let engine = unsafe { muse_tp3_create(c_main.as_ptr(), c_df.as_ptr(), max_ctx) };
    println!(
        "[ENGINE] Native 3-GPU Muse-Glimmer-1.5 TP=3 + DFlash-2 + 16K N-Gram + NCCL ready in {:.2}s (ctx={}, vocab={}, B_draft={})",
        t0.elapsed().as_secs_f64(), max_ctx, tok.id_to_token.len(), draft_block
    );

    struct SendPtr(*mut c_void);
    unsafe impl Send for SendPtr {}
    let eng_ptr = SendPtr(engine);

    let tok_for_count = std::sync::Arc::clone(&tok);
    let jinja_tmpl = std::sync::Arc::new(server::GgufJinjaTemplate::new(
        tok.chat_template.as_deref(),
        &tok.bos_token,
    ));
    let count_tokens = move |prompt: &str| -> usize {
        tok_for_count.encode_greedy(prompt).len()
    };

    let run_stream = move |prompt: &str, max_tok: usize, _sp: server::SampleParams, on_piece: &mut dyn FnMut(&str) -> bool| -> (String, usize, usize, f64) {
        let eng = &eng_ptr;
        let prompt_u32 = tok.encode_greedy(prompt);
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&x| x as i32).collect();
        let mut ctx = StreamCtx { tok: &tok, on_piece, all_ids: Vec::new(), recent: Vec::new(), utf8_buf: Vec::new() };
        let mut out_n: i32 = 0;
        let mut tps = 0.0f64;
        unsafe {
            muse_tp3_generate_ffi(
                eng.0,
                prompt_i32.as_ptr(), prompt_i32.len() as i32,
                max_tok as i32, draft_block,
                Some(rust_token_cb), &mut ctx as *mut StreamCtx as *mut c_void,
                &mut out_n, &mut tps,
            );
        }
        (tok.decode(&ctx.all_ids), prompt_i32.len(), out_n as usize, tps)
    };

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--serve") {
        let bind = std::env::var("GLICC_BIND").unwrap_or_else(|_| "0.0.0.0:8084".to_string());
        server::serve_openai_live(&bind, jinja_tmpl, count_tokens, run_stream);
    } else {
        let mut noop = |_p: &str| -> bool { true };
        let prompt = "<|begin_of_text|><|start|>user<|message|>Write a Fibonacci function in Rust, Python, Go, TypeScript, and C++.<|eot|><|start|>assistant to=user<|message|>";
        let (text, _np, n_tok, tps) = run_stream(prompt, 256, server::SampleParams::default(), &mut noop);
        println!("[MUSE-GLIMMER-1.5] {n_tok} tokens @ {tps:.2} tok/s\n{text}");
    }
}
