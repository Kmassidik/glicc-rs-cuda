use std::collections::HashMap;

/// M6 Exact-Match Prefix Cache with Gated DeltaNet State Checkpoints
pub struct PrefixCheckpoint {
    pub token_count: usize,
    pub deltanet_state_hash: u64,
    pub state_bytes_mb: f32,
}

pub struct PrefixCache {
    entries: HashMap<u64, PrefixCheckpoint>,
    max_checkpoints: usize,
}

fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl PrefixCache {
    pub fn new(max_checkpoints: usize) -> Self {
        Self { entries: HashMap::new(), max_checkpoints }
    }

    pub fn insert(&mut self, tokens: &[u32], state_hash: u64) {
        if self.entries.len() >= self.max_checkpoints {
            if let Some(&k) = self.entries.keys().next() { self.entries.remove(&k); }
        }
        self.entries.insert(fnv1a_tokens(tokens), PrefixCheckpoint {
            token_count: tokens.len(),
            deltanet_state_hash: state_hash,
            state_bytes_mb: 60.0, // 30 DeltaNet layers x 2 MB fp32
        });
    }

    pub fn lookup(&self, tokens: &[u32]) -> Option<&PrefixCheckpoint> {
        self.entries.get(&fnv1a_tokens(tokens))
    }
}

/// Qwen4 <think> & <tool_call> parser + --reasoning-budget guard
pub struct ReasoningGuard {
    pub max_think_tokens: usize,
    pub wrap_msg: &'static str,
}

impl ReasoningGuard {
    pub fn apply(&self, think_tokens: usize) -> Option<&'static str> {
        if think_tokens >= self.max_think_tokens {
            Some(self.wrap_msg)
        } else {
            None
        }
    }
}
