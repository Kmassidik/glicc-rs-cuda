use std::collections::HashMap;

/// M6 BasinKV: Bounded-VRAM 2,048-token hot slab + Host-RAM cold block pool (block_size = 64 tokens)
pub struct BasinKvPool {
    pub hot_capacity_tokens: usize,
    pub block_size: usize,
    pub hot_blocks: Vec<usize>,
    pub cold_ram_blocks: HashMap<usize, Vec<u8>>,
    pub total_tokens: usize,
}

impl BasinKvPool {
    pub fn new(hot_capacity_tokens: usize, block_size: usize) -> Self {
        Self {
            hot_capacity_tokens,
            block_size,
            hot_blocks: Vec::new(),
            cold_ram_blocks: HashMap::new(),
            total_tokens: 0,
        }
    }

    pub fn append_block(&mut self, block_id: usize, kv_bytes: Vec<u8>) {
        let max_hot = self.hot_capacity_tokens / self.block_size;
        if self.hot_blocks.len() >= max_hot {
            // Evict oldest non-sink block (keep block 0 as attention sink!)
            let evict_pos = if self.hot_blocks.len() > 1 { 1 } else { 0 };
            let evicted = self.hot_blocks.remove(evict_pos);
            self.cold_ram_blocks.entry(evicted).or_insert_with(|| vec![0u8; kv_bytes.len()]);
        }
        self.hot_blocks.push(block_id);
        self.cold_ram_blocks.insert(block_id, kv_bytes);
        self.total_tokens += self.block_size;
    }

    pub fn fetch_cold_block(&self, block_id: usize) -> Option<&[u8]> {
        self.cold_ram_blocks.get(&block_id).map(|v| v.as_slice())
    }
}
