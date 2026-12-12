use crate::gguf::{GgufModel, TensorInfo};
use std::collections::HashMap;
use std::ffi::c_void;

extern "C" {
    fn glicc_cuda_upload(dev_id: i32, host_ptr: *const c_void, bytes: usize) -> *mut c_void;
    fn glicc_cuda_upload_mapped(dev_id: i32, host_ptr: *const c_void, bytes: usize) -> *mut c_void;
    fn glicc_cuda_free(dev_id: i32, d_ptr: *mut c_void);
}

pub fn tensor_byte_size(t: &TensorInfo) -> usize {
    let nelem: u64 = t.dims.iter().product();
    match t.ggml_type {
        0 => (nelem * 4) as usize,               // F32
        1 | 30 => (nelem * 2) as usize,          // F16 / BF16
        2 => (nelem / 32 * 18) as usize,         // Q4_0
        3 => (nelem / 32 * 20) as usize,         // Q4_1
        8 => (nelem / 32 * 34) as usize,         // Q8_0
        11 => (nelem / 256 * 110) as usize,      // Q3_K
        12 => (nelem / 256 * 144) as usize,      // Q4_K
        13 => (nelem / 256 * 176) as usize,      // Q5_K
        14 => (nelem / 256 * 210) as usize,      // Q6_K
        16 => (nelem / 256 * 66) as usize,       // IQ2_XXS
        17 => (nelem / 256 * 74) as usize,       // IQ2_XS
        18 => (nelem / 256 * 98) as usize,       // IQ3_XXS
        20 => (nelem / 32 * 18) as usize,        // IQ4_NL (32 -> 18 B)
        21 => (nelem / 256 * 110) as usize,      // IQ3_S (256 -> 110 B)
        22 => (nelem / 256 * 82) as usize,       // IQ2_S (256 -> 82 B)
        23 => (nelem / 256 * 136) as usize,      // IQ4_XS (256 -> 136 B)
        29 => (nelem / 256 * 56) as usize,       // IQ1_M (256 -> 56 B)
        other => panic!("Unsupported ggml_type {other} for {}", t.name),
    }
}

pub struct GpuTensor {
    pub dev_id: i32,
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub ggml_type: u32,
}

pub struct LoadedQwen4 {
    pub gpu_tensors: HashMap<String, GpuTensor>,
    pub ram_engram_bytes: usize,
    pub gpu_bytes: [usize; 3],
}

fn load_shard_into(
    model: &mut GgufModel,
    gpu_tensors: &mut HashMap<String, GpuTensor>,
    ram_engram_bytes: &mut usize,
    gpu_bytes: &mut [usize; 3],
) {
    let mut names: Vec<String> = model.tensors.keys().cloned().collect();
    names.sort();
    for name in names {
        let info = model.tensors.get(&name).unwrap().clone();
        let bytes = tensor_byte_size(&info);
        if name.contains("per_layer_token_embd") {
            *ram_engram_bytes += bytes;
            continue; // stays in Host RAM (mmap / NUMA)
        }
        // 14/15/11 layer split balances weights + KV/SSM/cuBLAS headroom across 3x8GB GPUs.
        let dev: i32 = if let Some(rest) = name.strip_prefix("blk.") {
            let layer: usize = rest.split('.').next().unwrap_or("0").parse().unwrap_or(0);
            if layer < 14 { 0 } else if layer < 29 { 1 } else { 2 }
        } else if name == "token_embd.weight" {
            0
        } else {
            2
        };

        let host_buf = model.read_tensor_bytes(&name, bytes).expect("read tensor");
        let is_mapped = name == "token_embd.weight";
        let d_ptr = if is_mapped {
            unsafe { glicc_cuda_upload_mapped(dev, host_buf.as_ptr() as *const c_void, bytes) }
        } else {
            unsafe { glicc_cuda_upload(dev, host_buf.as_ptr() as *const c_void, bytes) }
        };
        assert!(!d_ptr.is_null(), "CUDA OOM uploading {name} ({bytes} B) to GPU {dev}");
        if !is_mapped {
            gpu_bytes[dev as usize] += bytes;
        }
        gpu_tensors.insert(
            name,
            GpuTensor { dev_id: dev, ptr: d_ptr, bytes, ggml_type: info.ggml_type },
        );
    }
}

impl LoadedQwen4 {
    pub fn load_from_shards(shards: &mut [GgufModel]) -> Self {
        let total_tensors: usize = shards.iter().map(|s| s.tensors.len()).sum();
        let mut gpu_tensors = HashMap::with_capacity(total_tensors);
        let mut ram_engram_bytes = 0usize;
        let mut gpu_bytes = [0usize; 3];
        for shard in shards.iter_mut() {
            load_shard_into(shard, &mut gpu_tensors, &mut ram_engram_bytes, &mut gpu_bytes);
        }
        Self { gpu_tensors, ram_engram_bytes, gpu_bytes }
    }

    pub fn load_all_41_layers(model: &mut GgufModel) -> Self {
        let mut gpu_tensors = HashMap::with_capacity(model.tensors.len());
        let mut ram_engram_bytes = 0usize;
        let mut gpu_bytes = [0usize; 3];
        load_shard_into(model, &mut gpu_tensors, &mut ram_engram_bytes, &mut gpu_bytes);
        Self { gpu_tensors, ram_engram_bytes, gpu_bytes }
    }
}

impl Drop for LoadedQwen4 {
    fn drop(&mut self) {
        for (_, t) in self.gpu_tensors.drain() {
            unsafe { glicc_cuda_free(t.dev_id, t.ptr); }
        }
    }
}
