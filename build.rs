use std::process::Command;

fn main() {
    let srcs = [
        "kernels/qwen4_sm86.cu",
        "kernels/qwen4_ops.cu",
        "kernels/qwen4_blk0_real.cu",
        "kernels/qwen4_full_e2e.cu",
        "kernels/qwen4_wmma_moe.cu",
        "kernels/qwen4_gsq_quants.cu",
        "kernels/qwen4_int8_pgemm.cu",
    ];
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let mut objs = Vec::new();
    for (i, src) in srcs.iter().enumerate() {
        println!("cargo:rerun-if-changed={src}");
        let obj = format!("{out_dir}/k{i}.o");
        let st = Command::new("nvcc")
            .args(["-arch=sm_86", "-O3", "-Xcompiler", "-fPIC", "-c", src, "-o", &obj])
            .status().expect("nvcc");
        assert!(st.success(), "nvcc failed on {src}");
        objs.push(obj);
    }
    let lib = format!("{out_dir}/libqwen4_sm86.a");
    let mut ar_args = vec!["rcs".to_string(), lib];
    ar_args.extend(objs);
    let st = Command::new("ar").args(&ar_args).status().expect("ar");
    assert!(st.success(), "ar failed");

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=static=qwen4_sm86");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
