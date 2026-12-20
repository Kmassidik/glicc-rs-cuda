use std::process::Command;

fn main() {
    let srcs = [
        "kernels/muse_glimmer_tp3.cu",
    ];
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let mut objs = Vec::new();
    println!("cargo:rerun-if-changed=kernels/muse_dflash2_tp3.cu");
    for (i, src) in srcs.iter().enumerate() {
        println!("cargo:rerun-if-changed={src}");
        let obj = format!("{out_dir}/k{i}.o");
        let st = Command::new("nvcc")
            .args(["-arch=sm_86", "-O3", "-Xcompiler", "-O3 -march=native -fPIC", "-c", src, "-o", &obj])
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed on {src}");
        objs.push(obj);
    }
    let lib = format!("{out_dir}/libmuse_sm86.a");
    let mut ar_args = vec!["rcs".to_string(), lib];
    ar_args.extend(objs);
    let st = Command::new("ar").args(&ar_args).status().expect("ar");
    assert!(st.success(), "ar failed");

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=static=muse_sm86");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=stdc++");
}
