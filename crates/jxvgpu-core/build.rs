use std::path::PathBuf;

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("jxvgpu-core must live under crates/jxvgpu-core");

    let cpp_include = repo_root.join("cpp").join("include");
    let cpp_abi_src = repo_root.join("cpp").join("src").join("abi_runtime.cpp");
    let cpp_scalar_src = repo_root
        .join("cpp")
        .join("kernels")
        .join("kernels_scalar.cpp");
    let cpp_avx2_src = repo_root
        .join("cpp")
        .join("kernels")
        .join("kernels_avx2.cpp");
    let cpp_avx512_src = repo_root
        .join("cpp")
        .join("kernels")
        .join("kernels_avx512.cpp");
    let cpp_neon_src = repo_root
        .join("cpp")
        .join("kernels")
        .join("kernels_neon.cpp");
    let cpp_dotprod_src = repo_root
        .join("cpp")
        .join("kernels")
        .join("kernels_dotprod.cpp");

    println!(
        "cargo:rerun-if-changed={}",
        cpp_include.join("jxvgpu_kernels_abi.h").display()
    );
    println!("cargo:rerun-if-changed={}", cpp_abi_src.display());
    println!("cargo:rerun-if-changed={}", cpp_scalar_src.display());
    println!("cargo:rerun-if-changed={}", cpp_avx2_src.display());
    println!("cargo:rerun-if-changed={}", cpp_avx512_src.display());
    println!("cargo:rerun-if-changed={}", cpp_neon_src.display());
    println!("cargo:rerun-if-changed={}", cpp_dotprod_src.display());

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_release = std::env::var("PROFILE").as_deref() == Ok("release");

    // 1. Portable baseline translation units (ABI + scalar + ARM NEON kernels)
    let mut base = cc::Build::new();
    base.cpp(true)
        .include(&cpp_include)
        .file(&cpp_abi_src)
        .file(&cpp_scalar_src)
        .file(&cpp_neon_src);
    if is_release {
        base.define("NDEBUG", None);
    }

    let compiler = base.get_compiler();
    let is_msvc = compiler.is_like_msvc();
    if is_msvc {
        base.flag("/std:c++20")
            .flag("/EHsc")
            .flag("/W4")
            .flag("/permissive-");
    } else {
        base.flag("-std=c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Wpedantic");
    }
    base.compile("jxvgpu_kernels_base");

    // 2. Isolated AVX2+FMA translation unit
    let mut avx2 = cc::Build::new();
    avx2.cpp(true).include(&cpp_include).file(&cpp_avx2_src);
    if is_release {
        avx2.define("NDEBUG", None);
    }
    if is_msvc {
        avx2.flag("/std:c++20")
            .flag("/EHsc")
            .flag("/W4")
            .flag("/permissive-");
        if target_arch == "x86_64" {
            avx2.flag("/arch:AVX2");
        }
    } else {
        avx2.flag("-std=c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Wpedantic");
        if target_arch == "x86_64" {
            avx2.flag("-mavx2").flag("-mfma").flag("-mf16c");
        }
    }
    avx2.compile("jxvgpu_kernels_avx2");

    // 3. Isolated AVX-512 translation unit
    let mut avx512 = cc::Build::new();
    avx512.cpp(true).include(&cpp_include).file(&cpp_avx512_src);
    if is_release {
        avx512.define("NDEBUG", None);
    }
    if is_msvc {
        avx512
            .flag("/std:c++20")
            .flag("/EHsc")
            .flag("/W4")
            .flag("/permissive-");
        if target_arch == "x86_64" {
            avx512.flag("/arch:AVX512");
        }
    } else {
        avx512
            .flag("-std=c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Wpedantic");
        if target_arch == "x86_64" {
            avx512
                .flag("-mavx512f")
                .flag("-mavx512bw")
                .flag("-mavx512dq")
                .flag("-mavx512vl")
                .flag("-mf16c");
        }
    }
    avx512.compile("jxvgpu_kernels_avx512");

    // 4. ARMv8.2-A dot-product translation unit. On aarch64 it is compiled with dotprod enabled;
    //    everywhere else the file's __ARM_FEATURE_DOTPROD guard reduces it to UNSUPPORTED_ISA
    //    stubs, so the symbols always exist for the FFI layer.
    let mut dot = cc::Build::new();
    dot.cpp(true).include(&cpp_include).file(&cpp_dotprod_src);
    if is_release {
        dot.define("NDEBUG", None);
    }
    if is_msvc {
        dot.flag("/std:c++20")
            .flag("/EHsc")
            .flag("/W4")
            .flag("/permissive-");
    } else {
        dot.flag("-std=c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Wpedantic");
        if target_arch == "aarch64" {
            dot.flag("-mcpu=generic+dotprod");
        }
    }
    dot.compile("jxvgpu_kernels_dotprod");
}
