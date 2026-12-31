use std::env;

fn main() {
    println!("cargo:rerun-if-changed=cpp/stretch_bridge.cpp");
    println!("cargo:rerun-if-changed=vendor/signalsmith/signalsmith-stretch.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith/signalsmith-linear/stft.h");
    println!("cargo:rerun-if-changed=vendor/signalsmith/signalsmith-linear/fft.h");

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include("vendor/signalsmith")
        .file("cpp/stretch_bridge.cpp");

    if target_env == "msvc" {
        build
            .flag("/std:c++17")
            .flag("/EHsc")
            .flag("/O2")
            .flag("/fp:precise");
    } else {
        build
            .flag("-std=c++17")
            .flag("-O3")
            .flag("-fno-math-errno");
    }

    build.compile("opendj_signalsmith_stretch");
}
