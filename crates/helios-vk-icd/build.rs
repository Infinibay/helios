fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    // On 32-bit Windows GNU (`i686-pc-windows-gnu`), `extern "system"` (stdcall) exports are
    // decorated with `@N` suffixes by default (`vk_icdGetInstanceProcAddr@8`). The Khronos
    // Vulkan loader resolves undecorated symbol names via `GetProcAddress`, so strip `@N`.
    if target_os == "windows" && target_arch == "x86" && target_env == "gnu" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,--kill-at");
    }
}
