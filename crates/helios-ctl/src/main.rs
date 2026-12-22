//! `helios-ctl` — Helios Windows guest DXVK / VKD3D-Proton / Zink app binder & launcher.

mod binder;
mod discover;
mod launcher;
mod ledger;
mod pe;
mod steam;

#[cfg(test)]
mod tests;

use binder::{bind_path, default_helios_dir, inspect_status, rebind_all, unbind_path, BindOptions};
use launcher::{launch_exe, LaunchOptions};
use ledger::{ApiProfile, BindingsLedger};
use pe::PeArch;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use steam::bind_steam_libraries;

fn print_usage() {
    eprintln!(
        "helios-ctl — Helios Windows guest translation-layer binder & launcher\n\
         \n\
         USAGE:\n\
         \thelios-ctl [GLOBAL OPTIONS] <COMMAND> [ARGS]\n\
         \n\
         GLOBAL OPTIONS:\n\
         \t--helios-dir <DIR>   Override Helios install dir (default: C:\\Program Files\\Infinibay\\Helios)\n\
         \t--ledger <FILE>      Override bindings ledger path (default: %ProgramData%\\Infinibay\\Helios\\bindings.json)\n\
         \n\
         COMMANDS:\n\
         \tbind <PATH> [OPTIONS]\n\
         \t    Bind an .exe or directory to arch-matched Helios DXVK/VKD3D/Zink DLLs via NTFS hardlinks.\n\
         \t    --recursive         Walk subdirectories (skips D3D12\\ Agility SDK & non-graphics EXEs)\n\
         \t    --api <PROFILE>     dx (default: dxgi+d3d11+d3d10+d3d12+d3d12core), dxgi, dx12, dx11, dx9, gl, all\n\
         \t    --with-d3d9         Include d3d9.dll/d3d8.dll alongside --api dx\n\
         \t    --skip-d3d9-ui      Omit d3d9.dll in CEF/Electron/WPF UI directories (default: enabled)\n\
         \t    --no-skip-d3d9-ui   Allow d3d9.dll even in detected UI directories\n\
         \t    --all-exes          With --recursive, bind every directory containing any valid PE .exe\n\
         \t    --arch <x64|x32>    Override detected PE architecture\n\
         \t    --dry-run           Preview directories that would be bound without modifying files\n\
         \t    --only-new          Skip directories already healthy in bindings.json\n\
         \n\
         \tbind-steam [OPTIONS]\n\
         \t    Auto-discover Steam libraries (Registry + libraryfolders.vdf) and recursively bind all games.\n\
         \t    --steam-root <DIR>  Explicit Steam root directory (overrides auto-discovery)\n\
         \t    --dry-run           Preview discovered Steam game bindings without modifying files\n\
         \t    --only-new          Skip directories already healthy in bindings.json\n\
         \t    --api <PROFILE>     dx (default), dxgi, dx12, dx11, dx9, gl, all\n\
         \t    --with-d3d9         Include d3d9.dll/d3d8.dll alongside --api dx\n\
         \t    --all-exes          Bind every directory containing any valid PE .exe\n\
         \n\
         \tunbind <PATH | --all>\n\
         \t    Remove Helios-placed DLLs under <PATH> (or all recorded bindings) and restore .helios-bak backups.\n\
         \n\
         \trebind\n\
         \t    Refresh all recorded bindings from the current Helios runtime directory.\n\
         \n\
         \tstatus\n\
         \t    Show installed Helios runtimes and health of all active bindings.\n\
         \n\
         \tlaunch <EXE> [LAUNCH OPTIONS] [-- <EXE ARGS...>]\n\
         \t    Ensure <EXE>'s directory is bound, set DXVK/Helios env defaults, and run <EXE>.\n\
         \t    --api <PROFILE>     API profile if binding on demand (default: dx)\n\
         \t    --with-d3d9         Include d3d9.dll/d3d8.dll if binding on demand\n\
         \t    --transport <MODE>  Set HELIOS_TRANSPORT for the launched process (auto|shm|vsock|tcp)\n\
         \t    --ephemeral         Unbind after <EXE> exits (only if bound by this launch call)\n"
    );
}

fn parse_arch(s: &str) -> Result<PeArch, String> {
    match s.to_ascii_lowercase().as_str() {
        "x64" | "amd64" | "64" => Ok(PeArch::X64),
        "x32" | "x86" | "i386" | "32" => Ok(PeArch::X32),
        other => Err(format!("unknown --arch '{other}' (expected x64 or x32)")),
    }
}

fn run() -> Result<i32, String> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_usage();
        return Ok(2);
    }

    let mut helios_dir = default_helios_dir();
    let mut ledger_path = BindingsLedger::default_path();

    let mut i = 0usize;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(0);
            }
            "--helios-dir" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "--helios-dir requires a path".to_owned())?;
                helios_dir = PathBuf::from(val);
                i += 1;
            }
            "--ledger" => {
                i += 1;
                let val = raw_args
                    .get(i)
                    .ok_or_else(|| "--ledger requires a path".to_owned())?;
                ledger_path = PathBuf::from(val);
                i += 1;
            }
            _ => break,
        }
    }

    let Some(cmd) = raw_args.get(i).map(String::as_str) else {
        print_usage();
        return Ok(2);
    };
    let rest = &raw_args[i + 1..];

    match cmd {
        "bind" => cmd_bind(&helios_dir, &ledger_path, rest),
        "bind-steam" => cmd_bind_steam(&helios_dir, &ledger_path, rest),
        "unbind" => cmd_unbind(&ledger_path, rest),
        "rebind" => cmd_rebind(&helios_dir, &ledger_path, rest),
        "status" => cmd_status(&helios_dir, &ledger_path, rest),
        "launch" => cmd_launch(&helios_dir, &ledger_path, rest),
        other => Err(format!("unknown command '{other}' (run with --help)")),
    }
}

fn cmd_bind(helios_dir: &Path, ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    let mut target: Option<PathBuf> = None;
    let mut opts = BindOptions::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(0);
            }
            "--recursive" | "-r" => opts.recursive = true,
            "--with-d3d9" => opts.with_d3d9 = true,
            "--skip-d3d9-ui" => opts.skip_d3d9_ui = true,
            "--no-skip-d3d9-ui" => opts.skip_d3d9_ui = false,
            "--all-exes" => opts.all_exes = true,
            "--dry-run" => opts.dry_run = true,
            "--only-new" => opts.only_new = true,
            "--api" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--api requires a value".to_owned())?;
                opts.api = ApiProfile::parse(val)?;
            }
            "--arch" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--arch requires a value".to_owned())?;
                opts.arch_override = Some(parse_arch(val)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown bind option '{other}'"));
            }
            pos => {
                if target.is_some() {
                    return Err(format!("unexpected extra argument '{pos}'"));
                }
                target = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let target = target.ok_or_else(|| "bind requires a <PATH> argument".to_owned())?;
    let outcomes = bind_path(helios_dir, ledger_path, &target, &opts)
        .map_err(|e| format!("bind failed: {e}"))?;

    if outcomes.is_empty() {
        println!(
            "[helios-ctl] No graphics-importing executables found under {}. (Use --all-exes to bind all PE .exe directories.)",
            target.display()
        );
        return Ok(0);
    }

    for out in &outcomes {
        print_bind_outcome(helios_dir, out);
    }
    Ok(0)
}

fn print_bind_outcome(helios_dir: &Path, out: &binder::BindOutcome) {
    if out.skipped_already_bound {
        return;
    }
    if out.dry_run {
        println!(
            "[helios-ctl] [dry-run] Would bind {} ({}, api={}) — {} DLL(s){}",
            out.target_dir,
            out.arch.dir_name(),
            out.api_profile.as_str(),
            out.placed,
            if out.skipped_d3d9_for_ui {
                " [skip d3d9.dll for UI dir]"
            } else {
                ""
            }
        );
    } else {
        println!(
            "[helios-ctl] Bound {} ({}, api={}) — {} DLL(s) placed ({} hardlinked, {} copied, {} backed up){}",
            out.target_dir,
            out.arch.dir_name(),
            out.api_profile.as_str(),
            out.placed,
            out.hardlinked,
            out.copied,
            out.backed_up,
            if out.skipped_d3d9_for_ui {
                " [skipped d3d9.dll for UI dir]"
            } else {
                ""
            }
        );
    }
    for missing in &out.missing_sources {
        eprintln!(
            "[helios-ctl] WARN: runtime source missing in {}: {missing}",
            helios_dir.display()
        );
    }
}

fn cmd_bind_steam(helios_dir: &Path, ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    let mut steam_root: Option<PathBuf> = None;
    let mut opts = BindOptions {
        recursive: true,
        ..BindOptions::default()
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(0);
            }
            "--dry-run" => opts.dry_run = true,
            "--only-new" => opts.only_new = true,
            "--with-d3d9" => opts.with_d3d9 = true,
            "--skip-d3d9-ui" => opts.skip_d3d9_ui = true,
            "--no-skip-d3d9-ui" => opts.skip_d3d9_ui = false,
            "--all-exes" => opts.all_exes = true,
            "--steam-root" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--steam-root requires a path".to_owned())?;
                steam_root = Some(PathBuf::from(val));
            }
            "--api" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--api requires a value".to_owned())?;
                opts.api = ApiProfile::parse(val)?;
            }
            "--arch" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--arch requires a value".to_owned())?;
                opts.arch_override = Some(parse_arch(val)?);
            }
            other => {
                return Err(format!("unknown bind-steam option '{other}'"));
            }
        }
        i += 1;
    }

    let summary = bind_steam_libraries(helios_dir, ledger_path, steam_root.as_deref(), &opts)
        .map_err(|e| format!("bind-steam failed: {e}"))?;

    if summary.steam_roots.is_empty() {
        println!("[helios-ctl] No Steam installation found.");
        return Ok(0);
    }

    let mut newly_bound_dirs = 0usize;
    let mut skipped_existing = 0usize;
    for out in &summary.outcomes {
        if out.skipped_already_bound {
            skipped_existing += 1;
        } else {
            newly_bound_dirs += 1;
            print_bind_outcome(helios_dir, out);
        }
    }

    if !opts.only_new || newly_bound_dirs > 0 {
        println!(
            "[helios-ctl] Steam scan complete: {} library(ies), {} game folder(s), {} dir(s) {}, {} already bound.",
            summary.library_roots.len(),
            summary.game_dirs_scanned,
            newly_bound_dirs,
            if opts.dry_run { "matched (dry-run)" } else { "bound" },
            skipped_existing
        );
    }
    Ok(0)
}

fn cmd_unbind(ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    let mut all = false;
    let mut target: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(0);
            }
            "--all" => all = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown unbind option '{other}'"));
            }
            pos => {
                if target.is_some() {
                    return Err(format!("unexpected extra argument '{pos}'"));
                }
                target = Some(PathBuf::from(pos));
            }
        }
    }

    if !all && target.is_none() {
        return Err("unbind requires a <PATH> argument or --all".to_owned());
    }

    let out = unbind_path(ledger_path, if all { None } else { target.as_deref() })
        .map_err(|e| format!("unbind failed: {e}"))?;
    println!(
        "[helios-ctl] Unbound {} directory(ies) — removed {} DLL(s), restored {} backup(s).",
        out.unbound_dirs, out.removed_files, out.restored_backups
    );
    Ok(0)
}

fn cmd_rebind(helios_dir: &Path, ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(0);
    }
    if !args.is_empty() {
        return Err(format!(
            "rebind takes no positional arguments (got '{}')",
            args[0]
        ));
    }
    let out = rebind_all(helios_dir, ledger_path).map_err(|e| format!("rebind failed: {e}"))?;
    println!(
        "[helios-ctl] Rebound {} directory(ies) ({} DLL(s) refreshed, {} stale entry(ies) pruned).",
        out.rebound_dirs, out.placed_files, out.pruned_dirs
    );
    Ok(0)
}

fn cmd_status(helios_dir: &Path, ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(0);
    }
    let report =
        inspect_status(helios_dir, ledger_path).map_err(|e| format!("status failed: {e}"))?;

    println!("Helios Install Dir : {}", report.helios_dir);
    println!("Bindings Ledger    : {}", report.ledger_path);
    println!(
        "Vulkan ICD DLLs    : x64={}  x86={}",
        if report.icd_x64_present {
            "OK"
        } else {
            "MISSING"
        },
        if report.icd_x86_present {
            "OK"
        } else {
            "MISSING"
        }
    );
    println!(
        "DXVK Config        : {}",
        if report.dxvk_conf_present {
            "OK"
        } else {
            "MISSING"
        }
    );
    println!("\nStaged Translation Layers:");
    for rt in &report.runtimes {
        let state = if rt.missing_dlls.is_empty() {
            "OK".to_owned()
        } else if rt.present_dlls.is_empty() {
            "NOT STAGED".to_owned()
        } else {
            format!("PARTIAL (missing: {})", rt.missing_dlls.join(", "))
        };
        println!("  {:<6} {:<3} : {state}", rt.layer, rt.arch.dir_name());
    }
    println!("\nActive Bindings ({}):", report.bindings.len());
    for b in &report.bindings {
        let health = if !b.dir_exists {
            "DIR_MISSING"
        } else if b.present_files == b.total_files {
            "OK"
        } else {
            "DEGRADED"
        };
        println!(
            "  [{health}] {} ({}, api={}, {}/{} DLLs)",
            b.target_dir,
            b.arch.dir_name(),
            b.api_profile.as_str(),
            b.present_files,
            b.total_files
        );
    }
    Ok(0)
}

fn cmd_launch(helios_dir: &Path, ledger_path: &Path, args: &[String]) -> Result<i32, String> {
    let mut exe: Option<PathBuf> = None;
    let mut child_args: Vec<String> = Vec::new();
    let mut opts = LaunchOptions {
        bind: BindOptions::default(),
        transport: None,
        ephemeral: false,
    };

    let mut i = 0usize;
    let mut passthrough = false;
    while i < args.len() {
        let arg = &args[i];
        if passthrough {
            child_args.push(arg.clone());
            i += 1;
            continue;
        }
        if exe.is_some() {
            if arg == "--" {
                passthrough = true;
                i += 1;
                continue;
            }
            match arg.as_str() {
                "--api" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| "--api requires a value".to_owned())?;
                    opts.bind.api = ApiProfile::parse(val)?;
                }
                "--with-d3d9" => opts.bind.with_d3d9 = true,
                "--skip-d3d9-ui" => opts.bind.skip_d3d9_ui = true,
                "--no-skip-d3d9-ui" => opts.bind.skip_d3d9_ui = false,
                "--ephemeral" => opts.ephemeral = true,
                "--transport" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| "--transport requires a value".to_owned())?;
                    opts.transport = Some(val.clone());
                }
                _ => {
                    child_args.push(arg.clone());
                }
            }
        } else {
            match arg.as_str() {
                "-h" | "--help" => {
                    print_usage();
                    return Ok(0);
                }
                "--api" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| "--api requires a value".to_owned())?;
                    opts.bind.api = ApiProfile::parse(val)?;
                }
                "--with-d3d9" => opts.bind.with_d3d9 = true,
                "--ephemeral" => opts.ephemeral = true,
                "--transport" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| "--transport requires a value".to_owned())?;
                    opts.transport = Some(val.clone());
                }
                other if other.starts_with('-') => {
                    return Err(format!("unknown launch option '{other}'"));
                }
                pos => exe = Some(PathBuf::from(pos)),
            }
        }
        i += 1;
    }

    let exe = exe.ok_or_else(|| "launch requires an <EXE> path".to_owned())?;
    launch_exe(helios_dir, ledger_path, &exe, &child_args, &opts)
        .map_err(|e| format!("launch failed: {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from((code & 0xff) as u8),
        Err(msg) => {
            eprintln!("[helios-ctl] ERROR: {msg}");
            ExitCode::from(1)
        }
    }
}
