//! Application launcher (`helios-ctl launch <exe> [args...]`) that ensures the target binary's
//! directory is bound to Helios translation DLLs, configures DXVK/Helios env vars cleanly, and
//! executes the target process (with optional ephemeral cleanup on exit).

use crate::binder::{bind_path, unbind_path, BindOptions};
use crate::ledger::{normalize_dir_key, BindingsLedger};
use std::io;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct LaunchOptions {
    pub bind: BindOptions,
    pub transport: Option<String>,
    pub ephemeral: bool,
}

pub fn launch_exe(
    helios_dir: &Path,
    ledger_path: &Path,
    exe_path: &Path,
    args: &[String],
    opts: &LaunchOptions,
) -> io::Result<i32> {
    if !exe_path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("executable not found: {}", exe_path.display()),
        ));
    }

    let parent_dir = exe_path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "executable has no parent directory",
        )
    })?;

    let was_already_bound = {
        let ledger = BindingsLedger::load(ledger_path)?;
        let key = normalize_dir_key(parent_dir);
        ledger.find_dir(&key).is_some()
    };

    if !was_already_bound {
        bind_path(helios_dir, ledger_path, exe_path, &opts.bind)?;
    }

    let mut cmd = Command::new(exe_path);
    cmd.args(args);
    cmd.current_dir(parent_dir);

    let dxvk_conf = helios_dir.join("dxvk").join("dxvk.conf");
    if dxvk_conf.is_file() && std::env::var_os("DXVK_CONFIG_FILE").is_none() {
        cmd.env("DXVK_CONFIG_FILE", &dxvk_conf);
    }
    if let Some(ref transport) = opts.transport {
        cmd.env("HELIOS_TRANSPORT", transport);
    }

    let status_res = cmd.status();

    if opts.ephemeral && !was_already_bound {
        let _ = unbind_path(ledger_path, Some(parent_dir));
    }

    let status = status_res?;
    Ok(status.code().unwrap_or(1))
}
