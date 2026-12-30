# Helios Guest Agent — Steam Library Auto-Watch & Fingerprint Change Detector
# Owns:    Periodic Steam library scan & change fingerprinting to trigger helios-ctl rebind
# Flow:    guest-agent background watcher -> steam_watch -> helios-ctl
# Failure: missing/unreadable Steam directories are skipped safely without crashing
# Debug:   Verified by tests/steam_watch_test.dm

module HeliosGuestAgentSteamWatch

import std.io.fs as fs
import std.io.path as path
import std.os as os
import std.os.process as proc
import std.sync.thread as sthread

pub const ENV_AUTO_BIND_STEAM: StrView = "HELIOS_AUTO_BIND_STEAM"

def is_ws?(b: UInt8) -> Bool
  b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8
end

def trim_ws(s: StrView) -> StrView
  n = s.size
  lo = 0
  while lo < n && is_ws?(s.byte_at(lo))
    lo += 1
  end
  hi = n
  while hi > lo && is_ws?(s.byte_at(hi - 1))
    hi -= 1
  end
  s.slice(lo, hi)
end

def ascii_lower(s: StrView) -> String
  n = s.size
  out = String.with_capacity(n)
  i = 0
  while i < n
    b = s.byte_at(i)
    if b >= 65_u8 && b <= 90_u8
      out.push_byte!(b + 32_u8)
    else
      out.push_byte!(b)
    end
    i += 1
  end
  out
end

def all_ascii_digits?(s: StrView) -> Bool
  n = s.size
  return false if n == 0
  i = 0
  while i < n
    b = s.byte_at(i)
    return false if b < 48_u8 || b > 57_u8
    i += 1
  end
  true
end

def contains_path_sep?(s: StrView) -> Bool
  n = s.size
  i = 0
  while i < n
    b = s.byte_at(i)
    return true if b == 47_u8 || b == 92_u8
    i += 1
  end
  false
end

def strip_vdf_comment(line: StrView) -> StrView
  n = line.size
  i = 0
  while i + 1 < n
    if line.byte_at(i) == 47_u8 && line.byte_at(i + 1) == 47_u8
      return line.slice(0, i)
    end
    i += 1
  end
  line
end

# Returns `true` unless `HELIOS_AUTO_BIND_STEAM` explicitly disables auto-binding (`0`/`false`/`off`/`no`).
pub def is_auto_bind_enabled?(env_val: Option[StrView]) -> Bool
  match env_val
    when None then true
    when Some(raw) then
      low = ascii_lower(trim_ws(raw))
      !(low == "0" || low == "false" || low == "off" || low == "no")
  end
end

# Parses double-quoted tokens from a single VDF line with `\\` and `\"` unescaping.
pub def parse_quoted_strings(line: StrView) -> Array[String]
  out = Array[String].new
  n = line.size
  i = 0
  while i < n
    if line.byte_at(i) != 34_u8 # '"'
      i += 1
      next
    end
    i += 1
    sb = String.new
    while i < n
      b = line.byte_at(i)
      if b == 92_u8 && i + 1 < n # '\\'
        nxt = line.byte_at(i + 1)
        if nxt == 92_u8 || nxt == 34_u8
          sb.push_byte!(nxt)
          i += 2
          next
        end
      end
      if b == 34_u8
        i += 1
        break
      end
      sb.push_byte!(b)
      i += 1
    end
    out.push!(take sb)
  end
  out
end

# Minimal path extractor for `libraryfolders.vdf` (matches `"path" "..."` and legacy `"1" "..."`).
pub def extract_vdf_paths(text: StrView) -> Array[String]
  out = Array[String].new
  n = text.size
  start = 0
  i = 0
  while i <= n
    at_end = i == n
    is_nl = if at_end then true else text.byte_at(i) == 10_u8 end
    if is_nl
      trimmed = trim_ws(strip_vdf_comment(text.slice(start, i)))
      quoted = parse_quoted_strings(trimmed)
      if quoted.size.to_i64 >= 2
        key = quoted[0]
        val = quoted[1]
        is_path_key = ascii_lower(key) == "path" || all_ascii_digits?(key)
        if is_path_key && contains_path_sep?(val)
          out.push!(val.to_string)
        end
      end
      start = i + 1
    end
    i += 1
  end
  out
end

def str_lt?(a: StrView, b: StrView) -> Bool
  na = a.size
  nb = b.size
  lim = if na < nb then na else nb end
  i = 0
  while i < lim
    ba = a.byte_at(i)
    bb = b.byte_at(i)
    return ba < bb if ba != bb
    i += 1
  end
  na < nb
end

def sort_strings!(mut arr: Array[String])
  n = arr.size.to_i64
  i = 1
  while i < n
    j = i
    while j > 0 && str_lt?(arr[j], arr[j - 1])
      tmp = arr[j - 1].clone
      arr[j - 1] = arr[j].clone
      arr[j] = take tmp
      j -= 1
    end
    i += 1
  end
end

def arr_contains_str?(arr: Array[String], s: StrView) -> Bool
  n = arr.size.to_i64
  i = 0
  while i < n
    return true if arr[i] == s
    i += 1
  end
  false
end

def discover_steam_libraries(steam_roots: Array[String]) -> Array[String]
  libs = Array[String].new
  subs = ["steamapps", "SteamApps", "config"]
  rn = steam_roots.size.to_i64
  ri = 0
  while ri < rn
    root = steam_roots[ri]
    if fs.is_dir?(root) && !arr_contains_str?(libs, root)
      libs.push!(root.to_string)
    end
    si = 0
    while si < 3
      vdf = path.join(path.join(root, subs[si]), "libraryfolders.vdf")
      match fs.read_string(vdf)
        when Ok(text) then
          extras = extract_vdf_paths(text)
          en = extras.size.to_i64
          ei = 0
          while ei < en
            ex = extras[ei]
            if fs.is_dir?(ex) && !arr_contains_str?(libs, ex)
              libs.push!(ex.to_string)
            end
            ei += 1
          end
        when Err(_) then
      end
      si += 1
    end
    ri += 1
  end
  libs
end

def collect_steamapps_manifests!(sa: StrView, mut parts: Array[String])
  match fs.read_dir(sa)
    when Ok(entries) then
      manifests = Array[String].new
      en = entries.size.to_i64
      ei = 0
      while ei < en
        ename = ascii_lower(entries[ei].name)
        is_manifest = ename == "libraryfolders.vdf" ||
                      (ename.starts_with?("appmanifest_") && ename.ends_with?(".acf"))
        if is_manifest
          secs: Int64 = 0
          flens: Int64 = 0
          match fs.stat(entries[ei].path)
            when Ok(m) then
              secs = m.modified_ms / 1000
              flens = m.size
            when Err(_) then
          end
          manifests.push!("#{ename}:#{secs}:#{flens}")
        end
        ei += 1
      end
      sort_strings!(mut manifests)
      mn = manifests.size.to_i64
      mi = 0
      while mi < mn
        parts.push!(manifests[mi].clone)
        mi += 1
      end
    when Err(_) then
  end
end

def collect_steamapps_common_games!(sa: StrView, mut parts: Array[String])
  common = path.join(sa, "common")
  match fs.read_dir(common)
    when Ok(entries) then
      games = Array[String].new
      en = entries.size.to_i64
      ei = 0
      while ei < en
        if entries[ei].is_dir?
          games.push!("game:#{ascii_lower(entries[ei].name)}")
        end
        ei += 1
      end
      sort_strings!(mut games)
      gn = games.size.to_i64
      gi = 0
      while gi < gn
        parts.push!(games[gi].clone)
        gi += 1
      end
    when Err(_) then
  end
end

def join_pipe_parts(parts: Array[String]) -> String
  joined = String.new
  pn = parts.size.to_i64
  pi = 0
  while pi < pn
    joined.push_byte!(124_u8) if pi > 0 # '|'
    joined.push_str!(parts[pi])
    pi += 1
  end
  joined
end

# Computes a fast deterministic metadata fingerprint of `steamapps` (`libraryfolders.vdf`,
# `appmanifest_*.acf` mtime/size, and `common/*` game directory names). Returns `None` if
# no Steam `steamapps` directories exist yet.
pub def compute_steam_fingerprint(steam_roots: Array[String]) -> Option[String]
  mut parts = Array[String].new
  libs = discover_steam_libraries(steam_roots)
  ln = libs.size.to_i64
  li = 0
  while li < ln
    lib = libs[li]
    c1 = path.join(lib, "steamapps")
    c2 = path.join(lib, "SteamApps")
    steamapps_opt: Option[String] = if fs.is_dir?(c1)
      Some(c1)
    elsif fs.is_dir?(c2)
      Some(c2)
    else
      None
    end
    if sa = steamapps_opt
      parts.push!("lib:#{ascii_lower(sa)}")
      collect_steamapps_manifests!(sa, mut parts)
      collect_steamapps_common_games!(sa, mut parts)
    end
    li += 1
  end
  return None if parts.empty?
  Some(join_pipe_parts(parts))
end

# Resolves sibling `helios-ctl.exe` (or `helios-ctl` on Unix) next to the running agent.
pub def sibling_helios_ctl(current_exe: StrView) -> Option[String]
  return None if current_exe.empty?
  dir = path.dirname(current_exe)
  return None if dir.empty?
  ctl_win = path.join(dir, "helios-ctl.exe")
  return Some(ctl_win) if fs.is_file?(ctl_win)
  ctl_unix = path.join(dir, "helios-ctl")
  if fs.is_file?(ctl_unix)
    Some(ctl_unix)
  else
    None
  end
end

pub struct SteamWatcherState
  last_fingerprint: Option[String]
  polls: UInt64
  binds_triggered: UInt64
end

impl SteamWatcherState
  pub def create -> SteamWatcherState
    SteamWatcherState.new(
      last_fingerprint: None,
      polls: 0_u64,
      binds_triggered: 0_u64
    )
  end
end

# Runs a single Steam library fingerprint check; when the library metadata changes and
# `ctl_exe_opt` is present, invokes `<ctl> bind-steam --only-new` and returns `true`.
pub def poll_steam_watcher_once!(
  mut state: SteamWatcherState,
  steam_roots: Array[String],
  ctl_exe_opt: Option[StrView]
) -> Bool
  state.polls += 1_u64
  fp_opt = compute_steam_fingerprint(steam_roots)
  fp = match fp_opt
    when Some(s) then s
    when None    then return false
  end
  unchanged = match state.last_fingerprint
    when Some(prev) then prev == fp
    when None       then false
  end
  return false if unchanged
  state.last_fingerprint = Some(fp)

  ctl = match ctl_exe_opt
    when Some(c) then c
    when None    then return false
  end
  mut cmd = proc.Command.new(ctl)
  cmd.arg!("bind-steam")
  cmd.arg!("--only-new")
  match cmd.status!
    when Ok(_)  then
      state.binds_triggered += 1_u64
      true
    when Err(_) then false
  end
end

# Runs the background Steam watcher polling loop until `stop_flag_addr` becomes non-zero
# (or `max_iterations` is reached when `max_iterations > 0`).
pub def run_steam_watcher_loop!(
  steam_roots: Array[String],
  ctl_exe_opt: Option[StrView],
  poll_interval_ms: Int64,
  stop_flag_addr: UInt64,
  max_iterations: UInt64
) -> UInt64
  env_v = os.env(ENV_AUTO_BIND_STEAM)
  env_view: Option[StrView] = match env_v
    when Some(s) then Some(s.slice(0, s.size))
    when None    then None
  end
  return 0_u64 if !is_auto_bind_enabled?(env_view)

  mut state = SteamWatcherState.create
  sleep_ms = if poll_interval_ms < 10 then 10 else poll_interval_ms end
  mut iters: UInt64 = 0_u64
  while max_iterations == 0_u64 || iters < max_iterations
    if stop_flag_addr != 0_u64 && Atomic.load_i32_acquire(stop_flag_addr) != 0_i32
      break
    end
    _ = poll_steam_watcher_once!(mut state, steam_roots, ctl_exe_opt)
    iters += 1_u64
    break if max_iterations > 0_u64 && iters >= max_iterations
    if stop_flag_addr != 0_u64 && Atomic.load_i32_acquire(stop_flag_addr) != 0_i32
      break
    end
    sthread.sleep_ms(sleep_ms)
  end
  state.binds_triggered
end
