# Helios Guest Agent — Single-Owner Windows SHM Overflow Policy
#
# Faithfully ports `helios/crates/helios-guest-agent/src/broker/policy.rs`:
# routes lightweight launcher UIs, Chromium/CEF helpers, and hardware probes to AF_VSOCK
# so foreground 3D workloads receive the exclusive `ivshmem.sys` BAR2 SHM lease.

module HeliosGuestAgentPolicy

import std.os as os
import std.io.fs as fs
import std.io.path as path

pub const ENV_OVERFLOW_PROCS: StrView = "HELIOS_BROKER_OVERFLOW_PROCS"

def is_ascii_ws?(b: UInt8) -> Bool
  b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8
end

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8
    b + 32_u8
  else
    b
  end
end

def to_ascii_lower(s: StrView) -> String
  n = s.size
  out = String.with_capacity(n)
  i = 0
  while i < n
    out.push_byte!(ascii_lower_byte(s.byte_at(i)))
    i += 1
  end
  out
end

def trim_ascii(s: StrView) -> StrView
  n = s.size
  lo = 0
  while lo < n && is_ascii_ws?(s.byte_at(lo))
    lo += 1
  end
  hi = n
  while hi > lo && is_ascii_ws?(s.byte_at(hi - 1))
    hi -= 1
  end
  s.slice(lo, hi)
end

def trim_quotes(s: StrView) -> StrView
  n = s.size
  lo = 0
  while lo < n && s.byte_at(lo) == 34_u8
    lo += 1
  end
  hi = n
  while hi > lo && s.byte_at(hi - 1) == 34_u8
    hi -= 1
  end
  s.slice(lo, hi)
end

def strip_comment(line: StrView) -> StrView
  n = line.size
  i = 0
  while i < n
    if line.byte_at(i) == 35_u8 # '#'
      return line.slice(0, i)
    end
    i += 1
  end
  line
end

# Extracts a normalized lowercase executable filename from a Windows (`\`) or POSIX (`/`) path.
pub def extract_exe_basename(raw_path: StrView) -> Option[String]
  trimmed = trim_quotes(trim_ascii(raw_path))
  return None if trimmed.empty?
  n = trimmed.size
  last_sep = -1
  i = 0
  while i < n
    b = trimmed.byte_at(i)
    if b == 92_u8 || b == 47_u8 # '\\' or '/'
      last_sep = i
    end
    i += 1
  end
  leaf = trim_ascii(trimmed.slice(last_sep + 1, n))
  return None if leaf.empty?
  Some(to_ascii_lower(leaf))
end

def default_overflow_list -> Array[String]
  procs = Array[String].with_capacity(17_u64)
  procs.push!("3dmark.exe")
  procs.push!("3dmarkui.exe")
  procs.push!("adapter_info.exe")
  procs.push!("dxr_info.exe")
  procs.push!("dxinfo.exe")
  procs.push!("easyfmsi.exe")
  procs.push!("fmsiscan.exe")
  procs.push!("fmsisvc.exe")
  procs.push!("systeminfohelper.exe")
  procs.push!("slinfo.exe")
  procs.push!("steam.exe")
  procs.push!("steamwebhelper.exe")
  procs.push!("epicgameslauncher.exe")
  procs.push!("epicwebhelper.exe")
  procs.push!("msedgewebview2.exe")
  procs.push!("cefprocess.exe")
  procs.push!("crashreporter.exe")
  procs
end

def list_contains?(procs: Array[String], needle: StrView) -> Bool
  n = procs.size.to_i64
  i = 0
  while i < n
    return true if procs[i] == needle
    i += 1
  end
  false
end

def list_insert!(mut procs: Array[String], val: String)
  return if list_contains?(procs, val)
  procs.push!(take val)
end

def list_remove!(mut procs: Array[String], needle: StrView)
  n = procs.size.to_i64
  i = 0
  while i < n
    if procs[i] == needle
      last = n - 1
      if i != last
        procs[i] = procs[last].clone
      end
      _ = procs.pop!
      return
    end
    i += 1
  end
end

def apply_rule!(mut procs: Array[String], token: StrView)
  if to_ascii_lower(token) == "!clear-defaults"
    procs.clear!
    return
  end
  if !token.empty? && token.byte_at(0) == 45_u8 # '-'
    rest = token.slice(1, token.size)
    if base = extract_exe_basename(rest)
      list_remove!(mut procs, base)
    end
    return
  end
  clean = if !token.empty? && token.byte_at(0) == 43_u8 # '+'
    token.slice(1, token.size)
  else
    token
  end
  if base = extract_exe_basename(clean)
    list_insert!(mut procs, take base)
  end
end

pub struct OverflowPolicy
  procs: Array[String]
end

impl OverflowPolicy
  pub def default -> OverflowPolicy
    OverflowPolicy.from_sources(None, None)
  end

  # Default config file path on Windows (`%ProgramData%\Infinibay\Helios\shm-broker-overflow.txt`).
  pub def default_config_path -> String
    base = os.env_or("ProgramData", r"C:\ProgramData")
    p1 = path.join(base, "Infinibay")
    p2 = path.join(p1, "Helios")
    path.join(p2, "shm-broker-overflow.txt")
  end

  # Loads policy from built-in defaults + optional config file + `HELIOS_BROKER_OVERFLOW_PROCS`.
  pub def load_default -> OverflowPolicy
    cfg_path = OverflowPolicy.default_config_path
    file_text: Option[String] = match fs.read_string(cfg_path)
      when Ok(s)  then Some(s)
      when Err(_) then None
    end
    env_text = os.env(ENV_OVERFLOW_PROCS)
    file_view: Option[StrView] = if ft = file_text then Some(ft.slice(0, ft.size)) else None end
    env_view: Option[StrView] = if et = env_text then Some(et.slice(0, et.size)) else None end
    OverflowPolicy.from_sources(file_view, env_view)
  end

  # Builds a policy deterministically from optional config file text and env var value.
  # Supported directives: `# ...` comments, `!clear-defaults`, `-foo.exe`, `foo.exe`/`+foo.exe`.
  pub def from_sources(file_contents: Option[StrView], env_val: Option[StrView]) -> OverflowPolicy
    procs = default_overflow_list

    if text = file_contents
      n = text.size
      start = 0
      i = 0
      while i <= n
        at_end = i == n
        is_nl = if at_end then true else text.byte_at(i) == 10_u8 end
        if is_nl
          raw_line = text.slice(start, i)
          line = trim_ascii(strip_comment(raw_line))
          if !line.empty?
            apply_rule!(mut procs, line)
          end
          start = i + 1
        end
        i += 1
      end
    end

    if env_str = env_val
      n = env_str.size
      start = 0
      i = 0
      while i <= n
        at_end = i == n
        is_sep = if at_end
          true
        else
          b = env_str.byte_at(i)
          b == 44_u8 || b == 59_u8 || b == 10_u8 || b == 13_u8 # ',' ';' '\n' '\r'
        end
        if is_sep
          tok = trim_ascii(env_str.slice(start, i))
          if !tok.empty?
            apply_rule!(mut procs, tok)
          end
          start = i + 1
        end
        i += 1
      end
    end

    OverflowPolicy.new(procs: take procs)
  end

  pub def should_overflow?(image_path_or_name: StrView) -> Bool
    match extract_exe_basename(image_path_or_name)
      when Some(base) then list_contains?(@procs, base)
      when None       then false
    end
  end

  pub def len -> Size
    @procs.size
  end
end
