# Helios Control CLI — Valve Steam Discovery & `libraryfolders.vdf` Parser
# Owns:    Steam root discovery (env/Registry), VDF tokenizer, libraryfolders.vdf parser, game dir enumeration
# Flow:    helios-ctl binder -> steam_vdf -> policy & ledger path guards -> std.io.fs
# Failure: rejects traversal paths and malformed VDF tokens safely; missing files return empty arrays
# Debug:   `helios-ctl --self-test` verifies VDF parsing & path sanitization

module HeliosCtlSteamVdf

import std.io.fs as fs
import std.io.path as path
import std.os as os
import policy as pol
import pe as pe
import ledger as led

const ASCII_SPACE: UInt8 = 32_u8
const ASCII_TAB: UInt8 = 9_u8
const ASCII_LF: UInt8 = 10_u8
const ASCII_CR: UInt8 = 13_u8
const ASCII_QUOTE: UInt8 = 34_u8
const ASCII_SLASH: UInt8 = 47_u8
const ASCII_COLON: UInt8 = 58_u8
const ASCII_BACKSLASH: UInt8 = 92_u8
const ASCII_LBRACE: UInt8 = 123_u8
const ASCII_RBRACE: UInt8 = 125_u8

#[cfg(windows)]
extern_spec("advapi32", link: "advapi32", allocator: :none)
  def win_reg_open_key_ex_a(
    hkey: UInt64,
    borrows subkey: RawPtr,
    opts: UInt32,
    sam: UInt32,
    borrows_mut out_hkey: RawPtr
  ) -> Int32 as "RegOpenKeyExA"
  def win_reg_query_value_ex_a(
    hkey: UInt64,
    borrows val_name: RawPtr,
    reserved: RawPtr,
    borrows_mut out_type: RawPtr,
    borrows_mut out_data: RawPtr,
    borrows_mut out_len: RawPtr
  ) -> Int32 as "RegQueryValueExA"
  def win_reg_close_key(hkey: UInt64) -> Int32 as "RegCloseKey"
end

def to_nul_bytes(s: StrView) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity((s.size + 1).to_size)
  for i in 0...s.size
    out.push!(s.byte_at(i))
  end
  out.push!(0_u8)
  out
end

def is_all_ascii_digits?(s: StrView) -> Bool
  return false if s.empty?
  for i in 0...s.size
    b = s.byte_at(i)
    return false if b < 48_u8 || b > 57_u8
  end
  true
end

def trim_ascii_ws(s: StrView) -> StrView
  mut lo = 0
  mut hi = s.size
  while lo < hi
    b = s.byte_at(lo)
    break if b != ASCII_SPACE && b != ASCII_TAB && b != ASCII_LF && b != ASCII_CR && b != 0_u8
    lo += 1
  end
  while hi > lo
    b = s.byte_at(hi - 1)
    break if b != ASCII_SPACE && b != ASCII_TAB && b != ASCII_LF && b != ASCII_CR && b != 0_u8
    hi -= 1
  end
  s.slice(lo, hi)
end

def push_unique_path!(mut list: Array[String], p: StrView)
  return if p.empty?
  for i in 0...list.size
    return if led.paths_equal?(list[i], p)
  end
  list.push!(p.to_string)
end

def ascii_starts_with_ci?(s: StrView, prefix: StrView) -> Bool
  return false if s.size < prefix.size
  pe.ascii_eq_ci?(s.slice(0, prefix.size), prefix)
end

pub def should_skip_steam_common?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "Steamworks Shared") ||
    pe.ascii_eq_ci?(name, "SteamLinuxRuntime") ||
    pe.ascii_eq_ci?(name, "SteamLinuxRuntime_sniper") ||
    pe.ascii_eq_ci?(name, "SteamLinuxRuntime_soldier") ||
    pe.ascii_eq_ci?(name, "Steam Controller Configs") ||
    ascii_starts_with_ci?(name, "Proton ") ||
    ascii_starts_with_ci?(name, "SteamLinuxRuntime_") ||
    pe.ascii_eq_ci?(name, "Redistributables") ||
    pe.ascii_eq_ci?(name, "_CommonRedist")
end

pub def parse_win_reg_steam_value(raw: StrView) -> Option[String]
  trimmed = trim_ascii_ws(raw)
  return None if trimmed.empty? || !pol.is_path_traversal_free?(trimmed)
  has_drive = trimmed.size >= 2 && trimmed.byte_at(1) == ASCII_COLON
  mut out = String.with_capacity(trimmed.size)
  for i in 0...trimmed.size
    b = trimmed.byte_at(i)
    if has_drive && b == ASCII_SLASH
      out.push_byte!(ASCII_BACKSLASH)
    else
      out.push_byte!(b)
    end
  end
  Some(out)
end

#[cfg(windows)]
def read_win_reg_string(hive: UInt64, subkey: StrView, value_name: StrView) -> Option[String]
  sub_c = to_nul_bytes(subkey)
  val_c = to_nul_bytes(value_name)
  mut hkey_slot = Array[UInt64].with_capacity(1_u64)
  hkey_slot.push!(0_u64)
  rc = trusted(reason: "sub_c is NUL-terminated and hkey_slot has 1 UInt64 slot for Win32 RegOpenKeyExA") do
    advapi32.win_reg_open_key_ex_a(hive, sub_c.as_ptr, 0_u32, 0x0002_0019_u32, hkey_slot.as_mut_ptr)
  end
  hkey = hkey_slot[0]
  return None if rc != 0_i32 || hkey == 0_u64
  defer do
    trusted(reason: "closing opened Win32 registry key handle once via RegCloseKey") do
      _ = advapi32.win_reg_close_key(hkey)
    end
  end
  mut reg_type = Array[UInt32].with_capacity(1_u64)
  reg_type.push!(0_u32)
  mut byte_len = Array[UInt32].with_capacity(1_u64)
  byte_len.push!(1024_u32)
  mut buf = Array[UInt8].filled(1024, 0_u8)
  rc_q = trusted(reason: "buf has 1024B capacity matching byte_len for synchronous Win32 RegQueryValueExA") do
    advapi32.win_reg_query_value_ex_a(hkey, val_c.as_ptr, Ffi.null, reg_type.as_mut_ptr, buf.as_mut_ptr, byte_len.as_mut_ptr)
  end
  return None if rc_q != 0_i32
  rt = reg_type[0]
  return None if rt != 1_u32 && rt != 2_u32
  blen = byte_len[0].to_u64
  limit = if blen < 1024_u64 then blen else 1024_u64 end
  mut raw_s = String.new
  for k in 0...limit.to_i64
    b = buf[k.to_size]
    break if b == 0_u8
    raw_s.push_byte!(b)
  end
  parse_win_reg_steam_value(raw_s)
end

#[cfg(windows)]
def platform_steam_roots -> Array[String]
  mut roots = Array[String].new
  hkcu: UInt64 = 0xFFFF_FFFF_8000_0001_u64
  hklm: UInt64 = 0xFFFF_FFFF_8000_0002_u64
  if p1 = read_win_reg_string(hkcu, "Software\\Valve\\Steam", "SteamPath")
    push_unique_path!(mut roots, p1) if fs.is_dir?(p1)
  end
  if p2 = read_win_reg_string(hklm, "SOFTWARE\\WOW6432Node\\Valve\\Steam", "InstallPath")
    push_unique_path!(mut roots, p2) if fs.is_dir?(p2)
  end
  if p3 = read_win_reg_string(hklm, "SOFTWARE\\Valve\\Steam", "InstallPath")
    push_unique_path!(mut roots, p3) if fs.is_dir?(p3)
  end
  if fs.is_dir?("C:\\Program Files (x86)\\Steam")
    push_unique_path!(mut roots, "C:\\Program Files (x86)\\Steam")
  end
  if fs.is_dir?("C:\\Program Files\\Steam")
    push_unique_path!(mut roots, "C:\\Program Files\\Steam")
  end
  roots
end

#[cfg(not(windows))]
def platform_steam_roots -> Array[String]
  Array[String].new
end

pub def discover_steam_roots(explicit_root: Option[StrView]) -> Array[String]
  mut roots = Array[String].new
  if root = explicit_root
    if pol.is_path_traversal_free?(root) && fs.is_dir?(root)
      push_unique_path!(mut roots, root)
    end
    return roots
  end
  if env_root = os.env("HELIOS_STEAM_ROOT")
    trimmed = trim_ascii_ws(env_root)
    if !trimmed.empty? && pol.is_path_traversal_free?(trimmed) && fs.is_dir?(trimmed)
      push_unique_path!(mut roots, trimmed)
    end
  end
  plat = platform_steam_roots
  for i in 0...plat.size
    push_unique_path!(mut roots, plat[i])
  end
  roots
end

def tokenize_vdf(input: StrView) -> Array[String]
  mut tokens = Array[String].new
  n = input.size
  mut i = 0
  while i < n
    b = input.byte_at(i)
    if b == ASCII_SPACE || b == ASCII_TAB || b == ASCII_LF || b == ASCII_CR
      i += 1; next
    end
    if b == ASCII_SLASH && i + 1 < n && input.byte_at(i + 1) == ASCII_SLASH
      while i < n && input.byte_at(i) != ASCII_LF
        i += 1
      end
      next
    end
    if b == ASCII_LBRACE
      tokens.push!("{".to_string); i += 1; next
    elsif b == ASCII_RBRACE
      tokens.push!("}".to_string); i += 1; next
    elsif b == ASCII_QUOTE
      i += 1
      mut s = String.new
      while i < n
        c = input.byte_at(i)
        if c == ASCII_BACKSLASH && i + 1 < n
          nxt = input.byte_at(i + 1)
          if nxt == ASCII_BACKSLASH then s.push_byte!(ASCII_BACKSLASH)
          elsif nxt == ASCII_QUOTE then s.push_byte!(ASCII_QUOTE)
          elsif nxt == 110_u8 then s.push_byte!(ASCII_LF)
          elsif nxt == 116_u8 then s.push_byte!(ASCII_TAB)
          else s.push_byte!(ASCII_BACKSLASH); s.push_byte!(nxt)
          end
          i += 2; next
        elsif c == ASCII_QUOTE
          i += 1; break
        end
        s.push_byte!(c); i += 1
      end
      tokens.push!(s); next
    end
    mut u = String.new
    while i < n
      c = input.byte_at(i)
      break if c == ASCII_SPACE || c == ASCII_TAB || c == ASCII_LF || c == ASCII_CR || c == ASCII_LBRACE || c == ASCII_RBRACE || c == ASCII_QUOTE
      u.push_byte!(c); i += 1
    end
    if !u.empty? then tokens.push!(u) end
  end
  tokens
end

pub def parse_library_folders_vdf(vdf_text: StrView) -> Array[String]
  tokens = tokenize_vdf(vdf_text)
  mut paths = Array[String].new
  mut depth: UInt64 = 0_u64
  mut i: Size = 0_u64
  while i < tokens.size
    tok = tokens[i]
    if tok == "{"
      depth += 1_u64; i += 1_u64
    elsif tok == "}"
      if depth > 0_u64 then depth -= 1_u64 end
      i += 1_u64
    else
      if i + 1_u64 < tokens.size
        val = tokens[i + 1_u64]
        if val != "{" && val != "}"
          trimmed = trim_ascii_ws(val)
          is_modern = depth >= 2_u64 && pe.ascii_eq_ci?(tok, "path")
          is_legacy = depth == 1_u64 && is_all_ascii_digits?(tok)
          if (is_modern || is_legacy) && !trimmed.empty? && pol.is_path_traversal_free?(trimmed)
            push_unique_path!(mut paths, trimmed)
          end
          i += 2_u64; next
        end
      end
      i += 1_u64
    end
  end
  paths
end

def find_steamapps_dir(library_root: StrView) -> Option[String]
  c1 = path.join(library_root, "steamapps")
  return Some(c1) if fs.is_dir?(c1)
  c2 = path.join(library_root, "SteamApps")
  return Some(c2) if fs.is_dir?(c2)
  None
end

pub def discover_steam_libraries(steam_roots: Array[String]) -> Array[String]
  mut libs = Array[String].new
  for i in 0...steam_roots.size
    root = steam_roots[i]
    if fs.is_dir?(root) then push_unique_path!(mut libs, root) end
    mut cands = Array[String].new
    cands.push!(path.join(path.join(root, "steamapps"), "libraryfolders.vdf"))
    cands.push!(path.join(path.join(root, "SteamApps"), "libraryfolders.vdf"))
    cands.push!(path.join(path.join(root, "config"), "libraryfolders.vdf"))
    for ci in 0...cands.size
      match fs.read_string(cands[ci])
        when Ok(vdf_text) then
          parsed = parse_library_folders_vdf(vdf_text)
          for pi in 0...parsed.size
            if fs.is_dir?(parsed[pi]) then push_unique_path!(mut libs, parsed[pi]) end
          end
        when Err(_) then
      end
    end
  end
  libs
end

def str_lt_local?(a: StrView, b: StrView) -> Bool
  lim = if a.size < b.size then a.size else b.size end
  for i in 0...lim
    ba = a.byte_at(i)
    bb = b.byte_at(i)
    return ba < bb if ba != bb
  end
  a.size < b.size
end

def sort_strings_local!(mut arr: Array[String])
  n = arr.size
  return if n <= 1_u64
  for i in 1...n.to_i64
    mut j = i.to_u64
    while j > 0_u64 && str_lt_local?(arr[j], arr[j - 1_u64])
      tmp = arr[j]
      arr[j] = arr[j - 1_u64]
      arr[j - 1_u64] = tmp
      j -= 1_u64
    end
  end
end

pub def discover_steam_game_dirs(library_roots: Array[String]) -> Array[String]
  mut games = Array[String].new
  for i in 0...library_roots.size
    if sa = find_steamapps_dir(library_roots[i])
      common = path.join(sa, "common")
      match fs.read_dir(common)
        when Ok(entries) then
          mut local_games = Array[String].new
          for ei in 0...entries.size
            e = entries[ei]
            if e.is_dir? && !should_skip_steam_common?(e.name)
              local_games.push!(e.path)
            end
          end
          sort_strings_local!(mut local_games)
          for gi in 0...local_games.size
            push_unique_path!(mut games, local_games[gi])
          end
        when Err(_) then
      end
    end
  end
  games
end
