# Helios Control CLI — JSON Binding Ledger Persistence & Integrity Checks
# Owns:    DirBinding ledger serialization, path normalization, atomic save/load
# Flow:    binder & main -> ledger -> std.io.fs
# Failure: returns Err(String) on corrupt JSON or unwritable ledger paths
# Debug:   Verified by helios-ctl/tests/ctl_binder_test.dm

module HeliosCtlLedger

import std.io.fs as fs
import std.io.path as path
import std.os as os
import policy as pol
import pe as pe

pub struct BoundFile
  dll_name: String
  source_path: String
  dest_path: String
  backup_path: Option[String]
  mode: UInt32
end

pub struct DirBinding
  target_dir: String
  arch: UInt32
  api_profile: UInt32
  with_d3d9: Bool
  skip_d3d9_ui: Bool
  files: Array[BoundFile]
end

pub struct BindingsLedger
  version: UInt32
  bindings: Array[DirBinding]
end

pub def parse_api_profile(s: StrView) -> Result[UInt32, String]
  if pe.ascii_eq_ci?(s, "dx") || pe.ascii_eq_ci?(s, "d3d") || pe.ascii_eq_ci?(s, "default")
    Ok(pol.API_DX)
  elsif pe.ascii_eq_ci?(s, "dxgi")
    Ok(pol.API_DXGI)
  elsif pe.ascii_eq_ci?(s, "dx12") || pe.ascii_eq_ci?(s, "d3d12")
    Ok(pol.API_DX12)
  elsif pe.ascii_eq_ci?(s, "dx11") || pe.ascii_eq_ci?(s, "d3d11")
    Ok(pol.API_DX11)
  elsif pe.ascii_eq_ci?(s, "dx9") || pe.ascii_eq_ci?(s, "d3d9")
    Ok(pol.API_DX9)
  elsif pe.ascii_eq_ci?(s, "gl") || pe.ascii_eq_ci?(s, "opengl") || pe.ascii_eq_ci?(s, "zink")
    Ok(pol.API_GL)
  elsif pe.ascii_eq_ci?(s, "all")
    Ok(pol.API_ALL)
  else
    Err("unknown --api profile '#{s}' (expected: dx, dxgi, dx12, dx11, dx9, gl, all)")
  end
end

pub def api_profile_name(profile: UInt32) -> StrView
  if profile == pol.API_DX
    "dx"
  elsif profile == pol.API_DXGI
    "dxgi"
  elsif profile == pol.API_DX12
    "dx12"
  elsif profile == pol.API_DX11
    "dx11"
  elsif profile == pol.API_DX9
    "dx9"
  elsif profile == pol.API_GL
    "gl"
  elsif profile == pol.API_ALL
    "all"
  else
    "dx"
  end
end

pub def parse_arch_str(s: StrView) -> Result[UInt32, String]
  if pe.ascii_eq_ci?(s, "x64") || pe.ascii_eq_ci?(s, "amd64") || pe.ascii_eq_ci?(s, "64")
    Ok(pol.ARCH_X64)
  elsif pe.ascii_eq_ci?(s, "x32") || pe.ascii_eq_ci?(s, "x86") || pe.ascii_eq_ci?(s, "i386") || pe.ascii_eq_ci?(s, "32")
    Ok(pol.ARCH_X32)
  else
    Err("unknown --arch '#{s}' (expected x64 or x32)")
  end
end

pub def arch_dir_name(arch: UInt32) -> StrView
  if arch == pol.ARCH_X32 then "x32" else "x64" end
end

pub def normalize_dir_key(raw: StrView) -> String
  hi = raw.size
  while hi > 1 && (raw.byte_at(hi - 1) == 47_u8 || raw.byte_at(hi - 1) == 92_u8)
    hi -= 1
  end
  raw.slice(0, hi).to_string
end

def normalize_path_cmp(raw: StrView) -> String
  k = normalize_dir_key(raw)
  mut out = String.with_capacity(k.size)
  for i in 0...k.size
    b = k.byte_at(i)
    if b == 92_u8
      out.push_byte!(47_u8)
    else
      out.push_byte!(b)
    end
  end
  out
end

pub def paths_equal?(a: StrView, b: StrView) -> Bool
  na = normalize_path_cmp(a)
  nb = normalize_path_cmp(b)
  na == nb
end

pub def is_same_or_subpath?(candidate: StrView, root: StrView) -> Bool
  cand = normalize_path_cmp(candidate)
  base = normalize_path_cmp(root)
  return true if cand == base
  return false if cand.size <= base.size
  return false if !cand.starts_with?(base)
  sep = cand.byte_at(base.size)
  sep == 47_u8
end

#[cfg(windows)]
pub def default_ledger_path -> String
  if custom = os.env("HELIOS_BINDINGS_FILE")
    return custom if !custom.empty?
  end
  base = match os.env("ProgramData")
    when Some(v) then if !v.empty? then v else "C:\\ProgramData".to_string end
    when None    then "C:\\ProgramData".to_string
  end
  "#{base}\\Infinibay\\Helios\\bindings.json"
end

#[cfg(not(windows))]
pub def default_ledger_path -> String
  if custom = os.env("HELIOS_BINDINGS_FILE")
    return custom if !custom.empty?
  end
  base = match os.env("XDG_DATA_HOME")
    when Some(v) then if !v.empty? then v else "/tmp".to_string end
    when None    then "/tmp".to_string
  end
  "#{base}/infinibay-helios/bindings.json"
end

def json_escape(s: StrView) -> String
  mut out = String.new
  for i in 0...s.size
    b = s.byte_at(i)
    if b == 34_u8
      out.push_str!("\\\"")
    elsif b == 92_u8
      out.push_str!("\\\\")
    elsif b == 10_u8
      out.push_str!("\\n")
    elsif b == 13_u8
      out.push_str!("\\r")
    elsif b == 9_u8
      out.push_str!("\\t")
    else
      out.push_byte!(b)
    end
  end
  out
end

def parse_json_string_at(raw: StrView, start_quote: Int64) -> Option[String]
  return None if start_quote < 0 || start_quote >= raw.size || raw.byte_at(start_quote) != 34_u8
  mut out = String.new
  i = start_quote + 1
  while i < raw.size
    b = raw.byte_at(i)
    if b == 92_u8 && i + 1 < raw.size
      nxt = raw.byte_at(i + 1)
      if nxt == 34_u8
        out.push_byte!(34_u8)
      elsif nxt == 92_u8
        out.push_byte!(92_u8)
      elsif nxt == 110_u8
        out.push_byte!(10_u8)
      elsif nxt == 114_u8
        out.push_byte!(13_u8)
      elsif nxt == 116_u8
        out.push_byte!(9_u8)
      else
        out.push_byte!(nxt)
      end
      i += 2
      next
    elsif b == 34_u8
      return Some(out)
    end
    out.push_byte!(b)
    i += 1
  end
  None
end

def find_json_delim_from(raw: StrView, target: UInt8, from: Int64) -> Int64
  return -1 if from < 0
  mut in_str = false
  mut i = from
  while i < raw.size
    b = raw.byte_at(i)
    if in_str
      if b == 92_u8 && i + 1 < raw.size
        i += 2
        next
      elsif b == 34_u8
        in_str = false
      end
    else
      if b == 34_u8
        in_str = true
      elsif b == target
        return i
      end
    end
    i += 1
  end
  -1
end

def find_substr_from(hay: StrView, needle: StrView, from: Int64) -> Int64
  hn = hay.size
  nn = needle.size
  return from if nn == 0
  return -1 if from < 0 || nn > hn
  for i in from..(hn - nn)
    matched = true
    for j in 0...nn
      if hay.byte_at(i + j) != needle.byte_at(j)
        matched = false
        break
      end
    end
    return i if matched
  end
  -1
end

def extract_field_str(obj: StrView, key: StrView) -> Option[String]
  needle = "\"#{key}\""
  pos = find_substr_from(obj, needle, 0)
  return None if pos < 0
  colon = find_substr_from(obj, ":", pos + needle.size)
  return None if colon < 0
  q = find_substr_from(obj, "\"", colon + 1)
  return None if q < 0
  parse_json_string_at(obj, q)
end

def extract_field_bool(obj: StrView, key: StrView) -> Bool
  needle = "\"#{key}\""
  pos = find_substr_from(obj, needle, 0)
  return false if pos < 0
  colon = find_substr_from(obj, ":", pos + needle.size)
  return false if colon < 0
  t_pos = find_substr_from(obj, "true", colon + 1)
  f_pos = find_substr_from(obj, "false", colon + 1)
  if t_pos >= 0 && (f_pos < 0 || t_pos < f_pos)
    t_pos - colon <= 8
  else
    false
  end
end

impl BindingsLedger
  pub def create -> BindingsLedger
    BindingsLedger.new(
      version: pol.LEDGER_VERSION,
      bindings: Array[DirBinding].new
    )
  end

  pub def binding_count -> UInt64 = @bindings.size.to_u64

  pub def find_dir_index(dir_key: StrView) -> Option[Size]
    for i in 0...@bindings.size
      return Some(i) if paths_equal?(@bindings[i].target_dir, dir_key)
    end
    None
  end

  pub def upsert!(take binding: DirBinding)
    for i in 0...@bindings.size
      if paths_equal?(@bindings[i].target_dir, binding.target_dir)
        @bindings[i] = take binding
        return
      end
    end
    @bindings.push!(take binding)
  end

  pub def remove_dir!(dir_key: StrView) -> Bool
    for i in 0...@bindings.size
      if paths_equal?(@bindings[i].target_dir, dir_key)
        last = @bindings.pop!
        if i < @bindings.size
          @bindings[i] = last
        end
        return true
      end
    end
    false
  end

  # Deterministic JSON representation matching `bindings.json` schema.
  pub def to_json -> String
    mut out = String.new
    out.push_str!("{\"version\":#{@version},\"bindings\":[")
    for i in 0...@bindings.size
      if i > 0_u64
        out.push_str!(",")
      end
      b = @bindings[i]
      td = json_escape(b.target_dir)
      an = arch_dir_name(b.arch)
      ap = api_profile_name(b.api_profile)
      wd = if b.with_d3d9 then "true" else "false" end
      sd = if b.skip_d3d9_ui then "true" else "false" end
      out.push_str!("{\"target_dir\":\"#{td}\",\"arch\":\"#{an}\",\"api_profile\":\"#{ap}\",\"with_d3d9\":#{wd},\"skip_d3d9_ui\":#{sd},\"files\":[")
      for j in 0...b.files.size
        if j > 0_u64
          out.push_str!(",")
        end
        f = b.files[j]
        dn = json_escape(f.dll_name)
        sp = json_escape(f.source_path)
        dp = json_escape(f.dest_path)
        md = if f.mode == pol.LINK_HARDLINK then "hardlink" else "copy" end
        out.push_str!("{\"dll_name\":\"#{dn}\",\"source_path\":\"#{sp}\",\"dest_path\":\"#{dp}\"")
        if bp = f.backup_path
          bp_esc = json_escape(bp)
          out.push_str!(",\"backup_path\":\"#{bp_esc}\"")
        end
        out.push_str!(",\"mode\":\"#{md}\"}")
      end
      out.push_str!("]}")
    end
    out.push_str!("]}")
    out
  end

  # Parses `bindings.json` written by `to_json` / Rust `helios-ctl`.
  pub def from_json(raw: StrView) -> Result[BindingsLedger, String]
    if find_substr_from(raw, "\"version\"", 0) < 0 || find_substr_from(raw, "\"bindings\"", 0) < 0
      return Err("invalid bindings.json header")
    end
    mut ledger = BindingsLedger.create
    pos: Int64 = 0
    while true
      td_key = find_substr_from(raw, "\"target_dir\"", pos)
      break if td_key < 0
      # Find matching binding object end (`]}` closing `"files":[...]}`)
      files_key = find_substr_from(raw, "\"files\"", td_key)
      break if files_key < 0
      files_arr_start = find_json_delim_from(raw, 91_u8, files_key)
      break if files_arr_start < 0
      files_arr_end = find_json_delim_from(raw, 93_u8, files_arr_start + 1)
      break if files_arr_end < 0

      hdr_slice = raw.slice(td_key, files_key)
      tdir = match extract_field_str(hdr_slice, "target_dir")
        when Some(s) then s
        when None    then return Err("missing target_dir")
      end
      arch_s = match extract_field_str(hdr_slice, "arch")
        when Some(s) then s
        when None    then "x64".to_string
      end
      arch = match parse_arch_str(arch_s)
        when Ok(a)  then a
        when Err(_) then pol.ARCH_X64
      end
      api_s = match extract_field_str(hdr_slice, "api_profile")
        when Some(s) then s
        when None    then "dx".to_string
      end
      api = match parse_api_profile(api_s)
        when Ok(a)  then a
        when Err(_) then pol.API_DX
      end
      wd = extract_field_bool(hdr_slice, "with_d3d9")
      sd = extract_field_bool(hdr_slice, "skip_d3d9_ui")

      mut files = Array[BoundFile].new
      f_pos = files_arr_start + 1
      while f_pos < files_arr_end
        f_start = find_json_delim_from(raw, 123_u8, f_pos)
        break if f_start < 0 || f_start >= files_arr_end
        f_end = find_json_delim_from(raw, 125_u8, f_start + 1)
        break if f_end < 0 || f_end > files_arr_end
        f_obj = raw.slice(f_start, f_end + 1)
        dn = match extract_field_str(f_obj, "dll_name")
          when Some(s) then s
          when None    then "".to_string
        end
        sp = match extract_field_str(f_obj, "source_path")
          when Some(s) then s
          when None    then "".to_string
        end
        dp = match extract_field_str(f_obj, "dest_path")
          when Some(s) then s
          when None    then "".to_string
        end
        bp = extract_field_str(f_obj, "backup_path")
        md_s = match extract_field_str(f_obj, "mode")
          when Some(s) then s
          when None    then "copy".to_string
        end
        md = if md_s == "hardlink" then pol.LINK_HARDLINK else pol.LINK_COPY end
        if !dn.empty?
          files.push!(BoundFile.new(
            dll_name: dn,
            source_path: sp,
            dest_path: dp,
            backup_path: bp,
            mode: md
          ))
        end
        f_pos = f_end + 1
      end

      ledger.upsert!(DirBinding.new(
        target_dir: tdir,
        arch: arch,
        api_profile: api,
        with_d3d9: wd,
        skip_d3d9_ui: sd,
        files: files
      ))
      pos = files_arr_end + 1
    end
    Ok(ledger)
  end

  pub def load_file(ledger_path: StrView) -> Result[BindingsLedger, String]
    return Err("unsafe ledger path") if !pol.is_path_traversal_free?(ledger_path)
    if !fs.exists?(ledger_path)
      return Ok(BindingsLedger.create)
    end
    raw = match fs.read_string(ledger_path)
      when Ok(s)  then s
      when Err(_) then return Err("failed to read ledger: #{ledger_path}")
    end
    from_json(raw)
  end

  pub def save_file!(ledger_path: StrView) -> Result[Unit, String]
    return Err("unsafe ledger path") if !pol.is_path_traversal_free?(ledger_path)
    parent = path.dirname(ledger_path)
    if !parent.empty? && parent != "."
      _ = fs.mkdir_all(parent, 0o755_i32)
    end
    tmp_path = "#{ledger_path}.tmp"
    json = to_json
    match fs.write_string(tmp_path, json)
      when Ok(_)  then
      when Err(_) then return Err("failed to write temp ledger: #{tmp_path}")
    end
    match fs.rename(tmp_path, ledger_path)
      when Ok(_)  then Ok(Unit)
      when Err(_) then
        # Fallback for platforms where rename does not atomically overwrite existing target
        if fs.exists?(ledger_path)
          _ = fs.remove_file(ledger_path)
          match fs.rename(tmp_path, ledger_path)
            when Ok(_)  then Ok(Unit)
            when Err(_) then Err("failed to commit ledger rename: #{ledger_path}")
          end
        else
          Err("failed to commit ledger rename: #{ledger_path}")
        end
    end
  end
end
