# Helios UMD11 — Pure-Demantoid Freestanding Array/String & i686 Math Shims (`no_alloc`)
# Owns:    Minimal kernel32.dll-backed DmArray / DmString / DmStr / i686 64-bit div/mod shims
#          used ONLY when linking freestanding Windows x64/x86 DLLs with helios-shader-compiler.
# Flow:    helios-shader-compiler -> --defsym aliases -> fs_rt -> helios_client_core.win_heap
# Safety:  100% pure Demantoid, ZERO CRT, ZERO msvcrt, ZERO libgcc; never exported in .def!

module HeliosUmd11FsRt
no_alloc

import helios_client_core.win_heap as cc_heap
import hcmd_bridge as u_hcmd

const DM_TAG_STATIC: UInt8 = 0x80_u8
const DM_TAG_HEAP: UInt8 = 0x81_u8

trusted def read_usize_at(p: RawPtr, off: UInt64) -> UInt64
  if Mem.size_of[RawPtr]() == 4_u64
    u_hcmd.read_u32_at(p, off).to_u64
  else
    u_hcmd.read_u64_at(p, off)
  end
end

trusted def write_usize_at!(p: RawPtr, off: UInt64, val: UInt64)
  if Mem.size_of[RawPtr]() == 4_u64
    u_hcmd.write_u32_at!(p, off, val.to_u32)
  else
    u_hcmd.write_u64_at!(p, off, val)
  end
end

# ============================================================================
# 1. Pure-Demantoid i686 64-bit Integer Div/Mod (Zero libgcc!)
# ============================================================================

#[export("helios_udivdi3")]
pub def helios_udivdi3(n: UInt64, d: UInt64) -> UInt64
  return 0_u64 if d == 0_u64
  mut q: UInt64 = 0_u64
  mut r: UInt64 = 0_u64
  mut bit: Int32 = 63_i32
  while bit >= 0_i32
    sh = bit.to_u64
    r = (r << 1_u64) | ((n >> sh) & 1_u64)
    if r >= d
      r -= d
      q = q | (1_u64 << sh)
    end
    bit -= 1_i32
  end
  q
end

#[export("helios_umoddi3")]
pub def helios_umoddi3(n: UInt64, d: UInt64) -> UInt64
  return 0_u64 if d == 0_u64
  mut r: UInt64 = 0_u64
  mut bit: Int32 = 63_i32
  while bit >= 0_i32
    sh = bit.to_u64
    r = (r << 1_u64) | ((n >> sh) & 1_u64)
    if r >= d
      r -= d
    end
    bit -= 1_i32
  end
  r
end

def abs_i64_to_u64(v: Int64) -> UInt64
  if v < 0_i64 then (0_u64 - v.to_u64) else v.to_u64 end
end

#[export("helios_divdi3")]
pub def helios_divdi3(a: Int64, b: Int64) -> Int64
  return 0_i64 if b == 0_i64
  neg = (a < 0_i64) != (b < 0_i64)
  q = helios_udivdi3(abs_i64_to_u64(a), abs_i64_to_u64(b))
  if neg then (0_u64 - q).to_i64 else q.to_i64 end
end

#[export("helios_moddi3")]
pub def helios_moddi3(a: Int64, b: Int64) -> Int64
  return 0_i64 if b == 0_i64
  r = helios_umoddi3(abs_i64_to_u64(a), abs_i64_to_u64(b))
  if a < 0_i64 then (0_u64 - r).to_i64 else r.to_i64 end
end

# ============================================================================
# 2. Freestanding DmArray Shims (`{ data: ptr, len: usize, cap: usize, elem_size: usize }`)
# ============================================================================

#[export("helios_dm_rt_array_new")]
pub trusted def helios_dm_rt_array_new(out: RawPtr, elem_size: RawPtr)
  return if Ffi.null?(out)
  w = Mem.size_of[RawPtr]()
  es = cc_heap.fs_ptr_to_u64(elem_size)
  eff_es = if es != 0_u64 then es else 1_u64 end
  u_hcmd.write_ptr_at!(out, 0_u64, Ffi.null)
  write_usize_at!(out, w, 0_u64)
  write_usize_at!(out, w * 2_u64, 0_u64)
  write_usize_at!(out, w * 3_u64, eff_es)
end

#[export("helios_dm_rt_array_with_capacity")]
pub trusted def helios_dm_rt_array_with_capacity(out: RawPtr, elem_size: RawPtr, cap: RawPtr)
  return if Ffi.null?(out)
  w = Mem.size_of[RawPtr]()
  es = cc_heap.fs_ptr_to_u64(elem_size)
  eff_es = if es != 0_u64 then es else 1_u64 end
  c = cc_heap.fs_ptr_to_u64(cap)
  mut data = Ffi.null
  mut real_cap = 0_u64
  if c > 0_u64 && c <= 67108864_u64
    bytes = c * eff_es
    if bytes <= cc_heap.WIN_HEAP_MAX_ALLOC_BYTES
      data = cc_heap.win_heap_alloc(bytes, 16_u64)
      if !Ffi.null?(data)
        real_cap = c
      end
    end
  end
  u_hcmd.write_ptr_at!(out, 0_u64, data)
  write_usize_at!(out, w, 0_u64)
  write_usize_at!(out, w * 2_u64, real_cap)
  write_usize_at!(out, w * 3_u64, eff_es)
end

trusted def fs_array_grow!(a: RawPtr)
  w = Mem.size_of[RawPtr]()
  old_data = u_hcmd.read_ptr_at(a, 0_u64)
  old_cap = read_usize_at(a, w * 2_u64)
  es_raw = read_usize_at(a, w * 3_u64)
  es = if es_raw != 0_u64 then es_raw else 1_u64 end
  new_cap = if old_cap < 8_u64 then 8_u64 else old_cap * 2_u64 end
  old_bytes = old_cap * es
  new_bytes = new_cap * es
  nd = cc_heap.win_heap_realloc(old_data, old_bytes, new_bytes, 16_u64)
  return if Ffi.null?(nd)
  u_hcmd.write_ptr_at!(a, 0_u64, nd)
  write_usize_at!(a, w * 2_u64, new_cap)
  write_usize_at!(a, w * 3_u64, es)
end

#[export("helios_dm_rt_array_grow_one")]
pub trusted def helios_dm_rt_array_grow_one(a: RawPtr)
  return if Ffi.null?(a)
  w = Mem.size_of[RawPtr]()
  len = read_usize_at(a, w)
  cap = read_usize_at(a, w * 2_u64)
  if len >= cap
    fs_array_grow!(a)
  end
end

#[export("helios_dm_array_push")]
pub trusted def helios_dm_array_push(a: RawPtr, elem: RawPtr)
  return if Ffi.null?(a) || Ffi.null?(elem)
  w = Mem.size_of[RawPtr]()
  len = read_usize_at(a, w)
  cap = read_usize_at(a, w * 2_u64)
  es_raw = read_usize_at(a, w * 3_u64)
  es = if es_raw != 0_u64 then es_raw else 1_u64 end
  mut src = elem
  if len >= cap
    old_data = u_hcmd.read_ptr_at(a, 0_u64)
    old_u = cc_heap.fs_ptr_to_u64(old_data)
    src_u = cc_heap.fs_ptr_to_u64(src)
    in_self = !Ffi.null?(old_data) && cap > 0_u64 && src_u >= old_u && src_u < old_u + cap * es
    self_off = if in_self then src_u - old_u else 0_u64 end
    fs_array_grow!(a)
    if in_self
      src = Ffi.ptr_add(u_hcmd.read_ptr_at(a, 0_u64), self_off.to_i64)
    end
  end
  data = u_hcmd.read_ptr_at(a, 0_u64)
  return if Ffi.null?(data)
  cc_heap.fs_copy_bytes!(Ffi.ptr_add(data, (len * es).to_i64), src, es)
  write_usize_at!(a, w, len + 1_u64)
end

#[export("helios_dm_array_get_ptr")]
pub trusted def helios_dm_array_get_ptr(a: RawPtr, idx: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(a)
  w = Mem.size_of[RawPtr]()
  data = u_hcmd.read_ptr_at(a, 0_u64)
  es = read_usize_at(a, w * 3_u64)
  Ffi.ptr_add(data, (cc_heap.fs_ptr_to_u64(idx) * es).to_i64)
end

#[export("helios_dm_array_free")]
pub trusted def helios_dm_array_free(a: RawPtr)
  return if Ffi.null?(a)
  w = Mem.size_of[RawPtr]()
  data = u_hcmd.read_ptr_at(a, 0_u64)
  cap = read_usize_at(a, w * 2_u64)
  es = read_usize_at(a, w * 3_u64)
  if !Ffi.null?(data)
    cc_heap.win_heap_free(data, cap * es, 16_u64)
  end
  u_hcmd.write_ptr_at!(a, 0_u64, Ffi.null)
  write_usize_at!(a, w, 0_u64)
  write_usize_at!(a, w * 2_u64, 0_u64)
end

# ============================================================================
# 3. Freestanding DmString (3*usize bytes, SSO + Heap) & DmStr (2*usize bytes)
# ============================================================================

trusted def fs_str_init_empty!(s: RawPtr)
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  cc_heap.fs_zero_bytes!(s, str_sz)
  trusted(reason: "write SSO empty tag into DmString") do
    Mem.volatile_write_u8(Ffi.ptr_add(s, sso_max.to_i64), sso_max.to_u8)
  end
end

trusted def fs_str_alloc_heap(cap: UInt64) -> RawPtr
  w = Mem.size_of[RawPtr]()
  hdr_sz = w * 2_u64
  total = hdr_sz + cap + 1_u64
  hdr = cc_heap.win_heap_alloc(total, 16_u64)
  return Ffi.null if Ffi.null?(hdr)
  write_usize_at!(hdr, 0_u64, 1_u64)
  write_usize_at!(hdr, w, cap)
  Ffi.ptr_add(hdr, hdr_sz.to_i64)
end

trusted def fs_str_write_heap!(s: RawPtr, data_ptr: RawPtr, len: UInt64)
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  cc_heap.fs_zero_bytes!(s, str_sz)
  u_hcmd.write_ptr_at!(s, 0_u64, data_ptr)
  write_usize_at!(s, w, len)
  trusted(reason: "write DM_TAG_HEAP into DmString tag byte") do
    Mem.volatile_write_u8(Ffi.ptr_add(s, sso_max.to_i64), DM_TAG_HEAP)
  end
end

trusted def fs_str_from_bytes!(out: RawPtr, src_ptr: RawPtr, len: UInt64)
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  if len <= sso_max
    cc_heap.fs_zero_bytes!(out, str_sz)
    if len > 0_u64 && !Ffi.null?(src_ptr)
      cc_heap.fs_copy_bytes!(out, src_ptr, len)
    end
    trusted(reason: "write SSO remaining-cap tag into DmString") do
      Mem.volatile_write_u8(Ffi.ptr_add(out, sso_max.to_i64), (sso_max - len).to_u8)
    end
    return
  end
  cap = if len < 32_u64 then 32_u64 else len end
  dst = fs_str_alloc_heap(cap)
  if Ffi.null?(dst)
    fs_str_init_empty!(out)
    return
  end
  if !Ffi.null?(src_ptr)
    cc_heap.fs_copy_bytes!(dst, src_ptr, len)
  else
    cc_heap.fs_zero_bytes!(dst, len)
  end
  trusted(reason: "NUL-terminate heap DmString payload") do
    Mem.volatile_write_u8(Ffi.ptr_add(dst, len.to_i64), 0_u8)
  end
  fs_str_write_heap!(out, dst, len)
end

trusted def fs_str_append_bytes!(s: RawPtr, add_ptr: RawPtr, add_len: UInt64)
  return if Ffi.null?(s) || add_len == 0_u64 || Ffi.null?(add_ptr)
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  tag = trusted(reason: "read DmString tag byte") do
    Mem.volatile_read_u8(Ffi.ptr_add(s, sso_max.to_i64))
  end
  if tag.to_u64 <= sso_max
    cur_len = sso_max - tag.to_u64
    total = cur_len + add_len
    if total <= sso_max
      cc_heap.fs_copy_bytes!(Ffi.ptr_add(s, cur_len.to_i64), add_ptr, add_len)
      trusted(reason: "update inline SSO length and NUL") do
        Mem.volatile_write_u8(Ffi.ptr_add(s, total.to_i64), 0_u8)
        Mem.volatile_write_u8(Ffi.ptr_add(s, sso_max.to_i64), (sso_max - total).to_u8)
      end
      return
    end
    new_cap = if total < 32_u64 then 32_u64 else total * 2_u64 end
    dst = fs_str_alloc_heap(new_cap)
    return if Ffi.null?(dst)
    if cur_len > 0_u64 then cc_heap.fs_copy_bytes!(dst, s, cur_len) end
    cc_heap.fs_copy_bytes!(Ffi.ptr_add(dst, cur_len.to_i64), add_ptr, add_len)
    trusted(reason: "NUL-terminate promoted heap DmString") do
      Mem.volatile_write_u8(Ffi.ptr_add(dst, total.to_i64), 0_u8)
    end
    fs_str_write_heap!(s, dst, total)
    return
  end

  cur_ptr = u_hcmd.read_ptr_at(s, 0_u64)
  cur_len = read_usize_at(s, w)
  total = cur_len + add_len
  if tag == DM_TAG_HEAP && !Ffi.null?(cur_ptr)
    hdr_sz = w * 2_u64
    hdr = cc_heap.fs_u64_to_ptr(cc_heap.fs_ptr_to_u64(cur_ptr) - hdr_sz)
    cur_cap = read_usize_at(hdr, w)
    if total <= cur_cap
      cc_heap.fs_copy_bytes!(Ffi.ptr_add(cur_ptr, cur_len.to_i64), add_ptr, add_len)
      trusted(reason: "NUL-terminate grown-in-place DmString") do
        Mem.volatile_write_u8(Ffi.ptr_add(cur_ptr, total.to_i64), 0_u8)
      end
      write_usize_at!(s, w, total)
      return
    end
    new_cap = if total > cur_cap * 2_u64 then total else cur_cap * 2_u64 end
    dst = fs_str_alloc_heap(new_cap)
    return if Ffi.null?(dst)
    if cur_len > 0_u64 then cc_heap.fs_copy_bytes!(dst, cur_ptr, cur_len) end
    cc_heap.fs_copy_bytes!(Ffi.ptr_add(dst, cur_len.to_i64), add_ptr, add_len)
    trusted(reason: "NUL-terminate reallocated heap DmString") do
      Mem.volatile_write_u8(Ffi.ptr_add(dst, total.to_i64), 0_u8)
    end
    cc_heap.win_heap_free(hdr, hdr_sz + cur_cap + 1_u64, 16_u64)
    fs_str_write_heap!(s, dst, total)
    return
  end

  # DM_TAG_STATIC / DM_TAG_REGION: allocate fresh heap copy without freeing static backing
  new_cap = if total < 32_u64 then 32_u64 else total * 2_u64 end
  dst = fs_str_alloc_heap(new_cap)
  return if Ffi.null?(dst)
  if cur_len > 0_u64 && !Ffi.null?(cur_ptr) then cc_heap.fs_copy_bytes!(dst, cur_ptr, cur_len) end
  cc_heap.fs_copy_bytes!(Ffi.ptr_add(dst, cur_len.to_i64), add_ptr, add_len)
  trusted(reason: "NUL-terminate detached static DmString") do
    Mem.volatile_write_u8(Ffi.ptr_add(dst, total.to_i64), 0_u8)
  end
  fs_str_write_heap!(s, dst, total)
end

#[export("helios_dm_rt_string_with_capacity")]
pub trusted def helios_dm_rt_string_with_capacity(out: RawPtr, cap: Int64)
  return if Ffi.null?(out)
  w = Mem.size_of[RawPtr]()
  sso_max = w * 3_u64 - 1_u64
  if cap <= sso_max.to_i64
    fs_str_init_empty!(out)
    return
  end
  rcap = if cap < 32_i64 then 32_u64 else cap.to_u64 end
  dst = fs_str_alloc_heap(rcap)
  if Ffi.null?(dst)
    fs_str_init_empty!(out)
    return
  end
  trusted(reason: "NUL-terminate empty heap DmString") do
    Mem.volatile_write_u8(dst, 0_u8)
  end
  fs_str_write_heap!(out, dst, 0_u64)
end

#[export("helios_dm_rt_string_push_byte")]
pub trusted def helios_dm_rt_string_push_byte(s: RawPtr, byte: UInt8)
  mut b: UInt8 = byte
  fs_str_append_bytes!(s, Mem.addr_of(b), 1_u64)
end

#[export("helios_dm_rt_string_push_str")]
pub trusted def helios_dm_rt_string_push_str(s: RawPtr, src: RawPtr)
  return if Ffi.null?(s) || Ffi.null?(src)
  w = Mem.size_of[RawPtr]()
  p = u_hcmd.read_ptr_at(src, 0_u64)
  len = read_usize_at(src, w)
  fs_str_append_bytes!(s, p, len)
end

# Deep-clones heap strings (unique rc=1 ownership -> 100% thread-safe & zero-leak drop).
#[export("helios_dm_rt_string_clone")]
pub trusted def helios_dm_rt_string_clone(out: RawPtr, src: RawPtr)
  return if Ffi.null?(out)
  if Ffi.null?(src)
    fs_str_init_empty!(out)
    return
  end
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  tag = trusted(reason: "read DmString tag byte for clone") do
    Mem.volatile_read_u8(Ffi.ptr_add(src, sso_max.to_i64))
  end
  if tag == DM_TAG_HEAP
    p = u_hcmd.read_ptr_at(src, 0_u64)
    len = read_usize_at(src, w)
    fs_str_from_bytes!(out, p, len)
  else
    cc_heap.fs_copy_bytes!(out, src, str_sz)
  end
end

#[export("helios_dm_rt_string_drop")]
pub trusted def helios_dm_rt_string_drop(s: RawPtr)
  return if Ffi.null?(s)
  w = Mem.size_of[RawPtr]()
  str_sz = w * 3_u64
  sso_max = str_sz - 1_u64
  tag = trusted(reason: "read DmString tag byte for drop") do
    Mem.volatile_read_u8(Ffi.ptr_add(s, sso_max.to_i64))
  end
  if tag == DM_TAG_HEAP
    p = u_hcmd.read_ptr_at(s, 0_u64)
    if !Ffi.null?(p)
      hdr_sz = w * 2_u64
      hdr = cc_heap.fs_u64_to_ptr(cc_heap.fs_ptr_to_u64(p) - hdr_sz)
      cap = read_usize_at(hdr, w)
      cc_heap.win_heap_free(hdr, hdr_sz + cap + 1_u64, 16_u64)
    end
    fs_str_init_empty!(s)
  end
end

#[export("helios_dm_rt_str_to_string")]
pub trusted def helios_dm_rt_str_to_string(out: RawPtr, s: RawPtr)
  return if Ffi.null?(out)
  if Ffi.null?(s)
    fs_str_init_empty!(out)
    return
  end
  w = Mem.size_of[RawPtr]()
  p = u_hcmd.read_ptr_at(s, 0_u64)
  len = read_usize_at(s, w)
  fs_str_from_bytes!(out, p, len)
end

#[export("helios_dm_rt_str_eq")]
pub trusted def helios_dm_rt_str_eq(a: RawPtr, b: RawPtr) -> Bool
  return true if Ffi.null?(a) && Ffi.null?(b)
  return false if Ffi.null?(a) || Ffi.null?(b)
  w = Mem.size_of[RawPtr]()
  la = read_usize_at(a, w)
  lb = read_usize_at(b, w)
  return false if la != lb
  return true if la == 0_u64
  pa = u_hcmd.read_ptr_at(a, 0_u64)
  pb = u_hcmd.read_ptr_at(b, 0_u64)
  return true if cc_heap.fs_ptr_to_u64(pa) == cc_heap.fs_ptr_to_u64(pb)
  return false if Ffi.null?(pa) || Ffi.null?(pb)
  mut i: UInt64 = 0_u64
  while i < la
    ca = trusted(reason: "compare DmStr byte a") do Mem.volatile_read_u8(Ffi.ptr_add(pa, i.to_i64)) end
    cb = trusted(reason: "compare DmStr byte b") do Mem.volatile_read_u8(Ffi.ptr_add(pb, i.to_i64)) end
    return false if ca != cb
    i += 1_u64
  end
  true
end

#[export("helios_dm_rt_str_slice")]
pub trusted def helios_dm_rt_str_slice(out_sv: RawPtr, src_sv: RawPtr, start_idx: RawPtr, end_idx: RawPtr)
  return if Ffi.null?(out_sv) || Ffi.null?(src_sv)
  w = Mem.size_of[RawPtr]()
  base = u_hcmd.read_ptr_at(src_sv, 0_u64)
  len_u64 = read_usize_at(src_sv, w)
  s0 = cc_heap.fs_ptr_to_u64(start_idx)
  e0 = cc_heap.fs_ptr_to_u64(end_idx)
  s = if s0 <= len_u64 then s0 else len_u64 end
  e1 = if e0 <= len_u64 then e0 else len_u64 end
  e = if e1 >= s then e1 else s end
  out_len = e - s
  u_hcmd.write_ptr_at!(out_sv, 0_u64, Ffi.ptr_add(base, s.to_i64))
  write_usize_at!(out_sv, w, out_len)
end

#[export("helios_dm_rt_puts_str")]
pub trusted def helios_dm_rt_puts_str(_s: RawPtr)
end
