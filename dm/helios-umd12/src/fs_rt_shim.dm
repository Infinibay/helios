# Helios D3D12 UMD — Pure-Demantoid Freestanding Array/String Runtime Shim (`no_alloc`, zero CRT)
# Owns:    Bit-exact width-safe (x64 & x86) implementations of Demantoid's DmArray/DmString/DmStr
#          runtime hooks backed strictly by kernel32!HeapAlloc/HeapReAlloc/HeapFree so
#          helios-shader-compiler links cleanly into freestanding Windows DLLs with -nostdlib!
# Safety:  ZERO CRT, ZERO msvcrt, ZERO ucrtbase, ZERO static mut; strictly kernel32.dll ONLY!

module HeliosUmd12FsRtShim
no_alloc

extern_spec("kernel32", link: "kernel32", allocator: :none, cc: :system)
  def get_process_heap -> RawPtr as "GetProcessHeap"
  def heap_alloc(borrows heap: RawPtr, flags: UInt32, bytes: RawPtr) -> returns_owned RawPtr as "HeapAlloc"
  def heap_realloc(borrows heap: RawPtr, flags: UInt32, consumes mem: RawPtr, bytes: RawPtr) -> returns_owned RawPtr as "HeapReAlloc"
  def heap_free(borrows heap: RawPtr, flags: UInt32, consumes mem: RawPtr) -> Int32 as "HeapFree"
end

const DM_TAG_STATIC: UInt8 = 0x80_u8
const DM_TAG_HEAP: UInt8 = 0x81_u8

trusted def ptr_to_u64(p: RawPtr) -> UInt64
  v = p
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_read_u32(Mem.addr_of(v)).to_u64
  else
    Mem.volatile_read_u64(Mem.addr_of(v))
  end
end

trusted def u64_to_ptr(v: UInt64) -> RawPtr
  Ffi.ptr_add(Ffi.null, v.to_i64)
end

trusted def read_usize(p: RawPtr) -> UInt64
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_read_u32(p).to_u64
  else
    Mem.volatile_read_u64(p)
  end
end

trusted def write_usize(p: RawPtr, v: UInt64)
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(p, v.to_u32)
  else
    Mem.volatile_write_u64(p, v)
  end
end

trusted def win_alloc(bytes: UInt64) -> RawPtr
  sz = if bytes == 0_u64 then 1_u64 else bytes end
  h = kernel32.get_process_heap()
  return Ffi.null if Ffi.null?(h)
  kernel32.heap_alloc(h, 0_u32, u64_to_ptr(sz))
end

trusted def win_alloc_zero(bytes: UInt64) -> RawPtr
  sz = if bytes == 0_u64 then 1_u64 else bytes end
  h = kernel32.get_process_heap()
  return Ffi.null if Ffi.null?(h)
  kernel32.heap_alloc(h, 8_u32, u64_to_ptr(sz))
end

trusted def win_realloc(mem: RawPtr, bytes: UInt64) -> RawPtr
  return win_alloc(bytes) if Ffi.null?(mem)
  sz = if bytes == 0_u64 then 1_u64 else bytes end
  h = kernel32.get_process_heap()
  return Ffi.null if Ffi.null?(h)
  kernel32.heap_realloc(h, 0_u32, mem, u64_to_ptr(sz))
end

trusted def win_free(mem: RawPtr)
  return if Ffi.null?(mem)
  h = kernel32.get_process_heap()
  if !Ffi.null?(h)
    _ = kernel32.heap_free(h, 0_u32, mem)
  end
end

trusted def copy_bytes_safe(dst: RawPtr, src: RawPtr, n: UInt64)
  return if Ffi.null?(dst) || Ffi.null?(src) || n == 0_u64
  du = ptr_to_u64(dst)
  su = ptr_to_u64(src)
  if du > su && du < su + n
    mut i = n
    while i > 0_u64
      i -= 1_u64
      Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), Mem.volatile_read_u8(Ffi.ptr_add(src, i.to_i64)))
    end
  else
    mut i: UInt64 = 0_u64
    while i < n
      Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), Mem.volatile_read_u8(Ffi.ptr_add(src, i.to_i64)))
      i += 1_u64
    end
  end
end

trusted def zero_bytes(dst: RawPtr, n: UInt64)
  return if Ffi.null?(dst)
  mut i: UInt64 = 0_u64
  while i < n
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), 0_u8)
    i += 1_u64
  end
end

# ============================================================================
# 1. DmStr Helpers (`dm_rt_str_slice`, `dm_rt_str_eq`, `dm_rt_str_to_string`)
# ============================================================================

#[export("helios_fs_str_slice")]
pub trusted def fs_str_slice(out_sv: RawPtr, src_sv: RawPtr, start_p: RawPtr, end_p: RawPtr)
  return if Ffi.null?(out_sv)
  ps = Mem.size_of[RawPtr]().to_i64
  if Ffi.null?(src_sv)
    write_usize(out_sv, 0_u64)
    write_usize(Ffi.ptr_add(out_sv, ps), 0_u64)
    return
  end
  base = read_usize(src_sv)
  slen = read_usize(Ffi.ptr_add(src_sv, ps))
  st0 = ptr_to_u64(start_p)
  en0 = ptr_to_u64(end_p)
  st = if st0 > slen then slen else st0 end
  en = if en0 > slen then slen else en0 end
  write_usize(out_sv, base + st)
  write_usize(Ffi.ptr_add(out_sv, ps), if en > st then en - st else 0_u64 end)
end

#[export("helios_fs_str_eq")]
pub trusted def fs_str_eq(a: RawPtr, b: RawPtr) -> Bool
  return ptr_to_u64(a) == ptr_to_u64(b) if Ffi.null?(a) || Ffi.null?(b)
  ps = Mem.size_of[RawPtr]().to_i64
  al = read_usize(Ffi.ptr_add(a, ps))
  bl = read_usize(Ffi.ptr_add(b, ps))
  return false if al != bl
  return true if al == 0_u64
  ap = u64_to_ptr(read_usize(a))
  bp = u64_to_ptr(read_usize(b))
  return false if Ffi.null?(ap) || Ffi.null?(bp)
  mut i: UInt64 = 0_u64
  while i < al
    return false if Mem.volatile_read_u8(Ffi.ptr_add(ap, i.to_i64)) != Mem.volatile_read_u8(Ffi.ptr_add(bp, i.to_i64))
    i += 1_u64
  end
  true
end

# ============================================================================
# 2. DmString SSO + RC Heap Runtime (`dm_rt_string_*`)
# ============================================================================

trusted def str_write_hdr!(s: RawPtr, data_ptr: RawPtr, len: UInt64, tag: UInt8)
  ps = Mem.size_of[RawPtr]().to_i64
  sso_max = 3 * ps - 1
  write_usize(s, ptr_to_u64(data_ptr))
  write_usize(Ffi.ptr_add(s, ps), len)
  write_usize(Ffi.ptr_add(s, 2 * ps), 0_u64)
  Mem.volatile_write_u8(Ffi.ptr_add(s, sso_max), tag)
end

trusted def str_alloc_heap(cap: UInt64) -> RawPtr
  ps = Mem.size_of[RawPtr]().to_u64
  hdr_sz = 2_u64 * ps
  hdr = win_alloc(hdr_sz + cap + 1_u64)
  return Ffi.null if Ffi.null?(hdr)
  write_usize(hdr, 1_u64)
  write_usize(Ffi.ptr_add(hdr, ps.to_i64), cap)
  Ffi.ptr_add(hdr, hdr_sz.to_i64)
end

#[export("helios_fs_string_new")]
pub trusted def fs_string_new(out: RawPtr)
  return if Ffi.null?(out)
  ps = Mem.size_of[RawPtr]().to_i64
  zero_bytes(out, (3 * ps).to_u64)
  Mem.volatile_write_u8(Ffi.ptr_add(out, 3 * ps - 1), (3 * ps - 1).to_u8)
end

#[export("helios_fs_string_with_capacity")]
pub trusted def fs_string_with_capacity(out: RawPtr, cap_i64: Int64)
  return if Ffi.null?(out)
  ps = Mem.size_of[RawPtr]().to_i64
  sso_max = 3 * ps - 1
  if cap_i64 <= sso_max
    fs_string_new(out)
    return
  end
  data = str_alloc_heap(cap_i64.to_u64)
  if Ffi.null?(data)
    fs_string_new(out)
    return
  end
  Mem.volatile_write_u8(data, 0_u8)
  str_write_hdr!(out, data, 0_u64, DM_TAG_HEAP)
end

#[export("helios_fs_string_clone")]
pub trusted def fs_string_clone(out: RawPtr, src: RawPtr)
  return if Ffi.null?(out) || Ffi.null?(src)
  ps = Mem.size_of[RawPtr]().to_i64
  sso_max = 3 * ps - 1
  tag = Mem.volatile_read_u8(Ffi.ptr_add(src, sso_max))
  if tag == DM_TAG_HEAP
    p = u64_to_ptr(read_usize(src))
    if !Ffi.null?(p)
      hdr = Ffi.ptr_add(p, -2 * ps)
      write_usize(hdr, read_usize(hdr) + 1_u64)
    end
  end
  copy_bytes_safe(out, src, (3 * ps).to_u64)
end

#[export("helios_fs_string_drop")]
pub trusted def fs_string_drop(s: RawPtr)
  return if Ffi.null?(s)
  ps = Mem.size_of[RawPtr]().to_i64
  sso_max = 3 * ps - 1
  tag = Mem.volatile_read_u8(Ffi.ptr_add(s, sso_max))
  if tag == DM_TAG_HEAP
    p = u64_to_ptr(read_usize(s))
    if !Ffi.null?(p)
      hdr = Ffi.ptr_add(p, -2 * ps)
      rc = read_usize(hdr)
      if rc <= 1_u64
        win_free(hdr)
      else
        write_usize(hdr, rc - 1_u64)
      end
    end
  end
  fs_string_new(s)
end

trusted def str_push_bytes_impl!(s: RawPtr, add_ptr: RawPtr, add_len: UInt64)
  return if Ffi.null?(s) || Ffi.null?(add_ptr) || add_len == 0_u64
  ps = Mem.size_of[RawPtr]().to_i64
  sso_max = 3 * ps - 1
  tag = Mem.volatile_read_u8(Ffi.ptr_add(s, sso_max))
  is_sso = tag.to_i64 <= sso_max
  cur_ptr = if is_sso then s else u64_to_ptr(read_usize(s)) end
  cur_len = if is_sso then (sso_max - tag.to_i64).to_u64 else read_usize(Ffi.ptr_add(s, ps)) end
  new_len = cur_len + add_len

  if is_sso && new_len <= sso_max.to_u64
    copy_bytes_safe(Ffi.ptr_add(s, cur_len.to_i64), add_ptr, add_len)
    Mem.volatile_write_u8(Ffi.ptr_add(s, new_len.to_i64), 0_u8)
    Mem.volatile_write_u8(Ffi.ptr_add(s, sso_max), (sso_max.to_u64 - new_len).to_u8)
    return
  end

  if tag == DM_TAG_HEAP && !Ffi.null?(cur_ptr)
    hdr = Ffi.ptr_add(cur_ptr, -2 * ps)
    rc = read_usize(hdr)
    cap = read_usize(Ffi.ptr_add(hdr, ps))
    add_u = ptr_to_u64(add_ptr)
    cur_u = ptr_to_u64(cur_ptr)
    self_alias = add_u < cur_u + cur_len && (add_u >= cur_u || cur_u - add_u < add_len)
    if rc == 1_u64 && !self_alias
      if new_len <= cap
        copy_bytes_safe(Ffi.ptr_add(cur_ptr, cur_len.to_i64), add_ptr, add_len)
        Mem.volatile_write_u8(Ffi.ptr_add(cur_ptr, new_len.to_i64), 0_u8)
        str_write_hdr!(s, cur_ptr, new_len, DM_TAG_HEAP)
        return
      end
      dbl = cap * 2_u64
      mut new_cap = if new_len > dbl then new_len else dbl end
      if new_cap < 32_u64 then new_cap = 32_u64 end
      nhdr = win_realloc(hdr, (2 * ps).to_u64 + new_cap + 1_u64)
      return if Ffi.null?(nhdr)
      write_usize(Ffi.ptr_add(nhdr, ps), new_cap)
      dst = Ffi.ptr_add(nhdr, 2 * ps)
      copy_bytes_safe(Ffi.ptr_add(dst, cur_len.to_i64), add_ptr, add_len)
      Mem.volatile_write_u8(Ffi.ptr_add(dst, new_len.to_i64), 0_u8)
      str_write_hdr!(s, dst, new_len, DM_TAG_HEAP)
      return
    end
  end

  new_cap = if new_len > 32_u64 then new_len else 32_u64 end
  dst = str_alloc_heap(new_cap)
  return if Ffi.null?(dst)
  if cur_len > 0_u64 && !Ffi.null?(cur_ptr)
    copy_bytes_safe(dst, cur_ptr, cur_len)
  end
  copy_bytes_safe(Ffi.ptr_add(dst, cur_len.to_i64), add_ptr, add_len)
  Mem.volatile_write_u8(Ffi.ptr_add(dst, new_len.to_i64), 0_u8)
  fs_string_drop(s)
  str_write_hdr!(s, dst, new_len, DM_TAG_HEAP)
end

#[export("helios_fs_string_push_byte")]
pub trusted def fs_string_push_byte(s: RawPtr, b: UInt8)
  mut byte_val: UInt8 = b
  str_push_bytes_impl!(s, Mem.addr_of(byte_val), 1_u64)
end

#[export("helios_fs_string_push_str")]
pub trusted def fs_string_push_str(s: RawPtr, add_sv: RawPtr)
  return if Ffi.null?(s) || Ffi.null?(add_sv)
  ps = Mem.size_of[RawPtr]().to_i64
  p = u64_to_ptr(read_usize(add_sv))
  l = read_usize(Ffi.ptr_add(add_sv, ps))
  str_push_bytes_impl!(s, p, l)
end

#[export("helios_fs_str_to_string")]
pub trusted def fs_str_to_string(out: RawPtr, sv: RawPtr)
  return if Ffi.null?(out)
  fs_string_new(out)
  return if Ffi.null?(sv)
  ps = Mem.size_of[RawPtr]().to_i64
  p = u64_to_ptr(read_usize(sv))
  l = read_usize(Ffi.ptr_add(sv, ps))
  str_push_bytes_impl!(out, p, l)
end

# ============================================================================
# 3. DmArray Runtime (`dm_rt_array_*`, `dm_array_*`)
# ============================================================================

#[export("helios_fs_array_new")]
pub trusted def fs_array_new(out: RawPtr, elem_sz_p: RawPtr)
  return if Ffi.null?(out)
  ps = Mem.size_of[RawPtr]().to_i64
  es0 = ptr_to_u64(elem_sz_p)
  es = if es0 == 0_u64 then 1_u64 else es0 end
  write_usize(out, 0_u64)
  write_usize(Ffi.ptr_add(out, ps), 0_u64)
  write_usize(Ffi.ptr_add(out, 2 * ps), 0_u64)
  write_usize(Ffi.ptr_add(out, 3 * ps), es)
end

#[export("helios_fs_array_with_capacity")]
pub trusted def fs_array_with_capacity(out: RawPtr, elem_sz_p: RawPtr, cap_p: RawPtr)
  return if Ffi.null?(out)
  ps = Mem.size_of[RawPtr]().to_i64
  es0 = ptr_to_u64(elem_sz_p)
  es = if es0 == 0_u64 then 1_u64 else es0 end
  cap = ptr_to_u64(cap_p)
  data = if cap > 0_u64 && cap <= (0x7FFF_FFFF_u64 / es) then win_alloc(cap * es) else Ffi.null end
  eff_cap = if Ffi.null?(data) then 0_u64 else cap end
  write_usize(out, ptr_to_u64(data))
  write_usize(Ffi.ptr_add(out, ps), 0_u64)
  write_usize(Ffi.ptr_add(out, 2 * ps), eff_cap)
  write_usize(Ffi.ptr_add(out, 3 * ps), es)
end

#[export("helios_fs_array_filled_zero")]
pub trusted def fs_array_filled_zero(out: RawPtr, elem_sz_p: RawPtr, len_p: RawPtr)
  return if Ffi.null?(out)
  ps = Mem.size_of[RawPtr]().to_i64
  es0 = ptr_to_u64(elem_sz_p)
  es = if es0 == 0_u64 then 1_u64 else es0 end
  ln = ptr_to_u64(len_p)
  data = if ln > 0_u64 && ln <= (0x7FFF_FFFF_u64 / es) then win_alloc_zero(ln * es) else Ffi.null end
  eff_ln = if Ffi.null?(data) then 0_u64 else ln end
  write_usize(out, ptr_to_u64(data))
  write_usize(Ffi.ptr_add(out, ps), eff_ln)
  write_usize(Ffi.ptr_add(out, 2 * ps), eff_ln)
  write_usize(Ffi.ptr_add(out, 3 * ps), es)
end

#[export("helios_fs_array_grow_one")]
pub trusted def fs_array_grow_one(arr: RawPtr)
  return if Ffi.null?(arr)
  ps = Mem.size_of[RawPtr]().to_i64
  data = u64_to_ptr(read_usize(arr))
  cap = read_usize(Ffi.ptr_add(arr, 2 * ps))
  es0 = read_usize(Ffi.ptr_add(arr, 3 * ps))
  es = if es0 == 0_u64 then 1_u64 else es0 end
  max_cap = 0x7FFF_FFFF_u64 / es
  return if cap >= max_cap
  new_cap = if cap == 0_u64
    if 8_u64 <= max_cap then 8_u64 else max_cap end
  elsif cap <= max_cap / 2_u64
    cap * 2_u64
  else
    max_cap
  end
  return if new_cap <= cap
  np = if Ffi.null?(data) then win_alloc(new_cap * es) else win_realloc(data, new_cap * es) end
  return if Ffi.null?(np)
  write_usize(arr, ptr_to_u64(np))
  write_usize(Ffi.ptr_add(arr, 2 * ps), new_cap)
  write_usize(Ffi.ptr_add(arr, 3 * ps), es)
end

#[export("helios_fs_array_push")]
pub trusted def fs_array_push(arr: RawPtr, elem: RawPtr)
  return if Ffi.null?(arr) || Ffi.null?(elem)
  ps = Mem.size_of[RawPtr]().to_i64
  ln = read_usize(Ffi.ptr_add(arr, ps))
  cap = read_usize(Ffi.ptr_add(arr, 2 * ps))
  es0 = read_usize(Ffi.ptr_add(arr, 3 * ps))
  es = if es0 == 0_u64 then 1_u64 else es0 end
  mut src = elem
  if ln >= cap
    old_data = u64_to_ptr(read_usize(arr))
    mut has_self = false
    mut self_off: UInt64 = 0_u64
    if !Ffi.null?(old_data) && cap > 0_u64
      st = ptr_to_u64(old_data)
      en = st + cap * es
      su = ptr_to_u64(src)
      if su >= st && su < en
        has_self = true
        self_off = su - st
      end
    end
    fs_array_grow_one(arr)
    cap_after = read_usize(Ffi.ptr_add(arr, 2 * ps))
    return if ln >= cap_after
    if has_self
      src = Ffi.ptr_add(u64_to_ptr(read_usize(arr)), self_off.to_i64)
    end
  end
  data = u64_to_ptr(read_usize(arr))
  return if Ffi.null?(data)
  copy_bytes_safe(Ffi.ptr_add(data, (ln * es).to_i64), src, es)
  write_usize(Ffi.ptr_add(arr, ps), ln + 1_u64)
end

#[export("helios_fs_array_get_ptr")]
pub trusted def fs_array_get_ptr(arr: RawPtr, idx_p: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(arr)
  ps = Mem.size_of[RawPtr]().to_i64
  data = u64_to_ptr(read_usize(arr))
  es0 = read_usize(Ffi.ptr_add(arr, 3 * ps))
  es = if es0 == 0_u64 then 1_u64 else es0 end
  Ffi.ptr_add(data, (ptr_to_u64(idx_p) * es).to_i64)
end

#[export("helios_fs_array_free")]
pub trusted def fs_array_free(arr: RawPtr)
  return if Ffi.null?(arr)
  ps = Mem.size_of[RawPtr]().to_i64
  data = u64_to_ptr(read_usize(arr))
  win_free(data) if !Ffi.null?(data)
  write_usize(arr, 0_u64)
  write_usize(Ffi.ptr_add(arr, ps), 0_u64)
  write_usize(Ffi.ptr_add(arr, 2 * ps), 0_u64)
end

#[export("helios_fs_array_oob_abort")]
pub trusted def fs_array_oob_abort(_idx: RawPtr, _len: RawPtr)
  ()
end

#[export("helios_fs_contract_fail")]
pub trusted def fs_contract_fail(_kind: RawPtr, _fn_name: RawPtr, _expr: RawPtr)
  ()
end
