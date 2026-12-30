# Helios Freestanding Pure-Demantoid Runtime Shim (`no_alloc`, zero CRT)
# Provides `dm_rt_str_slice` in a separate translation unit so freestanding DLLs importing
# `helios_client_core` (via `std.core.endian`) link cleanly with `-nostdlib` on x64 and x86.

module HeliosUmd12FsRtShim
no_alloc

#[export("helios_fs_str_slice")]
pub trusted def dm_rt_str_slice_fs(out_sv: RawPtr, src_sv: RawPtr, start_p: RawPtr, end_p: RawPtr)
  return if Ffi.null?(out_sv) || Ffi.null?(src_sv)
  ps = Mem.size_of[RawPtr]()
  s_loc = start_p
  e_loc = end_p
  trusted(reason: "compute freestanding width-safe StrView slice {ptr + start, end - start}") do
    if ps == 4_u64
      st = Mem.volatile_read_u32(Mem.addr_of(s_loc))
      en = Mem.volatile_read_u32(Mem.addr_of(e_loc))
      n = if en > st then en - st else 0_u32 end
      base = Mem.volatile_read_u32(src_sv)
      Mem.volatile_write_u32(out_sv, base + st)
      Mem.volatile_write_u32(Ffi.ptr_add(out_sv, 4), n)
    else
      st = Mem.volatile_read_u64(Mem.addr_of(s_loc))
      en = Mem.volatile_read_u64(Mem.addr_of(e_loc))
      n = if en > st then en - st else 0_u64 end
      base = Mem.volatile_read_u64(src_sv)
      Mem.volatile_write_u64(out_sv, base + st)
      Mem.volatile_write_u64(Ffi.ptr_add(out_sv, 8), n)
    end
  end
end
