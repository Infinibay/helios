# Helios Shader Compiler — Canonical SPIR-V Type & Constant Interning Tables
# Owns:    Deduplicated TypeTable & ConstTable so spirv-val never sees duplicate scalar/vector/pointer types
# Flow:    spirv_emit -> spirv_types -> type/const SSA IDs + ordered type/const instruction stream
# Safety:  100% pure Demantoid (zero FFI/Unsafe)

module HeliosShaderSpirvTypes

import spirv_ops as ops

# ============================================================================
# 1. Type Key & Constant Key Definitions
# ============================================================================

pub const TK_VOID: UInt32 = 1_u32
pub const TK_BOOL: UInt32 = 2_u32
pub const TK_INT: UInt32 = 3_u32
pub const TK_FLOAT: UInt32 = 4_u32
pub const TK_VECTOR: UInt32 = 5_u32
pub const TK_MATRIX: UInt32 = 6_u32
pub const TK_ARRAY: UInt32 = 7_u32
pub const TK_RUNTIME_ARRAY: UInt32 = 8_u32
pub const TK_IMAGE: UInt32 = 9_u32
pub const TK_SAMPLER: UInt32 = 10_u32
pub const TK_SAMPLED_IMAGE: UInt32 = 11_u32
pub const TK_POINTER: UInt32 = 12_u32
pub const TK_FUNCTION: UInt32 = 13_u32

pub struct TypeEntry
  kind: UInt32
  a: UInt32
  b: UInt32
  c: UInt32
  d: UInt32
  e: UInt32
  f: UInt32
  g: UInt32
  extra: Array[UInt32]
  id: UInt32
end

pub const CK_BOOL: UInt32 = 1_u32
pub const CK_SCALAR32: UInt32 = 2_u32
pub const CK_SCALAR64: UInt32 = 3_u32
pub const CK_COMPOSITE: UInt32 = 4_u32
pub const CK_NULL: UInt32 = 5_u32

pub struct ConstEntry
  kind: UInt32
  ty_id: UInt32
  w0: UInt32
  w1: UInt32
  elems: Array[UInt32]
  id: UInt32
end

def u32_arrays_eq?(a: Array[UInt32], b: Array[UInt32]) -> Bool
  return false if a.size != b.size
  i: Int64 = 0
  while i < a.size
    return false if a[i] != b[i]
    i += 1
  end
  true
end

pub struct TypeConstTables
  types: Array[TypeEntry]
  consts: Array[ConstEntry]
  words: Array[UInt32]  # Ordered Section-9 OpType*/OpConstant* instruction stream
end

impl TypeConstTables
  pub def create -> TypeConstTables
    TypeConstTables.new(
      types: Array[TypeEntry].with_capacity(64_u64),
      consts: Array[ConstEntry].with_capacity(64_u64),
      words: Array[UInt32].with_capacity(256_u64)
    )
  end

  pub def find_type(
    kind: UInt32,
    a: UInt32,
    b: UInt32,
    c: UInt32,
    d: UInt32,
    e: UInt32,
    f: UInt32,
    g: UInt32,
    extra: Array[UInt32]
  ) -> Option[UInt32]
    i: Int64 = 0
    while i < @types.size
      t = @types[i]
      if t.kind == kind && t.a == a && t.b == b && t.c == c &&
         t.d == d && t.e == e && t.f == f && t.g == g &&
         u32_arrays_eq?(t.extra, extra)
        return Some(t.id)
      end
      i += 1
    end
    None
  end

  pub def register_type!(
    kind: UInt32,
    a: UInt32,
    b: UInt32,
    c: UInt32,
    d: UInt32,
    e: UInt32,
    f: UInt32,
    g: UInt32,
    take extra: Array[UInt32],
    id: UInt32
  )
    @types.push!(TypeEntry.new(
      kind: kind, a: a, b: b, c: c, d: d, e: e, f: f, g: g,
      extra: take extra, id: id
    ))
  end

  pub def find_const(kind: UInt32, ty_id: UInt32, w0: UInt32, w1: UInt32, elems: Array[UInt32]) -> Option[UInt32]
    i: Int64 = 0
    while i < @consts.size
      c = @consts[i]
      if c.kind == kind && c.ty_id == ty_id && c.w0 == w0 && c.w1 == w1 && u32_arrays_eq?(c.elems, elems)
        return Some(c.id)
      end
      i += 1
    end
    None
  end

  pub def register_const!(kind: UInt32, ty_id: UInt32, w0: UInt32, w1: UInt32, take elems: Array[UInt32], id: UInt32)
    @consts.push!(ConstEntry.new(kind: kind, ty_id: ty_id, w0: w0, w1: w1, elems: take elems, id: id))
  end

  pub def emit_raw!(opcode: UInt32, args: Array[UInt32])
    wc = (1 + args.size).to_u32
    @words.push!((wc << 16_u32) | opcode)
    i: Int64 = 0
    while i < args.size
      @words.push!(args[i])
      i += 1
    end
  end
end
