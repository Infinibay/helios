# Helios Shader Compiler — Frozen <= 4-Set Descriptor Binding ABI & Reflection Manifest
# Owns:    Canonical descriptor set/binding layout for DxbcGfx, DxbcCs, Glsl, DxilRootSig (RFC-0003 §1.2)
#          + formally verified Descriptor Binding Injectivity Proofs (dm verify)
# Safety:  100% pure Demantoid; guarantees <= 4 sets everywhere and zero cross-stage/cross-kind collisions

module HeliosShaderBindingAbi

import shader_cache as cache

# ============================================================================
# 1. Canonical ABI, Stage & Resource Kind Tags
# ============================================================================

pub const ABI_DXBC_GFX: UInt32 = 0_u32
pub const ABI_DXBC_CS: UInt32 = 1_u32
pub const ABI_GLSL: UInt32 = 2_u32
pub const ABI_DXIL_ROOT_SIG: UInt32 = 3_u32

pub const STAGE_PS: UInt32 = 0_u32
pub const STAGE_VS: UInt32 = 1_u32
pub const STAGE_GS: UInt32 = 2_u32
pub const STAGE_HS: UInt32 = 3_u32
pub const STAGE_DS: UInt32 = 4_u32
pub const STAGE_CS: UInt32 = 5_u32

pub const RES_CBV: UInt32 = 0_u32
pub const RES_SAMPLER: UInt32 = 1_u32
pub const RES_SRV: UInt32 = 2_u32
pub const RES_UAV: UInt32 = 3_u32
pub const RES_UAV_COUNTER: UInt32 = 4_u32

# DXBC per-stage binding slot bases (RFC-0003 §1.2)
pub const DXBC_CBV_BASE: UInt32 = 0_u32       # cb0..13  (14 slots)
pub const DXBC_CBV_COUNT: UInt32 = 14_u32
pub const DXBC_SAMPLER_BASE: UInt32 = 14_u32  # s0..15   (16 slots)
pub const DXBC_SAMPLER_COUNT: UInt32 = 16_u32
pub const DXBC_SRV_BASE: UInt32 = 30_u32      # t0..127  (128 slots)
pub const DXBC_SRV_COUNT: UInt32 = 128_u32
pub const DXBC_UAV_BASE: UInt32 = 158_u32     # u0..63   (64 slots)
pub const DXBC_UAV_COUNT: UInt32 = 64_u32
pub const DXBC_UAV_CNT_BASE: UInt32 = 222_u32 # u_cnt 0..63 (64 slots)

# Set 2 sub-ranges for HS / DS / GS (each 256 bindings wide)
pub const DXBC_HS_BINDING_OFFSET: UInt32 = 0_u32
pub const DXBC_DS_BINDING_OFFSET: UInt32 = 256_u32
pub const DXBC_GS_BINDING_OFFSET: UInt32 = 512_u32

# DXIL Root Signature 4-Set ABI (RFC-0003 §1.2)
pub const DXIL_SET_BINDLESS_RES: UInt32 = 0_u32
pub const DXIL_SET_SAMPLER_HEAP: UInt32 = 1_u32
pub const DXIL_SET_INLINE_PUSH_DESC: UInt32 = 2_u32
pub const DXIL_SET_STATIC_SAMPLERS: UInt32 = 3_u32
pub const DXIL_MAX_PUSH_CONSTANT_BYTES: UInt32 = 128_u32
pub const DXIL_MAX_SAMPLER_HEAP: UInt32 = 2048_u32

pub const MAX_DESCRIPTOR_SETS: UInt32 = 4_u32
pub const MAX_PUSH_DESCRIPTOR_BINDINGS: UInt32 = 32_u32

# ============================================================================
# 2. Formally Verified Descriptor Set Bounds & Binding Injectivity Proofs
# ============================================================================

# Returns the Vulkan descriptor set index for a DXBC stage under DxbcGfx or DxbcCs.
# Proves set index is strictly < 4 (<= 2 for DxbcGfx, == 0 for DxbcCs).
pub verified total def dxbc_descriptor_set(stage: UInt32) -> res: UInt32
  requires stage <= 5_u32
  ensures  res < 4_u32
  ensures  (stage == 0_u32 || stage == 5_u32 ==> res == 0_u32)
  ensures  (stage == 1_u32 ==> res == 1_u32)
  ensures  (stage >= 2_u32 && stage <= 4_u32 ==> res == 2_u32)

  if stage == STAGE_PS || stage == STAGE_CS
    0_u32
  elsif stage == STAGE_VS
    1_u32
  else
    2_u32
  end
end

# Returns the intra-stage base offset for Set 2 stages (HS=0, DS=256, GS=512) and 0 for PS/VS/CS.
pub verified total def dxbc_stage_binding_base(stage: UInt32) -> res: UInt32
  requires stage <= 5_u32
  ensures  (stage == 3_u32 ==> res == 0_u32)
  ensures  (stage == 4_u32 ==> res == 256_u32)
  ensures  (stage == 2_u32 ==> res == 512_u32)
  ensures  (stage == 0_u32 || stage == 1_u32 || stage == 5_u32 ==> res == 0_u32)

  if stage == STAGE_DS
    DXBC_DS_BINDING_OFFSET
  elsif stage == STAGE_GS
    DXBC_GS_BINDING_OFFSET
  else
    0_u32
  end
end

# Validates resource register index for a given resource kind.
pub verified total def dxbc_reg_in_range?(res_kind: UInt32, reg_idx: UInt32) -> res: Bool
  ensures (res_kind == 0_u32 ==> res == (reg_idx < 14_u32))
  ensures (res_kind == 1_u32 ==> res == (reg_idx < 16_u32))
  ensures (res_kind == 2_u32 ==> res == (reg_idx < 128_u32))
  ensures ((res_kind == 3_u32 || res_kind == 4_u32) ==> res == (reg_idx < 64_u32))
  ensures (res_kind > 4_u32 ==> res == false)

  if res_kind == RES_CBV
    reg_idx < DXBC_CBV_COUNT
  elsif res_kind == RES_SAMPLER
    reg_idx < DXBC_SAMPLER_COUNT
  elsif res_kind == RES_SRV
    reg_idx < DXBC_SRV_COUNT
  elsif res_kind == RES_UAV || res_kind == RES_UAV_COUNTER
    reg_idx < DXBC_UAV_COUNT
  else
    false
  end
end

# Proves whether a `(stage, res_kind)` pair is legal under the DxbcGfx/DxbcCs descriptor ABI
# (Set 2 HS/DS/GS stages are restricted to CBV/Sampler/SRV so 256-slot sub-ranges never overlap).
pub verified total def dxbc_stage_supports_res_kind?(stage: UInt32, res_kind: UInt32) -> res: Bool
  requires stage <= 5_u32
  ensures  (res_kind > 4_u32 ==> res == false)
  ensures  (stage >= 2_u32 && stage <= 4_u32 && res_kind > 2_u32 ==> res == false)
  ensures  ((stage <= 1_u32 || stage == 5_u32) && res_kind <= 4_u32 ==> res == true)

  if res_kind > 4_u32
    false
  elsif stage >= 2_u32 && stage <= 4_u32
    res_kind <= 2_u32
  else
    true
  end
end

# Maps `(stage, res_kind, reg_idx)` to its canonical Vulkan binding number.
# Note: HS/DS/GS only use CBV/Sampler/SRV (0..157) inside their 256-slot sub-range of Set 2.
pub verified total def dxbc_binding_index(stage: UInt32, res_kind: UInt32, reg_idx: UInt32) -> res: UInt32
  requires stage <= 5_u32
  requires dxbc_reg_in_range?(res_kind, reg_idx)
  requires (stage >= 2_u32 && stage <= 4_u32 ==> res_kind <= 2_u32)
  ensures  res <= 767_u32
  ensures  (stage == 3_u32 ==> res < 256_u32)
  ensures  (stage == 4_u32 ==> res >= 256_u32 && res < 512_u32)
  ensures  (stage == 2_u32 ==> res >= 512_u32 && res < 768_u32)

  base = dxbc_stage_binding_base(stage)
  local_off: UInt32 = if res_kind == RES_CBV
    DXBC_CBV_BASE + reg_idx
  elsif res_kind == RES_SAMPLER
    DXBC_SAMPLER_BASE + reg_idx
  elsif res_kind == RES_SRV
    DXBC_SRV_BASE + reg_idx
  elsif res_kind == RES_UAV
    DXBC_UAV_BASE + reg_idx
  else
    DXBC_UAV_CNT_BASE + reg_idx
  end
  base + local_off
end

# Descriptor Binding Injectivity Theorem for DxbcGfx:
# For ANY two distinct graphics `(stage, kind, reg)` tuples, their `(set, binding)` pairs NEVER collide!
pub verified total def verify_dxbc_gfx_binding_injective?(
  s1: UInt32, k1: UInt32, r1: UInt32,
  s2: UInt32, k2: UInt32, r2: UInt32
) -> res: Bool
  requires s1 <= 4_u32 && s2 <= 4_u32
  requires dxbc_reg_in_range?(k1, r1) && dxbc_reg_in_range?(k2, r2)
  requires (s1 >= 2_u32 ==> k1 <= 2_u32) && (s2 >= 2_u32 ==> k2 <= 2_u32)
  requires !(s1 == s2 && k1 == k2 && r1 == r2)
  ensures  res == true

  set1 = dxbc_descriptor_set(s1)
  set2 = dxbc_descriptor_set(s2)
  b1 = dxbc_binding_index(s1, k1, r1)
  b2 = dxbc_binding_index(s2, k2, r2)
  set1 != set2 || b1 != b2
end

# Proves PS Set 0 push_descriptor eligibility rule (<= 32 bindings, max 1 push_descriptor set per pipeline).
pub verified total def dxbc_ps_push_descriptor_eligible?(ps_binding_count: UInt32) -> res: Bool
  ensures res == (ps_binding_count <= 32_u32)

  ps_binding_count <= MAX_PUSH_DESCRIPTOR_BINDINGS
end

# Proves all 4 FrontendAbi modes respect the Vulkan `<= 4` descriptor set hardware limit.
pub verified total def abi_max_sets(abi_tag: UInt32) -> res: UInt32
  requires abi_tag <= 3_u32
  ensures  res >= 1_u32 && res <= 4_u32

  if abi_tag == ABI_DXBC_GFX
    3_u32
  elsif abi_tag == ABI_DXBC_CS
    1_u32
  elsif abi_tag == ABI_GLSL
    2_u32
  else
    4_u32
  end
end

# ============================================================================
# 3. Reflection Manifest Types & Deterministic ABI Hash
# ============================================================================

pub struct BindingSlot
  set_idx: UInt32
  binding_idx: UInt32
  res_kind: UInt32
  reg_idx: UInt32
  dim: UInt32
  array_len: UInt32
end

pub struct IoSignatureElem
  semantic_name: String
  semantic_index: UInt32
  sys_val: UInt32
  comp_type: UInt32
  reg_idx: UInt32
  mask: UInt32
  location: UInt32
  component: UInt32
end

pub struct ShaderBindingManifest
  abi_tag: UInt32
  stage: UInt32
  used_set_mask: UInt32
  ps_uses_push_descriptor: Bool
  bindings: Array[BindingSlot]
  inputs: Array[IoSignatureElem]
  outputs: Array[IoSignatureElem]
  workgroup_x: UInt32
  workgroup_y: UInt32
  workgroup_z: UInt32
  patch_control_points: UInt32
  push_constant_bytes: UInt32
end

impl ShaderBindingManifest
  pub def create(abi_tag: UInt32, stage: UInt32) -> ShaderBindingManifest
    ShaderBindingManifest.new(
      abi_tag: abi_tag,
      stage: stage,
      used_set_mask: 0_u32,
      ps_uses_push_descriptor: false,
      bindings: Array[BindingSlot].with_capacity(16_u64),
      inputs: Array[IoSignatureElem].with_capacity(8_u64),
      outputs: Array[IoSignatureElem].with_capacity(8_u64),
      workgroup_x: 0_u32,
      workgroup_y: 0_u32,
      workgroup_z: 0_u32,
      patch_control_points: 0_u32,
      push_constant_bytes: 0_u32
    )
  end

  pub def add_binding!(set_idx: UInt32, binding_idx: UInt32, res_kind: UInt32, reg_idx: UInt32, dim: UInt32, array_len: UInt32 = 1_u32)
    if set_idx < MAX_DESCRIPTOR_SETS
      @used_set_mask = @used_set_mask | (1_u32 << set_idx)
    end
    @bindings.push!(BindingSlot.new(
      set_idx: set_idx,
      binding_idx: binding_idx,
      res_kind: res_kind,
      reg_idx: reg_idx,
      dim: dim,
      array_len: array_len
    ))
  end

  pub def finalize_push_descriptor!
    if @abi_tag == ABI_DXBC_GFX && @stage == STAGE_PS
      @ps_uses_push_descriptor = dxbc_ps_push_descriptor_eligible?(@bindings.size.to_u32)
    else
      @ps_uses_push_descriptor = false
    end
  end

  # Serializes the manifest deterministically for HLSC Tier-2 cache storage & ABI hashing.
  pub def to_le_bytes -> Array[UInt8]
    out = Array[UInt8].with_capacity(128_u64)
    cache.push_le_u32!(mut out, @abi_tag)
    cache.push_le_u32!(mut out, @stage)
    cache.push_le_u32!(mut out, @used_set_mask)
    cache.push_le_u32!(mut out, if @ps_uses_push_descriptor then 1_u32 else 0_u32 end)
    cache.push_le_u32!(mut out, @bindings.size.to_u32)
    i: Int64 = 0
    while i < @bindings.size
      b = @bindings[i]
      cache.push_le_u32!(mut out, b.set_idx)
      cache.push_le_u32!(mut out, b.binding_idx)
      cache.push_le_u32!(mut out, b.res_kind)
      cache.push_le_u32!(mut out, b.reg_idx)
      cache.push_le_u32!(mut out, b.dim)
      cache.push_le_u32!(mut out, b.array_len)
      i += 1
    end
    cache.push_le_u32!(mut out, @workgroup_x)
    cache.push_le_u32!(mut out, @workgroup_y)
    cache.push_le_u32!(mut out, @workgroup_z)
    cache.push_le_u32!(mut out, @patch_control_points)
    cache.push_le_u32!(mut out, @push_constant_bytes)
    out
  end
end

pub def abi_fingerprint_blake3(abi_tag: UInt32) -> FixedArray[UInt8, 32]
  buf = Array[UInt8].with_capacity(16_u64)
  cache.push_le_u32!(mut buf, abi_tag)
  cache.push_le_u32!(mut buf, MAX_DESCRIPTOR_SETS)
  cache.push_le_u32!(mut buf, DXBC_SRV_BASE)
  cache.push_le_u32!(mut buf, DXBC_UAV_BASE)
  cache.blake3_hash(buf.as_bytes)
end
