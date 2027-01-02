# Helios Shader Compiler — DX12 Root Signature v1.0/v1.1 -> Frozen 4-Set Logical Vulkan ABI
# Owns:    Parses RTS0 Root Signature binary and maps to RFC-0003 §1.2 DxilRootSig 4-set layout:
#            Set 0 = Bindless CBV/SRV/UAV Heap, Set 1 = Sampler Heap (<= 2048),
#            Set 2 = push_descriptor Inline Root CBV/SRV/UAV (ZERO BDA!),
#            Set 3 = Static Samplers, + 128B Push Constants
# Safety:  100% pure Demantoid; formally verified 64-DWORD budget & <= 4-set bounds

module HeliosShaderDxilRootSig

import shader_cache as cache
import binding_abi as abi

# Root Parameter Types (D3D12_ROOT_PARAMETER_TYPE)
pub const RP_DESCRIPTOR_TABLE: UInt32 = 0_u32
pub const RP_32BIT_CONSTANTS: UInt32 = 1_u32
pub const RP_CBV: UInt32 = 2_u32
pub const RP_SRV: UInt32 = 3_u32
pub const RP_UAV: UInt32 = 4_u32

# Descriptor Range Types (D3D12_DESCRIPTOR_RANGE_TYPE)
pub const RANGE_SRV: UInt32 = 0_u32
pub const RANGE_UAV: UInt32 = 1_u32
pub const RANGE_CBV: UInt32 = 2_u32
pub const RANGE_SAMPLER: UInt32 = 3_u32

pub const MAX_ROOT_SIG_DWORDS: UInt32 = 64_u32

pub enum RootSigError =
  | TruncatedRootSig
  | UnsupportedVersion(UInt32)
  | BudgetExceeded(UInt32)
  | OutOfBoundsOffset(UInt64)

# ============================================================================
# 1. Formally Verified 4-Set ABI & 64-DWORD Budget Kernels (<60 LOC each)
# ============================================================================

pub verified total def dxil_root_param_dword_cost(param_type: UInt32, num_32bit_consts: UInt32) -> res: UInt32
  requires num_32bit_consts <= 64_u32
  ensures  res <= 64_u32
  ensures  (param_type == 0_u32 ==> res == 1_u32)
  ensures  (param_type == 1_u32 ==> res == num_32bit_consts)
  ensures  (param_type >= 2_u32 && param_type <= 4_u32 ==> res == 2_u32)

  if param_type == RP_DESCRIPTOR_TABLE
    1_u32
  elsif param_type == RP_32BIT_CONSTANTS
    num_32bit_consts
  elsif param_type >= RP_CBV && param_type <= RP_UAV
    2_u32
  else
    0_u32
  end
end

# Maps any DXIL resource binding category (0=BindlessRes, 1=SamplerHeap, 2=InlinePushDesc, 3=StaticSampler)
# strictly into Vulkan Descriptor Sets 0..3 (< 4 sets, RFC-0003 §1.2!).
pub verified total def dxil_root_sig_set_for_kind(kind: UInt32) -> res: UInt32
  requires kind <= 3_u32
  ensures  res < 4_u32
  ensures  res == kind

  if kind == 0_u32
    abi.DXIL_SET_BINDLESS_RES
  elsif kind == 1_u32
    abi.DXIL_SET_SAMPLER_HEAP
  elsif kind == 2_u32
    abi.DXIL_SET_INLINE_PUSH_DESC
  else
    abi.DXIL_SET_STATIC_SAMPLERS
  end
end

pub verified total def dxil_push_const_bytes_valid?(bytes: UInt32) -> res: Bool
  ensures res == (bytes <= 128_u32 && (bytes % 4_u32) == 0_u32)

  bytes <= abi.DXIL_MAX_PUSH_CONSTANT_BYTES && (bytes % 4_u32) == 0_u32
end

# Overflow-free range containment proof for DXIL Root Signature descriptor ranges.
pub verified total def dxil_range_contains?(shader_reg: UInt32, base_reg: UInt32, count: UInt32) -> res: Bool
  ensures (shader_reg < base_reg ==> res == false)
  ensures (shader_reg >= base_reg && count == 0xFFFF_FFFF_u32 ==> res == true)
  ensures (shader_reg >= base_reg && count != 0xFFFF_FFFF_u32 ==> res == ((shader_reg - base_reg) < count))

  shader_reg >= base_reg && (count == 0xFFFF_FFFF_u32 || (shader_reg - base_reg) < count)
end

# Proves Set 1 Sampler Heap allocation never overflows or exceeds the 2048-sampler hardware cap.
pub verified total def dxil_sampler_heap_can_add?(used: UInt64, add: UInt64) -> res: Bool
  requires used <= 2048_u64
  requires add <= 4294967295_u64
  ensures  res == (add <= 2048_u64 - used)
  ensures  (res ==> used + add <= 2048_u64)

  add <= abi.DXIL_MAX_SAMPLER_HEAP.to_u64 - used
end

# ============================================================================
# 2. Parsed Root Signature & Vulkan 4-Set Binding Table
# ============================================================================

pub struct RootDescriptorMapping
  res_kind: UInt32        # RANGE_SRV / RANGE_UAV / RANGE_CBV / RANGE_SAMPLER
  shader_reg: UInt32
  reg_space: UInt32
  count: UInt32           # 0xFFFFFFFF = unbounded
  vk_set: UInt32          # 0..3 strictly
  vk_binding: UInt32
  is_push_constant: Bool
  push_const_offset: UInt32
  push_const_dwords: UInt32
end

pub struct ParsedRootSignature
  version: UInt32
  flags: UInt32
  total_dwords: UInt32
  push_constant_bytes: UInt32
  mappings: Array[RootDescriptorMapping]
end

impl ParsedRootSignature
  pub def empty -> ParsedRootSignature
    ParsedRootSignature.new(
      version: 2_u32,
      flags: 0_u32,
      total_dwords: 0_u32,
      push_constant_bytes: 0_u32,
      mappings: Array[RootDescriptorMapping].new
    )
  end

  # Looks up `(res_kind, space, shader_reg)` -> `(vk_set, vk_binding)`.
  # Falls back deterministically to Set 0 (Bindless Res) or Set 1 (Sampler Heap) when no RTS0 is embedded.
  pub def resolve_binding(res_kind: UInt32, reg_space: UInt32, shader_reg: UInt32) -> (UInt32, UInt32)
    i: Int64 = 0
    while i < @mappings.size
      m = @mappings[i]
      if !m.is_push_constant && m.res_kind == res_kind && m.reg_space == reg_space &&
         dxil_range_contains?(shader_reg, m.shader_reg, m.count)
        return (m.vk_set, m.vk_binding + (shader_reg - m.shader_reg))
      end
      i += 1
    end
    # Default canonical 4-set placement when RTS0 is absent (e.g., standalone DXIL library)
    if res_kind == RANGE_SAMPLER
      (abi.DXIL_SET_SAMPLER_HEAP, shader_reg)
    elsif res_kind == RANGE_CBV
      (abi.DXIL_SET_INLINE_PUSH_DESC, shader_reg)
    elsif res_kind == RANGE_SRV
      (abi.DXIL_SET_BINDLESS_RES, 16_u32 + shader_reg)
    else
      (abi.DXIL_SET_BINDLESS_RES, 144_u32 + shader_reg)
    end
  end
end

pub def parse_rts0(raw: Bytes, base_off: UInt64, size: UInt64) -> Result[ParsedRootSignature, RootSigError]
  if size < 24_u64 || base_off > raw.size || size > raw.size - base_off
    return Err(RootSigError::TruncatedRootSig)
  end
  ver = cache.read_le_u32_bytes(raw, base_off)
  if ver != 1_u32 && ver != 2_u32
    return Err(RootSigError::UnsupportedVersion(ver))
  end
  num_params = cache.read_le_u32_bytes(raw, base_off + 4_u64)
  params_off = cache.read_le_u32_bytes(raw, base_off + 8_u64).to_u64
  num_static_samplers = cache.read_le_u32_bytes(raw, base_off + 12_u64)
  samplers_off = cache.read_le_u32_bytes(raw, base_off + 16_u64).to_u64
  flags = cache.read_le_u32_bytes(raw, base_off + 20_u64)

  if num_params > 64_u32 || num_static_samplers > 64_u32
    return Err(RootSigError::BudgetExceeded(num_params))
  end
  if params_off + num_params.to_u64 * 12_u64 > size
    return Err(RootSigError::OutOfBoundsOffset(params_off))
  end

  mappings = Array[RootDescriptorMapping].new
  total_dwords: UInt32 = 0_u32
  pc_off: UInt32 = 0_u32
  next_set0_bind: UInt64 = 0_u64
  next_set1_bind: UInt64 = 0_u64
  next_set2_bind: UInt32 = 0_u32

  i: UInt32 = 0_u32
  while i < num_params
    po = base_off + params_off + i.to_u64 * 12_u64
    ptype = cache.read_le_u32_bytes(raw, po)
    # _vis = cache.read_le_u32_bytes(raw, po + 4_u64)
    data_off = cache.read_le_u32_bytes(raw, po + 8_u64).to_u64
    if data_off >= size
      return Err(RootSigError::OutOfBoundsOffset(data_off))
    end
    abs_d = base_off + data_off

    if ptype == RP_32BIT_CONSTANTS
      if data_off + 12_u64 > size then return Err(RootSigError::TruncatedRootSig) end
      sreg = cache.read_le_u32_bytes(raw, abs_d)
      rspace = cache.read_le_u32_bytes(raw, abs_d + 4_u64)
      n32 = cache.read_le_u32_bytes(raw, abs_d + 8_u64)
      if n32 > MAX_ROOT_SIG_DWORDS then return Err(RootSigError::BudgetExceeded(n32)) end
      total_dwords += dxil_root_param_dword_cost(ptype, n32)
      if pc_off + n32 * 4_u32 > abi.DXIL_MAX_PUSH_CONSTANT_BYTES
        return Err(RootSigError::BudgetExceeded(pc_off + n32 * 4_u32))
      end
      mappings.push!(RootDescriptorMapping.new(
        res_kind: RANGE_CBV, shader_reg: sreg, reg_space: rspace, count: 1_u32,
        vk_set: 0_u32, vk_binding: 0_u32,
        is_push_constant: true, push_const_offset: pc_off, push_const_dwords: n32
      ))
      pc_off += n32 * 4_u32
    elsif ptype == RP_CBV || ptype == RP_SRV || ptype == RP_UAV
      # Inline Root Descriptor -> Set 2 (VK_KHR_push_descriptor, ZERO BDA!)
      if data_off + 8_u64 > size then return Err(RootSigError::TruncatedRootSig) end
      sreg = cache.read_le_u32_bytes(raw, abs_d)
      rspace = cache.read_le_u32_bytes(raw, abs_d + 4_u64)
      total_dwords += dxil_root_param_dword_cost(ptype, 0_u32)
      rk: UInt32 = if ptype == RP_CBV then RANGE_CBV elsif ptype == RP_SRV then RANGE_SRV else RANGE_UAV end
      mappings.push!(RootDescriptorMapping.new(
        res_kind: rk, shader_reg: sreg, reg_space: rspace, count: 1_u32,
        vk_set: abi.DXIL_SET_INLINE_PUSH_DESC, vk_binding: next_set2_bind,
        is_push_constant: false, push_const_offset: 0_u32, push_const_dwords: 0_u32
      ))
      next_set2_bind += 1_u32
    elsif ptype == RP_DESCRIPTOR_TABLE
      if data_off + 8_u64 > size then return Err(RootSigError::TruncatedRootSig) end
      nranges = cache.read_le_u32_bytes(raw, abs_d)
      ranges_off = cache.read_le_u32_bytes(raw, abs_d + 4_u64).to_u64
      r_stride: UInt64 = if ver == 2_u32 then 24_u64 else 20_u64 end
      if ranges_off + nranges.to_u64 * r_stride > size
        return Err(RootSigError::OutOfBoundsOffset(ranges_off))
      end
      total_dwords += dxil_root_param_dword_cost(ptype, 0_u32)
      ri: UInt32 = 0_u32
      while ri < nranges
        ro = base_off + ranges_off + ri.to_u64 * r_stride
        rtype = cache.read_le_u32_bytes(raw, ro)
        ndesc = cache.read_le_u32_bytes(raw, ro + 4_u64)
        base_reg = cache.read_le_u32_bytes(raw, ro + 8_u64)
        rspace = cache.read_le_u32_bytes(raw, ro + 12_u64)
        if rtype == RANGE_SAMPLER
          adv: UInt64 = if ndesc == 0xFFFF_FFFF_u32 then 1_u64 else ndesc.to_u64 end
          if !dxil_sampler_heap_can_add?(next_set1_bind, adv)
            return Err(RootSigError::BudgetExceeded(abi.DXIL_MAX_SAMPLER_HEAP))
          end
          mappings.push!(RootDescriptorMapping.new(
            res_kind: RANGE_SAMPLER, shader_reg: base_reg, reg_space: rspace, count: ndesc,
            vk_set: abi.DXIL_SET_SAMPLER_HEAP, vk_binding: next_set1_bind.to_u32,
            is_push_constant: false, push_const_offset: 0_u32, push_const_dwords: 0_u32
          ))
          next_set1_bind += adv
        else
          adv: UInt64 = if ndesc == 0xFFFF_FFFF_u32 then 1_u64 else ndesc.to_u64 end
          if next_set0_bind + adv > 0xFFFF_FFFF_u64
            return Err(RootSigError::BudgetExceeded(0xFFFF_FFFF_u32))
          end
          mappings.push!(RootDescriptorMapping.new(
            res_kind: rtype, shader_reg: base_reg, reg_space: rspace, count: ndesc,
            vk_set: abi.DXIL_SET_BINDLESS_RES, vk_binding: next_set0_bind.to_u32,
            is_push_constant: false, push_const_offset: 0_u32, push_const_dwords: 0_u32
          ))
          next_set0_bind += adv
        end
        ri += 1_u32
      end
    end
    i += 1_u32
  end

  if total_dwords > MAX_ROOT_SIG_DWORDS
    return Err(RootSigError::BudgetExceeded(total_dwords))
  end

  # Static Samplers -> Set 3 (DXIL_SET_STATIC_SAMPLERS)
  if num_static_samplers > 0_u32
    if samplers_off + num_static_samplers.to_u64 * 52_u64 > size
      return Err(RootSigError::OutOfBoundsOffset(samplers_off))
    end
    si: UInt32 = 0_u32
    while si < num_static_samplers
      so = base_off + samplers_off + si.to_u64 * 52_u64
      sreg = cache.read_le_u32_bytes(raw, so + 40_u64)
      rspace = cache.read_le_u32_bytes(raw, so + 44_u64)
      mappings.push!(RootDescriptorMapping.new(
        res_kind: RANGE_SAMPLER, shader_reg: sreg, reg_space: rspace, count: 1_u32,
        vk_set: abi.DXIL_SET_STATIC_SAMPLERS, vk_binding: si,
        is_push_constant: false, push_const_offset: 0_u32, push_const_dwords: 0_u32
      ))
      si += 1_u32
    end
  end

  Ok(ParsedRootSignature.new(
    version: ver,
    flags: flags,
    total_dwords: total_dwords,
    push_constant_bytes: pc_off,
    mappings: take mappings
  ))
end
