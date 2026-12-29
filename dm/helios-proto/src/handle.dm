# Helios Protocol — Generational 64-Bit Vulkan Object Handles (`no_alloc`)
#
# Wire-compatible with `helios/crates/helios-proto/src/handle.rs`.
# Bit layout of `HeliosHandle(raw: UInt64)`:
#   - [63:56] HandleType  (0x01..=0x20; 0x00 reserved for VK_NULL_HANDLE)
#   - [55:48] device_slot (0..=255)
#   - [47:32] generation  (1..=65535, never 0 for valid non-null handles)
#   - [31:0]  slot_index  (0..=0xFFFF_FFFF)

module HeliosProtoHandle
no_alloc

# ============================================================================
# HandleType Constants (0x00..=0x20)
# ============================================================================

pub const HANDLE_TYPE_NULL: UInt8 = 0x00_u8
pub const HANDLE_TYPE_INSTANCE: UInt8 = 0x01_u8
pub const HANDLE_TYPE_PHYSICAL_DEVICE: UInt8 = 0x02_u8
pub const HANDLE_TYPE_DEVICE: UInt8 = 0x03_u8
pub const HANDLE_TYPE_QUEUE: UInt8 = 0x04_u8
pub const HANDLE_TYPE_COMMAND_BUFFER: UInt8 = 0x05_u8
pub const HANDLE_TYPE_DEVICE_MEMORY: UInt8 = 0x06_u8
pub const HANDLE_TYPE_BUFFER: UInt8 = 0x07_u8
pub const HANDLE_TYPE_BUFFER_VIEW: UInt8 = 0x08_u8
pub const HANDLE_TYPE_IMAGE: UInt8 = 0x09_u8
pub const HANDLE_TYPE_IMAGE_VIEW: UInt8 = 0x0A_u8
pub const HANDLE_TYPE_SAMPLER: UInt8 = 0x0B_u8
pub const HANDLE_TYPE_SAMPLER_YCBCR_CONVERSION: UInt8 = 0x0C_u8
pub const HANDLE_TYPE_SHADER_MODULE: UInt8 = 0x0D_u8
pub const HANDLE_TYPE_DESCRIPTOR_SET_LAYOUT: UInt8 = 0x0E_u8
pub const HANDLE_TYPE_DESCRIPTOR_POOL: UInt8 = 0x0F_u8
pub const HANDLE_TYPE_DESCRIPTOR_SET: UInt8 = 0x10_u8
pub const HANDLE_TYPE_PIPELINE_LAYOUT: UInt8 = 0x11_u8
pub const HANDLE_TYPE_PIPELINE: UInt8 = 0x12_u8
pub const HANDLE_TYPE_PIPELINE_CACHE: UInt8 = 0x13_u8
pub const HANDLE_TYPE_RENDER_PASS: UInt8 = 0x14_u8
pub const HANDLE_TYPE_FRAMEBUFFER: UInt8 = 0x15_u8
pub const HANDLE_TYPE_FENCE: UInt8 = 0x16_u8
pub const HANDLE_TYPE_SEMAPHORE: UInt8 = 0x17_u8
pub const HANDLE_TYPE_EVENT: UInt8 = 0x18_u8
pub const HANDLE_TYPE_QUERY_POOL: UInt8 = 0x19_u8
pub const HANDLE_TYPE_SWAPCHAIN: UInt8 = 0x1A_u8
pub const HANDLE_TYPE_SURFACE: UInt8 = 0x1B_u8
pub const HANDLE_TYPE_COMMAND_POOL: UInt8 = 0x1C_u8
pub const HANDLE_TYPE_DESCRIPTOR_UPDATE_TMPL: UInt8 = 0x1D_u8
pub const HANDLE_TYPE_PRIVATE_DATA_SLOT: UInt8 = 0x1E_u8
pub const HANDLE_TYPE_ACCELERATION_STRUCTURE: UInt8 = 0x1F_u8
pub const HANDLE_TYPE_DEFERRED_OPERATION: UInt8 = 0x20_u8

pub const HANDLE_TYPE_MAX: UInt8 = 0x20_u8

# ============================================================================
# Canonical Per-VM Hard Handle Caps (Spec 03 §1.1 & Spec 05 §3.3)
# ============================================================================

pub const MAX_DEVICE_MEMORY: UInt64 = 16_384_u64
pub const MAX_HOST_DEVICE_MEMORY: UInt64 = 4_096_u64
pub const MAX_SHM_SUBALLOC_HANDLES: UInt64 = 16_384_u64
pub const MAX_BUFFERS: UInt64 = 131_072_u64
pub const MAX_IMAGES: UInt64 = 65_536_u64
pub const MAX_IMAGE_VIEWS: UInt64 = 131_072_u64
pub const MAX_BUFFER_VIEWS: UInt64 = 65_536_u64
pub const MAX_DESCRIPTOR_SETS: UInt64 = 131_072_u64
pub const MAX_DESCRIPTOR_SET_LAYOUTS: UInt64 = 16_384_u64
pub const MAX_DESCRIPTOR_POOLS: UInt64 = 4_096_u64
pub const MAX_PIPELINES: UInt64 = 65_536_u64
pub const MAX_PIPELINE_LAYOUTS: UInt64 = 16_384_u64
pub const MAX_PIPELINE_CACHES: UInt64 = 256_u64
pub const MAX_SHADER_MODULES: UInt64 = 65_536_u64
pub const MAX_SAMPLERS: UInt64 = 4_096_u64
pub const MAX_RENDER_PASSES: UInt64 = 16_384_u64
pub const MAX_FRAMEBUFFERS: UInt64 = 32_768_u64
pub const MAX_FENCES: UInt64 = 16_384_u64
pub const MAX_SEMAPHORES: UInt64 = 32_768_u64
pub const MAX_EVENTS: UInt64 = 4_096_u64
pub const MAX_QUERY_POOLS: UInt64 = 4_096_u64
pub const MAX_SWAPCHAINS: UInt64 = 64_u64
pub const MAX_COMMAND_POOLS: UInt64 = 512_u64
pub const MAX_COMMAND_BUFFERS: UInt64 = 8_192_u64
pub const MAX_ACCELERATION_STRUCTURES: UInt64 = 65_536_u64
pub const MAX_DEFERRED_OPERATIONS: UInt64 = 4_096_u64

# ============================================================================
# Formally Verified Handle Bit-Packing, Unpacking & Generation-Wrap Theorems
# ============================================================================

pub verified total def handle_type_valid?(tag: UInt8) -> res: Bool
  ensures res == (tag <= 32_u8)

  tag <= 32_u8
end

pub verified total def handle_type_non_null?(tag: UInt8) -> res: Bool
  ensures res == (tag >= 1_u8 && tag <= 32_u8)

  tag >= 1_u8 && tag <= 32_u8
end

# Packs (ty, device_slot, generation, slot_index) into the canonical 64-bit wire layout:
#   raw = (ty << 56) | (dev << 48) | (gen << 32) | slot
# Proves lossless field isolation and strict non-zero result (never collides with VK_NULL_HANDLE).
pub verified total def pack_handle_raw(ty: UInt64, dev: UInt64, gen: UInt64, slot: UInt64) -> res: UInt64
  requires ty >= 1 && ty <= 32
  requires dev <= 255
  requires gen >= 1 && gen <= 65535
  requires slot <= 4294967295
  ensures  res > 0
  ensures  (res / 72057594037927936) == ty
  ensures  ((res / 281474976710656) % 256) == dev
  ensures  ((res / 4294967296) % 65536) == gen
  ensures  (res % 4294967296) == slot

  ty * 72057594037927936_u64 + dev * 281474976710656_u64 + gen * 4294967296_u64 + slot
end

pub verified total def unpack_handle_type(raw: UInt64) -> res: UInt64
  ensures res <= 255
  ensures res == raw / 72057594037927936

  raw / 72057594037927936_u64
end

pub verified total def unpack_handle_device_slot(raw: UInt64) -> res: UInt64
  ensures res <= 255
  ensures res == (raw / 281474976710656) % 256

  (raw / 281474976710656_u64) % 256_u64
end

pub verified total def unpack_handle_generation(raw: UInt64) -> res: UInt64
  ensures res <= 65535
  ensures res == (raw / 4294967296) % 65536

  (raw / 4294967296_u64) % 65536_u64
end

pub verified total def unpack_handle_slot_index(raw: UInt64) -> res: UInt64
  ensures res <= 4294967295
  ensures res == raw % 4294967296

  raw % 4294967296_u64
end

# Proves generation increment wraps 65535 -> 1 and NEVER produces 0.
pub verified total def next_generation(cur: UInt16) -> res: UInt16
  ensures res >= 1_u16 && res <= 65535_u16
  ensures (cur == 65535_u16 ==> res == 1_u16)
  ensures (cur < 65535_u16 ==> res == cur + 1_u16)

  if cur == 65535_u16
    1_u16
  else
    cur + 1_u16
  end
end

# Proves advancing a generation `steps` times (including arbitrary 65535 -> 1 wraps)
# ALWAYS remains in 1..=65535 and terminates in `steps` iterations.
pub verified total def advance_generation_n(start: UInt16, steps: UInt64) -> res: UInt16
  requires start >= 1_u16
  requires steps <= 131072
  ensures  res >= 1_u16 && res <= 65535_u16

  mut g = start
  mut rem = steps
  while rem > 0_u64
    invariant g >= 1_u16 && g <= 65535_u16
    invariant rem <= steps
    decreases rem

    g = next_generation(g)
    rem -= 1_u64
  end
  g
end

# Validates non-null, expected non-null type, expected device slot, and non-zero generation.
pub verified total def handle_raw_valid?(raw: UInt64, expected_ty: UInt64, expected_dev: UInt64) -> res: Bool
  requires expected_ty >= 1 && expected_ty <= 32
  requires expected_dev <= 255
  ensures  res == (raw != 0 && unpack_handle_type(raw) == expected_ty && unpack_handle_device_slot(raw) == expected_dev && unpack_handle_generation(raw) != 0)

  return false if raw == 0_u64
  unpack_handle_type(raw) == expected_ty && unpack_handle_device_slot(raw) == expected_dev && unpack_handle_generation(raw) != 0_u64
end

pub verified total def handle_slot_within_cap?(slot: UInt64, cap: UInt64) -> res: Bool
  requires cap > 0
  ensures  res == (slot < cap)

  slot < cap
end

# ============================================================================
# HandleType Enum & #[repr(C)] HeliosHandle
# ============================================================================

pub enum HandleType = Null | Instance | PhysicalDevice | Device | Queue | CommandBuffer | DeviceMemory | Buffer | BufferView | Image | ImageView | Sampler | SamplerYcbcrConversion | ShaderModule | DescriptorSetLayout | DescriptorPool | DescriptorSet | PipelineLayout | Pipeline | PipelineCache | RenderPass | Framebuffer | Fence | Semaphore | Event | QueryPool | Swapchain | Surface | CommandPool | DescriptorUpdateTmpl | PrivateDataSlot | AccelerationStructure | DeferredOperation

pub def handle_type_from_u8(raw: UInt8) -> Option[HandleType]
  case raw
  when 0x00_u8 then Some(HandleType::Null)
  when 0x01_u8 then Some(HandleType::Instance)
  when 0x02_u8 then Some(HandleType::PhysicalDevice)
  when 0x03_u8 then Some(HandleType::Device)
  when 0x04_u8 then Some(HandleType::Queue)
  when 0x05_u8 then Some(HandleType::CommandBuffer)
  when 0x06_u8 then Some(HandleType::DeviceMemory)
  when 0x07_u8 then Some(HandleType::Buffer)
  when 0x08_u8 then Some(HandleType::BufferView)
  when 0x09_u8 then Some(HandleType::Image)
  when 0x0A_u8 then Some(HandleType::ImageView)
  when 0x0B_u8 then Some(HandleType::Sampler)
  when 0x0C_u8 then Some(HandleType::SamplerYcbcrConversion)
  when 0x0D_u8 then Some(HandleType::ShaderModule)
  when 0x0E_u8 then Some(HandleType::DescriptorSetLayout)
  when 0x0F_u8 then Some(HandleType::DescriptorPool)
  when 0x10_u8 then Some(HandleType::DescriptorSet)
  when 0x11_u8 then Some(HandleType::PipelineLayout)
  when 0x12_u8 then Some(HandleType::Pipeline)
  when 0x13_u8 then Some(HandleType::PipelineCache)
  when 0x14_u8 then Some(HandleType::RenderPass)
  when 0x15_u8 then Some(HandleType::Framebuffer)
  when 0x16_u8 then Some(HandleType::Fence)
  when 0x17_u8 then Some(HandleType::Semaphore)
  when 0x18_u8 then Some(HandleType::Event)
  when 0x19_u8 then Some(HandleType::QueryPool)
  when 0x1A_u8 then Some(HandleType::Swapchain)
  when 0x1B_u8 then Some(HandleType::Surface)
  when 0x1C_u8 then Some(HandleType::CommandPool)
  when 0x1D_u8 then Some(HandleType::DescriptorUpdateTmpl)
  when 0x1E_u8 then Some(HandleType::PrivateDataSlot)
  when 0x1F_u8 then Some(HandleType::AccelerationStructure)
  when 0x20_u8 then Some(HandleType::DeferredOperation)
  when _       then None
  end
end

pub def handle_type_to_u8(ty: HandleType) -> UInt8
  match ty
  when HandleType::Null                   then 0x00_u8
  when HandleType::Instance               then 0x01_u8
  when HandleType::PhysicalDevice         then 0x02_u8
  when HandleType::Device                 then 0x03_u8
  when HandleType::Queue                  then 0x04_u8
  when HandleType::CommandBuffer          then 0x05_u8
  when HandleType::DeviceMemory           then 0x06_u8
  when HandleType::Buffer                 then 0x07_u8
  when HandleType::BufferView             then 0x08_u8
  when HandleType::Image                  then 0x09_u8
  when HandleType::ImageView              then 0x0A_u8
  when HandleType::Sampler                then 0x0B_u8
  when HandleType::SamplerYcbcrConversion then 0x0C_u8
  when HandleType::ShaderModule           then 0x0D_u8
  when HandleType::DescriptorSetLayout    then 0x0E_u8
  when HandleType::DescriptorPool         then 0x0F_u8
  when HandleType::DescriptorSet          then 0x10_u8
  when HandleType::PipelineLayout         then 0x11_u8
  when HandleType::Pipeline               then 0x12_u8
  when HandleType::PipelineCache          then 0x13_u8
  when HandleType::RenderPass             then 0x14_u8
  when HandleType::Framebuffer            then 0x15_u8
  when HandleType::Fence                  then 0x16_u8
  when HandleType::Semaphore              then 0x17_u8
  when HandleType::Event                  then 0x18_u8
  when HandleType::QueryPool              then 0x19_u8
  when HandleType::Swapchain              then 0x1A_u8
  when HandleType::Surface                then 0x1B_u8
  when HandleType::CommandPool            then 0x1C_u8
  when HandleType::DescriptorUpdateTmpl   then 0x1D_u8
  when HandleType::PrivateDataSlot        then 0x1E_u8
  when HandleType::AccelerationStructure  then 0x1F_u8
  when HandleType::DeferredOperation      then 0x20_u8
  end
end

pub def handle_cap_for_type(ty: HandleType) -> UInt64
  match ty
  when HandleType::DeviceMemory          then MAX_DEVICE_MEMORY
  when HandleType::Buffer                then MAX_BUFFERS
  when HandleType::Image                 then MAX_IMAGES
  when HandleType::ImageView             then MAX_IMAGE_VIEWS
  when HandleType::BufferView            then MAX_BUFFER_VIEWS
  when HandleType::DescriptorSet         then MAX_DESCRIPTOR_SETS
  when HandleType::DescriptorSetLayout   then MAX_DESCRIPTOR_SET_LAYOUTS
  when HandleType::DescriptorPool        then MAX_DESCRIPTOR_POOLS
  when HandleType::Pipeline              then MAX_PIPELINES
  when HandleType::PipelineLayout        then MAX_PIPELINE_LAYOUTS
  when HandleType::PipelineCache         then MAX_PIPELINE_CACHES
  when HandleType::ShaderModule          then MAX_SHADER_MODULES
  when HandleType::Sampler               then MAX_SAMPLERS
  when HandleType::RenderPass            then MAX_RENDER_PASSES
  when HandleType::Framebuffer           then MAX_FRAMEBUFFERS
  when HandleType::Fence                 then MAX_FENCES
  when HandleType::Semaphore             then MAX_SEMAPHORES
  when HandleType::Event                 then MAX_EVENTS
  when HandleType::QueryPool             then MAX_QUERY_POOLS
  when HandleType::Swapchain             then MAX_SWAPCHAINS
  when HandleType::CommandPool           then MAX_COMMAND_POOLS
  when HandleType::CommandBuffer         then MAX_COMMAND_BUFFERS
  when HandleType::AccelerationStructure then MAX_ACCELERATION_STRUCTURES
  when HandleType::DeferredOperation     then MAX_DEFERRED_OPERATIONS
  when _                                 then 0_u64
  end
end

#[repr(C)]
pub struct HeliosHandle
  raw: UInt64
end

pub struct ValidatedHandle
  slot_index: UInt32
  generation: UInt16
end

impl HeliosHandle
  pub def null -> HeliosHandle
    HeliosHandle.new(raw: 0_u64)
  end

  pub def from_raw(raw: UInt64) -> HeliosHandle
    HeliosHandle.new(raw: raw)
  end

  pub def pack(ty: HandleType, device_slot: UInt8, generation: UInt16, slot_index: UInt32) -> Option[HeliosHandle]
    tag = handle_type_to_u8(ty)
    return None if !handle_type_non_null?(tag) || generation == 0_u16
    raw = pack_handle_raw(tag.to_u64, device_slot.to_u64, generation.to_u64, slot_index.to_u64)
    Some(HeliosHandle.new(raw: raw))
  end

  pub def null? -> Bool = @raw == 0_u64
  pub def raw -> UInt64 = @raw

  pub def type_tag_raw -> UInt8
    unpack_handle_type(@raw).to_u8
  end

  pub def handle_type -> Option[HandleType]
    handle_type_from_u8(type_tag_raw)
  end

  pub def device_slot -> UInt8
    unpack_handle_device_slot(@raw).to_u8
  end

  pub def generation -> UInt16
    unpack_handle_generation(@raw).to_u16
  end

  pub def slot_index -> UInt32
    unpack_handle_slot_index(@raw).to_u32
  end

  pub def validate(expected_ty: HandleType, expected_dev: UInt8) -> Option[ValidatedHandle]
    tag = handle_type_to_u8(expected_ty)
    return None if !handle_type_non_null?(tag)
    return None if !handle_raw_valid?(@raw, tag.to_u64, expected_dev.to_u64)
    Some(ValidatedHandle.new(slot_index: slot_index, generation: generation))
  end
end
