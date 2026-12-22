//! Client-side generational 64-bit Vulkan object handle encoding (`HeliosHandle`)
//! and canonical per-VM `GenSlab` handle caps (Spec 03 §1.1 & Spec 05 §3.3).

use crate::codec::ProtoError;
use bytemuck::{Pod, Zeroable};

/// Canonical 64-bit guest-assigned Vulkan object handle.
/// Never a raw pointer; `0` is strictly reserved for `VK_NULL_HANDLE`.
///
/// Bit layout:
/// - `[63:56]` `HandleType` (`0x01..=0x1E`)
/// - `[55:48]` `device_slot` (`0..=255`)
/// - `[47:32]` `generation` (`1..=65535`, never `0`)
/// - `[31:0]`  dense `slot_index`
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Pod, Zeroable)]
pub struct HeliosHandle(pub u64);

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleType {
    Null = 0x00,
    // Dispatchable objects
    Instance = 0x01,
    PhysicalDevice = 0x02,
    Device = 0x03,
    Queue = 0x04,
    CommandBuffer = 0x05,
    // Non-dispatchable objects
    DeviceMemory = 0x06,
    Buffer = 0x07,
    BufferView = 0x08,
    Image = 0x09,
    ImageView = 0x0A,
    Sampler = 0x0B,
    SamplerYcbcrConversion = 0x0C,
    ShaderModule = 0x0D,
    DescriptorSetLayout = 0x0E,
    DescriptorPool = 0x0F,
    DescriptorSet = 0x10,
    PipelineLayout = 0x11,
    Pipeline = 0x12,
    PipelineCache = 0x13,
    RenderPass = 0x14,
    Framebuffer = 0x15,
    Fence = 0x16,
    Semaphore = 0x17,
    Event = 0x18,
    QueryPool = 0x19,
    Swapchain = 0x1A,
    Surface = 0x1B,
    CommandPool = 0x1C,
    DescriptorUpdateTmpl = 0x1D,
    PrivateDataSlot = 0x1E,
    AccelerationStructure = 0x1F,
    DeferredOperation = 0x20,
}

impl TryFrom<u8> for HandleType {
    type Error = ProtoError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            0x00 => Ok(Self::Null),
            0x01 => Ok(Self::Instance),
            0x02 => Ok(Self::PhysicalDevice),
            0x03 => Ok(Self::Device),
            0x04 => Ok(Self::Queue),
            0x05 => Ok(Self::CommandBuffer),
            0x06 => Ok(Self::DeviceMemory),
            0x07 => Ok(Self::Buffer),
            0x08 => Ok(Self::BufferView),
            0x09 => Ok(Self::Image),
            0x0A => Ok(Self::ImageView),
            0x0B => Ok(Self::Sampler),
            0x0C => Ok(Self::SamplerYcbcrConversion),
            0x0D => Ok(Self::ShaderModule),
            0x0E => Ok(Self::DescriptorSetLayout),
            0x0F => Ok(Self::DescriptorPool),
            0x10 => Ok(Self::DescriptorSet),
            0x11 => Ok(Self::PipelineLayout),
            0x12 => Ok(Self::Pipeline),
            0x13 => Ok(Self::PipelineCache),
            0x14 => Ok(Self::RenderPass),
            0x15 => Ok(Self::Framebuffer),
            0x16 => Ok(Self::Fence),
            0x17 => Ok(Self::Semaphore),
            0x18 => Ok(Self::Event),
            0x19 => Ok(Self::QueryPool),
            0x1A => Ok(Self::Swapchain),
            0x1B => Ok(Self::Surface),
            0x1C => Ok(Self::CommandPool),
            0x1D => Ok(Self::DescriptorUpdateTmpl),
            0x1E => Ok(Self::PrivateDataSlot),
            0x1F => Ok(Self::AccelerationStructure),
            0x20 => Ok(Self::DeferredOperation),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "HandleType",
                value: raw as u64,
            }),
        }
    }
}

impl HeliosHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn pack(ty: HandleType, device_slot: u8, generation: u16, slot_index: u32) -> Self {
        debug_assert!(ty as u8 != 0);
        debug_assert!(generation != 0);
        let raw = ((ty as u64) << 56)
            | ((device_slot as u64) << 48)
            | ((generation as u64) << 32)
            | (slot_index as u64);
        Self(raw)
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn type_tag_raw(self) -> u8 {
        (self.0 >> 56) as u8
    }

    #[inline]
    pub fn handle_type(self) -> Result<HandleType, ProtoError> {
        HandleType::try_from(self.type_tag_raw())
    }

    #[inline]
    pub const fn device_slot(self) -> u8 {
        ((self.0 >> 48) & 0xFF) as u8
    }

    #[inline]
    pub const fn generation(self) -> u16 {
        ((self.0 >> 32) & 0xFFFF) as u16
    }

    #[inline]
    pub const fn slot_index(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    /// Increments a 16-bit handle generation wrapping `65535 -> 1` (never `0`).
    #[inline]
    pub const fn next_generation(cur: u16) -> u16 {
        if cur == u16::MAX {
            1
        } else {
            cur + 1
        }
    }

    /// Validates non-null, expected type, expected device slot, and non-zero generation.
    #[inline]
    pub fn validate(
        self,
        expected_ty: HandleType,
        expected_dev: u8,
    ) -> Result<(u32, u16), ProtoError> {
        if self.is_null() {
            return Err(ProtoError::InvalidHandle(self.0));
        }
        if self.type_tag_raw() != expected_ty as u8
            || self.device_slot() != expected_dev
            || self.generation() == 0
        {
            return Err(ProtoError::InvalidHandle(self.0));
        }
        Ok((self.slot_index(), self.generation()))
    }
}

/// Canonical per-VM hard handle caps (`00-SPEC-REVIEW-SIGN-OFF.md` §2.4 & H7 fix).
pub mod handle_caps {
    /// Unified guest/host DeviceMemory handle slab cap (covers both host allocations and SHM suballocs).
    pub const MAX_DEVICE_MEMORY: usize = 16_384;
    pub const MAX_HOST_DEVICE_MEMORY: usize = 4_096;
    pub const MAX_SHM_SUBALLOC_HANDLES: usize = 16_384;
    pub const MAX_BUFFERS: usize = 131_072;
    pub const MAX_IMAGES: usize = 65_536;
    pub const MAX_IMAGE_VIEWS: usize = 131_072;
    pub const MAX_BUFFER_VIEWS: usize = 65_536;
    pub const MAX_DESCRIPTOR_SETS: usize = 131_072;
    pub const MAX_DESCRIPTOR_SET_LAYOUTS: usize = 16_384;
    pub const MAX_DESCRIPTOR_POOLS: usize = 4_096;
    pub const MAX_PIPELINES: usize = 65_536;
    pub const MAX_PIPELINE_LAYOUTS: usize = 16_384;
    pub const MAX_PIPELINE_CACHES: usize = 256;
    pub const MAX_SHADER_MODULES: usize = 65_536;
    pub const MAX_SAMPLERS: usize = 4_096;
    pub const MAX_RENDER_PASSES: usize = 16_384;
    pub const MAX_FRAMEBUFFERS: usize = 32_768;
    pub const MAX_FENCES: usize = 16_384;
    pub const MAX_SEMAPHORES: usize = 32_768;
    pub const MAX_EVENTS: usize = 4_096;
    pub const MAX_QUERY_POOLS: usize = 4_096;
    pub const MAX_SWAPCHAINS: usize = 64;
    pub const MAX_COMMAND_POOLS: usize = 512;
    pub const MAX_COMMAND_BUFFERS: usize = 8_192;
    pub const MAX_ACCELERATION_STRUCTURES: usize = 65_536;
    pub const MAX_DEFERRED_OPERATIONS: usize = 4_096;
}
