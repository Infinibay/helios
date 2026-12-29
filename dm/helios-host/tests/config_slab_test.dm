# Helios Host Tests — Config & Chunked Generational Handle Slab

module HeliosHostConfigSlabTest

import std.test as t
import config as cfg
import slab as slab
import helios_proto.handle as handle

def test_config_clamping_and_validation
  t.assert_eq!(cfg.clamp_shm_size_mib(0_u64), 64_u64)
  t.assert_eq!(cfg.clamp_shm_size_mib(256_u64), 256_u64)
  t.assert_eq!(cfg.clamp_shm_size_mib(99999_u64), 4096_u64)

  t.assert_eq!(cfg.clamp_queue_count(0_u32), 1_u32)
  t.assert_eq!(cfg.clamp_queue_count(4_u32), 4_u32)
  t.assert_eq!(cfg.clamp_queue_count(99_u32), 32_u32)

  t.assert_eq!(cfg.shm_mib_to_bytes(64_u64), 67108864_u64)
  t.assert_eq!(cfg.shm_mib_to_bytes(256_u64), 268435456_u64)

  # VM ID validation
  t.assert!(cfg.is_valid_vm_id?("vm-ubuntu-24.04_1"))
  t.assert!(!cfg.is_valid_vm_id?(""))
  t.assert!(!cfg.is_valid_vm_id?("."))
  t.assert!(!cfg.is_valid_vm_id?(".."))
  t.assert!(!cfg.is_valid_vm_id?("foo..bar"))
  t.assert!(!cfg.is_valid_vm_id?("bad/slash"))
  t.assert!(!cfg.is_valid_vm_id?("bad space"))
  t.assert!(cfg.vm_id_len_valid?(1_u64))
  t.assert!(!cfg.vm_id_len_valid?(0_u64))
  t.assert!(!cfg.vm_id_len_valid?(65_u64))
  t.assert!(cfg.vm_id_byte_allowed?(65_u8))
  t.assert!(!cfg.vm_id_byte_allowed?(47_u8))
end

def test_config_vendors_sandbox_and_cli
  # BDA policy matrix
  t.assert!(cfg.bda_policy_allowed?(false, false))
  t.assert!(!cfg.bda_policy_allowed?(false, true))
  t.assert!(cfg.bda_policy_allowed?(true, false))
  t.assert!(cfg.bda_policy_allowed?(true, true))

  # Multi-vendor PCI classification (exact Rust Debug PascalCase parity)
  t.assert_eq!(cfg.gpu_vendor_name(cfg.gpu_vendor_from_id(cfg.VENDOR_ID_NVIDIA)), "Nvidia")
  t.assert_eq!(cfg.gpu_vendor_name(cfg.gpu_vendor_from_id(cfg.VENDOR_ID_AMD)), "Amd")
  t.assert_eq!(cfg.gpu_vendor_name(cfg.gpu_vendor_from_id(cfg.VENDOR_ID_INTEL)), "Intel")
  t.assert_eq!(cfg.gpu_vendor_name(cfg.gpu_vendor_from_id(cfg.VENDOR_ID_MESA_CPU)), "Cpu")
  t.assert_eq!(cfg.gpu_vendor_name(cfg.gpu_vendor_from_id(0x9999_u32)), "Other")

  # SHM path traversal / validation guard
  t.assert!(cfg.is_valid_shm_path?("/dev/shm/helios/helios-vm1.shm"))
  t.assert!(!cfg.is_valid_shm_path?("relative/path.shm"))
  t.assert!(!cfg.is_valid_shm_path?("/dev/shm/../etc/passwd"))
  t.assert!(!cfg.is_valid_shm_path?(""))

  # Sandbox mode parsing
  m_proc = cfg.sandbox_mode_parse("process-per-vm")
  t.assert!(cfg.sandbox_mode_is_process?(m_proc))
  t.assert_eq!(cfg.sandbox_mode_name(m_proc), "process-per-vm")
  m_inp = cfg.sandbox_mode_parse("in-process")
  t.assert!(!cfg.sandbox_mode_is_process?(m_inp))
  t.assert_eq!(cfg.sandbox_mode_name(m_inp), "in-process")

  # Host:port & decimal parsing
  match cfg.parse_host_port("127.0.0.1:9454")
    when Some(hp)
      t.assert_eq!(hp.host, "127.0.0.1")
      t.assert_eq!(hp.port, 9454)
    when None then t.assert!(false)
  end
  match cfg.parse_host_port("[::1]:9456")
    when Some(hp)
      t.assert_eq!(hp.host, "::1")
      t.assert_eq!(hp.port, 9456)
    when None then t.assert!(false)
  end
  t.assert!(cfg.parse_host_port("badport:99999").none?)
  t.assert!(cfg.parse_u64_decimal("12345").some?)
  t.assert!(cfg.parse_u64_decimal("12x").none?)

  # CLI parsing
  mut args = Array[String].new
  args.push!("--control-bind"); args.push!("127.0.0.1:19454")
  args.push!("--tcp-bind"); args.push!("127.0.0.1:19456")
  args.push!("--sandbox-mode"); args.push!("process-per-vm")
  args.push!("--multi-tenant")
  args.push!("--shm-size-mib"); args.push!("512")
  args.push!("--queues"); args.push!("8")
  args.push!("--gpu-index"); args.push!("1")
  args.push!("--vm-id"); args.push!("win11-e2e")
  args.push!("--shm-path"); args.push!("/dev/shm/helios-win11.shm")
  args.push!("--worker-vm"); args.push!("win11-e2e")
  args.push!("--vram-hard-mib"); args.push!("8192")
  args.push!("--vram-soft-mib"); args.push!("6144")
  args.push!("--present-sock"); args.push!("none")
  args.push!("--probe-gpus")
  args.push!("--help")

  c = cfg.HostConfig.from_env_and_args(args)
  t.assert_eq!(c.control_bind, "127.0.0.1:19454")
  t.assert_eq!(c.tcp_bind, "127.0.0.1:19456")
  t.assert!(c.bda_allowed?)
  t.assert_eq!(c.shm_size_mib, 512_u64)
  t.assert_eq!(c.queue_count, 8_u32)
  t.assert_eq!(c.vm_id, "win11-e2e")
  t.assert_eq!(c.vram_hard_mib, 8192_u64)
  t.assert_eq!(c.vram_soft_mib, 6144_u64)
  t.assert!(c.present_sock.none?)
  t.assert!(c.probe_only)
  t.assert!(c.show_help)
  t.assert_eq!(c.shm_file_for_vm("vm1"), "/dev/shm/helios/helios-vm1.shm")
end

def test_slab_kernels_and_lifecycle
  # Verified kernels
  t.assert_eq!(slab.slab_chunk_index(2050_u64), 2_u64)
  t.assert_eq!(slab.slab_local_index(2050_u64), 2_u64)
  t.assert_eq!(slab.slab_slot_from_coords(2_u64, 2_u64), 2050_u64)
  t.assert_eq!(slab.slab_clamp_cap(0_u64), 1_u64)
  t.assert_eq!(slab.slab_clamp_cap(9999999_u64), 1048576_u64)
  t.assert!(slab.slab_can_allocate?(0_u64, 4_u64))
  t.assert!(!slab.slab_can_allocate?(4_u64, 4_u64))
  t.assert_eq!(slab.slab_next_live_after_insert(3_u64, 4_u64), 4_u64)
  t.assert_eq!(slab.slab_next_live_after_remove(4_u64), 3_u64)
  t.assert_eq!(slab.slab_advance_generation(1_u16), 2_u16)
  t.assert_eq!(slab.slab_advance_generation(65535_u16), 1_u16)
  t.assert_eq!(slab.slab_chunks_needed(0_u64), 0_u64)
  t.assert_eq!(slab.slab_chunks_needed(1025_u64), 2_u64)

  # Error -> VkResult mapping
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::CapExceeded(4_u64)), slab.VK_ERROR_OUT_OF_HOST_MEMORY)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::Poisoned(0_u32)), slab.VK_ERROR_DEVICE_LOST)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::NullHandle), slab.VK_ERROR_UNKNOWN)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::TypeMismatch(1_u8, 2_u8)), slab.VK_ERROR_UNKNOWN)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::DeviceMismatch(0_u8, 1_u8)), slab.VK_ERROR_UNKNOWN)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::InvalidSlot(9_u32)), slab.VK_ERROR_UNKNOWN)
  t.assert_eq!(slab.slab_error_vk_result(slab.SlabError::StaleGeneration(2_u16, 1_u16)), slab.VK_ERROR_UNKNOWN)

  # Insert, lookup, replace, ABA detection, poison, cap, drain
  mut s = slab.GenSlab[UInt64].create(handle.HandleType::Buffer, 3_u8, 4_u64)
  t.assert_eq!(s.cap, 4_u64)
  t.assert_eq!(s.live_len, 0_u64)

  h0 = match s.insert!(100_u64)
    when Ok(h) then h
    when Err(_) then handle.HeliosHandle.null
  end
  h1 = match s.insert!(200_u64)
    when Ok(h) then h
    when Err(_) then handle.HeliosHandle.null
  end
  t.assert!(s.contains?(h0))
  t.assert_eq!(s.live_len, 2_u64)
  t.assert_eq!(s.chunk_count, 1_u64)

  match s.get_clone(h0)
    when Ok(v) then t.assert_eq!(v, 100_u64)
    when Err(_) then t.assert!(false)
  end

  match s.replace!(h0, 150_u64)
    when Ok(old) then t.assert_eq!(old, 100_u64)
    when Err(_) then t.assert!(false)
  end

  # Remove h0 -> generation advances; reusing h0 fails with StaleGeneration
  match s.remove!(h0)
    when Ok(v) then t.assert_eq!(v, 150_u64)
    when Err(_) then t.assert!(false)
  end
  t.assert!(!s.contains?(h0))
  match s.get_clone(h0)
    when Err(slab.SlabError::StaleGeneration(cur, got))
      t.assert_eq!(cur, 2_u16)
      t.assert_eq!(got, 1_u16)
    when _ then t.assert!(false)
  end

  # Re-insert reuses slot 0 with gen 2
  h0_new = match s.insert!(300_u64)
    when Ok(h) then h
    when Err(_) then handle.HeliosHandle.null
  end
  t.assert_eq!(h0_new.slot_index, 0_u32)
  t.assert_eq!(h0_new.generation, 2_u16)

  # Wrong type, wrong device, null handle rejections
  t.assert!(s.get_clone(handle.HeliosHandle.null).err?)
  wrong_ty = match handle.HeliosHandle.pack(handle.HandleType::Image, 3_u8, 1_u16, 0_u32)
    when Some(h) then h
    when None then handle.HeliosHandle.null
  end
  t.assert!(s.get_clone(wrong_ty).err?)
  wrong_dev = match handle.HeliosHandle.pack(handle.HandleType::Buffer, 7_u8, 1_u16, 0_u32)
    when Some(h) then h
    when None then handle.HeliosHandle.null
  end
  t.assert!(s.get_clone(wrong_dev).err?)

  # Poison h1 -> Poisoned error, slot never reused
  match s.poison!(h1)
    when Ok(v) then t.assert_eq!(v, 200_u64)
    when Err(_) then t.assert!(false)
  end
  t.assert_eq!(s.poisoned_len, 1_u64)
  match s.get_clone(h1)
    when Err(slab.SlabError::Poisoned(_)) then ()
    when _ then t.assert!(false)
  end

  # Drain remaining live entries
  drained = s.drain_live!
  t.assert_eq!(drained.size, 1_u64)
  t.assert_eq!(s.live_len, 0_u64)

  # Multi-chunk growth (> 1024 slots)
  mut big = slab.GenSlab[UInt64].create_default(handle.HandleType::Buffer, 0_u8)
  mut i: UInt64 = 0_u64
  while i < 1030_u64
    t.assert!(big.insert!(i).ok?)
    i += 1_u64
  end
  t.assert_eq!(big.chunk_count, 2_u64)
  t.assert_eq!(big.live_len, 1030_u64)
end

def main -> Int32
  test_config_clamping_and_validation
  test_config_vendors_sandbox_and_cli
  test_slab_kernels_and_lifecycle
  0_i32
end
