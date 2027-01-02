# Helios Vulkan 1.3 ICD — Khronos C-ABI Exports & Live `helios-guest-agent`
# Unix Broker `SCM_RIGHTS` + SHM Ring + Dynamic Chunk RPC Test Suite

module HeliosVkIcdTransportAbiTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import std.io.fs as fs
import std.sync.thread as thread
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import helios_guest_agent.unix_server as ga_unix
import src.shadow_core as sc
import src.icd_abi as abi
import src.transport as tr

const MIB: UInt64 = 1048576_u64

def make_cstr(s: StrView) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity((s.size + 1).to_size)
  i = 0
  while i < s.size
    out.push!(s.byte_at(i))
    i += 1
  end
  out.push!(0_u8)
  out
end

def test_khronos_icd_abi_exports!
  # Pure dispatch table resolvers
  test.eq!(abi.resolve_instance_proc_kind(false, "vkCreateInstance"), abi.PROC_CREATE_INSTANCE)
  test.eq!(abi.resolve_instance_proc_kind(false, "vkDestroyInstance"), abi.PROC_NONE)
  test.eq!(abi.resolve_instance_proc_kind(true, "vkDestroyInstance"), abi.PROC_DESTROY_INSTANCE)
  test.eq!(abi.resolve_instance_proc_kind(true, "vkQueueSubmit2"), abi.PROC_QUEUE_SUBMIT2)
  test.eq!(abi.resolve_device_proc_kind("vkMapMemory2KHR"), abi.PROC_MAP_MEMORY)
  test.eq!(abi.resolve_device_proc_kind("vkUnknownProc"), abi.PROC_NONE)

  # cstr_ptr_eq?
  cs_ver = make_cstr("vkEnumerateInstanceVersion")
  assert(abi.cstr_ptr_eq?(cs_ver.as_ptr, "vkEnumerateInstanceVersion"))
  assert(!abi.cstr_ptr_eq?(cs_ver.as_ptr, "vkEnumerateInstance"))
  assert(!abi.cstr_ptr_eq?(Ffi.null, "vkEnumerateInstanceVersion"))

  # Exported C-ABI: vk_icdNegotiateLoaderICDInterfaceVersion
  test.eq!(abi.vk_icd_negotiate_loader_interface_version(Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  ver: UInt32 = 4_u32
  test.eq!(abi.vk_icd_negotiate_loader_interface_version(Mem.addr_of(mut ver)), sc.VK_ERROR_INCOMPATIBLE_DRIVER)
  ver = 5_u32
  test.eq!(abi.vk_icd_negotiate_loader_interface_version(Mem.addr_of(mut ver)), sc.VK_SUCCESS)
  test.eq!(ver, 5_u32)
  ver = 9_u32
  test.eq!(abi.vk_icd_negotiate_loader_interface_version(Mem.addr_of(mut ver)), sc.VK_SUCCESS)
  test.eq!(ver, 7_u32)

  # Exported C-ABI: vkEnumerateInstanceVersion
  test.eq!(abi.vk_enumerate_instance_version(Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  api_ver: UInt32 = 0_u32
  test.eq!(abi.vk_enumerate_instance_version(Mem.addr_of(mut api_ver)), sc.VK_SUCCESS)
  test.eq!(api_ver, abi.HELIOS_VK_API_VERSION_1_3)

  # Exported C-ABI: vkEnumerateInstanceLayerProperties
  test.eq!(abi.vk_enumerate_instance_layer_properties(Ffi.null, Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  cnt: UInt32 = 99_u32
  test.eq!(abi.vk_enumerate_instance_layer_properties(Mem.addr_of(mut cnt), Ffi.null), sc.VK_SUCCESS)
  test.eq!(cnt, 0_u32)

  # Exported C-ABI: vk_icdGetInstanceProcAddr, vk_icdGetPhysicalDeviceProcAddr, vkGetDeviceProcAddr
  p_ver = abi.vk_icd_get_instance_proc_addr(Ffi.null, cs_ver.as_ptr)
  assert(!Ffi.null?(p_ver))
  cs_layers = make_cstr("vkEnumerateInstanceLayerProperties")
  assert(!Ffi.null?(abi.vk_icd_get_instance_proc_addr(Ffi.null, cs_layers.as_ptr)))
  cs_gipa = make_cstr("vkGetInstanceProcAddr")
  assert(!Ffi.null?(abi.vk_icd_get_instance_proc_addr(Ffi.null, cs_gipa.as_ptr)))
  cs_gdpa = make_cstr("vkGetDeviceProcAddr")
  assert(Ffi.null?(abi.vk_icd_get_instance_proc_addr(Ffi.null, cs_gdpa.as_ptr)))
  dummy_inst: UInt64 = 1_u64
  inst_ptr = Mem.addr_of(dummy_inst)
  assert(!Ffi.null?(abi.vk_icd_get_instance_proc_addr(inst_ptr, cs_gdpa.as_ptr)))
  assert(Ffi.null?(abi.vk_icd_get_physical_device_proc_addr(inst_ptr, cs_ver.as_ptr)))
  assert(Ffi.null?(abi.vk_get_device_proc_addr(Ffi.null, cs_gdpa.as_ptr)))
  assert(!Ffi.null?(abi.vk_get_device_proc_addr(inst_ptr, cs_gdpa.as_ptr)))
end

def test_live_broker_scm_rights_shm_ring_and_chunk_rpc!
  # Spin up a REAL 4 MiB memfd SHM region + ShmHostSession (1 queue) + helios-guest-agent broker!
  region = shm_reg.ShmRegion.create_memfd("helios-vk-icd-e2e-test", 4_u64 * MIB) or do assert(false); return end
  host_reg = region.clone_region
  cfg = shm_geom.ShmLayoutConfig.compact_for_testing(1_u32)
  mut host_sess = shm_reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end
  mut host_q = host_sess.take_queue_channel!(0_u32) or do assert(false); return end

  # Complete initial SHM guest handshake concurrently (host polls while guest attaches)
  init_reg = region.clone_region
  task_scope do |hs_scope|
    g_task = hs_scope.spawn(take init_reg) do |take ir|
      g_sess = shm_reg.ShmGuestSession.attach(
        take ir,
        shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_MULTI_QUEUE,
        1_u32,
        5000000000_u64
      ) or do assert(false); return end
      assert(g_sess.geometry.queue_count == 1_u32)
    end
    hs_wait = host_sess.wait_guest_handshake(5000000000_u64) or do assert(false); return end
    assert(hs_wait >= 0_u64)
    g_task.join
  end

  pid = os.pid
  sock_path = "/tmp/helios-vk-icd-broker-#{pid}.sock"
  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))

  srv_reg = region.clone_region
  task_scope do |scope|
    srv = scope.spawn(take srv_reg) do |take sr|
      srv_res = ga_unix.serve_region(sock_path, take sr, 1_u32, 2_u32, stop_addr)
      assert(srv_res.ok? || srv_res.err?)
    end

    wi = 0
    while wi < 100 && !fs.exists?(sock_path)
      thread.sleep_ms(5)
      wi += 1
    end
    assert(fs.exists?(sock_path))

    # Client 1 connects -> receives real SCM_RIGHTS FD, maps SHM, attaches leased queue 0!
    mut client1 = tr.BrokerClientSession.connect(sock_path) or do assert(false); return end
    test.eq!(client1.kind, tr.TRANSPORT_SHM_LEASED)
    assert(client1.is_shm?)
    assert(!client1.is_overflow_vsock?)
    test.eq!(client1.queue_start, 0_u32)
    test.eq!(client1.queue_count, 1_u32)
    test.eq!(client1.shm_len, 4_u64 * MIB)

    # On-demand 8 MiB chunk ACQUIRE + RELEASE RPC over live broker socket
    grant = client1.request_chunk!(8_u64 * MIB) or do assert(false); return end
    test.eq!(grant.slab_id, 0_u16)
    test.eq!(grant.chunk_count, 1_u16)
    test.eq!(grant.base_offset, 0_u32)
    test.eq!(grant.size_bytes, 8_u64 * MIB)
    match client1.release_chunk!(grant.slab_id, grant.chunk_count, grant.base_offset)
      when Ok(_)  then
      when Err(_) then assert(false)
    end

    # Live SHM ring round-trip: Client 1 -> HostQueueChannel -> Client 1!
    mut req_payload = Array[UInt8].new
    req_payload.push!(0xCA_u8); req_payload.push!(0xFE_u8); req_payload.push!(0xBA_u8); req_payload.push!(0xBE_u8)
    pushed = client1.send_ring_packet!(0x0010_u16, 77_u64, 5_u64, req_payload.as_bytes) or do assert(false); return end
    assert(pushed)

    mut host_rx = Array[UInt8].new
    got_req = shm_reg.ring_try_pop_array!(mut host_q.cmd_rx, mut host_rx) or do assert(false); return end
    hdr_req = got_req or do assert(false); return end
    test.eq!(hdr_req.opcode, 0x0010_u16)
    test.eq!(hdr_req.seq_id, 77_u64)
    test.eq!(hdr_req.payload_len, 4_u32)

    # Host replies with 4 bytes
    mut rsp_payload = Array[UInt8].new
    rsp_payload.push!(0x12_u8); rsp_payload.push!(0x34_u8); rsp_payload.push!(0x56_u8); rsp_payload.push!(0x78_u8)
    pushed_rsp = shm_reg.ring_try_push_bytes!(mut host_q.comp_tx, 0x0010_u16, 0_u16, 77_u64, 5_u64, rsp_payload.as_bytes) or do assert(false); return end
    assert(pushed_rsp)

    mut client_rx = Array[UInt8].new
    got_rsp = client1.poll_ring_reply!(mut client_rx) or do assert(false); return end
    hdr_rsp = got_rsp or do assert(false); return end
    test.eq!(hdr_rsp.seq_id, 77_u64)
    test.eq!(hdr_rsp.payload_len, 4_u32)

    # Client 2 connects while queue 0 is leased -> clean OverflowVsock fallback!
    mut client2 = tr.BrokerClientSession.connect(sock_path) or do assert(false); return end
    test.eq!(client2.kind, tr.TRANSPORT_OVERFLOW_VSOCK)
    assert(client2.is_overflow_vsock?)
    assert(!client2.is_shm?)
    client2.close!

    client1.close!
    test.eq!(client1.kind, tr.TRANSPORT_DISCONNECTED)

    Atomic.store_i32_release(stop_addr, 1_i32)
    srv.join
  end
end

def test_freestanding_abi_safety_regressions!
  n_ci = make_cstr("vkCreateInstance")
  p_ci = abi.vk_icd_get_instance_proc_addr(Ffi.null, n_ci.as_ptr)
  mut inst: RawPtr = Ffi.null
  test.eq!(trusted(reason: "create freestanding instance") do Ffi.call[Int32](p_ci, Ffi.null, Ffi.null, Mem.addr_of(inst)) end, 0_i32)

  # 1. Freestanding vkMapMemory MUST reject offset/size exceeding 4096B scratch (.bss overflow guard)
  n_mm = make_cstr("vkMapMemory")
  p_mm = abi.vk_icd_get_instance_proc_addr(inst, n_mm.as_ptr)
  assert(!Ffi.null?(p_mm))
  mut out_ptr: RawPtr = Ffi.null
  rc_ok = trusted(reason: "valid 4096B freestanding vkMapMemory") do
    Ffi.call[Int32](p_mm, Ffi.null, 1_u64, 0_u64, 4096_u64, 0_u32, Mem.addr_of(out_ptr))
  end
  test.eq!(rc_ok, 0_i32)
  assert(!Ffi.null?(out_ptr))
  rc_oob = trusted(reason: "oversized 8192B freestanding vkMapMemory must fail") do
    Ffi.call[Int32](p_mm, Ffi.null, 1_u64, 0_u64, 8192_u64, 0_u32, Mem.addr_of(out_ptr))
  end
  test.eq!(rc_oob, -5_i32)
  rc_off_oob = trusted(reason: "out-of-range offset freestanding vkMapMemory must fail") do
    Ffi.call[Int32](p_mm, Ffi.null, 1_u64, 4096_u64, 16_u64, 0_u32, Mem.addr_of(out_ptr))
  end
  test.eq!(rc_off_oob, -5_i32)

  # 2. vkEnumeratePhysicalDeviceGroups MUST populate physicalDeviceCount == 1 and non-null physicalDevices[0]
  n_eg = make_cstr("vkEnumeratePhysicalDeviceGroups")
  p_eg = abi.vk_icd_get_instance_proc_addr(inst, n_eg.as_ptr)
  assert(!Ffi.null?(p_eg))
  mut grp_buf = Array[UInt8].filled(320, 0_u8)
  mut gcnt: UInt32 = 1_u32
  rc_eg = trusted(reason: "enumerate physical device groups") do
    Ffi.call[Int32](p_eg, inst, Mem.addr_of(gcnt), grp_buf.as_mut_ptr)
  end
  test.eq!(rc_eg, 0_i32)
  test.eq!(gcnt, 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(grp_buf.as_ptr, 16)), 1_u32)
  assert(Mem.volatile_read_u64(Ffi.ptr_add(grp_buf.as_ptr, 24)) != 0_u64)
end

def main -> Int32
  test_khronos_icd_abi_exports!
  test_live_broker_scm_rights_shm_ring_and_chunk_rpc!
  test_freestanding_abi_safety_regressions!
  0_i32
end
