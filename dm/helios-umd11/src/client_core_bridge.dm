# Helios UMD11 — Direct Integration Bridge to `helios-client-core` (`no_alloc`)
# Owns:    Cross-crate ABI/opcode/sync parity proofs between helios-umd11 and helios-client-core
#          (wddm_abi, win_shm_transport, vk_wire_client, dxgi_formats)
# Flow:    helios-umd11 -> client_core_bridge -> helios_client_core -> KMD Escape / SHM Q_UMD
# Safety:  100% no_alloc; freestanding Windows x64+x86 & Linux dm verify compatible

module HeliosUmd11ClientCoreBridge
no_alloc

import helios_client_core.wddm_abi as cc_abi
import helios_client_core.win_shm_transport as cc_tr
import helios_client_core.vk_wire_client as cc_vk
import helios_client_core.dxgi_formats as cc_fmt
import ddi_abi as u_ddi
import hcmd_bridge as u_hcmd
import formats as u_fmts

# Formally proves UMD11's wire constants, magic numbers, opcodes, and sync-slot ranges
# match helios_client_core byte-for-byte with zero drift!
pub verified total def verify_client_core_contract_parity?(sync_slot: UInt32) -> res: Bool
  requires sync_slot >= 320_u32 && sync_slot < 384_u32
  ensures  res == true

  u_ddi.HELIOS_UMD_PRIVATE_DATA_MAGIC == cc_abi.HELIOS_UMD_PRIVATE_DATA_MAGIC &&
  u_ddi.HELIOS_DMA_PRIVATE_DATA_MAGIC == cc_abi.HELIOS_DMA_PRIVATE_DATA_MAGIC &&
  u_ddi.HELIOS_KMD_ESCAPE_MAGIC == cc_abi.HELIOS_KMD_ESCAPE_MAGIC &&
  u_ddi.ESC_MAP_SHM_USER == cc_abi.ESC_MAP_SHM_USER &&
  u_hcmd.OP_VK_EXPORT_SHARED_SURFACE == cc_vk.OP_VK_EXPORT_SHARED_SURFACE &&
  u_hcmd.OP_VK_IMPORT_SHARED_SURFACE == cc_vk.OP_VK_IMPORT_SHARED_SURFACE &&
  u_hcmd.OP_VK_SYNC_SHARED_SURFACE == cc_vk.OP_VK_SYNC_SHARED_SURFACE &&
  u_hcmd.OP_VK_EXPORT_SHARED_SYNC == cc_vk.OP_VK_EXPORT_SHARED_SYNC &&
  u_hcmd.OP_VK_IMPORT_SHARED_SYNC == cc_vk.OP_VK_IMPORT_SHARED_SYNC &&
  u_hcmd.OP_VK_CREATE_SHADER_MODULE_BY_HASH == cc_vk.OP_VK_CREATE_SHADER_MODULE_BY_HASH &&
  u_hcmd.HCMD_DRAW == cc_vk.CMD_OP_DRAW &&
  u_hcmd.HCMD_DRAW_INDEXED == cc_vk.CMD_OP_DRAW_INDEXED &&
  u_hcmd.HCMD_DISPATCH == cc_vk.CMD_OP_DISPATCH &&
  u_hcmd.HCMD_BEGIN_RENDERING == cc_vk.CMD_OP_BEGIN_RENDERING &&
  cc_abi.dma_sync_slot_valid?(sync_slot) &&
  u_ddi.helios_dma_token_valid?(cc_abi.HELIOS_DMA_PRIVATE_DATA_MAGIC, 1_u32, cc_abi.DMA_OP_PRESENT_PRIMARY, sync_slot)
end

# Runtime check verifying cross-crate struct layout & format parity with helios-client-core.
pub def verify_client_core_runtime_parity? -> Bool
  cc_abi.verify_wddm_abi_layouts &&
  Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]() == Mem.size_of[cc_abi.HeliosUmdPrivateDriverData]() &&
  Mem.size_of[u_ddi.HeliosDmaPrivateData]() == Mem.size_of[cc_abi.HeliosDmaPrivateData]() &&
  Mem.size_of[u_ddi.HeliosKmdEscapeHeader]() == Mem.size_of[cc_abi.HeliosKmdEscapeHeader]() &&
  Mem.size_of[u_ddi.HeliosKmdEscapeMapShm]() == Mem.size_of[cc_abi.HeliosKmdEscapeMapShm]() &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_B8G8R8A8_UNORM) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_BC7_UNORM) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_BC7_UNORM) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_NV12) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_NV12) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_P010) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_P010) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B5G6R5_UNORM) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_B5G6R5_UNORM) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B5G5R5A1_UNORM) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_B5G5R5A1_UNORM) &&
  u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B4G4R4A4_UNORM) == cc_fmt.dxgi_to_vk_format(cc_fmt.DXGI_FORMAT_B4G4R4A4_UNORM) &&
  cc_tr.WOW64_MAX_VIEW_BYTES == 134217728_u64 &&
  cc_tr.wow64_clamped_view_len(268435456_u64, cc_tr.WOW64_MAX_VIEW_BYTES) == cc_tr.WOW64_MAX_VIEW_BYTES
end
