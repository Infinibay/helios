# Helios OpenGL 4.6 WGL ICD — Cross-ABI Layout Measurement Probe (`freestanding`, Layer B1)
# Owns:    Exports exact compile-time Mem.size_of / Mem.align_of / Mem.offset_of constants
#          for BOTH x86_64-pc-windows-gnu and i686-pc-windows-gnu, diffed against wddm_ddi_ref.h
#          via helios/tests/abi_verify/extract_c_abi.py --diff-dm-json (0-byte drift tolerance).

module HeliosOglAbiProbe
freestanding

import ogl_abi as oabi

#[panic_handler]
def ogl_probe_panic(msg: StrView, file: StrView, line: Int32) -> Never
  _ = (msg, file, line)
  while true
  end
end

#[export("abi_ptr_size")]
pub def abi_ptr_size -> UInt64 = Mem.size_of[RawPtr]()

#[export("abi_u64_align")]
pub def abi_u64_align -> UInt64 = Mem.align_of[UInt64]()

# GLCLTPROCTABLE (x64: size=2696, align=8, glDispatchTable=8; x86: size=1348, align=4, glDispatchTable=4)
#[export("abi_sz_GLCLTPROCTABLE")]
pub def abi_sz_glcltproctable -> UInt64 = Mem.size_of[oabi.GlCltProcTable]()

#[export("abi_al_GLCLTPROCTABLE")]
pub def abi_al_glcltproctable -> UInt64 = Mem.align_of[oabi.GlCltProcTable]()

#[export("abi_off_GLCLTPROCTABLE_cEntries")]
pub def abi_off_glclt_centries -> UInt64 = Mem.offset_of[oabi.GlCltProcTable, :c_entries]()

#[export("abi_off_GLCLTPROCTABLE_glDispatchTable")]
pub def abi_off_glclt_dispatch -> UInt64 = Mem.offset_of[oabi.GlCltProcTable, :gl_dispatch_table]()

# HeliosUmdPrivateDriverData (64 B, align 8, x86 == x64)
#[export("abi_sz_HeliosUmdPrivateDriverData")]
pub def abi_sz_umd_priv -> UInt64 = Mem.size_of[oabi.HeliosUmdPrivateDriverData]()

#[export("abi_al_HeliosUmdPrivateDriverData")]
pub def abi_al_umd_priv -> UInt64 = Mem.align_of[oabi.HeliosUmdPrivateDriverData]()

#[export("abi_off_HeliosUmdPrivateDriverData_magic")]
pub def abi_off_umd_magic -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :magic]()

#[export("abi_off_HeliosUmdPrivateDriverData_version")]
pub def abi_off_umd_version -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :version]()

#[export("abi_off_HeliosUmdPrivateDriverData_global_surf_id")]
pub def abi_off_umd_gsurf -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :global_surf_id]()

#[export("abi_off_HeliosUmdPrivateDriverData_width")]
pub def abi_off_umd_width -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :width]()

#[export("abi_off_HeliosUmdPrivateDriverData_height")]
pub def abi_off_umd_height -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :height]()

#[export("abi_off_HeliosUmdPrivateDriverData_depth_or_layers")]
pub def abi_off_umd_depth -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :depth_or_layers]()

#[export("abi_off_HeliosUmdPrivateDriverData_mip_levels")]
pub def abi_off_umd_mips -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :mip_levels]()

#[export("abi_off_HeliosUmdPrivateDriverData_dxgi_format")]
pub def abi_off_umd_dxgi -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :dxgi_format]()

#[export("abi_off_HeliosUmdPrivateDriverData_vk_format")]
pub def abi_off_umd_vk -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :vk_format]()

#[export("abi_off_HeliosUmdPrivateDriverData_pitch")]
pub def abi_off_umd_pitch -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :pitch]()

#[export("abi_off_HeliosUmdPrivateDriverData_sample_count")]
pub def abi_off_umd_samples -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :sample_count]()

#[export("abi_off_HeliosUmdPrivateDriverData_flags")]
pub def abi_off_umd_flags -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :flags]()

#[export("abi_off_HeliosUmdPrivateDriverData_usage_flags")]
pub def abi_off_umd_usage -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :usage_flags]()

#[export("abi_off_HeliosUmdPrivateDriverData_allocation_size")]
pub def abi_off_umd_alloc_sz -> UInt64 = Mem.offset_of[oabi.HeliosUmdPrivateDriverData, :allocation_size]()

# HeliosDmaPrivateData (48 B, align 8, x86 == x64)
#[export("abi_sz_HeliosDmaPrivateData")]
pub def abi_sz_dma_priv -> UInt64 = Mem.size_of[oabi.HeliosDmaPrivateData]()

#[export("abi_al_HeliosDmaPrivateData")]
pub def abi_al_dma_priv -> UInt64 = Mem.align_of[oabi.HeliosDmaPrivateData]()

#[export("abi_off_HeliosDmaPrivateData_magic")]
pub def abi_off_dma_magic -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :magic]()

#[export("abi_off_HeliosDmaPrivateData_version")]
pub def abi_off_dma_version -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :version]()

#[export("abi_off_HeliosDmaPrivateData_opcode")]
pub def abi_off_dma_opcode -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :opcode]()

#[export("abi_off_HeliosDmaPrivateData_flags")]
pub def abi_off_dma_flags -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :flags]()

#[export("abi_off_HeliosDmaPrivateData_host_sem_id")]
pub def abi_off_dma_sem -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :host_sem_id]()

#[export("abi_off_HeliosDmaPrivateData_target_val")]
pub def abi_off_dma_tval -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :target_val]()

#[export("abi_off_HeliosDmaPrivateData_global_surf_id")]
pub def abi_off_dma_gsurf -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :global_surf_id]()

#[export("abi_off_HeliosDmaPrivateData_sync_slot")]
pub def abi_off_dma_slot -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :sync_slot]()

#[export("abi_off_HeliosDmaPrivateData_context_id")]
pub def abi_off_dma_ctx -> UInt64 = Mem.offset_of[oabi.HeliosDmaPrivateData, :context_id]()

# HeliosKmdEscapeHeader (24 B, align 4, x86 == x64)
#[export("abi_sz_HeliosKmdEscapeHeader")]
pub def abi_sz_esc_hdr -> UInt64 = Mem.size_of[oabi.HeliosKmdEscapeHeader]()

#[export("abi_al_HeliosKmdEscapeHeader")]
pub def abi_al_esc_hdr -> UInt64 = Mem.align_of[oabi.HeliosKmdEscapeHeader]()

#[export("abi_off_HeliosKmdEscapeHeader_magic")]
pub def abi_off_esc_magic -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :magic]()

#[export("abi_off_HeliosKmdEscapeHeader_version")]
pub def abi_off_esc_version -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :version]()

#[export("abi_off_HeliosKmdEscapeHeader_opcode")]
pub def abi_off_esc_opcode -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :opcode]()

#[export("abi_off_HeliosKmdEscapeHeader_payload_size")]
pub def abi_off_esc_psz -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :payload_size]()

#[export("abi_off_HeliosKmdEscapeHeader_status")]
pub def abi_off_esc_status -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :status]()

#[export("abi_off_HeliosKmdEscapeHeader_flags")]
pub def abi_off_esc_flags -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeHeader, :flags]()

# HeliosKmdEscapeMapShm (64 B, align 8, x86 == x64)
#[export("abi_sz_HeliosKmdEscapeMapShm")]
pub def abi_sz_esc_map -> UInt64 = Mem.size_of[oabi.HeliosKmdEscapeMapShm]()

#[export("abi_al_HeliosKmdEscapeMapShm")]
pub def abi_al_esc_map -> UInt64 = Mem.align_of[oabi.HeliosKmdEscapeMapShm]()

#[export("abi_off_HeliosKmdEscapeMapShm_header")]
pub def abi_off_esc_map_hdr -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :header]()

#[export("abi_off_HeliosKmdEscapeMapShm_offset_bytes")]
pub def abi_off_esc_map_off -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :offset_bytes]()

#[export("abi_off_HeliosKmdEscapeMapShm_length_bytes")]
pub def abi_off_esc_map_len -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :length_bytes]()

#[export("abi_off_HeliosKmdEscapeMapShm_mapped_user_va")]
pub def abi_off_esc_map_va -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :mapped_user_va]()

#[export("abi_off_HeliosKmdEscapeMapShm_total_shm_size")]
pub def abi_off_esc_map_tot -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :total_shm_size]()

#[export("abi_off_HeliosKmdEscapeMapShm_map_flags")]
pub def abi_off_esc_map_flags -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :map_flags]()

#[export("abi_off_HeliosKmdEscapeMapShm_reserved")]
pub def abi_off_esc_map_res -> UInt64 = Mem.offset_of[oabi.HeliosKmdEscapeMapShm, :reserved]()
