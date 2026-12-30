# Helios D3D12 UMD — Layer B1 Cross-ABI Layout Probe (`no_alloc`, x64 & x86)
# Owns:    Compile-time Mem.size_of / Mem.align_of / Mem.offset_of probes matching wddm_ddi_ref.h
# Flow:    build.sh compiles via --target x86_64-pc-windows-gnu & i686-pc-windows-gnu --emit-llvm
#          and diffs against extract_c_abi.py --diff-dm-json (0-byte drift tolerance).

module HeliosUmd12AbiProbe
no_alloc

import abi_types as abi

# D3D12DDIARG_OPENADAPTER
#[export("abi_sizeof__D3D12DDIARG_OPENADAPTER")]
pub def s_open_adapter -> UInt64 = Mem.size_of[abi.D3D12DDIARG_OPENADAPTER]()
#[export("abi_alignof__D3D12DDIARG_OPENADAPTER")]
pub def a_open_adapter -> UInt64 = Mem.align_of[abi.D3D12DDIARG_OPENADAPTER]()
#[export("abi_offsetof__D3D12DDIARG_OPENADAPTER__hRTAdapter")]
pub def o_oa_0 -> UInt64 = Mem.offset_of[abi.D3D12DDIARG_OPENADAPTER, :hRTAdapter]()
#[export("abi_offsetof__D3D12DDIARG_OPENADAPTER__hAdapter")]
pub def o_oa_1 -> UInt64 = Mem.offset_of[abi.D3D12DDIARG_OPENADAPTER, :hAdapter]()
#[export("abi_offsetof__D3D12DDIARG_OPENADAPTER__pAdapterCallbacks")]
pub def o_oa_2 -> UInt64 = Mem.offset_of[abi.D3D12DDIARG_OPENADAPTER, :pAdapterCallbacks]()
#[export("abi_offsetof__D3D12DDIARG_OPENADAPTER__pAdapterFuncs")]
pub def o_oa_3 -> UInt64 = Mem.offset_of[abi.D3D12DDIARG_OPENADAPTER, :pAdapterFuncs]()

# HeliosUmdPrivateDriverData (64B fixed-width)
#[export("abi_sizeof__HeliosUmdPrivateDriverData")]
pub def s_umd_priv -> UInt64 = Mem.size_of[abi.HeliosUmdPrivateDriverData]()
#[export("abi_alignof__HeliosUmdPrivateDriverData")]
pub def a_umd_priv -> UInt64 = Mem.align_of[abi.HeliosUmdPrivateDriverData]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__magic")]
pub def o_up_0 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :magic]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__version")]
pub def o_up_1 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :version]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__global_surf_id")]
pub def o_up_2 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__width")]
pub def o_up_3 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :width]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__height")]
pub def o_up_4 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :height]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__depth_or_layers")]
pub def o_up_5 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :depth_or_layers]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__mip_levels")]
pub def o_up_6 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :mip_levels]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__dxgi_format")]
pub def o_up_7 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :dxgi_format]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__vk_format")]
pub def o_up_8 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :vk_format]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__pitch")]
pub def o_up_9 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :pitch]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__sample_count")]
pub def o_up_10 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :sample_count]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__flags")]
pub def o_up_11 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :flags]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__usage_flags")]
pub def o_up_12 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :usage_flags]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__allocation_size")]
pub def o_up_13 -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :allocation_size]()

# HeliosDmaPrivateData (48B fixed-width)
#[export("abi_sizeof__HeliosDmaPrivateData")]
pub def s_dma_priv -> UInt64 = Mem.size_of[abi.HeliosDmaPrivateData]()
#[export("abi_alignof__HeliosDmaPrivateData")]
pub def a_dma_priv -> UInt64 = Mem.align_of[abi.HeliosDmaPrivateData]()
#[export("abi_offsetof__HeliosDmaPrivateData__magic")]
pub def o_dp_0 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :magic]()
#[export("abi_offsetof__HeliosDmaPrivateData__version")]
pub def o_dp_1 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :version]()
#[export("abi_offsetof__HeliosDmaPrivateData__opcode")]
pub def o_dp_2 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :opcode]()
#[export("abi_offsetof__HeliosDmaPrivateData__flags")]
pub def o_dp_3 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :flags]()
#[export("abi_offsetof__HeliosDmaPrivateData__host_sem_id")]
pub def o_dp_4 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :host_sem_id]()
#[export("abi_offsetof__HeliosDmaPrivateData__target_val")]
pub def o_dp_5 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :target_val]()
#[export("abi_offsetof__HeliosDmaPrivateData__global_surf_id")]
pub def o_dp_6 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :global_surf_id]()
#[export("abi_offsetof__HeliosDmaPrivateData__sync_slot")]
pub def o_dp_7 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :sync_slot]()
#[export("abi_offsetof__HeliosDmaPrivateData__context_id")]
pub def o_dp_8 -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :context_id]()

# HeliosKmdEscapeHeader (24B fixed-width)
#[export("abi_sizeof__HeliosKmdEscapeHeader")]
pub def s_esc_hdr -> UInt64 = Mem.size_of[abi.HeliosKmdEscapeHeader]()
#[export("abi_alignof__HeliosKmdEscapeHeader")]
pub def a_esc_hdr -> UInt64 = Mem.align_of[abi.HeliosKmdEscapeHeader]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__magic")]
pub def o_eh_0 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :magic]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__version")]
pub def o_eh_1 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :version]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__opcode")]
pub def o_eh_2 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :opcode]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__payload_size")]
pub def o_eh_3 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :payload_size]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__status")]
pub def o_eh_4 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :status]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__flags")]
pub def o_eh_5 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :flags]()

# HeliosKmdEscapeMapShm (64B fixed-width)
#[export("abi_sizeof__HeliosKmdEscapeMapShm")]
pub def s_esc_map -> UInt64 = Mem.size_of[abi.HeliosKmdEscapeMapShm]()
#[export("abi_alignof__HeliosKmdEscapeMapShm")]
pub def a_esc_map -> UInt64 = Mem.align_of[abi.HeliosKmdEscapeMapShm]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__header")]
pub def o_em_0 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :header]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__offset_bytes")]
pub def o_em_1 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :offset_bytes]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__length_bytes")]
pub def o_em_2 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :length_bytes]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__mapped_user_va")]
pub def o_em_3 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :mapped_user_va]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__total_shm_size")]
pub def o_em_4 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :total_shm_size]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__map_flags")]
pub def o_em_5 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :map_flags]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__reserved")]
pub def o_em_6 -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :reserved]()

# DXGI_DDI_BASE_ARGS (16B x64 / 8B x86)
#[export("abi_sizeof__DXGI_DDI_BASE_ARGS")]
pub def s_dxgi_base -> UInt64 = Mem.size_of[abi.DXGI_DDI_BASE_ARGS]()
#[export("abi_alignof__DXGI_DDI_BASE_ARGS")]
pub def a_dxgi_base -> UInt64 = Mem.align_of[abi.DXGI_DDI_BASE_ARGS]()
#[export("abi_offsetof__DXGI_DDI_BASE_ARGS__pDXGIBaseCallbacks")]
pub def o_db_0 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_BASE_ARGS, :pDXGIBaseCallbacks]()
#[export("abi_offsetof__DXGI_DDI_BASE_ARGS__pDXGIDDIBaseFunctions6_1")]
pub def o_db_1 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_BASE_ARGS, :pDXGIDDIBaseFunctions6_1]()

# DXGI_DDI_ARG_PRESENT1 (80B x64 / 52B x86)
#[export("abi_sizeof__DXGI_DDI_ARG_PRESENT1")]
pub def s_dxgi_pres1 -> UInt64 = Mem.size_of[abi.DXGI_DDI_ARG_PRESENT1]()
#[export("abi_alignof__DXGI_DDI_ARG_PRESENT1")]
pub def a_dxgi_pres1 -> UInt64 = Mem.align_of[abi.DXGI_DDI_ARG_PRESENT1]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__hDevice")]
pub def o_dp1_0 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :hDevice]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__phSurfacesToPresent")]
pub def o_dp1_1 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :phSurfacesToPresent]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__SurfacesToPresent")]
pub def o_dp1_2 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :SurfacesToPresent]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__hDstResource")]
pub def o_dp1_3 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :hDstResource]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__DstSubResourceIndex")]
pub def o_dp1_4 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :DstSubResourceIndex]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__pDXGIContext")]
pub def o_dp1_5 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :pDXGIContext]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__Flags")]
pub def o_dp1_6 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :Flags]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__FlipInterval")]
pub def o_dp1_7 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :FlipInterval]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__Reserved")]
pub def o_dp1_8 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :Reserved]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__pDirtyRects")]
pub def o_dp1_9 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :pDirtyRects]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__DirtyRects")]
pub def o_dp1_10 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :DirtyRects]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__BackBufferMultiplicity")]
pub def o_dp1_11 -> UInt64 = Mem.offset_of[abi.DXGI_DDI_ARG_PRESENT1, :BackBufferMultiplicity]()
