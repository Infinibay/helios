# Helios UMD11 — Layer B1 Cross-ABI Layout Probe (`no_alloc`, compiled for Windows x64 & x86)
# Owns:    Compile-time folded Mem.size_of / Mem.align_of / Mem.offset_of exports for
#          extract_c_abi.py --diff-dm-json (0-byte drift verification against wddm_ddi_ref.h!)

module HeliosUmd11AbiProbe
no_alloc

import ddi_abi as u_ddi

# 1. HeliosUmdPrivateDriverData (64B, align 8, x86 == x64)
#[export("abi_sizeof__HeliosUmdPrivateDriverData")]
pub def sz_umd_priv -> UInt64 = Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]()
#[export("abi_alignof__HeliosUmdPrivateDriverData")]
pub def al_umd_priv -> UInt64 = Mem.align_of[u_ddi.HeliosUmdPrivateDriverData]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__magic")]
pub def off_umd_priv_magic -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :magic]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__version")]
pub def off_umd_priv_version -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :version]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__global_surf_id")]
pub def off_umd_priv_gid -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :global_surf_id]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__width")]
pub def off_umd_priv_w -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :width]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__height")]
pub def off_umd_priv_h -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :height]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__depth_or_layers")]
pub def off_umd_priv_d -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :depth_or_layers]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__mip_levels")]
pub def off_umd_priv_m -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :mip_levels]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__dxgi_format")]
pub def off_umd_priv_df -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :dxgi_format]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__vk_format")]
pub def off_umd_priv_vf -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :vk_format]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__pitch")]
pub def off_umd_priv_p -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :pitch]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__sample_count")]
pub def off_umd_priv_sc -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :sample_count]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__flags")]
pub def off_umd_priv_fl -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :flags]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__usage_flags")]
pub def off_umd_priv_uf -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :usage_flags]()
#[export("abi_offsetof__HeliosUmdPrivateDriverData__allocation_size")]
pub def off_umd_priv_as -> UInt64 = Mem.offset_of[u_ddi.HeliosUmdPrivateDriverData, :allocation_size]()

# 2. HeliosDmaPrivateData (48B, align 8, x86 == x64)
#[export("abi_sizeof__HeliosDmaPrivateData")]
pub def sz_dma_priv -> UInt64 = Mem.size_of[u_ddi.HeliosDmaPrivateData]()
#[export("abi_alignof__HeliosDmaPrivateData")]
pub def al_dma_priv -> UInt64 = Mem.align_of[u_ddi.HeliosDmaPrivateData]()
#[export("abi_offsetof__HeliosDmaPrivateData__magic")]
pub def off_dma_magic -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :magic]()
#[export("abi_offsetof__HeliosDmaPrivateData__version")]
pub def off_dma_version -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :version]()
#[export("abi_offsetof__HeliosDmaPrivateData__opcode")]
pub def off_dma_opcode -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :opcode]()
#[export("abi_offsetof__HeliosDmaPrivateData__flags")]
pub def off_dma_flags -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :flags]()
#[export("abi_offsetof__HeliosDmaPrivateData__host_sem_id")]
pub def off_dma_sem -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :host_sem_id]()
#[export("abi_offsetof__HeliosDmaPrivateData__target_val")]
pub def off_dma_tval -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :target_val]()
#[export("abi_offsetof__HeliosDmaPrivateData__global_surf_id")]
pub def off_dma_gid -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :global_surf_id]()
#[export("abi_offsetof__HeliosDmaPrivateData__sync_slot")]
pub def off_dma_slot -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :sync_slot]()
#[export("abi_offsetof__HeliosDmaPrivateData__context_id")]
pub def off_dma_ctx -> UInt64 = Mem.offset_of[u_ddi.HeliosDmaPrivateData, :context_id]()

# 3. HeliosKmdEscapeHeader (24B, align 4, x86 == x64)
#[export("abi_sizeof__HeliosKmdEscapeHeader")]
pub def sz_esc_hdr -> UInt64 = Mem.size_of[u_ddi.HeliosKmdEscapeHeader]()
#[export("abi_alignof__HeliosKmdEscapeHeader")]
pub def al_esc_hdr -> UInt64 = Mem.align_of[u_ddi.HeliosKmdEscapeHeader]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__magic")]
pub def off_eh_magic -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :magic]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__version")]
pub def off_eh_ver -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :version]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__opcode")]
pub def off_eh_op -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :opcode]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__payload_size")]
pub def off_eh_ps -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :payload_size]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__status")]
pub def off_eh_st -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :status]()
#[export("abi_offsetof__HeliosKmdEscapeHeader__flags")]
pub def off_eh_fl -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeHeader, :flags]()

# 4. HeliosKmdEscapeMapShm (64B, align 8, x86 == x64)
#[export("abi_sizeof__HeliosKmdEscapeMapShm")]
pub def sz_esc_map -> UInt64 = Mem.size_of[u_ddi.HeliosKmdEscapeMapShm]()
#[export("abi_alignof__HeliosKmdEscapeMapShm")]
pub def al_esc_map -> UInt64 = Mem.align_of[u_ddi.HeliosKmdEscapeMapShm]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__header")]
pub def off_em_hdr -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :header]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__offset_bytes")]
pub def off_em_off -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :offset_bytes]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__length_bytes")]
pub def off_em_len -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :length_bytes]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__mapped_user_va")]
pub def off_em_va -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :mapped_user_va]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__total_shm_size")]
pub def off_em_tot -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :total_shm_size]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__map_flags")]
pub def off_em_fl -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :map_flags]()
#[export("abi_offsetof__HeliosKmdEscapeMapShm__reserved")]
pub def off_em_res -> UInt64 = Mem.offset_of[u_ddi.HeliosKmdEscapeMapShm, :reserved]()

# 5. D3D10DDIARG_OPENADAPTER
#[export("abi_sizeof__D3D10DDIARG_OPENADAPTER")]
pub def sz_oa -> UInt64 = Mem.size_of[u_ddi.D3d10DdiArgOpenAdapter]()
#[export("abi_alignof__D3D10DDIARG_OPENADAPTER")]
pub def al_oa -> UInt64 = Mem.align_of[u_ddi.D3d10DdiArgOpenAdapter]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__hRTAdapter")]
pub def off_oa_rt -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :hRTAdapter]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__hAdapter")]
pub def off_oa_adp -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :hAdapter]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__Interface")]
pub def off_oa_if -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :Interface]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__Version")]
pub def off_oa_ver -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :Version]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__pAdapterCallbacks")]
pub def off_oa_cb -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :pAdapterCallbacks]()
#[export("abi_offsetof__D3D10DDIARG_OPENADAPTER__pAdapterFuncs_2")]
pub def off_oa_f2 -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :pAdapterFuncs_2]()

# 6. DXGI_DDI_BASE_ARGS
#[export("abi_sizeof__DXGI_DDI_BASE_ARGS")]
pub def sz_dxgi_ba -> UInt64 = Mem.size_of[u_ddi.DxgiDdiBaseArgs]()
#[export("abi_alignof__DXGI_DDI_BASE_ARGS")]
pub def al_dxgi_ba -> UInt64 = Mem.align_of[u_ddi.DxgiDdiBaseArgs]()
#[export("abi_offsetof__DXGI_DDI_BASE_ARGS__pDXGIBaseCallbacks")]
pub def off_dxgi_cb -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiBaseArgs, :pDXGIBaseCallbacks]()
#[export("abi_offsetof__DXGI_DDI_BASE_ARGS__pDXGIDDIBaseFunctions")]
pub def off_dxgi_fn -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiBaseArgs, :pDXGIDDIBaseFunctions]()

# 7. D3D10DDIARG_CREATEDEVICE
#[export("abi_sizeof__D3D10DDIARG_CREATEDEVICE")]
pub def sz_cd -> UInt64 = Mem.size_of[u_ddi.D3d10DdiArgCreateDevice]()
#[export("abi_alignof__D3D10DDIARG_CREATEDEVICE")]
pub def al_cd -> UInt64 = Mem.align_of[u_ddi.D3d10DdiArgCreateDevice]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__hRTDevice")]
pub def off_cd_rt -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :hRTDevice]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__Interface")]
pub def off_cd_if -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :Interface]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__Version")]
pub def off_cd_ver -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :Version]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__pKTCallbacks")]
pub def off_cd_kt -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :pKTCallbacks]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__p11_1DeviceFuncs")]
pub def off_cd_df -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :p11_1DeviceFuncs]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__hDrvDevice")]
pub def off_cd_drv -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :hDrvDevice]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__DXGIBaseDDI")]
pub def off_cd_dxgi -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :DXGIBaseDDI]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__hRTCoreLayer")]
pub def off_cd_cl -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :hRTCoreLayer]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__pUMCallbacks")]
pub def off_cd_um -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :pUMCallbacks]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__Flags")]
pub def off_cd_fl -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :Flags]()
#[export("abi_offsetof__D3D10DDIARG_CREATEDEVICE__ppfnRetrieveSubObject")]
pub def off_cd_sub -> UInt64 = Mem.offset_of[u_ddi.D3d10DdiArgCreateDevice, :ppfnRetrieveSubObject]()

# 8. D3D11DDIARG_CREATERESOURCE
#[export("abi_sizeof__D3D11DDIARG_CREATERESOURCE")]
pub def sz_cr -> UInt64 = Mem.size_of[u_ddi.D3d11DdiArgCreateResource]()
#[export("abi_alignof__D3D11DDIARG_CREATERESOURCE")]
pub def al_cr -> UInt64 = Mem.align_of[u_ddi.D3d11DdiArgCreateResource]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__pMipInfoList")]
pub def off_cr_mip -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pMipInfoList]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__pInitialDataUP")]
pub def off_cr_init -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pInitialDataUP]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__ResourceDimension")]
pub def off_cr_dim -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ResourceDimension]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__Usage")]
pub def off_cr_usg -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :Usage]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__BindFlags")]
pub def off_cr_bf -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :BindFlags]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__MapFlags")]
pub def off_cr_mf -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MapFlags]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__MiscFlags")]
pub def off_cr_misc -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MiscFlags]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__Format")]
pub def off_cr_fmt -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :Format]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__SampleDesc")]
pub def off_cr_sd -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :SampleDesc]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__MipLevels")]
pub def off_cr_ml -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MipLevels]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__ArraySize")]
pub def off_cr_as -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ArraySize]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__pPrimaryDesc")]
pub def off_cr_pd -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pPrimaryDesc]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__ByteStride")]
pub def off_cr_bs -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ByteStride]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__DecoderBufferType")]
pub def off_cr_dbt -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :DecoderBufferType]()
#[export("abi_offsetof__D3D11DDIARG_CREATERESOURCE__TextureLayout")]
pub def off_cr_tl -> UInt64 = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :TextureLayout]()

# 9. DXGI_DDI_ARG_PRESENT1
#[export("abi_sizeof__DXGI_DDI_ARG_PRESENT1")]
pub def sz_p1 -> UInt64 = Mem.size_of[u_ddi.DxgiDdiArgPresent1]()
#[export("abi_alignof__DXGI_DDI_ARG_PRESENT1")]
pub def al_p1 -> UInt64 = Mem.align_of[u_ddi.DxgiDdiArgPresent1]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__hDevice")]
pub def off_p1_dev -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :hDevice]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__phSurfacesToPresent")]
pub def off_p1_ph -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :phSurfacesToPresent]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__SurfacesToPresent")]
pub def off_p1_cnt -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :SurfacesToPresent]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__hDstResource")]
pub def off_p1_dst -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :hDstResource]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__DstSubResourceIndex")]
pub def off_p1_sub -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :DstSubResourceIndex]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__pDXGIContext")]
pub def off_p1_ctx -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :pDXGIContext]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__Flags")]
pub def off_p1_fl -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :Flags]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__FlipInterval")]
pub def off_p1_fi -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :FlipInterval]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__Reserved")]
pub def off_p1_res -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :Reserved]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__pDirtyRects")]
pub def off_p1_pdr -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :pDirtyRects]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__DirtyRects")]
pub def off_p1_dr -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :DirtyRects]()
#[export("abi_offsetof__DXGI_DDI_ARG_PRESENT1__BackBufferMultiplicity")]
pub def off_p1_bbm -> UInt64 = Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :BackBufferMultiplicity]()
