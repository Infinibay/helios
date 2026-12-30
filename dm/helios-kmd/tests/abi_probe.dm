# Helios KMD — Layer B1 Windows x64 ABI Probe (`no_alloc`)
# Compiled for `--target x86_64-pc-windows-gnu -O2 --emit-llvm` so build.sh extracts exact
# Demantoid `Mem.size_of` / `Mem.align_of` / `Mem.offset_of` constants and diffs them against
# `helios/tests/abi_verify/extract_c_abi.py --arch x64 --diff-dm-json` with 0-byte tolerance!

module HeliosKmdAbiProbe
no_alloc

import wddm_abi as abi

# --- 1. HeliosUmdPrivateDriverData (64 B) ---
#[export("dm_sz__HeliosUmdPrivateDriverData")]
pub def sz_umd_priv -> UInt64 = Mem.size_of[abi.HeliosUmdPrivateDriverData]()
#[export("dm_al__HeliosUmdPrivateDriverData")]
pub def al_umd_priv -> UInt64 = Mem.align_of[abi.HeliosUmdPrivateDriverData]()
#[export("dm_off__HeliosUmdPrivateDriverData__magic")]
pub def off_umd_magic -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :magic]()
#[export("dm_off__HeliosUmdPrivateDriverData__version")]
pub def off_umd_version -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :version]()
#[export("dm_off__HeliosUmdPrivateDriverData__global_surf_id")]
pub def off_umd_gid -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id]()
#[export("dm_off__HeliosUmdPrivateDriverData__width")]
pub def off_umd_w -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :width]()
#[export("dm_off__HeliosUmdPrivateDriverData__height")]
pub def off_umd_h -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :height]()
#[export("dm_off__HeliosUmdPrivateDriverData__depth_or_layers")]
pub def off_umd_depth -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :depth_or_layers]()
#[export("dm_off__HeliosUmdPrivateDriverData__mip_levels")]
pub def off_umd_mips -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :mip_levels]()
#[export("dm_off__HeliosUmdPrivateDriverData__dxgi_format")]
pub def off_umd_dxgi -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :dxgi_format]()
#[export("dm_off__HeliosUmdPrivateDriverData__vk_format")]
pub def off_umd_vk -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :vk_format]()
#[export("dm_off__HeliosUmdPrivateDriverData__pitch")]
pub def off_umd_pitch -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :pitch]()
#[export("dm_off__HeliosUmdPrivateDriverData__sample_count")]
pub def off_umd_samples -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :sample_count]()
#[export("dm_off__HeliosUmdPrivateDriverData__flags")]
pub def off_umd_flags -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :flags]()
#[export("dm_off__HeliosUmdPrivateDriverData__usage_flags")]
pub def off_umd_usage -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :usage_flags]()
#[export("dm_off__HeliosUmdPrivateDriverData__allocation_size")]
pub def off_umd_asz -> UInt64 = Mem.offset_of[abi.HeliosUmdPrivateDriverData, :allocation_size]()

# --- 2. HeliosDmaPrivateData (48 B) ---
#[export("dm_sz__HeliosDmaPrivateData")]
pub def sz_dma_priv -> UInt64 = Mem.size_of[abi.HeliosDmaPrivateData]()
#[export("dm_al__HeliosDmaPrivateData")]
pub def al_dma_priv -> UInt64 = Mem.align_of[abi.HeliosDmaPrivateData]()
#[export("dm_off__HeliosDmaPrivateData__magic")]
pub def off_dma_magic -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :magic]()
#[export("dm_off__HeliosDmaPrivateData__version")]
pub def off_dma_ver -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :version]()
#[export("dm_off__HeliosDmaPrivateData__opcode")]
pub def off_dma_op -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :opcode]()
#[export("dm_off__HeliosDmaPrivateData__flags")]
pub def off_dma_flags -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :flags]()
#[export("dm_off__HeliosDmaPrivateData__host_sem_id")]
pub def off_dma_sem -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :host_sem_id]()
#[export("dm_off__HeliosDmaPrivateData__target_val")]
pub def off_dma_tval -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :target_val]()
#[export("dm_off__HeliosDmaPrivateData__global_surf_id")]
pub def off_dma_gid -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :global_surf_id]()
#[export("dm_off__HeliosDmaPrivateData__sync_slot")]
pub def off_dma_slot -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :sync_slot]()
#[export("dm_off__HeliosDmaPrivateData__context_id")]
pub def off_dma_ctx -> UInt64 = Mem.offset_of[abi.HeliosDmaPrivateData, :context_id]()

# --- 3. HeliosKmdEscapeHeader (24 B) ---
#[export("dm_sz__HeliosKmdEscapeHeader")]
pub def sz_esc_hdr -> UInt64 = Mem.size_of[abi.HeliosKmdEscapeHeader]()
#[export("dm_al__HeliosKmdEscapeHeader")]
pub def al_esc_hdr -> UInt64 = Mem.align_of[abi.HeliosKmdEscapeHeader]()
#[export("dm_off__HeliosKmdEscapeHeader__magic")]
pub def off_eh_magic -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :magic]()
#[export("dm_off__HeliosKmdEscapeHeader__version")]
pub def off_eh_ver -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :version]()
#[export("dm_off__HeliosKmdEscapeHeader__opcode")]
pub def off_eh_op -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :opcode]()
#[export("dm_off__HeliosKmdEscapeHeader__payload_size")]
pub def off_eh_psz -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :payload_size]()
#[export("dm_off__HeliosKmdEscapeHeader__status")]
pub def off_eh_st -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :status]()
#[export("dm_off__HeliosKmdEscapeHeader__flags")]
pub def off_eh_fl -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeHeader, :flags]()

# --- 4. HeliosKmdEscapeMapShm (64 B) ---
#[export("dm_sz__HeliosKmdEscapeMapShm")]
pub def sz_esc_map -> UInt64 = Mem.size_of[abi.HeliosKmdEscapeMapShm]()
#[export("dm_al__HeliosKmdEscapeMapShm")]
pub def al_esc_map -> UInt64 = Mem.align_of[abi.HeliosKmdEscapeMapShm]()
#[export("dm_off__HeliosKmdEscapeMapShm__header")]
pub def off_em_hdr -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :header]()
#[export("dm_off__HeliosKmdEscapeMapShm__offset_bytes")]
pub def off_em_off -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :offset_bytes]()
#[export("dm_off__HeliosKmdEscapeMapShm__length_bytes")]
pub def off_em_len -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :length_bytes]()
#[export("dm_off__HeliosKmdEscapeMapShm__mapped_user_va")]
pub def off_em_va -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :mapped_user_va]()
#[export("dm_off__HeliosKmdEscapeMapShm__total_shm_size")]
pub def off_em_tot -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :total_shm_size]()
#[export("dm_off__HeliosKmdEscapeMapShm__map_flags")]
pub def off_em_fl -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :map_flags]()
#[export("dm_off__HeliosKmdEscapeMapShm__reserved")]
pub def off_em_res -> UInt64 = Mem.offset_of[abi.HeliosKmdEscapeMapShm, :reserved]()

# --- 5. DXGK_CPUHOSTAPERTURE (16 B) ---
#[export("dm_sz__DXGK_CPUHOSTAPERTURE")]
pub def sz_cpu_ap -> UInt64 = Mem.size_of[abi.DXGK_CPUHOSTAPERTURE]()
#[export("dm_al__DXGK_CPUHOSTAPERTURE")]
pub def al_cpu_ap -> UInt64 = Mem.align_of[abi.DXGK_CPUHOSTAPERTURE]()
#[export("dm_off__DXGK_CPUHOSTAPERTURE__PhysicalAddress")]
pub def off_ca_pa -> UInt64 = Mem.offset_of[abi.DXGK_CPUHOSTAPERTURE, :PhysicalAddress]()
#[export("dm_off__DXGK_CPUHOSTAPERTURE__SizeInPages")]
pub def off_ca_sz -> UInt64 = Mem.offset_of[abi.DXGK_CPUHOSTAPERTURE, :SizeInPages]()

# --- 6. DXGK_SEGMENTDESCRIPTOR4 (96 B) ---
#[export("dm_sz__DXGK_SEGMENTDESCRIPTOR4")]
pub def sz_seg4 -> UInt64 = Mem.size_of[abi.DXGK_SEGMENTDESCRIPTOR4]()
#[export("dm_al__DXGK_SEGMENTDESCRIPTOR4")]
pub def al_seg4 -> UInt64 = Mem.align_of[abi.DXGK_SEGMENTDESCRIPTOR4]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__Flags")]
pub def off_s4_fl -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Flags]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__BaseAddress")]
pub def off_s4_ba -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :BaseAddress]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__Size")]
pub def off_s4_sz -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Size]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__CommitLimit")]
pub def off_s4_cl -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :CommitLimit]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__SystemMemoryEndAddress")]
pub def off_s4_sme -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :SystemMemoryEndAddress]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__CpuHostAperture")]
pub def off_s4_cha -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :CpuHostAperture]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__NumInvalidMemoryRanges")]
pub def off_s4_nimr -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :NumInvalidMemoryRanges]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__VprRangeStartOffset")]
pub def off_s4_vso -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :VprRangeStartOffset]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__VprRangeSize")]
pub def off_s4_vsz -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :VprRangeSize]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__VprAlignment")]
pub def off_s4_val -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :VprAlignment]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__NumVprSupported")]
pub def off_s4_nvpr -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :NumVprSupported]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__VprReserveSize")]
pub def off_s4_vres -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :VprReserveSize]()
#[export("dm_off__DXGK_SEGMENTDESCRIPTOR4__NumUEFIFrameBufferRanges")]
pub def off_s4_uefi -> UInt64 = Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :NumUEFIFrameBufferRanges]()

# --- 7. DXGK_GPUMMUCAPS (24 B) ---
#[export("dm_sz__DXGK_GPUMMUCAPS")]
pub def sz_mmu -> UInt64 = Mem.size_of[abi.DXGK_GPUMMUCAPS]()
#[export("dm_al__DXGK_GPUMMUCAPS")]
pub def al_mmu -> UInt64 = Mem.align_of[abi.DXGK_GPUMMUCAPS]()
#[export("dm_off__DXGK_GPUMMUCAPS__Value")]
pub def off_mmu_v -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :Value]()
#[export("dm_off__DXGK_GPUMMUCAPS__PageTableUpdateMode")]
pub def off_mmu_um -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :PageTableUpdateMode]()
#[export("dm_off__DXGK_GPUMMUCAPS__VirtualAddressBitCount")]
pub def off_mmu_va -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :VirtualAddressBitCount]()
#[export("dm_off__DXGK_GPUMMUCAPS__LeafPageTableSizeFor64KPagesInBytes")]
pub def off_mmu_lp -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :LeafPageTableSizeFor64KPagesInBytes]()
#[export("dm_off__DXGK_GPUMMUCAPS__PageTableLevelCount")]
pub def off_mmu_lc -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :PageTableLevelCount]()
#[export("dm_off__DXGK_GPUMMUCAPS__LegacyBehaviors")]
pub def off_mmu_lb -> UInt64 = Mem.offset_of[abi.DXGK_GPUMMUCAPS, :LegacyBehaviors]()

# --- 8. DXGKARG_SUBMITCOMMANDVIRTUAL (64 B) ---
#[export("dm_sz__DXGKARG_SUBMITCOMMANDVIRTUAL")]
pub def sz_scv -> UInt64 = Mem.size_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL]()
#[export("dm_al__DXGKARG_SUBMITCOMMANDVIRTUAL")]
pub def al_scv -> UInt64 = Mem.align_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__hContext")]
pub def off_scv_ctx -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :hContext]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__DmaBufferVirtualAddress")]
pub def off_scv_va -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :DmaBufferVirtualAddress]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__DmaBufferSize")]
pub def off_scv_sz -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :DmaBufferSize]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__pDmaBufferPrivateData")]
pub def off_scv_pd -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :pDmaBufferPrivateData]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__DmaBufferPrivateDataSize")]
pub def off_scv_pds -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :DmaBufferPrivateDataSize]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__DmaBufferUmdPrivateDataSize")]
pub def off_scv_upds -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :DmaBufferUmdPrivateDataSize]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__SubmissionFenceId")]
pub def off_scv_fid -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :SubmissionFenceId]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__VidPnSourceId")]
pub def off_scv_vid -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :VidPnSourceId]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__FlipInterval")]
pub def off_scv_fi -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :FlipInterval]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__Flags")]
pub def off_scv_fl -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :Flags]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__EngineOrdinal")]
pub def off_scv_eo -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :EngineOrdinal]()
#[export("dm_off__DXGKARG_SUBMITCOMMANDVIRTUAL__NodeOrdinal")]
pub def off_scv_no -> UInt64 = Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :NodeOrdinal]()

# --- 9. DXGKARG_SIGNALMONITOREDFENCE (80 B) ---
#[export("dm_sz__DXGKARG_SIGNALMONITOREDFENCE")]
pub def sz_smf -> UInt64 = Mem.size_of[abi.DXGKARG_SIGNALMONITOREDFENCE]()
#[export("dm_al__DXGKARG_SIGNALMONITOREDFENCE")]
pub def al_smf -> UInt64 = Mem.align_of[abi.DXGKARG_SIGNALMONITOREDFENCE]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__KernelSubmissionType")]
pub def off_smf_kst -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :KernelSubmissionType]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__pDmaBuffer")]
pub def off_smf_db -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :pDmaBuffer]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__DmaBufferGpuVirtualAddress")]
pub def off_smf_va -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :DmaBufferGpuVirtualAddress]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__DmaSize")]
pub def off_smf_sz -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :DmaSize]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__pDmaBufferPrivateData")]
pub def off_smf_pd -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :pDmaBufferPrivateData]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__DmaBufferPrivateDataSize")]
pub def off_smf_pds -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :DmaBufferPrivateDataSize]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__MultipassOffset")]
pub def off_smf_mo -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MultipassOffset]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__MonitoredFenceGpuVa")]
pub def off_smf_fgva -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceGpuVa]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__MonitoredFenceValue")]
pub def off_smf_fval -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceValue]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__MonitoredFenceCpuVa")]
pub def off_smf_fcva -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceCpuVa]()
#[export("dm_off__DXGKARG_SIGNALMONITOREDFENCE__hHwQueue")]
pub def off_smf_hq -> UInt64 = Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :hHwQueue]()
