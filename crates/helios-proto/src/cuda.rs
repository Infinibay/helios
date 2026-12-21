//! Unified CUDA Driver API binary RPC codec (`0x0A01..=0x0A1B`, Specs 02 & 05).
//!
//! Shares the exact same `helios-shm` transport, `HeliosPacketHeader`, and `HeliosVramLedger`
//! on `helios-host` (dynamically `dlopen`ing `libcuda.so.1` only when NVIDIA is present).

use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::opcodes::*;

pub const CUDA_SUCCESS: u32 = 0;
pub const CUDA_ERROR_INVALID_VALUE: u32 = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: u32 = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: u32 = 3;
pub const CUDA_ERROR_NO_DEVICE: u32 = 100;
pub const CUDA_ERROR_INVALID_HANDLE: u32 = 400;
pub const CUDA_ERROR_NOT_FOUND: u32 = 500;
pub const CUDA_ERROR_NOT_READY: u32 = 600;
pub const CUDA_ERROR_NOT_SUPPORTED: u32 = 801;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaRpcReq {
    Init {
        flags: u32,
    },
    DeviceGetCount,
    DeviceGetName {
        ordinal: i32,
    },
    DeviceTotalMem {
        ordinal: i32,
    },
    DeviceGetAttribute {
        ordinal: i32,
        attribute: i32,
    },
    CtxCreate {
        ordinal: i32,
        flags: u32,
    },
    CtxDestroy {
        ctx_id: u64,
    },
    CtxSynchronize {
        ctx_id: u64,
    },
    MemAlloc {
        ctx_id: u64,
        byte_size: u64,
    },
    MemFree {
        ctx_id: u64,
        dptr: u64,
    },
    MemcpyHtoD {
        ctx_id: u64,
        dst_dptr: u64,
        data: Vec<u8>,
    },
    MemcpyDtoH {
        ctx_id: u64,
        src_dptr: u64,
        byte_size: u64,
    },
    MemcpyDtoD {
        ctx_id: u64,
        dst_dptr: u64,
        src_dptr: u64,
        byte_size: u64,
    },
    MemsetD8 {
        ctx_id: u64,
        dst_dptr: u64,
        value: u8,
        count: u64,
    },
    MemsetD32 {
        ctx_id: u64,
        dst_dptr: u64,
        value: u32,
        count: u64,
    },
    ModuleLoadData {
        ctx_id: u64,
        image: Vec<u8>,
    },
    ModuleUnload {
        ctx_id: u64,
        module_id: u64,
    },
    ModuleGetFunction {
        ctx_id: u64,
        module_id: u64,
        name: String,
    },
    LaunchKernel {
        ctx_id: u64,
        func_id: u64,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem_bytes: u32,
        stream_id: u64,
        /// Packed kernel arguments (each entry is raw little-endian parameter bytes).
        params: Vec<Vec<u8>>,
        /// Optional packed parameter buffer (`CU_LAUNCH_PARAM_BUFFER_POINTER`).
        extra_buffer: Vec<u8>,
    },
    StreamCreate {
        ctx_id: u64,
        flags: u32,
    },
    StreamDestroy {
        ctx_id: u64,
        stream_id: u64,
    },
    StreamSynchronize {
        ctx_id: u64,
        stream_id: u64,
    },
    EventCreate {
        ctx_id: u64,
        flags: u32,
    },
    EventDestroy {
        ctx_id: u64,
        event_id: u64,
    },
    EventRecord {
        ctx_id: u64,
        event_id: u64,
        stream_id: u64,
    },
    EventSynchronize {
        ctx_id: u64,
        event_id: u64,
    },
    MemGetInfo {
        ctx_id: u64,
    },
    DeviceGetUuid {
        ordinal: i32,
    },
    DeviceGetPciBusId {
        ordinal: i32,
    },
    StreamWaitEvent {
        ctx_id: u64,
        stream_id: u64,
        event_id: u64,
        flags: u32,
    },
    StreamQuery {
        ctx_id: u64,
        stream_id: u64,
    },
    EventQuery {
        ctx_id: u64,
        event_id: u64,
    },
    EventElapsedTime {
        ctx_id: u64,
        start_event_id: u64,
        end_event_id: u64,
    },
    CtxGetLimit {
        ctx_id: u64,
        limit: u32,
    },
    CtxSetLimit {
        ctx_id: u64,
        limit: u32,
        value: u64,
    },
    CtxGetStreamPriorityRange {
        ctx_id: u64,
    },
    MemcpyHtoDAsync {
        ctx_id: u64,
        dst_dptr: u64,
        stream_id: u64,
        data: Vec<u8>,
    },
    MemcpyDtoHAsync {
        ctx_id: u64,
        src_dptr: u64,
        stream_id: u64,
        byte_size: u64,
    },
    MemcpyDtoDAsync {
        ctx_id: u64,
        dst_dptr: u64,
        src_dptr: u64,
        stream_id: u64,
        byte_size: u64,
    },
    FuncGetParamInfo {
        ctx_id: u64,
        func_id: u64,
    },
}

impl CudaRpcReq {
    pub const fn opcode(&self) -> u16 {
        match self {
            Self::Init { .. } => OP_CUDA_INIT,
            Self::DeviceGetCount => OP_CUDA_DEVICE_GET_COUNT,
            Self::DeviceGetName { .. } => OP_CUDA_DEVICE_GET_NAME,
            Self::DeviceTotalMem { .. } => OP_CUDA_DEVICE_TOTAL_MEM,
            Self::DeviceGetAttribute { .. } => OP_CUDA_DEVICE_GET_ATTRIBUTE,
            Self::CtxCreate { .. } => OP_CUDA_CTX_CREATE,
            Self::CtxDestroy { .. } => OP_CUDA_CTX_DESTROY,
            Self::CtxSynchronize { .. } => OP_CUDA_CTX_SYNCHRONIZE,
            Self::MemAlloc { .. } => OP_CUDA_MEM_ALLOC,
            Self::MemFree { .. } => OP_CUDA_MEM_FREE,
            Self::MemcpyHtoD { .. } => OP_CUDA_MEMCPY_HTOD,
            Self::MemcpyDtoH { .. } => OP_CUDA_MEMCPY_DTOH,
            Self::MemcpyDtoD { .. } => OP_CUDA_MEMCPY_DTOD,
            Self::MemsetD8 { .. } => OP_CUDA_MEMSET_D8,
            Self::MemsetD32 { .. } => OP_CUDA_MEMSET_D32,
            Self::ModuleLoadData { .. } => OP_CUDA_MODULE_LOAD_DATA,
            Self::ModuleUnload { .. } => OP_CUDA_MODULE_UNLOAD,
            Self::ModuleGetFunction { .. } => OP_CUDA_MODULE_GET_FUNCTION,
            Self::LaunchKernel { .. } => OP_CUDA_LAUNCH_KERNEL,
            Self::StreamCreate { .. } => OP_CUDA_STREAM_CREATE,
            Self::StreamDestroy { .. } => OP_CUDA_STREAM_DESTROY,
            Self::StreamSynchronize { .. } => OP_CUDA_STREAM_SYNCHRONIZE,
            Self::EventCreate { .. } => OP_CUDA_EVENT_CREATE,
            Self::EventDestroy { .. } => OP_CUDA_EVENT_DESTROY,
            Self::EventRecord { .. } => OP_CUDA_EVENT_RECORD,
            Self::EventSynchronize { .. } => OP_CUDA_EVENT_SYNCHRONIZE,
            Self::MemGetInfo { .. } => OP_CUDA_MEM_GET_INFO,
            Self::DeviceGetUuid { .. } => OP_CUDA_DEVICE_GET_UUID,
            Self::DeviceGetPciBusId { .. } => OP_CUDA_DEVICE_GET_PCI_BUS_ID,
            Self::StreamWaitEvent { .. } => OP_CUDA_STREAM_WAIT_EVENT,
            Self::StreamQuery { .. } => OP_CUDA_STREAM_QUERY,
            Self::EventQuery { .. } => OP_CUDA_EVENT_QUERY,
            Self::EventElapsedTime { .. } => OP_CUDA_EVENT_ELAPSED_TIME,
            Self::CtxGetLimit { .. } => OP_CUDA_CTX_GET_LIMIT,
            Self::CtxSetLimit { .. } => OP_CUDA_CTX_SET_LIMIT,
            Self::CtxGetStreamPriorityRange { .. } => OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE,
            Self::MemcpyHtoDAsync { .. } => OP_CUDA_MEMCPY_HTOD_ASYNC,
            Self::MemcpyDtoHAsync { .. } => OP_CUDA_MEMCPY_DTOH_ASYNC,
            Self::MemcpyDtoDAsync { .. } => OP_CUDA_MEMCPY_DTOD_ASYNC,
            Self::FuncGetParamInfo { .. } => OP_CUDA_FUNC_GET_PARAM_INFO,
        }
    }

    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        match self {
            Self::Init { flags } => w.write_u32(*flags),
            Self::DeviceGetCount => {}
            Self::DeviceGetName { ordinal } | Self::DeviceTotalMem { ordinal } => {
                w.write_i32(*ordinal);
            }
            Self::DeviceGetAttribute { ordinal, attribute } => {
                w.write_i32(*ordinal);
                w.write_i32(*attribute);
            }
            Self::CtxCreate { ordinal, flags } => {
                w.write_i32(*ordinal);
                w.write_u32(*flags);
            }
            Self::CtxDestroy { ctx_id }
            | Self::CtxSynchronize { ctx_id }
            | Self::MemGetInfo { ctx_id } => {
                w.write_u64(*ctx_id);
            }
            Self::MemAlloc { ctx_id, byte_size } => {
                w.write_u64(*ctx_id);
                w.write_u64(*byte_size);
            }
            Self::MemFree { ctx_id, dptr } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dptr);
            }
            Self::MemcpyHtoD {
                ctx_id,
                dst_dptr,
                data,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_bytes(data)?;
            }
            Self::MemcpyDtoH {
                ctx_id,
                src_dptr,
                byte_size,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*src_dptr);
                w.write_u64(*byte_size);
            }
            Self::MemcpyDtoD {
                ctx_id,
                dst_dptr,
                src_dptr,
                byte_size,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_u64(*src_dptr);
                w.write_u64(*byte_size);
            }
            Self::MemsetD8 {
                ctx_id,
                dst_dptr,
                value,
                count,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_u8(*value);
                w.write_u64(*count);
            }
            Self::MemsetD32 {
                ctx_id,
                dst_dptr,
                value,
                count,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_u32(*value);
                w.write_u64(*count);
            }
            Self::ModuleLoadData { ctx_id, image } => {
                w.write_u64(*ctx_id);
                w.write_bytes(image)?;
            }
            Self::ModuleUnload { ctx_id, module_id } => {
                w.write_u64(*ctx_id);
                w.write_u64(*module_id);
            }
            Self::ModuleGetFunction {
                ctx_id,
                module_id,
                name,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*module_id);
                w.write_str(name)?;
            }
            Self::LaunchKernel {
                ctx_id,
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                stream_id,
                params,
                extra_buffer,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*func_id);
                for d in grid_dim {
                    w.write_u32(*d);
                }
                for d in block_dim {
                    w.write_u32(*d);
                }
                w.write_u32(*shared_mem_bytes);
                w.write_u64(*stream_id);
                w.write_slice_with(params, |w, p| w.write_bytes(p))?;
                w.write_bytes(extra_buffer)?;
            }
            Self::StreamCreate { ctx_id, flags } | Self::EventCreate { ctx_id, flags } => {
                w.write_u64(*ctx_id);
                w.write_u32(*flags);
            }
            Self::StreamDestroy { ctx_id, stream_id }
            | Self::StreamSynchronize { ctx_id, stream_id }
            | Self::StreamQuery { ctx_id, stream_id } => {
                w.write_u64(*ctx_id);
                w.write_u64(*stream_id);
            }
            Self::EventDestroy { ctx_id, event_id }
            | Self::EventSynchronize { ctx_id, event_id }
            | Self::EventQuery { ctx_id, event_id } => {
                w.write_u64(*ctx_id);
                w.write_u64(*event_id);
            }
            Self::EventRecord {
                ctx_id,
                event_id,
                stream_id,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*event_id);
                w.write_u64(*stream_id);
            }
            Self::DeviceGetUuid { ordinal } | Self::DeviceGetPciBusId { ordinal } => {
                w.write_i32(*ordinal);
            }
            Self::StreamWaitEvent {
                ctx_id,
                stream_id,
                event_id,
                flags,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*stream_id);
                w.write_u64(*event_id);
                w.write_u32(*flags);
            }
            Self::EventElapsedTime {
                ctx_id,
                start_event_id,
                end_event_id,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*start_event_id);
                w.write_u64(*end_event_id);
            }
            Self::CtxGetLimit { ctx_id, limit } => {
                w.write_u64(*ctx_id);
                w.write_u32(*limit);
            }
            Self::CtxSetLimit {
                ctx_id,
                limit,
                value,
            } => {
                w.write_u64(*ctx_id);
                w.write_u32(*limit);
                w.write_u64(*value);
            }
            Self::CtxGetStreamPriorityRange { ctx_id } => {
                w.write_u64(*ctx_id);
            }
            Self::MemcpyHtoDAsync {
                ctx_id,
                dst_dptr,
                stream_id,
                data,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_u64(*stream_id);
                w.write_bytes(data)?;
            }
            Self::MemcpyDtoHAsync {
                ctx_id,
                src_dptr,
                stream_id,
                byte_size,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*src_dptr);
                w.write_u64(*stream_id);
                w.write_u64(*byte_size);
            }
            Self::MemcpyDtoDAsync {
                ctx_id,
                dst_dptr,
                src_dptr,
                stream_id,
                byte_size,
            } => {
                w.write_u64(*ctx_id);
                w.write_u64(*dst_dptr);
                w.write_u64(*src_dptr);
                w.write_u64(*stream_id);
                w.write_u64(*byte_size);
            }
            Self::FuncGetParamInfo { ctx_id, func_id } => {
                w.write_u64(*ctx_id);
                w.write_u64(*func_id);
            }
        }
        Ok(())
    }

    pub fn decode(opcode: u16, r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(match opcode {
            OP_CUDA_INIT => Self::Init {
                flags: r.read_u32()?,
            },
            OP_CUDA_DEVICE_GET_COUNT => Self::DeviceGetCount,
            OP_CUDA_DEVICE_GET_NAME => Self::DeviceGetName {
                ordinal: r.read_i32()?,
            },
            OP_CUDA_DEVICE_TOTAL_MEM => Self::DeviceTotalMem {
                ordinal: r.read_i32()?,
            },
            OP_CUDA_DEVICE_GET_ATTRIBUTE => Self::DeviceGetAttribute {
                ordinal: r.read_i32()?,
                attribute: r.read_i32()?,
            },
            OP_CUDA_CTX_CREATE => Self::CtxCreate {
                ordinal: r.read_i32()?,
                flags: r.read_u32()?,
            },
            OP_CUDA_CTX_DESTROY => Self::CtxDestroy {
                ctx_id: r.read_u64()?,
            },
            OP_CUDA_CTX_SYNCHRONIZE => Self::CtxSynchronize {
                ctx_id: r.read_u64()?,
            },
            OP_CUDA_MEM_ALLOC => Self::MemAlloc {
                ctx_id: r.read_u64()?,
                byte_size: r.read_u64()?,
            },
            OP_CUDA_MEM_FREE => Self::MemFree {
                ctx_id: r.read_u64()?,
                dptr: r.read_u64()?,
            },
            OP_CUDA_MEMCPY_HTOD => Self::MemcpyHtoD {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                data: r.read_bytes()?.to_vec(),
            },
            OP_CUDA_MEMCPY_DTOH => Self::MemcpyDtoH {
                ctx_id: r.read_u64()?,
                src_dptr: r.read_u64()?,
                byte_size: r.read_u64()?,
            },
            OP_CUDA_MEMCPY_DTOD => Self::MemcpyDtoD {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                src_dptr: r.read_u64()?,
                byte_size: r.read_u64()?,
            },
            OP_CUDA_MEMSET_D8 => Self::MemsetD8 {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                value: r.read_u8()?,
                count: r.read_u64()?,
            },
            OP_CUDA_MEMSET_D32 => Self::MemsetD32 {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                value: r.read_u32()?,
                count: r.read_u64()?,
            },
            OP_CUDA_MODULE_LOAD_DATA => Self::ModuleLoadData {
                ctx_id: r.read_u64()?,
                image: r.read_bytes()?.to_vec(),
            },
            OP_CUDA_MODULE_UNLOAD => Self::ModuleUnload {
                ctx_id: r.read_u64()?,
                module_id: r.read_u64()?,
            },
            OP_CUDA_MODULE_GET_FUNCTION => Self::ModuleGetFunction {
                ctx_id: r.read_u64()?,
                module_id: r.read_u64()?,
                name: r.read_str_capped(512)?.to_owned(),
            },
            OP_CUDA_LAUNCH_KERNEL => Self::LaunchKernel {
                ctx_id: r.read_u64()?,
                func_id: r.read_u64()?,
                grid_dim: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
                block_dim: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
                shared_mem_bytes: r.read_u32()?,
                stream_id: r.read_u64()?,
                params: r.read_vec_capped(MAX_CODEC_ARRAY_LEN.min(256), |r| {
                    Ok(r.read_bytes_capped(4096)?.to_vec())
                })?,
                extra_buffer: r.read_bytes_capped(65_536)?.to_vec(),
            },
            OP_CUDA_STREAM_CREATE => Self::StreamCreate {
                ctx_id: r.read_u64()?,
                flags: r.read_u32()?,
            },
            OP_CUDA_STREAM_DESTROY => Self::StreamDestroy {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            },
            OP_CUDA_STREAM_SYNCHRONIZE => Self::StreamSynchronize {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            },
            OP_CUDA_EVENT_CREATE => Self::EventCreate {
                ctx_id: r.read_u64()?,
                flags: r.read_u32()?,
            },
            OP_CUDA_EVENT_DESTROY => Self::EventDestroy {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
            },
            OP_CUDA_EVENT_RECORD => Self::EventRecord {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            },
            OP_CUDA_EVENT_SYNCHRONIZE => Self::EventSynchronize {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
            },
            OP_CUDA_MEM_GET_INFO => Self::MemGetInfo {
                ctx_id: r.read_u64()?,
            },
            OP_CUDA_DEVICE_GET_UUID => Self::DeviceGetUuid {
                ordinal: r.read_i32()?,
            },
            OP_CUDA_DEVICE_GET_PCI_BUS_ID => Self::DeviceGetPciBusId {
                ordinal: r.read_i32()?,
            },
            OP_CUDA_STREAM_WAIT_EVENT => Self::StreamWaitEvent {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
                event_id: r.read_u64()?,
                flags: r.read_u32()?,
            },
            OP_CUDA_STREAM_QUERY => Self::StreamQuery {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            },
            OP_CUDA_EVENT_QUERY => Self::EventQuery {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
            },
            OP_CUDA_EVENT_ELAPSED_TIME => Self::EventElapsedTime {
                ctx_id: r.read_u64()?,
                start_event_id: r.read_u64()?,
                end_event_id: r.read_u64()?,
            },
            OP_CUDA_CTX_GET_LIMIT => Self::CtxGetLimit {
                ctx_id: r.read_u64()?,
                limit: r.read_u32()?,
            },
            OP_CUDA_CTX_SET_LIMIT => Self::CtxSetLimit {
                ctx_id: r.read_u64()?,
                limit: r.read_u32()?,
                value: r.read_u64()?,
            },
            OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE => Self::CtxGetStreamPriorityRange {
                ctx_id: r.read_u64()?,
            },
            OP_CUDA_MEMCPY_HTOD_ASYNC => Self::MemcpyHtoDAsync {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                stream_id: r.read_u64()?,
                data: r.read_bytes()?.to_vec(),
            },
            OP_CUDA_MEMCPY_DTOH_ASYNC => Self::MemcpyDtoHAsync {
                ctx_id: r.read_u64()?,
                src_dptr: r.read_u64()?,
                stream_id: r.read_u64()?,
                byte_size: r.read_u64()?,
            },
            OP_CUDA_MEMCPY_DTOD_ASYNC => Self::MemcpyDtoDAsync {
                ctx_id: r.read_u64()?,
                dst_dptr: r.read_u64()?,
                src_dptr: r.read_u64()?,
                stream_id: r.read_u64()?,
                byte_size: r.read_u64()?,
            },
            OP_CUDA_FUNC_GET_PARAM_INFO => Self::FuncGetParamInfo {
                ctx_id: r.read_u64()?,
                func_id: r.read_u64()?,
            },
            other => {
                return Err(ProtoError::InvalidEnumValue {
                    field: "CudaOpcode",
                    value: other as u64,
                });
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CudaRpcResp {
    Status {
        cu_result: u32,
    },
    I32 {
        cu_result: u32,
        value: i32,
    },
    U64 {
        cu_result: u32,
        value: u64,
    },
    MemInfo {
        cu_result: u32,
        free_bytes: u64,
        total_bytes: u64,
    },
    Name {
        cu_result: u32,
        name: String,
    },
    Data {
        cu_result: u32,
        data: Vec<u8>,
    },
    F32 {
        cu_result: u32,
        value: f32,
    },
    I32Pair {
        cu_result: u32,
        a: i32,
        b: i32,
    },
    ParamInfo {
        cu_result: u32,
        offsets: Vec<u32>,
        sizes: Vec<u32>,
    },
}

impl CudaRpcResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        match self {
            Self::Status { cu_result } => {
                w.write_u8(0);
                w.write_u32(*cu_result);
            }
            Self::I32 { cu_result, value } => {
                w.write_u8(1);
                w.write_u32(*cu_result);
                w.write_i32(*value);
            }
            Self::U64 { cu_result, value } => {
                w.write_u8(2);
                w.write_u32(*cu_result);
                w.write_u64(*value);
            }
            Self::MemInfo {
                cu_result,
                free_bytes,
                total_bytes,
            } => {
                w.write_u8(3);
                w.write_u32(*cu_result);
                w.write_u64(*free_bytes);
                w.write_u64(*total_bytes);
            }
            Self::Name { cu_result, name } => {
                w.write_u8(4);
                w.write_u32(*cu_result);
                w.write_str(name)?;
            }
            Self::Data { cu_result, data } => {
                w.write_u8(5);
                w.write_u32(*cu_result);
                w.write_bytes(data)?;
            }
            Self::F32 { cu_result, value } => {
                w.write_u8(6);
                w.write_u32(*cu_result);
                w.write_f32(*value);
            }
            Self::I32Pair { cu_result, a, b } => {
                w.write_u8(7);
                w.write_u32(*cu_result);
                w.write_i32(*a);
                w.write_i32(*b);
            }
            Self::ParamInfo {
                cu_result,
                offsets,
                sizes,
            } => {
                w.write_u8(8);
                w.write_u32(*cu_result);
                w.write_slice_with(offsets, |w, &v| {
                    w.write_u32(v);
                    Ok(())
                })?;
                w.write_slice_with(sizes, |w, &v| {
                    w.write_u32(v);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let tag = r.read_u8()?;
        let cu_result = r.read_u32()?;
        Ok(match tag {
            0 => Self::Status { cu_result },
            1 => Self::I32 {
                cu_result,
                value: r.read_i32()?,
            },
            2 => Self::U64 {
                cu_result,
                value: r.read_u64()?,
            },
            3 => Self::MemInfo {
                cu_result,
                free_bytes: r.read_u64()?,
                total_bytes: r.read_u64()?,
            },
            4 => Self::Name {
                cu_result,
                name: r.read_str_capped(512)?.to_owned(),
            },
            5 => Self::Data {
                cu_result,
                data: r.read_bytes()?.to_vec(),
            },
            6 => Self::F32 {
                cu_result,
                value: r.read_f32()?,
            },
            7 => Self::I32Pair {
                cu_result,
                a: r.read_i32()?,
                b: r.read_i32()?,
            },
            8 => Self::ParamInfo {
                cu_result,
                offsets: r.read_vec_capped(256, |r| r.read_u32())?,
                sizes: r.read_vec_capped(256, |r| r.read_u32())?,
            },
            other => {
                return Err(ProtoError::InvalidEnumValue {
                    field: "CudaRpcResp",
                    value: other as u64,
                });
            }
        })
    }
}
