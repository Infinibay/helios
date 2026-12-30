# Helios Shader Compiler — SPIR-V 1.3/1.5/1.6 Opcodes, Enums & Verified Framing Helpers
# Owns:    Canonical SPIR-V binary constants, GLSL.std.450 IDs, BDA prohibition predicates, word packing
# Flow:    spirv_emit / spirv_types / spirv_verify -> spirv_ops
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs); strictly forbids PhysicalStorageBuffer64 (BDA)

module HeliosShaderSpirvOps

# ============================================================================
# 1. SPIR-V Header & Version Constants
# ============================================================================

pub const SPIRV_MAGIC: UInt32 = 0x0723_0203_u32
pub const SPIRV_VERSION_1_3: UInt32 = 0x0001_0300_u32
pub const SPIRV_VERSION_1_4: UInt32 = 0x0001_0400_u32
pub const SPIRV_VERSION_1_5: UInt32 = 0x0001_0500_u32
pub const SPIRV_VERSION_1_6: UInt32 = 0x0001_0600_u32
pub const HELIOS_GENERATOR_MAGIC: UInt32 = 0x484C_0001_u32

pub const MIN_SPIRV_BYTES: UInt64 = 20_u64
pub const MAX_SPIRV_BYTES: UInt64 = 16777216_u64  # 16 MiB (matches helios-host/src/cache.dm)
pub const MAX_SPIRV_WORDS: UInt64 = 4194304_u64   # 16 MiB / 4

# ============================================================================
# 2. Addressing & Memory Models (Logical GLSL450 ONLY — BDA Forbidden)
# ============================================================================

pub const ADDR_MODEL_LOGICAL: UInt32 = 0_u32
pub const ADDR_MODEL_FORBIDDEN_PHYS_SB64: UInt32 = 5348_u32
pub const MEM_MODEL_GLSL450: UInt32 = 1_u32

# ============================================================================
# 3. Capabilities
# ============================================================================

pub const CAP_MATRIX: UInt32 = 0_u32
pub const CAP_SHADER: UInt32 = 1_u32
pub const CAP_GEOMETRY: UInt32 = 2_u32
pub const CAP_TESSELLATION: UInt32 = 3_u32
pub const CAP_FLOAT64: UInt32 = 10_u32
pub const CAP_INT64: UInt32 = 11_u32
pub const CAP_IMAGE_GATHER_EXTENDED: UInt32 = 25_u32
pub const CAP_STORAGE_IMAGE_MULTISAMPLE: UInt32 = 27_u32
pub const CAP_CLIP_DISTANCE: UInt32 = 32_u32
pub const CAP_CULL_DISTANCE: UInt32 = 33_u32
pub const CAP_IMAGE_CUBE_ARRAY: UInt32 = 34_u32
pub const CAP_SAMPLE_RATE_SHADING: UInt32 = 35_u32
pub const CAP_STORAGE_IMAGE_EXTENDED_FORMATS: UInt32 = 40_u32
pub const CAP_SAMPLED_1D: UInt32 = 43_u32
pub const CAP_IMAGE_1D: UInt32 = 44_u32
pub const CAP_SAMPLED_CUBE_ARRAY: UInt32 = 45_u32
pub const CAP_SAMPLED_BUFFER: UInt32 = 46_u32
pub const CAP_IMAGE_BUFFER: UInt32 = 47_u32
pub const CAP_IMAGE_MS_ARRAY: UInt32 = 48_u32
pub const CAP_IMAGE_QUERY: UInt32 = 50_u32
pub const CAP_DERIVATIVE_CONTROL: UInt32 = 51_u32
pub const CAP_INTERPOLATION_FUNCTION: UInt32 = 52_u32
pub const CAP_TRANSFORM_FEEDBACK: UInt32 = 53_u32
pub const CAP_GEOMETRY_STREAMS: UInt32 = 54_u32
pub const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: UInt32 = 55_u32
pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: UInt32 = 56_u32
pub const CAP_GROUP_NON_UNIFORM: UInt32 = 61_u32
pub const CAP_GROUP_NON_UNIFORM_VOTE: UInt32 = 62_u32
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: UInt32 = 63_u32
pub const CAP_GROUP_NON_UNIFORM_BALLOT: UInt32 = 64_u32
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: UInt32 = 65_u32
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: UInt32 = 66_u32
pub const CAP_GROUP_NON_UNIFORM_CLUSTERED: UInt32 = 67_u32
pub const CAP_GROUP_NON_UNIFORM_QUAD: UInt32 = 68_u32
pub const CAP_SHADER_LAYER: UInt32 = 69_u32
pub const CAP_SHADER_VIEWPORT_INDEX: UInt32 = 70_u32
pub const CAP_DRAW_PARAMETERS: UInt32 = 4427_u32
pub const CAP_SHADER_NON_UNIFORM: UInt32 = 5301_u32
pub const CAP_RUNTIME_DESCRIPTOR_ARRAY: UInt32 = 5302_u32
pub const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: UInt32 = 5306_u32
pub const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: UInt32 = 5307_u32
pub const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: UInt32 = 5308_u32
pub const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: UInt32 = 5309_u32
pub const CAP_FORBIDDEN_PHYS_SB_ADDRS: UInt32 = 5347_u32
pub const CAP_DEMOTE_TO_HELPER_INVOCATION: UInt32 = 5379_u32

# ============================================================================
# 4. Execution Models & Modes
# ============================================================================

pub const EXEC_MODEL_VERTEX: UInt32 = 0_u32
pub const EXEC_MODEL_TESS_CONTROL: UInt32 = 1_u32
pub const EXEC_MODEL_TESS_EVAL: UInt32 = 2_u32
pub const EXEC_MODEL_GEOMETRY: UInt32 = 3_u32
pub const EXEC_MODEL_FRAGMENT: UInt32 = 4_u32
pub const EXEC_MODEL_GLCOMPUTE: UInt32 = 5_u32

pub const EXEC_MODE_INVOCATIONS: UInt32 = 0_u32
pub const EXEC_MODE_SPACING_EQUAL: UInt32 = 1_u32
pub const EXEC_MODE_SPACING_FRAC_EVEN: UInt32 = 2_u32
pub const EXEC_MODE_SPACING_FRAC_ODD: UInt32 = 3_u32
pub const EXEC_MODE_VERTEX_ORDER_CW: UInt32 = 4_u32
pub const EXEC_MODE_VERTEX_ORDER_CCW: UInt32 = 5_u32
pub const EXEC_MODE_ORIGIN_UPPER_LEFT: UInt32 = 7_u32
pub const EXEC_MODE_EARLY_FRAGMENT_TESTS: UInt32 = 9_u32
pub const EXEC_MODE_POINT_MODE: UInt32 = 10_u32
pub const EXEC_MODE_XFB: UInt32 = 11_u32
pub const EXEC_MODE_DEPTH_REPLACING: UInt32 = 12_u32
pub const EXEC_MODE_DEPTH_GREATER: UInt32 = 14_u32
pub const EXEC_MODE_DEPTH_LESS: UInt32 = 15_u32
pub const EXEC_MODE_LOCAL_SIZE: UInt32 = 17_u32
pub const EXEC_MODE_INPUT_POINTS: UInt32 = 19_u32
pub const EXEC_MODE_INPUT_LINES: UInt32 = 20_u32
pub const EXEC_MODE_INPUT_LINES_ADJ: UInt32 = 21_u32
pub const EXEC_MODE_TRIANGLES: UInt32 = 22_u32
pub const EXEC_MODE_INPUT_TRIANGLES_ADJ: UInt32 = 23_u32
pub const EXEC_MODE_QUADS: UInt32 = 24_u32
pub const EXEC_MODE_ISOLINES: UInt32 = 25_u32
pub const EXEC_MODE_OUTPUT_VERTICES: UInt32 = 26_u32
pub const EXEC_MODE_OUTPUT_POINTS: UInt32 = 27_u32
pub const EXEC_MODE_OUTPUT_LINE_STRIP: UInt32 = 28_u32
pub const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: UInt32 = 29_u32

# ============================================================================
# 5. Storage Classes, Decorations, BuiltIns, Dims & Scopes
# ============================================================================

pub const SC_UNIFORM_CONSTANT: UInt32 = 0_u32
pub const SC_INPUT: UInt32 = 1_u32
pub const SC_UNIFORM: UInt32 = 2_u32
pub const SC_OUTPUT: UInt32 = 3_u32
pub const SC_WORKGROUP: UInt32 = 4_u32
pub const SC_PRIVATE: UInt32 = 6_u32
pub const SC_FUNCTION: UInt32 = 7_u32
pub const SC_PUSH_CONSTANT: UInt32 = 9_u32
pub const SC_IMAGE: UInt32 = 11_u32
pub const SC_STORAGE_BUFFER: UInt32 = 12_u32

pub const DEC_BLOCK: UInt32 = 2_u32
pub const DEC_BUFFER_BLOCK: UInt32 = 3_u32
pub const DEC_ROW_MAJOR: UInt32 = 4_u32
pub const DEC_COL_MAJOR: UInt32 = 5_u32
pub const DEC_ARRAY_STRIDE: UInt32 = 6_u32
pub const DEC_MATRIX_STRIDE: UInt32 = 7_u32
pub const DEC_BUILT_IN: UInt32 = 11_u32
pub const DEC_NO_PERSPECTIVE: UInt32 = 13_u32
pub const DEC_FLAT: UInt32 = 14_u32
pub const DEC_PATCH: UInt32 = 15_u32
pub const DEC_CENTROID: UInt32 = 16_u32
pub const DEC_SAMPLE: UInt32 = 17_u32
pub const DEC_INVARIANT: UInt32 = 18_u32
pub const DEC_COHERENT: UInt32 = 23_u32
pub const DEC_NON_WRITABLE: UInt32 = 24_u32
pub const DEC_NON_READABLE: UInt32 = 25_u32
pub const DEC_LOCATION: UInt32 = 30_u32
pub const DEC_COMPONENT: UInt32 = 31_u32
pub const DEC_INDEX: UInt32 = 32_u32
pub const DEC_BINDING: UInt32 = 33_u32
pub const DEC_DESCRIPTOR_SET: UInt32 = 34_u32
pub const DEC_OFFSET: UInt32 = 35_u32
pub const DEC_XFB_BUFFER: UInt32 = 36_u32
pub const DEC_XFB_STRIDE: UInt32 = 37_u32
pub const DEC_STREAM: UInt32 = 39_u32
pub const DEC_NO_CONTRACTION: UInt32 = 42_u32
pub const DEC_NON_UNIFORM: UInt32 = 5300_u32

pub const BI_POSITION: UInt32 = 0_u32
pub const BI_POINT_SIZE: UInt32 = 1_u32
pub const BI_CLIP_DISTANCE: UInt32 = 3_u32
pub const BI_CULL_DISTANCE: UInt32 = 4_u32
pub const BI_VERTEX_ID: UInt32 = 5_u32
pub const BI_INSTANCE_ID: UInt32 = 6_u32
pub const BI_PRIMITIVE_ID: UInt32 = 7_u32
pub const BI_INVOCATION_ID: UInt32 = 8_u32
pub const BI_LAYER: UInt32 = 9_u32
pub const BI_VIEWPORT_INDEX: UInt32 = 10_u32
pub const BI_TESS_LEVEL_OUTER: UInt32 = 11_u32
pub const BI_TESS_LEVEL_INNER: UInt32 = 12_u32
pub const BI_TESS_COORD: UInt32 = 13_u32
pub const BI_FRAG_COORD: UInt32 = 15_u32
pub const BI_FRONT_FACING: UInt32 = 17_u32
pub const BI_SAMPLE_ID: UInt32 = 18_u32
pub const BI_SAMPLE_POSITION: UInt32 = 19_u32
pub const BI_SAMPLE_MASK: UInt32 = 20_u32
pub const BI_FRAG_DEPTH: UInt32 = 22_u32
pub const BI_HELPER_INVOCATION: UInt32 = 23_u32
pub const BI_NUM_WORKGROUPS: UInt32 = 24_u32
pub const BI_WORKGROUP_SIZE: UInt32 = 25_u32
pub const BI_WORKGROUP_ID: UInt32 = 26_u32
pub const BI_LOCAL_INVOCATION_ID: UInt32 = 27_u32
pub const BI_GLOBAL_INVOCATION_ID: UInt32 = 28_u32
pub const BI_LOCAL_INVOCATION_INDEX: UInt32 = 29_u32
pub const BI_SUBGROUP_SIZE: UInt32 = 36_u32
pub const BI_SUBGROUP_LOCAL_INVOCATION_ID: UInt32 = 41_u32
pub const BI_VERTEX_INDEX: UInt32 = 42_u32
pub const BI_INSTANCE_INDEX: UInt32 = 43_u32
pub const BI_BASE_VERTEX: UInt32 = 4424_u32
pub const BI_BASE_INSTANCE: UInt32 = 4425_u32

pub const DIM_1D: UInt32 = 0_u32
pub const DIM_2D: UInt32 = 1_u32
pub const DIM_3D: UInt32 = 2_u32
pub const DIM_CUBE: UInt32 = 3_u32
pub const DIM_RECT: UInt32 = 4_u32
pub const DIM_BUFFER: UInt32 = 5_u32

pub const IMG_FMT_UNKNOWN: UInt32 = 0_u32
pub const IMG_FMT_RGBA32F: UInt32 = 1_u32
pub const IMG_FMT_RGBA16F: UInt32 = 2_u32
pub const IMG_FMT_R32F: UInt32 = 3_u32
pub const IMG_FMT_RGBA8: UInt32 = 4_u32
pub const IMG_FMT_RGBA32I: UInt32 = 21_u32
pub const IMG_FMT_R32I: UInt32 = 24_u32
pub const IMG_FMT_RGBA32UI: UInt32 = 30_u32
pub const IMG_FMT_R32UI: UInt32 = 33_u32

pub const IMG_OP_NONE: UInt32 = 0_u32
pub const IMG_OP_BIAS: UInt32 = 1_u32
pub const IMG_OP_LOD: UInt32 = 2_u32
pub const IMG_OP_GRAD: UInt32 = 4_u32
pub const IMG_OP_CONST_OFFSET: UInt32 = 8_u32
pub const IMG_OP_OFFSET: UInt32 = 16_u32
pub const IMG_OP_SAMPLE: UInt32 = 64_u32
pub const IMG_OP_MIN_LOD: UInt32 = 128_u32

pub const SCOPE_DEVICE: UInt32 = 1_u32
pub const SCOPE_WORKGROUP: UInt32 = 2_u32
pub const SCOPE_SUBGROUP: UInt32 = 3_u32
pub const SCOPE_INVOCATION: UInt32 = 4_u32

pub const SEM_NONE: UInt32 = 0_u32
pub const SEM_ACQUIRE_RELEASE: UInt32 = 0x0008_u32
pub const SEM_UNIFORM_MEMORY: UInt32 = 0x0040_u32
pub const SEM_WORKGROUP_MEMORY: UInt32 = 0x0100_u32
pub const SEM_IMAGE_MEMORY: UInt32 = 0x0800_u32

# ============================================================================
# 6. Core SPIR-V Opcodes
# ============================================================================

pub const OP_NOP: UInt32 = 0_u32
pub const OP_UNDEF: UInt32 = 1_u32
pub const OP_SOURCE_CONTINUED: UInt32 = 2_u32
pub const OP_SOURCE: UInt32 = 3_u32
pub const OP_SOURCE_EXTENSION: UInt32 = 4_u32
pub const OP_NAME: UInt32 = 5_u32
pub const OP_MEMBER_NAME: UInt32 = 6_u32
pub const OP_STRING: UInt32 = 7_u32
pub const OP_LINE: UInt32 = 8_u32
pub const OP_EXTENSION: UInt32 = 10_u32
pub const OP_EXT_INST_IMPORT: UInt32 = 11_u32
pub const OP_EXT_INST: UInt32 = 12_u32
pub const OP_MEMORY_MODEL: UInt32 = 14_u32
pub const OP_ENTRY_POINT: UInt32 = 15_u32
pub const OP_EXECUTION_MODE: UInt32 = 16_u32
pub const OP_CAPABILITY: UInt32 = 17_u32

pub const OP_TYPE_VOID: UInt32 = 19_u32
pub const OP_TYPE_BOOL: UInt32 = 20_u32
pub const OP_TYPE_INT: UInt32 = 21_u32
pub const OP_TYPE_FLOAT: UInt32 = 22_u32
pub const OP_TYPE_VECTOR: UInt32 = 23_u32
pub const OP_TYPE_MATRIX: UInt32 = 24_u32
pub const OP_TYPE_IMAGE: UInt32 = 25_u32
pub const OP_TYPE_SAMPLER: UInt32 = 26_u32
pub const OP_TYPE_SAMPLED_IMAGE: UInt32 = 27_u32
pub const OP_TYPE_ARRAY: UInt32 = 28_u32
pub const OP_TYPE_RUNTIME_ARRAY: UInt32 = 29_u32
pub const OP_TYPE_STRUCT: UInt32 = 30_u32
pub const OP_TYPE_POINTER: UInt32 = 32_u32
pub const OP_TYPE_FUNCTION: UInt32 = 33_u32

pub const OP_CONSTANT_TRUE: UInt32 = 41_u32
pub const OP_CONSTANT_FALSE: UInt32 = 42_u32
pub const OP_CONSTANT: UInt32 = 43_u32
pub const OP_CONSTANT_COMPOSITE: UInt32 = 44_u32
pub const OP_CONSTANT_NULL: UInt32 = 46_u32
pub const OP_SPEC_CONSTANT_TRUE: UInt32 = 48_u32
pub const OP_SPEC_CONSTANT_FALSE: UInt32 = 49_u32
pub const OP_SPEC_CONSTANT: UInt32 = 50_u32

pub const OP_FUNCTION: UInt32 = 54_u32
pub const OP_FUNCTION_PARAMETER: UInt32 = 55_u32
pub const OP_FUNCTION_END: UInt32 = 56_u32
pub const OP_FUNCTION_CALL: UInt32 = 57_u32

pub const OP_VARIABLE: UInt32 = 59_u32
pub const OP_LOAD: UInt32 = 61_u32
pub const OP_STORE: UInt32 = 62_u32
pub const OP_ACCESS_CHAIN: UInt32 = 65_u32

pub const OP_DECORATE: UInt32 = 71_u32
pub const OP_MEMBER_DECORATE: UInt32 = 72_u32
pub const OP_DECORATION_GROUP: UInt32 = 73_u32
pub const OP_GROUP_DECORATE: UInt32 = 74_u32
pub const OP_GROUP_MEMBER_DECORATE: UInt32 = 75_u32

pub const OP_VECTOR_EXTRACT_DYNAMIC: UInt32 = 77_u32
pub const OP_VECTOR_INSERT_DYNAMIC: UInt32 = 78_u32
pub const OP_VECTOR_SHUFFLE: UInt32 = 79_u32
pub const OP_COMPOSITE_CONSTRUCT: UInt32 = 80_u32
pub const OP_COMPOSITE_EXTRACT: UInt32 = 81_u32
pub const OP_COMPOSITE_INSERT: UInt32 = 82_u32

pub const OP_SAMPLED_IMAGE: UInt32 = 86_u32
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: UInt32 = 87_u32
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: UInt32 = 88_u32
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: UInt32 = 89_u32
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: UInt32 = 90_u32
pub const OP_IMAGE_FETCH: UInt32 = 95_u32
pub const OP_IMAGE_GATHER: UInt32 = 96_u32
pub const OP_IMAGE_DREF_GATHER: UInt32 = 97_u32
pub const OP_IMAGE_READ: UInt32 = 98_u32
pub const OP_IMAGE_WRITE: UInt32 = 99_u32
pub const OP_IMAGE_QUERY_SIZE_LOD: UInt32 = 103_u32
pub const OP_IMAGE_QUERY_SIZE: UInt32 = 104_u32
pub const OP_IMAGE_QUERY_LOD: UInt32 = 105_u32
pub const OP_IMAGE_QUERY_LEVELS: UInt32 = 106_u32
pub const OP_IMAGE_QUERY_SAMPLES: UInt32 = 107_u32

pub const OP_CONVERT_F_TO_U: UInt32 = 109_u32
pub const OP_CONVERT_F_TO_S: UInt32 = 110_u32
pub const OP_CONVERT_S_TO_F: UInt32 = 111_u32
pub const OP_CONVERT_U_TO_F: UInt32 = 112_u32
pub const OP_U_CONVERT: UInt32 = 113_u32
pub const OP_S_CONVERT: UInt32 = 114_u32
pub const OP_F_CONVERT: UInt32 = 115_u32
pub const OP_BITCAST: UInt32 = 124_u32

pub const OP_S_NEGATE: UInt32 = 126_u32
pub const OP_F_NEGATE: UInt32 = 127_u32
pub const OP_I_ADD: UInt32 = 128_u32
pub const OP_F_ADD: UInt32 = 129_u32
pub const OP_I_SUB: UInt32 = 130_u32
pub const OP_F_SUB: UInt32 = 131_u32
pub const OP_I_MUL: UInt32 = 132_u32
pub const OP_F_MUL: UInt32 = 133_u32
pub const OP_U_DIV: UInt32 = 134_u32
pub const OP_S_DIV: UInt32 = 135_u32
pub const OP_F_DIV: UInt32 = 136_u32
pub const OP_U_MOD: UInt32 = 137_u32
pub const OP_S_REM: UInt32 = 138_u32
pub const OP_S_MOD: UInt32 = 139_u32
pub const OP_F_REM: UInt32 = 140_u32
pub const OP_F_MOD: UInt32 = 141_u32
pub const OP_VECTOR_TIMES_SCALAR: UInt32 = 142_u32
pub const OP_MATRIX_TIMES_SCALAR: UInt32 = 143_u32
pub const OP_VECTOR_TIMES_MATRIX: UInt32 = 144_u32
pub const OP_MATRIX_TIMES_VECTOR: UInt32 = 145_u32
pub const OP_MATRIX_TIMES_MATRIX: UInt32 = 146_u32
pub const OP_DOT: UInt32 = 148_u32
pub const OP_I_ADD_CARRY: UInt32 = 149_u32
pub const OP_I_SUB_BORROW: UInt32 = 150_u32
pub const OP_U_MUL_EXTENDED: UInt32 = 151_u32
pub const OP_S_MUL_EXTENDED: UInt32 = 152_u32

pub const OP_ANY: UInt32 = 154_u32
pub const OP_ALL: UInt32 = 155_u32
pub const OP_IS_NAN: UInt32 = 156_u32
pub const OP_IS_INF: UInt32 = 157_u32
pub const OP_LOGICAL_EQUAL: UInt32 = 164_u32
pub const OP_LOGICAL_NOT_EQUAL: UInt32 = 165_u32
pub const OP_LOGICAL_OR: UInt32 = 166_u32
pub const OP_LOGICAL_AND: UInt32 = 167_u32
pub const OP_LOGICAL_NOT: UInt32 = 168_u32
pub const OP_SELECT: UInt32 = 169_u32
pub const OP_I_EQUAL: UInt32 = 170_u32
pub const OP_I_NOT_EQUAL: UInt32 = 171_u32
pub const OP_U_GREATER_THAN: UInt32 = 172_u32
pub const OP_S_GREATER_THAN: UInt32 = 173_u32
pub const OP_U_GREATER_THAN_EQUAL: UInt32 = 174_u32
pub const OP_S_GREATER_THAN_EQUAL: UInt32 = 175_u32
pub const OP_U_LESS_THAN: UInt32 = 176_u32
pub const OP_S_LESS_THAN: UInt32 = 177_u32
pub const OP_U_LESS_THAN_EQUAL: UInt32 = 178_u32
pub const OP_S_LESS_THAN_EQUAL: UInt32 = 179_u32
pub const OP_F_ORD_EQUAL: UInt32 = 180_u32
pub const OP_F_UNORD_EQUAL: UInt32 = 181_u32
pub const OP_F_ORD_NOT_EQUAL: UInt32 = 182_u32
pub const OP_F_UNORD_NOT_EQUAL: UInt32 = 183_u32
pub const OP_F_ORD_LESS_THAN: UInt32 = 184_u32
pub const OP_F_ORD_GREATER_THAN: UInt32 = 186_u32
pub const OP_F_ORD_LESS_THAN_EQUAL: UInt32 = 188_u32
pub const OP_F_ORD_GREATER_THAN_EQUAL: UInt32 = 190_u32

pub const OP_SHIFT_RIGHT_LOGICAL: UInt32 = 194_u32
pub const OP_SHIFT_RIGHT_ARITHMETIC: UInt32 = 195_u32
pub const OP_SHIFT_LEFT_LOGICAL: UInt32 = 196_u32
pub const OP_BITWISE_OR: UInt32 = 197_u32
pub const OP_BITWISE_XOR: UInt32 = 198_u32
pub const OP_BITWISE_AND: UInt32 = 199_u32
pub const OP_NOT: UInt32 = 200_u32
pub const OP_BIT_FIELD_INSERT: UInt32 = 201_u32
pub const OP_BIT_FIELD_S_EXTRACT: UInt32 = 202_u32
pub const OP_BIT_FIELD_U_EXTRACT: UInt32 = 203_u32
pub const OP_BIT_REVERSE: UInt32 = 204_u32
pub const OP_BIT_COUNT: UInt32 = 205_u32

pub const OP_DPDX: UInt32 = 207_u32
pub const OP_DPDY: UInt32 = 208_u32
pub const OP_FWIDTH: UInt32 = 209_u32
pub const OP_DPDX_FINE: UInt32 = 210_u32
pub const OP_DPDY_FINE: UInt32 = 211_u32
pub const OP_DPDX_COARSE: UInt32 = 213_u32
pub const OP_DPDY_COARSE: UInt32 = 214_u32

pub const OP_EMIT_VERTEX: UInt32 = 218_u32
pub const OP_END_PRIMITIVE: UInt32 = 219_u32
pub const OP_EMIT_STREAM_VERTEX: UInt32 = 220_u32
pub const OP_END_STREAM_PRIMITIVE: UInt32 = 221_u32
pub const OP_CONTROL_BARRIER: UInt32 = 224_u32
pub const OP_MEMORY_BARRIER: UInt32 = 225_u32

pub const OP_ATOMIC_LOAD: UInt32 = 227_u32
pub const OP_ATOMIC_STORE: UInt32 = 228_u32
pub const OP_ATOMIC_EXCHANGE: UInt32 = 229_u32
pub const OP_ATOMIC_COMPARE_EXCHANGE: UInt32 = 230_u32
pub const OP_ATOMIC_I_ADD: UInt32 = 234_u32
pub const OP_ATOMIC_I_SUB: UInt32 = 235_u32
pub const OP_ATOMIC_S_MIN: UInt32 = 236_u32
pub const OP_ATOMIC_U_MIN: UInt32 = 237_u32
pub const OP_ATOMIC_S_MAX: UInt32 = 238_u32
pub const OP_ATOMIC_U_MAX: UInt32 = 239_u32
pub const OP_ATOMIC_AND: UInt32 = 240_u32
pub const OP_ATOMIC_OR: UInt32 = 241_u32
pub const OP_ATOMIC_XOR: UInt32 = 242_u32

pub const OP_PHI: UInt32 = 245_u32
pub const OP_LOOP_MERGE: UInt32 = 246_u32
pub const OP_SELECTION_MERGE: UInt32 = 247_u32
pub const OP_LABEL: UInt32 = 248_u32
pub const OP_BRANCH: UInt32 = 249_u32
pub const OP_BRANCH_CONDITIONAL: UInt32 = 250_u32
pub const OP_SWITCH: UInt32 = 251_u32
pub const OP_KILL: UInt32 = 252_u32
pub const OP_RETURN: UInt32 = 253_u32
pub const OP_RETURN_VALUE: UInt32 = 254_u32
pub const OP_UNREACHABLE: UInt32 = 255_u32

pub const OP_GROUP_NON_UNIFORM_ELECT: UInt32 = 333_u32
pub const OP_GROUP_NON_UNIFORM_ALL: UInt32 = 334_u32
pub const OP_GROUP_NON_UNIFORM_ANY: UInt32 = 335_u32
pub const OP_GROUP_NON_UNIFORM_ALL_EQUAL: UInt32 = 336_u32
pub const OP_GROUP_NON_UNIFORM_BROADCAST: UInt32 = 337_u32
pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: UInt32 = 338_u32
pub const OP_GROUP_NON_UNIFORM_BALLOT: UInt32 = 339_u32
pub const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: UInt32 = 342_u32
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: UInt32 = 345_u32
pub const OP_GROUP_NON_UNIFORM_I_ADD: UInt32 = 349_u32
pub const OP_GROUP_NON_UNIFORM_F_ADD: UInt32 = 350_u32
pub const OP_GROUP_NON_UNIFORM_I_MUL: UInt32 = 351_u32
pub const OP_GROUP_NON_UNIFORM_F_MUL: UInt32 = 352_u32
pub const OP_GROUP_NON_UNIFORM_S_MIN: UInt32 = 353_u32
pub const OP_GROUP_NON_UNIFORM_U_MIN: UInt32 = 354_u32
pub const OP_GROUP_NON_UNIFORM_F_MIN: UInt32 = 355_u32
pub const OP_GROUP_NON_UNIFORM_S_MAX: UInt32 = 356_u32
pub const OP_GROUP_NON_UNIFORM_U_MAX: UInt32 = 357_u32
pub const OP_GROUP_NON_UNIFORM_F_MAX: UInt32 = 358_u32
pub const OP_GROUP_NON_UNIFORM_BITWISE_AND: UInt32 = 359_u32
pub const OP_GROUP_NON_UNIFORM_BITWISE_OR: UInt32 = 360_u32
pub const OP_GROUP_NON_UNIFORM_BITWISE_XOR: UInt32 = 361_u32
pub const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: UInt32 = 365_u32
pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP: UInt32 = 366_u32

pub const OP_ARRAY_LENGTH: UInt32 = 68_u32
pub const OP_DEMOTE_TO_HELPER_INVOCATION: UInt32 = 5380_u32
pub const OP_IS_HELPER_INVOCATION_EXT: UInt32 = 5381_u32

# ============================================================================
# 7. GLSL.std.450 Extended Instruction IDs
# ============================================================================

pub const GLSL_ROUND: UInt32 = 1_u32
pub const GLSL_ROUND_EVEN: UInt32 = 2_u32
pub const GLSL_TRUNC: UInt32 = 3_u32
pub const GLSL_FABS: UInt32 = 4_u32
pub const GLSL_SABS: UInt32 = 5_u32
pub const GLSL_FSIGN: UInt32 = 6_u32
pub const GLSL_FLOOR: UInt32 = 8_u32
pub const GLSL_CEIL: UInt32 = 9_u32
pub const GLSL_FRACT: UInt32 = 10_u32
pub const GLSL_SIN: UInt32 = 13_u32
pub const GLSL_COS: UInt32 = 14_u32
pub const GLSL_TAN: UInt32 = 15_u32
pub const GLSL_ASIN: UInt32 = 16_u32
pub const GLSL_ACOS: UInt32 = 17_u32
pub const GLSL_ATAN: UInt32 = 18_u32
pub const GLSL_ATAN2: UInt32 = 25_u32
pub const GLSL_POW: UInt32 = 26_u32
pub const GLSL_EXP: UInt32 = 27_u32
pub const GLSL_LOG: UInt32 = 28_u32
pub const GLSL_EXP2: UInt32 = 29_u32
pub const GLSL_LOG2: UInt32 = 30_u32
pub const GLSL_SQRT: UInt32 = 31_u32
pub const GLSL_INV_SQRT: UInt32 = 32_u32
pub const GLSL_FMIN: UInt32 = 37_u32
pub const GLSL_UMIN: UInt32 = 38_u32
pub const GLSL_SMIN: UInt32 = 39_u32
pub const GLSL_FMAX: UInt32 = 40_u32
pub const GLSL_UMAX: UInt32 = 41_u32
pub const GLSL_SMAX: UInt32 = 42_u32
pub const GLSL_FCLAMP: UInt32 = 43_u32
pub const GLSL_UCLAMP: UInt32 = 44_u32
pub const GLSL_SCLAMP: UInt32 = 45_u32
pub const GLSL_FMIX: UInt32 = 46_u32
pub const GLSL_FMA: UInt32 = 50_u32
pub const GLSL_PACK_HALF_2X16: UInt32 = 58_u32
pub const GLSL_UNPACK_HALF_2X16: UInt32 = 62_u32
pub const GLSL_LENGTH: UInt32 = 66_u32
pub const GLSL_DISTANCE: UInt32 = 67_u32
pub const GLSL_CROSS: UInt32 = 68_u32
pub const GLSL_NORMALIZE: UInt32 = 69_u32
pub const GLSL_REFLECT: UInt32 = 71_u32
pub const GLSL_FIND_ILSB: UInt32 = 73_u32
pub const GLSL_FIND_SMSB: UInt32 = 74_u32
pub const GLSL_FIND_UMSB: UInt32 = 75_u32
pub const GLSL_INTERP_AT_CENTROID: UInt32 = 76_u32
pub const GLSL_INTERP_AT_SAMPLE: UInt32 = 77_u32
pub const GLSL_INTERP_AT_OFFSET: UInt32 = 78_u32
pub const GLSL_NMIN: UInt32 = 79_u32
pub const GLSL_NMAX: UInt32 = 80_u32
pub const GLSL_NCLAMP: UInt32 = 81_u32

# ============================================================================
# 8. Formally Verified SPIR-V Packing, UTF-8 Literal & BDA-Ban Kernels
# ============================================================================

# Packs a SPIR-V instruction word 0: `(word_count << 16) | opcode` with exact round-trip proof.
pub verified total def spv_pack_word0(word_count: UInt32, opcode: UInt32) -> res: UInt32
  requires word_count >= 1_u32 && word_count <= 65535_u32
  requires opcode <= 65535_u32
  ensures  res == word_count * 65536_u32 + opcode
  ensures  (res / 65536_u32) == word_count
  ensures  (res % 65536_u32) == opcode

  word_count * 65536_u32 + opcode
end

# Computes the exact number of 32-bit SPIR-V words required to encode a null-terminated UTF-8 literal.
pub verified total def spv_utf8_word_count(byte_len: UInt64) -> res: UInt64
  requires byte_len <= 1048576_u64
  ensures  res == (byte_len / 4_u64) + 1_u64
  ensures  res * 4_u64 > byte_len
  ensures  res * 4_u64 <= byte_len + 4_u64

  (byte_len / 4_u64) + 1_u64
end

# Formally identifies the forbidden BDA capability (`PhysicalStorageBufferAddresses = 5347`).
pub verified total def spv_is_forbidden_bda_cap?(cap: UInt32) -> res: Bool
  ensures res == (cap == 5347_u32)

  cap == CAP_FORBIDDEN_PHYS_SB_ADDRS
end

# Formally enforces that only `AddressingModel::Logical (0)` is allowed (never `PhysicalStorageBuffer64`).
pub verified total def spv_is_logical_addr_model?(addr_model: UInt32) -> res: Bool
  ensures res == (addr_model == 0_u32)

  addr_model == ADDR_MODEL_LOGICAL
end

# Encodes a UTF-8 string into null-terminated, zero-padded little-endian SPIR-V 32-bit words.
pub def spv_encode_utf8_words(s: StrView) -> Array[UInt32]
  n = s.byte_len.to_u64
  nwords = (n / 4_u64) + 1_u64
  out = Array[UInt32].with_capacity(nwords)
  w: UInt64 = 0_u64
  while w < nwords
    base = w * 4_u64
    b0: UInt32 = if base < n then s[base.to_i64].to_u32 else 0_u32 end
    b1: UInt32 = if base + 1_u64 < n then s[(base + 1_u64).to_i64].to_u32 else 0_u32 end
    b2: UInt32 = if base + 2_u64 < n then s[(base + 2_u64).to_i64].to_u32 else 0_u32 end
    b3: UInt32 = if base + 3_u64 < n then s[(base + 3_u64).to_i64].to_u32 else 0_u32 end
    out.push!(b0 | (b1 << 8_u32) | (b2 << 16_u32) | (b3 << 24_u32))
    w += 1_u64
  end
  out
end
