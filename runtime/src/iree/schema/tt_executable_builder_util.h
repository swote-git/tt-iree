// Copyright 2025 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Utility to build TTEX FlatBuffer blobs without a compiler.
// Primary use case: unit tests that need to exercise the runtime's
// TTEX parsing/verification path before the compiler backend exists.

#ifndef IREE_SCHEMA_TT_EXECUTABLE_BUILDER_UTIL_H_
#define IREE_SCHEMA_TT_EXECUTABLE_BUILDER_UTIL_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "iree/schema/tt_spatial_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

// TTEX wire-format versions. Version 0 represents legacy/unversioned blobs;
// new blobs must explicitly encode the current version.
#define TT_IREE_TTEX_VERSION_LEGACY 0u
#define TT_IREE_TTEX_VERSION_1 1u
#define TT_IREE_TTEX_VERSION_2 2u
#define TT_IREE_TTEX_VERSION_3 3u
#define TT_IREE_TTEX_VERSION_4 4u
#define TT_IREE_TTEX_VERSION_5 5u
#define TT_IREE_TTEX_VERSION_6 6u
#define TT_IREE_TTEX_VERSION_7 7u
#define TT_IREE_TTEX_VERSION_8 8u
#define TT_IREE_TTEX_VERSION_9 9u
#define TT_IREE_TTEX_VERSION_10 10u
#define TT_IREE_TTEX_VERSION_11 11u
#define TT_IREE_TTEX_VERSION_12 12u
#define TT_IREE_TTEX_VERSION_13 13u
#define TT_IREE_TTEX_VERSION_14 14u
#define TT_IREE_TTEX_VERSION_15 15u
#define TT_IREE_TTEX_VERSION_16 16u
#define TT_IREE_TTEX_VERSION_17 17u
#define TT_IREE_TTEX_VERSION_18 18u
// Opt-in metadata contract. Production emission stays at the executable v18
// baseline until the runtime can honor spatial resource/dataflow requirements.
#define TT_IREE_TTEX_VERSION_19 19u
// Opt-in static BF16 batches. This is independent of v19 spatial contracts.
#define TT_IREE_TTEX_VERSION_20 20u
// Opt-in face-tiled BF16 matmul operands (TILE_FACE layouts).
#define TT_IREE_TTEX_VERSION_21 21u
// BF16 Tensix programs run the epilogue on the SFPU and stream FP32 epilogue
// operand tiles through CBs 26-31. Accepts the v20/v21 layouts.
#define TT_IREE_TTEX_VERSION_22 22u
// v23: every entry is a D2M program list (dispatch kind D2M_PROGRAM_LIST).
#define TT_IREE_TTEX_VERSION_23 23u
#define TT_IREE_TTEX_CURRENT_VERSION TT_IREE_TTEX_VERSION_18
#define TT_IREE_TTEX_MAX_KNOWN_VERSION TT_IREE_TTEX_VERSION_23

// BuiltinProgram enum values shared by the compiler, runtime, and tests.
// Must stay in sync with BuiltinProgram in tt_executable_def.fbs.
typedef enum tt_iree_ttex_builtin_program_e {
  TT_IREE_TTEX_BUILTIN_PROGRAM_CUSTOM_SFPI_ADD = 0,
  TT_IREE_TTEX_BUILTIN_PROGRAM_TTNN_ELTWISE_ADD = 1,
  TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_MATMUL_32X32X32 = 2,
  TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_MATMUL_TILED = 3,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_MATMUL_LIKE = 4,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_CONV2D = 5,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_PADDED_COPY = 6,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_MAX_POOL_2D = 7,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_GLOBAL_SUM = 8,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_SCALAR_DIV = 9,
  TT_IREE_TTEX_BUILTIN_PROGRAM_F32_LINEAR = 10,
  TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_NATIVE = 11,
  TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_NATIVE_TENSIX = 12,
  TT_IREE_TTEX_BUILTIN_PROGRAM_D2M = 13,
} tt_iree_ttex_builtin_program_e;

typedef enum tt_iree_ttex_dispatch_kind_e {
  TT_IREE_TTEX_DISPATCH_KIND_BUILTIN = 0,
  TT_IREE_TTEX_DISPATCH_KIND_MATMUL_LIKE = 1,
  TT_IREE_TTEX_DISPATCH_KIND_CONVOLUTION = 2,
  TT_IREE_TTEX_DISPATCH_KIND_PADDED_COPY = 3,
  TT_IREE_TTEX_DISPATCH_KIND_MAX_POOL = 4,
  TT_IREE_TTEX_DISPATCH_KIND_GLOBAL_SUM = 5,
  TT_IREE_TTEX_DISPATCH_KIND_SCALAR_DIV = 6,
  TT_IREE_TTEX_DISPATCH_KIND_LINEAR = 7,
  TT_IREE_TTEX_DISPATCH_KIND_BF16_NATIVE = 8,
  TT_IREE_TTEX_DISPATCH_KIND_D2M_PROGRAM_LIST = 9,
} tt_iree_ttex_dispatch_kind_e;

// Returns whether an opcode and descriptor family form a valid TTEX dispatch.
// Keep this as the single pairing table used by the compiler, schema builder,
// and runtime parser.
static inline bool
tt_iree_ttex_builtin_matches_dispatch_kind(uint32_t builtin_program,
                                           uint8_t dispatch_kind) {
  switch (dispatch_kind) {
  case TT_IREE_TTEX_DISPATCH_KIND_BUILTIN:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_CUSTOM_SFPI_ADD ||
           builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_TTNN_ELTWISE_ADD ||
           builtin_program ==
               TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_MATMUL_32X32X32 ||
           builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_MATMUL_TILED;
  case TT_IREE_TTEX_DISPATCH_KIND_MATMUL_LIKE:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_MATMUL_LIKE;
  case TT_IREE_TTEX_DISPATCH_KIND_CONVOLUTION:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_CONV2D;
  case TT_IREE_TTEX_DISPATCH_KIND_PADDED_COPY:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_PADDED_COPY;
  case TT_IREE_TTEX_DISPATCH_KIND_MAX_POOL:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_MAX_POOL_2D;
  case TT_IREE_TTEX_DISPATCH_KIND_GLOBAL_SUM:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_GLOBAL_SUM;
  case TT_IREE_TTEX_DISPATCH_KIND_SCALAR_DIV:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_SCALAR_DIV;
  case TT_IREE_TTEX_DISPATCH_KIND_LINEAR:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_LINEAR;
  case TT_IREE_TTEX_DISPATCH_KIND_BF16_NATIVE:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_NATIVE ||
           builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_NATIVE_TENSIX;
  case TT_IREE_TTEX_DISPATCH_KIND_D2M_PROGRAM_LIST:
    return builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_D2M;
  default:
    return false;
  }
}

typedef enum tt_iree_ttex_tensor_element_type_e {
  TT_IREE_TTEX_TENSOR_ELEMENT_TYPE_UNKNOWN = 0,
  TT_IREE_TTEX_TENSOR_ELEMENT_TYPE_BF16 = 1,
  TT_IREE_TTEX_TENSOR_ELEMENT_TYPE_F32 = 2,
} tt_iree_ttex_tensor_element_type_e;

typedef enum tt_iree_ttex_tensor_layout_e {
  TT_IREE_TTEX_TENSOR_LAYOUT_UNKNOWN = 0,
  TT_IREE_TTEX_TENSOR_LAYOUT_ROW_MAJOR = 1,
  TT_IREE_TTEX_TENSOR_LAYOUT_CHW = 2,
  TT_IREE_TTEX_TENSOR_LAYOUT_OI = 3,
  TT_IREE_TTEX_TENSOR_LAYOUT_OIHW = 4,
  TT_IREE_TTEX_TENSOR_LAYOUT_CHANNEL_MAJOR = 5,
  TT_IREE_TTEX_TENSOR_LAYOUT_NCHW = 6,
  TT_IREE_TTEX_TENSOR_LAYOUT_BATCH_CHANNEL_MAJOR = 7,
  TT_IREE_TTEX_TENSOR_LAYOUT_TILE_FACE = 8,
  TT_IREE_TTEX_TENSOR_LAYOUT_TILE_FACE_COLUMN = 9,
} tt_iree_ttex_tensor_layout_e;

typedef enum tt_iree_ttex_kernel_role_e {
  TT_IREE_TTEX_KERNEL_ROLE_UNKNOWN = 0,
  TT_IREE_TTEX_KERNEL_ROLE_READER = 1,
  TT_IREE_TTEX_KERNEL_ROLE_WRITER = 2,
  TT_IREE_TTEX_KERNEL_ROLE_COMPUTE = 3,
} tt_iree_ttex_kernel_role_e;

typedef enum tt_iree_ttex_target_arch_e {
  TT_IREE_TTEX_TARGET_ARCH_UNKNOWN = 0,
  TT_IREE_TTEX_TARGET_ARCH_WORMHOLE_B0 = 1,
  TT_IREE_TTEX_TARGET_ARCH_BLACKHOLE = 2,
} tt_iree_ttex_target_arch_e;

#define TT_IREE_TTEX_AOT_KERNEL_COUNT 3u
#define TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(role) (1u << (role))

// Returns the exact AOT role set required by a v9 entry point. Versions 3-8
// retain the original fixed reader/writer/compute contract.
static inline uint32_t tt_iree_ttex_required_aot_kernel_roles(
    uint32_t builtin_program, uint8_t dispatch_kind) {
  if (builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_F32_PADDED_COPY &&
      dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_PADDED_COPY) {
    // A single data-movement kernel owns both the DRAM read and write.
    return TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(
        TT_IREE_TTEX_KERNEL_ROLE_READER);
  }
  return TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(TT_IREE_TTEX_KERNEL_ROLE_READER) |
         TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(TT_IREE_TTEX_KERNEL_ROLE_WRITER) |
         TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(TT_IREE_TTEX_KERNEL_ROLE_COMPUTE);
}

static inline uint32_t tt_iree_ttex_required_aot_kernel_roles_for_version(
    uint32_t version, uint32_t builtin_program, uint8_t dispatch_kind) {
  if (version >= TT_IREE_TTEX_VERSION_17 &&
      builtin_program == TT_IREE_TTEX_BUILTIN_PROGRAM_BF16_NATIVE &&
      dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_BF16_NATIVE)
    return TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(TT_IREE_TTEX_KERNEL_ROLE_READER);
  if (version >= TT_IREE_TTEX_VERSION_13 &&
      tt_iree_ttex_builtin_matches_dispatch_kind(builtin_program, dispatch_kind) &&
      ((version == TT_IREE_TTEX_VERSION_15 &&
        (dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_MATMUL_LIKE ||
         dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_CONVOLUTION ||
         dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_LINEAR)) ||
       dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_MAX_POOL ||
       dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_GLOBAL_SUM ||
       dispatch_kind == TT_IREE_TTEX_DISPATCH_KIND_SCALAR_DIV))
    return TT_IREE_TTEX_AOT_KERNEL_ROLE_BIT(TT_IREE_TTEX_KERNEL_ROLE_READER);
  return tt_iree_ttex_required_aot_kernel_roles(builtin_program, dispatch_kind);
}

typedef struct tt_iree_ttex_kernel_source_desc_t {
  uint8_t role;       // tt_iree_ttex_kernel_role_e
  const char *source; // null-terminated generated source
} tt_iree_ttex_kernel_source_desc_t;

typedef struct tt_iree_ttex_artifact_file_desc_t {
  const char *path; // null-terminated path relative to the artifact root
  const uint8_t *data;
  iree_host_size_t data_length;
} tt_iree_ttex_artifact_file_desc_t;

typedef struct tt_iree_ttex_aot_kernel_bundle_desc_t {
  uint8_t target_arch; // tt_iree_ttex_target_arch_e
  iree_host_size_t kernel_count;
  const tt_iree_ttex_kernel_source_desc_t *kernels;
  iree_host_size_t artifact_count;
  const tt_iree_ttex_artifact_file_desc_t *artifacts;
} tt_iree_ttex_aot_kernel_bundle_desc_t;

#define TT_IREE_TTEX_MAX_TENSOR_RANK 4u
#define TT_IREE_TTEX_EPILOGUE_AFFINE (1u << 0)
#define TT_IREE_TTEX_EPILOGUE_RELU (1u << 1)
#define TT_IREE_TTEX_EPILOGUE_RESIDUAL (1u << 2)
#define TT_IREE_TTEX_EPILOGUE_PER_CHANNEL (1u << 3)
#define TT_IREE_TTEX_EPILOGUE_RUNTIME_AFFINE (1u << 4)
#define TT_IREE_TTEX_EPILOGUE_RESIDUAL_PER_CHANNEL (1u << 5)

typedef struct tt_iree_ttex_tensor_desc_t {
  uint16_t binding;
  uint8_t element_type;
  uint8_t layout;
  uint8_t rank;
  uint32_t shape[TT_IREE_TTEX_MAX_TENSOR_RANK];
  uint32_t storage_shape[TT_IREE_TTEX_MAX_TENSOR_RANK];
  uint32_t offset[TT_IREE_TTEX_MAX_TENSOR_RANK];
  uint64_t byte_offset;
  uint32_t stride[TT_IREE_TTEX_MAX_TENSOR_RANK];
  // One plus the dispatch-constant ordinal, or zero for a static byte offset.
  uint16_t byte_offset_constant;
} tt_iree_ttex_tensor_desc_t;

typedef struct tt_iree_ttex_matmul_like_desc_t {
  tt_iree_ttex_tensor_desc_t lhs;
  tt_iree_ttex_tensor_desc_t rhs;
  tt_iree_ttex_tensor_desc_t output;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t epilogue_flags;
  float epilogue_scale;
  float epilogue_bias;
  tt_iree_ttex_tensor_desc_t residual;
  float residual_scale;
  float residual_bias;
  iree_host_size_t epilogue_channel_count;
  const float *epilogue_scales;
  const float *epilogue_biases;
  tt_iree_ttex_tensor_desc_t epilogue_mean;
  tt_iree_ttex_tensor_desc_t epilogue_channel_scale;
  tt_iree_ttex_tensor_desc_t epilogue_channel_bias;
  float epilogue_common_scale;
  tt_iree_ttex_tensor_desc_t residual_mean;
  tt_iree_ttex_tensor_desc_t residual_channel_scale;
  tt_iree_ttex_tensor_desc_t residual_channel_bias;
  float residual_common_scale;
} tt_iree_ttex_matmul_like_desc_t;

typedef struct tt_iree_ttex_conv2d_desc_t {
  tt_iree_ttex_tensor_desc_t input;
  tt_iree_ttex_tensor_desc_t filter;
  tt_iree_ttex_tensor_desc_t output;
  uint32_t kernel_h;
  uint32_t kernel_w;
  uint32_t stride_h;
  uint32_t stride_w;
  uint32_t dilation_h;
  uint32_t dilation_w;
  uint32_t padding_top;
  uint32_t padding_bottom;
  uint32_t padding_left;
  uint32_t padding_right;
  uint32_t groups;
  uint32_t epilogue_flags;
  float epilogue_scale;
  float epilogue_bias;
  iree_host_size_t epilogue_channel_count;
  const float *epilogue_scales;
  const float *epilogue_biases;
  tt_iree_ttex_tensor_desc_t epilogue_mean;
  tt_iree_ttex_tensor_desc_t epilogue_channel_scale;
  tt_iree_ttex_tensor_desc_t epilogue_channel_bias;
  float epilogue_common_scale;
} tt_iree_ttex_conv2d_desc_t;

typedef struct tt_iree_ttex_padded_copy_desc_t {
  tt_iree_ttex_tensor_desc_t source;
  tt_iree_ttex_tensor_desc_t destination;
} tt_iree_ttex_padded_copy_desc_t;

typedef struct tt_iree_ttex_max_pool_2d_desc_t {
  tt_iree_ttex_tensor_desc_t input;
  tt_iree_ttex_tensor_desc_t output;
  uint32_t kernel_h;
  uint32_t kernel_w;
  uint32_t stride_h;
  uint32_t stride_w;
  uint32_t dilation_h;
  uint32_t dilation_w;
  uint32_t padding_top;
  uint32_t padding_bottom;
  uint32_t padding_left;
  uint32_t padding_right;
} tt_iree_ttex_max_pool_2d_desc_t;

typedef struct tt_iree_ttex_global_sum_desc_t {
  tt_iree_ttex_tensor_desc_t input;
  tt_iree_ttex_tensor_desc_t sum;
  tt_iree_ttex_tensor_desc_t divisor;
  uint32_t reduce_h;
  uint32_t reduce_w;
  float divisor_value;
} tt_iree_ttex_global_sum_desc_t;

typedef struct tt_iree_ttex_scalar_div_desc_t {
  tt_iree_ttex_tensor_desc_t input;
  tt_iree_ttex_tensor_desc_t divisor;
  tt_iree_ttex_tensor_desc_t output;
} tt_iree_ttex_scalar_div_desc_t;

typedef struct tt_iree_ttex_linear_desc_t {
  tt_iree_ttex_tensor_desc_t input;
  tt_iree_ttex_tensor_desc_t weights;
  tt_iree_ttex_tensor_desc_t bias;
  tt_iree_ttex_tensor_desc_t output;
  uint32_t m;
  uint32_t n;
  uint32_t k;
} tt_iree_ttex_linear_desc_t;

// ---------------------------------------------------------------------------
// v23 D2M program list. Field semantics match the D2M* tables in
// tt_executable_def.fbs. Arrays are borrowed; they must stay alive until the
// builder returns.
// ---------------------------------------------------------------------------

typedef enum tt_iree_ttex_d2m_buffer_kind_e {
  TT_IREE_TTEX_D2M_BUFFER_HOST = 0,
  TT_IREE_TTEX_D2M_BUFFER_DRAM = 1,
  TT_IREE_TTEX_D2M_BUFFER_L1 = 2,
} tt_iree_ttex_d2m_buffer_kind_e;

typedef enum tt_iree_ttex_d2m_kernel_arg_type_e {
  TT_IREE_TTEX_D2M_ARG_CB_PORT = 0,
  TT_IREE_TTEX_D2M_ARG_BUFFER_ADDRESS = 1,
  TT_IREE_TTEX_D2M_ARG_LOCAL_SEMAPHORE = 2,
  TT_IREE_TTEX_D2M_ARG_NAMED_ARGUMENT = 3,
  TT_IREE_TTEX_D2M_ARG_GLOBAL_SEMAPHORE = 4,
  TT_IREE_TTEX_D2M_ARG_SCALAR = 5,
  TT_IREE_TTEX_D2M_ARG_TENSOR_ACCESSOR_ARGS = 6,
} tt_iree_ttex_d2m_kernel_arg_type_e;

typedef enum tt_iree_ttex_d2m_kernel_type_e {
  TT_IREE_TTEX_D2M_KERNEL_DATA_MOVEMENT = 0,
  TT_IREE_TTEX_D2M_KERNEL_COMPUTE = 1,
} tt_iree_ttex_d2m_kernel_type_e;

typedef enum tt_iree_ttex_d2m_command_type_e {
  TT_IREE_TTEX_D2M_COMMAND_HOST_ALLOC = 0,
  TT_IREE_TTEX_D2M_COMMAND_CREATE_BUFFER = 1,
  TT_IREE_TTEX_D2M_COMMAND_DEALLOCATE_BUFFER = 2,
  TT_IREE_TTEX_D2M_COMMAND_WRITE_BUFFER = 3,
  TT_IREE_TTEX_D2M_COMMAND_READ_BUFFER = 4,
  TT_IREE_TTEX_D2M_COMMAND_HOST_COPY = 5,
  TT_IREE_TTEX_D2M_COMMAND_ENQUEUE_PROGRAM = 6,
  TT_IREE_TTEX_D2M_COMMAND_FINISH = 7,
} tt_iree_ttex_d2m_command_type_e;

typedef struct tt_iree_ttex_d2m_core_range_t {
  int32_t y, x, size_y, size_x;
} tt_iree_ttex_d2m_core_range_t;

typedef struct tt_iree_ttex_d2m_sharded_config_t {
  uint64_t size;
  uint64_t page_size;
  iree_host_size_t shard_core_range_count;
  const tt_iree_ttex_d2m_core_range_t *shard_core_ranges;
  int32_t shard_shape[2];
  int32_t page_shape[2];
  int32_t tensor_shape_in_pages[2];
  iree_host_size_t dist_rank;
  const uint32_t *dist_tensor_shape_in_pages;
  const uint32_t *dist_shard_shape_in_pages;
  iree_host_size_t dist_core_count;
  const int32_t *dist_cores; // dist_core_count (y, x) pairs
} tt_iree_ttex_d2m_sharded_config_t;

typedef struct tt_iree_ttex_d2m_interleaved_config_t {
  uint64_t size;
  uint64_t page_size;
} tt_iree_ttex_d2m_interleaved_config_t;

typedef struct tt_iree_ttex_d2m_cb_config_t {
  iree_host_size_t core_range_count;
  const tt_iree_ttex_d2m_core_range_t *core_ranges;
  uint64_t total_size;
  uint64_t page_size;
  uint64_t num_buffers;
} tt_iree_ttex_d2m_cb_config_t;

typedef struct tt_iree_ttex_d2m_buffer_desc_t {
  uint8_t kind; // tt_iree_ttex_d2m_buffer_kind_e
  uint64_t address;
  uint8_t data_type; // D2MDataType
  iree_host_size_t rank;
  const int64_t *shape;        // host buffers
  const int64_t *host_strides; // host buffers
  uint64_t host_volume;
  uint32_t element_size;
  const tt_iree_ttex_d2m_sharded_config_t *sharded;         // may be NULL
  const tt_iree_ttex_d2m_interleaved_config_t *interleaved; // may be NULL
  const tt_iree_ttex_d2m_cb_config_t *circular_buffer;      // may be NULL
} tt_iree_ttex_d2m_buffer_desc_t;

typedef struct tt_iree_ttex_d2m_kernel_arg_t {
  uint8_t type; // tt_iree_ttex_d2m_kernel_arg_type_e
  uint32_t operand_index;
} tt_iree_ttex_d2m_kernel_arg_t;

typedef struct tt_iree_ttex_d2m_kernel_desc_t {
  const char *symbol;
  const char *source;
  uint8_t type; // tt_iree_ttex_d2m_kernel_type_e
  iree_host_size_t core_range_count;
  const tt_iree_ttex_d2m_core_range_t *core_ranges;
  uint8_t dm_processor;
  uint8_t noc_index;
  uint8_t math_fidelity;
  bool fp32_dest_acc_en;
  bool dst_full_sync_en;
  bool math_approx_mode;
  iree_host_size_t unpack_to_dest_mode_count;
  const uint8_t *unpack_to_dest_mode;
  iree_host_size_t ct_arg_count;
  const tt_iree_ttex_d2m_kernel_arg_t *ct_args;
  iree_host_size_t common_rt_arg_count;
  const tt_iree_ttex_d2m_kernel_arg_t *common_rt_args;
  iree_host_size_t rt_arg_count;
  const tt_iree_ttex_d2m_kernel_arg_t *rt_args;
} tt_iree_ttex_d2m_kernel_desc_t;

// D2MProgramDef.args entry of a local semaphore arg.
#define TT_IREE_TTEX_D2M_NO_BUFFER 0xFFFFFFFFu

typedef struct tt_iree_ttex_d2m_program_desc_t {
  iree_host_size_t arg_count;
  const uint32_t *args;
  // arg_count initial values of local semaphore args, or NULL without any.
  const uint32_t *semaphore_initial_values;
  // Indices into args of the written buffers. Emitted only when
  // written_args_known is set.
  bool written_args_known;
  iree_host_size_t written_arg_count;
  const uint32_t *written_args;
  iree_host_size_t cb_count;
  const uint32_t *cb_ports;
  const uint32_t *cb_buffers;
  iree_host_size_t kernel_count;
  const tt_iree_ttex_d2m_kernel_desc_t *kernels;
} tt_iree_ttex_d2m_program_desc_t;

typedef struct tt_iree_ttex_d2m_command_t {
  uint8_t type; // tt_iree_ttex_d2m_command_type_e
  uint32_t src;
  uint32_t dst;
  uint32_t program;
} tt_iree_ttex_d2m_command_t;

typedef struct tt_iree_ttex_d2m_binding_ref_t {
  uint32_t binding;
  // Push-constant ordinal + 1 added to byte_offset; 0 for none.
  uint16_t byte_offset_constant;
  uint64_t byte_offset;
  uint64_t byte_length;
} tt_iree_ttex_d2m_binding_ref_t;

typedef struct tt_iree_ttex_d2m_program_list_desc_t {
  iree_host_size_t buffer_count;
  const tt_iree_ttex_d2m_buffer_desc_t *buffers;
  iree_host_size_t input_count;
  const uint32_t *inputs;
  const tt_iree_ttex_d2m_binding_ref_t *input_bindings;
  iree_host_size_t output_count;
  const uint32_t *outputs;
  const tt_iree_ttex_d2m_binding_ref_t *output_bindings;
  iree_host_size_t program_count;
  const tt_iree_ttex_d2m_program_desc_t *programs;
  iree_host_size_t command_count;
  const tt_iree_ttex_d2m_command_t *commands;
} tt_iree_ttex_d2m_program_list_desc_t;

// Describes a single entry point to be serialized into a TTEX blob.
// v17 BF16 storage, explicit IR rounding, device FP32 contraction accumulation.
// Slots 0/1 are matrix operands, 2 is output; remaining slots are epilogue
// inputs. A rank-zero slot is absent. This ABI never routes through host math.
#define TT_IREE_BF16_NATIVE_TENSOR_COUNT 14u
typedef struct tt_iree_ttex_bf16_native_desc_t {
  uint8_t operation_kind; // one of the existing descriptor dispatch kinds
  uint32_t m, n, k;
  tt_iree_ttex_tensor_desc_t tensors[TT_IREE_BF16_NATIVE_TENSOR_COUNT];
} tt_iree_ttex_bf16_native_desc_t;

// Field semantics match EntryPointDef in tt_executable_def.fbs.
typedef struct tt_iree_ttex_entry_point_desc_t {
  const char *name; // null-terminated, may be NULL (defaults to "")
  uint16_t constant_count;
  uint16_t binding_count;
  uint64_t flags;
  uint32_t workgroup_size[3]; // [x, y, z]
  uint32_t builtin_program;   // BuiltinProgram enum value
  uint32_t builtin_m_tiles;   // static matmul M tile count, 0 if dynamic/unused
  uint32_t builtin_n_tiles;   // static matmul N tile count, 0 if dynamic/unused
  uint32_t builtin_k_tiles;   // static matmul K tile count, 0 if dynamic/unused
  uint8_t dispatch_kind;      // tt_iree_ttex_dispatch_kind_e
  tt_iree_ttex_matmul_like_desc_t matmul_like;
  tt_iree_ttex_conv2d_desc_t conv2d;
  tt_iree_ttex_padded_copy_desc_t padded_copy;
  tt_iree_ttex_max_pool_2d_desc_t max_pool;
  tt_iree_ttex_global_sum_desc_t global_sum;
  tt_iree_ttex_scalar_div_desc_t scalar_div;
  tt_iree_ttex_linear_desc_t linear;
  tt_iree_ttex_bf16_native_desc_t bf16_native;
  const tt_iree_ttex_aot_kernel_bundle_desc_t *aot_kernel_bundle;
  const tt_iree_spatial_plan_t *spatial_plan;
  // v23 D2M program list; required for D2M_PROGRAM_LIST entries.
  const tt_iree_ttex_d2m_program_list_desc_t *d2m;
} tt_iree_ttex_entry_point_desc_t;

// Builds a complete TTEX FlatBuffer from the given entry point descriptors.
//
// The resulting bytes are allocated via |allocator| and returned in |out_data|.
// Caller must free with iree_allocator_free(allocator, out_data->data).
//
// The blob will:
//   - Have file_identifier "TTEX"
//   - Pass flatcc verify_as_root()
//   - Contain |entry_point_count| EntryPointDef entries
iree_status_t tt_iree_build_ttex_executable_def(
    iree_allocator_t allocator, iree_host_size_t entry_point_count,
    const tt_iree_ttex_entry_point_desc_t *entry_points,
    iree_byte_span_t *out_data);

// Builds a TTEX blob with an explicit version, including opt-in v19 spatial
// contracts or v20 BF16 batches. The default remains v18.
iree_status_t tt_iree_build_ttex_executable_def_with_version(
    iree_allocator_t allocator, uint32_t version,
    iree_host_size_t entry_point_count,
    const tt_iree_ttex_entry_point_desc_t *entry_points,
    iree_byte_span_t *out_data);

#ifdef __cplusplus
}
#endif

#endif // IREE_SCHEMA_TT_EXECUTABLE_BUILDER_UTIL_H_
