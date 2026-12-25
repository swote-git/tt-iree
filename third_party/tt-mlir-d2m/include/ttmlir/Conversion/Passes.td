// SPDX-FileCopyrightText: (c) 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#ifndef TTMLIR_CONVERSION_PASSES
#define TTMLIR_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def TTIRToTTIRDecomposition: Pass<"ttir-to-ttir-decomposition", "::mlir::ModuleOp"> {
  let summary = "Decomposes TTIR operations into simpler TTIR operations.";
  let constructor = "createTTIRToTTIRDecompositionPass()";
  let dependentDialects = ["mlir::tt::ttir::TTIRDialect"];

  let options = [
    Option<"decompConfig", "config", "::mlir::tt::DecompMode", /*default=*/"::mlir::tt::DecompMode::TTNN",
           "Decomposition configuration for different backends",
           [{::llvm::cl::values(
             clEnumValN(::mlir::tt::DecompMode::TTNN, "ttnn",
                        "Default configuration for TTNN backend"),
             clEnumValN(::mlir::tt::DecompMode::TTMetal, "ttmetal",
                        "Configuration for TTMetal backend"),
             clEnumValN(::mlir::tt::DecompMode::CPUFallback, "cpu-fallback",
                        "Configuration for CPU fallback path")
           )}]>
  ];
}

def TTIRToD2M: Pass<"ttir-to-d2m", "::mlir::ModuleOp"> {
  let summary = "Convert named TTIR operations to their D2M form.";
  let description = [{
    This pass converts ttir "named" ops to a nested d2m.generic/linalg.generic structure, with
    d2m.generic denoting the available degrees of parallelism across a grid of cores
    and linalg.generic adding another level of nesting for a single core's data movement/compute
    task. This conversion will do an appropriate decomposition of the original op
    into lower-level tiled/blocked ops.
    Additionally it handles layout transitions from the original graph on tensors, to tensors
    with a ttcore.metal_layout encoding attribute.  This enables ops to override the default layout
    if needed.
    Example:
    ```mlir
      %0 = ttir.empty() : tensor<256x1024xf32>
      %1 = "ttir.matmul"(%arg0, %arg1, %0) : (tensor<256x768xf32>, tensor<768x1024xf32>, tensor<256x1024xf32>) -> tensor<256x1024xf32>
    ```
    becomes (post-canonicalization)
    ```mlir
      #l1_ = #ttcore.memory_space<l1>
      #map = affine_map<(d0, d1, d2) -> (d0, d2)>
      #map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
      #map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
      #parallel = #ttcore.iterator_type<parallel>
      #reduction = #ttcore.iterator_type<reduction>
      #layout = #ttcore.metal_layout<(d0, d1) -> (d0, d1), undef, <1x1>, memref<8x24x!ttcore.tile<32x32, f32>, #l1_>>
      #layout1 = #ttcore.metal_layout<(d0, d1) -> (d0, d1), undef, <1x1>, memref<24x32x!ttcore.tile<32x32, f32>, #l1_>>
      #layout2 = #ttcore.metal_layout<(d0, d1) -> (d0, d1), undef, <1x1>, memref<8x32x!ttcore.tile<32x32, f32>, #l1_>>
      %0 = d2m.empty() : tensor<256x768xf32, #layout>
      %1 = "d2m.to_layout"(%arg0, %0) : (tensor<256x768xf32>, tensor<256x768xf32, #layout>) -> tensor<256x768xf32, #layout>
      %2 = d2m.empty() : tensor<768x1024xf32, #layout1>
      %3 = "d2m.to_layout"(%arg1, %2) : (tensor<768x1024xf32>, tensor<768x1024xf32, #layout1>) -> tensor<768x1024xf32, #layout1>
      %4 = d2m.empty() : tensor<256x1024xf32, #layout2>
      %5 = d2m.generic {grid = #ttcore.grid<1x1>, indexing_maps = [#map, #map1, #map2], iterator_types = [#parallel, #parallel, #reduction], threads = [#d2m.thread<compute>]}
          ins(%1, %3 : tensor<256x768xf32, #layout>, tensor<768x1024xf32, #layout1>)
          outs(%4 : tensor<256x1024xf32, #layout2>)  {
      ^compute0(%cb0: memref<8x24x!ttcore.tile<32x32, f32>, #l1_>, %cb1: memref<24x32x!ttcore.tile<32x32, f32>, #l1_>, %cb2: memref<8x32x!ttcore.tile<32x32, f32>, #l1_>):
        "d2m.tile_matmul_block"(%cb0, %cb1, %cb2) : (memref<8x24x!ttcore.tile<32x32, f32>, #l1_>, memref<24x32x!ttcore.tile<32x32, f32>, #l1_>, memref<8x32x!ttcore.tile<32x32, f32>, #l1_>) -> ()
      } : tensor<256x1024xf32, #layout2>
      %6 = d2m.empty() : tensor<256x1024xf32>
      %7 = "d2m.to_layout"(%5, %6) : (tensor<256x1024xf32, #layout2>, tensor<256x1024xf32>) -> tensor<256x1024xf32>
    ```
  }];
  let dependentDialects = ["mlir::tt::ttir::TTIRDialect", "mlir::tt::d2m::D2MDialect", "mlir::linalg::LinalgDialect"];
  let constructor = "createTTIRToD2MPass()";
  let options = [
      Option<"defaultInputMemSpace", "default-input-memspace", "ttcore::MemorySpace", /*default=*/"ttcore::MemorySpace::DeviceL1", "Set default memspace for input tensors",
          [{::llvm::cl::values(
            clEnumValN(ttcore::MemorySpace::DeviceL1, "l1", "L1"),
            clEnumValN(ttcore::MemorySpace::DeviceDRAM, "dram", "DRAM")
          )}]>,
      Option<"defaultOutputMemSpace", "default-output-memspace", "ttcore::MemorySpace", /*default=*/"ttcore::MemorySpace::DeviceL1", "Set default memspace for output tensors",
          [{::llvm::cl::values(
            clEnumValN(ttcore::MemorySpace::DeviceL1, "l1", "L1"),
            clEnumValN(ttcore::MemorySpace::DeviceDRAM, "dram", "DRAM")
          )}]>,
      Option<"collapseTensorsTo2D", "collapse-tensors-2d", "bool", /*default=*/"true", "Default collapse all tensors to 2D">,
      Option<"ttnnMode", "ttnn-mode", "bool", /*default=*/"false", "Enable translation of TTNN Tensors">,
      Option<"enableMulticastInference", "enable-multicast-inference", "bool", /*default=*/"true", "Enable automatic multicast inference for reduction operations">,
  ];
}

def ConvertLinalgToD2M: Pass<"convert-linalg-to-d2m", "::mlir::ModuleOp"> {
  let summary = "Convert top-level linalg ops on tensors to D2M generic form.";
  let description = [{
    Linalg ingress into the D2M pipeline, e.g. for the bodies of IREE
    dispatches. Top-level (host tensor) linalg ops are lowered into the
    d2m.generic / linalg.generic tile-compute nesting that TTIRToD2M produces,
    with d2m.to_layout boundaries around host tensors. Linalg ops already
    nested in a d2m.generic are left alone.

    The pass first normalizes the IR at the tensor level:
    - linalg.softmax is decomposed and named structured ops are generalized
      (linalg.fill and linalg.transpose stay named);
    - contractions are interchanged to loops (batch..., m, n, k);
    - a reduction `combiner(f(ins), out)` is split into an elementwise generic
      computing f and a reduction of it, and its output gets keep-dim form;
    - input maps are brought into broadcast-identity form (result i is d_i or
      0), transposing operands and inserting unit dims as needed;
    - an elementwise generic with a permuted output map is computed in loop
      order and transposed;
    - rank-1 elementwise generics are computed on a 2-D view.

    It then converts:
    - elementwise generics (arith/math body ops, truncf/extf as tile_typecast,
      scalar constants as tile_fill, broadcast operands via tile_bcast);
    - contractions `out + a * b` (optionally extf'd) with a zero-filled init
      into tile_matmul generics, including transposed B;
    - sum/max reductions over the last one or two dims with an identity init
      into tile_reduce_{sum,max} generics with a scaler and OOB masking;
    - tensor.expand_shape/collapse_shape into ttir.reshape, linalg.transpose
      into ttir.permute and remaining fills into ttir.full, which TTIRToD2M
      lowers later in the pipeline.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::math::MathDialect",
    "mlir::tensor::TensorDialect",
    "mlir::tt::d2m::D2MDialect",
    "mlir::tt::ttcore::TTCoreDialect",
    "mlir::tt::ttir::TTIRDialect"
  ];
  let constructor = "createConvertLinalgToD2MPass()";
  let options = [
      Option<"defaultInputMemSpace", "default-input-memspace", "ttcore::MemorySpace", /*default=*/"ttcore::MemorySpace::DeviceL1", "Set default memspace for input tensors",
          [{::llvm::cl::values(
            clEnumValN(ttcore::MemorySpace::DeviceL1, "l1", "L1"),
            clEnumValN(ttcore::MemorySpace::DeviceDRAM, "dram", "DRAM")
          )}]>,
      Option<"defaultOutputMemSpace", "default-output-memspace", "ttcore::MemorySpace", /*default=*/"ttcore::MemorySpace::DeviceL1", "Set default memspace for output tensors",
          [{::llvm::cl::values(
            clEnumValN(ttcore::MemorySpace::DeviceL1, "l1", "L1"),
            clEnumValN(ttcore::MemorySpace::DeviceDRAM, "dram", "DRAM")
          )}]>,
      Option<"enableMulticastInference", "enable-multicast-inference", "bool", /*default=*/"true", "Enable automatic multicast inference for reduction operations">
  ];
}

def ArithToD2MTileOps : Pass<"arith-to-d2m-tile-ops", "::mlir::ModuleOp"> {
  let summary = "Convert Arith to D2M Tile ops dialect.";
  let description = [{
    Take arith ops that operate over tiles and convert them to d2m tile ops.
    ```mlir
    %0 = arith.negf %arg0 : !ttcore.tile<32x32, f32>
    ```
    Becomes:
    ```mlir
    %0 = "d2m.tile_negative"(%arg0) : (!ttcore.tile<32x32, f32>) -> !ttcore.tile<32x32, f32>
    ```
  }];
  let dependentDialects = ["mlir::tt::d2m::D2MDialect", "mlir::linalg::LinalgDialect"];
  let constructor = "createConvertArithToD2MTileOpsPass()";
}

def MathToD2MTileOps : Pass<"math-to-d2m-tile-ops", "::mlir::ModuleOp"> {
  let summary = "Convert Math to D2M Tile ops dialect.";
  let description = [{
    Take math ops that operate over tiles and convert them to d2m tile ops.
    ```mlir
    %0 = math.abs %arg0 : !ttcore.tile<32x32, f32>
    ```
    Becomes:
    ```mlir
    %0 = "d2m.tile_abs"(%arg0) : (!ttcore.tile<32x32, f32>) -> !ttcore.tile<32x32, f32>
    ```
  }];
  let dependentDialects = ["mlir::tt::d2m::D2MDialect", "mlir::linalg::LinalgDialect"];
  let constructor = "createConvertMathToD2MTileOpsPass()";
}

def ConvertD2MToTTMetal: Pass<"convert-d2m-to-ttmetal", "::mlir::ModuleOp"> {
  let summary = "Convert D2M dialect to TTMetal dialect.";
  let constructor = "createConvertD2MToTTMetalPass()";
  let dependentDialects = ["mlir::tt::d2m::D2MDialect", "mlir::tt::ttmetal::TTMetalDialect", "mlir::tt::ttkernel::TTKernelDialect"];
  let options = [
    Option<"mathFidelity", "math-fidelity", "mlir::tt::ttmetal::MathFidelity",
           /*default=*/"mlir::tt::ttmetal::MathFidelity::HiFi4",
           "Set the math fidelity for compute kernels",
           [{::llvm::cl::values(
             clEnumValN(mlir::tt::ttmetal::MathFidelity::LoFi, "LoFi", "LoFi"),
             clEnumValN(mlir::tt::ttmetal::MathFidelity::HiFi2, "HiFi2", "HiFi2"),
             clEnumValN(mlir::tt::ttmetal::MathFidelity::HiFi3, "HiFi3", "HiFi3"),
             clEnumValN(mlir::tt::ttmetal::MathFidelity::HiFi4, "HiFi4", "HiFi4")
           )}]>
  ];
}

def ConvertD2MToTTKernel: Pass<"convert-d2m-to-ttkernel", "::mlir::func::FuncOp"> {
  let summary = "Convert D2M dialect to TTKernel dialect.";
  let constructor = "createConvertD2MToTTKernelPass()";
  let dependentDialects = ["mlir::tt::d2m::D2MDialect", "mlir::tt::ttmetal::TTMetalDialect", "mlir::tt::ttkernel::TTKernelDialect", "mlir::arith::ArithDialect"];
  let options = [
    Option<"ttnnMode", "ttnn-mode", "bool", /*default=*/"false", "Enable TTNN mode">,
    Option<"forceCompileTimeArgs", "force-compile-time-args", "bool", /*default=*/"false",
           "Force uniform D2M kernel arguments into compile-time args when legal for CRTA performance comparison.">
  ];
}

def ConvertTTKernelToEmitC : Pass<"convert-ttkernel-to-emitc", "::mlir::func::FuncOp"> {
  let summary = "Convert TTKernel dialect to EmitC dialect.";
  let dependentDialects = ["mlir::emitc::EmitCDialect", "mlir::func::FuncDialect",
                           "mlir::tt::ttkernel::TTKernelDialect"];
}

def RemoveDeadEmitCExpressions : Pass<"remove-dead-emitc-expressions", "::mlir::func::FuncOp"> {
  let summary = "Remove unused side-effect-free EmitC operations.";
  let description = [{
    Remove unused EmitC operations that implement CExpressionInterface or wrap
    expression bodies in emitc.expression and report no side effects. Also
    remove EmitC variables whose only uses are writes, together with the dead
    assignments. This covers pure C expression fragments and write-only locals
    that MLIR's generic DCE cannot see because EmitC models expression effects
    through CExpressionInterface and variables carry memory effects.
  }];
  let constructor = "createRemoveDeadEmitCExpressionsPass()";
  let dependentDialects = ["mlir::emitc::EmitCDialect"];
}

#endif // TTMLIR_CONVERSION_PASSES
