/* ******************************************************************************
 * Copyright (c) 2026
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_GRAPH_GPU_CUDA_LEAF_SOURCE_H
#define LIBND4J_GRAPH_GPU_CUDA_LEAF_SOURCE_H

#include <string>

namespace sd {
namespace graph {

// ADR-0196: CUDA C definitions of the project's log10 / log2 leaves for the JIT lanes that compile CUDA C (NVRTC, and
// the PTX lane's NVRTC-compiled libm module):
//   __device__ __forceinline__ float  sd_log10f(float x);
//   __device__ __forceinline__ double sd_log10(double x);
//   __device__ __forceinline__ float  sd_log2f(float x);
//   __device__ __forceinline__ double sd_log2(double x);
// Printed once per process from math/LogarithmCompositions.h's composeLogarithmInBase<W> over CudaSourceCompositionLane
// (CudaLeafSource.cpp): one statement per lane primitive, in the composition's own order, each float operation the
// explicit round-to-nearest intrinsic native's ScalarCompositionLane uses on the device (__fadd_rn, __fmul_rn,
// __fdiv_rn, ...; __d*_rn at binary64), every constant the same host rounding of the same literal. So the JIT leaf and
// native CUDA's sd_log{10,2}_raw are the same operation sequence and return the same bits, and no compile option can
// contract them (an explicit _rn intrinsic is never fused, --fmad=false aside). Self-contained text: only CUDA
// built-ins, no header, because NVRTC runs with no include path (NvrtcKernelExprLane.h prelude()).
const std::string& cudaLogarithmLeafDefinitions();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_GPU_CUDA_LEAF_SOURCE_H
