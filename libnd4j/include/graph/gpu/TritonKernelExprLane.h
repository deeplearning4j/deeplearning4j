/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_TRITON_KERNEL_EXPR_LANE_H
#define LIBND4J_TRITON_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/common.h>

#include <string>
#include <vector>

// The Triton lane's whole public surface. Its tables (one ExprLaneTable and
// one TensorLaneTable) are registered once with the central dispatcher under
// kernelspec::kEngineTriton, so admission and coverage never come through
// here: GraphBackend's defaults reach them by engine name. What stays is the
// module driver the compile path calls once per admitted dispatch or chained
// range: the central dispatcher emits each of its stages through this lane's
// section-5 interface (TritonKernelExprLane.cpp) into one TTIR module.

namespace sd {
namespace graph {

// Every stage one dispatch (or chained range) runs as, in launch order: one
// TTIR module per stage, each owning its MLIRContext until the caller compiles
// it and releases it (releaseTritonIRModule), and the scratch the stages
// exchange through (TritonKernelArg::Kind::SCRATCH arguments index it).
struct TritonStagedDispatch {
  std::vector<TritonIRModule> stages;
  std::vector<kernelspec::KernelScratch> scratch;
  // The random draws one execution consumes (RowDispatch::randomDrawCount):
  // the runtime advances the RUNTIME_STATE generator by it once per execution.
  LongType randomDrawCount = 0;
  // The order the stage kernels launch in (kernelspec::stageLaunchOrder): each index into `stages`, a stage
  // loop's range repeated in place. One module per stage, however many times it launches.
  std::vector<size_t> launchOrder;
  // The planned DispatchKernel (carries shapeTableInput and memberArguments for
  // ADR-0194 R1 unified range SHAPE_TABLE binding).
  kernelspec::DispatchKernel rangeKernel;
};

// Empty iff the Triton tables translate every primitive `members` reach:
// admitDispatch for one member, admitDispatchRange (the range chains, and
// every member is translated) for more. Never builds IR.
SD_LIB_HIDDEN std::string tritonRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                               const std::vector<LongType>& segmentOutputs);

// Fast variant for callers (TritonSegmentPlanner::planCompileSegment) where every
// member has already passed single-member Triton admission and `plan` was already
// produced by kernelspec::planDispatchRange(members, segmentOutputs). Performs the
// exact same range-level checks without repeating per-member admitDispatch or
// re-running planDispatchRange.
SD_LIB_HIDDEN std::string tritonAdmittedRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                                       const std::vector<LongType>& segmentOutputs,
                                                       const kernelspec::DispatchRangePlan& plan);

// Emits every stage of `members` (one dispatch, or the chained range
// planDispatchRange plans) through kernelspec::emitDispatchStage /
// emitDispatchRangeStage. memberSlots[m] is member m's plan slot (the
// RUNTIME_STATE generator's owner); segmentOutputs as planDispatchRange takes
// them; kernelPrefix makes the kernel symbols unique. Empty, or why not.
SD_LIB_HIDDEN std::string emitTritonStages(const std::vector<kernelspec::RowDispatch>& members,
                                           const std::vector<int>& memberSlots,
                                           const std::vector<LongType>& segmentOutputs,
                                           const std::string& kernelPrefix, TritonStagedDispatch& out);

// Erases a stage's module and frees the MLIRContext that owns it.
SD_LIB_HIDDEN void releaseTritonIRModule(TritonIRModule& module);

#ifdef SD_CUDA
// CUDA-only direct-PTX super-kernel specs for cross-VIEW_TICK segment fusions
// (Hyper-Connections grouped RMSNorm + scale + dual FP32/BF16 output, HC mix
// sigmoid-mul-mean-cast, and HC residual combine).
struct CudaGroupedRmsNormFusedSpec {
  TritonKernelArg xArg;
  bool hasGamma = false;
  TritonKernelArg gammaArg;
  bool hasScale = false;
  TritonKernelArg scaleArg;
  int64_t scaleRows = 1;
  bool writeFp32Out = true;
  TritonKernelArg fp32OutArg;
  bool writeCastOut = false;
  TritonKernelArg castOutArg;
  int64_t rows = 0;
  int64_t cols = 0;
  int blockThreads = 256;
  float epsilon = 1e-6f;
};

struct CudaHcMixReduceMeanSpec {
  TritonKernelArg xArg;
  TritonKernelArg gateArg;
  TritonKernelArg outArg;
  int64_t outerN = 0;
  int64_t redCols = 0;
  int64_t innerStride = 1;
};

struct CudaHcCombineSpec {
  TritonKernelArg resArg;
  TritonKernelArg blkArg;
  bool hasInject = false;
  bool injectPreScaled = false;
  TritonKernelArg injArg;
  float injScale = 2.0f;
  TritonKernelArg outArg;
  int64_t outerN = 0;
  int64_t hc = 0;
  int64_t innerD = 0;
};

// CUDA-only direct-PTX super-kernel for QSA compressed-key block pooling + RMSNorm,
// optionally fused with the preceding raw key-cache scatter update (gather + [cast] + where).
struct CudaQsaPoolRmsNormSpec {
  bool hasCacheUpdate = false;
  TritonKernelArg cacheInArg;   // [B, kvLen, cols] (BF16/FP16/FP32)
  TritonKernelArg kRawArg;      // [B, sq, cols] (BF16/FP16/FP32), used when hasCacheUpdate
  TritonKernelArg relIdxArg;    // [kvLen] (INT64/INT32), used when hasCacheUpdate
  TritonKernelArg isNewArg;     // [kvLen] or [1, kvLen, 1] (BOOL), used when hasCacheUpdate
  TritonKernelArg cacheOutArg;  // [B, kvLen, cols] (same dtype as cacheInArg), used when hasCacheUpdate
  bool hasGamma = false;
  TritonKernelArg gammaArg;     // [cols] (BF16/FP16/FP32)
  TritonKernelArg outArg;       // [B, nBlocks, 1, cols] (BF16/FP16/FP32)
  int64_t batch = 1;
  int64_t kvLen = 0;
  int64_t sq = 0;
  int64_t nBlocks = 0;
  int64_t compressRatio = 1;
  int64_t cols = 0;
  float epsilon = 1e-6f;
};

SD_LIB_HIDDEN bool emitCudaGroupedRmsNormFusedPtx(const CudaGroupedRmsNormFusedSpec& spec,
                                                  const std::string& kernelPrefix,
                                                  TritonIRModule& out);
SD_LIB_HIDDEN bool emitCudaHcMixReduceMeanPtx(const CudaHcMixReduceMeanSpec& spec,
                                              const std::string& kernelPrefix,
                                              TritonIRModule& out);
SD_LIB_HIDDEN bool emitCudaHcCombinePtx(const CudaHcCombineSpec& spec,
                                        const std::string& kernelPrefix,
                                        TritonIRModule& out);
SD_LIB_HIDDEN bool emitCudaQsaPoolRmsNormPtx(const CudaQsaPoolRmsNormSpec& spec,
                                             const std::string& kernelPrefix,
                                             TritonIRModule& out);
#endif

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON

#endif  // LIBND4J_TRITON_KERNEL_EXPR_LANE_H
