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

#ifndef LIBND4J_TRITON_IR_BUILDER_INTERNAL_H
#define LIBND4J_TRITON_IR_BUILDER_INTERNAL_H

#include <config.h>

#if HAVE_TRITON

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <system/Environment.h>
#include <system/common.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef SD_CUDA
#include <cuda_runtime.h>
#endif

// MLIR core
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>

// Triton MLIR dialect
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/IR/Types.h>

// Standard MLIR dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>

namespace sd {
namespace graph {
namespace ir_builder_internal {

// ─── Utility helpers ────────────────────────────────────────────────────────

inline int nextPow2AtLeastOne(int value) {
  if (value <= 1) return 1;
  int p = 1;
  while (p < value && p < (1 << 30)) p <<= 1;
  return p;
}

inline int clampPow2(int value, int minPow2, int maxPow2) {
  int v = std::max(minPow2, std::min(value, maxPow2));
  if (v & (v - 1)) {
    int p = 1;
    while (p < v && p < (1 << 30)) p <<= 1;
    v = p;
  }
  if (v > maxPow2) v = maxPow2;
  if (v < minPow2) v = minPow2;
  return v;
}

// ─── Exact op-name keys ─────────────────────────────────────────────────────
//
// slot.ident.opName is the FlatNode opName (NativePlanCompiler copies the Java
// DifferentialFunction.opName()): a declared custom-op name, one of its
// DECLARE_SYN spellings, or a legacy op's Java name. Every emitter branch keys
// on the CANONICAL spelling returned by tritonOpKey: the declared primary name
// for custom ops, or the opName verbatim for legacy ops and for custom ops that
// have no synonym. Matching is exact and case-sensitive — no case folding, no
// '_' stripping, no substring tests — so distinct ops never collide (legacy
// scalar "pow" vs custom "Pow"; boolean "Equals"/"NotEquals" (eq_scalar /
// neq_scalar) vs elementwise "equals"/"not_equals"; "reduce_max" vs "maximum").
//
// The alias table maps each DECLARE_SYN spelling a capability table admits to
// its declared primary name. No canonical key appears as an alias, so the key
// is idempotent: tritonOpKey(tritonOpKey(x)) == tritonOpKey(x). A spelling that
// is not a declared name, a DECLARE_SYN or a Java opName never reaches a slot
// and has no entry here or in any branch.
inline const std::unordered_map<std::string, std::string>& tritonOpAliasTable() {
  // -fno-threadsafe-statics: build under call_once, like getOpTable().
  static std::once_flag once;
  static std::unordered_map<std::string, std::string>* table = nullptr;
  std::call_once(once, [] {
    auto* t = new std::unordered_map<std::string, std::string>{
        // Pairwise comparison (generic/broadcastable/equals.cpp).
        {"equal", "equals"},
        // Pairwise arithmetic (generic/broadcastable/*.cpp).
        {"Sub", "subtract"},
        {"sub", "subtract"},
        {"Mul", "multiply"},
        {"Div", "divide"},
        {"RDiv", "reversedivide"},
        {"RSub", "reversesubtract"},
        {"squareddifference", "squaredsubtract"},
        {"RealDiv", "realdiv"},
        // Copies / identity.
        {"set", "assign"},
        {"copy", "assign"},
        {"linear", "identity"},
        {"StopGradient", "stop_gradient"},
        // Matrix products (generic/blas/matmul.cpp, tensormmul.cpp).
        {"mMul", "matmul"},
        {"mmul", "matmul"},
        {"gemm", "matmul"},
        {"gemv", "matmul"},
        {"dot", "matmul"},
        {"tensordot", "tensormmul"},
        // Bias / dtype.
        {"bias_add", "biasadd"},
        {"Cast", "cast"},
        {"BitCast", "bitcast"},
        // Transforms.
        {"ClipByValue", "clipbyvalue"},
        {"floor", "Floor"},
        {"log1p", "Log1p"},
        // Shape / data movement.
        {"ParallelConcat", "concat"},
        {"concat_v2", "concat"},
        {"concatv2", "concat"},
        {"pack", "stack"},
        {"Pack", "stack"},
        {"unpack", "unstack"},
        {"reverse_v2", "reverse"},
        {"reshape_as", "reshapeas"},
        {"shape", "shape_of"},
        {"shape_n", "shapes_of"},
        {"zeroslike", "zeros_as"},
        {"zeros_like", "zeros_as"},
        {"filllike", "fill_as"},
        {"fill_like", "fill_as"},
        {"stridedslice", "strided_slice"},
        {"get_rows", "gather"},
        // LLM ops.
        {"gqa_attention", "grouped_query_attention"},
        {"alibi_position_bias", "apply_alibi"},
        {"quantized_mul_mat", "quantized_matmul"},
        // Pooling / normalization.
        {"AvgPool2D", "avgpool2d"},
        {"AvgPool", "avgpool2d"},
        {"avgpool", "avgpool2d"},
        {"MaxPool2D", "maxpool2d"},
        {"MaxPool", "maxpool2d"},
        {"maxpool", "maxpool2d"},
        {"local_response_normalization", "lrn"},
    };
    table = t;
  });
  return *table;
}

// Canonical key of a declared spelling (see tritonOpAliasTable).
inline std::string tritonOpKey(const std::string& opName) {
  const auto& aliases = tritonOpAliasTable();
  auto it = aliases.find(opName);
  return it == aliases.end() ? opName : it->second;
}

// Canonical key of a slot. Legacy slots (legacyOpType != 0) carry the legacy
// op's Java name, which is never a DECLARE_SYN spelling: return it verbatim so
// a legacy name cannot be redirected onto a custom op's key.
inline std::string tritonOpKey(const NativeSlot& slot) {
  if (slot.legacy.legacyOpType != 0) return slot.ident.opName;
  return tritonOpKey(slot.ident.opName);
}

inline bool isTritonStridedSliceOp(const NativeSlot& slot) {
  return tritonOpKey(slot) == "strided_slice";
}

inline bool isTritonStaticStridedSliceSupported(const NativeSlot& slot) {
  constexpr int kMaskArgCount = 5;
  if (!isTritonStridedSliceOp(slot) || slot.wiring.numInputs != 1 ||
      slot.args.iArgs == nullptr || slot.args.numIArgs <= kMaskArgCount) {
    return false;
  }

  const int payloadCount = slot.args.numIArgs - kMaskArgCount;
  if (payloadCount <= 0 || payloadCount % 3 != 0) return false;

  // The current emitter preserves rank, so axis-creating/removing forms remain
  // native ordered ranges. Negative/zero strides need the reverse-slice emitter,
  // which is likewise outside this section's supported contract.
  const LongType ellipsisMask = slot.args.iArgs[1];
  const LongType newAxisMask = slot.args.iArgs[3];
  const LongType shrinkAxisMask = slot.args.iArgs[4];
  if (ellipsisMask != 0 || newAxisMask != 0 || shrinkAxisMask != 0) return false;

  const int specRank = payloadCount / 3;
  const int strideOffset = kMaskArgCount + 2 * specRank;
  for (int d = 0; d < specRank; d++) {
    if (slot.args.iArgs[strideOffset + d] <= 0) return false;
  }
  return true;
}

// Resolves the geometry emitSliceSection bakes into IR for a native `slice` or
// `strided_slice` slot. Returns false, with the reason in `why`, for every form
// the baked geometry cannot represent: parameters supplied as tensors (their
// values may change between executions), mask forms that add or drop axes,
// non-positive strides, and parameters the native op itself rejects.
inline bool resolveStridedSliceParams(const NativeSlot& slot,
                                      const std::vector<LongType>& inputShape,
                                      std::vector<int>& begins,
                                      std::vector<int>& ends,
                                      std::vector<int>& strides,
                                      std::string& why) {
  const int rank = static_cast<int>(inputShape.size());
  begins.assign(rank, 0);
  ends.resize(rank);
  strides.assign(rank, 1);
  if (slot.wiring.numInputs != 1) {
    why = "takes its parameters from " + std::to_string(slot.wiring.numInputs - 1) +
          " tensor inputs, whose values a compiled kernel would freeze";
    return false;
  }
  if (rank <= 0) {
    why = "has a scalar input";
    return false;
  }
  for (int d = 0; d < rank; d++) {
    if (inputShape[d] > static_cast<LongType>(std::numeric_limits<int>::max())) {
      why = "axis " + std::to_string(d) + " extent exceeds the 32-bit index range";
      return false;
    }
    ends[d] = static_cast<int>(inputShape[d]);
  }

  // generic/tensor/strided_slice.cpp static iArgs:
  // [beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask,
  //  begin..., end..., stride...]. Axes past the spec keep their full range,
  // as native appends an implicit ellipsis.
  if (isTritonStridedSliceOp(slot)) {
    if (!isTritonStaticStridedSliceSupported(slot)) {
      why = "uses a mask or stride form the rank-preserving slice emitter cannot express";
      return false;
    }
    constexpr int kMaskArgCount = 5;
    const LongType beginMask = slot.args.iArgs[0];
    const LongType endMask = slot.args.iArgs[2];
    const int specRank = (slot.args.numIArgs - kMaskArgCount) / 3;
    if (specRank > rank) {
      why = "specifies " + std::to_string(specRank) + " axes for an input of rank " + std::to_string(rank);
      return false;
    }
    const int beginOffset = kMaskArgCount;
    const int endOffset = beginOffset + specRank;
    const int strideOffset = endOffset + specRank;

    for (int d = 0; d < specRank; d++) {
      const LongType dim = inputShape[d];
      const LongType rawBegin = slot.args.iArgs[beginOffset + d];
      const LongType rawEnd = slot.args.iArgs[endOffset + d];
      const LongType rawStride = slot.args.iArgs[strideOffset + d];
      if (rawStride > static_cast<LongType>(std::numeric_limits<int>::max())) {
        why = "axis " + std::to_string(d) + " stride exceeds the 32-bit index range";
        return false;
      }

      const bool beginMasked = (beginMask & (static_cast<LongType>(1) << d)) != 0;
      const bool endMasked = (endMask & (static_cast<LongType>(1) << d)) != 0;
      LongType canonicalBegin = beginMasked ? 0 : (rawBegin < 0 ? dim + rawBegin : rawBegin);
      LongType canonicalEnd = endMasked ? dim : (rawEnd < 0 ? dim + rawEnd : rawEnd);
      canonicalBegin = std::max<LongType>(0, std::min<LongType>(dim, canonicalBegin));
      canonicalEnd = std::max<LongType>(0, std::min<LongType>(dim, canonicalEnd));

      begins[d] = static_cast<int>(canonicalBegin);
      ends[d] = static_cast<int>(canonicalEnd);
      strides[d] = static_cast<int>(rawStride);
    }
    return true;
  }

  // generic/transforms/slice.cpp iArgs: [begin..., size...], a size of -1
  // meaning "to the end of the axis". Bounds native rejects are rejected here
  // so native reports them.
  if (tritonOpKey(slot) == "slice") {
    if (slot.args.iArgs == nullptr || slot.args.numIArgs < 2 * rank) {
      why = "has " + std::to_string(slot.args.numIArgs) + " iArgs for an input of rank " + std::to_string(rank) +
            "; slice needs a begin and a size per axis";
      return false;
    }
    for (int d = 0; d < rank; d++) {
      const LongType dim = inputShape[d];
      const LongType start = slot.args.iArgs[d];
      LongType size = slot.args.iArgs[d + rank];
      if (size == -1) size = dim - start;
      if (start < 0 || start > dim || size < 0 || start + size > dim) {
        why = "axis " + std::to_string(d) + " interval [" + std::to_string(start) + ", " +
              std::to_string(start + size) + ") lies outside extent " + std::to_string(dim);
        return false;
      }
      begins[d] = static_cast<int>(start);
      ends[d] = static_cast<int>(start + size);
    }
    return true;
  }

  why = "is not slice or strided_slice";
  return false;
}

// ─── CUDA helpers ───────────────────────────────────────────────────────────

inline int queryCudaSharedMemLimitBytes() {
#ifdef SD_CUDA
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  int smemPerBlock = 0;
  cudaDeviceGetAttribute(&smemPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, deviceId);
  if (smemPerBlock <= 0) {
    // Fallback: query without optin
    cudaDeviceGetAttribute(&smemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, deviceId);
  }
  // Apply safety margin (reserve 1KB for driver/runtime overhead)
  const int safetyMargin = 1024;
  return (smemPerBlock > safetyMargin) ? (smemPerBlock - safetyMargin) : smemPerBlock;
#else
  return 49152 - 1024;  // Default to 48KB - 1KB (common GPU shared memory limit)
#endif
}

inline int estimateFusedAttentionSharedMemBytes(int headDim, int blockM, int blockN) {
  // Flash Attention pattern uses:
  //   Q tile:  BLOCK_M × headDim × sizeof(float)
  //   K tile:  BLOCK_N × headDim × sizeof(float)
  //   V tile:  BLOCK_N × headDim × sizeof(float)
  //   S tile:  BLOCK_M × BLOCK_N × sizeof(float)
  //   m/l vectors: BLOCK_M × sizeof(float) × 2
  const int headDimPadded = nextPow2AtLeastOne(std::max(1, headDim));
  const int qBytes = blockM * headDimPadded * 4;
  const int kBytes = blockN * headDimPadded * 4;
  const int vBytes = blockN * headDimPadded * 4;
  const int sBytes = blockM * blockN * 4;
  const int mlBytes = blockM * 4 * 2;
  const int totalBytes = qBytes + kBytes + vBytes + sBytes + mlBytes;
  // Add 10% overhead for alignment and padding
  return static_cast<int>(totalBytes * 1.1);
}

int getSectionedCooperativeTargetBlocks();

struct AttentionTileChoice {
  int blockM;
  int blockN;
  int estimatedSharedMemBytes;
  bool fitsSharedMem;
  bool adjustedForSharedMem;
  int sharedMemLimitBytes;
};

inline AttentionTileChoice chooseFusedAttentionTileConfig(int batchSize, int numHeads,
                                                          int seqQ, int seqK,
                                                          int headDim,
                                                          int sharedMemLimitBytes = 0) {
  const int limit = (sharedMemLimitBytes > 0) ? sharedMemLimitBytes : queryCudaSharedMemLimitBytes();
  AttentionTileChoice choice;

  // Check for explicit blockN override from environment
  int blockNOverride = sd::Environment::getInstance().tritonAttentionBlockN();

  // DECODE OPTIMIZATION: For seqQ=1 (single-token decode), use minimal blockM
  // to avoid wasting compute on masked-out positions. Standard flash attention
  // uses blockM=32-128, but decode only needs blockM=1-8.
  if (seqQ <= 4) {
    // Decode or very short prefix: blockM matches actual seqQ, blockN based on seqK
    choice.blockM = (seqQ <= 1) ? 1 : ((seqQ <= 2) ? 2 : 4);
    if (blockNOverride > 0) {
      choice.blockN = blockNOverride;
    } else {
      choice.blockN = (seqK <= 32) ? 32 : ((seqK <= 64) ? 64 : 128);
    }
  } else {
    // Prefill or longer sequences: standard tile selection
    int preferredM = (seqQ <= 32) ? 32 : ((seqQ <= 64) ? 64 : 128);
    int preferredN = (seqK <= 32) ? 32 : ((seqK <= 64) ? 64 : 128);
    preferredM = clampPow2(preferredM, 32, 128);
    preferredN = clampPow2(preferredN, 32, 128);
    choice.blockM = preferredM;
    choice.blockN = preferredN;
  }

  // Check shared memory and scale down if needed. Search blockM and blockN
  // jointly, preferring the widest key tile and then the widest query tile.
  // Reducing only blockN with the original blockM can miss a valid wider-key
  // configuration (for example M=16,N=32 at headDim=256) and needlessly split
  // a short causal prefix across online-softmax tiles.
  int chosenBytes = estimateFusedAttentionSharedMemBytes(headDim, choice.blockM, choice.blockN);
  const bool shrink = chosenBytes > limit;
  if (shrink) {
    bool found = false;
    const int minBlockM = seqQ <= 4 ? choice.blockM : 16;
    for (int n = choice.blockN; n >= 16 && !found; n /= 2) {
      for (int m = choice.blockM; m >= minBlockM; m /= 2) {
        int bytes = estimateFusedAttentionSharedMemBytes(headDim, m, n);
        if (bytes <= limit) {
          choice.blockM = m;
          choice.blockN = n;
          chosenBytes = bytes;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      // Minimum possible tiles
      choice.blockM = std::min(choice.blockM, 16);
      choice.blockN = 16;
      chosenBytes = estimateFusedAttentionSharedMemBytes(headDim, choice.blockM, choice.blockN);
    }
  }

  choice.estimatedSharedMemBytes = chosenBytes;
  choice.fitsSharedMem = (chosenBytes <= limit);
  choice.adjustedForSharedMem = shrink;
  choice.sharedMemLimitBytes = limit;
  return choice;
}

// ─── Externally-visible output computation ──────────────────────────────────

inline std::unordered_set<int> computeExternallyVisibleOutputs(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    int* requestedOutputSlotIndices, int numRequestedOutputs) {

  // 1. Collect all output slot indices produced within the segment
  std::unordered_set<int> segmentOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      segmentOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  // 2. Find outputs consumed by slots OUTSIDE [startSlot, endSlot]
  std::unordered_set<int> externallyConsumed;
  for (int i = 0; i < totalSlots; i++) {
    if (i >= startSlot && i <= endSlot) continue;  // Skip slots within segment
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (srcIdx >= 0 && segmentOutputs.count(srcIdx)) {
        externallyConsumed.insert(srcIdx);
      }
    }
  }

  // 3. Add all requested/final graph outputs
  for (int r = 0; r < numRequestedOutputs; r++) {
    int reqSlot = requestedOutputSlotIndices[r];
    if (segmentOutputs.count(reqSlot)) {
      externallyConsumed.insert(reqSlot);
    }
  }

  // 4. Add outputs NOT consumed by ANY slot (neither internal nor external).
  //    These might be side-effect outputs or terminal values.
  std::unordered_set<int> consumedAnywhere;
  for (int i = 0; i < totalSlots; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (srcIdx >= 0) consumedAnywhere.insert(srcIdx);
    }
  }
  for (int outIdx : segmentOutputs) {
    if (!consumedAnywhere.count(outIdx)) {
      // Not consumed by anything — could be a final output or side-effect
      externallyConsumed.insert(outIdx);
    }
  }

  return externallyConsumed;
}

// ─── Type classification helpers ────────────────────────────────────────────

inline mlir::Type getElementType(mlir::Value val) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(val.getType()))
    return tensorTy.getElementType();
  return val.getType();
}

inline bool isFloatType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return mlir::isa<mlir::FloatType>(type);
}

inline bool isIntegerType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return type.isSignlessInteger();
}

inline bool isBoolType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return type.isInteger(1);
}

inline int getFloatBitWidth(mlir::Type type) {
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(type)) return ft.getWidth();
  return 0;
}

// ─── Universal type cast: cast any value to target element type ─────────────

inline mlir::Value castTo(mlir::OpBuilder& builder, mlir::Location loc,
                           mlir::Value val, mlir::Type targetElemType) {
  // types/float16.h and types/bfloat16.h construct from double and from every
  // integer type through static_cast<float>, so a 16-bit float is reached from
  // f64 or an integer by rounding to f32 first and then to the 16-bit type.
  {
    auto sourceElemType = getElementType(val);
    auto targetFloat = mlir::dyn_cast<mlir::FloatType>(targetElemType);
    auto sourceFloat = mlir::dyn_cast<mlir::FloatType>(sourceElemType);
    const bool sourceInteger = sourceElemType.isIntOrIndex() && !sourceElemType.isInteger(1);
    if (targetFloat && targetFloat.getWidth() < 32 &&
        (sourceInteger || (sourceFloat && sourceFloat.getWidth() > 32))) {
      return castTo(builder, loc, castTo(builder, loc, val, builder.getF32Type()), targetElemType);
    }
  }
  auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(val.getType());
  if (!tensorTy) {
    // Scalar (non-tensor) cast path — e.g. scalar i64 loaded from a !tt.ptr<i64>
    // must be cast to f32 before use in arith.addf / arith.mulf etc.
    auto srcType = val.getType();
    if (srcType == targetElemType) return val;
    bool srcIsFloat = mlir::isa<mlir::FloatType>(srcType);
    bool dstIsFloat = mlir::isa<mlir::FloatType>(targetElemType);
    bool srcIsInt   = srcType.isIntOrIndex();
    bool dstIsInt   = targetElemType.isIntOrIndex();
    if (srcIsFloat && dstIsFloat) {
      int srcBits = mlir::cast<mlir::FloatType>(srcType).getWidth();
      int dstBits = mlir::cast<mlir::FloatType>(targetElemType).getWidth();
      if (srcBits == dstBits) {
        // f16 <-> bf16: neither extends the other; f32 holds both exactly.
        auto widened = builder.create<mlir::arith::ExtFOp>(loc, builder.getF32Type(), val, nullptr);
        return builder.create<mlir::arith::TruncFOp>(loc, targetElemType, widened);
      }
      if (dstBits > srcBits)
        return builder.create<mlir::arith::ExtFOp>(loc, targetElemType, val, nullptr);
      else
        return builder.create<mlir::arith::TruncFOp>(loc, targetElemType, val);
    } else if (srcIsInt && dstIsFloat) {
      // One rounding, as static_cast<float>(int64_t): an i64 -> f64 -> f32 detour
      // rounds twice above 2^53.
      return builder.create<mlir::arith::SIToFPOp>(loc, targetElemType, val);
    } else if (srcIsFloat && dstIsInt) {
      return builder.create<mlir::arith::FPToSIOp>(loc, targetElemType, val);
    } else if (srcIsInt && dstIsInt) {
      int srcBits = srcType.getIntOrFloatBitWidth();
      int dstBits = targetElemType.getIntOrFloatBitWidth();
      if (srcBits == dstBits) return val;
      if (dstBits > srcBits)
        return builder.create<mlir::arith::ExtSIOp>(loc, targetElemType, val);
      else
        return builder.create<mlir::arith::TruncIOp>(loc, targetElemType, val);
    }
    // Unknown scalar type combination — return as-is and let MLIR verifier catch it
    return val;
  }
  auto srcElemType = tensorTy.getElementType();
  if (srcElemType == targetElemType) return val;

  auto targetTensorType = mlir::RankedTensorType::get(tensorTy.getShape(), targetElemType);
  bool srcIsFloat = mlir::isa<mlir::FloatType>(srcElemType);
  bool dstIsFloat = mlir::isa<mlir::FloatType>(targetElemType);
  bool srcIsBool = srcElemType.isInteger(1);
  bool dstIsBool = targetElemType.isInteger(1);
  bool srcIsInt = srcElemType.isIntOrIndex() && !srcIsBool;
  bool dstIsInt = targetElemType.isIntOrIndex() && !dstIsBool;

  if (srcIsFloat && dstIsFloat) {
    // float → float: widen or narrow
    int srcBits = getFloatBitWidth(srcElemType);
    int dstBits = getFloatBitWidth(targetElemType);
    if (srcBits == dstBits) {
      // Same bit width but different float types (e.g. f16 vs bf16):
      // go through f32 to avoid invalid TruncFOp/ExtFOp on same-width types
      auto f32Ty = builder.getF32Type();
      auto f32TensorType = mlir::RankedTensorType::get(tensorTy.getShape(), f32Ty);
      auto widened = builder.create<mlir::arith::ExtFOp>(loc, f32TensorType, val, nullptr);
      return builder.create<mlir::arith::TruncFOp>(loc, targetTensorType, widened);
    } else if (dstBits > srcBits) {
      return builder.create<mlir::arith::ExtFOp>(loc, targetTensorType, val, nullptr);
    } else {
      return builder.create<mlir::arith::TruncFOp>(loc, targetTensorType, val);
    }
  } else if (srcIsFloat && !dstIsFloat) {
    // float → integer/bool
    if (dstIsBool) {
      // float → bool: != 0.0
      auto zeroTy = mlir::RankedTensorType::get(tensorTy.getShape(), srcElemType);
      auto zeroAttr = builder.getFloatAttr(srcElemType, 0.0);
      auto zeroScalar = builder.create<mlir::arith::ConstantOp>(loc, srcElemType, zeroAttr);
      auto zero = builder.create<mlir::triton::SplatOp>(loc, zeroTy, zeroScalar);
      return builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, val, zero);
    } else {
      // float → integer (non-bool)
      int dstBits = targetElemType.getIntOrFloatBitWidth();
      if (dstBits > 32) {
        int srcFloatBits = getFloatBitWidth(srcElemType);
        if (srcFloatBits < 64) {
          auto f64Type = builder.getF64Type();
          auto f64TensorType = mlir::RankedTensorType::get(tensorTy.getShape(), f64Type);
          auto widened = builder.create<mlir::arith::ExtFOp>(loc, f64TensorType, val, nullptr);
          return builder.create<mlir::arith::FPToSIOp>(loc, targetTensorType, widened);
        } else {
          return builder.create<mlir::arith::FPToSIOp>(loc, targetTensorType, val);
        }
      } else {
        return builder.create<mlir::arith::FPToSIOp>(loc, targetTensorType, val);
      }
    }
  } else if (!srcIsFloat && dstIsFloat) {
    // integer/bool → float
    if (srcIsBool) {
      return builder.create<mlir::arith::UIToFPOp>(loc, targetTensorType, val);
    } else {
      // One rounding, as static_cast<float>(int64_t): an i64 -> f64 -> f32 detour
      // rounds twice above 2^53.
      return builder.create<mlir::arith::SIToFPOp>(loc, targetTensorType, val);
    }
  } else {
    // integer → integer
    if (srcIsBool && !dstIsBool) {
      // bool → int: zero-extend
      return builder.create<mlir::arith::ExtUIOp>(loc, targetTensorType, val);
    } else if (!srcIsBool && dstIsBool) {
      // int → bool: != 0
      auto zeroAttr = builder.getIntegerAttr(srcElemType, 0);
      auto zeroScalar = builder.create<mlir::arith::ConstantOp>(loc, srcElemType, zeroAttr);
      auto zeroTy = mlir::RankedTensorType::get(tensorTy.getShape(), srcElemType);
      auto zero = builder.create<mlir::triton::SplatOp>(loc, zeroTy, zeroScalar);
      return builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, val, zero);
    } else {
      int srcBits = srcElemType.getIntOrFloatBitWidth();
      int dstBits = targetElemType.getIntOrFloatBitWidth();
      if (srcBits == dstBits) {
        return val;  // no-op for same-width integer cast
      } else if (dstBits > srcBits) {
        return builder.create<mlir::arith::ExtSIOp>(loc, targetTensorType, val);
      } else {
        return builder.create<mlir::arith::TruncIOp>(loc, targetTensorType, val);
      }
    }
  }
}

// Promote a value to at least f32 for math ops. Leaves f64 as-is.
inline mlir::Value promoteToFloat(mlir::OpBuilder& builder, mlir::Location loc,
                                   mlir::Value val) {
  auto elemType = getElementType(val);
  if (mlir::isa<mlir::FloatType>(elemType)) {
    // Already float — widen f16/bf16 to f32 for precision
    if (getFloatBitWidth(elemType) < 32) {
      return castTo(builder, loc, val, builder.getF32Type());
    }
    return val;
  }
  // Integer/bool → f32
  return castTo(builder, loc, val, builder.getF32Type());
}

// Find the common float type for binary ops (promote both to the wider float)
inline mlir::Type commonFloatType(mlir::OpBuilder& builder, mlir::Value lhs, mlir::Value rhs) {
  auto lhsElem = getElementType(lhs);
  auto rhsElem = getElementType(rhs);
  bool lhsF = mlir::isa<mlir::FloatType>(lhsElem);
  bool rhsF = mlir::isa<mlir::FloatType>(rhsElem);

  if (lhsF && rhsF) {
    int lhsBits = getFloatBitWidth(lhsElem);
    int rhsBits = getFloatBitWidth(rhsElem);
    int maxBits = lhsBits >= rhsBits ? lhsBits : rhsBits;
    // Match native precision: nd4j's float16/bfloat16 operators always promote
    // to float32 for computation (SD_NATIVE_HALFS is not defined). Promote to
    // at least f32 so Triton binary ops match native per-op precision.
    if (maxBits < 32) return builder.getF32Type();
    return lhsBits >= rhsBits ? lhsElem : rhsElem;
  } else if (lhsF) {
    return getFloatBitWidth(lhsElem) >= 32 ? lhsElem : builder.getF32Type();
  } else if (rhsF) {
    return getFloatBitWidth(rhsElem) >= 32 ? rhsElem : builder.getF32Type();
  }
  return builder.getF32Type();
}

// Find the common integer type for binary int ops
inline mlir::Type commonIntType(mlir::Value lhs, mlir::Value rhs) {
  auto lhsElem = getElementType(lhs);
  auto rhsElem = getElementType(rhs);
  int lhsBits = lhsElem.getIntOrFloatBitWidth();
  int rhsBits = rhsElem.getIntOrFloatBitWidth();
  return lhsBits >= rhsBits ? lhsElem : rhsElem;
}

// ─── Operand layout ─────────────────────────────────────────────────────────
// Section emitters walk the logical row-major index space of their output.
// A permuted, sliced or stepped view shares its parent's buffer, so a logical
// index is not a buffer offset: every pointer an emitter dereferences must be
// addressed through that operand's own element strides.

// Row-major (C-order) element strides of a dense array of `shape`.
inline std::vector<LongType> rowMajorStrides(const std::vector<LongType>& shape) {
  std::vector<LongType> strides(shape.size(), 1);
  LongType running = 1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
    strides[d] = running;
    running *= shape[d];
  }
  return strides;
}

// True when `strides` addresses `shape` exactly like a dense row-major array.
// Empty strides mean the caller knows only the shape, which the section
// contract defines as dense. Size-1 dimensions never contribute to an address,
// and an array with a zero-length dimension has no element to address.
inline bool operandIsRowMajor(const std::vector<LongType>& shape, const std::vector<LongType>& strides) {
  if (strides.empty()) return true;
  if (strides.size() != shape.size()) {
    std::string msg = "TritonIRBuilder: operand stride rank " + std::to_string(strides.size()) +
                      " does not match shape rank " + std::to_string(shape.size());
    THROW_EXCEPTION(msg.c_str());
  }
  for (LongType extent : shape) {
    if (extent == 0) return true;
  }
  LongType expected = 1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
    if (shape[d] == 1) continue;
    if (strides[d] != expected) return false;
    expected *= shape[d];
  }
  return true;
}

// Element strides an emitter addresses `shape` with: the canonical row-major
// strides for a dense operand, so contiguous kernels keep identical IR and
// kernel-cache keys, otherwise the operand's own strides. Section addressing
// is i32, so every reachable element offset must fit.
inline std::vector<LongType> operandAddressStrides(const std::vector<LongType>& shape,
                                                   const std::vector<LongType>& strides) {
  auto address = operandIsRowMajor(shape, strides) ? rowMajorStrides(shape) : strides;
  LongType span = 0;
  for (size_t d = 0; d < shape.size(); d++) {
    if (shape[d] > 1) span += (shape[d] - 1) * (address[d] < 0 ? -address[d] : address[d]);
  }
  if (span > static_cast<LongType>(std::numeric_limits<int32_t>::max())) {
    std::string msg = "TritonIRBuilder: operand spans " + std::to_string(span) +
                      " elements, beyond i32 section addressing";
    THROW_EXCEPTION(msg.c_str());
  }
  return address;
}

inline LongType shapeElements(const std::vector<LongType>& shape) {
  LongType elements = 1;
  for (LongType extent : shape) elements *= extent;
  return elements;
}

// Physical element offset, relative to the operand's base pointer, of every
// logical row-major index in `logicalOffsets` (an i32 tensor). A dense operand
// returns `logicalOffsets` itself, so its IR is unchanged; otherwise the index
// is unravelled over `shape` and re-linearized with the operand's strides.
// Coordinates wrap modulo their extent, so masked-off lanes stay in bounds.
inline mlir::Value emitOperandOffset(mlir::OpBuilder& builder, mlir::Location loc,
                                     mlir::Value logicalOffsets,
                                     const std::vector<LongType>& shape,
                                     const std::vector<LongType>& strides) {
  if (operandIsRowMajor(shape, strides)) return logicalOffsets;
  auto tensorType = mlir::cast<mlir::RankedTensorType>(logicalOffsets.getType());
  if (!tensorType.getElementType().isInteger(32)) {
    THROW_EXCEPTION("TritonIRBuilder: strided operand offsets must be an i32 tensor");
  }
  auto address = operandAddressStrides(shape, strides);
  auto logical = rowMajorStrides(shape);
  auto splat = [&](LongType value) -> mlir::Value {
    auto scalar = builder.create<mlir::arith::ConstantIntOp>(loc, value, 32);
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, scalar);
  };
  mlir::Value physical = splat(0);
  for (size_t d = 0; d < shape.size(); d++) {
    if (shape[d] <= 1 || address[d] == 0) continue;
    mlir::Value coord = logicalOffsets;
    if (logical[d] > 1) coord = builder.create<mlir::arith::DivUIOp>(loc, coord, splat(logical[d]));
    coord = builder.create<mlir::arith::RemUIOp>(loc, coord, splat(shape[d]));
    if (address[d] != 1) coord = builder.create<mlir::arith::MulIOp>(loc, coord, splat(address[d]));
    physical = builder.create<mlir::arith::AddIOp>(loc, physical, coord);
  }
  return physical;
}

// True when `shape` broadcasts to `outShape` under right-aligned (NumPy)
// rules: every dimension is 1 or equal to the aligned output dimension, and
// dimensions beyond the output rank are 1.
inline bool broadcastsTo(const std::vector<LongType>& shape, const std::vector<LongType>& outShape) {
  const int outRank = static_cast<int>(outShape.size());
  const int rank = static_cast<int>(shape.size());
  for (int d = 0; d < rank - outRank; d++) {
    if (shape[d] != 1) return false;
  }
  for (int d = 0; d < outRank; d++) {
    const int inDim = d - (outRank - rank);
    if (inDim < 0 || shape[inDim] == 1) continue;
    if (shape[inDim] != outShape[d]) return false;
  }
  return true;
}

// Physical element offset of an operand of `shape` broadcast to `outShape`,
// for every logical row-major index of `outShape` in `logicalOffsets` (an i32
// tensor). Each output coordinate is taken modulo its extent, so masked-off
// lanes stay in bounds; a broadcast dimension contributes nothing. Returns a
// null value when `shape` does not broadcast to `outShape`.
inline mlir::Value emitBroadcastOperandOffset(mlir::OpBuilder& builder, mlir::Location loc,
                                              mlir::Value logicalOffsets,
                                              const std::vector<LongType>& outShape,
                                              const std::vector<LongType>& shape,
                                              const std::vector<LongType>& strides) {
  if (!broadcastsTo(shape, outShape)) return {};
  if (shape == outShape) return emitOperandOffset(builder, loc, logicalOffsets, shape, strides);
  auto tensorType = mlir::cast<mlir::RankedTensorType>(logicalOffsets.getType());
  if (!tensorType.getElementType().isInteger(32)) {
    THROW_EXCEPTION("TritonIRBuilder: broadcast operand offsets must be an i32 tensor");
  }
  auto splat = [&](LongType value) -> mlir::Value {
    auto scalar = builder.create<mlir::arith::ConstantIntOp>(loc, value, 32);
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, scalar);
  };
  if (shapeElements(outShape) == 0) return splat(0);
  const int outRank = static_cast<int>(outShape.size());
  const int rank = static_cast<int>(shape.size());
  auto address = operandAddressStrides(shape, strides);
  auto logical = rowMajorStrides(outShape);
  mlir::Value physical = splat(0);
  for (int d = 0; d < outRank; d++) {
    const int inDim = d - (outRank - rank);
    if (inDim < 0 || shape[inDim] <= 1 || address[inDim] == 0) continue;
    mlir::Value coord = logicalOffsets;
    if (logical[d] > 1) coord = builder.create<mlir::arith::DivUIOp>(loc, coord, splat(logical[d]));
    coord = builder.create<mlir::arith::RemUIOp>(loc, coord, splat(outShape[d]));
    if (address[inDim] != 1) coord = builder.create<mlir::arith::MulIOp>(loc, coord, splat(address[inDim]));
    physical = builder.create<mlir::arith::AddIOp>(loc, physical, coord);
  }
  return physical;
}

// The axes a permute/transpose slot applies, normalized to the input rank the
// way ops/declarable/generic/shape/{permute,transpose}.cpp read them: a second
// input supplies them at run time, otherwise iArgs do, and no axes at all means
// reverse. permute wraps negative axes by the permutation's own rank and keeps
// leading size-one input axes in front of a shorter permutation. Returns false
// when the axes are not static or do not form a permutation of the input.
inline bool staticPermutationForSlot(const NativeSlot& slot, const std::vector<LongType>& inputShape,
                                     std::vector<int>& permutation) {
  permutation.clear();
  const int rank = static_cast<int>(inputShape.size());
  if (slot.wiring.numInputs > 1) return false;
  if (slot.args.numIArgs <= 0 || slot.args.iArgs == nullptr) {
    for (int d = rank - 1; d >= 0; d--) permutation.push_back(d);
    return true;
  }
  const int permRank = slot.args.numIArgs;
  if (permRank > rank || (tritonOpKey(slot) != "permute" && permRank != rank)) return false;
  const int leading = rank - permRank;
  for (int d = 0; d < leading; d++) {
    if (inputShape[d] != 1) return false;
    permutation.push_back(d);
  }
  for (int i = 0; i < permRank; i++) {
    LongType axis = slot.args.iArgs[i];
    if (axis < 0) axis += permRank;
    if (axis < 0 || axis >= permRank) return false;
    permutation.push_back(static_cast<int>(axis) + leading);
  }
  std::vector<bool> seen(rank, false);
  for (int axis : permutation) {
    if (seen[axis]) return false;
    seen[axis] = true;
  }
  return true;
}

// Whether a SHAPE_MANIPULATION slot moves its input's logical (row-major)
// element i to its output's logical element i, as the copy path of
// emitShapeManipulationSection does. Inserting or removing size-one axes keeps
// that order in any layout; reshape and flatten keep it only in C order, since
// an F-order reshape reads the input column-major. Everything else classified
// as shape manipulation (triu/tril, broadcasts, ops kept native) has no copy
// form. `input` is the resolved input array, needed where native takes the
// order from the input itself.
inline bool shapeCopyIsRowMajor(const NativeSlot& slot, NDArray* input, std::string& why) {
  const std::string op = tritonOpKey(slot);
  const LongType* iArgs = slot.args.numIArgs > 0 ? slot.args.iArgs : nullptr;
  const int numIArgs = iArgs ? slot.args.numIArgs : 0;
  constexpr LongType kCOrder = -99;   // RESHAPE_NO_COPY_C_ORDER_MARKER, reshape's -'c'
  constexpr LongType kFOrder = -102;  // RESHAPE_NO_COPY_F_ORDER_MARKER, reshape's -'f'
  auto inputOrderIsC = [&]() { return input != nullptr && input->ordering() == 'c'; };

  if (op == "expand_dims" || op == "squeeze") return true;
  if (op == "reshape") {
    // generic/shape/reshape.cpp: with a shape input the order is -I_ARG(0);
    // otherwise a negative leading iArg is -order (-1 marks an inferred dim).
    const bool cOrder = slot.wiring.numInputs > 1
                            ? (numIArgs == 0 || iArgs[0] == kCOrder)
                            : (numIArgs == 0 || iArgs[0] >= 0 || iArgs[0] == -1 || iArgs[0] == kCOrder);
    if (!cOrder) why = "is not a C-order reshape";
    return cOrder;
  }
  if (op == "reshape_no_copy") {
    // generic/shape/reshape_no_copy.cpp: the order marker is I_ARG(0) with a
    // shape input (an unmarked value keeps the input's order) and the last
    // iArg without one.
    bool cOrder;
    if (slot.wiring.numInputs > 1) {
      cOrder = numIArgs == 0 || iArgs[0] == kCOrder || (iArgs[0] != kFOrder && inputOrderIsC());
    } else {
      cOrder = numIArgs > 0 && iArgs[numIArgs - 1] != kFOrder;
    }
    if (!cOrder) why = "is not a C-order reshape";
    return cOrder;
  }
  if (op == "flatten") {
    // generic/shape/flatten.cpp: several inputs are flattened back to back, in
    // the order given by I_ARG(0).
    const bool cOrder = slot.wiring.numInputs == 1 && numIArgs > 0 && iArgs[0] == 'c';
    if (!cOrder) why = "is not a single-input C-order flatten";
    return cOrder;
  }
  if (op == "flatten_2d") {
    // generic/shape/flatten_2d.cpp reshapes in the input's own order.
    if (!inputOrderIsC()) why = "flattens an input that is not C-ordered";
    return inputOrderIsC();
  }
  why = "has no row-major copy form";
  return false;
}

// Input positions of a scatter slot, per ops/declarable/generic/transforms/
// scatter_nd{,_update}.cpp. scatter_nd adds into zeros and has no data input.
struct ScatterNdOperands {
  bool accumulate = false;
  int dataInput = -1;
  int indicesInput = -1;
  int updatesInput = -1;
};

// Returns false for a slot the scatter emitter cannot run: not a scatter_nd
// op, missing inputs, or index validation requested (B_ARG(1)), which native
// reports as an op failure and a kernel cannot. Names are matched exactly by
// tritonOpKey, as section routing does.
inline bool scatterNdOperandsForSlot(const NativeSlot& slot, ScatterNdOperands& operands) {
  const std::string op = tritonOpKey(slot);
  if (op == "scatter_nd") {
    operands = {true, -1, 0, 1};
  } else if (op == "scatter_nd_update") {
    operands = {false, 0, 1, 2};
  } else {
    return false;
  }
  if (slot.wiring.numInputs < 3 || slot.wiring.numOutputs < 1) return false;
  return !(slot.args.numBArgs > 1 && slot.args.bArgs != nullptr && slot.args.bArgs[1]);
}

// Tuple values are sign-extended for comparison, so an unsigned index dtype
// would read large indices as negative.
inline bool isUnsignedIndexType(DataType dtype) {
  return dtype == DataType::UINT8 || dtype == DataType::UINT16 || dtype == DataType::UINT32 ||
         dtype == DataType::UINT64;
}

// rms_norm_linear and fused_gemm_swiglu run dedicated tiled GEMM kernels. Each
// program contracts whole rows of x against W and writes [blockM, blockN] output
// tiles, so their output is never lane-consistent with another section's lanes.
inline bool isTiledGemmOp(const std::string& opName) {
  return opName == "rms_norm_linear" || opName == "fused_gemm_swiglu";
}

inline bool rangeHasTiledGemmOp(const NativeSlot* slots, int startSlot, int endSlot) {
  for (int s = startSlot; s <= endSlot; s++) {
    if (isTiledGemmOp(slots[s].ident.opName)) return true;
  }
  return false;
}

// Output tile of the tiled GEMM kernels. tt.dot needs every tile dimension to
// be at least 16, so decode rows (M = 1) take the 16-row tile.
struct TiledGemmBlocks {
  int m;
  int n;
  int k;
};

inline TiledGemmBlocks chooseTiledGemmBlocks(LongType M) {
  int blockM = 16;
  while (blockM < 128 && blockM < M) blockM <<= 1;
  return {blockM, 128, 32};
}

}  // namespace ir_builder_internal
}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_IR_BUILDER_INTERNAL_H
