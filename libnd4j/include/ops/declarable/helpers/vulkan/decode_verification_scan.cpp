/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// Vulkan device half of the decode verification row scan
// (decode_verification_scan.h).
//
// The autoregressive_decode controller (helpers/cpu/autoregressive_decode.cpp,
// admitted into the Vulkan build by MainBuildFlow.cmake as the host-orchestrated
// control loop) scans the verification logits' rows under the tokenSample
// argmax contract. On Vulkan those logits are device-resident; the scan runs
// HERE, on the device, as two declarable-op dispatches through
// VulkanEagerExecutor -- the same machinery the sampler catalog ops
// (helpers/vulkan/token_sample.cpp) use -- and reads back only the compact
// per-row results (rows x 8-byte indices, rows x storage-typed maxima). The
// [rows, vocab] logits block itself never reaches the host, the same rule
// MainBuildFlow.cmake states for the decode sampler: a decode step never
// copies its full logits row to the host.
//
//   argmax(logits, {-1})   -> [.., rows] INT64   (the declarable argmax row,
//                               NaN-FIRST under ADR-0182: for a NaN row the
//                               index is the first NaN's -- dead, the caller's
//                               validity gate fails the step before any row's
//                               index is read)
//   reduce_max(logits, {-1}) -> [.., rows] T     (ADR-0182 NaN-first Max: NaN
//                               exactly when the row holds NaN; the mask
//                               sentinel exactly when every column is masked)
//
// The caller classifies validity from the compact maxima with the tokenSample
// mask rule; the classification is host code over rows numbers, never logits.

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/decode_verification_scan.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

graph::VulkanExecutionStream* resolveStream(LaunchContext* context, int deviceId) {
  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan verification scan could not resolve the exact-device "
        "execution stream");
  }
  return stream;
}

// The logits are a Vulkan-owned device allocation; anything else is a caller
// bug this scan refuses to paper over with a host fallback (the host scan of a
// device-resident row is exactly the copy this backend exists to avoid).
void requireVulkanOwned(NDArray* logits) {
  if (logits == nullptr || logits->getDataBuffer() == nullptr) {
    THROW_EXCEPTION("Vulkan verification scan received a null logits array");
  }
  graph::VulkanAllocRecord record;
  if (!graph::VulkanMemoryPool::getInstance().queryRecord(
          sd::graph::vulkan::dspBuffer(logits), record)) {
    THROW_EXCEPTION(
        "Vulkan verification scan requires a Vulkan-owned device logits "
        "allocation");
  }
}

// One eager dispatch of `descriptorHash` over inputs/outputs with `iArgs`,
// bracketed like every helper-side Vulkan execution (unique.cpp,
// token_sample.cpp). Fails loudly on a declined row or dispatch.
void runEagerRow(LongType descriptorHash, const std::vector<LongType>& iArgs,
                 std::vector<NDArray*>& inputs, std::vector<NDArray*>& outputs,
                 graph::VulkanExecutionStream* stream, const char* what) {
  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);
  if (!iArgs.empty()) opContext.setIArguments(iArgs);

  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptorHash, opContext, *stream,
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status != Status::OK) {
    std::ostringstream message;
    message << "Vulkan verification scan " << what
            << " dispatch failed: " << (error.empty() ? "unknown cause" : error);
    THROW_EXCEPTION(message.str().c_str());
  }
  NDArray::registerSpecialUse(outputs, inputs);
}

// The reduction output for `like` reduced over its last axis: the op shape
// functions' own rule (ShapeUtils::evalReduceShapeInfo, keepDims false), so a
// rank-3 [1, W, V] block yields [1, W] and a rank-1 row yields a scalar.
// ShapeUtils::evalReduceShapeInfo returns a cached ConstantShapeHelper primary
// pointer (never caller-owned heap memory), so it must NOT be deleted here.
NDArray* createReduceOutput(NDArray* like, DataType dtype, LaunchContext* context) {
  std::vector<LongType> axes{static_cast<LongType>(like->rankOf() - 1)};
  LongType* shapeInfo = ShapeUtils::evalReduceShapeInfo(
      'c', &axes, *like, dtype, false, false,
      context != nullptr ? context->getWorkspace() : nullptr);
  return new NDArray(shapeInfo, dtype, false, context);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Wave 24A: Persistent cached 2-stage parallel GPU multi-row argmax + max scan.
//
// Replaces per-step eager argmax + reduce_max (two full-vocab serial reductions,
// two temporary NDArray pool allocations/frees that invalidated
// VulkanSegmentRecorder's poolBandsIntact fast path, and two blocking host
// waits) with one cached 2-stage VulkanReplayHandle per (device, dtype, rows,
// vocab, VkBuffer) and a single compact readback (~8-15 us vs ~2-3 ms).
//
// Exact ADR-0182 NaN-first semantics:
//   - If any element in row r is NaN: outVal[r] = NaN, outIdx[r] = first NaN's
//     column index (chunk-independent).
//   - Otherwise: outVal[r] = strict max of row r (including -inf if all -inf),
//     outIdx[r] = lowest column index achieving outVal[r].
// ═══════════════════════════════════════════════════════════════════════════════
constexpr uint32_t kVerifyBlockThreads = 256;
constexpr uint32_t kVerifyMaxGroups = 256;
constexpr size_t kVerifyCacheCapacity = 8;

struct VerifyScanCacheEntry {
  int deviceId = -1;
  uint64_t ctxGen = 0;
  DataType dtype = DataType::INHERIT;
  LongType rows = 0;
  LongType vocabSize = 0;
  VkBuffer logitsBuf = VK_NULL_HANDLE;
  uint64_t logitsGen = 0;
  VkDevice device = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  graph::VulkanReplayHandle* handle = nullptr;
  NDArray* partialVal = nullptr;
  NDArray* partialIdx = nullptr;
  NDArray* outIdx = nullptr;
  NDArray* outVal = nullptr;
  uint64_t lastUsed = 0;
};

struct VerifyScanFailKey {
  int deviceId = -1;
  uint64_t ctxGen = 0;
  DataType dtype = DataType::INHERIT;
  LongType rows = 0;
  LongType vocabSize = 0;
};

std::mutex gVerifyScanMutex;
std::vector<VerifyScanCacheEntry> gVerifyScanCache;
std::vector<VerifyScanFailKey> gVerifyScanFailed;
uint64_t gVerifyScanTick = 0;
bool gVerifyReleaserRegistered = false;

void destroyVerifyScanEntry(VerifyScanCacheEntry& entry) {
  auto* devCtx = entry.deviceId >= 0
                     ? graph::VulkanDeviceContext::getContext(entry.deviceId)
                     : nullptr;
  const bool deviceAlive = devCtx != nullptr && !devCtx->isLost() &&
                           devCtx->device() == entry.device;
  if (entry.handle != nullptr) {
    if (deviceAlive) {
      entry.handle->waitForReplayIdle();
    }
    delete entry.handle;
    entry.handle = nullptr;
  }
  if (entry.descPool != VK_NULL_HANDLE && entry.device != VK_NULL_HANDLE) {
    if (deviceAlive) {
      vkDestroyDescriptorPool(entry.device, entry.descPool, nullptr);
    }
    entry.descPool = VK_NULL_HANDLE;
  }
  delete entry.partialVal;
  entry.partialVal = nullptr;
  delete entry.partialIdx;
  entry.partialIdx = nullptr;
  delete entry.outIdx;
  entry.outIdx = nullptr;
  delete entry.outVal;
  entry.outVal = nullptr;
  entry.device = VK_NULL_HANDLE;
  entry.logitsBuf = VK_NULL_HANDLE;
}

void releaseVerifyScanCaches() {
  std::lock_guard<std::mutex> lock(gVerifyScanMutex);
  for (auto& entry : gVerifyScanCache) {
    destroyVerifyScanEntry(entry);
  }
  gVerifyScanCache.clear();
  gVerifyScanFailed.clear();
}

void emitNanFirstTreeStep(std::ostringstream& os, uint32_t step, const char* accTy) {
  os << "      %st" << step << " = arith.constant " << step << " : index\n"
     << "      %act" << step << " = arith.cmpi ult, %tx, %st" << step << " : index\n"
     << "      scf.if %act" << step << " {\n"
     << "        %peer" << step << " = arith.addi %tx, %st" << step << " : index\n"
     << "        %aV = memref.load %sVal[%tx] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "        %aI = memref.load %sIdx[%tx] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "        %bV = memref.load %sVal[%peer" << step << "] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "        %bI = memref.load %sIdx[%peer" << step << "] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "        %bValid = arith.cmpi slt, %bI, %vocabI64 : i64\n"
     << "        %aEmpty = arith.cmpi sge, %aI, %vocabI64 : i64\n"
     << "        %aNaN = arith.cmpf uno, %aV, %aV : " << accTy << "\n"
     << "        %bNaN = arith.cmpf uno, %bV, %bV : " << accTy << "\n"
     << "        %notANaN = arith.xori %aNaN, %cTrue : i1\n"
     << "        %ltI = arith.cmpi slt, %bI, %aI : i64\n"
     << "        %bothNaN = arith.andi %aNaN, %bNaN : i1\n"
     << "        %bothNaNWin = arith.andi %bothNaN, %ltI : i1\n"
     << "        %onlyBNaN = arith.andi %notANaN, %bNaN : i1\n"
     << "        %gtV = arith.cmpf ogt, %bV, %aV : " << accTy << "\n"
     << "        %eqV = arith.cmpf oeq, %bV, %aV : " << accTy << "\n"
     << "        %tieV = arith.andi %eqV, %ltI : i1\n"
     << "        %valWin = arith.ori %gtV, %tieV : i1\n"
     << "        %nonNaNWin = arith.andi %notANaN, %valWin : i1\n"
     << "        %nanOrVal = arith.ori %onlyBNaN, %nonNaNWin : i1\n"
     << "        %anyWin = arith.ori %bothNaNWin, %nanOrVal : i1\n"
     << "        %bet = arith.ori %aEmpty, %anyWin : i1\n"
     << "        %tk = arith.andi %bValid, %bet : i1\n"
     << "        %mV = arith.select %tk, %bV, %aV : " << accTy << "\n"
     << "        %mI = arith.select %tk, %bI, %aI : i64\n"
     << "        memref.store %mV, %sVal[%tx] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "        memref.store %mI, %sIdx[%tx] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "      }\n"
     << "      gpu.barrier\n";
}

std::string buildVerifyStage1Mlir(DataType dtype, LongType rows, LongType vocabSize, uint32_t numGroups) {
  const bool isF16 = dtype == DataType::HALF;
  const bool isF64 = dtype == DataType::DOUBLE;
  const char* inTy = isF16 ? "f16" : (isF64 ? "f64" : "f32");
  const char* accTy = isF64 ? "f64" : "f32";
  const int64_t totalLogits = static_cast<int64_t>(rows) * static_cast<int64_t>(vocabSize);
  const int64_t totalPartials = static_cast<int64_t>(rows) * static_cast<int64_t>(numGroups);
  const int64_t totalStride = static_cast<int64_t>(numGroups) * kVerifyBlockThreads;
  std::ostringstream os;
  os << "module {\n"
     << "  func.func @main(%logits: memref<" << totalLogits << "x" << inTy << ">, "
     << "%outVal: memref<" << totalPartials << "x" << accTy << ">, "
     << "%outIdx: memref<" << totalPartials << "xi64>) {\n"
     << "    %c1 = arith.constant 1 : index\n"
     << "    %gx = arith.constant " << numGroups << " : index\n"
     << "    %gy = arith.constant " << rows << " : index\n"
     << "    %lx = arith.constant " << kVerifyBlockThreads << " : index\n"
     << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %gx, %g1 = %gy, %g2 = %c1)\n"
     << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
     << "      %sVal = memref.alloc() : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "      %sIdx = memref.alloc() : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "      %vocabIdx = arith.constant " << vocabSize << " : index\n"
     << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
     << "      %nGrp = arith.constant " << numGroups << " : index\n"
     << "      %stride = arith.constant " << totalStride << " : index\n"
     << "      %blockSz = arith.constant " << kVerifyBlockThreads << " : index\n"
     << "      %zeroF = arith.constant 0.0 : " << accTy << "\n"
     << "      %cTrue = arith.constant true\n"
     << "      %rowBase = arith.muli %by, %vocabIdx : index\n"
     << "      %blkOff = arith.muli %bx, %blockSz : index\n"
     << "      %start = arith.addi %blkOff, %tx : index\n"
     << "      %res:2 = scf.for %i = %start to %vocabIdx step %stride "
     << "iter_args(%bVal = %zeroF, %bIdx = %vocabI64) -> (" << accTy << ", i64) {\n"
     << "        %flat = arith.addi %rowBase, %i : index\n";
  if (isF16) {
    os << "        %raw = memref.load %logits[%flat] : memref<" << totalLogits << "x" << inTy << ">\n"
       << "        %v = arith.extf %raw : f16 to f32\n";
  } else {
    os << "        %v = memref.load %logits[%flat] : memref<" << totalLogits << "x" << inTy << ">\n";
  }
  os << "        %i64 = arith.index_cast %i : index to i64\n"
     << "        %bIsNaN = arith.cmpf uno, %bVal, %bVal : " << accTy << "\n"
     << "        %vIsNaN = arith.cmpf uno, %v, %v : " << accTy << "\n"
     << "        %notBNaN = arith.xori %bIsNaN, %cTrue : i1\n"
     << "        %bEmpty = arith.cmpi sge, %bIdx, %vocabI64 : i64\n"
     << "        %gt = arith.cmpf ogt, %v, %bVal : " << accTy << "\n"
     << "        %eq = arith.cmpf oeq, %v, %bVal : " << accTy << "\n"
     << "        %ltIdx = arith.cmpi slt, %i64, %bIdx : i64\n"
     << "        %tieWin = arith.andi %eq, %ltIdx : i1\n"
     << "        %valWin = arith.ori %gt, %tieWin : i1\n"
     << "        %ordWin = arith.ori %bEmpty, %valWin : i1\n"
     << "        %nonBNaNWin = arith.ori %vIsNaN, %ordWin : i1\n"
     << "        %take = arith.andi %notBNaN, %nonBNaNWin : i1\n"
     << "        %nVal = arith.select %take, %v, %bVal : " << accTy << "\n"
     << "        %nIdx = arith.select %take, %i64, %bIdx : i64\n"
     << "        scf.yield %nVal, %nIdx : " << accTy << ", i64\n"
     << "      }\n"
     << "      memref.store %res#0, %sVal[%tx] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "      memref.store %res#1, %sIdx[%tx] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "      gpu.barrier\n";
  for (uint32_t step = kVerifyBlockThreads / 2; step >= 1; step >>= 1) {
    emitNanFirstTreeStep(os, step, accTy);
  }
  os << "      %c0 = arith.constant 0 : index\n"
     << "      %is0 = arith.cmpi eq, %tx, %c0 : index\n"
     << "      scf.if %is0 {\n"
     << "        %fV = memref.load %sVal[%c0] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "        %fI = memref.load %sIdx[%c0] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "        %outRow = arith.muli %by, %nGrp : index\n"
     << "        %outPos = arith.addi %outRow, %bx : index\n"
     << "        memref.store %fV, %outVal[%outPos] : memref<" << totalPartials << "x" << accTy << ">\n"
     << "        memref.store %fI, %outIdx[%outPos] : memref<" << totalPartials << "xi64>\n"
     << "      }\n"
     << "      gpu.terminator\n"
     << "    }\n"
     << "    return\n"
     << "  }\n"
     << "}\n";
  return os.str();
}

std::string buildVerifyStage2Mlir(DataType dtype, LongType rows, LongType vocabSize, uint32_t numGroups) {
  const bool isF64 = dtype == DataType::DOUBLE;
  const char* accTy = isF64 ? "f64" : "f32";
  const int64_t totalPartials = static_cast<int64_t>(rows) * static_cast<int64_t>(numGroups);
  std::ostringstream os;
  os << "module {\n"
     << "  func.func @main(%inVal: memref<" << totalPartials << "x" << accTy << ">, "
     << "%inIdx: memref<" << totalPartials << "xi64>, "
     << "%outIdx: memref<" << rows << "xi64>, "
     << "%outMax: memref<" << rows << "x" << accTy << ">) {\n"
     << "    %c1 = arith.constant 1 : index\n"
     << "    %gy = arith.constant " << rows << " : index\n"
     << "    %lx = arith.constant " << kVerifyBlockThreads << " : index\n"
     << "    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %gy, %g2 = %c1)\n"
     << "               threads(%tx, %ty, %tz) in (%l0 = %lx, %l1 = %c1, %l2 = %c1) function(@main) {\n"
     << "      %sVal = memref.alloc() : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "      %sIdx = memref.alloc() : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "      %nGrp = arith.constant " << numGroups << " : index\n"
     << "      %vocabI64 = arith.constant " << vocabSize << " : i64\n"
     << "      %zeroF = arith.constant 0.0 : " << accTy << "\n"
     << "      %cTrue = arith.constant true\n"
     << "      %inRow = arith.muli %by, %nGrp : index\n"
     << "      %inRng = arith.cmpi ult, %tx, %nGrp : index\n"
     << "      %init:2 = scf.if %inRng -> (" << accTy << ", i64) {\n"
     << "        %inPos = arith.addi %inRow, %tx : index\n"
     << "        %v0 = memref.load %inVal[%inPos] : memref<" << totalPartials << "x" << accTy << ">\n"
     << "        %i0 = memref.load %inIdx[%inPos] : memref<" << totalPartials << "xi64>\n"
     << "        scf.yield %v0, %i0 : " << accTy << ", i64\n"
     << "      } else {\n"
     << "        scf.yield %zeroF, %vocabI64 : " << accTy << ", i64\n"
     << "      }\n"
     << "      memref.store %init#0, %sVal[%tx] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "      memref.store %init#1, %sIdx[%tx] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "      gpu.barrier\n";
  for (uint32_t step = kVerifyBlockThreads / 2; step >= 1; step >>= 1) {
    emitNanFirstTreeStep(os, step, accTy);
  }
  os << "      %c0 = arith.constant 0 : index\n"
     << "      %is0 = arith.cmpi eq, %tx, %c0 : index\n"
     << "      scf.if %is0 {\n"
     << "        %fV = memref.load %sVal[%c0] : memref<" << kVerifyBlockThreads << "x" << accTy << ", 3>\n"
     << "        %fI = memref.load %sIdx[%c0] : memref<" << kVerifyBlockThreads << "xi64, 3>\n"
     << "        memref.store %fI, %outIdx[%by] : memref<" << rows << "xi64>\n"
     << "        memref.store %fV, %outMax[%by] : memref<" << rows << "x" << accTy << ">\n"
     << "      }\n"
     << "      gpu.terminator\n"
     << "    }\n"
     << "    return\n"
     << "  }\n"
     << "}\n";
  return os.str();
}

bool tryRunCachedMultiRowScan(NDArray* logits, LongType rows, LongType vocab,
                              LongType* argmaxOut, double* rowMaxOut,
                              int deviceId, graph::VulkanExecutionStream* stream,
                              LaunchContext* allocationContext) {
  const DataType dtype = logits->dataType();
  if (dtype != DataType::FLOAT32 && dtype != DataType::HALF && dtype != DataType::DOUBLE) {
    return false;
  }
  if (logits->offset() != 0 || logits->ordering() != 'c' ||
      !shape::strideDescendingCAscendingF(logits->shapeInfo())) {
    return false;
  }
  const int rank = logits->rankOf();
  if (rank < 1 || (vocab > 1 && logits->stridesOf()[rank - 1] != 1)) {
    return false;
  }
  if (rows > 1 && (rank < 2 || logits->stridesOf()[rank - 2] != vocab)) {
    return false;
  }

  auto* devCtx = graph::VulkanDeviceContext::getContext(deviceId);
  if (devCtx == nullptr || devCtx->isLost()) return false;
  const auto& caps = devCtx->caps();
  if (!caps.int64 || caps.maxComputeWorkGroupInvocations < kVerifyBlockThreads ||
      caps.maxComputeSharedMemorySize < kVerifyBlockThreads * 16 ||
      static_cast<uint64_t>(rows) > caps.maxComputeWorkGroupCount[1]) {
    return false;
  }
  if (dtype == DataType::HALF && (!caps.fp16 || !caps.storage16)) return false;
  if (dtype == DataType::DOUBLE && !caps.fp64) return false;

  const auto policy = graph::GraphCompilationPolicy::standaloneEagerOp();
  if (!policy.runtimeCompilationAllowed) return false;

  const uint64_t ctxGen = graph::VulkanDeviceContext::generation();
  auto& pool = graph::VulkanMemoryPool::getInstance();

  NDArray::prepareSpecialUse({}, {logits});
  graph::VulkanAllocRecord logitsRec;
  if (!pool.queryRecord(sd::graph::vulkan::dspBuffer(logits), logitsRec) ||
      logitsRec.buffer == VK_NULL_HANDLE) {
    return false;
  }
  if (caps.maxStorageBufferRange != 0 && logitsRec.bufferSize > caps.maxStorageBufferRange) {
    return false;
  }

  std::lock_guard<std::mutex> lock(gVerifyScanMutex);
  if (!gVerifyReleaserRegistered) {
    graph::VulkanDeviceContext::addResidentCacheReleaser(&releaseVerifyScanCaches);
    gVerifyReleaserRegistered = true;
  }

  for (const auto& f : gVerifyScanFailed) {
    if (f.deviceId == deviceId && f.ctxGen == ctxGen && f.dtype == dtype &&
        f.rows == rows && f.vocabSize == vocab) {
      return false;
    }
  }

  // Drop stale entries from older device-context generations.
  for (size_t i = 0; i < gVerifyScanCache.size();) {
    if (gVerifyScanCache[i].ctxGen != ctxGen) {
      destroyVerifyScanEntry(gVerifyScanCache[i]);
      gVerifyScanCache.erase(gVerifyScanCache.begin() + static_cast<ptrdiff_t>(i));
    } else {
      ++i;
    }
  }

  VerifyScanCacheEntry* found = nullptr;
  for (auto& entry : gVerifyScanCache) {
    if (entry.deviceId == deviceId && entry.dtype == dtype &&
        entry.rows == rows && entry.vocabSize == vocab &&
        entry.logitsBuf == logitsRec.buffer && entry.logitsGen == logitsRec.generation) {
      found = &entry;
      break;
    }
  }

  if (found == nullptr) {
    if (gVerifyScanCache.size() >= kVerifyCacheCapacity) {
      size_t victim = 0;
      for (size_t i = 1; i < gVerifyScanCache.size(); ++i) {
        if (gVerifyScanCache[i].lastUsed < gVerifyScanCache[victim].lastUsed) {
          victim = i;
        }
      }
      destroyVerifyScanEntry(gVerifyScanCache[victim]);
      gVerifyScanCache.erase(gVerifyScanCache.begin() + static_cast<ptrdiff_t>(victim));
    }

    const DataType accDtype = dtype == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    const uint32_t numGroups = static_cast<uint32_t>(
        std::min<LongType>(kVerifyMaxGroups, (vocab + kVerifyBlockThreads - 1) / kVerifyBlockThreads));

    VerifyScanCacheEntry entry;
    entry.deviceId = deviceId;
    entry.ctxGen = ctxGen;
    entry.dtype = dtype;
    entry.rows = rows;
    entry.vocabSize = vocab;
    entry.logitsBuf = logitsRec.buffer;
    entry.logitsGen = logitsRec.generation;

    entry.partialVal = NDArrayFactory::create(
        'c', std::vector<LongType>{rows * static_cast<LongType>(numGroups)}, accDtype, allocationContext);
    entry.partialIdx = NDArrayFactory::create(
        'c', std::vector<LongType>{rows * static_cast<LongType>(numGroups)}, DataType::INT64, allocationContext);
    entry.outIdx = NDArrayFactory::create(
        'c', std::vector<LongType>{rows}, DataType::INT64, allocationContext);
    entry.outVal = NDArrayFactory::create(
        'c', std::vector<LongType>{rows}, accDtype, allocationContext);

    NDArray::prepareSpecialUse({entry.partialVal, entry.partialIdx, entry.outIdx, entry.outVal}, {});
    graph::VulkanAllocRecord partValRec, partIdxRec, outIdxRec, outValRec;
    if (!pool.queryRecord(sd::graph::vulkan::dspBuffer(entry.partialVal), partValRec) ||
        !pool.queryRecord(sd::graph::vulkan::dspBuffer(entry.partialIdx), partIdxRec) ||
        !pool.queryRecord(sd::graph::vulkan::dspBuffer(entry.outIdx), outIdxRec) ||
        !pool.queryRecord(sd::graph::vulkan::dspBuffer(entry.outVal), outValRec) ||
        partValRec.buffer == VK_NULL_HANDLE || partIdxRec.buffer == VK_NULL_HANDLE ||
        outIdxRec.buffer == VK_NULL_HANDLE || outValRec.buffer == VK_NULL_HANDLE) {
      destroyVerifyScanEntry(entry);
      return false;
    }

    entry.handle = new graph::VulkanReplayHandle(deviceId);
    if (!entry.handle->beginCapture(stream)) {
      destroyVerifyScanEntry(entry);
      return false;
    }

    const std::string mlir1 = buildVerifyStage1Mlir(dtype, rows, vocab, numGroups);
    const std::string mlir2 = buildVerifyStage2Mlir(dtype, rows, vocab, numGroups);
    graph::VulkanResolvedPipeline p1;
    graph::VulkanResolvedPipeline p2;
    if (!entry.handle->acquirePipeline("verify_scan_stage1", mlir1, policy, 0, p1) ||
        !entry.handle->acquirePipeline("verify_scan_stage2", mlir2, policy, 0, p2) ||
        p1.bufferAddresses || p2.bufferAddresses ||
        p1.descriptorBindings.size() != 3 || p2.descriptorBindings.size() != 4) {
      entry.handle->endCapture(stream);
      destroyVerifyScanEntry(entry);
      gVerifyScanFailed.push_back(VerifyScanFailKey{deviceId, ctxGen, dtype, rows, vocab});
      return false;
    }

    VkDevice dev = entry.handle->getDevice();
    VkDescriptorPoolSize poolSize = {};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 7;
    VkDescriptorPoolCreateInfo poolInfo = {};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(dev, &poolInfo, nullptr, &entry.descPool) != VK_SUCCESS) {
      entry.handle->endCapture(stream);
      destroyVerifyScanEntry(entry);
      return false;
    }
    entry.device = dev;

    VkDescriptorSetLayout layouts[2] = {p1.descSetLayout, p2.descSetLayout};
    VkDescriptorSetAllocateInfo dsAlloc = {};
    dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAlloc.descriptorPool = entry.descPool;
    dsAlloc.descriptorSetCount = 2;
    dsAlloc.pSetLayouts = layouts;
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (vkAllocateDescriptorSets(dev, &dsAlloc, sets) != VK_SUCCESS) {
      entry.handle->endCapture(stream);
      destroyVerifyScanEntry(entry);
      return false;
    }

    auto makeBufInfo = [](const graph::VulkanAllocRecord& rec) -> VkDescriptorBufferInfo {
      VkDescriptorBufferInfo info = {};
      info.buffer = rec.buffer;
      info.offset = 0;
      info.range = rec.bufferSize > 0 ? rec.bufferSize : ((rec.logicalSize + 3u) & ~static_cast<VkDeviceSize>(3u));
      return info;
    };
    VkDescriptorBufferInfo b1[3] = {makeBufInfo(logitsRec), makeBufInfo(partValRec), makeBufInfo(partIdxRec)};
    VkDescriptorBufferInfo b2[4] = {makeBufInfo(partValRec), makeBufInfo(partIdxRec),
                                    makeBufInfo(outIdxRec), makeBufInfo(outValRec)};
    VkWriteDescriptorSet writes[7] = {};
    for (int i = 0; i < 3; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = sets[0];
      writes[i].dstBinding = p1.descriptorBindings[static_cast<size_t>(i)];
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &b1[i];
    }
    for (int i = 0; i < 4; ++i) {
      writes[3 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[3 + i].dstSet = sets[1];
      writes[3 + i].dstBinding = p2.descriptorBindings[static_cast<size_t>(i)];
      writes[3 + i].descriptorCount = 1;
      writes[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[3 + i].pBufferInfo = &b2[i];
    }
    vkUpdateDescriptorSets(dev, 7, writes, 0, nullptr);

    entry.handle->setNextDispatchLabel("verify_scan:0");
    entry.handle->recordDispatch(p1.pipeline, p1.layout, sets[0], numGroups,
                                 static_cast<uint32_t>(rows), 1);
    entry.handle->recordComputeBarrier();
    entry.handle->setNextDispatchLabel("verify_scan:1");
    entry.handle->recordDispatch(p2.pipeline, p2.layout, sets[1], 1,
                                 static_cast<uint32_t>(rows), 1);
    if (!entry.handle->endCapture(stream) || !entry.handle->finalize()) {
      destroyVerifyScanEntry(entry);
      return false;
    }

    gVerifyScanCache.push_back(entry);
    found = &gVerifyScanCache.back();
  }

  found->lastUsed = ++gVerifyScanTick;
  if (!found->handle->replay(stream)) {
    const size_t idx = static_cast<size_t>(found - gVerifyScanCache.data());
    destroyVerifyScanEntry(gVerifyScanCache[idx]);
    gVerifyScanCache.erase(gVerifyScanCache.begin() + static_cast<ptrdiff_t>(idx));
    return false;
  }

  NDArray::registerSpecialUse({found->outIdx, found->outVal}, {logits});

  // Single-wait compact readback of the requested per-row outputs only.
  std::vector<LongType> hostIdx;
  std::vector<float> hostMaxF32;
  std::vector<double> hostMaxF64;
  if (argmaxOut != nullptr) {
    hostIdx.resize(static_cast<size_t>(rows), 0);
    if (!pool.copyDeviceToHostAsync(hostIdx.data(), sd::graph::vulkan::dspBuffer(found->outIdx),
                                    static_cast<VkDeviceSize>(rows * sizeof(LongType)), stream)) {
      return false;
    }
  }
  if (rowMaxOut != nullptr) {
    if (dtype == DataType::DOUBLE) {
      hostMaxF64.resize(static_cast<size_t>(rows), 0.0);
      if (!pool.copyDeviceToHostAsync(hostMaxF64.data(), sd::graph::vulkan::dspBuffer(found->outVal),
                                      static_cast<VkDeviceSize>(rows * sizeof(double)), stream)) {
        return false;
      }
    } else {
      hostMaxF32.resize(static_cast<size_t>(rows), 0.0f);
      if (!pool.copyDeviceToHostAsync(hostMaxF32.data(), sd::graph::vulkan::dspBuffer(found->outVal),
                                      static_cast<VkDeviceSize>(rows * sizeof(float)), stream)) {
        return false;
      }
    }
  }
  if ((argmaxOut != nullptr || rowMaxOut != nullptr) && !stream->synchronize()) {
    return false;
  }

  if (argmaxOut != nullptr) {
    for (LongType r = 0; r < rows; ++r) {
      argmaxOut[r] = hostIdx[static_cast<size_t>(r)];
    }
  }
  if (rowMaxOut != nullptr) {
    for (LongType r = 0; r < rows; ++r) {
      rowMaxOut[r] = dtype == DataType::DOUBLE ? hostMaxF64[static_cast<size_t>(r)]
                                               : static_cast<double>(hostMaxF32[static_cast<size_t>(r)]);
    }
  }
  return true;
}

}  // namespace

void vulkanVerificationRowScan(NDArray* logits, LongType rows, LongType* argmaxOut,
                               double* rowMaxOut, LaunchContext* context) {
  if (logits == nullptr || rows <= 0) {
    THROW_EXCEPTION(
        "Vulkan verification scan received a null logits array or a "
        "non-positive row count");
  }
  const LongType vocab = logits->sizeAt(logits->rankOf() - 1);
  if (vocab <= 0 || rows * vocab > logits->lengthOf()) {
    THROW_EXCEPTION(
        "Vulkan verification scan row count exceeds the logits array");
  }
  requireVulkanOwned(logits);

  LaunchContext* allocationContext =
      context != nullptr ? context : LaunchContext::defaultContext();
  const int deviceId = logits->getDataBuffer()->deviceId();
  auto* stream = resolveStream(allocationContext, deviceId);

  if (tryRunCachedMultiRowScan(logits, rows, vocab, argmaxOut, rowMaxOut,
                               deviceId, stream, allocationContext)) {
    return;
  }

  // The reductions cover every last-axis row of the array (the TAD reduce is
  // per row); the caller reads only the first `rows` entries, so stale values
  // in the array's rows past the active prefix are computed and never read --
  // the same rows the controller's pointer scan never touched.
  NDArray* argmaxValues = nullptr;
  NDArray* maxValues = nullptr;
  struct ScanCleanup {
    NDArray*& a;
    NDArray*& b;
    ~ScanCleanup() {
      delete a;
      delete b;
    }
  } cleanup{argmaxValues, maxValues};
  if (argmaxOut != nullptr) {
    argmaxValues = createReduceOutput(logits, DataType::INT64, allocationContext);
    if (argmaxValues->getDataBuffer()->deviceId() != deviceId) {
      THROW_EXCEPTION(
          "Vulkan verification scan argmax output does not reside on the "
          "logits' device");
    }
  }
  if (rowMaxOut != nullptr) {
    maxValues = createReduceOutput(logits, logits->dataType(), allocationContext);
    if (maxValues->getDataBuffer()->deviceId() != deviceId) {
      THROW_EXCEPTION(
          "Vulkan verification scan row-max output does not reside on the "
          "logits' device");
    }
  }

  if (argmaxValues != nullptr) {
    sd::ops::argmax descriptor;
    std::vector<NDArray*> inputs{logits};
    std::vector<NDArray*> outputs{argmaxValues};
    runEagerRow(descriptor.getOpHash(), std::vector<LongType>{-1}, inputs,
                outputs, stream, "argmax");
  }
  if (maxValues != nullptr) {
    sd::ops::reduce_max descriptor;
    std::vector<NDArray*> inputs{logits};
    std::vector<NDArray*> outputs{maxValues};
    runEagerRow(descriptor.getOpHash(), std::vector<LongType>{-1}, inputs,
                outputs, stream, "reduce_max");
  }

  // The one device-to-host traffic of the scan: the compact per-row results,
  // never a logits row.
  if (argmaxValues != nullptr) {
    argmaxValues->syncToHost();
    for (LongType r = 0; r < rows; ++r) {
      argmaxOut[r] = argmaxValues->e<LongType>(r);
    }
  }
  if (maxValues != nullptr) {
    maxValues->syncToHost();
    for (LongType r = 0; r < rows; ++r) {
      rowMaxOut[r] = maxValues->e<double>(r);
    }
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
