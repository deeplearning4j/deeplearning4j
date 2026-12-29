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

/**
 * NativeOps JNI entry points for the native C++ graph executor (DSP) — CPU backend.
 * Split from NativeOps.cpp for modularity.
 *
 * Provides:
 *   - compileDynamicShapePlan / executeDynamicShapePlan / freeDynamicShapePlan
 *   - clearDynamicShapePlanCaches
 *   - loadModelFromFile / compileModelPlan / freeLoadedModel
 *   - getPlanNumExternalInputs / getPlanNumRequestedOutputs / getPlanNumSlots
 */

#include <dsp/NativeOpsDsp.h>
#include <execution/LaunchContext.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspBufferPool.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspVerifyUtils.h>
#include <legacy/NativeOps.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativePlanCache.h>
#include <graph/NativePlanCompiler.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/SdnbReader.h>
#include <graph/SdzReader.h>
#include <graph/ReplayCacheManager.h>
#include <memory/DspFaultCounters.h>
#include <system/common.h>
#include <system/Environment.h>
#include <system/config/DispatchEpoch.h>
#include <system/config/RoutingPolicy.h>

#include <config.h>
#if HAVE_TRITON && defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
#include <graph/gpu/TritonGraphBackend.h>
#elif HAVE_TRITON && HAVE_TRITON_CPU
#include <graph/gpu/TritonCpuGraphBackend.h>
#endif

#include <cstring>
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <cctype>
#include <map>
#include <string>
#include <sstream>
#include <thread>

using namespace sd;
using namespace sd::graph;

// ─── Plan compilation and execution ──────────────────────────────────────────

sd::Pointer compileDynamicShapePlan(sd::Pointer serializedPlan, sd::LongType planSize) {
  try {
    if (serializedPlan == nullptr || planSize <= 0) {
      DSP_DIAG(COMPILE, "compileDynamicShapePlan: null or empty plan data");
      return nullptr;
    }

    auto* plan = NativeDynamicShapePlan::fromSerializedPlan(serializedPlan, planSize);
    if (plan == nullptr) {
      DSP_DIAG(COMPILE, "compileDynamicShapePlan: failed to parse plan (%lld bytes)",
               static_cast<long long>(planSize));
      return nullptr;
    }

    DSP_DIAG(COMPILE, "compiled plan: %d slots, %d inputs, %d outputs",
             plan->getNumSlots(), plan->getNumExternalInputs(), plan->getNumRequestedOutputs());

    return reinterpret_cast<sd::Pointer>(plan);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "compileDynamicShapePlan: exception: %s", e.what());
    return nullptr;
  }
}

namespace sd {
namespace graph {
void pushOutputAxis1Slices(const sd::LongType* iArgs, size_t count);
void popOutputAxis1Slices();
}  // namespace graph
}  // namespace sd

// Both JNI entries share validation, output mapping and non-owning publication.
static int executePlanContext(
    sd::Pointer planHandle,
    OpaqueContext* opContext,
    sd::Pointer stream, bool steadyState) {
  const char* entryPoint = steadyState ? "executeSteadyStatePlan" : "executeDynamicShapePlan";
  // Also disarm on JNI validation failures that never reach NativeDynamicShapePlan::execute.
  struct RandomBindingReset {
    NativeDynamicShapePlan* plan;
    ~RandomBindingReset() { if (plan != nullptr) plan->bindRandomGenerator(nullptr); }
  } randomBindingReset{reinterpret_cast<NativeDynamicShapePlan*>(planHandle)};
  // Keep Java-visible error reporting in sync with CUDA NativeOps_dsp behavior.
  auto setError = [](int code, const char* msg) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(code);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(msg);
  };
  // Every failure returns a Status code (-1 for a native exception) so callers can name it:
  // the plan's own status passes through, and this entry's own failures map onto Status.
  const int badInput = static_cast<int>(Status::BAD_INPUT);
  const int badArguments = static_cast<int>(Status::BAD_ARGUMENTS);

  try {
    if (planHandle == nullptr) {
      const char* msg = steadyState ? "executeSteadyStatePlan: null plan handle"
                                    : "executeDynamicShapePlan: null plan handle";
      DSP_DIAG(EXECUTE, "%s", msg);
      setError(badInput, msg);
      return badInput;
    }
    if (opContext == nullptr) {
      const char* msg = steadyState ? "executeSteadyStatePlan: null opContext"
                                    : "executeDynamicShapePlan: null opContext";
      DSP_DIAG(EXECUTE, "%s", msg);
      setError(badInput, msg);
      return badInput;
    }

    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

    int numInputs = static_cast<int>(opContext->width());
    const int boundOutputCount = static_cast<int>(opContext->outputWidth());
    const int numOutputs = plan->resolveExecutionOutputCount(boundOutputCount);

    if (numInputs != plan->getNumExternalInputs()) {
      char buf[256];
      snprintf(buf, sizeof(buf), "%s: input count mismatch: got %d, expected %d",
               entryPoint, numInputs, plan->getNumExternalInputs());
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(badInput, buf);
      return badInput;
    }
    if (numOutputs < 0) {
      char buf[256];
      snprintf(buf, sizeof(buf), "%s: output count mismatch: got %d, expected %d",
               entryPoint, boundOutputCount, plan->getNumRequestedOutputs());
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(badArguments, buf);
      return badArguments;
    }

    std::vector<NDArray*> inputPtrs(numInputs);
    for (int i = 0; i < numInputs; i++) {
      inputPtrs[i] = opContext->array(i);
      if (inputPtrs[i] == nullptr) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s: null input at index %d", entryPoint, i);
        DSP_DIAG(EXECUTE, "%s", buf);
        setError(badInput, buf);
        return badInput;
      }
      // A closed, destroyed or invalid input buffer is the caller's error; the message
      // names the input.
      auto* db = inputPtrs[i]->dataBuffer();
      if (db != nullptr) {
        if (db->isClosed() || db->isDestroyed() || !db->isValid()) {
          char buf[256];
          snprintf(buf, sizeof(buf),
                   "%s: stale buffer at input %d (closed=%d destroyed=%d valid=%d)",
                   entryPoint, i, db->isClosed() ? 1 : 0, db->isDestroyed() ? 1 : 0, db->isValid() ? 1 : 0);
          DSP_DIAG(EXECUTE, "%s", buf);
          setError(badInput, buf);
          return badInput;
        }
        DSP_DIAG(EXECUTE, "executeDSP: input[%d] ndarray=%p db=%p closed=%d const=%d special=%p primary=%p destroyed=%d valid=%d lenBytes=%lld",
                 i, (void*)inputPtrs[i], (void*)db, db->isClosed() ? 1 : 0,
                 db->isConstant ? 1 : 0, db->special(), db->primary(),
                 db->isDestroyed() ? 1 : 0, db->isValid() ? 1 : 0,
                 (long long)db->getLenInBytes());
      }

      // DIAGNOSTIC: Dump raw bytes and INT64 values for INT64 inputs (to find source of negative gather indices)
      if (inputPtrs[i]->dataType() == sd::DataType::INT64 && db != nullptr) {
        void* primary = db->primary();
        sd::LongType len = inputPtrs[i]->lengthOf();
        if (primary != nullptr && len > 0 && len <= 32) {
          int8_t* rawBytes = reinterpret_cast<int8_t*>(primary);
          sd::LongType offset = inputPtrs[i]->offset();
          sd_debug("DSP_INT64_INPUT: idx=%d len=%lld offset=%lld dtype=%d addr=%p\n",
                    i, (long long)len, (long long)offset,
                    (int)inputPtrs[i]->dataType(), primary);
          sd_debug("  rawBytes[0..%lld]: ", (long long)(len * 8 - 1));
          for (sd::LongType b = 0; b < len * 8; b++) {
            sd_debug("%02x ", (unsigned char)rawBytes[b]);
          }
          sd_debug("%s", "\n");
          int64_t* asInt64 = reinterpret_cast<int64_t*>(primary);
          sd_debug("%s", "  asInt64[]: ");
          for (sd::LongType e = 0; e < len; e++) {
            sd_debug("%lld ", (long long)asInt64[e + offset]);
          }
          sd_debug("%s", "\n");
          int32_t* asInt32 = reinterpret_cast<int32_t*>(primary);
          sd_debug("%s", "  asInt32[]: ");
          for (sd::LongType e = 0; e < len * 2; e++) {
            sd_debug("%d ", asInt32[e]);
          }
          sd_debug("%s", "\n");
        }
      }
    }

    // Initialize outputPtrs to nullptr — NOT from opContext->outputArray(i).
    //
    // Rationale: the Java side places dummy Nd4j.empty(FLOAT) arrays (shape=[])
    // into the opContext output slots before calling here.  If we pre-populate
    // outputPtrs from those dummies and plan->execute() then writes nullptr for
    // an output whose slotIdx==-1 (CONSTANT/VARIABLE/pruned-op-output), the
    // post-execute loop sees nullptr and skips setOutputArray — leaving the dummy
    // in _fastpath_out.  Java then reads shape [] from getOutputArrayNative and
    // crashes downstream (e.g. "Illegal set of indices for array: []").
    //
    // By starting with nullptr, plan->execute() can only fill slots it actually
    // produced.  Any slot that stays nullptr after execute is either a
    // CONSTANT/VARIABLE (Java handles those before calling getOutputArrayNative)
    // or a genuine plan bug (Java throws a clear RuntimeException at index i).
    std::vector<NDArray*> outputPtrs(numOutputs, nullptr);

    // Pass through the execution stream from Java. CUDA-backed DSP execution relies on
    // a consistent stream for Triton launches, KV scatter, and downstream consumers.
    // CPU backends ignore the pointer inside NativeDynamicShapePlan::execute().
    struct OutputAxis1SliceScope {
      explicit OutputAxis1SliceScope(OpaqueContext* c) {
        auto* iArgs = c != nullptr ? c->getIArguments() : nullptr;
        sd::graph::pushOutputAxis1Slices(iArgs != nullptr ? iArgs->data() : nullptr,
                                         iArgs != nullptr ? iArgs->size() : 0);
      }
      ~OutputAxis1SliceScope() { sd::graph::popOutputAxis1Slices(); }
    } outputAxis1SliceScope(opContext);

    auto status = steadyState
        ? plan->executeSteadyState(inputPtrs.data(), numInputs, outputPtrs.data(), numOutputs, stream)
        : plan->execute(inputPtrs.data(), numInputs, outputPtrs.data(), numOutputs, stream);

    if (status != Status::OK) {
      const char* existingMsg = sd::LaunchContext::defaultContext()->errorReference()->errorMessage();
      char buf[512];
      if (existingMsg != nullptr && existingMsg[0] != '\0') {
        // Keep the originating detail first: ErrorReference stores only 256 bytes,
        // so a wrapper prefix here used to truncate the actual slot/backend cause.
        snprintf(buf, sizeof(buf), "%s [%s returned %s (%d)]",
                 existingMsg, entryPoint, dsp::dspStatusName(status), static_cast<int>(status));
      } else {
        snprintf(buf, sizeof(buf),
                 "%s returned %s (%d) without native failure detail; "
                 "the originating plan path did not set LaunchContext::errorReference",
                 entryPoint, dsp::dspStatusName(status), static_cast<int>(status));
      }
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(static_cast<int>(status), buf);
      return static_cast<int>(status);
    }

    for (int i = 0; i < numOutputs; i++) {
      if (outputPtrs[i] != nullptr) {
        opContext->setOutputArray(i, outputPtrs[i], false);
      }
    }

    return 0;
  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "%s: exception: %s", entryPoint, e.what());
    setError(-1, e.what());
    return -1;
  }
}

SD_LIB_EXPORT int updatePlanRuntimeIArgs(sd::Pointer planHandle, OpaqueContext* invocation, int count,
                                         const int* slotIndices, const int* offsets, int valueCount,
                                         const sd::LongType* values) {
  auto* error = sd::LaunchContext::defaultContext()->errorReference();
  error->setErrorCode(0);
  error->setErrorMessage("");
  try {
    if (planHandle == nullptr || invocation == nullptr)
      THROW_EXCEPTION("updatePlanRuntimeIArgs requires a live plan and invocation Context");
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->updateRuntimeIArgs(
        invocation, count, slotIndices, offsets, valueCount, values);
    return 0;
  } catch (const std::exception& e) {
    error->setErrorCode(1);
    error->setErrorMessage(e.what());
    return 1;
  }
}

int executeDynamicShapePlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
  return executePlanContext(planHandle, opContext, stream, false);
}

int executeSteadyStatePlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
  return executePlanContext(planHandle, opContext, stream, true);
}

void freeDynamicShapePlan(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    delete plan;
  }
}

// ─── NativePlanCache JNI entry points ────────────────────────────────────────

sd::Pointer createNativePlanCache() {
  try {
    return reinterpret_cast<sd::Pointer>(new sd::graph::NativePlanCache());
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

int freeNativePlanCache(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 1;
  try {
    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
    // Never destroy a cache while a borrower still owns a raw plan handle.
    // The caller can retry after releasing all executor leases.
    cache->clear();
    if (cache->pinnedCount() != 0) {
      DSP_DIAG(MEMORY, "freeNativePlanCache: refused while %zu plan lease(s) remain",
               cache->pinnedCount());
      return 0;
    }
    delete cache;
    return 1;
  } catch (const std::exception& e) {
    // The teardown failed part-way: the cache is kept so its owner's release can retry it.
    safeSetErrorContext(1, e.what());
    return -1;
  }
}

int freeAbandonedNativePlanCache(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 1;
  // During JVM shutdown plan teardown is skipped and the process reclaims the cache.
  if (sd::graph::NativePlanCache::isShutdownInProgress()) return 1;
  try {
    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
    // The owning graph was collected, and every borrower of these leases with it.
    cache->releaseOrphanedLeasesAndClear();
    if (cache->size() != 0 || cache->pinnedCount() != 0) {
      if (sd::graph::NativePlanCache::isShutdownInProgress()) return 1;
      // A borrower leased a plan after its owner was collected; deleting the cache
      // would leave it dangling, so keep the cache and fail.
      char message[192];
      snprintf(message, sizeof(message),
               "freeAbandonedNativePlanCache: cache %p kept %zu plan(s), %zu leased, after its owner was collected",
               cacheHandle, cache->size(), cache->pinnedCount());
      DSP_DIAG(MEMORY, "%s", message);
      safeSetErrorContext(1, message);
      return 0;
    }
    delete cache;
    return 1;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return 0;
  }
}

void clearNativePlanCacheHandle(sd::Pointer cacheHandle) {
  if (!cacheHandle) return;
  reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->clear();
}

void setNativePlanCacheMaxBytes(sd::LongType maxBytes) {
  sd::graph::NativePlanCache::setGlobalMaxCacheBytes(maxBytes > 0 ? static_cast<size_t>(maxBytes) : 0);
}

sd::LongType getNativePlanCacheMaxBytes() {
  return static_cast<sd::LongType>(sd::graph::NativePlanCache::globalMaxCacheBytes());
}

sd::LongType trimNativePlanCacheHandle(sd::Pointer cacheHandle, sd::LongType targetMaxBytes) {
  if (!cacheHandle) return 0;
  size_t target = targetMaxBytes > 0 ? static_cast<size_t>(targetMaxBytes) : 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->trimUnpinned(target));
}

sd::LongType getNativePlanCacheEstimatedBytes(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->estimatedTotalOwnedBytes());
}

// The CPU backend has no persistent device allocations or cuBLAS workspaces.
sd::LongType getDirectAllocationFailureCount(int deviceId) { return 0; }

sd::LongType getCublasWorkspaceAllocationFailureCount(int deviceId) { return 0; }

sd::LongType getDspFaultCount(int kind) { return static_cast<sd::LongType>(sd::memory::dspFaultCount(kind)); }

const char* getDspLastFaultReason(int kind) { return sd::memory::dspLastFaultReason(kind); }

sd::Pointer dispatchNativePlan(sd::Pointer cacheHandle,
                               sd::Pointer planBytes,
                               sd::LongType planBytesLen,
                               sd::Pointer outputNames,
                               sd::LongType numOutputs,
                               sd::Pointer phShapeInfoPtrs,
                               sd::LongType numPlaceholders,
                               int graphExecutionMode,
                               int newBorrower) {
  try {
    if (!cacheHandle) THROW_EXCEPTION("dispatchNativePlan: cacheHandle is null");

    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);

    // Build the output-set hash: FNV-1a over sorted names (order-independent).
    // outputNames is a char** (array of C-string pointers), matching compileDynamicShapePlan's
    // requestedOutputNames convention (passed from Java as PointerPointer of BytePointers).
    auto** namesArr = reinterpret_cast<const char**>(outputNames);
    std::vector<std::string> names;
    names.reserve(numOutputs);
    for (sd::LongType i = 0; i < numOutputs; i++) {
      if (namesArr[i]) names.emplace_back(namesArr[i]);
    }
    std::sort(names.begin(), names.end());

    uint64_t h = 14695981039346656037ULL;  // FNV-1a offset basis
    for (auto& n : names) {
      for (char c : n) { h ^= static_cast<uint8_t>(c); h *= 1099511628211ULL; }
      h ^= 0; h *= 1099511628211ULL;  // NUL separator
    }

    sd::graph::NativePlanCache::Key key;
    key.outputSetHash = h;
    {
      // Full-plan structural identity (see Key::planContentHash contract).
      uint64_t ph = 14695981039346656037ULL;
      const auto* pb = reinterpret_cast<const uint8_t*>(planBytes);
      for (sd::LongType i = 0; i < planBytesLen; i++) {
        ph ^= pb[i];
        ph *= 1099511628211ULL;
      }
      key.planContentHash = ph;
    }
    auto** ptrs = reinterpret_cast<sd::LongType**>(phShapeInfoPtrs);
    key.phShapeContentHash = sd::graph::NativePlanCache::hashShapeInfoContents(ptrs, numPlaceholders);
    key.phCount = numPlaceholders;
    key.graphExecutionMode = graphExecutionMode;
    // Thread isolation: hash std::this_thread::get_id() into a uint64_t so each
    // thread gets its own plan instance with independent execution state.
    key.threadId = std::hash<std::thread::id>{}(std::this_thread::get_id());
    // ADR-0168: fold the dispatch fingerprint (routing policy, numerics permissions, helper config, Triton
    // compile scope -- one atomic load) into the cache key (see Key::dispatchFingerprint's doc comment).
    key.dispatchFingerprint = sd::config::DispatchEpoch::getInstance().fingerprint();

    // Factory: deserialize and build the plan on cold miss.
    // Mode is passed to fromSerializedPlan so it's set BEFORE buildSegments() —
    // segments are born with the correct selectedBackend (one flow, no reclassification).
    auto factory = [&]() -> sd::graph::NativeDynamicShapePlan* {
      return NativeDynamicShapePlan::fromSerializedPlan(
          planBytes, planBytesLen,
          static_cast<sd::graph::GraphExecutionMode>(graphExecutionMode));
    };

    // Cache hits acquire a lease only for a distinct borrower. Same-executor
    // redispatches pass newBorrower=0 and must not accumulate pins.
    auto* plan = cache->getOrInsert(key, factory, newBorrower != 0);
    if (plan && newBorrower != 0) {
      // Borrower switch on cache HIT — see NativeOpsDsp.h contract.
      plan->invalidateExternalViewSlotsOnReacquire();
    }
    return reinterpret_cast<sd::Pointer>(plan);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

int retainNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle) {
  if (!cacheHandle || !planHandle) return 0;
  auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
  auto* plan = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
  return cache->retainPlan(plan) ? 1 : 0;
}

void unpinNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle) {
  if (!cacheHandle || !planHandle) return;
  auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
  auto* plan  = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
  cache->unpinPlan(plan);
}

void setPlanCacheShutdownInProgress(bool inProgress) {
  sd::graph::NativePlanCache::setShutdownInProgress(inProgress);
  if (inProgress) {
    sd::graph::DspBufferPool::destroyAll();
  }
}

void clearDynamicShapePlanCaches(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    plan->clearShapeCaches();
  }
}

void clearAllDynamicShapePlanCachesForce(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    plan->clearAllShapeCachesForce();
  }
}

int releaseGpuIntermediatesAfterOutputCopy(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->releaseGpuIntermediatesAfterOutputCopy();
}

int releaseGpuIntermediates(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->releaseGpuIntermediates();
}

// ─── Replay diagnostics (Phase 2) ──────────────────────────────────────────

unsigned long long getPlanReplaySignatureHash(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return 0;
  return segments[segIdx].exec.replaySignatureHash;
}

int getPlanReplayUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return 0;
  return segments[segIdx].exec.replayUnitCount;
}

int getSegmentExecutionCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return -1;
  return segments[segIdx].exec.executionCount;
}

int getPlanSegmentCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return static_cast<int>(plan->getSegments().size());
}

// ─── Plan introspection ──────────────────────────────────────────────────────

int getPlanNumExternalInputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumExternalInputs();
}

const char* getPlanExternalInputName(sd::Pointer planHandle, int index) {
  if (planHandle == nullptr) return nullptr;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (index < 0 || index >= plan->getNumExternalInputs()) return nullptr;
  const std::string& name = plan->getExternalInputName(index);
  return name.empty() ? nullptr : name.c_str();
}

int getPlanGraphExecutionMode(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return static_cast<int>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getGraphExecutionMode());
}

int getPlanNumRequestedOutputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumRequestedOutputs();
}

int getPlanNumSlots(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumSlots();
}

// ─── CUDA Graph control (unsupported on CPU) ────────────────────────────────

void setPlanCudaGraphsEnabled(sd::Pointer planHandle, bool enabled) {
  // CUDA graph capture is a CUDA-only optimization. Java may request it from
  // backend-agnostic DSP code, but applying that flag to a cached CPU plan can
  // mutate the plan after execution has started and violate its lifecycle.
  // CPU graph execution is controlled independently by GraphExecutionMode.
  (void)planHandle;
  (void)enabled;
}

void setPlanJitMode(sd::Pointer planHandle, int mode) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    if (mode == 3) {
      plan->setJitMode(sd::graph::JitMode::GRAPH_ONLY);
      plan->setRuntimeCompilationAllowed(false);
      return;
    }
    sd::graph::JitMode jitMode;
    switch (mode) {
      case 1: jitMode = sd::graph::JitMode::JIT_ONLY; break;
      case 2: jitMode = sd::graph::JitMode::GRAPH_PLUS_JIT; break;
      default: jitMode = sd::graph::JitMode::GRAPH_ONLY; break;
    }
    plan->setJitMode(jitMode);
  }
}

void setPlanRuntimeCompilationAllowed(sd::Pointer planHandle, bool allowed) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setRuntimeCompilationAllowed(allowed);
  }
}

void setPlanRuntimeArtifactDirectory(sd::Pointer planHandle, const char* directory) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setRuntimeArtifactDirectory(
        directory == nullptr ? std::string() : std::string(directory));
  }
}

void setPlanArtifactOutputDirectory(sd::Pointer planHandle, const char* directory) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setArtifactOutputDirectory(
        directory == nullptr ? std::string() : std::string(directory));
  }
}

void setPlanMinCaptureSegmentSize(sd::Pointer planHandle, int minSize) {
  // Segment sizes are now auto-discovered from graph structure; this is a no-op.
}

void setPlanMaxCaptureSegmentSize(sd::Pointer planHandle, int maxSize) {
  // Segment sizes are now auto-discovered from graph structure; this is a no-op.
}

void setPlanShapesFrozen(sd::Pointer planHandle, bool frozen) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setShapesFrozen(frozen);
  }
}

void setPlanShapeOnlyMode(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setShapeOnlyMode(enabled);
  }
}

void setPlanExecutionTimingEnabled(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setExecutionTimingEnabled(enabled);
  }
}

void setPlanTraceEnabled(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setTraceEnabled(enabled);
  }
}

void setPlanExplicitPlacement(sd::Pointer planHandle, bool pinned) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setExplicitPlacement(pinned);
  }
}

int getPlanNumSegments(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return static_cast<int>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegments().size());
}

int getPlanNumCapturedGraphSegments(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumCapturedGraphSegments();
}

int getPlanTotalGraphReplays(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getTotalGraphReplays();
}

bool validatePlanCapturedGraph(sd::Pointer planHandle) {
  // CPU backend: no CUDA graphs, always valid
  return true;
}

int getPlanNumHostOnlyOps(sd::Pointer planHandle) {
  return 0;  // No CUDA graph capture on CPU
}

const char* getPlanHostOnlyOpNames(sd::Pointer planHandle) {
  static const char* empty = "";
  return empty;
}

void printPlanCapturedGraphDebug(sd::Pointer planHandle) {
  // No-op on CPU backend
}

const char* getPlanCaptureStats(sd::Pointer planHandle) {
  static thread_local char buf[512];
  if (planHandle == nullptr) {
    snprintf(buf, sizeof(buf), "null");
    return buf;
  }
  const auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  // These are real plan counters, not GPU-only placeholders. The checked KV
  // scatter regression uses the same no-wait/no-transfer contract on CPU.
  snprintf(buf, sizeof(buf),
      "cpu-backend hostWaits=%llu reboundCopies=%llu reboundCopyBytes=%llu "
      "reboundWritebacks=%llu reboundWritebackBytes=%llu stateCopies=%llu "
      "stateCopyBytes=%llu stateWritebacks=%llu stateWritebackBytes=%llu",
      static_cast<unsigned long long>(plan->getHostWaitCount()),
      static_cast<unsigned long long>(plan->getReboundCopyCount()),
      static_cast<unsigned long long>(plan->getReboundCopyBytes()),
      static_cast<unsigned long long>(plan->getReboundWritebackCount()),
      static_cast<unsigned long long>(plan->getReboundWritebackBytes()),
      static_cast<unsigned long long>(plan->getStateCopyCount()),
      static_cast<unsigned long long>(plan->getStateCopyBytes()),
      static_cast<unsigned long long>(plan->getStateWritebackCount()),
      static_cast<unsigned long long>(plan->getStateWritebackBytes()));
  return buf;
}

// =============================================================================
// Per-Segment Replay State (CPU backend)
// =============================================================================

int getPlanSegmentReplayState(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return -1;
  auto& seg = segs[segmentIdx];
  // Composite capture uses merged/composite replay handles instead of the
  // monolithic replayHandle (which is an EMPTY sentinel for workspace only).
  // Report READY when any composite handle is ready.
  if (plan->hasCompositeHandles(seg)) {
    return static_cast<int>(sd::graph::ReplayState::READY);
  }
  if (!seg.exec.replayHandle) return -1;
  return static_cast<int>(seg.exec.replayHandle->getState());
}

int getPlanSegmentReplayCount(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  // Aggregate replay counts from composite handles (merged + per-island).
  // Composite capture stores graphs in mergedReplayHandles/compositeReplayHandles,
  // NOT in the monolithic replayHandle (which is an EMPTY sentinel).
  auto& sched = seg.exec.compositeReplaySchedule;
  int compositeReplays = 0;
  for (auto& h : sched.mergedReplayHandles) {
    if (h != nullptr && h->isReady()) {
      compositeReplays += h->getStatistics().replayCount;
    }
  }
  for (auto& h : sched.compositeReplayHandles) {
    if (h != nullptr && h->isReady()) {
      compositeReplays += h->getStatistics().replayCount;
    }
  }
  if (compositeReplays > 0) return compositeReplays;
  // Fallback to monolithic handle
  if (!seg.exec.replayHandle) return 0;
  return seg.exec.replayHandle->getStatistics().replayCount;
}

const char* getPlanSegmentBackendName(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return "";
  auto& seg = segs[segmentIdx];
  // Use compiledByBackend first — it's set for both composite and monolithic paths
  if (!seg.exec.compiledByBackend.empty()) return seg.exec.compiledByBackend.c_str();
  if (!seg.exec.replayHandle) return "";
  return seg.exec.replayHandle->backendName();
}

const char* getPlanSegmentStatisticsJson(sd::Pointer planHandle, int segmentIdx) {
  static thread_local char buf[1024];
  if (planHandle == nullptr) { buf[0] = '\0'; return buf; }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { buf[0] = '\0'; return buf; }
  auto& seg = segs[segmentIdx];
  int numOps = seg.def.endSlot - seg.def.startSlot + 1;
  // Composite-aware: prefer compiledByBackend, aggregate composite replay counts
  const char* backend = !seg.exec.compiledByBackend.empty()
      ? seg.exec.compiledByBackend.c_str()
      : (seg.exec.replayHandle ? seg.exec.replayHandle->backendName() : "");
  int replayCount = 0;
  int replayState = -1;
  int mergedGroups = static_cast<int>(seg.exec.compositeReplaySchedule.mergedReplayHandles.size());
  int compositeIslands = 0;
  // Check composite handles first
  bool hasComposite = plan->hasCompositeHandles(seg);
  auto& sched = seg.exec.compositeReplaySchedule;
  if (hasComposite) {
    replayState = static_cast<int>(sd::graph::ReplayState::READY);
    for (auto& h : sched.mergedReplayHandles) {
      if (h && h->isReady()) replayCount += h->getStatistics().replayCount;
    }
    for (auto& h : sched.compositeReplayHandles) {
      if (h && h->isReady()) { replayCount += h->getStatistics().replayCount; compositeIslands++; }
    }
  } else if (seg.exec.replayHandle) {
    replayCount = seg.exec.replayHandle->getStatistics().replayCount;
    replayState = static_cast<int>(seg.exec.replayHandle->getState());
  }
  snprintf(buf, sizeof(buf),
           "{\"numOperations\":%d,\"startSlot\":%d,\"endSlot\":%d,\"replayCount\":%d,\"replayState\":%d,"
           "\"backendName\":\"%s\",\"executionCount\":%d,"
           "\"capturable\":%s,\"compilationFailed\":%s,\"compiledByBackend\":\"%s\","
           "\"mergedGroups\":%d,\"compositeIslands\":%d}",
           numOps, seg.def.startSlot, seg.def.endSlot, replayCount, replayState, backend, seg.exec.executionCount,
           seg.def.isCapturable ? "true" : "false",
           seg.exec.compilationFailed ? "true" : "false",
           seg.exec.compiledByBackend.c_str(),
           mergedGroups, compositeIslands);
  return buf;
}

int getPlanSegmentExecutionCount(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  return segs[segmentIdx].exec.executionCount;
}

int getPlanSegmentExecutionPhase(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return -1;
  return segs[segmentIdx].exec.getExecutionPhaseCode();
}

int getPlanPhase(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->getPlanPhaseCode();
}

int getPlanPointersStable(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->arePointersStable() ? 1 : 0;
}

int getPlanFrozenExecutionCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  // plan->isShapesFrozen() covers SHAPES_FROZEN and REPLAYING (SEALED).
  // Also include REPLAY_BLOCKED — shapes are frozen there too (plan was sealed
  // on CPU but no hardware graph backend is available). Use postFreezeExecCount
  // from the lifecycle for REPLAY_BLOCKED since segment exec counts stop
  // incrementing after blockReplay() fires.
  if (!plan->isShapesFrozen()) {
    if (plan->planLifecycle().isReplayBlocked()) {
      return plan->planLifecycle().postFreezeExecCount;
    }
    return -1;
  }
  auto& segs = plan->getSegments();
  int maxExecCount = 0;
  for (auto& seg : segs) {
    if (seg.exec.executionCount > maxExecCount)
      maxExecCount = seg.exec.executionCount;
  }
  return maxExecCount;
}

int getPlanSlotState(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->getSlotStateCode(slotIdx);
}

const char* getPlanSlotOpName(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return "";
  return plan->getSlots()[slotIdx].ident.opName.c_str();
}

int getPlanSlotFlags(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return -1;
  auto& slot = plan->getSlots()[slotIdx];
  int flags = 0;
  if (slot.isViewCapableOp())                    flags |= (1 << 0);
  if (slot.isDataDependent())                    flags |= (1 << 1);
  if (slot.flags.outputShapeDependsOnInputValues) flags |= (1 << 2);
  if (slot.isIdentityOp())                       flags |= (1 << 3);
  if (slot.flags.inPlaceFused)                  flags |= (1 << 4);
  if (slot.fusedChain.isFusedChainHead)              flags |= (1 << 5);
  if (slot.fusedChain.isFusedChainTail)              flags |= (1 << 6);
  if (slot.needsZeroedOutput())                  flags |= (1 << 7);
  if (slot.flags.needsIntLongSync)              flags |= (1 << 8);
  if (slot.shapeCache.shapeStatic)                   flags |= (1 << 9);
  if (slot.slotPhase.isSealed() && slot.slotPhase.isConstant) flags |= (1 << 10);
  return flags;
}

int getPlanSlotTargetDevice(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -2;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSlotTargetDevice(slotIdx);
}

int getPlanSegmentTargetDevice(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -2;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentTargetDevice(segmentIdx);
}

int getPlanSlotIOCounts(sd::Pointer planHandle, int slotIdx,
                         int* numInputsOut, int* numOutputsOut) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return -1;
  auto& slot = plan->getSlots()[slotIdx];
  if (numInputsOut) *numInputsOut = slot.wiring.numInputs;
  if (numOutputsOut) *numOutputsOut = slot.wiring.numOutputs;
  return 0;
}

bool isPlanSegmentCapturable(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return false;
  return segs[segmentIdx].def.isCapturable;
}

bool isPlanSegmentCaptureFailed(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return false;
  return segs[segmentIdx].exec.compilationFailed;
}

// =============================================================================
// Per-Segment Pointer Tracking (CPU backend)
// =============================================================================

const char* getPlanSegmentTrackedPointers(sd::Pointer planHandle, int segmentIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { result = "[]"; return result.c_str(); }
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) { result = "[]"; return result.c_str(); }

  auto& addrs = seg.exec.replayHandle->getCapturedExternalAddresses();
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < addrs.size(); ++i) {
    if (i > 0) ss << ",";
    ss << "{\"inputIdx\":" << i
       << ",\"capturedAddr\":\"0x" << std::hex << addrs[i] << std::dec << "\""
       << ",\"match\":true}";
  }
  ss << "]";
  result = ss.str();
  return result.c_str();
}

int getPlanSegmentNumCaptureBuffers(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) return 0;
  return 0;
}

const char* getPlanSegmentCaptureBuffersJson(sd::Pointer planHandle, int segmentIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { result = "[]"; return result.c_str(); }
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) { result = "[]"; return result.c_str(); }

  result = "[]";
  return result.c_str();
}

int getPlanSegmentNumHostPointers(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  // Aggregate from composite handles first
  int total = 0;
  for (auto& h : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
    if (h) total += static_cast<int>(h->getCapturedHostPtrs().size());
  }
  for (auto& h : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
    if (h) total += static_cast<int>(h->getCapturedHostPtrs().size());
  }
  if (total > 0) return total;
  if (!seg.exec.replayHandle) return 0;
  return static_cast<int>(seg.exec.replayHandle->getCapturedHostPtrs().size());
}

// =============================================================================
// Replay Cache Management (CPU backend)
// =============================================================================

bool isReplayCacheEnabled() {
  return sd::graph::ReplayCacheManager::getInstance().isEnabled();
}

int getReplayCacheHits() {
  return sd::graph::ReplayCacheManager::getInstance().getCacheHits();
}

int getReplayCacheMisses() {
  return sd::graph::ReplayCacheManager::getInstance().getCacheMisses();
}

void clearReplayCache() {
  sd::graph::ReplayCacheManager::getInstance().clearAll();
}

const char* getReplayCacheDir() {
  static thread_local std::string dir;
  dir = sd::graph::ReplayCacheManager::getInstance().getCacheDir();
  return dir.c_str();
}

const char* getReplayCacheDeviceStatsJson() {
  static thread_local std::string result;
  result = sd::graph::ReplayCacheManager::getInstance().getDeviceCacheStatsJson();
  return result.c_str();
}

int getReplayCacheDeviceEntryCount(int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  return ReplayCacheManager::getInstance().getDeviceCacheEntryCount(key);
}

void clearReplayCacheForDevice(int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  ReplayCacheManager::getInstance().clearDevice(key);
}

bool migrateReplayCache(int fromType, int fromIdx, int toType, int toIdx) {
  using namespace sd::graph;
  auto from = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(fromType), fromIdx);
  auto to = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(toType), toIdx);
  return ReplayCacheManager::getInstance().migrateDeviceCache(from, to);
}

int pruneStaleReplayCacheDevices() {
  return sd::graph::ReplayCacheManager::getInstance().pruneStaleDevices();
}

int loadReplayCacheForDevice(sd::Pointer planHandle, int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  return ReplayCacheManager::getInstance().loadAllForDevice(key);
}

const char* getReplayCachedDevicesJson() {
  static thread_local std::string result;
  result = sd::graph::ReplayCacheManager::getInstance().getCachedDevicesJson();
  return result.c_str();
}

// =============================================================================
// Backend Plan Management (CPU backend)
// =============================================================================

// The native CPU executor first, then the plan's resolved graph-backend
// candidates in cascade order. Candidates depend on the plan's execution mode
// and backend priority (explicit-only backends such as MLIR CPU JIT resolve
// only once a priority request names them), so the list is read from the plan
// rather than from the build configuration.
const char* getPlanAvailableBackends(sd::Pointer planHandle) {
  static thread_local std::string result;
  std::ostringstream json;
  json << "[{\"name\":\"CPU\",\"type\":\"CPU\",\"available\":true,\"priority\":0,\"requiresCompleteLowering\":false}";
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    const auto& candidates = plan->getGraphBackendCandidates();
    // Whether the candidate's planning policy under the plan's execution mode requires complete lowering: a
    // range it admits none of then fails the plan instead of running native. Every backend decides it from the
    // request's execution mode alone.
    GraphBackendRequest modeRequest{};
    modeRequest.executionMode = plan->getGraphExecutionMode();
    for (size_t i = 0; i < candidates.size(); ++i) {
      json << ",{\"name\":\"" << candidates[i]->name() << "\",\"type\":\"CPU\",\"available\":"
           << (candidates[i]->isAvailable() ? "true" : "false") << ",\"priority\":" << (i + 1)
           << ",\"requiresCompleteLowering\":"
           << (candidates[i]->planningPolicy(modeRequest).requiresCompleteLowering ? "true" : "false") << '}';
    }
  }
  json << ']';
  result = json.str();
  return result.c_str();
}

const char* getPlanSegmentCompiledBackend(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segIdx < 0 || segIdx >= static_cast<int>(segs.size())) return "";
  static thread_local std::string result;
  result = segs[segIdx].exec.compiledByBackend;
  return result.c_str();
}

const char* getPlanSegmentCompilationAudit(sd::Pointer planHandle, int segIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "{}"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  result = plan->getSegmentCompilationAudit(segIdx);
  return result.c_str();
}

void invalidatePlanSegmentCache(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  plan->invalidateSegmentCache(segIdx, "jni_segment_cache_invalidation");
}

void invalidatePlanBackendCaches(sd::Pointer planHandle, const char* backendName) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  std::string name = backendName ? backendName : "";
  plan->invalidateBackendCaches(name, "jni_backend_cache_invalidation");
}

// One entry per backend that executes a segment of the plan, named by the segment's
// compiledByBackend ("OpenVINO", "MLIR CPU JIT", "oneDNN", "slot-by-slot", ...): the same
// JSON and counting rule as the cuda and vulkan artifacts, so DspHandle.backendCacheStats()
// names the lane that holds each segment on every backend.
const char* getPlanBackendCacheStats(sd::Pointer planHandle) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "{}"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  std::map<std::string, int> backendCounts;
  for (const auto& seg : plan->getSegments()) {
    if (!seg.exec.compiledByBackend.empty()) {
      backendCounts[seg.exec.compiledByBackend]++;
    }
  }

  std::ostringstream ss;
  ss << "{\"backends\":[";
  bool first = true;
  for (const auto& entry : backendCounts) {
    if (!first) ss << ",";
    first = false;
    ss << "{\"name\":\"" << entry.first << "\",\"compiledSegments\":" << entry.second << "}";
  }
  ss << "]}";
  result = ss.str();
  return result.c_str();
}

void setPlanSegmentBackendOverride(sd::Pointer planHandle, int segIdx, const char* backendName) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  try {
    plan->setSegmentBackendOverride(segIdx, backendName ? backendName : "",
                                    "jni_segment_backend_override");
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}

void setPlanBackendPriority(sd::Pointer planHandle, const char* priorityList) {
  if (planHandle == nullptr || priorityList == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  std::vector<std::string> priority;
  std::stringstream input(priorityList);
  std::string backend;
  while (std::getline(input, backend, ',')) {
    if (!backend.empty()) priority.push_back(backend);
  }
  try {
    plan->setBackendPriority(priority);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}

// ─── CUDA Graph Visualization stubs (CPU backend) ─────────────────────────────

bool exportPlanCudaGraphChromeTrace(sd::Pointer planHandle, const char* outputPath) {
  return false;  // Not supported on CPU backend
}

bool exportPlanCudaGraphHtml(sd::Pointer planHandle, const char* outputPath) {
  return false;  // Not supported on CPU backend
}

bool debugDumpPlanCudaGraph(sd::Pointer planHandle, const char* outputPath) {
  return false;  // Not supported on CPU backend
}

const char* getPlanCudaGraphChromeTraceJson(sd::Pointer planHandle) {
  return "";  // Not supported on CPU backend
}

void clearPlanCudaGraphTimeline(sd::Pointer planHandle) {
  // No-op on CPU backend
}

// =============================================================================
// NCCL stubs for CPU backend (NCCL requires CUDA)
// =============================================================================

sd::Pointer ncclCommInit(int numRanks, int rankId, int deviceId) {
    return nullptr;
}

sd::Pointer ncclCommInitWithId(int numRanks, int rankId, sd::Pointer uniqueId) {
    return nullptr;
}

sd::Pointer ncclGetUniqueId() {
    return nullptr;
}

void ncclCommDestroy(sd::Pointer commHandle) {
}

int ncclDoAllReduce(sd::Pointer commHandle,
                    sd::Pointer sendBuf, sd::Pointer recvBuf,
                    sd::LongType numElements, int dataType,
                    int reduceOp, sd::Pointer stream) {
    return -1;
}

int ncclDoAllGather(sd::Pointer commHandle,
                    sd::Pointer sendBuf, sd::Pointer recvBuf,
                    sd::LongType sendCount, int dataType,
                    sd::Pointer stream) {
    return -1;
}

int ncclDoReduceScatter(sd::Pointer commHandle,
                        sd::Pointer sendBuf, sd::Pointer recvBuf,
                        sd::LongType recvCount, int dataType,
                        int reduceOp, sd::Pointer stream) {
    return -1;
}

int ncclDoSend(sd::Pointer commHandle,
               sd::Pointer sendBuf, sd::LongType numElements,
               int dataType, int peerRank, sd::Pointer stream) {
    return -1;
}

int ncclDoRecv(sd::Pointer commHandle,
               sd::Pointer recvBuf, sd::LongType numElements,
               int dataType, int peerRank, sd::Pointer stream) {
    return -1;
}

int ncclGroupStart() {
    return -1;
}

int ncclGroupEnd() {
    return -1;
}

// Availability is an executable backend contract, not a binary-presence
// probe (ADR-0141, "admission == build"): HAVE_TRITON_CPU builds the
// triton-cpu compiler, but that alone proves nothing about this process's
// actual install. TritonCpuGraphBackend::isAvailable() is gated on its own
// constructor having compiled AND executed one canonical kernel through the
// real TritonCpuTarget pass pipeline + CpuKernelLauncher, verified against a
// reference value (TritonCpuGraphBackend::runSelfCheck(), graph/gpu/
// TritonCpuGraphBackend.cpp) -- never a compile-time constant, never a
// dialect-load-only probe. A broken install (pass-pipeline regression, a
// stale/mismatched libtriton.a) fails that self-check and this stays false,
// exactly like an absent CUDA device declines the GPU Triton lane.
//
// The Level Zero chip's Triton lane is the GPU TritonGraphBackend on its Intel target (ADR-0193): its availability
// is that backend's (a ready Intel target with an enumerated device), and its counters and cache are the backend's,
// exactly as the CUDA chip's NativeOps report them.
#if HAVE_TRITON && defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
bool isTritonAvailable() {
  return sd::graph::TritonGraphBackend::getInstance().isAvailable();
}
sd::LongType getTritonKernelLaunchCount() {
  return sd::graph::TritonGraphBackend::getInstance().getTotalKernelLaunches();
}
sd::LongType getTritonCacheHitCount() {
  return sd::graph::TritonGraphBackend::getInstance().getTotalCacheHits();
}
void resetTritonCounters() { sd::graph::TritonGraphBackend::getInstance().resetCounters(); }
void invalidateTritonCache() { sd::graph::TritonGraphBackend::getInstance().invalidateCache(); }
#else
#if HAVE_TRITON && HAVE_TRITON_CPU
bool isTritonAvailable() {
  return sd::graph::TritonCpuGraphBackend::getInstance().isAvailable();
}
#else
bool isTritonAvailable() {
  return false;
}
#endif
sd::LongType getTritonKernelLaunchCount() { return 0; }
sd::LongType getTritonCacheHitCount() { return 0; }
void resetTritonCounters() {}
#if HAVE_TRITON && HAVE_TRITON_CPU
void invalidateTritonCache() { sd::graph::TritonCpuGraphBackend::getInstance().invalidateCache(); }
#else
void invalidateTritonCache() {}
#endif
#endif
// -1 = no Vulkan pipeline cache in this backend (see NativeOpsDsp.h).
sd::LongType getVulkanPipelineCompileCount() { return -1; }
sd::LongType getVulkanSpirvCompileCount() { return -1; }
void resetVulkanPipelineCompileCount() {}
// No Vulkan pipeline cache in this backend: naming pipelines to retire is a caller error, never a silent 0.
int invalidateVulkanPipelinesNamed(const char*) {
  THROW_EXCEPTION("invalidateVulkanPipelinesNamed: this backend has no Vulkan pipeline cache");
}
// -1 = no compiled device modules in the CPU backend (see NativeOpsDsp.h).
sd::LongType getModuleResidencyBytes(int deviceId) { return -1; }
sd::LongType getModuleResidencyPinnedBytes(int deviceId) { return -1; }
sd::LongType enforceModuleResidencyBudget(int deviceId) { return -1; }
const char* getModuleResidencyKeys(int deviceId) { return nullptr; }

// Triton cache bundle — CPU backend has no Triton, stubs return error
int exportTritonCacheBundle(const char* outputPath) { return -1; }
int importTritonCacheBundle(const char* bundlePath, bool validateArch) { return -1; }
const char* inspectTritonCacheBundle(const char* bundlePath) {
  static const char* err = "{\"error\": \"Triton not available on CPU backend\"}";
  return err;
}

// ─── DSP Diagnostics JNI bridge ──────────────────────────────────────────────

void dspDiagSetCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().setCategories(static_cast<uint32_t>(mask));
}

void dspDiagEnableCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().enableCategories(static_cast<uint32_t>(mask));
}

void dspDiagDisableCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().disableCategories(static_cast<uint32_t>(mask));
}

int dspDiagGetEnabledMask() {
    return static_cast<int>(sd::graph::DspDiagnostics::getInstance().getEnabledMask());
}

void dspDiagSetLevel(int level) {
    sd::graph::DspDiagnostics::getInstance().setLevel(
        static_cast<sd::graph::DspDiagLevel>(level));
}

int dspDiagGetLevel() {
    return static_cast<int>(sd::graph::DspDiagnostics::getInstance().getLevel());
}

void dspDiagSetJsonPath(const char* path) {
    if (path != nullptr) {
        sd::graph::DspDiagnostics::getInstance().setJsonPath(path);
    }
}

void dspDiagRecordJavaEvent(int category, int slotId, int segmentId,
                             const char* opName, sd::LongType timingUs,
                             const char* message) {
    if (sd::graph::DspDiagnostics::getInstance().isEnabled(static_cast<uint32_t>(category))) {
        sd::graph::DspDiagnostics::getInstance().recordEvent(
            static_cast<uint32_t>(category), slotId, segmentId, -1,
            opName, static_cast<int64_t>(timingUs), "%s", message != nullptr ? message : "");
    }
}

const char* dspDiagGetPlanReport() {
    // Thread-local static to hold the report string across JNI boundary
    thread_local std::string reportBuf;
    reportBuf = sd::graph::DspDiagnostics::getInstance().generatePlanReport();
    return reportBuf.c_str();
}

const char* dspDiagGetJsonReport() {
    thread_local std::string jsonBuf;
    jsonBuf = sd::graph::DspDiagnostics::getInstance().generateJsonReport();
    return jsonBuf.c_str();
}

void dspDiagClear() {
    sd::graph::DspDiagnostics::getInstance().clear();
}

// ─── Freeze config + segment summary ─────────────────────────────────────────

void setDspFreezeMergeSegments(bool enable) {
    sd::Environment::getInstance().setDspFreezeMergeSegments(enable);
}

void setDspFreezeRecompile(bool enable) {
    sd::Environment::getInstance().setDspFreezeRecompile(enable);
}

bool getDspFreezeMergeSegments() {
    return sd::Environment::getInstance().dspFreezeMergeSegments();
}

bool getDspFreezeRecompile() {
    return sd::Environment::getInstance().dspFreezeRecompile();
}

void setMtpMultiRowCommit(bool enable) {
    sd::Environment::getInstance().dsp().setMtpMultiRowCommit(enable);
}

bool getMtpMultiRowCommit() {
    return sd::Environment::getInstance().dsp().mtpMultiRowCommit();
}

const char* getPlanSegmentsSummaryJson(sd::Pointer planHandle) {
    static thread_local std::string result;
    if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    auto& segs = plan->getSegments();
    auto* slots = plan->getSlots();

    std::string json = "[";
    for (int i = 0; i < (int)segs.size(); i++) {
        auto& seg = segs[i];
        int numOps = seg.def.endSlot - seg.def.startSlot + 1;
        std::unordered_map<std::string, int> opCounts;
        if (slots != nullptr) {
            for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
                opCounts[slots[s].ident.opName]++;
            }
        }
        if (i > 0) json += ",";
        json += "{";
        json += "\"index\":" + std::to_string(i);
        json += ",\"planSegmentIdentity\":\"" + std::to_string(reinterpret_cast<std::uintptr_t>(&seg.exec)) + "\"";
        json += ",\"startSlot\":" + std::to_string(seg.def.startSlot);
        json += ",\"endSlot\":" + std::to_string(seg.def.endSlot);
        json += ",\"numOps\":" + std::to_string(numOps);
        json += ",\"executionCount\":" + std::to_string(seg.exec.executionCount);
        json += ",\"isCapturable\":" + std::string(seg.def.isCapturable ? "true" : "false");
        json += ",\"compilationFailed\":" + std::string(seg.exec.compilationFailed ? "true" : "false");
        json += ",\"hasReplayHandle\":" + std::string(seg.exec.replayHandle ? "true" : "false");
        json += ",\"shapeKey\":" + std::to_string(seg.def.shapeKeyState.compiledShapeKey);
        json += ",\"shapeKeyStatus\":\"" + std::string(seg.def.shapeKeyState.statusName()) + "\"";
        json += sd::kernelspec::segmentAdmissionIdentityJson(seg.resolvedGraphBackend,
                                                             plan->makeSegmentGraphBackendRequest(seg), slots,
                                                             seg.def.startSlot, seg.def.endSlot);
        json += ",\"ops\":{";
        bool first = true;
        for (auto& kv : opCounts) {
            if (!first) json += ",";
            json += "\"" + kv.first + "\":" + std::to_string(kv.second);
            first = false;
        }
        json += "}";
        json += "}";
    }
    json += "]";
    result = json;
    return result.c_str();
}

// ─── Output validation ──────────────────────────────────────────────────────

int dspValidateOutputs(sd::Pointer planHandle, int* flagsOut) {
    if (planHandle == nullptr || flagsOut == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    int numOutputs = plan->getNumRequestedOutputs();
    if (numOutputs <= 0) return 0;

    // Collect the last-execution output arrays from the plan's output slot indices
    auto* def = plan->getPlanDefinition();
    if (def == nullptr) return -1;
    auto* outputSlots = plan->getOutputSlots();
    if (outputSlots == nullptr) return -1;

    // Validation runs between executes, when an output slot can hold the caller's
    // input (an identity output) or a plan view over it, and the caller may have
    // freed that storage. Such an output is the caller's data: it is reported OK
    // without being read. An empty slot is still NULL.
    std::vector<NDArray*> outputs(numOutputs, nullptr);
    std::vector<uint8_t> callerOwned(numOutputs, 0);
    for (int i = 0; i < numOutputs; i++) {
        int slotIdx = def->requestedOutputSlotIndices()[i];
        if (slotIdx < 0 || slotIdx >= plan->getTotalOutputSlots() || outputSlots[slotIdx] == nullptr) continue;
        outputs[i] = plan->getIntrospectableSlotArray(slotIdx);
        callerOwned[i] = outputs[i] == nullptr;
    }
    int issues = sd::graph::dspValidateOutputs(outputs.data(), numOutputs, flagsOut);
    for (int i = 0; i < numOutputs; i++) {
        if (callerOwned[i] && flagsOut[i] == sd::graph::DSP_VALIDATE_NULL) {
            flagsOut[i] = sd::graph::DSP_VALIDATE_OK;
            issues--;
        }
    }
    return issues;
}

int dspDetectStaleOutputs(sd::Pointer planHandle, float* prevNorms, bool* staleOut, float epsilon) {
    if (planHandle == nullptr || prevNorms == nullptr || staleOut == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    int numOutputs = plan->getNumRequestedOutputs();
    if (numOutputs <= 0) return 0;

    auto* def = plan->getPlanDefinition();
    if (def == nullptr) return -1;
    auto* outputSlots = plan->getOutputSlots();
    if (outputSlots == nullptr) return -1;

    // Between executes: an output that is the caller's input, or a plan view
    // over it, is not read and not tracked (as for an empty slot).
    std::vector<NDArray*> outputs(numOutputs, nullptr);
    for (int i = 0; i < numOutputs; i++) {
        int slotIdx = def->requestedOutputSlotIndices()[i];
        if (slotIdx < 0 || slotIdx >= plan->getTotalOutputSlots()) continue;
        outputs[i] = plan->getIntrospectableSlotArray(slotIdx);
    }
    return sd::graph::dspDetectStaleOutputs(outputs.data(), numOutputs, prevNorms, staleOut, epsilon);
}

// ═══════════════════════════════════════════════════════════════════════════════
// FrozenPlan Hierarchy API (Step 6)
// ═══════════════════════════════════════════════════════════════════════════════

int executeFrozenPlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
    // Step 1 compatibility: delegates to existing executeDynamicShapePlan
    return executeDynamicShapePlan(planHandle, opContext, stream);
}

int isFrozenPlanSealed(sd::Pointer planHandle) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    // Sealed = plan phase >= REPLAYING (phase code 2)
    return plan->getPlanPhaseCode() >= 2 ? 1 : 0;
}

int getFrozenPlanBuildPassCount(sd::Pointer planHandle) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    // Map from PlanPhase: SLOT_BY_SLOT=0, SHAPES_FROZEN=1, REPLAYING=2
    // buildPassCount semantics: 0=warmup, 1=compile, 2=sealed
    int phase = plan->getPlanPhaseCode();
    if (phase >= 2) return 2;  // REPLAYING = sealed
    return phase;
}

int getSegmentExecutorPhase(sd::Pointer planHandle, int segIdx) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    const auto& segments = plan->getSegments();
    if (segIdx < 0 || segIdx >= static_cast<int>(segments.size())) return -1;

    // Map SegmentLifecycleState to SegmentExecutor::Phase
    // NEEDS_WARMUP/NEEDS_COMPILE/CAPTURE_PENDING/CAPTURED = BUILDING (0)
    // REPLAYING = SEALED (1)
    // FAILED/OOM_DEFERRED = FAILED (2)
    int phaseCode = segments[segIdx].exec.getExecutionPhaseCode();
    switch (phaseCode) {
        case 0: return 0;  // WARMUP → BUILDING
        case 1: return 0;  // COMPILING → BUILDING
        case 2: return 0;  // COMPILED → BUILDING
        case 3: return 1;  // REPLAYING → SEALED
        case 4: return 2;  // SLOT_BY_SLOT (failed) → FAILED
        default: return -1;
    }
}

// ─── External input variable management ─────────────────────────────────────

void markPlanExternalInputVariable(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->markExternalInputVariable(extIdx);
}

int getPlanNumCachedVariableExtIndices(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumCachedVariableExtIndices();
}

int getPlanCachedVariableExtIndex(sd::Pointer planHandle, int i) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getCachedVariableExtIndex(i);
}

void markPlanExternalInputPlaceholder(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->markExternalInputPlaceholder(extIdx);
}

bool getPlanIsExternalInputVariable(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExternalInputVariable(extIdx);
}

bool getPlanIsExternalInputPlaceholder(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExternalInputPlaceholder(extIdx);
}

int getPlanNumVariableExternalInputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumVariableExternalInputs();
}

int getPlanExecuteCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getExecuteCount();
}

// =============================================================================
// DSP Diagnostics (additional counters)
// =============================================================================

int dspDiagGetStepCount() {
  return sd::graph::DspDiagnostics::getInstance().getStepsExecuted();
}

long long dspDiagGetTotalEventCount() {
  return sd::graph::DspDiagnostics::getInstance().getTotalEventCount();
}

long long dspDiagGetCategoryEventCount(int categoryIndex) {
  return sd::graph::DspDiagnostics::getInstance().getCategoryEventCount(categoryIndex);
}

// =============================================================================
// Staging Buffer Introspection
// =============================================================================

int getPlanNumStagingBuffers(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumStagingBuffers();
}

long long getPlanStagingBufferAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferAddress(extIdx);
}

long long getPlanStagingBufferAddressOnDevice(sd::Pointer planHandle, int extIdx, int deviceId) {
  if (planHandle == nullptr) return 0;
  // A host plan has a single staging table, the device-0 one.
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferAddressOnDevice(
      extIdx, deviceId < 0 ? 0 : deviceId);
}

long long getPlanEffectiveExternalAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getEffectiveExternalAddress(extIdx);
}

long long getPlanLastExternalInputAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExternalInputAddress(extIdx);
}

OpaqueNDArray getPlanStagingBufferArray(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return nullptr;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferArray(extIdx);
}

int copyPlanStagingToBuffer(sd::Pointer planHandle, int extIdx, OpaqueDataBuffer* dstBuffer) {
  if (planHandle == nullptr) return -1;
  if (dstBuffer == nullptr) return -3;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->copyStagingToBuffer(extIdx, dstBuffer->dataBuffer());
}

// =============================================================================
// Slot Output Introspection
// =============================================================================

OpaqueNDArray getPlanSlotOutputArray(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return nullptr;
  // Read between executes: a caller's wrapper held by a slot may be deleted.
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getIntrospectableSlotArray(slotIdx);
}

sd::LongType getPlanOwnedArrayBytes(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->estimatedOwnedBytes(false));
}

int getTotalPlanOutputSlots(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getTotalOutputSlots();
}

long long getPlanEstimatedOwnedBytes(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<long long>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->estimatedOwnedBytes());
}

int getPlanSlotGeneration(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSlotGeneration(slotIdx);
}

// =============================================================================
// Replay Mode & Arg Generation
// =============================================================================

int getPlanSegmentReplayMode(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentReplayMode(segIdx);
}

int getPlanSegmentGapUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentGapUnitCount(segIdx);
}

int getPlanSegmentIslandUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentIslandUnitCount(segIdx);
}

int getPlanSegmentGapSlotCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentGapSlotCount(segIdx);
}

int getPlanSegmentIslandHandleReady(sd::Pointer planHandle, int segIdx, int islandIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentIslandHandleReady(segIdx, islandIdx);
}

int getPlanSegmentMonolithicHandleReady(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentMonolithicHandleReady(segIdx);
}

long long getPlanSegmentArgGeneration(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentArgGeneration(segIdx);
}

long long getPlanSegmentCapturedArgGeneration(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentCapturedArgGeneration(segIdx);
}

int getPlanSegmentNeedsArgRefresh(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentNeedsArgRefresh(segIdx);
}

long long getPlanSegmentCapturedInputAddrKey(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentCapturedInputAddrKey(segIdx);
}

// =============================================================================
// Per-Execution Stats
// =============================================================================

int getLastExecSegmentsWarmup(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsWarmup();
}

int getLastExecSegmentsCaptured(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsCaptured();
}

int getLastExecSegmentsReplayed(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsReplayed();
}

int getLastExecSegmentsSlotBySlot(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsSlotBySlot();
}

int getLastExecSegmentsFailed(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsFailed();
}

int getLastExecSegmentsTotal(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsTotal();
}

int getLastExecSyncLevel(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSyncLevel();
}

int getLastExecStreamSyncCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecStreamSyncCount();
}

int getLastExecConsecutiveUnchangedCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecConsecutiveUnchangedCount();
}

// =============================================================================
// Cross-Stream Testing API (CPU stubs — no CUDA streams on CPU)
// =============================================================================

sd::Pointer dspCreateTestStream() {
  return nullptr;  // No streams on CPU
}

void dspDestroyTestStream(sd::Pointer streamPtr) {
  // No-op on CPU
}

int dspWriteDeviceBufferOnDefaultStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->writeDeviceBufferOnDefaultStream(
      extIdx, reinterpret_cast<void*>(srcHost), numBytes);
}

int dspWriteDeviceBufferOnExplicitStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes, sd::Pointer streamPtr) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->writeDeviceBufferOnExplicitStream(
      extIdx, reinterpret_cast<void*>(srcHost), numBytes, reinterpret_cast<void*>(streamPtr));
}

int dspSyncStream(sd::Pointer streamPtr) {
  return 0;  // No-op on CPU — always "synced"
}

int dspIsExtInputDeviceAuthoritative(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExtInputDeviceAuthoritative(extIdx);
}

sd::Pointer dspGetExecutionStream(sd::Pointer planHandle) {
  return nullptr;  // No streams on CPU
}

sd::Pointer dspGetDefaultStream() {
  return nullptr;  // No streams on CPU
}

// ── Buffer coloring introspection ────────────────────────────────────────────

bool getPlanBufferColoringApplied(sd::Pointer planHandle) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().isApplied();
}

int getPlanBufferColoringNumColors(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().numColors();
}

sd::LongType getPlanBufferColoringBytesSaved(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().estimatedBytesSaved());
}

int getPlanSlotColor(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().colorOf(slotIdx);
}

// ── Buffer pool introspection ────────────────────────────────────────────────

sd::LongType getBufferPoolPooledBytes(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).pooledBytes());
}

int getBufferPoolPooledCount(int deviceId) {
  return DspBufferPool::forDevice(deviceId).pooledCount();
}

sd::LongType getBufferPoolTotalAcquired(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).totalAcquired());
}

sd::LongType getBufferPoolTotalReused(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).totalReused());
}

// ── Sync-free buffer fingerprint ring (CPU stubs — CUDA only) ───────────────
void drainPlanFingerprintRing(sd::Pointer planHandle) { /* CPU: no-op */ }
const char* getPlanFingerprintJson(sd::Pointer planHandle) { return "null"; }
