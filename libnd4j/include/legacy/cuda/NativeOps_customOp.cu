/* ******************************************************************************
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

//
// Split from NativeOps.cu to reduce object file size for SD_GCC_FUNCTRACE builds
// Contains: execCustomOp2, execLegacyOp
//

#include <cuda.h>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include <execution/LaunchContext.h>
#include <graph/DspLifecycleContext.h>
#include <legacy/NativeOps.h>
#include <legacy/impl/EagerCallAdmission.h>
#include <legacy/impl/LegacyOpExecution.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OpExecutionLogger.h>
#include <graph/OpContextLifecycleTracker.h>
#include <system/common.h>

namespace {
// Tripwire: a context pointer that is null or not an aligned heap address.
void requireValidOpContext(const char *entry, Context *opContext) {
  if (opContext == nullptr) {
    THROW_EXCEPTION((std::string(entry) + ": opContext is null").c_str());
  }
  uintptr_t ctxAddr = reinterpret_cast<uintptr_t>(opContext);
  if (ctxAddr < 0x10000 || (ctxAddr & 0x7) != 0) {
    std::string error = std::string(entry) + ": opContext pointer appears invalid: 0x";
    char buf[32];
    snprintf(buf, sizeof(buf), "%lx", static_cast<unsigned long>(ctxAddr));
    error += buf;
    THROW_EXCEPTION(error.c_str());
  }
}

// The one eager execution of `op` on `opContext`: execCustomOp2 runs a registered op through it and
// execLegacyOp a legacy family's wrapper (ADR-0203 §7), so both share the admission, the context
// tripwire and the output actuality reconciliation. Throws; each entry point reports.
sd::Status executeEagerOnContext(sd::ops::DeclarableOp *op, Context *opContext) {
    // Tripwire: capture _context value before op execution
    sd::LaunchContext* contextBefore = opContext->launchContext();

#if defined(SD_GCC_FUNCTRACE)
    // Set op name BEFORE execute() so allocations during execution are tagged
    if (op->getOpName() != nullptr) {
        sd::ops::OpExecutionLogger::setCurrentOpName(*op->getOpName());
        // Also update the already-tracked context with the op name
        sd::graph::OpContextLifecycleTracker::getInstance().updateContextOpName(opContext, *op->getOpName());
    }
#endif

    // Each caller-supplied output buffer's write tick before the op runs (DataBuffer::lastWriteTick:
    // its own counter, advanced by every writePrimary/writeSpecial). An op that registers its own
    // write -- registerSpecialUse after a device kernel, registerPrimaryUse/tickWriteHost after a
    // host-side write (legacy_shuffle's host TAD walk, checkpoint_offload_d2h's async D2H copy) --
    // advances it, and that registration is the authority on which copy is current.
    std::vector<std::pair<sd::DataBuffer*, sd::LongType>> writeTicksBefore;
    for (auto v : opContext->fastpath_out())
      if (v != nullptr && v->dataBuffer() != nullptr)
        writeTicksBefore.emplace_back(v->dataBuffer(), v->dataBuffer()->lastWriteTick());

    // The eager override call's caller-owned input admission (legacy/impl/EagerCallAdmission.h), then the op.
    auto result = sd::ops::admitEagerOverrideCall(*op, *opContext);
    if (result == sd::Status::OK) result = op->execute(opContext);

    // Tripwire: check if _context was corrupted during op execution
    sd::LaunchContext* contextAfter = opContext->launchContext();
    if (contextAfter != contextBefore) {
      std::string error = "Eager op execution: _context was corrupted during op execution. Op: ";
      if (op->getOpName() != nullptr) {
        error += *op->getOpName();
      } else {
        error += "unknown";
      }
      error += ", before: 0x";
      char buf1[32], buf2[32];
      snprintf(buf1, sizeof(buf1), "%lx", reinterpret_cast<unsigned long>(contextBefore));
      snprintf(buf2, sizeof(buf2), "%lx", reinterpret_cast<unsigned long>(contextAfter));
      error += buf1;
      error += ", after: 0x";
      error += buf2;
      THROW_EXCEPTION(error.c_str());
    }

    // Don't sync here - let CUDA operations run asynchronously
    // The prepareSpecialUse/registerSpecialUse pattern handles data dependencies

    // After execution, update actuality tracking:
    // - Inputs were READ on device.
    // - An output the op registered no write for was written on device: mark the device copy
    //   current. An output whose write tick advanced keeps the op's own registration -- marking a
    //   host-written output device-current made the next host read copy the never-written device
    //   bytes over it. An output the op allocated itself (absent before execute) has no prior
    //   tick; its own registration shows as a host copy that is current while the device copy is
    //   not.
    //
    // IMPORTANT: We must NOT call syncToDevice() here - that copies FROM host TO device,
    // but the data is already on device from the kernel execution. Instead, we need to
    // update the actuality counters so that subsequent syncToHost() calls will know
    // to copy the data from device to host.
    //
    // DSP gate: when the current thread is executing under a live DSP capture
    // or replay, ticking these counters here would clobber the actuality state
    // DSP already established for the captured graph. Defer to DSP's own
    // reconciler (NativeDynamicShapePlan_slotexec::reconcileExecutedOutputActuality).
    // COEXIST_SAFE (default) is the mode that enables this gate — LEGACY_UNAWARE
    // falls through for bisecting regressions. See graph/DspLifecycleContext.h.
    const bool skipTick = sd::graph::DspLifecycleContext::shouldSkipTick();
    if (!skipTick) {
      for (auto v : opContext->fastpath_in()) {
        if (v != nullptr && !v->isEmpty()) v->tickReadDevice();
      }

      for (auto v : opContext->fastpath_out()) {
        if (v == nullptr || v->isEmpty() || v->dataBuffer() == nullptr) continue;
        sd::DataBuffer* buffer = v->dataBuffer();
        bool opRegisteredWrite = false;
        bool seenBefore = false;
        for (const auto& before : writeTicksBefore) {
          if (before.first != buffer) continue;
          seenBefore = true;
          opRegisteredWrite = buffer->lastWriteTick() != before.second;
          break;
        }
        if (!seenBefore) opRegisteredWrite = v->isActualOnHostSide() && !v->isActualOnDeviceSide();
        bool sharesInputBuffer = false;
        if (!opRegisteredWrite && !opContext->isInplace()) {
          for (auto in : opContext->fastpath_in()) {
            if (in != nullptr && in->dataBuffer() == buffer) {
              sharesInputBuffer = true;
              break;
            }
          }
        }
        if (!opRegisteredWrite && !sharesInputBuffer) v->tickWriteDevice();
      }
    }

#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

    return result;
}

// An entry point's failure: published on the default context's error reference, as before.
sd::Status reportEagerFailure(const std::exception &e) {
#if defined(SD_GCC_FUNCTRACE)
  sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
  // Handle exceptions by setting error codes and messages
  sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
  sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  return sd::Status::KERNEL_FAILURE;
}
}  // namespace

// Function to execute a custom operation with context
sd::Status execCustomOp2(sd::Pointer *extraPointers, sd::LongType hash, Context *opContext) {
  try {
    requireValidOpContext("execCustomOp2", opContext);
    // Retrieve the operation based on the hash
    auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);
    if (op == nullptr) {
      THROW_EXCEPTION("Operation not found for the given hash.");
    }
    return executeEagerOnContext(op, opContext);
  } catch (std::exception &e) {
    return reportEagerFailure(e);
  }
}

// A legacy family's op on a caller-built context (ADR-0203 §7, legacy/impl/LegacyOpExecution.h).
sd::Status execLegacyOp(sd::Pointer *extraPointers, int legacyOpType, int opNum, Context *opContext,
                        OpaqueRandomGenerator *rng) {
  try {
    requireValidOpContext("execLegacyOp", opContext);
    auto op = sd::ops::legacyOpForExecution(legacyOpType, opNum);
    sd::ops::prepareLegacyExecution(legacyOpType, opNum, *op, *opContext, rng);
    return executeEagerOnContext(op, opContext);
  } catch (std::exception &e) {
    return reportEagerFailure(e);
  }
}
