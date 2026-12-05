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

// Compiled on every artifact (graph/reference/*.cpp is globbed
// unconditionally, MainBuildFlow.cmake, confirmed never excluded for
// Vulkan by ADR-0141 W1); the body below is a no-op translation unit
// outside a real Vulkan build, mirroring VulkanEagerExecutor.cpp's own
// top-level guard.

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/vulkan/VulkanEagerExecutor.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// Stages `values` into `array`'s own device-resident storage. The reference
// lane only ever calls this authority at FLOAT32 or DOUBLE compute
// (refRequireLibmCompute's contract, ReferenceArithmetic.h).
void fillHost(NDArray& array, DataType storage, const double* values, size_t n) {
  NDArray::preparePrimaryUse({&array}, {});
  if (storage == DataType::DOUBLE) {
    double* buf = array.bufferAsT<double>();
    for (size_t i = 0; i < n; ++i) buf[i] = values[i];
  } else {
    float* buf = array.bufferAsT<float>();
    for (size_t i = 0; i < n; ++i) buf[i] = static_cast<float>(values[i]);
  }
  NDArray::registerPrimaryUse({&array}, {});
  array.syncToDevice();
}

void throwRowReplayFailure(const char* who, ExprOp op, const std::string& reason) {
  THROW_EXCEPTION((std::string(who) + ": primitive-row replay failed for ExprOp " +
                    std::to_string(static_cast<int>(op)) + ": " +
                    (reason.empty() ? std::string("no diagnostic") : reason))
                      .c_str());
}

}  // namespace

// Every leaf below -- every unary ExprOp this authority is ever called with,
// including EXP/EXPM1/LOG1P/TRUNC, and all three binary ExprOps (POW/ATAN2/
// FMOD) -- evaluates the RAW primitive `op` itself, through ONE mechanism:
// a transient, unregistered KernelSpec whose entire body is exactly that one
// ExprOp (TransientElementwiseRow.h), dispatched by pointer
// (kernelspec::EagerIdentity::resolvedRow / SlotDescriptor::resolvedRow,
// RowDispatch.h/EagerDispatch.h) through VulkanEagerExecutor::
// executeResolvedRow -- the exact same capture/compile/replay lifecycle
// (VulkanSegmentRecorder::recordOp, VulkanOpLowerings' real SPIR-V
// conversion, a real device dispatch and readback) every other Vulkan op
// call already uses. No per-leaf legacy identity table, no op names, no
// clamp/pole domain throw: the row's body is the bare leaf, so the value
// this authority returns is bit-exact with the primitive for every input in
// its mathematical domain, not merely inside some composed op's no-op
// window. Previously, EXP/EXPM1/LOG1P replayed the real Exp/Expm1/Log1p ops
// (whose bodies compose the native sdExp/sdExpm1/sdLog1p clamp/pole policy
// around the raw leaf) and THREW outside that policy's own no-op domain
// (ADR-0141 "Open item"); that replay and its domain throw are gone, because
// nothing here replays a composed op anymore.
//
// The operands are data, not program parameters: the row's body reads no
// operand value, and the same row runs for every element the reference lane
// evaluates. They are therefore SOURCE_PLACEHOLDER, so the compiled pipeline is
// keyed by the row and its operand shapes alone and is reused across calls.
// Bound as SOURCE_CONSTANT, each call's input values were described into the
// pipeline's carrier text, and every call lowered a new MLIR module to
// byte-identical SPIR-V (the Vulkan KernelSpec gate's reference-lane report ran
// for hours in that lowering).
void replayReferenceLibmUnaryVulkan(ExprOp op, DataType computeType, const double* in, double* out, size_t n) {
  if (n == 0) return;
  const DataType storage = (computeType == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
  std::vector<LongType> shape{static_cast<LongType>(n)};
  NDArray x('c', shape, storage, LaunchContext::defaultContext());
  NDArray z('c', shape, storage, LaunchContext::defaultContext());
  fillHost(x, storage, in, n);

  const KernelSpec* row = transientElementwiseRow(op, 1, storage);

  graph::Context ctx(1);
  ctx.setInputArray(0, &x);
  ctx.setOutputArray(0, &z);

  std::string error;
  const Status status = graph::VulkanEagerExecutor::executeResolvedRow(
      row, ctx, &ctx.randomGenerator(), graph::GraphCompilationPolicy::standaloneEagerOp(),
      graph::SOURCE_PLACEHOLDER, &error);
  if (status != Status::OK)
    throwRowReplayFailure("ReferenceLibmAuthorityVulkan::replayReferenceLibmUnaryVulkan", op, error);
  z.syncToHost();
  for (size_t i = 0; i < n; ++i) out[i] = z.e<double>(static_cast<LongType>(i));
}

void replayReferenceLibmBinaryVulkan(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                     size_t n) {
  if (n == 0) return;
  const DataType storage = (computeType == DataType::DOUBLE) ? DataType::DOUBLE : DataType::FLOAT32;
  std::vector<LongType> shape{static_cast<LongType>(n)};
  NDArray x('c', shape, storage, LaunchContext::defaultContext());
  NDArray y('c', shape, storage, LaunchContext::defaultContext());
  NDArray z('c', shape, storage, LaunchContext::defaultContext());
  fillHost(x, storage, a, n);
  fillHost(y, storage, b, n);

  const KernelSpec* row = transientElementwiseRow(op, 2, storage);

  graph::Context ctx(1);
  ctx.setInputArray(0, &x);
  ctx.setInputArray(1, &y);
  ctx.setOutputArray(0, &z);

  std::string error;
  // SOURCE_PLACEHOLDER for the reason replayReferenceLibmUnaryVulkan states.
  const Status status = graph::VulkanEagerExecutor::executeResolvedRow(
      row, ctx, &ctx.randomGenerator(), graph::GraphCompilationPolicy::standaloneEagerOp(),
      graph::SOURCE_PLACEHOLDER, &error);
  if (status != Status::OK)
    throwRowReplayFailure("ReferenceLibmAuthorityVulkan::replayReferenceLibmBinaryVulkan", op, error);
  z.syncToHost();
  for (size_t i = 0; i < n; ++i) out[i] = z.e<double>(static_cast<LongType>(i));
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
