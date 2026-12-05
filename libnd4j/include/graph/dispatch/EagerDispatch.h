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

#ifndef LIBND4J_KERNELSPEC_EAGERDISPATCH_H
#define LIBND4J_KERNELSPEC_EAGERDISPATCH_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/RandomGenerator.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The ONE central eager entry point (ADR-0141-style: one shared decode, not
// a per-backend copy). An eager op call (a graph::Context: inputs, outputs,
// iArgs/tArgs/bArgs/dArgs/sArgs, its random generator) becomes the identical
// graph::NativeSlot a compiled DSP plan carries for the same op, so every
// backend's eager helper describes it (describeBoundSlot), resolves its row
// (metaOpRow), dispatches it (dispatchSlot) and admits it on its lane
// (admitOnRegisteredLane) through exactly the code a plan segment uses --
// never a second, backend-local admission path or op list.
//
// Users: the CPU-MLIR eager platform helpers (registration derived from the
// central rows via eagerRowsAdmittedOnLane, invocation via EagerInvocation),
// VulkanEagerExecutor (EagerInvocation), ACL's armBindSlot
// (bindEagerContextSlot) and TpuEagerExecutor. Extend this file instead of
// adding a second generic eager binder elsewhere.
namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// 1. The op identity of an eager call.
// ---------------------------------------------------------------------------

// Everything a slot's identity carries, resolved once. A canonical call names
// its registered DeclarableOp (traits from the op's own addTraits() through
// its descriptor); a legacy call names its (family, opNum) tuple and the row
// the tuple resolves to (metaOpRow: its explicit LEGACY row or registered
// alias), whose traits stand in for the absent descriptor (`row` is set for
// legacy identities only; eagerRow resolves the row of any invocation).
// `rejection` is non-empty when the identity could not be resolved; nothing
// is guessed.
struct EagerIdentity {
  LongType opHash = 0;
  ops::DeclarableOp* op = nullptr;
  int legacyFamily = graph::LEGACY_NOT_SET;
  int legacyOpNum = -1;
  std::string opName;
  uint64_t traits = 0;
  int structuralIArgCount = -1;
  const KernelSpec* row = nullptr;
  // Dispatch-by-row-pointer (ADR-0137/ADR-0139 addendum): a caller that
  // already holds a KernelSpec* (e.g. TransientElementwiseRow.h's transient,
  // unregistered row) sets this instead of opHash/legacyFamily/legacyOpNum.
  // EagerInvocation's constructor copies it onto itself, describeEager
  // copies it onto the SlotDescriptor it builds, and eagerRow()/dispatchSlot
  // use it directly, never re-resolving through metaOpRow. nullptr (the
  // default): unchanged behavior.
  const KernelSpec* resolvedRow = nullptr;
  std::string rejection;
};

// A canonical call: `op` registered under `descriptorHash`.
EagerIdentity eagerOpIdentity(ops::DeclarableOp* op, LongType descriptorHash);
// The same, resolving the op from OpRegistrator.
EagerIdentity eagerOpIdentity(LongType descriptorHash);
// A legacy (family, opNum) call (LegacyOpTypeCodes.h family codes).
EagerIdentity eagerLegacyIdentity(int legacyFamily, int legacyOpNum);

// ---------------------------------------------------------------------------
// 2. Binding a Context into a NativeSlot.
// ---------------------------------------------------------------------------

// The slot's identity: ident (hash, op, name), legacy tuple, op traits and
// the structural iArg count.
void bindEagerIdentity(graph::NativeSlot& slot, const EagerIdentity& identity);

// `block`'s iArgs/tArgs/bArgs/dArgs/sArgs as slot-owned frozen arguments,
// then resolveArgumentGatedRandomState (an argument-gated random op keeps
// OP_TRAIT_STATEFUL only when these arguments draw). Call after
// bindEagerIdentity.
void bindEagerArguments(graph::NativeSlot& slot, graph::Context& block);

// One-shot wiring: input i is external input i (source -(i + 1)) tagged
// `inputSource` (graph::SOURCE_CONSTANT when the call's artifact lives only
// for this call and may read small operand values; graph::SOURCE_PLACEHOLDER
// when the compiled artifact is cached across calls and must not bake them),
// output k publishes flat output k.
void bindEagerWiring(graph::NativeSlot& slot, int numInputs, int numOutputs, int8_t inputSource);

// A GEMM row whose beta is nonzero reads its caller-supplied output
// (matmulReadsPriorOutput): the slot then declares its outputs as trailing
// inputs (SlotFlags::priorOutputInputs) instead of assuming a zero output.
// Returns the number of trailing prior-output inputs (0 or numOutputs).
// Call after bindEagerArguments and before bindEagerWiring.
int bindEagerPriorOutputs(graph::NativeSlot& slot, int numOutputs);

// bindEagerIdentity + bindEagerArguments + bindEagerWiring, and the call's
// random generator (nullable) as the slot's runtime generator.
void bindEagerSlot(graph::NativeSlot& slot, const EagerIdentity& identity, graph::Context& block, int numInputs,
                   int numOutputs, int8_t inputSource, graph::RandomGenerator* generator);

// ACL's binder, kept with its exact semantics: only ident.opHash is stamped
// (the caller resolves the rest of the identity), every input is
// SOURCE_CONSTANT, outputs are sequential, the context generator is bound.
void bindEagerContextSlot(graph::NativeSlot& slot, graph::Context& block, LongType opHash, int numOutputs = 1);

// The tensor inputs of `block` in slot order (block.array(i), i < width()).
std::vector<NDArray*> eagerContextInputs(graph::Context& block);

// ---------------------------------------------------------------------------
// 3. One eager invocation: the bound slot plus the operands it wires.
// ---------------------------------------------------------------------------

// Owns its NativeSlot (wiring and frozen arguments; never a borrowed Context
// vector). `inputs` are the context's tensor inputs followed by the prior
// outputs bindEagerPriorOutputs declared; `outputs` are the caller's outputs.
struct EagerInvocation {
  graph::NativeSlot slot;
  std::vector<NDArray*> inputs;
  std::vector<NDArray*> outputs;
  int priorOutputInputs = 0;
  // Copied from the constructing EagerIdentity::resolvedRow (see its doc
  // comment). describeEager/eagerRow read this, never `slot` -- NativeSlot
  // itself carries no such field.
  const KernelSpec* resolvedRow = nullptr;

  EagerInvocation(const EagerIdentity& identity, graph::Context& block, const std::vector<NDArray*>& callOutputs,
                  int8_t inputSource, graph::RandomGenerator* generator);

  NDArray** inputData() { return inputs.empty() ? nullptr : inputs.data(); }
  NDArray** outputData() { return outputs.empty() ? nullptr : outputs.data(); }
  int numInputs() const { return static_cast<int>(inputs.size()); }
  int numOutputs() const { return static_cast<int>(outputs.size()); }

  EagerInvocation(const EagerInvocation&) = delete;
  EagerInvocation& operator=(const EagerInvocation&) = delete;
};

// The row of the invocation's identity (metaOpRow), or null.
const KernelSpec* eagerRow(const EagerInvocation& call);
// describeBoundSlot over the invocation's own operands on `device`.
SlotDescriptor describeEager(const DeviceProfile& device, const EagerInvocation& call);
// dispatchSlot(describeEager(...)).
RowDispatch dispatchEager(const DeviceProfile& device, const EagerInvocation& call);
// Empty iff `engine`'s registered lane tables admit the invocation's central
// program on `device` (admitOnRegisteredLane under AdmissionDeviceScope);
// otherwise the central reason (the row runs native).
std::string admitEager(const std::string& engine, const DeviceProfile& device, const EagerInvocation& call);

// describeConvolutionContract over the invocation's own operands, with the
// operand roles (data, weights, bias, upstream gradient) resolved by
// describeConvolutionBindings exactly as the plan's convolution dispatch
// resolves them: kernel/stride/pad/dilation, the padding mode, the channel
// layout and the weight format a vendor convolution/pooling helper (oneDNN,
// cuDNN, MIOpen, ACL, Accelerate, MPS) reproduces, instead of re-reading the
// op's iArgs. A gradient op's contract is described against its upstream
// gradient, a forward op's against output 0. `contract.bindings` names the
// operand of each role.
ConvolutionContract describeEagerConvolutionContract(EagerInvocation& call);

// The same for a vendor platform helper's own call: `block` bound under the
// helper's descriptor hash (its hash()), `output` its output 0 (gradI for a
// _bp op). The one entry every delegated convolution/pooling helper (oneDNN,
// cuDNN, MIOpen, ACL, Accelerate, MPS) reads its translated arguments from.
ConvolutionContract describeEagerConvolutionContract(LongType opHash, graph::Context& block, NDArray* output);

// ---------------------------------------------------------------------------
// 4. Registration-time coverage: which eager identities a lane admits.
// ---------------------------------------------------------------------------

// One eager identity whose central row `engine`'s registered lane tables
// admit (central typed admission, not a native supply) for at least one of
// the row's declared dtypes, on `device`, from the row's own sample
// (describeRowSample -> dispatchSlot -> the lane's admit). Admission of each
// actual call stays per call (the lane's own analysis of the bound slot).
struct EagerLaneRow {
  const KernelSpec* row = nullptr;
  LongType opHash = 0;                       // canonical descriptor hash; 0 for a legacy tuple
  int legacyFamily = graph::LEGACY_NOT_SET;  // LegacyOpTypeCodes.h
  int legacyOpNum = -1;
  std::string opName;  // the registered op's name, or the row name of a legacy tuple
  DataType admittedType = DataType::UNKNOWN;
};

// Every canonical KernelSpec row (descriptor-hash identity, registered op)
// and every native legacy tuple of `legacyFamilies` that resolves to a row,
// which `engine` admits on `device`. Deterministic order: canonical rows in
// KernelSpecRegistry::all() order, then legacy tuples in (family, opNum)
// order.
std::vector<EagerLaneRow> eagerRowsAdmittedOnLane(const std::string& engine, const DeviceProfile& device,
                                                  const std::vector<int>& legacyFamilies);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EAGERDISPATCH_H
