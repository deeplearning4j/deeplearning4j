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

#ifndef LIBND4J_KERNELSPEC_EAGERTRANSLATION_H
#define LIBND4J_KERNELSPEC_EAGERTRANSLATION_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/WindowInvocation.h>
#include <system/common.h>

#include <string>
#include <vector>

// The translated reduce and layout arguments of an eager platform-helper call
// (oneDNN, Accelerate, ...), decoded by the same describers a DSP plan slot
// uses (describeReduceContract, describeLayoutContract) over the call's
// EagerInvocation, described through describeBoundSlot. A delegated helper reads its axes, keepDims, permutation,
// concat/split axis, data-operand count and flatten order from these
// contracts and never re-reads the op's iArgs/bArgs/axis tensors itself.
// A non-supported() contract carries the central decline reason; the helper
// declines (the row runs native).
namespace sd {
namespace kernelspec {

// True when the contract is a real reduction (supported, not the identity)
// that folds every axis of its data operand into each output element.
bool reduceContractFoldsEveryAxis(const ReduceContract& contract);

// The bias-correction flag of a VARIANCE / STANDARD_DEVIATION contract (the
// scalar describeReduceContractCore appends, decoded from the op's bArgs
// {keepDims, biasCorrected} or tArgs, or a legacy stats op's iArg 0). False
// when the contract is unsupported or not one of those two expansions.
bool reduceContractBiasCorrected(const ReduceContract& contract, bool& biasCorrected);

// ---------------------------------------------------------------------------
// Row scalars: the tArg-backed values of the call's KernelSpec row, bound the
// way every lane's admission binds them (admitKernelExprForTensors):
// kernelExprTArgInputRejection first, then the tArg-bound spec inputs
// (bindKernelExprTArgInputs: clipbyvalue's bounds, a legacy scalar op's
// operand) or a scalarBoundInputs row's constant-source bound tensors, then
// each row ScalarParamSpec through resolveScalarParam over the tArgs left
// after the tArg-bound inputs.
// ---------------------------------------------------------------------------
struct EagerScalarBinding {
  std::string reason;
  const KernelSpec* row = nullptr;
  // One value per row->scalars entry, in row order: the bound tArg or the
  // declared default, unrounded (a lane rounds to its own storage).
  std::vector<double> scalars;
  // The bound spec inputs, in spec-input order after the tensor inputs, each
  // already held in the type native's scalar NDArray holds it in
  // (static_cast<T>(tArg) for a scalarBoundInputs row). Bound from tArgs, or
  // (boundFromTensors) from a scalarBoundInputs row's wired bound tensors when
  // every one is a constant source (ConstantSourceInput.h) whose element 0 a
  // double holds exactly. Empty otherwise: wired bounds are then data operands.
  std::vector<double> boundInputs;
  // The value native compares against for each boundInputs entry, unrounded:
  // the raw tArg (clipbyvalue's tArg branch: x > rightBound in double), or with
  // boundFromTensors the value native reads from the bound tensor
  // (clip_by_value.cpp's tensor branch: e<T>(0) for floating storage T, else
  // e<double>(0)). A consumer agrees with the rounded boundInputs value only
  // where the two are equal.
  std::vector<double> boundTArgs;
  // True when boundInputs/boundTArgs were read from constant-source bound
  // tensors. Native's tensor branch has no ordering precondition on the
  // bounds (its tArg branch requires them ascending).
  bool boundFromTensors = false;
  bool supported() const { return reason.empty(); }
  // The value of the row scalar named `name`; false when the binding is not
  // supported or the row declares no such scalar.
  bool scalar(const std::string& name, double& value) const;
};
EagerScalarBinding describeEagerScalars(EagerInvocation& call);
EagerScalarBinding describeEagerScalars(LongType opHash, graph::Context& block, NDArray* output);

// The row's operand placement over output 0's index space
// (alignKernelExprOperands with the call's own shapes, orderings and args):
// aligned[i].shape is the shape spec input i is read in -- prelu's alpha
// reshaped over its shared-axes iArgs, biasadd's channel vector, ... Empty on
// success, else why an operand does not align where native rejects it.
std::string describeEagerOperandAlignment(EagerInvocation& call, std::vector<KernelExprAlignedOperand>& aligned);

// ---------------------------------------------------------------------------
// Family contracts over the bound slot (the plan describers, eager operands).
// ---------------------------------------------------------------------------
// The ADR-0145 index-check guard of a gather/scatter call: guardCase is NONE
// exactly when the call does not request checkIndices (scatter bArg 1, gather bArg 0).
IndexCheckGuard describeEagerIndexCheckGuard(LongType opHash, graph::Context& block, NDArray* output);
// The resize/pooling window program; for a resize row, resize.alignCorners /
// resize.halfPixelCenters are the op's bArgs 0 / 1. `resize.kind` is NONE when
// the call is not a resize the program describes.
WindowInvocation describeEagerWindowInvocation(LongType opHash, graph::Context& block, NDArray* output);

// ---------------------------------------------------------------------------
// Ops whose arguments no KernelSpec contract carries: decoded once here from
// the slot's frozen arguments, mirroring the native op exactly.
// ---------------------------------------------------------------------------
// generic/blas/axpy.cpp: z = a * INPUT1 + INPUT0, `a` the scalar input 2 when
// wired (scaleInput = 2; its value is a data operand the caller reads), else
// tArg 0, else 1.0 (scaleInput = -1, value holds it).
struct EagerAxpyScale {
  std::string reason;
  int scaleInput = -1;
  double value = 1.0;
  bool supported() const { return reason.empty(); }
};
EagerAxpyScale describeEagerAxpyScale(EagerInvocation& call);
EagerAxpyScale describeEagerAxpyScale(LongType opHash, graph::Context& block, NDArray* output);

// generic/linalg/svd.cpp: iArgs {fullUV, calcUV, switchNum} (all three
// required); fullUV is cleared when calcUV is false.
struct EagerSvdArguments {
  std::string reason;
  bool fullUV = false;
  bool calcUV = false;
  int switchNum = 0;
  bool supported() const { return reason.empty(); }
};
EagerSvdArguments describeEagerSvdArguments(EagerInvocation& call);
EagerSvdArguments describeEagerSvdArguments(LongType opHash, graph::Context& block, NDArray* output);

// generic/nn/dot_product_attention_v2.cpp's arguments: tArgs {scale (default
// 1.0; <= 0 means 1 / sqrt(head dim)), dropout probability p (default 0)},
// bArgs {useCausalMask (default false), training (default false)}.
struct EagerAttentionArguments {
  std::string reason;
  double scaleArgument = 1.0;
  double dropout = 0.0;
  bool causal = false;
  bool training = false;
  bool supported() const { return reason.empty(); }
  // The scale the op applies for queries of feature (head) dimension `headDim`.
  double scaleFor(LongType headDim) const;
};
EagerAttentionArguments describeEagerAttentionArguments(EagerInvocation& call);
EagerAttentionArguments describeEagerAttentionArguments(LongType opHash, graph::Context& block, NDArray* output);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EAGERTRANSLATION_H
