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

#ifndef LIBND4J_ACL_KERNEL_EXPR_LANE_H
#define LIBND4J_ACL_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_ARMCOMPUTE

#include <arm_compute/runtime/IFunction.h>
#include <arm_compute/runtime/Tensor.h>

#include <array/DataType.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>

#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec { struct RowDispatch; }
namespace graph {

// Shared eager/graph layout transport, not operation math. NDArray::buffer()
// is already view-offset adjusted; vendor offsets/strides are independent.
void copyAclTensorBytes(NDArray& array, arm_compute::Tensor& tensor, bool fromTensor);

// One configured ACL function plus the tensors it was configured against.
// Structurally identical to AclGraphBackend::AclFunctionGroup::FunctionEntry
// on purpose: AclGraphBackend::buildFunctions converts each one with a plain
// field move (this lane does not reach into AclFunctionGroup's private nested
// type, whose access from a free function is not guaranteed). A slot's
// generated body may configure more than one of these in sequence (STORAGE_
// ROUND's identity pass-through aside, a broadcast's NETile after an identity
// check, a multi-axis REDUCE's chained NEReductionOperation passes) --
// unlike NNAPI's single-operation-per-statement model, ACL's AclFunctionGroup
// already runs its functions as a sequential chain through intermediate
// tensors, so this is the lane's native shape, not an adaptation of it.
struct AclKernelExprFunction {
  std::unique_ptr<arm_compute::IFunction> function;
  std::vector<std::shared_ptr<arm_compute::Tensor>> tensors;
};

// The sink every row-backed template statement (ADR-0141) appends newly
// configured functions to, threaded the same way AclGraphBackend::
// buildFunctions threads its own `result->functions`. Unlike NNAPI's model-
// building context (a single ANeuralNetworksModel under construction, plus
// the next free operand index), ACL has no shared graph object a statement
// adds nodes to -- every statement below builds its own, self-contained
// arm_compute::Tensor and (when it is not a pure constant) arm_compute::
// IFunction, so the only state actually threaded through is where those
// functions get collected before AclGraphBackend::buildFunctions moves them
// into its own AclFunctionGroup::functions.
struct AclKernelExprContext {
  std::vector<AclKernelExprFunction>* sink = nullptr;
  // Exact central operand ordinal, appended after the slot's tensor inputs.
  std::vector<std::shared_ptr<arm_compute::Tensor>> runtimeOperands;

  bool valid() const { return sink != nullptr; }
};

// One output of a generated slot: the storage dtype and shape of the
// framework array it fills.
struct AclKernelExprOutput {
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
};

// One tensor value already built by this lane or supplied by the caller: an
// ACL Tensor wrapper that, unlike NNAPI's bare operand index, already owns
// its memory (allocated at construction, never import_memory()'d -- see
// AclKernelExprLane.cpp's aclFreshTensor), paired with the dtype and shape it
// was built from (an arm_compute::Tensor's own ITensorInfo can be read back,
// but every value this lane produces or consumes carries them alongside
// anyway, the same way NnapiKernelExprValue does for its operand index).
struct AclKernelExprValue {
  std::shared_ptr<arm_compute::Tensor> tensor;
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
};

// Realize a centrally bound dispatch through the typed whole-tensor lane.
// The shared lifecycle owns program selection; this lane translates primitives.
//
// `inputs` are the slot's tensor inputs (already-built ACL tensors, resolved
// by the caller the same way AclGraphBackend::buildFunctions resolves every
// other op's inputs via getOrCreateTensor / getExternalTensor), and `outputs`
// the slot's outputs' storage dtype and shape. Returns one tensor per output,
// or an empty vector with `reason` set when the spec does not admit the
// invocation or the lane cannot express its body. Shared admission precedes
// emission; vendor physical-tuple validation precedes each configure call that
// requires it. Functions append to the caller's transactional sink in execution
// order. The lane is a delegation lane (ADR-0184): it supplies no native region,
// so a slot the central admission does not admit onto the vendor op list
// (AclLaneMetadata.h) returns an empty vector with the admission verdict as
// `reason`, and the slot runs on another lane.
std::vector<std::shared_ptr<arm_compute::Tensor>> emitAclKernelExprSlot(
    const kernelspec::RowDispatch& dispatch, const AclKernelExprContext& ctx,
    const std::vector<AclKernelExprValue>& inputs,
    const std::vector<AclKernelExprOutput>& outputs, std::string& reason);

// Admission-only check for the central CALIBRATED_CONTRACT/1 region
// (kernelspec::describeCalibratedContraction + this lane's own registered
// "acl.neon.negemmlowp" ProgramApiMapping): empty return = the row is a
// calibrated quantized contraction this lane delegates through
// NEGEMMLowpMatrixMultiplyCore, selected before the ordinary
// emitAclKernelExprSlot path, mirroring NnapiKernelExprLane.h's
// nnapiCalibratedAdmission.
std::string aclCalibratedAdmission(const kernelspec::RowDispatch& dispatch);

// Emits the calibrated row `dispatch` directly: quantizes `activation`
// (dense F32/F16) with the row's finalized calibration, converts
// `packedWeights` once through kernelspec::convertCalibratedWeights, runs
// arm_compute::NEGEMMLowpMatrixMultiplyCore with a per-channel fixed-point
// output stage, and dequantizes back to the row's declared storage. Returns
// the single result tensor, or nullptr with `reason` set. Never calls
// AclExprLane::emitMappedCall: the weight operand this primitive needs is
// the GGML-decoded, per-channel-requantized filter, never the packed bytes
// the ordinary Value-based operand flow would hand this lane.
std::shared_ptr<arm_compute::Tensor> aclCalibratedCall(const kernelspec::RowDispatch& dispatch,
                                                       NDArray* packedWeights, const AclKernelExprValue& activation,
                                                       const AclKernelExprContext& ctx, std::string& reason);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE

#endif  // LIBND4J_ACL_KERNEL_EXPR_LANE_H
