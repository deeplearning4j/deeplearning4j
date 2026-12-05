/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

// Created by Abdelrauf 2020

#include "armcomputeUtils.h"

#include <helpers/LoopsCoordsHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/convolutions.h>
#include <system/platform_boilerplate.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/AclElements.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <graph/cpu/AclKernelExprLane.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

namespace {
// Thin call into the one central eager entry point (kernelspec/
// EagerDispatch.h): armBindSlot had no arm_compute-specific content at all
// (it only ever touched graph::Context/graph::NativeSlot), so the actual
// Context -> NativeSlot binder now lives centrally, shared with every other
// backend's eager helper instead of staying a fourth local copy.
void armBindSlot(graph::NativeSlot& slot, graph::Context& block, LongType opHash, int numOutputs = 1) {
  kernelspec::bindEagerContextSlot(slot, block, opHash, numOutputs);
}

// Invocation-owned transport, with a value-only central dispatch retained from
// admission to emission. No op/category/seed classification exists here.
struct ArmBoundExpr {
  graph::NativeSlot slot;
  std::vector<NDArray*> inputs;
  std::vector<NDArray*> outputs;
  kernelspec::RowDispatch dispatch;

  std::string bind(graph::Context& block, LongType opHash, NDArray* output,
                   int legacyFamily, int legacyOpNum) {
    if (output == nullptr) return "ACL eager invocation has no first output";
    auto* op = legacyFamily == graph::LEGACY_NOT_SET ? OpRegistrator::getInstance().getOperation(opHash) : nullptr;
    int numOutputs = std::max(1, static_cast<int>(block.outputWidth()));
    if (op != nullptr) numOutputs = std::max(numOutputs, op->getOpDescriptor()->getNumberOfOutputs());
    // VariableSpace contexts have no fastpath output vector. Retain their
    // actual contiguous output bindings too, including variadic results.
    if (!block.isFastPath() && block.getVariableSpace() != nullptr) {
      while (block.getVariableSpace()->hasVariable(block.nodeId(), numOutputs)) ++numOutputs;
    }
    // Identity first: bindEagerContextSlot's wiring step (bindEagerWiring)
    // marks the descriptor-declared shape-value inputs value-dependent only
    // when the slot already names its op, exactly as EagerInvocation binds.
    slot.legacy.legacyOpType = legacyFamily;
    slot.legacy.legacyOpNum = legacyOpNum;
    slot.ident.op = op;  // borrowed registrator singleton; never delete it
    if (op != nullptr) {
      slot.ident.opName = *op->getOpName();
      slot.opTraits_ = op->getOpDescriptor()->getTraits64();
    }
    armBindSlot(slot, block, opHash, numOutputs);
    for (int i = 0; i < slot.wiring.numInputs; ++i) inputs.push_back(block.array(i));
    outputs.push_back(output);
    if (block.outputWidth() != 0 && block.outputArray(0) != output)
      return "ACL eager first output differs from its Context binding";
    for (int o = 1; o < numOutputs; ++o) {
      if (block.isFastPath()) {
        if (o < static_cast<int>(block.outputWidth())) outputs.push_back(block.outputArray(o));
        else if (block.isInplace() && o < static_cast<int>(inputs.size())) outputs.push_back(inputs[o]);
        else return "ACL eager Context has an unresolved output";
      } else {
        if (block.getVariableSpace() == nullptr || !block.getVariableSpace()->hasVariable(block.nodeId(), o))
          return "ACL eager VariableSpace has an unresolved output";
        outputs.push_back(block.getVariableSpace()->getVariable(block.nodeId(), o)->getNDArray());
      }
    }
    // Central vendor operand admission (kernelspec/VendorAdmission.h). Every
    // operand is staged through a dense vendor tensor by copyAclTensorBytes,
    // so any non-negative strided view is representable; dtypes vary per
    // operand (the row decides them), and empty operands are carried as-is.
    // A read-only input may be a broadcast (zero-stride) view; an output the
    // copy-back scatters into may not.
    kernelspec::VendorOperandRule rule = kernelspec::aclOperandRule("ACL eager");
    rule.layout = kernelspec::VendorLayoutRule::STRIDED;
    rule.uniformType = false;
    rule.allowEmpty = true;
    rule.allowZeroStride = true;
    std::string operandReason = inputs.empty() ? "" : kernelspec::vendorOperandRejection(rule, inputs);
    if (!operandReason.empty()) return operandReason;
    rule.allowZeroStride = false;
    operandReason = kernelspec::vendorOperandRejection(rule, outputs);
    if (!operandReason.empty()) return operandReason;
    kernelspec::DeviceProfile device;
    const auto reason = kernelspec::findDeviceProfile(kernelspec::kEngineAcl, -1, device);
    if (!reason.empty()) return reason;
    dispatch = kernelspec::dispatchSlot(kernelspec::describeBoundSlot(
        device, slot, inputs.data(), static_cast<int>(inputs.size()), outputs.data(), static_cast<int>(outputs.size())));
    return kernelspec::admitOnRegisteredLane(kernelspec::kEngineAcl, dispatch).text();
  }
};

std::shared_ptr<Arm_Tensor> armExprTensor(DataType type, const std::vector<LongType>& shape) {
  const Arm_TensorShape vendorShape = armReversedTensorShape(shape);
  auto tensor = std::make_shared<Arm_Tensor>();
  // Dense C-logical vendor storage, never the view's strides/offset. Copying
  // from the already-offset NDArray buffer uses the common byte transporter.
  tensor->allocator()->init(Arm_TensorInfo(vendorShape, 1, getArmType(type)));
  return tensor;
}

}  // namespace

arm_compute::ActivationLayerInfo armActivationLayerInfo(ArmActivation kind, float first, float second) {
  using Function = arm_compute::ActivationLayerInfo::ActivationFunction;
  switch (kind) {
    case ArmActivation::CLAMP:
      return arm_compute::ActivationLayerInfo(Function::LU_BOUNDED_RELU, second, first);
    case ArmActivation::LEAKY_RELU:
      return arm_compute::ActivationLayerInfo(Function::LEAKY_RELU, first);
    case ArmActivation::TANH:
      return arm_compute::ActivationLayerInfo(Function::TANH, 1.0f, 1.0f);
    case ArmActivation::LOGISTIC:
      return arm_compute::ActivationLayerInfo(Function::LOGISTIC);
  }
  THROW_EXCEPTION("armActivationLayerInfo: unknown ACL activation kind");
  return arm_compute::ActivationLayerInfo();
}

arm_compute::GEMMInfo aclStrictGemmInfo() {
  arm_compute::GEMMInfo info;
  // Explicit, not the default: ADR-0184 decision 5's numerics list makes the
  // ACL translation's fast_math=false part of its construction. The flag's
  // constructor default is already false (GEMMInfo.h's _fast_math(false));
  // stating it here keeps that property under edit and gives the source-lint
  // pin (DelegationVendorOpListTest's ACL strictness check) one call site to
  // point at.
  info.set_fast_math(false);
  return info;
}

bool armKernelExprUsable(graph::Context& block, LongType opHash, NDArray* output,
                         int legacyFamily, int legacyOpNum) {
  try {
    ArmBoundExpr invocation;
    return invocation.bind(block, opHash, output, legacyFamily, legacyOpNum).empty();
  } catch (const std::exception&) {
    return false;  // admission only: no functions, writes or native retry
  }
}

Status runArmKernelExpr(graph::Context& block, LongType opHash, NDArray* output,
                        int legacyFamily, int legacyOpNum) {
  ArmBoundExpr invocation;
  std::string reason = invocation.bind(block, opHash, output, legacyFamily, legacyOpNum);
  if (!reason.empty()) { THROW_EXCEPTION(reason.c_str()); }
  std::vector<graph::AclKernelExprValue> inputs;
  for (auto* array : invocation.inputs) {
    graph::AclKernelExprValue value;
    value.type = array->dataType();
    value.shape.assign(array->shapeOf(), array->shapeOf() + array->rankOf());
    value.tensor = armExprTensor(value.type, value.shape);
    inputs.push_back(std::move(value));
  }
  std::vector<graph::AclKernelExprOutput> outputs;
  for (auto* array : invocation.outputs)
    outputs.push_back({array->dataType(), std::vector<LongType>(array->shapeOf(), array->shapeOf() + array->rankOf())});
  std::vector<graph::AclKernelExprFunction> functions;
  graph::AclKernelExprContext context;
  context.sink = &functions;
  const auto& dispatch = invocation.dispatch;
  for (const auto& state : dispatch.runtimeState)
    context.runtimeOperands.push_back(armExprTensor(state.type, state.shape));
  // The ACL lane is a vendor op list (ADR-0184, AclLaneMetadata.h): bind() above already admitted the dispatch onto
  // the arm_compute functions the list names, so this call only translates it. A slot the list does not admit never
  // reaches here (it was declined with the central reason and the framework runs the native op), and the lane
  // supplies no native region of its own.
  auto result = graph::emitAclKernelExprSlot(dispatch, context, inputs, outputs, reason);
  if (result.size() != outputs.size()) {
    if (reason.empty()) reason = "ACL expression lane produced no output";
    THROW_EXCEPTION(reason.c_str());
    return Status::KERNEL_FAILURE;
  }
  // Configure first, allocate/copy after final vendor padding requirements,
  // then prepare/run. The Context/arrays remain borrowed for this call only.
  // Host-buffer coherence goes through the framework's one CPU-helper pair
  // (preparePrimaryUse here, registerPrimaryUse after the copy-back), never a
  // direct tick on an array.
  NDArray::preparePrimaryUse(invocation.outputs, invocation.inputs);
  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i].tensor->allocator()->allocate();
    graph::copyAclTensorBytes(*invocation.inputs[i], *inputs[i].tensor, false);
  }
  // The runtime-state arguments are this call's own frozen iArgs (the slot the
  // dispatch was described from); the central runtimeState functions decode
  // the seed / generated-offset ordinals. This helper forwards them opaquely.
  const auto& liveIArgs = dispatch.slot.iArgs;
  // The tArgs of that same frozen slot: a BOUND_WORDS operand's (ADR-0194) words.
  const auto& liveTArgs = dispatch.slot.tArgs;
  reason = kernelspec::runtimeStateBindingRejection(dispatch, liveIArgs, liveTArgs);
  if (!reason.empty()) { THROW_EXCEPTION(reason.c_str()); }
  // Staged through the shared kernelspec::RuntimeStateStaging policy
  // (RuntimeStateStaging.h): the bytes come from a staged copy of the live
  // generator, and commit() below publishes it only after the vendor run and
  // copy-back succeed.
  kernelspec::RuntimeStateStaging staging;
  const auto bytesByOperand = staging.bind(
      dispatch, kernelspec::runtimeStateMemberNeedsGenerator(dispatch) ? &block.randomGenerator() : nullptr, liveIArgs,
      liveTArgs);
  for (size_t state = 0; state < context.runtimeOperands.size(); ++state) {
    const auto& bytes = bytesByOperand[state];
    auto& tensor = *context.runtimeOperands[state];
    tensor.allocator()->allocate();
    const size_t width = tensor.info()->element_size();
    if (bytes.size() != static_cast<size_t>(dispatch.runtimeState[state].elements()) * width)
      THROW_EXCEPTION("ACL eager runtime operand bytes disagree with the central descriptor");
    for (size_t i = 0; i < bytes.size() / width; ++i)
      std::memcpy(tensor.buffer() + tensor.info()->offset_first_element_in_bytes() + i * tensor.info()->strides_in_bytes()[0],
                  bytes.data() + i * width, width);
  }
  // Exact fresh eager artifact evidence, never a storage alias sweep. Eager
  // artifacts have no cache-reuse phase.
  static std::atomic<uint64_t> nextArtifact{1};
  const std::string artifact = "acl-eager/" + std::to_string(nextArtifact.fetch_add(1));
  kernelspec::recordCentralLaneEvidence(kernelspec::kEngineAcl, dispatch, kernelspec::CentralLaneEvidenceStage::COMPILED, artifact);
  for (auto& function : functions) function.function->run();
  for (size_t o = 0; o < invocation.outputs.size(); ++o)
    graph::copyAclTensorBytes(*invocation.outputs[o], *result[o], true);
  NDArray::registerPrimaryUse(invocation.outputs, invocation.inputs);
  staging.commit();
  kernelspec::recordCentralLaneEvidence(kernelspec::kEngineAcl, dispatch, kernelspec::CentralLaneEvidenceStage::EXECUTED, artifact);
  return Status::OK;
}

// ACL's one storage table (kernelspec/AclElements.h), shared with the ACL
// lane and AclGraphBackend. UNKNOWN when unmapped.
Arm_DataType getArmType(const DataType& dType) { return kernelspec::aclStorageElements()(dType); }

// The central ACL operand rule (storage-mapped, rank <= MAX_DIMS, unit
// innermost stride, no zero / negative stride, uint32 dims and byte strides).
bool isArmcomputeFriendly(NDArray& arr) { return armOperandRejection({&arr}).empty(); }

std::string armOperandRejection(std::initializer_list<NDArray*> operands, std::initializer_list<DataType> computeTypes,
                                 kernelspec::VendorLayoutRule layout) {
  kernelspec::VendorOperandRule rule = kernelspec::aclOperandRule();
  rule.computeTypes.assign(computeTypes.begin(), computeTypes.end());
  rule.layout = layout;
  return kernelspec::vendorOperandRejection(rule, operands);
}

const std::vector<DataType>& aclStorage(AclStorageClass storageClass) {
  static const std::vector<DataType> tables[] = {
      /* FLOAT    */ {DataType::FLOAT32},
      /* BOOLEAN  */ {DataType::BOOL},
      /* INTEGER  */ {DataType::INT32},
      /* MOVEMENT */ {DataType::FLOAT32, DataType::BOOL, DataType::INT32, DataType::INT64},
  };
  static_assert(sizeof(tables) / sizeof(tables[0]) == static_cast<size_t>(AclStorageClass::COUNT),
                "every AclStorageClass needs exactly one storage list");
  const size_t index = static_cast<size_t>(storageClass);
  if (index >= static_cast<size_t>(AclStorageClass::COUNT)) THROW_EXCEPTION("ACL dtype table: unknown storage class");
  return tables[index];
}

std::vector<DataType> aclStorageUnion(std::initializer_list<AclStorageClass> classes) {
  std::vector<DataType> merged;
  for (AclStorageClass storageClass : classes)
    for (DataType type : aclStorage(storageClass))
      if (std::find(merged.begin(), merged.end(), type) == merged.end()) merged.push_back(type);
  return merged;
}

std::string armOperandRejection(std::initializer_list<NDArray*> operands, AclStorageClass storageClass,
                                kernelspec::VendorLayoutRule layout) {
  kernelspec::VendorOperandRule rule = kernelspec::aclOperandRule();
  rule.computeTypes = aclStorage(storageClass);
  rule.layout = layout;
  return kernelspec::vendorOperandRejection(rule, operands);
}

namespace {
// The one view description every ACL import shares. Relative to which base:
// a padded-buffer array is imported at its ALLOCATION base (the padding the
// allocation reserves around the view belongs to the tensor), so the view
// offset is the tensor's first-element offset; every other array is imported
// at NDArray::buffer(), already shifted by the view offset, so the
// first-element offset is 0. Never both.
struct ArmImport {
  kernelspec::VendorTensorLayout layout;
  size_t firstElementBytes = 0;
  size_t totalBytes = 0;
  bool atAllocationBase = false;
};

ArmImport armImportOf(NDArray& arr) {
  ArmImport import;
  import.layout = kernelspec::vendorTensorLayoutOf(arr);
  import.atAllocationBase = arr.hasPaddedBuffer();
  if (import.atAllocationBase) {
    import.firstElementBytes = static_cast<size_t>(import.layout.elementOffset) * import.layout.elementBytes;
    import.totalBytes = arr.getDataBuffer()->getLenInBytes();
  } else {
    // Exactly the bytes the view addresses: a stepped view spans more than
    // lengthOf() elements, so lengthOf() * elementSize would understate it.
    import.totalBytes = import.layout.extentBytes();
  }
  return import;
}
}  // namespace

void* armImportBase(NDArray& arr) {
  return arr.hasPaddedBuffer() ? arr.getDataBuffer()->primary() : arr.buffer();
}

Arm_TensorInfo getArmTensorInfo(int rank, sd::LongType* bases, sd::DataType ndArrayType,
                                arm_compute::DataLayout layout) {
  constexpr int numChannels = 1;
  auto dType = getArmType(ndArrayType);

  Arm_TensorShape shape;
  shape.set_num_dimensions(rank);
  for (int i = 0, j = rank - 1; i < rank; i++, j--) {
    shape[i] = static_cast<uint32_t>(bases[j]);
  }
  // fill the rest unused with 1
  for (int i = rank; i < arm_compute::MAX_DIMS; i++) {
    shape[i] = 1;
  }

  return Arm_TensorInfo(shape, numChannels, dType, layout);
}

Arm_TensorInfo getArmTensorInfo(NDArray& arr, arm_compute::DataLayout layout) {
  // Strides, first-element offset and covered extent come from the one
  // central view description (kernelspec/VendorTensorLayout.h). A layout ACL
  // cannot describe (armOperandRejection: zero / negative stride, non-unit
  // innermost stride, uint32 overflow, rank, unmapped dtype) is described
  // with DataType::UNKNOWN -- ACL's own "no representation" -- so every
  // validate() a PLATFORM_CHECK runs on it declines, and every configure()
  // reached with it fails closed inside ACL; never a silently wrong stride.
  // getArmTensor / ArmFunction (invocation time) throw on it explicitly.
  if (!armOperandRejection({&arr}).empty()) {
    // Never index ACL's MAX_DIMS-sized shape / strides with an unadmitted rank.
    Arm_TensorShape unrepresentable;
    unrepresentable.set(0, 1);
    return Arm_TensorInfo(unrepresentable, 1, Arm_DataType::UNKNOWN, layout);
  }
  const ArmImport import = armImportOf(arr);
  const auto& view = import.layout;
  internal_print_nd_shape(arr, "shape");
  internal_print_nd_array(arr, "data");
  constexpr int numChannels = 1;
  const int rank = view.rank;
  // ACL dimension 0 is the innermost (last logical) axis.
  Arm_TensorShape shape;
  Arm_Strides strides;
  shape.set_num_dimensions(rank);
  strides.set_num_dimensions(rank);
  for (int i = 0, j = rank - 1; i < rank; i++, j--) {
    shape[i] = static_cast<uint32_t>(view.dims[j]);
    strides[i] = static_cast<uint32_t>(view.vendorStrides[j] * static_cast<LongType>(view.elementBytes));
  }
  for (int i = rank; i < arm_compute::MAX_DIMS; i++) shape[i] = 1;
  Arm_TensorInfo info;
  info.init(shape, numChannels, getArmType(view.type), strides, import.firstElementBytes, import.totalBytes);
  info.set_data_layout(layout);
  return info;
}

void requireArmRepresentable(NDArray& arr, const char* consumer) {
  const std::string reason = armOperandRejection({&arr});
  if (!reason.empty()) THROW_EXCEPTION((std::string(consumer) + ": " + reason).c_str());
}

Arm_Tensor getArmTensor(NDArray& arr, arm_compute::DataLayout layout) {
  // Ownership of the backing memory is not transferred to the tensor; the
  // imported base and the info's first-element offset come from the same
  // ArmImport (allocation base + view offset for a padded buffer, the
  // already-shifted buffer() + 0 otherwise).
  requireArmRepresentable(arr, "getArmTensor");
  auto info = getArmTensorInfo(arr, layout);
  Arm_Tensor tensor;
  tensor.allocator()->init(info);
  tensor.allocator()->import_memory(armImportBase(arr));
  return tensor;
}

// Both directions are the central ACL byte transporter (graph::
// copyAclTensorBytes): any view order / strides on the NDArray side, the
// tensor's own padding / strides / first-element offset on the vendor side.
void copyFromTensor(const Arm_Tensor& inTensor, sd::NDArray& output) {
  // fromTensor == true only reads the tensor's buffer.
  graph::copyAclTensorBytes(output, const_cast<Arm_Tensor&>(inTensor), true);
}

void copyToTensor(sd::NDArray& input, Arm_Tensor& outTensor) {
  graph::copyAclTensorBytes(input, outTensor, false);
}

// armcompute should be built with debug option
void print_tensor(Arm_ITensor& tensor, const char* msg) {
  auto info = tensor.info();
  auto padding = info->padding();
  std::cout << msg << "\ntotal: " << info->total_size() << "\n";

  for (int i = 0; i < arm_compute::MAX_DIMS; i++) {
    std::cout << info->dimension(i) << ",";
  }
  std::cout << std::endl;
  for (int i = 0; i < arm_compute::MAX_DIMS; i++) {
    std::cout << info->strides_in_bytes()[i] << ",";
  }
  std::cout << "\npadding: l " << padding.left << ", r " << padding.right << ", t " << padding.top << ", b "
            << padding.bottom << std::endl;

#ifdef ARM_COMPUTE_ASSERTS_ENABLED
  // note it did not print correctly fro NHWC
  std::cout << msg << ":\n";
  tensor.print(std::cout);
  std::cout << std::endl;
#endif
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
