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

// ADR-0159 Section 3j: see aclLayoutPrimitives.h.

#include "aclLayoutPrimitives.h"

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

namespace {

using kernelspec::callInts;
using kernelspec::callReals;
using kernelspec::CastRegionCall;
using kernelspec::decodeCastRegion;
using kernelspec::LayoutBoundaryRule;
using kernelspec::LayoutExpansion;
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

LayoutExpansion layoutExpansionOf(const ResolvedProgramCall& call) {
  return static_cast<LayoutExpansion>(callInts(call, "expansion").at(0));
}

bool isSplitLike(LayoutExpansion expansion) {
  return expansion == LayoutExpansion::SPLIT || expansion == LayoutExpansion::UNSTACK;
}

bool isPermuteLike(LayoutExpansion expansion) {
  return expansion == LayoutExpansion::PERMUTE || expansion == LayoutExpansion::TRANSPOSE;
}

// ACL requires a dense row-major pair for a plain-reshape NEReshapeLayer
// copy -- the same requirement flatten.cpp's own PLATFORM_CHECK already
// enforces (shape::isDenseRowMajor on both operands) but squeeze.cpp's
// PLATFORM_CHECK never did, even though squeeze.cpp's PLATFORM_IMPL stages
// through the identical unconditional NEReshapeLayer with no
// arm_compute::validate() backstop before configure(). Closing that gap
// here (rather than reproducing it) so the derived row never does what the
// hand file's own check omitted.
bool denseRowMajorPair(NDArray* input, NDArray* output) {
  return shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo());
}

// concat.cpp's own import-or-stage rule for one ACL tensor: import the
// NDArray's buffer when neither side is padded, otherwise allocate and copy.
void stageArmInput(NDArray& array, Arm_Tensor& tensor) {
  if (!array.hasPaddedBuffer() && !tensor.info()->has_padding()) {
    tensor.allocator()->import_memory(array.buffer());
  } else {
    tensor.allocator()->allocate();
    copyToTensor(array, tensor);
  }
}

// Returns true when the output must be copied back after run().
bool stageArmOutput(NDArray& array, Arm_Tensor& tensor) {
  if (!array.hasPaddedBuffer() && !tensor.info()->has_padding()) {
    tensor.allocator()->import_memory(array.buffer());
    return false;
  }
  tensor.allocator()->allocate();
  return true;
}

// Output admission for layout ops (TRANSPOSE/PERMUTE, SLICE/STRIDED_SLICE) whose output
// may be a shared-buffer view with F-order, non-contiguous, or negative strides (or a
// separate non-C-order buffer staged through a dense-C ACL tensor and copied back via
// copyFromTensor -> copyAclTensorBytes).
std::string armRelaxedFloatOutputRejection(NDArray* input, NDArray* output) {
  if (output == nullptr || output->isEmpty()) return "ACL layout output is missing or empty";
  if (output->dataType() != input->dataType()) return "ACL layout output dtype differs from input";
  if (output->rankOf() > static_cast<int>(arm_compute::MAX_DIMS))
    return "ACL layout output rank exceeds arm_compute::MAX_DIMS";
  if (input->dataBuffer() != output->dataBuffer()) {
    for (int d = 0; d < output->rankOf(); ++d) {
      if (output->sizeAt(d) > 1 && output->strideAt(d) == 0)
        return "ACL layout output has a zero-stride broadcast alias";
    }
  }
  return "";
}

// Initializes outTensor from `output` directly when ACL accepts its strides, or as a
// dense-C staging tensor otherwise (returns true when dense staging is used).
bool initLayoutOutputTensor(NDArray& output, Arm_Tensor& outTensor) {
  if (armOperandRejection({&output}, AclStorageClass::FLOAT).empty()) {
    outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));
    return false;
  }
  std::vector<LongType> outShape(output.shapeOf(), output.shapeOf() + output.rankOf());
  outTensor.allocator()->init(
      Arm_TensorInfo(armReversedTensorShape(outShape), 1, getArmType(output.dataType())));
  return true;
}

bool stageLayoutOutput(NDArray& output, Arm_Tensor& outTensor, bool denseStaging) {
  if (denseStaging) {
    outTensor.allocator()->allocate();
    return true;
  }
  return stageArmOutput(output, outTensor);
}

// CONCAT: concat.cpp's PLATFORM_IMPL body over the resolved call's operands.
Status concatRun(const std::vector<NDArray*>& inputs, NDArray& output, int axis) {
  std::vector<NDArray*> nonEmpty;
  std::vector<NDArray*> staged;  // rank-0 inputs staged as [1] vectors, freed below
  for (NDArray* input : inputs) {
    if (input == nullptr || input->isEmpty()) continue;
    if (input->rankOf() == 0) {
      std::vector<LongType> dim = {1};
      auto* vec = new NDArray('c', dim, input->dataType(), input->getContext());
      vec->assign(input);
      staged.push_back(vec);
      nonEmpty.push_back(vec);
    } else {
      nonEmpty.push_back(input);
    }
  }

  if (nonEmpty.empty()) return Status::OK;  // every input empty; the output is empty by the op's shape contract
  if (nonEmpty.size() == 1) {
    output.assign(nonEmpty[0]);
  } else {
    const int rank = nonEmpty[0]->rankOf();
    const int armAxis = rank - 1 - axis;
    const size_t count = nonEmpty.size();
    std::vector<Arm_Tensor> inputTensors(count);
    std::vector<const arm_compute::ITensor*> inputTensorPtrs(count);
    for (size_t i = 0; i < count; ++i) {
      inputTensors[i].allocator()->init(getArmTensorInfo(*nonEmpty[i], Arm_DataLayout::UNKNOWN));
      inputTensorPtrs[i] = &inputTensors[i];
    }
    Arm_Tensor outputTensor;
    outputTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

    arm_compute::NEConcatenateLayer concat;
    concat.configure(inputTensorPtrs, &outputTensor, armAxis);

    for (size_t i = 0; i < count; ++i) stageArmInput(*nonEmpty[i], inputTensors[i]);
    const bool copyOutput = stageArmOutput(output, outputTensor);
    concat.run();
    if (copyOutput) copyFromTensor(outputTensor, output);
  }

  for (NDArray* vec : staged) delete vec;
  return Status::OK;
}

// SPLIT / UNSTACK: NESplit requires every output tensor to have the same rank as input
// (with extent 1 along the split axis for UNSTACK, whose NDArray outputs are squeezed to
// rank N-1). When `unstack` is true, build each ACL output TensorInfo with the unsqueezed
// rank-N shape so NESplit validates cleanly, importing dense row-major buffers directly and
// copying back strided/padded outputs cleanly.
Status splitRun(NDArray& input, const std::vector<NDArray*>& outputs, int axis, bool unstack) {
  if (axis < 0) axis += input.rankOf();
  const int rank = input.rankOf();
  const unsigned int armAxis = static_cast<unsigned int>(rank - 1 - axis);

  Arm_Tensor inTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));

  std::vector<LongType> unsqueezedShape;
  if (unstack) {
    unsqueezedShape.assign(input.shapeOf(), input.shapeOf() + rank);
    unsqueezedShape[static_cast<size_t>(axis)] = 1;
  }

  const size_t count = outputs.size();
  std::vector<Arm_Tensor> outTensors(count);
  std::vector<arm_compute::ITensor*> outPtrs(count);
  std::vector<bool> copyOutputs(count, false);
  for (size_t i = 0; i < count; ++i) {
    if (unstack) {
      outTensors[i].allocator()->init(
          Arm_TensorInfo(armReversedTensorShape(unsqueezedShape), 1, getArmType(outputs[i]->dataType())));
    } else {
      outTensors[i].allocator()->init(getArmTensorInfo(*outputs[i], Arm_DataLayout::UNKNOWN));
    }
    outPtrs[i] = &outTensors[i];
  }

  arm_compute::NESplit split;
  split.configure(&inTensor, outPtrs, armAxis);

  stageArmInput(input, inTensor);
  for (size_t i = 0; i < count; ++i) {
    if (unstack) {
      if (!outputs[i]->hasPaddedBuffer() && !outTensors[i].info()->has_padding() &&
          shape::isDenseRowMajor(outputs[i]->shapeInfo())) {
        outTensors[i].allocator()->import_memory(outputs[i]->buffer());
        copyOutputs[i] = false;
      } else {
        outTensors[i].allocator()->allocate();
        copyOutputs[i] = true;
      }
    } else {
      copyOutputs[i] = stageArmOutput(*outputs[i], outTensors[i]);
    }
  }
  split.run();
  for (size_t i = 0; i < count; ++i) {
    if (!copyOutputs[i]) continue;
    if (unstack) {
      NDArray* out = outputs[i];
      const auto* info = outTensors[i].info();
      const size_t width = out->sizeOfT();
      auto* arrayBase = static_cast<uint8_t*>(out->buffer());
      const auto* tensorBase = outTensors[i].buffer() + info->offset_first_element_in_bytes();
      for (LongType linear = 0; linear < out->lengthOf(); ++linear) {
        LongType rest = linear;
        LongType arrayOffset = 0;
        size_t tensorOffset = 0;
        for (int d = out->rankOf() - 1; d >= 0; --d) {
          const LongType coord = rest % out->sizeAt(d);
          rest /= out->sizeAt(d);
          arrayOffset += coord * out->stridesOf()[d];
          const int unsqueezedDim = d >= axis ? d + 1 : d;
          tensorOffset += static_cast<size_t>(coord) * info->strides_in_bytes()[rank - 1 - unsqueezedDim];
        }
        std::memcpy(arrayBase + arrayOffset * static_cast<LongType>(width), tensorBase + tensorOffset, width);
      }
    } else {
      copyFromTensor(outTensors[i], *outputs[i]);
    }
  }
  return Status::OK;
}

// PERMUTE/TRANSPOSE: transpose.cpp's PLATFORM_IMPL body, ported verbatim
// (NEPermute, ACL's reversed axis order). permute.cpp registers no ACL
// hand file today (the generic op handles it), so this row only ever serves
// TRANSPOSE in practice; PERMUTE is accepted for completeness since the
// central contract/dispatch already treat the two identically.
Status permuteRun(NDArray& input, NDArray& output, const std::vector<LongType>& permutation) {
  const int rank = input.rankOf();
  arm_compute::PermutationVector armPerm;
  for (size_t i = 0; i < permutation.size(); i++) {
    armPerm.set(i, rank - 1 - static_cast<int>(permutation[rank - 1 - static_cast<int>(i)]));
  }

  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  const bool denseStaging = initLayoutOutputTensor(output, outTensor);

  arm_compute::NEPermute permute;
  permute.configure(&inTensor, &outTensor, armPerm);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageLayoutOutput(output, outTensor, denseStaging);
  permute.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// RESHAPE (squeeze.cpp AND flatten.cpp's shared alias, exactly as
// onednnLayoutPrimitives.cpp unifies the same two hand files under one
// flat-copy function): a plain NEReshapeLayer copy, correct only for a
// dense row-major input/output pair (capability() enforces this; flatten.cpp
// already did, squeeze.cpp did not -- see denseRowMajorPair's comment).
// NEReshapeLayer handles any output shape including flatten's 1-D target, so
// flatten.cpp's separate NEFlattenLayer is not needed: both hand files
// reshape a dense buffer with no data movement beyond the copy ACL's
// import/allocate staging already does below.
Status reshapeRun(NDArray& input, NDArray& output) {
  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NEReshapeLayer reshape;
  reshape.configure(&inTensor, &outTensor);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  reshape.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// identity/stop_gradient/assign's bare same-shape, same-dtype passthrough:
// identity.cpp's own former NECopy body, now reached through CAST/1's
// from == to registration (aclCastPrimitive(), aclOps.cpp) instead of a
// standalone PLATFORM_IMPL. No LayoutExpansion::COPY exists: no row ever
// set it (see aclOps.cpp's acl_cast_identity registration comment).
Status copyRun(NDArray& input, NDArray& output) {
  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NECopy copyOp;
  copyOp.configure(&inTensor, &outTensor);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  copyOp.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// BROADCAST: broadcast_to.cpp's PLATFORM_IMPL body, ported verbatim --
// multiples derived from input_shape_0/output_shape_0 (the resolved call's
// own NDArray shapes) by left-padding the input shape with leading 1s for a
// numpy-style rank-mismatched broadcast, then dividing elementwise. Reuses
// NETile exactly as the hand file does (ACL has no dedicated broadcast
// primitive).
Status broadcastRun(NDArray& input, NDArray& output) {
  const int inputRank = input.rankOf();
  const int outputRank = output.rankOf();

  std::vector<LongType> paddedInputShape(outputRank, 1);
  for (int i = 0; i < inputRank; i++) paddedInputShape[outputRank - inputRank + i] = input.sizeAt(i);

  std::vector<uint32_t> multiples(outputRank);
  for (int i = 0; i < outputRank; i++)
    multiples[i] = static_cast<uint32_t>(output.sizeAt(i) / paddedInputShape[i]);
  std::vector<uint32_t> armMultiples(multiples.rbegin(), multiples.rend());

  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NETile tile;
  tile.configure(&inTensor, &outTensor, arm_compute::Multiples(armMultiples));

  stageArmInput(input, inTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  tile.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// TILE: tile.cpp's PLATFORM_IMPL body, ported verbatim -- same rank on both
// sides (unlike BROADCAST), so multiples[d] = outputShape[d] /
// inputShape[d] with no leading-1 padding.
Status tileRun(NDArray& input, NDArray& output) {
  const int rank = input.rankOf();
  std::vector<uint32_t> multiples(rank);
  for (int i = 0; i < rank; i++) multiples[i] = static_cast<uint32_t>(output.sizeAt(i) / input.sizeAt(i));
  std::vector<uint32_t> armMultiples(multiples.rbegin(), multiples.rend());

  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NETile tile;
  tile.configure(&inTensor, &outTensor, arm_compute::Multiples(armMultiples));

  stageArmInput(input, inTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  tile.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// STACK: stack.cpp's PLATFORM_IMPL body, ported verbatim -- ACL has a
// dedicated NEStackLayer (no insert-axis-then-concat trick needed, unlike
// BROADCAST's NETile reuse). Unlike CONCAT, stack.cpp never drops empty
// inputs (every input shares one fixed shape by the op's own shape
// contract), so this does not reuse concatRun.
Status stackRun(const std::vector<NDArray*>& inputs, NDArray& output, int axis) {
  const int armAxis = output.rankOf() - 1 - axis;
  const size_t count = inputs.size();

  std::vector<Arm_Tensor> inputTensors(count);
  std::vector<arm_compute::ITensor*> inputPtrs(count);
  for (size_t i = 0; i < count; ++i) {
    inputTensors[i].allocator()->init(getArmTensorInfo(*inputs[i], Arm_DataLayout::UNKNOWN));
    inputPtrs[i] = &inputTensors[i];
  }
  Arm_Tensor outputTensor;
  outputTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NEStackLayer stack;
  stack.configure(inputPtrs, armAxis, &outputTensor);

  for (size_t i = 0; i < count; ++i) stageArmInput(*inputs[i], inputTensors[i]);
  const bool copyOutput = stageArmOutput(output, outputTensor);
  stack.run();
  if (copyOutput) copyFromTensor(outputTensor, output);
  return Status::OK;
}

// PAD: pad.cpp's PLATFORM_IMPL body, generalized from CONSTANT-only to every
// arm_compute::PaddingMode the central LayoutBoundaryRule enum already maps
// onto 1:1 (CONSTANT=0, REFLECT, SYMMETRIC -- confirmed against
// arm_compute/core/Types.h). capability() declines before this is ever
// reached when pad_value_input is a runtime operand (PixelValue is baked in
// at configure() time, not a tensor NEPadLayer re-reads per run()) or when
// pad_linear is set (mirror_pad's own scalar/vector "linear index" branch
// has no confirmed correspondence to ACL's single REFLECT/SYMMETRIC
// algorithm).
Status padRun(NDArray& input, NDArray& output, const std::vector<LongType>& paddings, LayoutBoundaryRule boundary,
              double padConstant) {
  const int rank = input.rankOf();
  arm_compute::PaddingList armPadding(rank);
  for (int i = 0; i < rank; ++i) {
    const int armDim = rank - 1 - i;
    armPadding[armDim] = arm_compute::PaddingInfo(static_cast<uint32_t>(paddings[2 * i]),
                                                  static_cast<uint32_t>(paddings[2 * i + 1]));
  }

  arm_compute::PaddingMode mode;
  switch (boundary) {
    case LayoutBoundaryRule::CONSTANT:
      mode = arm_compute::PaddingMode::CONSTANT;
      break;
    case LayoutBoundaryRule::REFLECT:
      mode = arm_compute::PaddingMode::REFLECT;
      break;
    case LayoutBoundaryRule::SYMMETRIC:
      mode = arm_compute::PaddingMode::SYMMETRIC;
      break;
    default:
      throw std::runtime_error("ACL LAYOUT PAD reached an undecoded LayoutBoundaryRule");
  }

  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));

  arm_compute::NEPadLayer pad;
  pad.configure(&inTensor, &outTensor, armPadding,
                arm_compute::PixelValue(padConstant, inTensor.info()->data_type()), mode);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  pad.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// REVERSE: reverse.cpp's PLATFORM_IMPL body, collapsed into one NEReverse
// call across every axis at once -- the ACL header's own doc ("an array of
// [2, 2] has the same effects as [2]", "the value of each axis should be
// between [-rank, rank)") confirms the axis tensor already takes every axis
// together; the hand file's per-axis temp-tensor chain was never required
// by the API. Host-constant axes only -- capability() declines a runtime
// axes_input (see its comment): the axis argument is an ITensor configured
// once, and there is no established pattern yet in this codebase for
// re-populating it from a second runtime NDArray operand inside run().
Status reverseRun(NDArray& input, NDArray& output, const std::vector<int>& axes) {
  const int rank = input.rankOf();
  std::vector<LongType> axisShape = {static_cast<LongType>(axes.size())};
  NDArray axisArray('c', axisShape, DataType::UINT32, input.getContext());
  for (size_t i = 0; i < axes.size(); ++i) {
    int axis = axes[i];
    if (axis < 0) axis += rank;
    axisArray.p(i, static_cast<uint32_t>(rank - 1 - axis));
  }

  Arm_Tensor inTensor, outTensor, axisTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  outTensor.allocator()->init(getArmTensorInfo(output, Arm_DataLayout::UNKNOWN));
  axisTensor.allocator()->init(getArmTensorInfo(axisArray, Arm_DataLayout::UNKNOWN));

  arm_compute::NEReverse reverse;
  reverse.configure(&inTensor, &outTensor, &axisTensor, false);

  stageArmInput(input, inTensor);
  stageArmInput(axisArray, axisTensor);
  const bool copyOutput = stageArmOutput(output, outTensor);
  reverse.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

// SLICE (covers both slice.cpp's BEGIN_SIZE and strided_slice.cpp's
// MASKED_BEGIN_END_STRIDE convention -- LayoutContract.cpp already resolves
// both into the identical sliceBegin/sliceEnd/sliceStride/sliceOutputAxis
// per-input-axis form, masks folded in). Ported from both hand files'
// PLATFORM_IMPLs: slice.cpp used plain arm_compute::NESlice (unit stride, no
// shrink); strided_slice.cpp used arm_compute::NEStridedSlice with
// begin_mask always 0 (sliceBegin is already an absolute, resolved start),
// end_mask set only for a negative-stride window running through index 0
// (ACL would otherwise wrap it to the last index), and shrink_axis_mask set
// per -1 entry in sliceOutputAxis. `simple` picks NESlice when neither
// strides nor shrink apply -- the exact condition slice.cpp's own BEGIN_SIZE
// convention guarantees (LayoutContract.cpp's BEGIN_SIZE branch never
// touches sliceOutputAxis away from its identity default and always leaves
// strides at 1), so a slice.cpp-sourced call always takes the NESlice path
// and a strided_slice.cpp-sourced call takes whichever path its actual
// resolved window needs -- the dispatch is on the resolved values, not the
// originating op name, the same way CONCAT/SPLIT already dispatch op-name-
// agnostically.
struct AclSliceSpec {
  arm_compute::Coordinates starts;
  arm_compute::Coordinates ends;
  arm_compute::BiStrides strides;
  int32_t endMask = 0;
  int32_t shrinkAxisMask = 0;
  bool simple = true;
};

AclSliceSpec aclSliceSpec(const std::vector<LongType>& begin, const std::vector<LongType>& end,
                          const std::vector<LongType>& stride, const std::vector<LongType>& outputAxis) {
  AclSliceSpec spec;
  const int rank = static_cast<int>(begin.size());
  for (int i = rank - 1; i >= 0; --i) {
    const int armDim = rank - 1 - i;
    spec.starts.set(armDim, static_cast<int>(begin[i]));
    spec.ends.set(armDim, static_cast<int>(end[i]));
    spec.strides.set(armDim, static_cast<int>(stride[i]));
    if (stride[i] != 1) spec.simple = false;
    if (stride[i] < 0 && end[i] < 0) spec.endMask |= 1 << armDim;
    if (outputAxis[i] < 0) {
      spec.shrinkAxisMask |= 1 << armDim;
      spec.simple = false;
    }
  }
  return spec;
}

// Whether every output axis comes from an input axis: a new axis (an output
// axis no input axis maps to) has no NESlice/NEStridedSlice form -- ported
// from strided_slice.cpp's own armStridedSliceExpressible.
bool sliceKeptAxesMatchOutputRank(const std::vector<LongType>& outputAxis, int outputRank) {
  int kept = 0;
  for (LongType axis : outputAxis)
    if (axis >= 0) ++kept;
  return kept == outputRank;
}

Status sliceRun(NDArray& input, NDArray& output, const AclSliceSpec& spec) {
  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  const bool denseStaging = initLayoutOutputTensor(output, outTensor);

  arm_compute::NESlice slice;
  slice.configure(&inTensor, &outTensor, spec.starts, spec.ends);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageLayoutOutput(output, outTensor, denseStaging);
  slice.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

Status stridedSliceRun(NDArray& input, NDArray& output, const AclSliceSpec& spec) {
  Arm_Tensor inTensor, outTensor;
  inTensor.allocator()->init(getArmTensorInfo(input, Arm_DataLayout::UNKNOWN));
  const bool denseStaging = initLayoutOutputTensor(output, outTensor);

  arm_compute::NEStridedSlice stridedSlice;
  stridedSlice.configure(&inTensor, &outTensor, spec.starts, spec.ends, spec.strides, /*begin_mask=*/0,
                         spec.endMask, spec.shrinkAxisMask);

  stageArmInput(input, inTensor);
  const bool copyOutput = stageLayoutOutput(output, outTensor, denseStaging);
  stridedSlice.run();
  if (copyOutput) copyFromTensor(outTensor, output);
  return Status::OK;
}

class AclLayoutPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "acl.layout"; }

  // "expansion" always; "axis" for CONCAT/SPLIT/UNSTACK, "permutation" for
  // PERMUTE/TRANSPOSE, "fortran_order_flatten" for RESHAPE (squeeze/flatten).
  // BROADCAST/TILE need nothing beyond "expansion": both derive their
  // ACL Multiples from the inputs'/outputs' own shapes (shapeRatioLayoutMapping).
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    std::vector<const char*> reads = {"expansion"};
    for (const auto& constraint : mapping.constraints) {
      if (constraint.name != "expansion" || constraint.integers.empty()) continue;
      const auto expansion = static_cast<LayoutExpansion>(constraint.integers[0]);
      if (expansion == LayoutExpansion::CONCAT || expansion == LayoutExpansion::STACK || isSplitLike(expansion)) {
        reads.push_back("axis");
      } else if (isPermuteLike(expansion)) {
        reads.push_back("permutation");
      } else if (expansion == LayoutExpansion::RESHAPE) {
        reads.push_back("fortran_order_flatten");
      } else if (expansion == LayoutExpansion::PAD) {
        reads.push_back("paddings");
        reads.push_back("pad_mode");
        reads.push_back("pad_constant");
        reads.push_back("pad_value_input");
        reads.push_back("pad_linear");
      } else if (expansion == LayoutExpansion::REVERSE) {
        reads.push_back("axes");
        reads.push_back("axes_input");
      } else if (expansion == LayoutExpansion::SLICE) {
        reads.push_back("slice_begin");
        reads.push_back("slice_end");
        reads.push_back("slice_stride");
        reads.push_back("slice_output_axis");
      }
    }
    return reads;
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    const LayoutExpansion expansion = layoutExpansionOf(call);
    if (expansion == LayoutExpansion::CONCAT) {
      if (outputs.size() != 1 || outputs[0] == nullptr) return "ACL CONCAT needs exactly one result";
      NDArray* output = outputs[0];
      std::string rejection = armOperandRejection({output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      // Per input (the input count is per call, and armOperandRejection takes
      // an initializer_list), skipping empty inputs exactly as concat.cpp's
      // own PLATFORM_CHECK does.
      for (NDArray* input : inputs) {
        if (input == nullptr) return "ACL CONCAT input is missing";
        if (input->isEmpty()) continue;
        if (input->dataType() != output->dataType())
          return "ACL CONCAT requires every non-empty input to share the output's dtype";
        rejection = armOperandRejection({input}, AclStorageClass::FLOAT);
        if (!rejection.empty()) return rejection;
      }
      return "";
    }
    if (expansion == LayoutExpansion::STACK) {
      if (outputs.size() != 1 || outputs[0] == nullptr) return "ACL STACK needs exactly one result";
      NDArray* output = outputs[0];
      if (output->rankOf() <= 0) return "ACL STACK output rank must be positive";
      std::string rejection = armOperandRejection({output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      // Unlike CONCAT, stack.cpp never drops empty inputs: every input
      // shares one fixed shape by the op's own shape contract.
      if (inputs.empty()) return "ACL STACK has no inputs";
      for (NDArray* input : inputs) {
        if (input == nullptr) return "ACL STACK input is missing";
        rejection = armOperandRejection({input}, AclStorageClass::FLOAT);
        if (!rejection.empty()) return rejection;
      }
      return "";
    }
    if (isSplitLike(expansion)) {
      if (inputs.size() != 1 || inputs[0] == nullptr) return "ACL SPLIT/UNSTACK needs exactly one data operand";
      NDArray* input = inputs[0];
      // split.cpp admits rank > 0; unstack.cpp (squeezing the split axis
      // away) admits only rank > 1 -- ported unchanged from each hand file.
      const int minRank = expansion == LayoutExpansion::UNSTACK ? 1 : 0;
      if (input->rankOf() <= minRank) return "ACL SPLIT/UNSTACK input rank is too small";
      std::string rejection = armOperandRejection({input}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      if (outputs.empty()) return "ACL SPLIT/UNSTACK has no results";
      for (NDArray* output : outputs) {
        if (output == nullptr) return "ACL SPLIT/UNSTACK result is missing";
        rejection = armOperandRejection({output}, AclStorageClass::FLOAT);
        if (!rejection.empty()) return rejection;
      }
      return "";
    }
    if (inputs.size() != 1 || inputs[0] == nullptr || outputs.size() != 1 || outputs[0] == nullptr)
      return "ACL LAYOUT/1 fixed-arity rows need exactly one input and one output";
    NDArray* input = inputs[0];
    NDArray* output = outputs[0];
    if (isPermuteLike(expansion)) {
      if (input->rankOf() <= 0) return "ACL PERMUTE/TRANSPOSE input rank must be positive";
      if (callInts(call, "permutation").size() != static_cast<size_t>(input->rankOf()))
        return "ACL PERMUTE/TRANSPOSE needs a decoded permutation matching the input rank";
      std::string rejection = armOperandRejection({input}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      rejection = armRelaxedFloatOutputRejection(input, output);
      if (!rejection.empty()) return rejection;
      return "";
    }
    if (expansion == LayoutExpansion::RESHAPE) {
      // Mirrors onednnLayoutPrimitives.cpp's RESHAPE capability(): a Fortran-
      // order flatten (flatten.cpp's iArg 'f') reads its input column-major,
      // which this flat NEReshapeLayer copy does not replicate, so it runs
      // native; otherwise both operands must be dense row-major (closes
      // squeeze.cpp's pre-existing admission gap -- see denseRowMajorPair).
      if (callInts(call, "fortran_order_flatten").at(0) != 0)
        return "ACL LAYOUT RESHAPE is C-order; a Fortran-order flatten runs native";
      if (!denseRowMajorPair(input, output)) return "ACL LAYOUT RESHAPE requires a dense row-major input and output";
      // NEReshapeLayer is a pure shape-respecting byte copy with no arithmetic, so it is
      // correct at every AclStorageClass::MOVEMENT storage type (armcomputeUtils.h) -- not just
      // FLOAT32, which was squeeze.cpp/flatten.cpp's own pre-existing restriction, ported
      // unchanged until now.
      const std::string rejection = armOperandRejection({input, output}, AclStorageClass::MOVEMENT);
      if (!rejection.empty()) return rejection;
      // ACL's own authority for this exact pair, the same validate() run() relies on
      // configure() accepting: admission asks the vendor instead of assuming the copy.
      const auto inInfo = getArmTensorInfo(*input, Arm_DataLayout::UNKNOWN);
      const auto outInfo = getArmTensorInfo(*output, Arm_DataLayout::UNKNOWN);
      if (!static_cast<bool>(arm_compute::NEReshapeLayer::validate(&inInfo, &outInfo)))
        return "NEReshapeLayer::validate declined this call";
      return "";
    }
    if (expansion == LayoutExpansion::BROADCAST) {
      if (input->rankOf() <= 0 || input->rankOf() > output->rankOf())
        return "ACL BROADCAST input rank must be positive and at most the output rank";
      const std::string rejection = armOperandRejection({input, output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      return "";
    }
    if (expansion == LayoutExpansion::TILE) {
      const std::string rejection = armOperandRejection({input, output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      return "";
    }
    if (expansion == LayoutExpansion::PAD) {
      // NEPadLayer bakes its fill value (PixelValue) and PaddingMode in at
      // configure() time -- a runtime pad_value_input (a per-call-varying
      // fill value) cannot be served without reconfiguring every call,
      // which defeats DSP's plan-reuse model. mirror_pad's own padLinear
      // branch flag has no confirmed correspondence to ACL's single
      // REFLECT/SYMMETRIC algorithm, so it also declines rather than guess.
      if (callInts(call, "pad_value_input").at(0) >= 0)
        return "ACL LAYOUT PAD declines a runtime pad fill value";
      if (callInts(call, "pad_linear").at(0) != 0)
        return "ACL LAYOUT PAD declines mirror_pad's linear-index branch";
      const auto boundary = static_cast<LayoutBoundaryRule>(callInts(call, "pad_mode").at(0));
      if (boundary != LayoutBoundaryRule::CONSTANT && boundary != LayoutBoundaryRule::REFLECT &&
          boundary != LayoutBoundaryRule::SYMMETRIC)
        return "ACL LAYOUT PAD received an undecoded pad_mode";
      if (callInts(call, "paddings").size() != static_cast<size_t>(2 * input->rankOf()))
        return "ACL LAYOUT PAD needs two padding entries per input rank";
      const std::string rejection = armOperandRejection({input, output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      return "";
    }
    if (expansion == LayoutExpansion::REVERSE) {
      // The axis argument is an ITensor NEReverse::configure() binds once;
      // there is no established pattern yet in this codebase for
      // re-populating it from a second runtime NDArray operand inside
      // run(), so a runtime axes_input declines rather than guess.
      if (callInts(call, "axes_input").at(0) >= 0) return "ACL LAYOUT REVERSE declines a runtime axes operand";
      if (callInts(call, "axes").empty()) return "ACL LAYOUT REVERSE needs at least one host-constant axis";
      const std::string rejection = armOperandRejection({input, output}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      return "";
    }
    if (expansion == LayoutExpansion::SLICE) {
      const int rank = input->rankOf();
      if (rank <= 0 || rank > 4)
        return "ACL LAYOUT SLICE needs input rank in [1, 4] (NESlice/NEStridedSlice's own limit)";
      const auto& begin = callInts(call, "slice_begin");
      const auto& end = callInts(call, "slice_end");
      const auto& stride = callInts(call, "slice_stride");
      const auto& outputAxis = callInts(call, "slice_output_axis");
      if (begin.size() != static_cast<size_t>(rank) || end.size() != static_cast<size_t>(rank) ||
          stride.size() != static_cast<size_t>(rank) || outputAxis.size() != static_cast<size_t>(rank))
        return "ACL LAYOUT SLICE needs one begin/end/stride/output_axis entry per input rank";
      if (!sliceKeptAxesMatchOutputRank(outputAxis, output->rankOf()))
        return "ACL LAYOUT SLICE declines a new axis (no NESlice/NEStridedSlice form inserts a dimension)";
      // A resolved window that selects nothing (a begin==end dense axis, TF's own
      // empty-slice convention) produces a zero-extent output dimension; ACL's
      // TensorInfo/Dimensions have no zero-sized-dimension form (unlike the native
      // op's own empty-output early return), so this must decline centrally rather
      // than reach NESlice::configure/NEStridedSlice::configure with one.
      if (output->lengthOf() == 0)
        return "ACL LAYOUT SLICE declines a zero-extent output (no ACL TensorInfo form for an empty dimension)";
      std::string rejection = armOperandRejection({input}, AclStorageClass::FLOAT);
      if (!rejection.empty()) return rejection;
      rejection = armRelaxedFloatOutputRejection(input, output);
      if (!rejection.empty()) return rejection;
      return "";
    }
    return "ACL LAYOUT/1 declines an expansion it does not yet implement";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    syncAclPrimitiveThreads();
    const LayoutExpansion expansion = layoutExpansionOf(call);
    if (expansion == LayoutExpansion::CONCAT) {
      const int axis = static_cast<int>(callInts(call, "axis").at(0));
      return concatRun(inputs, *outputs.at(0), axis);
    }
    if (isSplitLike(expansion)) {
      const int axis = static_cast<int>(callInts(call, "axis").at(0));
      return splitRun(*inputs.at(0), outputs, axis, expansion == LayoutExpansion::UNSTACK);
    }
    if (expansion == LayoutExpansion::STACK) {
      const int axis = static_cast<int>(callInts(call, "axis").at(0));
      return stackRun(inputs, *outputs.at(0), axis);
    }
    NDArray* input = inputs.at(0);
    NDArray* output = outputs.at(0);
    // DSP view path: output already shares input's buffer with transformed
    // shape info set -- the same early return every replaced hand file had.
    if (input->dataBuffer() == output->dataBuffer()) return Status::OK;
    if (isPermuteLike(expansion)) return permuteRun(*input, *output, callInts(call, "permutation"));
    if (expansion == LayoutExpansion::RESHAPE) return reshapeRun(*input, *output);
    if (expansion == LayoutExpansion::BROADCAST) return broadcastRun(*input, *output);
    if (expansion == LayoutExpansion::TILE) return tileRun(*input, *output);
    if (expansion == LayoutExpansion::PAD) {
      const auto boundary = static_cast<LayoutBoundaryRule>(callInts(call, "pad_mode").at(0));
      return padRun(*input, *output, callInts(call, "paddings"), boundary, callReals(call, "pad_constant").at(0));
    }
    if (expansion == LayoutExpansion::REVERSE) {
      const auto& rawAxes = callInts(call, "axes");
      std::vector<int> axes(rawAxes.begin(), rawAxes.end());
      return reverseRun(*input, *output, axes);
    }
    if (expansion == LayoutExpansion::SLICE) {
      const AclSliceSpec spec = aclSliceSpec(callInts(call, "slice_begin"), callInts(call, "slice_end"),
                                             callInts(call, "slice_stride"), callInts(call, "slice_output_axis"));
      return spec.simple ? sliceRun(*input, *output, spec) : stridedSliceRun(*input, *output, spec);
    }
    throw std::runtime_error("ACL LAYOUT/1 run reached an expansion its capability() declines");
  }
};

// CAST/1, from == to only: identity/stop_gradient/assign's same-storage-type passthrough
// (every IDENTITY-category row's signature -- KernelSpecBuiltinRegistration.h's
// builtinNativeFloatSignature/builtinIntegerSignature/builtinBoolSignature -- binds all of its
// operands to one shared storage type, so describeCast's (from, to) pair, RowDispatchSelect.cpp,
// is always equal for these rows). NECast/NEDepthConvertLayer dtype-changing pairs have no
// reachable (from, to) to register here: nothing in this codebase instantiates an
// IDENTITY-category row with two different storage types. Same NECopy copyRun() above already
// runs for LAYOUT/1 COPY; CAST/1 is the region identity/stop_gradient/assign actually dispatch
// through (RowProgramKind::CAST, never RowProgramKind::LAYOUT), so this primitive reuses it.
class AclCastPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "acl.cast"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    const CastRegionCall region = decodeCastRegion(call);
    if (!region.ok()) return region.reason;
    if (inputs.size() != 1 || outputs.size() != 1) return "ACL CAST/1 needs one input and one output";
    NDArray* input = inputs[0];
    NDArray* output = outputs[0];
    if (region.from != region.to)
      return "ACL CAST/1 only serves a same-storage-type passthrough; a genuine dtype-changing pair "
             "has no registered (from, to) entry here";
    if (input->dataType() != region.from || output->dataType() != region.to)
      return "ACL CAST/1: operand dtype disagrees with the resolved (from, to) pair";
    if (!input->isSameShape(output)) return "ACL CAST/1 needs identical input/output shape";
    return armOperandRejection({input, output}, AclStorageClass::MOVEMENT);
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    syncAclPrimitiveThreads();
    return copyRun(*inputs.at(0), *outputs.at(0));
  }
};

}  // namespace

kernelspec::VendorPrimitive& aclLayoutPrimitive() {
  static AclLayoutPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& aclCastPrimitive() {
  static AclCastPrimitive primitive;
  return primitive;
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
