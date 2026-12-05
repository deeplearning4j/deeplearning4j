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

//
// @author Adam Gibson
//

#include <system/op_boilerplate.h>
#include <indexing/NDIndexUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/shape.h>
#include <array/ShapeDescriptor.h>
#if NOT_EXCLUDED(OP_create_view)

#include <ops/declarable/headers/parity_ops.h>
// Full NativeSlot definition: needed here (a leaf .cpp, not a shared header) to
// implement this op's OpDescriptor::ViewOffsetFn (createViewOffset, below), whose
// signature names sd::graph::NativeSlot. OpDescriptor.h itself only
// forward-declares that type to avoid pulling this header into every declarable
// op translation unit.
#include <graph/NativeDynamicShapePlan.h>

namespace sd {
namespace ops {

/**
 * Shared index-resolution core for create_view: given the input array and the
 * already-read NDIndex vectors (one per wired index input -- POINT_TYPE,
 * ALL_TYPE, INTERVAL_TYPE, or NEW_AXIS, each read via asVectorT<LongType>()),
 * computes the view's output shape, output strides, and absolute element
 * offset into inputBase's own data buffer.
 *
 * This is the ONE place this math exists. It is called from CUSTOM_OP_IMPL
 * (the eager/native execution body), DECLARE_SHAPE_FN (so the declared shape
 * carries the real per-axis strides and offset instead of fabricated dense
 * C-order strides), and createViewOffset (this op's OpDescriptor::ViewOffsetFn,
 * used by the DSP executor's generic view-install path) -- none of them keep a
 * second copy of this loop.
 */
static void resolveCreateViewLayout(NDArray* inputBase, std::vector<std::vector<LongType>> indexVectors,
                                     std::vector<LongType>& outputShape, std::vector<LongType>& outputStrides,
                                     LongType& baseOffset) {
  auto numNewAxis = 0;
  auto numPoint = 0;
  std::vector<LongType> inclusive;
  inclusive.reserve(indexVectors.size());
  for (const auto& indexVector : indexVectors) {
    auto indexType = indexVector[0];
    if (indexType == POINT_TYPE) {
      numPoint++;
      inclusive.push_back(1);
    } else if (indexType == INTERVAL_TYPE) {
      // the end indicates inclusive or not
      inclusive.push_back(indexVector[indexVector.size() - 1]);
    } else if (indexType == ALL_TYPE) {
      inclusive.push_back(1);
    } else if (indexType == NEW_AXIS) {
      numNewAxis++;
      inclusive.push_back(1);
    }
  }

  auto outRank = inputBase->rankOf() + numNewAxis - numPoint;
  outputShape.assign(outRank, 0);
  outputStrides.assign(outRank, 0);

  auto numIndices = indexVectors.size();
  // Padding remaining dimensions with all() index if too few indices provided
  if (numIndices - numNewAxis < static_cast<size_t>(inputBase->rankOf())) {
    auto all = NDIndexUtils::createAll();
    for (size_t e = numIndices; e < static_cast<size_t>(inputBase->rankOf()) + numNewAxis; e++) {
      indexVectors.push_back(all->asVectorT<LongType>());
      inclusive.push_back(1);
    }
    delete all;
  }

  auto outIdx = 0;
  auto inIdx = 0;
  baseOffset = inputBase->offset();
  for (size_t i = 0; i < indexVectors.size(); i++) {
    const auto& indexVector = indexVectors[i];
    auto indexType = indexVector[0];
    auto stride = indexVector[2];
    // point should start at 3 for indices, interval is 4 (start,end)
    std::vector<LongType> indexIndices;
    int indexOffset = 3;
    for (size_t j = 0; j < indexVector.size() - indexOffset; j++) {
      indexIndices.push_back(indexVector[j + indexOffset]);
    }

    if (indexType == POINT_TYPE) {
      // Point indexes don't appear in output; a point vector holds its one offset first
      auto pointOffset = indexIndices[0];
      baseOffset += pointOffset * inputBase->strideAt(inIdx);
      inIdx++;
    } else if (indexType == ALL_TYPE) {
      // All index: doesn't change offset. Axis is in both in and output arrays
      outputShape[outIdx] = inputBase->sizeAt(inIdx);
      outputStrides[outIdx] = inputBase->strideAt(inIdx);
      inIdx++;
      outIdx++;
    } else if (indexType == INTERVAL_TYPE) {
      // Interval index: Axis is in both in and output arrays, but output might be smaller
      auto start = indexIndices[0];
      auto end = indexIndices[1];
      // For INTERVAL_TYPE, actual stride is at indexIndices[2] (position 5 in vector)
      // indexVector[2] is a hardcoded header value, not the actual stride
      auto intervalStride = indexIndices.size() > 2 ? indexIndices[2] : stride;
      auto dimSize = inputBase->sizeAt(inIdx);

      // Handle negative indices: any negative end means "to end of dimension"
      if (start < 0) start += dimSize;
      if (start < 0) start = 0;
      if (start > dimSize) start = dimSize;
      if (end < 0) end = dimSize;
      if (end > dimSize) end = dimSize;

      auto endInc = end - (inclusive[i] > 0 ? 0 : 1);
      if (endInc > dimSize) {
        std::string errorMessage;
        errorMessage += "CREATE_VIEW: Indices are out of range: Cannot get interval index ";
        errorMessage += std::to_string(endInc);
        errorMessage += " on dimension ";
        errorMessage += std::to_string(dimSize);
        THROW_EXCEPTION(errorMessage.c_str());
      }

      auto length = (endInc - start) / intervalStride + 1;

      baseOffset += start * inputBase->strideAt(inIdx);
      outputShape[outIdx] = length;
      outputStrides[outIdx] = intervalStride * inputBase->strideAt(inIdx);

      inIdx++;
      outIdx++;
    } else if (indexType == NEW_AXIS) {
      // New axis: appends a 1 in shape. Axis not present in input, but is present in output.
      // Its stride is never read by any addressing math (viewFitsBackingBuffer skips
      // bounds-checking any dimension with size <= 1), so any placeholder value is safe.
      outputShape[outIdx] = 1;
      outputStrides[outIdx] = outIdx > 0 ? outputStrides[outIdx - 1] : 1;
      outIdx++;
    }
  }
}

/**
 * This op's OpDescriptor::ViewOffsetFn (see OpDescriptor.h for the contract).
 * Reads the same wired NDIndex-spec inputs (inputs[1..numInputs-1], matching
 * INPUT_VARIABLE(1..block.width()-1) in CUSTOM_OP_IMPL/DECLARE_SHAPE_FN above)
 * and runs them through the same resolveCreateViewLayout() helper -- not a
 * second copy of the index-resolution math. Returns the offset relative to
 * input0's OWN offset, per the ViewOffsetFn contract (resolveCreateViewLayout
 * returns an absolute offset starting from inputBase->offset(), so that bias
 * is subtracted back out here).
 */
static LongType createViewOffset(const sd::graph::NativeSlot& slot, NDArray* input0, NDArray** inputs,
                                  int numInputs) {
  if (input0 == nullptr || inputs == nullptr || numInputs < 1) return -1;

  std::vector<std::vector<LongType>> indexVectors;
  indexVectors.reserve(static_cast<size_t>(numInputs - 1));
  for (int i = 1; i < numInputs; i++) {
    if (inputs[i] == nullptr) return -1;
    indexVectors.push_back(inputs[i]->asVectorT<LongType>());
  }

  std::vector<LongType> outputShape;
  std::vector<LongType> outputStrides;
  LongType baseOffset = 0;
  resolveCreateViewLayout(input0, indexVectors, outputShape, outputStrides, baseOffset);
  return baseOffset - input0->offset();
}

CUSTOM_OP_IMPL(create_view, -2, -1, true, 0, -2) {
  auto inputBase = INPUT_VARIABLE(0);

  std::vector<std::vector<LongType>> indexVectors;
  //note we iterate from i + 1 for each input so we only go to block input size - 1
  for (size_t i = 0; i < block.width() - 1; i++) {
    //first element is the input we are creating the view from
    indexVectors.push_back(INPUT_VARIABLE(i + 1)->asVectorT<LongType>());
  }

  std::vector<LongType> outputShape;
  std::vector<LongType> outputStrides;
  LongType baseOffset = 0;
  resolveCreateViewLayout(inputBase, indexVectors, outputShape, outputStrides, baseOffset);
  auto outRank = static_cast<int>(outputShape.size());

  // Create a ShapeDescriptor with the computed strides (not standard C-order strides)
  // so the view correctly maps back into the original array's memory layout.
  ShapeDescriptor descriptor(inputBase->dataType(), 'c', outputShape, outputStrides);
  auto cachedShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(&descriptor);
  auto viewArray = NDArray(inputBase->dataBuffer(), cachedShapeInfo, inputBase->getContext(), baseOffset);

  // When a pre-allocated output exists, copy the viewed data into it.
  // Creating a view and trying to overwrite the output doesn't work reliably
  // in all execution paths (SameDiff pre-allocates output buffers).
  if(block.isFastPath() && block.fastpath_out().size() > 0) {
    auto output = OUTPUT_VARIABLE(0);
    // An output over the input's own storage was installed as this view (an allocator honoring
    // the shape function's copy-offset claim, or the DSP executor through createViewOffset), so
    // the view is already in place. It must be exactly the view: the assign below would write
    // the view into any other region of that storage, which is the input itself.
    auto* inBuffer = inputBase->dataBuffer();
    auto* outBuffer = output->dataBuffer();
    const bool sharesStorage = inBuffer == outBuffer ||
                               (inBuffer->primary() != nullptr && inBuffer->primary() == outBuffer->primary()) ||
                               (inBuffer->special() != nullptr && inBuffer->special() == outBuffer->special());
    if (sharesStorage) {
      REQUIRE_TRUE(output->offset() == baseOffset && output->lengthOf() == viewArray.lengthOf(), 0,
                   "CREATE_VIEW op: output shares the input's storage at offset %lld, but the view starts at "
                   "offset %lld",
                   static_cast<long long>(output->offset()), static_cast<long long>(baseOffset));
      return Status::OK;
    }
    output->assign(&viewArray);
  } else {
    auto newResult = new NDArray(inputBase->dataBuffer(), cachedShapeInfo, inputBase->getContext(), baseOffset);
    STORE_RESULT(newResult);
  }
  return Status::OK;
}

DECLARE_SHAPE_FN(create_view) {
  // Mirrors the index-resolution loop in CUSTOM_OP_IMPL(create_view) above --
  // via the shared resolveCreateViewLayout() helper, not a second copy of it --
  // so the declared shape matches exactly what the op body computes, including
  // the real per-axis strides and offset (not fabricated dense C-order strides).
  auto inputBase = INPUT_VARIABLE(0);

  std::vector<std::vector<LongType>> indexVectors;
  for (size_t i = 0; i < block.width() - 1; i++) {
    indexVectors.push_back(INPUT_VARIABLE(i + 1)->asVectorT<LongType>());
  }

  std::vector<LongType> outputShape;
  std::vector<LongType> outputStrides;
  LongType baseOffset = 0;
  resolveCreateViewLayout(inputBase, indexVectors, outputShape, outputStrides, baseOffset);
  auto outRank = static_cast<int>(outputShape.size());

  // Every in-bounds index list is expressible as a real strided view: POINT only
  // shifts the offset (and removes a dimension), ALL/INTERVAL keep input0's own
  // per-axis stride (scaled by the interval's own stride for INTERVAL -- which
  // may be any nonzero value, matching the NumPy view-stride rule
  // outputStride = inputStride * sliceStride), and NEW_AXIS inserts a synthetic
  // size-1 dimension whose stride is never read by any addressing math
  // (viewFitsBackingBuffer skips bounds-checking dimensions with size <= 1).
  // There is no layout this op can produce that genuinely cannot be a strided
  // view, so the descriptor always carries the view layout; the op's own
  // ViewOffsetFn (createViewOffset, registered in DECLARE_TYPES below) supplies
  // the offset through the DSP executor's generic view-install channel.
  //
  // ARRAY_COPY_OFFSET_INPUT_0 claims more than a layout: every allocator that
  // turns this descriptor into an array (InferenceSession,
  // CustomOp.initializeOutputs, the Vulkan executioner) makes the output input
  // 0's storage at input 0's OWN offset. Only a view that begins there makes
  // that claim. Any other is densified by those allocators
  // (Shape.allocationShapeInfo, ownedOutputShapeInfo) and copied in by the op.
  LongType candidateLen = shape::shapeInfoLength(outRank);
  LongType* candidateShapeInfo = new LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
  candidateShapeInfo[0] = outRank;
  shape::setShape(candidateShapeInfo, outputShape.data());
  shape::setStride(candidateShapeInfo, outputStrides.data());
  shape::setOrder(candidateShapeInfo, 'c');
  ArrayOptions::resetFlags(candidateShapeInfo);
  if (baseOffset == inputBase->offset()) ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
  ArrayOptions::setDataType(candidateShapeInfo, inputBase->dataType());
  auto newShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
  delete[] candidateShapeInfo;
  return SHAPELIST(newShape);
}

DECLARE_TYPES(create_view) {
  getOpDescriptor()->setAllowedInputTypes({ANY})->setAllowedOutputTypes(ANY);
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Shape fn reads every INPUT_VARIABLE(1..width-1) as an NDIndex spec; declare the full
  // SD_MAX_RANK span since arity is variable and each wired index is value-dependent.
  getOpDescriptor()->setShapeValueInputs({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                          17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32});
  getOpDescriptor()->setViewOffsetFn(&createViewOffset);
}
}  // namespace ops
}  // namespace sd

#endif
