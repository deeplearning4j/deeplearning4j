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
// Created by raver119 on 02.11.2017.
//

#include <system/op_boilerplate.h>
#include <legacy/NativeOpExecutioner.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/operand_gradient_type.h>
#include <ops/declarable/helpers/stridedSliceHelpers.h>
#if NOT_EXCLUDED(OP_slice)
namespace sd {
namespace ops {

// slice_bp's window (stridedSliceHelpers.h). slice_bp below and the kernelspec slice-window program
// (RowDispatchRuntimeState.cpp resolveSliceWindowCall) both read it.
std::string sliceWindow(const std::vector<LongType>& inputShape, const std::vector<LongType>& begin,
                        const std::vector<LongType>& size, std::vector<StridedSliceAxisWindow>& window, bool& empty) {
  const size_t rank = inputShape.size();
  if (begin.size() != rank)
    return "begin array should have length of [" + std::to_string(rank) + "] but got [" + std::to_string(begin.size()) +
           "] instead";
  if (size.size() != rank)
    return "size array should have length of [" + std::to_string(rank) + "] but got [" + std::to_string(size.size()) +
           "] instead";
  window.assign(rank, StridedSliceAxisWindow{});
  empty = false;
  for (size_t e = 0; e < rank; ++e) {
    // LongType, as the forward slice: an int would wrap a begin/size beyond 2^31 into a valid-looking window.
    const LongType extent = inputShape[e];
    const LongType start = begin[e];
    // The forward slice's window: 0 <= begin <= extent, size -1 = the rest, begin + size <= extent.
    if (start < 0 || start > extent)
      return "begin " + std::to_string(start) + " is invalid for dimension " + std::to_string(e) + " with size " +
             std::to_string(extent);
    const LongType count = size[e] == -1 ? extent - start : size[e];
    if (count < 0 || start + count > extent)
      return "interval [" + std::to_string(start) + ", " + std::to_string(start + count) +
             ") is out of bounds for dimension " + std::to_string(e) + " with size " + std::to_string(extent);
    // The forward admits an empty window (size 0, or begin == extent): it selected nothing.
    if (count == 0) empty = true;
    window[e].begin = start;
    window[e].stride = 1;
    window[e].count = count;
  }
  return "";
}

CUSTOM_OP_IMPL(slice, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  int x_rank = input->rankOf();

  std::vector<LongType> begin;
  std::vector<LongType> sz;

  if (block.width() == 3) {
    auto b = INPUT_VARIABLE(1);
    auto e = INPUT_VARIABLE(2);

    begin = b->template asVectorT<LongType>();
    sz = e->template asVectorT<LongType>();
  } else {
    REQUIRE_TRUE(block.numI() >= static_cast<size_t>(x_rank * 2), 0, "Number of IArgs should be equal to [%i] but got [%i] instead",
                 x_rank * 2, block.numI());

    ShapeUtils::copyVectorPart(begin, *(block.getIArguments()), x_rank, 0);
    ShapeUtils::copyVectorPart(sz, *(block.getIArguments()), x_rank, x_rank);
  }

  REQUIRE_TRUE(begin.size() == static_cast<size_t>(x_rank), 0, "begin array should have length of [%i] but got [%i] instead", x_rank,
               begin.size());
  REQUIRE_TRUE(sz.size() == static_cast<size_t>(x_rank), 0, "size array should have length of [%i] but got [%i] instead", x_rank, sz.size());

  std::vector<LongType> indices(2 * x_rank);
  auto empty = false;
  for (int e = 0; e < x_rank; e++) {
    // Index arguments are LongType end to end: an int would wrap a begin/size beyond 2^31 into a valid-looking window.
    LongType size = sz[e];
    LongType start = begin[e];

    REQUIRE_TRUE(start >= 0, 0, "Slice: start index should not be negative");

    REQUIRE_TRUE(start <= input->sizeAt(e), 0, "Index %lld is invalid for dimension %i with size %lld.",
                 static_cast<long long>(start), e, static_cast<long long>(input->sizeAt(e)));
    if (size == -1) {
      size = input->sizeAt(e) - start;
    }
    REQUIRE_TRUE(size >= 0, 0, "Slice: interval for dimension %i is less then 1", e);
    REQUIRE_TRUE(start + size <= input->sizeAt(e), 0,
                 "Slice: interval [%lld, %lld] is out of bounds for dimension %i with size %lld",
                 static_cast<long long>(start), static_cast<long long>(start + size), e,
                 static_cast<long long>(input->sizeAt(e)));

    if (start == input->sizeAt(e) || size == 0) {
      empty = true;
      // Don't break to perform input validation on other dims
    }

    indices[2 * e] = start;
    indices[2 * e + 1] = start + size;
  }

  if (empty) {
    // Check both isEmpty() flag AND lengthOf() == 0 since arrays with shape [0] might not have ARRAY_EMPTY flag set
    REQUIRE_TRUE(output->isEmpty() || output->lengthOf() == 0, 0, "Slice: empty array indices requested, but output array is not empty");
    return Status::OK;
  }

  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h): the slice's C-order element o is the input element at
    // o's coordinates in the slice shifted by begin. The slice's own extents index it, so an output of the slice's
    // length receives it in C order whatever its rank.
    std::vector<LongType> extents(static_cast<size_t>(x_rank));
    LongType count = 1;
    for (int d = 0; d < x_rank; ++d) {
      extents[d] = indices[2 * d + 1] - indices[2 * d];
      count *= extents[d];
    }
    REQUIRE_TRUE(output->lengthOf() == count, 0, "Slice: the slice holds %lld strings but the output %lld",
                 static_cast<long long>(count), static_cast<long long>(output->lengthOf()));
    std::vector<LongType> map(static_cast<size_t>(count));
    LongType coords[SD_MAX_RANK];
    for (LongType o = 0; o < count; ++o) {
      strings::cCoordsOf(o, x_rank, extents.data(), coords);
      for (int d = 0; d < x_rank; ++d) coords[d] += indices[2 * d];
      map[static_cast<size_t>(o)] = strings::cIndexOf(x_rank, shape::shapeOf(input->shapeInfo()), coords);
    }
    strings::writeMapped("slice (strings)", *input, *output, map);
    return Status::OK;
  }

  LongType* subArrShapeInfo = nullptr;
  ALLOCATE(subArrShapeInfo, block.getWorkspace(), shape::shapeInfoLength(input->rankOf()), sd::LongType);

  LongType offset;

  shape::calcSubArrShapeInfoAndOffset(indices.data(), input->shapeInfo(), subArrShapeInfo, offset, true);

  auto subArrShapeInfoPack = ConstantShapeHelper::getInstance().bufferForShapeInfo(subArrShapeInfo);

  NDArray::prepareSpecialUse({output}, {input});

  NativeOpExecutioner::execTransformAny(
      block.launchContext(), transform::Assign,
      sd::LegacyTensorArg::withShape(input, subArrShapeInfoPack->primary(), subArrShapeInfoPack->special(), offset),
      sd::LegacyTensorArg::fromArray(output), nullptr, true);

  NDArray::registerSpecialUse({output}, {input});

  RELEASE(subArrShapeInfo, block.getWorkspace());

  STORE_RESULT(output);

  return Status::OK;
}

DECLARE_TYPES(slice) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // FP8 (ADR-0166): copies a window without reading its values (same mode, not a view): a bit-exact UINT8 byte copy.
  // The three-input form's begin and size (inputs 1, 2) are the op's shape-value inputs, so their role is SHAPE
  // ("Input roles") and they reach the body as FLOAT32 values.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_SLICE);
  // Shape fn reads begin/size from INPUT_VARIABLE(1,2) when block.width() == 3; otherwise iArgs.
  getOpDescriptor()->setShapeValueInputs({1, 2});
}

DECLARE_SHAPE_FN(slice) {
  auto inShape = inputShape->at(0);
  if(shape::isEmptyConst(inShape)) {
    std::vector<LongType> emptyShape = {0};
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(inShape), emptyShape));
  }
  auto x_rank = shape::rank(inShape);

  std::vector<LongType> begin;
  std::vector<LongType> sz;

  if (block.width() == 3) {
    auto b = INPUT_VARIABLE(1);
    auto e = INPUT_VARIABLE(2);

    // Check if begin/end are empty - this can happen during graph construction
    if (shape::isEmpty(inputShape->at(1)) || shape::isEmpty(inputShape->at(2))) {
      // For slicing a 1D shape tensor to extract a single element, return scalar
      if (x_rank == 1) {
        auto scalarShape = ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(inShape));
        return SHAPELIST(scalarShape);
      }
      // Otherwise cannot determine shape at compile time
      std::vector<LongType> unknownShape(x_rank, -1);
      auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), 'c', unknownShape);
      return SHAPELIST(newShape);
    }

    begin = b->template asVectorT<LongType>();
    sz = e->template asVectorT<LongType>();
  } else {
    REQUIRE_TRUE(block.numI() >= static_cast<size_t>(x_rank) * 2, 0, "Number of IArgs should be equal to [%i] but got [%i] instead",
                 x_rank * 2, block.numI());

    ShapeUtils::copyVectorPart(begin, *(block.getIArguments()), x_rank, 0);
    ShapeUtils::copyVectorPart(sz, *(block.getIArguments()), x_rank, x_rank);
  }

  REQUIRE_TRUE(begin.size() == static_cast<size_t>(x_rank), 0, "Begin array should have length of [%i] but got [%i] instead", x_rank,
               begin.size());
  REQUIRE_TRUE(sz.size() == static_cast<size_t>(x_rank), 0, "Size array should have length of [%i] but got [%i] instead", x_rank, sz.size());

  std::vector<LongType> shape;
  auto empty = false;
  for (int e = 0; e < x_rank; e++) {
    auto size = sz[e];
    auto start = begin[e];

    // Handle unknown/dynamic dimensions
    if (inShape[e + 1] < 0) {
      shape.emplace_back(-1);
      continue;
    }

    if (size == -1) {
      size = inShape[e + 1] - start;
    }

    // Bounds checking. Note that begin[i] == size[i] means empty array
    REQUIRE_TRUE(
        start >= 0 && start <= inShape[e + 1], 0,
        "Invalid begin[%i] value: Begin must satisfy 0 <= begin <= size[i], got begin=%lld for dimension size %lld", e,
        static_cast<long long>(start), static_cast<long long>(inShape[e + 1]));
    REQUIRE_TRUE(size == -1 || size >= 0, 0,
                 "Invalid size[%i] value: must be positive (or -1 for 'all remaining'), got %lld", e,
                 static_cast<long long>(size));
    REQUIRE_TRUE(start + size <= inShape[e + 1], 0,
                 "Slice: interval [%lld, %lld] is out of bounds for dimension %i with size %lld",
                 static_cast<long long>(start), static_cast<long long>(start + size), e,
                 static_cast<long long>(inShape[e + 1]));
    if (start == inShape[e + 1]) {
      size = 0;
    }

    shape.emplace_back(size);
  }

  // Special case: slicing a 1D tensor with size 1 should produce a scalar
  if (x_rank == 1 && shape.size() == 1 && shape[0] == 1) {
    auto scalarShape = ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(inShape));
    return SHAPELIST(scalarShape);
  }

  if(shape.size() == 1 && shape[0] == 0) {
    std::vector<LongType> emptyShape = {0};
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(inShape), emptyShape));
  }

  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), 'c', shape);
  return SHAPELIST(newShape);
}

// FP8 legalization policy for slice_bp (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only). The
// body zeroes the gradient (+0 is the byte 0x00 in both FP8 formats) and assigns dL/dz into the sliced window, so a
// call whose dL/dz and gradient share one dtype moves dL/dz's codes unchanged: a bit-exact storage copy. A call that
// converts (an FP8 x's gradient from a FLOAT32 dL/dz, operand_gradient_type.h) converts values: it widens FP8 to
// FLOAT32 and rounds an FP8 gradient once. The four-input form's begin and size do not decide the mode: they are
// CONTROL inputs (ADR-0166 "Input roles"), read as their values in either mode.
static Fp8Legalization sliceBpFp8Legalization(const std::vector<DataType>& inputTypes,
                                              const std::vector<DataType>& outputTypes,
                                              const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                              const std::vector<bool>& bArgs) {
  if (inputTypes.size() < 2) return Fp8Legalization::WIDEN_COMPUTE;
  const size_t gradient = inputTypes.size() == 4 ? 3 : 1;
  for (DataType type : outputTypes)
    if (type != inputTypes[gradient]) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(slice_bp) {
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          sliceBpFp8Legalization);
  // The four-input form (x, begin, size, dL/dz) reads begin and size as numbers (asVectorT): inputs 1 and 2 of a
  // 4-input call are CONTROL inputs, carried as FLOAT32 values instead of byte views.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1, 2}, 4, 4);
  // Any output type, as the forward slice: the gradient holds dL/dz's values in the type the shape function picks
  // (operand_gradient_type.h), integer and boolean included, so no value is rounded through a floating type.
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes(ANY);
  // Places epsNext into the sliced region of a zeroed output: data movement, like the forward op.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
}

CUSTOM_OP_IMPL(slice_bp, 2, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto epsNext = block.width() == 4 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);
  double zero = 0.;
  output->assign(zero);
  int x_rank = input->rankOf();

  std::vector<LongType> begin;
  std::vector<LongType> end;

  if (block.width() == 4) {
    auto b = INPUT_VARIABLE(1);
    auto e = INPUT_VARIABLE(2);

    begin = b->template asVectorT<LongType>();
    end = e->template asVectorT<LongType>();
  } else {
    REQUIRE_TRUE(block.numI() >= static_cast<size_t>(x_rank) * 2, 0, "Number of IArgs should be equal to [%i] but got [%i] instead",
                 x_rank * 2, block.numI());

    ShapeUtils::copyVectorPart(begin, *(block.getIArguments()), x_rank, 0);
    ShapeUtils::copyVectorPart(end, *(block.getIArguments()), x_rank, x_rank);
  }

  // The window (sliceWindow above), read by the kernelspec slice-window program too: one resolution for both.
  std::vector<LongType> inputShape(static_cast<size_t>(x_rank));
  for (int e = 0; e < x_rank; e++) inputShape[static_cast<size_t>(e)] = input->sizeAt(e);
  std::vector<StridedSliceAxisWindow> window;
  bool empty = false;
  const std::string refused = sliceWindow(inputShape, begin, end, window, empty);
  REQUIRE_TRUE(refused.empty(), 0, "slice_bp: %s", refused.c_str());
  // The gradient of an empty slice is the zeros written above.
  if (empty) return Status::OK;
  std::vector<LongType> indices(2 * x_rank);
  for (int e = 0; e < x_rank; e++) {
    indices[2 * e] = window[static_cast<size_t>(e)].begin;
    indices[2 * e + 1] = window[static_cast<size_t>(e)].begin + window[static_cast<size_t>(e)].count;
  }
  auto sub = (*output)(indices, true);
  sub->assign(epsNext);

  delete sub;
  return Status::OK;
}

DECLARE_SHAPE_FN(slice_bp) {
  // dL/dx is dL/dz placed into a zeroed x-shaped region, so its values are dL/dz's: widen only
  // (operand_gradient_type.h). dL/dz is input 3 in the tensor form (x, begin, size, dL/dz), else input 1.
  auto inShape = inputShape->at(0);
  const DataType own = ArrayOptions::dataType(inShape);
  const DataType eps = ArrayOptions::dataType(inputShape->at(inputShape->size() == 4 ? 3 : 1));
  const DataType gradientType = helpers::operandGradientType(own, eps);
  if (gradientType == own) return SHAPELIST(CONSTANT(inShape));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inShape));
}
}  // namespace ops
}  // namespace sd

#endif
