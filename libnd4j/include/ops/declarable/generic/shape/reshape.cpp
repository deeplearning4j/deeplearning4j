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
// Created by raver119 on 29/10/17.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_reshape)
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <helpers/reshapeNoCopy.h>
#include <helpers/reshapeCopy.h>
#include <helpers/ReshapeOrder.h>
#include <ops/declarable/headers/shape.h>
#include <cstring>
namespace sd {
namespace ops {

// The optional leading order value (helpers::reshapeLeadingOrder, the one decode LayoutContract shares): a negative
// -99/-102 is the order and is dropped from the target shape; -1 is the inferred extent and stays; any other negative
// value is rejected.
bool handleOptionalOrder(std::vector<LongType> &reshapeArgs, char &ordering) {
  if (reshapeArgs.empty() || reshapeArgs[0] >= 0) return true;
  const char order = helpers::reshapeLeadingOrder(reshapeArgs[0]);
  if (order == 0) return false;
  if (reshapeArgs[0] != -1) {
    reshapeArgs.erase(reshapeArgs.begin());
    ordering = order;
  }
  return true;
}

// The order the reshape traverses, decoded by the reshape family's one argument parse (helpers/ReshapeOrder.h), which
// LayoutContract's RESHAPE_ARGUMENTS source decodes with too: with one input, a leading -99/-102 among the integer
// arguments; with a shape input, the negated first integer argument, or else a leading -99/-102 among the shape
// input's values. That value is dropped from the shape, so the output's rank is then one less than the shape input's
// length, and only then are the values read here.
static char parsedReshapeOrder(sd::graph::Context& block, NDArray* z) {
  const std::vector<LongType>& iArgs = *block.getIArguments();
  const int width = static_cast<int>(block.width());
  const LongType numIArgs = static_cast<LongType>(iArgs.size());
  const LongType shapeLength = width == 1 ? 0 : INPUT_VARIABLE(1)->lengthOf();
  std::vector<LongType> shapeValues;
  if (helpers::reshapeOrderReadsShapeValues(width, numIArgs, shapeLength, z->rankOf()))
    shapeValues = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
  const char order = helpers::reshapeTraversalOrder(width, iArgs.data(), numIArgs, shapeValues.data(),
                                                    static_cast<LongType>(shapeValues.size()));
  if (order == 0) THROW_EXCEPTION("reshape: the order value must be -99 ('c') or -102 ('f')");
  return order;
}

//////////////////////////////////////////////////////////////////////////
// here iArgs is a vector with (optional) negative of order as first element:
// ({-order, dim1, dim2, dim3, ...})
CUSTOM_OP_IMPL(reshape, 1, 1, false, 0, -2) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  // OPTIMIZATION: Identity reshape - skip if shapes are identical.
  // For decode (seq_len=1), many reshapes are [1,1,D] → [1,D] or similar no-ops.
  if (x->rankOf() == z->rankOf()) {
    bool sameShape = true;
    for (int i = 0; i < x->rankOf(); i++) {
      if (x->sizeAt(i) != z->sizeAt(i)) {
        sameShape = false;
        break;
      }
    }
    if (sameShape) {
      z->assign(x);
      return Status::OK;
    }
  }

  // Fast path: if same buffer, this is just a view change - nothing to copy
  if (x->dataBuffer() == z->dataBuffer()) {
    return Status::OK;
  }

  // Special case: empty.reshape(<other empty shape>) -> return empty
  // Check both ARRAY_EMPTY flag and actual length to handle all empty array cases
  bool xIsEmpty = x->isEmpty() || x->lengthOf() == 0;
  bool zIsEmpty = z->isEmpty() || z->lengthOf() == 0;
  if (xIsEmpty) {
    // Both input and output should have 0 elements
    REQUIRE_TRUE(zIsEmpty, 0, "Reshape: when input is empty, output must also be empty");
    return Status::OK;
  }

  const sd::LongType len = x->lengthOf();
  const sd::LongType zLen = z->lengthOf();

  // Special case: scalar/length-1 input being expanded to larger output
  // This is used in ONNX models for broadcasting scalar conditions
  if ((x->isScalar() || len == 1) && zLen > 1) {
    // Fill output with the scalar value
    z->assign(x);
    return Status::OK;
  }

  // Validate lengths match for non-scalar inputs
  if (!x->isScalar()) {
    REQUIRE_TRUE(len == zLen, 0,
                 "Reshape: lengths before and after reshape should match, but "
                 "got %i vs %i",
                 len, zLen);
  }

  // assign() alone traverses logical C coordinates whatever order the shape function parsed, so an 'f' reshape into
  // an output that does not alias x paired its elements in C order (strings and numbers alike). The reshape-family
  // writer traverses the parsed order, as reshape_no_copy does; strings go through the string writer (ADR 0198).
  helpers::writeReshapedElements(x, z, parsedReshapeOrder(block, z));

  return Status::OK;
}

DECLARE_TYPES(reshape) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes(0, ANY)->setAllowedInputTypes(1, {ALL_INTS})->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE |
                               OP_TRAIT_DATA_DEPENDENT);
  // Shape fn reads INPUT_VARIABLE(1) values when wired; otherwise falls back to iArgs.
  getOpDescriptor()->setShapeValueInputs({1});
}

LongType* handleScalarAndLength1Case(NDArray* x, std::vector<LongType>& reshapeArgs) {
  //need to handle disambiguation between empty and scalar
  if(x->isScalar() || x->lengthOf() == 1) {
    if(reshapeArgs.size() < 1) {
      return ConstantShapeHelper::getInstance().scalarShapeInfo(x->dataType());
    }

    // For scalar/length-1 input with all-(-1) reshape args, preserve scalar rank.
    // Reshaping a scalar with [-1] should stay scalar (rank 0), not become [1] (rank 1).
    // This matters for DSP shape consistency — the output must match the pre-allocated slot.
    bool allNegOne = true;
    for (size_t i = 0; i < reshapeArgs.size(); i++) {
      if (reshapeArgs[i] != -1) {
        allNegOne = false;
        break;
      }
    }
    if (allNegOne && x->isScalar()) {
      return ConstantShapeHelper::getInstance().scalarShapeInfo(x->dataType());
    }

    // For scalar/length-1 input, if reshape args contain -1, replace it with 1
    std::vector<LongType> finalShape = reshapeArgs;
    for (size_t i = 0; i < finalShape.size(); i++) {
      if (finalShape[i] == -1) {
        finalShape[i] = 1;
      }
    }

    return ConstantShapeHelper::getInstance().createShapeInfo(x->dataType(), 'c', finalShape);
  }
  return nullptr;
}

void processReshapeArgs(NDArray* x, std::vector<LongType>& reshapeArgs, std::vector<LongType>& shapeNew,
                        LongType& newShapeLen, int& pos, bool& newShapeEmpty) {
  newShapeLen = 1;
  pos = -1;
  newShapeEmpty = false;

  // Check if input has any zero dimensions (which makes it empty)
  bool xHasZeroDim = false;
  for (int i = 0; i < x->rankOf(); i++) {
    if (x->sizeAt(i) == 0) {
      xHasZeroDim = true;
      break;
    }
  }

  for (size_t i = 0; i < reshapeArgs.size(); i++) {
    LongType dim = reshapeArgs[i];
    if (dim == -1) {
      REQUIRE_TRUE(pos == -1, 0, "Reshape : Only one unknown dimension (-1) is allowed.");
      pos = i;
      shapeNew.push_back(1);
    } else if (dim == 0) {
      // ONNX semantics: 0 means "copy dimension from input at same position"
      // If the input has zero dimensions and the output rank differs from input rank,
      // 0 is treated as literal zero (the empty array's zero propagates).
      if (xHasZeroDim) {
        // When input has a zero dim, all 0s in reshape args produce 0 in output.
        // The zero "infects" all 0-marked positions.
        shapeNew.push_back(0);
        newShapeEmpty = true;
      } else if (i < static_cast<size_t>(x->rankOf())) {
        LongType inputDim = x->sizeAt(i);
        shapeNew.push_back(inputDim);
        if (inputDim == 0) {
          newShapeEmpty = true;
        } else {
          newShapeLen *= inputDim;
        }
      } else {
        // Position beyond input rank, no zero in input - treat as 1
        shapeNew.push_back(1);
      }
    } else {
      shapeNew.push_back(dim);
      // If input has zero dimension, don't multiply into length (output will be empty)
      if (!xHasZeroDim && dim > 0) {
        newShapeLen *= dim;
      }
    }
  }

  // If input has zero dimension, mark output as empty
  if (xHasZeroDim) {
    newShapeEmpty = true;
  }
}

void computeUnknownDimension(NDArray* x, std::vector<LongType>& shapeNew, int pos,
                             LongType newShapeLen, bool newShapeEmpty) {
  if (pos != -1) {
    if (x->isEmpty() || x->lengthOf() == 0) {
      // When input has zero-size dimensions, the output also has zero-size dims.
      // But the -1 dimension should be computed from the product of NON-ZERO dims
      // in input vs output, not from lengthOf() (which is 0).
      //
      // E.g. input [10, 0] reshape [2, 0, -1]:
      //   0 at position 1 copies input dim 1 = 0
      //   Non-zero input product = 10
      //   Non-zero known output product = 2
      //   => -1 = 10 / 2 = 5 => output [2, 0, 5]
      //
      // E.g. input [1, 0, 64] reshape [-1, 64]:
      //   Non-zero input product = 1 * 64 = 64
      //   Non-zero known output product = 64
      //   But output has a zero dim (from input dim 1) => -1 = 64/64 = 1
      //   Actually, the output should be [0, 64] — the zero "leaks" into the -1.
      //   Only when the output already has a zero dim can the -1 be non-zero.
      bool outputHasZero = false;
      LongType nonZeroInputProduct = 1;
      LongType nonZeroKnownOutputProduct = 1;

      for (int i = 0; i < x->rankOf(); i++) {
        if (x->sizeAt(i) != 0) nonZeroInputProduct *= x->sizeAt(i);
      }

      for (size_t i = 0; i < shapeNew.size(); i++) {
        if ((int)i == pos) continue;  // skip the unknown dim
        if (shapeNew[i] == 0) {
          outputHasZero = true;
        } else {
          nonZeroKnownOutputProduct *= shapeNew[i];
        }
      }

      if (outputHasZero) {
        // Output already has a zero dim — the -1 dimension carries the non-zero ratio
        if (nonZeroKnownOutputProduct > 0) {
          shapeNew[pos] = nonZeroInputProduct / nonZeroKnownOutputProduct;
        } else {
          shapeNew[pos] = 0;
        }
      } else {
        // No zero in output yet — the -1 must be zero to make output empty
        shapeNew[pos] = 0;
      }
      return;
    }

    LongType xLen = x->lengthOf();
    shapeNew[pos] = xLen / newShapeLen;
  }
}

LongType* handleEmptyShapeCase(NDArray* x, std::vector<LongType>& shapeNew, bool newShapeEmpty) {
  // If newShapeEmpty is set (target shape has zeros), return empty shape with correct dimensions
  if (newShapeEmpty) {
    // Ensure all inferred dimensions (-1) are set to 1 for empty output
    for(size_t i = 0; i < shapeNew.size(); i++) {
      if(shapeNew[i] < 0)
        shapeNew[i] = 1;
    }
    return ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(x->dataType(), shapeNew);
  }
  return nullptr;
}

DECLARE_SHAPE_FN(reshape) {
  auto x = INPUT_VARIABLE(0);
  std::vector<LongType> reshapeArgs;
  std::vector<LongType> shapeNew;
  char orderNew = 'c';
  /**
   * NOTE: The value here is negative as a flag.
   * A negative value signifies 1 of 3 values:
   * -1 -> dynamic shape
   * -99 -> c ordering
   * -102 -> f ordering
   *
   */
  if (block.width() == 1) {
    reshapeArgs = *block.getIArguments();
    if (!handleOptionalOrder(reshapeArgs, orderNew)) {
      THROW_EXCEPTION(
          "reshape:: Value passed in must be -99 or -102 for the ordering if "
          "an int array is present. -99 represents c ordering and -102 "
          "represents f ordering. This number is negative for the long array "
          "case to flag the difference between an ordering and a dimension "
          "being specified.");
    };
  } else {
    auto* shapeArr = INPUT_VARIABLE(1);

    // Read shape values using bulk host sync — avoids per-element GPU->CPU copies.
    reshapeArgs = ShapeUtils::readIntParams(shapeArr);

    // VALIDATION: Check for pointer-like values in shape array
    // This catches a corruption bug where pointer addresses are stored as shape values
    for (size_t i = 0; i < reshapeArgs.size(); i++) {
      LongType value = reshapeArgs[i];
      // Pointer values typically have high bits set (> 0x100000000000 = 256TB address space)
      // Valid shape dimensions should be much smaller (typically < 1 billion)
      if (value > 0x100000000000ULL && value < 0x8000000000000000ULL) {
        std::string errorMsg = "reshape:: Shape input array at index ";
        errorMsg += std::to_string(i);
        errorMsg += " contains a value that looks like a pointer address: ";
        errorMsg += std::to_string(value);
        errorMsg += " (hex: 0x";
        char hexBuf[32];
        snprintf(hexBuf, sizeof(hexBuf), "%lx", static_cast<unsigned long>(value));
        errorMsg += hexBuf;
        errorMsg += "). Full shape array: [";
        for (size_t j = 0; j < reshapeArgs.size(); j++) {
          if (j > 0) errorMsg += ", ";
          errorMsg += std::to_string(reshapeArgs[j]);
        }
        errorMsg += "]. This indicates the shape array's data buffer contains pointer addresses ";
        errorMsg += "instead of actual shape values. Possible causes: ";
        errorMsg += "1) Use-after-free where a scalar buffer was deallocated and memory reused, ";
        errorMsg += "2) Concat operation received corrupted scalar inputs, ";
        errorMsg += "3) Race condition during shape calculation. ";
        errorMsg += "Shape input buffer address: 0x";
        snprintf(hexBuf, sizeof(hexBuf), "%lx", reinterpret_cast<unsigned long>(INPUT_VARIABLE(1)->buffer()));
        errorMsg += hexBuf;
        THROW_EXCEPTION(errorMsg.c_str());
      }
    }

    if (block.numI() > 0) {
      // Note here that the ordering for this case can not be negative.
      // Negative is used in the long array case to be used as a flag to
      // differentiate between a 99 or 102 shaped array and
      // the ordering. You can't have a -99 or -102 shaped array.
      char potentialOrdering = (char)I_ARG(0);
      if (!handleOptionalOrder(reshapeArgs, orderNew)) {
        THROW_EXCEPTION(
            "reshape:: Value passed in must be -99 or -102 for the ordering if "
            "an int array is present. -99 represents c ordering and -102 "
            "represents f ordering. This number is negative for the long array "
            "case to flag the difference between an ordering and a dimension "
            "being specified.");
      };

      orderNew = -potentialOrdering;
    }
  }

  // Handle scalar/length 1 case
  LongType* scalarResult = handleScalarAndLength1Case(x, reshapeArgs);
  if (scalarResult != nullptr) {
    return SHAPELIST(scalarResult);
  }

  LongType newShapeLen;
  int pos;
  bool newShapeEmpty;

  // Process reshape arguments (with ONNX "0 means copy from input" support)
  processReshapeArgs(x, reshapeArgs, shapeNew, newShapeLen, pos, newShapeEmpty);

  // Compute unknown dimension if needed
  computeUnknownDimension(x, shapeNew, pos, newShapeLen, newShapeEmpty);

  // Handle empty shape case
  LongType* emptyResult = handleEmptyShapeCase(x, shapeNew, newShapeEmpty);
  if (emptyResult != nullptr) {
    return SHAPELIST(emptyResult);
  }

  auto len = shape::prodLong(shapeNew.data(), shapeNew.size());
  auto xShapeInfo = inputShape->at(0);
  // Check if input has any zero dimensions (which makes it empty)
  bool xHasZeroDim = false;
  auto xRank = shape::rank(xShapeInfo);
  for (int i = 0; i < xRank; i++) {
    if (shape::sizeAt(xShapeInfo, static_cast<sd::LongType>(i)) == 0) {
      xHasZeroDim = true;
      break;
    }
  }
  bool xIsScalar = shape::isScalar(xShapeInfo);
  LongType xLen = shape::length(xShapeInfo);
  if(!xIsScalar && !xHasZeroDim) {
    REQUIRE_TRUE(xLen == len, 0,
                 "Reshape: lengths before and after reshape should match, but "
                 "got %lld vs %lld",
                 (long long)xLen, (long long)len);
  }

  auto xDtype = ArrayOptions::dataType(xShapeInfo);
  // If result should be empty, use emptyShapeInfoWithShape
  if (len == 0 || xHasZeroDim) {
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(xDtype, shapeNew));
  }

  // A reshape only aliases x's own buffer when every merged run of axes in the
  // target shape/order is contiguous in x's own strides -- the same no-copy
  // test reshape_no_copy.cpp uses via helpers::reshapeNoAlloc. x may itself be
  // a view (e.g. the output of permute/transpose installed as a zero-copy DSP
  // view): comparing only the requested order against shapeNew's
  // dimensionality (as a prior version of this function did for 'f' order)
  // ignores x's real strides and silently aliases memory in the wrong layout
  // whenever x is not actually packed in that order -- including the common
  // 'c'-order case over a non-contiguous x produced by an upstream view op.
  sd::LongType candidateLen = shape::shapeInfoLength(shapeNew.size());
  sd::LongType* candidateShapeInfo = new sd::LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
  candidateShapeInfo[0] = shapeNew.size();
  shape::setShape(candidateShapeInfo, shapeNew.data());
  shape::setOrder(candidateShapeInfo, orderNew);
  bool canAliasInput = helpers::reshapeNoAlloc(xShapeInfo, shapeNew, orderNew, candidateShapeInfo);
  if (canAliasInput) {
    // helpers::reshapeNoAlloc wrote the view's real strides (and dtype) into
    // candidateShapeInfo on success. Mark the input-0 copy-offset flag so the
    // array the plan allocates for this output keeps x's own buffer at x's
    // own offset -- the same flag reshape_no_copy.cpp sets on its no-copy path.
    ArrayOptions::resetFlags(candidateShapeInfo);
    ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
    ArrayOptions::setDataType(candidateShapeInfo, xDtype);
    auto* viewed = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
    delete[] candidateShapeInfo;
    return SHAPELIST(viewed);
  }
  delete[] candidateShapeInfo;
  // A string copy is dense 'c' storage (ADR 0198); the body fills it in orderNew's traversal.
  auto* outShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
      xDtype, DataTypeUtils::isS(xDtype) ? 'c' : orderNew, shapeNew);
  return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfoWithNeedsCopy(outShapeInfo)->primary());
}

}  // namespace ops
}  // namespace sd

#endif
