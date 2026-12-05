//
// Created by agibsonccc on 8/30/24.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_reshape_no_copy)
#include <helpers/reshapeCopy.h>
#include <helpers/reshapeNoCopy.h>
#include <helpers/ReshapeOrder.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/shape.h>
#include <cstring>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(reshape_no_copy, -2, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(block.width() <= 2 &&
                   (block.width() == 1 ? block.numI() > 0 : block.numI() <= 1),
               0, "reshape_no_copy: invalid shape/order argument count");
  // The marker decode is the reshape family's one parse (helpers/ReshapeOrder.h), shared with LayoutContract's
  // RESHAPE_NO_COPY_MARKER source; its markers are these negated order chars.
  static_assert(RESHAPE_NO_COPY_C_ORDER_MARKER == -static_cast<LongType>('c') &&
                    RESHAPE_NO_COPY_F_ORDER_MARKER == -static_cast<LongType>('f'),
                "reshape_no_copy's order markers are the negated order chars helpers/ReshapeOrder.h decodes");
  const std::vector<LongType>& iArgs = *block.getIArguments();
  const char order = helpers::reshapeNoCopyTraversalOrder(static_cast<int>(block.width()), iArgs.data(),
                                                          static_cast<LongType>(iArgs.size()));
  REQUIRE_TRUE(order != 0, 0, "reshape_no_copy: invalid order marker");
  REQUIRE_TRUE(input->lengthOf() == output->lengthOf(), 0,
               "reshape_no_copy: input and output lengths must match");

  // Equal shapes do not make the reshape a no-op: only an output that is the input's own memory
  // (the view the shape function describes) is. A framework- or caller-allocated output of the
  // same shape must be written, or it keeps whatever it held.
  helpers::writeReshapedElements(input, output, order);
  return Status::OK;
}

DECLARE_SHAPE_FN(reshape_no_copy) {
  auto inShape = inputShape->at(0);
  if (ArrayOptions::dataType(inShape) == UNKNOWN) {
    THROW_EXCEPTION("Illegal data type set for reshape: UNKNOWN");
  }

  DataType dtype = ArrayOptions::dataType(inShape);
  char order = shape::order(inShape);  // Default to input order
  std::vector<sd::LongType> newShape;

  if (block.width() > 1) {
    REQUIRE_TRUE(block.width() == 2 && block.numI() <= 1, 0,
                 "reshape_no_copy: shape-tensor form accepts only an optional order marker");
    auto shapeArg = INPUT_VARIABLE(1);

    if (shapeArg == nullptr) {
      THROW_EXCEPTION("reshape_no_copy: Shape argument (input 1) is null");
    }
    if (shapeArg->isEmpty()) {
      THROW_EXCEPTION("reshape_no_copy: Shape argument (input 1) is empty - cannot determine target shape");
    }
    if (shapeArg->lengthOf() == 0) {
      THROW_EXCEPTION("reshape_no_copy: Shape argument (input 1) has length 0 - cannot determine target shape");
    }

    shapeArg->syncToHost();
    auto shapeBuffLong = shapeArg->getBufferAsVector<sd::LongType>();

    // Validate that we actually got shape values
    if (shapeBuffLong.empty()) {
      std::string errorMsg = "reshape_no_copy: Shape argument returned empty vector. ";
      errorMsg += "Shape arg rank: " + std::to_string(shapeArg->rankOf());
      errorMsg += ", length: " + std::to_string(shapeArg->lengthOf());
      errorMsg += ", isEmpty: " + std::to_string(shapeArg->isEmpty());
      THROW_EXCEPTION(errorMsg.c_str());
    }

    // Copy all elements from the shape array - order is passed separately via iArgs
    for (size_t i = 0; i < shapeBuffLong.size(); i++) {
      newShape.push_back(shapeBuffLong[i]);
    }

    // Handle order when shape is provided as input - order comes from iArgs, not from shape array
    if (block.numI() > 0) {
      auto orderArg = INT_ARG(0);
      if (orderArg == RESHAPE_NO_COPY_F_ORDER_MARKER) {
        order = 'f';
      } else if (orderArg == RESHAPE_NO_COPY_C_ORDER_MARKER) {
        order = 'c';
      } else {
        std::string errorMessage = "reshape_no_copy: the integer argument must be an order marker, ";
        errorMessage += std::to_string(RESHAPE_NO_COPY_C_ORDER_MARKER) + " ('c') or ";
        errorMessage += std::to_string(RESHAPE_NO_COPY_F_ORDER_MARKER) + " ('f'), got ";
        errorMessage += std::to_string(orderArg);
        THROW_EXCEPTION(errorMessage.c_str());
      }
    } else {
      // Default to 'c' order if not specified
      order = 'c';
    }
  } else {
    std::vector<sd::LongType> *iArgs = block.getIArguments();
    // Need at least 1 integer argument (the order marker) to proceed
    if (block.numI() == 0) {
      THROW_EXCEPTION("reshape_no_copy: No shape arguments provided. Need at least shape dimensions and order marker.");
    }
    // All but the last argument are shape dimensions; the last is the order marker
    if (block.numI() > 1) {
      for (size_t i = 0; i < block.numI() - 1; i++) {
        newShape.push_back(iArgs->at(i));
      }
    }
    // Any other last value is a dimension passed without the marker: reading it as the marker
    // would silently drop that dimension from the target shape.
    const sd::LongType marker = iArgs->at(iArgs->size() - 1);
    if (marker != RESHAPE_NO_COPY_F_ORDER_MARKER && marker != RESHAPE_NO_COPY_C_ORDER_MARKER) {
      std::string errorMessage = "reshape_no_copy: the last integer argument must be the order marker, ";
      errorMessage += std::to_string(RESHAPE_NO_COPY_C_ORDER_MARKER) + " ('c') or ";
      errorMessage += std::to_string(RESHAPE_NO_COPY_F_ORDER_MARKER) + " ('f'), after the target shape; got ";
      errorMessage += std::to_string(marker);
      THROW_EXCEPTION(errorMessage.c_str());
    }
    order = marker == RESHAPE_NO_COPY_F_ORDER_MARKER ? 'f' : 'c';
  }

  // Handle empty newShape (rank-0 / scalar output)
  // This is a VALID use case when:
  // 1. Input has exactly 1 element (reshape to scalar)
  // 2. Called from noOp() in reduce operations
  // It's INVALID when:
  // 1. Input has more than 1 element (cannot reshape to scalar without losing data)
  // 2. Shape argument was corrupted
  if (newShape.empty()) {
    sd::LongType inputLength = shape::length(inShape);
    if (inputLength <= 1) {
      // Valid: reshape single element or empty array to scalar
      // Create a rank-0 (scalar) shape info
      sd::LongType len = shape::shapeInfoLength(static_cast<sd::LongType>(0));  // rank 0
      // Zero-initialize to prevent uninitialized memory errors in DirectShapeTrie comparisons
      sd::LongType *newShapeInfo = new sd::LongType[len + SD_SHAPE_ALLOC_PADDING]();  // value-initialized to zero
      newShapeInfo[0] = 0;  // rank = 0
      shape::setOrder(newShapeInfo, order);
      ArrayOptions::resetFlags(newShapeInfo);
      ArrayOptions::setDataType(newShapeInfo, dtype);
      if (inputLength == 0 || shape::isEmptyConst(inShape)) {
        ArrayOptions::togglePropertyBit(newShapeInfo, ARRAY_EMPTY);
      } else {
        // Copy strides are not needed for scalars, but we need proper offset handling
        ArrayOptions::togglePropertyBit(newShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
      }

      auto newShape2 = ConstantShapeHelper::getInstance().createFromExisting(newShapeInfo);
      delete[] newShapeInfo;
      return SHAPELIST(CONSTANT(newShape2));
    } else {
      // Invalid: cannot reshape multi-element array to scalar
      std::string errorMsg = "reshape_no_copy: Target shape is empty (rank-0) but input has ";
      errorMsg += std::to_string(inputLength);
      errorMsg += " elements. Cannot reshape to scalar without losing data. ";
      errorMsg += "Input shape rank: " + std::to_string(shape::rank(inShape));
      errorMsg += ", block.width: " + std::to_string(block.width());
      errorMsg += ", block.numI: " + std::to_string(block.numI());
      THROW_EXCEPTION(errorMsg.c_str());
    }
  }

  // Handle -1 and 0 in shape specification.
  // ONNX semantics (default, allowzero=0): 0 means "copy from input dimension".
  // This matches the behavior of the regular reshape op (processReshapeArgs).
  sd::LongType negativeOneCount = 0;
  sd::LongType negativeOneIndex = -1;
  sd::LongType totalElements = shape::length(inShape);
  sd::LongType knownDimProduct = 1;
  sd::LongType inputRank = shape::rank(inShape);

  // ONNX Reshape's allowzero is bArg 0 (default false; the ONNX import passes the attribute). Clear: a 0 in the
  // target copies the input's extent at that position, and a 0 beyond the input's rank has no extent to copy, so it
  // stays a literal 0. Set: every 0 is a literal zero extent, and ONNX forbids a target holding both a 0 and a -1.
  // A literal zero extent is refused below for an input that has elements.
  const bool allowZero = block.numB() > 0 ? B_ARG(0) : false;
  bool hasZeroDim = false;
  const std::vector<sd::LongType> requestedShape = newShape;
  bool copiedZero = false;
  bool inferredDim = false;
  bool literalZero = false;
  for (size_t i = 0; i < newShape.size(); i++) {
    if (newShape[i] == -1) inferredDim = true;
    if (newShape[i] == 0) {
      if (allowZero) {
        literalZero = true;
        hasZeroDim = true;
      } else if (i < static_cast<size_t>(inputRank)) {
        sd::LongType inputDim = shape::shapeOf(inShape)[i];
        newShape[i] = inputDim;
        copiedZero = true;
        if (inputDim == 0) {
          hasZeroDim = true;
        }
      } else {
        // Beyond the input's rank: no extent to copy, so the 0 stays a literal zero extent.
        literalZero = true;
        hasZeroDim = true;
      }
    }
  }
  if (allowZero && literalZero && inferredDim) {
    THROW_EXCEPTION("reshape_no_copy: with allowZero a 0 is a literal zero extent, so the target cannot also hold a -1 (ONNX Reshape allowzero=1 forbids both)");
  }
  // A copy keeps the input's element count only if the copied shape does. For an input with no elements and a target
  // with no -1, a copy that leaves every extent positive names a shape of nonzero length, which no reshape of that
  // input produces (emptyShapeInfoWithShape below would mint an empty array claiming elements): those zeros are the
  // literal extents the caller wrote. INDArray.reshape(0, 5) of an empty [1, 0] array is [0, 5], never [1, 5]. Every
  // ONNX-valid call keeps its copy: its copied shape still holds a zero extent, or its -1 resolves to 0 below.
  if (copiedZero && !hasZeroDim && !inferredDim && totalElements == 0 && shape::isEmptyConst(inShape)) {
    newShape = requestedShape;
    hasZeroDim = true;
  }

  // Count -1s and calculate product of known non-zero dimensions.
  for (size_t i = 0; i < newShape.size(); i++) {
    if (newShape[i] == -1) {
      negativeOneCount++;
      negativeOneIndex = i;
    } else if (newShape[i] < 0) {
      std::string errorMessage = "Shape value is invalid: ";
      errorMessage += std::to_string(newShape[i]);
      errorMessage += " at index ";
      errorMessage += std::to_string(i);
      errorMessage += " in shape ";
      errorMessage += std::to_string(newShape.size());
      THROW_EXCEPTION(errorMessage.c_str());
    } else if (newShape[i] == 0) {
      hasZeroDim = true;
    } else {
      knownDimProduct *= newShape[i];
    }
  }
  
  // A zero extent names a shape with no element, which no reshape of an input that has elements produces: every
  // element would be dropped. Only a literal 0 gets here with elements (a copied 0 means the input has a zero extent).
  if (hasZeroDim && totalElements > 0) {
    std::string errorMessage = "reshape_no_copy: Cannot reshape array of ";
    errorMessage += std::to_string(totalElements);
    errorMessage += " elements into shape [";
    for (size_t i = 0; i < newShape.size(); i++) {
      if (i > 0) errorMessage += ", ";
      errorMessage += std::to_string(newShape[i]);
    }
    errorMessage += "]: a zero extent holds no element. Element counts must match.";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // Validate -1 usage
  if (negativeOneCount > 1) {
    THROW_EXCEPTION("Only one dimension can be -1 in reshape operation");
  }

  // Calculate the -1 dimension if present
  if (negativeOneCount == 1) {
    if (hasZeroDim) {
      // Has explicit zero dims — inferred dim should be 0
      newShape[negativeOneIndex] = 0;
    } else if (totalElements == 0 && shape::isEmptyConst(inShape)) {
      // Input is genuinely empty (ARRAY_EMPTY flag set) — inferred dim is 0
      newShape[negativeOneIndex] = 0;
      hasZeroDim = true;
    } else if (totalElements == 0) {
      // Input has unknown/unresolved shape (e.g. dynamic dims at import time).
      // Use 1 as a placeholder — the shape will be recomputed at execution time
      // when actual input dimensions are known.
      newShape[negativeOneIndex] = 1;
    } else if (totalElements % knownDimProduct != 0) {
      std::string errorMessage = "Cannot reshape array of size ";
      errorMessage += std::to_string(totalElements);
      errorMessage += " into shape with known dimensions product ";
      errorMessage += std::to_string(knownDimProduct);
      THROW_EXCEPTION(errorMessage.c_str());
    } else {
      newShape[negativeOneIndex] = totalElements / knownDimProduct;
    }
  }

  // Note: do NOT special-case scalar.reshape(1) or scalar.reshape(-1) to preserve rank-0.
  // The standard behavior (matching NumPy/PyTorch) is that reshape([1]) always produces
  // a rank-1 array with shape [1], even when the input is a rank-0 scalar.
  // The only valid way to get a rank-0 scalar output from reshape is to pass an empty
  // shape specification (handled in the newShape.empty() block above).

  // Validate that the target shape's total element count matches the input's element count.
  // This catches bugs where wrong dimensions are passed (e.g., from Java char-widening
  // or incorrect shape calculations), which would create a view with more elements than
  // the underlying buffer, causing heap corruption when ops read/write past the end.
  if (!hasZeroDim && totalElements > 0 && negativeOneCount == 0) {
    sd::LongType targetElements = 1;
    for (size_t i = 0; i < newShape.size(); i++) {
      targetElements *= newShape[i];
    }
    if (targetElements != totalElements) {
      std::string errorMessage = "reshape_no_copy: Cannot reshape array of ";
      errorMessage += std::to_string(totalElements);
      errorMessage += " elements into shape [";
      for (size_t i = 0; i < newShape.size(); i++) {
        if (i > 0) errorMessage += ", ";
        errorMessage += std::to_string(newShape[i]);
      }
      errorMessage += "] (";
      errorMessage += std::to_string(targetElements);
      errorMessage += " elements). Element counts must match.";
      THROW_EXCEPTION(errorMessage.c_str());
    }
  }

  if (shape::isEmptyConst(inShape) || hasZeroDim) {
    auto emptyShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, newShape);
    return SHAPELIST(CONSTANT(emptyShape));
  }

  sd::LongType len = shape::shapeInfoLength(newShape.size());
  // Zero-initialize to prevent uninitialized memory errors in DirectShapeTrie comparisons
  sd::LongType *newShapeInfo = new sd::LongType[len + SD_SHAPE_ALLOC_PADDING]();  // value-initialized to zero
  newShapeInfo[0] = newShape.size();
  shape::setShape(newShapeInfo, newShape.data());
  shape::setOrder(newShapeInfo, order);
  auto newShapeView = shape::shapeOf(newShapeInfo);

  for (size_t i = 0; i < newShape.size(); i++) {
    if (newShape[i] != newShapeView[i]) {
      std::string errorMessage;
      errorMessage += "Failed to set shape. ";
      errorMessage += "Shape ";
      errorMessage += std::to_string(i);
      errorMessage += ": ";
      errorMessage += std::to_string(newShape[i]);
      errorMessage += " != ";
      errorMessage += std::to_string(newShapeView[i]);
      THROW_EXCEPTION(errorMessage.c_str())
    }
  }

  bool reshapeNoAllocSuccess = helpers::reshapeNoAlloc(inShape, newShape, order, newShapeInfo);
  if (!reshapeNoAllocSuccess) {
    //we need new strides if we can't handle the copy
    // A string copy is dense 'c' storage (ADR 0198); writeReshapedElements fills it in `order`'s traversal.
    shape::updateStrides(newShapeInfo, DataTypeUtils::isS(dtype) ? 'c' : order, true);
    ArrayOptions::resetFlags(newShapeInfo);
    ArrayOptions::setDataType(newShapeInfo, dtype);
    //ensure we trigger a proper data copy
    ArrayOptions::togglePropertyBit(newShapeInfo, ARRAY_NEEDS_COPY);
  } else {
    //we set strides in the reshape alloc success already
    newShapeInfo[0] = newShape.size();
    shape::setShape(newShapeInfo, newShape.data());
    ArrayOptions::resetFlags(newShapeInfo);
    // we need this in order to preserve the offset of the original buffer when creating the output array
    ArrayOptions::togglePropertyBit(newShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
    ArrayOptions::setDataType(newShapeInfo, dtype);
  }


  auto newShape2 = ConstantShapeHelper::getInstance().createFromExisting(newShapeInfo);
  delete[] newShapeInfo;
  return SHAPELIST(CONSTANT(newShape2));
}

DECLARE_TYPES(reshape_no_copy) {

  getOpDescriptor()
      ->setAllowedInputTypes(sd::DataType::ANY)
      ->setAllowedOutputTypes(sd::DataType::ANY)
      ->setSameMode(true);
  // Same traits as reshape: when the result cannot alias, the op copies every
  // output element (DATA_MOVEMENT, FULLY_WRITING).
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE |
                               OP_TRAIT_DATA_DEPENDENT);
  // Input 0 contributes only shape/strides. Only the optional shape tensor is read.
  getOpDescriptor()->setShapeValueInputs({1});
}
}  // namespace ops
}  // namespace sd

#endif
