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
//  @author raver119@gmail.com
//

#include <system/common.h>
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_Where)

#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <helpers/ConstantShapeHelper.h>
#include <array/ArrayOptions.h>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {

// Number of non-zero condition elements, each compared with zero in the condition's own dtype
// (the helpers' and CUDA kernels' `cond != (C)0`). A dtype outside SD_COMMON_TYPES throws.
template <typename C>
static LongType countNonZeroCondition(NDArray* condition) {
 LongType count = 0;
 for (LongType linearIndex = 0; linearIndex < condition->lengthOf(); linearIndex++)
   if (condition->e<C>(linearIndex) != static_cast<C>(0)) count++;
 return count;
}

static LongType countTrueConditions(NDArray* condition) {
 BUILD_SINGLE_SELECTOR(condition->dataType(), return countNonZeroCondition, (condition), SD_COMMON_TYPES);
}

// The element-wise form writes every z element from the operands' right-aligned broadcast
// coordinates, so each operand must broadcast INTO z: no higher rank, and every dim equal to
// z's or 1.
static bool broadcastsInto(NDArray* operand, NDArray* z) {
 if (operand->rankOf() > z->rankOf()) return false;
 const LongType shift = z->rankOf() - operand->rankOf();
 for (LongType k = 0; k < operand->rankOf(); k++)
   if (operand->sizeAt(k) != 1 && operand->sizeAt(k) != z->sizeAt(k + shift)) return false;
 return true;
}

// The C index of an operand's element at output coordinates zCoords: right-aligned, a size-1 dimension reading 0.
static LongType broadcastIndex(NDArray* operand, const LongType* zCoords, int zRank, LongType* coords) {
 const int rank = operand->rankOf();
 const LongType* extents = shape::shapeOf(operand->shapeInfo());
 for (int k = 0; k < rank; k++) coords[k] = extents[k] == 1 ? 0 : zCoords[k + zRank - rank];
 return strings::cIndexOf(rank, extents, coords);
}

// Strings move element by element (helpers/StringMovement.h), as the numeric helpers move them. Element-wise, z's
// element takes x's or y's at its broadcast coordinates as the condition's element there is nonzero or zero;
// slice-wise (a rank-1 condition over x's first dimension), z's dim-0 slice r takes x's or y's as condition[r] is.
static void whereStrings(NDArray* condition, NDArray* x, NDArray* y, NDArray* z, bool slices) {
 const int zRank = z->rankOf();
 const LongType* zShape = shape::shapeOf(z->shapeInfo());
 const LongType count = z->lengthOf();
 std::vector<strings::SourceElement> map(static_cast<size_t>(count));
 LongType zCoords[SD_MAX_RANK];
 LongType coords[SD_MAX_RANK];
 NDArray::preparePrimaryUse({}, {condition});
 for (LongType o = 0; o < count; o++) {
   strings::cCoordsOf(o, zRank, zShape, zCoords);
   const LongType at = slices ? (zRank == 0 ? 0 : zCoords[0]) : broadcastIndex(condition, zCoords, zRank, coords);
   const bool takeX = condition->e<bool>(at);
   map[static_cast<size_t>(o)].source = takeX ? 0 : 1;
   map[static_cast<size_t>(o)].index = broadcastIndex(takeX ? x : y, zCoords, zRank, coords);
 }
 NDArray::registerPrimaryUse({}, {condition});
 strings::writeMapped("Where (strings)", std::vector<NDArray*>{x, y}, *z, map);
}

CUSTOM_OP_IMPL(Where, 1, 1, false, 0, 0) {
 auto condition = INPUT_VARIABLE(0);
 auto z = OUTPUT_VARIABLE(0);
 REQUIRE_TRUE(!condition->isS(), 0, "Where: a %s condition has no truth value; the condition must be numeric or BOOL",
              DataTypeUtils::asString(condition->dataType()).c_str());
 if (z->isEmpty()) return Status::OK;

 if (block.width() == 3) {
   auto x = INPUT_VARIABLE(1);
   auto y = INPUT_VARIABLE(2);

   // Check if x and y can be broadcast together (instead of requiring exact same shape)
   REQUIRE_TRUE(x->isSameShape(y) || ShapeUtils::areShapesBroadcastable(*x, *y), 0,
                "X and Y must have equal shapes or be broadcastable. X shape: %s, Y shape: %s",
                ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
   // The helpers copy x/y elements into z bit-for-bit: one dtype for all three (the Java op's
   // contract too). A conversion here would be a silent cast on CPU and a reinterpretation on CUDA.
   // String operands of different string dtypes are re-encoded into the output's (strings::writeMapped).
   const bool movesStrings = x->isS() || y->isS() || z->isS();
   REQUIRE_TRUE((x->dataType() == y->dataType() && x->dataType() == z->dataType()) ||
                    (x->isS() && y->isS() && z->isS()),
                0,
                "Where: X, Y and the output must share one data type, got X %s, Y %s, output %s",
                DataTypeUtils::asString(x->dataType()).c_str(), DataTypeUtils::asString(y->dataType()).c_str(),
                DataTypeUtils::asString(z->dataType()).c_str());

   // Case 1: All arrays have exact shape matching or are broadcastable (element-wise operation)
   if ((condition->isSameShape(x) && x->isSameShape(y)) ||
       (ShapeUtils::areShapesBroadcastable(*condition, *x) &&
        ShapeUtils::areShapesBroadcastable(*condition, *y) &&
        ShapeUtils::areShapesBroadcastable(*x, *y))) {
     REQUIRE_TRUE(broadcastsInto(condition, z) && broadcastsInto(x, z) && broadcastsInto(y, z), 0,
                  "Where: condition %s, X %s and Y %s must each broadcast into the output %s",
                  ShapeUtils::shapeAsString(condition).c_str(), ShapeUtils::shapeAsString(x).c_str(),
                  ShapeUtils::shapeAsString(y).c_str(), ShapeUtils::shapeAsString(z).c_str());
     if (movesStrings)
       whereStrings(condition, x, y, z, false);
     else
       helpers::_whereElementWise(block.launchContext(), *condition, *x, *y, *z);
   }
   // Case 2: TAD-mask operation (condition is 1D, selecting entire TADs)
   else if (condition->rankOf() == 1 && condition->lengthOf() == x->sizeAt(0)) {
     std::vector<LongType> axis({0});
     if (movesStrings)
       whereStrings(condition, x, y, z, true);
     else
       helpers::_whereTad(block.launchContext(), *condition, *x, *y, *z, axis);
   }
   // Case 3: Invalid shapes - provide detailed error message
   else {
     std::string condShape = ShapeUtils::shapeAsString(condition);
     std::string xShape = ShapeUtils::shapeAsString(x);
     std::string yShape = ShapeUtils::shapeAsString(y);

     REQUIRE_TRUE(false, 0,
                  "Where operation: Invalid shapes for broadcasting. "
                  "Condition shape: %s, X shape: %s, Y shape: %s. "
                  "Condition must either: (1) match X/Y shapes exactly, "
                  "(2) be broadcastable with X/Y shapes, or "
                  "(3) be 1D with length equal to first dimension of X/Y for TAD-mask operation.",
                  condShape.c_str(), xShape.c_str(), yShape.c_str());
   }
 } else {
   // in this case we return 2D matrix, which basically contains coordinates of true elements
   REQUIRE_TRUE(block.width() == 1, 0, "Where op takes either 1 or 3 operands, But got %d operands instead",
                block.width());
   auto output = OUTPUT_VARIABLE(0);

   if (z->isEmpty()) return Status::OK;

   helpers::_where(block.launchContext(), *condition, *output, block.workspace());
 }
 return Status::OK;
}

DECLARE_SHAPE_FN(Where) {
 if (block.width() == 3) {
   auto x = INPUT_VARIABLE(1);
   auto y = INPUT_VARIABLE(2);

   auto condition = INPUT_VARIABLE(0);

   // Calculate the broadcast result shape for x and y
   LongType* resultShapeInfo = nullptr;
   bool canBroadcast = ShapeUtils::evalBroadcastShapeInfo(*x, *y, true, resultShapeInfo, block.getWorkspace());

   if (canBroadcast && resultShapeInfo != nullptr) {
     // Element-wise form: z takes the broadcast of all three operands (a condition of higher rank
     // or with larger dims widens z), in the x/y dtype. A condition that does not broadcast
     // against x/y is the TAD-mask form, whose output is the x/y broadcast.
     if (ShapeUtils::areShapesBroadcastable(resultShapeInfo, condition->shapeInfo())) {
       LongType* fullShapeInfo = nullptr;
       if (ShapeUtils::evalBroadcastShapeInfo(resultShapeInfo, condition->shapeInfo(), true, fullShapeInfo,
                                              block.getWorkspace()) &&
           fullShapeInfo != nullptr)
         resultShapeInfo = ConstantShapeHelper::getInstance().castToDataType(fullShapeInfo, x->dataType());
     }
     return SHAPELIST(CONSTANT(resultShapeInfo));
   } else {
     // Fallback to x's shape if broadcasting fails (should have been caught in validation)
     auto inShape = inputShape->at(1);
     return SHAPELIST(CONSTANT(inShape));
   }
 } else {
   // output shape is the 2D tensor num_true x rankOf (inShape)
   auto condition = INPUT_VARIABLE(0);
   auto inShape = inputShape->at(0);

   REQUIRE_TRUE(!condition->isS(), 0, "Where: a %s condition has no truth value; the condition must be numeric or BOOL",
                DataTypeUtils::asString(condition->dataType()).c_str());
   // The condition is read on the host through the framework's coherence (no direct sync).
   NDArray::preparePrimaryUse({}, {condition});

   // Debug: print condition info
   sd_debug("Where shape function: condition shape=%s, dtype=%d, length=%lld\n",
            ShapeUtils::shapeAsString(condition).c_str(),
            static_cast<int>(condition->dataType()),
            condition->lengthOf());

   const LongType numOfTrue = countTrueConditions(condition);

   NDArray::registerPrimaryUse({}, {condition});

   sd_debug("Where shape function: found %lld true values out of %lld total\n", numOfTrue, condition->lengthOf());

   LongType * theNewShape;
   LongType conditionRank = shape::rank(inShape);

   if (numOfTrue == 0) {
     // For empty result, use emptyShapeInfoWithShape which properly sets up empty arrays
     std::vector<LongType> emptyShape = {0, conditionRank};
#if defined(HAS_LONG)
     theNewShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(INT64, emptyShape);
#else
     theNewShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(INT32, emptyShape);
#endif
   } else {
     // For non-empty result, create shape [numOfTrue, conditionRank]
     LongType* newShape;
     ALLOCATE(newShape, block.getWorkspace(), shape::shapeInfoLength(2), sd::LongType);
     newShape[0] = 2;  // rank
     newShape[1] = numOfTrue;  // rows (number of true elements)
     newShape[2] = conditionRank;  // cols (coordinates per true element)
     newShape[3] = conditionRank;  // stride for dim 0
     newShape[4] = 1;  // stride for dim 1
     newShape[5] = 0;  // offset
     newShape[6] = 1;  // ews
     newShape[7] = 99; // order 'c'
#if defined(HAS_LONG)
     ShapeUtils::updateStridesAndType(newShape, INT64, 'c');
#else
     ShapeUtils::updateStridesAndType(newShape, INT32, 'c');
#endif
     theNewShape = CONSTANT(newShape);
     RELEASE(newShape, block.getWorkspace());
   }

   return SHAPELIST(theNewShape);
 }
}

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only). In the 3-input
// form, x and y reach the output without being read as numbers, so a call with a non-FP8 condition whose x, y and
// output share one dtype is a bit-exact storage copy (mirroring select.cpp's selectFp8Legalization). The 1-input form
// and any FP8 condition read truth values (-0 is the nonzero byte 0x80), so they widen FP8 to FLOAT32.
static Fp8Legalization whereFp8Legalization(const std::vector<DataType>& inputTypes,
                                            const std::vector<DataType>& outputTypes,
                                            const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                            const std::vector<bool>& bArgs) {
 if (inputTypes.size() < 3) return Fp8Legalization::WIDEN_COMPUTE;
 const DataType condition = inputTypes[0];
 if (condition == DataType::FLOAT8 || condition == DataType::FLOAT8_E5M2) return Fp8Legalization::WIDEN_COMPUTE;
 const DataType value = inputTypes[1];
 if (inputTypes[2] != value) return Fp8Legalization::WIDEN_COMPUTE;
 for (DataType type : outputTypes)
   if (type != value) return Fp8Legalization::WIDEN_COMPUTE;
 return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(Where) {
 getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                         whereFp8Legalization);
 getOpDescriptor()
     ->setAllowedInputTypes(0, ANY)  // bool
     ->setAllowedInputTypes(1, ANY)
     ->setAllowedInputTypes(2, ANY)
     ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS});
 getOpDescriptor()->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                              OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
}
}  // namespace ops
}  // namespace sd

#endif