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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <flatbuffers/util.h>
#include <helpers/ShapeUtils.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <numeric>
#include <set>
#include <string>

namespace sd {

//////////////////////////////////////////////////////////////////////////

LongType* ShapeUtils::evalTransposeShapeInfo(NDArray& arr, memory::Workspace* workspace,
                                             const bool setContigStrides) {
  LongType rank = arr.rankOf();

  // note we do this because of stack allocation crashes
  //  if the stack is used a vector's data can cause crashes when it goes out of scope
  LongType* dims = new LongType[rank + SD_SHAPE_ALLOC_PADDING];
  for (LongType i = 0; i < rank; i++) {
    dims[i] = rank - 1 - i;
  }

  auto ret = evalPermShapeInfo(dims, rank, &arr, workspace, setContigStrides);
  delete[] dims;
  return ret;
}

// evaluate shape for array resulting from tensorDot operation, also evaluate shapes and dimensions permutations for
// transposition of two input arrays
std::vector<LongType> ShapeUtils::evalShapeForTensorDot( LongType* aShapeInfo,  LongType* bShapeInfo,
                                                         const std::vector<LongType> axesA,
                                                         const std::vector<LongType> axesB,
                                                         std::vector<LongType>& permutAt,
                                                         std::vector<LongType>& permutBt, std::vector<LongType>& shapeAt,
                                                         std::vector<LongType>& shapeBt) {
  LongType axeAsize = static_cast<LongType>(axesA.size());
  LongType axeBsize = static_cast<LongType>(axesB.size());

  LongType aRank = aShapeInfo[0];
  LongType bRank = bShapeInfo[0];

  if (axeAsize != axeBsize) {
    std::string errorMessage;
    errorMessage +=
        "ShapeUtils::evalShapeForTensorDot method: the numbers of a axes and b axes to make dot product along must "
        "have identical values !\n";
    errorMessage += "axesASize: ";
    errorMessage += std::to_string(axeAsize);
    errorMessage += ", axesBSize: ";
    errorMessage += std::to_string(axeBsize);
    errorMessage += "\n";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if (axeAsize > aRank || axeBsize > bRank) {
    std::string errorMessage;
    errorMessage +=
        "ShapeUtils::evalShapeForTensorDot method: the length of vector of a or b axes is larger than array rank !\n";
    errorMessage += "axesASize: ";
    errorMessage += std::to_string(axeAsize);
    errorMessage += ", axesBSize: ";
    errorMessage += std::to_string(axeBsize);
    errorMessage += "\n";
    errorMessage += "aRank: ";
    errorMessage += std::to_string(aRank);
    errorMessage += ", bRank: ";
    errorMessage += std::to_string(bRank);
    errorMessage += "\n";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // check whether axesA and axesB contain only unique numbers
  std::set<LongType> uniqueElems(axesA.begin(), axesA.end());
  if ((LongType)uniqueElems.size() != axeAsize) {
    THROW_EXCEPTION("ShapeUtils::evalShapeForTensorDot method: the vector of a axes contains duplicates !");
  }
  uniqueElems.clear();
  uniqueElems = std::set<LongType>(axesB.begin(), axesB.end());
  if ((LongType)uniqueElems.size() != axeBsize) {
    std::string errorMessage;
    errorMessage += "ShapeUtils::evalShapeForTensorDot method: the vector of b axes contains duplicates !\n";
    errorMessage += "axesBsize: ";
    errorMessage += std::to_string(axesB.size());
    errorMessage += " uniqueElems: ";
    errorMessage += std::to_string(uniqueElems.size());
    THROW_EXCEPTION(errorMessage.c_str());
  }
  std::vector<LongType> list_A, list_B;
  for (LongType i = 0; i < aRank; i++)
    if (std::find(axesA.begin(), axesA.end(), i) == axesA.end()) list_A.emplace_back(i);
  for (LongType i = 0; i < bRank; i++)
    if (std::find(axesB.begin(), axesB.end(), i) == axesB.end()) list_B.emplace_back(i);

  permutAt = list_A;
  permutAt.insert(permutAt.end(), axesA.begin(), axesA.end());
  permutBt = axesB;
  permutBt.insert(permutBt.end(), list_B.begin(), list_B.end());

  // if permute contains something like {0,1,2,..rank-1}, then there is no need to make permutation and we return empty
  // vector in this case
  LongType i1, i2;
  for (i1 = 0; i1 < aRank; ++i1)
    if (permutAt[i1] != i1) break;
  if (i1 == aRank) permutAt = {};
  for (i2 = 0; i2 < bRank; ++i2)
    if (permutBt[i2] != i2) break;
  if (i2 == bRank) permutBt = {};

  LongType n1 = 1;
  for (LongType ax : list_A) n1 *= aShapeInfo[ax + 1];
  LongType n2 = 1;
  for (LongType i = 0; i < axeAsize; i++) n2 *= aShapeInfo[axesA[i] + 1];
  shapeAt = {n1, n2};

  std::vector<LongType> oldShapeA;
  oldShapeA.resize(list_A.size());
  for (size_t i = 0; i < oldShapeA.size(); ++i) oldShapeA[i] = aShapeInfo[list_A[i] + 1];

  LongType n3 = 1;
  for (LongType i = 0; i < axeBsize; i++) n3 *= bShapeInfo[axesB[i] + 1];
  LongType n4 = 1;
  for (LongType ax : list_B) n4 *= bShapeInfo[ax + 1];
  shapeBt = {n3, n4};

  std::vector<LongType> oldShapeB;
  oldShapeB.resize(list_B.size());
  for (size_t i = 0; i < oldShapeB.size(); i++) oldShapeB[i] = bShapeInfo[list_B[i] + 1];

  std::vector<LongType> aPlusB(oldShapeA);
  aPlusB.insert(aPlusB.end(), oldShapeB.begin(), oldShapeB.end());

  return aPlusB;
}

//////////////////////////////////////////////////////////////////////////
std::vector<LongType> ShapeUtils::evalShapeForTensorDot(NDArray* a, NDArray* b,
                                                        const std::vector<LongType>& axesA,
                                                        const std::vector<LongType>& axesB,
                                                        std::vector<LongType>& permutAt,
                                                        std::vector<LongType>& permutBt, std::vector<LongType>& shapeAt,
                                                        std::vector<LongType>& shapeBt) {
  return evalShapeForTensorDot(a->shapeInfo(), b->shapeInfo(), axesA, axesB, permutAt, permutBt, shapeAt, shapeBt);
}

//////////////////////////////////////////////////////////////////////////
// evaluate output shape for reduce operation when input shape is empty
LongType* ShapeUtils::evalReduceShapeInfoEmpty(const char order, std::vector<LongType>* dimsToExclude,
                                               LongType* shapeInfo, const DataType dataType,
                                               const bool keepDims, memory::Workspace* workspace) {
  const LongType rank = shape::rank(shapeInfo);
  LongType* outShapeInfo = nullptr;

  // dimsToExclude->size() == 0 means "no axis argument was given at all" -> reduce
  // over ALL dimensions, exactly like the non-empty-input overload of
  // evalReduceShapeInfo() below (dimsToExclude->size() == 0 there also means
  // "reduce all" -> scalar/all-ones). This must NOT be confused with the ONNX/TF
  // "explicit empty axis TENSOR means noop_with_empty_axes passthrough" semantic:
  // only reduceMean.cpp and reduce_logsumexp.cpp still intercept that case inside
  // their own exec()/shape fn, early-returning a copy of the input before ever
  // calling evalReduceShapeInfo/evalReduceShapeInfoEmpty. The other declarable
  // reductions (reduce_sum.cpp, reduce_max.cpp, reduce_min.cpp, reduce_prod.cpp,
  // reduce_norm1.cpp, reduce_norm2.cpp) were migrated (D7) to reduce all
  // dimensions at the native level instead, matching the ONNX default; their TF
  // no-op case is now resolved at the import layer instead (TensorflowReduceOps.kt's
  // TFReduceSum/TFReduceMax/TFReduceMin/TFReduceProd emit sd.identity() directly).
  // This function is only ever reached with a genuinely empty dimsToExclude when
  // no axis was supplied at all (block.width() == 1, no iArgs), so it must agree
  // with the size()==rank case directly below -- both mean "reduce everything".
  if (dimsToExclude->size() == 0 || static_cast<sd::LongType>(dimsToExclude->size()) == rank) {  // return scalar or shape filled with unities

    if (!keepDims)
      outShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
    else
      outShapeInfo = ShapeBuilders::createShapeInfo(dataType, order, std::vector<LongType>(rank, 1), workspace);
  } else {
    shape::checkDimensions(rank, dimsToExclude);

    std::vector<LongType> outShape;

    if (keepDims) {
      outShape.assign(shapeInfo + 1, shapeInfo + 1 + rank);
      for (const auto dim : *dimsToExclude) {
        // Reducing a (possibly zero-extent) axis with keepDims always collapses
        // it to extent 1, exactly like NumPy/ONNX/TF. A zero-extent reduced axis
        // is NOT preserved as 0: the reduction still executes (writing the op's
        // identity value into the surviving slot), so the output axis is 1, not 0.
        outShape[dim] = 1;
      }
    } else {
      for (LongType i = 0, j = 0; i < rank; ++i) {
        if (j < static_cast<sd::LongType>(dimsToExclude->size()) && i == dimsToExclude->at(j))
          ++j;
        else
          outShape.emplace_back(shapeInfo[i + 1]);
      }
    }

    outShapeInfo = ShapeBuilders::createShapeInfo(dataType, order, outShape, workspace);
  }


  auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(outShapeInfo)->primary();
  delete[] outShapeInfo;
  return ret;
}

LongType* ShapeUtils::evalReduceShapeInfo(const char order, std::vector<LongType>* dimsToExclude,
                                          NDArray& arr, const bool keepDims, const bool supportOldShapes,
                                          memory::Workspace* workspace) {
  return const_cast<LongType*>(
      evalReduceShapeInfo(order, dimsToExclude, arr, arr.dataType(), keepDims, supportOldShapes, workspace));
}

//////////////////////////////////////////////////////////////////////////
// return new (shorter) sorted dimensions array without dimensions that are present in input vector
std::vector<LongType>* ShapeUtils::evalDimsToExclude(const LongType rank, const LongType dimsLen, const LongType* dimensions) {
  std::vector<LongType> * ret = new std::vector<LongType>();



  // Validate input parameters
  if (rank < 0) {
    THROW_EXCEPTION("ShapeUtils::evalDimsToExclude: rank cannot be negative");
  }

  // Handle scalar case (rank 0) - return empty vector since there are no dimensions to exclude
  if (rank == 0) {
    return ret;  // Return empty vector
  }
  if (dimsLen < 0) {
    THROW_EXCEPTION("ShapeUtils::evalDimsToExclude: dimsLen cannot be negative");
  }
  if (dimsLen > 0 && dimensions == nullptr) {
    THROW_EXCEPTION("ShapeUtils::evalDimsToExclude: dimensions array is null but dimsLen > 0");
  }

  // Check for -1 or SD_MAX_INT sentinel (means "reduce all dimensions") - return whole shape range
  // -1 is the standard sentinel, SD_MAX_INT (Integer.MAX_VALUE) is deprecated but still supported
  if (dimsLen == 0 || (dimsLen == 1 && (dimensions[0] == -1 || dimensions[0] == SD_MAX_INT))) {
    ret->resize(rank);
    std::iota(ret->begin(), ret->end(), 0);  // fill with 0, 1, ... rank-1
    return ret;
  } else {
    // Validate dimensions are within bounds
    for (LongType j = 0; j < dimsLen; j++) {
      LongType originalDim = dimensions[j];
      LongType dim = originalDim >= 0 ? originalDim : originalDim + rank;
      if (dim < 0 || dim >= rank) {
        std::string errorMessage = "ShapeUtils::evalDimsToExclude: dimension index is out of bounds - dimension[";
        errorMessage += std::to_string(j);
        errorMessage += "] = ";
        errorMessage += std::to_string(originalDim);
        errorMessage += " (normalized: ";
        errorMessage += std::to_string(dim);
        errorMessage += ") is invalid for rank ";
        errorMessage += std::to_string(rank);
        delete ret;
        THROW_EXCEPTION(errorMessage.c_str());
      }
    }

    bool isAbsent;
    for (LongType i = 0; i < rank; i++) {
      isAbsent = true;
      for (LongType j = 0; j < dimsLen; j++) {
        LongType dim = dimensions[j] >= 0 ? dimensions[j] : dimensions[j] + rank;
        if (i == dim) {
          isAbsent = false;
          break;
        }
      }
      if (isAbsent) ret->emplace_back(i);
    }
  }

  // Note: We keep the original behavior - if ret is empty, it means all dimensions
  // were excluded, which is a valid case that the caller (gather operation) should handle
  return ret;
}

//////////////////////////////////////////////////////////////////////////
// evaluate shape resulting from reduce operation
LongType* ShapeUtils::evalReduceShapeInfo(const char order, std::vector<LongType>* dimsToExclude, LongType* shapeInfo,
                                          const DataType dataType,
                                          const bool keepDims,
                                          const bool supportOldShapes,
                                          memory::Workspace* workspace) {
  if (ArrayOptions::arrayType(shapeInfo) == EMPTY) {
    return evalReduceShapeInfoEmpty(order, dimsToExclude, shapeInfo, dataType, keepDims, workspace);
  }
  LongType* newShapeInfo = nullptr;

  LongType rank = shape::rank(const_cast<LongType*>(shapeInfo));

  if (dimsToExclude->size() == 0) {  // return scalar or array with len=1 in this case
    if (keepDims && rank > 1) {
      newShapeInfo = new LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
      newShapeInfo[0] = rank;
      for (LongType i = 0; i < rank; ++i) newShapeInfo[i + 1] = 1;
      updateStridesAndType(newShapeInfo, shapeInfo, order);
      ArrayOptions::setDataType(newShapeInfo, dataType);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else if (supportOldShapes) {
      newShapeInfo = new LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      shape::shapeOldScalar(dataType, newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else {
      newShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    }
  }

  shape::checkDimensions(rank, dimsToExclude);

  LongType dimSize = dimsToExclude->size();

  if (keepDims) {
    newShapeInfo = new LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
    newShapeInfo[0] = rank;

    for (LongType i = 0; i < rank; ++i) {
      if (std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                             i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
        // Reducing a (possibly zero-extent) axis with keepDims always collapses it
        // to extent 1 -- see evalReduceShapeInfoEmpty() above for the full rationale.
        newShapeInfo[i + 1] = 1;
      else
        newShapeInfo[i + 1] = shapeInfo[i + 1];
    }
    updateStridesAndType(newShapeInfo, shapeInfo, order);
    // Set the requested output data type (don't inherit from input)
    ArrayOptions::setDataType(newShapeInfo, dataType);
    auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
    delete[] newShapeInfo;
    return ret;
  }

  LongType newRank = rank - dimSize;
  if (newRank == 0 ||
      (dimSize == 1 &&
       dimsToExclude->at(0) == INT_MAX || dimsToExclude->at(0) == -1)) {  // check whether given dimension is meant for the whole dimension

    if (supportOldShapes) {
      newShapeInfo = new LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      // Use the requested dataType, not the input's data type
      shape::shapeOldScalar(dataType, newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else {
      // Use the requested dataType, not the input's data type
      newShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    }
  }

  newShapeInfo = new LongType[shape::shapeInfoLength(newRank) + SD_SHAPE_ALLOC_PADDING];
  newShapeInfo[0] = newRank;  // set rank
  LongType j = 1;
  for (LongType i = 0; i < rank; ++i)
    if (!std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                            i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
      newShapeInfo[j++] = shapeInfo[i + 1];

  // ensure whether vector has proper shape for old shape type
  if (newRank == 1 && supportOldShapes) {
    LongType oldValue = newShapeInfo[1];
    delete[] newShapeInfo;
    newShapeInfo = new LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
    newShapeInfo[0] = 2;
    if (dimsToExclude->at(0) == 0) {
      newShapeInfo[1] = 1;
      newShapeInfo[2] = oldValue;
    } else {
      newShapeInfo[1] = oldValue;
      newShapeInfo[2] = 1;
    }
  }

  updateStridesAndType(newShapeInfo, shapeInfo, order);
  // Set the requested output data type (don't inherit from input)
  ArrayOptions::setDataType(newShapeInfo, dataType);

  auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
  delete[] newShapeInfo;
  return ret;
}


LongType* ShapeUtils::evalReduceShapeInfo(const char order, std::vector<LongType>* dimsToExclude, NDArray& arr,
                                          const DataType dataType, const bool keepDims,
                                          const bool supportOldShapes, memory::Workspace* workspace) {
  sd::LongType  *shapeInfo = arr.shapeInfo();
  if (ArrayOptions::arrayType(shapeInfo) == EMPTY)
    return evalReduceShapeInfoEmpty(order, dimsToExclude, shapeInfo, dataType, keepDims, workspace);

  LongType* newShapeInfo = nullptr;

  LongType rank = shape::rank(const_cast<LongType*>(shapeInfo));

  if (dimsToExclude->size() == 0) {  // return scalar or array with len=1 in this case
    if (keepDims && rank > 1) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
      newShapeInfo[0] = rank;
      for (LongType i = 0; i < rank; ++i) newShapeInfo[i + 1] = 1;
      updateStridesAndType(newShapeInfo, shapeInfo, order);
      ArrayOptions::setDataType(newShapeInfo, dataType);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else if (supportOldShapes) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      shape::shapeOldScalar(dataType, newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else {
      newShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    }
  }

  shape::checkDimensions(rank, dimsToExclude);
  LongType dimSize = dimsToExclude->size();

  if (keepDims) {
    newShapeInfo = new sd::LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
    newShapeInfo[0] = rank;

    for (LongType i = 0; i < rank; ++i) {
      if (std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                             i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
        // Preserve zero dimensions - reducing over an empty dimension should keep it empty
        newShapeInfo[i + 1] = shapeInfo[i + 1] == 0 ? 0 : 1;
      else
        newShapeInfo[i + 1] = shapeInfo[i + 1];
    }
    updateStridesAndType(newShapeInfo, shapeInfo, order);
    // Set the requested output data type (don't inherit from input)
    ArrayOptions::setDataType(newShapeInfo, dataType);
    auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
    delete[] newShapeInfo;
    return ret;
  }

  LongType newRank = rank - dimSize;
  if (newRank == 0 ||
      (dimSize == 1 &&
       dimsToExclude->at(0) == INT_MAX || dimsToExclude->at(0) == -1)) {  // check whether given dimension is meant for the whole dimension

    if (supportOldShapes) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      // Use the requested dataType, not the input's data type
      shape::shapeOldScalar(dataType, newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;

      return ret;
    } else {
      // Use the requested dataType, not the input's data type
      newShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;

      return ret;
    }
  }

  ALLOCATE(newShapeInfo, workspace, shape::shapeInfoLength(newRank), sd::LongType);
  newShapeInfo[0] = newRank;  // set rank
  LongType j = 1;
  for (LongType i = 0; i < rank; ++i)
    if (!std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                            i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
      newShapeInfo[j++] = shapeInfo[i + 1];

  // ensure whether vector has proper shape for old shape type
  if (newRank == 1 && supportOldShapes) {
    LongType oldValue = newShapeInfo[1];
    RELEASE(newShapeInfo, workspace);
    ALLOCATE(newShapeInfo, workspace, shape::shapeInfoLength(2), sd::LongType);  // set newRank = 2
    newShapeInfo[0] = 2;
    if (dimsToExclude->at(0) == 0) {
      newShapeInfo[1] = 1;
      newShapeInfo[2] = oldValue;
    } else {
      newShapeInfo[1] = oldValue;
      newShapeInfo[2] = 1;
    }
  }

  updateStridesAndType(newShapeInfo, shapeInfo, order);
  // Set the requested output data type (don't inherit from input)
  ArrayOptions::setDataType(newShapeInfo, dataType);

  auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
  RELEASE(newShapeInfo, workspace);
  return ret;


}
LongType* ShapeUtils::evalReduceShapeInfo(char order, std::vector<LongType>* dimsToExclude, LongType* shapeInfo, const bool keepDims,
                                          bool supportOldShapes, memory::Workspace* workspace) {


  sd::DataType dataType = ArrayOptions::dataType(shapeInfo);
  if (ArrayOptions::arrayType(shapeInfo) == EMPTY)
    return evalReduceShapeInfoEmpty(order, dimsToExclude, shapeInfo, dataType, keepDims, workspace);

  LongType* newShapeInfo = nullptr;

  LongType rank = shape::rank(const_cast<LongType*>(shapeInfo));

  if (dimsToExclude->size() == 0) {  // return scalar or array with len=1 in this case
    if (keepDims && rank > 1) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
      newShapeInfo[0] = rank;
      for (LongType i = 0; i < rank; ++i) newShapeInfo[i + 1] = 1;
      updateStridesAndType(newShapeInfo, shapeInfo, order);
      ArrayOptions::setDataType(newShapeInfo, dataType);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else if (supportOldShapes) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      shape::shapeOldScalar(dataType, newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else {
      newShapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    }
  }

  shape::checkDimensions(rank, dimsToExclude);

  LongType dimSize = dimsToExclude->size();

  if (keepDims) {
    newShapeInfo = new sd::LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
    newShapeInfo[0] = rank;

    for (LongType i = 0; i < rank; ++i) {
      if (std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                             i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
        newShapeInfo[i + 1] = 1;
      else
        newShapeInfo[i + 1] = shapeInfo[i + 1];
    }
    updateStridesAndType(newShapeInfo, shapeInfo, order);
    auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
    delete[] newShapeInfo;
    return ret;
  }

  LongType newRank = rank - dimSize;
  if (newRank == 0 ||
      (dimSize == 1 &&
       dimsToExclude->at(0) == INT_MAX || dimsToExclude->at(0) == -1)) {  // check whether given dimension is meant for the whole dimension

    if (supportOldShapes) {
      newShapeInfo = new sd::LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
      shape::shapeOldScalar(ArrayOptions::dataType(shapeInfo), newShapeInfo, 'c');
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    } else {

      newShapeInfo = ShapeBuilders::createScalarShapeInfo(ArrayOptions::dataType(shapeInfo), workspace);
      auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
      delete[] newShapeInfo;
      return ret;
    }
  }

  newShapeInfo = new sd::LongType[shape::shapeInfoLength(newRank) + SD_SHAPE_ALLOC_PADDING];
  newShapeInfo[0] = newRank;  // set rank
  LongType j = 1;
  for (LongType i = 0; i < rank; ++i)
    if (!std::binary_search(dimsToExclude->begin(), dimsToExclude->end(),
                            i))  // dimsToExclude is already sorted after shape::checkDimensions() has been applied
      newShapeInfo[j++] = shapeInfo[i + 1];

  // ensure whether vector has proper shape for old shape type
  if (newRank == 1 && supportOldShapes) {
    LongType oldValue = newShapeInfo[1];
    delete[] newShapeInfo;
    newShapeInfo = new sd::LongType[shape::shapeInfoLength(2) + SD_SHAPE_ALLOC_PADDING];
    newShapeInfo[0] = 2;
    if (dimsToExclude->at(0) == 0) {
      newShapeInfo[1] = 1;
      newShapeInfo[2] = oldValue;
    } else {
      newShapeInfo[1] = oldValue;
      newShapeInfo[2] = 1;
    }
  }

  updateStridesAndType(newShapeInfo, shapeInfo, order);

  auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
  delete[] newShapeInfo;
  return ret;
}


//////////////////////////////////////////////////////////////////////////
// evaluate shape for array which is result of repeat operation applied to arr
std::vector<LongType> ShapeUtils::evalRepeatShape(LongType axis, const std::vector<LongType>& repeats,
                                                  NDArray& arr) {
  if (axis < 0) axis += arr.rankOf();

  if (repeats.size() != 1 && static_cast<LongType>(repeats.size()) != arr.sizeAt(axis))
    THROW_EXCEPTION(
        "ShapeUtils::evalRepeatShape: size of repeats vector must be 1 or equal to dimension at given axis !");

  auto* shapeVec = arr.getShapeAsVector();
  std::vector<LongType> outShape = *shapeVec;
  delete shapeVec;

  if (repeats.size() == 1)
    outShape[axis] *= repeats[0];
  else
    outShape[axis] = std::accumulate(repeats.begin(), repeats.end(), LongType{0});

  return outShape;
}

//////////////////////////////////////////////////////////////////////////
// evaluate shapeInfo of permuted array
LongType* ShapeUtils::evalPermShapeInfo(LongType* dimensions, LongType rank, NDArray* arr,
                                        memory::Workspace* workspace, const bool setContigStrides) {
  if (rank != arr->rankOf())
    THROW_EXCEPTION("ShapeUtils::evalPermShapeInfo static method: wrong arguments: rank is not suitable!");

  auto shapeInfoLength = shape::shapeInfoLength(rank);

  // allocate memory for new array - shapeInfo
  LongType* shapeInfoNew = nullptr;
  ALLOCATE(shapeInfoNew, workspace, shapeInfoLength, sd::LongType);

  // copy arr _shapeInfo into new array
  memcpy(shapeInfoNew, arr->shapeInfo(), shape::shapeInfoByteLength(rank));

  // perform buffer permutation
  shape::doPermuteShapeInfo(shapeInfoNew, dimensions, rank);

  if (setContigStrides) {
    shape::updateStrides(shapeInfoNew, arr->ordering(), true);
  }


  shape::setOrder(shapeInfoNew, arr->ordering());
  ArrayOptions::setDataType(shapeInfoNew, arr->dataType());

  // Preserve ARRAY_EMPTY flag if input has it
  if (arr->isEmpty() && !shape::isEmpty(shapeInfoNew)) {
    ArrayOptions::togglePropertyBit(shapeInfoNew, ARRAY_EMPTY);
  }

  return shapeInfoNew;
}

//////////////////////////////////////////////////////////////////////////
bool ShapeUtils::copyVectorPart(std::vector<LongType>& target, std::vector<LongType>& source, LongType rank,
                                LongType offset) {
  if (static_cast<sd::LongType>(source.size()) < offset + rank) return false;

  for (LongType e = offset; e < offset + rank; e++) target.push_back(source[e]);

  return true;
}

//////////////////////////////////////////////////////////////////////////
// check whether 2 arrays have mutually broadcastable shapes
// shape comparison starts from the end
bool ShapeUtils::areShapesBroadcastable(NDArray& arr1, NDArray& arr2) {
  return areShapesBroadcastable(arr1.shapeInfo(), arr2.shapeInfo());
}

bool ShapeUtils::areShapesBroadcastable(const LongType* shapeInfo1, const LongType* shapeInfo2) {
  // Scalars can be broadcast with anything
  if (shape::isScalar(shapeInfo1) || shape::isScalar(shapeInfo2))
    return true;

  LongType minRank =
      shape::rank(shapeInfo1) < shape::rank(shapeInfo2) ? shape::rank(shapeInfo1) : shape::rank(shapeInfo2);

  for (LongType i = -1; i >= -minRank; --i)
    if (shape::sizeAt(shapeInfo1, i) != shape::sizeAt(shapeInfo2, i) && shape::sizeAt(shapeInfo1, i) != 1 &&
        shape::sizeAt(shapeInfo2, i) != 1)
      return false;

  return true;
}

bool ShapeUtils::areShapesBroadcastable(const std::vector<LongType>& shape1, const std::vector<LongType>& shape2) {
  const auto rank1 = shape1.size();
  const auto rank2 = shape2.size();

  // Scalars can be broadcast with anything
  if (rank1 == 0 || rank2 == 0)
    return true;

  const LongType minRank = rank1 < rank2 ? rank1 : rank2;

  for (LongType i = 1; i <= minRank; ++i)
    if (shape1[rank1 - i] != shape2[rank2 - i] && shape1[rank1 - i] != 1 && shape2[rank2 - i] != 1) return false;

  return true;
}

//////////////////////////////////////////////////////////////////////////
// check the possibility of broadcast operation, if true then return shapeInfo of resulting array
// if evalMinMax == false the array with larger rank has to be passed as first argument


bool ShapeUtils::evalBroadcastShapeInfo(NDArray& x, NDArray& y, const bool evalMinMax,
                                        LongType*& resultShapeInfo, memory::Workspace* workspace) {
  return evalBroadcastShapeInfo(x.shapeInfo(), y.shapeInfo(), evalMinMax, resultShapeInfo, workspace);
}



bool ShapeUtils::evalBroadcastShapeInfo( LongType* max,  LongType* min, const bool evalMinMax,
                                         LongType*& resultShapeInfo, memory::Workspace* workspace) {

  // Scalars can be broadcast with anything - result shape is the non-scalar
  if (shape::isScalar(max) || shape::isScalar(min)) {
    if (shape::isScalar(max) && shape::isScalar(min)) {
      // Both scalars - use max
      resultShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(max);
    } else if (shape::isScalar(max)) {
      // max is scalar, min is not - result is min's shape
      resultShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(min);
    } else {
      // min is scalar, max is not - result is max's shape
      resultShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(max);
    }
    return true;
  }
  // Handle empty arrays early - if either input has a dimension of size 0, result should be empty
  bool maxEmpty = shape::isEmptyConst(max);
  bool minEmpty = shape::isEmptyConst(min);

  if (shape::shapeEquals(max, min)) {
    const int len = shape::shapeInfoLength(shape::rank(max));
    auto tmpShapeInfo = new LongType[len + SD_SHAPE_ALLOC_PADDING];

    for (int i = 0; i < len; i++) {
      tmpShapeInfo[i] = max[i];
    }
    resultShapeInfo = (ConstantShapeHelper::getInstance().bufferForShapeInfo(tmpShapeInfo)->primary());
    delete[] tmpShapeInfo;
    return true;
  }

  // No shortcut for vectors of one length: equal shapes returned above, so the vectors of one rank and one length
  // that get here are a row [1, N] and a column [N, 1], which broadcast to [N, N], not to either operand's shape.

  // check whether broadcast operation is possible for input arrays
  if (!areShapesBroadcastable(max, min)) {
    std::string errorMessage;
    errorMessage += "ShapeUtils::evalBroadcastShapeInfo: shapes are not broadcastable!\n";
    errorMessage += "Shape 1: ";
    errorMessage += ShapeUtils::shapeAsString(max);
    errorMessage += "\nShape 2: ";
    errorMessage += ShapeUtils::shapeAsString(min);
    errorMessage += "\n";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  auto maxShapeInfo = max;
  auto minShapeInfo = min;
  if (evalMinMax && (shape::rank(max) < shape::rank(min))) {
    maxShapeInfo = min;
    minShapeInfo = max;
  }

  const auto maxRank = shape::rank(maxShapeInfo);
  const auto minRank = shape::rank(minShapeInfo);

  // evaluate shapeInfo for resulting array
  if (resultShapeInfo != nullptr)
    THROW_EXCEPTION(
        "std::runtime_error(ShapeUtils::evalBroadcastShapeInfo method: the input pointer on shapeInfo must be empty "
        "(=nullptr) !");

  LongType* tmpShapeInfo = nullptr;
  ALLOCATE(tmpShapeInfo, workspace, shape::shapeInfoLength(maxRank), sd::LongType);

  memcpy(tmpShapeInfo, maxShapeInfo, shape::shapeInfoByteLength(maxRank));

  // Handle dimension broadcasting - dimension size 0 should be preserved (empty arrays)
  // Compare dimensions from right to left (broadcasting semantics)
  for (LongType i = 0; i < minRank; ++i) {
    // Get dimensions from the end: -1 means last dim, -2 means second-to-last, etc.
    LongType maxDim = shape::sizeAt(maxShapeInfo, -1 - i);
    LongType minDim = shape::sizeAt(minShapeInfo, -1 - i);

    // Standard broadcasting rules: result is max of the two
    // Special case: 0 behaves specially for broadcasting
    // - 0 with 0 = 0 (both empty)
    // - 0 with 1 = 0 (empty dimension stays empty when broadcasting with singleton)
    // - 0 with N>1 = N (empty dimension broadcasts to N)
    if (maxDim == 0 && minDim == 0) {
      // Both are 0, result is 0
      tmpShapeInfo[1 + maxRank - 1 - i] = 0;
    } else if (maxDim == 0 && minDim == 1) {
      // maxDim is 0, minDim is 1: result is 0 (empty stays empty with singleton)
      tmpShapeInfo[1 + maxRank - 1 - i] = 0;
    } else if (minDim == 0 && maxDim == 1) {
      // minDim is 0, maxDim is 1: result is 0 (empty stays empty with singleton)
      tmpShapeInfo[1 + maxRank - 1 - i] = 0;
    } else if (maxDim == 0) {
      // maxDim is 0 (empty), minDim > 1: result is minDim (broadcast into empty)
      tmpShapeInfo[1 + maxRank - 1 - i] = minDim;
    } else if (minDim == 0) {
      // minDim is 0 (empty), maxDim > 1: result is maxDim (broadcast into empty)
      tmpShapeInfo[1 + maxRank - 1 - i] = maxDim;
    } else if (maxDim < minDim) {
      tmpShapeInfo[1 + maxRank - 1 - i] = minDim;
    } else if (minDim < maxDim) {
      // minDim broadcasts to maxDim
      tmpShapeInfo[1 + maxRank - 1 - i] = maxDim;
    }
  }

  updateStridesAndType(tmpShapeInfo, DataTypeUtils::pickPairwiseResultType(maxShapeInfo, minShapeInfo),
                       shape::order(maxShapeInfo));

  if (maxEmpty || minEmpty) {
    ArrayOptions::setPropertyBit(tmpShapeInfo, ARRAY_EMPTY);
    memset(shape::stride(tmpShapeInfo), 0, shape::rank(tmpShapeInfo) * sizeof(LongType));
  }

  resultShapeInfo = (ConstantShapeHelper::getInstance().bufferForShapeInfo(tmpShapeInfo)->primary());
  RELEASE(tmpShapeInfo, workspace);
  return true;
}

//////////////////////////////////////////////////////////////////////////
// evaluate shapeInfo for resulting array from tile operation
LongType* ShapeUtils::evalTileShapeInfo(NDArray& arr, const std::vector<LongType>& reps,
                                        memory::Workspace* workspace) {
  // check whether reps contains at least one zero (then throw exception) or whether all elements in reps are unities
  // (then simply reshape or do nothing)
  LongType repsSize = reps.size();
  LongType product = 1;
  for (const auto& item : reps) product *= item;
  if (product == 0) THROW_EXCEPTION("NDArray::tile method: one of the elements in reps array is zero !");

  LongType rankOld = arr.rankOf();
  LongType diff = rankOld - repsSize;

  // evaluate new shapeInfo
  LongType* newShapeInfo = nullptr;
  if (diff < 0) {
    ALLOCATE(newShapeInfo, workspace, shape::shapeInfoLength(repsSize), sd::LongType);
    newShapeInfo[0] = repsSize;  // set new rank
    for (LongType i = 1; i <= -diff; ++i)
      newShapeInfo[i] = 1;  // set unities to be new dimensions at left-hand side of newShapeInfo shape place
    memcpy(newShapeInfo + 1 - diff, arr.shapeInfo() + 1,
           rankOld * sizeof(LongType));  // copy old dimensions to the right-hand side of newShapeInfo shape place
    for (LongType i = 1; i <= repsSize; ++i)
      newShapeInfo[i] *= reps[i - 1];  // set new shape by multiplying old dimensions by corresponding numbers from reps
  } else {
    ALLOCATE(newShapeInfo, workspace, shape::shapeInfoLength(rankOld), sd::LongType);
    memcpy(newShapeInfo, arr.shapeInfo(),
           shape::shapeInfoByteLength(rankOld));  // copy all elements of _shapeInfo to newShapeInfo
    for (LongType i = 1; i <= repsSize; ++i)
      newShapeInfo[rankOld + 1 - i] *=
          reps[repsSize - i];  // set new shape by multiplying old dimensions by corresponding numbers from reps
  }
  shape::updateStrides(newShapeInfo, arr.ordering(), false);
  ArrayOptions::setDataType(newShapeInfo, arr.dataType());

  auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo)->primary();
  RELEASE(newShapeInfo, workspace);
  return ret;
}

std::vector<LongType> ShapeUtils::pullShapeFromShapeInfo(const LongType* shapeInfo) {
  std::vector<LongType> shape(shape::rank(shapeInfo));
  LongType shapeSize = shape.size();

  for (LongType e = 0; e < shapeSize; e++) shape[e] = shape::shapeOf(shapeInfo)[e];

  return shape;
}

std::string ShapeUtils::shapeAsString(NDArray* array) {
  // For scalars (rank 0), return "[]" which is the correct shape representation
  // Previously returned "[0]" which was confusing as it looks like a 1D array with 0 elements
  if (array->rankOf() == 0) return "[]";

  std::string result;

  result.append("[");
  for (LongType e = 0; e < array->rankOf(); e++) {
    result += flatbuffers::NumToString(array->sizeAt(e));
    if (e < array->rankOf() - 1) result.append(", ");
  }
  result.append("]");

  return result;
}

std::string ShapeUtils::shapeAsString(const std::vector<LongType>& shape) {
  std::string result;

  result.append("[");
  for (size_t e = 0; e < shape.size(); e++) {
    result += flatbuffers::NumToString(shape.at(e));
    if (e < shape.size() - 1) result.append(", ");
  }
  result.append("]");

  return result;
}

std::string ShapeUtils::shapeAsString(const LongType* shapeInfo) {
  if (shapeInfo == nullptr) THROW_EXCEPTION("ShapeUtils::shapeAsString method: input shapeInfo must not be nullptr !");

  if (shapeInfo[0] < 0 || shapeInfo[0] > SD_MAX_RANK) {
    THROW_EXCEPTION(
        "Shape info appears to be corrupt. Shape info[0] is less than 0 or greater than 32. Might have been "
        "deallocated.");
  }

  std::string result;

  result.append("[");
  for (LongType e = 0; e < shapeInfo[0]; e++) {
    result += flatbuffers::NumToString(shapeInfo[e + 1]);
    if (e < shapeInfo[0] - 1) result.append(", ");
  }
  result.append("]");

  return result;
}

std::string ShapeUtils::shapeInfoAsString(const LongType* shapeInfo) {
  if (!shapeInfo) THROW_EXCEPTION("ShapeUtils::shapeAsString method: input shapeInfo must not be nullptr !");

  std::string result;  // Stack allocation instead of heap

  LongType len = shape::shapeInfoLength(shapeInfo[0]);

  result.append("[");
  for (LongType e = 0; e < len; e++) {
    result.append(flatbuffers::NumToString(shapeInfo[e]));
    if (e < len - 1) result.append(", ");
  }
  result.append("]");

  return result;  // Return by value (move semantics will optimize)
}

std::string ShapeUtils::shapeAsString(const LongType rank, const LongType* shapeInfo) {
  if (!shapeInfo) THROW_EXCEPTION("ShapeUtils::shapeAsString method: input shapeInfo must not be nullptr !");

  std::string result;

  result.append("[");
  for (LongType e = 0; e < rank; e++) {
    result += flatbuffers::NumToString(shapeInfo[e]);
    if (e < rank - 1) result.append(", ");
  }
  result.append("]");

  return result;
}

//////////////////////////////////////////////////////////////////////////
std::vector<LongType> ShapeUtils::shapeAsVector(const LongType* shapeInfo) {
  if (!shapeInfo) THROW_EXCEPTION("ShapeUtils::shapeAsVector method: input shapeInfo must not be nullptr !");

  std::vector<LongType> vector(shapeInfo[0]);

  for (LongType e = 0; e < shapeInfo[0]; e++) vector[e] = shapeInfo[e + 1];

  return vector;
}

//////////////////////////////////////////////////////////////////////////
// evaluate shapeInfo for diagonal array which is made using input arr elements as diagonal
LongType* ShapeUtils::evalDiagShapeInfo(LongType* shapeInfoConst, memory::Workspace* workspace) {
  auto shapeInfo = const_cast<LongType*>(shapeInfoConst);

  const auto rank = shape::rank(shapeInfo);

  LongType* outputShapeInfo = nullptr;

  if (shape::isVector(shapeInfo) || shape::isScalar(shapeInfo)) {
    ALLOCATE(outputShapeInfo, workspace, shape::shapeInfoLength(2), sd::LongType);
    outputShapeInfo[0] = 2;
    outputShapeInfo[1] = outputShapeInfo[2] = shape::length(shapeInfo);
  } else {
    ALLOCATE(outputShapeInfo, workspace, shape::shapeInfoLength(2 * rank), sd::LongType);
    outputShapeInfo[0] = 2 * rank;
    for (LongType i = 1; i <= rank; ++i) outputShapeInfo[i] = outputShapeInfo[i + rank] = shapeInfo[i];
  }

  updateStridesAndType(outputShapeInfo, shapeInfo, shape::order(shapeInfo));
  auto nonConstShape = const_cast<LongType*>(outputShapeInfo);
  auto result = ConstantShapeHelper::getInstance().bufferForShapeInfo(nonConstShape);
  RELEASE(outputShapeInfo, workspace);
  return result->primary();
}

std::vector<LongType> ShapeUtils::evalBroadcastBackwardAxis(const LongType* operand, const LongType* result) {
  // rRank >= oRank always  !!
  const auto oRank = shape::rank(operand);
  const auto rRank = shape::rank(result);
  const auto diff = rRank - oRank;
  std::vector<LongType> axis;

  for (LongType i = 0; i < rRank; ++i)
    if (i < diff || shape::sizeAt(operand, i - diff) != shape::sizeAt(result, i)) axis.push_back(i);

  return axis;
}

////////////////////////////////////////////////////////////////////////////////
LongType* ShapeUtils::matrixProductShape(LongType* theFirstShape, LongType* theSecondShape,
                                         bool shouldTranspondFirst, bool shouldTranspondSecond, DataType dtype,
                                         memory::Workspace* workspace) {
  auto inA = theFirstShape;
  auto inB = theSecondShape;
  LongType* shape;
  ALLOCATE(shape, workspace, shape::shapeInfoLength(2), sd::LongType);

  LongType* tmpA = ShapeBuilders::copyShapeInfo(inA, true, workspace);
  LongType* tmpB = ShapeBuilders::copyShapeInfo(inB, true, workspace);

  if (shouldTranspondFirst) shape::transposeInplace(tmpA);

  if (shouldTranspondSecond) shape::transposeInplace(tmpB);

  if (shape::rank(tmpA) == 1 && shape::isMatrix(tmpB)) {
    // special case here
    shape[0] = 1;
    shape[1] = tmpB[2];
    auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'f', 2, shape, -1);

    RELEASE(shape, workspace);
    delete[] tmpA;
    delete[] tmpB;

    return newShape;
  } else if (shape::isScalar(tmpA) && shape::isScalar(tmpB)) {
    // just scalar vs scalar
    shape[0] = 1;
    shape[1] = 1;
  } else if (shape::isMatrix(tmpA) && shape::isVector(tmpB)) {
    // gemv case
    if (shape::rank(tmpB) == 2) {
      shape[0] = tmpA[1];
      shape[1] = tmpB[2];
    } else {
      // we have new 1D shape here
      LongType vecLen = tmpA[1];
      auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', 1, &vecLen, -1);

      RELEASE(shape, workspace);
      delete[] tmpA;
      delete[] tmpB;

      return newShape;
    }
  } else if ((shape::isMatrix(tmpA) && shape::isMatrix(tmpB)) || (shape::isVector(tmpA) && shape::isMatrix(tmpB)) ||
             (shape::isColumnVector(tmpA) && shape::isVector(tmpB))) {
    // gemm case
    shape[0] = tmpA[1];
    shape[1] = tmpB[2];
  } else if ((shape::isVector(tmpA) && shape::isScalar(tmpB)) || (shape::isScalar(tmpA) && shape::isVector(tmpB))) {
    // element-wise
    shape[0] = 1;
    shape[1] = (LongType)sd::math::sd_max(static_cast<LongType>(shape::length(tmpA)), static_cast<LongType>(shape::length(tmpB)));
  } else if (shape::isRowVector(tmpA) && shape::isRowVector(tmpB)) {
    // dot case
    shape[0] = 1;
    shape[1] = 1;
  } else if (shape::isRowVector(tmpA) && shape::isColumnVector(tmpB)) {
    // dot case
    shape[0] = 1;
    shape[1] = 1;
  }

  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'f', 2, shape, -1);

  RELEASE(shape, workspace);

  delete[] tmpA;
  delete[] tmpB;
  return newShape;
}

////////////////////////////////////////////////////////////////////////////////
std::vector<LongType> ShapeUtils::composeShapeUsingDimsAndIdx(const std::vector<LongType>& dimsAndIdx) {
  auto size = dimsAndIdx.size();
  if (size % 2 != 0)
    THROW_EXCEPTION("ShapeUtils::composeShapeUsingDimsAndIdx static method: the size of input vector must be even !");

  size /= 2;

  std::vector<LongType> shape(size);
  LongType index;

  for (LongType i = 0; i < static_cast<LongType>(size); ++i) {
    index = dimsAndIdx[i + size];
    if (index > static_cast<LongType>(size - 1))
      THROW_EXCEPTION("ShapeUtils::composeShapeUsingDimsAndIdx static method: input index is too large !");
    shape[index] = dimsAndIdx[i];
  }

  return shape;
}

////////////////////////////////////////////////////////////////////////////////
std::vector<LongType> ShapeUtils::evalShapeForMatmul(const LongType* xShapeInfo, const LongType* yShapeInfo,
                                                     const bool transX, const bool transY) {
  const auto xRank = xShapeInfo[0];
  const auto yRank = yShapeInfo[0];

  const LongType x0Dim = transX ? xShapeInfo[xRank] : xShapeInfo[xRank - 1];
  const LongType y0Dim = transY ? yShapeInfo[yRank] : yShapeInfo[yRank - 1];
  const LongType x1Dim = transX ? xShapeInfo[xRank - 1] : xShapeInfo[xRank];
  const LongType y1Dim = transY ? yShapeInfo[yRank - 1] : yShapeInfo[yRank];

  if (xRank == 1 && yRank == 1) {  // dot case, output is scalar
    if (xShapeInfo[1] != yShapeInfo[1]) {
      sd_printf(
          "ShapeUtils::evalShapeForMatmul method: since input arrays are vectors they must have the same length, but "
          "got x length = %i, y length = %i !",
          xShapeInfo[1], yShapeInfo[1]);
      THROW_EXCEPTION("");
    }
    return std::vector<LongType>({});
  }

  if (xRank == 1 && yRank == 2) {  // vector x matrix, i.e. [4] x [4,5] = [5], output is vector
    if (xShapeInfo[1] != y0Dim) {
      sd_printf(
          "ShapeUtils::evalShapeForMatmul method: input arrays have inconsistent shapes for vector-matrix product: x "
          "%s, y %s !",
          ShapeUtils::shapeAsString(xShapeInfo).c_str(), ShapeUtils::shapeAsString(yShapeInfo).c_str());
      THROW_EXCEPTION("");
    }
    return std::vector<LongType>({y1Dim});
  }

  if (xRank == 2 && yRank == 1) {  // matrix x vector , i.e. [4,5] x [5] = [4], output is vector
    if (x1Dim != yShapeInfo[1]) {
      sd_printf(
          "ShapeUtils::evalShapeForMatmul method: input arrays have inconsistent shapes for vector-matrix product: x "
          "%s, y %s !",
          ShapeUtils::shapeAsString(xShapeInfo).c_str(), ShapeUtils::shapeAsString(yShapeInfo).c_str());
      THROW_EXCEPTION("");
    }
    return std::vector<LongType>({x0Dim});
  }

  // rest cases - usual 2Dx2D or batched mmul
  // Handle rank mismatch when one input has singleton leading dimensions
  // This supports ONNX Gemm patterns like [1,1,1,768] x [768,768] -> [1,1,1,768]
  if (xRank != yRank) {
    // Check if higher-rank input has all singleton leading dims that can be squeezed
    const LongType* higherRankInfo = xRank > yRank ? xShapeInfo : yShapeInfo;
    const LongType* lowerRankInfo = xRank > yRank ? yShapeInfo : xShapeInfo;
    const auto higherRank = xRank > yRank ? xRank : yRank;
    const auto lowerRank = xRank > yRank ? yRank : xRank;
    const auto rankDiff = higherRank - lowerRank;

    // Handle ND x 2D case (ONNX broadcast semantics)
    // For x[batch..., M, K] @ y[K, N] -> [batch..., M, N]
    // For x[M, K] @ y[batch..., K, N] -> [batch..., M, N]
    if (lowerRank == 2) {
      // General ND x 2D matmul with batch dimensions preserved in output

      LongType outM, outN, xK, yK;

      if (xRank > yRank) {
        // x is higher rank [1,1,...,M,K], y is 2D [K,N]
        // Get M and K from x's last 2 dimensions
        const LongType xSecondLast = higherRankInfo[higherRank - 1];  // M (or K if transposed)
        const LongType xLast = higherRankInfo[higherRank];            // K (or M if transposed)
        // Get K and N from y
        const LongType yFirst = lowerRankInfo[1];   // K (or N if transposed)
        const LongType ySecond = lowerRankInfo[2];  // N (or K if transposed)

        if (transX) {
          outM = xLast;
          xK = xSecondLast;
        } else {
          outM = xSecondLast;
          xK = xLast;
        }

        if (transY) {
          yK = ySecond;
          outN = yFirst;
        } else {
          yK = yFirst;
          outN = ySecond;
        }
      } else {
        // y is higher rank [1,1,...,K,N], x is 2D [M,K]
        // Get M and K from x
        const LongType xFirst = lowerRankInfo[1];   // M (or K if transposed)
        const LongType xSecond = lowerRankInfo[2];  // K (or M if transposed)
        // Get K and N from y's last 2 dimensions
        const LongType ySecondLast = higherRankInfo[higherRank - 1];  // K (or N if transposed)
        const LongType yLast = higherRankInfo[higherRank];            // N (or K if transposed)

        if (transX) {
          outM = xSecond;
          xK = xFirst;
        } else {
          outM = xFirst;
          xK = xSecond;
        }

        if (transY) {
          yK = yLast;
          outN = ySecondLast;
        } else {
          yK = ySecondLast;
          outN = yLast;
        }
      }

      // Validate K dimensions match
      if (xK != yK) {
        std::string errorMessage;
        errorMessage += "ShapeUtils::evalShapeForMatmul static method: the dimensions of arrays are inconsistent: ";
        errorMessage += "xShape = " + shapeAsString(xShapeInfo) + ", ";
        errorMessage += "yShape = " + shapeAsString(yShapeInfo);
        errorMessage += " (xK=" + std::to_string(xK) + ", yK=" + std::to_string(yK) + ") ! \n";
        THROW_EXCEPTION(errorMessage.c_str());
      }

      std::vector<LongType> cShape;
      // Preserve ALL leading dimensions from the higher-rank input (not just singletons)
      // This implements ONNX MatMul broadcast semantics
      for (LongType i = 0; i < higherRank - 2; ++i) {
        cShape.push_back(higherRankInfo[i + 1]);
      }
      // Add the matrix dimensions [M, N]
      cShape.push_back(outM);
      cShape.push_back(outN);
      return cShape;
    } else {
      // Rank mismatch with non-2D lower rank - not supported
      sd_printf(
          "ShapeUtils::evalShapeForMatmul static method: for rank mismatch, one input must be 2D, but got xRank = %i and "
          "yRank = %i ! \n",
          xRank, yRank);
      THROW_EXCEPTION("");
    }
  }

  if (x1Dim != y0Dim) {
    std::string errorMessage;
    errorMessage += "ShapeUtils::evalShapeForMatmul static method: the dimensions of arrays are inconsistent: ";
    errorMessage += "xShape = " + shapeAsString(xShapeInfo) + ", ";
    errorMessage += "yShape = " + shapeAsString(yShapeInfo) + " ! \n";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  for (LongType i = 0; i < xRank - 2; ++i)
    if (xShapeInfo[i + 1] != yShapeInfo[i + 1]) {
      std::string errorMessage;
      errorMessage += "ShapeUtils::evalShapeForMatmul static method: the dimensions of arrays are inconsistent: ";
      errorMessage += "xShape = " + shapeAsString(xShapeInfo) + ", ";
      errorMessage += "yShape = " + shapeAsString(yShapeInfo) + " ! \n";
      THROW_EXCEPTION(errorMessage.c_str());
    }

  std::vector<LongType> cShape;
  for(int i = 0; i < xRank  - 2; i++) {
    cShape.push_back(shape::sizeAt(xShapeInfo, i));
  }
  cShape.push_back(x0Dim);
  cShape.push_back(y1Dim);

  return cShape;
}

////////////////////////////////////////////////////////////////////////////////
LongType ShapeUtils::getNumOfSubArrs(const LongType* shapeInfo, const std::vector<LongType>& dimsToExclude) {
  LongType numOfSubArrs = 1;

  if (static_cast<sd::LongType>(dimsToExclude.size()) == shape::rank(shapeInfo) ||
      dimsToExclude.size() == 0)  // means there is only one sub-array and it coincides with whole array
    return numOfSubArrs;

  for (const auto& dim : dimsToExclude) numOfSubArrs *= shapeInfo[dim + 1];

  return numOfSubArrs;
}

////////////////////////////////////////////////////////////////////////////////
void ShapeUtils::updateStridesAndType(LongType* dest, const LongType* source, const char order) {
  shape::updateStrides(dest, order, false);
  dest[2 * dest[0] + 1] = 0;  // zero extra
  ArrayOptions::copyDataType(dest, source);
}

////////////////////////////////////////////////////////////////////////////////
void ShapeUtils::updateStridesAndType(LongType* dest, const DataType dtype, const char order) {
  shape::updateStrides(dest, order, true);
  dest[2 * dest[0] + 1] = 0;  // zero extra flags before setDataType reads them
  ArrayOptions::setDataType(dest, dtype);
}

bool ShapeUtils::areShapesEqual(const LongType* shapeInfo, const std::vector<LongType>& shapeOnly) {
  LongType  rank = shape::rank(shapeInfo);
  if (rank != static_cast<sd::LongType>(shapeOnly.size())) {
    return false;
  }

  sd::LongType  *inputShapeOnly = shape::shapeOf(shapeInfo);
  for (LongType i = 0; i < rank; ++i) {
    if (inputShapeOnly[i] != shapeOnly[i]) {
      return false;
    }
  }

  return true;
}

////////////////////////////////////////////////////////////////////////////////
std::vector<LongType>* ShapeUtils::evalDimsForReduceOp(const LongType rank,
                                                       const std::vector<LongType>* dimsToExclude) {
  std::vector<LongType>* dims = evalDimsToExclude(rank, dimsToExclude->size(), dimsToExclude->data());
  std::vector<LongType>* output = new std::vector<LongType>(*dims);

  LongType dimsExcludeLen = static_cast<LongType>(dimsToExclude->size());
  for (LongType j = 0; j < dimsExcludeLen; j++) {
    LongType currElement = dimsToExclude->at(j);
    // Normalize negative dimensions to positive equivalents
    if (currElement < 0) {
      currElement += rank;
    }

    bool contains = false;
    for (size_t i = 0; i < output->size(); i++) {
      if (output->at(i) == currElement) {
        contains = true;
        break;
      }
    }

    bool elementValid = currElement >= 0 && currElement < rank;
    if (!contains && elementValid) {
      output->push_back(currElement);
    }
  }

  delete dims;
  return output;
}

////////////////////////////////////////////////////////////////////////////////
std::vector<LongType> ShapeUtils::readIntParams(NDArray* paramArray) {
    if (paramArray == nullptr || paramArray->isEmpty()) return {};
    // One host read of the array's LOGICAL elements, for every dtype: asVectorT syncs the host once, then reads each
    // element through its own shape and strides (e<LongType>, getOffset), so a stepped or offset view reads its own
    // elements, and an integer is cast directly (INT64 stays exact). Nothing is written, so no device sync follows:
    // a later device reader states its own coherence (prepareSpecialUse).
    return paramArray->asVectorT<LongType>();
}

////////////////////////////////////////////////////////////////////////////////
// The one host-side view-span contract (ShapeUtils.h). Every NDArray constructor and setShapeInfo
// over a DataBuffer, the DSP view-rebinding and alias checks and the Vulkan legacy wrapper check
// through here; kernelspec::stridedSpanOf takes its reach from stridedReach.
namespace {

constexpr LongType kSpanLongMax = std::numeric_limits<LongType>::max();
constexpr LongType kSpanLongMin = std::numeric_limits<LongType>::min();

// A descriptor no span can be computed for: null, a rank outside [0, SD_MAX_RANK], or a negative
// extent.
std::string layoutShapeRejection(const LongType* shapeInfo) {
  if (shapeInfo == nullptr) return "the view has no shapeInfo";
  const LongType rank = shape::rank(shapeInfo);
  if (rank < 0 || rank > SD_MAX_RANK)
    return "the view's rank " + std::to_string(rank) + " is outside [0, " + std::to_string(SD_MAX_RANK) + "]";
  const LongType* extents = shape::shapeOf(shapeInfo);
  for (LongType d = 0; d < rank; ++d) {
    if (extents[d] < 0)
      return "the view " + ShapeUtils::shapeAsString(shapeInfo) + " has the negative extent " +
             std::to_string(extents[d]) + " on axis " + std::to_string(d);
  }
  return std::string();
}

bool layoutAddressesNothing(const LongType* shapeInfo) {
  return shape::isEmptyConst(shapeInfo) || shape::length(shapeInfo) == 0;
}

std::string describeView(const LongType* shapeInfo) {
  return "view dtype " + DataTypeUtils::asString(ArrayOptions::dataType(shapeInfo)) + ", shapeInfo " +
         ShapeUtils::shapeInfoAsString(shapeInfo);
}

std::string describeReach(LongType offset, LongType low, LongType high) {
  return "element offset " + std::to_string(offset) + " + reach [" + std::to_string(low) + ", " +
         std::to_string(high) + "]";
}

// String storage (the string constructors in NDArray.hXX, NDArrayFactory::string_): an offset
// header of length + 1 LongType entries (ShapeUtils::stringBufferHeaderRequirements), then the
// payload. Every reader addresses it from the allocation base by C-order element index: buffer()
// ignores the offset for string dtypes, e<std::string>(i) reads header entries i and i + 1, and
// every writer (sd::strings::writeStrings) puts C-order element i in slot i. Slot i = C index i =
// memory position i (ADR 0198), so a string layout has offset 0 and the dense 'c' strides of its
// shape, flagged as a view or not. Any other offset or stride would be silently ignored by every
// read. 'f' strides -- dense or strided, owned or a view -- describe C-order element i at a memory
// position other than slot i (Java's getString maps an array's offset and strides to slots), so
// they are rejected too: no writer produces them. Extent-1 axes address nothing and their strides
// are not compared. On success headerBytes is the header's size.
std::string stringLayoutRejection(const LongType* shapeInfo, LongType offset, LongType& headerBytes) {
  headerBytes = 0;
  if (offset != 0)
    return "string view at element offset " + std::to_string(offset) +
           ": string storage is read from its allocation base, so a string layout has offset 0 (" +
           describeView(shapeInfo) + ")";
  const int rank = static_cast<int>(shape::rank(shapeInfo));
  const LongType* extents = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  const char order = shape::order(shapeInfo);
  if (order != 'c' && order != 'f')
    return "string view has order '" + std::string(1, order) + "', which has no dense string layout (" +
           describeView(shapeInfo) + ")";
  LongType dense = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (extents[d] > 1 && strides[d] != dense)
      return "string view has stride " + std::to_string(strides[d]) + " on axis " + std::to_string(d) +
             " where its dense 'c' layout has " + std::to_string(dense) +
             ": string slot i holds C-order element i, so a string layout has the dense 'c' strides of its shape; "
             "a permuted, strided or 'f'-ordered string array is a copy (" +
             describeView(shapeInfo) + ")";
    dense *= extents[d];
  }
  const LongType length = shape::length(shapeInfo);
  constexpr LongType kEntryBytes = static_cast<LongType>(sizeof(LongType));
  if (length > kSpanLongMax / kEntryBytes - 1)
    return "string view's offset header of " + std::to_string(length) +
           " + 1 entries overflows a 64-bit byte count (" + describeView(shapeInfo) + ")";
  headerBytes = (length + 1) * kEntryBytes;
  return std::string();
}

}  // namespace

bool ShapeUtils::stridedReach(int rank, const LongType* shape, const LongType* strides, LongType& low,
                              LongType& high) {
  low = 0;
  high = 0;
  for (int d = 0; d < rank; ++d) {
    const LongType steps = shape[d] - 1;
    const LongType stride = strides[d];
    if (steps <= 0 || stride == 0) continue;
    // Range test before the multiply (signed overflow is undefined). steps > 0, so the division
    // never divides kSpanLongMin by -1.
    if ((stride > 0 && stride > kSpanLongMax / steps) || (stride < 0 && stride < kSpanLongMin / steps)) {
      low = 0;
      high = 0;
      return false;
    }
    const LongType contribution = steps * stride;
    if (contribution < 0) {
      if (low < kSpanLongMin - contribution) {
        low = 0;
        high = 0;
        return false;
      }
      low += contribution;
    } else {
      if (high > kSpanLongMax - contribution) {
        low = 0;
        high = 0;
        return false;
      }
      high += contribution;
    }
  }
  return true;
}

std::string ShapeUtils::viewReachBytes(const LongType* shapeInfo, LongType offset, LongType& bytes) {
  bytes = 0;
  std::string rejection = layoutShapeRejection(shapeInfo);
  if (!rejection.empty() || layoutAddressesNothing(shapeInfo)) return rejection;
  if (DataTypeUtils::isS(ArrayOptions::dataType(shapeInfo)))
    return "a string layout's storage size is recorded in its offset header, not its strides "
           "(ShapeUtils::stringStorageBytes; " + describeView(shapeInfo) + ")";
  LongType low = 0;
  LongType high = 0;
  if (!stridedReach(static_cast<int>(shape::rank(shapeInfo)), shape::shapeOf(shapeInfo), shape::stride(shapeInfo),
                    low, high))
    return "the strided reach of the view overflows a 64-bit element offset (" + describeView(shapeInfo) + ")";
  // offset + low, evaluated only when it cannot overflow (low <= 0).
  if ((offset < 0 && low < kSpanLongMin - offset) || offset + low < 0)
    return describeReach(offset, low, high) + " starts before the buffer's first element (" +
           describeView(shapeInfo) + ")";
  if (offset > kSpanLongMax - high - 1)
    return describeReach(offset, low, high) + " overflows a 64-bit element index (" + describeView(shapeInfo) + ")";
  const LongType endElement = offset + high + 1;
  const LongType elementBytes = static_cast<LongType>(DataTypeUtils::sizeOf(ArrayOptions::dataType(shapeInfo)));
  if (elementBytes > 0 && endElement > kSpanLongMax / elementBytes)
    return describeReach(offset, low, high) + " overflows a 64-bit byte count (" + describeView(shapeInfo) + ")";
  bytes = endElement * elementBytes;
  return std::string();
}

std::string ShapeUtils::stringStorageBytes(const LongType* shapeInfo, LongType offset, const void* hostBase,
                                           LongType& bytes) {
  bytes = 0;
  std::string rejection = layoutShapeRejection(shapeInfo);
  if (!rejection.empty() || layoutAddressesNothing(shapeInfo)) return rejection;
  if (!DataTypeUtils::isS(ArrayOptions::dataType(shapeInfo)))
    return "stringStorageBytes takes string layouts only (" + describeView(shapeInfo) + ")";
  LongType headerBytes = 0;
  rejection = stringLayoutRejection(shapeInfo, offset, headerBytes);
  if (!rejection.empty()) return rejection;
  if (hostBase == nullptr)
    return "string storage given only as device memory: its payload size is recorded in the offset header, "
           "which the host cannot read here (" + describeView(shapeInfo) + ")";
  const LongType length = shape::length(shapeInfo);
  const LongType payloadEnd = static_cast<const LongType*>(hostBase)[length];
  if (payloadEnd < 0 || payloadEnd > kSpanLongMax - headerBytes)
    return "string offset header records the payload end " + std::to_string(payloadEnd) +
           ", which no buffer can hold after a " + std::to_string(headerBytes) + "-byte header (" +
           describeView(shapeInfo) + ")";
  bytes = headerBytes + payloadEnd;
  return std::string();
}

std::string ShapeUtils::viewSpanRejection(const LongType* shapeInfo, LongType offset, LongType bufferBytes) {
  std::string rejection = layoutShapeRejection(shapeInfo);
  if (!rejection.empty() || layoutAddressesNothing(shapeInfo)) return rejection;
  const DataType dtype = ArrayOptions::dataType(shapeInfo);
  if (DataTypeUtils::isS(dtype)) {
    // The payload ends the header records are data; the string constructors size the buffer to
    // header + payload when they write them (ctor16/17 read them through stringStorageBytes).
    LongType headerBytes = 0;
    rejection = stringLayoutRejection(shapeInfo, offset, headerBytes);
    if (!rejection.empty()) return rejection;
    if (headerBytes > bufferBytes)
      return "string offset header of " + std::to_string(headerBytes / static_cast<LongType>(sizeof(LongType))) +
             " entries needs " + std::to_string(headerBytes) + " bytes, past the " + std::to_string(bufferBytes) +
             " bytes the buffer holds (" + describeView(shapeInfo) + ")";
    return std::string();
  }
  const LongType elementBytes = static_cast<LongType>(DataTypeUtils::sizeOf(dtype));
  if (elementBytes <= 0)
    return "the view's dtype has no element size to bound its span with (" + describeView(shapeInfo) + ")";
  LongType reachBytes = 0;
  rejection = viewReachBytes(shapeInfo, offset, reachBytes);
  if (!rejection.empty()) return rejection + "; the buffer holds " + std::to_string(bufferBytes) + " bytes";
  if (reachBytes <= bufferBytes) return std::string();
  LongType low = 0;
  LongType high = 0;
  stridedReach(static_cast<int>(shape::rank(shapeInfo)), shape::shapeOf(shapeInfo), shape::stride(shapeInfo), low,
               high);
  return describeReach(offset, low, high) + " x " + std::to_string(elementBytes) + " B ends at byte " +
         std::to_string(reachBytes) + ", past the " + std::to_string(bufferBytes) + " bytes the buffer holds (" +
         describeView(shapeInfo) + ")";
}

////////////////////////////////////////////////////////////////////////////////

}  // namespace sd
