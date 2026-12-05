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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_squeeze)

#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/shape.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(squeeze, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> axis;

  if (block.numI() > 0)
    for (size_t e = 0; e < block.numI(); e++) {
      int _a = INT_ARG(e);
      if (_a < 0) _a += input->rankOf();

      axis.emplace_back(_a);
    }
  else if (block.width() > 1) {
    auto axisValues = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
    for (size_t e = 0; e < axisValues.size(); e++) {
      int _a = static_cast<int>(axisValues[e]);

      if (_a < 0) _a += input->rankOf();

      axis.emplace_back(_a);
    }
  }

  if (input->rankOf() == 0 || (input->rankOf() == 1 && input->lengthOf() == 1)) {
    output->assign(input);
    return Status::OK;
  }

  std::vector<LongType> shape;
  if (axis.size() == 0) {
    for (int d = 0; d < input->rankOf(); d++)
      if (input->sizeAt(d) > 1) shape.emplace_back(input->sizeAt(d));
  } else {
    for (int d = 0; d < input->rankOf(); d++) {
      if (input->sizeAt(d) == 1) {
        if (std::find(axis.begin(), axis.end(), d) == axis.end()) shape.emplace_back(input->sizeAt(d));
      } else
        shape.emplace_back(input->sizeAt(d));
    }
  }

  if (block.isInplace()) {
    output->reshapei(input->ordering(), shape);
  } else {
    // Fast path: if same buffer, this is just a view change - nothing to copy
    if (input->dataBuffer() == output->dataBuffer()) {
      return Status::OK;
    }

    const bool inputContiguous = shape::strideDescendingCAscendingF(input->shapeInfo());
    const bool outputContiguous = shape::strideDescendingCAscendingF(output->shapeInfo());
    if (input->isS() || output->isS()) {
      // String storage is an offset header plus payload, not lengthOf() fixed-width elements: assign's string copy
      // moves it (dropping unit axes keeps every element's C-order index, its string slot).
      output->assign(input);
    } else if (inputContiguous && outputContiguous && input->ordering() == output->ordering()) {
      output->dataBuffer()->copyBufferFrom(*input->dataBuffer(),
                                           output->lengthOf() * DataTypeUtils::sizeOfElement(output->dataType()), 0,
                                           input->offset());
    } else {
      auto tmp = input->reshape(input->ordering(), shape);
      output->assign(tmp);
      delete tmp;
    }
  }

  return Status::OK;
}

DECLARE_TYPES(squeeze) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_UNIT_AXIS_RESHAPE |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axis list) values when no iArgs are wired;
  // natural numInputs gating excludes it for the iArgs-only invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(squeeze) {
  auto shapeList = SHAPELIST();

  auto in = inputShape->at(0);
  auto rank = shape::rank(in);
  auto length = shape::length(in);
  if (rank == 0 || (rank == 1 && length == 1)) {
    shapeList->push_back(ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(in)));
    return shapeList;
  }

  std::vector<LongType> axis;

  if (block.numI() > 0)
    for (size_t e = 0; e < block.numI(); e++) {
      int _a = INT_ARG(e);
      if (_a < 0) _a += rank;

      axis.emplace_back(_a);
    }
  else if (block.width() > 1) {
    auto axisValues = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
    for (size_t e = 0; e < axisValues.size(); e++) {
      LongType _a = axisValues[e];

      if (_a < 0) _a += rank;

      axis.emplace_back(_a);
    }
  }

  auto order = shape::order(in);
  auto oldShape = shape::shapeOf(in);
  auto oldStrides = shape::stride(in);

  // Squeeze only drops (or trivially keeps) unit axes -- every surviving axis keeps
  // its own real stride from `in` unchanged, so collect strides in lockstep with
  // shape so the output can always be a real view of `in`, never a fresh dense
  // recomputation that discards in's actual (possibly non-contiguous) layout.
  std::vector<LongType> shape;
  std::vector<LongType> strides;
  if (axis.size() == 0) {
    for (LongType d = 0; d < rank; d++)
      if (oldShape[d] > 1) {
        shape.emplace_back(oldShape[d]);
        strides.emplace_back(oldStrides[d]);
      }
  } else {
    for (int d = 0; d < rank; d++) {
      if (oldShape[d] == 1) {
        if (std::find(axis.begin(), axis.end(), d) == axis.end()) {
          shape.emplace_back(oldShape[d]);
          strides.emplace_back(oldStrides[d]);
        }
      } else {
        shape.emplace_back(oldShape[d]);
        strides.emplace_back(oldStrides[d]);
      }
    }
  }

  if (shape.size() == 0) {
    shapeList->push_back(ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(in)));
    return shapeList;
  }

  if(shape::isEmptyConst(in)) {
    if(shape::rank(in) < 1) {
      shapeList->push_back(ConstantShapeHelper::getInstance().emptyShapeInfo(ArrayOptions::dataType(in)));
      return shapeList;
    }


    shapeList->push_back(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(in),shape));
    return shapeList;
  } else {
    // `in` may itself be a non-contiguous view (e.g. the output of permute/transpose
    // installed as a zero-copy DSP view). createShapeInfo(dtype, order, shape) builds
    // a brand-new DENSE shapeInfo from `shape` alone, discarding in's real per-axis
    // strides -- the same bug class fixed in reshape.cpp's DECLARE_SHAPE_FN. Build the
    // output shapeInfo from the real strides collected above instead, so a view
    // installed over it addresses the same elements `in` does.
    LongType candidateLen = shape::shapeInfoLength(static_cast<int>(shape.size()));
    LongType* candidateShapeInfo = new LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
    candidateShapeInfo[0] = shape.size();
    shape::setShape(candidateShapeInfo, shape.data());
    shape::setStride(candidateShapeInfo, strides.data());
    shape::setOrder(candidateShapeInfo, order);
    ArrayOptions::resetFlags(candidateShapeInfo);
    ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
    ArrayOptions::setDataType(candidateShapeInfo, ArrayOptions::dataType(in));
    auto newShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
    delete[] candidateShapeInfo;
    shapeList->push_back(newShape);
  }


  return shapeList;
}
}  // namespace ops
}  // namespace sd

#endif
