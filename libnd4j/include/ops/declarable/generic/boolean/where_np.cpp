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
//  @author Adam Gibson
//

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_where_np)

#include <helpers/DenseOutputShape.h>
#include <ops/declarable/headers/boolean.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/value_input_stage.h>
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {

static LongType whereNpTrueCount(NDArray& condition, LaunchContext* context) {
  if (condition.isEmpty()) return 0;
  NDArray count(DataType::INT64, context);
  condition.reduceNumber(reduce::CountNonZero, &count);
  return count.e<LongType>(0);
}

// Validate in shape inference as well: execution may short-circuit empty inputs after allocation.
static void validateWhereNpInputs(graph::Context& block) {
  REQUIRE_TRUE(block.width() == 1 || block.width() == 3, 0,
               "where_np: expected 1 or 3 inputs, got %i", block.width());
  auto condition = INPUT_VARIABLE(0);
  REQUIRE_TRUE(condition->dataType() == BOOL, 0, "where_np: condition must be BOOL");
  if (block.width() == 3) {
    auto x = INPUT_VARIABLE(1);
    auto y = INPUT_VARIABLE(2);
    if (condition->isSameShape(x)) {
      // This is replacement/gather, not an elementwise selection from y at the mask index.
      if (!y->isScalar() && y->lengthOf() < condition->lengthOf()) {
        const LongType matches = whereNpTrueCount(*condition, block.launchContext());
        REQUIRE_TRUE(y->lengthOf() >= matches, 0,
                     "where_np: replacement length %lld is smaller than true count %lld",
                     static_cast<long long>(y->lengthOf()), static_cast<long long>(matches));
      }
    } else {
      REQUIRE_TRUE(x->rankOf() > 0 && condition->lengthOf() == x->sizeAt(0), 0,
                   "where_np: row mask length must equal x dim0");
      REQUIRE_TRUE(x->isSameShape(y), 0, "where_np: row-mask x and y must have equal shapes");
    }
  }
}

CUSTOM_OP_IMPL(where_np, -1, 1, false, 0, 0) {
  validateWhereNpInputs(block);
  auto condition = INPUT_VARIABLE(0);
  if (block.width() == 3) {
    auto x = INPUT_VARIABLE(1);
    auto y = INPUT_VARIABLE(2);
    auto z = OUTPUT_VARIABLE(0);
    // String operands of different string dtypes are re-encoded into the output's (strings::writeMapped).
    REQUIRE_TRUE((z->dataType() == x->dataType() || (z->isS() && x->isS())) && z->isSameShape(x), 0,
                 "where_np: output must have x's shape and dtype");
    if (z->isEmpty()) return Status::OK;
    if (x->isS() || y->isS() || z->isS()) {
      // Strings move element by element (helpers/StringMovement.h), as helpers::whereNpSelect moves numbers. With a
      // condition of x's shape a false element keeps x's string and the k-th true one takes y's k-th (C order), or
      // y's only string when y is a scalar. With a row mask, row r keeps x's row where condition[r] holds and takes
      // y's otherwise.
      const LongType count = z->lengthOf();
      const bool rowMask = !condition->isSameShape(x);
      const LongType rowLength = rowMask ? count / x->sizeAt(0) : 1;
      std::vector<strings::SourceElement> map(static_cast<size_t>(count));
      LongType matches = 0;
      NDArray::preparePrimaryUse({}, {condition});
      for (LongType o = 0; o < count; ++o) {
        const bool flag = condition->e<bool>(rowMask ? o / rowLength : o);
        const bool takeY = rowMask ? !flag : flag;
        map[static_cast<size_t>(o)].source = takeY ? 1 : 0;
        map[static_cast<size_t>(o)].index = !takeY || rowMask ? o : (y->isScalar() ? 0 : matches++);
      }
      NDArray::registerPrimaryUse({}, {condition});
      strings::writeMapped("where_np (strings)", std::vector<NDArray*>{x, y}, *z, map);
      return Status::OK;
    }
    if (condition->isSameShape(x)) {
      if (y->isScalar())
        helpers::_whereNpScalarBroadcast(block.launchContext(), *condition, *x, *y, *z);
      else
        helpers::_whereNpGather(block.launchContext(), *condition, *x, *y, *z);
    } else {
      // Preserve the row/TAD contract: true selects x, false selects y.
      helpers::_whereNpRows(block.launchContext(), *condition, *x, *y, *z);
    }
  } else {
    // The coordinates are computed in INT64 (helpers::_whereNpCoordinates) and stored into each output in its own
    // type -- D_ARG(0) when the caller requests one, the shape function -- once, at the commit (convert-at-store). A
    // string type is not a coordinate type (string<->numeric is never converted).
    helpers::ValueInputStage stage(INT64, block.launchContext());
    std::vector<NDArray*> outputs;
    for (LongType axis = 0; axis < condition->rankOf(); ++axis) {
      auto output = OUTPUT_VARIABLE(axis);
      // ADR-0203 section 4: string<->numeric is the one ruled non-conversion class, refused with its one message.
      REQUIRE_TRUE(!output->isS(), 0,
                   "where_np: a coordinate output is %s but the op computes INT64: string and numeric types do not "
                   "convert",
                   DataTypeUtils::asString(output->dataType()).c_str());
      if (output->isEmpty()) return Status::OK;
      outputs.push_back(stage.output(output));
    }
    helpers::_whereNpCoordinates(block.launchContext(), *condition, outputs);
    stage.commit();
  }
  return Status::OK;
}

DECLARE_SHAPE_FN(where_np) {
  validateWhereNpInputs(block);
  if (block.width() == 3) return SHAPELIST(denseOutputShapeInfo(inputShape->at(1)));

  // The coordinate outputs take the requested D_ARG(0) type, INT64 by default (the body converts at the store).
  const DataType coordinateType = block.numD() > 0 ? D_ARG(0) : INT64;
  // ADR-0203 section 4: string<->numeric is the one ruled non-conversion class, refused with its one message.
  REQUIRE_TRUE(!DataTypeUtils::isS(coordinateType), 0,
               "where_np: a coordinate output is %s but the op computes INT64: string and numeric types do not convert",
               DataTypeUtils::asString(coordinateType).c_str());
  auto shapes = SHAPELIST();
  auto condition = INPUT_VARIABLE(0);
  const LongType numOfTrue = whereNpTrueCount(*condition, block.launchContext());
  if (numOfTrue) {
    for (LongType axis = 0; axis < condition->rankOf(); ++axis)
      shapes->push_back(ConstantShapeHelper::getInstance().vectorShapeInfo(numOfTrue, coordinateType));
  } else {
    // One coordinate output per condition axis here too: a graph wires that
    // many outputs before any mask value is known, and an output the shape
    // function does not declare is never populated. With no true element each
    // of them is empty. A rank-0 condition has no axis; it keeps one empty
    // result.
    const LongType outputs = condition->rankOf() > 0 ? condition->rankOf() : 1;
    for (LongType axis = 0; axis < outputs; ++axis)
      shapes->push_back(ConstantShapeHelper::getInstance().emptyShapeInfo(coordinateType));
  }
  return shapes;
}

samediff::EmptyHandling SD_BACKEND_OPS_CLASS(where_np)::emptyHandling() {
  // An empty replacement with an all-false mask still has to copy x to the output.
  return samediff::EmptyHandling::EMPTY_EXECUTE;
}

DECLARE_TYPES(where_np) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, BOOL)
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS})
      ->setSameMode(false);
  // OP_TRAIT_TERNARY_ELEMENTWISE matches where.cpp's own DECLARE_TYPES(Where) and
  // select.cpp's DECLARE_TYPES(select): it is the generic (never op-name-keyed) signal
  // the shared 3-input arity rule (OpTraitArity.h opTraitsAtArity, applied by the DSP plan
  // compilers and the KernelSpec RowGraph row calls) uses to drop
  // OP_TRAIT_DATA_DEPENDENT/OP_TRAIT_DYNAMIC_OUTPUT_SIZE for THIS instantiation only. where_np's
  // 3-input form (block.width()==3 above) has a shape function that reads only input SHAPES
  // (denseOutputShapeInfo(inputShape->at(1)) -- literally x's own shape), never input VALUES,
  // for both its scalarBroadcast/gather sub-case (condition same shape as x) and its row-mask
  // sub-case (condition length == x.dim0): only the 1-input coordinate form (the
  // condition->rankOf() per-axis outputs below) is genuinely data-dependent. Without this trait,
  // every where_np instantiation — including the fixed-shape 3-input form — carries
  // OP_TRAIT_DYNAMIC_OUTPUT_SIZE unconditionally (traits are static OpDescriptor metadata, not
  // per-instance), making NativeSlot::isCapturable()/isCompilerBackendEligible() reject it from
  // every compiled/replayed lane even though its output shape never varies at runtime.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_TERNARY_ELEMENTWISE);
}
}  // namespace ops
}  // namespace sd

#endif
