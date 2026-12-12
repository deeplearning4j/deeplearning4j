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
// dense → CSC sparse conversion op.
//
// Input:
//   [0] dense [rows, cols], floating dtype
// TArgs:
//   [0] threshold (default 0.0 — keep entries where |x| > threshold)
// Outputs:
//   [0] cscValues  [nnz],     same float dtype as input
//   [1] cscRowIdx  [nnz],     INT32
//   [2] cscColPtr  [cols+1],  INT32
//
// nnz is DATA-DEPENDENT: DECLARE_SHAPE_FN computes it via a coherence-managed
// reduction (reduce::CountNonZero or reduce::MatchCondition mode-7), never
// via a manual syncToHost + host loop.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dense_to_csc)

#include <ops/declarable/headers/sparse.h>
#include <ops/declarable/helpers/sparse_csc.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(dense_to_csc, 1, 3, false, 1, 0) {
  auto dense = INPUT_VARIABLE(0);

  REQUIRE_TRUE(dense->rankOf() == 2, 0,
               "dense_to_csc: input must be 2D (matrix), got rank %d", dense->rankOf());

  const double threshold = T_ARG(0);

  auto cscValues = OUTPUT_VARIABLE(0);
  auto cscRowIdx = OUTPUT_VARIABLE(1);
  auto cscColPtr = OUTPUT_VARIABLE(2);

  sd::ops::helpers::dense_to_csc(block.launchContext(), *dense, *cscValues, *cscRowIdx, *cscColPtr, threshold);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(dense_to_csc) {
  auto dense = INPUT_VARIABLE(0);

  REQUIRE_TRUE(dense->rankOf() == 2, 0,
               "dense_to_csc: input must be 2D (matrix), got rank %d", dense->rankOf());

  const double threshold = block.numT() > 0 ? T_ARG(0) : 0.0;

  const LongType cols = dense->sizeAt(1);

  // Count nnz via a coherence-managed reduction — reads current device data
  // without any manual syncToHost/syncToDevice (banned per policy).
  // For threshold==0: CountNonZero counts all non-zero entries.
  // For threshold>0:  MatchCondition mode=7 counts entries where |x|>threshold;
  //   extraParams layout expected by MatchCondition::op: [compare, eps, mode].
  LongType nnz = 0;
  NDArray* denseFp32 = nullptr;
#ifdef HAS_FLOAT8
  if (dense->dataType() == DataType::FLOAT8 || dense->dataType() == DataType::FLOAT8_E5M2) {
    denseFp32 = dense->cast(DataType::FLOAT32);
  }
#endif
  NDArray* countInput = denseFp32 != nullptr ? denseFp32 : dense;
  if (threshold == 0.0) {
    NDArray* cnt = countInput->reduceNumber(reduce::CountNonZero);
    nnz = cnt->e<LongType>(0);
    delete cnt;
  } else {
    ExtraArguments args({threshold, 0.0, 7.0});
    NDArray* cnt = countInput->reduceNumber(reduce::MatchCondition,
                                            args.argumentsAsT(countInput->dataType()));
    nnz = cnt->e<LongType>(0);
    delete cnt;
  }
  delete denseFp32;

  auto dtype   = dense->dataType();
  auto idxType = sd::DataType::INT32;

  auto valShape  = ConstantShapeHelper::getInstance().createShapeInfo(dtype,   'c', {nnz});
  auto rowShape  = ConstantShapeHelper::getInstance().createShapeInfo(idxType, 'c', {nnz});
  auto colPShape = ConstantShapeHelper::getInstance().createShapeInfo(idxType, 'c', {cols + 1});

  return SHAPELIST(valShape, rowShape, colPShape);
}

DECLARE_TYPES(dense_to_csc) {

  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes(2, {ALL_INTS});

  getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  // The shape function counts nnz from the dense operand's values: declared so the plan keys on them and a lane that
  // lowers the op sizes its outputs on the host before it launches (hostShapesDataDependentExtent).
  getOpDescriptor()->setShapeValueInputs({0});
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_dense_to_csc)
