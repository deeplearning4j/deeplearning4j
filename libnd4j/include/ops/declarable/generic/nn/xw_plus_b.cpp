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
//  xw_plus_b op. Created by GS <george@skymind.io> 31.01.2018
//  @author Oleg Semeniv <oleg.semeniv@gmail.com>
//
//  Fixed to handle higher-rank inputs (e.g., from ONNX Gemm with batched input)
//  and corrected bias addition to always use row vector broadcasting.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_xw_plus_b)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/matmul.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(xw_plus_b, 3, 1, false, 0, 0) {
  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  bool cTranspose = (block.getIArguments()->size() > 2 ? INT_ARG(2) == 1 : false);

  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto z = OUTPUT_VARIABLE(0);

  if (x->isEmpty() || w->isEmpty() || b->isEmpty()) return Status::OK;

  // Auto-cast to matching dtype if inputs differ (same as tensormmul behavior).
  NDArray* xCast = nullptr;
  NDArray* wCast = nullptr;
  NDArray* bCast = nullptr;
  if (x->dataType() != w->dataType()) {
    auto higherType = DataTypeUtils::pickPairwiseResultType(x->dataType(), w->dataType());
    if (x->dataType() != higherType) {
      xCast = x->cast(higherType);
      x = xCast;
    }
    if (w->dataType() != higherType) {
      wCast = w->cast(higherType);
      w = wCast;
    }
  }
  if (b->dataType() != x->dataType()) {
    bCast = b->cast(x->dataType());
    b = bCast;
  }

  // Handle higher rank inputs by reshaping to 2D for matmul
  // This supports inputs like [batch, 1, 1, hidden] from ONNX pooler operations
  NDArray* xEffective = nullptr;
  NDArray* wEffective = nullptr;
  NDArray* zEffective = nullptr;
  NDArray* bEffective = nullptr;

  bool deleteX = false;
  bool deleteW = false;
  bool deleteZ = false;
  bool deleteB = false;

  sd::LongType batchSize = 1;
  bool needsReshape = x->rankOf() > 2;

  if (needsReshape) {
    // Calculate the 2D shape: flatten all but last dimension
    for (int i = 0; i < x->rankOf() - 1; i++) {
      batchSize *= x->sizeAt(i);
    }
    sd::LongType inputLastDim = x->sizeAt(-1);
    sd::LongType outputLastDim = z->sizeAt(-1);

    // Reshape to 2D - create views (not copies) so matmul writes into the original buffer
    std::vector<sd::LongType> xShape2D = {batchSize, inputLastDim};
    std::vector<sd::LongType> zShape2D = {batchSize, outputLastDim};
    xEffective = x->reshape('c', xShape2D, false);
    zEffective = z->reshape('c', zShape2D, false);
    deleteX = true;
    deleteZ = true;
  } else {
    xEffective = x;
    zEffective = z;
  }

  // Apply transposes if needed. transpose() already returns an owned
  // NDArray view; wrapping that pointer in NDArray's pointer constructor
  // allocates a new array without copying its elements.
  if (aTranspose) {
    auto xTransposed = xEffective->transpose();
    if (deleteX) delete xEffective;
    xEffective = xTransposed;
    deleteX = true;
  }
  if (cTranspose) {
    auto zTransposed = zEffective->transpose();
    if (deleteZ) delete zEffective;
    zEffective = zTransposed;
    deleteZ = true;
  }

  // Handle weight transpose
  if (bTranspose) {
    wEffective = w->transpose();
    deleteW = true;
  } else {
    wEffective = w;
  }

  REQUIRE_TRUE(xEffective->rankOf() == 2, 0,
               "xw_plus_b: After reshaping, input x array should have rank equal 2, but got instead %i!",
               xEffective->rankOf());
  REQUIRE_TRUE(wEffective->rankOf() == 2, 0,
               "xw_plus_b: Input weights array should have rank equal 2, but got instead %i!",
               wEffective->rankOf());
  REQUIRE_TRUE(zEffective->rankOf() == 2, 0,
               "xw_plus_b: After reshaping, output array should have rank equal 2, but got instead %i!",
               zEffective->rankOf());

  // Perform matrix multiplication: z = x @ w
  // Use ops::matmul to leverage OneDNN platform helper for acceleration.
  // Transposes were ALREADY applied to xEffective/wEffective above (lines 84-103),
  // so matmul must see {0, 0} — passing the original flags would double-transpose.
  matmul mmulOp;
  mmulOp.execute({xEffective, wEffective}, {zEffective}, {}, {0, 0}, {});

  // Add bias - ALWAYS as a row vector since output is [batch, features]
  // The bias vector has shape [features] and should broadcast across the batch dimension
  // This is the standard behavior for ONNX Gemm: Y = X @ W + B where B broadcasts
  if (b->rankOf() == 1) {
    // A view, not a copy: the bias is only read. A copied length-1 bias went through host p(),
    // which under DSP CUDA-graph capture baked the capture-time bias into every replay.
    std::vector<sd::LongType> bShape2D = {1, b->lengthOf()};
    bEffective = b->reshape('c', bShape2D, false);
    deleteB = true;
  } else {
    bEffective = b;
  }

  if (zEffective->isMatrix()) {
    zEffective->addiRowVector(bEffective);
  } else {
    *zEffective += *bEffective;
  }

  // Cleanup heap-allocated arrays
  if (deleteB) delete bEffective;
  if (deleteW) delete wEffective;
  if (deleteX) delete xEffective;
  if (deleteZ) delete zEffective;
  delete xCast;
  delete wCast;
  delete bCast;

  return Status::OK;
}

DECLARE_SHAPE_FN(xw_plus_b) {
  auto xShape = inputShape->at(0);
  auto weights = INPUT_VARIABLE(1);
  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  bool cTranspose = (block.getIArguments()->size() > 2 ? INT_ARG(2) == 1 : false);

  const LongType* weightsShape = inputShape->at(1);
  auto outType = DataTypeUtils::pickPairwiseResultType(ArrayOptions::dataType(xShape),
                                                       ArrayOptions::dataType(weightsShape));

  // Handle higher rank inputs
  if (shape::rank(xShape) > 2) {
    sd::LongType batchSize = 1;
    for (int i = 0; i < shape::rank(xShape) - 1; i++) {
      batchSize *= shape::sizeAt(xShape, i);
    }
    sd::LongType lastDim = shape::sizeAt(xShape, shape::rank(xShape) - 1);

    std::vector<sd::LongType> x2dShape = {batchSize, lastDim};
    auto x2dShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', x2dShape);

    auto matmulOutput = ShapeUtils::matrixProductShape(x2dShapeInfo, const_cast<sd::LongType *>(weightsShape),
                                                       aTranspose, bTranspose,
                                                       outType, block.getWorkspace());

    std::vector<sd::LongType> outputShape;
    for (int i = 0; i < shape::rank(xShape) - 1; i++) {
      outputShape.push_back(shape::sizeAt(xShape, i));
    }
    outputShape.push_back(shape::sizeAt(matmulOutput, 1));

    auto finalShape = ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outputShape);
    return SHAPELIST(finalShape);
  } else {
    auto matmulOutput = ShapeUtils::matrixProductShape(xShape, const_cast<sd::LongType *>(weightsShape), aTranspose,
                                                      bTranspose,
                                                      outType, block.getWorkspace());
    std::vector<sd::LongType> outDims = cTranspose
        ? std::vector<sd::LongType>{shape::sizeAt(matmulOutput, 1), shape::sizeAt(matmulOutput, 0)}
        : std::vector<sd::LongType>{shape::sizeAt(matmulOutput, 0), shape::sizeAt(matmulOutput, 1)};
    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims);
    return SHAPELIST(outputShape);
  }
}

DECLARE_TYPES(xw_plus_b) {
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS});
}

CUSTOM_OP_IMPL(xw_plus_b_bp, 4, 3, false, 0, 0) {

  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  auto x = aTranspose ? INPUT_VARIABLE(0)->transpose() : INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(2);
  auto dLdz = INPUT_VARIABLE(3);

  if (x->isEmpty() || INPUT_VARIABLE(1)->isEmpty() || b->isEmpty() || dLdz->isEmpty()) return Status::OK;

  auto w = bTranspose ? INPUT_VARIABLE(1)->transpose() : INPUT_VARIABLE(1);

  REQUIRE_TRUE(x->rankOf() == 2, 0, "xw_plus_b BP: Input x array should have rank equal 2, but got instead %i!",
               x->rankOf());
  REQUIRE_TRUE(w->rankOf() == 2, 0, "xw_plus_b BP: Input weights array should have rank equal 2, but got instead %i!",
               w->rankOf());
  REQUIRE_TRUE(dLdz->rankOf() == 2, 0, "xw_plus_b BP: Output array should have rank equal 2, but got instead %i!",
               dLdz->rankOf());

  auto dLdx = aTranspose ? OUTPUT_VARIABLE(0)->transpose() : OUTPUT_VARIABLE(0);
  auto dLdb = OUTPUT_VARIABLE(2);

  auto dLdw = (bTranspose) ? OUTPUT_VARIABLE(1)->transpose() : OUTPUT_VARIABLE(1);

  // dLdb - reduceAlongDimension returns pointer
  std::vector<LongType> dims({0});
  auto* assign = dLdz->reduceAlongDimension(reduce::Sum, &dims);
  dLdb->assign(assign);
  delete assign;

  matmul_bp mmul_bp;
  mmul_bp.execute({x, w, dLdz}, std::vector<NDArray*>{dLdx, dLdw}, {}, {}, {});

  return Status::OK;
}

DECLARE_SHAPE_FN(xw_plus_b_bp) {
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)));
}

DECLARE_TYPES(xw_plus_b_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_BACKWARD | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS});
}
}  // namespace ops
}  // namespace sd

#endif
