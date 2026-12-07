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
// @author raver119@gmail.com, created on 07.10.2017.
// @author GS <sgazeos@gmail.com>, modified
// @author Yurii Shyrma (iuriish@yahoo.com), fully rewritten
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_matmul)

#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/headers/blas.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(matmul, 2, 1, false, 0, -2) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);
  int iSize = (int)block.getIArguments()->size();
  int transX = iSize > 0 ? INT_ARG(0) : 0;
  int transY = iSize > 1 ? INT_ARG(1) : 0;
  const int transZ = iSize > 2 ? INT_ARG(2) : 0;
  const LongType arithmetic = iSize > 3 ? INT_ARG(3) : 0;
  REQUIRE_TRUE(arithmetic == 0 || arithmetic == 1, 0,
               "MATMUL OP: arithmetic must be 0 (legacy) or 1 (SERIAL_FMA)");
  // optional use alpha nad beta
  iSize = (int)block.getTArguments()->size();
  double alpha = iSize > 0 ? T_ARG(0) : 1.0;
  double beta = iSize > 1 ? T_ARG(1) : 0.0;
  // The shape function only lets z stay non-empty for an empty operand when M and N (and any
  // batch dims) are non-zero, i.e. the only zero dimension was the contracted K. The product
  // is then a sum of zero terms, so z = alpha * 0 + beta * z: zeros when beta is 0 (never
  // 0 * stale allocation), otherwise z scaled by beta.
  auto emptyContraction = [&]() {
    if (z->isEmpty()) return;
    if (beta == 0.0)
      z->nullify();
    else
      *z *= beta;
  };
  if (arithmetic == 0 && (x->isEmpty() || y->isEmpty())) {
    emptyContraction();
    return Status::OK;
  }

  if (transZ) {
    x = INPUT_VARIABLE(1);
    y = INPUT_VARIABLE(0);
    bool temp = transX;
    transX = !transY;
    transY = !temp;
  }

  if (arithmetic == 1) {
    REQUIRE_TRUE(x->rankOf() > 0 && y->rankOf() > 0, 0,
                 "MATMUL SERIAL_FMA: scalar operands are unsupported");
    const auto outputType = block.numD() > 0 ? D_ARG(0) : x->dataType();
    REQUIRE_TRUE(block.numD() <= 1 &&
                     helpers::matmulSerialStorageSupported(x->dataType(), y->dataType(), outputType) &&
                     z->dataType() == outputType &&
                     (block.numD() > 0 || x->dataType() == y->dataType()), 0,
                 "MATMUL SERIAL_FMA: expected matching storage or explicit FLOAT output with HALF/BFLOAT16/FLOAT inputs");
    const auto expected = ShapeUtils::evalShapeForMatmul(x->shapeInfo(), y->shapeInfo(), transX, transY);
    REQUIRE_TRUE(z->isSameShape(expected), 0, "MATMUL SERIAL_FMA: output shape mismatch");
    if (x->isEmpty() || y->isEmpty()) {
      // Same empty-K-only case as the legacy arithmetic path above.
      emptyContraction();
      return Status::OK;
    }
    REQUIRE_TRUE(x->getDataBuffer() != z->getDataBuffer() && y->getDataBuffer() != z->getDataBuffer(), 0,
                 "MATMUL SERIAL_FMA: output must not alias an input");
    // Preserve the logical strides instead of flattening batch/transposed axes.
    // TPU builds compile helpers/cpu/MmulHelper.cpp (their eager-execution
    // fallback layer reuses the CPU helper code), so matmulSerial is already
    // a linkable symbol there -- this was a stale decline, not a genuine
    // platform gap. Vulkan's own MmulHelper.cpp has no matmulSerial
    // implementation at all; that gap is real and stays declined here.
#if defined(SD_VULKAN)
    REQUIRE_TRUE(false, 0, "MATMUL SERIAL_FMA: no native recipe for this artifact");
#else
    MmulHelper::matmulSerial(block.launchContext(), x, y, z, transX, transY, alpha, beta);
#endif
    return Status::OK;
  }

  // Compute ranks AFTER potential transZ swap
  const int xRank = x->rankOf();
  const int yRank = y->rankOf();
  const int zRank = z->rankOf();

  const int xLastDim = transX ? -2 : -1;
  const int yLastDim = transY ? -2 : -1;
  const int xLastButOneDim = transX ? -1 : -2;
  const int yLastButOneDim = transY ? -1 : -2;

  // ******* input validation ******* //
  REQUIRE_TRUE(xRank > 0 && yRank > 0, 0,
               "MATMUL OP: input arrays must have rank bigger than 0 (should not be scalars), but got instead: x rank "
               "= %i, y rank = %i !",
               xRank, yRank);

  if (xRank == 1 && yRank == 1) {  // dot case, output is scalar (or vector with length = 1)
    REQUIRE_TRUE(x->lengthOf() == y->lengthOf(), 0,
                 "MATMUL OP: since input arrays are vectors they must have the same length, but got x length = %i, y "
                 "length = %i !",
                 x->lengthOf(), y->lengthOf());
  } else if (xRank == 1 && yRank == 2) {  // vector x matrix, i.e. [4] x [4,5] = [5], output is vector
    REQUIRE_TRUE(x->lengthOf() == y->sizeAt(yLastButOneDim), 0,
                 "MATMUL OP: input arrays have inconsistent shapes for vector-matrix product: x %s, y %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
  } else if (xRank == 2 && yRank == 1) {  // matrix x vector , i.e. [4,5] x [5] = [4], output is vector
    REQUIRE_TRUE(x->sizeAt(xLastDim) == y->lengthOf(), 0,
                 "MATMUL OP: input arrays have inconsistent shapes for matrix-vector product: x %s, y %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
  } else if (xRank != yRank) {  // ONNX MatMul broadcast, i.e. [2,3,4] x [4,5] = [2,3,5] or [3,4] x [2,4,5] = [2,3,5]
    NDArray* batched = xRank > yRank ? x : y;
    REQUIRE_TRUE((xRank == 2 || yRank == 2) && batched->rankOf() > 2 && zRank == batched->rankOf(), 0,
                 "MATMUL OP: inputs of different ranks need one 2D input and an output with the other input's rank, "
                 "but got instead: x rank = %i, y rank = %i, z rank = %i !",
                 xRank, yRank, zRank);
    REQUIRE_TRUE(x->sizeAt(xLastDim) == y->sizeAt(yLastButOneDim) && x->sizeAt(xLastButOneDim) == z->sizeAt(-2) &&
                 y->sizeAt(yLastDim) == z->sizeAt(-1),
                 0, "MATMUL OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                 ShapeUtils::shapeAsString(z).c_str());
    for (int i = 0; i < zRank - 2; ++i)
      REQUIRE_TRUE(batched->sizeAt(i) == z->sizeAt(i), 0,
                   "MATMUL OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
                   ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                   ShapeUtils::shapeAsString(z).c_str());
  } else {
    REQUIRE_TRUE(xRank == zRank, 0,
                 "MATMUL OP: input and output arrays must have the same rank, but got instead: x rank = %i, y rank = "
                 "%i, z rank = %i !",
                 xRank, yRank, zRank);
    REQUIRE_TRUE(x->sizeAt(xLastDim) == y->sizeAt(yLastButOneDim) && x->sizeAt(xLastButOneDim) == z->sizeAt(-2) &&
                 y->sizeAt(yLastDim) == z->sizeAt(-1),
                 0, "MATMUL OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                 ShapeUtils::shapeAsString(z).c_str());

    if (xRank > 2)  // outer dims must be the same
      for (int i = 0; i < xRank - 2; ++i)
    REQUIRE_TRUE(x->sizeAt(i) == y->sizeAt(i) && y->sizeAt(i) == z->sizeAt(i), 0,
                 "MATMUL OP: input/output arrays have inconsistent shapes for matrix product: x %s, y %s, z %s !",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                 ShapeUtils::shapeAsString(z).c_str());
  }
  // ******* end of input validation ******* //

  if (xRank > 2 && yRank == 2 && !transX) {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    // Zero-alloc fast path for CPU small-M 3D [1, M<=4, K] x 2D [K, N] FP32/FP16 decode:
    // avoids 2x NDArray::reshape() + ConstantShapeHelper lookups + heap allocs per matmul.
    if (xRank == 3 && zRank == 3 && x->sizeAt(0) == 1 && z->sizeAt(0) == 1 &&
        x->sizeAt(1) >= 1 && x->sizeAt(1) <= 4 &&
        ((x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32 && z->dataType() == DataType::FLOAT32) ||
         (x->sizeAt(1) == 1 && x->dataType() == DataType::HALF && y->dataType() == DataType::HALF &&
          (z->dataType() == DataType::HALF || z->dataType() == DataType::FLOAT32))) &&
        alpha == 1.0 && beta == 0.0) {
      MmulHelper::matmul(x, y, z, false, transY, 1.0, 0.0);
      return Status::OK;
    }
#endif
    // Every row of x meets the same y, so x's batch folds into the rows of one 2D product.
    // x and z must fold their rows in the same order, so both are reshaped in logical 'c'
    // order; reshape returns a view when the strides allow one and a copy otherwise.
    std::vector<LongType> xFoldedShape = {x->lengthOf() / x->sizeAt(-1), x->sizeAt(-1)};
    NDArray* xFolded = x->reshape('c', xFoldedShape, false);
    std::vector<LongType> zFoldedShape = {z->lengthOf() / z->sizeAt(-1), z->sizeAt(-1)};
    NDArray* zFolded = z->reshape('c', zFoldedShape, false);

    MmulHelper::matmul(xFolded, y, zFolded, transX, transY, alpha, beta);

    const bool zCopied = zFolded->getDataBuffer() != z->getDataBuffer();
    if (zCopied) {
      // z has no 'c' view of its folded rows, so the product went to a copy. Write it back
      // through a view of the copy in z's own shape, which keeps the row order.
      std::vector<LongType>* zShape = z->getShapeAsVector();
      NDArray* unfolded = zFolded->reshape('c', *zShape, false);
      delete zShape;
      z->assign(unfolded);
      delete unfolded;
    }
    // Copies are retired behind the stream that still reads them; views only drop their wrapper.
    if (xFolded->getDataBuffer() != x->getDataBuffer())
      MmulHelper::deleteTemporary(xFolded);
    else
      delete xFolded;
    if (zCopied)
      MmulHelper::deleteTemporary(zFolded);
    else
      delete zFolded;
    return Status::OK;
  }

  // A transposed batched x, or a batched y, keeps its shape: MmulHelper::matmul transposes
  // each operand by its own rank and mmulNxN pairs the 2D operand with every batch.
  MmulHelper::matmul(x, y, z, transX, transY, alpha, beta);

  return Status::OK;
}

DECLARE_SYN(mMul, matmul);

DECLARE_SYN(mmul, matmul);

DECLARE_SYN(gemm, matmul);

DECLARE_SYN(gemv, matmul);

DECLARE_SYN(dot, matmul);

//////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(matmul) {
  auto xShapeInfo = inputShape->at(0);
  auto yShapeInfo = inputShape->at(1);


  const int iSize = (int)block.getIArguments()->size();
  REQUIRE_TRUE(iSize < 4 || INT_ARG(3) == 0 || INT_ARG(3) == 1, 0,
               "MATMUL OP: invalid arithmetic contract");
  if (iSize > 3 && INT_ARG(3) == 1) {
    REQUIRE_TRUE(shape::rank(xShapeInfo) > 0 && shape::rank(yShapeInfo) > 0, 0,
                 "MATMUL SERIAL_FMA: scalar operands are unsupported");
    const auto dtype = ArrayOptions::dataType(xShapeInfo);
    const auto otherType = ArrayOptions::dataType(yShapeInfo);
    const auto outputType = block.numD() > 0 ? D_ARG(0) : dtype;
    REQUIRE_TRUE(block.numD() <= 1 && helpers::matmulSerialStorageSupported(dtype, otherType, outputType) &&
                     (block.numD() > 0 || dtype == otherType), 0,
                 "MATMUL SERIAL_FMA: expected matching storage or explicit FLOAT output with HALF/BFLOAT16/FLOAT inputs");
  }
  int transX = iSize > 0 ? INT_ARG(0) : 0;
  int transY = iSize > 1 ? INT_ARG(1) : 0;
  const int transZ = iSize > 2 ? INT_ARG(2) : 0;

  if (transZ) {
    xShapeInfo = inputShape->at(1);
    yShapeInfo = inputShape->at(0);
    bool temp = transX;
    transX = !transY;
    transY = !temp;
  }

  auto zShapeOnly = ShapeUtils::evalShapeForMatmul(xShapeInfo, yShapeInfo, transX, transY);

  auto dtypeX = ArrayOptions::dataType(xShapeInfo);
  auto dtypeY = ArrayOptions::dataType(yShapeInfo);

  auto xOrder = shape::order(xShapeInfo);
  auto yOrder = shape::order(yShapeInfo);
  auto zOrder = xOrder == 'c' && yOrder == 'c' ? 'c' : 'f';

  // The enum order put BFLOAT16 and every integer type above FLOAT32 and DOUBLE.
  auto dtypeZ = helpers::matmulOutputType(dtypeX, dtypeY);
  if (iSize > 3 && INT_ARG(3) == 1 && block.numD() > 0) dtypeZ = D_ARG(0);
  // An empty x or y only forces an empty OUTPUT when the empty dimension survives into the
  // result (M or N, or a batch dim). An empty contracted dimension (K) still produces a
  // fully-shaped, zero-filled output: the sum over zero terms is a well-defined 0, not an
  // empty array. Decide emptiness from zShapeOnly itself, not from the operands.
  bool zIsEmpty = false;
  for (const auto d : zShapeOnly) {
    if (d == 0) {
      zIsEmpty = true;
      break;
    }
  }
  if (zIsEmpty) {
    const auto emptyType = iSize > 3 && INT_ARG(3) == 1 ? dtypeZ : dtypeX;
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(emptyType, zShapeOnly));
  }

  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtypeZ, zOrder, zShapeOnly);
  return SHAPELIST(newShape);
}

//////////////////////////////////////////////////////////////////////
DECLARE_TYPES(matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS});
}

//////////////////////////////////////////////////////////////////////
// Shared adjoint-building blocks for matmul_bp and matmul_bp_bp: swapping an
// array's trailing two axes, folding every leading axis into rows for a
// batch-summed 2D product, releasing a derived temporary without
// double-freeing one that turned out to alias its source, writing a
// batch-summed product straight into a caller-owned output, and reading an
// array's own shape as a plain vector for a later reshape back to it.
namespace {
NDArray* matmulLastTwoSwapped(NDArray* array) {
  const int rank = array->rankOf();
  std::vector<LongType> permut(rank);
  for (int i = 0; i < rank - 2; ++i) permut[i] = i;
  permut[rank - 2] = rank - 1;
  permut[rank - 1] = rank - 2;
  NDArray* view = array->permute(permut, false, false);
  NDArray* materialized = view->dup('c');
  delete view;
  return materialized;
}

NDArray* matmulFoldRows(NDArray* array) {
  LongType rows = 1;
  for (int i = 0; i < array->rankOf() - 1; ++i) rows *= array->sizeAt(i);
  std::vector<LongType> folded = {rows, array->sizeAt(-1)};
  return array->reshape('c', folded, false);
}

void matmulReleaseDerived(NDArray* derived, NDArray* source) {
  if (derived == source) return;
  if (derived->getDataBuffer() != source->getDataBuffer())
    MmulHelper::deleteTemporary(derived);
  else
    delete derived;
}

void matmulBatchSummedGradient(NDArray* a, NDArray* b, NDArray* out, const bool transOut, const double alpha) {
  NDArray* aFlat = matmulFoldRows(a);
  NDArray* bFlat = matmulFoldRows(b);
  if (transOut)
    MmulHelper::matmul(bFlat, aFlat, out, true, false, alpha, 0.0);
  else
    MmulHelper::matmul(aFlat, bFlat, out, true, false, alpha, 0.0);
  matmulReleaseDerived(aFlat, a);
  matmulReleaseDerived(bFlat, b);
}

std::vector<LongType> matmulShapeVec(NDArray* array) {
  std::vector<LongType> shape(array->rankOf());
  for (int i = 0; i < array->rankOf(); ++i) shape[i] = array->sizeAt(i);
  return shape;
}
}  // namespace

//////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(matmul_bp, 3, 2, false, 0, -2) {
  REQUIRE_TRUE(block.getIArguments()->size() < 4 || INT_ARG(3) == 0, 0,
               "MATMUL_BP: SERIAL_FMA is an inference-only arithmetic contract");
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto eps = INPUT_VARIABLE(2);
  auto dldx = OUTPUT_VARIABLE(0);
  auto dldy = OUTPUT_VARIABLE(1);

  int iSize = (int)block.getIArguments()->size();
  int transX = iSize > 0 ? INT_ARG(0) : 0;
  int transY = iSize > 1 ? INT_ARG(1) : 0;
  const int transZ = iSize > 2 ? INT_ARG(2) : 0;

  // Optional alpha and beta mirror matmul's. The gradient of alpha * op(x) * op(y) + beta * z scales
  // by alpha and has no beta term, so beta never reaches the gradient products.
  iSize = (int)block.getTArguments()->size();
  double alpha = iSize > 0 ? T_ARG(0) : 1.0;

  /*
  In: x=[a,b], y=[b,c]
  tX  tY  tZ  x       y       z       dz          dLdx                                    dLdy
  F   F   F   [a,b]   [b,c]   [a,c]   [a,c]       [a,c]*[b,c]T = [a,b]        x*yT        [a,b]T*[a,c] = [b,c] xT*y T F
  F   [b,a]   [b,c]   [a,c]   [a,c]       ([a,c]*[b,c]T)T = [b,a]     (x*yT)T     [b,a]*[a,c] = [b,c]         x*y F   T
  F   [a,b]   [c,b]   [a,c]   [a,c]       ([a,c]*[c,b]) = [a,b]       x*y         [a,b]T*[a,c] = [b,c] ->T    xT*y T   T
  F   [b,a]   [c,b]   [a,c]   [a,c]       ([a,c]*[c,b])T = [b,a]      (x*y)T      [b,a]*[a,c] = [b,c]  ->T    x*y F   F
  T   [a,b]   [b,c]   [c,a]   [c,a]
  */
  // special case for scalar value
  if (eps->isScalar()) {
    if (x->isVector() && y->isVector()) {
      // A scalar product of two vectors is alpha * sum_k x_k * y_k whatever their orientations,
      // so each gradient is the other vector times alpha * eps, element by element.
      NDArray *dldxTemp = (*eps) * (*y);
      if (alpha != 1.0) *dldxTemp *= alpha;
      dldx->assign(dldxTemp);
      delete dldxTemp;
      NDArray *dldyTemp = (*eps) * (*x);
      if (alpha != 1.0) *dldyTemp *= alpha;
      dldy->assign(dldyTemp);
      delete dldyTemp;
    } else {
      dldx->assign(alpha);
      dldy->assign(alpha);
      
      // match the dimensions for reduction for matrix multiply: columns on first input, rows on second input
      // the dimensions should match the matching dimensions to compute proper gradients wrt each input
      // core gradient for each is sum(input) * eps as scalar
      std::vector<LongType> axesZero({0});
      NDArray *xSum = x->reduceAlongDimension(reduce::Sum, &axesZero);
      NDArray *xSumScaled = *xSum * (*eps);
      std::vector<sd::LongType> xSumShape = {xSumScaled->lengthOf(), 1};
      NDArray* xSumRow = xSumScaled->reshape(xSumScaled->ordering(), xSumShape);
      
      std::vector<LongType> axes({1});
      NDArray *ySum = y->reduceAlongDimension(reduce::Sum, &axes);
      NDArray *ySumScaled = *ySum * (*eps);
      std::vector<sd::LongType> ySumShape = {1, ySumScaled->lengthOf()};
      NDArray* ySumRow = ySumScaled->reshape(ySumScaled->ordering(), ySumShape);

      // execute proper multiplication: rows for first input, columns for second
      dldx->mulRowVector(ySumRow, dldx);
      dldy->muliColumnVector(xSumRow);

      // FIXED: Proper cleanup - delete each allocated array once, add missing cleanup
      delete xSumRow;
      delete xSumScaled;
      delete xSum;
      delete ySumRow;
      delete ySumScaled;
      delete ySum;
    }

    return Status::OK;
  }

  matmul op;
  // Forward: Z = op(X, transX) * op(Y, transY), optionally transposed by transZ
  // Backward: the correct general formulas that handle all 8 combinations of transX/transY/transZ:
  //   dL/dX = matmul(eps, Y, transZ, !transY, transX)
  //   dL/dY = matmul(X, eps, !transX, transZ, transY)
  // With inputs of different ranks the 2D input met every batch of the other input, so its
  // gradient sums over the batch. Each factor of that sum is materialized with its batch folded
  // into rows in the same 'c' order, and the sum is one flat^T * flat product.
  const int xRank = x->rankOf();
  const int yRank = y->rankOf();

  if (xRank == 2 && yRank > 2) {
    // dL/dop(x) = sum over batches of G * op(y)^T with G = transZ ? eps^T : eps; the batch
    // folds into the rows of G^T and op(y)^T.
    NDArray* gradT = transZ ? eps : matmulLastTwoSwapped(eps);
    NDArray* opYT = transY ? y : matmulLastTwoSwapped(y);
    matmulBatchSummedGradient(gradT, opYT, dldx, transX, alpha);
    matmulReleaseDerived(gradT, eps);
    matmulReleaseDerived(opYT, y);
  } else if (yRank == 1) {
    // y rank 1 forces eps rank 1 too (forward's [M,K]x[K]=[M] "matrix x vector" case; the
    // xRank==1&&yRank==1 case already returned above via the isScalar() branch, so x here is
    // never also rank 1). dL/dop(X) = outer(eps, y) is rank 2, but two rank-1 operands would
    // take matmul's dot-product case. Forward reads a rank-1 operand by its length alone
    // (ShapeUtils::evalShapeForMatmul ignores its transpose flag) and a rank-1 output has no
    // axes for transZ to swap, so neither transY nor transZ enters this gradient: eps as an
    // [M,1] column times y as a [1,K] row, transposed into dldx's layout when transX is set.
    std::vector<LongType> epsColShape = {eps->lengthOf(), 1};
    std::vector<LongType> yColShape = {y->lengthOf(), 1};
    NDArray* epsCol = eps->reshape('c', epsColShape, false);
    NDArray* yCol = y->reshape('c', yColShape, false);
    op.execute({epsCol, yCol}, {dldx}, {alpha, 0.0}, {0, 1, transX}, {});
    matmulReleaseDerived(epsCol, eps);
    matmulReleaseDerived(yCol, y);
  } else {
    op.execute({eps, y}, {dldx}, {alpha, 0.0}, {transZ, transY ? 0 : 1, transX}, {});
  }

  if (xRank > 2 && yRank == 2) {
    // dL/dop(y) = sum over batches of op(x)^T * G with G = transZ ? eps^T : eps; the batch
    // folds into the rows of op(x) and G.
    NDArray* opX = transX ? matmulLastTwoSwapped(x) : x;
    NDArray* grad = transZ ? matmulLastTwoSwapped(eps) : eps;
    matmulBatchSummedGradient(opX, grad, dldy, transY, alpha);
    matmulReleaseDerived(opX, x);
    matmulReleaseDerived(grad, eps);
  } else if (xRank == 1) {
    // Symmetric to the yRank==1 case above: x rank 1 forces eps rank 1 too (forward's
    // [K]x[K,N]=[N] "vector x matrix" case), and neither transX nor transZ enters
    // dL/dop(Y) = outer(x, eps): x as a [K,1] column times eps as a [1,N] row, transposed
    // into dldy's layout when transY is set.
    std::vector<LongType> xRowShape = {1, x->lengthOf()};
    std::vector<LongType> epsRowShape = {1, eps->lengthOf()};
    NDArray* xRow = x->reshape('c', xRowShape, false);
    NDArray* epsRow = eps->reshape('c', epsRowShape, false);
    op.execute({xRow, epsRow}, {dldy}, {alpha, 0.0}, {1, 0, transY}, {});
    matmulReleaseDerived(xRow, x);
    matmulReleaseDerived(epsRow, eps);
  } else {
    op.execute({x, eps}, {dldy}, {alpha, 0.0}, {transX ? 0 : 1, transZ, transY}, {});
  }

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(matmul_bp) {
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)));
}

//////////////////////////////////////////////////////////////////////
// matmul_bp_bp - second-order gradient of matmul_bp w.r.t. its own (x,y,eps)
// inputs, given upstream gradients on matmul_bp's own (dldx,dldy) outputs.
// matmul_bp's dldx depends only on (y,eps) and its dldy depends only on
// (x,eps) in every one of its branches (matmul is bilinear in x and y), so
// this op differentiates each branch's own formula independently, through
// the same preprocessing (axis swap, batch fold, or row/column reshape)
// that branch of matmul_bp itself applies, then recurses into matmul_bp on
// the resulting equal-rank operand pair to get both adjoints from one call,
// then undoes the preprocessing on the two results. eps is a true rank-0
// scalar only when x and y are both rank 1 (the only forward shape that
// collapses to rank 0; ShapeUtils::evalShapeForMatmul's 2D/batched paths
// always keep rank >= 1 even when a dimension is 1), and a non-empty rank-1
// array is always isVector()==true, so the "eps scalar but not both
// vectors" branch below is unreachable through the forward/backward
// contract. It is still implemented, mirroring matmul_bp's own defensive
// structure, so no branch matmul_bp has is left unhandled.
CUSTOM_OP_IMPL(matmul_bp_bp, 5, 3, false, 0, -2) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto eps = INPUT_VARIABLE(2);
  auto gradDldx = INPUT_VARIABLE(3);
  auto gradDldy = INPUT_VARIABLE(4);

  auto dX = OUTPUT_VARIABLE(0);
  auto dY = OUTPUT_VARIABLE(1);
  auto dEps = OUTPUT_VARIABLE(2);

  int iSize = (int)block.getIArguments()->size();
  int transX = iSize > 0 ? INT_ARG(0) : 0;
  int transY = iSize > 1 ? INT_ARG(1) : 0;
  int transZ = iSize > 2 ? INT_ARG(2) : 0;

  iSize = (int)block.getTArguments()->size();
  double alpha = iSize > 0 ? T_ARG(0) : 1.0;

  if (eps->isScalar()) {
    if (x->isVector() && y->isVector()) {
      // dldx=alpha*eps*y, dldy=alpha*eps*x (L = sum(gradDldx*dldx)+sum(gradDldy*dldy)):
      //   dX = alpha*eps*gradDldy, dY = alpha*eps*gradDldx,
      //   dEps = alpha*(sum(gradDldx*y) + sum(gradDldy*x)).
      NDArray *dXTemp = (*eps) * (*gradDldy);
      if (alpha != 1.0) *dXTemp *= alpha;
      dX->assign(dXTemp);
      delete dXTemp;

      NDArray *dYTemp = (*eps) * (*gradDldx);
      if (alpha != 1.0) *dYTemp *= alpha;
      dY->assign(dYTemp);
      delete dYTemp;

      NDArray *yGradDldx = (*y) * (*gradDldx);
      NDArray *sum1 = yGradDldx->reduceNumber(reduce::Sum);
      NDArray *xGradDldy = (*x) * (*gradDldy);
      NDArray *sum2 = xGradDldy->reduceNumber(reduce::Sum);
      NDArray *dEpsTemp = (*sum1) + (*sum2);
      if (alpha != 1.0) *dEpsTemp *= alpha;
      dEps->assign(dEpsTemp);
      delete yGradDldx;
      delete sum1;
      delete xGradDldy;
      delete sum2;
      delete dEpsTemp;
    } else {
      // Mirrors matmul_bp's own row/column-broadcast formula for this branch
      // (matmul.cpp:307-337: eps scalar, x/y 2D with a*c==1):
      // dldx[i,k]=alpha*eps*sum_j(y[k,j]) for all i, dldy[k,j]=alpha*eps*sum_i(x[i,k])
      // for all j. Differentiate each sum through the same reduceAlongDimension
      // axes matmul_bp uses, with gradDldy/gradDldx playing y's/x's role and
      // y/x playing eps's role in the cross term.
      std::vector<LongType> axesZero({0});
      std::vector<LongType> axesOne({1});
      double one = 1.0;

      NDArray *gradDldySum = gradDldy->reduceAlongDimension(reduce::Sum, &axesOne);
      NDArray *gradDldySumScaled = (*gradDldySum) * (*eps);
      if (alpha != 1.0) *gradDldySumScaled *= alpha;
      std::vector<LongType> rowShape = {1, gradDldySumScaled->lengthOf()};
      NDArray *gradDldySumRow = gradDldySumScaled->reshape(gradDldySumScaled->ordering(), rowShape);
      dX->assign(one);
      dX->mulRowVector(gradDldySumRow, dX);

      NDArray *gradDldxSum = gradDldx->reduceAlongDimension(reduce::Sum, &axesZero);
      NDArray *gradDldxSumScaled = (*gradDldxSum) * (*eps);
      if (alpha != 1.0) *gradDldxSumScaled *= alpha;
      std::vector<LongType> colShape = {gradDldxSumScaled->lengthOf(), 1};
      NDArray *gradDldxSumCol = gradDldxSumScaled->reshape(gradDldxSumScaled->ordering(), colShape);
      dY->assign(one);
      dY->muliColumnVector(gradDldxSumCol);

      NDArray *ySum = y->reduceAlongDimension(reduce::Sum, &axesOne);
      NDArray *dot1 = (*ySum) * (*gradDldxSum);
      NDArray *dot1Sum = dot1->reduceNumber(reduce::Sum);
      NDArray *xSum = x->reduceAlongDimension(reduce::Sum, &axesZero);
      NDArray *dot2 = (*xSum) * (*gradDldySum);
      NDArray *dot2Sum = dot2->reduceNumber(reduce::Sum);
      NDArray *dEpsTemp = (*dot1Sum) + (*dot2Sum);
      if (alpha != 1.0) *dEpsTemp *= alpha;
      dEps->assign(dEpsTemp);

      delete gradDldySum;
      delete gradDldySumScaled;
      delete gradDldySumRow;
      delete gradDldxSum;
      delete gradDldxSumScaled;
      delete gradDldxSumCol;
      delete ySum;
      delete dot1;
      delete dot1Sum;
      delete xSum;
      delete dot2;
      delete dot2Sum;
      delete dEpsTemp;
    }
    return Status::OK;
  }

  sd::ops::matmul_bp matmulBp;
  const int xRank = x->rankOf();
  const int yRank = y->rankOf();

  // D-group: dldx depends only on (y, eps), so this produces dY directly and
  // writes eps's share of the gradient straight into dEps.
  if (xRank == 2 && yRank > 2) {
    NDArray* gradT = transZ ? eps : matmulLastTwoSwapped(eps);
    NDArray* opYT = transY ? y : matmulLastTwoSwapped(y);
    std::vector<LongType> gradTShape = matmulShapeVec(gradT);
    std::vector<LongType> opYTShape = matmulShapeVec(opYT);
    NDArray* first = transX ? opYT : gradT;
    NDArray* second = transX ? gradT : opYT;
    NDArray* firstFlat = matmulFoldRows(first);
    NDArray* secondFlat = matmulFoldRows(second);
    NDArray* dFirstFlat = firstFlat->like();
    NDArray* dSecondFlat = secondFlat->like();
    matmulBp.execute({firstFlat, secondFlat, gradDldx}, {dFirstFlat, dSecondFlat}, {alpha}, {true, false, false});
    matmulReleaseDerived(firstFlat, first);
    matmulReleaseDerived(secondFlat, second);

    NDArray* dGradTFlat = transX ? dSecondFlat : dFirstFlat;
    NDArray* dOpYTFlat = transX ? dFirstFlat : dSecondFlat;
    NDArray* dGradT = dGradTFlat->reshape('c', gradTShape, false);
    NDArray* dOpYT = dOpYTFlat->reshape('c', opYTShape, false);

    if (transZ) {
      dEps->assign(dGradT);
    } else {
      NDArray* dEpsD = matmulLastTwoSwapped(dGradT);
      dEps->assign(dEpsD);
      delete dEpsD;
    }
    if (transY) {
      dY->assign(dOpYT);
    } else {
      NDArray* dYFull = matmulLastTwoSwapped(dOpYT);
      dY->assign(dYFull);
      delete dYFull;
    }

    matmulReleaseDerived(dGradT, dGradTFlat);
    matmulReleaseDerived(dOpYT, dOpYTFlat);
    delete dFirstFlat;
    delete dSecondFlat;
    matmulReleaseDerived(gradT, eps);
    matmulReleaseDerived(opYT, y);
  } else if (yRank == 1) {
    std::vector<LongType> epsColShape = {eps->lengthOf(), 1};
    std::vector<LongType> yColShape = {y->lengthOf(), 1};
    NDArray* epsCol = eps->reshape('c', epsColShape, false);
    NDArray* yCol = y->reshape('c', yColShape, false);
    NDArray* dEpsCol = epsCol->like();
    NDArray* dYCol = yCol->like();
    matmulBp.execute({epsCol, yCol, gradDldx}, {dEpsCol, dYCol}, {alpha}, {0, 1, transX});
    std::vector<LongType> epsFlatShape = {eps->lengthOf()};
    std::vector<LongType> yFlatShape = {y->lengthOf()};
    NDArray* dEpsFlat = dEpsCol->reshape('c', epsFlatShape, false);
    NDArray* dYFlat = dYCol->reshape('c', yFlatShape, false);
    dEps->assign(dEpsFlat);
    dY->assign(dYFlat);
    matmulReleaseDerived(dEpsFlat, dEpsCol);
    matmulReleaseDerived(dYFlat, dYCol);
    delete dEpsCol;
    delete dYCol;
    matmulReleaseDerived(epsCol, eps);
    matmulReleaseDerived(yCol, y);
  } else {
    matmulBp.execute({eps, y, gradDldx}, {dEps, dY}, {alpha}, {transZ, transY ? 0 : 1, transX});
  }

  // E-group: dldy depends only on (x, eps), so this produces dX directly and
  // accumulates eps's other share into the one dEpsFromE temporary, summed
  // into dEps once below.
  NDArray* dEpsFromE = eps->like();
  if (xRank > 2 && yRank == 2) {
    NDArray* opX = transX ? matmulLastTwoSwapped(x) : x;
    NDArray* grad = transZ ? matmulLastTwoSwapped(eps) : eps;
    std::vector<LongType> opXShape = matmulShapeVec(opX);
    std::vector<LongType> gradShape = matmulShapeVec(grad);
    NDArray* first = transY ? grad : opX;
    NDArray* second = transY ? opX : grad;
    NDArray* firstFlat = matmulFoldRows(first);
    NDArray* secondFlat = matmulFoldRows(second);
    NDArray* dFirstFlat = firstFlat->like();
    NDArray* dSecondFlat = secondFlat->like();
    matmulBp.execute({firstFlat, secondFlat, gradDldy}, {dFirstFlat, dSecondFlat}, {alpha}, {true, false, false});
    matmulReleaseDerived(firstFlat, first);
    matmulReleaseDerived(secondFlat, second);

    NDArray* dOpXFlat = transY ? dSecondFlat : dFirstFlat;
    NDArray* dGradFlat = transY ? dFirstFlat : dSecondFlat;
    NDArray* dOpX = dOpXFlat->reshape('c', opXShape, false);
    NDArray* dGrad = dGradFlat->reshape('c', gradShape, false);

    if (transX) {
      dX->assign(dOpX);
    } else {
      NDArray* dXFull = matmulLastTwoSwapped(dOpX);
      dX->assign(dXFull);
      delete dXFull;
    }
    if (transZ) {
      dEpsFromE->assign(dGrad);
    } else {
      NDArray* dEpsE = matmulLastTwoSwapped(dGrad);
      dEpsFromE->assign(dEpsE);
      delete dEpsE;
    }

    matmulReleaseDerived(dOpX, dOpXFlat);
    matmulReleaseDerived(dGrad, dGradFlat);
    delete dFirstFlat;
    delete dSecondFlat;
    matmulReleaseDerived(opX, x);
    matmulReleaseDerived(grad, eps);
  } else if (xRank == 1) {
    std::vector<LongType> xRowShape = {1, x->lengthOf()};
    std::vector<LongType> epsRowShape = {1, eps->lengthOf()};
    NDArray* xRow = x->reshape('c', xRowShape, false);
    NDArray* epsRow = eps->reshape('c', epsRowShape, false);
    NDArray* dXRow = xRow->like();
    NDArray* dEpsRow = epsRow->like();
    matmulBp.execute({xRow, epsRow, gradDldy}, {dXRow, dEpsRow}, {alpha}, {1, 0, transY});
    std::vector<LongType> xFlatShape = {x->lengthOf()};
    std::vector<LongType> epsRowFlatShape = {eps->lengthOf()};
    NDArray* dXFlat = dXRow->reshape('c', xFlatShape, false);
    NDArray* dEpsRowFlat = dEpsRow->reshape('c', epsRowFlatShape, false);
    dX->assign(dXFlat);
    dEpsFromE->assign(dEpsRowFlat);
    matmulReleaseDerived(dXFlat, dXRow);
    matmulReleaseDerived(dEpsRowFlat, dEpsRow);
    delete dXRow;
    delete dEpsRow;
    matmulReleaseDerived(xRow, x);
    matmulReleaseDerived(epsRow, eps);
  } else {
    matmulBp.execute({x, eps, gradDldy}, {dX, dEpsFromE}, {alpha}, {transX ? 0 : 1, transZ, transY});
  }

  *dEps += *dEpsFromE;
  delete dEpsFromE;

  return Status::OK;
}

DECLARE_TYPES(matmul_bp_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(matmul_bp_bp) {
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)));
}

//////////////////////////////////////////////////////////////////////
DECLARE_TYPES(matmul_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif
