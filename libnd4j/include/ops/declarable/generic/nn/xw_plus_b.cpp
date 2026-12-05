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

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#include <execution/Threads.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#endif

namespace sd {
namespace ops {

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool xwPlusBCpuHasAvx2_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
  }();
  return supported;
}

static __attribute__((target("avx2"))) void xwPlusBAddRowBiasAvx2F32_(
    float* zBase, const float* bias, sd::LongType rows, sd::LongType cols) {
  const sd::LongType full32 = (cols / 32) * 32;
  const sd::LongType full8 = (cols / 8) * 8;
  for (sd::LongType r = 0; r < rows; ++r) {
    float* zr = zBase + r * cols;
    sd::LongType c = 0;
    for (; c < full32; c += 32) {
      _mm256_storeu_ps(zr + c + 0, _mm256_add_ps(_mm256_loadu_ps(zr + c + 0), _mm256_loadu_ps(bias + c + 0)));
      _mm256_storeu_ps(zr + c + 8, _mm256_add_ps(_mm256_loadu_ps(zr + c + 8), _mm256_loadu_ps(bias + c + 8)));
      _mm256_storeu_ps(zr + c + 16, _mm256_add_ps(_mm256_loadu_ps(zr + c + 16), _mm256_loadu_ps(bias + c + 16)));
      _mm256_storeu_ps(zr + c + 24, _mm256_add_ps(_mm256_loadu_ps(zr + c + 24), _mm256_loadu_ps(bias + c + 24)));
    }
    for (; c < full8; c += 8) {
      _mm256_storeu_ps(zr + c, _mm256_add_ps(_mm256_loadu_ps(zr + c), _mm256_loadu_ps(bias + c)));
    }
    for (; c < cols; ++c) {
      zr[c] += bias[c];
    }
  }
}
#endif

static bool xwPlusBCpuFastRowBiasF32_(NDArray* z2d, NDArray* bArr) {
  if (z2d->dataType() != DataType::FLOAT32 || bArr->dataType() != DataType::FLOAT32) return false;
  if (!z2d->isMatrix() || z2d->ordering() != 'c') return false;
  const sd::LongType rows = z2d->sizeAt(0);
  const sd::LongType cols = z2d->sizeAt(1);
  if (rows <= 0 || cols <= 0 || bArr->lengthOf() != cols) return false;
  if ((cols > 1 && z2d->strideAt(1) != 1) || (rows > 1 && z2d->strideAt(0) != cols)) return false;
  if (bArr->rankOf() == 1 && cols > 1 && bArr->strideAt(0) != 1) return false;
  if (bArr->rankOf() == 2 && (bArr->sizeAt(0) != 1 || bArr->sizeAt(1) != cols || (cols > 1 && bArr->strideAt(1) != 1))) {
    return false;
  }
  if (bArr->rankOf() > 2) return false;

  NDArray::preparePrimaryUse({z2d}, {z2d, bArr});
  float* zPtr = z2d->bufferAsT<float>();
  const float* bPtr = bArr->bufferAsT<float>();
  auto addRange = [&](sd::LongType rStart, sd::LongType rStop) {
    const sd::LongType count = rStop - rStart;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (xwPlusBCpuHasAvx2_()) {
      xwPlusBAddRowBiasAvx2F32_(zPtr + rStart * cols, bPtr, count, cols);
      return;
    }
#endif
    for (sd::LongType r = rStart; r < rStop; ++r) {
      float* zr = zPtr + r * cols;
      for (sd::LongType c = 0; c < cols; ++c) zr[c] += bPtr[c];
    }
  };
  if (rows <= 1 || rows * cols <= 32768) {
    addRange(0, rows);
  } else {
    auto func = PRAGMA_THREADS_FOR { addRange(start, stop); };
    samediff::Threads::parallel_tad(func, 0, rows);
  }
  NDArray::registerPrimaryUse({z2d}, {z2d, bArr});
  return true;
}
#endif

CUSTOM_OP_IMPL(xw_plus_b, 3, 1, false, 0, 0) {
  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  bool cTranspose = (block.getIArguments()->size() > 2 ? INT_ARG(2) == 1 : false);

  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto b = INPUT_VARIABLE(2);
  auto z = OUTPUT_VARIABLE(0);

  if (x->isEmpty() || w->isEmpty() || b->isEmpty()) return Status::OK;

  // Auto-cast to a shared floating compute type. DECLARE_TYPES(xw_plus_b) below allows ANY
  // input dtype but restricts the OUTPUT to ALL_FLOATS (z is always allocated floating by
  // the shape fn, pickFloatingType'd the same way), and MmulHelper has no integer GEMM --
  // so x/w/b must land on a floating type even when x and w already agree on an integral
  // one (pickPairwiseResultType alone returns that same integral type unchanged, which
  // used to leave matmul executing on INT operands into a FLOAT output and failing).
  NDArray* xCast = nullptr;
  NDArray* wCast = nullptr;
  NDArray* bCast = nullptr;
  auto computeType =
      DataTypeUtils::pickFloatingType(DataTypeUtils::pickPairwiseResultType(x->dataType(), w->dataType()));
  if (x->dataType() != computeType) {
    xCast = x->cast(computeType);
    x = xCast;
  }
  if (w->dataType() != computeType) {
    wCast = w->cast(computeType);
    w = wCast;
  }
  if (b->dataType() != computeType) {
    bCast = b->cast(computeType);
    b = bCast;
  }

  // Handle higher rank inputs by reshaping to 2D for matmul
  // This supports inputs like [batch, 1, 1, hidden] from ONNX pooler operations
  //
  // The 2-D reshape of a higher-rank input (or of the bias) is a view over the source's storage when its strides allow
  // one and a dense copy of its own otherwise, and a transposed array shares the storage of the array it was made from.
  // Every array made here is retired after the matmul and the bias add that read it were enqueued, the transposed
  // arrays before the arrays whose storage they alias (see the cleanup at the end).
  NDArray* xEffective = nullptr;
  NDArray* wEffective = nullptr;
  NDArray* zEffective = nullptr;
  NDArray* bEffective = nullptr;

  NDArray* xReshaped = nullptr;
  NDArray* zReshaped = nullptr;
  NDArray* xTransposed = nullptr;
  NDArray* zTransposed = nullptr;
  NDArray* wTransposed = nullptr;
  NDArray* bReshaped = nullptr;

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
    xReshaped = x->reshape('c', xShape2D, false);
    zReshaped = z->reshape('c', zShape2D, false);
    xEffective = xReshaped;
    zEffective = zReshaped;
  } else {
    xEffective = x;
    zEffective = z;
  }

  // Apply transposes if needed. transpose() returns a new NDArray that shares the storage of its source without
  // copying its elements, so the array it was made from stays alive until the cleanup at the end (a reshape copy
  // retired here would free the storage the transposed array reads).
  if (aTranspose) {
    xTransposed = xEffective->transpose();
    xEffective = xTransposed;
  }
  if (cTranspose) {
    zTransposed = zEffective->transpose();
    zEffective = zTransposed;
  }

  // Handle weight transpose
  if (bTranspose) {
    wTransposed = w->transpose();
    wEffective = wTransposed;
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
  bool fastBiasDone = false;
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  fastBiasDone = xwPlusBCpuFastRowBiasF32_(zEffective, b);
#endif
  if (!fastBiasDone) {
    if (b->rankOf() == 1) {
      // A view, not a copy: the bias is only read. A copied length-1 bias went through host p(),
      // which under DSP CUDA-graph capture baked the capture-time bias into every replay.
      std::vector<sd::LongType> bShape2D = {1, b->lengthOf()};
      bReshaped = b->reshape('c', bShape2D, false);
      bEffective = bReshaped;
    } else {
      bEffective = b;
    }

    if (zEffective->isMatrix()) {
      zEffective->addiRowVector(bEffective);
    } else {
      *zEffective += *bEffective;
    }
  }

  // Cleanup heap-allocated arrays. The matmul and the bias add above read them asynchronously on CUDA, so an array
  // that owns its storage (a cast, a reshape that had to copy) is retired on the op's stream by deleteTemporary and
  // not by a plain delete, which would free the storage under them. The transposed arrays and the reshape views go
  // first: they alias the storage of the reshape copies and casts retired after them.
  MmulHelper::deleteTemporary(bReshaped);
  MmulHelper::deleteTemporary(wTransposed);
  MmulHelper::deleteTemporary(xTransposed);
  MmulHelper::deleteTemporary(zTransposed);
  MmulHelper::deleteTemporary(xReshaped);
  MmulHelper::deleteTemporary(zReshaped);
  MmulHelper::deleteTemporary(xCast);
  MmulHelper::deleteTemporary(wCast);
  MmulHelper::deleteTemporary(bCast);

  return Status::OK;
}

DECLARE_SHAPE_FN(xw_plus_b) {
  auto xShape = inputShape->at(0);
  auto weights = INPUT_VARIABLE(1);
  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  bool cTranspose = (block.getIArguments()->size() > 2 ? INT_ARG(2) == 1 : false);

  const LongType* weightsShape = inputShape->at(1);
  // ALL_FLOATS output (DECLARE_TYPES(xw_plus_b) below): force a floating result even when x
  // and w are the same integral type, matching the same computeType the op body now casts
  // x/w/b to before the matmul (see CUSTOM_OP_IMPL(xw_plus_b) above).
  auto outType = DataTypeUtils::pickFloatingType(DataTypeUtils::pickPairwiseResultType(
      ArrayOptions::dataType(xShape), ArrayOptions::dataType(weightsShape)));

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
  // FP8 x and w give an FP8 result (pickFloatingType keeps a floating type), which computes in FLOAT32 and rounds
  // once (ADR-0166).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

CUSTOM_OP_IMPL(xw_plus_b_bp, 4, 3, false, 0, 0) {

  bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);
  bool bTranspose = (block.getIArguments()->size() > 1 ? INT_ARG(1) == 1 : false);
  // A call whose gradients all keep their operands' types computes on the operands as given; one that widens computes
  // with each non-floating operand converted to the joined floating type (widened_gradient_operands.h).
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2), INPUT_VARIABLE(3)};
  helpers::WidenedGradientOperands operands(
      *this->getOpDescriptor(), given, helpers::rejectsAGradientOperandType(given, 3),
      block.launchContext());
  auto x = aTranspose ? operands[0]->transpose() : operands[0];
  auto b = operands[2];
  auto dLdz = operands[3];

  if (x->isEmpty() || operands[1]->isEmpty() || b->isEmpty() || dLdz->isEmpty()) return Status::OK;

  auto w = bTranspose ? operands[1]->transpose() : operands[1];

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
  // the assign above reads the reduction asynchronously on CUDA: retire it on the op's stream
  MmulHelper::deleteTemporary(assign);

  matmul_bp mmul_bp;
  mmul_bp.execute({x, w, dLdz}, std::vector<NDArray*>{dLdx, dLdw}, {}, {}, {});

  return Status::OK;
}

DECLARE_SHAPE_FN(xw_plus_b_bp) {
  // dL/dx, dL/dW and dL/db are x's, W's and b's: each one's shape info and type as before whenever that type is
  // floating, and the operands' joined floating type for an integer or boolean operand (an integer x or W, which the
  // forward casts to a floating type; widened_gradient_operands.h).
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 3);
}

DECLARE_TYPES(xw_plus_b_bp) {
  // Each gradient keeps its input's type (the shape function), so FP8 operands give FP8 gradients, which compute in
  // FLOAT32 and round once (ADR-0166).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_BACKWARD | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}
}  // namespace ops
}  // namespace sd

#endif
