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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_smooth_quant) || NOT_EXCLUDED(OP_fused_norm_quantize)
#include <graph/kernelspec/VendorTensorLayout.h>
#include <ops/declarable/helpers/symmetric_quant.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <ops/op_types.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Fast-path mode for scale addressing when input and output are dense row-major:
//   0 = general strided (INDEX2COORDS/COORDS2INDEX)
//   1 = dense-C input/output with scalar scale (scale[0])
//   2 = dense-C input/output with dense-C per-row scale (scale[linear / rowLen])
static int classifySymmetricDenseMode(NDArray* input, NDArray* scale, NDArray* output, LongType& rowLenOut) {
  rowLenOut = 1;
  if (!kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC() ||
      !kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC())
    return 0;
  if (scale->lengthOf() == 1) return 1;
  if (!kernelspec::VendorTensorLayout::fromShapeInfo(scale->shapeInfo()).isDenseC()) return 0;
  const int inRank = input->rankOf();
  const int sRank = scale->rankOf();
  if (inRank < 1 || sRank != inRank) return 0;
  if (scale->sizeAt(sRank - 1) != 1) return 0;
  for (int a = 0; a < inRank - 1; ++a) {
    if (scale->sizeAt(a) != input->sizeAt(a)) return 0;
  }
  const LongType lastDim = input->sizeAt(inRank - 1);
  if (lastDim <= 0) return 0;
  rowLenOut = lastDim;
  return 2;
}

// One element per thread over a grid-stride loop; writes directly into Z (eliminating the AccT
// staging allocation and NDArray::assign round-trip) with dense-C fast paths for scalar/per-row scales.
template <typename X, typename S, typename Z, typename Grid, typename AccT>
SD_KERNEL static void symmetricQuantizeDirectKernel(const X* input, const LongType* inputShapeInfo, const S* scale,
                                                    const LongType* scaleShapeInfo, Z* output,
                                                    const LongType* outputShapeInfo, AccT bound,
                                                    int denseMode, LongType rowLen) {
  const LongType length = shape::length(inputShapeInfo);
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  if (denseMode == 1) {
    const AccT sVal = static_cast<AccT>(scale[0]);
    for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
         linear += step) {
      output[linear] = static_cast<Z>(
          symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(input[linear]), sVal, bound));
    }
    return;
  }
  if (denseMode == 2) {
    for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
         linear += step) {
      const AccT sVal = static_cast<AccT>(scale[linear / rowLen]);
      output[linear] = static_cast<Z>(
          symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(input[linear]), sVal, bound));
    }
    return;
  }

  const int rank = shape::rank(inputShapeInfo);
  const int scaleRank = shape::rank(scaleShapeInfo);
  const LongType* shapeOf = shape::shapeOf(inputShapeInfo);
  const LongType* xStrides = shape::stride(inputShapeInfo);
  const LongType* zStrides = shape::stride(outputShapeInfo);
  const LongType* sShape = shape::shapeOf(scaleShapeInfo);
  const LongType* sStrides = shape::stride(scaleShapeInfo);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += step) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linear, rank, shapeOf, coords);
    LongType xOffset = 0, zOffset = 0;
    COORDS2INDEX(rank, xStrides, coords, xOffset);
    COORDS2INDEX(rank, zStrides, coords, zOffset);
    const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
    output[zOffset] = static_cast<Z>(symmetricQuantizeValue<Grid, AccT>(
        static_cast<AccT>(input[xOffset]), static_cast<AccT>(scale[sOffset]), bound));
  }
}

template <typename X, typename S, typename Z, typename Grid, typename AccT>
static void symmetricQuantizeDirectLaunch_(LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized,
                                           AccT bound) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("symmetric_quantize");
  const LongType length = input->lengthOf();
  const LongType needed = (length - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  LongType rowLen = 1;
  const int denseMode = classifySymmetricDenseMode(input, scale, quantized, rowLen);
  NDArray::prepareSpecialUse({quantized}, {input, scale});
  symmetricQuantizeDirectKernel<X, S, Z, Grid, AccT><<<blocks, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(input->specialBuffer()), input->specialShapeInfo(),
      static_cast<const S*>(scale->specialBuffer()), scale->specialShapeInfo(),
      static_cast<Z*>(quantized->specialBuffer()), quantized->specialShapeInfo(), bound, denseMode, rowLen);
  NDArray::registerSpecialUse({quantized}, {input, scale});
  DebugHelper::checkGlobalErrorCode("symmetricQuantize direct launch failed");
}

// One element per thread over a grid-stride loop; input, scale and staging are
// addressed through their own strides, so views need no copy.
template <typename X, typename S, typename Grid, typename AccT>
SD_KERNEL static void symmetricQuantizeKernel(const X* input, const LongType* inputShapeInfo, const S* scale,
                                              const LongType* scaleShapeInfo, AccT* staging,
                                              const LongType* stagingShapeInfo, AccT bound) {
  const int rank = shape::rank(inputShapeInfo);
  const int scaleRank = shape::rank(scaleShapeInfo);
  const LongType* shapeOf = shape::shapeOf(inputShapeInfo);
  const LongType* xStrides = shape::stride(inputShapeInfo);
  const LongType* zStrides = shape::stride(stagingShapeInfo);
  const LongType* sShape = shape::shapeOf(scaleShapeInfo);
  const LongType* sStrides = shape::stride(scaleShapeInfo);
  const LongType length = shape::length(inputShapeInfo);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linear, rank, shapeOf, coords);
    LongType xOffset = 0, zOffset = 0;
    COORDS2INDEX(rank, xStrides, coords, xOffset);
    COORDS2INDEX(rank, zStrides, coords, zOffset);
    const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
    staging[zOffset] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(input[xOffset]),
                                                          static_cast<AccT>(scale[sOffset]), bound);
  }
}

// Quantized values write directly into quantized for standard integer/floating target types
// (eliminating the AccT staging allocation and assign kernel); exotic targets fall back to staging.
template <typename X, typename S, typename Grid, typename AccT>
static void symmetricQuantizeIn_(Grid, LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized,
                                 AccT bound) {
  switch (quantized->dataType()) {
    case DataType::INT8:
      symmetricQuantizeDirectLaunch_<X, S, int8_t, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::INT16:
      symmetricQuantizeDirectLaunch_<X, S, int16_t, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::INT32:
      symmetricQuantizeDirectLaunch_<X, S, int32_t, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::INT64:
      symmetricQuantizeDirectLaunch_<X, S, LongType, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::FLOAT32:
      symmetricQuantizeDirectLaunch_<X, S, float, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::DOUBLE:
      symmetricQuantizeDirectLaunch_<X, S, double, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::HALF:
      symmetricQuantizeDirectLaunch_<X, S, float16, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    case DataType::BFLOAT16:
      symmetricQuantizeDirectLaunch_<X, S, bfloat16, Grid, AccT>(context, input, scale, quantized, bound);
      return;
    default:
      break;
  }

  std::vector<LongType> shape(input->shapeOf(), input->shapeOf() + input->rankOf());
  auto* staging = new NDArray('c', shape, DataTypeUtils::fromT<AccT>(), context);
  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("symmetric_quantize");
  const LongType length = input->lengthOf();
  const LongType needed = (length - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  NDArray::prepareSpecialUse({staging}, {input, scale});
  symmetricQuantizeKernel<X, S, Grid, AccT><<<blocks, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(input->specialBuffer()), input->specialShapeInfo(),
      static_cast<const S*>(scale->specialBuffer()), scale->specialShapeInfo(),
      static_cast<AccT*>(staging->specialBuffer()), staging->specialShapeInfo(), bound);
  NDArray::registerSpecialUse({staging}, {input, scale});
  DebugHelper::checkGlobalErrorCode("symmetricQuantize launch failed");
  quantized->assign(staging);
  MmulHelper::deleteTemporary(staging);
}

// AccT is symmetricGridAccumulator's choice (symmetric_grid_bound.h): the input's aggregate type when it holds the
// codes' qmax exactly -- the same instantiation and the same bound as before that selection existed -- else DOUBLE.
template <typename X, typename S, typename Grid>
static void symmetricQuantize_(Grid grid, LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized) {
  using AggT = typename simdOps::AggregateType<X>::type;
  DataType accumulator = DataType::UNKNOWN;
  double bound = 0.0;
  const std::string defect =
      symmetricGridAccumulator(quantized->dataType(), DataTypeUtils::fromT<AggT>(), accumulator, bound);
  if (!defect.empty()) THROW_EXCEPTION(defect.c_str());
  if (accumulator == DataType::DOUBLE)
    symmetricQuantizeIn_<X, S, Grid, double>(grid, context, input, scale, quantized, bound);
  else
    symmetricQuantizeIn_<X, S, Grid, AggT>(grid, context, input, scale, quantized, static_cast<AggT>(bound));
}

void symmetricQuantize(LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized) {
  symmetricQuantizeCheck(input, scale, quantized);
  if (input->isEmpty()) return;
  if (DataTypeUtils::isZ(quantized->dataType())) {
    BUILD_DOUBLE_SELECTOR(input->dataType(), scale->dataType(), symmetricQuantize_,
                          (SymmetricIntegerGrid{}, context, input, scale, quantized), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    BUILD_DOUBLE_SELECTOR(input->dataType(), scale->dataType(), symmetricQuantize_,
                          (SymmetricFloatingGrid{}, context, input, scale, quantized), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
