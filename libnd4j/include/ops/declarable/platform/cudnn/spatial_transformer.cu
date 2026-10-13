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
// @author Adam Gibson
//
// cuDNN-based Spatial Transformer Network operations
// Uses cudnnSpatialTfGridGeneratorForward and cudnnSpatialTfSamplerForward
//

#include <helpers/PointersManager.h>

#include <limits>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// RAII wrapper for Spatial Transformer descriptor
struct SpatialTransformerDesc {
  MOVEONLY_DESC_FULL_IMPL(SpatialTransformerDesc, SpatialTransformerDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetSpatialTransformerNdDescriptor),
                            cudnnSetSpatialTransformerNdDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
// Generate sampling grid from affine transformation matrix
// theta: [N, 2, 3] affine transformation matrix
// grid: [N, H, W, 2] sampling grid (x, y coordinates)
static void gridGeneratorCUDNN(const LaunchContext* context, NDArray* theta, NDArray* grid) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(theta->dataType());

  const int N = static_cast<int>(grid->sizeAt(0));
  const int H = static_cast<int>(grid->sizeAt(1));
  const int W = static_cast<int>(grid->sizeAt(2));

  PointersManager manager(context, __func__);

  // Create spatial transformer descriptor
  SpatialTransformerDesc stDesc;
  int dims[4] = {N, 1, H, W};  // [N, C, H, W] - C=1 for grid generation
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  NDArray::prepareSpecialUse({grid}, {theta});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSpatialTfGridGeneratorForward),
      cudnnSpatialTfGridGeneratorForward(*handle, stDesc, theta->specialBuffer(), grid->specialBuffer()));


  NDArray::registerSpecialUse({grid}, {theta});
}

//////////////////////////////////////////////////////////////////////////
// Backward pass for grid generator
static void gridGeneratorBpCUDNN(const LaunchContext* context, NDArray* gradGrid, NDArray* gradTheta) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(gradGrid->dataType());

  const int N = static_cast<int>(gradGrid->sizeAt(0));
  const int H = static_cast<int>(gradGrid->sizeAt(1));
  const int W = static_cast<int>(gradGrid->sizeAt(2));

  PointersManager manager(context, __func__);

  // Create spatial transformer descriptor
  SpatialTransformerDesc stDesc;
  int dims[4] = {N, 1, H, W};
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  NDArray::prepareSpecialUse({gradTheta}, {gradGrid});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSpatialTfGridGeneratorBackward),
      cudnnSpatialTfGridGeneratorBackward(*handle, stDesc, gradGrid->specialBuffer(), gradTheta->specialBuffer()));


  NDArray::registerSpecialUse({gradTheta}, {gradGrid});
}

//////////////////////////////////////////////////////////////////////////
// Sample from input using grid (bilinear interpolation)
// input: [N, C, H_in, W_in]
// grid: [N, H_out, W_out, 2]
// output: [N, C, H_out, W_out]
static void gridSamplerCUDNN(const LaunchContext* context, NDArray* input, NDArray* grid, NDArray* output) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());

  const int N = static_cast<int>(input->sizeAt(0));
  const int C = static_cast<int>(input->sizeAt(1));
  const int H_in = static_cast<int>(input->sizeAt(2));
  const int W_in = static_cast<int>(input->sizeAt(3));
  const int H_out = static_cast<int>(grid->sizeAt(1));
  const int W_out = static_cast<int>(grid->sizeAt(2));

  PointersManager manager(context, __func__);

  // Input tensor descriptor
  CudnnTensor xDesc;
  xDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_in, W_in);

  // Output tensor descriptor
  CudnnTensor yDesc;
  yDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_out, W_out);

  // Create spatial transformer descriptor
  SpatialTransformerDesc stDesc;
  int dims[4] = {N, C, H_out, W_out};
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  // Scaling parameters
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input, grid});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSpatialTfSamplerForward),
      cudnnSpatialTfSamplerForward(*handle, stDesc, alpha,
                                    xDesc, input->specialBuffer(),
                                    grid->specialBuffer(),
                                    beta, yDesc, output->specialBuffer()));


  NDArray::registerSpecialUse({output}, {input, grid});
}

//////////////////////////////////////////////////////////////////////////
// Backward pass for grid sampler
static void gridSamplerBpCUDNN(const LaunchContext* context,
                                NDArray* input, NDArray* grid, NDArray* gradO,
                                NDArray* gradI, NDArray* gradGrid) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());

  const int N = static_cast<int>(input->sizeAt(0));
  const int C = static_cast<int>(input->sizeAt(1));
  const int H_in = static_cast<int>(input->sizeAt(2));
  const int W_in = static_cast<int>(input->sizeAt(3));
  const int H_out = static_cast<int>(grid->sizeAt(1));
  const int W_out = static_cast<int>(grid->sizeAt(2));

  PointersManager manager(context, __func__);

  // Tensor descriptors
  CudnnTensor xDesc, dxDesc, dyDesc;
  xDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_in, W_in);
  dxDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_in, W_in);
  dyDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_out, W_out);

  // Create spatial transformer descriptor
  SpatialTransformerDesc stDesc;
  int dims[4] = {N, C, H_out, W_out};
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  // Scaling parameters
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({gradI, gradGrid}, {input, grid, gradO});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSpatialTfSamplerBackward),
      cudnnSpatialTfSamplerBackward(*handle, stDesc,
                                     alpha, xDesc, input->specialBuffer(),
                                     beta, dxDesc, gradI->specialBuffer(),
                                     alpha, dyDesc, gradO->specialBuffer(),
                                     grid->specialBuffer(),
                                     beta, gradGrid->specialBuffer()));


  NDArray::registerSpecialUse({gradI, gradGrid}, {input, grid, gradO});
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// Affine Grid Generator - generates sampling grid from affine matrix
PLATFORM_IMPL(affine_grid, ENGINE_CUDA) {
  auto theta = INPUT_VARIABLE(0);  // [N, 2, 3] affine transformation matrix
  auto output = OUTPUT_VARIABLE(0);  // [N, H, W, 2] sampling grid (its extents are the requested size)

  gridGeneratorCUDNN(block.launchContext(), theta, output);

  return Status::OK;
}

// cudnnSpatialTfGridGeneratorForward builds the base grid with -1 and 1 at the corner pixel centres
// (x_w = 2w / (W - 1) - 1), i.e. native affine_grid with align_corners = 1 (IArg 0); align_corners = 0 (the native
// default) uses half-pixel centres and stays native. Extents of 1 stay native too (native emits 0 there, the cuDNN
// formula divides by W - 1 = 0). theta and the grid are raw pointers with no descriptor, so both must be packed
// row-major; cuDNN writes the grid in theta's dtype, so the output must share it. 2-D only ([N, 2, 3]).
PLATFORM_CHECK(affine_grid, ENGINE_CUDA) {
  auto theta = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const bool alignCorners = block.numI() > 0 && INT_ARG(0) != 0;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

  Requirements req("CUDNN AFFINE_GRID OP");
  req.expectTrue(makeInfoVariable(alignCorners, "ALIGN_CORNERS"), "cuDNN grids are align_corners=1 grids") &&
      req.expectIn(makeInfoVariable(theta->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(theta->rankOf(), RANK_MSG_INPUT0), 3) &&
      req.expectEq(makeInfoVariable(theta->sizeAt(1), "theta dim 1"), 2) &&
      req.expectEq(makeInfoVariable(theta->sizeAt(2), "theta dim 2"), 3) &&
      req.expectTrue(makeInfoVariable(output != nullptr && output->rankOf() == 4, RANK_MSG_OUTPUT0)) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT0),
                   makeInfoVariable(theta->dataType(), TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(output->sizeAt(0), SHAPE_MSG_OUTPUT_ "#0"),
                   makeInfoVariable(theta->sizeAt(0), SHAPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(output->sizeAt(3), "grid last dim"), 2) &&
      req.expectTrue(makeInfoVariable(output->sizeAt(1) > 1 && output->sizeAt(2) > 1, "GRID_EXTENTS_ABOVE_1")) &&
      req.expectTrue(makeInfoVariable(output->sizeAt(0) <= intMax && output->sizeAt(1) <= intMax &&
                                          output->sizeAt(2) <= intMax,
                                      "DIMS_FIT_INT")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(theta), "DENSE_C_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(output), "DENSE_C_OUTPUT0"));

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// Grid Sampler - samples from input using grid coordinates
PLATFORM_IMPL(grid_sample, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);  // [N, C, H_in, W_in]
  auto grid = INPUT_VARIABLE(1);   // [N, H_out, W_out, 2]

  auto output = OUTPUT_VARIABLE(0);  // [N, C, H_out, W_out]

  gridSamplerCUDNN(block.launchContext(), input, grid, output);

  return Status::OK;
}

// cudnnSpatialTfSamplerForward is bilinear sampling with zero padding and the align_corners = 1 mapping
// (ix = (gx + 1) * (W_in - 1) / 2); native grid_sample matches it only for mode 0 (bilinear), padding_mode 0 (zeros)
// and align_corners 1 (IArgs 0..2; the native defaults 0, 0, 0 stay native). The grid is a raw pointer with no
// descriptor, so it must be packed; x and y are described packed NCHW (set4D), so they must be packed too. One dtype
// for input, grid and output; 2-D only.
PLATFORM_CHECK(grid_sample, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto grid = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);
  const int mode = block.numI() > 0 ? INT_ARG(0) : 0;
  const int paddingMode = block.numI() > 1 ? INT_ARG(1) : 0;
  const bool alignCorners = block.numI() > 2 && INT_ARG(2) != 0;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

  Requirements req("CUDNN GRID_SAMPLE OP");
  req.expectEq(makeInfoVariable(mode, "INTERPOLATION_MODE"), makeInfoVariable(0, "bilinear")) &&
      req.expectEq(makeInfoVariable(paddingMode, "PADDING_MODE"), makeInfoVariable(0, "zeros")) &&
      req.expectTrue(makeInfoVariable(alignCorners, "ALIGN_CORNERS"), "cuDNN samples with align_corners=1") &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(grid->dataType(), TYPE_MSG_INPUT1),
                   makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(output != nullptr && output->dataType() == input->dataType(),
                                      TYPE_MSG_OUTPUT0)) &&
      req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 4) &&
      req.expectEq(makeInfoVariable(grid->rankOf(), RANK_MSG_INPUT1), 4) &&
      req.expectEq(makeInfoVariable(grid->sizeAt(3), "grid last dim"), 2) &&
      req.expectEq(makeInfoVariable(grid->sizeAt(0), SHAPE_MSG_INPUT1), makeInfoVariable(input->sizeAt(0), SHAPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(output->isSameShape({input->sizeAt(0), input->sizeAt(1), grid->sizeAt(1),
                                                           grid->sizeAt(2)}),
                                      SHAPE_MSG_OUTPUT_ "#0")) &&
      req.expectTrue(makeInfoVariable(input->sizeAt(0) <= intMax && input->sizeAt(1) <= intMax &&
                                          input->sizeAt(2) <= intMax && input->sizeAt(3) <= intMax &&
                                          grid->sizeAt(1) <= intMax && grid->sizeAt(2) <= intMax,
                                      "DIMS_FIT_INT")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(input), "DENSE_C_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(grid), "DENSE_C_INPUT1")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(output), "DENSE_C_OUTPUT0"));

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
