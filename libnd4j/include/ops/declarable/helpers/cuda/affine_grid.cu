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

#include <ops/declarable/helpers/affine_grid.h>
#include <ops/declarable/helpers/SpatialSamplingPrimitives.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>
#include <cuda_runtime.h>

namespace sd {
namespace ops {
namespace helpers {

// Every operand (theta, the grid, the input and the output) is addressed by its logical coordinates through its own
// device shapeInfo strides, relative to its view-shifted special buffer: a strided, permuted or offset view reads and
// writes the elements it names. A C-contiguous operand's strides give the dense offsets the kernels used before, so
// its arithmetic and results are unchanged. Exactly the CPU helpers' (helpers/cpu/affine_grid.cpp) addressing.

template <typename T>
SD_KERNEL void affineGrid2DKernel(const T* theta, const sd::LongType* thetaShapeInfo, const sd::LongType* size,
                                    bool alignCorners, T* output, const sd::LongType* outputShapeInfo,
                                    sd::LongType batchSize, sd::LongType H, sd::LongType W) {
    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto totalElements = batchSize * H * W;

    if (tid >= totalElements) return;

    const auto b = tid / (H * W);
    const auto hw = tid % (H * W);
    const auto h = hw / W;
    const auto w = hw % W;

    // Compute normalized coordinates
    T y, x;
    if (alignCorners) {
        y = H > 1 ? static_cast<T>(2.0 * h / (H - 1) - 1.0) : static_cast<T>(0);
        x = W > 1 ? static_cast<T>(2.0 * w / (W - 1) - 1.0) : static_cast<T>(0);
    } else {
        y = static_cast<T>((2.0 * h + 1.0) / H - 1.0);
        x = static_cast<T>((2.0 * w + 1.0) / W - 1.0);
    }

    // Apply affine transformation over theta[b, :, :] (theta [N, 2, 3]).
    const sd::LongType* ts = shape::stride(thetaShapeInfo);
    const T* thetaB = theta + b * ts[0];
    T outX = thetaB[0 * ts[1] + 0 * ts[2]] * x + thetaB[0 * ts[1] + 1 * ts[2]] * y + thetaB[0 * ts[1] + 2 * ts[2]];
    T outY = thetaB[1 * ts[1] + 0 * ts[2]] * x + thetaB[1 * ts[1] + 1 * ts[2]] * y + thetaB[1 * ts[1] + 2 * ts[2]];

    // Output: [N, H, W, 2]
    const sd::LongType* zs = shape::stride(outputShapeInfo);
    T* out = output + b * zs[0] + h * zs[1] + w * zs[2];
    out[0 * zs[3]] = outX;
    out[1 * zs[3]] = outY;
}

template <typename T>
SD_KERNEL void affineGrid3DKernel(const T* theta, const sd::LongType* thetaShapeInfo, const sd::LongType* size,
                                    bool alignCorners, T* output, const sd::LongType* outputShapeInfo,
                                    sd::LongType batchSize, sd::LongType D, sd::LongType H, sd::LongType W) {
    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto totalElements = batchSize * D * H * W;

    if (tid >= totalElements) return;

    const auto b = tid / (D * H * W);
    const auto dhw = tid % (D * H * W);
    const auto d = dhw / (H * W);
    const auto hw = dhw % (H * W);
    const auto h = hw / W;
    const auto w = hw % W;

    T z, y, x;
    if (alignCorners) {
        z = D > 1 ? static_cast<T>(2.0 * d / (D - 1) - 1.0) : static_cast<T>(0);
        y = H > 1 ? static_cast<T>(2.0 * h / (H - 1) - 1.0) : static_cast<T>(0);
        x = W > 1 ? static_cast<T>(2.0 * w / (W - 1) - 1.0) : static_cast<T>(0);
    } else {
        z = static_cast<T>((2.0 * d + 1.0) / D - 1.0);
        y = static_cast<T>((2.0 * h + 1.0) / H - 1.0);
        x = static_cast<T>((2.0 * w + 1.0) / W - 1.0);
    }

    // theta [N, 3, 4]: th(r, k) = theta[b, r, k].
    const sd::LongType* ts = shape::stride(thetaShapeInfo);
    const T* thetaB = theta + b * ts[0];
    const auto th = [=] SD_DEVICE(sd::LongType r, sd::LongType k) -> T { return thetaB[r * ts[1] + k * ts[2]]; };
    T outX = th(0, 0) * x + th(0, 1) * y + th(0, 2) * z + th(0, 3);
    T outY = th(1, 0) * x + th(1, 1) * y + th(1, 2) * z + th(1, 3);
    T outZ = th(2, 0) * x + th(2, 1) * y + th(2, 2) * z + th(2, 3);

    // Output: [N, D, H, W, 3]
    const sd::LongType* zs = shape::stride(outputShapeInfo);
    T* out = output + b * zs[0] + d * zs[1] + h * zs[2] + w * zs[3];
    out[0 * zs[4]] = outX;
    out[1 * zs[4]] = outY;
    out[2 * zs[4]] = outZ;
}

template <typename T>
static void affineGrid2D_(LaunchContext* context, NDArray* theta, NDArray* size,
                           bool alignCorners, NDArray* output) {
    const auto batchSize = theta->sizeAt(0);
    const auto H = size->e<sd::LongType>(2);
    const auto W = size->e<sd::LongType>(3);

    const auto totalElements = batchSize * H * W;
    const dim3 dims = getGridStrideLaunchDims("affine_grid", totalElements);
    const int blockSize = static_cast<int>(dims.y);
    const int numBlocks = (totalElements + blockSize - 1) / blockSize;

    affineGrid2DKernel<T><<<numBlocks, blockSize, dims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(theta->specialBuffer()), theta->specialShapeInfo(),
        reinterpret_cast<const sd::LongType*>(size->specialBuffer()),
        alignCorners,
        reinterpret_cast<T*>(output->specialBuffer()), output->specialShapeInfo(),
        batchSize, H, W);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "affineGrid2DKernel failed");
}

template <typename T>
static void affineGrid3D_(LaunchContext* context, NDArray* theta, NDArray* size,
                           bool alignCorners, NDArray* output) {
    const auto batchSize = theta->sizeAt(0);
    const auto D = size->e<sd::LongType>(2);
    const auto H = size->e<sd::LongType>(3);
    const auto W = size->e<sd::LongType>(4);

    const auto totalElements = batchSize * D * H * W;
    const dim3 dims = getGridStrideLaunchDims("affine_grid", totalElements);
    const int blockSize = static_cast<int>(dims.y);
    const int numBlocks = (totalElements + blockSize - 1) / blockSize;

    affineGrid3DKernel<T><<<numBlocks, blockSize, dims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(theta->specialBuffer()), theta->specialShapeInfo(),
        reinterpret_cast<const sd::LongType*>(size->specialBuffer()),
        alignCorners,
        reinterpret_cast<T*>(output->specialBuffer()), output->specialShapeInfo(),
        batchSize, D, H, W);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "affineGrid3DKernel failed");
}

void affineGrid(LaunchContext* context, NDArray* theta, NDArray* size,
                bool alignCorners, NDArray* output) {
    bool is2D = theta->sizeAt(1) == 2;

    // The geometry (registry key "affine_grid") is validated before the bracket opens, the launchers re-derive it.
    (void)getGridStrideLaunchDims("affine_grid", 1);

    NDArray::prepareSpecialUse({output}, {theta, size});

    if (is2D) {
        BUILD_SINGLE_SELECTOR(theta->dataType(), affineGrid2D_, (context, theta, size, alignCorners, output),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(theta->dataType(), affineGrid3D_, (context, theta, size, alignCorners, output),
                              SD_FLOAT_TYPES);
    }

    NDArray::registerSpecialUse({output}, {theta, size});
}

template <typename T>
SD_KERNEL void gridSample2DKernel(const T* input, const sd::LongType* inputShapeInfo, const T* grid,
                                    const sd::LongType* gridShapeInfo, T* output,
                                    const sd::LongType* outputShapeInfo,
                                    int mode, int paddingMode, bool alignCorners,
                                    sd::LongType batchSize, sd::LongType channels,
                                    sd::LongType inH, sd::LongType inW,
                                    sd::LongType outH, sd::LongType outW) {
    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto totalElements = batchSize * channels * outH * outW;

    if (tid >= totalElements) return;

    const auto b = tid / (channels * outH * outW);
    const auto chw = tid % (channels * outH * outW);
    const auto c = chw / (outH * outW);
    const auto hw = chw % (outH * outW);
    const auto h = hw / outW;
    const auto w = hw % outW;

    // Get grid coordinates (grid [N, outH, outW, 2]).
    const sd::LongType* gs = shape::stride(gridShapeInfo);
    const T* gridAt = grid + b * gs[0] + h * gs[1] + w * gs[2];
    T gx = gridAt[0 * gs[3]];
    T gy = gridAt[1 * gs[3]];

    // Denormalize (grid_sample's shared unnormalize -- SpatialSamplingPrimitives.h, same formula the CPU helper
    // and every other padding/mode branch below use).
    const T ix = sdGridSampleUnnormalize<T>(gx, inW, alignCorners);
    const T iy = sdGridSampleUnnormalize<T>(gy, inH, alignCorners);

    // input [N, C, H, W].
    const sd::LongType* xs = shape::stride(inputShapeInfo);
    const T* plane = input + b * xs[0] + c * xs[1];
    const sd::LongType xsH = xs[2], xsW = xs[3];
    auto gather = [=] SD_DEVICE(sd::LongType py, sd::LongType px) -> T { return plane[py * xsH + px * xsW]; };

    T value;
    if (mode == 0) {  // Bilinear
        value = sdGridSampleBilinear2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
    } else if (mode == 1) {  // Nearest
        value = sdGridSampleNearest2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
    } else {  // Bicubic
        value = sdGridSampleBicubic2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
    }

    // output [N, C, outH, outW].
    const sd::LongType* zs = shape::stride(outputShapeInfo);
    output[b * zs[0] + c * zs[1] + h * zs[2] + w * zs[3]] = value;
}

template <typename T>
SD_KERNEL void gridSample3DKernel(const T* input, const sd::LongType* inputShapeInfo, const T* grid,
                                    const sd::LongType* gridShapeInfo, T* output,
                                    const sd::LongType* outputShapeInfo,
                                    int mode, int paddingMode, bool alignCorners,
                                    sd::LongType batchSize, sd::LongType channels,
                                    sd::LongType inD, sd::LongType inH, sd::LongType inW,
                                    sd::LongType outD, sd::LongType outH, sd::LongType outW) {
    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto totalElements = batchSize * channels * outD * outH * outW;

    if (tid >= totalElements) return;

    const auto b = tid / (channels * outD * outH * outW);
    const auto cdhw = tid % (channels * outD * outH * outW);
    const auto c = cdhw / (outD * outH * outW);
    const auto dhw = cdhw % (outD * outH * outW);
    const auto d = dhw / (outH * outW);
    const auto hw = dhw % (outH * outW);
    const auto h = hw / outW;
    const auto w = hw % outW;

    // grid [N, outD, outH, outW, 3].
    const sd::LongType* gs = shape::stride(gridShapeInfo);
    const T* gridAt = grid + b * gs[0] + d * gs[1] + h * gs[2] + w * gs[3];
    T gx = gridAt[0 * gs[4]];
    T gy = gridAt[1 * gs[4]];
    T gz = gridAt[2 * gs[4]];

    const T ix = sdGridSampleUnnormalize<T>(gx, inW, alignCorners);
    const T iy = sdGridSampleUnnormalize<T>(gy, inH, alignCorners);
    const T iz = sdGridSampleUnnormalize<T>(gz, inD, alignCorners);

    // input [N, C, D, H, W].
    const sd::LongType* xs = shape::stride(inputShapeInfo);
    const T* volume = input + b * xs[0] + c * xs[1];
    const sd::LongType xsD = xs[2], xsH = xs[3], xsW = xs[4];
    auto gather = [=] SD_DEVICE(sd::LongType pz, sd::LongType py, sd::LongType px) -> T {
        return volume[pz * xsD + py * xsH + px * xsW];
    };

    T value;
    if (mode == 1) {  // Nearest
        value = sdGridSampleNearest3D<T>(iz, iy, ix, inD, inH, inW, paddingMode, alignCorners, gather);
    } else {  // Bilinear (trilinear); bicubic has no 3D form, so it also takes this path.
        value = sdGridSampleTrilinear3D<T>(iz, iy, ix, inD, inH, inW, paddingMode, alignCorners, gather);
    }

    // output [N, C, outD, outH, outW].
    const sd::LongType* zs = shape::stride(outputShapeInfo);
    output[b * zs[0] + c * zs[1] + d * zs[2] + h * zs[3] + w * zs[4]] = value;
}

template <typename T>
static void gridSample2D_(LaunchContext* context, NDArray* input, NDArray* grid,
                           int mode, int paddingMode, bool alignCorners, NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto channels = input->sizeAt(1);
    const auto inH = input->sizeAt(2);
    const auto inW = input->sizeAt(3);
    const auto outH = grid->sizeAt(1);
    const auto outW = grid->sizeAt(2);

    const auto totalElements = batchSize * channels * outH * outW;
    const dim3 dims = getGridStrideLaunchDims("affine_grid", totalElements);
    const int blockSize = static_cast<int>(dims.y);
    const int numBlocks = (totalElements + blockSize - 1) / blockSize;

    gridSample2DKernel<T><<<numBlocks, blockSize, dims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(),
        reinterpret_cast<const T*>(grid->specialBuffer()), grid->specialShapeInfo(),
        reinterpret_cast<T*>(output->specialBuffer()), output->specialShapeInfo(),
        mode, paddingMode, alignCorners,
        batchSize, channels, inH, inW, outH, outW);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "gridSample2DKernel failed");
}

template <typename T>
static void gridSample3D_(LaunchContext* context, NDArray* input, NDArray* grid,
                           int mode, int paddingMode, bool alignCorners, NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto channels = input->sizeAt(1);
    const auto inD = input->sizeAt(2);
    const auto inH = input->sizeAt(3);
    const auto inW = input->sizeAt(4);
    const auto outD = grid->sizeAt(1);
    const auto outH = grid->sizeAt(2);
    const auto outW = grid->sizeAt(3);

    const auto totalElements = batchSize * channels * outD * outH * outW;
    const dim3 dims = getGridStrideLaunchDims("affine_grid", totalElements);
    const int blockSize = static_cast<int>(dims.y);
    const int numBlocks = (totalElements + blockSize - 1) / blockSize;

    gridSample3DKernel<T><<<numBlocks, blockSize, dims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(),
        reinterpret_cast<const T*>(grid->specialBuffer()), grid->specialShapeInfo(),
        reinterpret_cast<T*>(output->specialBuffer()), output->specialShapeInfo(),
        mode, paddingMode, alignCorners,
        batchSize, channels, inD, inH, inW, outD, outH, outW);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "gridSample3DKernel failed");
}

void gridSample(LaunchContext* context, NDArray* input, NDArray* grid,
                int mode, int paddingMode, bool alignCorners, NDArray* output) {
    bool is2D = input->rankOf() == 4;

    // Same as affineGrid: geometry validation before the bracket.
    (void)getGridStrideLaunchDims("affine_grid", 1);

    NDArray::prepareSpecialUse({output}, {input, grid});

    if (is2D) {
        BUILD_SINGLE_SELECTOR(input->dataType(), gridSample2D_,
                              (context, input, grid, mode, paddingMode, alignCorners, output),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(input->dataType(), gridSample3D_,
                              (context, input, grid, mode, paddingMode, alignCorners, output),
                              SD_FLOAT_TYPES);
    }

    NDArray::registerSpecialUse({output}, {input, grid});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
