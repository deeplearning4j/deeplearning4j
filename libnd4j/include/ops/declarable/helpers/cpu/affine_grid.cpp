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

#include <execution/Threads.h>
#include <helpers/LoopKind.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/affine_grid.h>
#include <ops/declarable/helpers/SpatialSamplingPrimitives.h>
#include <cmath>

namespace sd {
namespace ops {
namespace helpers {

// Every operand (theta, the grid, the input and the output) is addressed by its logical coordinates through its own
// shapeInfo strides, relative to its view-shifted buffer (bufferAsT already starts at the view's first element): a
// strided, permuted or offset view reads and writes the elements it names. A C-contiguous operand's strides give the
// dense offsets the helpers used before, so its arithmetic and results are unchanged.

template <typename T>
static void affineGrid2D_(LaunchContext* context, NDArray* theta, NDArray* size,
                           bool alignCorners, NDArray* output) {
    const auto batchSize = theta->sizeAt(0);
    const auto H = size->e<sd::LongType>(2);
    const auto W = size->e<sd::LongType>(3);

    auto thetaPtr = theta->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // theta [N, 2, 3], output [N, H, W, 2].
    const sd::LongType* ts = shape::stride(theta->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto h = start_y; h < stop_y; h++) {
                for (sd::LongType w = 0; w < W; w++) {
                    // Compute normalized coordinates
                    T y, x;
                    if (alignCorners) {
                        y = H > 1 ? static_cast<T>(2.0 * h / (H - 1) - 1.0) : static_cast<T>(0);
                        x = W > 1 ? static_cast<T>(2.0 * w / (W - 1) - 1.0) : static_cast<T>(0);
                    } else {
                        y = static_cast<T>((2.0 * h + 1.0) / H - 1.0);
                        x = static_cast<T>((2.0 * w + 1.0) / W - 1.0);
                    }

                    // Apply affine transformation: [x', y'] = theta @ [x, y, 1]^T over theta[b, :, :].
                    const T* thetaB = thetaPtr + b * ts[0];
                    T theta00 = thetaB[0 * ts[1] + 0 * ts[2]];
                    T theta01 = thetaB[0 * ts[1] + 1 * ts[2]];
                    T theta02 = thetaB[0 * ts[1] + 2 * ts[2]];
                    T theta10 = thetaB[1 * ts[1] + 0 * ts[2]];
                    T theta11 = thetaB[1 * ts[1] + 1 * ts[2]];
                    T theta12 = thetaB[1 * ts[1] + 2 * ts[2]];

                    T outX = theta00 * x + theta01 * y + theta02;
                    T outY = theta10 * x + theta11 * y + theta12;

                    // Output: [N, H, W, 2]
                    T* out = outputPtr + b * zs[0] + h * zs[1] + w * zs[2];
                    out[0 * zs[3]] = outX;
                    out[1 * zs[3]] = outY;
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, H, 1);
}

template <typename T>
static void affineGrid3D_(LaunchContext* context, NDArray* theta, NDArray* size,
                           bool alignCorners, NDArray* output) {
    const auto batchSize = theta->sizeAt(0);
    const auto D = size->e<sd::LongType>(2);
    const auto H = size->e<sd::LongType>(3);
    const auto W = size->e<sd::LongType>(4);

    auto thetaPtr = theta->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // theta [N, 3, 4], output [N, D, H, W, 3].
    const sd::LongType* ts = shape::stride(theta->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR_3D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto d = start_y; d < stop_y; d++) {
                for (auto h = start_z; h < stop_z; h++) {
                    for (sd::LongType w = 0; w < W; w++) {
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

                        // theta is [N, 3, 4]: theta(r, k) = theta[b, r, k].
                        const T* thetaB = thetaPtr + b * ts[0];
                        const auto th = [&](sd::LongType r, sd::LongType k) { return thetaB[r * ts[1] + k * ts[2]]; };
                        T outX = th(0, 0) * x + th(0, 1) * y + th(0, 2) * z + th(0, 3);
                        T outY = th(1, 0) * x + th(1, 1) * y + th(1, 2) * z + th(1, 3);
                        T outZ = th(2, 0) * x + th(2, 1) * y + th(2, 2) * z + th(2, 3);

                        // Output: [N, D, H, W, 3]
                        T* out = outputPtr + b * zs[0] + d * zs[1] + h * zs[2] + w * zs[3];
                        out[0 * zs[4]] = outX;
                        out[1 * zs[4]] = outY;
                        out[2 * zs[4]] = outZ;
                    }
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, D, 1, 0, H, 1);
}

void affineGrid(LaunchContext* context, NDArray* theta, NDArray* size,
                bool alignCorners, NDArray* output) {
    bool is2D = theta->sizeAt(1) == 2;

    if (is2D) {
        BUILD_SINGLE_SELECTOR(theta->dataType(), affineGrid2D_, (context, theta, size, alignCorners, output),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(theta->dataType(), affineGrid3D_, (context, theta, size, alignCorners, output),
                              SD_FLOAT_TYPES);
    }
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

    auto inputPtr = input->bufferAsT<T>();
    auto gridPtr = grid->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // input [N, C, H, W], grid [N, outH, outW, 2], output [N, C, outH, outW].
    const sd::LongType* xs = shape::stride(input->shapeInfo());
    const sd::LongType* gs = shape::stride(grid->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto h = start_y; h < stop_y; h++) {
                for (sd::LongType w = 0; w < outW; w++) {
                    // Get grid coordinates
                    const T* gridAt = gridPtr + b * gs[0] + h * gs[1] + w * gs[2];
                    T gx = gridAt[0 * gs[3]];
                    T gy = gridAt[1 * gs[3]];

                    // Denormalize coordinates (grid_sample's own unnormalize, shared with every mode/padding below).
                    const T ix = sdGridSampleUnnormalize<T>(gx, inW, alignCorners);
                    const T iy = sdGridSampleUnnormalize<T>(gy, inH, alignCorners);

                    for (sd::LongType c = 0; c < channels; c++) {
                        const T* plane = inputPtr + b * xs[0] + c * xs[1];
                        auto gather = [&](sd::LongType py, sd::LongType px) -> T {
                            return plane[py * xs[2] + px * xs[3]];
                        };

                        T value = static_cast<T>(0);
                        if (mode == 0) {  // Bilinear
                            value = sdGridSampleBilinear2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                        } else if (mode == 1) {  // Nearest
                            value = sdGridSampleNearest2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                        } else {  // Bicubic
                            value = sdGridSampleBicubic2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                        }

                        outputPtr[b * zs[0] + c * zs[1] + h * zs[2] + w * zs[3]] = value;
                    }
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, outH, 1);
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

    auto inputPtr = input->bufferAsT<T>();
    auto gridPtr = grid->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // input [N, C, D, H, W], grid [N, outD, outH, outW, 3], output [N, C, outD, outH, outW].
    const sd::LongType* xs = shape::stride(input->shapeInfo());
    const sd::LongType* gs = shape::stride(grid->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR_3D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto d = start_y; d < stop_y; d++) {
                for (auto h = start_z; h < stop_z; h++) {
                    for (sd::LongType w = 0; w < outW; w++) {
                        const T* gridAt = gridPtr + b * gs[0] + d * gs[1] + h * gs[2] + w * gs[3];
                        T gx = gridAt[0 * gs[4]];
                        T gy = gridAt[1 * gs[4]];
                        T gz = gridAt[2 * gs[4]];

                        const T ix = sdGridSampleUnnormalize<T>(gx, inW, alignCorners);
                        const T iy = sdGridSampleUnnormalize<T>(gy, inH, alignCorners);
                        const T iz = sdGridSampleUnnormalize<T>(gz, inD, alignCorners);

                        for (sd::LongType c = 0; c < channels; c++) {
                            const T* volume = inputPtr + b * xs[0] + c * xs[1];
                            auto gather = [&](sd::LongType pz, sd::LongType py, sd::LongType px) -> T {
                                return volume[pz * xs[2] + py * xs[3] + px * xs[4]];
                            };

                            T value;
                            if (mode == 1) {  // Nearest
                                value = sdGridSampleNearest3D<T>(iz, iy, ix, inD, inH, inW, paddingMode, alignCorners,
                                                                 gather);
                            } else {  // Bilinear (trilinear); bicubic has no 3D form, so it also takes this path.
                                value = sdGridSampleTrilinear3D<T>(iz, iy, ix, inD, inH, inW, paddingMode,
                                                                   alignCorners, gather);
                            }

                            outputPtr[b * zs[0] + c * zs[1] + d * zs[2] + h * zs[3] + w * zs[4]] = value;
                        }
                    }
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, outD, 1, 0, outH, 1);
}

void gridSample(LaunchContext* context, NDArray* input, NDArray* grid,
                int mode, int paddingMode, bool alignCorners, NDArray* output) {
    bool is2D = input->rankOf() == 4;

    if (is2D) {
        BUILD_SINGLE_SELECTOR(input->dataType(), gridSample2D_,
                              (context, input, grid, mode, paddingMode, alignCorners, output),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(input->dataType(), gridSample3D_,
                              (context, input, grid, mode, paddingMode, alignCorners, output),
                              SD_FLOAT_TYPES);
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
