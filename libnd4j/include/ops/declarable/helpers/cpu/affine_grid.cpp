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
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

template <typename Fn>
void affineGridRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 4096) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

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
    if (batchSize <= 0 || H <= 0 || W <= 0) return;

    auto thetaPtr = theta->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // theta [N, 2, 3], output [N, H, W, 2].
    const sd::LongType* ts = shape::stride(theta->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());
    const sd::LongType ts0 = ts[0], ts1 = ts[1], ts2 = ts[2];
    const sd::LongType zs0 = zs[0], zs1 = zs[1], zs2 = zs[2], zs3 = zs[3];

    const sd::LongType totalRows = batchSize * H;
    affineGridRunSpinOrParallel_(totalRows, totalRows * W, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType cachedB = -1;
        T theta00 = static_cast<T>(0), theta01 = static_cast<T>(0), theta02 = static_cast<T>(0);
        T theta10 = static_cast<T>(0), theta11 = static_cast<T>(0), theta12 = static_cast<T>(0);
        for (sd::LongType bh = start; bh < stop; ++bh) {
            const sd::LongType b = bh / H;
            const sd::LongType h = bh % H;
            if (b != cachedB) {
                cachedB = b;
                const T* thetaB = thetaPtr + b * ts0;
                theta00 = thetaB[0 * ts1 + 0 * ts2];
                theta01 = thetaB[0 * ts1 + 1 * ts2];
                theta02 = thetaB[0 * ts1 + 2 * ts2];
                theta10 = thetaB[1 * ts1 + 0 * ts2];
                theta11 = thetaB[1 * ts1 + 1 * ts2];
                theta12 = thetaB[1 * ts1 + 2 * ts2];
            }
            const T y = alignCorners
                            ? (H > 1 ? static_cast<T>(2.0 * h / (H - 1) - 1.0) : static_cast<T>(0))
                            : static_cast<T>((2.0 * h + 1.0) / H - 1.0);
            const T t01y = theta01 * y;
            const T t11y = theta11 * y;
            T* outRow = outputPtr + b * zs0 + h * zs1;
            if (alignCorners) {
                for (sd::LongType w = 0; w < W; ++w) {
                    const T x = W > 1 ? static_cast<T>(2.0 * w / (W - 1) - 1.0) : static_cast<T>(0);
                    T* out = outRow + w * zs2;
                    out[0] = (theta00 * x + t01y) + theta02;
                    out[zs3] = (theta10 * x + t11y) + theta12;
                }
            } else {
                for (sd::LongType w = 0; w < W; ++w) {
                    const T x = static_cast<T>((2.0 * w + 1.0) / W - 1.0);
                    T* out = outRow + w * zs2;
                    out[0] = (theta00 * x + t01y) + theta02;
                    out[zs3] = (theta10 * x + t11y) + theta12;
                }
            }
        }
    });
}

template <typename T>
static void affineGrid3D_(LaunchContext* context, NDArray* theta, NDArray* size,
                           bool alignCorners, NDArray* output) {
    const auto batchSize = theta->sizeAt(0);
    const auto D = size->e<sd::LongType>(2);
    const auto H = size->e<sd::LongType>(3);
    const auto W = size->e<sd::LongType>(4);
    if (batchSize <= 0 || D <= 0 || H <= 0 || W <= 0) return;

    auto thetaPtr = theta->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // theta [N, 3, 4], output [N, D, H, W, 3].
    const sd::LongType* ts = shape::stride(theta->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());
    const sd::LongType ts0 = ts[0], ts1 = ts[1], ts2 = ts[2];
    const sd::LongType zs0 = zs[0], zs1 = zs[1], zs2 = zs[2], zs3 = zs[3], zs4 = zs[4];

    const sd::LongType dh = D * H;
    const sd::LongType totalRows = batchSize * dh;
    affineGridRunSpinOrParallel_(totalRows, totalRows * W, [=](sd::LongType start, sd::LongType stop) {
        sd::LongType cachedB = -1;
        T th00 = static_cast<T>(0), th01 = static_cast<T>(0), th02 = static_cast<T>(0), th03 = static_cast<T>(0);
        T th10 = static_cast<T>(0), th11 = static_cast<T>(0), th12 = static_cast<T>(0), th13 = static_cast<T>(0);
        T th20 = static_cast<T>(0), th21 = static_cast<T>(0), th22 = static_cast<T>(0), th23 = static_cast<T>(0);
        for (sd::LongType bdh = start; bdh < stop; ++bdh) {
            const sd::LongType b = bdh / dh;
            const sd::LongType rem = bdh % dh;
            const sd::LongType d = rem / H;
            const sd::LongType h = rem % H;
            if (b != cachedB) {
                cachedB = b;
                const T* tb = thetaPtr + b * ts0;
                th00 = tb[0 * ts1 + 0 * ts2]; th01 = tb[0 * ts1 + 1 * ts2]; th02 = tb[0 * ts1 + 2 * ts2]; th03 = tb[0 * ts1 + 3 * ts2];
                th10 = tb[1 * ts1 + 0 * ts2]; th11 = tb[1 * ts1 + 1 * ts2]; th12 = tb[1 * ts1 + 2 * ts2]; th13 = tb[1 * ts1 + 3 * ts2];
                th20 = tb[2 * ts1 + 0 * ts2]; th21 = tb[2 * ts1 + 1 * ts2]; th22 = tb[2 * ts1 + 2 * ts2]; th23 = tb[2 * ts1 + 3 * ts2];
            }
            const T z = alignCorners
                            ? (D > 1 ? static_cast<T>(2.0 * d / (D - 1) - 1.0) : static_cast<T>(0))
                            : static_cast<T>((2.0 * d + 1.0) / D - 1.0);
            const T y = alignCorners
                            ? (H > 1 ? static_cast<T>(2.0 * h / (H - 1) - 1.0) : static_cast<T>(0))
                            : static_cast<T>((2.0 * h + 1.0) / H - 1.0);
            const T t01y = th01 * y, t02z = th02 * z;
            const T t11y = th11 * y, t12z = th12 * z;
            const T t21y = th21 * y, t22z = th22 * z;
            T* outRow = outputPtr + b * zs0 + d * zs1 + h * zs2;
            for (sd::LongType w = 0; w < W; ++w) {
                const T x = alignCorners
                                ? (W > 1 ? static_cast<T>(2.0 * w / (W - 1) - 1.0) : static_cast<T>(0))
                                : static_cast<T>((2.0 * w + 1.0) / W - 1.0);
                T* out = outRow + w * zs3;
                out[0] = ((th00 * x + t01y) + t02z) + th03;
                out[zs4] = ((th10 * x + t11y) + t12z) + th13;
                out[2 * zs4] = ((th20 * x + t21y) + t22z) + th23;
            }
        }
    });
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
    if (batchSize <= 0 || channels <= 0 || outH <= 0 || outW <= 0) return;

    auto inputPtr = input->bufferAsT<T>();
    auto gridPtr = grid->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // input [N, C, H, W], grid [N, outH, outW, 2], output [N, C, outH, outW].
    const sd::LongType* xs = shape::stride(input->shapeInfo());
    const sd::LongType* gs = shape::stride(grid->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());
    const sd::LongType xs0 = xs[0], xs1 = xs[1], xs2 = xs[2], xs3 = xs[3];
    const sd::LongType gs0 = gs[0], gs1 = gs[1], gs2 = gs[2], gs3 = gs[3];
    const sd::LongType zs0 = zs[0], zs1 = zs[1], zs2 = zs[2], zs3 = zs[3];

    const sd::LongType totalRows = batchSize * outH;
    affineGridRunSpinOrParallel_(totalRows, totalRows * outW * channels, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType bh = start; bh < stop; ++bh) {
            const sd::LongType b = bh / outH;
            const sd::LongType h = bh % outH;
            const T* inputB = inputPtr + b * xs0;
            const T* gridRow = gridPtr + b * gs0 + h * gs1;
            T* outB = outputPtr + b * zs0 + h * zs2;
            for (sd::LongType w = 0; w < outW; ++w) {
                const T* gridAt = gridRow + w * gs2;
                const T ix = sdGridSampleUnnormalize<T>(gridAt[0], inW, alignCorners);
                const T iy = sdGridSampleUnnormalize<T>(gridAt[gs3], inH, alignCorners);
                T* outCol = outB + w * zs3;

                if (mode == 0) {
                    for (sd::LongType c = 0; c < channels; ++c) {
                        const T* plane = inputB + c * xs1;
                        auto gather = [&](sd::LongType py, sd::LongType px) -> T {
                            return plane[py * xs2 + px * xs3];
                        };
                        outCol[c * zs1] = sdGridSampleBilinear2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                    }
                } else if (mode == 1) {
                    for (sd::LongType c = 0; c < channels; ++c) {
                        const T* plane = inputB + c * xs1;
                        auto gather = [&](sd::LongType py, sd::LongType px) -> T {
                            return plane[py * xs2 + px * xs3];
                        };
                        outCol[c * zs1] = sdGridSampleNearest2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                    }
                } else {
                    for (sd::LongType c = 0; c < channels; ++c) {
                        const T* plane = inputB + c * xs1;
                        auto gather = [&](sd::LongType py, sd::LongType px) -> T {
                            return plane[py * xs2 + px * xs3];
                        };
                        outCol[c * zs1] = sdGridSampleBicubic2D<T>(iy, ix, inH, inW, paddingMode, alignCorners, gather);
                    }
                }
            }
        }
    });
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
    if (batchSize <= 0 || channels <= 0 || outD <= 0 || outH <= 0 || outW <= 0) return;

    auto inputPtr = input->bufferAsT<T>();
    auto gridPtr = grid->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    // input [N, C, D, H, W], grid [N, outD, outH, outW, 3], output [N, C, outD, outH, outW].
    const sd::LongType* xs = shape::stride(input->shapeInfo());
    const sd::LongType* gs = shape::stride(grid->shapeInfo());
    const sd::LongType* zs = shape::stride(output->shapeInfo());
    const sd::LongType xs0 = xs[0], xs1 = xs[1], xs2 = xs[2], xs3 = xs[3], xs4 = xs[4];
    const sd::LongType gs0 = gs[0], gs1 = gs[1], gs2 = gs[2], gs3 = gs[3], gs4 = gs[4];
    const sd::LongType zs0 = zs[0], zs1 = zs[1], zs2 = zs[2], zs3 = zs[3], zs4 = zs[4];

    const sd::LongType dh = outD * outH;
    const sd::LongType totalRows = batchSize * dh;
    affineGridRunSpinOrParallel_(totalRows, totalRows * outW * channels, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType bdh = start; bdh < stop; ++bdh) {
            const sd::LongType b = bdh / dh;
            const sd::LongType rem = bdh % dh;
            const sd::LongType d = rem / outH;
            const sd::LongType h = rem % outH;
            const T* inputB = inputPtr + b * xs0;
            const T* gridRow = gridPtr + b * gs0 + d * gs1 + h * gs2;
            T* outB = outputPtr + b * zs0 + d * zs2 + h * zs3;
            for (sd::LongType w = 0; w < outW; ++w) {
                const T* gridAt = gridRow + w * gs3;
                const T ix = sdGridSampleUnnormalize<T>(gridAt[0], inW, alignCorners);
                const T iy = sdGridSampleUnnormalize<T>(gridAt[gs4], inH, alignCorners);
                const T iz = sdGridSampleUnnormalize<T>(gridAt[2 * gs4], inD, alignCorners);
                T* outCol = outB + w * zs4;

                if (mode == 1) {
                    for (sd::LongType c = 0; c < channels; ++c) {
                        const T* volume = inputB + c * xs1;
                        auto gather = [&](sd::LongType pz, sd::LongType py, sd::LongType px) -> T {
                            return volume[pz * xs2 + py * xs3 + px * xs4];
                        };
                        outCol[c * zs1] = sdGridSampleNearest3D<T>(iz, iy, ix, inD, inH, inW, paddingMode, alignCorners, gather);
                    }
                } else {
                    for (sd::LongType c = 0; c < channels; ++c) {
                        const T* volume = inputB + c * xs1;
                        auto gather = [&](sd::LongType pz, sd::LongType py, sd::LongType px) -> T {
                            return volume[pz * xs2 + py * xs3 + px * xs4];
                        };
                        outCol[c * zs1] = sdGridSampleTrilinear3D<T>(iz, iy, ix, inD, inH, inW, paddingMode, alignCorners, gather);
                    }
                }
            }
        }
    });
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
