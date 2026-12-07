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
//
//
#include <algorithm>
#include <cstring>
#include <execution/Threads.h>
#include <ops/declarable/helpers/s_t_d.h>
#include <system/Environment.h>
#if NOT_EXCLUDED(OP_space_to_depth)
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
void runStdRows_(LongType rows, LongType rowElems, Fn&& fn) {
  if (rows <= 0) return;
  if (rows == 1 || rows * rowElems <= 8192) {
    fn(0, rows);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const LongType minChunk = std::max<LongType>(1, 8192 / std::max<LongType>(1, rowElems));
  const LongType byChunk = std::max<LongType>(1, (rows + minChunk - 1) / minChunk);
  const int workers = static_cast<int>(std::min<LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, rows);
    return;
  }
  struct Ctx {
    LongType rows;
    int workers;
    Fn* fn;
  };
  Ctx ctx{rows, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const LongType s = (static_cast<LongType>(tid) * c->rows) / c->workers;
    const LongType e = (static_cast<LongType>(tid + 1) * c->rows) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

template <typename T>
static void _spaceTodepth_(NDArray&input, NDArray *output, int block_size, bool isNHWC) {
  auto input_ptr = reinterpret_cast<T const *>(input.buffer());
  auto output_ptr = reinterpret_cast<T *>(output->buffer());
  const auto input_stride = shape::stride(input.shapeInfo());
  const auto output_stride = shape::stride(output->shapeInfo());

  const LongType batch_size = input.sizeAt(0);
  const LongType input_depth = isNHWC ? input.sizeAt(3) : input.sizeAt(1);
  const LongType input_height = isNHWC ? input.sizeAt(1) : input.sizeAt(2);
  const LongType input_width = isNHWC ? input.sizeAt(2) : input.sizeAt(3);

  const LongType output_height = isNHWC ? output->sizeAt(1) : output->sizeAt(2);
  const LongType output_width = isNHWC ? output->sizeAt(2) : output->sizeAt(3);

  const LongType inS0 = input_stride[0], inS1 = input_stride[1], inS2 = input_stride[2], inS3 = input_stride[3];
  const LongType outS0 = output_stride[0], outS1 = output_stride[1], outS2 = output_stride[2], outS3 = output_stride[3];

  if (isNHWC) {
    const LongType totalRows = batch_size * input_height;
    const bool unitDepth = (inS3 == 1 && outS3 == 1);
    const size_t copyBytes = static_cast<size_t>(input_depth) * sizeof(T);
    runStdRows_(totalRows, input_width * input_depth, [&](LongType r0, LongType r1) {
      for (LongType row = r0; row < r1; ++row) {
        const LongType b = row / input_height;
        const LongType h = row % input_height;
        const LongType out_h = h / block_size;
        const LongType offset_h = h % block_size;
        const LongType inBaseH = b * inS0 + h * inS1;
        const LongType outBaseH = b * outS0 + out_h * outS1;
        const LongType dBaseH = offset_h * block_size * input_depth;
        if (unitDepth) {
          for (LongType out_w = 0; out_w < output_width; ++out_w) {
            T* dstPix = output_ptr + outBaseH + out_w * outS2 + dBaseH;
            const LongType wBase = out_w * block_size;
            for (int ow = 0; ow < block_size; ++ow) {
              std::memcpy(dstPix + static_cast<LongType>(ow) * input_depth,
                          input_ptr + inBaseH + (wBase + ow) * inS2, copyBytes);
            }
          }
        } else {
          for (LongType out_w = 0; out_w < output_width; ++out_w) {
            const LongType outBaseW = outBaseH + out_w * outS2;
            const LongType wBase = out_w * block_size;
            for (int ow = 0; ow < block_size; ++ow) {
              const LongType offset_d = dBaseH + static_cast<LongType>(ow) * input_depth;
              const LongType inBaseW = inBaseH + (wBase + ow) * inS2;
              for (LongType d = 0; d < input_depth; ++d) {
                output_ptr[outBaseW + (d + offset_d) * outS3] = input_ptr[inBaseW + d * inS3];
              }
            }
          }
        }
      }
    });
  } else {
    const LongType totalPlanes = batch_size * input_depth;
    const LongType planeElems = input_height * input_width;
    runStdRows_(totalPlanes, planeElems, [&](LongType p0, LongType p1) {
      for (LongType p = p0; p < p1; ++p) {
        const LongType n = p / input_depth;
        const LongType iC = p % input_depth;
        const LongType inBaseC = n * inS0 + iC * inS1;
        const LongType outBaseN = n * outS0;
        for (int bY = 0; bY < block_size; ++bY) {
          for (int bX = 0; bX < block_size; ++bX) {
            const LongType oC = (bY * block_size + bX) * input_depth + iC;
            T* dstPlane = output_ptr + outBaseN + oC * outS1;
            for (LongType oY = 0; oY < output_height; ++oY) {
              const T* srcRow = input_ptr + inBaseC + (oY * block_size + bY) * inS2 + bX * inS3;
              T* dstRow = dstPlane + oY * outS2;
              const LongType srcStep = static_cast<LongType>(block_size) * inS3;
              if (outS3 == 1) {
                for (LongType oX = 0; oX < output_width; ++oX) {
                  dstRow[oX] = srcRow[oX * srcStep];
                }
              } else {
                for (LongType oX = 0; oX < output_width; ++oX) {
                  dstRow[oX * outS3] = srcRow[oX * srcStep];
                }
              }
            }
          }
        }
      }
    });
  }
}

void _spaceTodepth(sd::LaunchContext *context, NDArray&input, NDArray *output, int block_size, bool isNHWC) {
  NDArray::preparePrimaryUse({output}, {&input});
  BUILD_SINGLE_SELECTOR(input.dataType(), _spaceTodepth_, (input, output, block_size, isNHWC), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({output}, {&input});
}

BUILD_SINGLE_TEMPLATE( void _spaceTodepth_,
                      (NDArray&input, NDArray *output, int block_size, bool isNHWC), SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif