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
//  @author raver119@gmail.com
//
#include <ops/declarable/helpers/flatten.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_flatten)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void flattenRunSpinOrParallel_(LongType xLength, Fn&& fn) {
  if (xLength <= 8192) {
    if (xLength > 0) fn(0, xLength);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType xLength;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->xLength / c->numTasks;
    const LongType rem = c->xLength % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (xLength <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({xLength, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, xLength, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(xLength, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, xLength, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, xLength, 1, std::min<LongType>(xLength, physMax));
}
}  // namespace

template <typename T>
static void flatten_(std::vector<NDArray *> &inputs, NDArray *output, const char order) {
  int numArrays = inputs.size();
  std::vector<sd::LongType> offsets(numArrays);
  sd::LongType cOffset = 0;

  // calculating offsets in output
  for (int e = 0; e < numArrays; e++) {
    offsets[e] = cOffset;
    cOffset += inputs[e]->lengthOf();
  }

  // actually transferring data
  for (sd::LongType e = 0; e < numArrays; e++) {
    auto z = reinterpret_cast<T *>(output->bufferWithOffset(offsets[e]));
    auto xBuffer = inputs[e]->bufferAsT<T>();
    auto xShapeInfo = inputs[e]->shapeInfo();

    // Cache shape-related values outside the inner loop
    const int xRank = shape::rank(xShapeInfo);
    const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
    const sd::LongType* xStride = shape::stride(xShapeInfo);
    const sd::LongType xLength = inputs[e]->lengthOf();
    if (xLength <= 0) continue;

    // Fast path: dense contiguous C-order (or F-order matching requested order) copies directly via memcpy.
    const bool denseMatch =
        (order == 'c' && inputs[e]->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(xShapeInfo))) ||
        (order == 'f' && inputs[e]->ordering() == 'f' && shape::strideDescendingCAscendingF(const_cast<LongType*>(xShapeInfo)));
    if (denseMatch) {
      const size_t totalBytes = static_cast<size_t>(xLength) * sizeof(T);
      if (totalBytes <= 262144u) {
        std::memcpy(z, xBuffer, totalBytes);
      } else {
        flattenRunSpinOrParallel_(xLength, [&](LongType start, LongType stop) {
          std::memcpy(z + start, xBuffer + start, static_cast<size_t>(stop - start) * sizeof(T));
        });
      }
      continue;
    }

    flattenRunSpinOrParallel_(xLength, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; i++) {
        sd::LongType xOffset;
        sd::LongType xCoords[SD_MAX_RANK];

        if (order == 'f') {
          // F-order: decompose linear index with dim 0 as fastest (LSB first)
          sd::LongType idx = i;
          for (int d = 0; d < xRank; d++) {
            xCoords[d] = idx % xShape[d];
            idx /= xShape[d];
          }
        } else {
          // C-order: decompose linear index with last dim as fastest
          INDEX2COORDS(i, xRank, xShape, xCoords);
        }
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);

        z[i] = xBuffer[xOffset];
      }
    });
  }

}
void flatten(sd::LaunchContext *context, std::vector<NDArray *> &inputs, NDArray *output, char order) {
  BUILD_SINGLE_SELECTOR(output->dataType(), flatten_, (inputs, output, order), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif