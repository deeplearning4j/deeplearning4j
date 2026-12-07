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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 18.04.2018
//

#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/meshgrid.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#if NOT_EXCLUDED(OP_meshgrid)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool meshIsDenseC_(NDArray* arr) {
  if (arr == nullptr) return false;
  const LongType* si = arr->shapeInfo();
  if (shape::order(si) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
  const int r = shape::rank(si);
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
static void meshRunSpinOrParallel_(LongType totalItems, LongType workBytes, Fn&& runRange) {
  if (totalItems <= 0) return;
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (totalItems <= 1 || workBytes < 32768 || maxMaster <= 1) {
    runRange(0, totalItems);
    return;
  }
  const bool useWide = (workBytes >= 262144);
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<LongType>(
      totalItems, std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
      FnT* fn;
      LongType total;
      int workers;
    } ctx{&runRange, totalItems, nW};
    auto spinFn = +[](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(tid) * c->total) / c->workers;
      const LongType s1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
  samediff::Threads::parallel_tad(func, 0, totalItems);
}
}  // namespace

//////////////////////////////////////////////////////////////////////////

void meshgrid(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, const std::vector<NDArray*>& outArrs,
              const bool swapFirst2Dims) {
  const int rank = static_cast<int>(inArrs.size());
  int inIndices[SD_MAX_RANK];
  std::iota(inIndices, inIndices + rank, 0);
  if (swapFirst2Dims && rank > 1) {
    inIndices[0] = 1;
    inIndices[1] = 0;
  }

  for (int i = 0; i < rank; ++i) {
    NDArray* in = inArrs[static_cast<size_t>(i)];
    NDArray* out = outArrs[static_cast<size_t>(i)];
    if (out->lengthOf() == 0) continue;
    const int axis = inIndices[i];
    if (out->dataType() == in->dataType() && out->rankOf() == rank && meshIsDenseC_(out) && meshIsDenseC_(in) &&
        in->lengthOf() == out->sizeAt(axis) && in->dataBuffer() != out->dataBuffer()) {
      const size_t elemBytes = out->sizeOfT();
      const LongType axisLen = out->sizeAt(axis);
      LongType outerCount = 1;
      for (int d = 0; d < axis; ++d) outerCount *= out->sizeAt(d);
      LongType innerCount = 1;
      for (int d = axis + 1; d < rank; ++d) innerCount *= out->sizeAt(d);

      const uint8_t* inBytes = reinterpret_cast<const uint8_t*>(in->buffer());
      uint8_t* outBytes = reinterpret_cast<uint8_t*>(out->buffer());
      const size_t tileBytes = static_cast<size_t>(axisLen * innerCount) * elemBytes;

      if (innerCount == 1) {
        meshRunSpinOrParallel_(outerCount, static_cast<LongType>(outerCount * tileBytes),
                               [&](LongType o0, LongType o1) {
          for (LongType o = o0; o < o1; ++o) {
            std::memcpy(outBytes + static_cast<size_t>(o) * tileBytes, inBytes, tileBytes);
          }
        });
      } else {
        // Fill tile 0 first, then replicate tile 0 across outerCount-1 remaining outer blocks.
        const size_t innerBytes = static_cast<size_t>(innerCount) * elemBytes;
        meshRunSpinOrParallel_(axisLen, static_cast<LongType>(tileBytes), [&](LongType a0, LongType a1) {
          for (LongType a = a0; a < a1; ++a) {
            const uint8_t* srcElem = inBytes + static_cast<size_t>(a) * elemBytes;
            uint8_t* dstRun = outBytes + static_cast<size_t>(a) * innerBytes;
            if (elemBytes == 4) {
              uint32_t v;
              std::memcpy(&v, srcElem, 4);
              uint32_t* p = reinterpret_cast<uint32_t*>(dstRun);
              for (LongType k = 0; k < innerCount; ++k) p[k] = v;
            } else if (elemBytes == 8) {
              uint64_t v;
              std::memcpy(&v, srcElem, 8);
              uint64_t* p = reinterpret_cast<uint64_t*>(dstRun);
              for (LongType k = 0; k < innerCount; ++k) p[k] = v;
            } else if (elemBytes == 2) {
              uint16_t v;
              std::memcpy(&v, srcElem, 2);
              uint16_t* p = reinterpret_cast<uint16_t*>(dstRun);
              for (LongType k = 0; k < innerCount; ++k) p[k] = v;
            } else if (elemBytes == 1) {
              std::memset(dstRun, srcElem[0], static_cast<size_t>(innerCount));
            } else {
              for (LongType k = 0; k < innerCount; ++k) {
                std::memcpy(dstRun + static_cast<size_t>(k) * elemBytes, srcElem, elemBytes);
              }
            }
          }
        });
        if (outerCount > 1) {
          meshRunSpinOrParallel_(outerCount - 1, static_cast<LongType>((outerCount - 1) * tileBytes),
                                 [&](LongType o0, LongType o1) {
            for (LongType o = o0; o < o1; ++o) {
              std::memcpy(outBytes + static_cast<size_t>(o + 1) * tileBytes, outBytes, tileBytes);
            }
          });
        }
      }
      continue;
    }

    auto list = out->allTensorsAlongDimension({axis});
    for (int j = 0; j < list.size(); ++j) list.at(j)->assign(in);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif