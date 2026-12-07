/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author AbdelRauf
//
#include <algorithm>
#include <execution/ThreadPool.h>
#include <execution/Threads.h>
#include <helpers/LoopsCoordsHelper.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>

#if NOT_EXCLUDED(OP_compare_and_bitpack)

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
void runBitpackRange_(sd::LongType n, Fn&& fn) {
  if (n <= 0) return;
  if (n <= 4096) {
    fn(0, n);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType byChunk = std::max<sd::LongType>(1, (n + 4095) / 4096);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, n);
    return;
  }
  struct Ctx {
    sd::LongType n;
    int workers;
    Fn* fn;
  };
  Ctx ctx{n, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->n) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->n) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

template <typename X>
uint8_t pack(const X* buff, const X& threshold) {
  uint8_t res;
  res = (buff[0] > threshold) << 7;
  res = res | ((buff[1] > threshold) << 6);
  res = res | ((buff[2] > threshold) << 5);
  res = res | ((buff[3] > threshold) << 4);
  res = res | ((buff[4] > threshold) << 3);
  res = res | ((buff[5] > threshold) << 2);
  res = res | ((buff[6] > threshold) << 1);
  res = res | (buff[7] > threshold);
  return res;
}

template <>
uint8_t pack<bool>(const bool* buff, const bool& threshold) {
  // ignore threshold
  uint8_t res;
  res = buff[0] << 7;
  res = res | (buff[1] << 6);
  res = res | (buff[2] << 5);
  res = res | (buff[3] << 4);
  res = res | (buff[4] << 3);
  res = res | (buff[5] << 2);
  res = res | (buff[6] << 1);
  res = res | buff[7];
  return res;
}

template <typename X>
uint8_t pack(const X* buff, int stride, const X& threshold) {
  uint8_t res;
  res = (buff[0] > threshold) << 7;
  res = res | ((buff[1 * stride] > threshold) << 6);
  res = res | ((buff[2 * stride] > threshold) << 5);
  res = res | ((buff[3 * stride] > threshold) << 4);
  res = res | ((buff[4 * stride] > threshold) << 3);
  res = res | ((buff[5 * stride] > threshold) << 2);
  res = res | ((buff[6 * stride] > threshold) << 1);
  res = res | (buff[7 * stride] > threshold);
  return res;
}

template <>
uint8_t pack<bool>(const bool* buff, int stride, const bool& threshold) {
  // ignore threshold
  uint8_t res;
  res = buff[0] << 7;
  res = res | (buff[1 * stride] << 6);
  res = res | (buff[2 * stride] << 5);
  res = res | (buff[3 * stride] << 4);
  res = res | (buff[4 * stride] << 3);
  res = res | (buff[5 * stride] << 2);
  res = res | (buff[6 * stride] << 1);
  res = res | buff[7 * stride];
  return res;
}
template <typename X>
void compareAndBitpack_(NDArray& input, NDArray& thresholdScalar, NDArray& output) {
  auto rank = input.rankOf();
  X threshold = thresholdScalar.e<X>(0);
  auto buff = input.bufferAsT<X>();
  uint8_t* outBuff = output.bufferAsT<uint8_t>();
  const sd::LongType outLen = output.lengthOf();
  if (outLen <= 0) return;

  // the elements of a dense C-order array are its memory in order
  if (shape::isDenseRowMajor(input.shapeInfo()) && shape::isDenseRowMajor(output.shapeInfo())) {
    runBitpackRange_(outLen, [&](sd::LongType start, sd::LongType stop) {
      auto outBuffPart = outBuff + start;
      auto buffPart = buff + start * 8;
      auto len = stop - start;
      for (sd::LongType i = 0; i < len; ++i) {
        outBuffPart[i] = pack<X>(&(buffPart[8 * i]), threshold);
      }
    });
  } else {
    auto inShapes = input.shapeOf();
    auto outShapes = output.shapeOf();
    auto inStrides = input.stridesOf();
    auto outStrides = output.stridesOf();

    if (rank == 1) {
      auto inLastStride = inStrides[rank - 1];
      auto outLastStride = outStrides[rank - 1];
      runBitpackRange_(outLen, [&](sd::LongType start, sd::LongType stop) {
        auto buffPart = buff + start * 8 * inLastStride;
        auto outBuffPart = outBuff + start * outLastStride;
        auto len = stop - start;
        for (sd::LongType i = 0; i < len; ++i) {
          *outBuffPart = pack<X>(buffPart, inLastStride, threshold);
          buffPart += 8 * inLastStride;
          outBuffPart += outLastStride;
        }
      });
    } else {
      // if output shape is {n1, n2, n3} then input shape is { n1. n2, n3 * 8}
      // therefore we can split input shape  {n1, n2, n3 , 8} and correct its stride
      // as we do not need last shape info. lets just extend and correct its stride
      sd::LongType extendedStrides[SD_MAX_RANK];
      for (int i = 0; i < rank; i++) {
        extendedStrides[i] = inStrides[i];
      }
      // lets correct new stride
      extendedStrides[rank - 1] = 8 * inStrides[rank - 1];
      extendedStrides[rank] = inStrides[rank - 1];
      // general case: every output byte is found from its own coordinates through the strides of both arrays, so any
      // layout (F order, a view) is packed as it is
      runBitpackRange_(outLen, [&](sd::LongType start, sd::LongType stop) {
        sd::LongType coords[SD_MAX_RANK] = {};
        // its extended as {rank+1} so extendedStrides[rank] is valid
        auto innermostStride = extendedStrides[rank];
        for (sd::LongType k = start; k < stop; k++) {
          // here last dimension will not be in coords. this way output shape and input shapes are equal
          INDEX2COORDS(k, rank, outShapes, coords);
          sd::LongType inOffset, outOffset;
          COORDS2INDEX(rank, extendedStrides, coords, inOffset);
          COORDS2INDEX(rank, outStrides, coords, outOffset);
          outBuff[outOffset] = pack<X>(&(buff[inOffset]), innermostStride, threshold);
        }
      });
    }
  }
}

/////////////////////////////////////////////////////////////
void compareAndBitpack(sd::graph::Context& block, NDArray& input, NDArray& threshold, NDArray& output) {
  BUILD_SINGLE_SELECTOR(input.dataType(), compareAndBitpack_, (input, threshold, output), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void compareAndBitpack_,
                      (NDArray& input, NDArray& threshold, NDArray& output), SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif