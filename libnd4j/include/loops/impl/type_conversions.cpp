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
// Created by raver on 6/12/2018.
//
#include <execution/Threads.h>
#include <helpers/OmpLaunchHelper.h>
#include <loops/type_conversions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

namespace sd {

template <typename T>
SD_HOST void TypeCast::convertFromQuantized(Pointer *extras, void *dx, LongType N, void *dz) {
  //
  auto z = reinterpret_cast<T *>(dz);

  auto fx = reinterpret_cast<float *>(dx);
  auto amin = sd::math::sd_abs<float,float>(fx[0]);
  auto amax = sd::math::sd_abs<float,float>(fx[1]);

  auto x = reinterpret_cast<char *>(dx) + 8;

  for (LongType e = 0; e < N; e++) {
    z[e] = sd::sd_cast<float, T>(static_cast<float>(x[e]) / static_cast<float>(DataTypeUtils::max<int8_t>()) *
                          sd::math::sd_max(amin, amax));
  }
}

template <typename T>
SD_HOST void TypeCast::convertToQuantized(Pointer *extras, void *dx, LongType N, void *dz) {
  // find min/max first

  auto x = reinterpret_cast<T *>(dx);
  auto z = reinterpret_cast<char *>(dz);

  T mn = DataTypeUtils::max<T>();
  T mx = -DataTypeUtils::max<T>();

  for (LongType e = 0; e < N; e++) {
    T v = x[e];
    if (v < mn) mn = v;

    if (v > mx) mx = v;
  }

  // we shift by 2 fp32 elements
  auto rz = z + 8;

  //
  auto fz = reinterpret_cast<float *>(z);

  float max = static_cast<float>(mx);
  float min = static_cast<float>(mn);

  int max_byte = static_cast<int>(DataTypeUtils::max<int8_t>());
  fz[0] = min;
  fz[1] = max;

  auto amax = sd::math::sd_abs<float,float>(max);
  auto amin = sd::math::sd_abs<float,float>(min);

  // now we actually apply quantization
  auto func = PRAGMA_THREADS_FOR {
    for (auto e = start; e < stop; e++) {
      rz[e] = static_cast<char>(sd::math::sd_round<float, char>(1.0f * static_cast<float>(x[e]) /
                                                                sd::math::sd_max(amax, amin) * max_byte));
    }
  };

  samediff::Threads::parallel_for(func, 0, N);
}

template <typename T>
void TypeCast::convertToThreshold(Pointer *extras, void *dx, LongType N, void *dz) {
  // we suppose that first 4 bytes are integer, second 4 bytes are float
  // integer: enc length
  // integer: dec length
  // float: threshold
  FloatBits fb;
  auto x = reinterpret_cast<T *>(dx);
  auto z = reinterpret_cast<int *>(dz);
  int limit = z[0];
  fb.i_ = z[2];
  float threshold = fb.f_;

  // The decoded-length header field is int (4 bytes) per the binary protocol.
  auto l = static_cast<int>(N);
  z[1] = l;

#ifdef _OPENMP
  int threads = OmpLaunchHelper::betterThreads(N);
  auto span = OmpLaunchHelper::betterSpan(N, threads);
#else
  int threads = 1;
  auto span = N;
#endif

  T tt = static_cast<T>(threshold);
  T mtt = -tt;

  // we use 3 as offset, since first 12 bytes are occupied with header
  int flimit = limit + 4;
  volatile int cnt = 4;
  volatile bool flag = false;
  auto encode = PRAGMA_THREADS_DO {
    int tid = static_cast<int>(thread_id);
    int start = span * tid;
    int stop = span * (tid + 1);
    if (stop > l) stop = l;

    for (int e = start; e < stop; e++) {
      bool flag_load;
      PRAGMA_OMP_ATOMIC_ARGS(read)
      flag_load = flag;
      if (flag_load) break;

      T cUpd = x[e];
      if (cUpd >= tt) {
        int idx;
        PRAGMA_OMP_ATOMIC_ARGS(capture)
        idx = cnt++;

        if (idx >= flimit) {
          PRAGMA_OMP_ATOMIC_ARGS(write)
          flag = true;
          break;
        }

        z[idx] = e + 1;
        x[e] -= tt;
      } else if (cUpd <= mtt) {
        int idx;
        PRAGMA_OMP_ATOMIC_ARGS(capture)
        idx = cnt++;

        if (idx >= flimit) {
          PRAGMA_OMP_ATOMIC_ARGS(write)
          flag = true;
          break;
        }

        z[idx] = -e - 1;
        x[e] += tt;
      }
    }
  };
  samediff::Threads::parallel_do(encode, threads);

  // Publish the number of entries actually written: the caller's limit is only a capacity, and
  // cnt may overshoot flimit by the thread that tripped the flag. Decoders read z[0] as the count,
  // so a stale capacity would make them consume unwritten slots.
  const int written = static_cast<int>(cnt) - 4;
  z[0] = written < limit ? written : limit;
}

template <typename T>
void TypeCast::convertFromThreshold(Pointer *extras, const void *dx, LongType N, void *dz) {
  FloatBits fb;
  auto z = reinterpret_cast<T *>(dz);
  auto x = reinterpret_cast<const int *>(dx);
  int limit = x[0];
  fb.i_ = x[2];
  float threshold = fb.f_;

  // we use 3 as offset, since first 12 bytes are occupied with header
  int flimit = limit + 4;

  if (limit <= 0) return;

  auto func = PRAGMA_THREADS_FOR {
    for (auto e = start; e < stop; e++) {
      int el = x[e];
      int ael = sd::math::sd_abs<int,int>(el) - 1;
      // Entries are 1-based signed indices; anything outside [0, N) is a corrupt/foreign
      // message and must never become an out-of-bounds write into the target.
      if (ael < 0 || static_cast<LongType>(ael) >= N) continue;
      z[ael] += el > 0 ? static_cast<T>(threshold) : static_cast<T>(-threshold);
    }
  };

  samediff::Threads::parallel_for(func, 4, flimit);
}



template void TypeCast::convertFromThreshold<double>(Pointer *extras, const void *dx, LongType N, void *dz);
template void TypeCast::convertFromThreshold<float>(Pointer *extras, const void *dx, LongType N, void *dz);
template void TypeCast::convertFromThreshold<float16>(Pointer *extras, const void *dx, LongType N, void *dz);
template void TypeCast::convertFromThreshold<bfloat16>(Pointer *extras, const void *dx, LongType N, void *dz);

template void TypeCast::convertToThreshold<double>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertToThreshold<float>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertToThreshold<float16>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertToThreshold<bfloat16>(Pointer *extras, void *dx, LongType N, void *dz);

template void TypeCast::convertFromQuantized<double>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertFromQuantized<float>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertFromQuantized<float16>(Pointer *extras, void *dx, LongType N, void *dz);

template void TypeCast::convertToQuantized<double>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertToQuantized<float>(Pointer *extras, void *dx, LongType N, void *dz);
template void TypeCast::convertToQuantized<float16>(Pointer *extras, void *dx, LongType N, void *dz);



}  // namespace sd
