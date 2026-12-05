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

// The thread-count and work-partition rules of samediff::Threads, apart from
// the dispatcher itself: compiled kernel lanes that bake a native threaded
// reduction's chunk boundaries include this header rather than Threads.h.
#ifndef SAMEDIFF_THREADS_HELPER_H
#define SAMEDIFF_THREADS_HELPER_H
#include <system/common.h>

#include <cstdint>

namespace samediff {
class SD_LIB_EXPORT ThreadsHelper {
 public:
  static int numberOfThreads(int maxThreads, uint64_t numberOfElements);
  static int numberOfThreads2d(int maxThreads, uint64_t iters_x, uint64_t iters_y);
  static int numberOfThreads3d(int maxThreads, uint64_t iters_x, uint64_t iters_y, uint64_t iters_z);
  static int pickLoop2d(int numThreads, uint64_t iters_x, uint64_t iters_y);
  static int pickLoop3d(int numThreads, uint64_t iters_x, uint64_t iters_y, uint64_t iters_z);

  // The [from, to) range of thread `thread` of `numThreads` folding [start, stop)
  // by `increment`: thread t < numThreads - 1 takes exactly the same-sized share
  // floor((stop-start)/increment / numThreads) of the iterations; the last thread
  // absorbs the remainder. This is the exact partition impl/Threads.cpp's internal
  // threadRange uses to split parallel_for/parallel_tad's work, exposed here so a
  // caller that must reproduce a specific thread's exact element range outside the
  // dispatcher itself (a compiled kernel lane baking the same chunk boundaries a
  // native threaded reduction would use) can never drift from it: impl/Threads.cpp's
  // own internal threadRange delegates to this one.
  static void threadRange(int64_t start, int64_t stop, int64_t increment, uint64_t thread, uint64_t numThreads,
                          int64_t& from, int64_t& to);
};
}  // namespace samediff

#endif  // SAMEDIFF_THREADS_HELPER_H
