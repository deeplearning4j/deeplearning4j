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
// @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <execution/ThreadPool.h>
#include <system/Environment.h>
#include <vector>
#include <thread>
#include <helpers/logger.h>
#include <math/templatemath.h>
#include <helpers/shape.h>

#include <atomic>
#include <exception>
#include <fstream>
#include <set>
#include <string>
#include <utility>

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace sd {
namespace detail {
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd
#endif

namespace samediff {

// parallel_long / parallel_double keep one partial result per chunk on the stack.
static constexpr sd::LongType kMaxReductionChunks = 256;

int ThreadsHelper::numberOfThreads(int maxThreads, uint64_t numberOfElements) {
  // let's see how many threads we actually need first
  auto optimalThreads = sd::math::sd_max<sd::UnsignedLong>(1, numberOfElements / 1024);

  // now return the smallest value
  return sd::math::sd_min(optimalThreads, maxThreads);
}

void ThreadsHelper::threadRange(int64_t start, int64_t stop, int64_t increment, uint64_t thread, uint64_t numThreads,
                                int64_t& from, int64_t& to) {
  const int64_t step = increment > 0 ? increment : 1;
  const int64_t iterations = stop > start ? (stop - start + step - 1) / step : 0;
  const int64_t perThread = iterations / static_cast<int64_t>(numThreads);
  from = start + static_cast<int64_t>(thread) * perThread * step;
  to = thread + 1 == numThreads ? stop : from + perThread * step;
}

namespace {
// The part of [start, stop), stepped by increment, that thread `thread` of `numThreads` iterates. Delegates to the
// public ThreadsHelper::threadRange (execution/Threads.h) so a caller outside this dispatcher -- a compiled kernel
// lane baking the same chunk boundaries a native threaded reduction would use -- can never drift from this exact
// partition. Every part begins on the grid start + k * increment, so the threads together visit exactly the indices
// one loop over [start, stop) visits (a boundary off the grid made `for (i = from; i < to; i += increment)` visit
// others), and the last runs to stop.
void threadRange(int64_t start, int64_t stop, int64_t increment, uint64_t thread, uint64_t numThreads, int64_t& from,
                 int64_t& to) {
  ThreadsHelper::threadRange(start, stop, increment, thread, numThreads, from, to);
}

// The iterations of [start, stop) stepped by increment.
int64_t iterationCount(int64_t start, int64_t stop, int64_t increment) {
  const int64_t step = increment > 0 ? increment : 1;
  return stop > start ? (stop - start + step - 1) / step : 0;
}

struct ThreadsTopology_ {
  int physicalCores = 1;
  int l3PhysicalCores = 1;
};

#if defined(__linux__)
std::set<int> threadsParseLinuxCpuList_(const std::string& listStr) {
  std::set<int> cpus;
  size_t pos = 0;
  while (pos < listStr.size()) {
    while (pos < listStr.size() &&
           (listStr[pos] == ',' || listStr[pos] == ' ' || listStr[pos] == '\n' || listStr[pos] == '\r'))
      ++pos;
    if (pos >= listStr.size()) break;
    size_t end = listStr.find(',', pos);
    std::string tok = listStr.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    size_t dash = tok.find('-');
    try {
      if (dash == std::string::npos) {
        cpus.insert(std::stoi(tok));
      } else {
        int lo = std::stoi(tok.substr(0, dash));
        int hi = std::stoi(tok.substr(dash + 1));
        for (int c = lo; c <= hi; ++c) cpus.insert(c);
      }
    } catch (...) {
    }
    if (end == std::string::npos) break;
    pos = end + 1;
  }
  return cpus;
}
#endif

ThreadsTopology_ threadsDetectTopology_() {
  static const ThreadsTopology_ info = []() -> ThreadsTopology_ {
    ThreadsTopology_ out;
#if defined(__linux__)
    std::set<std::pair<int, int>> uniqueCores;
    std::set<int> l3Cpus;
    {
      std::ifstream l3File("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list");
      std::string line;
      if (l3File.is_open() && std::getline(l3File, line)) {
        l3Cpus = threadsParseLinuxCpuList_(line);
      }
    }
    std::set<int> presentCpus;
    {
      std::ifstream presentFile("/sys/devices/system/cpu/present");
      std::string line;
      if (presentFile.is_open() && std::getline(presentFile, line)) {
        presentCpus = threadsParseLinuxCpuList_(line);
      }
    }
    if (presentCpus.empty()) {
      const unsigned hc = std::thread::hardware_concurrency();
      const int maxCpu = std::max(32, static_cast<int>(hc) * 2);
      for (int cpu = 0; cpu < maxCpu; ++cpu) presentCpus.insert(cpu);
    }
    std::set<std::pair<int, int>> l3UniqueCores;
    for (int cpu : presentCpus) {
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) continue;
      int pkg = 0, core = 0;
      if ((pkgFile >> pkg) && (coreFile >> core)) {
        uniqueCores.insert({pkg, core});
        if (l3Cpus.count(cpu) != 0) l3UniqueCores.insert({pkg, core});
      }
    }
    if (!uniqueCores.empty()) {
      out.physicalCores = static_cast<int>(uniqueCores.size());
      out.l3PhysicalCores = l3UniqueCores.empty() ? out.physicalCores : static_cast<int>(l3UniqueCores.size());
      return out;
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    const int n = hc > 0 ? static_cast<int>(hc) : 1;
    out.physicalCores = n;
    out.l3PhysicalCores = n;
    return out;
  }();
  return info;
}

// Runs body(chunk) once for every chunk in [0, chunks), on the calling thread and on the workers the pool lends it
// now. Each member takes the next chunk when it finishes one, so no chunk waits for a worker that is slow to wake.
// Returns once every member has stopped; an exception a body throws is rethrown here, on the calling thread.
// Capping the acquired worker team to physical cores (or maxTeam when smaller) avoids SMT sibling contention
// and unnecessary multi-CCD wakeups while preserving bit-identical chunk counts and threadRange partitions.
template <typename Body>
void runChunks(sd::LongType chunks, const Body& body, int maxTeam = 0) {
  const int teamCap = (maxTeam > 0) ? maxTeam : threadsDetectTopology_().physicalCores;
  const int targetMembers =
      static_cast<int>(sd::math::sd_min<sd::LongType>(chunks, static_cast<sd::LongType>(teamCap)));
  if (targetMembers <= 1) {
    for (sd::LongType chunk = 0; chunk < chunks; ++chunk) {
      body(chunk);
    }
    return;
  }

  std::atomic<sd::LongType> next(0);
  std::atomic<bool> failed(false);
  std::exception_ptr failure;
  const auto member = [&]() {
    for (sd::LongType chunk = next.fetch_add(1); chunk < chunks && !failed.load(); chunk = next.fetch_add(1)) {
      try {
        body(chunk);
      } catch (...) {
        if (!failed.exchange(true)) failure = std::current_exception();
      }
    }
  };

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Wave 75: Dispatch through the unified physical-core MmulM1SpinPool_ first so slot-by-slot
  // and eager CPU elementwise/broadcast/copy ops share the same worker pool as oneDNN conv1d,
  // MmulHelper spin_sgemm, and Triton CPU — eliminating 2x core contention (32 threads on 16
  // physical cores) and ThreadPool CV wakeups while preserving bit-identical chunking.
  // Nested or concurrent calls automatically return false from tryRunCpuWideSpinTasks and fall
  // back to ThreadPool below with zero deadlock risk.
  {
    using MemberFn = decltype(member);
    auto spinTask = [](int, void* raw) { (*static_cast<const MemberFn*>(raw))(); };
    if (sd::detail::tryRunCpuWideSpinTasks(targetMembers, spinTask, const_cast<void*>(static_cast<const void*>(&member)))) {
      if (failed.load()) std::rethrow_exception(failure);
      return;
    }
  }
#endif

  int workers = 0;
  Ticket* ticket = ThreadPool::getInstance().tryAcquireTeam(targetMembers, workers);
  if (ticket != nullptr) {
    const FUNC_DO task = [&member](sd::LongType, sd::LongType) { member(); };
    for (int worker = 0; worker < workers; worker++) ticket->enqueue(worker, workers + 1, task);
    member();
    ticket->waitAndRelease();
  } else {
    member();
  }
  if (failed.load()) std::rethrow_exception(failure);
}
}  // namespace

Span3::Span3(int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY, int64_t startZ, int64_t stopZ, int64_t incZ) {
  _startX = startX;
  _startY = startY;
  _startZ = startZ;
  _stopX = stopX;
  _stopY = stopY;
  _stopZ = stopZ;
  _incX = incX;
  _incY = incY;
  _incZ = incZ;
}

Span3 Span3::build(int loop, uint64_t threadID, uint64_t numThreads, int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY, int64_t startZ, int64_t stopZ, int64_t incZ) {
  switch (loop) {
    case 1: {
      int64_t s, e;
      threadRange(startX, stopX, incX, threadID, numThreads, s, e);

      return Span3(s, e, incX, startY, stopY, incY, startZ, stopZ, incZ);
    }
      break;
    case 2: {
      int64_t s, e;
      threadRange(startY, stopY, incY, threadID, numThreads, s, e);

      return Span3(startX, stopX, incX, s, e, incY, startZ, stopZ, incZ);
    }
      break;
    case 3: {
      int64_t s, e;
      threadRange(startZ, stopZ, incZ, threadID, numThreads, s, e);

      return Span3(startX, stopX, incX, startY, stopY, incY, s, e, incZ);
    }
      break;
    default:
      THROW_EXCEPTION("");
  }
  return Span3(startX, stopX, incX, startY, stopY, incY, startZ, stopZ, incZ);
}

Span::Span(int64_t startX, int64_t stopX, int64_t incX) {
  _startX = startX;
  _stopX = stopX;
  _incX = incX;
}

Span Span::build(uint64_t threadID, uint64_t numThreads, int64_t startX, int64_t stopX, int64_t incX) {
  int64_t s, e;
  threadRange(startX, stopX, incX, threadID, numThreads, s, e);

  return Span(s, e, incX);
}

Span2::Span2(int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY) {
  _startX = startX;
  _startY = startY;
  _stopX = stopX;
  _stopY = stopY;
  _incX = incX;
  _incY = incY;
}


Span2 Span2::build(int loop, uint64_t threadID, uint64_t numThreads, int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY) {

  switch (loop) {
    case 1: {
      int64_t s, e;
      threadRange(startX, stopX, incX, threadID, numThreads, s, e);

      return Span2(s, e, incX, startY, stopY, incY);
    }
      break;
    case 2: {
      int64_t s, e;
      threadRange(startY, stopY, incY, threadID, numThreads, s, e);

      return Span2(startX, stopX, incX, s, e, incY);
    }
      break;
    default:
      THROW_EXCEPTION("");
  }

  return Span2(startX, stopX, incX, 0, 0, incY);

}

int64_t Span::startX() const {
  return _startX;
}

int64_t Span::stopX() const {
  return _stopX;
}

int64_t Span::incX() const {
  return _incX;
}

int64_t Span2::startX() const {
  return _startX;
}

int64_t Span2::startY() const {
  return _startY;
}

int64_t Span2::stopX() const {
  return _stopX;
}

int64_t Span2::stopY() const {
  return _stopY;
}

int64_t Span2::incX() const {
  return _incX;
}

int64_t Span2::incY() const {
  return _incY;
}

int64_t Span3::startX() const {
  return _startX;
}

int64_t Span3::startY() const {
  return _startY;
}

int64_t Span3::startZ() const {
  return _startZ;
}

int64_t Span3::stopX() const {
  return _stopX;
}

int64_t Span3::stopY() const {
  return _stopY;
}

int64_t Span3::stopZ() const {
  return _stopZ;
}

int64_t Span3::incX() const {
  return _incX;
}

int64_t Span3::incY() const {
  return _incY;
}

int64_t Span3::incZ() const {
  return _incZ;
}

int ThreadsHelper::pickLoop2d(int numThreads, uint64_t itersX, uint64_t itersY) {
  // if one of dimensions is definitely too small - we just pick the other one
  if (itersX < static_cast<uint64_t>(numThreads) && itersY >= static_cast<uint64_t>(numThreads))
    return 2;
  if (itersY <  static_cast<uint64_t>(numThreads) && itersX >= static_cast<uint64_t>(numThreads))
    return 1;

  // next step - we pick the most balanced dimension
  auto remX = itersX % numThreads;
  auto remY = itersY % numThreads;
  auto splitY = itersY / numThreads;

  // if there's no remainder left in some dimension - we're picking that dimension, because it'll be the most balanced work distribution
  if (remX == 0)
    return 1;
  if (remY == 0)
    return 2;

  // if there's no loop without a remainder - we're picking one with smaller remainder
  if (remX < remY)
    return 1;
  if (remY < remX && splitY >= 64) // we don't want too small splits over last dimension, or vectorization will fail
    return 2;
  // if loops are equally sized - give the preference to the first thread
  return 1;
}


static int threads_(int maxThreads, uint64_t elements) {
  uint64_t  typeCastedMaxThreads =  static_cast<uint64_t>(maxThreads);
  if ( static_cast<uint64_t>(elements) == typeCastedMaxThreads) {
    return maxThreads;
  }
  else if (elements > typeCastedMaxThreads) {
    // if we have full load across thread, or at least half of threads can be utilized
    auto rem = elements % typeCastedMaxThreads;
    if (rem == 0 || rem >= typeCastedMaxThreads / 3)
      return maxThreads;
    else
      return threads_(maxThreads - 1, elements);

  }
  else if (elements < typeCastedMaxThreads) {
    return elements;
  }

  return 1;
}

int ThreadsHelper::numberOfThreads2d(int maxThreads, uint64_t iters_x, uint64_t iters_y) {
  uint64_t  typeCastedMaxThreads =  static_cast<uint64_t>(maxThreads);
  // in some cases there's nothing to think about, part 1
  if (iters_x < typeCastedMaxThreads && iters_y < typeCastedMaxThreads)
    return sd::math::sd_max(iters_x, iters_y);

  auto remX = iters_x % maxThreads;
  auto remY = iters_y % maxThreads;

  // in some cases there's nothing to think about, part 2
  if ((iters_x >= typeCastedMaxThreads && remX == 0) || (iters_y >= typeCastedMaxThreads && remY == 0))
    return maxThreads;

  // at this point we suppose that there's no loop perfectly matches number of our threads
  // so let's pick something as equal as possible
  if (iters_x > typeCastedMaxThreads || iters_y > typeCastedMaxThreads)
    return maxThreads;
  else
    return numberOfThreads2d(maxThreads - 1, iters_x, iters_y);
}

int ThreadsHelper::numberOfThreads3d(int maxThreads, uint64_t itersX, uint64_t itersY, uint64_t itersZ) {
  // we don't want to run underloaded threads
  if (itersX * itersY * itersZ <= 32)
    return 1;

  uint64_t typeCastedMaxThreads =  static_cast<uint64_t>(maxThreads);
  auto remX = itersX % maxThreads;
  auto remY = itersY % maxThreads;
  auto remZ = itersZ % maxThreads;

  // if we have perfect balance across one of dimensions - just go for it
  if ((itersX >= typeCastedMaxThreads && remX == 0) || (itersY >= typeCastedMaxThreads && remY == 0) || (itersZ >= typeCastedMaxThreads && remZ == 0))
    return maxThreads;

  int threadsX = 0, threadsY = 0, threadsZ = 0;

  // now we look into possible number of
  threadsX = threads_(maxThreads, itersX);
  threadsY = threads_(maxThreads, itersY);
  threadsZ = threads_(maxThreads, itersZ);

  // we want to split as close to outer loop as possible, so checking it out first
  if (threadsX >= threadsY && threadsX >= threadsZ)
    return threadsX;
  else if (threadsY >= threadsX && threadsY >= threadsZ)
    return threadsY;
  else if (threadsZ >= threadsX && threadsZ >= threadsY)
    return threadsZ;

  return 1;
}

int ThreadsHelper::pickLoop3d(int numThreads, uint64_t itersX, uint64_t itersY, uint64_t itersZ) {
  auto remX = itersX % numThreads;
  auto remY = itersY % numThreads;
  auto remZ = itersZ % numThreads;

  auto splitX = itersX / numThreads;
  auto splitY = itersY / numThreads;
  auto splitZ = itersZ / numThreads;

  uint64_t typeCastedNumThreads =  static_cast<uint64_t>(numThreads);
  // if there's no remainder left in some dimension - we're picking that dimension, because it'll be the most balanced work distribution
  if (remX == 0)
    return 1;
  else if (remY == 0)
    return 2;
  else if (remZ == 0)
    return 3;

  if (itersX > typeCastedNumThreads)
    return 1;
  else if (itersY > typeCastedNumThreads)
    return 2;
  else if (itersZ > typeCastedNumThreads)
    return 3;

  return 1;
}

int Threads::parallel_tad(FUNC_1D function, sd::LongType start, sd::LongType stop, sd::LongType increment,
                          sd::LongType numThreads) {
  if (start > stop)
    THROW_EXCEPTION("Threads::parallel_for got start > stop");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  const auto iterations = iterationCount(start, stop, increment);

  if (numThreads > iterations)
    numThreads = iterations;

  if (numThreads == 0)
    return 0;

  // shortcut
  if (numThreads == 1) {
    function(0, start, stop, increment);
    return 1;
  }

  runChunks(numThreads, [&](sd::LongType chunk) {
    int64_t start_, stop_;
    threadRange(start, stop, increment, chunk, numThreads, start_, stop_);
    function(chunk, start_, stop_, increment);
  });
  return numThreads;
}

int Threads::parallel_for(FUNC_1D function, sd::LongType start, sd::LongType stop, sd::LongType increment,
                          sd::LongType numThreads) {
  if (start > stop)
    THROW_EXCEPTION("Threads::parallel_for got start > stop");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  auto delta = (stop - start);

  // in some cases we just fire func as is
  if (delta == 0 || numThreads == 1) {
    function(0, start, stop, increment);
    return 1;
  }

  auto numElements = delta / increment;

  // Preserve exact ThreadsHelper::numberOfThreads chunk counts (baked into compiled reduction lanes),
  // while keeping worker-team acquisition within physical / single-L3-domain cores based on element count.
  numThreads = ThreadsHelper::numberOfThreads(numThreads, numElements);
  const auto iterations = iterationCount(start, stop, increment);
  if (numThreads > iterations) numThreads = iterations;
  if (numThreads == 0) return 0;
  if (numThreads == 1) {
    function(0, start, stop, increment);
    return 1;
  }

  const ThreadsTopology_ topo = threadsDetectTopology_();
  int maxTeam = topo.physicalCores;
#if defined(__aarch64__)
  // On 4-core ARM64 edge CPUs (e.g. Raspberry Pi 4B Cortex-A72), waking a 4-thread team costs
  // ~15-40 us, which exceeds single-core NEON runtime for elementwise ops <= 65536 elements (256 KB)
  // and causes 4T regressions on small add/multiply/leakyrelu/create ops. Keep chunk counts bit-exact
  // while scaling the active worker team at 65536-element steps.
  constexpr sd::LongType kInlineMaxTeamThreshold = 65536;
  constexpr sd::LongType kTeamScaleStep = 65536;
  constexpr sd::LongType kTeamScaleCeiling = 524288;
#else
  constexpr sd::LongType kInlineMaxTeamThreshold = 4096;
  constexpr sd::LongType kTeamScaleStep = 16384;
  constexpr sd::LongType kTeamScaleCeiling = 262144;
#endif
  if (numElements <= kInlineMaxTeamThreshold) {
    maxTeam = 1;
  } else if (numElements <= kTeamScaleCeiling) {
    const sd::LongType scaled = sd::math::sd_max<sd::LongType>(2, (numElements + kTeamScaleStep - 1) / kTeamScaleStep);
    maxTeam = static_cast<int>(sd::math::sd_min<sd::LongType>(scaled, topo.l3PhysicalCores));
  }

  runChunks(
      numThreads,
      [&](sd::LongType chunk) {
        int64_t start_, stop_;
        threadRange(start, stop, increment, chunk, numThreads, start_, stop_);
        function(chunk, start_, stop_, increment);
      },
      maxTeam);
  return numThreads;
}

int Threads::parallel_for(FUNC_2D function, int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY, uint64_t numThreads, bool debug) {
  if (startX > stopX)
    THROW_EXCEPTION("Threads::parallel_for got startX > stopX");

  if (startY > stopY)
    THROW_EXCEPTION("Threads::parallel_for got startY > stopY");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  // number of elements per loop
  auto delta_x = (stopX - startX);
  auto delta_y = (stopY - startY);

  // number of iterations per loop
  auto itersX = delta_x / incX;
  auto itersY = delta_y / incY;

  // total number of iterations
  auto iters_t = itersX * itersY;

  // we are checking the case of number of requested threads was smaller
  numThreads = ThreadsHelper::numberOfThreads2d(numThreads, itersX, itersY);

  // basic shortcut for no-threading cases
  if (numThreads == 1) {
    function(0, startX, stopX, incX, startY, stopY, incY);
    return 1;
  }

  // We have couple of scenarios:
  // either we split workload along 1st loop, or 2nd
  auto splitLoop = ThreadsHelper::pickLoop2d(numThreads, itersX, itersY);

  // for debug mode we execute things inplace, without any threads
  if (debug) {
    for (uint64_t e = 0; e < numThreads; e++) {
      auto span = Span2::build(splitLoop, e, numThreads, startX, stopX, incX, startY, stopY, incY);

      function(e, span.startX(), span.stopX(), span.incX(), span.startY(), span.stopY(), span.incY());
    }

    // but we still mimic multithreaded execution
    return numThreads;
  }
  else {
    int maxTeam = 0;
#if defined(__aarch64__)
    const ThreadsTopology_ topo = threadsDetectTopology_();
    maxTeam = topo.physicalCores;
    if (iters_t <= 65536) {
      maxTeam = 1;
    } else if (iters_t <= 524288) {
      const sd::LongType scaled = sd::math::sd_max<sd::LongType>(2, (static_cast<sd::LongType>(iters_t) + 65535) / 65536);
      maxTeam = static_cast<int>(sd::math::sd_min<sd::LongType>(scaled, topo.l3PhysicalCores));
    }
#endif
    runChunks(
        numThreads,
        [&](sd::LongType chunk) {
          auto span = Span2::build(splitLoop, chunk, numThreads, startX, stopX, incX, startY, stopY, incY);
          function(chunk, span.startX(), span.stopX(), span.incX(), span.startY(), span.stopY(), span.incY());
        },
        maxTeam);
    return numThreads;
  }
}


int Threads::parallel_for(FUNC_3D function, int64_t startX, int64_t stopX, int64_t incX, int64_t startY, int64_t stopY, int64_t incY, int64_t startZ, int64_t stopZ, int64_t incZ, uint64_t numThreads) {
  if (startX > stopX)
    THROW_EXCEPTION("Threads::parallel_for got startX > stopX");

  if (startY > stopY)
    THROW_EXCEPTION("Threads::parallel_for got startY > stopY");

  if (startZ > stopZ)
    THROW_EXCEPTION("Threads::parallel_for got startZ > stopZ");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  auto delta_x = stopX - startX;
  auto delta_y = stopY - startY;
  auto delta_z = stopZ - startZ;

  auto itersX = delta_x / incX;
  auto itersY = delta_y / incY;
  auto itersZ = delta_z / incZ;

  numThreads = ThreadsHelper::numberOfThreads3d(numThreads, itersX, itersY, itersZ);
  if (numThreads == 1) {
    // loop is too small - executing function as is
    function(0, startX, stopX, incX, startY, stopY, incY, startZ, stopZ, incZ);
    return 1;
  }

  auto splitLoop = ThreadsHelper::pickLoop3d(numThreads, itersX, itersY, itersZ);
  int maxTeam = 0;
#if defined(__aarch64__)
  const auto itersT = static_cast<sd::LongType>(itersX) * static_cast<sd::LongType>(itersY) * static_cast<sd::LongType>(itersZ);
  const ThreadsTopology_ topo = threadsDetectTopology_();
  maxTeam = topo.physicalCores;
  if (itersT <= 65536) {
    maxTeam = 1;
  } else if (itersT <= 524288) {
    const sd::LongType scaled = sd::math::sd_max<sd::LongType>(2, (itersT + 65535) / 65536);
    maxTeam = static_cast<int>(sd::math::sd_min<sd::LongType>(scaled, topo.l3PhysicalCores));
  }
#endif
  runChunks(
      numThreads,
      [&](sd::LongType chunk) {
        auto span = Span3::build(splitLoop, numThreads - chunk - 1, numThreads, startX, stopX, incX, startY, stopY, incY, startZ, stopZ, incZ);
        function(chunk, span.startX(), span.stopX(), span.incX(), span.startY(), span.stopY(), span.incY(), span.startZ(), span.stopZ(), span.incZ());
      },
      maxTeam);
  return numThreads;
}

int Threads::parallel_do(FUNC_DO function, sd::LongType numThreads) {
  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  if (numThreads == 1) {
    function(0, numThreads);
    return 1;
  }

  runChunks(numThreads, [&](sd::LongType chunk) { function(chunk, numThreads); });
  return numThreads;
}

int64_t Threads::parallel_long(FUNC_RL function, FUNC_AL aggregator, sd::LongType start, sd::LongType stop,
                               sd::LongType increment, sd::LongType numThreads) {
  if (start > stop)
    THROW_EXCEPTION("Threads::parallel_long got start > stop");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  auto delta = (stop - start);
  if (delta == 0 || numThreads == 1)
    return function(0, start, stop, increment);

  auto numElements = delta / increment;

  // we decide what's optimal number of threads we need here, and execute it
  numThreads = ThreadsHelper::numberOfThreads(numThreads, numElements);
  numThreads = sd::math::sd_min<sd::LongType>(numThreads, kMaxReductionChunks);
  if (numThreads == 1)
    return function(0, start, stop, increment);

  // create temporary array
  int64_t intermediatery[kMaxReductionChunks];

  runChunks(numThreads, [&](sd::LongType chunk) {
    int64_t start_, stop_;
    threadRange(start, stop, increment, chunk, numThreads, start_, stop_);
    intermediatery[chunk] = function(chunk, start_, stop_, increment);
  });

  // aggregate results in single thread
  for (uint64_t e = 1; e < static_cast<uint64_t>(numThreads); e++)
    intermediatery[0] = aggregator(intermediatery[0], intermediatery[e]);

  // return accumulated result
  return intermediatery[0];
}

double Threads::parallel_double(FUNC_RD function, FUNC_AD aggregator, int64_t start, int64_t stop, int64_t increment, uint64_t numThreads) {
  if (start > stop)
    THROW_EXCEPTION("Threads::parallel_long got start > stop");

  // Resolve sentinel: 0 means "use Environment default"
  if (numThreads == 0)
    numThreads = sd::Environment::getInstance().maxMasterThreads();

  auto delta = (stop - start);
  if (delta == 0 || numThreads == 1)
    return function(0, start, stop, increment);

  auto numElements = delta / increment;

  // we decide what's optimal number of threads we need here, and execute it
  numThreads = ThreadsHelper::numberOfThreads(numThreads, numElements);
  numThreads = sd::math::sd_min<uint64_t>(numThreads, kMaxReductionChunks);
  if (numThreads == 1)
    return function(0, start, stop, increment);

  // create temporary array
  double intermediatery[kMaxReductionChunks];

  runChunks(numThreads, [&](sd::LongType chunk) {
    int64_t start_, stop_;
    threadRange(start, stop, increment, chunk, numThreads, start_, stop_);
    intermediatery[chunk] = function(chunk, start_, stop_, increment);
  });

  // aggregate results in single thread
  for (uint64_t e = 1; e < numThreads; e++)
    intermediatery[0] = aggregator(intermediatery[0], intermediatery[e]);

  // return accumulated result
  return intermediatery[0];
}


int  Threads::parallel_aligned_increment(FUNC_1D function, int64_t start, int64_t stop, int64_t increment,
                                         size_t type_size,
                                         uint32_t req_numThreads) {
  if (start > stop)
    THROW_EXCEPTION("Threads::parallel_for got start > stop");

  // Resolve sentinel: 0 means "use Environment default"
  if (req_numThreads == 0)
    req_numThreads = sd::Environment::getInstance().maxMasterThreads();

  auto num_elements = (stop - start);
  //this way we preserve increment starts offset
  //so we will partition considering delta but not total elements
  auto delta = (stop - start) / increment;


  // in some cases we just fire func as is
  if (delta == 0 || req_numThreads == 1) {
    function(0, start, stop, increment);
    return 1;
  }
  int numThreads = 0;

  struct th_span {
    sd::LongType start;
    sd::LongType end;
  };
  constexpr int max_thread_count = 8;
  th_span thread_spans[max_thread_count];

  req_numThreads = req_numThreads > max_thread_count ? max_thread_count : req_numThreads;

  int adjusted_numThreads = max_thread_count;

  if (adjusted_numThreads > delta)
    adjusted_numThreads = delta;
  // shortcut
  if (adjusted_numThreads <= 1) {
    function(0, start, stop, increment);
    return 1;
  }



  //take span as ceil
  auto spand = std::ceil((double)delta / (double)adjusted_numThreads);
  numThreads = static_cast<sd::LongType>(std::ceil((double)delta / spand));
  auto span = static_cast<sd::LongType>(spand);


  //tail_add is additional value of the last part
  //it could be negative or positive
  //we will spread that value across
  auto tail_add = delta - numThreads * span;
  sd::LongType begin = start;
  sd::LongType end = start;

  //we will try enqueue bigger parts first
  decltype(span) span1 = 0, span2 = 0;
  int last = 0;
  if (tail_add >= 0) {
    //for span == 1  , tail_add is  0
    last = tail_add;
    span1 = span + 1;
    span2 = span;
  }
  else {
    last = numThreads + tail_add;// -std::abs(tail_add);
    span1 = span;
    span2 = span - 1;
  }
  for (int i = 0; i < last; i++) {
    end = begin + span1 * increment;
    // putting the task into the queue for a given thread
    thread_spans[i].start = begin;
    thread_spans[i].end = end;
    begin = end;
  }
  for (int i = last; i < numThreads - 1; i++) {
    end = begin + span2 * increment;
    // putting the task into the queue for a given thread
    thread_spans[i].start = begin;
    thread_spans[i].end = end;
    begin = end;
  }
  //for last one enqueue last offset as stop
  //we need it in case our ((stop-start) % increment ) > 0
  thread_spans[numThreads - 1].start = begin;
  thread_spans[numThreads - 1].end = stop;

  runChunks(numThreads, [&](sd::LongType chunk) {
    function(chunk, thread_spans[chunk].start, thread_spans[chunk].end, increment);
  });
  return numThreads;
}
}
