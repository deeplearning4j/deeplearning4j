/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <graph/gpu/CpuKernelLauncher.h>
#include <execution/Threads.h>
#include <graph/DspDiagnostics.h>
#include <system/Environment.h>
#include <algorithm>
#include <atomic>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <utility>

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace graph {

bool isTritonCpuLargeStackKernel(const void* fn);
void runOnTritonCpuCompileStack(const std::function<void()>& body);

namespace {

struct CpuTopologyInfo {
  int physicalCores = 1;
  int l3PhysicalCores = 1;
};

#if defined(__linux__)
std::set<int> parseLinuxCpuList(const std::string& listStr) {
  std::set<int> cpus;
  size_t pos = 0;
  while (pos < listStr.size()) {
    while (pos < listStr.size() && (listStr[pos] == ',' || listStr[pos] == ' ' || listStr[pos] == '\n' || listStr[pos] == '\r'))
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

CpuTopologyInfo detectCpuTopology() {
  static const CpuTopologyInfo info = []() -> CpuTopologyInfo {
    CpuTopologyInfo out;
#if defined(__linux__)
    std::set<std::pair<int, int>> uniqueCores;
    std::set<int> l3Cpus;
    {
      std::ifstream l3File("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list");
      std::string line;
      if (l3File.is_open() && std::getline(l3File, line)) {
        l3Cpus = parseLinuxCpuList(line);
      }
    }
    std::set<int> presentCpus;
    {
      std::ifstream presentFile("/sys/devices/system/cpu/present");
      std::string line;
      if (presentFile.is_open() && std::getline(presentFile, line)) {
        presentCpus = parseLinuxCpuList(line);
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

int chooseCpuKernelThreads(int64_t elementCount, uint32_t gridX) {
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const CpuTopologyInfo topo = detectCpuTopology();
  // Keep small/medium decode and MTP kernels (< 512K elements) within one physical L3 cache
  // domain (8 physical cores on dual-CCD Zen 3) so extra wide workers stay parked on cv.wait.
  // Scale large Vision / prefill compiled kernels (>= 512K elements, e.g. 3.15M-element 9-op
  // Vision GELU and 786K-element Vision residual adds) across all physical cores (16) so
  // compute-bound kernels double throughput and keep all 16 wide spin workers hot across layers.
  const int l3Max = std::min(envMax, topo.l3PhysicalCores);
  const int physMax = std::min(envMax, topo.physicalCores);
  int desired = (elementCount >= 131072LL) ? physMax : l3Max;
  if (elementCount < 65536LL) {
    const int64_t scaled = (elementCount + 4095LL) / 4096LL;
    desired = static_cast<int>(std::min<int64_t>(std::max<int64_t>(2, scaled), l3Max));
  }
  return std::max(1, std::min(desired, static_cast<int>(gridX)));
}

}  // namespace

bool CpuKernelLauncher::launch(const TritonCpuKernel& kernel, void* argumentTable,
                               int64_t elementCount, uint32_t gridX) {
  if (!kernel.isValid()) {
    DSP_DIAG(EXECUTE, "CpuKernelLauncher::launch: invalid kernel, not dispatching");
    return false;
  }
  if (gridX == 0) {
    return true;  // Empty grid: nothing to run, not an error.
  }

  TritonCpuKernel::FnPtr fn = kernel.function();

  if (isTritonCpuLargeStackKernel(reinterpret_cast<const void*>(fn))) {
    runOnTritonCpuCompileStack([&]() {
      for (uint32_t pid = 0; pid < gridX; ++pid) {
        fn(argumentTable, elementCount, pid, 0, 0, gridX, 1, 1);
      }
    });
    return true;
  }

  if (gridX == 1) {
    // Fast path: no thread-pool overhead for the single-program-id grid
    // most kernels compile to, mirroring triton-cpu's own run_omp_kernels
    // single-call fast path.
    fn(argumentTable, elementCount, 0, 0, 0, gridX, 1, 1);
    return true;
  }

  // Tiny elementwise ops stay on the calling thread to avoid even spin-pool barrier overhead.
  // Medium decode/MTP kernels (4096..65535 elems, e.g. Qwen3.5 M=5 swish_mul/sigmoid/div/cast)
  // dispatch directly onto the already-warm decode spin pool (~0.5us latency), falling back to
  // inline execution if the spin pool is unavailable and elementCount < 32768.
  if (elementCount < 4096) {
    for (uint32_t pid = 0; pid < gridX; ++pid) {
      fn(argumentTable, elementCount, pid, 0, 0, gridX, 1, 1);
    }
    return true;
  }

  const int numThreads = chooseCpuKernelThreads(elementCount, gridX);
  if (numThreads >= 2) {
    // Dispatch through the shared cross-CCD decode spin pool (4+4 physical cores across both L3
    // domains on dual-CCD Zen CPUs, ~0.5us atomic wake vs ~30us ThreadPool CV wake, unlocking
    // full dual-channel DDR4 bandwidth instead of single-CCD GMI2 link saturation). Partition
    // [0, gridX) statically into contiguous per-worker ranges: every tile in a CPU direct kernel
    // performs uniform work, so static slicing eliminates cross-CCD atomic cache-line bouncing
    // on a shared counter and maximizes contiguous DRAM streaming / hardware prefetcher locality.
    struct CpuKernelSpinCtx {
      TritonCpuKernel::FnPtr fn;
      void* argumentTable;
      int64_t elementCount;
      uint32_t gridX;
      uint32_t numTasks;
    };
    const uint32_t numTasks = static_cast<uint32_t>(numThreads);
    CpuKernelSpinCtx spinCtx{fn, argumentTable, elementCount, gridX, numTasks};
    auto spinTask = +[](int taskId, void* raw) {
      auto* c = static_cast<CpuKernelSpinCtx*>(raw);
      const uint32_t tid = static_cast<uint32_t>(taskId);
      const uint32_t base = c->gridX / c->numTasks;
      const uint32_t rem = c->gridX % c->numTasks;
      const uint32_t start = tid * base + (tid < rem ? tid : rem);
      const uint32_t stop = start + base + (tid < rem ? 1u : 0u);
      for (uint32_t pid = start; pid < stop; ++pid) {
        c->fn(c->argumentTable, c->elementCount, pid, 0, 0, c->gridX, 1, 1);
      }
    };
    const bool useWide =
        (numThreads > detectCpuTopology().l3PhysicalCores && numThreads <= sd::detail::cpuWideSpinPoolMaxThreads());
    if (useWide ? sd::detail::tryRunCpuWideSpinTasks(numThreads, spinTask, &spinCtx)
                : sd::detail::tryRunCpuDecodeSpinTasks(numThreads, spinTask, &spinCtx)) {
      return true;
    }
  }
  if (elementCount < 32768) {
    for (uint32_t pid = 0; pid < gridX; ++pid) {
      fn(argumentTable, elementCount, pid, 0, 0, gridX, 1, 1);
    }
    return true;
  }
  samediff::Threads::parallel_tad(
      [fn, argumentTable, elementCount, gridX](sd::LongType /*threadId*/, sd::LongType rangeStart,
                                                sd::LongType rangeStop, sd::LongType rangeIncrement) {
        for (sd::LongType pid = rangeStart; pid < rangeStop; pid += rangeIncrement) {
          fn(argumentTable, elementCount, static_cast<uint32_t>(pid), 0, 0, gridX, 1, 1);
        }
      },
      0, static_cast<sd::LongType>(gridX), 1, static_cast<sd::LongType>(numThreads));

  return true;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
