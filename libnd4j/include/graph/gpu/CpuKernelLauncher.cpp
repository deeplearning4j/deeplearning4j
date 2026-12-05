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
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <utility>

namespace sd {
namespace graph {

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
    std::set<std::pair<int, int>> l3UniqueCores;
    for (int cpu = 0; cpu < 1024; ++cpu) {
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) {
        if (cpu >= 32 && uniqueCores.empty()) break;
        continue;
      }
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
  // Keep memory-bandwidth-bound CPU kernels within one physical L3 cache domain (CCD 0
  // on multi-CCD Zen CPUs; all physical cores on single-L3 CPUs). ThreadPool pins workers
  // 0..l3PhysicalCores-1 onto physical cores sharing cpu0's L3 cache, avoiding SMT sibling
  // contention, cross-CCD Infinity Fabric snoops, and all-core boost clock downclocking.
  const int l3Max = std::min(envMax, topo.l3PhysicalCores);
  int desired = l3Max;
  if (elementCount < 262144LL) {
    const int64_t scaled = (elementCount + 65535LL) / 65536LL;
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

  if (gridX == 1) {
    // Fast path: no thread-pool overhead for the single-program-id grid
    // most kernels compile to, mirroring triton-cpu's own run_omp_kernels
    // single-call fast path.
    fn(argumentTable, elementCount, 0, 0, 0, gridX, 1, 1);
    return true;
  }

  // Tiny elementwise ops stay on the calling thread to avoid thread-pool wake overhead.
  // Coarse program grids (e.g. matmul with gridX <= 128 and elementCount >= 32768) MUST
  // use parallel_tad rather than parallel_for: parallel_for divides gridX by 1024
  // (ThreadsHelper::numberOfThreads) and collapses every gridX <= 128 kernel to 1 core!
  if (elementCount < 32768) {
    for (uint32_t pid = 0; pid < gridX; ++pid) {
      fn(argumentTable, elementCount, pid, 0, 0, gridX, 1, 1);
    }
    return true;
  }

  const int numThreads = chooseCpuKernelThreads(elementCount, gridX);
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
