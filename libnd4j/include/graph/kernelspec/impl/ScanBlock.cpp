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

#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/ScanBlock.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>

namespace sd {
namespace kernelspec {

namespace {

// Reads one env-overridable integer of the scan launch base, or `fallback`
// when unset. The names and defaults are the "prefix_scan" LaunchDims entry's
// (execution/cuda/LaunchDims.h), which the CUDA launcher reads through
// getLaunchDims; this is the same base for every lane that has no LaunchDims.
// CumulativeScanNativeGeometryTest pins that both name the same values.
LongType envOr(const char* name, LongType fallback) {
  // Read through the environmentVariable oracle (RuntimeOracles.h).
  std::string setting;
  if (!environmentVariable(name, setting)) return fallback;
  const char* text = setting.c_str();
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value <= 0) {
    const std::string message = std::string("scan block: ") + name + "='" + text + "' is not a positive integer";
    THROW_EXCEPTION(message.c_str());
    return fallback;
  }
  return static_cast<LongType>(value);
}

}  // namespace

std::vector<ScanStage> scanStageOrder(ScanAssociation association) {
  if (association == ScanAssociation::SERIAL) return {};
  return {ScanStage::STRIPED_LOAD, ScanStage::BLOCKED_SCAN, ScanStage::KOGGE_STONE, ScanStage::CARRY_FOLD,
          ScanStage::STRIPED_STORE};
}

std::string scanBlockDefect(const ScanLaunchBase& base, size_t accBytes) {
  if (base.threads <= 0) return "the tile's thread count must be positive";
  if (base.maxGridBlocks <= 0) return "the grid block cap must be positive";
  if (base.sharedBytesBudget <= 0) return "the shared-memory budget must be positive";
  if (base.granularity <= 0) return "the thread-group granularity must be positive";
  if (accBytes == 0) return "the accumulator byte width must be positive";
  // tile[] (threads * itemsPerThread) + totals[] (threads) must fit the budget for at
  // least itemsPerThread == 1, i.e. 2 * threads AccT slots.
  if (static_cast<LongType>(accBytes) * base.threads * 2 > base.sharedBytesBudget)
    return "the shared-memory budget cannot fit even one item per thread at this thread count";
  return "";
}

ScanBlock deriveScanBlock(const ScanLaunchBase& base, LongType numLines, LongType lineLength, size_t accBytes) {
  if (lineLength <= 0) {
    THROW_EXCEPTION("scan block: an empty scan line has no geometry -- callers return before deriving");
    return {};
  }
  const std::string defect = scanBlockDefect(base, accBytes);
  if (!defect.empty()) {
    const std::string message = "scan block: " + defect;
    THROW_EXCEPTION(message.c_str());
    return {};
  }

  LongType threads = base.threads;
  LongType itemsPerThread = base.sharedBytesBudget / (threads * static_cast<LongType>(accBytes)) - 1;
  if (itemsPerThread < 1) itemsPerThread = 1;
  // An odd segment length keeps the per-thread segment scans bank-conflict free for 4-byte AccT.
  if (itemsPerThread > 1 && itemsPerThread % 2 == 0) --itemsPerThread;

  // Short lines: only as many whole thread groups as one tile needs...
  const LongType neededThreads = (lineLength + itemsPerThread - 1) / itemsPerThread;
  const LongType neededGroupThreads = ((neededThreads + base.granularity - 1) / base.granularity) * base.granularity;
  if (neededGroupThreads < threads) threads = neededGroupThreads;
  // ...and no more items per thread than the line fills, so every thread carries data.
  // lineLength > 0 (checked above), so threads >= granularity >= 1 and filledPerThread >= 1.
  const LongType filledPerThread = (lineLength + threads - 1) / threads;
  if (filledPerThread < itemsPerThread) itemsPerThread = filledPerThread;

  ScanBlock block;
  block.threads = static_cast<unsigned int>(threads);
  block.itemsPerThread = itemsPerThread;
  block.blocks = static_cast<unsigned int>(std::min<LongType>(std::max<LongType>(numLines, 1), base.maxGridBlocks));
  block.tileSize = threads * itemsPerThread;
  return block;
}

ScanBlock resolveScanBlock(ScanAssociation association, LongType numLines, LongType lineLength, size_t accBytes) {
  if (association == ScanAssociation::SERIAL) {
    THROW_EXCEPTION("scan block: SERIAL has no block geometry -- do not resolve one for it");
    return {};
  }
  ScanLaunchBase base;
  base.threads = envOr("BLOCK_SIZE_PREFIX_SCAN", 256);
  base.maxGridBlocks = envOr("GRID_SIZE_PREFIX_SCAN", 65535);
  base.sharedBytesBudget = envOr("SHARED_MEM_SIZE_PREFIX_SCAN", 16384);
  base.granularity = kScanGranularity;
  if (hasActiveKernelTunings()) {
    KernelTuningQuery tq;
    tq.category = "SCAN";
    tq.rows = numLines;
    tq.cols = lineLength;
    const ResolvedKernelTuning tr = resolveKernelTuning(tq);
    if (tr.matched) {
      if (tr.config.scanThreads > 0) base.threads = tr.config.scanThreads;
      if (tr.config.scanSharedBytesBudget > 0) base.sharedBytesBudget = tr.config.scanSharedBytesBudget;
    }
  }
  return deriveScanBlock(base, numLines, lineLength, accBytes);
}

}  // namespace kernelspec
}  // namespace sd
