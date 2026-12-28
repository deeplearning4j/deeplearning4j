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

// The DSP diagnostics event channel without the diagnostics engine: the categories, the levels and the DSP_DIAG
// message macros. It depends on nothing but system/common.h, so a translation unit that only reports events (a
// compiler lowering, ADR-0191) does not pull NDArray, the DSP plan headers or the configuration headers into its
// include closure, and editing those never moves a lowering ABI that hashes the closure. graph/DspDiagnostics.h
// (the engine: ring buffer, JSON report, snapshots, lifecycle tracker) includes this header; every macro here
// records into the same singleton.

#ifndef LIBND4J_DSP_DIAGNOSTICS_CORE_H
#define LIBND4J_DSP_DIAGNOSTICS_CORE_H

#include <system/common.h>

#if !defined(__CUDA_ARCH__) && !defined(__JAVACPP_HACK__)
#include <atomic>
#endif
#include <cstdint>

namespace sd {
namespace graph {

// ─── Diagnostic categories (bitfield) ────────────────────────────────────────

enum DspDiagCategory : uint32_t {
  DSP_DIAG_COMPILE  = (1u << 0),   // Backend compilation (Triton, MLIR, NNAPI, ARM)
  DSP_DIAG_JIT      = (1u << 1),   // Kernel generation, PTX/cubin, cache hits/misses
  DSP_DIAG_EXECUTE  = (1u << 2),   // Per-step execution flow, segment dispatch
  DSP_DIAG_TIMING   = (1u << 3),   // Detailed timing breakdowns
  DSP_DIAG_MEMORY   = (1u << 4),   // Allocations, OOM, failover, pool state
  DSP_DIAG_BACKEND  = (1u << 5),   // Backend selection, device placement
  DSP_DIAG_SHAPE    = (1u << 6),   // Shape analysis, static/dynamic, frozen detection
  DSP_DIAG_SEGMENT  = (1u << 7),   // Segment building, boundaries, capturable analysis
  DSP_DIAG_FUSION   = (1u << 8),   // Op fusion, identity elimination, section merging
  DSP_DIAG_VERIFY   = (1u << 9),   // Golden comparison, output validation
  DSP_DIAG_KV_CACHE = (1u << 10),  // KV cache config, retention, scattering
  DSP_DIAG_FALLBACK = (1u << 11),  // Fallback events, error recovery
  DSP_DIAG_TRANSFER = (1u << 12),  // Device transfers (H2D, D2H, D2D)
  DSP_DIAG_EMULATED_REPLAY = (1u << 13),  // Emulated graph replay lifecycle diagnostics
  DSP_DIAG_STREAM_SYNC     = (1u << 14),  // Stream synchronization events (cudaStreamSync, event waits, ordering)
  DSP_DIAG_MULTI_DEVICE    = (1u << 15),  // Multi-device orchestration (device selection, P2P, migrations)
  DSP_DIAG_GRAPH_REPLAY    = (1u << 16),  // Graph replay phases (capture, instantiate, launch, address validation)
  DSP_DIAG_SEGMENT_BUCKETS = (1u << 17),  // Invalid segment bucket classification and gap analysis
  DSP_DIAG_LIFECYCLE       = (1u << 18),  // FrozenPlan/SegmentExecutor state transitions (build/seal/replace)
  DSP_DIAG_COLORING        = (1u << 19),  // Buffer coloring compute/apply/eject/validate + buffer pool events

  // Explicit artifact request bit, not a ring category and intentionally NOT in ALL.
  DSP_DIAG_TENSOR_SNAPSHOT = (1u << 20),
  DSP_DIAG_NONE     = 0u,
  DSP_DIAG_ALL      = 0xFFFFFu     // All 20 categories
};

// ─── Detail level ────────────────────────────────────────────────────────────

enum DspDiagLevel : int {
  DSP_LEVEL_SUMMARY  = 0,  // Category stats only (default)
  DSP_LEVEL_DETAILED = 1,  // Per-step info
  DSP_LEVEL_FULL     = 2   // Every event echoed to stderr
};

// ─── The event channel (defined in graph/impl/DspDiagnostics.cpp) ───────────

// DspDiagnostics::getInstance().isEnabled(category): debug+verbose enables every category.
SD_LIB_EXPORT bool dspDiagEnabled(uint32_t category);
#if !defined(__CUDA_ARCH__) && !defined(__JAVACPP_HACK__)
// Lock-free inline fast state for DSP_DIAG* macros:
//   bit 31 = initialized (0 triggers one-time slow initialization)
//   bit 30 = Environment debug && verbose enabled
//   bits 0..20 = DspDiagnostics enabledMask_
SD_LIB_EXPORT extern std::atomic<uint32_t> g_dspDiagFastState;
constexpr uint32_t kDspDiagFastInitBit = 0x80000000u;
constexpr uint32_t kDspDiagFastDebugVerboseBit = 0x40000000u;
constexpr uint32_t kDspDiagFastCategoryMask = 0x3FFFFFFFu;
SD_LIB_EXPORT void dspDiagSyncDebugVerbose(bool debugAndVerbose);
SD_LIB_EXPORT bool dspDiagEnabledSlow(uint32_t category);

inline bool dspDiagEnabledFast(uint32_t category) {
  const uint32_t state = g_dspDiagFastState.load(std::memory_order_relaxed);
  if ((state & kDspDiagFastInitBit) == 0u) {
    return dspDiagEnabledSlow(category);
  }
  return ((state & (kDspDiagFastDebugVerboseBit | category)) != 0u);
}
#endif
// DspDiagnostics::getInstance().getLevel().
SD_LIB_EXPORT DspDiagLevel dspDiagLevel();
// DspDiagnostics::getInstance().recordEvent(...): callers test dspDiagEnabled first, as the macros do.
SD_LIB_EXPORT void dspDiagRecord(uint32_t category, int slotId, int segmentId, int deviceId, const char* opName,
                                 int64_t timingUs, const char* fmt, ...)
#ifdef __GNUC__
    __attribute__((format(printf, 7, 8)))
#endif
    ;

}  // namespace graph
}  // namespace sd

// ─── Message macros ──────────────────────────────────────────────────────────
//
// All macros compile to nothing under __CUDA_ARCH__ (device code).
// When disabled: one relaxed atomic load + bit test and a predicted-not-taken branch.

#ifndef __CUDA_ARCH__

#ifndef __JAVACPP_HACK__
#define DSP_DIAG_CHECK_(CAT) (sd::graph::dspDiagEnabledFast(sd::graph::DSP_DIAG_##CAT))
#else
#define DSP_DIAG_CHECK_(CAT) (sd::graph::dspDiagEnabled(sd::graph::DSP_DIAG_##CAT))
#endif

#define DSP_DIAG_ENABLED(CAT) DSP_DIAG_CHECK_(CAT)

#define DSP_DIAG(CAT, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, -1, -1, -1, nullptr, 0, FMT, ##__VA_ARGS__); \
    } \
  } while (0)

#define DSP_DIAG_SLOT(CAT, SLOT, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, (SLOT), -1, -1, nullptr, 0, FMT, ##__VA_ARGS__); \
    } \
  } while (0)

#define DSP_DIAG_SEG(CAT, SEG, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, -1, (SEG), -1, nullptr, 0, FMT, ##__VA_ARGS__); \
    } \
  } while (0)

#define DSP_DIAG_TIMED(CAT, SEG, SLOT, OP, US, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, (SLOT), (SEG), -1, (OP), (US), FMT, ##__VA_ARGS__); \
    } \
  } while (0)

#define DSP_DIAG_DEV(CAT, DEV, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, -1, -1, (DEV), nullptr, 0, FMT, ##__VA_ARGS__); \
    } \
  } while (0)

#define DSP_DIAG_BANNER(CAT, TITLE, FMT, ...) \
  do { \
    if (DSP_DIAG_CHECK_(CAT)) { \
      sd::graph::dspDiagRecord(sd::graph::DSP_DIAG_##CAT, -1, -1, -1, nullptr, 0, "=== %s === " FMT, (TITLE), \
                               ##__VA_ARGS__); \
    } \
  } while (0)

#else  // __CUDA_ARCH__

#define DSP_DIAG_ENABLED(CAT)                     false
#define DSP_DIAG(CAT, FMT, ...)                   ((void)0)
#define DSP_DIAG_SLOT(CAT, SLOT, FMT, ...)        ((void)0)
#define DSP_DIAG_SEG(CAT, SEG, FMT, ...)          ((void)0)
#define DSP_DIAG_TIMED(CAT, SEG, SLOT, OP, US, FMT, ...) ((void)0)
#define DSP_DIAG_DEV(CAT, DEV, FMT, ...)          ((void)0)
#define DSP_DIAG_BANNER(CAT, TITLE, FMT, ...)     ((void)0)

#endif  // __CUDA_ARCH__

#endif  // LIBND4J_DSP_DIAGNOSTICS_CORE_H
