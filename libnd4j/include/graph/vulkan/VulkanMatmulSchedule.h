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
// Block-structured Vulkan matrix-product schedule, shared by the segment
// recorder (which plans it from the device caps and stamps it on the MLIR
// carrier as nd4j.matmul_schedule) and by the matmul lowerings in
// VulkanOpLowerings.cpp (which read it back and emit the kernel). It is the
// Vulkan counterpart of the CUDA dispatch in MmulHelper.cu:
//
//   GEMV (M == 1 or N == 1; cuBLAS gemv / the M==1 path of MmulHelper.cu):
//     one workgroup per block of `outputsPerGroup` outputs; the K reduction is
//     split across `reductionLanes` invocations whose f32 partials are
//     combined by a workgroup tree reduction; the epilogue (alpha, beta,
//     fused activation) runs once per output.
//   GEMM (Triton matmul, TritonIRBuilder_kernels.cpp): workgroup tiles of
//     TILE_M x TILE_N with shared-memory A/B tiles of TILE_K, each invocation
//     owning a microM x microN register micro-tile, f32 accumulation.
//
// Every number here derives from the device limits (workgroup size chosen by
// vulkanWorkgroupSize, subgroup size, maxComputeSharedMemorySize,
// maxComputeWorkGroupCount); nothing is tuned to one device. The header is
// pure (no Vulkan or MLIR dependency) so both sides compute the identical
// plan and tile count.
//
#ifndef LIBND4J_VULKAN_MATMUL_SCHEDULE_H
#define LIBND4J_VULKAN_MATMUL_SCHEDULE_H

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/** Problem description for one matrix product C[b,m,n] = sum_k A[b,m,k] B_p[b,k,n]. */
struct VulkanMatmulProblem {
  int64_t batch = 1;
  int64_t m = 1;
  int64_t n = 1;
  int64_t k = 1;
  // Unit-stride flags of the logical (already transposed) operands. They pick
  // the coalesced cooperative-load mapping, like cuBLAS picks gemv 'N' vs 'T'.
  bool aUnitK = true;
  bool aUnitM = false;
  bool bUnitK = false;
  bool bUnitN = true;
  // Number of B operands sharing one A operand (2 for the fused gate/up
  // SwiGLU products) and of extra per-row reductions over A (1 when the
  // epilogue needs sum_k A[m,k]^2 for an RMS norm factor).
  int64_t products = 1;
  int64_t rowReductions = 0;
  int64_t accumulatorBytes = 4;
};

/** Device limits the schedule is planned against. 0 means "not queried". */
struct VulkanMatmulLimits {
  int64_t workgroupSize = 1;      // from vulkanWorkgroupSize(caps, ...)
  int64_t subgroupSize = 0;       // VulkanDeviceCaps::subgroupSize
  int64_t sharedMemoryBytes = 0;  // budget for this product's tiles
  uint32_t gridLimit[3] = {0, 0, 0};
};

struct VulkanMatmulSchedule {
  static constexpr int64_t kGemv = 1;
  static constexpr int64_t kGemm = 2;
  static constexpr int kFields = 14;
  // GEMV handles up to this many vectors (rows of a skinny A, or columns of
  // a skinny B) in one pass over the matrix operand -- the multi-column
  // mat-vec of batched decode; above it the tiled GEMM wins.
  static constexpr int64_t kGemvMaxVectors = 8;
  // Widest GEMM tile edge for a skinny product: keeps enough workgroups in
  // flight when the other edge is short.
  static constexpr int64_t kSkinnyTileEdge = 128;
  // Vulkan 1.0 guarantees at least these (VkPhysicalDeviceLimits minimums);
  // used only when the device limit has not been queried.
  static constexpr int64_t kSpecMinSharedMemoryBytes = 16384;
  static constexpr uint32_t kSpecMinWorkGroupCount = 65535;

  int64_t kernel = 0;
  int64_t workgroupSize = 1;
  // GEMV
  int64_t outputsPerGroup = 1;   // O
  int64_t reductionLanes = 1;    // R, O * R == workgroupSize
  int64_t reductionFastest = 0;  // 1: tid = o*R + r (lanes adjacent in K)
  int64_t outputsAlongM = 0;     // 1: N == 1, outputs run along M
  // GEMM
  int64_t threadsX = 1;
  int64_t threadsY = 1;
  int64_t microM = 1;
  int64_t microN = 1;
  int64_t tileK = 1;
  int64_t aLoadKFastest = 1;  // cooperative A-tile load walks K first
  int64_t bLoadKFastest = 0;  // cooperative B-tile load walks K first
  // GEMV: partial sums combined per tree-reduction pass (shared memory
  // holds reduceChunk * workgroupSize accumulators).
  int64_t reduceChunk = 1;

  int64_t tileM() const { return threadsY * microM; }
  int64_t tileN() const { return threadsX * microN; }

  std::vector<int64_t> toFields() const {
    return {kernel,   workgroupSize, outputsPerGroup, reductionLanes,
            reductionFastest, outputsAlongM, threadsX, threadsY,
            microM,   microN,        tileK,           aLoadKFastest,
            bLoadKFastest, reduceChunk};
  }

  static bool fromFields(const int64_t* f, size_t count,
                         VulkanMatmulSchedule& out) {
    if (f == nullptr || count < static_cast<size_t>(kFields)) return false;
    out.kernel = f[0];
    out.workgroupSize = f[1];
    out.outputsPerGroup = f[2];
    out.reductionLanes = f[3];
    out.reductionFastest = f[4];
    out.outputsAlongM = f[5];
    out.threadsX = f[6];
    out.threadsY = f[7];
    out.microM = f[8];
    out.microN = f[9];
    out.tileK = f[10];
    out.aLoadKFastest = f[11];
    out.bLoadKFastest = f[12];
    out.reduceChunk = f[13];
    return out.valid();
  }

  static bool isPow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

  bool valid() const {
    if (!isPow2(workgroupSize)) return false;
    if (kernel == kGemv) {
      return isPow2(outputsPerGroup) && isPow2(reductionLanes) &&
             outputsPerGroup * reductionLanes == workgroupSize &&
             reduceChunk >= 1;
    }
    if (kernel == kGemm) {
      return isPow2(threadsX) && isPow2(threadsY) &&
             threadsX * threadsY == workgroupSize && microM >= 1 &&
             microN >= 1 && tileK >= 1;
    }
    return false;
  }
};

inline int64_t vulkanMatmulCeilDiv(int64_t a, int64_t b) {
  return b <= 0 ? 0 : (a + b - 1) / b;
}

inline int64_t vulkanMatmulPow2Ceil(int64_t v) {
  int64_t p = 1;
  while (p < v && p < (int64_t{1} << 40)) p *= 2;
  return p;
}

/** Shared bytes the GEMM kernel allocates for its A/B tiles. */
inline int64_t vulkanMatmulGemmSharedBytes(const VulkanMatmulSchedule& s,
                                           const VulkanMatmulProblem& p) {
  return (s.tileM() * s.tileK + p.products * s.tileK * s.tileN()) *
         p.accumulatorBytes;
}

/**
 * GEMV accumulators per invocation: one per (product, vector) plus the
 * row sum of squares (one per A row the invocation touches).
 */
inline int64_t vulkanMatmulGemvValues(const VulkanMatmulSchedule& s,
                                      const VulkanMatmulProblem& p) {
  const int64_t vectors = s.outputsAlongM ? p.n : p.m;
  const int64_t squares =
      p.rowReductions > 0 ? (s.outputsAlongM ? 1 : vectors) : 0;
  return p.products * vectors + squares;
}

/** Shared bytes the GEMV kernel allocates for its partial sums. */
inline int64_t vulkanMatmulGemvSharedBytes(const VulkanMatmulSchedule& s,
                                           const VulkanMatmulProblem& p) {
  return s.reduceChunk * s.workgroupSize * p.accumulatorBytes;
}

/**
 * Plan the block schedule. GEMV when M or N is at most kGemvMaxVectors (the
 * CUDA M==1 gemv path, generalized to the few-column mat-vec of batched
 * decode), otherwise the shared-memory tiled GEMM.
 */
inline VulkanMatmulSchedule planVulkanMatmul(const VulkanMatmulProblem& p,
                                             const VulkanMatmulLimits& limits) {
  VulkanMatmulSchedule s;
  int64_t wg = limits.workgroupSize;
  if (!VulkanMatmulSchedule::isPow2(wg)) wg = 1;
  s.workgroupSize = wg;
  const int64_t budget = limits.sharedMemoryBytes > 0
                             ? limits.sharedMemoryBytes
                             : VulkanMatmulSchedule::kSpecMinSharedMemoryBytes;
  const int64_t skinny = p.m < p.n ? p.m : p.n;
  if (skinny <= VulkanMatmulSchedule::kGemvMaxVectors) {
    s.kernel = VulkanMatmulSchedule::kGemv;
    // Outputs run along the long edge; the short edge is the vector count.
    s.outputsAlongM = p.n < p.m ? 1 : 0;
    const int64_t values = vulkanMatmulGemvValues(s, p);
    const int64_t perValue = wg * p.accumulatorBytes;
    int64_t chunk = perValue > 0 ? budget / perValue : 1;
    if (chunk < 1) chunk = 1;
    s.reduceChunk = chunk < values ? chunk : values;
    const int64_t outputs = s.outputsAlongM ? p.m : p.n;
    // The matrix operand W[j,k]: B[k,j] for a row vector A, A[j,k] for a
    // column vector B.
    const bool wUnitK = s.outputsAlongM ? p.aUnitK : p.bUnitK;
    const bool wUnitJ = s.outputsAlongM ? p.aUnitM : p.bUnitN;
    s.reductionFastest = (wUnitK || !wUnitJ) ? 1 : 0;
    const int64_t lanes =
        (limits.subgroupSize > 0 && limits.subgroupSize < wg)
            ? vulkanMatmulPow2Ceil(limits.subgroupSize)
            : wg;
    const int64_t laneGroup = lanes > wg ? wg : lanes;
    if (s.reductionFastest) {
      // cuBLAS gemv 'T': a subgroup of lanes walks one output's K run.
      int64_t r = laneGroup;
      const int64_t kPow2 = vulkanMatmulPow2Ceil(p.k);
      if (r > kPow2) r = kPow2;
      int64_t o = wg / r;
      const int64_t jPow2 = vulkanMatmulPow2Ceil(outputs);
      if (o > jPow2) o = jPow2;
      s.outputsPerGroup = o;
      s.reductionLanes = wg / o;
    } else {
      // cuBLAS gemv 'N': adjacent lanes read adjacent outputs of one K row.
      int64_t o = laneGroup;
      const int64_t jPow2 = vulkanMatmulPow2Ceil(outputs);
      if (o > jPow2) o = jPow2;
      s.outputsPerGroup = o;
      s.reductionLanes = wg / o;
    }
    return s;
  }

  s.kernel = VulkanMatmulSchedule::kGemm;
  int log2wg = 0;
  while ((int64_t{1} << (log2wg + 1)) <= wg) ++log2wg;
  s.threadsY = int64_t{1} << (log2wg / 2);
  s.threadsX = wg / s.threadsY;
  const int64_t mPow2 = vulkanMatmulPow2Ceil(p.m);
  const int64_t nPow2 = vulkanMatmulPow2Ceil(p.n);
  s.microM = mPow2 < 4 ? mPow2 : 4;
  s.microN = nPow2 < 4 ? nPow2 : 4;
  while (s.threadsY > 1 && s.threadsY * s.microM >= 2 * mPow2) {
    s.threadsY /= 2;
    s.threadsX *= 2;
  }
  while (s.threadsX > 1 && s.threadsX * s.microN >= 2 * nPow2 &&
         s.threadsY * s.microM < mPow2) {
    s.threadsX /= 2;
    s.threadsY *= 2;
  }
  // A skinny product keeps its long tile edge bounded so the grid still
  // spreads over the device instead of a handful of very wide tiles.
  const int64_t edge = VulkanMatmulSchedule::kSkinnyTileEdge;
  while (s.tileN() > edge && s.microN > 1 && s.tileM() < s.tileN()) {
    s.microN /= 2;
  }
  while (s.tileM() > edge && s.microM > 1 && s.tileN() < s.tileM()) {
    s.microM /= 2;
  }
  const int64_t kPow2 = vulkanMatmulPow2Ceil(p.k);
  s.tileK = kPow2 < 16 ? kPow2 : 16;
  while (s.tileK > 1 && vulkanMatmulGemmSharedBytes(s, p) > budget) {
    s.tileK /= 2;
  }
  while (vulkanMatmulGemmSharedBytes(s, p) > budget &&
         (s.microM > 1 || s.microN > 1)) {
    if (s.microN >= s.microM && s.microN > 1) {
      s.microN /= 2;
    } else {
      s.microM /= 2;
    }
  }
  s.aLoadKFastest = (p.aUnitK || !p.aUnitM) ? 1 : 0;
  s.bLoadKFastest = (p.bUnitK && !p.bUnitN) ? 1 : 0;
  return s;
}

/** Number of workgroup tiles the schedule covers (before grid clamping). */
inline int64_t vulkanMatmulTileCount(const VulkanMatmulSchedule& s,
                                     const VulkanMatmulProblem& p) {
  if (s.kernel == VulkanMatmulSchedule::kGemv) {
    const int64_t outputs = s.outputsAlongM ? p.m : p.n;
    return p.batch * vulkanMatmulCeilDiv(outputs, s.outputsPerGroup);
  }
  return p.batch * vulkanMatmulCeilDiv(p.m, s.tileM()) *
         vulkanMatmulCeilDiv(p.n, s.tileN());
}

/**
 * Split a tile count over a 3-D dispatch inside maxComputeWorkGroupCount.
 * The kernels walk tiles with a workgroup-uniform grid-stride loop
 * (tile += gridX*gridY*gridZ), so a clamped grid stays correct, exactly like
 * the CUDA grid-stride loops.
 */
inline bool vulkanMatmulGrid(int64_t tiles, const uint32_t gridLimit[3],
                             uint32_t& x, uint32_t& y, uint32_t& z) {
  if (tiles <= 0) return false;
  auto lim = [&](int i) -> int64_t {
    return gridLimit != nullptr && gridLimit[i] != 0
               ? static_cast<int64_t>(gridLimit[i])
               : static_cast<int64_t>(
                     VulkanMatmulSchedule::kSpecMinWorkGroupCount);
  };
  const int64_t gx = tiles < lim(0) ? tiles : lim(0);
  const int64_t restY = vulkanMatmulCeilDiv(tiles, gx);
  const int64_t gy = restY < lim(1) ? restY : lim(1);
  const int64_t restZ = vulkanMatmulCeilDiv(restY, gy);
  const int64_t gz = restZ < lim(2) ? restZ : lim(2);
  x = static_cast<uint32_t>(gx);
  y = static_cast<uint32_t>(gy);
  z = static_cast<uint32_t>(gz);
  return true;
}

/** `array<i64: ...>` literal for one or more concatenated schedules. */
inline std::string vulkanMatmulScheduleLiteral(
    const std::vector<VulkanMatmulSchedule>& schedules) {
  std::string out = "array<i64: ";
  bool first = true;
  for (const auto& s : schedules) {
    for (int64_t v : s.toFields()) {
      if (!first) out += ", ";
      out += std::to_string(static_cast<long long>(v));
      first = false;
    }
  }
  out += ">";
  return out;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_MATMUL_SCHEDULE_H
