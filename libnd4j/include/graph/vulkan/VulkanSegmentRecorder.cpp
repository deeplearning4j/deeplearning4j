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

#include <graph/vulkan/VulkanSegmentRecorder.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanKernelEmitterCatalog.h>
#include <graph/vulkan/VulkanMatmulSchedule.h>
#include <graph/vulkan/VulkanRowSchedule.h>
#include <graph/vulkan/VulkanAttentionSchedule.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/RandomGenerator.h>
#include <helpers/FlashAttentionHelper.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <ops/declarable/helpers/stridedSliceHelpers.h>
#include <ops/declarable/helpers/einsum_shape.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/DspDiagnostics.h>
#include <array/NDArray.h>
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <system/type_boilerplate.h>
#include <system/common.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  Constructor / Destructor
// ─────────────────────────────────────────────────────────────────────────────

VulkanSegmentRecorder::VulkanSegmentRecorder(
    VulkanReplayHandle* handle, GraphCompilationPolicy compilationPolicy)
    : handle_(handle), compilationPolicy_(std::move(compilationPolicy)) {}

namespace {
std::atomic<bool> vulkanPreferBufferAddresses{false};
}

void VulkanSegmentRecorder::setBufferAddressPreference(bool enabled) {
  vulkanPreferBufferAddresses.store(enabled, std::memory_order_relaxed);
}

bool VulkanSegmentRecorder::bufferAddressPreference() {
  return vulkanPreferBufferAddresses.load(std::memory_order_relaxed);
}

VulkanSegmentRecorder::~VulkanSegmentRecorder() {
  if (handle_ == nullptr) return;
  VkDevice dev = handle_->getDevice();
  if (dev == VK_NULL_HANDLE) return;

  // The owning replay fence covers every dispatch that can reference these
  // recorder-local descriptors and buffers.
  if (handle_->waitForReplayIdle() != VK_SUCCESS) return;

  // Destroy the exactly-sized per-dispatch pools. Each destruction also frees
  // the descriptor set allocated from that pool.
  for (VkDescriptorPool pool : descriptorPools_) {
    if (pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, pool, nullptr);
  }
  descriptorPools_.clear();

  // Random-state buffers are recorder-owned. The replay fence above proves no
  // recorded dispatch can still reference them, so reclaim them immediately.
  VulkanMemoryPool& memoryPool = VulkanMemoryPool::getInstance();
  for (auto& binding : randomStateBindings_) {
    if (binding.operand.specialToken != nullptr) {
      memoryPool.freeImmediate(binding.operand.specialToken);
    }
  }
  randomStateBindings_.clear();
  for (auto& binding : runtimeParamsBindings_) {
    if (binding.operand.specialToken != nullptr) {
      memoryPool.freeImmediate(binding.operand.specialToken);
    }
  }
  runtimeParamsBindings_.clear();
  for (auto& binding : bufferAddressBindings_) {
    if (binding.operand.specialToken != nullptr) memoryPool.freeImmediate(binding.operand.specialToken);
  }
  bufferAddressBindings_.clear();
  for (auto& binding : tokenSamplerScratchBindings_) {
    if (binding.specialToken != nullptr) {
      memoryPool.freeImmediate(binding.specialToken);
    }
  }
  tokenSamplerScratchBindings_.clear();
  // Status words live in that scratch: their registrations go with it.
  replayStatusChecks_.clear();
  if (placeholderBinding_.specialToken != nullptr) {
    memoryPool.freeImmediate(placeholderBinding_.specialToken);
    placeholderBinding_ = OperandBinding{};
  }

  // NDArray operand VkBuffers belong to VulkanMemoryPool/DataBuffer. Descriptor
  // sets only borrow them, exactly like a CUDA graph borrows stable pointers.
  bindings_.clear();
}

// ─────────────────────────────────────────────────────────────────────────────
//  Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

namespace {

// Logical order of a reshape-family copy. reshape puts its order marker
// (-99 'c' / -102 'f') FIRST; reshape_no_copy puts it LAST, after the
// dimensions (or alone when the shape arrives as input 1). No marker means 'c'.
struct ReshapeCopyOrder {
  char order = 'c';
  int markerCount = 0;
  bool leadingMarker = false;
};

ReshapeCopyOrder reshapeCopyOrder(const NativeSlot& slot) {
  ReshapeCopyOrder result;
  const int count = slot.args.numIArgs;
  if (count <= 0 || slot.args.iArgs == nullptr) return result;
  auto isMarker = [](sd::LongType value) {
    return value == -99 || value == -102;
  };
  if (isMarker(slot.args.iArgs[0])) {
    result.order = static_cast<char>(-slot.args.iArgs[0]);
    result.markerCount = 1;
    result.leadingMarker = true;
  } else if (isMarker(slot.args.iArgs[count - 1])) {
    result.order = static_cast<char>(-slot.args.iArgs[count - 1]);
    result.markerCount = 1;
  }
  return result;
}

VulkanRandomStateWords randomStateWords(RandomGenerator& state) {
  const uint64_t root = static_cast<uint64_t>(state.rootState());
  const uint64_t node = static_cast<uint64_t>(state.nodeState());
  return {static_cast<uint32_t>(root), static_cast<uint32_t>(root >> 32),
          static_cast<uint32_t>(node), static_cast<uint32_t>(node >> 32)};
}

std::string mlirFloatLiteral(double value) {
  std::ostringstream literal;
  literal << std::scientific
          << std::setprecision(std::numeric_limits<double>::max_digits10)
          << value;
  return literal.str();
}

std::string mlirScalarLiteral(double value, const std::string& type) {
  if (!type.empty() && type.front() == 'f') {
    return mlirFloatLiteral(value) + " : " + type;
  }
  std::ostringstream literal;
  literal << static_cast<long long>(value) << " : " << type;
  return literal.str();
}

struct DispatchGeometry {
  uint32_t x = 1;
  uint32_t y = 1;
  uint32_t z = 1;
};

using VulkanValidateCallback = bool (*)(const NativeSlot&, NDArray**, int,


                                        NDArray**, int, const VulkanDeviceCaps&);
using VulkanEmitCallback = std::string (*)(const NativeSlot&, NDArray**, int,
                                           NDArray**, int, const VulkanDeviceCaps&);
// The device caps let a geometry callback size workgroups exactly like the
// matching emit callback (vulkanWorkgroupSize) and clamp the grid to
// maxComputeWorkGroupCount.
using VulkanGeometryCallback = bool (*)(const NativeSlot&, NDArray**, int,
                                        NDArray**, int,
                                        const VulkanDeviceCaps&,
                                        DispatchGeometry&);

struct VulkanOpHandler {
  VulkanValidateCallback validate;
  VulkanEmitCallback emitMlir;
  VulkanGeometryCallback dispatchGeometry;
};

struct VulkanPolicy {
  static constexpr bool matmul = false;
  static constexpr bool rmsNorm = false;
  static constexpr bool rope = false;
  static constexpr bool binary = false;
  static constexpr bool unary = false;
  static constexpr bool softmax = false;
  static constexpr bool layerNorm = false;
  static constexpr bool gather = false;
  static constexpr bool concat = false;
  static constexpr bool transpose = false;
  static constexpr bool transposeDefaultReverse = false;
  static constexpr bool movement = false;
  static constexpr bool split = false;
  static constexpr bool constant = false;
  static constexpr bool reduction = false;
  static constexpr bool structuredCompute = false;
  static constexpr bool multiOutputElementwise = false;
  static constexpr bool contractMovement = false;
  static constexpr bool batchedMatrixList = false;
  static constexpr bool indexedTadMovement = false;
  static constexpr bool ternary = false;
  static constexpr bool topK = false;
  static constexpr bool prefixScan = false;
  static constexpr bool einsum = false;
  static constexpr bool weightedLoss = false;
  static constexpr bool broadcastBinaryBp = false;
  static constexpr bool matmulBp = false;
  static constexpr bool weightedLossGrad = false;
  static constexpr bool optimizerUpdater = false;
  static constexpr bool tokenSampler = false;
  static constexpr bool sort = false;
};
struct MatmulPolicy : VulkanPolicy { static constexpr bool matmul = true; };
struct RmsNormPolicy : VulkanPolicy { static constexpr bool rmsNorm = true; };
struct RopePolicy : VulkanPolicy { static constexpr bool rope = true; };
struct BinaryPolicy : VulkanPolicy { static constexpr bool binary = true; };
struct UnaryPolicy : VulkanPolicy { static constexpr bool unary = true; };
struct TernaryPolicy : VulkanPolicy { static constexpr bool ternary = true; };
struct SoftmaxPolicy : VulkanPolicy { static constexpr bool softmax = true; };
struct LayerNormPolicy : VulkanPolicy { static constexpr bool layerNorm = true; };
struct GatherPolicy : VulkanPolicy { static constexpr bool gather = true; };
struct ConcatPolicy : VulkanPolicy { static constexpr bool concat = true; };
struct TransposePolicy : VulkanPolicy {
  static constexpr bool transpose = true;
  static constexpr bool transposeDefaultReverse = true;
};
struct PermutePolicy : VulkanPolicy { static constexpr bool transpose = true; };
struct MovementPolicy : VulkanPolicy { static constexpr bool movement = true; };
struct SplitPolicy : VulkanPolicy { static constexpr bool split = true; };
struct ConstantPolicy : VulkanPolicy { static constexpr bool constant = true; };
struct ReductionPolicy : VulkanPolicy { static constexpr bool reduction = true; };
struct StructuredComputePolicy : VulkanPolicy { static constexpr bool structuredCompute = true; };
struct MultiOutputElementwisePolicy : VulkanPolicy {
  static constexpr bool multiOutputElementwise = true;
};
struct ContractMovementPolicy : VulkanPolicy {
  static constexpr bool contractMovement = true;
};
struct BatchedMatrixListPolicy : VulkanPolicy {
  static constexpr bool batchedMatrixList = true;
};
struct IndexedTadMovementPolicy : VulkanPolicy {
  static constexpr bool indexedTadMovement = true;
};
struct TopKPolicy : VulkanPolicy { static constexpr bool topK = true; };
struct PrefixScanPolicy : VulkanPolicy {
  static constexpr bool prefixScan = true;
};
struct EinsumPolicy : VulkanPolicy { static constexpr bool einsum = true; };
// Carries all four TOKEN_SAMPLER catalog ops (sampling_penalties,
// typical_p_filter, xtc_filter, token_sample) -- they share one
// VulkanLoweringContract value, so they share one Policy too; the validate
// and emit branches below dispatch further by emitter->recipe, same idea as
// PrefixScanPolicy dispatching on prefixScanAxisMask internally.
struct TokenSamplerPolicy : VulkanPolicy { static constexpr bool tokenSampler = true; };
// All six legacy_sort descriptors (VulkanLoweringContract::SORT).
struct SortPolicy : VulkanPolicy { static constexpr bool sort = true; };
struct WeightedLossPolicy : VulkanPolicy {
  static constexpr bool weightedLoss = true;
};
struct BroadcastBinaryBpPolicy : VulkanPolicy {
  static constexpr bool broadcastBinaryBp = true;
};
struct MatmulBpPolicy : VulkanPolicy {
  static constexpr bool matmulBp = true;
};
struct WeightedLossGradPolicy : VulkanPolicy {
  static constexpr bool weightedLossGrad = true;
};
struct OptimizerUpdaterPolicy : VulkanPolicy {
  static constexpr bool optimizerUpdater = true;
};

template <typename Policy>
static bool validateVulkanOp(const NativeSlot&, NDArray**, int, NDArray**, int,
                             const VulkanDeviceCaps&);
template <typename Policy>
static std::string emitVulkanOp(const NativeSlot&, NDArray**, int, NDArray**, int,
                                const VulkanDeviceCaps&);
template <typename Policy>
static bool vulkanDispatchGeometry(const NativeSlot&, NDArray**, int,
                                   NDArray**, int, const VulkanDeviceCaps&,
                                   DispatchGeometry&);

static bool validateCatalogOp(const NativeSlot&, NDArray**, int,
                              NDArray**, int, const VulkanDeviceCaps&);
static std::string emitCatalogOp(const NativeSlot&, NDArray**, int,
                                 NDArray**, int, const VulkanDeviceCaps&);
static bool catalogDispatchGeometry(const NativeSlot&, NDArray**, int,
                                    NDArray**, int, const VulkanDeviceCaps&,
                                    DispatchGeometry&);
// Convolution family admission (VulkanLoweringContract::CONVOLUTION): plans
// the stage sequence recordConvolutionStages records; defined in the
// "convolution family" block below.
static bool vulkanConvolutionAdmitted(const NativeSlot&, NDArray**, int,
                                      NDArray**, int, const VulkanDeviceCaps&);
// General multi-stage op admission (VulkanLoweringContract::GENERAL_STAGES):
// plans the stage sequence recordGeneralOpStages records; defined in the
// "general op stages" block below.
static bool vulkanGeneralOpAdmitted(const NativeSlot&, NDArray**, int,
                                    NDArray**, int, const VulkanDeviceCaps&);

// ── Block-structured matrix products (VulkanMatmulSchedule.h) ─────────────
// One plan per matmul-shaped carrier: the workgroup size from
// vulkanWorkgroupSize(caps), one VulkanMatmulSchedule per product (two for
// matmul_bp), and the grid that both the dispatch geometry and the lowering
// (nd4j.dispatch_grid) use, clamped to maxComputeWorkGroupCount -- the
// kernels walk tiles with a grid-stride loop, so clamping never drops work.
struct VulkanMatmulCarrierPlan {
  int64_t workgroupSize = 1;
  std::vector<VulkanMatmulSchedule> schedules;
  uint32_t grid[3] = {1, 1, 1};

  // ", nd4j.workgroup_size = W : i64, nd4j.matmul_schedule = array<...>,
  //  nd4j.dispatch_grid = array<i64: x, y, z>"
  std::string headerAttrs() const {
    std::string out = ", nd4j.workgroup_size = ";
    out += std::to_string(static_cast<long long>(workgroupSize));
    out += " : i64, nd4j.matmul_schedule = ";
    out += vulkanMatmulScheduleLiteral(schedules);
    out += ", nd4j.dispatch_grid = array<i64: ";
    out += std::to_string(grid[0]) + ", " + std::to_string(grid[1]) + ", " +
           std::to_string(grid[2]) + ">";
    return out;
  }
};

/// Plan one launch computing every problem. The shared-memory budget is the
/// device's, split evenly between the products that live in one kernel.
static bool planVulkanMatmulCarrier(
    const std::vector<VulkanMatmulProblem>& problems,
    const VulkanDeviceCaps& caps, VulkanMatmulCarrierPlan& plan) {
  if (problems.empty()) return false;
  int64_t accumulatorBytes = 4;
  for (const auto& p : problems) {
    if (p.batch < 1 || p.m < 1 || p.n < 1 || p.k < 1) return false;
    accumulatorBytes = std::max(accumulatorBytes, p.accumulatorBytes);
  }
  VulkanMatmulLimits limits;
  limits.workgroupSize = vulkanWorkgroupSize(caps, 256, accumulatorBytes);
  limits.subgroupSize = static_cast<int64_t>(caps.subgroupSize);
  const int64_t shared =
      caps.maxComputeSharedMemorySize != 0
          ? static_cast<int64_t>(caps.maxComputeSharedMemorySize)
          : VulkanMatmulSchedule::kSpecMinSharedMemoryBytes;
  limits.sharedMemoryBytes = shared / static_cast<int64_t>(problems.size());
  for (int d = 0; d < 3; ++d) limits.gridLimit[d] = caps.maxComputeWorkGroupCount[d];

  plan = VulkanMatmulCarrierPlan{};
  plan.workgroupSize = limits.workgroupSize;
  int64_t tiles = 0;
  int64_t sharedBytes = 0;
  for (const auto& p : problems) {
    VulkanMatmulSchedule s = planVulkanMatmul(p, limits);
    if (!s.valid()) return false;
    sharedBytes += s.kernel == VulkanMatmulSchedule::kGemv
                       ? vulkanMatmulGemvSharedBytes(s, p)
                       : vulkanMatmulGemmSharedBytes(s, p);
    tiles = std::max(tiles, vulkanMatmulTileCount(s, p));
    plan.schedules.push_back(s);
  }
  if (sharedBytes > shared) return false;
  return vulkanMatmulGrid(tiles, limits.gridLimit, plan.grid[0], plan.grid[1],
                          plan.grid[2]);
}

/// Plan helper for other recipes that lower through the broadcast-matmul
/// carrier (A[batch.., M, K] x B[K, N] or batched B -> C[batch.., M, N]).
/// Appends the schedule attributes to `extraHeaderAttrs` and returns the
/// dispatch grid the recorder must use for that carrier.
static bool vulkanBroadcastMatmulCarrierPlan(
    int64_t batch, int64_t m, int64_t n, int64_t k, bool aUnitK, bool aUnitM,
    bool bUnitK, bool bUnitN, const VulkanDeviceCaps& caps,
    std::string& extraHeaderAttrs, uint32_t& gx, uint32_t& gy, uint32_t& gz,
    int64_t accumulatorBytes = 4) {
  VulkanMatmulProblem p;
  p.batch = batch;
  p.m = m;
  p.n = n;
  p.k = k;
  p.aUnitK = aUnitK;
  p.aUnitM = aUnitM;
  p.bUnitK = bUnitK;
  p.bUnitN = bUnitN;
  p.accumulatorBytes = accumulatorBytes;
  VulkanMatmulCarrierPlan plan;
  if (!planVulkanMatmulCarrier({p}, caps, plan)) return false;
  extraHeaderAttrs += plan.headerAttrs();
  gx = plan.grid[0];
  gy = plan.grid[1];
  gz = plan.grid[2];
  return true;
}

static const VulkanKernelEmitterInfo* emitterForSlot(
    const NativeSlot& slot) {
  if (slot.legacy.legacyOpType != LEGACY_NOT_SET) {
    const auto family =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    return family.has_value()
               ? findVulkanLegacyKernelEmitter(*family,
                                               slot.legacy.legacyOpNum)
               : nullptr;
  }
  return findVulkanKernelEmitter(slot.ident.opHash);
}

// The equation recipe the lowering will emit for this slot. Legacy emitters
// are catalogued as LEGACY_GENERIC, so recipe-specific argument freezing must
// key on this, never on emitter.recipe directly.
static VulkanKernelRecipe semanticRecipeForSlot(
    const VulkanKernelEmitterInfo& emitter, const NativeSlot& slot) {
  if (emitter.recipe != VulkanKernelRecipe::LEGACY_GENERIC ||
      slot.legacy.legacyOpType == LEGACY_NOT_SET) {
    return emitter.recipe;
  }
  const auto family = vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
  return family.has_value()
             ? vulkanLegacySemanticRecipe(*family, slot.legacy.legacyOpNum)
             : VulkanKernelRecipe::UNSUPPORTED;
}

// MatchCondition {compare, eps, mode} frozen at full double precision.
static std::string matchConditionAttributes(const double* tArgs) {
  std::ostringstream text;
  text << std::scientific
       << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (int i = 0; i < 3; ++i) {
    text << "                    nd4j.scalar" << i << " = " << tArgs[i]
         << " : f64,\n";
  }
  return text.str();
}

// One f64 attribute literal; NaN/inf travel as their IEEE-754 bit pattern,
// which the MLIR float-attribute parser accepts and decimal text cannot carry.
static std::string mlirF64AttributeLiteral(double value) {
  std::ostringstream text;
  if (std::isfinite(value)) {
    text << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << value;
  } else {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    text << "0x" << std::hex << std::uppercase << std::setw(16)
         << std::setfill('0') << bits;
  }
  text << " : f64";
  return text.str();
}

// ops.h CompareAndSet / CompareAndReplace read {compare, _, eps, mode} and
// CompareAndSetTransform {compare, set, eps, mode} (exactly four TArgs, see
// the catalogue contract); CPU's `(int) params[3]` fixes the mode.
static std::string compareAndSetAttributes(const NativeSlot& slot,
                                           bool withSet) {
  if (slot.args.numTArgs != 4) return "";
  std::string text = ", nd4j.cas_compare = " +
                     mlirF64AttributeLiteral(slot.args.tArgs[0]);
  if (withSet) {
    text += ", nd4j.cas_set = " + mlirF64AttributeLiteral(slot.args.tArgs[1]);
  }
  text += ", nd4j.cas_eps = " + mlirF64AttributeLiteral(slot.args.tArgs[2]) +
          ", nd4j.cas_mode = " +
          std::to_string(static_cast<int>(slot.args.tArgs[3])) + " : i64";
  return text;
}

// The mode is CPU's `(int) params[3]`; a value outside int is undefined there,
// so only a finite in-range mode is admitted.
static bool compareAndSetModeAdmissible(const NativeSlot& slot) {
  return slot.args.numTArgs == 4 && std::isfinite(slot.args.tArgs[3]) &&
         slot.args.tArgs[3] > static_cast<double>(
                                  std::numeric_limits<int>::min()) - 1.0 &&
         slot.args.tArgs[3] < static_cast<double>(
                                  std::numeric_limits<int>::max()) + 1.0;
}

static std::string emitterIdentityAttributes(const NativeSlot& slot) {
  std::ostringstream attributes;
  if (slot.legacy.legacyOpType != LEGACY_NOT_SET) {
    const auto family =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    if (!family.has_value()) return "";
    attributes << "nd4j.legacy_family = "
               << static_cast<int>(*family)
               << " : i32, nd4j.legacy_op_num = "
               << slot.legacy.legacyOpNum << " : i32";
  } else {
    attributes << "nd4j.op_hash = "
               << static_cast<long long>(slot.ident.opHash) << " : i64";
  }
  return attributes.str();
}

static std::string emitterPipelineKey(const NativeSlot& slot) {
  if (slot.legacy.legacyOpType != LEGACY_NOT_SET) {
    const auto family =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    if (!family.has_value()) return "";
    return "legacy:" + std::to_string(static_cast<int>(*family)) + ":" +
           std::to_string(slot.legacy.legacyOpNum);
  }
  return "descriptor:" + std::to_string(slot.ident.opHash);
}

static const VulkanOpHandler* findVulkanHandler(const NativeSlot& slot) {
  if (emitterForSlot(slot) == nullptr) return nullptr;
  static const VulkanOpHandler handler{
      &validateCatalogOp, &emitCatalogOp, &catalogDispatchGeometry};
  return &handler;
}

template <typename T>
struct VulkanFloatType {
  using AccT = typename simdOps::AggregateType<T>::type;

  static bool supported(const VulkanDeviceCaps& caps) {
    if constexpr (std::is_same_v<T, bfloat16>) {
      // BF16 follows the Triton contract (native bf16 element type, f32
      // compute/accumulation, RNE narrowing at the store). Carriers keep
      // memref<...xbf16>; VulkanBf16StoragePass in VulkanPipelineCache.cpp
      // legalizes the storage to its raw 16-bit pattern (i16) before
      // GPU->SPIR-V, so the device needs exactly the i16 storage ABI:
      // storageBuffer16BitAccess plus the Int16 capability. No Float16
      // capability is involved.
      return caps.storage16 && caps.int16;
    } else if constexpr (sizeof(T) * CHAR_BIT == 16) {
      return caps.fp16 && caps.storage16;
    } else if constexpr (sizeof(T) * CHAR_BIT == 32) {
      return true;
    } else if constexpr (sizeof(T) * CHAR_BIT == 64) {
      return caps.fp64;
    }
    return false;
  }

  static std::string storageType() {
    if constexpr (std::is_same_v<T, bfloat16>) {
      return "bf16";
    }
    return "f" + std::to_string(sizeof(T) * CHAR_BIT);
  }

  static std::string accumulatorType() {
    return "f" + std::to_string(sizeof(AccT) * CHAR_BIT);
  }
};

template <typename T>
static void selectMlirFloatTypes(const VulkanDeviceCaps& caps,
                                 std::string& storageType,
                                 std::string& accumulatorType) {

  if (!VulkanFloatType<T>::supported(caps)) return;
  storageType = VulkanFloatType<T>::storageType();

  accumulatorType = VulkanFloatType<T>::accumulatorType();
}

static bool isFrameworkFloatSelectorType(sd::DataType dataType) {
  return DataTypeUtils::isR(dataType) &&
         DataTypeUtils::sizeOfElement(dataType) * CHAR_BIT >= 16;
}

static bool selectMlirFloatTypes(sd::DataType dataType,
                                 const VulkanDeviceCaps& caps,
                                 std::string& storageType,
                                 std::string& accumulatorType) {
  storageType.clear();
  accumulatorType.clear();
  if (!isFrameworkFloatSelectorType(dataType)) return false;
  BUILD_SINGLE_SELECTOR(dataType, selectMlirFloatTypes,
                        (caps, storageType, accumulatorType), SD_FLOAT_TYPES);
  return !storageType.empty();
}

template <typename T>
static void roundToStorageType(double& value) {
  value = static_cast<double>(static_cast<T>(value));
}

// The value a CPU helper holds after casting a scalar parameter to the storage
// type T (applyScalar's scalar array, static_cast<T>(parameter)), widened
// exactly to f64. A HALF/BFLOAT16 kernel computes in f32, so it must compare
// against or multiply by this value, not by f32(parameter).
static double roundToStorage(sd::DataType dataType, double value) {
  if (!isFrameworkFloatSelectorType(dataType)) return value;
  BUILD_SINGLE_SELECTOR(dataType, roundToStorageType, (value), SD_FLOAT_TYPES);
  return value;
}

// thresholdedrelu_bp (cpu/activations.cpp) tests `x > theta` with theta a
// double. FLOAT32 x promotes to double, so the f32 threshold is the largest
// float t with (x > t) == ((double)x > theta) for every float x: f32(theta),
// stepped down one ulp when it rounded up. HALF/BFLOAT16 operators compare in
// float against (float)theta, and DOUBLE compares exactly. NaN stays NaN.
static double thresholdedReluBackwardThreshold(sd::DataType dataType,
                                               double theta) {
  if (dataType == sd::DataType::DOUBLE) return theta;
  const float rounded = static_cast<float>(theta);
  if (dataType == sd::DataType::FLOAT32 &&
      static_cast<double>(rounded) > theta) {
    return static_cast<double>(
        std::nextafter(rounded, -std::numeric_limits<float>::infinity()));
  }
  return static_cast<double>(rounded);
}

template <typename I>
static void selectMlirIntegerTypes(const VulkanDeviceCaps& caps,
                                   std::string& storageType,
                                   std::string& accumulatorType,
                                   bool& isUnsigned) {
  if constexpr (std::is_integral_v<I> && !std::is_same_v<I, bool> &&
                (sizeof(I) == 1 || sizeof(I) == 2)) {
    // Sub-32-bit integers use the BOOL storage ABI: narrow storage, i32
    // compute. Arithmetic wraps exactly as the CPU templates' int promotion
    // followed by the narrowing store.
    if constexpr (sizeof(I) == 1) {
      if (!caps.storage8) return;
    } else {
      // i16 storage needs the Int16 capability as well; see the target env
      // in VulkanPipelineCache.
      if (!caps.storage16 || !caps.int16) return;
    }
    storageType = "i" + std::to_string(sizeof(I) * CHAR_BIT);
    accumulatorType = "i32";
    isUnsigned = std::is_unsigned_v<I>;
  } else if constexpr (std::is_integral_v<I> && !std::is_same_v<I, bool> &&
                       (sizeof(I) == 4 || sizeof(I) == 8)) {
    if constexpr (sizeof(I) == 8) {
      if (!caps.int64) return;
    }
    const auto bitWidth = sizeof(I) * CHAR_BIT;
    storageType = "i" + std::to_string(bitWidth);
    accumulatorType = storageType;
    isUnsigned = std::is_unsigned_v<I>;
  }
}

/// Select only storage ABIs whose required feature state is represented by
/// VulkanDeviceCaps. Float16/32/64 use the real feature gates above; signed and
/// unsigned 32-bit integers are core storage types, while 64-bit integer
/// storage is enabled only when shaderInt64 is available. BOOL and 8-bit
/// integers use byte-addressed storage only when storageBuffer8BitAccess is
/// enabled; 16-bit integers need storageBuffer16BitAccess. All three compute
/// in i32.
static bool selectMlirScalarTypes(sd::DataType dataType,
                                  const VulkanDeviceCaps& caps,
                                  std::string& storageType,
                                  std::string& accumulatorType,
                                  bool& isUnsigned) {
  storageType.clear();
  accumulatorType.clear();
  isUnsigned = false;
  if (dataType == sd::DataType::FLOAT8 ||
      dataType == sd::DataType::FLOAT8_E5M2) {
    // FLOAT8/FLOAT8_E5M2 are byte-packed minifloats (OCP E4M3FN / E5M2), not
    // ordinary small integers or IEEE floats. They share the BOOL/int8
    // byte-addressed storage ABI (gated by storageBuffer8BitAccess) but the
    // raw byte must be decoded/encoded with float8.h-matching bit semantics
    // by the CAST lowering, never reinterpreted as a plain integer value.
    if (!caps.storage8) return false;
    storageType = "i8";
    accumulatorType = "f32";
    isUnsigned = true;
    return true;
  }
  if (isFrameworkFloatSelectorType(dataType)) {
    return selectMlirFloatTypes(
        dataType, caps, storageType, accumulatorType);
  }
  if (DataTypeUtils::isB(dataType)) {
    if (!caps.storage8) return false;
    storageType = "i8";
    accumulatorType = "i32";
    isUnsigned = true;
    return true;
  }
  if (!DataTypeUtils::isZ(dataType)) {
    return false;
  }
  BUILD_SINGLE_SELECTOR(dataType, selectMlirIntegerTypes,
                        (caps, storageType, accumulatorType, isUnsigned),
                        SD_INTEGER_TYPES);
  return !storageType.empty();
}

template <typename T>
static void selectFloatingScalarLimit(bool maximum, double& value,
                                      bool& supported) {
  // Every SD_FLOAT_TYPES member (including bfloat16, whose limits are
  // exact in double) has a representable framework min/max.
  value = static_cast<double>(maximum ? DataTypeUtils::max<T>()
                                      : DataTypeUtils::min<T>());
  supported = true;
}

template <typename I>
static void selectIntegerScalarLimit(bool maximum, double& value,
                                     bool& supported) {
  if constexpr (std::is_integral_v<I> && sizeof(I) == 4 &&
                !std::is_same_v<I, bool>) {
    value = static_cast<double>(maximum ? DataTypeUtils::max<I>()
                                        : DataTypeUtils::min<I>());
    supported = true;
  }
}

static bool supportedScalarLimit(sd::DataType dataType, bool maximum,
                                 double& value) {
  bool supported = false;
  if (isFrameworkFloatSelectorType(dataType)) {
    BUILD_SINGLE_SELECTOR(dataType, selectFloatingScalarLimit,
                          (maximum, value, supported), SD_FLOAT_TYPES);
  } else if (DataTypeUtils::isZ(dataType) && !DataTypeUtils::isB(dataType)) {
    BUILD_SINGLE_SELECTOR(dataType, selectIntegerScalarLimit,
                          (maximum, value, supported), SD_INTEGER_TYPES);
  }
  return supported;
}

/// Storage of a gather-family id operand (gather, embedding_lookup,
/// gather_nd). The lowering (readGatherIndexOperand / loadClampedGatherIndex
/// in VulkanOpLowerings.cpp) widens it in-shader and clamps with CUDA's
/// static_cast<LongType> semantics.
struct VulkanIndexStorage {
  std::string elementType;  // i8 / i16 / i32 / i64 MemRef element
  bool isUnsigned = false;  // zero-extend (UINT8/16) or ugt-clamp (UINT32)
  bool bytePairs = false;   // i16 id read as two i8 bytes (trailing [2] dim)
};

template <typename I>
static void selectVulkanIndexStorageTyped(const VulkanDeviceCaps& caps,
                                          VulkanIndexStorage& storage) {
  if constexpr (std::is_integral_v<I> && !std::is_same_v<I, bool>) {
    constexpr size_t bytes = sizeof(I);
    if constexpr (bytes == 8) {
      if (!caps.int64) return;
    }
    if constexpr (bytes == 2) {
      if (caps.storage16 && !caps.int16) {
        storage.elementType = "i8";
        storage.bytePairs = true;
        storage.isUnsigned = std::is_unsigned_v<I>;
        return;
      }
    }
    storage.elementType = "i" + std::to_string(bytes * CHAR_BIT);
    // UINT64 ids are signed-reinterpreted exactly like CUDA's
    // static_cast<LongType> (gather_index_cast.cuh): above INT64_MAX they are
    // negative and clamp to 0, so they are never marked unsigned.
    storage.isUnsigned = std::is_unsigned_v<I> && bytes < 8;
  }
}

/// Every integer id dtype CUDA/CPU gather, gather_nd and embedding_lookup
/// accept (INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64) and how the
/// shader reads it on this device. Narrow ids follow the narrow-integer
/// storage ABI already used for BOOL/int8/int16 data:
///   - i8: the pipeline target env (VulkanPipelineCache) never declares
///     StorageBuffer8BitAccess, so MLIR's emulateLT32BitScalarTypes turns the
///     i8 MemRef into i32 words and MemRefToSPIRV's IntLoadOpPattern loads the
///     word, shifts and masks. That is legal with or without
///     storageBuffer8BitAccess, and VulkanMemoryPool pads every VkBuffer to
///     whole words (storageWordPaddedSize) so the last word is in bounds.
///   - i16 with storageBuffer16BitAccess + shaderInt16: native i16 loads.
///   - i16 without storageBuffer16BitAccess: word-emulated exactly as i8.
///   - i16 with storageBuffer16BitAccess but no shaderInt16: an i16 MemRef
///     cannot legalize (StorageBuffer16BitAccess keeps i16 elements, scalars
///     widen to i32), so the id is read as its two little-endian bytes through
///     a word-emulated i8 view of the same binding (bytePairs).
///   - i64 needs shaderInt64 (as for every i64 Vulkan operand).
static bool selectVulkanIndexStorage(sd::DataType dataType,
                                     const VulkanDeviceCaps& caps,
                                     VulkanIndexStorage& storage) {
  storage = VulkanIndexStorage{};
  if (!DataTypeUtils::isZ(dataType) || DataTypeUtils::isB(dataType)) {
    return false;
  }
  BUILD_SINGLE_SELECTOR(dataType, selectVulkanIndexStorageTyped,
                        (caps, storage), SD_INTEGER_TYPES);
  return !storage.elementType.empty();
}

static std::string mlirMemrefBody(NDArray* array,
                                  const std::string& elementType);

/// MemRef body for an id operand. bytePairs appends a [2] byte dimension and
/// rescales the element strides/offset of the 16-bit array to bytes, so
/// ids[c..., b] addresses byte b (little-endian) of the 16-bit id at c.
static std::string vulkanIndexMemrefBody(NDArray* array,
                                         const VulkanIndexStorage& storage) {
  if (!storage.bytePairs) return mlirMemrefBody(array, storage.elementType);
  if (array == nullptr || array->rankOf() < 0) return "";
  std::ostringstream type;
  for (int d = 0; d < array->rankOf(); ++d) {
    type << array->sizeAt(d) << "x";
  }
  type << "2xi8, strided<[";
  const sd::LongType* strides = shape::stride(array->shapeInfo());
  for (int d = 0; d < array->rankOf(); ++d) {
    type << strides[d] * 2 << ", ";
  }
  type << "1], offset: " << array->offset() * 2 << ">";
  return type.str();
}

template <typename I>
static void selectVulkanIntegerDtypeBit(uint32_t& bit) {
  if constexpr (std::is_integral_v<I> && !std::is_same_v<I, bool>) {
    if constexpr (sizeof(I) == 4) {
      bit = std::is_signed_v<I> ? VULKAN_DTYPE_SIGNED_INT32
                                : VULKAN_DTYPE_UNSIGNED_INT32;
    } else if constexpr (sizeof(I) < 4) {
      bit = VULKAN_DTYPE_NARROW_INT;
    } else {
      bit = VULKAN_DTYPE_INDEX;
    }
  }
}

// 0 = not a float8 kind, 1 = OCP E4M3FN (sd::DataType::FLOAT8), 2 = OCP E5M2
// (sd::DataType::FLOAT8_E5M2). Threaded through as an MLIR i32 attribute so
// VulkanOpLowerings.cpp's CAST lowering knows which byte codec to run; the
// "i8" MLIR storage type alone cannot distinguish float8 bytes from an
// ordinary INT8/UINT8/BOOL payload.
static int32_t vulkanFloat8Kind(sd::DataType dataType) {
  if (dataType == sd::DataType::FLOAT8) return 1;
  if (dataType == sd::DataType::FLOAT8_E5M2) return 2;
  return 0;
}

static uint32_t vulkanDtypeBit(sd::DataType dataType) {
  // FLOAT8/FLOAT8_E5M2 are byte-packed minifloats, not IEEE floats: classify
  // them under their own bit so ops that only declare VULKAN_DTYPE_FLOAT
  // (sigmoid, relu, tanh, ...) keep rejecting them instead of silently
  // treating the raw e4m3/e5m2 byte as an ordinary float operand.
  if (dataType == sd::DataType::FLOAT8 ||
      dataType == sd::DataType::FLOAT8_E5M2) {
    return VULKAN_DTYPE_FLOAT8;
  }
  if (DataTypeUtils::isR(dataType)) return VULKAN_DTYPE_FLOAT;
  if (DataTypeUtils::isB(dataType)) return VULKAN_DTYPE_BOOL;
  if (!DataTypeUtils::isZ(dataType)) return VULKAN_DTYPE_NONE;
  uint32_t bit = VULKAN_DTYPE_NONE;
  BUILD_SINGLE_SELECTOR(dataType, selectVulkanIntegerDtypeBit, (bit),
                        SD_INTEGER_TYPES);
  return bit;
}

/// dtypeSupport names the payload values an emitter loads and computes with.
/// Count and index reductions instead materialize an integer result whose type
/// is fixed by the result trait and checked exactly by the reduction policy, so
/// their output may also use the framework's 64-bit index storage.
static uint32_t vulkanOutputDtypeSupport(
    const VulkanKernelEmitterInfo& emitter) {
  uint32_t support = emitter.dtypeSupport;
  if (hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_COUNT_RESULT) ||
      hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_INDEX_RESULT)) {
    support |= VULKAN_DTYPE_INDEX;
  }
  // A cast writes any payload it can narrow, BOOL included: like CUDA's
  // cast (static_cast<bool>(x)), the destination stores the source's truth
  // (nonzero -> 1), which the CAST lowering derives from nd4j.output_bool.
  if (emitter.family == VulkanKernelFamily::CAST) {
    support |= VULKAN_DTYPE_BOOL;
  }
  return support;
}

/// Recipes whose integer lowering is exact in an i32 accumulator over 8/16-bit
/// storage: values are widened on load (sign- or zero-extended per dtype) and
/// truncated on store, the same ABI BOOL already uses. Recipes that depend on
/// the storage width for overflow or bit patterns (shifts, bitwise, abs of the
/// minimum value, ...) stay on the 32-bit integer bits only.
static bool narrowIntegerRecipe(VulkanKernelRecipe recipe) {
  switch (recipe) {
    case VulkanKernelRecipe::ADD:
    case VulkanKernelRecipe::SUBTRACT:
    case VulkanKernelRecipe::MULTIPLY:
    case VulkanKernelRecipe::DIVIDE:
    case VulkanKernelRecipe::REVERSE_DIVIDE:
    case VulkanKernelRecipe::REVERSE_SUBTRACT:
    case VulkanKernelRecipe::MINIMUM:
    case VulkanKernelRecipe::MAXIMUM:
    case VulkanKernelRecipe::MOD:
    case VulkanKernelRecipe::FLOOR_MOD:
    case VulkanKernelRecipe::FLOOR_DIVIDE:
    case VulkanKernelRecipe::SQUARED_SUBTRACT:
    case VulkanKernelRecipe::EQUAL:
    case VulkanKernelRecipe::NOT_EQUAL:
    case VulkanKernelRecipe::LESS:
    case VulkanKernelRecipe::LESS_EQUAL:
    case VulkanKernelRecipe::GREATER:
    case VulkanKernelRecipe::GREATER_EQUAL:
    case VulkanKernelRecipe::ASSIGN:
    case VulkanKernelRecipe::CAST:
    // CompareAndSet family: the lowering re-wraps `d - compare` and abs(d) to
    // the Z storage width (emitCompareAndSetCondition), so the widened i32
    // compare is CPU's promoted-then-narrowed Z arithmetic.
    case VulkanKernelRecipe::COMPARE_AND_SET:
    case VulkanKernelRecipe::COMPARE_AND_REPLACE:
    case VulkanKernelRecipe::COMPARE_AND_SET_TRANSFORM:
    // Match predicates re-wrap at X storage width; the movement/selection
    // recipes below move raw storage and compare exact integer values.
    case VulkanKernelRecipe::MATCH_CONDITION_UNARY:
    case VulkanKernelRecipe::MATRIX_BAND_PART:
    case VulkanKernelRecipe::MERGE_MAX:
    case VulkanKernelRecipe::STACK:
    // legacy_sort*: keys are compared widened (sign/zero-extended per dtype)
    // and every element moves as its raw storage bits.
    case VulkanKernelRecipe::LEGACY_SORT:
    case VulkanKernelRecipe::LEGACY_SORT_BY_KEY:
    case VulkanKernelRecipe::LEGACY_SORT_BY_VALUE:
    // Shifts and bitwise and/or/xor on a sign- or zero-extended i32 are the
    // C promotion the CPU ops perform (`int8 << s` promotes to int), and the
    // store truncates back to the storage width; cyclic shifts rotate over
    // the storage width (emitIntegerBinary's storageWidth).
    case VulkanKernelRecipe::SHIFT_LEFT:
    case VulkanKernelRecipe::SHIFT_RIGHT:
    case VulkanKernelRecipe::CYCLIC_SHIFT_LEFT:
    case VulkanKernelRecipe::CYCLIC_SHIFT_RIGHT:
    case VulkanKernelRecipe::BOOLEAN_AND:
    case VulkanKernelRecipe::BOOLEAN_OR:
    case VulkanKernelRecipe::BOOLEAN_XOR:
    // General stages move every payload as its raw storage value (select,
    // pad, compaction, scatter, fill) or compare it widened (unique,
    // listdiff, in_top_k), like the legacy_sort family.
    case VulkanKernelRecipe::GENERAL_WHERE:
    case VulkanKernelRecipe::GENERAL_WHERE_NP:
    case VulkanKernelRecipe::GENERAL_SCATTER_ND_UPDATE:
    // scatter_nd / _add / _sub fold narrow integers in the i32 accumulator
    // and truncate on store: the same value modulo 2^width as the CPU fold.
    case VulkanKernelRecipe::GENERAL_SCATTER_ND:
    case VulkanKernelRecipe::SCATTER_ND_ADD:
    case VulkanKernelRecipe::SCATTER_ND_SUB:
    // The non-ND scatter ops and scatter_update apply each row in i32 and
    // wrap back to the storage width after every step: the CPU/CUDA promoted
    // `z op= u` per row (max/min compare the widened values).
    case VulkanKernelRecipe::GENERAL_SCATTER_ADD:
    case VulkanKernelRecipe::GENERAL_SCATTER_SUB:
    case VulkanKernelRecipe::GENERAL_SCATTER_MUL:
    case VulkanKernelRecipe::GENERAL_SCATTER_DIV:
    case VulkanKernelRecipe::GENERAL_SCATTER_MAX:
    case VulkanKernelRecipe::GENERAL_SCATTER_MIN:
    case VulkanKernelRecipe::GENERAL_SCATTER_UPD:
    case VulkanKernelRecipe::GENERAL_SCATTER_UPDATE:
    case VulkanKernelRecipe::GENERAL_PAD:
    case VulkanKernelRecipe::GENERAL_MIRROR_PAD:
    case VulkanKernelRecipe::GENERAL_FILL:
    case VulkanKernelRecipe::GENERAL_SEQUENCE_MASK:
    case VulkanKernelRecipe::GENERAL_IN_TOP_K:
    case VulkanKernelRecipe::GENERAL_TOGGLE_BITS:
    case VulkanKernelRecipe::GENERAL_UNIQUE:
    case VulkanKernelRecipe::GENERAL_UNIQUE_WITH_COUNTS:
    case VulkanKernelRecipe::GENERAL_LISTDIFF:
    case VulkanKernelRecipe::GENERAL_LINEAR_COPY:
    // legacy_shuffle packs/unpacks every moved slot as its raw storage value.
    case VulkanKernelRecipe::GENERAL_SHUFFLE:
    // Narrow-integer x/w pack into the f32/f64 accumulator (COPY widens).
    case VulkanKernelRecipe::GENERAL_XW_PLUS_B:
    // reduce_norm1_bp: Sign of the sign/zero-extended x is the storage
    // value's sign.
    case VulkanKernelRecipe::GENERAL_REDUCE_NORM1_BP:
    case VulkanKernelRecipe::GENERAL_REDUCE_SUM_BP:
    case VulkanKernelRecipe::GENERAL_REDUCE_MEAN_BP:
    // Convolution family: integer pools compute in the i32 accumulator with
    // the avg sum re-wrapped at the storage width after every add (CUDA's
    // `Z sum` with Z == T); pooling backprop widens integer x into the float
    // domain; nearest resize copies raw storage bits and bilinear widens
    // into the float accumulator.
    case VulkanKernelRecipe::CONV_MAXPOOL2D:
    case VulkanKernelRecipe::CONV_AVGPOOL2D:
    case VulkanKernelRecipe::CONV_MAXPOOL2D_BP:
    case VulkanKernelRecipe::CONV_AVGPOOL2D_BP:
    case VulkanKernelRecipe::CONV_RESIZE_NEAREST:
    case VulkanKernelRecipe::CONV_RESIZE_BILINEAR:
      return true;
    default:
      return false;
  }
}

/// Payload dtypes this slot may load. The catalog names 32-bit integer
/// support; 8/16-bit integers ride on it for the recipes above.
static uint32_t vulkanPayloadDtypeSupport(const VulkanKernelEmitterInfo& emitter,
                                          const NativeSlot& slot) {
  uint32_t support = emitter.dtypeSupport;
  if ((support & (VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32)) !=
          0 &&
      narrowIntegerRecipe(semanticRecipeForSlot(emitter, slot))) {
    support |= VULKAN_DTYPE_NARROW_INT;
  }
  return support;
}

/// A cast reads any payload it can widen; a BOOL source is an i1 predicate
/// that the lowering zero-extends (true == 1), so it is a valid cast input
/// even when the emitter's catalog mask has no BOOL payload.
static uint32_t vulkanInputDtypeSupport(const VulkanKernelEmitterInfo& emitter,
                                        const NativeSlot& slot) {
  uint32_t support = vulkanPayloadDtypeSupport(emitter, slot);
  if (emitter.family == VulkanKernelFamily::CAST ||
      semanticRecipeForSlot(emitter, slot) == VulkanKernelRecipe::CAST) {
    support |= VULKAN_DTYPE_BOOL;
  }
  return support;
}

template <typename I>
static void selectSignedIndexType(bool& supported) {
  supported = std::is_integral_v<I> && std::is_signed_v<I>;
}

static bool isSignedIntegerIndexType(sd::DataType dataType) {
  if (dataType != DataType::INT32) return false;
  bool supported = false;
  BUILD_SINGLE_SELECTOR(dataType, selectSignedIndexType, (supported), SD_INTEGER_TYPES);
  return supported;
}

/// Frozen argument storage must be internally consistent before any metadata is read.
static bool hasValidArgumentStorage(const NativeSlot& slot) {
  const auto& args = slot.args;
  return args.numIArgs >= 0 && (args.numIArgs == 0 || args.iArgs != nullptr) &&
         args.numTArgs >= 0 && (args.numTArgs == 0 || args.tArgs != nullptr) &&
         args.numBArgs >= 0 && (args.numBArgs == 0 || args.bArgs != nullptr) &&
         args.numDArgs >= 0 && (args.numDArgs == 0 || args.dArgs != nullptr) &&
         args.numSArgs >= 0 && (args.numSArgs == 0 || args.sArgs != nullptr);
}

/// DArgs are the framework's output-dtype override channel. Triton forwards
/// them through Context independently of an op's operational arguments. Vulkan
/// accepts the same contract only when every override agrees with the concrete
/// output allocated by framework shape inference.
static bool outputDataTypeArgumentsMatch(const NativeSlot& slot,
                                         NDArray** outputs, int numOut) {
  const auto& args = slot.args;
  if (args.numDArgs == 0) return true;
  if (outputs == nullptr || numOut <= 0 || args.dArgs == nullptr ||
      args.numDArgs != numOut) {
    return false;
  }
  for (int i = 0; i < numOut; ++i) {
    if (outputs[i] == nullptr || args.dArgs[i] != outputs[i]->dataType()) {
      return false;
    }
  }
  return true;
}

struct StaticRangeSpec {
  bool integerArguments = false;
  sd::LongType integerStart = 0;
  sd::LongType integerLimit = 0;
  sd::LongType integerDelta = 1;
  double valueStart = 0.0;
  double valueDelta = 1.0;
  sd::LongType length = 0;
};

static uint64_t signedMagnitude(sd::LongType value) {
  const uint64_t bits = static_cast<uint64_t>(value);
  return value < 0 ? uint64_t{0} - bits : bits;
}

static bool normalizeRollShift(sd::LongType shift, sd::LongType dimension,
                               sd::LongType& normalized) {
  if (dimension <= 0) return false;
  const uint64_t divisor = static_cast<uint64_t>(dimension);
  const uint64_t remainder = signedMagnitude(shift) % divisor;
  const uint64_t positive =
      shift < 0 && remainder != 0 ? divisor - remainder : remainder;
  normalized = static_cast<sd::LongType>(positive);
  return true;
}

/// Decode only replay-safe range forms: all range-defining values must be
/// frozen IArgs or TArgs. Tensor-input range remains data-dependent and is not
/// legal for a descriptor-stable replay segment.
static bool readStaticRangeSpec(const NativeSlot& slot,
                                StaticRangeSpec& spec) {
  if (slot.args.numBArgs != 0 || slot.args.numDArgs > 1 ||
      slot.args.numSArgs != 0) {
    return false;
  }
  const bool integerArguments =
      slot.args.numTArgs == 0 && slot.args.numIArgs >= 1 &&
      slot.args.numIArgs <= 3;
  const bool floatingArguments =
      slot.args.numIArgs == 0 && slot.args.numTArgs >= 1 &&
      slot.args.numTArgs <= 3;
  if (integerArguments == floatingArguments) return false;

  spec = StaticRangeSpec{};
  spec.integerArguments = integerArguments;
  if (integerArguments) {
    const int count = slot.args.numIArgs;
    spec.integerStart = count == 1 ? 0 : slot.args.iArgs[0];
    spec.integerLimit = count == 1 ? slot.args.iArgs[0]
                                           : slot.args.iArgs[1];
    spec.integerDelta = count < 3 ? 1 : slot.args.iArgs[2];
    if (spec.integerDelta == 0) return false;

    uint64_t distance = 0;
    uint64_t stepMagnitude = 0;
    if (spec.integerDelta > 0) {
      if (spec.integerLimit <= spec.integerStart) return false;
      distance = static_cast<uint64_t>(spec.integerLimit) -
                 static_cast<uint64_t>(spec.integerStart);
      stepMagnitude = static_cast<uint64_t>(spec.integerDelta);
    } else {
      if (spec.integerLimit >= spec.integerStart) return false;
      distance = static_cast<uint64_t>(spec.integerStart) -
                 static_cast<uint64_t>(spec.integerLimit);
      stepMagnitude = uint64_t{0} -
                      static_cast<uint64_t>(spec.integerDelta);
    }
    // The framework computes (limit - start) in LongType. Reject the cases in
    // which that source expression would overflow rather than inventing a
    // Vulkan-only result.
    if (distance > static_cast<uint64_t>(
                       std::numeric_limits<sd::LongType>::max()) ||
        stepMagnitude == 0) {
      return false;
    }
    const uint64_t quotient = distance / stepMagnitude;
    if (quotient == 0 ||
        quotient > static_cast<uint64_t>(
                       std::numeric_limits<sd::LongType>::max())) {
      return false;
    }
    spec.length = static_cast<sd::LongType>(quotient);
    const sd::LongType candidate =
        spec.integerStart + spec.length * spec.integerDelta;
    if (signedMagnitude(candidate) < signedMagnitude(spec.integerLimit)) {
      if (spec.length == std::numeric_limits<sd::LongType>::max()) {
        return false;
      }
      ++spec.length;
    }
    spec.valueStart = static_cast<double>(spec.integerStart);
    spec.valueDelta = static_cast<double>(spec.integerDelta);
    return spec.length > 0;
  }

  const int count = slot.args.numTArgs;
  const double start = count == 1 ? 0.0 : slot.args.tArgs[0];
  const double limit = count == 1 ? slot.args.tArgs[0]
                                  : slot.args.tArgs[1];
  const double delta = count < 3 ? 1.0 : slot.args.tArgs[2];
  if (!std::isfinite(start) || !std::isfinite(limit) ||
      !std::isfinite(delta) || delta == 0.0) {
    return false;
  }
  const double quotient = (limit - start) / delta;
  if (!std::isfinite(quotient) || quotient < 1.0 ||
      quotient >= static_cast<double>(
                        std::numeric_limits<sd::LongType>::max())) {
    return false;
  }
  spec.length = static_cast<sd::LongType>(quotient);
  const double candidate = start + static_cast<double>(spec.length) * delta;
  if (!std::isfinite(candidate)) return false;
  if (std::fabs(candidate) < std::fabs(limit)) {
    if (spec.length == std::numeric_limits<sd::LongType>::max()) {
      return false;
    }
    ++spec.length;
  }

  // The three-TArg implementation first materializes start and delta as
  // FLOAT32 scalars. Preserve that framework conversion before the kernel
  // promotes floating arithmetic to AccT.
  spec.valueStart = count == 3 ? static_cast<float>(start) : start;
  spec.valueDelta = count == 3 ? static_cast<float>(delta) : delta;
  return spec.length > 0 && std::isfinite(spec.valueStart) &&
         std::isfinite(spec.valueDelta);
}

/// Emit the exact logical shape, element strides, and base offset carried by an
/// NDArray. Descriptor bindings point at the owning DataBuffer, so preserving the
/// MemRef layout is sufficient for C/F order, sliced arrays, and ordinary views.
static std::string mlirMemrefBody(NDArray* array,
                                  const std::string& elementType) {
  if (array == nullptr || array->rankOf() < 0) return "";
  std::ostringstream type;
  for (int d = 0; d < array->rankOf(); ++d) {
    type << array->sizeAt(d) << "x";
  }
  type << elementType << ", strided<[";
  const sd::LongType* strides = shape::stride(array->shapeInfo());
  for (int d = 0; d < array->rankOf(); ++d) {
    if (d != 0) type << ", ";
    type << strides[d];
  }
  type << "], offset: " << array->offset() << ">";
  return type.str();
}

static bool sameShapeAndType(NDArray* lhs, NDArray* rhs) {
  return lhs != nullptr && rhs != nullptr && lhs->dataType() == rhs->dataType() &&
         lhs->isSameShape(rhs);
}

static bool sameExactView(NDArray* lhs, NDArray* rhs) {
  if (!sameShapeAndType(lhs, rhs) ||
      lhs->getDataBuffer() != rhs->getDataBuffer() ||
      lhs->offset() != rhs->offset()) {
    return false;
  }
  const auto* lhsStrides = shape::stride(lhs->shapeInfo());
  const auto* rhsStrides = shape::stride(rhs->shapeInfo());
  for (int dimension = 0; dimension < lhs->rankOf(); ++dimension) {
    if (lhsStrides[dimension] != rhsStrides[dimension]) return false;
  }
  return true;
}

static bool broadcastShapeMatches(NDArray* lhs,
                                  NDArray* rhs,
                                  NDArray* output) {
  if (lhs == nullptr || rhs == nullptr || output == nullptr) return false;
  const int outputRank = std::max(lhs->rankOf(), rhs->rankOf());
  if (output->rankOf() != outputRank) return false;
  for (int od = outputRank - 1, ld = lhs->rankOf() - 1,
           rd = rhs->rankOf() - 1;
       od >= 0; --od, --ld, --rd) {
    const sd::LongType lhsDim = ld >= 0 ? lhs->sizeAt(ld) : 1;
    const sd::LongType rhsDim = rd >= 0 ? rhs->sizeAt(rd) : 1;
    if (lhsDim != rhsDim && lhsDim != 1 && rhsDim != 1) return false;
    if (output->sizeAt(od) != std::max(lhsDim, rhsDim)) return false;
  }
  return true;
}

static bool hasNoBoolDtypeOrStringArgs(const NativeSlot& slot) {
  return slot.args.numBArgs == 0 && slot.args.numDArgs == 0 &&
         slot.args.numSArgs == 0;
}

// ── Training-kernel admission helpers (BROADCAST_BINARY_BP, MATMUL_BP,
// WEIGHTED_LOSS_GRAD, OPTIMIZER_UPDATER) ─────────────────────────────────────

// Inclusive element range [first, last], relative to the start of the view's
// DataBuffer, that a strided view can touch. Units are elements of the view's
// dtype, the same units as NDArray::offset() and the MemRef ABI offset.
static bool trainingViewElementRange(NDArray* array, sd::LongType& first,
                                     sd::LongType& last) {
  if (array == nullptr || array->lengthOf() <= 0) return false;
  first = array->offset();
  last = array->offset();
  const sd::LongType* extents = shape::shapeOf(array->shapeInfo());
  const sd::LongType* strides = shape::stride(array->shapeInfo());
  for (int d = 0; d < array->rankOf(); ++d) {
    const sd::LongType span = (extents[d] - 1) * strides[d];
    if (span < 0) {
      first += span;
    } else {
      last += span;
    }
  }
  return true;
}

// Conservative storage-overlap test. The recorder binds operands by DataBuffer
// identity, so two views can only alias on the device when they share one
// DataBuffer; within it, intersecting element ranges count as overlapping
// even when the strides interleave disjointly.
static bool trainingViewsOverlap(NDArray* lhs, NDArray* rhs) {
  if (lhs == nullptr || rhs == nullptr) return false;
  if (lhs == rhs) return true;
  if (lhs->getDataBuffer() != rhs->getDataBuffer()) return false;
  if (lhs->dataType() != rhs->dataType()) return true;
  sd::LongType lhsFirst = 0, lhsLast = 0, rhsFirst = 0, rhsLast = 0;
  if (!trainingViewElementRange(lhs, lhsFirst, lhsLast) ||
      !trainingViewElementRange(rhs, rhsFirst, rhsLast)) {
    return true;
  }
  return lhsFirst <= rhsLast && rhsFirst <= lhsLast;
}

// Gradient kernels (bp, loss grad, matmul_bp) read inputs while other
// invocations write outputs, so no output may share storage with any input
// or with another output.
static bool trainingOutputsDisjoint(NDArray** inputs, int numIn,
                                    NDArray** outputs, int numOut,
                                    std::string& detail) {
  for (int o = 0; o < numOut; ++o) {
    for (int i = 0; i < numIn; ++i) {
      if (trainingViewsOverlap(outputs[o], inputs[i])) {
        detail = "output " + std::to_string(o) + " shares storage with input " +
                 std::to_string(i);
        return false;
      }
    }
    for (int other = o + 1; other < numOut; ++other) {
      if (trainingViewsOverlap(outputs[o], outputs[other])) {
        detail = "outputs " + std::to_string(o) + " and " +
                 std::to_string(other) + " share storage";
        return false;
      }
    }
  }
  return true;
}

// ── matmul / mmul contract (ops/declarable/generic/blas/matmul.cpp) ────────
// iArgs (transX, transY, transZ, arithmetic), tArgs (alpha, beta). transZ is
// the CPU's operand swap with flipped transposes, i.e. C = (op(A) op(B))^T.
// Rank-1 operands are the dot / vector x matrix / matrix x vector forms (a
// vector's transpose flag and transZ are no-ops there, as in
// ShapeUtils::evalShapeForMatmul); equal ranks share every batch dim; ONNX
// broadcast pairs one rank-2 operand with a batched one on either side.
struct VulkanMatmulContract {
  bool transA = false;
  bool transB = false;
  bool transC = false;
  double alpha = 1.0;
  double beta = 0.0;
  VulkanMatmulProblem problem;
};

static bool vulkanUnitStride(NDArray* array, int dim) {
  return array->sizeAt(dim) <= 1 || shape::stride(array->shapeInfo())[dim] == 1;
}

static int64_t vulkanMatmulAccumulatorBytes(NDArray** arrays, int count) {
  for (int i = 0; i < count; ++i) {
    if (arrays != nullptr && arrays[i] != nullptr &&
        arrays[i]->dataType() == DataType::DOUBLE) {
      return 8;
    }
  }
  return 4;
}

static bool vulkanMatmulContract(const NativeSlot& slot, NDArray* a,
                                 NDArray* b, NDArray* c,
                                 VulkanMatmulContract& out,
                                 std::string& why) {
  out = VulkanMatmulContract{};
  if (a == nullptr || b == nullptr || c == nullptr) {
    why = "matmul needs two inputs and one output";
    return false;
  }
  if (slot.args.numIArgs > 4 || slot.args.numTArgs > 2) {
    why = "matmul takes at most 4 IArgs and 2 TArgs";
    return false;
  }
  if (slot.args.numIArgs > 3 && slot.args.iArgs[3] != 0) {
    // SERIAL_FMA: the CPU op itself has no native recipe on Vulkan builds.
    why = "matmul IArg 3 (SERIAL_FMA) has no native recipe on this artifact";
    return false;
  }
  out.transA = slot.args.numIArgs > 0 && slot.args.iArgs[0] != 0;
  out.transB = slot.args.numIArgs > 1 && slot.args.iArgs[1] != 0;
  out.transC = slot.args.numIArgs > 2 && slot.args.iArgs[2] != 0;
  out.alpha = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
  out.beta = slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
  if (!std::isfinite(out.alpha) || !std::isfinite(out.beta)) {
    why = "matmul alpha/beta must be finite";
    return false;
  }
  const int rA = a->rankOf();
  const int rB = b->rankOf();
  const int rC = c->rankOf();
  if (rA < 1 || rB < 1) {
    why = "matmul operands must not be scalars";
    return false;
  }
  if (a->lengthOf() <= 0 || b->lengthOf() <= 0 || c->lengthOf() <= 0) {
    why = "matmul operands must be non-empty";
    return false;
  }
  VulkanMatmulProblem& p = out.problem;
  if (rA == 1 || rB == 1) {
    if (rA > 2 || rB > 2) {
      why = "matmul vector forms take rank-1/2 operands";
      return false;
    }
    int64_t kB = 0;
    if (rA == 1) {
      p.m = 1;
      p.k = a->sizeAt(0);
      p.aUnitK = vulkanUnitStride(a, 0);
      p.aUnitM = true;
    } else {
      p.m = a->sizeAt(out.transA ? 1 : 0);
      p.k = a->sizeAt(out.transA ? 0 : 1);
      p.aUnitK = vulkanUnitStride(a, out.transA ? 0 : 1);
      p.aUnitM = vulkanUnitStride(a, out.transA ? 1 : 0);
    }
    if (rB == 1) {
      p.n = 1;
      kB = b->sizeAt(0);
      p.bUnitK = vulkanUnitStride(b, 0);
      p.bUnitN = true;
    } else {
      kB = b->sizeAt(out.transB ? 1 : 0);
      p.n = b->sizeAt(out.transB ? 0 : 1);
      p.bUnitK = vulkanUnitStride(b, out.transB ? 1 : 0);
      p.bUnitN = vulkanUnitStride(b, out.transB ? 0 : 1);
    }
    const int64_t expected = rA == 1 ? p.n : p.m;
    if (kB != p.k || rC > 1 || c->lengthOf() != expected) {
      why = "matmul vector operand extents disagree";
      return false;
    }
    return true;
  }
  if (rC < 2 || std::max(rA, rB) != rC || (rA != rC && rA != 2) ||
      (rB != rC && rB != 2)) {
    why = "matmul needs equal ranks or one rank-2 operand (ONNX broadcast)";
    return false;
  }
  for (int d = 0; d < rC - 2; ++d) {
    if ((rA == rC && a->sizeAt(d) != c->sizeAt(d)) ||
        (rB == rC && b->sizeAt(d) != c->sizeAt(d))) {
      why = "matmul batch extents disagree";
      return false;
    }
    p.batch *= c->sizeAt(d);
  }
  const int aRow = out.transA ? rA - 1 : rA - 2;
  const int aCol = out.transA ? rA - 2 : rA - 1;
  const int bRow = out.transB ? rB - 1 : rB - 2;
  const int bCol = out.transB ? rB - 2 : rB - 1;
  p.m = a->sizeAt(aRow);
  p.k = a->sizeAt(aCol);
  p.n = b->sizeAt(bCol);
  p.aUnitM = vulkanUnitStride(a, aRow);
  p.aUnitK = vulkanUnitStride(a, aCol);
  p.bUnitK = vulkanUnitStride(b, bRow);
  p.bUnitN = vulkanUnitStride(b, bCol);
  if (b->sizeAt(bRow) != p.k ||
      c->sizeAt(rC - 2) != (out.transC ? p.n : p.m) ||
      c->sizeAt(rC - 1) != (out.transC ? p.m : p.n)) {
    why = "matmul extents disagree under the transposes";
    return false;
  }
  return true;
}

/// Plan the block matrix product(s) of a matmul-shaped slot. Returns 0 when
/// the slot is not matmul-shaped, 1 when `plan` is filled, -1 when it is
/// matmul-shaped but no schedule fits (malformed shapes or device limits).
static int planSlotMatmul(const NativeSlot& slot, NDArray** inputs, int numIn,
                          NDArray** outputs, int numOut,
                          const VulkanDeviceCaps& caps,
                          VulkanMatmulCarrierPlan& plan) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr || inputs == nullptr || outputs == nullptr) return 0;
  for (int i = 0; i < numIn; ++i) {
    if (inputs[i] == nullptr) return 0;
  }
  for (int i = 0; i < numOut; ++i) {
    if (outputs[i] == nullptr) return 0;
  }
  const int64_t accBytes = std::max(vulkanMatmulAccumulatorBytes(inputs, numIn),
                                    vulkanMatmulAccumulatorBytes(outputs, numOut));
  std::vector<VulkanMatmulProblem> problems;

  if (emitter->loweringContract == VulkanLoweringContract::MATMUL_BP) {
    if (numIn != 3 || numOut != 2) return -1;
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* eps = inputs[2];
    const int r = x->rankOf();
    if (r < 2 || y->rankOf() != r || eps->rankOf() != r) return -1;
    const bool tX = slot.args.numIArgs > 0 && slot.args.iArgs[0] != 0;
    const bool tY = slot.args.numIArgs > 1 && slot.args.iArgs[1] != 0;
    const bool tZ = slot.args.numIArgs > 2 && slot.args.iArgs[2] != 0;
    int64_t batch = 1;
    for (int d = 0; d < r - 2; ++d) batch *= x->sizeAt(d);
    const int64_t extentI = x->sizeAt(tX ? r - 1 : r - 2);
    const int64_t extentK = x->sizeAt(tX ? r - 2 : r - 1);
    const int64_t extentJ = y->sizeAt(tY ? r - 2 : r - 1);
    // G[i,j] = tZ ? eps[j,i] : eps[i,j].
    const int gI = tZ ? r - 1 : r - 2;
    const int gJ = tZ ? r - 2 : r - 1;
    // dLdA = G[I,J] x B^T: A' = G (m'=i, k'=j), B'[j,k] = op(y)[k,j].
    VulkanMatmulProblem dx;
    dx.batch = batch;
    dx.m = extentI;
    dx.n = extentK;
    dx.k = extentJ;
    dx.aUnitK = vulkanUnitStride(eps, gJ);
    dx.aUnitM = vulkanUnitStride(eps, gI);
    dx.bUnitK = vulkanUnitStride(y, tY ? r - 2 : r - 1);
    dx.bUnitN = vulkanUnitStride(y, tY ? r - 1 : r - 2);
    dx.accumulatorBytes = accBytes;
    // dLdB = A^T x G: A'[k,i] = op(x)[i,k] (m'=k, k'=i), B' = G (k'=i, n'=j).
    VulkanMatmulProblem dy;
    dy.batch = batch;
    dy.m = extentK;
    dy.n = extentJ;
    dy.k = extentI;
    dy.aUnitK = vulkanUnitStride(x, tX ? r - 1 : r - 2);
    dy.aUnitM = vulkanUnitStride(x, tX ? r - 2 : r - 1);
    dy.bUnitK = vulkanUnitStride(eps, gI);
    dy.bUnitN = vulkanUnitStride(eps, gJ);
    dy.accumulatorBytes = accBytes;
    problems = {dx, dy};
  } else if (emitter->recipe == VulkanKernelRecipe::RMS_NORM_LINEAR ||
             emitter->recipe == VulkanKernelRecipe::FUSED_GEMM_SWIGLU ||
             emitter->recipe == VulkanKernelRecipe::FUSED_RMS_NORM_SWIGLU) {
    const bool gated = emitter->recipe != VulkanKernelRecipe::RMS_NORM_LINEAR;
    const bool normed =
        emitter->recipe != VulkanKernelRecipe::FUSED_GEMM_SWIGLU;
    const int expectedInputs = (gated ? 2 : 1) + (normed ? 2 : 1);
    if (numIn != expectedInputs || numOut != 1) return -1;
    NDArray* x = inputs[0];
    NDArray* w = inputs[normed ? 2 : 1];
    const int r = x->rankOf();
    if (r < 2 || w->rankOf() != 2) return -1;
    VulkanMatmulProblem p;
    p.m = 1;
    for (int d = 0; d < r - 1; ++d) p.m *= x->sizeAt(d);
    p.k = x->sizeAt(r - 1);
    p.n = w->sizeAt(1);
    p.aUnitK = vulkanUnitStride(x, r - 1);
    p.aUnitM = vulkanUnitStride(x, r - 2);
    p.bUnitK = vulkanUnitStride(w, 0);
    p.bUnitN = vulkanUnitStride(w, 1);
    p.products = gated ? 2 : 1;
    p.rowReductions = normed ? 1 : 0;
    p.accumulatorBytes = accBytes;
    problems = {p};
  } else if (emitter->recipe == VulkanKernelRecipe::QUANTIZED_MATMUL) {
    // quantized_matmul (llm_ops.cpp) is MmulHelper::mmul(a, b, c): the
    // cuBLAS gemm/gemv path, [M, K] x [K, N] -> [M, N], operands loaded
    // through their converted (float or integer) storage.
    if (numIn != 2 || numOut != 1) return -1;
    NDArray* a = inputs[0];
    NDArray* w = inputs[1];
    if (a->rankOf() != 2 || w->rankOf() != 2 || outputs[0]->rankOf() != 2) {
      return -1;
    }
    VulkanMatmulProblem p;
    p.m = a->sizeAt(0);
    p.k = a->sizeAt(1);
    p.n = w->sizeAt(1);
    if (p.m < 1 || p.k < 1 || p.n < 1 || w->sizeAt(0) != p.k) return -1;
    p.aUnitK = vulkanUnitStride(a, 1);
    p.aUnitM = vulkanUnitStride(a, 0);
    p.bUnitK = vulkanUnitStride(w, 0);
    p.bUnitN = vulkanUnitStride(w, 1);
    p.accumulatorBytes = accBytes;
    problems = {p};
  } else if (emitter->recipe == VulkanKernelRecipe::MATMUL &&
             !usesBatchedMatrixListSchedule(*emitter)) {
    if (numIn != 2 || numOut != 1) return -1;
    VulkanMatmulContract contract;
    std::string why;
    if (!vulkanMatmulContract(slot, inputs[0], inputs[1], outputs[0], contract,
                              why)) {
      return -1;
    }
    contract.problem.accumulatorBytes = accBytes;
    problems = {contract.problem};
  } else {
    return 0;
  }
  return planVulkanMatmulCarrier(problems, caps, plan) ? 1 : -1;
}

// One FLOAT32, DOUBLE, HALF or BFLOAT16 dtype shared by every operand.
// HALF / BFLOAT16 follow the Triton promoteToFloat contract: the training
// lowerings load into an f32 accumulator (getComputeTypeContract), compute in
// f32 and round once at the store; BFLOAT16 storage is legalized to i16 bits by
// VulkanBf16StoragePass.
static bool trainingOperandsShareFloatType(NDArray** inputs, int numIn,
                                           NDArray** outputs, int numOut) {
  if (numIn <= 0 || inputs == nullptr || inputs[0] == nullptr) return false;
  const sd::DataType dtype = inputs[0]->dataType();
  if (dtype != DataType::FLOAT32 && dtype != DataType::DOUBLE &&
      dtype != DataType::HALF && dtype != DataType::BFLOAT16) {
    return false;
  }
  for (int i = 0; i < numIn; ++i) {
    if (inputs[i] == nullptr || inputs[i]->dataType() != dtype) return false;
  }
  for (int o = 0; o < numOut; ++o) {
    if (outputs[o] == nullptr || outputs[o]->dataType() != dtype) return false;
  }
  return true;
}

// Operand count (inputs == outputs), TArg count, and whether the optional
// iteration IArg applies, per updater recipe (updaters/*.cpp, scalar-TArg
// form only).
static bool optimizerUpdaterArity(VulkanKernelRecipe recipe, int& operands,
                                  int& tArgs, bool& iterationArg) {
  iterationArg = false;
  switch (recipe) {
    case VulkanKernelRecipe::SGD_UPDATER:
      operands = 1;
      tArgs = 1;
      return true;
    case VulkanKernelRecipe::NESTEROVS_UPDATER:
    case VulkanKernelRecipe::ADA_GRAD_UPDATER:
      operands = 2;
      tArgs = 2;
      return true;
    case VulkanKernelRecipe::RMS_PROP_UPDATER:
      operands = 2;
      tArgs = 3;
      return true;
    case VulkanKernelRecipe::ADA_DELTA_UPDATER:
      operands = 3;
      tArgs = 2;
      return true;
    case VulkanKernelRecipe::ADAM_UPDATER:
    case VulkanKernelRecipe::ADABELIEF_UPDATER:
    case VulkanKernelRecipe::ADA_MAX_UPDATER:
    case VulkanKernelRecipe::NADAM_UPDATER:
      operands = 3;
      tArgs = 4;
      iterationArg = true;
      return true;
    case VulkanKernelRecipe::AMS_GRAD_UPDATER:
      operands = 4;
      tArgs = 4;
      iterationArg = true;
      return true;
    default:
      return false;
  }
}

// Scalar updater coefficients, packed into the op's RUNTIME_PARAMS word
// buffer (vulkanPackRuntimeParamWords, OPTIMIZER_UPDATER case) before every
// eager execute and every replay -- never baked into the kernel source. Each
// value is computed here in T with the exact expression (including the double
// promotions) of the CPU helper in helpers/cpu/updater*.cpp, so the device
// only performs the per-element arithmetic. Every T value is exactly
// representable as a double; FLOAT32 packs the T bits as one word, DOUBLE as
// a lo/hi word pair the kernel bitcasts back to f64.
struct OptimizerUpdaterCoefficients {
  int count = 0;
  double values[8] = {};
};

template <typename T>
static bool computeOptimizerUpdaterCoefficients(
    VulkanKernelRecipe recipe, const double* tArgs, int nIteration,
    OptimizerUpdaterCoefficients& out) {
  out = OptimizerUpdaterCoefficients{};
  auto push = [&](T value) {
    out.values[out.count++] = static_cast<double>(value);
  };
  // fp16 underflow guard shared by every updater except rms_prop/nesterovs.
  auto guardedEpsilon = [](double raw) {
    T epsilon = static_cast<T>(raw);
    if (epsilon == 0.0) epsilon = static_cast<T>(1e-7);
    return epsilon;
  };
  auto orEpsilon = [](T value, T epsilon) {
    return (std::isnan(value) || 0 == value || std::isinf(value)) ? epsilon
                                                                  : value;
  };
  switch (recipe) {
    case VulkanKernelRecipe::SGD_UPDATER: {
      push(static_cast<T>(tArgs[0]));  // lr
      break;
    }
    case VulkanKernelRecipe::NESTEROVS_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T momentum = static_cast<T>(tArgs[1]);
      const T momentumT = (-momentum - 1);
      push(lr);
      push(momentum);
      push(momentumT);
      break;
    }
    case VulkanKernelRecipe::ADA_GRAD_UPDATER: {
      push(static_cast<T>(tArgs[0]));  // lr
      push(guardedEpsilon(tArgs[1]));
      break;
    }
    case VulkanKernelRecipe::RMS_PROP_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T rmsDecay = static_cast<T>(tArgs[1]);
      const T epsilon = static_cast<T>(tArgs[2]);
      const T oneMinusDecay = (1 - rmsDecay);
      push(lr);
      push(rmsDecay);
      push(oneMinusDecay);
      push(epsilon);
      break;
    }
    case VulkanKernelRecipe::ADA_DELTA_UPDATER: {
      const T rho = static_cast<T>(tArgs[0]);
      const T epsilon = guardedEpsilon(tArgs[1]);
      const T rhoT = (1 - rho);
      push(rho);
      push(rhoT);
      push(epsilon);
      break;
    }
    case VulkanKernelRecipe::ADAM_UPDATER:
    case VulkanKernelRecipe::ADABELIEF_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T beta1 = static_cast<T>(tArgs[1]);
      const T beta2 = static_cast<T>(tArgs[2]);
      const T epsilon = guardedEpsilon(tArgs[3]);
      const T iteration = static_cast<T>(nIteration);
      const T beta1T = sd::math::sd_pow<T, T, T>(beta1, (iteration + 1));
      const T beta2T = sd::math::sd_pow<T, T, T>(beta2, (iteration + 1));
      T epsilonT = lr * sd::math::sd_sqrt<T, T>(1. - beta2T) / (1.0 - beta1T);
      epsilonT = orEpsilon(epsilonT, epsilon);
      const T oneMinusBeta1 = (1 - beta1);
      const T oneMinusBeta2 = (1 - beta2);
      push(beta1);
      push(oneMinusBeta1);
      push(beta2);
      push(oneMinusBeta2);
      push(epsilonT);
      push(epsilon);
      break;
    }
    case VulkanKernelRecipe::ADA_MAX_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T beta1 = static_cast<T>(tArgs[1]);
      const T beta2 = static_cast<T>(tArgs[2]);
      const T epsilon = guardedEpsilon(tArgs[3]);
      const T iteration = static_cast<T>(nIteration);
      const T beta1T = sd::math::sd_pow<T, T, T>(beta1, (iteration + 1));
      T epsilonT = lr / (1.0 - beta1T);
      epsilonT = orEpsilon(epsilonT, epsilon);
      const T oneMinusBeta1 = (1 - beta1);
      push(beta1);
      push(oneMinusBeta1);
      push(beta2);
      push(epsilonT);
      break;
    }
    case VulkanKernelRecipe::AMS_GRAD_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T beta1 = static_cast<T>(tArgs[1]);
      const T beta2 = static_cast<T>(tArgs[2]);
      const T epsilon = guardedEpsilon(tArgs[3]);
      const T iteration = static_cast<T>(nIteration);
      T epsilonT =
          lr * sd::math::sd_sqrt<T, T>(
                   1.0 - sd::math::sd_pow<T, T, T>(beta2, (iteration + 1))) /
          (1.0 - sd::math::sd_pow<T, T, T>(beta1, (iteration + 1)));
      epsilonT = orEpsilon(epsilonT, epsilon);
      const T mbeta1 = (1 - beta1);
      const T mbeta2 = (1 - beta2);
      push(beta1);
      push(mbeta1);
      push(beta2);
      push(mbeta2);
      push(epsilonT);
      push(epsilon);
      break;
    }
    case VulkanKernelRecipe::NADAM_UPDATER: {
      const T lr = static_cast<T>(tArgs[0]);
      const T beta1 = static_cast<T>(tArgs[1]);
      const T beta2 = static_cast<T>(tArgs[2]);
      const T epsilon = guardedEpsilon(tArgs[3]);
      const T iteration = static_cast<T>(nIteration);
      const T mbeta1T =
          1.0 - sd::math::sd_pow<T, T, T>(beta1, (iteration + 1));
      const T mbeta1 = (1 - beta1);
      const T mbeta2 = (1 - beta2);
      push(lr);
      push(beta1);
      push(mbeta1);
      push(beta2);
      push(mbeta2);
      push(mbeta1T);
      push(epsilon);
      break;
    }
    default:
      return false;
  }
  // Coefficients travel as raw T bit patterns in the runtime-params buffer,
  // so a non-finite coefficient reaches the kernel exactly as the CPU helper
  // would use it -- no finiteness gate is needed (the old baked-attribute
  // path had one only because mlirFloatLiteral cannot spell NaN/Inf).
  return true;
}

static bool optimizerUpdaterCoefficients(const NativeSlot& slot,
                                         VulkanKernelRecipe recipe,
                                         sd::DataType dtype,
                                         OptimizerUpdaterCoefficients& out) {
  int operands = 0;
  int tArgs = 0;
  bool iterationArg = false;
  if (!optimizerUpdaterArity(recipe, operands, tArgs, iterationArg) ||
      slot.args.numTArgs != tArgs || slot.args.tArgs == nullptr) {
    return false;
  }
  // updaters/*.cpp read INT_ARG(0) into an int iteration (default 0).
  const int iteration =
      iterationArg && slot.args.numIArgs > 0
          ? static_cast<int>(slot.args.iArgs[0])
          : 0;
  // HALF / BFLOAT16 follow the Triton promoteToFloat contract: the updater
  // computes in an f32 accumulator (getComputeTypeContract) and rounds at the
  // store, so its coefficients are f32 exactly like FLOAT32's.
  if (dtype == DataType::FLOAT32 || dtype == DataType::HALF ||
      dtype == DataType::BFLOAT16) {
    return computeOptimizerUpdaterCoefficients<float>(
        recipe, slot.args.tArgs, iteration, out);
  }
  if (dtype == DataType::DOUBLE) {
    return computeOptimizerUpdaterCoefficients<double>(
        recipe, slot.args.tArgs, iteration, out);
  }
  return false;
}

// RUNTIME_PARAMS word image of optimizerUpdaterCoefficients(): FLOAT32 packs
// one word (the float's bits) per coefficient; DOUBLE packs a lo/hi word pair
// per coefficient (the double's bits), which OptimizerUpdaterToSpirv detects
// from the buffer length (2 * count) and bitcasts back to f64 in-kernel.
// Repacked from the slot's CURRENT args before every eager execute and every
// replay, so a new learning rate / iteration never recompiles.
static bool optimizerUpdaterParamWords(const NativeSlot& slot,
                                       VulkanKernelRecipe recipe,
                                       sd::DataType dtype,
                                       std::vector<uint32_t>& words) {
  OptimizerUpdaterCoefficients coefficients;
  if (!optimizerUpdaterCoefficients(slot, recipe, dtype, coefficients) ||
      coefficients.count <= 0) {
    return false;
  }
  words.clear();
  for (int k = 0; k < coefficients.count; ++k) {
    // HALF / BFLOAT16 kernels read f32 coefficient words (f32 accumulator).
    if (dtype != DataType::DOUBLE) {
      const float value = static_cast<float>(coefficients.values[k]);
      uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      words.push_back(bits);
    } else {
      const double value = coefficients.values[k];
      uint64_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      words.push_back(static_cast<uint32_t>(bits));
      words.push_back(static_cast<uint32_t>(bits >> 32));
    }
  }
  return true;
}

// ── Token-sampler decode-policy tail ─────────────────────────────────────────
// Every TOKEN_SAMPLER recipe may carry an OPTIONAL trailing iArg block after
// its own iArgs: [minNewTokens, generatedOffset, stopCount, stopId_0 ..
// stopId_{stopCount-1}]. The helper (tokenSamplePolicy) attaches it to the
// FIRST op of a step's chain so that op's kernel (nd4j.suppress_stops: the
// select, penalties or filter kernel reading the logits) masks stop ids to
// -inf ON DEVICE while generatedOffset <
// minNewTokens -- the caller's logits are never written. The tail travels in
// the runtime-params buffer like every other knob, so the kernel source does
// not depend on it.
static int vulkanTokenSamplerBaseIArgs(VulkanKernelRecipe recipe) {
  switch (recipe) {
    case VulkanKernelRecipe::TOKEN_SAMPLE_XTC: return 1;     // seed
    case VulkanKernelRecipe::TOKEN_SAMPLE_SELECT: return 2;  // topK, seed
    default: return 0;
  }
}

static bool vulkanTokenSamplerPolicyTailValid(const NativeSlot& slot,
                                              VulkanKernelRecipe recipe,
                                              std::string* reason) {
  const int base = vulkanTokenSamplerBaseIArgs(recipe);
  const int count = slot.args.numIArgs;
  if (count == base) return true;
  auto reject = [&](const std::string& why) {
    if (reason != nullptr) *reason = why;
    return false;
  };
  if (count < base + 3 || slot.args.iArgs == nullptr) {
    return reject("expected " + std::to_string(base) +
                  " IArgs, optionally followed by [minNewTokens, "
                  "generatedOffset, stopCount, stopIds...] (got " +
                  std::to_string(count) + ")");
  }
  const sd::LongType* tail = slot.args.iArgs + base;
  constexpr sd::LongType kWordMax = std::numeric_limits<uint32_t>::max();
  if (tail[0] < 0 || tail[0] > kWordMax || tail[1] < 0 || tail[1] > kWordMax) {
    return reject("policy tail minNewTokens/generatedOffset must be in [0, 2^32)");
  }
  // Any id count (CUDA's suppressStopTokens takes any count; the ids live in
  // the runtime params buffer's power-of-two stop-id block) and any id value:
  // like helpers::parseTokenSamplePolicyTail and the CPU/CUDA loops, an id
  // that cannot name a column (negative, >= vocab) is skipped, never an
  // admission failure -- vulkanTokenSamplerTailStopIds drops it when packing.
  const sd::LongType stopCount = tail[2];
  if (stopCount < 0 || count != base + 3 + stopCount) {
    return reject("policy tail stopCount " + std::to_string(stopCount) +
                  " must be non-negative and match the trailing stop-id count");
  }
  return true;
}

// The policy tail's stop ids as param-block words. A negative id (or one past
// 2^32) cannot name a column and is dropped, exactly as CPU/CUDA skip it;
// an id >= vocab is kept -- no column index ever equals it, so the kernels'
// search skips it just like the CPU's `stopId < vocabSize` test, and the
// packer needs no logits shape.
static std::vector<uint32_t> vulkanTokenSamplerTailStopIds(const NativeSlot& slot,
                                                           VulkanKernelRecipe recipe) {
  std::vector<uint32_t> ids;
  const int base = vulkanTokenSamplerBaseIArgs(recipe);
  if (slot.args.numIArgs < base + 3 || slot.args.iArgs == nullptr) return ids;
  const sd::LongType* tail = slot.args.iArgs + base;
  ids.reserve(static_cast<size_t>(std::max<sd::LongType>(0, tail[2])));
  for (sd::LongType i = 0; i < tail[2]; ++i) {
    const sd::LongType id = tail[3 + i];
    if (id >= 0 && id <= static_cast<sd::LongType>(std::numeric_limits<uint32_t>::max())) {
      ids.push_back(static_cast<uint32_t>(id));
    }
  }
  return ids;
}

// ── Token-sampler token mask ─────────────────────────────────────────────────
// Every TOKEN_SAMPLER recipe accepts ONE optional trailing input after its own
// inputs (sampling_penalties: index 2 after logits, inputIds; the others:
// index 1 after logits): the per-step INT32 packed allow-bitmask of
// helpers/token_sample.h (resolveTokenSampleMask) -- [W] shared by every row
// or [1 | rows, W], W = ceil(vocab / 32) exactly. It rides on the carrier of
// the op's single dispatch (TokenSamplerToSpirv::kTokenMaskAttr), so a
// grammar-constrained step uploads W words instead of reading back the row.
static int vulkanTokenSamplerMaskInputIndex(VulkanKernelRecipe recipe) {
  return recipe == VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES ? 2 : 1;
}

static bool vulkanTokenSamplerMaskValid(NDArray* mask, sd::LongType rows,
                                        sd::LongType vocab, std::string* reason) {
  auto reject = [&](const std::string& why) {
    if (reason != nullptr) *reason = why;
    return false;
  };
  if (mask == nullptr || mask->dataType() != DataType::INT32) {
    return reject("token mask must be INT32 (packed allow-bits, 32 columns per word)");
  }
  const sd::LongType words = (vocab + 31) / 32;
  const int rank = mask->rankOf();
  if (rank == 1) {
    if (mask->sizeAt(0) != words) {
      return reject("token mask [W] must hold exactly ceil(vocab / 32) = " +
                    std::to_string(words) + " words");
    }
    return true;
  }
  if (rank == 2) {
    if (mask->sizeAt(1) != words) {
      return reject("token mask [rows, W] must hold exactly ceil(vocab / 32) = " +
                    std::to_string(words) + " words per row");
    }
    if (mask->sizeAt(0) != 1 && mask->sizeAt(0) != rows) {
      return reject("token mask [rows, W] must have 1 row or one row per logits row");
    }
    return true;
  }
  return reject("token mask must be rank 1 [W] or rank 2 [rows, W]");
}

// ABI/attribute carrier shared by the training contracts (BROADCAST_BINARY_BP,
// MATMUL_BP, WEIGHTED_LOSS_GRAD, OPTIMIZER_UPDATER). Every operand is a func
// argument (inputs, then outputs, in op order) consumed by one all-parallel
// linalg.generic whose loop domain is `domain`'s shape. Each operand extent,
// right-aligned against the domain, maps to its loop dim when the extents
// are equal and to the constant 0 otherwise, which keeps the generic
// verifiable for every admitted shape; `domain` itself is one of the
// operands, so every loop dim appears as a plain dim expression. The Vulkan
// lowering patterns replace the carrier wholesale: only the operand MemRef
// types, the operand order and the attributes are load-bearing.
// `extraAttrs` is appended verbatim after nd4j.accumulator_type and must
// start with ", " when non-empty. `paramWords` > 0 appends one trailing
// INPUT operand `memref<paramWords x i32>` (the RUNTIME_PARAMS word buffer,
// bound by recordOp() between the op's inputs and outputs) after every real
// input, matching the "(ins..., params) -> (outs...)" carrier signature the
// runtime-params lowerings (OptimizerUpdaterToSpirv) expect.
static std::string trainingCarrierModule(long long opHash,
                                         const std::string& ts,
                                         const std::string& accTs,
                                         const std::string& extraAttrs,
                                         NDArray* domain,
                                         NDArray** inputs, int numIn,
                                         NDArray** outputs, int numOut,
                                         int paramWords = 0) {
  const int rank = domain->rankOf();
  std::string dims;
  std::string iterTypes;
  for (int d = 0; d < rank; ++d) {
    if (d > 0) {
      dims += ", ";
      iterTypes += ", ";
    }
    dims += "d" + std::to_string(d);
    iterTypes += "\"parallel\"";
  }
  auto operandMap = [&](NDArray* operand) {
    std::string results;
    const int operandRank = operand->rankOf();
    for (int d = 0; d < operandRank; ++d) {
      if (d > 0) results += ", ";
      const int loopDim = rank - operandRank + d;
      results += loopDim >= 0 && operand->sizeAt(d) == domain->sizeAt(loopDim)
                     ? "d" + std::to_string(loopDim)
                     : std::string("0");
    }
    return "affine_map<(" + dims + ") -> (" + results + ")>";
  };

  std::vector<std::string> inTypes(static_cast<size_t>(numIn));
  std::vector<std::string> outTypes(static_cast<size_t>(numOut));
  for (int i = 0; i < numIn; ++i) {
    inTypes[static_cast<size_t>(i)] = "memref<" + mlirMemrefBody(inputs[i], ts) + ">";
  }
  for (int o = 0; o < numOut; ++o) {
    outTypes[static_cast<size_t>(o)] = "memref<" + mlirMemrefBody(outputs[o], ts) + ">";
  }
  const bool hasParams = paramWords > 0;
  const std::string paramType =
      hasParams ? "memref<" + std::to_string(paramWords) + "xi32>" : std::string();

  std::ostringstream ss;
  ss << "module {\n"
     << "  func.func @main(";
  for (int i = 0; i < numIn; ++i) {
    if (i > 0) ss << ", ";
    ss << "%in" << i << ": " << inTypes[static_cast<size_t>(i)];
  }
  if (hasParams) ss << ", %params: " << paramType;
  for (int o = 0; o < numOut; ++o) {
    ss << ", %out" << o << ": " << outTypes[static_cast<size_t>(o)];
  }
  ss << ") {\n"
     << "    linalg.generic {" << "nd4j.op_hash = " << opHash
     << " : i64, nd4j.accumulator_type = " << accTs << extraAttrs << ",\n"
     << "                    indexing_maps = [";
  for (int i = 0; i < numIn; ++i) {
    if (i > 0) ss << ", ";
    ss << operandMap(inputs[i]);
  }
  if (hasParams) ss << ", affine_map<(" << dims << ") -> (0)>";
  for (int o = 0; o < numOut; ++o) {
    ss << ", " << operandMap(outputs[o]);
  }
  ss << "],\n"
     << "                    iterator_types = [" << iterTypes << "]}\n"
     << "      ins(";
  for (int i = 0; i < numIn; ++i) {
    if (i > 0) ss << ", ";
    ss << "%in" << i;
  }
  if (hasParams) ss << ", %params";
  ss << " : ";
  for (int i = 0; i < numIn; ++i) {
    if (i > 0) ss << ", ";
    ss << inTypes[static_cast<size_t>(i)];
  }
  if (hasParams) ss << ", " << paramType;
  ss << ")\n"
     << "      outs(";
  for (int o = 0; o < numOut; ++o) {
    if (o > 0) ss << ", ";
    ss << "%out" << o;
  }
  ss << " : ";
  for (int o = 0; o < numOut; ++o) {
    if (o > 0) ss << ", ";
    ss << outTypes[static_cast<size_t>(o)];
  }
  ss << ") {\n"
     << "      ^bb0(";
  for (int i = 0; i < numIn; ++i) {
    if (i > 0) ss << ", ";
    ss << "%iv" << i << ": " << ts;
  }
  if (hasParams) ss << ", %pv: i32";
  for (int o = 0; o < numOut; ++o) {
    ss << ", %ov" << o << ": " << ts;
  }
  ss << "):\n"
     << "        linalg.yield ";
  for (int o = 0; o < numOut; ++o) {
    if (o > 0) ss << ", ";
    ss << "%ov" << o;
  }
  ss << " : ";
  for (int o = 0; o < numOut; ++o) {
    if (o > 0) ss << ", ";
    ss << ts;
  }
  ss << "\n"
     << "    }\n"
     << "    return\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

static bool argumentContractValuesMatch(
    const VulkanKernelEmitterInfo& emitter, const NativeSlot& slot) {
  const uint8_t traits = emitter.argumentContract.valueTraits;
  if ((traits & VULKAN_ARGUMENT_VALUES_FINITE_TARGS) != 0) {
    for (int i = 0; i < slot.args.numTArgs; ++i) {
      if (!std::isfinite(slot.args.tArgs[i])) return false;
    }
  }
  if ((traits & VULKAN_ARGUMENT_VALUES_ORDERED_TARG_PAIR) != 0 &&
      slot.args.numTArgs == 2 &&
      slot.args.tArgs[0] > slot.args.tArgs[1]) {
    return false;
  }
  if ((traits & VULKAN_ARGUMENT_VALUES_POSITIVE_TARG_ZERO) != 0 &&
      slot.args.numTArgs > 0 &&
      (!std::isfinite(slot.args.tArgs[0]) || slot.args.tArgs[0] <= 0.0)) {
    return false;
  }
  if ((traits & VULKAN_ARGUMENT_VALUES_PROBABILITY_TARG_ZERO) != 0 &&
      slot.args.numTArgs > 0 &&
      (!std::isfinite(slot.args.tArgs[0]) || slot.args.tArgs[0] < 0.0 ||
       slot.args.tArgs[0] >= 1.0)) {
    return false;
  }
  if ((traits &
       VULKAN_ARGUMENT_VALUES_NONZERO_TARG_REQUIRES_FALSE_BARG) != 0 &&
      slot.args.numTArgs > 0 && slot.args.tArgs[0] != 0.0 &&
      slot.args.numBArgs > 0 && slot.args.bArgs[0]) {
    return false;
  }
  if ((traits & VULKAN_ARGUMENT_VALUES_PRESENT_BARG_ZERO_TRUE) != 0 &&
      slot.args.numBArgs > 0 && !slot.args.bArgs[0]) {
    return false;
  }
  return true;
}

static bool argumentContractMatchesSlot(
    const VulkanKernelEmitterInfo& emitter, const NativeSlot& slot,
    int numIn, int numOut, NDArray** outputs) {
  auto matches = [&](int numDArgs) {
    return vulkanArgumentContractMatches(
        emitter, numIn, numOut, slot.args.numTArgs, slot.args.numIArgs,
        slot.args.numBArgs, numDArgs, slot.args.numSArgs);
  };
  if (matches(slot.args.numDArgs)) return true;
  return slot.args.numDArgs > 0 &&
         outputDataTypeArgumentsMatch(slot, outputs, numOut) && matches(0);
}

static bool unaryArgumentsMatch(const VulkanKernelEmitterInfo& emitter,
                                const NativeSlot& slot, int numIn,
                                NDArray** outputs, int numOut) {
  if (emitter.argumentContract.alternativeCount != 0) {
    return argumentContractMatchesSlot(
               emitter, slot, numIn, numOut, outputs) &&
           argumentContractValuesMatch(emitter, slot) &&
           (semanticRecipeForSlot(emitter, slot) !=
                VulkanKernelRecipe::COMPARE_AND_SET_TRANSFORM ||
            compareAndSetModeAdmissible(slot));
  }
  if (slot.args.numIArgs != 0 || slot.args.numBArgs != 0 ||
      slot.args.numSArgs != 0 ||
      !outputDataTypeArgumentsMatch(slot, outputs, numOut)) {
    return false;
  }
  switch (emitter.argumentSchema) {
    case VulkanArgumentSchema::NONE:
      return numIn == 1 && slot.args.numTArgs == 0;
    case VulkanArgumentSchema::OPTIONAL_SCALAR:
      // The catalogue schema is the executable ABI.  Some configurable native
      // descriptors declare one TArg while their implementation deliberately
      // supplies a semantic default when it is absent (for example relu).
      return numIn == 1 && slot.args.numTArgs <= 1;
    case VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR:
      // Parameterized legacy equations may consume one or two scalar
      // parameters. The descriptor remains valid when either parameter uses
      // its native default, so the executable ABI is an optional pair.
      return numIn == 1 && slot.args.numTArgs <= 2;
    case VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR:
      return numIn == 1 && slot.args.numTArgs <= 1 &&
             (slot.args.numTArgs == 0 ||
              std::isfinite(slot.args.tArgs[0]));
    default:
      return false;
  }
}

static bool unaryProducesFloatingOutput(
    const VulkanKernelEmitterInfo& emitter) {
  return hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
}

static bool unaryProducesBooleanOutput(
    const VulkanKernelEmitterInfo& emitter) {
  return hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_BOOLEAN_RESULT);
}

static bool isActivationBackward(
    const VulkanKernelEmitterInfo& emitter) {
  constexpr uint32_t kTraits =
      sd::ops::OP_TRAIT_ACTIVATION | sd::ops::OP_TRAIT_BACKWARD;
  return (emitter.traits & kTraits) == kTraits;
}

static bool reductionProducesFloatingOutput(
    const VulkanKernelEmitterInfo& emitter) {
  return hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
}

static bool normalizeAxis(sd::LongType rawAxis, int rank, int64_t& axis) {
  if (rank <= 0) return false;
  sd::LongType normalized = rawAxis < 0 ? rawAxis + rank : rawAxis;
  if (normalized < 0 || normalized >= rank) return false;
  axis = static_cast<int64_t>(normalized);
  return true;
}

/// cumsum's frozen scanned-axis set as a bitmask: iArgs[0]/[1] are
/// exclusive/reverse, iArgs[2..] the axes; exactly two iArgs means the whole
/// array is one scan. Shared by validation, emission, and dispatch geometry so
/// all three agree on which dimensions form a row.
static bool prefixScanAxisMask(const NativeSlot& slot, int rank,
                               uint64_t& mask) {
  mask = 0;
  if (slot.args.numIArgs < 2 || slot.args.iArgs == nullptr || rank < 0 ||
      rank > 63) {
    return false;
  }
  if (slot.args.numIArgs == 2) {
    for (int d = 0; d < rank; ++d) mask |= uint64_t{1} << d;
    return true;
  }
  for (int i = 2; i < slot.args.numIArgs; ++i) {
    int64_t axis = 0;
    if (!normalizeAxis(slot.args.iArgs[i], rank, axis)) return false;
    mask |= uint64_t{1} << axis;
  }
  return true;
}

/// A frozen einsum equation in explicit form, e.g. "ij,kj->ik".
struct VulkanEinsumContract {
  std::vector<std::string> inputLabels;
  std::string outputLabels;
  std::string equation;
};

/// Parse and check an einsum slot against its bound operands with the same
/// parser the CPU shape function uses. On failure `reason` names the check.
static bool vulkanEinsumContract(const NativeSlot& slot, NDArray** inputs,
                                 int numIn, NDArray* output,
                                 VulkanEinsumContract& contract,
                                 std::string& reason) {
  if (slot.args.numSArgs != 1 || slot.args.sArgs == nullptr) {
    reason = "einsum requires exactly one equation string argument";
    return false;
  }
  const std::string& raw = slot.args.sArgs[0];
  if (raw.find('.') != std::string::npos) {
    reason = "einsum equation '" + raw + "' uses ellipsis, which the "
             "framework einsum does not define";
    return false;
  }
  const auto parsed = sd::ops::helpers::parseEinsumEquation(raw);
  if (static_cast<int>(parsed.inputSubs.size()) != numIn) {
    reason = "einsum equation '" + raw + "' names " +
             std::to_string(parsed.inputSubs.size()) + " inputs but " +
             std::to_string(numIn) + " are bound";
    return false;
  }
  auto isLabel = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  std::unordered_map<char, sd::LongType> sizes;
  for (int i = 0; i < numIn; ++i) {
    const std::string& labels = parsed.inputSubs[static_cast<size_t>(i)];
    if (inputs[i] == nullptr ||
        static_cast<int>(labels.size()) != inputs[i]->rankOf()) {
      reason = "einsum input " + std::to_string(i) + " subscript '" + labels +
               "' does not match its rank";
      return false;
    }
    if (inputs[i]->dataType() != output->dataType()) {
      reason = "einsum input " + std::to_string(i) +
               " dtype differs from the output dtype";
      return false;
    }
    for (size_t d = 0; d < labels.size(); ++d) {
      if (!isLabel(labels[d])) {
        reason = "einsum subscript '" + labels + "' has a non-letter label";
        return false;
      }
      const sd::LongType size = inputs[i]->sizeAt(static_cast<int>(d));
      auto [it, inserted] = sizes.emplace(labels[d], size);
      if (!inserted && it->second != size) {
        reason = std::string("einsum label '") + labels[d] +
                 "' has inconsistent sizes across inputs";
        return false;
      }
    }
  }
  const std::string& out = parsed.outputSub;
  if (static_cast<int>(out.size()) != output->rankOf()) {
    reason = "einsum output subscript '" + out + "' does not match output rank";
    return false;
  }
  for (size_t d = 0; d < out.size(); ++d) {
    auto it = sizes.find(out[d]);
    if (it == sizes.end() || out.find(out[d], d + 1) != std::string::npos ||
        it->second != output->sizeAt(static_cast<int>(d))) {
      reason = "einsum output subscript '" + out +
               "' repeats a label, names an unknown label, or disagrees with "
               "the output shape";
      return false;
    }
  }
  contract.inputLabels = parsed.inputSubs;
  contract.outputLabels = out;
  contract.equation.clear();
  for (size_t i = 0; i < parsed.inputSubs.size(); ++i) {
    if (i > 0) contract.equation += ',';
    contract.equation += parsed.inputSubs[i];
  }
  contract.equation += "->" + out;
  return true;
}

static bool reductionOutputMatches(NDArray* input, NDArray* output,
                                   const std::vector<int64_t>& axes,
                                   bool keepDims);
static bool rejectAdmission(const std::string& detail);

/// Legacy reduce3 ops that keep running accumulators in extraParams
/// (CosineSimilarity/CosineDistance seed two norm sums with Java's
/// extraArgs = {0, 0}) arrive with two TArgs. CUDA's reduce3 kernels
/// (loops/cuda/reduce3.chpp) start both norm sums at zero and never read the
/// caller's seeds (CPU counts a seed once per worker thread, which has no
/// thread-count-independent meaning), and the Vulkan reduce3 lowering keeps
/// its own zero-started sums the same way, so any two seed values are
/// admitted and ignored. EqualsWithEps (opNum 4) reads its single TArg as eps.
static bool reduce3ZeroAccumulatorSeeds(const NativeSlot& slot) {
  return vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType) ==
             VulkanLegacyOpFamily::REDUCE3 &&
         slot.legacy.legacyOpNum != 4 && slot.args.numTArgs == 2;
}

/// Decode reduction execution metadata from the frozen slot arguments.
static bool reductionForSlot(const NativeSlot& slot, NDArray* input,
                             const VulkanKernelEmitterInfo& emitter,
                             NDArray** outputs, int numOut,
                             std::vector<int64_t>& axes, bool& keepDims,
                             bool& biasCorrected) {
  if (input == nullptr) return false;
  const int rank = input->rankOf();
  const bool indexReduction =
      emitter.argumentSchema == VulkanArgumentSchema::INDEX_REDUCTION;
  const bool acceptsBooleanParameters = hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS);
  const bool countReduction = hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_COUNT_RESULT);
  const bool pNormReduction = hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_P_NORM);
  const bool unreadBooleanArguments = hasVulkanEmitterTrait(
      emitter, VULKAN_EMITTER_TRAIT_UNREAD_BOOLEAN_ARGUMENTS);
  // EqualsWithEps (REDUCE3 opNum 4) carries its eps threshold as the sole
  // TArg under the same REDUCTION_KEEPDIMS schema reduce3 shares with plain
  // reductions. That TArg is not a keepDims flag; reduce3 never supplies a
  // keepDims boolean argument of its own (NativeOpExecutioner_reduce.cpp's
  // executeVulkanLegacyReduce3 does not push one), so keepDims defaults to
  // false here exactly as it already does for every other reduce3 opNum.
  const bool reduce3Epsilon =
      vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType) ==
          VulkanLegacyOpFamily::REDUCE3 &&
      slot.legacy.legacyOpNum == 4;
  // REDUCE_LONG MatchCondition counts against {compare, eps, mode}: all three
  // TArgs or none (CPU counts nothing without extraParams).
  const bool matchConditionCount =
      countReduction &&
      vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType) ==
          VulkanLegacyOpFamily::REDUCE_LONG &&
      slot.legacy.legacyOpNum == static_cast<int>(sd::reduce::MatchCondition);
  // LegacyStatsOp has {biasCorrected, axes...} IArgs and at most one
  // keepDims BArg. NativeOpExecutioner already normalizes it to axes IArgs
  // and exactly {keepDims, biasCorrected} BArgs. Never decode bias as an axis.
  const bool legacyStatsArguments =
      vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType) ==
          VulkanLegacyOpFamily::SUMMARY_STATS && slot.args.numBArgs < 2;
  const int axisArgumentStart = legacyStatsArguments ? 1 : 0;
  const int axisArgumentCount = slot.args.numIArgs - axisArgumentStart;
  if (rank < 1 || axisArgumentCount < 0 || axisArgumentCount > rank ||
      slot.args.numSArgs != 0 ||
      !outputDataTypeArgumentsMatch(slot, outputs, numOut)) {
    return false;
  }
  biasCorrected = false;
  if (indexReduction) {
    const int maximumBooleanArguments = acceptsBooleanParameters ? 1 : 0;
    // FirstIndex/LastIndex take MatchConditionBool's {compare, eps, mode}:
    // all three or none (CPU matches nothing without extraParams).
    const bool conditionalIndex =
        hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_INDEX_FIRST) ||
        hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_INDEX_LAST);
    const bool tArgsAccepted =
        conditionalIndex
            ? ((slot.args.numTArgs == 0 || slot.args.numTArgs == 3) &&
               std::all_of(slot.args.tArgs,
                           slot.args.tArgs + slot.args.numTArgs,
                           [](double value) { return std::isfinite(value); }))
            : slot.args.numTArgs == 0;
    if (!tArgsAccepted) {
      return rejectAdmission(
          "index reduction TArgs must be empty, or the finite "
          "{compare, eps, mode} triple for FirstIndex/LastIndex");
    }
    // Declarable argmax/argmin/argamax/argamin read only B_ARG(0) (keepDims).
    // Their op descriptor also declares isComplex/isEmptyReduce, which a
    // FlatBuffers round trip restores as trailing BArgs the CPU and CUDA
    // implementations never read, so they are ignored here as well. The
    // NativeOpExecutioner TAD form carries at most the keepDims flag.
    const bool declarableIndex = !hasVulkanEmitterTrait(
        emitter, VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION);
    if (slot.args.numBArgs > maximumBooleanArguments &&
        !(declarableIndex && acceptsBooleanParameters)) {
      return rejectAdmission(
          "index reduction carries " + std::to_string(slot.args.numBArgs) +
          " BArgs; at most " + std::to_string(maximumBooleanArguments) +
          " (keepDims) is accepted");
    }
    keepDims = slot.args.numBArgs >= 1 && slot.args.bArgs[0];
    if (!hasVulkanEmitterTrait(
            emitter, VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION)) {
      // Runtime-axis tensors are data-dependent. The replay-safe declarable
      // contract is one static axis and an explicit supported index dtype
      // override.
      if (slot.args.numDArgs != 1) return false;
      // No axis (or the DataTypeUtils::max<int>() "whole array" marker) is
      // the full reduction: DECLARE_SHAPE_FN(argmax) (generic/reduce/
      // argmax.cpp) returns the scalar shape for it whatever keepDims says,
      // and helpers::argMax reports the C-order linear index over all axes.
      if (slot.args.numIArgs == 0 ||
          (slot.args.numIArgs == 1 &&
           slot.args.iArgs[0] == DataTypeUtils::max<int>())) {
        axes.clear();
        for (int d = 0; d < rank; ++d) axes.push_back(d);
        keepDims = false;
        return true;
      }
      if (slot.args.numIArgs != 1) return false;
      int64_t axis = -1;
      if (!normalizeAxis(slot.args.iArgs[0], rank, axis)) return false;
      axes.assign(1, axis);
      return true;
    }
    // NativeOpExecutioner index reductions follow the CPU/CUDA contract: any
    // number of dimensions arrive as IArgs (none reduces the whole array),
    // keepDims follows the output rank, and the caller's z fixes the index
    // dtype without an override. The shared decoder below sorts the axes,
    // which is the order the reported linear index is counted in.
    if (slot.args.numDArgs != 0) return false;
  } else {
    switch (emitter.argumentSchema) {
      case VulkanArgumentSchema::STATISTICAL_REDUCTION: {
        const int maximumBooleanArguments = acceptsBooleanParameters ? 2 : 0;
        if (slot.args.numTArgs > 2 ||
            slot.args.numBArgs > maximumBooleanArguments) {
          return false;
        }
        keepDims = slot.args.numBArgs > 0
                       ? slot.args.bArgs[0]
                       : (slot.args.numTArgs > 0 && slot.args.tArgs[0] != 0.0);
        biasCorrected = legacyStatsArguments
            ? slot.args.iArgs[0] > 0
            : slot.args.numBArgs > 1
                ? slot.args.bArgs[1]
                : (slot.args.numBArgs == 0 && slot.args.numTArgs > 1 &&
                   slot.args.tArgs[1] != 0.0);
        break;
      }
      case VulkanArgumentSchema::REDUCTION_KEEPDIMS: {
        const int maximumBooleanArguments = acceptsBooleanParameters ? 1 : 0;
        if (!unreadBooleanArguments &&
            slot.args.numBArgs > maximumBooleanArguments) {
          return rejectAdmission(
              "reduction carries " + std::to_string(slot.args.numBArgs) +
              " BArgs; at most " + std::to_string(maximumBooleanArguments) +
              " (keepDims) is accepted");
        }
        if (matchConditionCount) {
          if ((slot.args.numTArgs != 0 && slot.args.numTArgs != 3) ||
              std::any_of(slot.args.tArgs,
                          slot.args.tArgs + slot.args.numTArgs,
                          [](double value) { return !std::isfinite(value); })) {
            return false;
          }
          keepDims = slot.args.numBArgs == 1 && slot.args.bArgs[0];
          break;
        }
        if (slot.args.numTArgs > 1 && !reduce3ZeroAccumulatorSeeds(slot)) {
          return false;
        }
        if (pNormReduction) {
          if (slot.args.numTArgs != 1 || !std::isfinite(slot.args.tArgs[0]) ||
              slot.args.tArgs[0] <= 0.0) {
            return false;
          }
          keepDims = slot.args.numBArgs == 1 && slot.args.bArgs[0];
        } else if (reduce3Epsilon) {
          if (slot.args.numTArgs == 1 && !std::isfinite(slot.args.tArgs[0])) {
            return false;
          }
          keepDims = slot.args.numBArgs == 1 && slot.args.bArgs[0];
        } else {
          keepDims = !unreadBooleanArguments && slot.args.numBArgs == 1
                         ? slot.args.bArgs[0]
                         : (!countReduction && slot.args.numTArgs == 1 &&
                            slot.args.tArgs[0] != 0.0);
        }
        break;
      }
      default:
        return false;
    }
  }

  std::set<int64_t> uniqueAxes;
  if (axisArgumentCount == 0 ||
      (legacyStatsArguments && axisArgumentCount == 1 &&
       slot.args.iArgs[axisArgumentStart] == DataTypeUtils::max<int>())) {
    for (int d = 0; d < rank; ++d) uniqueAxes.insert(d);
  } else if (hasVulkanEmitterTrait(
                 emitter,
                 VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION) &&
             !legacyStatsArguments && axisArgumentCount == rank) {
    if (numOut != 1 || outputs == nullptr || outputs[0] == nullptr) {
      return false;
    }

    // NativeOpExecutioner supplies CUDA's full-rank TAD permutation, while a
    // declarable reduction using the same typed descriptor supplies the reduced
    // axes directly. A full-rank argument list is the TAD ABI; shorter lists
    // continue through the ordinary axis decoder below.
    std::vector<int64_t> permutation;
    permutation.reserve(static_cast<size_t>(rank));
    for (int i = 0; i < rank; ++i) {
      int64_t axis = -1;
      if (!normalizeAxis(slot.args.iArgs[i], rank, axis) ||
          !uniqueAxes.insert(axis).second) {
        return false;
      }
      permutation.push_back(axis);
    }

    // ShapeUtils::evalDimsForReduceOp follows CUDA's TAD ABI: ordinary
    // dimensions precede a non-empty suffix of reduced dimensions. Recover
    // that suffix from the actual output contract instead of reinterpreting
    // the full permutation as an axis list.
    for (int suffixStart = rank - 1; suffixStart >= 0; --suffixStart) {
      std::vector<int64_t> candidate(
          permutation.begin() + suffixStart, permutation.end());
      std::sort(candidate.begin(), candidate.end());
      if (reductionOutputMatches(input, outputs[0], candidate, keepDims)) {
        axes = std::move(candidate);
        return true;
      }
    }
    return false;
  } else {
    for (int i = axisArgumentStart; i < slot.args.numIArgs; ++i) {
      int64_t axis = -1;
      if (!normalizeAxis(slot.args.iArgs[i], rank, axis) ||
          !uniqueAxes.insert(axis).second) {
        return false;
      }
    }
  }
  axes.assign(uniqueAxes.begin(), uniqueAxes.end());
  return !axes.empty();
}

static bool reductionOutputMatches(NDArray* input, NDArray* output,
                                   const std::vector<int64_t>& axes,
                                   bool keepDims) {
  std::set<int64_t> reduced(axes.begin(), axes.end());
  std::vector<sd::LongType> expected;
  for (int d = 0; d < input->rankOf(); ++d) {
    if (reduced.count(d) != 0) {
      if (keepDims) expected.push_back(1);
    } else {
      expected.push_back(input->sizeAt(d));
    }
  }

  if (expected.empty()) {
    return output->rankOf() == 0 ||
           (output->rankOf() == 1 && output->sizeAt(0) == 1);
  }
  if (output->rankOf() != static_cast<int>(expected.size())) return false;
  for (int d = 0; d < output->rankOf(); ++d) {
    if (output->sizeAt(d) != expected[static_cast<size_t>(d)]) return false;
  }
  return true;
}

/// Decode transpose/permute metadata exactly as the existing Triton path does.
/// Static permute requires one iArg per axis; argument-free transpose reverses axes.
template <typename Policy>
static bool permutationForSlot(const NativeSlot& slot, int rank,
                               std::vector<int64_t>& permutation) {
  permutation.clear();
  if constexpr (Policy::transposeDefaultReverse) {
    if (slot.args.numIArgs == 0) {
      for (int d = rank - 1; d >= 0; --d) permutation.push_back(d);
    }
  }
  if (permutation.empty()) {
    if (slot.args.iArgs == nullptr || slot.args.numIArgs != rank) return false;
    for (int d = 0; d < rank; ++d) {
      permutation.push_back(static_cast<int64_t>(slot.args.iArgs[d]));
    }
  }

  std::vector<bool> seen(static_cast<size_t>(rank), false);
  for (int64_t axis : permutation) {
    if (axis < 0 || axis >= rank || seen[static_cast<size_t>(axis)]) return false;
    seen[static_cast<size_t>(axis)] = true;
  }
  return true;
}

// Masked/shrink/new-axis/ellipsis strided_slice support: rather than
// re-deriving mask semantics here (and risking it drifting from the real
// op), this calls strided_slice.cpp's own _preprocess_strided_slice -- the
// exact function CPU/CUDA run via validateAndExecute -- to resolve the
// slot's iArgs into:
//   - `denseIndices`: one (begin, end, stride) triple per INPUT dimension,
//     in dense form (length == 3 * input rank), with masked dims already
//     resolved to concrete bounds (e.g. a masked dimension's sentinel
//     begin/end -- ND4J commonly uses 99 / -99 -- becomes [0, dimension)).
//   - `outputDimForInputDim`: per INPUT dimension, the OUTPUT dimension
//     index it feeds (for a kernel lowering that walks input dimensions),
//     or -1 when shrink_axis_mask removed that dimension from the output
//     entirely (it still contributes a fixed `begin` offset, just no
//     output loop variable). Derived from the same final-shape gather
//     sequence the op's own shape function uses to build its output shape,
//     so new_axis_mask/shrink_axis_mask bookkeeping is never duplicated.
// Also cross-checks the already-computed `output` array's shape against
// what the shared preprocessing says it should be, so a caller never acts
// on bounds that don't actually match the real output allocation.
// Shared by opIsRecordableTyped's recordability gate and
// emitStructuredScheduleMlir's metadata emission so both ever see the same
// resolution. Returns false (recipe unsupported) for malformed iArgs, a
// non-positive resolved stride (this recipe is a fixed-direction gather),
// or an output shape mismatch.
static bool resolveStridedSliceSlot(const NativeSlot& slot, NDArray* input,
                                    NDArray* output,
                                    std::vector<sd::LongType>& denseIndices,
                                    std::vector<int>& outputDimForInputDim) {
  if (input == nullptr || output == nullptr) return false;
  const int rank = input->rankOf();
  if (rank < 1 || slot.args.numIArgs <= 5 ||
      (slot.args.numIArgs - 5) % 3 != 0) {
    return false;
  }
  const int elements = (slot.args.numIArgs - 5) / 3;
  const int beginMask = static_cast<int>(slot.args.iArgs[0]);
  const int ellipsisMask = static_cast<int>(slot.args.iArgs[1]);
  const int endMask = static_cast<int>(slot.args.iArgs[2]);
  const int newAxisMask = static_cast<int>(slot.args.iArgs[3]);
  const int shrinkAxisMask = static_cast<int>(slot.args.iArgs[4]);

  std::vector<sd::LongType> begin(slot.args.iArgs + 5, slot.args.iArgs + 5 + elements);
  std::vector<sd::LongType> end(slot.args.iArgs + 5 + elements,
                                slot.args.iArgs + 5 + 2 * elements);
  std::vector<sd::LongType> strides(slot.args.iArgs + 5 + 2 * elements,
                                    slot.args.iArgs + 5 + 3 * elements);
  std::vector<sd::LongType> inputShape(static_cast<size_t>(rank));
  for (int d = 0; d < rank; ++d) {
    inputShape[static_cast<size_t>(d)] = input->sizeAt(d);
  }

  std::vector<sd::LongType> finalShape;
  std::vector<sd::LongType> gatherIndices;
  bool isIdentity = true, isSimpleSlice = true, isDim0 = true;
  if (!sd::ops::_preprocess_strided_slice(
          &denseIndices, &finalShape, inputShape, begin, end, strides,
          beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask,
          &isIdentity, &isSimpleSlice, &isDim0, &gatherIndices) ||
      denseIndices.size() != static_cast<size_t>(rank) * 3) {
    return false;
  }

  // This recipe is a fixed-direction gather: every resolved stride must be
  // positive. (Negative-stride / reversed-range slices are not yet wired
  // into the lowering below.)
  for (int d = 0; d < rank; ++d) {
    if (denseIndices[static_cast<size_t>(d) * 3 + 2] <= 0) return false;
  }

  if (output->rankOf() != static_cast<int>(finalShape.size())) return false;
  for (size_t i = 0; i < finalShape.size(); ++i) {
    if (output->sizeAt(static_cast<int>(i)) != finalShape[i]) return false;
  }

  outputDimForInputDim.assign(static_cast<size_t>(rank), -1);
  int denseDimCounter = 0;
  int outputDimCounter = 0;
  for (sd::LongType gatherEntry : gatherIndices) {
    if (gatherEntry == sd::ops::kNewAxisGatherIndex) {
      ++outputDimCounter;
      continue;
    }
    if (denseDimCounter >= rank) return false;
    if (gatherEntry == sd::ops::kShrinkAxisGatherIndex) {
      outputDimForInputDim[static_cast<size_t>(denseDimCounter)] = -1;
    } else {
      outputDimForInputDim[static_cast<size_t>(denseDimCounter)] =
          outputDimCounter;
      ++outputDimCounter;
    }
    ++denseDimCounter;
  }
  return denseDimCounter == rank &&
         outputDimCounter == static_cast<int>(finalShape.size());
}

// ─────────────────────────────────────────────────────────────────────────────
//  opIsRecordable — static gate
// ─────────────────────────────────────────────────────────────────────────────
//
// Recordability below is the exact contract for the registered handlers.

// Specific cause of the most recent admission rejection on this thread.
// opIsRecordable clears it before validating and appends it to the reject
// summary, so a failed admission names the exact check instead of only the
// generic contract bits.
thread_local std::string tlsAdmissionRejectDetail;

static bool rejectAdmission(const std::string& detail) {
  tlsAdmissionRejectDetail = detail;
  return false;
}

static std::string describeOperand(NDArray* array) {
  if (array == nullptr) return "null";
  std::string text = std::string("dtype=") +
                     DataTypeUtils::asString(array->dataType()) + " shape=[";
  for (int d = 0; d < array->rankOf(); ++d) {
    if (d != 0) text += ",";
    text += std::to_string(array->sizeAt(d));
  }
  text += "]";
  if (array->isEmpty()) text += " empty";
  return text;
}

// ── legacy_sort family geometry (VulkanLoweringContract::SORT) ──────────────
// One description of a legacy_sort* slot shared by admission (SortPolicy) and
// recordLegacySortStages(), so both agree on rows, row length, padding,
// dimension order, element types and which outputs need an initial copy.
struct VulkanLegacySortLayout {
  bool pair = false;
  // sortTad / sortTadByKey / sortTadByValue (CUDA oesTad); false for the
  // whole-array variants (CUDA bitonicArbitraryStep).
  bool tad = false;
  // Output (and matching input) index holding the sort key. The other output
  // of a pair variant is permuted with it.
  int keyIndex = 0;
  // Number of leading (row) entries of `order`; the trailing entries span one
  // row. 0 for the non-TAD variants (the whole array is one row).
  int rowRank = 0;
  // Memref dimension order shared by every operand of a TAD variant: the
  // non-TAD dimensions ascending, then the TAD dimensions ascending (a TAD's
  // elements are visited in C order over its dimensions). Empty = identity,
  // which is what the non-TAD variants use (their pair operands only have to
  // agree in length, not in shape).
  std::vector<int> order;
  int64_t rows = 1;
  int64_t length = 1;   // elements per row
  int64_t padded = 2;   // max(2, nextPow2(length)): the largest CUDA window
  int log2Padded = 1;
  // Whole-array variants: CUDA bitonicArbitraryStep dispatch count, one per
  // (window, n) of the host loop = log2Padded * (log2Padded + 1) / 2.
  int64_t passes = 1;
  bool descending = false;
  std::string elementTypes[2];
  bool unsignedTypes[2] = {false, false};
  bool copyNeeded[2] = {false, false};
};


static bool vulkanLegacySortLayout(const VulkanKernelEmitterInfo& emitter,
                                   const NativeSlot& slot,
                                   NDArray** inputs, int numIn,
                                   NDArray** outputs, int numOut,
                                   const VulkanDeviceCaps& caps,
                                   VulkanLegacySortLayout& layout,
                                   std::string& reason) {
  layout = VulkanLegacySortLayout{};
  if (emitter.loweringContract != VulkanLoweringContract::SORT) {
    reason = "emitter is not a VulkanLoweringContract::SORT descriptor";
    return false;
  }
  switch (emitter.recipe) {
    case VulkanKernelRecipe::LEGACY_SORT:
      break;
    case VulkanKernelRecipe::LEGACY_SORT_BY_KEY:
      layout.pair = true;
      layout.keyIndex = 0;
      break;
    case VulkanKernelRecipe::LEGACY_SORT_BY_VALUE:
      layout.pair = true;
      layout.keyIndex = 1;
      break;
    default:
      reason = "unrecognized recipe for VulkanLoweringContract::SORT";
      return false;
  }
  const int arity = layout.pair ? 2 : 1;
  if (numIn != arity || numOut != arity || inputs == nullptr ||
      outputs == nullptr) {
    reason = std::string(layout.pair ? "paired" : "single-array") +
             " sort needs exactly " + std::to_string(arity) + " input(s) and " +
             std::to_string(arity) + " output(s) (got " + std::to_string(numIn) +
             " / " + std::to_string(numOut) + ")";
    return false;
  }
  for (int i = 0; i < arity; ++i) {
    if (inputs[i] == nullptr || outputs[i] == nullptr ||
        inputs[i]->isEmpty() || outputs[i]->isEmpty()) {
      reason = "sort operand " + std::to_string(i) + " is null or empty";
      return false;
    }
    // The op's shape function returns the input's shape for every output,
    // and copyUnlessAliased() assigns input -> output before sorting.
    if (!sameShapeAndType(inputs[i], outputs[i])) {
      reason = "sort output " + std::to_string(i) +
               " must have input " + std::to_string(i) +
               "'s shape and dtype (input " + describeOperand(inputs[i]) +
               ", output " + describeOperand(outputs[i]) + ")";
      return false;
    }
    // The shared storage ABI: every SD_COMMON_TYPES dtype the device can
    // store (bf16 as raw 16-bit bits, bool/8/16-bit integers as narrow
    // storage). The lowering compares keys widened (f16/bf16 in f32, narrow
    // integers sign/zero-extended to i32) and moves every element as its raw
    // storage value. FLOAT8 shares the i8 storage but is a minifloat byte
    // codec; CUDA's sort kernels are instantiated over SD_COMMON_TYPES, which
    // does not include it, so it is not a sort payload on either backend.
    std::string accumulator;
    const sd::DataType dataType = outputs[i]->dataType();
    if (dataType == sd::DataType::FLOAT8 ||
        dataType == sd::DataType::FLOAT8_E5M2) {
      reason = "sort operand " + std::to_string(i) + ": dtype " +
               DataTypeUtils::asString(dataType) +
               " is not a sort payload (CUDA instantiates sort over "
               "SD_COMMON_TYPES)";
      return false;
    }
    if (!selectMlirScalarTypes(dataType, caps, layout.elementTypes[i],
                               accumulator, layout.unsignedTypes[i])) {
      reason = "sort operand " + std::to_string(i) + ": dtype " +
               DataTypeUtils::asString(dataType) +
               " has no Vulkan storage ABI on this device";
      return false;
    }
  }
  if (layout.pair && outputs[0]->lengthOf() != outputs[1]->lengthOf()) {
    reason = "keys and values must have the same length (" +
             describeOperand(outputs[0]) + " vs " + describeOperand(outputs[1]) +
             ")";
    return false;
  }

  const int rank = outputs[0]->rankOf();
  const bool tad = emitter.argumentSchema == VulkanArgumentSchema::AXES_IARGS;
  layout.tad = tad;
  if (tad) {
    if (slot.args.numIArgs < 1 || slot.args.iArgs == nullptr) {
      reason = "TAD sort needs at least one dimension IArg";
      return false;
    }
    if (layout.pair && !outputs[0]->isSameShape(outputs[1])) {
      reason = "TAD paired sort needs keys and values of the same shape (" +
               describeOperand(outputs[0]) + " vs " +
               describeOperand(outputs[1]) + ")";
      return false;
    }
    std::vector<bool> isTadDimension(static_cast<size_t>(rank), false);
    for (int i = 0; i < slot.args.numIArgs; ++i) {
      int64_t axis = 0;
      if (!normalizeAxis(slot.args.iArgs[i], rank, axis)) {
        reason = "TAD dimension " + std::to_string(slot.args.iArgs[i]) +
                 " is out of range for rank " + std::to_string(rank);
        return false;
      }
      if (isTadDimension[static_cast<size_t>(axis)]) {
        reason = "TAD dimension " + std::to_string(axis) + " is repeated";
        return false;
      }
      isTadDimension[static_cast<size_t>(axis)] = true;
    }
    for (int d = 0; d < rank; ++d) {
      if (isTadDimension[static_cast<size_t>(d)]) continue;
      layout.order.push_back(d);
      layout.rows *= outputs[0]->sizeAt(d);
    }
    layout.rowRank = static_cast<int>(layout.order.size());
    for (int d = 0; d < rank; ++d) {
      if (!isTadDimension[static_cast<size_t>(d)]) continue;
      layout.order.push_back(d);
      layout.length *= outputs[0]->sizeAt(d);
    }
  } else {
    // legacy_sort / legacy_sort_by_*: IArgs are ignored exactly like the CPU
    // op ignores them; the whole array (C order) is the one row.
    layout.rows = 1;
    layout.length = outputs[0]->lengthOf();
    layout.rowRank = 0;
  }
  layout.descending = slot.args.numBArgs > 0 && slot.args.bArgs != nullptr &&
                      slot.args.bArgs[0];

  // Every index the generated kernel computes is a 32-bit SPIR-V index:
  // rows * padded bounds the pair/element counters, and each backing
  // buffer's element count bounds the strided element offsets.
  constexpr int64_t kIndexLimit = int64_t{1} << 31;
  if (layout.rows <= 0 || layout.length <= 0 || layout.length >= kIndexLimit) {
    reason = "sort row geometry rows=" + std::to_string(layout.rows) +
             " length=" + std::to_string(layout.length) +
             " is outside the 32-bit kernel index range";
    return false;
  }
  while (layout.padded < layout.length) {
    layout.padded <<= 1;
    ++layout.log2Padded;
  }
  if (layout.rows >= kIndexLimit / layout.padded) {
    reason = "sort geometry rows=" + std::to_string(layout.rows) +
             " x padded length " + std::to_string(layout.padded) +
             " exceeds the 32-bit kernel index range";
    return false;
  }
  layout.passes = static_cast<int64_t>(layout.log2Padded) *
                  (layout.log2Padded + 1) / 2;

  for (int i = 0; i < arity; ++i) {
    for (NDArray* array : {inputs[i], outputs[i]}) {
      const int64_t elementBytes =
          static_cast<int64_t>(DataTypeUtils::sizeOfElement(array->dataType()));
      if (array->dataBuffer() == nullptr || elementBytes <= 0 ||
          static_cast<int64_t>(array->dataBuffer()->getLenInBytes()) /
                  elementBytes >= kIndexLimit) {
        reason = "sort operand " + describeOperand(array) +
                 " has a backing buffer beyond the 32-bit kernel index range";
        return false;
      }
      const sd::LongType* strides = shape::stride(array->shapeInfo());
      for (int d = 0; d < array->rankOf(); ++d) {
        if (array->sizeAt(d) > 1 && strides[d] <= 0) {
          reason = "sort operand " + describeOperand(array) +
                   " is a broadcast or negatively strided view (dimension " +
                   std::to_string(d) + " stride " + std::to_string(strides[d]) +
                   ")";
          return false;
        }
      }
    }
  }

  // In place (output = the exact view of its input) sorts directly; any other
  // output must own storage disjoint from every input and from the other
  // output, and is first filled by the copy stage.
  for (int o = 0; o < arity; ++o) {
    if (sameExactView(inputs[o], outputs[o])) continue;
    for (int i = 0; i < arity; ++i) {
      if (outputs[o]->dataBuffer() == inputs[i]->dataBuffer()) {
        reason = "sort output " + std::to_string(o) +
                 " partially aliases input " + std::to_string(i) +
                 " (same buffer, different view)";
        return false;
      }
    }
    layout.copyNeeded[o] = true;
  }
  if (layout.pair && outputs[0]->dataBuffer() == outputs[1]->dataBuffer()) {
    reason = "paired sort keys and values must not share a buffer";
    return false;
  }
  return true;
}

// ── Workgroup-per-row attention plan (VulkanAttentionSchedule.h) ───────────
// One plan feeds admission, catalogDispatchGeometry and the carrier attrs, so
// the vkCmdDispatch count always equals the gpu.launch grid and the stamped
// nd4j.workgroup_size / tile attrs are exactly what was admitted.
struct VulkanAttentionSlotPlan {
  int64_t units = 0;      // workgroup units (VulkanAttentionSchedule::units)
  int64_t queryDim = 1;   // staged query row (AccT elements)
  int64_t valueDim = 1;   // output accumulator row (AccT elements)
  int64_t blockSize = 0;  // invocations per workgroup (power of two)
  int64_t tileKeys = 0;   // backward: keys per dK/dV accumulator tile
  int64_t rowChunk = 0;   // backward: query rows per statistics chunk
};

// Workgroup memory the plan may use: the device limit, or the Vulkan 1.0
// guaranteed minimum when the limit is unknown.
static int64_t vulkanAttentionSharedBudget(const VulkanDeviceCaps& caps) {
  return caps.maxComputeSharedMemorySize != 0
             ? static_cast<int64_t>(caps.maxComputeSharedMemorySize)
             : VulkanMatmulSchedule::kSpecMinSharedMemoryBytes;
}

// CUDA GQA_DECODE_TILE_SIZE_KV threads clamped to the device, with the tile
// weights + reduction scratch per invocation, then shrunk until the staged
// query/output rows fit too.
static int64_t vulkanAttentionWorkgroupSize(const VulkanDeviceCaps& caps,
                                            int64_t queryDim,
                                            int64_t valueDim) {
  return vulkanAttentionBlockSize(
      vulkanWorkgroupSize(caps, kVulkanAttentionPreferredWorkgroupSize,
                          2 * kVulkanAttentionAccumulatorBytes),
      queryDim, valueDim, vulkanAttentionSharedBudget(caps));
}

static int64_t vulkanAttentionPow2Ceil(int64_t v) {
  int64_t p = 1;
  while (p < v && p < (int64_t{1} << 40)) p *= 2;
  return p;
}

// Backward workgroup memory (AccT elements): q row [D], dO row [Dv], P and
// dS tiles + reduction scratch [3 * block], dQ accumulator [D], row
// statistics [3 * rowChunk], dK/dV tile accumulators [tileKeys * (D + Dv)].
static int64_t vulkanAttentionBackwardScratch(int64_t d, int64_t dv,
                                              int64_t block, int64_t rowChunk,
                                              int64_t tileKeys) {
  return 2 * d + dv + 3 * block + 3 * rowChunk + tileKeys * (d + dv);
}

static bool planAttentionBackward(const VulkanDeviceCaps& caps, int64_t d,
                                  int64_t dv, int64_t rows, int64_t keys,
                                  VulkanAttentionSlotPlan& plan) {
  const int64_t budget =
      vulkanAttentionSharedBudget(caps) / kVulkanAttentionAccumulatorBytes;
  int64_t block = vulkanWorkgroupSize(caps, kVulkanAttentionPreferredWorkgroupSize,
                                      3 * kVulkanAttentionAccumulatorBytes);
  while (block > 1 &&
         vulkanAttentionBackwardScratch(d, dv, block, 1, 1) > budget) {
    block /= 2;
  }
  if (vulkanAttentionBackwardScratch(d, dv, block, 1, 1) > budget) return false;
  int64_t tileKeys = std::min(block, vulkanAttentionPow2Ceil(keys));
  while (tileKeys > 1 &&
         vulkanAttentionBackwardScratch(d, dv, block, 1, tileKeys) > budget) {
    tileKeys /= 2;
  }
  const int64_t left =
      budget - vulkanAttentionBackwardScratch(d, dv, block, 0, tileKeys);
  plan.blockSize = block;
  plan.tileKeys = tileKeys;
  plan.rowChunk = std::max<int64_t>(1, std::min<int64_t>(rows, left / 3));
  plan.queryDim = d;
  plan.valueDim = dv;
  return true;
}

// dot_product_attention_v2 resolved from its operands exactly as the op
// (dot_product_attention_v2.cpp) and its helpers (FlashAttentionHelper::
// forward / forwardMasked / forwardMaskedQuantised, forward4D's direct
// in-place kernels) resolve them. One definition shared by the admission
// case, the attribute stamping and the attention schedule.
struct VulkanDpaV2Form {
  int rank = 0;                  // query rank 2, 3 or 4 (rank 2 = B 1)
  sd::LongType batch = 1;
  sd::LongType querySteps = 0;
  sd::LongType heads = 1;
  sd::LongType headDim = 0;
  sd::LongType valueDim = 0;     // output feature width (rank 2/3 may differ)
  sd::LongType windowSteps = 0;
  sd::LongType kvLength = 0;     // keys attended: cache capacity or window
  bool inPlace = false;          // caches + cache_position: in-place KV write
  bool quantised = false;
  bool separateScales = false;
  int biasInput = -1;            // 5 (no caches) or 8, -1 = no bias
  bool biasTransposed = false;   // ONNX [.., kvLen, Sq] read flipped
  bool valueMask = false;
  bool valueMaskLifted = false;  // rank-2 call's rank-2 mask -> [1, q, k]
  bool queryMask = false;        // applied (needs the scores output)
  int queryMaskBatchAxis = -1;   // memref axis of the mask's batch dim
  int queryMaskStepAxis = -1;    // memref axis of the mask's query dim
  bool masked = false;           // forwardMasked route
  bool applyDropout = false;     // training && p > 0
  double dropout = 0.0;          // drop probability p
  bool scoresOut = false;
  bool logitsOut = false;
  bool keepMaskOut = false;
};

// The additive attention bias exactly as forward4D's directBiasReadable and
// backward4D read it, one definition for the forward and the backward
// admission: the ONNX [..., kvLength, querySteps] form is flipped to
// [..., querySteps, kvLength] (when the two differ), the key dim must be 1 or
// >= kvLength (only the leading kvLength keys are read) and every leading dim
// 1 or its full extent - rank 4 [B, H, Sq, key], 3 [B, Sq, key], 2 [Sq, key],
// 1 [key], 0 one element. `shape` is the shape the caller reads (the
// forward's prefill key slice already applied). On success `transposed` says
// the last two dims are flipped, `wider` that the key dim exceeds kvLength,
// and `readShape` is the flipped shape with the key dim limited to kvLength
// (backward4D's biasReadShape).
static bool vulkanDpaV2BiasRead(std::vector<sd::LongType> shape,
                                sd::LongType length, sd::LongType batch,
                                sd::LongType heads, sd::LongType querySteps,
                                sd::LongType kvLength, bool& transposed,
                                bool& wider,
                                std::vector<sd::LongType>& readShape) {
  transposed = false;
  wider = false;
  readShape.clear();
  const size_t br = shape.size();
  if (br > 4) return false;
  if (br == 0) return length == 1;
  transposed = br >= 2 && querySteps != kvLength &&
               shape[br - 2] == kvLength && shape[br - 1] == querySteps;
  if (transposed) std::swap(shape[br - 2], shape[br - 1]);
  const sd::LongType keyDim = shape[br - 1];
  if (keyDim != 1 && keyDim < kvLength) return false;
  wider = keyDim > kvLength;
  if (wider) shape[br - 1] = kvLength;
  auto fits = [](sd::LongType size, sd::LongType full) {
    return size == 1 || size == full;
  };
  bool readable = true;
  if (br == 4) {
    readable = fits(shape[0], batch) && fits(shape[1], heads) &&
               fits(shape[2], querySteps);
  } else if (br == 3) {
    readable = fits(shape[0], batch) && fits(shape[1], querySteps);
  } else if (br == 2) {
    readable = fits(shape[0], querySteps);
  }
  readShape = shape;
  return readable;
}

// The value (key) mask exactly as keyMaskExclusionBias4D reads it, shared by
// the forward and the backward admission: a rank-2 call's rank-2 mask gains
// the unit batch axis (`lifted`); the (lifted) mask must be rank 1-4, end in
// the key length and broadcast its leading dims onto [B, H, Sq, key] - rank 2
// [b, k], 3 [b, q, k], 4 [b, h, q, k]. `shape` is the (lifted) mask shape.
static bool vulkanDpaV2ValueMaskShape(NDArray* mask, int queryRank,
                                      sd::LongType batch, sd::LongType heads,
                                      sd::LongType querySteps,
                                      sd::LongType kvLength, bool& lifted,
                                      std::vector<sd::LongType>& shape,
                                      std::string& detail) {
  lifted = queryRank == 2 && mask->rankOf() == 2;
  shape.assign(mask->shapeOf(), mask->shapeOf() + mask->rankOf());
  if (lifted) shape.insert(shape.begin(), 1);
  const size_t mr = shape.size();
  if (mr < 1 || mr > 4 || shape[mr - 1] != kvLength) {
    detail = "value mask must be rank 1-4 and end in the key length " +
             std::to_string(kvLength) + " (" + describeOperand(mask) + ")";
    return false;
  }
  std::vector<sd::LongType> full;
  if (mr == 2) full = {batch};
  if (mr == 3) full = {batch, querySteps};
  if (mr == 4) full = {batch, heads, querySteps};
  for (size_t a = 0; a + 1 < mr; ++a) {
    if (shape[a] != 1 && shape[a] != full[a]) {
      detail = "value mask does not broadcast to [B, H, Sq, kv] (" +
               describeOperand(mask) + ")";
      return false;
    }
  }
  return true;
}

static bool analyzeDotProductAttentionV2(const NativeSlot& slot,
                                         NDArray** inputs, int numIn,
                                         NDArray** outputs, int numOut,
                                         VulkanDpaV2Form& form,
                                         std::string& why) {
  form = VulkanDpaV2Form{};
  auto fail = [&](const std::string& detail) {
    why = "dot_product_attention_v2 " + detail;
    return false;
  };
  if (inputs == nullptr || outputs == nullptr || numIn < 3 || numIn > 11 ||
      numOut < 1 || numOut > 4) {
    return fail("needs 3..11 inputs and 1..4 outputs (numIn=" +
                std::to_string(numIn) + " numOut=" + std::to_string(numOut) +
                ")");
  }
  auto at = [&](int i) -> NDArray* { return i < numIn ? inputs[i] : nullptr; };
  auto present = [&](int i) {
    NDArray* a = at(i);
    return a != nullptr && !a->isEmpty();
  };
  NDArray* queries = inputs[0];
  NDArray* values = inputs[1];
  NDArray* keys = inputs[2];
  if (queries == nullptr || values == nullptr || keys == nullptr) {
    return fail("is missing q/k/v");
  }
  for (NDArray* operand : {queries, values, keys}) {
    if (vulkanDtypeBit(operand->dataType()) != VULKAN_DTYPE_FLOAT) {
      return fail("q/k/v must be IEEE float (" + describeOperand(operand) +
                  ")");
    }
  }
  const int rank = queries->rankOf();
  if (rank < 2 || rank > 4) {
    return fail("queries must be rank 2, 3 or 4 (" +
                describeOperand(queries) + ")");
  }
  form.rank = rank;
  const int seqAxis = rank == 2 ? 0 : 1;
  form.batch = rank == 2 ? 1 : queries->sizeAt(0);
  form.querySteps = queries->sizeAt(seqAxis);
  form.heads = rank == 4 ? queries->sizeAt(2) : 1;
  form.headDim = queries->sizeAt(rank - 1);
  form.windowSteps = keys->sizeAt(seqAxis);
  // Windows: the query rank, or (rank-4 queries) rank 3 [B, S, Hkv*D] that
  // the op auto-promotes; rank 2/3 values may have their own width Dv.
  sd::LongType windowHeads = -1;
  for (NDArray* window : {keys, values}) {
    const int wr = window->rankOf();
    sd::LongType wh = -1;
    if (rank == 4) {
      if (wr == 4 && window->sizeAt(3) == form.headDim) {
        wh = window->sizeAt(2);
      } else if (wr == 3 && form.headDim > 0 &&
                 window->sizeAt(2) % form.headDim == 0) {
        wh = window->sizeAt(2) / form.headDim;
      }
    } else if (wr == rank) {
      wh = (window == values || window->sizeAt(rank - 1) == form.headDim)
               ? 1
               : -1;
    }
    const bool batchMatches = rank == 2 || window->sizeAt(0) == form.batch;
    if (wh < 1 || !batchMatches ||
        window->sizeAt(seqAxis) != form.windowSteps ||
        (windowHeads > 0 && wh != windowHeads)) {
      return fail("key/value windows must be [B, S, Hkv, D] (or [B, S, "
                  "Hkv*D]) of the queries (queries " +
                  describeOperand(queries) + ", keys " +
                  describeOperand(keys) + ", values " +
                  describeOperand(values) + ")");
    }
    windowHeads = wh;
  }
  if (form.windowSteps < 1 || form.heads % windowHeads != 0) {
    return fail("requires a non-empty window and heads % kvHeads == 0");
  }
  form.valueDim = rank == 4 ? form.headDim : values->sizeAt(rank - 1);
  form.kvLength = form.windowSteps;

  // Inputs 5/6 of rank < 2 are dropped by the op; both valid = caches,
  // in place only with a non-empty cache_position.
  NDArray* in5 = at(5);
  NDArray* in6 = at(6);
  const bool in5Valid = in5 != nullptr && in5->rankOf() >= 2 && !in5->isEmpty();
  const bool in6Valid = in6 != nullptr && in6->rankOf() >= 2 && !in6->isEmpty();
  const bool caches = in5Valid && in6Valid;
  form.inPlace = caches && present(7) && at(7)->lengthOf() > 0;
  const int logicalRank = rank == 2 ? 3 : rank;
  if (form.inPlace) {
    NDArray* keyCache = in5;
    NDArray* valueCache = in6;
    const bool keyInt8 = keyCache->dataType() == sd::DataType::INT8;
    const bool valueInt8 = valueCache->dataType() == sd::DataType::INT8;
    form.quantised = keyInt8;
    if (keyInt8 != valueInt8) {
      return fail("key/value caches must both be INT8 or both float (" +
                  describeOperand(keyCache) + ", " +
                  describeOperand(valueCache) + ")");
    }
    if (keyCache->rankOf() != logicalRank ||
        valueCache->rankOf() != logicalRank) {
      return fail("caches must have the (lifted) query rank " +
                  std::to_string(logicalRank) + " (" +
                  describeOperand(keyCache) + ")");
    }
    const sd::LongType capacity = keyCache->sizeAt(1);
    const sd::LongType cacheHeads =
        logicalRank == 4 ? keyCache->sizeAt(2) : 1;
    if (capacity < 1 || valueCache->sizeAt(1) != capacity ||
        keyCache->sizeAt(0) != form.batch ||
        valueCache->sizeAt(0) != form.batch || cacheHeads != windowHeads ||
        (logicalRank == 4 && valueCache->sizeAt(2) != cacheHeads)) {
      return fail("caches must be [B, cap, Hkv, D] of the windows (keyCache " +
                  describeOperand(keyCache) + ", valueCache " +
                  describeOperand(valueCache) + ")");
    }
    if (form.valueDim != form.headDim) {
      return fail("in-place K/V windows must have the query feature width " +
                  std::to_string(form.headDim) + " (" +
                  describeOperand(values) + ")");
    }
    form.kvLength = capacity;
    const bool separateScales = present(9) || present(10);
    if (form.quantised) {
      if (rank != 4 || form.querySteps != 1 || form.windowSteps != 1 ||
          keys->rankOf() != 4 || values->rankOf() != 4) {
        return fail("INT8 caches support rank-4 single-token decode only "
                    "(the op's REQUIRE_TRUE)");
      }
      const sd::LongType rowWidth =
          separateScales ? form.headDim : form.headDim + 4;
      if (keyCache->sizeAt(3) != rowWidth ||
          valueCache->sizeAt(3) != rowWidth) {
        return fail("INT8 cache rows must be " + std::to_string(rowWidth) +
                    " wide (" + describeOperand(keyCache) + ")");
      }
      if (separateScales) {
        for (int s = 9; s <= 10; ++s) {
          if (!present(s) || at(s)->dataType() != sd::DataType::FLOAT32 ||
              at(s)->rankOf() != 3 || at(s)->sizeAt(0) != form.batch ||
              at(s)->sizeAt(1) != capacity ||
              at(s)->sizeAt(2) != cacheHeads) {
            return fail("separate INT8 scale caches must both be FLOAT32 "
                        "[B, cap, Hkv]");
          }
        }
      }
      form.separateScales = separateScales;
      if (outputs[0] != nullptr &&
          outputs[0]->dataType() != queries->dataType()) {
        return fail("INT8 path writes the query dtype");
      }
    } else {
      for (NDArray* cache : {keyCache, valueCache}) {
        if (vulkanDtypeBit(cache->dataType()) != VULKAN_DTYPE_FLOAT ||
            cache->sizeAt(logicalRank - 1) != form.headDim) {
          return fail("float caches must be IEEE float [.., D] (" +
                      describeOperand(cache) + ")");
        }
      }
      if (separateScales) {
        return fail("scale caches need INT8 caches");
      }
    }
  }

  // Additive bias: input 5 without a value cache when its shape is a bias
  // (FlashAttentionHelper::isAttentionBiasShape); the in-place call's
  // non-empty input 8 (any rank); else the prefill fallback - input 8 of
  // rank >= 2 whose key axis covers the window (its leading entries).
  NDArray* bias = nullptr;
  bool prefillBias = false;
  if (in5Valid && !in6Valid &&
      sd::FlashAttentionHelper::isAttentionBiasShape(
          in5, form.batch, rank == 4 ? form.heads : 1, form.querySteps,
          form.windowSteps)) {
    bias = in5;
    form.biasInput = 5;
  }
  if (form.inPlace && present(8)) {
    bias = at(8);
    form.biasInput = 8;
  }
  if (bias == nullptr && present(8) && at(8)->rankOf() >= 2 &&
      at(8)->sizeAt(at(8)->rankOf() - 1) >= form.kvLength) {
    bias = at(8);
    form.biasInput = 8;
    prefillBias = true;
  }
  if (bias != nullptr) {
    const int br = bias->rankOf();
    if (br > 4) {
      return fail("attention bias rank " + std::to_string(br) + " > 4 (" +
                  describeOperand(bias) + ")");
    }
    std::vector<sd::LongType> shape(bias->shapeOf(), bias->shapeOf() + br);
    if (prefillBias && shape[br - 1] > form.kvLength) {
      shape[br - 1] = form.kvLength;  // the op's key-prefix slice
    }
    // forward4D's directBiasReadable on the flipped shape.
    bool wider = false;
    std::vector<sd::LongType> readShape;
    if (!vulkanDpaV2BiasRead(shape, bias->lengthOf(), form.batch, form.heads,
                             form.querySteps, form.kvLength,
                             form.biasTransposed, wider, readShape)) {
      return fail("attention bias does not broadcast to [B, H, " +
                  std::to_string(form.querySteps) + ", " +
                  std::to_string(form.kvLength) + "] (" +
                  describeOperand(bias) + ")");
    }
  }

  // Dropout: T_ARG(1) = drop probability p in [0, 1]; B_ARG(1) = training.
  form.dropout = slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
  if (!(form.dropout >= 0.0 && form.dropout <= 1.0)) {
    return fail("dropout probability must be in [0, 1], got " +
                std::to_string(form.dropout));
  }
  const bool training = slot.args.numBArgs > 1 && slot.args.bArgs[1];
  form.applyDropout = training && form.dropout > 0.0;

  // Masks: empty or rank-0 placeholders are absent; a rank-2 call's rank-2
  // mask gains the unit batch axis.
  auto maskPresent = [&](int i) {
    return present(i) && at(i)->rankOf() != 0;
  };
  const bool queryMaskGiven = maskPresent(3);
  form.valueMask = maskPresent(4);
  form.masked = queryMaskGiven || form.valueMask || form.applyDropout;
  if (form.valueMask) {
    // keyMaskExclusionBias4D: 1 [k], 2 [b, k], 3 [b, q, k], 4 [b, h, q, k].
    std::vector<sd::LongType> shape;
    std::string detail;
    if (!vulkanDpaV2ValueMaskShape(at(4), rank, form.batch, form.heads,
                                   form.querySteps, form.kvLength,
                                   form.valueMaskLifted, shape, detail)) {
      return fail(detail);
    }
  }

  // Outputs: out[0] [B, Sq, H, D] / [B, Sq, Dv] / [Sq, Dv]; out[1..3]
  // probabilities / logits / keep mask of [B, H, Sq, kvLen] elements.
  NDArray* output = outputs[0];
  std::vector<sd::LongType> outShape;
  if (rank == 4) {
    outShape = {form.batch, form.querySteps, form.heads, form.headDim};
  } else if (rank == 3) {
    outShape = {form.batch, form.querySteps, form.valueDim};
  } else {
    outShape = {form.querySteps, form.valueDim};
  }
  if (output == nullptr ||
      vulkanDtypeBit(output->dataType()) != VULKAN_DTYPE_FLOAT ||
      output->rankOf() != rank ||
      !std::equal(outShape.begin(), outShape.end(), output->shapeOf())) {
    return fail("output must be an IEEE float array of shape [" +
                std::to_string(outShape[0]) + ", ...] matching the op (" +
                describeOperand(output) + ")");
  }
  const sd::LongType auxLength =
      form.batch * form.heads * form.querySteps * form.kvLength;
  bool* requested[4] = {nullptr, &form.scoresOut, &form.logitsOut,
                        &form.keepMaskOut};
  for (int o = 1; o < numOut; ++o) {
    NDArray* aux = outputs[o];
    if (aux == nullptr || aux->isEmpty()) continue;
    if (aux->lengthOf() != auxLength) {
      // forwardMasked REQUIREs the element count; the flash route leaves a
      // weights/logits array of another count alone (not requested). A keep
      // mask is written over [B, H, Sq, kvLen] elements by the lowering, so
      // one of another count is named here instead of written out of shape.
      if (form.masked || o == 3) {
        return fail("auxiliary output " + std::to_string(o) + " has " +
                    std::to_string(aux->lengthOf()) +
                    " elements, expected [B, H, Sq, kvLen] = " +
                    std::to_string(auxLength) + " (" + describeOperand(aux) +
                    ")");
      }
      continue;
    }
    if (vulkanDtypeBit(aux->dataType()) != VULKAN_DTYPE_FLOAT) {
      return fail("auxiliary output " + std::to_string(o) +
                  " must be IEEE float (" + describeOperand(aux) + ")");
    }
    *requested[o] = true;
  }

  // Query mask (forwardMasked step 4, scores only): trailing then leading
  // unit dims trimmed while more than two remain; [batch, seqQ] or [seqQ].
  if (queryMaskGiven && form.scoresOut) {
    NDArray* qm = at(3);
    std::vector<std::pair<sd::LongType, int>> dims;
    if (rank == 2 && qm->rankOf() == 2) dims.emplace_back(1, -1);
    for (int a = 0; a < qm->rankOf(); ++a) dims.emplace_back(qm->sizeAt(a), a);
    while (dims.size() > 2 && dims.back().first == 1) dims.pop_back();
    while (dims.size() > 2 && dims.front().first == 1) dims.erase(dims.begin());
    if (dims.size() > 2) {
      return fail("query mask must be [batch, seqQ], [seqQ] or a scalar (" +
                  describeOperand(qm) + ")");
    }
    std::pair<sd::LongType, int> batchDim{1, -1};
    std::pair<sd::LongType, int> stepDim{1, -1};
    if (dims.size() == 2) {
      batchDim = dims[0];
      stepDim = dims[1];
    } else if (dims.size() == 1) {
      stepDim = dims[0];
    }
    if ((batchDim.first != 1 && batchDim.first != form.batch) ||
        (stepDim.first != 1 && stepDim.first != form.querySteps)) {
      return fail("query mask does not broadcast to [batch " +
                  std::to_string(form.batch) + ", seqQ " +
                  std::to_string(form.querySteps) + "] (" +
                  describeOperand(qm) + ")");
    }
    form.queryMask = true;
    form.queryMaskBatchAxis = batchDim.second;
    form.queryMaskStepAxis = stepDim.second;
  }
  return true;
}

// Per-call operand roles of one fused dispatch: which inputs the kernel
// writes in place and whether it draws from the call's framework RNG.
// The catalog's static masks describe the op's possible roles; a call's
// actual roles depend on its operands (an attention call writes its KV
// caches only when a cache_position makes the write in place, and draws a
// dropout keep mask only when training with p > 0). Publishing an unchanged
// buffer as written costs a device-to-host sync on the replay hot path, and
// binding an RNG the kernel never reads would advance the framework state
// the CPU/CUDA op body leaves untouched, so both come from the call.
struct VulkanDispatchRoles {
  // writtenInputs[i] = input i is written in place. One entry per input:
  // grouped emitters (kv_scatter) take any number of inputs.
  std::vector<bool> writtenInputs;
  bool randomState = false;       // binds the call's RandomGenerator first
  sd::LongType randomSteps = 0;   // rewindH(steps) after the draw

  bool inputWritten(int index) const {
    return index >= 0 && static_cast<size_t>(index) < writtenInputs.size() &&
           writtenInputs[static_cast<size_t>(index)];
  }
};

static bool vulkanDispatchRoles(const VulkanKernelEmitterInfo& emitter,
                                const NativeSlot& slot, NDArray** inputs,
                                int numIn, NDArray** outputs, int numOut,
                                VulkanDispatchRoles& roles, std::string& why) {
  roles = VulkanDispatchRoles{};
  roles.writtenInputs.assign(static_cast<size_t>(numIn > 0 ? numIn : 0), false);
  if (emitter.recipe == VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE) {
    // The admission analysis decides both roles: the cache writes of
    // FlashAttentionHelper's kvInPlaceWrite*BSHD (caches 5/6, plus the
    // separate INT8 scale caches 9/10) happen only for an in-place call,
    // and forwardMasked draws its keep mask - B*H*Sq*kvLen positions from
    // the context generator, which it then advances by that count - only
    // under training dropout.
    VulkanDpaV2Form form;
    if (!analyzeDotProductAttentionV2(slot, inputs, numIn, outputs, numOut,
                                      form, why)) {
      return false;
    }
    if (form.inPlace) {
      // Admission proved inputs 5/6 (and 9/10 with separate scales) exist.
      roles.writtenInputs[5] = true;
      roles.writtenInputs[6] = true;
      if (form.separateScales) {
        roles.writtenInputs[9] = true;
        roles.writtenInputs[10] = true;
      }
    }
    roles.randomState = form.applyDropout;
    roles.randomSteps =
        form.batch * form.heads * form.querySteps * form.kvLength;
    return true;
  }
  if (emitter.recipe == VulkanKernelRecipe::KV_SCATTER_DYNAMIC) {
    // Mode 0 (checked scatter) writes every group's static (group position
    // 0); mode 1 (advance, one group) writes only the shared position (input
    // 2). The catalog mask names both possibilities.
    const bool advance = slot.args.numIArgs > 0 && slot.args.iArgs[0] == 1;
    for (int i = 0; i < numIn; ++i) {
      roles.writtenInputs[static_cast<size_t>(i)] =
          advance ? i == 2 : i % 3 == 0;
    }
    return true;
  }
  for (int i = 0; i < numIn; ++i) {
    roles.writtenInputs[static_cast<size_t>(i)] =
        vulkanInputIsWrittenInPlace(emitter, static_cast<unsigned>(i));
  }
  roles.randomState =
      hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_RANDOM_STATE);
  roles.randomSteps = numOut == 1 && outputs != nullptr && outputs[0] != nullptr
                          ? outputs[0]->lengthOf()
                          : 0;
  return true;
}

// 1 = planned, 0 = not a workgroup-per-row attention recipe, -1 = attention
// recipe whose operands are malformed or whose schedule cannot fit.
static int planAttentionSlot(const NativeSlot& slot, NDArray** inputs,
                             int numIn, NDArray** outputs, int numOut,
                             const VulkanDeviceCaps& caps,
                             VulkanAttentionSlotPlan& plan) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return 0;
  plan = VulkanAttentionSlotPlan{};
  auto present = [&](int i) {
    return inputs != nullptr && i < numIn && inputs[i] != nullptr;
  };
  auto forward = [&](int64_t units, int64_t qDim, int64_t vDim) {
    if (units < 1 || qDim < 1 || vDim < 1) return -1;
    plan.units = units;
    plan.queryDim = qDim;
    plan.valueDim = vDim;
    plan.blockSize = vulkanAttentionWorkgroupSize(caps, qDim, vDim);
    return plan.blockSize >= 1 ? 1 : -1;
  };
  switch (emitter->recipe) {
    case VulkanKernelRecipe::FLASH_ATTENTION:
    case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION:
    case VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION: {
      if (!present(0) || !present(2)) return -1;
      NDArray* q = inputs[0];
      const int r = q->rankOf();
      if (r != 3 && r != 4) return -1;
      return forward(q->sizeAt(0) * q->sizeAt(1) * (r == 4 ? q->sizeAt(2) : 1),
                     q->sizeAt(r - 1), inputs[2]->sizeAt(r - 1));
    }
    case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE: {
      // Malformed operands are reported by the admission case with the
      // analyzer's reason, not as a schedule that does not fit.
      VulkanDpaV2Form form;
      std::string why;
      if (!analyzeDotProductAttentionV2(slot, inputs, numIn, outputs, numOut,
                                        form, why)) {
        return 0;
      }
      return forward(form.batch * form.querySteps * form.heads, form.headDim,
                     form.valueDim);
    }
    case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION: {
      if (!present(0) || !present(2)) return -1;
      NDArray* q = inputs[0];
      const int r = q->rankOf();
      if (r != 3 && r != 4) return -1;
      return forward(q->sizeAt(0) * (r == 4 ? q->sizeAt(1) : 1) *
                         q->sizeAt(r - 1),
                     q->sizeAt(r - 2), inputs[2]->sizeAt(r - 2));
    }
    case VulkanKernelRecipe::ONNX_MULTI_HEAD_ATTENTION: {
      if (!present(0) || slot.args.numIArgs < 1 || slot.args.iArgs[0] < 1 ||
          inputs[0]->rankOf() != 3) {
        return -1;
      }
      const int64_t heads = slot.args.iArgs[0];
      const int64_t headDim = inputs[0]->sizeAt(2) / heads;
      return forward(inputs[0]->sizeAt(0) * inputs[0]->sizeAt(1) * heads,
                     headDim, headDim);
    }
    case VulkanKernelRecipe::FLASH_ATTENTION_BP:
    case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION_BP: {
      if (!present(0) || !present(1) || !present(2)) return -1;
      NDArray* q = inputs[0];
      const int r = q->rankOf();
      if ((r != 3 && r != 4) || inputs[1]->rankOf() != r) return -1;
      const int64_t heads = r == 4 ? q->sizeAt(2) : 1;
      const int64_t kvHeads = r == 4 ? inputs[1]->sizeAt(2) : 1;
      if (kvHeads < 1 || heads % kvHeads != 0) return -1;
      if (!planAttentionBackward(caps, q->sizeAt(r - 1),
                                 inputs[2]->sizeAt(r - 1),
                                 (heads / kvHeads) * q->sizeAt(1),
                                 inputs[1]->sizeAt(1), plan)) {
        return -1;
      }
      plan.units = q->sizeAt(0) * kvHeads;
      return plan.units >= 1 ? 1 : -1;
    }
    case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_BP: {
      if (!present(0) || !present(1) || !present(2)) return -1;
      NDArray* q = inputs[0];
      const int r = q->rankOf();
      if (r != 3 && r != 4) return -1;
      if (!planAttentionBackward(caps, q->sizeAt(r - 2),
                                 inputs[2]->sizeAt(r - 2), q->sizeAt(r - 1),
                                 inputs[1]->sizeAt(r - 1), plan)) {
        return -1;
      }
      plan.units = q->sizeAt(0) * (r == 4 ? q->sizeAt(1) : 1);
      return plan.units >= 1 ? 1 : -1;
    }
    case VulkanKernelRecipe::KV_CACHE_UPDATE: {
      if (outputs == nullptr || numOut != 2 || outputs[0] == nullptr ||
          outputs[1] == nullptr) {
        return -1;
      }
      const int64_t block = vulkanWorkgroupSize(
          caps, kVulkanAttentionPreferredWorkgroupSize,
          2 * kVulkanAttentionAccumulatorBytes);
      const int64_t length =
          std::max<int64_t>(outputs[0]->lengthOf(), outputs[1]->lengthOf());
      if (length < 1 || block < 1 ||
          vulkanAttentionScratchElements(1, 1, block) *
                  kVulkanAttentionAccumulatorBytes >
              vulkanAttentionSharedBudget(caps)) {
        return -1;
      }
      plan.blockSize = block;
      plan.units = (length + block - 1) / block;
      return 1;
    }
    default:
      return 0;
  }
}

// Indexing maps of a carrier whose StructuredComputeToSpirv case replaces the
// generic with its own gpu.launch (attention family, kv_cache_update,
// quantized_matmul): the iteration space is output 0's rank, operands of
// output 0's exact shape get the identity map, every other operand an
// all-zero placeholder of its own rank. All iterators are parallel.
static bool attentionCarrierMaps(NDArray** inputs, int numIn,
                                 NDArray** outputs, int numOut,
                                 std::vector<std::string>& maps,
                                 std::vector<std::string>& iterators) {
  if (outputs == nullptr || numOut < 1 || outputs[0] == nullptr) return false;
  NDArray* anchor = outputs[0];
  const int rank = anchor->rankOf();
  if (rank < 1 || rank > 6) return false;
  std::string dims;
  std::string domain = "affine_map<(";
  for (int d = 0; d < rank; ++d) {
    if (d != 0) {
      domain += ", ";
      dims += ", ";
    }
    domain += "d" + std::to_string(d);
    dims += "d" + std::to_string(d);
    iterators.push_back("\"parallel\"");
  }
  domain += ") -> (";
  auto mapFor = [&](NDArray* array, std::string& map) {
    if (array == nullptr) return false;
    if (array->isSameShape(anchor)) {
      map = domain + dims + ")>";
      return true;
    }
    const int r = array->rankOf();
    if (r < 0 || r > 6) return false;
    map = domain;
    for (int d = 0; d < r; ++d) map += d == 0 ? "0" : ", 0";
    map += ")>";
    return true;
  };
  for (int i = 0; i < numIn; ++i) {
    std::string map;
    if (inputs == nullptr || !mapFor(inputs[i], map)) return false;
    maps.push_back(map);
  }
  for (int o = 0; o < numOut; ++o) {
    std::string map;
    if (!mapFor(outputs[o], map)) return false;
    maps.push_back(map);
  }
  return true;
}

// Carrier attrs of a planned attention slot (read back by the lowerings).
static std::string attentionPlanAttrs(const VulkanAttentionSlotPlan& plan) {
  std::string out = ", nd4j.workgroup_size = " +
                    std::to_string(static_cast<long long>(plan.blockSize)) +
                    " : i64";
  if (plan.tileKeys > 0) {
    out += ", nd4j.attention_tile_keys = " +
           std::to_string(static_cast<long long>(plan.tileKeys)) + " : i64" +
           ", nd4j.attention_row_chunk = " +
           std::to_string(static_cast<long long>(plan.rowChunk)) + " : i64";
  }
  return out;
}

template <typename Policy>
static bool opIsRecordableTyped(const NativeSlot& slot,
                                NDArray** inputs, int numIn,
                                NDArray** outputs, int numOut,
                                const VulkanDeviceCaps& caps) {
  const bool zeroInputConstant = Policy::constant && numIn == 0;
  if (!hasValidArgumentStorage(slot) || numIn < 0 || numOut <= 0 ||
      (!zeroInputConstant && (numIn == 0 || inputs == nullptr)) ||
      outputs == nullptr) {
    return false;
  }

  // The MemRef ABI emitted below carries every logical dimension, stride, and
  // view offset. Device-only buffers are valid; allocation/synchronization is
  // owned by the recorder's binding lane and is checked there.
  const auto* contractEmitter =
      emitterForSlot(slot);
  auto isStructuralInput = [&](int index) {
    return contractEmitter != nullptr && index >= 0 &&
           vulkanInputIsStructuralIndex(
               *contractEmitter, static_cast<unsigned>(index));
  };
  // A zero-length (empty) operand is admitted like CUDA admits it: its kernel
  // loops run zero times over it, so recordOp() binds the recorder-owned
  // placeholder instead of a zero-byte DataBuffer.
  auto hasBoundStorage = [](NDArray* array) {
    if (array == nullptr) return false;
    if (array->lengthOf() == 0) return true;
    return array->dataBuffer() != nullptr &&
           array->dataBuffer()->getLenInBytes() > 0;
  };
  auto hasSupportedStorage = [&](NDArray* array) {
    if (!hasBoundStorage(array)) return false;
    std::string storageType;
    std::string accumulatorType;
    bool isUnsigned = false;
    return selectMlirScalarTypes(array->dataType(), caps, storageType,
                                 accumulatorType, isUnsigned);
  };
  for (int i = 0; i < numIn; ++i) {
    if (contractEmitter != nullptr && inputs[i] != nullptr &&
        (inputs[i]->isEmpty() ||
         hasVulkanOpTrait(*contractEmitter,
                          sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT)) &&
        vulkanInputIsAbsentPlaceholder(*contractEmitter,
                                       static_cast<unsigned>(i))) {
      // Either an absent optional input, or a metadata-only producer
      // (OP_TRAIT_SHAPE_ONLY_OUTPUT — e.g. shape_of/rank/size/size_at, whose
      // MLIR lowering only stores baked rank/shape constants and never loads
      // the input buffer; see VulkanOpLowerings.cpp). Either way, no storage
      // is read, but the placeholder's dtype still types the MemRef
      // argument, so it must be expressible.
      std::string storageType;
      std::string accumulatorType;
      bool isUnsigned = false;
      if (!selectMlirScalarTypes(inputs[i]->dataType(), caps, storageType,
                                 accumulatorType, isUnsigned)) {
        return rejectAdmission("absent placeholder input " +
                               std::to_string(i) + " has an unsupported dtype (" +
                               describeOperand(inputs[i]) + ")");
      }
      continue;
    }
    if (isStructuralInput(i)) {
      if (!hasBoundStorage(inputs[i])) {
        return rejectAdmission("structural input " + std::to_string(i) +
                               " has no bound storage (" +
                               describeOperand(inputs[i]) + ")");
      }
    } else if (!hasSupportedStorage(inputs[i])) {
      return rejectAdmission("input " + std::to_string(i) +
                             " has no bound storage of a supported dtype (" +
                             describeOperand(inputs[i]) + ")");
    }
  }
  for (int i = 0; i < numOut; ++i) {
    if (!hasSupportedStorage(outputs[i])) {
      return rejectAdmission("output " + std::to_string(i) +
                             " has no bound storage of a supported dtype (" +
                             describeOperand(outputs[i]) + ")");
    }
  }

  // ── Reusable static data-movement contracts ───────────────────────────────
  // Structural tensors stay in the descriptor ABI, but their values are never
  // read by the recorder or by the generated kernel. Canonical output metadata
  // and frozen IArgs completely determine every index equation below.
  if constexpr (Policy::contractMovement) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr) return false;
    const bool hasArgumentContract =
        emitter->argumentContract.alternativeCount != 0;
    if (hasArgumentContract) {
      if (!vulkanArgumentContractMatches(
              *emitter, numIn, numOut, slot.args.numTArgs,
              slot.args.numIArgs, slot.args.numBArgs, slot.args.numDArgs,
              slot.args.numSArgs) ||
          !argumentContractValuesMatch(*emitter, slot)) {
        return false;
      }
    } else if (slot.args.numTArgs != 0 || slot.args.numDArgs != 0 ||
               slot.args.numSArgs != 0) {
      return false;
    }
    auto sameShapeAndType = [](NDArray* source, NDArray* destination) {
      if (source == nullptr || destination == nullptr ||
          source->dataType() != destination->dataType() ||
          source->rankOf() != destination->rankOf()) {
        return false;
      }
      for (int d = 0; d < source->rankOf(); ++d) {
        if (source->sizeAt(d) != destination->sizeAt(d)) return false;
      }
      return true;
    };
    auto samePayloadType = [&](NDArray* array) {
      return array != nullptr && outputs[0] != nullptr &&
             array->dataType() == outputs[0]->dataType();
    };
    auto integerStructural = [](NDArray* array) {
      return array != nullptr && DataTypeUtils::isZ(array->dataType()) &&
             !DataTypeUtils::isB(array->dataType()) && array->rankOf() <= 1;
    };
    auto denseRawPayload = [](NDArray* array) {
      // Stride-based contiguity instead of ews(): ews() is deprecated, can be
      // stale for views, and reports 0 for DSP pre-allocated buffers whose
      // strides are in fact contiguous.
      if (array == nullptr || array->isView() || array->offset() != 0 ||
          !shape::strideDescendingCAscendingF(array->shapeInfo())) {
        return false;
      }
      const char order = array->ordering();
      return array->rankOf() == 0 || order == 'c' || order == 'f';
    };

    if (emitter->loweringContract == VulkanLoweringContract::LINEAR_COPY) {
      if (slot.args.numBArgs != 0) return false;

      if (usesStructuralShapeCopySchedule(*emitter)) {
        // The underlying op is a raw DataBuffer copy. Replay is legal only for
        // standalone dense payloads. Truncating copies are fully writing; an
        // output larger than its source would be partial.
        return slot.args.numIArgs == 0 && numIn == 2 && numOut == 1 &&
               samePayloadType(inputs[0]) && integerStructural(inputs[1]) &&
               denseRawPayload(inputs[0]) && denseRawPayload(outputs[0]) &&
               outputs[0]->lengthOf() <= inputs[0]->lengthOf();
      }

      if (usesReshapeCopySchedule(*emitter)) {
        if (numIn < 1 || numIn > 2 || numOut != 1 ||
            !samePayloadType(inputs[0])) {
          return false;
        }
        const ReshapeCopyOrder reshapeOrder = reshapeCopyOrder(slot);
        if (numIn == 2) {
          // The resolved output MemRef freezes the replay schedule. The shape
          // tensor remains a structural ABI operand and is never loaded by the
          // device kernel. reshape_no_copy carries only its order marker here.
          if (slot.args.numIArgs != reshapeOrder.markerCount ||
              !integerStructural(inputs[1]) ||
              inputs[1]->lengthOf() != outputs[0]->rankOf() ||
              (outputs[0]->rankOf() > 0 &&
               outputs[0]->ordering() != reshapeOrder.order)) {
            return false;
          }
        } else {
          const int argumentOffset = reshapeOrder.leadingMarker ? 1 : 0;
          const char logicalOrder = reshapeOrder.order;
          if (slot.args.numIArgs - reshapeOrder.markerCount !=
                  outputs[0]->rankOf() ||
              (outputs[0]->rankOf() > 0 &&
               outputs[0]->ordering() != logicalOrder)) {
            return false;
          }
          bool inferred = false;
          for (int d = 0; d < outputs[0]->rankOf(); ++d) {
            const sd::LongType requested =
                slot.args.iArgs[argumentOffset + d];
            if (requested == -1) {
              if (inferred) return false;
              inferred = true;
            } else if (requested == 0) {
              if (d >= inputs[0]->rankOf() ||
                  outputs[0]->sizeAt(d) != inputs[0]->sizeAt(d)) {
                return false;
              }
            } else if (requested <= 0 || outputs[0]->sizeAt(d) != requested) {
              return false;
            }
          }
        }
        return inputs[0]->lengthOf() == outputs[0]->lengthOf() ||
               inputs[0]->lengthOf() == 1;
      }

      if (emitter->argumentSchema == VulkanArgumentSchema::NONE) {
        if (slot.args.numIArgs != 0 ||
            !usesSameShapeCopySchedule(*emitter)) {
          return false;
        }
        if (usesTrailingPayloadCopySchedule(*emitter)) {
          return numIn >= 1 && numOut == 1 &&
                 sameShapeAndType(inputs[numIn - 1], outputs[0]);
        }
        if (numIn < 1 || numIn != numOut) return false;
        // A single copy between equal-length operands of different shapes
        // (legacy Assign of a rank-2 array into a rank-1 buffer, as reshape
        // of an 'f' array produces) pairs elements by their row-major logical
        // index, exactly as the legacy transform loop's getIndexOffset does.
        // The same-shape lowering delinearizes each side by its own shape.
        if (numIn == 1 && inputs[0] != nullptr && outputs[0] != nullptr &&
            inputs[0]->dataType() == outputs[0]->dataType() &&
            inputs[0]->lengthOf() == outputs[0]->lengthOf()) {
          return true;
        }
        for (int i = 0; i < numIn; ++i) {
          if (!sameShapeAndType(inputs[i], outputs[i])) return false;
        }
        return true;
      }

      if (numIn != 1 || numOut != 1 || !samePayloadType(inputs[0])) {
        return false;
      }
      if (emitter->argumentSchema == VulkanArgumentSchema::AXES_IARGS) {
        const int rank = inputs[0]->rankOf();
        std::vector<bool> removed(static_cast<size_t>(rank), false);
        if (slot.args.numIArgs == 0) {
          for (int d = 0; d < rank; ++d) {
            removed[static_cast<size_t>(d)] = inputs[0]->sizeAt(d) == 1;
          }
        } else {
          for (int i = 0; i < slot.args.numIArgs; ++i) {
            int64_t axis = -1;
            if (!normalizeAxis(slot.args.iArgs[i], rank, axis) ||
                removed[static_cast<size_t>(axis)] ||
                inputs[0]->sizeAt(static_cast<int>(axis)) != 1) {
              return false;
            }
            removed[static_cast<size_t>(axis)] = true;
          }
        }
        int expectedRank = 0;
        for (bool value : removed) expectedRank += value ? 0 : 1;
        if (outputs[0]->rankOf() != expectedRank) return false;
        int outputDimension = 0;
        for (int d = 0; d < rank; ++d) {
          if (!removed[static_cast<size_t>(d)] &&
              outputs[0]->sizeAt(outputDimension++) != inputs[0]->sizeAt(d)) {
            return false;
          }
        }
        return expectedRank == 0 ||
               inputs[0]->ordering() == outputs[0]->ordering();
      }
      if (emitter->argumentSchema == VulkanArgumentSchema::SINGLE_IARG) {
        if (slot.args.numIArgs != 1 ||
            outputs[0]->rankOf() != inputs[0]->rankOf() + 1) {
          return false;
        }
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf() + 1,
                           axis)) {
          return false;
        }
        int inputDimension = 0;
        for (int d = 0; d < outputs[0]->rankOf(); ++d) {
          const sd::LongType expected =
              d == axis ? 1 : inputs[0]->sizeAt(inputDimension++);
          if (outputs[0]->sizeAt(d) != expected) return false;
        }
        return inputs[0]->ordering() == outputs[0]->ordering();
      }
      return false;
    }

    if (usesLinearConcatSchedule(*emitter)) {
        if (numIn < 1 || numOut != 1 || slot.args.numIArgs != 1 ||
            slot.args.numBArgs != 0 || outputs[0]->rankOf() != 1) {
          return false;
        }
        const char order = static_cast<char>(slot.args.iArgs[0]);
        if (order != 'c' && order != 'f') return false;
        uint64_t length = 0;
        for (int i = 0; i < numIn; ++i) {
          if (!samePayloadType(inputs[i]) ||
              static_cast<uint64_t>(inputs[i]->lengthOf()) >
                  std::numeric_limits<uint64_t>::max() - length) {
            return false;
          }
          length += static_cast<uint64_t>(inputs[i]->lengthOf());
        }
        return length == static_cast<uint64_t>(outputs[0]->lengthOf());
      }

    if (usesOutputShapeBroadcastSchedule(*emitter)) {
        if (numIn != 2 || numOut != 1 || slot.args.numIArgs != 0 ||
            slot.args.numBArgs != 0 || !samePayloadType(inputs[0]) ||
            !integerStructural(inputs[1]) ||
            inputs[1]->lengthOf() != outputs[0]->rankOf() ||
            inputs[0]->rankOf() > outputs[0]->rankOf()) {
          return false;
        }
        for (int inputDimension = inputs[0]->rankOf() - 1,
                 outputDimension = outputs[0]->rankOf() - 1;
             inputDimension >= 0; --inputDimension, --outputDimension) {
          const sd::LongType inputSize = inputs[0]->sizeAt(inputDimension);
          const sd::LongType outputSize = outputs[0]->sizeAt(outputDimension);
          if (inputSize != 1 && inputSize != outputSize) return false;
        }
        return true;
      }

    if (usesAxisPartitionSchedule(*emitter)) {
        if (numIn != 2 || numOut < 1 || slot.args.numIArgs != 1 ||
            slot.args.numBArgs != 0 || !integerStructural(inputs[1]) ||
            inputs[1]->lengthOf() != numOut) {
          return false;
        }
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
          return false;
        }
        uint64_t partitioned = 0;
        for (int i = 0; i < numOut; ++i) {
          if (!samePayloadType(inputs[0]) || !samePayloadType(outputs[i]) ||
              outputs[i]->rankOf() != inputs[0]->rankOf()) {
            return false;
          }
          for (int d = 0; d < inputs[0]->rankOf(); ++d) {
            if (d != axis &&
                outputs[i]->sizeAt(d) != inputs[0]->sizeAt(d)) {
              return false;
            }
          }
          const sd::LongType size = outputs[i]->sizeAt(static_cast<int>(axis));
          if (size <= 0 ||
              static_cast<uint64_t>(size) >
                  std::numeric_limits<uint64_t>::max() - partitioned) {
            return false;
          }
          partitioned += static_cast<uint64_t>(size);
        }
        return partitioned ==
               static_cast<uint64_t>(inputs[0]->sizeAt(static_cast<int>(axis)));
      }

    return false;
  }

  // ── Batched rank-two matrix-list schedule ─────────────────────────────────
  if constexpr (Policy::batchedMatrixList) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr ||
        !usesBatchedMatrixListSchedule(*emitter) ||
        numIn < 4 || (numIn - 2) % 2 != 0 ||
        numOut != (numIn - 2) / 2 ||
        slot.args.numIArgs != 2 || slot.args.numTArgs != 0 ||
        !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    const bool transposeA = slot.args.iArgs[0] != 0;
    const bool transposeB = slot.args.iArgs[1] != 0;
    if ((slot.args.iArgs[0] != 0 && slot.args.iArgs[0] != 1) ||
        (slot.args.iArgs[1] != 0 && slot.args.iArgs[1] != 1) ||
        inputs[0]->rankOf() > 1 || inputs[1]->rankOf() > 1) {
      return false;
    }
    const int batch = numOut;
    if ((inputs[0]->lengthOf() != 1 && inputs[0]->lengthOf() != batch) ||
        (inputs[1]->lengthOf() != 1 && inputs[1]->lengthOf() != batch)) {
      return false;
    }
    NDArray* firstA = inputs[2];
    NDArray* firstB = inputs[2 + batch];
    if (firstA == nullptr || firstB == nullptr ||
        firstA->rankOf() != 2 || firstB->rankOf() != 2 ||
        !DataTypeUtils::isR(firstA->dataType()) ||
        firstB->dataType() != firstA->dataType()) {
      return false;
    }
    const sd::LongType m =
        transposeA ? firstA->sizeAt(1) : firstA->sizeAt(0);
    const sd::LongType k =
        transposeA ? firstA->sizeAt(0) : firstA->sizeAt(1);
    const sd::LongType kb =
        transposeB ? firstB->sizeAt(1) : firstB->sizeAt(0);
    const sd::LongType n =
        transposeB ? firstB->sizeAt(0) : firstB->sizeAt(1);
    if (m <= 0 || n <= 0 || k <= 0 || kb != k) return false;
    for (int b = 0; b < batch; ++b) {
      NDArray* a = inputs[2 + b];
      NDArray* matrixB = inputs[2 + batch + b];
      NDArray* output = outputs[b];
      if (a == nullptr || matrixB == nullptr || output == nullptr ||
          a->rankOf() != 2 || matrixB->rankOf() != 2 ||
          output->rankOf() != 2 ||
          a->dataType() != firstA->dataType() ||
          matrixB->dataType() != firstA->dataType() ||
          output->dataType() != firstA->dataType() ||
          (transposeA ? a->sizeAt(1) : a->sizeAt(0)) != m ||
          (transposeA ? a->sizeAt(0) : a->sizeAt(1)) != k ||
          (transposeB ? matrixB->sizeAt(1) : matrixB->sizeAt(0)) != k ||
          (transposeB ? matrixB->sizeAt(0) : matrixB->sizeAt(1)) != n ||
          output->sizeAt(0) != m || output->sizeAt(1) != n) {
        return false;
      }
    }
    return true;
  }

  // ── Descriptor-driven indexed TAD movement ────────────────────────────────
  if constexpr (Policy::indexedTadMovement) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || !usesIndexedTadMovementSchedule(*emitter) ||
        !vulkanArgumentContractMatches(
            *emitter, numIn, numOut, slot.args.numTArgs,
            slot.args.numIArgs, slot.args.numBArgs, slot.args.numDArgs,
            slot.args.numSArgs) ||
        !hasNoBoolDtypeOrStringArgs(slot) || slot.args.numTArgs != 0) {
      return false;
    }

    auto selectStorage = [&](NDArray* array, std::string& storage,
                             bool& isUnsigned) {
      std::string accumulator;
      return array != nullptr &&
             selectMlirScalarTypes(array->dataType(), caps, storage,
                                   accumulator, isUnsigned);
    };

    // legacy_shuffle is GENERAL_STAGES (GENERAL_SHUFFLE, VulkanGeneralPlanner::
    // buildShuffle); only the indexed-TAD gather remains on this schedule.
    switch (emitter->recipe) {
      case VulkanKernelRecipe::PULL_INDEXED_TADS: {
        if (numIn != 2 || numOut != 1 || slot.args.numIArgs != 2) {
          return false;
        }
        NDArray* source = inputs[0];
        NDArray* indexes = inputs[1];
        NDArray* destination = outputs[0];
        const auto count = slot.args.iArgs[0];
        const auto dimension = slot.args.iArgs[1];
        std::string sourceStorage;
        std::string indexStorage;
        std::string destinationStorage;
        bool sourceUnsigned = false;
        bool indexUnsigned = false;
        bool destinationUnsigned = false;
        if (source == nullptr || indexes == nullptr || destination == nullptr ||
            source->rankOf() < 1 || source->rankOf() > 2 ||
            // The lowering clamps each id into [0, source.dim(item) - 1], so
            // an empty source has no TAD to clamp to.
            source->isEmpty() || source->lengthOf() < 1 ||
            destination->rankOf() != source->rankOf() ||
            source->dataType() != destination->dataType() ||
            count <= 0 || indexes->lengthOf() < count ||
            dimension < 0 || dimension >= source->rankOf() ||
            !selectStorage(source, sourceStorage, sourceUnsigned) ||
            !selectStorage(indexes, indexStorage, indexUnsigned) ||
            !selectStorage(destination, destinationStorage,
                           destinationUnsigned) ||
            sourceStorage != destinationStorage ||
            sourceUnsigned != destinationUnsigned ||
            indexStorage != "i64" || indexUnsigned) {
          return false;
        }
        if (source->rankOf() == 1) {
          return dimension == 0 && destination->lengthOf() == count;
        }
        if (dimension == 1) {
          return destination->sizeAt(0) == count &&
                 destination->sizeAt(1) == source->sizeAt(1);
        }
        return dimension == 0 &&
               destination->sizeAt(0) == source->sizeAt(0) &&
               destination->sizeAt(1) == count;
      }
      default:
        return false;
    }
  }

  // ── matmul / mmul: exact untransposed A*B subset ──────────────────────────
  if constexpr (Policy::matmul) {
    if (numIn != 2 || numOut != 1 || !hasNoBoolDtypeOrStringArgs(slot)) return false;
    // The full matmul contract (ops/declarable/generic/blas/matmul.cpp):
    // transX/transY/transZ, alpha/beta, rank-1 vector forms, same-rank
    // batches and ONNX broadcast on either side. SERIAL_FMA (IArg 3 == 1)
    // has no native recipe on Vulkan builds, exactly like the CPU op there.
    VulkanMatmulContract contract;
    std::string contractWhy;
    if (!vulkanMatmulContract(slot, inputs[0], inputs[1], outputs[0], contract,
                              contractWhy)) {
      return rejectAdmission("matmul: " + contractWhy);
    }

    // dtype: either all three operands share one exact dtype, or exactly one
    // of inputs[0]/inputs[1] is a strictly narrower floating type than the
    // other, with outputs[0] matching whichever input is wider. This covers
    // both documented mixed-precision directions: the nd4j.optimizer.weightDtype
    // fp16-weight pre-cast path (wide activation x narrow weight -> wide
    // output), and the symmetric VLM pattern of a narrow (e.g. half-precision
    // embedding/gather) activation multiplied by a full-precision weight
    // (narrow activation x wide weight -> wide output). CPU/CUDA matmul
    // already accept both via dtype promotion (dtypeZ = max(dtypeX, dtypeY));
    // Vulkan must honor the same contract rather than reject a supported
    // production shape.
    const bool exactDtype =
        inputs[1]->dataType() == inputs[0]->dataType() &&
        outputs[0]->dataType() == inputs[0]->dataType();
    bool mixedPrecisionDtype = false;
    if (!exactDtype) {
      const bool aIsFloat = isFrameworkFloatSelectorType(inputs[0]->dataType());
      const bool bIsFloat = isFrameworkFloatSelectorType(inputs[1]->dataType());
      const size_t aWidth = DataTypeUtils::sizeOfElement(inputs[0]->dataType());
      const size_t bWidth = DataTypeUtils::sizeOfElement(inputs[1]->dataType());
      if (aIsFloat && bIsFloat && aWidth != bWidth) {
        const sd::DataType wideDtype =
            aWidth > bWidth ? inputs[0]->dataType() : inputs[1]->dataType();
        mixedPrecisionDtype = outputs[0]->dataType() == wideDtype;
      }
    }
    if (!exactDtype && !mixedPrecisionDtype) return false;

    // Every matmul lowers through the block GEMV / tiled GEMM, which
    // accumulates in a floating-point nd4j.accumulator_type (f32 for
    // f16/bf16/f32 storage, f64 for double; getComputeTypeContract).
    if (!isFrameworkFloatSelectorType(inputs[0]->dataType()) ||
        !isFrameworkFloatSelectorType(inputs[1]->dataType()) ||
        !isFrameworkFloatSelectorType(outputs[0]->dataType())) {
      return rejectAdmission("matmul: block GEMV/GEMM needs floating operands");
    }
    // Invocations read A/B while others write C; beta != 0 also reads C.
    std::string overlapDetail;
    if (!trainingOutputsDisjoint(inputs, numIn, outputs, numOut,
                                 overlapDetail)) {
      return rejectAdmission("matmul " + overlapDetail);
    }
    VulkanMatmulCarrierPlan plan;
    if (planSlotMatmul(slot, inputs, numIn, outputs, numOut, caps, plan) != 1) {
      return rejectAdmission(
          "matmul: no block GEMV/GEMM schedule fits this device's limits");
    }
    return true;
  }

  // ── rms_norm: the llm_ops.cpp contract (rank >= 1, last axis) ─────────────
  if constexpr (Policy::rmsNorm) {
    if ((numIn != 1 && numIn != 2) || numOut != 1 ||
        slot.args.numIArgs != 0 || slot.args.numTArgs > 1 ||
        !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    const int rank = inputs[0]->rankOf();
    if (rank < 1 || !sameShapeAndType(inputs[0], outputs[0])) {
      return false;
    }
    if (numIn == 2 &&
        (inputs[1]->rankOf() != 1 ||
         inputs[1]->sizeAt(0) != inputs[0]->sizeAt(rank - 1))) {
      return false;
    }
    const double epsilon =
        slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0e-5;
    return std::isfinite(epsilon) && epsilon >= 0.0;
  }

  // skip_rms_norm has a different operand/argument contract and is handled by
  // its dedicated fused policy below.

  // ── fused_rope: cached, full-head pairs (CUDA standard/NeoX/GPT-J) ────────
  if constexpr (Policy::rope) {
    if (numIn != 3 || numOut != 1 || slot.args.numIArgs > 3 ||
        slot.args.numTArgs > 2 || !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    const sd::LongType ropeType =
        slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 0;
    const sd::LongType positionOffset =
        slot.args.numIArgs > 1 ? slot.args.iArgs[1] : 0;
    const sd::LongType rotaryDims =
        slot.args.numIArgs > 2 ? slot.args.iArgs[2] : 0;
    const double frequencyBase =
        slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 10000.0;
    const double frequencyScale =
        slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 1.0;

    if (ropeType < 0 || ropeType > 2 || positionOffset != 0 ||
        frequencyBase != 10000.0 || frequencyScale != 1.0 ||
        inputs[0]->rankOf() != 4 || outputs[0]->rankOf() != 4 ||
        !sameShapeAndType(inputs[0], outputs[0])) {
      return false;
    }
    const sd::LongType sequence = inputs[0]->sizeAt(1);
    const sd::LongType headSize = inputs[0]->sizeAt(3);
    if (headSize <= 0 || headSize % 2 != 0 ||
        (rotaryDims != 0 && rotaryDims != headSize)) {
      return false;
    }
    for (int i = 1; i <= 2; ++i) {
      std::string tableStorage, tableAccumulator;
      if (inputs[1]->dataType() != inputs[2]->dataType() ||
          !selectMlirFloatTypes(inputs[i]->dataType(), caps,
                               tableStorage, tableAccumulator) ||
          (tableAccumulator == "f64" &&
           inputs[0]->dataType() != sd::DataType::DOUBLE) ||
          inputs[i]->rankOf() != 2 ||
          inputs[i]->sizeAt(0) != sequence ||
          inputs[i]->sizeAt(1) != headSize / 2) {
        return false;
      }
    }
    return true;
  }

  // ── Structured compute kernels ────────────────────────────────────────────────────
  // These share a trait-selected schedule; the recipe only chooses emitted
  // arithmetic/indexing. No normalized/GEMM intermediate is materialized on
  // the host or in an extra buffer, and each lowering is one compute pipeline.
  if constexpr (Policy::structuredCompute) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr) return false;
    const bool hasEpsilonParameter = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER);
    const bool indexedBinary = usesBroadcastBinarySchedule(*emitter);
    if (emitter->argumentContract.alternativeCount == 0 ||
        !vulkanArgumentContractMatches(
            *emitter, numIn, numOut, slot.args.numTArgs,
            slot.args.numIArgs, slot.args.numBArgs, slot.args.numDArgs,
            slot.args.numSArgs) ||
        !argumentContractValuesMatch(*emitter, slot)) {
      return false;
    }

    const double epsilon =
        slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0e-5;
    if (hasEpsilonParameter &&
        (!std::isfinite(epsilon) || epsilon <= 0.0)) {
      return false;
    }

    for (int i = 0; i < numOut; ++i) {
      if (outputs[i] == nullptr ||
          (!indexedBinary &&
           outputs[i]->dataType() != inputs[0]->dataType())) {
        return false;
      }
    }

    // RMS_NORM_LINEAR / FUSED_GEMM_SWIGLU / FUSED_RMS_NORM_SWIGLU lower to the
    // block GEMV / tiled GEMM: the device's limits must admit a schedule, and
    // no output may alias an operand other invocations are still reading.
    {
      VulkanMatmulCarrierPlan matmulPlan;
      const int planned = planSlotMatmul(slot, inputs, numIn, outputs, numOut,
                                         caps, matmulPlan);
      if (planned < 0) return false;
      if (planned > 0) {
        std::string overlapDetail;
        if (!trainingOutputsDisjoint(inputs, numIn, outputs, numOut,
                                     overlapDetail)) {
          return false;
        }
      }
    }
    // Workgroup-per-row attention kernels: the device must admit a schedule
    // (workgroup size, workgroup memory for the staged rows and tiles).
    {
      VulkanAttentionSlotPlan attentionPlan;
      const int planned = planAttentionSlot(slot, inputs, numIn, outputs,
                                            numOut, caps, attentionPlan);
      if (planned < 0) {
        return rejectAdmission(
            "attention schedule does not fit this device (workgroup memory " +
            std::to_string(vulkanAttentionSharedBudget(caps)) + " bytes)");
      }
    }

    switch (emitter->recipe) {
      case VulkanKernelRecipe::TRIANGULAR_SOLVE: {
        if (numIn != 2 || numOut != 1 || inputs[0] == nullptr ||
            inputs[1] == nullptr || outputs[0] == nullptr ||
            inputs[0]->rankOf() < 2 ||
            inputs[1]->rankOf() != inputs[0]->rankOf() ||
            outputs[0]->rankOf() != inputs[1]->rankOf() ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            outputs[0]->dataType() != inputs[1]->dataType() ||
            inputs[0]->sizeAt(inputs[0]->rankOf() - 1) !=
                inputs[0]->sizeAt(inputs[0]->rankOf() - 2) ||
            inputs[1]->sizeAt(inputs[1]->rankOf() - 2) !=
                inputs[0]->sizeAt(inputs[0]->rankOf() - 2) ||
            !inputs[1]->isSameShape(outputs[0])) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        for (int d = 0; d < rank - 2; ++d) {
          if (inputs[0]->sizeAt(d) != inputs[1]->sizeAt(d)) return false;
        }
        return true;
      }
      case VulkanKernelRecipe::WINDOW_PARTITION: {
        if (numIn != 1 || numOut != 1 || inputs[0]->rankOf() != 4 ||
            outputs[0]->rankOf() != 4 ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            outputs[0]->dataType() != inputs[0]->dataType()) {
          return false;
        }
        const sd::LongType window = slot.args.iArgs[0];
        const sd::LongType batch = inputs[0]->sizeAt(0);
        const sd::LongType height = inputs[0]->sizeAt(1);
        const sd::LongType width = inputs[0]->sizeAt(2);
        const sd::LongType channels = inputs[0]->sizeAt(3);
        if (window <= 0 || batch <= 0 || height <= 0 || width <= 0 ||
            channels <= 0 || height % window != 0 || width % window != 0) {
          return false;
        }
        const uint64_t windows =
            static_cast<uint64_t>(batch) *
            static_cast<uint64_t>(height / window) *
            static_cast<uint64_t>(width / window);
        return windows <=
                   static_cast<uint64_t>(std::numeric_limits<sd::LongType>::max()) &&
               outputs[0]->sizeAt(0) == static_cast<sd::LongType>(windows) &&
               outputs[0]->sizeAt(1) == window &&
               outputs[0]->sizeAt(2) == window &&
               outputs[0]->sizeAt(3) == channels;
      }
      case VulkanKernelRecipe::WINDOW_UNPARTITION: {
        if (numIn != 1 || numOut != 1 || inputs[0]->rankOf() != 4 ||
            outputs[0]->rankOf() != 4 ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            outputs[0]->dataType() != inputs[0]->dataType()) {
          return false;
        }
        const sd::LongType window = slot.args.iArgs[0];
        const sd::LongType height = slot.args.iArgs[1];
        const sd::LongType width = slot.args.iArgs[2];
        if (window <= 0 || height <= 0 || width <= 0 ||
            height % window != 0 || width % window != 0 ||
            inputs[0]->sizeAt(1) != window ||
            inputs[0]->sizeAt(2) != window || inputs[0]->sizeAt(3) <= 0) {
          return false;
        }
        const sd::LongType windowsPerBatch =
            (height / window) * (width / window);
        const sd::LongType numWindows = inputs[0]->sizeAt(0);
        if (windowsPerBatch <= 0 || numWindows <= 0 ||
            numWindows % windowsPerBatch != 0) {
          return false;
        }
        const sd::LongType batch = numWindows / windowsPerBatch;
        return outputs[0]->sizeAt(0) == batch &&
               outputs[0]->sizeAt(1) == height &&
               outputs[0]->sizeAt(2) == width &&
               outputs[0]->sizeAt(3) == inputs[0]->sizeAt(3);
      }
      case VulkanKernelRecipe::BIAS_ADD: {
        if (numIn != 2 || numOut != 1 || inputs[0]->rankOf() < 1 ||
            inputs[1]->rankOf() != 1 ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            !DataTypeUtils::isR(outputs[0]->dataType()) ||
            outputs[0]->dataType() != inputs[1]->dataType() ||
            !inputs[0]->isSameShape(outputs[0])) {
          return false;
        }
        const bool inputSupported =
            DataTypeUtils::isR(inputs[0]->dataType()) ||
            inputs[0]->dataType() == DataType::INT32 ||
            inputs[0]->dataType() == DataType::UINT32;
        if (!inputSupported) return false;
        const bool nchw =
            slot.args.numBArgs == 1 && slot.args.bArgs[0];
        if (nchw && inputs[0]->rankOf() < 2) return false;
        const int channelAxis = nchw ? 1 : inputs[0]->rankOf() - 1;
        return inputs[1]->sizeAt(0) == inputs[0]->sizeAt(channelAxis);
      }
      case VulkanKernelRecipe::BATCH_NORM: {
        if (numOut != 1 || inputs[0]->rankOf() < 1 ||
            !sameShapeAndType(inputs[0], outputs[0]) ||
            slot.args.numIArgs > inputs[0]->rankOf() + 2) {
          return false;
        }
        const bool applyScale = slot.args.iArgs[0] != 0;
        const bool applyOffset = slot.args.iArgs[1] != 0;
        if (numIn != 3 + static_cast<int>(applyScale) +
                         static_cast<int>(applyOffset)) {
          return false;
        }
        for (int i = 1; i < numIn; ++i) {
          if (inputs[i]->dataType() != inputs[0]->dataType()) return false;
        }
        std::vector<int64_t> axes;
        std::set<int64_t> uniqueAxes;
        if (slot.args.numIArgs == 2) {
          axes.push_back(inputs[0]->rankOf() - 1);
        } else {
          for (int i = 2; i < slot.args.numIArgs; ++i) {
            int64_t axis = -1;
            if (!normalizeAxis(
                    slot.args.iArgs[i], inputs[0]->rankOf(), axis) ||
                !uniqueAxes.insert(axis).second) {
              return false;
            }
            axes.push_back(axis);
          }
        }
        std::vector<sd::LongType> expected;
        if (axes.size() == 1) {
          expected.push_back(inputs[0]->sizeAt(axes[0]));
        } else {
          expected.assign(static_cast<size_t>(inputs[0]->rankOf()), 1);
          for (int64_t axis : axes) {
            expected[static_cast<size_t>(axis)] = inputs[0]->sizeAt(axis);
          }
        }
        auto shapeMatches = [&](NDArray* array) {
          if (array == nullptr ||
              array->rankOf() != static_cast<int>(expected.size())) {
            return false;
          }
          for (int d = 0; d < array->rankOf(); ++d) {
            if (array->sizeAt(d) != expected[static_cast<size_t>(d)]) {
              return false;
            }
          }
          return true;
        };
        for (int i = 1; i < numIn; ++i) {
          if (!shapeMatches(inputs[i])) return false;
        }
        return true;
      }
      case VulkanKernelRecipe::RMS_NORM_BP: {
        // The optional gamma form also produces dGamma, a cross-row
        // reduction. Baseline Vulkan has no portable floating atomic-add, so
        // record only the exact gamma-free form until that device capability
        // is exposed by the backend.
        if (numIn != 2 || numOut != 1 || inputs[1] == nullptr ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            !inputs[0]->isSameShape(inputs[1]) ||
            !sameShapeAndType(inputs[0], outputs[0]) ||
            inputs[0]->rankOf() < 1 ||
            inputs[0]->sizeAt(inputs[0]->rankOf() - 1) <= 0) {
          return false;
        }
        return true;
      }
      case VulkanKernelRecipe::FUSED_LAYER_NORM_BP: {
        // The general rank-N form reduces dGamma across all leading rows and
        // needs floating atomic-add (or an intermediate reduction buffer).
        // Neither is a baseline Vulkan feature represented by our device
        // capabilities.  Rank one is a single row, so the emitted invocation
        // owns both outputs and is race-free.
        if (numIn != 3 || numOut != 2 || inputs[1] == nullptr ||
            inputs[2] == nullptr || outputs[1] == nullptr ||
            inputs[0]->rankOf() != 1 || inputs[1]->rankOf() != 1 ||
            inputs[2]->rankOf() != 1 || outputs[0]->rankOf() != 1 ||
            outputs[1]->rankOf() != 1 ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            !DataTypeUtils::isR(inputs[2]->dataType()) ||
            !inputs[0]->isSameShape(inputs[1]) ||
            !inputs[0]->isSameShape(inputs[2]) ||
            !sameShapeAndType(inputs[0], outputs[0]) ||
            !inputs[1]->isSameShape(outputs[1]) ||
            inputs[0]->lengthOf() <= 0) {
          return false;
        }
        return true;
      }
      case VulkanKernelRecipe::PRELU: {
        if (numIn != 2 || numOut != 1 || inputs[0]->rankOf() <= 1 ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            !DataTypeUtils::isR(outputs[0]->dataType()) ||
            !inputs[0]->isSameShape(outputs[0]) ||
            slot.args.numIArgs > inputs[0]->rankOf() - 1) {
          return false;
        }
        std::set<int64_t> sharedAxes;
        for (int i = 0; i < slot.args.numIArgs; ++i) {
          sd::LongType axis = slot.args.iArgs[i];
          if (axis <= 0) axis += inputs[0]->rankOf() - 1;
          if (axis < 1 || axis >= inputs[0]->rankOf()) return false;
          sharedAxes.insert(static_cast<int64_t>(axis));
        }
        uint64_t expectedAlphaLength = 1;
        for (int d = 1; d < inputs[0]->rankOf(); ++d) {
          if (sharedAxes.count(d) != 0) continue;
          const sd::LongType dimension = inputs[0]->sizeAt(d);
          if (dimension <= 0 ||
              expectedAlphaLength >
                  std::numeric_limits<uint64_t>::max() /
                      static_cast<uint64_t>(dimension)) {
            return false;
          }
          expectedAlphaLength *= static_cast<uint64_t>(dimension);
        }
        return expectedAlphaLength ==
               static_cast<uint64_t>(inputs[1]->lengthOf());
      }
      case VulkanKernelRecipe::VISION_EMBEDDING_MERGE: {
        if (numIn != 3 || numOut != 1 || inputs[0]->rankOf() != 3 ||
            inputs[1]->rankOf() != 3 || inputs[2]->rankOf() != 2 ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            (inputs[2]->dataType() != DataType::INT32 &&
             inputs[2]->dataType() != DataType::UINT32) ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        const sd::LongType batch = inputs[0]->sizeAt(0);
        const sd::LongType sequence = inputs[0]->sizeAt(1);
        const sd::LongType hidden = inputs[0]->sizeAt(2);
        const sd::LongType visionTokens = inputs[1]->sizeAt(1);
        return batch > 0 && sequence > 0 && hidden > 0 && visionTokens >= 0 &&
               inputs[1]->sizeAt(0) == batch &&
               inputs[1]->sizeAt(2) == hidden &&
               inputs[2]->sizeAt(0) == batch &&
               inputs[2]->sizeAt(1) == sequence;
      }
      case VulkanKernelRecipe::APPLY_ALIBI: {
        if (numIn != 1 || numOut != 1 || inputs[0]->rankOf() != 4 ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        const sd::LongType batch = inputs[0]->sizeAt(0);
        const sd::LongType heads = inputs[0]->sizeAt(1);
        const sd::LongType sequence = inputs[0]->sizeAt(2);
        const sd::LongType keySequence = inputs[0]->sizeAt(3);
        if (batch <= 0 || heads <= 0 || sequence <= 0 || keySequence <= 0) {
          return false;
        }
        return slot.args.numIArgs == 0 || slot.args.iArgs[0] == heads;
      }
      case VulkanKernelRecipe::ROPE:
      case VulkanKernelRecipe::ROPE_BP: {
        const bool backward =
            hasVulkanOpTrait(*emitter, sd::ops::OP_TRAIT_BACKWARD);
        const int payloadIndex = backward ? 1 : 0;
        NDArray* payload = inputs[payloadIndex];
        if (payload == nullptr ||
            (payload->rankOf() != 3 && payload->rankOf() != 4) ||
            (backward && !sameShapeAndType(inputs[0], payload)) ||
            !sameShapeAndType(payload, outputs[0])) {
          return false;
        }
        const sd::LongType batch = payload->sizeAt(0);
        const sd::LongType sequence = payload->sizeAt(1);
        const sd::LongType headDimension =
            payload->sizeAt(payload->rankOf() - 1);
        const sd::LongType requestedRotaryDimensions =
            slot.args.numIArgs > 2 ? slot.args.iArgs[2] : 0;
        const sd::LongType rotaryDimensions =
            requestedRotaryDimensions > 0 &&
                    requestedRotaryDimensions < headDimension
                ? requestedRotaryDimensions
                : headDimension;
        if (batch <= 0 || sequence <= 0 || headDimension <= 0 ||
            rotaryDimensions <= 0 ||
            (rotaryDimensions > 1 && rotaryDimensions % 2 != 0)) {
          return false;
        }
        return payload->rankOf() != 4 || payload->sizeAt(2) > 0;
      }
      case VulkanKernelRecipe::FLASH_ATTENTION:
      case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION:
      case VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION: {
        // sliding_window_attention's iArgs are (windowSize, numHeads,
        // numKvHeads); flash/GQA's are (numHeads, numKvHeads). The head
        // iArgs only describe rank-4 operands.
        const int headArg =
            emitter->recipe == VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION
                ? 1
                : 0;
        if (numIn != 3 || numOut != 1 ||
            (inputs[0]->rankOf() != 3 && inputs[0]->rankOf() != 4) ||
            inputs[1]->rankOf() != inputs[0]->rankOf() ||
            inputs[2]->rankOf() != inputs[0]->rankOf() ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        const sd::LongType batch = inputs[0]->sizeAt(0);
        const sd::LongType querySteps = inputs[0]->sizeAt(1);
        const sd::LongType keySteps = inputs[1]->sizeAt(1);
        const sd::LongType headDimension = inputs[0]->sizeAt(rank - 1);
        const sd::LongType queryHeads = rank == 4 ? inputs[0]->sizeAt(2) : 1;
        const sd::LongType keyValueHeads =
            rank == 4 ? inputs[1]->sizeAt(2) : 1;
        if (batch <= 0 || querySteps <= 0 || keySteps <= 0 ||
            headDimension <= 0 || queryHeads <= 0 || keyValueHeads <= 0 ||
            queryHeads % keyValueHeads != 0 ||
            inputs[1]->sizeAt(0) != batch ||
            inputs[2]->sizeAt(0) != batch ||
            inputs[2]->sizeAt(1) != keySteps ||
            inputs[1]->sizeAt(rank - 1) != headDimension ||
            inputs[2]->sizeAt(rank - 1) != headDimension ||
            (rank == 4 &&
             (inputs[2]->sizeAt(2) != keyValueHeads))) {
          return false;
        }
        if (rank == 4 && slot.args.numIArgs > headArg &&
            slot.args.iArgs[headArg] != queryHeads) {
          return false;
        }
        return rank != 4 || slot.args.numIArgs <= headArg + 1 ||
               slot.args.iArgs[headArg + 1] == keyValueHeads;
      }
      case VulkanKernelRecipe::FUSED_MROPE: {
        if (numIn != 4 || numOut != 1 ||
            !DataTypeUtils::isR(inputs[0]->dataType()) ||
            inputs[0]->rankOf() != 4 ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        const sd::LongType batch = inputs[0]->sizeAt(0);
        const sd::LongType sequence = inputs[0]->sizeAt(1);
        const sd::LongType headDimension = inputs[0]->sizeAt(3);
        const sd::LongType sectionT =
            slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 24;
        const sd::LongType sectionH =
            slot.args.numIArgs > 1 ? slot.args.iArgs[1] : 20;
        const sd::LongType sectionW =
            slot.args.numIArgs > 2 ? slot.args.iArgs[2] : 20;
        const sd::LongType interleaved =
            slot.args.numIArgs > 3 ? slot.args.iArgs[3] : 0;
        const double frequencyBase =
            slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 10000.0;
        if (batch <= 0 || sequence <= 0 || headDimension <= 0 ||
            headDimension % 2 != 0 || sectionT <= 0 || sectionH <= 0 ||
            sectionW <= 0 || sectionT % 2 != 0 || sectionH % 2 != 0 ||
            sectionW % 2 != 0 ||
            sectionT + sectionH + sectionW != headDimension ||
            (interleaved != 0 && interleaved != 1) ||
            !std::isfinite(frequencyBase) || frequencyBase <= 0.0) {
          return false;
        }
        const sd::DataType positionType = inputs[1]->dataType();
        if (!(DataTypeUtils::isR(positionType) ||
              positionType == DataType::INT32 ||
              positionType == DataType::UINT32)) {
          return false;
        }
        for (int i = 1; i < 4; ++i) {
          if (inputs[i]->dataType() != positionType ||
              inputs[i]->rankOf() != 2 ||
              inputs[i]->sizeAt(0) != batch ||
              inputs[i]->sizeAt(1) != sequence) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::SKIP_RMS_NORM: {
        if ((numIn != 3 && numIn != 4) ||
            (numOut != 1 && numOut != 2) ||
            inputs[0]->rankOf() != 2 ||
            !sameShapeAndType(inputs[0], inputs[1]) ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        if (numOut == 2 &&
            !sameShapeAndType(inputs[0], outputs[1])) {
          return false;
        }
        const sd::LongType hidden = inputs[0]->sizeAt(1);
        if (inputs[2]->rankOf() != 1 || inputs[2]->sizeAt(0) != hidden) {
          return false;
        }
        return numIn != 4 ||
               (inputs[3]->rankOf() == 1 &&
                inputs[3]->sizeAt(0) == hidden);
      }
      case VulkanKernelRecipe::RMS_NORM_LINEAR:
      case VulkanKernelRecipe::FUSED_GEMM_SWIGLU: {
        // CPU contract (llm_ops.cpp rms_norm_linear / fused_gemm_swiglu):
        // x[d0, .., H] of rank >= 2, rank-2 [H, P] weights, output
        // [d0, .., P]; the leading dims flatten into the GEMM's M.
        const bool linear =
            emitter->recipe == VulkanKernelRecipe::RMS_NORM_LINEAR;
        const int rank = inputs[0]->rankOf();
        if (numIn != 3 || numOut != 1 || rank < 2 ||
            outputs[0]->rankOf() != rank || inputs[2]->rankOf() != 2 ||
            inputs[1]->rankOf() != (linear ? 1 : 2)) {
          return false;
        }
        const sd::LongType hidden = inputs[0]->sizeAt(rank - 1);
        const sd::LongType projected = inputs[2]->sizeAt(1);
        for (int d = 0; d + 1 < rank; ++d) {
          if (outputs[0]->sizeAt(d) != inputs[0]->sizeAt(d)) return false;
        }
        if (inputs[1]->sizeAt(0) != hidden || inputs[2]->sizeAt(0) != hidden ||
            outputs[0]->sizeAt(rank - 1) != projected) {
          return false;
        }
        return linear || inputs[1]->sizeAt(1) == projected;
      }
      case VulkanKernelRecipe::FUSED_RMS_NORM_SWIGLU: {
        if (numIn != 4 || numOut != 1 || inputs[0]->rankOf() != 3 ||
            inputs[1]->rankOf() != 1 || inputs[2]->rankOf() != 2 ||
            inputs[3]->rankOf() != 2 || outputs[0]->rankOf() != 3) {
          return false;
        }
        const sd::LongType hidden = inputs[0]->sizeAt(2);
        const sd::LongType projected = inputs[2]->sizeAt(1);
        return inputs[1]->sizeAt(0) == hidden &&
               inputs[2]->sizeAt(0) == hidden &&
               inputs[3]->sizeAt(0) == hidden &&
               inputs[3]->sizeAt(1) == projected &&
               outputs[0]->sizeAt(0) == inputs[0]->sizeAt(0) &&
               outputs[0]->sizeAt(1) == inputs[0]->sizeAt(1) &&
               outputs[0]->sizeAt(2) == projected;
      }
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION: {
        const bool outputWeights = slot.args.iArgs[1] != 0;
        if ((slot.args.iArgs[0] != 0 && slot.args.iArgs[0] != 1) ||
            (slot.args.iArgs[1] != 0 && slot.args.iArgs[1] != 1) ||
            (numIn != 3 && numIn != 4) ||
            numOut != (outputWeights ? 2 : 1)) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        if ((rank != 3 && rank != 4) || inputs[1]->rankOf() != rank ||
            inputs[2]->rankOf() != rank || outputs[0]->rankOf() != rank) {
          return false;
        }
        for (int d = 0; d < rank - 2; ++d) {
          if (inputs[0]->sizeAt(d) != inputs[1]->sizeAt(d) ||
              inputs[0]->sizeAt(d) != inputs[2]->sizeAt(d) ||
              outputs[0]->sizeAt(d) != inputs[0]->sizeAt(d)) {
            return false;
          }
        }
        const sd::LongType queryFeatures = inputs[0]->sizeAt(rank - 2);
        const sd::LongType querySteps = inputs[0]->sizeAt(rank - 1);
        const sd::LongType keySteps = inputs[1]->sizeAt(rank - 1);
        const sd::LongType valueFeatures = inputs[2]->sizeAt(rank - 2);
        if (inputs[1]->sizeAt(rank - 2) != queryFeatures ||
            inputs[2]->sizeAt(rank - 1) != keySteps ||
            outputs[0]->sizeAt(rank - 2) != valueFeatures ||
            outputs[0]->sizeAt(rank - 1) != querySteps) {
          return false;
        }
        if (numIn == 4 &&
            (inputs[3]->rankOf() != 2 ||
             inputs[3]->sizeAt(0) != inputs[0]->sizeAt(0) ||
             inputs[3]->sizeAt(1) != keySteps)) {
          return false;
        }
        if (outputWeights) {
          if (outputs[1]->rankOf() != rank) return false;
          for (int d = 0; d < rank - 2; ++d) {
            if (outputs[1]->sizeAt(d) != inputs[0]->sizeAt(d)) return false;
          }
          if (outputs[1]->sizeAt(rank - 2) != keySteps ||
              outputs[1]->sizeAt(rank - 1) != querySteps) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE: {
        // dot_product_attention_v2 (dot_product_attention_v2.cpp), every
        // form the generic op declares - rank 2/3/4 queries, the promoted
        // [B, S, Hkv*D] windows, query/value masks, training dropout, the
        // input-5 or input-8 additive bias (ONNX-transposed or not), float
        // or INT8 in-place caches, caches without a position (ignored by the
        // op), and up to four outputs (output, probabilities, logits, keep
        // mask). analyzeDotProductAttentionV2 resolves the operands exactly
        // as the op and FlashAttentionHelper do and names the reason when a
        // form is malformed (the op itself would REQUIRE-fail on it).
        VulkanDpaV2Form form;
        std::string why;
        if (!analyzeDotProductAttentionV2(slot, inputs, numIn, outputs,
                                          numOut, form, why)) {
          return rejectAdmission(why);
        }
        return true;
      }
      case VulkanKernelRecipe::FLASH_ATTENTION_BP:
      case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION_BP: {
        // flash_attention_bp / grouped_query_attention_bp
        // (llm_ops.cpp -> FlashAttentionHelper::backward3D/4D): inputs
        // (q, k, v, dO[, out, lse]); the helper recomputes P from q/k, so the
        // optional forward output / LSE are bound but never read. Outputs
        // dQ/dK/dV take the q/k/v shapes. Rank 4 is [B, S, H, D] with
        // H % Hkv == 0 and Dv == D (backward4D's kv reshape); rank 3 is
        // [B, S, D] with any Dv. The head iArgs do not enter the backward.
        if (numIn < 4 || numIn > 6 || numOut != 3) {
          return rejectAdmission(
              "attention backward needs 4..6 inputs and 3 outputs");
        }
        auto* q = inputs[0];
        auto* k = inputs[1];
        auto* v = inputs[2];
        auto* dO = inputs[3];
        const int rank = q->rankOf();
        if ((rank != 3 && rank != 4) || k->rankOf() != rank ||
            v->rankOf() != rank || dO->rankOf() != rank) {
          return rejectAdmission(
              "attention backward operands must all be rank 3 or rank 4 (" +
              describeOperand(q) + ")");
        }
        const sd::LongType batch = q->sizeAt(0);
        const sd::LongType querySteps = q->sizeAt(1);
        const sd::LongType keySteps = k->sizeAt(1);
        const sd::LongType headDim = q->sizeAt(rank - 1);
        const sd::LongType valueDim = v->sizeAt(rank - 1);
        const sd::LongType heads = rank == 4 ? q->sizeAt(2) : 1;
        const sd::LongType kvHeads = rank == 4 ? k->sizeAt(2) : 1;
        bool ok = batch > 0 && querySteps > 0 && keySteps > 0 &&
                  headDim > 0 && valueDim > 0 && kvHeads > 0 &&
                  heads % kvHeads == 0 && k->sizeAt(0) == batch &&
                  v->sizeAt(0) == batch && v->sizeAt(1) == keySteps &&
                  k->sizeAt(rank - 1) == headDim &&
                  dO->sizeAt(0) == batch && dO->sizeAt(1) == querySteps &&
                  dO->sizeAt(rank - 1) == valueDim;
        if (rank == 4) {
          ok = ok && valueDim == headDim && v->sizeAt(2) == kvHeads &&
               dO->sizeAt(2) == heads;
        }
        ok = ok && outputs[0]->isSameShape(q) && outputs[1]->isSameShape(k) &&
             outputs[2]->isSameShape(v);
        if (!ok) {
          return rejectAdmission(
              "attention backward shapes do not match FlashAttentionHelper::"
              "backward (q " + describeOperand(q) + ", k " +
              describeOperand(k) + ", v " + describeOperand(v) + ", dO " +
              describeOperand(dO) + ")");
        }
        return true;
      }
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_BP: {
        // dot_product_attention_bp (dot_product_attention.cpp): q
        // [B, (H,) F, Tq], k [B, (H,) F, Tk], v [B, (H,) Fv, Tk], eps
        // [B, (H,) Fv, Tq], optional mask [B, Tk]; iArg0 = normalization.
        // Outputs dQ/dK/dV take the q/k/v shapes.
        if ((numIn != 4 && numIn != 5) || numOut != 3 ||
            slot.args.numIArgs < 1) {
          return rejectAdmission(
              "dot_product_attention_bp needs 4..5 inputs, 3 outputs and the "
              "normalization iArg");
        }
        auto* q = inputs[0];
        auto* k = inputs[1];
        auto* v = inputs[2];
        auto* eps = inputs[3];
        const int rank = q->rankOf();
        bool ok = (rank == 3 || rank == 4) && k->rankOf() == rank &&
                  v->rankOf() == rank && eps->rankOf() == rank;
        for (int d = 0; ok && d < rank - 2; ++d) {
          ok = k->sizeAt(d) == q->sizeAt(d) && v->sizeAt(d) == q->sizeAt(d) &&
               eps->sizeAt(d) == q->sizeAt(d);
        }
        if (ok) {
          const sd::LongType features = q->sizeAt(rank - 2);
          const sd::LongType querySteps = q->sizeAt(rank - 1);
          const sd::LongType keySteps = k->sizeAt(rank - 1);
          const sd::LongType valueFeatures = v->sizeAt(rank - 2);
          ok = features > 0 && querySteps > 0 && keySteps > 0 &&
               valueFeatures > 0 && k->sizeAt(rank - 2) == features &&
               v->sizeAt(rank - 1) == keySteps &&
               eps->sizeAt(rank - 2) == valueFeatures &&
               eps->sizeAt(rank - 1) == querySteps;
          if (ok && numIn == 5 && inputs[4] != nullptr &&
              !inputs[4]->isEmpty()) {
            ok = inputs[4]->rankOf() == 2 &&
                 inputs[4]->sizeAt(0) == q->sizeAt(0) &&
                 inputs[4]->sizeAt(1) == keySteps;
          }
        }
        ok = ok && outputs[0]->isSameShape(q) && outputs[1]->isSameShape(k) &&
             outputs[2]->isSameShape(v);
        if (!ok) {
          return rejectAdmission(
              "dot_product_attention_bp shapes do not match the op (q " +
              describeOperand(q) + ", k " + describeOperand(k) + ", v " +
              describeOperand(v) + ", eps " + describeOperand(eps) + ")");
        }
        return true;
      }
      case VulkanKernelRecipe::QUANTIZED_MATMUL: {
        // quantized_matmul (llm_ops.cpp): MmulHelper::mmul(a, b, c) over
        // [M, K] x [K, N] -> [M, N]; a/b may be any float or integer dtype
        // (converted loads), c is float.
        auto* a = inputs[0];
        auto* b = inputs[1];
        if (numIn != 2 || numOut != 1 || a->rankOf() != 2 ||
            b->rankOf() != 2 || outputs[0]->rankOf() != 2 ||
            a->sizeAt(1) != b->sizeAt(0) ||
            outputs[0]->sizeAt(0) != a->sizeAt(0) ||
            outputs[0]->sizeAt(1) != b->sizeAt(1) || a->sizeAt(0) < 1 ||
            a->sizeAt(1) < 1 || b->sizeAt(1) < 1) {
          return rejectAdmission(
              "quantized_matmul needs [M, K] x [K, N] -> [M, N] (a " +
              describeOperand(a) + ", b " + describeOperand(b) + ", c " +
              describeOperand(outputs[0]) + ")");
        }
        return true;
      }
      case VulkanKernelRecipe::KV_CACHE_UPDATE: {
        // kv_cache_update (llm_ops.cpp): outputs = caches with
        // new[b, s, h, :] memcpy'd to row startPos + s. The memcpy needs the
        // new rows in the cache dtype, and the op's rank-3 head/dim
        // derivation (numHeads = sizeAt(2) = headDim) only describes rank 4.
        if (numIn != 4 || numOut != 2) {
          return rejectAdmission(
              "kv_cache_update needs 4 inputs and 2 outputs");
        }
        const sd::LongType startPos =
            slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 0;
        const sd::LongType newSteps = inputs[2]->sizeAt(1);
        for (int c = 0; c < 2; ++c) {
          auto* cache = inputs[c];
          auto* fresh = inputs[2 + c];
          auto* out = outputs[c];
          const bool ok =
              cache->rankOf() == 4 && fresh->rankOf() == 4 &&
              out->isSameShape(cache) &&
              out->dataType() == cache->dataType() &&
              fresh->dataType() == cache->dataType() &&
              fresh->sizeAt(0) == cache->sizeAt(0) &&
              fresh->sizeAt(1) == newSteps &&
              fresh->sizeAt(2) == cache->sizeAt(2) &&
              fresh->sizeAt(3) == cache->sizeAt(3) && newSteps >= 1 &&
              startPos >= 0 && startPos + newSteps <= cache->sizeAt(1);
          if (!ok) {
            return rejectAdmission(
                "kv_cache_update operand " + std::to_string(c) +
                " must be rank-4 [B, cap, H, D] with same-dtype new rows "
                "[B, S, H, D] inside the capacity at startPos " +
                std::to_string(startPos) + " (cache " +
                describeOperand(cache) + ", new " + describeOperand(fresh) +
                ")");
          }
        }
        return true;
      }
      case VulkanKernelRecipe::KV_SCATTER: {
        // kv_scatter (ops/declarable/generic/nn/kv_scatter.cpp), rank-4
        // [batch, heads, seq, dim] operands sharing one float dtype:
        //   2 inputs (static, present): out[0][b, h, pos, :] =
        //     present[b, h, presentSeq - 1, :] (out[0] is the framework's
        //     view of input 0, so this is the in-place cache update);
        //   2k inputs, k >= 2, interleaved (static_i, present_i): each
        //     static_i[b, h, pos, :] = present_i[b, h, presentSeq_i - 1, :]
        //     in place; out[0] aliases static_0 and is not written.
        // pos is the single IArg. The op's single-pair body rejects an
        // out-of-range position; the batched CPU helper would write outside
        // the cache, so both modes are rejected here instead.
        if (numOut != 1 || numIn < 2 || numIn % 2 != 0 ||
            slot.args.numIArgs != 1) {
          return rejectAdmission(
              "kv_scatter needs an even input count >= 2, one output and "
              "one IArg (got " + std::to_string(numIn) + " inputs, " +
              std::to_string(numOut) + " outputs, " +
              std::to_string(slot.args.numIArgs) + " IArgs)");
        }
        const sd::LongType cachePosition = slot.args.iArgs[0];
        const bool singlePair = numIn == 2;
        for (int pair = 0; pair < numIn / 2; ++pair) {
          NDArray* destination = singlePair ? outputs[0] : inputs[2 * pair];
          NDArray* present = inputs[2 * pair + 1];
          if (destination == nullptr || present == nullptr ||
              destination->rankOf() != 4 || present->rankOf() != 4) {
            return rejectAdmission("kv_scatter pair " +
                                   std::to_string(pair) +
                                   " operands must be rank 4");
          }
          if (destination->dataType() != inputs[0]->dataType() ||
              present->dataType() != inputs[0]->dataType()) {
            return rejectAdmission(
                "kv_scatter pair " + std::to_string(pair) +
                " must share one dtype (" + describeOperand(destination) +
                ", " + describeOperand(present) + ")");
          }
          if (present->sizeAt(0) != destination->sizeAt(0) ||
              present->sizeAt(1) != destination->sizeAt(1) ||
              present->sizeAt(3) != destination->sizeAt(3) ||
              present->sizeAt(2) < 1) {
            return rejectAdmission(
                "kv_scatter pair " + std::to_string(pair) +
                " batch/heads/dim mismatch (" + describeOperand(destination) +
                ", " + describeOperand(present) + ")");
          }
          if (cachePosition < 0 || cachePosition >= destination->sizeAt(2)) {
            return rejectAdmission(
                "kv_scatter cache position " + std::to_string(cachePosition) +
                " is outside pair " + std::to_string(pair) + "'s capacity " +
                std::to_string(destination->sizeAt(2)));
          }
        }
        return true;
      }
      case VulkanKernelRecipe::KV_SCATTER_DYNAMIC: {
        // kv_scatter_dynamic (ops/declarable/generic/nn/kv_scatter.cpp):
        // (static_i, present_i, position) groups; every group passes the same
        // device INT64 [1] position, out[0] is the FLOAT32 [5] status record.
        // IArg 0 = mode: 0 = checked scatter (rank-4 pairs sharing one float
        // dtype and B/H/D; the position is range-checked ON THE DEVICE, so no
        // position is frozen here), 1 = position advance (exactly one group).
        if (numOut != 1 || numIn < 3 || numIn % 3 != 0 ||
            slot.args.numIArgs != 1 ||
            (slot.args.iArgs[0] != 0 && slot.args.iArgs[0] != 1)) {
          return rejectAdmission(
              "kv_scatter_dynamic needs (static, present, position) groups, "
              "one output and one IArg mode 0|1 (got " +
              std::to_string(numIn) + " inputs, " + std::to_string(numOut) +
              " outputs, " + std::to_string(slot.args.numIArgs) + " IArgs)");
        }
        NDArray* status = outputs[0];
        if (status == nullptr || status->dataType() != sd::DataType::FLOAT32 ||
            status->lengthOf() != 5 || status->rankOf() != 1) {
          return rejectAdmission(
              "kv_scatter_dynamic status must be FLOAT32 [5] (" +
              describeOperand(status) + ")");
        }
        NDArray* position = inputs[2];
        for (int group = 0; group < numIn / 3; ++group) {
          NDArray* groupPosition = inputs[3 * group + 2];
          if (groupPosition == nullptr ||
              groupPosition->dataType() != sd::DataType::INT64 ||
              groupPosition->lengthOf() != 1 || groupPosition->rankOf() != 1 ||
              groupPosition->dataBuffer() != position->dataBuffer() ||
              groupPosition->offset() != position->offset()) {
            return rejectAdmission(
                "kv_scatter_dynamic group " + std::to_string(group) +
                " must pass the shared INT64 [1] position (" +
                describeOperand(groupPosition) + ")");
          }
        }
        if (slot.args.iArgs[0] == 1) {
          if (numIn != 3) {
            return rejectAdmission(
                "kv_scatter_dynamic advance takes exactly one group");
          }
          return true;
        }
        for (int group = 0; group < numIn / 3; ++group) {
          NDArray* destination = inputs[3 * group];
          NDArray* present = inputs[3 * group + 1];
          if (destination == nullptr || present == nullptr ||
              destination->rankOf() != 4 || present->rankOf() != 4) {
            return rejectAdmission("kv_scatter_dynamic group " +
                                   std::to_string(group) +
                                   " operands must be rank 4");
          }
          if (present->dataType() != destination->dataType()) {
            return rejectAdmission(
                "kv_scatter_dynamic group " + std::to_string(group) +
                " must share one dtype (" + describeOperand(destination) +
                ", " + describeOperand(present) + ")");
          }
          if (present->sizeAt(0) != destination->sizeAt(0) ||
              present->sizeAt(1) != destination->sizeAt(1) ||
              present->sizeAt(3) != destination->sizeAt(3) ||
              present->sizeAt(2) < 1 || destination->sizeAt(2) < 1) {
            return rejectAdmission(
                "kv_scatter_dynamic group " + std::to_string(group) +
                " batch/heads/dim mismatch (" + describeOperand(destination) +
                ", " + describeOperand(present) + ")");
          }
        }
        return true;
      }
      case VulkanKernelRecipe::ONNX_MULTI_HEAD_ATTENTION: {
        // Admitted contract, mirroring onnx_multi_head_attention.cpp:
        //   in[0]=q [batch, seqQ, hidden], in[1]=k and in[2]=v
        //     [batch, seqKV, kvHidden], all the same float dtype.
        //     headDim = hidden / numHeads, numKvHeads = kvHidden / headDim,
        //     numHeads % numKvHeads == 0 (GQA: kvHead = h / group).
        //   in[3]=additive bias in q's dtype or absent. The last axis spans
        //     T = pastSeq + seqKV. Size-1 leading axes broadcast:
        //     rank 4 [1|batch, 1|numHeads, 1|seqQ, T],
        //     rank 3 [1|batch, 1|seqQ, T] (a [batch, 1, T] bias with
        //       batch > 1 and seqQ > 1 is rejected: the host path
        //       broadcasts that axis over heads, cpuDecode4D_ over batch),
        //     rank 2 [1|seqQ, T].
        //   in[4]/in[5]=past K/V [batch, numKvHeads, pastSeq, headDim]
        //     (both absent or both present, q's dtype). Attention runs over
        //     the BHSD concatenation past ++ current. A past head count other
        //     than numKvHeads (the op's pastAlreadyConcat mode) is rejected.
        //   in[6]=cache_position must be absent; the in-place KV write mode
        //     it selects is not implemented by this recipe.
        //   iArgs=(numHeads > 0, useCausalMask); tArg0 = scale, <= 0 or
        //     missing means 1/sqrt(headDim).
        //   out[0]=[batch, seqQ, hidden]; out[1]/out[2] (optional) =
        //     present_key/present_value [batch, numKvHeads, T, headDim].
        // An optional input is absent exactly when the op treats it as
        // absent: null, empty, rank 0 or length <= 1. Empty K/V never reach
        // this switch (bound storage is required above).
        if (numIn < 3 || numIn > 7 || numOut < 1 || numOut > 3) return false;
        auto isAbsent = [&](int idx) {
          if (idx >= numIn || inputs[idx] == nullptr) return true;
          return inputs[idx]->isEmpty() || inputs[idx]->rankOf() == 0 ||
                 inputs[idx]->lengthOf() <= 1;
        };
        auto* query = inputs[0];
        auto* key = inputs[1];
        auto* value = inputs[2];
        if (query == nullptr || key == nullptr || value == nullptr) {
          return false;
        }
        if (numIn > 6 && inputs[6] != nullptr && !inputs[6]->isEmpty() &&
            inputs[6]->lengthOf() == 1 &&
            inputs[6]->dataType() == sd::DataType::INT64) {
          return false;
        }
        if (query->rankOf() != 3 || key->rankOf() != 3 ||
            value->rankOf() != 3) {
          return false;
        }
        const sd::DataType dtype = query->dataType();
        if (key->dataType() != dtype || value->dataType() != dtype) {
          return false;
        }
        const sd::LongType batch = query->sizeAt(0);
        const sd::LongType seqQ = query->sizeAt(1);
        const sd::LongType hidden = query->sizeAt(2);
        const sd::LongType seqKV = key->sizeAt(1);
        const sd::LongType kvHidden = key->sizeAt(2);
        if (batch <= 0 || seqQ <= 0 || hidden <= 0 || seqKV <= 0 ||
            kvHidden <= 0) {
          return false;
        }
        if (key->sizeAt(0) != batch || value->sizeAt(0) != batch ||
            value->sizeAt(1) != seqKV || value->sizeAt(2) != kvHidden) {
          return false;
        }
        if (slot.args.numIArgs != 2) return false;
        const sd::LongType numHeads = slot.args.iArgs[0];
        if (numHeads <= 0 || hidden % numHeads != 0) return false;
        const sd::LongType headDim = hidden / numHeads;
        if (headDim <= 0 || kvHidden % headDim != 0) return false;
        const sd::LongType numKvHeads = kvHidden / headDim;
        if (numKvHeads <= 0 || numHeads % numKvHeads != 0) return false;

        const bool pastKeyAbsent = isAbsent(4);
        const bool pastValueAbsent = isAbsent(5);
        if (pastKeyAbsent != pastValueAbsent) return false;
        sd::LongType pastSeq = 0;
        if (!pastKeyAbsent) {
          auto* pastKey = inputs[4];
          auto* pastValue = inputs[5];
          if (pastKey->rankOf() != 4 || pastValue->rankOf() != 4 ||
              pastKey->dataType() != dtype || pastValue->dataType() != dtype) {
            return false;
          }
          for (auto* past : {pastKey, pastValue}) {
            if (past->sizeAt(0) != batch || past->sizeAt(1) != numKvHeads ||
                past->sizeAt(3) != headDim) {
              return false;
            }
          }
          pastSeq = pastKey->sizeAt(2);
          if (pastSeq < 1 || pastValue->sizeAt(2) != pastSeq) return false;
        }
        if (pastSeq > std::numeric_limits<sd::LongType>::max() - seqKV) {
          return false;
        }
        const sd::LongType totalSeq = pastSeq + seqKV;

        if (!isAbsent(3)) {
          auto* bias = inputs[3];
          if (bias->dataType() != dtype) return false;
          const int biasRank = bias->rankOf();
          if (biasRank < 2 || biasRank > 4) return false;
          if (bias->sizeAt(biasRank - 1) != totalSeq) return false;
          auto broadcastsTo = [](sd::LongType size, sd::LongType extent) {
            return size == 1 || size == extent;
          };
          if (!broadcastsTo(bias->sizeAt(biasRank - 2), seqQ)) return false;
          if (biasRank == 4 &&
              (!broadcastsTo(bias->sizeAt(0), batch) ||
               !broadcastsTo(bias->sizeAt(1), numHeads))) {
            return false;
          }
          if (biasRank == 3) {
            if (!broadcastsTo(bias->sizeAt(0), batch)) return false;
            if (seqQ > 1 && bias->sizeAt(0) > 1 && bias->sizeAt(1) != seqQ) {
              return false;
            }
          }
        }

        auto* output = outputs[0];
        if (output->rankOf() != 3 || output->dataType() != dtype ||
            output->sizeAt(0) != batch || output->sizeAt(1) != seqQ ||
            output->sizeAt(2) != hidden) {
          return false;
        }
        for (int i = 1; i < numOut; ++i) {
          auto* present = outputs[i];
          if (present->rankOf() != 4 || present->dataType() != dtype ||
              present->sizeAt(0) != batch ||
              present->sizeAt(1) != numKvHeads ||
              present->sizeAt(2) != totalSeq ||
              present->sizeAt(3) != headDim) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::FUSED_ATTENTION_PROJECTION: {
        if ((numIn != 2 && numIn != 3) || numOut != 1 ||
            slot.args.numIArgs != 0 || slot.args.numTArgs != 0 ||
            slot.args.numBArgs != 0 ||
            (inputs[0]->rankOf() != 3 && inputs[0]->rankOf() != 4) ||
            inputs[1]->rankOf() != 2 || outputs[0]->rankOf() != 3) {
          return false;
        }
        sd::LongType hidden = inputs[0]->sizeAt(2);
        if (inputs[0]->rankOf() == 4) {
          const sd::LongType headDim = inputs[0]->sizeAt(3);
          if (hidden <= 0 || headDim <= 0 ||
              hidden > std::numeric_limits<sd::LongType>::max() / headDim) {
            return false;
          }
          hidden *= headDim;
        }
        const sd::LongType projected = inputs[1]->sizeAt(1);
        if (inputs[1]->sizeAt(0) != hidden ||
            outputs[0]->sizeAt(0) != inputs[0]->sizeAt(0) ||
            outputs[0]->sizeAt(1) != inputs[0]->sizeAt(1) ||
            outputs[0]->sizeAt(2) != projected) {
          return false;
        }
        return numIn != 3 ||
               (inputs[2]->rankOf() == 1 &&
                inputs[2]->sizeAt(0) == projected);
      }
      case VulkanKernelRecipe::FUSED_ELEMENTWISE_CHAIN: {
        if (numOut != 1 || slot.args.numIArgs < 1 ||
            slot.args.numIArgs > 8 || slot.args.numBArgs != 0 ||
            slot.args.numDArgs != 0 || slot.args.numSArgs != 0 ||
            !sameShapeAndType(inputs[0], outputs[0])) {
          return false;
        }
        int binaryInputs = 0;
        bool hasClip = false;
        for (int i = 0; i < slot.args.numIArgs; ++i) {
          const sd::LongType code = slot.args.iArgs[i];
          const bool known = (code >= 0 && code <= 3) ||
                             (code >= 10 && code <= 42) ||
                             (code >= 50 && code <= 59);
          if (!known) return false;
          if ((code >= 0 && code <= 3) || code == 31 ||
              (code >= 50 && code <= 59)) {
            ++binaryInputs;
          }
          hasClip = hasClip || code == 30;
        }
        if (numIn != 1 + binaryInputs ||
            slot.args.numTArgs != (hasClip ? 2 : 0)) {
          return false;
        }
        if (hasClip &&
            (!std::isfinite(slot.args.tArgs[0]) ||
             !std::isfinite(slot.args.tArgs[1]) ||
             slot.args.tArgs[0] > slot.args.tArgs[1])) {
          return false;
        }
        // A binary chain member's secondary operand either matches the
        // chain's shape/dtype exactly or broadcasts onto it under ND4J/NumPy
        // rules: right-aligned, rank <= the primary rank, every dimension
        // equal or 1. That covers both bias layouts SameDiff produces --
        // add(matmul_out[batch,hidden], bias[hidden]) and bias[1,hidden] --
        // and the lowering indexes the operand through broadcastIndices().
        for (int i = 1; i < numIn; ++i) {
          if (sameShapeAndType(inputs[0], inputs[i])) continue;
          NDArray* secondary = inputs[i];
          if (secondary == nullptr ||
              secondary->dataType() != inputs[0]->dataType() ||
              secondary->rankOf() > inputs[0]->rankOf()) {
            return rejectAdmission(
                "fused_elementwise_chain secondary input " +
                std::to_string(i) + " (" + describeOperand(secondary) +
                ") is not the primary dtype with rank <= " +
                describeOperand(inputs[0]));
          }
          const int lead = inputs[0]->rankOf() - secondary->rankOf();
          for (int d = 0; d < secondary->rankOf(); ++d) {
            const sd::LongType size = secondary->sizeAt(d);
            if (size != 1 && size != inputs[0]->sizeAt(lead + d)) {
              return rejectAdmission(
                  "fused_elementwise_chain secondary input " +
                  std::to_string(i) + " (" + describeOperand(secondary) +
                  ") does not broadcast onto " + describeOperand(inputs[0]));
            }
          }
        }
        return true;
      }
      case VulkanKernelRecipe::FUSED_BIAS_DROPOUT_RESIDUAL: {
        if (numIn != 3 || numOut != 1 || inputs[0]->rankOf() < 1 ||
            !sameShapeAndType(inputs[0], inputs[2]) ||
            !sameShapeAndType(inputs[0], outputs[0]) ||
            inputs[1]->rankOf() != 1) {
          return false;
        }
        return inputs[1]->sizeAt(0) ==
               inputs[0]->sizeAt(inputs[0]->rankOf() - 1);
      }
      case VulkanKernelRecipe::SWISH_MUL_BP: {
        if (numIn != 3 || numOut != 2 || inputs[1] == nullptr ||
            inputs[2] == nullptr || !DataTypeUtils::isR(inputs[0]->dataType()) ||
            !DataTypeUtils::isR(inputs[1]->dataType()) ||
            !DataTypeUtils::isR(inputs[2]->dataType()) ||
            !inputs[0]->isSameShape(inputs[1]) ||
            !inputs[0]->isSameShape(inputs[2]) ||
            !sameShapeAndType(inputs[0], outputs[0]) ||
            !sameShapeAndType(inputs[0], outputs[1])) {
          return false;
        }
        return true;
      }
      case VulkanKernelRecipe::SWIGLU:
      case VulkanKernelRecipe::GEGLU:
      case VulkanKernelRecipe::REGLU: {
        if (numIn != 1 || numOut != 1 || slot.args.numIArgs != 0 ||
            slot.args.numTArgs != 0 || slot.args.numBArgs != 0 ||
            inputs[0]->rankOf() < 1 ||
            outputs[0]->rankOf() != inputs[0]->rankOf()) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        const sd::LongType last = inputs[0]->sizeAt(rank - 1);
        if (last <= 0 || last % 2 != 0 ||
            outputs[0]->sizeAt(rank - 1) != last / 2) {
          return false;
        }
        for (int d = 0; d < rank - 1; ++d) {
          if (inputs[0]->sizeAt(d) != outputs[0]->sizeAt(d)) return false;
        }
        return true;
      }
      default:
        return false;
    }
  }

  // ── Argument-free, same-shape elementwise subset ─────────────────────────
  if constexpr (Policy::ternary) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numIn != 3 || numOut != 1 ||
        slot.args.numIArgs != 0 || !hasNoBoolDtypeOrStringArgs(slot) ||
        !DataTypeUtils::isB(inputs[0]->dataType()) ||
        inputs[1]->dataType() != inputs[2]->dataType() ||
        inputs[1]->dataType() != outputs[0]->dataType() ||
        !inputs[1]->isSameShape(inputs[2]) ||
        !inputs[1]->isSameShape(outputs[0])) {
      return false;
    }
    return true;
  }

  if constexpr (Policy::binary) {
    const auto* emitter = emitterForSlot(slot);
    const auto broadcastFamily =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    const bool legacyBroadcast =
        broadcastFamily.has_value() &&
        (*broadcastFamily == VulkanLegacyOpFamily::BROADCAST ||
         *broadcastFamily == VulkanLegacyOpFamily::BROADCAST_BOOL ||
         *broadcastFamily == VulkanLegacyOpFamily::BROADCAST_INT);
    // Legacy broadcast pairs y with the TADs of x along iArgs, while the
    // emitted maps right-align y numpy-style. The two agree for one dimension
    // d when y is a vector of x's extent at d whose other right-aligned axes
    // are all 1; anything else (e.g. y[n] along dimension 0) would read the
    // wrong elements, so it stays unrecordable.
    auto vectorAlongDimension = [&]() {
      if (!legacyBroadcast || slot.args.numIArgs != 1 || numIn != 2 ||
          inputs[0] == nullptr || inputs[1] == nullptr) {
        return false;
      }
      const int rank = inputs[0]->rankOf();
      int64_t dimension = -1;
      if (!normalizeAxis(slot.args.iArgs[0], rank, dimension) ||
          inputs[1]->rankOf() > rank) {
        return false;
      }
      const int offset = rank - inputs[1]->rankOf();
      for (int d = 0; d < inputs[1]->rankOf(); ++d) {
        const sd::LongType required =
            offset + d == dimension
                ? inputs[0]->sizeAt(static_cast<int>(dimension))
                : 1;
        if (inputs[1]->sizeAt(d) != required) return false;
      }
      return inputs[1]->lengthOf() ==
             inputs[0]->sizeAt(static_cast<int>(dimension));
    };
    if (emitter == nullptr || numOut != 1 ||
        (slot.args.numIArgs != 0 && !vectorAlongDimension()) ||
        !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    if (emitter->family == VulkanKernelFamily::LOGICAL &&
        (numIn != 2 || !DataTypeUtils::isB(inputs[0]->dataType()) ||
         !DataTypeUtils::isB(inputs[1]->dataType()) ||
         !DataTypeUtils::isB(outputs[0]->dataType()))) {
      return false;
    }
    if (emitter->family == VulkanKernelFamily::COMPARISON &&
        !DataTypeUtils::isB(outputs[0]->dataType())) {
      return false;
    }
    if (isActivationBackward(*emitter)) {
      if (numIn != 2 || !DataTypeUtils::isR(inputs[0]->dataType()) ||
          !DataTypeUtils::isR(inputs[1]->dataType()) ||
          !DataTypeUtils::isR(outputs[0]->dataType()) ||
          !inputs[0]->isSameShape(inputs[1]) ||
          !inputs[0]->isSameShape(outputs[0])) {
        return false;
      }
      const bool parameterized =
          hasVulkanScalarArgumentSchema(*emitter);
      return slot.args.numTArgs <= (parameterized ? 1 : 0) &&
             (slot.args.numTArgs == 0 ||
              std::isfinite(slot.args.tArgs[0]));
    }
    const auto legacyFamily =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    const bool scalarLegacy =
        legacyFamily.has_value() &&
        (*legacyFamily == VulkanLegacyOpFamily::SCALAR ||
         *legacyFamily == VulkanLegacyOpFamily::SCALAR_BOOL) &&
        numIn == 1;
    // CompareAndSet (pairwise and scalar) / CompareAndReplace read
    // {compare, _, eps, mode} on CPU; the scalar operand is input 1 here
    // (NativeOpExecutioner passes it as a tensor), so these are two-tensor
    // forms with exactly four TArgs. compare/eps may be any IEEE value (the
    // emitter freezes non-finite values bit-exactly); the mode must be an int.
    const VulkanKernelRecipe binarySemantic =
        semanticRecipeForSlot(*emitter, slot);
    if (binarySemantic == VulkanKernelRecipe::COMPARE_AND_SET ||
        binarySemantic == VulkanKernelRecipe::COMPARE_AND_REPLACE) {
      if (numIn != 2 || !compareAndSetModeAdmissible(slot)) {
        return rejectAdmission(
            "CompareAndSet/CompareAndReplace take two tensors and the four "
            "{compare, set, eps, mode} TArgs with a finite int mode");
      }
      if ((emitter->layoutSupport & VULKAN_LAYOUT_BROADCAST) == 0) {
        return sameShapeAndType(inputs[0], outputs[0]) &&
               inputs[0]->isSameShape(inputs[1]);
      }
      return broadcastShapeMatches(inputs[0], inputs[1], outputs[0]);
    }
    // Two-tensor forms take only the scalar parameters their catalogue schema
    // declares (And/Or/Xor `comp`, Axpy alpha, Epsilon/MatchCondition eps and
    // mode, the relative-error thresholds); the emitter freezes exactly those.
    // The frozen-scalar form carries only the scalar operand itself: its
    // emitter writes tArgs[0] as the operand and nothing else, so any extra
    // parameter would be silently dropped.
    const int maximumTensorFormTArgs =
        emitter->argumentSchema == VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR
            ? 2
            : (emitter->argumentSchema == VulkanArgumentSchema::OPTIONAL_SCALAR ||
               emitter->argumentSchema ==
                   VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR)
                  ? 1
                  : 0;
    if (scalarLegacy ? slot.args.numTArgs != 1
                     : slot.args.numTArgs > maximumTensorFormTArgs) {
      return false;
    }
    if (std::any_of(slot.args.tArgs, slot.args.tArgs + slot.args.numTArgs,
                    [](double value) { return !std::isfinite(value); })) {
      return false;
    }
    if (scalarLegacy) {
      const bool scalarBoolean =
          *legacyFamily == VulkanLegacyOpFamily::SCALAR_BOOL;
      // Do not re-narrow to isR() (float/double/half) here: the generic
      // per-emitter dtype gate in validateCatalogOp/opIsRecordableTyped's
      // input/output loop (above, before Policy::binary is ever reached)
      // already checked input0/output0 against this recipe's catalogued
      // dtypeSupport mask. add/subtract/multiply/divide/etc. are registered
      // with kNumeric32 (FLOAT | SIGNED_INT32 | UNSIGNED_INT32), so a scalar
      // "add_scalar"/"GreaterThan_scalar" on an INT32 operand is legitimately
      // admitted by the catalog; requiring isR() here unconditionally
      // rejected every integer scalar legacy op regardless of what its own
      // emitter actually advertises.
      return (scalarBoolean ? DataTypeUtils::isB(outputs[0]->dataType())
                            : inputs[0]->dataType() == outputs[0]->dataType()) &&
             inputs[0]->isSameShape(outputs[0]);
    }
    if (hasVulkanOpTrait(*emitter, sd::ops::OP_TRAIT_IDENTITY) &&
        numIn == 1) {
      return inputs[0]->isSameShape(outputs[0]);
    }
    if (numIn != 2) return false;
    if ((emitter->layoutSupport & VULKAN_LAYOUT_BROADCAST) == 0) {
      return sameShapeAndType(inputs[0], outputs[0]) &&
             inputs[0]->isSameShape(inputs[1]);
    }
    return broadcastShapeMatches(inputs[0], inputs[1], outputs[0]);
  }

  if constexpr (Policy::unary) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numOut != 1) return false;
    if (emitter->family == VulkanKernelFamily::CAST) {
      if (numIn != 1 || slot.args.numTArgs != 0 ||
          slot.args.numBArgs != 0 || slot.args.numSArgs != 0 ||
          !inputs[0]->isSameShape(outputs[0])) {
        return false;
      }
      sd::DataType target = sd::DataType::UNKNOWN;
      if (slot.args.numDArgs == 1 && slot.args.numIArgs == 0) {
        target = slot.args.dArgs[0];
      } else if (slot.args.numIArgs == 1 && slot.args.numDArgs == 0) {
        target = static_cast<sd::DataType>(slot.args.iArgs[0]);
      } else {
        return false;
      }
      if (target != outputs[0]->dataType()) return false;
      // The Vulkan CAST lowering implements the FLOAT8/FLOAT8_E5M2 -> X
      // decode (byte -> value) but not the X -> FLOAT8/FLOAT8_E5M2 encode
      // (RNE rounding + saturation/overflow-to-Inf). Reject the encode
      // direction explicitly here rather than let the lowering either
      // silently mistreat the output byte as a plain integer or hard-fail
      // deep in pattern rewriting; FLOAT8 output casts still work via the
      // existing host-side convertDataEx path on every backend.
      if (target == sd::DataType::FLOAT8 ||
          target == sd::DataType::FLOAT8_E5M2) {
        return false;
      }
      return true;
    }
    if (vulkanArgumentContractAcceptsInputCount(*emitter, 3) &&
        numIn == 3) {
      return hasNoBoolDtypeOrStringArgs(slot) &&
             slot.args.numIArgs == 0 && slot.args.numTArgs == 0 &&
             sameShapeAndType(inputs[0], outputs[0]) &&
             inputs[1]->lengthOf() == 1 && inputs[2]->lengthOf() == 1;
    }
    if (numIn != 1 || slot.args.numBArgs != 0 ||
        slot.args.numSArgs != 0 ||
        !outputDataTypeArgumentsMatch(slot, outputs, numOut)) {
      return false;
    }
    if (unaryProducesFloatingOutput(*emitter)) {
      return inputs[0]->isSameShape(outputs[0]) &&
             DataTypeUtils::isR(outputs[0]->dataType());
    }
    if (unaryProducesBooleanOutput(*emitter)) {
      return inputs[0]->isSameShape(outputs[0]) &&
             outputs[0]->dataType() == DataType::BOOL;
    }
    return sameShapeAndType(inputs[0], outputs[0]);
  }

  // ── Row-wise softmax over the exact native axis ──────────────────────────
  if constexpr (Policy::softmax) {
    const auto* softmaxEmitter = emitterForSlot(slot);
    const bool backward =
        softmaxEmitter != nullptr &&
        softmaxEmitter->recipe == VulkanKernelRecipe::SOFTMAX_BP;
    if (numIn != (backward ? 3 : 1) || numOut != 1 ||
        slot.args.numIArgs > 1 || slot.args.numTArgs != 0 ||
        !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    // Softmax along any single axis, rank >= 1. Every non-axis dimension is
    // flattened into the dispatch row count (one row for a rank-1 vector);
    // the lowering reads the axis from nd4j.softmax_axis.
    const int rank = inputs[0]->rankOf();
    if (rank < 1) return false;
    int64_t axis = rank - 1;
    if (slot.args.numIArgs == 1 &&
        !normalizeAxis(slot.args.iArgs[0], rank, axis)) {
      return rejectAdmission("softmax axis " +
                             std::to_string(slot.args.iArgs[0]) +
                             " is outside rank " + std::to_string(rank));
    }
    if (backward) {
      // softmax_bp(x, gradO, softmaxOut): x only fixes rank and axis. The CPU
      // broadcast products accept gradO shaped like gradI or as one element.
      NDArray* gradO = inputs[1];
      NDArray* softmaxOut = inputs[2];
      const bool gradOShape =
          gradO != nullptr &&
          (gradO->isSameShape(outputs[0]) ||
           (gradO->lengthOf() == 1 && gradO->rankOf() <= rank));
      if (!sameShapeAndType(inputs[0], outputs[0]) ||
          !sameShapeAndType(softmaxOut, outputs[0]) || !gradOShape ||
          gradO->dataType() != outputs[0]->dataType()) {
        return rejectAdmission(
            "softmax_bp needs x and softmaxOut shaped like gradI and gradO "
            "shaped like gradI or one element, all of gradI's dtype (gradO " +
            describeOperand(gradO) + ", gradI " +
            describeOperand(outputs[0]) + ")");
      }
      return true;
    }
    return sameShapeAndType(inputs[0], outputs[0]);
  }

  // ── Weighted loss (mean_sqerr_loss) under a frozen reduction mode ────────
  if constexpr (Policy::weightedLoss) {
    if (numIn != 3 || numOut != 1 || slot.args.numIArgs != 1 ||
        slot.args.numTArgs != 0 || slot.args.numBArgs != 0 ||
        slot.args.numDArgs != 0 || slot.args.numSArgs != 0) {
      return rejectAdmission(
          "weighted loss takes (predictions, weights, labels) and exactly "
          "one reduction-mode IArg");
    }
    const sd::LongType mode = slot.args.iArgs[0];
    if (mode < 0 || mode > 3) {
      return rejectAdmission("weighted loss reduction mode " +
                             std::to_string(mode) + " is not 0..3");
    }
    NDArray* predictions = inputs[0];
    NDArray* weights = inputs[1];
    NDArray* labels = inputs[2];
    if (!sameShapeAndType(predictions, labels) || weights == nullptr ||
        weights->dataType() != labels->dataType() ||
        outputs[0]->dataType() != labels->dataType()) {
      return rejectAdmission(
          "weighted loss needs predictions and labels of one shape and one "
          "floating dtype shared by weights and the output");
    }
    // A single weight, or the labels' rank with every extent equal or 1 --
    // the CPU tileToShape broadcast.
    bool weightsBroadcast = weights->lengthOf() == 1 &&
                            weights->rankOf() <= labels->rankOf();
    if (!weightsBroadcast && weights->rankOf() == labels->rankOf()) {
      weightsBroadcast = true;
      for (int d = 0; d < labels->rankOf(); ++d) {
        if (weights->sizeAt(d) != 1 &&
            weights->sizeAt(d) != labels->sizeAt(d)) {
          weightsBroadcast = false;
        }
      }
    }
    if (!weightsBroadcast) {
      return rejectAdmission("weighted loss weights " +
                             describeOperand(weights) +
                             " do not broadcast to labels " +
                             describeOperand(labels));
    }
    const bool outputShape = mode == 0
                                 ? outputs[0]->isSameShape(labels)
                                 : outputs[0]->lengthOf() == 1;
    if (!outputShape) {
      return rejectAdmission("weighted loss output " +
                             describeOperand(outputs[0]) +
                             " does not match reduction mode " +
                             std::to_string(mode));
    }
    return true;
  }

  // ── Broadcastable binary backprop (add_bp / subtract_bp / multiply_bp) ───
  // (x, y, eps) -> (dL/dx, dL/dy) with eps shaped like broadcast(x, y) and
  // each gradient shaped like its forward operand. These CPU ops never read
  // DArgs, so a framework-attached DArg cannot change the result.
  if constexpr (Policy::broadcastBinaryBp) {
    if (numIn != 3 || numOut != 2 || slot.args.numTArgs != 0 ||
        slot.args.numIArgs != 0 || slot.args.numBArgs != 0 ||
        slot.args.numSArgs != 0) {
      return rejectAdmission(
          "broadcast binary bp takes (x, y, eps) -> (dL/dx, dL/dy) with no "
          "TArgs, IArgs, BArgs or SArgs");
    }
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* eps = inputs[2];
    if (!trainingOperandsShareFloatType(inputs, numIn, outputs, numOut)) {
      return rejectAdmission(
          "broadcast binary bp needs one FLOAT32/DOUBLE/HALF/BFLOAT16 dtype across "
          "x, y, eps and both gradients (x " + describeOperand(x) +
          ", y " + describeOperand(y) + ", eps " + describeOperand(eps) +
          ")");
    }
    if (!broadcastShapeMatches(x, y, eps)) {
      return rejectAdmission("broadcast binary bp eps " +
                             describeOperand(eps) +
                             " is not the broadcast shape of x " +
                             describeOperand(x) + " and y " +
                             describeOperand(y));
    }
    if (!outputs[0]->isSameShape(x) || !outputs[1]->isSameShape(y)) {
      return rejectAdmission(
          "broadcast binary bp gradients must match x and y (dL/dx " +
          describeOperand(outputs[0]) + ", dL/dy " +
          describeOperand(outputs[1]) + ")");
    }
    std::string overlapDetail;
    if (!trainingOutputsDisjoint(inputs, numIn, outputs, numOut,
                                 overlapDetail)) {
      return rejectAdmission("broadcast binary bp " + overlapDetail);
    }
    return true;
  }

  // ── matmul backprop under frozen tX/tY/tZ and alpha ──────────────────────
  // matmul.cpp's matmul_bp: dL/dx = matmul(eps, y, tZ, !tY, tX) and
  // dL/dy = matmul(x, eps, !tX, tZ, tY), both scaled by alpha (TArg 0);
  // beta (TArg 1) never reaches the gradient. Admitted: x, y and eps of one
  // rank >= 2 with identical batch extents. The rank-0 eps special case and
  // the mixed-rank batch-summed variants are not admitted.
  if constexpr (Policy::matmulBp) {
    if (numIn != 3 || numOut != 2 || slot.args.numIArgs > 4 ||
        slot.args.numTArgs > 2 || slot.args.numBArgs != 0 ||
        slot.args.numSArgs != 0) {
      return rejectAdmission(
          "matmul_bp takes (x, y, eps) -> (dL/dx, dL/dy) with at most 4 "
          "IArgs and 2 TArgs");
    }
    if (slot.args.numIArgs == 4 && slot.args.iArgs[3] != 0) {
      return rejectAdmission(
          "matmul_bp IArg 3 (SERIAL_FMA) is an inference-only contract");
    }
    const double alpha =
        slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
    if (!std::isfinite(alpha)) {
      return rejectAdmission("matmul_bp alpha must be finite");
    }
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* eps = inputs[2];
    if (!trainingOperandsShareFloatType(inputs, numIn, outputs, numOut)) {
      return rejectAdmission(
          "matmul_bp needs one FLOAT32/DOUBLE/HALF/BFLOAT16 dtype across x, y, eps and "
          "both gradients (x " + describeOperand(x) + ", y " +
          describeOperand(y) + ", eps " + describeOperand(eps) + ")");
    }
    const int rank = x->rankOf();
    if (rank < 2 || y->rankOf() != rank || eps->rankOf() != rank) {
      return rejectAdmission(
          "matmul_bp needs x, y and eps of one rank >= 2 (x " +
          describeOperand(x) + ", y " + describeOperand(y) + ", eps " +
          describeOperand(eps) + ")");
    }
    for (int d = 0; d < rank - 2; ++d) {
      if (y->sizeAt(d) != x->sizeAt(d) || eps->sizeAt(d) != x->sizeAt(d)) {
        return rejectAdmission(
            "matmul_bp needs identical batch extents (x " +
            describeOperand(x) + ", y " + describeOperand(y) + ", eps " +
            describeOperand(eps) + ")");
      }
    }
    const bool transX = slot.args.numIArgs > 0 && slot.args.iArgs[0] != 0;
    const bool transY = slot.args.numIArgs > 1 && slot.args.iArgs[1] != 0;
    const bool transZ = slot.args.numIArgs > 2 && slot.args.iArgs[2] != 0;
    const sd::LongType rowsI = x->sizeAt(transX ? rank - 1 : rank - 2);
    const sd::LongType innerX = x->sizeAt(transX ? rank - 2 : rank - 1);
    const sd::LongType innerY = y->sizeAt(transY ? rank - 1 : rank - 2);
    const sd::LongType colsJ = y->sizeAt(transY ? rank - 2 : rank - 1);
    const sd::LongType epsRows = eps->sizeAt(rank - 2);
    const sd::LongType epsCols = eps->sizeAt(rank - 1);
    if (innerX != innerY ||
        epsRows != (transZ ? colsJ : rowsI) ||
        epsCols != (transZ ? rowsI : colsJ)) {
      return rejectAdmission(
          "matmul_bp eps " + describeOperand(eps) +
          " does not match op(x) " + describeOperand(x) + " * op(y) " +
          describeOperand(y) + " under the frozen transposes");
    }
    if (!outputs[0]->isSameShape(x) || !outputs[1]->isSameShape(y)) {
      return rejectAdmission(
          "matmul_bp gradients must match x and y (dL/dx " +
          describeOperand(outputs[0]) + ", dL/dy " +
          describeOperand(outputs[1]) + ")");
    }
    std::string overlapDetail;
    if (!trainingOutputsDisjoint(inputs, numIn, outputs, numOut,
                                 overlapDetail)) {
      return rejectAdmission("matmul_bp " + overlapDetail);
    }
    return true;
  }

  // ── Weighted loss gradient (mean_sqerr_loss_grad) under a frozen mode ────
  // (predictions, weights, labels) -> (dL/dp, dL/dw, dL/dl). Weights are rank
  // 0 (the CPU isScalar contract) or share the labels' rank with every extent
  // equal or 1; each gradient is shaped like its forward operand.
  if constexpr (Policy::weightedLossGrad) {
    if (numIn != 3 || numOut != 3 || slot.args.numIArgs != 1 ||
        slot.args.numTArgs != 0 || slot.args.numBArgs != 0 ||
        slot.args.numSArgs != 0) {
      return rejectAdmission(
          "weighted loss grad takes (predictions, weights, labels) -> "
          "(dL/dp, dL/dw, dL/dl) and exactly one reduction-mode IArg");
    }
    const sd::LongType mode = slot.args.iArgs[0];
    if (mode < 0 || mode > 3) {
      return rejectAdmission("weighted loss grad reduction mode " +
                             std::to_string(mode) + " is not 0..3");
    }
    NDArray* predictions = inputs[0];
    NDArray* weights = inputs[1];
    NDArray* labels = inputs[2];
    if (!trainingOperandsShareFloatType(inputs, numIn, outputs, numOut) ||
        !predictions->isSameShape(labels)) {
      return rejectAdmission(
          "weighted loss grad needs predictions and labels of one shape and "
          "one FLOAT32/DOUBLE/HALF/BFLOAT16 dtype across every operand (predictions " +
          describeOperand(predictions) + ", labels " +
          describeOperand(labels) + ")");
    }
    bool weightsBroadcast = weights->rankOf() == 0;
    if (!weightsBroadcast && weights->rankOf() == labels->rankOf()) {
      weightsBroadcast = true;
      for (int d = 0; d < labels->rankOf(); ++d) {
        if (weights->sizeAt(d) != 1 &&
            weights->sizeAt(d) != labels->sizeAt(d)) {
          weightsBroadcast = false;
        }
      }
    }
    if (!weightsBroadcast) {
      return rejectAdmission("weighted loss grad weights " +
                             describeOperand(weights) +
                             " are neither rank 0 nor broadcastable at the "
                             "labels' rank " + describeOperand(labels));
    }
    if (!outputs[0]->isSameShape(predictions) ||
        !outputs[1]->isSameShape(weights) ||
        !outputs[2]->isSameShape(labels)) {
      return rejectAdmission(
          "weighted loss grad outputs must match predictions, weights and "
          "labels (dL/dp " + describeOperand(outputs[0]) + ", dL/dw " +
          describeOperand(outputs[1]) + ", dL/dl " +
          describeOperand(outputs[2]) + ")");
    }
    std::string overlapDetail;
    if (!trainingOutputsDisjoint(inputs, numIn, outputs, numOut,
                                 overlapDetail)) {
      return rejectAdmission("weighted loss grad " + overlapDetail);
    }
    return true;
  }

  // ── Optimizer updaters (updaters/*.cpp) ──────────────────────────────────
  // Scalar-TArg form only: the optional per-call hyper-parameter input arrays
  // are rejected. Every state shares the gradient's shape. Output k may be
  // exactly input k's view (the in-place training path, where the kernel
  // loads every input before storing any output, matching the CPU per-element
  // order) and must otherwise not share storage with any input; outputs never
  // share storage with each other. IArgs beyond the iteration (INT_ARG(0)) are
  // ignored exactly as on CPU.
  if constexpr (Policy::optimizerUpdater) {
    if (contractEmitter == nullptr) {
      return rejectAdmission("optimizer updater has no catalog emitter");
    }
    const VulkanKernelRecipe recipe = contractEmitter->recipe;
    int operands = 0;
    int tArgCount = 0;
    bool iterationArg = false;
    if (!optimizerUpdaterArity(recipe, operands, tArgCount, iterationArg)) {
      return rejectAdmission("optimizer updater recipe " +
                             std::to_string(static_cast<int>(recipe)) +
                             " has no device equation");
    }
    if (numIn != operands || numOut != operands) {
      return rejectAdmission(
          "optimizer updater expects " + std::to_string(operands) +
          " inputs and outputs; hyper-parameters passed as input arrays are "
          "not supported (got " + std::to_string(numIn) + " inputs, " +
          std::to_string(numOut) + " outputs)");
    }
    if (slot.args.numTArgs != tArgCount || slot.args.numBArgs != 0 ||
        slot.args.numSArgs != 0) {
      return rejectAdmission(
          "optimizer updater expects exactly " + std::to_string(tArgCount) +
          " TArgs and no BArgs/SArgs");
    }
    if (!trainingOperandsShareFloatType(inputs, numIn, outputs, numOut)) {
      return rejectAdmission(
          "optimizer updater needs one FLOAT32/DOUBLE/HALF/BFLOAT16 dtype across every "
          "operand (gradient " + describeOperand(inputs[0]) + ")");
    }
    for (int i = 1; i < numIn; ++i) {
      if (!inputs[i]->isSameShape(inputs[0])) {
        return rejectAdmission("optimizer updater state " +
                               std::to_string(i) + " " +
                               describeOperand(inputs[i]) +
                               " does not match the gradient " +
                               describeOperand(inputs[0]));
      }
    }
    for (int o = 0; o < numOut; ++o) {
      if (!outputs[o]->isSameShape(inputs[0])) {
        return rejectAdmission("optimizer updater output " +
                               std::to_string(o) + " " +
                               describeOperand(outputs[o]) +
                               " does not match the gradient " +
                               describeOperand(inputs[0]));
      }
      for (int i = 0; i < numIn; ++i) {
        if (!trainingViewsOverlap(outputs[o], inputs[i])) continue;
        if (i == o && sameExactView(outputs[o], inputs[i])) continue;
        return rejectAdmission(
            "optimizer updater output " + std::to_string(o) +
            " partially or cross-role aliases input " + std::to_string(i));
      }
      for (int other = o + 1; other < numOut; ++other) {
        if (trainingViewsOverlap(outputs[o], outputs[other])) {
          return rejectAdmission("optimizer updater outputs " +
                                 std::to_string(o) + " and " +
                                 std::to_string(other) + " share storage");
        }
      }
    }
    // Coefficients ride in the RUNTIME_PARAMS buffer (one f32 word or a
    // lo/hi f64 word pair each); DOUBLE additionally needs an f64
    // accumulator, which trainingOperandsShareFloatType/selectMlirFloatTypes
    // only grant when caps.float64 is set.
    std::vector<uint32_t> paramWords;
    if (!optimizerUpdaterParamWords(slot, recipe, inputs[0]->dataType(),
                                    paramWords)) {
      return rejectAdmission(
          "optimizer updater coefficients cannot be packed for dtype " +
          describeOperand(inputs[0]));
    }
    return true;
  }

  // ── Prefix scan (cumsum) over a frozen axis set ───────────────────────────
  // The axes come from iArgs only: the block.width()==2 variant carries them
  // in a tensor, which is data-dependent and cannot be frozen into a
  // recorded/replayed kernel.
  if constexpr (Policy::prefixScan) {
    if (numIn != 1) {
      return rejectAdmission(
          "cumsum with its axes as a tensor input is data-dependent and "
          "cannot be frozen into a replayed kernel");
    }
    if (numOut != 1 || slot.args.numTArgs != 0 ||
        slot.args.numBArgs != 0 || slot.args.numDArgs != 0 ||
        slot.args.numSArgs != 0) {
      return false;
    }
    uint64_t mask = 0;
    if (!prefixScanAxisMask(slot, inputs[0]->rankOf(), mask)) {
      return rejectAdmission(
          "cumsum needs exclusive/reverse iArgs plus in-range axes (rank " +
          std::to_string(inputs[0]->rankOf()) + ")");
    }
    return sameShapeAndType(inputs[0], outputs[0]);
  }

  // ── legacy_sort family (legacy_sort[_tad][_by_key|_by_value]) ─────────────
  // Rows, padding, dtype, view and alias admission live in
  // vulkanLegacySortLayout(), which recordLegacySortStages() re-runs to build
  // the dispatch sequence, so admission and recording cannot disagree.
  if constexpr (Policy::sort) {
    if (contractEmitter == nullptr) return rejectAdmission(
        "legacy sort op has no catalog emitter bound to its slot");
    VulkanLegacySortLayout layout;
    std::string reason;
    if (!vulkanLegacySortLayout(*contractEmitter, slot, inputs, numIn, outputs,
                                numOut, caps, layout, reason)) {
      return rejectAdmission(slot.ident.opName + ": " + reason);
    }
    return true;
  }

  // ── Token sampler family (sampling_penalties, typical_p_filter,
  // xtc_filter, token_sample) ───────────────────────────────────────────────
  // Logits rank 1 [V], 2 [B,V] or 3 [B,S,V] (catalog minimumRank/maximumRank
  // = 1,3; rank 3 operates on the last sequence position like the CPU and
  // CUDA helpers), every SD_FLOAT_TYPES dtype. One workgroup per row with a
  // grid-stride over rows, so no row-count gate is needed. Each op's own
  // arity/arg-count contract is checked here per recipe, since one shared
  // VulkanLoweringContract::TOKEN_SAMPLER covers all four.
  if constexpr (Policy::tokenSampler) {
    if (contractEmitter == nullptr) return rejectAdmission(
        "token sampler op has no catalog emitter bound to its slot");
    // Every recipe accepts the optional decode-policy tail after its own
    // IArgs: [minNewTokens, generatedOffset, stopCount, stopIds...]. The first
    // op of a sampling chain carries it so stop-token suppression happens on
    // device (folded into that op's single dispatch), never by host writes
    // into the caller's logits.
    {
      std::string tailReason;
      if (!vulkanTokenSamplerPolicyTailValid(slot, contractEmitter->recipe,
                                             &tailReason)) {
        return rejectAdmission("token sampler policy IArgs: " + tailReason);
      }
    }
    const int logitsRank = inputs[0]->rankOf();
    if (logitsRank < 1 || logitsRank > 3 || inputs[0]->sizeAt(-1) <= 0) {
      return rejectAdmission(
          "token sampler logits must be rank 1 [vocab], 2 [rows, vocab] or 3 "
          "[rows, seq, vocab] with a non-empty vocab");
    }
    const LongType logitsRows = logitsRank == 1 ? 1 : inputs[0]->sizeAt(0);
    // The optional INT32 token mask follows the recipe's own inputs and is
    // applied inside the op's single dispatch (vulkanTokenSamplerMaskValid).
    const int maskIndex = vulkanTokenSamplerMaskInputIndex(contractEmitter->recipe);
    if (numIn == maskIndex + 1) {
      std::string maskReason;
      if (!vulkanTokenSamplerMaskValid(inputs[maskIndex], logitsRows,
                                       inputs[0]->sizeAt(-1), &maskReason)) {
        return rejectAdmission(slot.ident.opName + ": " + maskReason);
      }
    }
    const bool inputCountOk = numIn == maskIndex || numIn == maskIndex + 1;
    switch (contractEmitter->recipe) {
      case VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES: {
        if (!inputCountOk || numOut != 1 || slot.args.numTArgs != 4) {
          return rejectAdmission(
              "sampling_penalties needs 2 inputs (logits, inputIds) plus an "
              "optional INT32 token mask, 1 output, and 4 TArgs (repPenalty, "
              "freqPenalty, presPenalty, minP)");
        }
        const int idsRank = inputs[1]->rankOf();
        if (idsRank > 2) {
          return rejectAdmission(
              "sampling_penalties inputIds must be rank 0 (one id), 1 [seqLen] "
              "(shared history) or 2 [rows, seqLen]");
        }
        if (idsRank == 2 && inputs[1]->sizeAt(0) != 1 &&
            inputs[1]->sizeAt(0) != logitsRows) {
          return rejectAdmission(
              "sampling_penalties rank-2 inputIds must have 1 row (shared "
              "history) or the logits' row count");
        }
        if (inputs[1]->dataType() != DataType::INT32 &&
            inputs[1]->dataType() != DataType::INT64) {
          return rejectAdmission(
              "sampling_penalties inputIds must be INT32 or INT64");
        }
        return sameShapeAndType(inputs[0], outputs[0]);
      }
      case VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P: {
        if (!inputCountOk || numOut != 1 || slot.args.numTArgs != 1) {
          return rejectAdmission(
              "typical_p_filter needs 1 input (logits) plus an optional INT32 "
              "token mask, 1 output, and 1 TArg (typicalP)");
        }
        return sameShapeAndType(inputs[0], outputs[0]);
      }
      case VulkanKernelRecipe::TOKEN_SAMPLE_XTC: {
        if (!inputCountOk || numOut != 1 || slot.args.numTArgs != 2 ||
            slot.args.numIArgs < 1) {
          return rejectAdmission(
              "xtc_filter needs 1 input (logits) plus an optional INT32 token "
              "mask, 1 output, 2 TArgs (xtcProbability, xtcThreshold), and "
              "IArgs (seed, optional policy tail)");
        }
        return sameShapeAndType(inputs[0], outputs[0]);
      }
      case VulkanKernelRecipe::TOKEN_SAMPLE_SELECT: {
        if (!inputCountOk || numOut != 1 || slot.args.numTArgs != 2 ||
            slot.args.numIArgs < 2) {
          return rejectAdmission(
              "token_sample needs 1 input (logits) plus an optional INT32 token "
              "mask, 1 output, 2 TArgs (temperature, topP), and IArgs (topK, "
              "seed, optional policy tail)");
        }
        // Same output contract as the CPU helper's shape function: a scalar
        // for rank-1 logits, [rows] otherwise.
        const bool scalarOut = outputs[0]->rankOf() == 0 && logitsRows == 1;
        const bool rowsOut = outputs[0]->rankOf() == 1 &&
                             outputs[0]->sizeAt(0) == logitsRows;
        if (!scalarOut && !rowsOut) {
          return rejectAdmission(
              "token_sample output must be a scalar (rank-1 logits) or rank-1 "
              "[rows] matching the logits' row count");
        }
        if (outputs[0]->dataType() != DataType::INT64) {
          return rejectAdmission("token_sample output must be INT64");
        }
        return true;
      }
      default:
        return rejectAdmission(
            "unrecognized token sampler recipe for VulkanLoweringContract::"
            "TOKEN_SAMPLER");
    }
  }

  // ── Einsum with a frozen equation ─────────────────────────────────────────
  if constexpr (Policy::einsum) {
    if (numIn < 1 || numIn > 15 || numOut != 1 || outputs[0] == nullptr ||
        slot.args.numIArgs != 0 || slot.args.numTArgs != 0 ||
        slot.args.numBArgs != 0 || slot.args.numDArgs != 0) {
      return false;
    }
    VulkanEinsumContract contract;
    std::string reason;
    if (!vulkanEinsumContract(slot, inputs, numIn, outputs[0], contract,
                              reason)) {
      return rejectAdmission(reason);
    }
    return true;
  }

  // ── Last-dimension-only top-k selection (rank-2 [rows, n] only) ───────────
  // The Java contract (SDNN.topK / TopK.java) is "largest k entries along the
  // LAST dimension" -- always one IArg (k) and one BArg (sorted), never a
  // dtype override. k is frozen from the IArg at record time, so the
  // block.width()==2 ("k as a second tensor input") native variant is
  // intentionally rejected here: a data-dependent k cannot be baked into a
  // recorded/replayed command buffer.
  if constexpr (Policy::topK) {
    if (numIn != 1 || numOut != 2 || slot.args.numIArgs != 1 ||
        slot.args.numBArgs != 1 || slot.args.numTArgs != 0 ||
        slot.args.numDArgs != 0 || slot.args.numSArgs != 0) {
      return false;
    }
    NDArray* x = inputs[0];
    NDArray* values = outputs[0];
    NDArray* indices = outputs[1];
    if (x == nullptr || values == nullptr || indices == nullptr ||
        x->rankOf() != 2 || values->rankOf() != 2 ||
        indices->rankOf() != 2 || values->dataType() != x->dataType() ||
        indices->dataType() != DataType::INT64) {
      return false;
    }
    const sd::LongType n = x->sizeAt(1);
    const sd::LongType k = slot.args.iArgs[0];
    if (k <= 0 || k > n || values->sizeAt(0) != x->sizeAt(0) ||
        indices->sizeAt(0) != x->sizeAt(0) || values->sizeAt(1) != k ||
        indices->sizeAt(1) != k) {
      return false;
    }
    return true;
  }

  // ── Last-dimension rank >= 1 layer norm with required gain ───────────────
  if constexpr (Policy::layerNorm) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || (numIn != 2 && numIn != 3) || numOut != 1 ||
        slot.args.numBArgs > 1 || slot.args.numDArgs != 0 ||
        slot.args.numSArgs != 0) {
      return false;
    }
    if (hasVulkanEmitterTrait(
            *emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER)) {
      if (slot.args.numIArgs != 0 || slot.args.numTArgs > 1) return false;
      const double epsilon =
          slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0e-5;
      if (!std::isfinite(epsilon) || epsilon <= 0.0) return false;
    } else {
      // layer_norm.cpp: iArgs are the normalized axes, gain/bias sit on
      // dimC = (bArg0 NCHW, default true) ? 1 : rank - 1. The row kernel
      // normalizes the last axis with gain/bias along it, so the single
      // axis and dimC must both be the last axis.
      const int rank = inputs[0]->rankOf();
      if (slot.args.numIArgs != 1 || slot.args.numTArgs != 0) return false;
      int64_t axis = -1;
      if (!normalizeAxis(slot.args.iArgs[0], rank, axis) ||
          axis != rank - 1) {
        return false;
      }
      const bool nchw = slot.args.numBArgs > 0 ? slot.args.bArgs[0] : true;
      const int dimC = nchw ? 1 : rank - 1;
      if (dimC != rank - 1) return false;
    }
    // fused_layer_norm (fused_llm_ops.cpp): rank >= 1, last axis.
    const int lnRank = inputs[0]->rankOf();
    if (lnRank < 1 || !sameShapeAndType(inputs[0], outputs[0])) {
      return false;
    }
    for (int i = 1; i < numIn; ++i) {
      if (inputs[i]->rankOf() != 1 ||
          inputs[i]->sizeAt(0) != inputs[0]->sizeAt(lnRank - 1)) {
        return false;
      }
    }
    return true;
  }

  // ── Static-axis gather (one dispatch for every axis) ─────────────────────
  if constexpr (Policy::gather) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || !usesIndexedLookupSchedule(*emitter) ||
        numIn != 2 || numOut != 1 || slot.args.numTArgs != 0 ||
        slot.args.numDArgs != 0 || slot.args.numSArgs != 0) {
      return false;
    }
    const bool modeLookup = usesModeIndexedLookupSchedule(*emitter);
    if (modeLookup) {
      if (slot.args.numIArgs != 1 || slot.args.numBArgs != 0 ||
          (slot.args.iArgs[0] != 0 && slot.args.iArgs[0] != 1)) {
        return false;
      }
    } else if (usesAxisIndexedLookupSchedule(*emitter)) {
      if (slot.args.numIArgs > 1 || slot.args.numBArgs > 1) return false;
    } else {
      return false;
    }
    int64_t axis = 0;
    if (!modeLookup && slot.args.numIArgs == 1 &&
        !normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
      return false;
    }
    // GatherToSpirv clamps each id into [0, table.dim(axis) - 1]; a table with
    // an empty gathered axis has nothing to clamp to, so it is never admitted.
    // Vector indices replace dim `axis`: out.shape = table.shape with
    // out.dim(axis) = indices.length, every other dim equal.
    // Every integer id dtype CUDA accepts (selectVulkanIndexStorage); ids
    // narrower than 64 bits clamp in i32, so the last table row must fit it.
    VulkanIndexStorage indexStorage;
    if (inputs[0]->rankOf() < 1 || axis < 0 || axis >= inputs[0]->rankOf() ||
        inputs[0]->sizeAt(axis) < 1 ||
        !selectVulkanIndexStorage(inputs[1]->dataType(), caps, indexStorage) ||
        (indexStorage.elementType != "i64" &&
         inputs[0]->sizeAt(axis) - 1 > std::numeric_limits<int32_t>::max()) ||
        inputs[1]->rankOf() != 1 ||
        outputs[0]->dataType() != inputs[0]->dataType() ||
        outputs[0]->rankOf() != inputs[0]->rankOf() ||
        outputs[0]->sizeAt(axis) != inputs[1]->sizeAt(0)) {
      return false;
    }
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (d != axis && outputs[0]->sizeAt(d) != inputs[0]->sizeAt(d)) return false;
    }
    return true;
  }

  // ── Static-axis concat ───────────────────────────────────────────────────
  if constexpr (Policy::concat) {
    if (numIn < 2 || numOut != 1 || slot.args.numIArgs != 1 ||
        slot.args.numTArgs != 0 || slot.args.numBArgs > 1 ||
        (slot.args.numBArgs == 1 && slot.args.bArgs[0]) ||
        slot.args.numDArgs != 0 || slot.args.numSArgs != 0) {
      return false;
    }
    const int rank = inputs[0]->rankOf();
    int64_t axis = -1;
    if (rank < 1 ||
        !normalizeAxis(slot.args.iArgs[0], rank, axis) ||
        outputs[0]->dataType() != inputs[0]->dataType() ||
        outputs[0]->rankOf() != rank) {
      return false;
    }

    sd::LongType concatenated = 0;
    for (int i = 0; i < numIn; ++i) {
      if (inputs[i]->dataType() != inputs[0]->dataType() ||
          inputs[i]->rankOf() != rank) {
        return false;

      }
      for (int d = 0; d < rank; ++d) {

        if (d != axis && inputs[i]->sizeAt(d) != inputs[0]->sizeAt(d)) {
          return false;
        }
      }
      concatenated += inputs[i]->sizeAt(axis);
    }
    for (int d = 0; d < rank; ++d) {
      const sd::LongType expected =
          d == axis ? concatenated : inputs[0]->sizeAt(d);
      if (outputs[0]->sizeAt(d) != expected) return false;
    }
    return true;
  }

  // ── transpose / permute ──────────────────────────────────────────────────
  // Only the static integer-argument form is recordable. A tensor-valued
  // permutation is a real runtime operand and is not represented by this emitter.
  if constexpr (Policy::transpose) {
    if (numIn != 1 || numOut != 1 || slot.args.numTArgs != 0 ||
        !hasNoBoolDtypeOrStringArgs(slot)) {
      return false;
    }
    sd::DataType dt = inputs[0]->dataType();
    if (outputs[0]->dataType() != dt) return false;
    int rank = inputs[0]->rankOf();
    if (rank < 2 || rank > 4 || outputs[0]->rankOf() != rank) return false;

    std::vector<int64_t> permutation;
    if (!permutationForSlot<Policy>(slot, rank, permutation)) return false;
    for (int d = 0; d < rank; ++d) {
      if (outputs[0]->sizeAt(d) != inputs[0]->sizeAt(permutation[d])) return false;
    }
    return true;
  }

  // ── Replay-safe constant generation ─────────────────────────────────────
  if constexpr (Policy::constant) {
    const auto* emitter = emitterForSlot(slot);
    const bool randomState =
        emitter != nullptr &&
        hasVulkanEmitterTrait(*emitter, VULKAN_EMITTER_TRAIT_RANDOM_STATE);
    if (emitter == nullptr ||
        (!randomState && emitter->argumentContract.alternativeCount == 0) ||
        (!randomState &&
         (!argumentContractMatchesSlot(
              *emitter, slot, numIn, numOut, outputs) ||
          !argumentContractValuesMatch(*emitter, slot)))) {
      return false;
    }
    if (randomState &&
        (numOut != 1 || !DataTypeUtils::isR(outputs[0]->dataType()) ||
         numIn > 8 || slot.args.numTArgs > 4)) {
      return false;
    }
    const bool customRandomState =
        emitter->recipe == VulkanKernelRecipe::NORMAL_RANDOM ||
        emitter->recipe == VulkanKernelRecipe::EXPONENTIAL_RANDOM ||
        emitter->recipe == VulkanKernelRecipe::BERNOULLI_RANDOM ||
        emitter->recipe == VulkanKernelRecipe::CUSTOM_UNIFORM_RANDOM;
    // Native custom distributions accept IEEE parameters. Their full-double
    // metadata is encoded below before conversion to output storage T.
    for (int i = 0; randomState && !customRandomState && i < slot.args.numTArgs; ++i) {
      if (!std::isfinite(slot.args.tArgs[i])) return false;
    }

    if (emitter->recipe == VulkanKernelRecipe::MIN_MAX_DATATYPE) {
      if (outputs[0]->rankOf() != 0) return false;
      const sd::DataType requested =
          DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0]));
      double value = 0.0;
      return outputs[0]->dataType() == requested &&
             supportedScalarLimit(
                 requested, slot.args.iArgs[1] != 0, value);
    }

    if (emitter->recipe == VulkanKernelRecipe::UNIFORM_RANDOM) {
      return numIn == 0 && DataTypeUtils::isR(outputs[0]->dataType());
    }

    if (emitter->recipe == VulkanKernelRecipe::RANDOM_GENERIC) {
      // VulkanKernelEmitterCatalog.cpp's buildLegacyCatalog() auto-registers
      // every RANDOM_OPS entry other than UniformDistribution (which has its
      // own dedicated recipe/check above) under this one generic recipe --
      // DropOut, DropOutInverted, ProbablisticMerge, Linspace, Choice,
      // GaussianDistribution, BernoulliDistribution, Binomial(Ex),
      // LogNormal, TruncatedNormal, AlphaDropOut, Exponential(Inv),
      // Poisson, Gamma. VulkanOpLowerings.cpp's constant-generation
      // RANDOM_GENERIC branch already implements the per-opNum math for all
      // of these (switched on nd4j.legacy_op_num, reading up to
      // slot.args.numTArgs distribution parameters via nd4j.random_argN and
      // up to 8 tensor operands via loadRandomInput), but this validation
      // function never had a clause admitting the recipe at all, so every
      // non-Uniform legacy random op (e.g. GaussianDistribution / opNum=6,
      // the op behind Nd4j.randn) was unconditionally rejected as
      // "not recordable" before reaching that already-working kernel. The
      // random-state preamble above has already bounded numOut/output
      // dtype/numIn/numTArgs/tArgs-finiteness for every VULKAN_EMITTER_TRAIT_
      // RANDOM_STATE emitter, including this one, so nothing further needs
      // checking here.
      return true;
    }

    const bool customNormal = emitter->recipe == VulkanKernelRecipe::NORMAL_RANDOM;
    const bool customExponential = emitter->recipe == VulkanKernelRecipe::EXPONENTIAL_RANDOM;
    const bool customBernoulli = emitter->recipe == VulkanKernelRecipe::BERNOULLI_RANDOM;
    const bool customUniform = emitter->recipe == VulkanKernelRecipe::CUSTOM_UNIFORM_RANDOM;
    if (customNormal || customExponential || customBernoulli || customUniform) {
      if (slot.args.numDArgs > 1 || slot.args.numSArgs != 0 ||
          (!customUniform && slot.args.numDArgs == 1 && slot.args.dArgs[0] != outputs[0]->dataType()) ||
          numIn < 1 || inputs[0]->rankOf() > 1 ||
          inputs[0]->lengthOf() != outputs[0]->rankOf()) return false;
      if (!customUniform)
        return numIn == 1 && slot.args.numIArgs == 0 &&
               slot.args.numTArgs == (customNormal ? 2 : 1) && slot.args.numBArgs == 0;
      // Seeded and integer-output uniform have distinct contracts; do not
      // change the shared generator stream or advertise them via float math.
      if (slot.args.numIArgs > 1 || slot.args.numBArgs != 0 ||
          (slot.args.numIArgs == 0 && outputs[0]->dataType() != sd::DataType::FLOAT32)) return false;
      if (slot.args.numIArgs == 1 &&
          (slot.args.iArgs[0] < std::numeric_limits<int>::min() ||
           slot.args.iArgs[0] > std::numeric_limits<int>::max() ||
           DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0])) != outputs[0]->dataType())) return false;
      if (slot.args.numTArgs == 2) return numIn == 1 ||
          (numIn == 3 && inputs[1]->dataType() == outputs[0]->dataType() &&
           inputs[2]->dataType() == outputs[0]->dataType());
      return slot.args.numTArgs == 0 && numIn == 3 &&
             inputs[1]->lengthOf() == 1 && inputs[2]->lengthOf() == 1 &&
             inputs[1]->dataType() == outputs[0]->dataType() &&
             inputs[2]->dataType() == outputs[0]->dataType();
    }

    if (emitter->recipe == VulkanKernelRecipe::EYE) {
      sd::DataType expectedType = sd::DataType::FLOAT32;
      if (slot.args.numTArgs == 1) {
        const double code = slot.args.tArgs[0];
        if (!std::isfinite(code) || std::floor(code) != code ||
            code < static_cast<double>(std::numeric_limits<int>::min()) ||
            code > static_cast<double>(std::numeric_limits<int>::max())) {
          return false;
        }
        expectedType = DataTypeUtils::fromInt(static_cast<int>(code));
      }
      if (!DataTypeUtils::isR(expectedType) ||
          outputs[0]->dataType() != expectedType) {
        return false;
      }
      const bool ordered = slot.args.iArgs[0] == -99 ||
                           slot.args.iArgs[0] == -102;
      const int parameterOffset = ordered ? 1 : 0;
      const int dimensionCount = slot.args.numIArgs - parameterOffset;
      if (dimensionCount < 1) return false;
      const char expectedOrder =
          ordered ? static_cast<char>(-slot.args.iArgs[0]) : 'c';
      if (outputs[0]->ordering() != expectedOrder) return false;
      std::vector<sd::LongType> expectedShape;
      if (dimensionCount > 2) {
        expectedShape.reserve(static_cast<size_t>(dimensionCount));
        for (int i = parameterOffset + 2; i < slot.args.numIArgs; ++i) {
          expectedShape.push_back(slot.args.iArgs[i]);
        }
      }
      const sd::LongType rows = slot.args.iArgs[parameterOffset];
      const sd::LongType columns =
          dimensionCount == 1 ? rows : slot.args.iArgs[parameterOffset + 1];
      expectedShape.push_back(rows);
      expectedShape.push_back(columns);
      if (outputs[0]->rankOf() != static_cast<int>(expectedShape.size())) {
        return false;
      }
      for (int d = 0; d < outputs[0]->rankOf(); ++d) {
        if (expectedShape[static_cast<size_t>(d)] <= 0 ||
            outputs[0]->sizeAt(d) != expectedShape[static_cast<size_t>(d)]) {
          return false;
        }
      }
      return true;
    }

    if (emitter->recipe == VulkanKernelRecipe::RANGE) {
      StaticRangeSpec range;
      if (outputs[0]->rankOf() != 1 || !readStaticRangeSpec(slot, range) ||
          outputs[0]->sizeAt(0) != range.length) {
        return false;
      }
      const sd::DataType outputType = outputs[0]->dataType();
      if (slot.args.numDArgs == 1) {
        if (slot.args.dArgs[0] != outputType) return false;
      } else if (range.integerArguments) {
        // This is the exact default chosen by range's shape function. INT64 is
        // deliberately left to the backend lane until its storage capability
        // is represented in VulkanDeviceCaps.
        if (range.integerLimit > std::numeric_limits<int32_t>::max() ||
            outputType != sd::DataType::INT32) {
          return false;
        }
      } else if (!DataTypeUtils::isR(outputType)) {
        return false;
      }

      if (DataTypeUtils::isR(outputType)) {
        // Frozen IArgs are serialized as f64 attributes before the storage
        // dtype conversion. Keep that metadata conversion exact for f16/f32.
        constexpr uint64_t kLargestExactlyRepresentableInteger =
            uint64_t{1} << 53;
        if (range.integerArguments && outputType != sd::DataType::DOUBLE &&
            (signedMagnitude(range.integerStart) >
                 kLargestExactlyRepresentableInteger ||
             signedMagnitude(range.integerDelta) >
                 kLargestExactlyRepresentableInteger)) {
          return false;
        }
        double maximum = 0.0;
        const double last =
            range.valueStart +
            range.valueDelta * static_cast<double>(range.length - 1);
        return supportedScalarLimit(outputType, true, maximum) &&
               std::isfinite(last) &&
               std::fabs(range.valueStart) <= maximum &&
               std::fabs(range.valueDelta) <= maximum &&
               std::fabs(last) <= maximum;
      }

      const long double convertedStart =
          std::trunc(static_cast<long double>(range.valueStart));
      const long double convertedDelta =
          std::trunc(static_cast<long double>(range.valueDelta));
      const long double convertedLast =
          convertedStart +
          convertedDelta * static_cast<long double>(range.length - 1);
      if (outputType == sd::DataType::INT32) {
        const long double lower =
            static_cast<long double>(std::numeric_limits<int32_t>::min());
        const long double upper =
            static_cast<long double>(std::numeric_limits<int32_t>::max());
        return convertedStart >= lower && convertedStart <= upper &&
               convertedDelta >= lower && convertedDelta <= upper &&
               convertedLast >= lower && convertedLast <= upper;
      }
      if (outputType == sd::DataType::UINT32) {
        const long double lowerDelta =
            static_cast<long double>(std::numeric_limits<int32_t>::min());
        const long double upper =
            static_cast<long double>(std::numeric_limits<uint32_t>::max());
        return convertedStart >= 0.0L && convertedStart <= upper &&
               convertedDelta >= lowerDelta && convertedDelta <= upper &&
               convertedLast >= 0.0L && convertedLast <= upper;
      }
      return false;
    }

    if (emitter->recipe == VulkanKernelRecipe::LIN_SPACE) {
      // NDArray::linspace evaluates start + step * e in double for every
      // output type; the kernel needs f64 arithmetic to produce its values.
      if (outputs[0]->rankOf() != 1 || !caps.fp64) {
        return false;
      }
      if (numIn == 3) {
        // The real tensor signature: start, step/end, count. Do not freeze
        // start/end/count into TArgs; the lowerer reads their device operands.
        const auto dtype = outputs[0]->dataType();
        return inputs[0]->lengthOf() == 1 && inputs[1]->lengthOf() == 1 &&
               vulkanDtypeBit(inputs[1]->dataType()) != VULKAN_DTYPE_FLOAT8 &&
               inputs[2]->lengthOf() == 1 && DataTypeUtils::isZ(inputs[2]->dataType()) &&
               !DataTypeUtils::isB(inputs[2]->dataType()) &&
               outputs[0]->sizeAt(0) > 0 && inputs[0]->dataType() == dtype &&
               (DataTypeUtils::isR(dtype) ||
                dtype == sd::DataType::INT32 || dtype == sd::DataType::UINT32);
      }
      // The argument form: lin_space.cpp takes start and step/end from
      // T_ARG(0..1) and the count from I_ARG(0) only when it has no inputs.
      if (numIn != 0 || slot.args.numIArgs < 1 || slot.args.numTArgs != 2) {
        return false;
      }
      const sd::LongType steps = slot.args.iArgs[0];
      const sd::DataType expectedType =
          slot.args.numDArgs == 1 ? slot.args.dArgs[0]
                                  : sd::DataType::FLOAT32;
      if (steps <= 0 || outputs[0]->sizeAt(0) != steps ||
          outputs[0]->dataType() != expectedType ||
          (!DataTypeUtils::isR(expectedType) &&
           expectedType != sd::DataType::INT32 &&
           expectedType != sd::DataType::UINT32)) {
        return false;
      }
      const double start = slot.args.tArgs[0];
      const double stepOrEnd = slot.args.tArgs[1];
      const bool endSpecified =
          slot.args.numBArgs > 0 && slot.args.bArgs[0];
      const double step =
          steps == 1
              ? 0.0
              : (endSpecified
                     ? (stepOrEnd - start) /
                           (static_cast<double>(steps) - 1.0)
                     : stepOrEnd);
      const double last =
          start + step * (static_cast<double>(steps) - 1.0);
      if (!std::isfinite(start) || !std::isfinite(stepOrEnd) ||
          !std::isfinite(step) || !std::isfinite(last)) {
        return false;
      }
      const double smallest = std::min(start, last);
      const double largest = std::max(start, last);
      if (expectedType == sd::DataType::INT32) {
        return smallest >=
                   static_cast<double>(std::numeric_limits<int32_t>::min()) &&
               largest <=
                   static_cast<double>(std::numeric_limits<int32_t>::max());
      }
      if (expectedType == sd::DataType::UINT32) {
        return smallest >= 0.0 &&
               largest <=
                   static_cast<double>(std::numeric_limits<uint32_t>::max());
      }
      return true;
    }

    if (emitter->recipe == VulkanKernelRecipe::RANK_OF ||
        emitter->recipe == VulkanKernelRecipe::SIZE_OF ||
        emitter->recipe == VulkanKernelRecipe::SIZE_AT) {
      const bool isSizeAt =
          emitter->recipe == VulkanKernelRecipe::SIZE_AT;
      if (outputs[0]->rankOf() != 0) {
        return false;
      }
      sd::LongType value = 0;
      if (isSizeAt) {
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
          return false;
        }
        value = inputs[0]->sizeAt(static_cast<int>(axis));
      } else {
        value = emitter->recipe == VulkanKernelRecipe::RANK_OF
                    ? static_cast<sd::LongType>(inputs[0]->rankOf())
                    : inputs[0]->lengthOf();
      }
      if (outputs[0]->dataType() == sd::DataType::INT32) {
        return value <= std::numeric_limits<int32_t>::max();
      }
      if (outputs[0]->dataType() == sd::DataType::UINT32) {
        return value >= 0 &&
               static_cast<uint64_t>(value) <=
                   std::numeric_limits<uint32_t>::max();
      }
      if (outputs[0]->dataType() == sd::DataType::INT64 ||
          outputs[0]->dataType() == sd::DataType::UINT64) {
        // rank()/lengthOf()/sizeAt() are already sd::LongType (int64_t), and
        // INT64 is this op's documented default output dtype (see
        // rank.cpp/size.cpp/size_at.cpp: "block.numD() > 0 ? D_ARG(0) :
        // sd::DataType::INT64"). The framework's 64-bit index/shape storage
        // path (VULKAN_DTYPE_INDEX / selectMlirIntegerTypes<int64_t>)
        // requires shaderInt64; reject honestly instead of silently
        // narrowing or falling back to a host path when it is unavailable.
        if (!caps.int64) return false;
        return outputs[0]->dataType() == sd::DataType::INT64 || value >= 0;
      }
      return DataTypeUtils::isR(outputs[0]->dataType());
    }

    if (emitter->recipe == VulkanKernelRecipe::SHAPE_OF) {
      if (inputs[0]->rankOf() < 1 || outputs[0]->rankOf() != 1 ||
          outputs[0]->sizeAt(0) != inputs[0]->rankOf()) {
        return false;
      }
      // shape_of's dtype override is OPTIONAL and carried as an I_ARG
      // (shape.cpp: "auto dtype = INT64; if (block.numI() > 0) dtype =
      // DataTypeUtils::fromInt(INT_ARG(0));"). Reading iArgs[0]
      // unconditionally when numIArgs == 0 reads past the real argument
      // list and wrongly rejects the op's default (no-iArg, INT64-output)
      // call style, which is the common one.
      const sd::DataType requested =
          slot.args.numIArgs > 0
              ? DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[0]))
              : sd::DataType::INT64;
      if (outputs[0]->dataType() != requested) {
        return false;
      }
      uint64_t largest = 0;
      switch (requested) {
        case sd::DataType::INT32:
          largest =
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
          break;
        case sd::DataType::UINT32:
          largest =
              static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
          break;
        case sd::DataType::INT64:
        case sd::DataType::UINT64:
          // Same shaderInt64 contract as RANK_OF/SIZE_OF/SIZE_AT above:
          // reject honestly rather than falling back to a host path.
          if (!caps.int64) return false;
          largest = std::numeric_limits<uint64_t>::max();
          break;
        default:
          return false;
      }
      for (int d = 0; d < inputs[0]->rankOf(); ++d) {
        const sd::LongType dimension = inputs[0]->sizeAt(d);
        if (dimension < 0 || static_cast<uint64_t>(dimension) > largest) {
          return false;
        }
      }
      return true;
    }

    if (emitter->recipe == VulkanKernelRecipe::ONE_HOT) {
      const sd::LongType depth = slot.args.iArgs[1];
      const int outputRank = inputs[0]->rankOf() + 1;
      int64_t axis = -1;
      if (depth <= 0 || depth > std::numeric_limits<int>::max() ||
          !normalizeAxis(slot.args.iArgs[0], outputRank, axis) ||
          outputs[0]->rankOf() != outputRank) {
        return false;
      }
      const sd::DataType expectedOutputType =
          slot.args.numDArgs == 1 ? slot.args.dArgs[0]
                                  : sd::DataType::FLOAT32;
      if (outputs[0]->dataType() != expectedOutputType) return false;
      for (int od = 0, id = 0; od < outputRank; ++od) {
        const sd::LongType expected =
            od == axis ? depth : inputs[0]->sizeAt(id++);
        if (outputs[0]->sizeAt(od) != expected) return false;
      }
      const double on =
          slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
      const double off =
          slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
      if (!std::isfinite(on) || !std::isfinite(off)) return false;
      if (expectedOutputType == sd::DataType::INT32) {
        const double lower =
            static_cast<double>(std::numeric_limits<int32_t>::min());
        const double upper =
            static_cast<double>(std::numeric_limits<int32_t>::max());
        return on >= lower && on <= upper && off >= lower && off <= upper;
      }
      if (expectedOutputType == sd::DataType::UINT32) {
        const double upper =
            static_cast<double>(std::numeric_limits<uint32_t>::max());
        return on >= 0.0 && on <= upper && off >= 0.0 && off <= upper;
      }
      return DataTypeUtils::isR(expectedOutputType);
    }

    if (emitter->recipe == VulkanKernelRecipe::FILL_AS) {
      const bool integerArgument = slot.args.numIArgs == 1;
      if (inputs[0]->dataType() != outputs[0]->dataType() ||
          inputs[0]->rankOf() != outputs[0]->rankOf()) {
        return false;
      }
      for (int d = 0; d < inputs[0]->rankOf(); ++d) {
        if (inputs[0]->sizeAt(d) != outputs[0]->sizeAt(d)) return false;
      }
      const double value =
          integerArgument ? static_cast<double>(slot.args.iArgs[0])
                          : slot.args.tArgs[0];
      if (!std::isfinite(value)) return false;
      const sd::DataType outputType = outputs[0]->dataType();
      if (DataTypeUtils::isR(outputType)) {
        constexpr uint64_t kLargestExactlyRepresentableInteger =
            uint64_t{1} << 53;
        if (integerArgument && outputType != sd::DataType::DOUBLE &&
            signedMagnitude(slot.args.iArgs[0]) >
                kLargestExactlyRepresentableInteger) {
          return false;
        }
        double maximum = 0.0;
        return supportedScalarLimit(outputType, true, maximum) &&
               std::fabs(value) <= maximum;
      }
      const long double converted =
          std::trunc(static_cast<long double>(value));
      if (outputType == sd::DataType::INT32) {
        return converted >= static_cast<long double>(
                                std::numeric_limits<int32_t>::min()) &&
               converted <= static_cast<long double>(
                                std::numeric_limits<int32_t>::max());
      }
      if (outputType == sd::DataType::UINT32) {
        return converted >= 0.0L &&
               converted <= static_cast<long double>(
                                std::numeric_limits<uint32_t>::max());
      }
      return false;
    }

    const bool structuralShapeGeneration =
        emitter->family == VulkanKernelFamily::CONSTANT_GENERATION &&
        hasVulkanOpTrait(
            *emitter, sd::ops::OP_TRAIT_CONSTANT_GENERATION |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
        vulkanInputIsStructuralIndex(*emitter, 0);
    if (structuralShapeGeneration) {
      const sd::DataType structuralType = inputs[0]->dataType();
      if (!DataTypeUtils::isZ(structuralType) ||
          DataTypeUtils::isB(structuralType) ||
          inputs[0]->lengthOf() != outputs[0]->rankOf()) {
        return false;
      }
      const char order = static_cast<char>(slot.args.iArgs[0]);
      return (order == 'c' || order == 'f') &&
             outputs[0]->ordering() == order &&
             DataTypeUtils::fromInt(static_cast<int>(slot.args.iArgs[1])) ==
                 outputs[0]->dataType();
    }

    if (inputs[0]->rankOf() != outputs[0]->rankOf()) return false;
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (inputs[0]->sizeAt(d) != outputs[0]->sizeAt(d)) return false;
    }
    if (emitter->recipe == VulkanKernelRecipe::ZEROS_AS) {
      return inputs[0]->dataType() == outputs[0]->dataType();
    }
    if (emitter->recipe != VulkanKernelRecipe::ONES_AS) return false;
    return slot.args.numDArgs == 1
               ? slot.args.dArgs[0] == outputs[0]->dataType()
               : inputs[0]->dataType() == outputs[0]->dataType();
  }

  // ── Static equal split / unstack with one multi-output pipeline ──────────
  if constexpr (Policy::split) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr ||
        !usesMultiOutputPartitionSchedule(*emitter) ||
        numIn != 1 || numOut < 1 || slot.args.numTArgs != 0 ||
        slot.args.numBArgs != 0 || slot.args.numDArgs != 0 ||
        slot.args.numSArgs != 0) {
      return false;
    }
    auto outputMatches = [&](NDArray* output,
                             const std::vector<sd::LongType>& shape) {
      if (output == nullptr || output->dataType() != inputs[0]->dataType() ||
          output->rankOf() != static_cast<int>(shape.size())) {
        return false;
      }
      for (int d = 0; d < output->rankOf(); ++d) {
        if (output->sizeAt(d) != shape[static_cast<size_t>(d)]) return false;
      }
      return true;
    };
    const bool preservesAxis =
        outputs[0] != nullptr &&
        outputs[0]->rankOf() == inputs[0]->rankOf();
    const bool removesAxis =
        outputs[0] != nullptr &&
        outputs[0]->rankOf() + 1 == inputs[0]->rankOf();
    if (!preservesAxis && !removesAxis) return false;
    if (preservesAxis) {
      if ((slot.args.numIArgs != 1 && slot.args.numIArgs != 2) ||
          slot.args.iArgs[0] != numOut || numOut <= 0) {
        return false;
      }
      int64_t axis = 0;
      if (slot.args.numIArgs == 2 &&
          !normalizeAxis(slot.args.iArgs[1], inputs[0]->rankOf(), axis)) {
        return false;
      }
      if (inputs[0]->sizeAt(static_cast<int>(axis)) % numOut != 0) {
        return false;
      }
      std::vector<sd::LongType> shape;
      shape.reserve(static_cast<size_t>(inputs[0]->rankOf()));
      for (int d = 0; d < inputs[0]->rankOf(); ++d) {
        shape.push_back(
            d == axis ? inputs[0]->sizeAt(d) / numOut
                      : inputs[0]->sizeAt(d));
      }
      for (int i = 0; i < numOut; ++i) {
        if (!outputMatches(outputs[i], shape)) return false;
      }
      return true;
    }
    if (slot.args.numIArgs != 1 && slot.args.numIArgs != 2) {
      return false;
    }
    int64_t axis = -1;
    if (!normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis) ||
        inputs[0]->sizeAt(static_cast<int>(axis)) != numOut ||
        (slot.args.numIArgs == 2 && slot.args.iArgs[1] != numOut)) {
      return false;
    }
    std::vector<sd::LongType> shape;
    shape.reserve(static_cast<size_t>(inputs[0]->rankOf() - 1));
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (d != axis) shape.push_back(inputs[0]->sizeAt(d));
    }
    for (int i = 0; i < numOut; ++i) {
      if (!outputMatches(outputs[i], shape)) return false;
    }
    return true;
  }

  // ── Replay-safe rank-N data movement ─────────────────────────────────────
  // Frozen integer arguments define static coordinate contracts. Runtime
  // index/control tensors remain descriptor bindings and are loaded by recipes
  // such as gather_nd and roll on every eager execution or replay.
  if constexpr (Policy::movement) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numOut != 1 ||
        slot.args.numTArgs != 0 || slot.args.numDArgs != 0 ||
        slot.args.numSArgs != 0) {
      return false;
    }

    auto sameShape = [](NDArray* lhs, NDArray* rhs) {
      if (lhs == nullptr || rhs == nullptr || lhs->rankOf() != rhs->rankOf()) {
        return false;
      }
      for (int d = 0; d < lhs->rankOf(); ++d) {
        if (lhs->sizeAt(d) != rhs->sizeAt(d)) return false;
      }
      return true;
    };
    auto samePayload = [&](NDArray* input) {
      return input != nullptr && outputs[0] != nullptr &&
             input->dataType() == outputs[0]->dataType();
    };
    auto checkedDimensionProduct = [](sd::LongType dimension,
                                      sd::LongType multiplier,
                                      sd::LongType& result) {
      if (dimension <= 0 || multiplier <= 0) return false;
      const uint64_t product = static_cast<uint64_t>(dimension) *
                               static_cast<uint64_t>(multiplier);
      if (product > static_cast<uint64_t>(
                        std::numeric_limits<sd::LongType>::max())) {
        return false;
      }
      result = static_cast<sd::LongType>(product);
      return true;
    };

    switch (emitter->recipe) {
      case VulkanKernelRecipe::GATHER_ND: {
        // Every integer id dtype gather_nd.cu accepts (selectVulkanIndexStorage);
        // the data-dim bound below keeps the i32 clamp of narrow ids exact.
        VulkanIndexStorage indexStorage;
        if (numIn != 2 || slot.args.numIArgs != 0 ||
            slot.args.numBArgs > 1 ||
            (slot.args.numBArgs == 1 && slot.args.bArgs[0]) ||
            !samePayload(inputs[0]) || inputs[0]->rankOf() < 1 ||
            inputs[1]->rankOf() < 1 ||
            !selectVulkanIndexStorage(inputs[1]->dataType(), caps,
                                      indexStorage)) {
          return false;
        }
        const int inputRank = inputs[0]->rankOf();
        const int indicesRank = inputs[1]->rankOf();
        const sd::LongType indexedRank = inputs[1]->sizeAt(indicesRank - 1);
        if (indexedRank <= 0 || indexedRank > inputRank) return false;
        for (sd::LongType d = 0; d < indexedRank; ++d) {
          if (inputs[0]->sizeAt(static_cast<int>(d)) <= 0 ||
              inputs[0]->sizeAt(static_cast<int>(d)) >
                  std::numeric_limits<int32_t>::max()) {
            return false;
          }
        }
        const int expectedRank =
            indicesRank - 1 + inputRank - static_cast<int>(indexedRank);
        if (outputs[0]->rankOf() != expectedRank) return false;
        int outputDimension = 0;
        for (int d = 0; d < indicesRank - 1; ++d, ++outputDimension) {
          if (outputs[0]->sizeAt(outputDimension) != inputs[1]->sizeAt(d)) {
            return false;
          }
        }
        for (int d = static_cast<int>(indexedRank); d < inputRank;
             ++d, ++outputDimension) {
          if (outputs[0]->sizeAt(outputDimension) != inputs[0]->sizeAt(d)) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::TILE: {
        if (numIn != 1 || !samePayload(inputs[0]) ||
            slot.args.numBArgs != 0 ||
            slot.args.numIArgs != inputs[0]->rankOf() ||
            outputs[0]->rankOf() != inputs[0]->rankOf()) {
          return false;
        }
        for (int d = 0; d < inputs[0]->rankOf(); ++d) {
          sd::LongType expected = 0;
          if (!checkedDimensionProduct(inputs[0]->sizeAt(d),
                                       slot.args.iArgs[d], expected) ||
              outputs[0]->sizeAt(d) != expected) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::REPEAT: {
        if (numIn != 1 || !samePayload(inputs[0]) ||
            slot.args.numBArgs != 0 || slot.args.numIArgs < 2 ||
            outputs[0]->rankOf() != inputs[0]->rankOf()) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[slot.args.numIArgs - 1], rank,
                           axis)) {
          return false;
        }
        const int repeatCount = slot.args.numIArgs - 1;
        if (repeatCount != 1 &&
            repeatCount != inputs[0]->sizeAt(static_cast<int>(axis))) {
          return false;
        }
        uint64_t repeatedSize = 0;
        if (repeatCount == 1) {
          sd::LongType expected = 0;
          if (!checkedDimensionProduct(
                  inputs[0]->sizeAt(static_cast<int>(axis)),
                  slot.args.iArgs[0], expected)) {
            return false;
          }
          repeatedSize = static_cast<uint64_t>(expected);
        } else {
          for (int i = 0; i < repeatCount; ++i) {
            if (slot.args.iArgs[i] < 0 ||
                repeatedSize >
                    static_cast<uint64_t>(
                        std::numeric_limits<sd::LongType>::max()) -
                        static_cast<uint64_t>(slot.args.iArgs[i])) {
              return false;
            }
            repeatedSize += static_cast<uint64_t>(slot.args.iArgs[i]);
          }
          if (repeatedSize == 0) return false;
        }
        for (int d = 0; d < rank; ++d) {
          const sd::LongType expected =
              d == axis ? static_cast<sd::LongType>(repeatedSize)
                        : inputs[0]->sizeAt(d);
          if (outputs[0]->sizeAt(d) != expected) return false;
        }
        return true;
      }
      case VulkanKernelRecipe::REVERSE: {
        if (numIn != 1 || !samePayload(inputs[0]) ||
            slot.args.numBArgs != 0 || !sameShape(inputs[0], outputs[0])) {
          return false;
        }
        std::set<int64_t> axes;
        for (int i = 0; i < slot.args.numIArgs; ++i) {
          int64_t axis = -1;
          if (!normalizeAxis(slot.args.iArgs[i], inputs[0]->rankOf(), axis)) {
            return false;
          }
          axes.insert(axis);
        }
        return true;
      }
      case VulkanKernelRecipe::ROLL: {
        const bool aliasesInput =
            inputs[0] == outputs[0] ||
            (inputs[0] != nullptr && outputs[0] != nullptr &&
             inputs[0]->dataBuffer() == outputs[0]->dataBuffer());
        if (numIn < 1 || numIn > 3 || !samePayload(inputs[0]) ||
            !sameShape(inputs[0], outputs[0]) || aliasesInput ||
            slot.args.numBArgs != 0) {
          return false;
        }
        if (numIn == 1) {
          if (slot.args.numIArgs < 1) return false;
          for (int i = 1; i < slot.args.numIArgs; ++i) {
            int64_t axis = -1;
            if (!normalizeAxis(slot.args.iArgs[i], inputs[0]->rankOf(), axis)) {
              return false;
            }
          }
          return true;
        }
        if (slot.args.numIArgs != 0 || inputs[1] == nullptr) return false;
        if (numIn == 2) return inputs[1]->lengthOf() == 1;
        return inputs[2] != nullptr &&
               inputs[1]->rankOf() == inputs[2]->rankOf() &&
               inputs[1]->lengthOf() == inputs[2]->lengthOf();
      }
      case VulkanKernelRecipe::SLICE: {
        if (numIn != 1 || !samePayload(inputs[0]) ||
            slot.args.numBArgs != 0 || inputs[0]->rankOf() < 1 ||
            slot.args.numIArgs < 2 * inputs[0]->rankOf()) {
          return false;
        }
        const int rank = inputs[0]->rankOf();
        std::vector<sd::LongType> sizes(static_cast<size_t>(rank));
        for (int d = 0; d < rank; ++d) {
          const sd::LongType begin = slot.args.iArgs[d];
          sd::LongType size = slot.args.iArgs[rank + d];
          const sd::LongType dimension = inputs[0]->sizeAt(d);
          if (begin < 0 || begin > dimension) return false;
          if (size == -1) size = dimension - begin;
          if (size <= 0 || size > dimension - begin) return false;
          sizes[static_cast<size_t>(d)] = size;
        }
        if (rank == 1 && sizes[0] == 1 && outputs[0]->rankOf() == 0) {
          return true;
        }
        if (outputs[0]->rankOf() != rank) return false;
        for (int d = 0; d < rank; ++d) {
          if (outputs[0]->sizeAt(d) != sizes[static_cast<size_t>(d)]) {
            return false;
          }
        }
        return true;
      }
      case VulkanKernelRecipe::STRIDED_SLICE: {
        if (numIn != 1 || !samePayload(inputs[0]) ||
            slot.args.numBArgs != 0) {
          return false;
        }
        std::vector<sd::LongType> denseIndices;
        std::vector<int> outputDimForInputDim;
        return resolveStridedSliceSlot(slot, inputs[0], outputs[0],
                                       denseIndices, outputDimForInputDim);
      }
      case VulkanKernelRecipe::STACK: {
        if (numIn < 1 || slot.args.numBArgs != 0 ||
            slot.args.numIArgs > 1 || !samePayload(inputs[0])) {
          return false;
        }
        const int inputRank = inputs[0]->rankOf();
        int64_t axis = 0;
        if (slot.args.numIArgs == 1 &&
            !normalizeAxis(slot.args.iArgs[0], inputRank + 1, axis)) {
          return false;
        }
        for (int i = 0; i < numIn; ++i) {
          if (!samePayload(inputs[i])) return false;
          if (sameShape(inputs[0], inputs[i])) continue;
          const bool scalarVectorOne =
              inputs[0]->lengthOf() == 1 && inputs[i]->lengthOf() == 1 &&
              ((inputs[0]->rankOf() == 0 && inputs[i]->rankOf() == 1) ||
               (inputs[0]->rankOf() == 1 && inputs[i]->rankOf() == 0));
          if (!scalarVectorOne) return false;
        }
        if (outputs[0]->rankOf() != inputRank + 1) return false;
        int sourceDimension = 0;
        for (int d = 0; d < outputs[0]->rankOf(); ++d) {
          const sd::LongType expected =
              d == axis ? static_cast<sd::LongType>(numIn)
                        : inputs[0]->sizeAt(sourceDimension++);
          if (outputs[0]->sizeAt(d) != expected) return false;
        }
        return true;
      }
      case VulkanKernelRecipe::TRIU: {
        return numIn == 1 && slot.args.numBArgs == 0 &&
               slot.args.numIArgs <= 1 && inputs[0]->rankOf() >= 2 &&
               samePayload(inputs[0]) && sameShape(inputs[0], outputs[0]);
      }
      case VulkanKernelRecipe::MERGE_MAX: {
        if (numIn < 1 || slot.args.numIArgs != 0 || slot.args.numBArgs != 0)
          return false;
        for (int i = 0; i < numIn; ++i) {
          if (!samePayload(inputs[i]) || !sameShape(inputs[i], outputs[0]))
            return false;
        }
        return true;
      }
      case VulkanKernelRecipe::TRIU_BP: {
        const int rank = inputs[0] == nullptr ? -1 : inputs[0]->rankOf();
        return numIn == 2 && slot.args.numBArgs == 0 &&
               slot.args.numIArgs <= 1 && (rank == 0 || rank >= 2) &&
               samePayload(inputs[0]) && samePayload(inputs[1]) &&
               sameShape(inputs[0], inputs[1]) &&
               sameShape(inputs[0], outputs[0]);
      }
      default:
        return false;
    }
  }

  if constexpr (Policy::multiOutputElementwise) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr ||
        !usesMultiOutputNormalizationSchedule(*emitter) ||
        numIn != 3 || numOut != 2 || inputs[0]->lengthOf() != 1 ||
        slot.args.numIArgs != 0 || slot.args.numTArgs > 1 ||
        !hasNoBoolDtypeOrStringArgs(slot) ||
        (slot.args.numTArgs == 1 && !std::isfinite(slot.args.tArgs[0])) ||
        !inputs[1]->isSameShape(inputs[2]) ||
        !inputs[1]->isSameShape(outputs[0]) ||
        !inputs[1]->isSameShape(outputs[1]) ||
        !DataTypeUtils::isR(outputs[0]->dataType()) ||
        !DataTypeUtils::isR(outputs[1]->dataType())) {
      return false;
    }
    return true;
  }

  if constexpr (Policy::reduction) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numOut != 1 || inputs[0] == nullptr ||
        inputs[0]->rankOf() < 1) {
      return false;
    }
    const bool reduce3 = emitter->recipe == VulkanKernelRecipe::REDUCE3;
    if ((reduce3 ? numIn != 2 : numIn != 1) ||
        (reduce3 && (inputs[1] == nullptr ||
                     !inputs[0]->isSameShape(inputs[1])))) {
      return false;
    }
    const bool indexReduction = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_INDEX_RESULT);
    const bool countReduction = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_COUNT_RESULT);
    const bool pNormReduction = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_P_NORM);
    if (reduce3) {
      if (!DataTypeUtils::isR(inputs[0]->dataType()) ||
          !DataTypeUtils::isR(inputs[1]->dataType()) ||
          !DataTypeUtils::isR(outputs[0]->dataType()) ||
          (slot.args.numTArgs > 1 && !reduce3ZeroAccumulatorSeeds(slot)) ||
          slot.args.numBArgs > 1 ||
          (slot.args.numTArgs == 1 &&
           !std::isfinite(slot.args.tArgs[0]))) {
        return false;
      }
    } else if (countReduction) {
      // MatchCondition's {compare, eps, mode} TArgs are checked by
      // reductionForSlot; the other counts take at most one.
      const bool matchConditionCount =
          vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType) ==
              VulkanLegacyOpFamily::REDUCE_LONG &&
          slot.legacy.legacyOpNum ==
              static_cast<int>(sd::reduce::MatchCondition);
      if (outputs[0]->dataType() != DataType::INT64 ||
          !DataTypeUtils::isR(inputs[0]->dataType()) ||
          slot.args.numBArgs > 1 ||
          (!matchConditionCount &&
           (slot.args.numTArgs > 1 ||
            (slot.args.numTArgs == 1 &&
             !std::isfinite(slot.args.tArgs[0]))))) {
        return false;
      }
    } else if (pNormReduction) {
      if (!DataTypeUtils::isR(inputs[0]->dataType()) ||
          !DataTypeUtils::isR(outputs[0]->dataType()) ||
          slot.args.numTArgs != 1 || slot.args.numBArgs > 1 ||
          !std::isfinite(slot.args.tArgs[0]) || slot.args.tArgs[0] <= 0.0) {
        return false;
      }
    }
    if (reduce3) {
      // Reduce3 always materializes a floating result, including integer input.
      if (!DataTypeUtils::isR(outputs[0]->dataType())) return false;
    } else if (indexReduction) {
      const auto outputType = outputs[0]->dataType();
      if (hasVulkanEmitterTrait(
              *emitter, VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION)) {
        // NativeOpExecutioner writes the caller's INT32/INT64 z, the same
        // index types the CPU and CUDA executioners accept.
        if ((outputType != DataType::INT32 &&
             outputType != DataType::INT64) ||
            slot.args.numDArgs != 0) {
          return false;
        }
        // The FirstIndex/LastIndex condition is evaluated in the float
        // domain; integer X would need CPU's truncated compare/eps.
        if ((hasVulkanEmitterTrait(*emitter,
                                   VULKAN_EMITTER_TRAIT_INDEX_FIRST) ||
             hasVulkanEmitterTrait(*emitter,
                                   VULKAN_EMITTER_TRAIT_INDEX_LAST)) &&
            !DataTypeUtils::isR(inputs[0]->dataType())) {
          return false;
        }
      } else if (slot.args.numDArgs == 0) {
        // Plain eager calls (e.g. Nd4j.argMax(array, dim)) never populate the
        // framework's dtype-override dArgs channel; they get the op's default
        // output dtype, which is INT64 for argmax/argmin/argamax/argamin --
        // the same INT32/INT64 pair the TAD_REDUCTION_PERMUTATION branch
        // above already accepts for the no-override case. Without this, every
        // un-overridden argmax/argmin call was rejected here before ever
        // reaching the SPIR-V emitter.
        if (outputType != DataType::INT32 && outputType != DataType::INT64) {
          return false;
        }
      } else if (slot.args.numDArgs != 1 ||
                 (outputType != DataType::INT32 &&
                  outputType != DataType::UINT32 &&
                  outputType != DataType::INT64 &&
                  outputType != DataType::UINT64) ||
                 slot.args.dArgs[0] != outputType) {
        // Every Java-side index-reduction constructor
        // (BaseDynamicCustomIndexReduction's addDArgument(DataType.INT64)
        // call, present in ALL its overloads -- see
        // nd4j-api/.../reduce/custom/BaseDynamicCustomIndexReduction.java)
        // always populates exactly one dArg carrying the requested output
        // dtype, and that default is INT64, not INT32/UINT32. Rejecting
        // INT64/UINT64 here made every plain eager
        // Nd4j.argMax(array, dim)/argMin/argamax/argamin call
        // ("numDArgs == 1" is the common case, not the "numDArgs == 0"
        // case the sibling branch above actually documents) fail with
        // "Vulkan eager metadata is not recordable for these operands"
        // before ever reaching the SPIR-V emitter, even though the emitter
        // and reductionForSlot()'s axis/shape contract both already support
        // an INT64 index output.
        return false;
      }
    } else if (countReduction) {
      // Legacy reduce-long always materializes the NativeOpExecutioner INT64
      // result, irrespective of the input storage type.
      if (outputs[0]->dataType() != DataType::INT64) return false;
    } else if (reductionProducesFloatingOutput(*emitter)) {
      if (!DataTypeUtils::isR(outputs[0]->dataType())) return false;
    } else if (hasVulkanEmitterTrait(
                   *emitter, VULKAN_EMITTER_TRAIT_BOOLEAN_RESULT)) {
      // Legacy reduce-bool writes the NativeOpExecutioner BOOL result; the
      // lowering folds each op's ops.h element predicate.
      if (outputs[0]->dataType() != DataType::BOOL) return false;
    } else if (outputs[0]->dataType() != inputs[0]->dataType()) {
      return false;
    }
    std::vector<int64_t> axes;
    bool keepDims = false;
    bool biasCorrected = false;
    if (hasVulkanEmitterTrait(*emitter, VULKAN_EMITTER_TRAIT_IMPLICIT_LAST_AXIS)) {
      if (slot.args.numIArgs > 1 || slot.args.numTArgs != 0 ||
          slot.args.numBArgs != 0 || slot.args.numSArgs != 0 ||
          !outputDataTypeArgumentsMatch(slot, outputs, numOut)) {
        return false;
      }
      axes.push_back(inputs[0]->rankOf() - 1);
      keepDims = slot.args.numIArgs == 0 || slot.args.iArgs[0] != 0;
    } else if (!reductionForSlot(
                   slot, inputs[0], *emitter, outputs, numOut,
                   axes, keepDims, biasCorrected)) {
      return false;
    }
    if (indexReduction) {
      // The selected element is reported as its linear index within the
      // reduced sub-array, so that sub-array's length must fit the output.
      sd::LongType reducedLength = 1;
      for (int64_t axis : axes) {
        reducedLength *= inputs[0]->sizeAt(static_cast<int>(axis));
      }
      if (outputs[0]->dataType() != DataType::INT64 &&
          reducedLength > std::numeric_limits<int32_t>::max()) {
        return false;
      }
    }
    return reductionOutputMatches(inputs[0], outputs[0], axes, keepDims);
  }

  return false;
}

template <typename Policy>
static bool validateVulkanOp(const NativeSlot& slot,
                             NDArray** inputs, int numIn,
                             NDArray** outputs, int numOut,
                             const VulkanDeviceCaps& caps) {
  if constexpr (Policy::constant) {
    if (numIn < 0 || (numIn > 0 &&
                      (inputs == nullptr || inputs[0] == nullptr))) {
      return false;
    }
  } else {
    if (numIn <= 0 || inputs == nullptr || inputs[0] == nullptr) {
      return false;
    }
  }
  return opIsRecordableTyped<Policy>(
      slot, inputs, numIn, outputs, numOut, caps);
}

template <typename Policy>
static bool vulkanDispatchGeometry(const NativeSlot& slot,
                                   NDArray** inputs, int numIn,
                                   NDArray** outputs, int numOut,
                                   const VulkanDeviceCaps& caps,
                                   DispatchGeometry& geometry) {
  geometry = {};
  if constexpr (Policy::matmul) {
    // Workgroup tiles of the block GEMV / tiled GEMM (planSlotMatmul), the
    // same grid stamped as nd4j.dispatch_grid on the carrier and clamped to
    // maxComputeWorkGroupCount (the kernels grid-stride over the tiles).
    VulkanMatmulCarrierPlan plan;
    if (planSlotMatmul(slot, inputs, numIn, outputs, numOut, caps, plan) !=
        1) {
      return false;
    }
    geometry.x = plan.grid[0];
    geometry.y = plan.grid[1];
    geometry.z = plan.grid[2];
  } else {
    (void)slot;
    (void)inputs;
    (void)numIn;
    (void)outputs;
    (void)numOut;
    (void)caps;
  }
  return true;
}

static bool validateOperandTypeContract(
    const VulkanKernelEmitterInfo& emitter, NDArray** inputs, int numIn,
    const VulkanDeviceCaps& caps) {
  const uint32_t scalarMask =
      emitter.operandTypeContract.scalar32InputMask;
  const uint32_t integer32Mask =
      emitter.operandTypeContract.integer32InputMask;
  const uint32_t integer64Mask =
      emitter.operandTypeContract.integer64InputMask;
  const uint32_t integerIndexMask =
      emitter.operandTypeContract.integerIndexInputMask;
  const uint32_t convertedMask =
      emitter.operandTypeContract.convertedInputMask;
  const uint32_t specialMask = scalarMask | integer32Mask | integer64Mask |
                               integerIndexMask | convertedMask;
  const uint32_t overlappingRoles =
      (scalarMask & integer32Mask) | (scalarMask & integer64Mask) |
      (scalarMask & integerIndexMask) | (integer32Mask & integer64Mask) |
      (integer32Mask & integerIndexMask) |
      (integer64Mask & integerIndexMask) |
      (convertedMask &
       (scalarMask | integer32Mask | integer64Mask | integerIndexMask));
  // The role masks name input POSITIONS (per group for grouped emitters); they
  // do not bound how many inputs one kernel binds. That bound is the device's
  // storage-buffer descriptor limit, enforced at admission (validateCatalogOp)
  // and pipeline creation, never a fixed count here.
  if (numIn < 0 || overlappingRoles != 0) return false;

  bool haveUniformSpecialType = false;
  std::string uniformSpecialType;
  bool uniformSpecialUnsigned = false;
  for (int i = 0; i < numIn; ++i) {
    const unsigned position =
        vulkanOperandRolePosition(emitter, static_cast<unsigned>(i));
    if (position >= kVulkanOperandRoleMaskBits) continue;
    const uint32_t bit = uint32_t{1} << position;
    if ((specialMask & bit) == 0) continue;
    std::string storage;
    std::string scalarType;
    bool isUnsigned = false;
    if (inputs == nullptr || inputs[i] == nullptr ||
        !selectMlirScalarTypes(inputs[i]->dataType(), caps, storage,
                               scalarType, isUnsigned) ||
        // Integer roles bind the buffer at its storage width; a narrow
        // integer has an i32 accumulator but i8/i16 storage and must not
        // satisfy an i32/i64 role.
        ((integer32Mask & bit) != 0 && storage != "i32") ||
        ((integer64Mask & bit) != 0 && storage != "i64") ||
        ((integerIndexMask & bit) != 0 && storage != "i32" &&
         storage != "i64") ||
        ((scalarMask & bit) != 0 && scalarType != "i32" &&
         scalarType != "f32" && scalarType != "f64")) {
      return false;
    }
    if (emitter.operandTypeContract.requireUniformSpecialInputs) {
      if (!haveUniformSpecialType) {
        haveUniformSpecialType = true;
        uniformSpecialType = storage;
        uniformSpecialUnsigned = isUnsigned;
      } else if (storage != uniformSpecialType ||
                 isUnsigned != uniformSpecialUnsigned) {
        return false;
      }
    }
  }
  return true;
}

// Training kernels (BROADCAST_BINARY_BP, MATMUL_BP, WEIGHTED_LOSS_GRAD,
// OPTIMIZER_UPDATER) launch a one-dimensional grid. Admission rejects a grid
// the device cannot launch instead of letting the dispatch fail or wrap.
// maxComputeWorkGroupCount[0] == 0 means "not queried yet", not a limit.
static bool trainingGridAdmitted(const NativeSlot& slot,
                                 NDArray** inputs, int numIn,
                                 NDArray** outputs, int numOut,
                                 const VulkanDeviceCaps& caps) {
  DispatchGeometry geometry;
  if (!catalogDispatchGeometry(slot, inputs, numIn, outputs, numOut, caps,
                               geometry)) {
    return rejectAdmission(
        "training kernel dispatch grid is empty or exceeds 2^32-1 "
        "invocations");
  }
  const uint32_t gridLimitX = caps.maxComputeWorkGroupCount[0];
  if (gridLimitX != 0 && geometry.x > gridLimitX) {
    return rejectAdmission(
        "training kernel grid " + std::to_string(geometry.x) +
        " exceeds this device's maxComputeWorkGroupCount[0] (" +
        std::to_string(gridLimitX) + ")");
  }
  return true;
}

static bool validateCatalogOp(const NativeSlot& slot,
                              NDArray** inputs, int numIn,
                              NDArray** outputs, int numOut,
                              const VulkanDeviceCaps& caps) {
  const auto* emitter = emitterForSlot(slot);
  const bool zeroInputConstant =
      emitter != nullptr &&
      emitter->family == VulkanKernelFamily::CONSTANT_GENERATION &&
      numIn == 0;
  if (emitter == nullptr || numIn < 0 ||
      (!zeroInputConstant &&
       (numIn == 0 || inputs == nullptr || inputs[0] == nullptr)) ||
      numOut <= 0 || outputs == nullptr || outputs[0] == nullptr) {
    return false;
  }
  const uint32_t payloadDtypeSupport = vulkanPayloadDtypeSupport(*emitter, slot);
  const uint32_t inputDtypeSupport = vulkanInputDtypeSupport(*emitter, slot);
  for (int i = 0; i < numIn; ++i) {
    if (inputs[i] == nullptr) return false;
    // Reduction BP never binds or loads x's payload in a stage. Its native
    // ANY contract supplies geometry, not an arithmetic/storage capability.
    if (i == 0 &&
        (emitter->recipe == VulkanKernelRecipe::GENERAL_REDUCE_SUM_BP ||
         emitter->recipe == VulkanKernelRecipe::GENERAL_REDUCE_MEAN_BP)) continue;
    if (vulkanInputIsStructuralIndex(*emitter,
                                     static_cast<unsigned>(i))) {
      // dtypeSupport describes values consumed by the generated kernel.
      // Structural indices remain bound descriptor metadata but are never
      // loaded, so validate their framework type role instead of applying
      // payload/device arithmetic capabilities.
      const sd::DataType structuralType = inputs[i]->dataType();
      const bool customRandomShape = i == 0 &&
          (emitter->recipe == VulkanKernelRecipe::NORMAL_RANDOM ||
           emitter->recipe == VulkanKernelRecipe::EXPONENTIAL_RANDOM ||
           emitter->recipe == VulkanKernelRecipe::BERNOULLI_RANDOM);
      if ((!DataTypeUtils::isZ(structuralType) &&
           !(customRandomShape && DataTypeUtils::isR(structuralType))) ||
          DataTypeUtils::isB(structuralType)) {
        return false;
      }
      continue;
    }
    if (vulkanInputUsesScalar32Storage(*emitter, static_cast<unsigned>(i)) ||
        vulkanInputUsesInteger32Storage(*emitter, static_cast<unsigned>(i)) ||
        vulkanInputUsesInteger64Storage(*emitter, static_cast<unsigned>(i)) ||
        vulkanInputUsesIntegerIndexStorage(*emitter,
                                           static_cast<unsigned>(i)) ||
        vulkanInputUsesConvertedStorage(*emitter, static_cast<unsigned>(i))) {
      // Operand-role inputs (scalar/i32/i64/index/converted) are typed by their role,
      // not by the emitter's payload dtypes; validateOperandTypeContract
      // below checks their storage width.
      continue;
    }
    const uint32_t dtype = vulkanDtypeBit(inputs[i]->dataType());
    if (dtype == VULKAN_DTYPE_NONE || (inputDtypeSupport & dtype) == 0) {
      return rejectAdmission("input " + std::to_string(i) +
                             " dtype is outside the emitter's input dtypes (" +
                             describeOperand(inputs[i]) + ")");
    }
  }
  // Narrow integer results are truncated from the i32 accumulator exactly as
  // narrow inputs are widened into it.
  const uint32_t outputDtypeSupport =
      vulkanOutputDtypeSupport(*emitter) |
      (payloadDtypeSupport & VULKAN_DTYPE_NARROW_INT);
  for (int i = 0; i < numOut; ++i) {
    if (outputs[i] == nullptr) return false;
    const uint32_t dtype = vulkanDtypeBit(outputs[i]->dataType());
    if (dtype == VULKAN_DTYPE_NONE || (outputDtypeSupport & dtype) == 0) {
      return rejectAdmission("output " + std::to_string(i) +
                             " dtype is outside the emitter's output dtypes (" +
                             describeOperand(outputs[i]) + ")");
    }
  }
  if (!validateOperandTypeContract(*emitter, inputs, numIn, caps)) {
    return rejectAdmission(
        "an operand-role input (scalar/i32/i64/index) has an incompatible "
        "storage type");
  }
  // A single-module kernel binds each of its operands as one compute-stage
  // storage buffer of one descriptor set, so its operand count is bounded by
  // the device's queried storage-buffer limits -- never by a fixed count.
  // Stage-planned contracts (GENERAL_STAGES, CONVOLUTION) bind a few buffers
  // per stage, whatever the op's operand count, and are bounded per stage at
  // pipeline creation instead.
  if (emitter->loweringContract != VulkanLoweringContract::GENERAL_STAGES &&
      emitter->loweringContract != VulkanLoweringContract::CONVOLUTION) {
    const uint32_t bindingLimit = vulkanMaxStorageBuffersPerDispatch(caps);
    const uint64_t operandBindings = static_cast<uint64_t>(numIn) +
                                     static_cast<uint64_t>(numOut);
    if (bindingLimit != 0 && operandBindings > bindingLimit && !caps.bufferDeviceAddress) {
      return rejectAdmission(
          std::to_string(operandBindings) +
          " operand bindings exceed the device's storage-buffer descriptor "
          "limit (" + std::to_string(bindingLimit) + ")");
    }
  }
  // Catalogue rank bounds describe the primary input contract. Zero-input
  // constant generators use their output rank instead.
  const int rank = zeroInputConstant ? outputs[0]->rankOf()
                                     : inputs[0]->rankOf();
  if (rank < emitter->minimumRank ||
      (emitter->maximumRank >= 0 && rank > emitter->maximumRank)) {
    return false;
  }
  if (emitter->family == VulkanKernelFamily::ELEMENTWISE_UNARY &&
      !usesContractMovementSchedule(*emitter) &&
      !unaryArgumentsMatch(*emitter, slot, numIn, outputs, numOut)) {
    return false;
  }

  if (usesStructuredComputeSchedule(*emitter)) {
    return validateVulkanOp<StructuredComputePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }

  switch (emitter->loweringContract) {
    case VulkanLoweringContract::SOFTMAX:
      return validateVulkanOp<SoftmaxPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::LAYER_NORM:
      return validateVulkanOp<LayerNormPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::TOP_K:
      return validateVulkanOp<TopKPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::PREFIX_SCAN:
      return validateVulkanOp<PrefixScanPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::EINSUM:
      return validateVulkanOp<EinsumPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::WEIGHTED_LOSS:
      return validateVulkanOp<WeightedLossPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::BROADCAST_BINARY_BP:
      return validateVulkanOp<BroadcastBinaryBpPolicy>(
                 slot, inputs, numIn, outputs, numOut, caps) &&
             trainingGridAdmitted(slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::MATMUL_BP:
      return validateVulkanOp<MatmulBpPolicy>(
                 slot, inputs, numIn, outputs, numOut, caps) &&
             trainingGridAdmitted(slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::WEIGHTED_LOSS_GRAD:
      return validateVulkanOp<WeightedLossGradPolicy>(
                 slot, inputs, numIn, outputs, numOut, caps) &&
             trainingGridAdmitted(slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::OPTIMIZER_UPDATER:
      return validateVulkanOp<OptimizerUpdaterPolicy>(
                 slot, inputs, numIn, outputs, numOut, caps) &&
             trainingGridAdmitted(slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::TOKEN_SAMPLER: {
      // Token-sampler stages (sampling_penalties, typical_p_filter,
      // xtc_filter, token_sample) dispatch one workgroup per row and
      // grid-stride over rows (nd4j.sampler_grid is clamped to
      // maxComputeWorkGroupCount[0] at record time), so any row count is
      // recordable -- the same contract as the CUDA launches, which stride
      // their grid over the batch. The per-recipe arity/rank/dtype contract
      // lives in opIsRecordableTyped<TokenSamplerPolicy>'s
      // `if constexpr (Policy::tokenSampler)` branch, dispatched by
      // contractEmitter->recipe there.
      return validateVulkanOp<TokenSamplerPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    }
    case VulkanLoweringContract::SORT:
      // All six legacy_sort descriptors: arity, TAD dimensions, dtype,
      // view/alias and 32-bit index admission live in
      // opIsRecordableTyped<SortPolicy> (vulkanLegacySortLayout).
      return validateVulkanOp<SortPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::CONVOLUTION:
      // Convolution / pooling / resize: the stage plan recordConvolutionStages
      // records (planVulkanConvolution) is the admission contract.
      return vulkanConvolutionAdmitted(slot, inputs, numIn, outputs, numOut,
                                       caps);
    case VulkanLoweringContract::GENERAL_STAGES:
      // General multi-stage ops: the stage plan recordGeneralOpStages
      // records (vulkanGeneralOpPlan) is the admission contract.
      return vulkanGeneralOpAdmitted(slot, inputs, numIn, outputs, numOut,
                                     caps);
    case VulkanLoweringContract::FUSED_LLM:
    case VulkanLoweringContract::DEFAULT:
    case VulkanLoweringContract::LINEAR_COPY:
    case VulkanLoweringContract::INDEXED_TAD_MOVEMENT:
    case VulkanLoweringContract::TRIANGULAR_SOLVE:
      break;
  }

  if (usesBatchedMatrixListSchedule(*emitter)) {
    return validateVulkanOp<BatchedMatrixListPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesIndexedTadMovementSchedule(*emitter)) {
    return validateVulkanOp<IndexedTadMovementPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesContractMovementSchedule(*emitter)) {
    return validateVulkanOp<ContractMovementPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesRowwiseEpsilonNormalizationSchedule(*emitter)) {
    return validateVulkanOp<RmsNormPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesMultiOutputNormalizationSchedule(*emitter)) {
    return validateVulkanOp<MultiOutputElementwisePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesCachedRotarySchedule(*emitter)) {
    return validateVulkanOp<RopePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesRankPermutationSchedule(*emitter)) {
    if (usesDefaultReversePermutationSchedule(*emitter)) {
      return validateVulkanOp<TransposePolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    }
    return validateVulkanOp<PermutePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }

  switch (emitter->family) {
    case VulkanKernelFamily::MATMUL:
      return validateVulkanOp<MatmulPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::ELEMENTWISE_BINARY:
      return validateVulkanOp<BinaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::ELEMENTWISE_UNARY:
      return validateVulkanOp<UnaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::COMPARISON:
    case VulkanKernelFamily::LOGICAL:
      if (emitter->recipe == VulkanKernelRecipe::BOOLEAN_NOT) {
        return validateVulkanOp<UnaryPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      return validateVulkanOp<BinaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::TERNARY:
      return validateVulkanOp<TernaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::NORMALIZATION:
      return false;
    case VulkanKernelFamily::DATA_MOVEMENT:
      if (usesIndexedLookupSchedule(*emitter)) {
        return validateVulkanOp<GatherPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      if (usesVariadicAxisConcatSchedule(*emitter)) {
        return validateVulkanOp<ConcatPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      if (usesMultiOutputPartitionSchedule(*emitter)) {
        return validateVulkanOp<SplitPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      return validateVulkanOp<MovementPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::REDUCTION:
      return validateVulkanOp<ReductionPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::CONSTANT_GENERATION:
      return validateVulkanOp<ConstantPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::CAST:
      return validateVulkanOp<UnaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::UNKNOWN:
    case VulkanKernelFamily::ATTENTION:
      return false;
  }
  return false;
}

// Block-per-row kernels (norms, softmax, reductions, index reductions,
// prefix scans): the CUDA block size clamped to this device, with room for
// the widest per-invocation reduction state in workgroup memory.
static int64_t vulkanRowWorkgroupSize(const VulkanDeviceCaps& caps) {
  return vulkanWorkgroupSize(caps, kVulkanRowPreferredWorkgroupSize,
                             kVulkanRowScratchBytesPerInvocation);
}

// Carrier attribute the row lowerings read back (readRowWorkgroupSize in
// VulkanOpLowerings.cpp); being MLIR text it is part of the pipeline key.
static std::string rowWorkgroupSizeAttr(const VulkanDeviceCaps& caps) {
  return ", nd4j.workgroup_size = " +
         std::to_string(static_cast<long long>(vulkanRowWorkgroupSize(caps))) +
         " : i64";
}

// Workgroup count of a block-per-row kernel over rows x rowLength: the same
// vulkanRowSchedule the lowering plans from nd4j.workgroup_size, so the
// vkCmdDispatch count equals the gpu.launch grid. The grid never exceeds the
// Vulkan-guaranteed group count; the kernels grid-stride beyond it.
static bool rowKernelGeometry(uint64_t rows, uint64_t rowLength,
                              const VulkanDeviceCaps& caps,
                              DispatchGeometry& geometry) {
  if (rows == 0 || rows > static_cast<uint64_t>(INT64_MAX) ||
      rowLength > static_cast<uint64_t>(INT64_MAX)) {
    return false;
  }
  const VulkanRowSchedule schedule = vulkanRowSchedule(
      static_cast<int64_t>(rows), static_cast<int64_t>(rowLength),
      vulkanRowWorkgroupSize(caps));
  geometry = {};
  geometry.x = static_cast<uint32_t>(schedule.gridX);
  return true;
}

// emitCatalogOp's carrier chain after the structured-compute route and the
// dedicated-contract switch, in emitCatalogOp's order. FAMILY means the slot
// falls through to the per-family switch.
enum class CatalogScheduleCarrier {
  NONE,  // structured compute or a dedicated-contract policy
  BATCHED_MATRIX_LIST,
  INDEXED_TAD_MOVEMENT,
  CONTRACT_MOVEMENT,
  ROWWISE_NORMALIZATION,
  MULTI_OUTPUT_NORMALIZATION,
  CACHED_ROTARY,
  RANK_PERMUTATION,
  FAMILY
};

static CatalogScheduleCarrier catalogScheduleCarrier(
    const VulkanKernelEmitterInfo& emitter) {
  if (usesStructuredComputeSchedule(emitter)) {
    return CatalogScheduleCarrier::NONE;
  }
  switch (emitter.loweringContract) {
    case VulkanLoweringContract::FUSED_LLM:
    case VulkanLoweringContract::DEFAULT:
    case VulkanLoweringContract::LINEAR_COPY:
    case VulkanLoweringContract::INDEXED_TAD_MOVEMENT:
    case VulkanLoweringContract::TRIANGULAR_SOLVE:
      break;
    default:
      return CatalogScheduleCarrier::NONE;
  }
  if (usesBatchedMatrixListSchedule(emitter)) {
    return CatalogScheduleCarrier::BATCHED_MATRIX_LIST;
  }
  if (usesIndexedTadMovementSchedule(emitter)) {
    return CatalogScheduleCarrier::INDEXED_TAD_MOVEMENT;
  }
  if (usesContractMovementSchedule(emitter)) {
    return CatalogScheduleCarrier::CONTRACT_MOVEMENT;
  }
  if (usesRowwiseEpsilonNormalizationSchedule(emitter)) {
    return CatalogScheduleCarrier::ROWWISE_NORMALIZATION;
  }
  if (usesMultiOutputNormalizationSchedule(emitter)) {
    return CatalogScheduleCarrier::MULTI_OUTPUT_NORMALIZATION;
  }
  if (usesCachedRotarySchedule(emitter)) {
    return CatalogScheduleCarrier::CACHED_ROTARY;
  }
  if (usesRankPermutationSchedule(emitter)) {
    return CatalogScheduleCarrier::RANK_PERMUTATION;
  }
  return CatalogScheduleCarrier::FAMILY;
}

// emitCatalogOp's route to the ReductionPolicy carrier lowered by
// ReduceNDToSpirv; REDUCTION is also the inert family of several contracts
// (TOP_K, EINSUM, TOKEN_SAMPLER, SORT, training kernels) that never reach it.
static bool routesToReductionCarrier(const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::REDUCTION &&
         catalogScheduleCarrier(emitter) == CatalogScheduleCarrier::FAMILY;
}

// emitCatalogOp's route to the GatherPolicy / MovementPolicy carriers lowered
// by GatherToSpirv and the generic DataMovementToSpirv switch (gather,
// embedding_lookup, gather_nd, tile, repeat, reverse, roll, slice,
// strided_slice, stack, triu, triu_bp). Both lower to a grid-stride launch
// over the output elements, never one workgroup per element.
static bool routesToGridStrideMovementCarrier(
    const VulkanKernelEmitterInfo& emitter) {
  if (emitter.family != VulkanKernelFamily::DATA_MOVEMENT ||
      catalogScheduleCarrier(emitter) != CatalogScheduleCarrier::FAMILY) {
    return false;
  }
  return usesIndexedLookupSchedule(emitter) ||
         (!usesVariadicAxisConcatSchedule(emitter) &&
          !usesMultiOutputPartitionSchedule(emitter));
}

// Sum of the element counts of arrays[0..count): the domain of a multi-range
// grid-stride launch. False for null/negative lengths or uint32 overflow.
static bool totalElementCount(NDArray** arrays, int count, uint64_t& total) {
  if (arrays == nullptr || count < 1) return false;
  constexpr uint64_t kMaxElements =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
  total = 0;
  for (int i = 0; i < count; ++i) {
    if (arrays[i] == nullptr || arrays[i]->lengthOf() < 0) return false;
    const uint64_t length = static_cast<uint64_t>(arrays[i]->lengthOf());
    if (length > kMaxElements || total > kMaxElements - length) return false;
    total += length;
  }
  return true;
}

// Element domain of emitCatalogOp's other grid-stride movement/copy carriers:
// the indexed-TAD pull (pullRows), contract movement (linear/same-shape copy,
// flatten concat, output-shape broadcast, split_v axis partition), rank
// permutation, variadic concat, split/unstack and constant generation. Each
// carrier stamps nd4j.workgroup_size and its lowering (IndexedTadMovement-,
// lowerContractMovement, Transpose-, Concat-, DataMovementToSpirv) opens
// beginElementwiseGridLaunch over exactly this many elements, so eager and
// replay dispatch the same vulkanRowSchedule(elements, 1) grid.
// Returns 0 when the slot routes elsewhere, -1 when the domain is invalid, 1
// with `elements` set otherwise.
static int gridStrideCopyElements(const VulkanKernelEmitterInfo& emitter,
                                  NDArray** inputs, int numIn,
                                  NDArray** outputs, int numOut,
                                  uint64_t& elements) {
  auto outputLength = [&]() {
    if (outputs[0]->lengthOf() <= 0) return -1;
    elements = static_cast<uint64_t>(outputs[0]->lengthOf());
    return 1;
  };
  switch (catalogScheduleCarrier(emitter)) {
    case CatalogScheduleCarrier::INDEXED_TAD_MOVEMENT:
      // The pull writes each output once. legacy_shuffle is not on this
      // carrier: it records GENERAL_STAGES pack/unpack grid-stride stages.
      return emitter.recipe == VulkanKernelRecipe::PULL_INDEXED_TADS
                 ? outputLength()
                 : 0;
    case CatalogScheduleCarrier::CONTRACT_MOVEMENT:
      // lowerContractMovement's branch order.
      if (emitter.loweringContract == VulkanLoweringContract::LINEAR_COPY) {
        if (usesSameShapeCopySchedule(emitter)) {
          // One grid-stride range per destination (a single destination
          // unless pairwise multi-destination).
          return totalElementCount(outputs, numOut, elements) && elements > 0
                     ? 1
                     : -1;
        }
        return outputLength();
      }
      if (usesLinearConcatSchedule(emitter) ||
          usesOutputShapeBroadcastSchedule(emitter)) {
        return outputLength();
      }
      if (usesAxisPartitionSchedule(emitter)) {
        if (inputs == nullptr || numIn < 1 || inputs[0] == nullptr ||
            inputs[0]->lengthOf() <= 0) {
          return -1;
        }
        elements = static_cast<uint64_t>(inputs[0]->lengthOf());
        return 1;
      }
      return 0;
    case CatalogScheduleCarrier::RANK_PERMUTATION:
      return outputLength();
    case CatalogScheduleCarrier::FAMILY:
      if (emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
          !usesIndexedLookupSchedule(emitter) &&
          (usesVariadicAxisConcatSchedule(emitter) ||
           usesMultiOutputPartitionSchedule(emitter))) {
        // Concat: one range per input inside an output-sized launch.
        // Split/unstack: every invocation writes one coordinate of all
        // equal-shaped outputs, so the domain is outputs[0].
        return outputLength();
      }
      if (emitter.family == VulkanKernelFamily::CONSTANT_GENERATION) {
        return outputLength();
      }
      return 0;
    default:
      return 0;
  }
}

// Rows x row length of a reduction carrier: one row per output element, the
// row being the reduced sub-space. Uses the same axis decoding as the
// carrier emitter (reductionForSlot / the implicit last axis).
static bool reductionRowShape(const NativeSlot& slot,
                              const VulkanKernelEmitterInfo& emitter,
                              NDArray** inputs, int numIn, NDArray** outputs,
                              int numOut, uint64_t& rows,
                              uint64_t& rowLength) {
  if (inputs == nullptr || numIn < 1 || inputs[0] == nullptr ||
      outputs == nullptr || numOut < 1 || outputs[0] == nullptr) {
    return false;
  }
  NDArray* input = inputs[0];
  const int rank = input->rankOf();
  std::vector<int64_t> axes;
  bool keepDims = false;
  bool biasCorrected = false;
  if (emitter.recipe != VulkanKernelRecipe::REDUCE3 &&
      hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_IMPLICIT_LAST_AXIS)) {
    axes.push_back(rank - 1);
  } else if (!reductionForSlot(slot, input, emitter, outputs, numOut, axes,
                               keepDims, biasCorrected)) {
    return false;
  }
  if (axes.empty()) {
    for (int d = 0; d < rank; ++d) axes.push_back(d);
  }
  rowLength = 1;
  for (int64_t rawAxis : axes) {
    const int64_t axis = rawAxis < 0 ? rawAxis + rank : rawAxis;
    if (axis < 0 || axis >= rank) return false;
    const sd::LongType dimension = input->sizeAt(static_cast<int>(axis));
    if (dimension < 0) return false;
    rowLength *= static_cast<uint64_t>(dimension);
  }
  const sd::LongType outputLength = outputs[0]->lengthOf();
  if (outputLength <= 0) return false;
  rows = static_cast<uint64_t>(outputLength);
  return true;
}

static bool catalogDispatchGeometry(const NativeSlot& slot,
                                    NDArray** inputs, int numIn,
                                    NDArray** outputs, int numOut,
                                    const VulkanDeviceCaps& caps,
                                    DispatchGeometry& geometry) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr || outputs == nullptr || numOut < 1 ||
      outputs[0] == nullptr) {
    return false;
  }
  // Matmul-shaped kernels (matmul, matmul_bp, rms_norm_linear, fused
  // gemm/rms-norm SwiGLU): workgroup tiles of the block GEMV / tiled GEMM.
  // Must equal the nd4j.dispatch_grid stamped on the carrier.
  {
    VulkanMatmulCarrierPlan plan;
    const int planned = planSlotMatmul(slot, inputs, numIn, outputs, numOut,
                                       caps, plan);
    if (planned != 0) {
      if (planned < 0) return false;
      geometry = {};
      geometry.x = plan.grid[0];
      geometry.y = plan.grid[1];
      geometry.z = plan.grid[2];
      return true;
    }
  }
  // Workgroup-per-row attention kernels (and kv_cache_update on the same
  // launch helper): the grid the lowering's emitAttentionKernel plans from
  // the stamped nd4j.workgroup_size.
  {
    VulkanAttentionSlotPlan plan;
    const int planned = planAttentionSlot(slot, inputs, numIn, outputs, numOut,
                                          caps, plan);
    if (planned != 0) {
      if (planned < 0) return false;
      geometry = {};
      geometry.x = static_cast<uint32_t>(
          vulkanAttentionSchedule(plan.units, plan.blockSize).gridX);
      return true;
    }
  }
  if (emitter->family == VulkanKernelFamily::MATMUL &&
      !usesBatchedMatrixListSchedule(*emitter)) {
    return vulkanDispatchGeometry<MatmulPolicy>(
        slot, inputs, numIn, outputs, numOut, caps, geometry);
  }

  geometry = {};
  constexpr uint64_t kMaxDispatchCount =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
  auto checked = [&](sd::LongType value, uint32_t& destination) {
    if (value <= 0 || static_cast<uint64_t>(value) > kMaxDispatchCount) {
      return false;
    }
    destination = static_cast<uint32_t>(value);
    return true;
  };

  if (emitter->family == VulkanKernelFamily::TRIANGULAR_SOLVE) {
    if (inputs == nullptr || numIn != 2 || inputs[1] == nullptr ||
        inputs[1]->rankOf() < 2) {
      return false;
    }
    uint64_t batchCount = 1;
    for (int d = 0; d < inputs[1]->rankOf() - 2; ++d) {
      const sd::LongType dimension = inputs[1]->sizeAt(d);
      if (dimension <= 0 ||
          batchCount > kMaxDispatchCount / static_cast<uint64_t>(dimension)) {
        return false;
      }
      batchCount *= static_cast<uint64_t>(dimension);
    }
    const sd::LongType columns = inputs[1]->sizeAt(inputs[1]->rankOf() - 1);
    if (columns <= 0 ||
        batchCount > kMaxDispatchCount / static_cast<uint64_t>(columns)) {
      return false;
    }
    return checked(static_cast<sd::LongType>(batchCount) * columns, geometry.x);
  }

  // Block-per-row workgroup scan: a row is one combination of the non-scanned
  // dimensions. Must equal the gpu.launch grid PrefixScanToSpirv plans with
  // vulkanRowSchedule from the same mask and nd4j.workgroup_size.
  if (emitter->loweringContract == VulkanLoweringContract::PREFIX_SCAN) {
    const int rank = outputs[0]->rankOf();
    uint64_t mask = 0;
    if (!prefixScanAxisMask(slot, rank, mask)) return false;
    uint64_t rows = 1;
    uint64_t scanLength = 1;
    for (int d = 0; d < rank; ++d) {
      const sd::LongType dimension = outputs[0]->sizeAt(d);
      if (dimension <= 0) return false;
      uint64_t& product =
          (mask & (uint64_t{1} << d)) != 0 ? scanLength : rows;
      if (product > kMaxDispatchCount / static_cast<uint64_t>(dimension)) {
        return false;
      }
      product *= static_cast<uint64_t>(dimension);
    }
    return rowKernelGeometry(rows, scanLength, caps, geometry);
  }
  // One invocation per output element (a rank-0 output is one element).
  if (emitter->loweringContract == VulkanLoweringContract::EINSUM) {
    return checked(outputs[0]->lengthOf(), geometry.x);
  }
  // Mode 0 writes one weighted loss per element; the scalar modes run one
  // block-reduction workgroup (vulkanRowSchedule of a single row is one
  // group). Must equal the gpu.launch grid in WeightedLossToSpirv.
  if (emitter->loweringContract == VulkanLoweringContract::WEIGHTED_LOSS) {
    if (slot.args.numIArgs != 1) return false;
    if (slot.args.iArgs[0] != 0) {
      geometry.x = 1;
      return true;
    }
    return checked(outputs[0]->lengthOf(), geometry.x);
  }
  // One invocation per element of the larger gradient; each invocation
  // writes its element of every gradient it covers. Must equal the gpu.launch
  // grid in BroadcastBinaryBpToSpirv / MatmulBpToSpirv, which derive the same
  // maximum from the output MemRefs.
  if (emitter->loweringContract ==
          VulkanLoweringContract::BROADCAST_BINARY_BP ||
      emitter->loweringContract == VulkanLoweringContract::MATMUL_BP) {
    if (numOut != 2 || outputs[1] == nullptr) return false;
    return checked(std::max(outputs[0]->lengthOf(), outputs[1]->lengthOf()),
                   geometry.x);
  }
  // One workgroup of nd4j.workgroup_size invocations (lane-strided sum,
  // gradient and per-weight passes). Must equal the gpu.launch grid in
  // WeightedLossGradToSpirv.
  if (emitter->loweringContract ==
      VulkanLoweringContract::WEIGHTED_LOSS_GRAD) {
    geometry.x = 1;
    return true;
  }
  // One invocation per gradient element. Must equal the gpu.launch grid in
  // OptimizerUpdaterToSpirv.
  if (emitter->loweringContract ==
      VulkanLoweringContract::OPTIMIZER_UPDATER) {
    if (inputs == nullptr || numIn < 1 || inputs[0] == nullptr) return false;
    return checked(inputs[0]->lengthOf(), geometry.x);
  }

  // One invocation per (row, feature) of the widest scattered pair, where a
  // row is one (batch, head). Must equal the gpu.launch grid in the
  // KV_SCATTER lowering, which derives the same maxima from the MemRefs.
  if (emitter->recipe == VulkanKernelRecipe::KV_SCATTER) {
    if (inputs == nullptr || numIn < 2 || numIn % 2 != 0) return false;
    uint64_t maxRows = 0;
    uint64_t maxFeatures = 0;
    for (int pair = 0; pair < numIn / 2; ++pair) {
      NDArray* present = inputs[2 * pair + 1];
      if (present == nullptr || present->rankOf() != 4) return false;
      const sd::LongType batch = present->sizeAt(0);
      const sd::LongType heads = present->sizeAt(1);
      const sd::LongType features = present->sizeAt(3);
      if (batch <= 0 || heads <= 0 || features <= 0 ||
          static_cast<uint64_t>(batch) >
              kMaxDispatchCount / static_cast<uint64_t>(heads)) {
        return false;
      }
      maxRows = std::max(maxRows, static_cast<uint64_t>(batch) *
                                      static_cast<uint64_t>(heads));
      maxFeatures =
          std::max(maxFeatures, static_cast<uint64_t>(features));
    }
    if (maxRows == 0 || maxFeatures == 0 ||
        maxRows > kMaxDispatchCount / maxFeatures) {
      return false;
    }
    geometry.x = static_cast<uint32_t>(maxRows * maxFeatures);
    return true;
  }
  // kv_scatter_dynamic: mode 0 = one invocation per (row, feature) of the
  // widest group; mode 1 (advance) = one invocation. Must equal the gpu.launch
  // grid of the KV_SCATTER_DYNAMIC lowering.
  if (emitter->recipe == VulkanKernelRecipe::KV_SCATTER_DYNAMIC) {
    if (inputs == nullptr || numIn < 3 || numIn % 3 != 0 ||
        slot.args.numIArgs < 1) {
      return false;
    }
    if (slot.args.iArgs[0] == 1) {
      geometry.x = 1;
      return true;
    }
    uint64_t maxRows = 0;
    uint64_t maxFeatures = 0;
    for (int group = 0; group < numIn / 3; ++group) {
      NDArray* present = inputs[3 * group + 1];
      if (present == nullptr || present->rankOf() != 4) return false;
      const sd::LongType batch = present->sizeAt(0);
      const sd::LongType heads = present->sizeAt(1);
      const sd::LongType features = present->sizeAt(3);
      if (batch <= 0 || heads <= 0 || features <= 0 ||
          static_cast<uint64_t>(batch) >
              kMaxDispatchCount / static_cast<uint64_t>(heads)) {
        return false;
      }
      maxRows = std::max(maxRows, static_cast<uint64_t>(batch) *
                                      static_cast<uint64_t>(heads));
      maxFeatures =
          std::max(maxFeatures, static_cast<uint64_t>(features));
    }
    if (maxRows == 0 || maxFeatures == 0 ||
        maxRows > kMaxDispatchCount / maxFeatures) {
      return false;
    }
    geometry.x = static_cast<uint32_t>(maxRows * maxFeatures);
    return true;
  }

  // ── Block-per-row kernels: one workgroup per row (or row block). Must
  // equal the gpu.launch grid the matching lowering plans with
  // vulkanRowSchedule from the stamped nd4j.workgroup_size.
  // Rows and row length of a [rows, rowLength] operand.
  auto rowsOfMatrix = [&](NDArray* array, uint64_t& rows,
                          uint64_t& rowLength) {
    if (array == nullptr || array->rankOf() != 2 || array->sizeAt(0) <= 0 ||
        array->sizeAt(1) < 0) {
      return false;
    }
    rows = static_cast<uint64_t>(array->sizeAt(0));
    rowLength = static_cast<uint64_t>(array->sizeAt(1));
    return true;
  };
  // Rows = product of every dimension except `axis`, row length = dim(axis).
  auto rowsAroundAxis = [&](NDArray* array, int64_t axis, uint64_t& rows,
                            uint64_t& rowLength) {
    if (array == nullptr) return false;
    const int rank = array->rankOf();
    if (rank < 1 || axis < 0 || axis >= rank) return false;
    rows = 1;
    for (int d = 0; d < rank; ++d) {
      const sd::LongType dimension = array->sizeAt(d);
      if (d == axis) {
        if (dimension < 0) return false;
        rowLength = static_cast<uint64_t>(dimension);
        continue;
      }
      if (dimension <= 0 ||
          rows > kMaxDispatchCount / static_cast<uint64_t>(dimension)) {
        return false;
      }
      rows *= static_cast<uint64_t>(dimension);
    }
    return true;
  };
  if (emitter->loweringContract == VulkanLoweringContract::SOFTMAX) {
    const int rank = outputs[0]->rankOf();
    int64_t axis = rank - 1;
    if (slot.args.numIArgs == 1 &&
        !normalizeAxis(slot.args.iArgs[0], rank, axis)) {
      return false;
    }
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return rowsAroundAxis(outputs[0], axis, rows, rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  if (emitter->loweringContract == VulkanLoweringContract::LAYER_NORM) {
    // A row per combination of the leading dimensions, normalized over the
    // last axis (LayerNormToSpirv plans the same rows x hidden).
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return inputs != nullptr && numIn >= 1 &&
           rowsAroundAxis(inputs[0], inputs[0]->rankOf() - 1, rows,
                          rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  // rms_norm: a row per combination of the leading dimensions, normalized
  // over the last axis (RmsNormToSpirv plans the same rows x hidden).
  if (usesRowwiseEpsilonNormalizationSchedule(*emitter)) {
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return inputs != nullptr && numIn >= 1 && inputs[0] != nullptr &&
           rowsAroundAxis(inputs[0], inputs[0]->rankOf() - 1, rows,
                          rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  if (routesToReductionCarrier(*emitter)) {
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return reductionRowShape(slot, *emitter, inputs, numIn, outputs, numOut,
                             rows, rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  // Structured-compute norm recipes lowered block-per-row in
  // StructuredComputeToSpirv: rms_norm_bp rows are every leading dimension,
  // skip_rms_norm rows are the [rows, hidden] input's rows, and the rank-one
  // fused_layer_norm_bp is a single row.
  if (emitter->recipe == VulkanKernelRecipe::RMS_NORM_BP) {
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return rowsAroundAxis(outputs[0], outputs[0]->rankOf() - 1, rows,
                          rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  if (emitter->recipe == VulkanKernelRecipe::SKIP_RMS_NORM) {
    uint64_t rows = 0;
    uint64_t rowLength = 0;
    return inputs != nullptr && numIn >= 1 &&
           rowsOfMatrix(inputs[0], rows, rowLength) &&
           rowKernelGeometry(rows, rowLength, caps, geometry);
  }
  if (emitter->recipe == VulkanKernelRecipe::FUSED_LAYER_NORM_BP) {
    const sd::LongType features = outputs[0]->lengthOf();
    return features >= 0 &&
           rowKernelGeometry(1, static_cast<uint64_t>(features), caps,
                             geometry);
  }
  // Grid-stride elementwise normalizations (CUDA batchnormCuda2 and the
  // normalize_moments elementwise kernel): workgroups of nd4j.workgroup_size
  // invocations over the output elements, the vulkanRowSchedule of
  // (elements rows, length 1) that beginElementwiseGridStride plans.
  if (emitter->recipe == VulkanKernelRecipe::BATCH_NORM ||
      usesMultiOutputNormalizationSchedule(*emitter)) {
    const sd::LongType elements = outputs[0]->lengthOf();
    return elements > 0 &&
           rowKernelGeometry(static_cast<uint64_t>(elements), 1, caps,
                             geometry);
  }
  // Gather family and static movement (CUDA grid-stride gather / gather_nd /
  // tile kernels): the carrier stamps nd4j.workgroup_size and the lowering
  // runs beginElementwiseGridStride, so the grid is the same clamped
  // vulkanRowSchedule(elements, 1) and never exceeds the portable group count.
  if (routesToGridStrideMovementCarrier(*emitter)) {
    const sd::LongType elements = outputs[0]->lengthOf();
    return elements > 0 &&
           rowKernelGeometry(static_cast<uint64_t>(elements), 1, caps,
                             geometry);
  }
  // Every other movement/copy carrier (indexed-TAD pull, contract movement,
  // rank permutation, variadic concat, split/unstack, constant generation):
  // the same clamped vulkanRowSchedule(elements, 1) grid-stride plan its
  // lowering opens, never one workgroup per element. Must precede the
  // DISPATCH_SINGLE trait, which legacy_pull_rows keeps as its routing
  // identity (usesIndexedTadMovementSchedule).
  {
    uint64_t elements = 0;
    const int routed = gridStrideCopyElements(*emitter, inputs, numIn, outputs,
                                              numOut, elements);
    if (routed != 0) {
      return routed > 0 && rowKernelGeometry(elements, 1, caps, geometry);
    }
  }

  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS)) {
    const int rank = outputs[0]->rankOf();
    if (rank < 1) return false;
    // Rows are every dimension except the trailing one.
    const int64_t reducedAxis = rank - 1;
    uint64_t rows = 1;
    for (int d = 0; d < rank; ++d) {
      if (d == reducedAxis) continue;
      const sd::LongType dimension = outputs[0]->sizeAt(d);
      if (dimension <= 0 ||
          rows > kMaxDispatchCount / static_cast<uint64_t>(dimension)) {
        return false;
      }
      rows *= static_cast<uint64_t>(dimension);
    }
    geometry.x = static_cast<uint32_t>(rows);
    return true;
  }
  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE)) {
    geometry.x = 1;
    return true;
  }

  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM)) {
    return checked(outputs[0]->sizeAt(0), geometry.x);
  }

  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_ROTARY_GRID)) {
    if (outputs[0]->rankOf() != 4) return false;
    const sd::LongType rotaryPairs = outputs[0]->sizeAt(3) / 2;
    const sd::LongType heads = outputs[0]->sizeAt(2);
    const sd::LongType batch = outputs[0]->sizeAt(0);
    const sd::LongType sequence = outputs[0]->sizeAt(1);
    if (batch <= 0 || sequence <= 0 ||
        static_cast<uint64_t>(batch) >
            kMaxDispatchCount / static_cast<uint64_t>(sequence)) {
      return false;
    }
    const sd::LongType batchSequence = batch * sequence;
    return checked(rotaryPairs, geometry.x) &&
           checked(heads, geometry.y) &&
           checked(batchSequence, geometry.z);
  }

  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_BATCH_SEQUENCE)) {
    const sd::LongType batch = outputs[0]->sizeAt(0);
    const sd::LongType sequence = outputs[0]->sizeAt(1);
    if (batch <= 0 || sequence <= 0 ||
        static_cast<uint64_t>(batch) >
            kMaxDispatchCount / static_cast<uint64_t>(sequence)) {
      return false;
    }
    return checked(batch * sequence, geometry.x);
  }
  if (hasVulkanEmitterTrait(
          *emitter, VULKAN_EMITTER_TRAIT_DISPATCH_ATTENTION_QUERY)) {
    uint64_t invocations = 1;
    const int rank = outputs[0]->rankOf();
    for (int d = 0; d < rank - 2; ++d) {
      const sd::LongType dim = outputs[0]->sizeAt(d);
      if (dim <= 0 || invocations >
                          kMaxDispatchCount / static_cast<uint64_t>(dim)) {
        return false;
      }
      invocations *= static_cast<uint64_t>(dim);
    }
    const sd::LongType querySteps = outputs[0]->sizeAt(rank - 1);
    if (querySteps <= 0 ||
        invocations > kMaxDispatchCount /
                          static_cast<uint64_t>(querySteps)) {
      return false;
    }
    return checked(
        static_cast<sd::LongType>(
            invocations * static_cast<uint64_t>(querySteps)),
        geometry.x);
  }

  // Concat (variadic and flatten), pairwise same-shape copies and split_v axis
  // partitioning are grid-stride carriers sized by gridStrideCopyElements
  // above.
  return checked(outputs[0]->lengthOf(), geometry.x);
}

// Ops whose CPU/CUDA implementation RAISES on an empty output that the
// every-output-empty no-op shortcut would otherwise accept silently:
// scatter_update with non-empty updates builds the operand's TADs
// (ConstantTadHelper rejects an empty array). Returns true with `reason` set
// when the slot must be rejected; checked before every allOutputsEmpty()
// shortcut so admission and recording agree with the CPU/CUDA error.
bool vulkanEmptyOutputRejected(const NativeSlot& slot, NDArray** inputs, int numIn,
                               NDArray** outputs, int numOut, std::string& reason) {
  if (!VulkanSegmentRecorder::allOutputsEmpty(outputs, numOut)) return false;
  const auto* emitter = emitterForSlot(slot);
  if (emitter != nullptr && emitter->recipe == VulkanKernelRecipe::MATRIX_BAND_PART) {
    // matrix_band_part.cpp checks rank and bounds before it writes anything,
    // so an empty matrix still raises for a non-negative bound that is not
    // below an empty extent. A bound tensor's value is only known on the
    // device, so that form is never an admitted no-op.
    NDArray* x = inputs != nullptr && numIn >= 1 ? inputs[0] : nullptr;
    bool raises = numIn != 1 || x == nullptr || x->rankOf() < 2 ||
                  slot.args.iArgs == nullptr || slot.args.numIArgs != 2;
    if (!raises) {
      const sd::LongType lower = slot.args.iArgs[0];
      const sd::LongType upper = slot.args.iArgs[1];
      raises = (lower >= 0 && lower >= x->sizeAt(-2)) || (upper >= 0 && upper >= x->sizeAt(-1));
    }
    if (!raises) return false;
    reason = "op '" + slot.ident.opName +
             "': empty matrix whose rank/bounds the op validates before returning (CPU/CUDA "
             "raise for a non-negative bound not below the matrix extent; bound tensors are "
             "only readable on the device)";
    return true;
  }
  if (emitter == nullptr || emitter->recipe != VulkanKernelRecipe::GENERAL_SCATTER_UPDATE) {
    return false;
  }
  if (inputs == nullptr || numIn < 2 || inputs[1] == nullptr || inputs[1]->lengthOf() == 0) {
    return false;
  }
  reason = "op '" + slot.ident.opName +
           "': the operand is empty but the updates are not (CPU/CUDA raise: no TADs of an "
           "empty array)";
  return true;
}

}  // anonymous namespace

bool VulkanSegmentRecorder::opIsRecordable(const NativeSlot& slot,
                                            NDArray** inputs, int numIn,
                                            NDArray** outputs, int numOut,
                                            const VulkanDeviceCaps& caps,
                                            std::string* rejectReason) {
  const VulkanOpHandler* handler = findVulkanHandler(slot);
  if (handler == nullptr) {
    DSP_DIAG(GRAPH_REPLAY,
             "Vulkan recordability reject: descriptor=%s hash=%lld has no handler",
             slot.ident.opName.c_str(),
             static_cast<long long>(slot.ident.opHash));
    if (rejectReason != nullptr) {
      *rejectReason = "op '" + slot.ident.opName + "' (hash=" +
                      std::to_string(slot.ident.opHash) + ", legacyType=" +
                      std::to_string(slot.legacy.legacyOpType) + " opNum=" +
                      std::to_string(slot.legacy.legacyOpNum) +
                      ") has no Vulkan handler";
    }
    return false;
  }

  // Every output empty: nothing to compute. CUDA returns before launching;
  // recordOp() records the same deliberate no-op -- unless the CPU/CUDA op
  // raises for that empty output (vulkanEmptyOutputRejected).
  {
    std::string emptyReason;
    if (vulkanEmptyOutputRejected(slot, inputs, numIn, outputs, numOut, emptyReason)) {
      if (rejectReason != nullptr) *rejectReason = emptyReason;
      return false;
    }
  }
  if (allOutputsEmpty(outputs, numOut)) return true;

  tlsAdmissionRejectDetail.clear();
  const bool recordable =
      handler->validate(slot, inputs, numIn, outputs, numOut, caps);
  if (!recordable) {
    const auto* emitter = emitterForSlot(slot);
    const bool hasExplicitArgumentContract =
        emitter != nullptr && emitter->argumentContract.alternativeCount != 0;
    const bool argumentsMatch =
        emitter != nullptr &&
        (!hasExplicitArgumentContract ||
         argumentContractMatchesSlot(
             *emitter, slot, numIn, numOut, outputs));
    const bool argumentValuesMatch =
        emitter != nullptr && argumentContractValuesMatch(*emitter, slot);
    const bool haveInput0 =
        inputs != nullptr && numIn > 0 && inputs[0] != nullptr;
    const bool haveInput1 =
        inputs != nullptr && numIn > 1 && inputs[1] != nullptr;
    const bool haveOutput0 =
        outputs != nullptr && numOut > 0 && outputs[0] != nullptr;
    const bool input0Structural =
        emitter != nullptr && haveInput0 && vulkanInputIsStructuralIndex(*emitter, 0);
    const uint32_t input0Dtype =
        emitter != nullptr && haveInput0 ? vulkanDtypeBit(inputs[0]->dataType())
                                         : VULKAN_DTYPE_NONE;
    const uint32_t output0Dtype =
        emitter != nullptr && haveOutput0 ? vulkanDtypeBit(outputs[0]->dataType())
                                          : VULKAN_DTYPE_NONE;
    const bool input0DtypeSupported =
        emitter != nullptr && haveInput0 &&
        (input0Structural
             ? DataTypeUtils::isZ(inputs[0]->dataType()) &&
                   !DataTypeUtils::isB(inputs[0]->dataType())
             : input0Dtype != VULKAN_DTYPE_NONE &&
                   (vulkanInputDtypeSupport(*emitter, slot) & input0Dtype) != 0);
    const bool output0DtypeSupported =
        emitter != nullptr && haveOutput0 &&
        output0Dtype != VULKAN_DTYPE_NONE &&
        ((vulkanOutputDtypeSupport(*emitter) |
          (vulkanPayloadDtypeSupport(*emitter, slot) &
           VULKAN_DTYPE_NARROW_INT)) &
         output0Dtype) != 0;
    const bool operandTypesMatch =
        emitter != nullptr && inputs != nullptr &&
        validateOperandTypeContract(*emitter, inputs, numIn, caps);
    const bool zeroInputConstant =
        emitter != nullptr &&
        emitter->family == VulkanKernelFamily::CONSTANT_GENERATION && numIn == 0;
    const int primaryRank =
        zeroInputConstant
            ? (haveOutput0 ? outputs[0]->rankOf() : -1)
            : (haveInput0 ? inputs[0]->rankOf() : -1);
    const bool rankMatches =
        emitter != nullptr && primaryRank >= emitter->minimumRank &&
        (emitter->maximumRank < 0 || primaryRank <= emitter->maximumRank);
    const int unaryArguments =
        emitter != nullptr && emitter->family == VulkanKernelFamily::ELEMENTWISE_UNARY
            ? (unaryArgumentsMatch(
                   *emitter, slot, numIn, outputs, numOut)
                   ? 1
                   : 0)
            : -1;
    DSP_DIAG(
        GRAPH_REPLAY,
        "Vulkan recordability reject: descriptor=%s family=%d recipe=%d "
        "traits=0x%x emitterTraits=0x%x structuralMask=0x%x "
        "numIn=%d numOut=%d tArgs=%d iArgs=%d bArgs=%d dArgs=%d sArgs=%d "
        "explicitArgumentContract=%d argumentContractMatch=%d "
        "argumentValues=%d input0Dtype=%d input0Rank=%d "
        "output0Dtype=%d output0Rank=%d",
        slot.ident.opName.c_str(),
        emitter == nullptr ? -1 : static_cast<int>(emitter->family),
        emitter == nullptr ? -1 : static_cast<int>(emitter->recipe),
        emitter == nullptr ? 0u : emitter->traits,
        emitter == nullptr ? 0u : emitter->emitterTraits,
        emitter == nullptr
            ? 0u
            : static_cast<unsigned>(
                  emitter->operandTypeContract.structuralIndexInputMask),
        numIn, numOut, slot.args.numTArgs, slot.args.numIArgs,
        slot.args.numBArgs, slot.args.numDArgs, slot.args.numSArgs,
        hasExplicitArgumentContract ? 1 : 0, argumentsMatch ? 1 : 0,
        argumentValuesMatch ? 1 : 0,
        haveInput0 ? static_cast<int>(inputs[0]->dataType()) : -1,
        haveInput0 ? inputs[0]->rankOf() : -1,
        haveOutput0 ? static_cast<int>(outputs[0]->dataType()) : -1,
        haveOutput0 ? outputs[0]->rankOf() : -1);
    DSP_DIAG(
        GRAPH_REPLAY,
        "Vulkan recordability details: input0DtypeSupported=%d "
        "output0DtypeSupported=%d operandTypes=%d rank=%d unaryArguments=%d "
        "sameShape0Out=%d sameType0Out=%d sameShape01=%d sameType01=%d "
        "tArg0=%.17g tArg1=%.17g bArg0=%d dArg0=%d",
        input0DtypeSupported ? 1 : 0, output0DtypeSupported ? 1 : 0,
        operandTypesMatch ? 1 : 0, rankMatches ? 1 : 0, unaryArguments,
        haveInput0 && haveOutput0 && inputs[0]->isSameShape(outputs[0]) ? 1 : 0,
        haveInput0 && haveOutput0 &&
                inputs[0]->dataType() == outputs[0]->dataType()
            ? 1
            : 0,
        haveInput0 && haveInput1 && inputs[0]->isSameShape(inputs[1]) ? 1 : 0,
        haveInput0 && haveInput1 &&
                inputs[0]->dataType() == inputs[1]->dataType()
            ? 1
            : 0,
        slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0,
        slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0,
        slot.args.numBArgs > 0 ? (slot.args.bArgs[0] ? 1 : 0) : -1,
        slot.args.numDArgs > 0 ? static_cast<int>(slot.args.dArgs[0]) : -1);
    if (rejectReason != nullptr) {
      char summary[768];
      std::snprintf(
          summary, sizeof(summary),
          "op '%s' (hash=%lld legacyType=%d opNum=%d) rejected: family=%d "
          "recipe=%d numIn=%d numOut=%d tArgs=%d iArgs=%d bArgs=%d dArgs=%d "
          "argumentContractMatch=%d argumentValues=%d input0Dtype=%d "
          "input0Rank=%d input0DtypeSupported=%d output0Dtype=%d "
          "output0Rank=%d output0DtypeSupported=%d operandTypes=%d rank=%d "
          "unaryArguments=%d",
          slot.ident.opName.c_str(), static_cast<long long>(slot.ident.opHash),
          slot.legacy.legacyOpType, slot.legacy.legacyOpNum,
          emitter == nullptr ? -1 : static_cast<int>(emitter->family),
          emitter == nullptr ? -1 : static_cast<int>(emitter->recipe), numIn,
          numOut, slot.args.numTArgs, slot.args.numIArgs, slot.args.numBArgs,
          slot.args.numDArgs, argumentsMatch ? 1 : 0,
          argumentValuesMatch ? 1 : 0,
          haveInput0 ? static_cast<int>(inputs[0]->dataType()) : -1,
          haveInput0 ? inputs[0]->rankOf() : -1,
          input0DtypeSupported ? 1 : 0,
          haveOutput0 ? static_cast<int>(outputs[0]->dataType()) : -1,
          haveOutput0 ? outputs[0]->rankOf() : -1,
          output0DtypeSupported ? 1 : 0, operandTypesMatch ? 1 : 0,
          rankMatches ? 1 : 0, unaryArguments);
      *rejectReason = summary;
      if (!tlsAdmissionRejectDetail.empty()) {
        *rejectReason += ": " + tlsAdmissionRejectDetail;
      }
    }
  }
  return recordable;
}

// ─────────────────────────────────────────────────────────────────────────────

//  emitMlirModule — textual MLIR per op

// ─────────────────────────────────────────────────────────────────────────────
//
// Generic lowerings carry the concrete descriptor hash in the integer
// attribute nd4j.op_hash; operation names are never semantic lowering input.
//
// The MLIR text is consumed by VulkanPipelineCache::acquire() which runs
// the VulkanOpLoweringPass (populateVulkanLoweringPatterns) before SPIR-V
// conversion.

namespace {

static bool selectMlirFloatingContract(
    NDArray** inputs, int numIn, NDArray** outputs, int numOut,
    const VulkanDeviceCaps& caps,
    std::vector<std::string>& inputStorageTypes,
    std::vector<std::string>& outputStorageTypes,
    std::string& accumulatorType) {
  inputStorageTypes.assign(static_cast<size_t>(numIn), {});
  outputStorageTypes.assign(static_cast<size_t>(numOut), {});
  bool requiresF64Accumulator = false;
  auto select = [&](NDArray* array, std::string& storage) {
    if (array == nullptr) return false;
    std::string localAccumulator;
    if (!selectMlirFloatTypes(
            array->dataType(), caps, storage, localAccumulator)) {
      return false;
    }
    if (localAccumulator == "f64") {
      requiresF64Accumulator = true;
    } else if (localAccumulator != "f32") {
      return false;
    }
    return true;
  };
  for (int i = 0; i < numIn; ++i) {
    if (!select(inputs[i], inputStorageTypes[static_cast<size_t>(i)])) {
      return false;
    }
  }
  for (int i = 0; i < numOut; ++i) {
    if (!select(outputs[i], outputStorageTypes[static_cast<size_t>(i)])) {
      return false;
    }
  }
  accumulatorType = requiresF64Accumulator ? "f64" : "f32";
  return true;
}

static bool selectMlirMixedOperandContract(
    NDArray** inputs, int numIn, NDArray** outputs, int numOut,
    const VulkanDeviceCaps& caps, const VulkanKernelEmitterInfo& emitter,
    std::vector<std::string>& inputStorageTypes,
    std::vector<std::string>& outputStorageTypes,
    std::string& accumulatorType, uint16_t& unsignedInputMask) {
  const uint32_t scalarMask =
      emitter.operandTypeContract.scalar32InputMask;
  const uint32_t integer32Mask =
      emitter.operandTypeContract.integer32InputMask;
  const uint32_t integer64Mask =
      emitter.operandTypeContract.integer64InputMask;
  const uint32_t integerIndexMask =
      emitter.operandTypeContract.integerIndexInputMask;
  const uint32_t convertedMask =
      emitter.operandTypeContract.convertedInputMask;
  const uint32_t specialMask = scalarMask | integer32Mask | integer64Mask |
                               integerIndexMask | convertedMask;
  const uint32_t overlappingRoles =
      (scalarMask & integer32Mask) | (scalarMask & integer64Mask) |
      (scalarMask & integerIndexMask) | (integer32Mask & integer64Mask) |
      (integer32Mask & integerIndexMask) |
      (integer64Mask & integerIndexMask) |
      (convertedMask &
       (scalarMask | integer32Mask | integer64Mask | integerIndexMask));
  // Role masks describe optional operand positions too, so bits beyond numIn
  // are valid when the matching argument-contract alternative omits them.
  // They name positions (per group for grouped emitters) and never bound the
  // input count; the device descriptor limit does (validateCatalogOp).
  if (numIn < 0 || overlappingRoles != 0) {
    return false;
  }
  auto roleBit = [&](int inputIndex) -> uint32_t {
    const unsigned position = vulkanOperandRolePosition(
        emitter, static_cast<unsigned>(inputIndex));
    return position < kVulkanOperandRoleMaskBits ? uint32_t{1} << position
                                                 : uint32_t{0};
  };

  inputStorageTypes.assign(static_cast<size_t>(numIn), {});
  outputStorageTypes.assign(static_cast<size_t>(numOut), {});
  bool requiresF64Accumulator = false;
  auto selectFloat = [&](NDArray* array, std::string& storage) {
    std::string localAccumulator;
    if (array == nullptr ||
        !selectMlirFloatTypes(
            array->dataType(), caps, storage, localAccumulator)) {
      return false;
    }
    if (localAccumulator == "f64") {
      requiresF64Accumulator = true;
    } else if (localAccumulator != "f32") {
      return false;
    }
    return true;
  };

  for (int i = 0; i < numIn; ++i) {
    const uint32_t bit = roleBit(i);
    if ((specialMask & bit) == 0 &&
        !selectFloat(inputs[i], inputStorageTypes[static_cast<size_t>(i)])) {
      return false;
    }
  }
  for (int i = 0; i < numOut; ++i) {
    if (!selectFloat(outputs[i], outputStorageTypes[static_cast<size_t>(i)])) {
      return false;
    }
  }

  bool haveUniformSpecialType = false;
  std::string uniformSpecialType;
  bool uniformSpecialUnsigned = false;
  unsignedInputMask = 0;
  for (int i = 0; i < numIn; ++i) {
    const uint32_t bit = roleBit(i);
    if ((specialMask & bit) == 0) continue;
    std::string localAccumulator;
    bool localUnsigned = false;
    auto& storage = inputStorageTypes[static_cast<size_t>(i)];
    if (inputs[i] == nullptr ||
        !selectMlirScalarTypes(
            inputs[i]->dataType(), caps, storage, localAccumulator,
            localUnsigned) ||
        // Integer roles bind at storage width (see validateOperandTypeContract).
        ((integer32Mask & bit) != 0 && storage != "i32") ||
        ((integer64Mask & bit) != 0 && storage != "i64") ||
        ((integerIndexMask & bit) != 0 && storage != "i32" &&
         storage != "i64") ||
        ((scalarMask & bit) != 0 && localAccumulator != "i32" &&
         localAccumulator != "f32" && localAccumulator != "f64")) {
      return false;
    }
    if (localAccumulator == "f64") requiresF64Accumulator = true;
    if (localUnsigned) {
      // nd4j.unsigned_input_mask is indexed by descriptor input; an unsigned
      // special input past its width cannot be described to the lowering.
      if (i >= static_cast<int>(kVulkanOperandRoleMaskBits)) return false;
      unsignedInputMask |= static_cast<uint16_t>(uint16_t{1} << i);
    }
    if (emitter.operandTypeContract.requireUniformSpecialInputs) {
      if (!haveUniformSpecialType) {
        haveUniformSpecialType = true;
        uniformSpecialType = storage;
        uniformSpecialUnsigned = localUnsigned;
      } else if (storage != uniformSpecialType ||
                 localUnsigned != uniformSpecialUnsigned) {
        return false;
      }
    }
  }
  accumulatorType = requiresF64Accumulator ? "f64" : "f32";
  return true;
}

static bool selectMlirIndexedFloatContract(
    NDArray** inputs, int numIn, NDArray** outputs, int numOut,
    const VulkanDeviceCaps& caps,
    std::vector<std::string>& inputStorageTypes,
    std::vector<std::string>& outputStorageTypes,
    std::string& accumulatorType, bool& dataInputUnsigned) {
  if (numIn != 2 || numOut != 1) return false;
  inputStorageTypes.assign(2, {});
  outputStorageTypes.assign(1, {});
  std::string dataAccumulator;
  if (!selectMlirScalarTypes(
          inputs[0]->dataType(), caps, inputStorageTypes[0],
          dataAccumulator, dataInputUnsigned)) {
    return false;
  }
  bool requiresF64Accumulator = dataAccumulator == "f64";
  auto selectFloat = [&](NDArray* array, std::string& storage) {
    std::string localAccumulator;
    if (array == nullptr ||
        !selectMlirFloatTypes(
            array->dataType(), caps, storage, localAccumulator)) {
      return false;
    }
    if (localAccumulator == "f64") {
      requiresF64Accumulator = true;
    } else if (localAccumulator != "f32") {
      return false;
    }
    return true;
  };
  if (!selectFloat(inputs[1], inputStorageTypes[1]) ||
      !selectFloat(outputs[0], outputStorageTypes[0])) {
    return false;
  }
  accumulatorType = requiresF64Accumulator ? "f64" : "f32";
  return true;
}

static std::string emitContractMovementMlir(
    const NativeSlot& slot, NDArray** inputs, int numIn,
    NDArray** outputs, int numOut, const VulkanDeviceCaps& caps) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr || numIn < 1 || inputs == nullptr ||
      numOut < 1 || outputs == nullptr || outputs[0] == nullptr) {
    return "";
  }

  auto isStructuralInput = [&](int index) {
    return index >= 0 &&
           vulkanInputIsStructuralIndex(
               *emitter, static_cast<unsigned>(index));
  };
  std::vector<std::string> inputTypes(static_cast<size_t>(numIn));
  std::vector<std::string> outputTypes(static_cast<size_t>(numOut));
  std::vector<std::string> inputMemrefs(static_cast<size_t>(numIn));
  std::vector<std::string> outputMemrefs(static_cast<size_t>(numOut));
  auto select = [&](NDArray* array, std::string& storage,
                    std::string& memref) {
    std::string accumulator;
    bool isUnsigned = false;
    if (array == nullptr ||
        !selectMlirScalarTypes(array->dataType(), caps, storage,
                               accumulator, isUnsigned)) {
      return false;
    }
    memref = mlirMemrefBody(array, storage);
    return !memref.empty();
  };
  for (int i = 0; i < numIn; ++i) {
    if (isStructuralInput(i)) {
      // This operand remains a real descriptor binding, but its values are not
      // part of the static replay contract. An inert i32 view avoids requiring
      // shaderInt64 solely because framework shape tensors commonly use LONG.
      inputTypes[static_cast<size_t>(i)] = "i32";
      inputMemrefs[static_cast<size_t>(i)] =
          mlirMemrefBody(inputs[i], inputTypes[static_cast<size_t>(i)]);
      if (inputMemrefs[static_cast<size_t>(i)].empty()) return "";
    } else if (!select(inputs[i], inputTypes[static_cast<size_t>(i)],
                       inputMemrefs[static_cast<size_t>(i)])) {
      return "";
    }
  }
  for (int i = 0; i < numOut; ++i) {
    if (!select(outputs[i], outputTypes[static_cast<size_t>(i)],
                outputMemrefs[static_cast<size_t>(i)])) {
      return "";
    }
  }

  const bool axisPartition = usesAxisPartitionSchedule(*emitter);
  const bool multiDestinationCopy =
      usesSameShapeCopySchedule(*emitter) &&
      !usesTrailingPayloadCopySchedule(*emitter) && numOut > 1;
  const bool appendAdditionalDestinations =
      axisPartition || multiDestinationCopy;
  std::vector<NDArray*> linalgInputs;
  std::vector<std::string> linalgInputTypes;
  std::vector<std::string> linalgInputMemrefs;
  linalgInputs.reserve(static_cast<size_t>(
      numIn + (appendAdditionalDestinations ? numOut - 1 : 0)));
  linalgInputTypes.reserve(linalgInputs.capacity());
  linalgInputMemrefs.reserve(linalgInputs.capacity());
  for (int i = 0; i < numIn; ++i) {
    linalgInputs.push_back(inputs[i]);
    linalgInputTypes.push_back(inputTypes[static_cast<size_t>(i)]);
    linalgInputMemrefs.push_back(inputMemrefs[static_cast<size_t>(i)]);
  }
  // linalg.generic requires destination shapes and element types to share a
  // loop domain. Additional destinations therefore remain output ABI operands
  // but are represented as inert generic inputs. The contract lowering
  // recognizes and writes all of them inside the same gpu.launch.
  if (appendAdditionalDestinations) {
    for (int i = 1; i < numOut; ++i) {
      linalgInputs.push_back(outputs[i]);
      linalgInputTypes.push_back(outputTypes[static_cast<size_t>(i)]);
      linalgInputMemrefs.push_back(outputMemrefs[static_cast<size_t>(i)]);
    }
  }

  const int loopRank = outputs[0]->rankOf();
  std::ostringstream dimensions;
  std::ostringstream identityResults;
  std::ostringstream iteratorTypes;
  for (int d = 0; d < loopRank; ++d) {
    if (d != 0) {
      dimensions << ", ";
      identityResults << ", ";
      iteratorTypes << ", ";
    }
    dimensions << "d" << d;
    identityResults << "d" << d;
    iteratorTypes << "\"parallel\"";
  }
  const std::string dims = dimensions.str();
  auto indexingMap = [&](int rank, bool identity) {
    std::ostringstream map;
    map << "affine_map<(" << dims << ") -> (";
    for (int d = 0; d < rank; ++d) {
      if (d != 0) map << ", ";
      map << (identity ? "d" + std::to_string(d) : "0");
    }
    map << ")>";
    return map.str();
  };

  const int primaryCopyInput =
      usesTrailingPayloadCopySchedule(*emitter) ? numIn - 1 : 0;
  bool inputFortran = false;
  bool outputFortran = false;
  if (emitter->loweringContract == VulkanLoweringContract::LINEAR_COPY &&
      usesReshapeCopySchedule(*emitter)) {
    // A reshape copy reads its source in the reshape's LOGICAL order, not the
    // source's storage order: reshape('c') of an 'f' array enumerates the
    // source row-major (CPU: dup(order) then reshape). Admission pinned the
    // output's storage order to that same logical order.
    inputFortran = reshapeCopyOrder(slot).order == 'f';
    outputFortran = outputs[0]->ordering() == 'f';
  } else if (emitter->loweringContract == VulkanLoweringContract::LINEAR_COPY) {
    inputFortran = inputs[primaryCopyInput]->ordering() == 'f';
    outputFortran = outputs[0]->ordering() == 'f';
  } else if (usesLinearConcatSchedule(*emitter)) {
    inputFortran = static_cast<char>(slot.args.iArgs[0]) == 'f';
  }
  const bool scalarExpand =
      emitter->loweringContract == VulkanLoweringContract::LINEAR_COPY &&
      !usesSameShapeCopySchedule(*emitter) &&
      inputs[primaryCopyInput]->lengthOf() == 1 &&
      outputs[0]->lengthOf() > 1;
  int64_t axis = -1;
  if (axisPartition) {
    axis = slot.args.iArgs[0];
    if (axis < 0) axis += inputs[0]->rankOf();
  }

  std::ostringstream ss;
  ss << "module {\n"
     << "  func.func @main(";
  bool first = true;
  for (int i = 0; i < numIn; ++i) {
    if (!first) ss << ", ";
    first = false;
    ss << "%input" << i << ": memref<"
       << inputMemrefs[static_cast<size_t>(i)] << ">";
  }
  for (int i = 0; i < numOut; ++i) {
    if (!first) ss << ", ";
    first = false;
    ss << "%output" << i << ": memref<"
       << outputMemrefs[static_cast<size_t>(i)] << ">";
  }
  ss << ") {\n"
     << "    linalg.generic {" << emitterIdentityAttributes(slot)
     << ", nd4j.contract_movement = true"
     << ", nd4j.input_fortran_order = "
     << (inputFortran ? "true" : "false")
     << ", nd4j.output_fortran_order = "
     << (outputFortran ? "true" : "false")
     << ", nd4j.scalar_expand = "
     << (scalarExpand ? "true" : "false")
     << ", nd4j.axis = " << axis << " : i64"
     << ", nd4j.num_payload_inputs = " << numIn << " : i64"
     << ", nd4j.num_outputs = " << numOut << " : i64"
     // Grid-stride launch geometry (catalogDispatchGeometry dispatches
     // rowKernelGeometry(contractMovementElements, 1, caps)).
     << rowWorkgroupSizeAttr(caps) << ",\n"
     << "                    indexing_maps = [";
  for (size_t i = 0; i < linalgInputs.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << indexingMap(linalgInputs[i]->rankOf(), false);
  }
  if (!linalgInputs.empty()) ss << ", ";
  ss << indexingMap(loopRank, true) << "],\n"
     << "                    iterator_types = ["
     << iteratorTypes.str() << "]}\n"
     << "      ins(";
  for (size_t i = 0; i < linalgInputs.size(); ++i) {
    if (i != 0) ss << ", ";
    if (i < static_cast<size_t>(numIn)) {
      ss << "%input" << i;
    } else {
      ss << "%output" << (i - static_cast<size_t>(numIn) + 1);
    }
  }
  ss << " : ";
  for (size_t i = 0; i < linalgInputMemrefs.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << "memref<" << linalgInputMemrefs[i] << ">";
  }
  ss << ")\n"
     << "      outs(%output0 : memref<" << outputMemrefs[0] << ">) {\n"
     << "      ^bb0(";
  for (size_t i = 0; i < linalgInputTypes.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << "%arg" << i << ": " << linalgInputTypes[i];
  }
  if (!linalgInputTypes.empty()) ss << ", ";
  ss << "%outputValue: " << outputTypes[0] << "):\n"
     << "        linalg.yield %outputValue : " << outputTypes[0] << "\n"
     << "    }\n"
     << "    return\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

/**
 * Emit the ABI-preserving linalg shell for trait-routed non-elementwise
 * schedules. Every operand remains a real MemRef binding; the selected lowering
 * replaces this shell with exactly one gpu.launch.
 */
static std::string emitStructuredScheduleMlir(
    const NativeSlot& slot, NDArray** inputs, int numIn,
    NDArray** outputs, int numOut, const VulkanDeviceCaps& caps) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr || inputs == nullptr || outputs == nullptr ||
      numIn < 1 || numOut < 1 || outputs[0] == nullptr) {
    return "";
  }
  const bool batchedMatrixList =
      usesBatchedMatrixListSchedule(*emitter);
  const bool indexedTadMovement =
      usesIndexedTadMovementSchedule(*emitter);
  if (!batchedMatrixList && !indexedTadMovement) {
    return "";
  }

  auto isStructuralInput = [&](int index) {
    return vulkanInputIsStructuralIndex(*emitter,
                                        static_cast<unsigned>(index));
  };
  std::vector<std::string> inputTypes(static_cast<size_t>(numIn));
  std::vector<std::string> outputTypes(static_cast<size_t>(numOut));
  std::vector<std::string> inputMemrefs(static_cast<size_t>(numIn));
  std::vector<std::string> outputMemrefs(static_cast<size_t>(numOut));
  bool requiresF64Accumulator = false;
  bool hasFloatingAccumulator = false;
  auto select = [&](NDArray* array, std::string& storage,
                    std::string& memref) {
    std::string accumulator;
    bool isUnsigned = false;
    if (array == nullptr ||
        !selectMlirScalarTypes(array->dataType(), caps, storage,
                               accumulator, isUnsigned)) {
      return false;
    }
    requiresF64Accumulator |= accumulator == "f64";
    hasFloatingAccumulator |= accumulator == "f32" || accumulator == "f64";
    memref = mlirMemrefBody(array, storage);
    return !memref.empty();
  };
  for (int i = 0; i < numIn; ++i) {
    if (isStructuralInput(i)) {
      inputTypes[static_cast<size_t>(i)] = "i32";
      inputMemrefs[static_cast<size_t>(i)] =
          mlirMemrefBody(inputs[i], "i32");
      if (inputMemrefs[static_cast<size_t>(i)].empty()) return "";
    } else if (!select(inputs[i], inputTypes[static_cast<size_t>(i)],
                       inputMemrefs[static_cast<size_t>(i)])) {
      return "";
    }
  }
  for (int i = 0; i < numOut; ++i) {
    if (!select(outputs[i], outputTypes[static_cast<size_t>(i)],
                outputMemrefs[static_cast<size_t>(i)])) {
      return "";
    }
  }

  const bool appendAdditionalDestinations =
      indexedTadMovement && numOut > 1;
  std::vector<NDArray*> linalgInputs;
  std::vector<std::string> linalgInputTypes;
  std::vector<std::string> linalgInputMemrefs;
  linalgInputs.reserve(static_cast<size_t>(
      numIn + (appendAdditionalDestinations ? numOut - 1 : 0)));
  linalgInputTypes.reserve(linalgInputs.capacity());
  linalgInputMemrefs.reserve(linalgInputs.capacity());
  for (int i = 0; i < numIn; ++i) {
    linalgInputs.push_back(inputs[i]);
    linalgInputTypes.push_back(inputTypes[static_cast<size_t>(i)]);
    linalgInputMemrefs.push_back(inputMemrefs[static_cast<size_t>(i)]);
  }
  // Secondary destinations may have different TAD shapes. Keep them as
  // function ABI operands but model them as inert linalg inputs, then recover
  // and write them in the indexed-TAD lowering. This is the same shell contract
  // used by the generic multi-destination movement path.
  if (appendAdditionalDestinations) {
    for (int i = 1; i < numOut; ++i) {
      linalgInputs.push_back(outputs[i]);
      linalgInputTypes.push_back(outputTypes[static_cast<size_t>(i)]);
      linalgInputMemrefs.push_back(outputMemrefs[static_cast<size_t>(i)]);
    }
  }
  const int linalgOutputCount =
      appendAdditionalDestinations ? 1 : numOut;

  int loopRank = 0;
  for (int i = 0; i < numIn; ++i) {
    loopRank = std::max(loopRank, inputs[i]->rankOf());
  }
  for (int i = 0; i < numOut; ++i) {
    loopRank = std::max(loopRank, outputs[i]->rankOf());
  }
  std::ostringstream dimensions;
  std::ostringstream identityResults;
  std::ostringstream iteratorTypes;
  for (int d = 0; d < loopRank; ++d) {
    if (d != 0) {
      dimensions << ", ";
      identityResults << ", ";
      iteratorTypes << ", ";
    }
    dimensions << "d" << d;
    identityResults << "d" << d;
    iteratorTypes << "\"parallel\"";
  }
  const std::string dims = dimensions.str();
  auto indexingMap = [&](int rank, bool identity) {
    std::ostringstream map;
    map << "affine_map<(" << dims << ") -> (";
    for (int d = 0; d < rank; ++d) {
      if (d != 0) map << ", ";
      map << (identity ? "d" + std::to_string(d) : "0");
    }
    map << ")>";
    return map.str();
  };

  std::ostringstream ss;
  ss << "module {\n"
     << "  func.func @main(";
  bool first = true;
  for (int i = 0; i < numIn; ++i) {
    if (!first) ss << ", ";
    first = false;
    ss << "%input" << i << ": memref<"
       << inputMemrefs[static_cast<size_t>(i)] << ">";
  }
  for (int i = 0; i < numOut; ++i) {
    if (!first) ss << ", ";
    first = false;
    ss << "%output" << i << ": memref<"
       << outputMemrefs[static_cast<size_t>(i)] << ">";
  }
  ss << ") {\n"
     << "    linalg.generic {nd4j.op_hash = "
     << static_cast<long long>(slot.ident.opHash) << " : i64";
  if (hasFloatingAccumulator) {
    ss << ", nd4j.accumulator_type = "
       << (requiresF64Accumulator ? "f64" : "f32");
  }
  if (batchedMatrixList) {
    ss << ", nd4j.batched_matrix_list = true"
       << ", nd4j.transpose_a = "
       << (slot.args.iArgs[0] != 0 ? "true" : "false")
       << ", nd4j.transpose_b = "
       << (slot.args.iArgs[1] != 0 ? "true" : "false")
       << ", nd4j.batch_count = " << numOut << " : i64";
  } else {
    ss << ", nd4j.indexed_tad_movement = true";
    switch (emitter->recipe) {
      case VulkanKernelRecipe::PULL_INDEXED_TADS:
        // Grid-stride launch geometry (catalogDispatchGeometry dispatches
        // rowKernelGeometry(output length, 1, caps)).
        ss << ", nd4j.item_count = " << slot.args.iArgs[0] << " : i64"
           << ", nd4j.tad_dimension = " << slot.args.iArgs[1] << " : i64"
           << rowWorkgroupSizeAttr(caps);
        break;
      default:
        return "";
    }
  }
  ss << ",\n"
     << "                    indexing_maps = [";
  for (size_t i = 0; i < linalgInputs.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << indexingMap(linalgInputs[i]->rankOf(), false);
  }
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (!linalgInputs.empty() || i != 0) ss << ", ";
    ss << indexingMap(outputs[i]->rankOf(), true);
  }
  ss << "],\n"
     << "                    iterator_types = ["
     << iteratorTypes.str() << "]}\n"
     << "      ins(";
  for (size_t i = 0; i < linalgInputs.size(); ++i) {
    if (i != 0) ss << ", ";
    if (i < static_cast<size_t>(numIn)) {
      ss << "%input" << i;
    } else {
      ss << "%output" << (i - static_cast<size_t>(numIn) + 1);
    }
  }
  ss << " : ";
  for (size_t i = 0; i < linalgInputMemrefs.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << "memref<" << linalgInputMemrefs[i] << ">";
  }
  ss << ")\n"
     << "      outs(";
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (i != 0) ss << ", ";
    ss << "%output" << i;
  }
  ss << " : ";
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (i != 0) ss << ", ";
    ss << "memref<" << outputMemrefs[static_cast<size_t>(i)] << ">";
  }
  ss << ") {\n"
     << "      ^bb0(";
  for (size_t i = 0; i < linalgInputTypes.size(); ++i) {
    if (i != 0) ss << ", ";
    ss << "%inputValue" << i << ": " << linalgInputTypes[i];
  }
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (!linalgInputTypes.empty() || i != 0) ss << ", ";
    ss << "%outputValue" << i << ": "
       << outputTypes[static_cast<size_t>(i)];
  }
  ss << "):\n"
     << "        linalg.yield ";
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (i != 0) ss << ", ";
    ss << "%outputValue" << i;
  }
  ss << " : ";
  for (int i = 0; i < linalgOutputCount; ++i) {
    if (i != 0) ss << ", ";
    ss << outputTypes[static_cast<size_t>(i)];
  }
  ss << "\n"
     << "    }\n"
     << "    return\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

template <typename Policy>
static std::string emitVulkanOp(const NativeSlot& slot,
                                NDArray** inputs, int numIn,
                                NDArray** outputs, int numOut,
                                const VulkanDeviceCaps& caps) {
  // legacy_sort family: never ONE module. recordOp() routes every SORT slot
  // to recordLegacySortStages(), which records the copy stage plus the CUDA
  // bitonicArbitraryStep passes (whole array) or one oesTad dispatch (TAD).
  if constexpr (Policy::sort) {
    return "";
  }
  if constexpr (Policy::contractMovement) {
    return emitContractMovementMlir(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if constexpr (Policy::batchedMatrixList ||
                Policy::indexedTadMovement) {
    return emitStructuredScheduleMlir(
        slot, inputs, numIn, outputs, numOut, caps);
  }

  std::string ts;
  std::string accTs;
  bool isUnsigned = false;
  const auto* scalarEmitter =
      emitterForSlot(slot);
  const bool structuralPrimaryInput =
      scalarEmitter != nullptr &&
      vulkanInputIsStructuralIndex(*scalarEmitter, 0);
  NDArray* scalarTypeDonor =
      numIn > 0 && inputs != nullptr && !structuralPrimaryInput
          ? inputs[0]
          : (numOut > 0 && outputs != nullptr ? outputs[0] : nullptr);
  if (scalarTypeDonor == nullptr ||
      !selectMlirScalarTypes(
          scalarTypeDonor->dataType(), caps, ts, accTs, isUnsigned)) {
    return "";
  }

  std::ostringstream ss;

  // ── reusable multi-output elementwise contract ────────────────────────────
  if constexpr (Policy::multiOutputElementwise) {
    std::vector<std::string> inputTypes(3);
    std::vector<std::string> inputAccumulators(3);
    std::vector<bool> inputUnsigned(3, false);
    std::vector<std::string> outputTypes(2);
    std::vector<std::string> outputAccumulators(2);
    std::vector<bool> outputUnsigned(2, false);
    bool requiresF64Accumulator = false;
    for (int i = 0; i < 3; ++i) {
      bool localUnsigned = false;
      if (!selectMlirScalarTypes(
              inputs[i]->dataType(), caps, inputTypes[static_cast<size_t>(i)],
              inputAccumulators[static_cast<size_t>(i)], localUnsigned)) {
        return "";
      }
      inputUnsigned[static_cast<size_t>(i)] = localUnsigned;
      requiresF64Accumulator |=
          inputAccumulators[static_cast<size_t>(i)] == "f64";
    }
    for (int i = 0; i < 2; ++i) {
      bool localUnsigned = false;
      if (!selectMlirScalarTypes(
              outputs[i]->dataType(), caps, outputTypes[static_cast<size_t>(i)],
              outputAccumulators[static_cast<size_t>(i)], localUnsigned) ||
          (outputAccumulators[static_cast<size_t>(i)] != "f32" &&
           outputAccumulators[static_cast<size_t>(i)] != "f64")) {
        return "";
      }
      outputUnsigned[static_cast<size_t>(i)] = localUnsigned;
      requiresF64Accumulator |=
          outputAccumulators[static_cast<size_t>(i)] == "f64";
    }
    accTs = requiresF64Accumulator ? "f64" : "f32";

    const int rank = outputs[0]->rankOf();
    std::ostringstream dimensions;
    std::ostringstream identityResults;
    std::string iteratorTypes;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        dimensions << ", ";
        identityResults << ", ";
        iteratorTypes += ", ";
      }
      dimensions << "d" << d;
      identityResults << "d" << d;
      iteratorTypes += "\"parallel\"";
    }
    std::ostringstream countResults;
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (d != 0) countResults << ", ";
      countResults << "0";
    }
    const std::string dims = dimensions.str();
    const std::string identityMap =
        "affine_map<(" + dims + ") -> (" + identityResults.str() + ")>";
    const std::string countMap =
        "affine_map<(" + dims + ") -> (" + countResults.str() + ")>";
    const std::string countType = mlirMemrefBody(inputs[0], inputTypes[0]);
    const std::string meanType = mlirMemrefBody(inputs[1], inputTypes[1]);
    const std::string varianceType =
        mlirMemrefBody(inputs[2], inputTypes[2]);
    const std::string outputMeanType =
        mlirMemrefBody(outputs[0], outputTypes[0]);
    const std::string outputVarianceType =
        mlirMemrefBody(outputs[1], outputTypes[1]);
    const double shift =
        slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 0.0;

    ss << "module {\n"
       << "  func.func @main(%counts: memref<" << countType << ">, "
       << "%means: memref<" << meanType << ">, "
       << "%variances: memref<" << varianceType << ">, "
       << "%outputMeans: memref<" << outputMeanType << ">, "
       << "%outputVariances: memref<" << outputVarianceType << ">) {\n"
       << "    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.multi_output_elementwise = true"
       << rowWorkgroupSizeAttr(caps)
       << ", nd4j.input0_unsigned = "
       << (inputUnsigned[0] ? "true" : "false")
       << ", nd4j.input1_unsigned = "
       << (inputUnsigned[1] ? "true" : "false")
       << ", nd4j.input2_unsigned = "
       << (inputUnsigned[2] ? "true" : "false")
       << ", nd4j.shift = " << std::scientific
       << std::setprecision(std::numeric_limits<double>::max_digits10)
       << shift << " : " << accTs << ",\n"
       << "                    indexing_maps = [" << countMap << ", "
       << identityMap << ", " << identityMap << ", " << identityMap
       << ", " << identityMap << "],\n"
       << "                    iterator_types = [" << iteratorTypes << "]}\n"
       << "      ins(%counts, %means, %variances : memref<" << countType
       << ">, memref<" << meanType << ">, memref<" << varianceType << ">)\n"
       << "      outs(%outputMeans, %outputVariances : memref<"
       << outputMeanType << ">, memref<" << outputVarianceType << ">) {\n"
       << "      ^bb0(%count: " << inputTypes[0] << ", %mean: "
       << inputTypes[1] << ", %variance: " << inputTypes[2]
       << ", %outputMean: " << outputTypes[0] << ", %outputVariance: "
       << outputTypes[1] << "):\n"
       << "        linalg.yield %outputMean, %outputVariance : "
       << outputTypes[0] << ", " << outputTypes[1] << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── matmul / mmul ──────────────────────────────────────────────────────────
  if constexpr (Policy::matmul) {
    VulkanMatmulContract contract;
    std::string contractWhy;
    VulkanMatmulCarrierPlan plan;
    if (!vulkanMatmulContract(slot, inputs[0], inputs[1], outputs[0], contract,
                              contractWhy) ||
        planSlotMatmul(slot, inputs, numIn, outputs, numOut, caps, plan) != 1) {
      return "";
    }
    // Block-matmul schedule + the matmul contract's scalar arguments. The
    // MLIR text (hence the pipeline-cache key) carries the device-derived
    // workgroup size, tile shape and grid.
    std::ostringstream matmulAttrs;
    matmulAttrs << plan.headerAttrs()
                << ", nd4j.trans_x = " << (contract.transA ? 1 : 0) << " : i64"
                << ", nd4j.trans_y = " << (contract.transB ? 1 : 0) << " : i64"
                << ", nd4j.trans_z = " << (contract.transC ? 1 : 0) << " : i64"
                << ", nd4j.alpha = " << mlirFloatLiteral(contract.alpha)
                << " : f64, nd4j.beta = " << mlirFloatLiteral(contract.beta)
                << " : f64";
    const int aRank = inputs[0]->rankOf();
    const int bRank = inputs[1]->rankOf();
    const int cRank = outputs[0]->rankOf();
    const bool untransposed =
        !contract.transA && !contract.transB && !contract.transC;
    const bool dtypeMismatch =
        inputs[1]->dataType() != inputs[0]->dataType() ||
        outputs[0]->dataType() != inputs[0]->dataType();
    if (untransposed && !dtypeMismatch && aRank == bRank && cRank == aRank &&
        (aRank == 2 || aRank == 3)) {
      // Uniform rank 2 or 3, uniform dtype, no transposes: the named linalg
      // op (linalg.matmul / linalg.batch_matmul admit exactly those).
      const std::string aType = mlirMemrefBody(inputs[0], ts);
      const std::string bType = mlirMemrefBody(inputs[1], ts);
      const std::string cType = mlirMemrefBody(outputs[0], ts);
      ss << "module {\n"
         << "  func.func @main(%A: memref<" << aType << ">, "
         <<                  "%B: memref<" << bType << ">, "
         <<                  "%C: memref<" << cType << ">) {\n"
         << "    linalg." << (aRank == 3 ? "batch_matmul" : "matmul")
         << " {nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash)
         << " : i64, nd4j.accumulator_type = " << accTs
         << matmulAttrs.str()
         << "} ins(%A, %B : memref<" << aType << ">, "
         <<                                       "memref<" << bType << ">) "
         <<                  "outs(%C : memref<" << cType << ">)\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }

    // Everything else -- transposes, rank-1 vector forms, ONNX broadcast on
    // either side, rank >= 4 batches, mixed-precision operands -- is the
    // equivalent contraction as linalg.generic with explicit per-operand
    // affine maps and each operand's own storage type (a narrow activation
    // times a wide weight declares C with inputs[1]'s dtype, not ts). The
    // region body is a structural placeholder: BroadcastMatmulToSpirv
    // replaces the op with the block GEMV / tiled GEMM, reading ranks,
    // strides and element types directly off the MemRefs.
    std::string aTs, aAccTsUnused;
    bool aUnsignedUnused = false;
    if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, aTs, aAccTsUnused,
                               aUnsignedUnused)) {
      return "";
    }
    std::string bTs, bAccTsUnused;
    bool bUnsignedUnused = false;
    if (!selectMlirScalarTypes(inputs[1]->dataType(), caps, bTs, bAccTsUnused,
                               bUnsignedUnused)) {
      return "";
    }
    std::string cTs, cAccTsUnused;
    bool cUnsignedUnused = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps, cTs, cAccTsUnused,
                               cUnsignedUnused)) {
      return "";
    }
    const std::string aType = mlirMemrefBody(inputs[0], aTs);
    const std::string bType = mlirMemrefBody(inputs[1], bTs);
    const std::string cType = mlirMemrefBody(outputs[0], cTs);

    // Loop dims: C's batch dims, then M, N, K -- minus M for a rank-1 A and
    // N for a rank-1 B (every loop must index some operand).
    const bool vectorForm = aRank == 1 || bRank == 1;
    const int nBatch = vectorForm ? 0 : cRank - 2;
    int nextDim = nBatch;
    const int mDim = aRank == 1 ? -1 : nextDim++;
    const int nDim = bRank == 1 ? -1 : nextDim++;
    const int kDim = nextDim++;
    const int totalDims = nextDim;
    std::string dimVars;
    for (int d = 0; d < totalDims; ++d) {
      if (d) dimVars += ", ";
      dimVars += "d" + std::to_string(d);
    }
    auto dimName = [](int d) { return "d" + std::to_string(d); };
    auto joined = [](const std::vector<std::string>& parts) {
      std::string out;
      for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += ", ";
        out += parts[i];
      }
      return out;
    };
    std::vector<std::string> aOrder;
    std::vector<std::string> bOrder;
    std::vector<std::string> cOrder;
    if (aRank == 1) {
      aOrder.push_back(dimName(kDim));
    } else {
      if (aRank == cRank && !vectorForm) {
        for (int d = 0; d < nBatch; ++d) aOrder.push_back(dimName(d));
      }
      aOrder.push_back(dimName(contract.transA ? kDim : mDim));
      aOrder.push_back(dimName(contract.transA ? mDim : kDim));
    }
    if (bRank == 1) {
      bOrder.push_back(dimName(kDim));
    } else {
      if (bRank == cRank && !vectorForm) {
        for (int d = 0; d < nBatch; ++d) bOrder.push_back(dimName(d));
      }
      bOrder.push_back(dimName(contract.transB ? nDim : kDim));
      bOrder.push_back(dimName(contract.transB ? kDim : nDim));
    }
    if (vectorForm) {
      // Vector outputs: [N] (vector x matrix), [M] (matrix x vector), or the
      // dot product's rank-0 / single-element result.
      if (cRank == 1) {
        if (mDim >= 0) {
          cOrder.push_back(dimName(mDim));
        } else if (nDim >= 0) {
          cOrder.push_back(dimName(nDim));
        } else {
          cOrder.push_back("0");
        }
      }
    } else {
      for (int d = 0; d < nBatch; ++d) cOrder.push_back(dimName(d));
      cOrder.push_back(dimName(contract.transC ? nDim : mDim));
      cOrder.push_back(dimName(contract.transC ? mDim : nDim));
    }
    const std::string aMap =
        "affine_map<(" + dimVars + ") -> (" + joined(aOrder) + ")>";
    const std::string bMap =
        "affine_map<(" + dimVars + ") -> (" + joined(bOrder) + ")>";
    const std::string cMap =
        "affine_map<(" + dimVars + ") -> (" + joined(cOrder) + ")>";
    std::string iteratorTypes;
    for (int d = 0; d < totalDims; ++d) {
      if (d) iteratorTypes += ", ";
      iteratorTypes += d == kDim ? "\"reduction\"" : "\"parallel\"";
    }

    ss << "module {\n"
       << "  func.func @main(%A: memref<" << aType << ">, "
       <<                  "%B: memref<" << bType << ">, "
       <<                  "%C: memref<" << cType << ">) {\n"
       << "    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.broadcast_matmul = true" << matmulAttrs.str() << ",\n"
       << "                    indexing_maps = [" << aMap << ", " << bMap
       << ", " << cMap << "],\n"
       << "                    iterator_types = [" << iteratorTypes << "]}\n"
       << "      ins(%A, %B : memref<" << aType << ">, memref<" << bType
       << ">)\n"
       << "      outs(%C : memref<" << cType << ">) {\n"
       << "      ^bb0(%av: " << aTs << ", %bv: " << bTs << ", %cv: " << cTs
       << "):\n"
       << "        linalg.yield %cv : " << cTs << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── rms_norm / skip_rms_norm ───────────────────────────────────────────────
  if constexpr (Policy::rmsNorm) {
    // Any rank >= 1, normalized over the last axis (llm_ops.cpp rms_norm):
    // every leading dimension is parallel, the last one is the reduction.
    const int rank = inputs[0]->rankOf();
    std::string dims;
    std::string iterators;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        dims += ", ";
        iterators += ", ";
      }
      dims += "d" + std::to_string(d);
      iterators += d == rank - 1 ? "\"reduction\"" : "\"parallel\"";
    }
    const std::string identityMap =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    const std::string gammaMap = "affine_map<(" + dims + ") -> (d" +
                                 std::to_string(rank - 1) + ")>";
    bool hasGamma = (numIn >= 2 && inputs[1] != nullptr);
    const double eps = slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0e-5;
    const std::string epsLiteral = mlirFloatLiteral(eps);
    std::vector<std::string> inputStorageTypes;
    std::vector<std::string> outputStorageTypes;
    if (!selectMlirFloatingContract(
            inputs, numIn, outputs, numOut, caps, inputStorageTypes,
            outputStorageTypes, accTs)) {
      return "";
    }
    const std::string& xTs = inputStorageTypes[0];
    const std::string& yTs = outputStorageTypes[0];
    const std::string xType = mlirMemrefBody(inputs[0], xTs);
    const std::string yType = mlirMemrefBody(outputs[0], yTs);
    const std::string gammaType =
        hasGamma ? mlirMemrefBody(inputs[1], inputStorageTypes[1]) : "";
    if (hasGamma) {
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%gamma: memref<" << gammaType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.epsilon = " << epsLiteral << " : " << accTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identityMap << ",\n"
         << "                                     " << gammaMap << ",\n"
         << "                                     " << identityMap << "],\n"
         << "                    iterator_types = [" << iterators << "]}\n"
         << "      ins(%X, %gamma : memref<" << xType << ">, "
         <<                        "memref<" << gammaType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << xTs << ", %gv: "
         << inputStorageTypes[1] << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
    } else {
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.epsilon = " << epsLiteral << " : " << accTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identityMap << ",\n"
         << "                                     " << identityMap << "],\n"
         << "                    iterator_types = [" << iterators << "]}\n"
         << "      ins(%X : memref<" << xType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << xTs << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
    }
    return ss.str();
  }

  // ── rope / fused_rope ──────────────────────────────────────────────────────
  if constexpr (Policy::rope) {
    sd::LongType B     = inputs[0]->sizeAt(0);
    sd::LongType S     = inputs[0]->sizeAt(1);
    sd::LongType H     = inputs[0]->sizeAt(2);
    sd::LongType D     = inputs[0]->sizeAt(3);
    sd::LongType halfD = D / 2;
    std::string cosTs, cosAcc, sinTs, sinAcc;
    if (!selectMlirFloatTypes(inputs[1]->dataType(), caps, cosTs, cosAcc) ||
        !selectMlirFloatTypes(inputs[2]->dataType(), caps, sinTs, sinAcc) ||
        ((cosAcc == "f64" || sinAcc == "f64") && accTs != "f64")) {
      return "";
    }
    const std::string xType = mlirMemrefBody(inputs[0], ts);
    // Strides are in each table's own storage elements, not in payload
    // elements. RopeToSpirv widens each load to AccT and narrows only Y.
    const std::string cosType = mlirMemrefBody(inputs[1], cosTs);
    const std::string sinType = mlirMemrefBody(inputs[2], sinTs);
    const std::string yType = mlirMemrefBody(outputs[0], ts);
    const sd::LongType ropeType = slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 0;
    const std::string cacheFeature = ropeType == 1
        ? "d3 floordiv 2" : "d3 mod " + std::to_string(halfD);
    ss << "module {\n"
       << "  func.func @main(%X: memref<" << xType << ">, "
       <<                  "%cos: memref<" << cosType << ">, "
       <<                  "%sin: memref<" << sinType << ">, "
       <<                  "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.rope_type = " << ropeType << " : i64"
       << ", nd4j.head_dim = " << D << " : i64, "
       <<                    "nd4j.rotary_dim = " << halfD << " : i64,\n"
       << "                    indexing_maps = [\n"
       << "                      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,\n"
       << "                      affine_map<(d0, d1, d2, d3) -> (d1, "
       << cacheFeature << ")>,\n"
       << "                      affine_map<(d0, d1, d2, d3) -> (d1, "
       << cacheFeature << ")>,\n"
       << "                      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],\n"
       << "                    iterator_types = [\"parallel\", \"parallel\", \"parallel\", \"parallel\"]}\n"
       << "      ins(%X, %cos, %sin : memref<" << xType << ">, "
       <<                            "memref<" << cosType << ">, "
       <<                            "memref<" << sinType << ">)\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %cv: " << cosTs << ", %sv: " << sinTs << ", %yv: " << ts << "):\n"
       << "        linalg.yield %yv : " << ts << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── elementwise ternary (select) ─────────────────────────────────────────
  if constexpr (Policy::ternary) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numIn != 3 || numOut != 1) return "";

    std::string conditionTs, conditionAcc;
    std::string trueTs, trueAcc;
    std::string falseTs, falseAcc;
    std::string outputTs, outputAcc;
    bool conditionUnsigned = false;
    bool trueUnsigned = false;
    bool falseUnsigned = false;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, conditionTs,
                               conditionAcc, conditionUnsigned) ||
        !selectMlirScalarTypes(inputs[1]->dataType(), caps, trueTs, trueAcc,
                               trueUnsigned) ||
        !selectMlirScalarTypes(inputs[2]->dataType(), caps, falseTs, falseAcc,
                               falseUnsigned) ||
        !selectMlirScalarTypes(outputs[0]->dataType(), caps, outputTs,
                               outputAcc, outputUnsigned) ||
        trueAcc != falseAcc || outputAcc != trueAcc) {
      return "";
    }

    const int rank = outputs[0]->rankOf();
    std::ostringstream dimensions;
    std::string iteratorTypes;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        dimensions << ", ";
        iteratorTypes += ", ";
      }
      dimensions << "d" << d;
      iteratorTypes += "\"parallel\"";
    }
    const std::string dims = dimensions.str();
    auto broadcastMap = [&](NDArray* input) {
      std::ostringstream results;
      const int offset = rank - input->rankOf();
      for (int d = 0; d < input->rankOf(); ++d) {
        if (d != 0) results << ", ";
        results << (input->sizeAt(d) == 1
                        ? "0"
                        : "d" + std::to_string(offset + d));
      }
      return "affine_map<(" + dims + ") -> (" + results.str() + ")>";
    };
    const std::string conditionType = mlirMemrefBody(inputs[0], conditionTs);
    const std::string trueType = mlirMemrefBody(inputs[1], trueTs);
    const std::string falseType = mlirMemrefBody(inputs[2], falseTs);
    const std::string outputType = mlirMemrefBody(outputs[0], outputTs);
    const std::string outputMap =
        "affine_map<(" + dims + ") -> (" + dims + ")>";

    ss << "module {\n"
       << "  func.func @main(%condition: memref<" << conditionType << ">, "
       << "%true_value: memref<" << trueType << ">, "
       << "%false_value: memref<" << falseType << ">, "
       << "%output: memref<" << outputType << ">) {\n"
       << "    linalg.generic {" << emitterIdentityAttributes(slot)
       << ", nd4j.accumulator_type = " << trueAcc
       << ", nd4j.ternary = true, nd4j.input0_unsigned = "
       << (conditionUnsigned ? "true" : "false")
       << ", nd4j.input1_unsigned = "
       << (trueUnsigned ? "true" : "false")
       << ", nd4j.input2_unsigned = "
       << (falseUnsigned ? "true" : "false")
       << ", nd4j.output_unsigned = "
       << (outputUnsigned ? "true" : "false") << ",\n"
       << "                    indexing_maps = ["
       << broadcastMap(inputs[0]) << ", "
       << broadcastMap(inputs[1]) << ", "
       << broadcastMap(inputs[2]) << ", " << outputMap << "],\n"
       << "                    iterator_types = [" << iteratorTypes << "]}\n"
       << "      ins(%condition, %true_value, %false_value : memref<"
       << conditionType << ">, memref<" << trueType << ">, memref<"
       << falseType << ">)\n"
       << "      outs(%output : memref<" << outputType << ">) {\n"
       << "      ^bb0(%condition_value: " << conditionTs
       << ", %true_block: " << trueTs << ", %false_block: " << falseTs
       << ", %output_block: " << outputTs << "):\n"
       << "        linalg.yield %output_block : " << outputTs << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── elementwise binary ───────────────────────────────────────────────────
  if constexpr (Policy::binary) {
    const auto* emitter = emitterForSlot(slot);
    const auto legacyFamily =
        vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
    const bool scalarLegacy =
        legacyFamily.has_value() &&
        (*legacyFamily == VulkanLegacyOpFamily::SCALAR ||
         *legacyFamily == VulkanLegacyOpFamily::SCALAR_BOOL) &&
        numIn == 1 && slot.args.numTArgs == 1;
    if (scalarLegacy) {
      std::string aTs, aAcc, cTs, cAcc;
      bool aUnsigned = false;
      bool cUnsigned = false;
      if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, aTs, aAcc,
                                 aUnsigned) ||
          !selectMlirScalarTypes(outputs[0]->dataType(), caps, cTs, cAcc,
                                 cUnsigned)) {
        return "";
      }
      if (*legacyFamily == VulkanLegacyOpFamily::SCALAR_BOOL) cAcc = aAcc;
      const int rank = outputs[0]->rankOf();
      std::ostringstream dimensions;
      std::string iterTypes;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) dimensions << ", ";
        dimensions << "d" << d;
        if (d != 0) iterTypes += ", ";
        iterTypes += "\"parallel\"";
      }
      const std::string dims = dimensions.str();
      const std::string identityMap =
          "affine_map<(" + dims + ") -> (" + dims + ")>";
      const std::string aType = mlirMemrefBody(inputs[0], aTs);
      const std::string cType = mlirMemrefBody(outputs[0], cTs);
      ss << "module {\n"
         << "  func.func @main(%A: memref<" << aType << ">, %C: memref<"
         << cType << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << ", nd4j.accumulator_type = " << cAcc
         << ", nd4j.binary = true, nd4j.scalar_present = true"
         << ", nd4j.scalar = "
         << mlirScalarLiteral(slot.args.tArgs[0], cAcc)
         << ", nd4j.input0_unsigned = " << (aUnsigned ? "true" : "false")
         << ", nd4j.output_unsigned = " << (cUnsigned ? "true" : "false")
         << ",\n                    indexing_maps = [" << identityMap << ", "
         << identityMap << "],\n                    iterator_types = [" << iterTypes
         << "]}\n"
         << "      ins(%A : memref<" << aType << ">)\n"
         << "      outs(%C : memref<" << cType << ">) {\n"
         << "      ^bb0(%av: " << aTs << ", %cv: " << cTs << "):\n"
         << "        linalg.yield %cv : " << cTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }
    const bool unaryAssign =
        emitter != nullptr &&
        hasVulkanOpTrait(*emitter, sd::ops::OP_TRAIT_IDENTITY) &&
        numIn == 1;
    if (unaryAssign) {
      std::string aTs, aAcc, cTs, cAcc;
      bool aUnsigned = false;
      bool cUnsigned = false;
      if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, aTs, aAcc,
                                 aUnsigned) ||
          !selectMlirScalarTypes(outputs[0]->dataType(), caps, cTs, cAcc,
                                 cUnsigned)) {
        return "";
      }
      const int rank = outputs[0]->rankOf();
      std::ostringstream dimensions;
      std::string iterTypes;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) dimensions << ", ";
        dimensions << "d" << d;
        if (d != 0) iterTypes += ", ";
        iterTypes += "\"parallel\"";
      }
      const std::string dims = dimensions.str();
      const std::string identityMap =
          "affine_map<(" + dims + ") -> (" + dims + ")>";
      const std::string aType = mlirMemrefBody(inputs[0], aTs);
      const std::string cType = mlirMemrefBody(outputs[0], cTs);
      ss << "module {\n"
         << "  func.func @main(%A: memref<" << aType << ">, "
         << "%C: memref<" << cType << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << ", nd4j.accumulator_type = " << cAcc
         << ", nd4j.binary = true, nd4j.input0_unsigned = "
         << (aUnsigned ? "true" : "false")
         << ", nd4j.output_unsigned = "
         << (cUnsigned ? "true" : "false") << ",\n"
         << "                    indexing_maps = [" << identityMap
         << ", " << identityMap << "],\n"
         << "                    iterator_types = [" << iterTypes << "]}\n"
         << "      ins(%A : memref<" << aType << ">)\n"
         << "      outs(%C : memref<" << cType << ">) {\n"
         << "      ^bb0(%av: " << aTs << ", %cv: " << cTs << "):\n"
         << "        linalg.yield %cv : " << cTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }

    const int rank = outputs[0]->rankOf();
    std::string aTs, bTs, cTs;
    std::string aAcc, bAcc, cAcc;
    bool aUnsigned = false;
    bool bUnsigned = false;
    bool cUnsigned = false;
    if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, aTs, aAcc,
                               aUnsigned) ||
        !selectMlirScalarTypes(inputs[1]->dataType(), caps, bTs, bAcc,
                               bUnsigned) ||
        !selectMlirScalarTypes(outputs[0]->dataType(), caps, cTs, cAcc,
                               cUnsigned)) {
      return "";
    }
    if (emitter != nullptr &&
        (emitter->family == VulkanKernelFamily::COMPARISON ||
         emitter->family == VulkanKernelFamily::LOGICAL)) {
      // Comparisons/logical operations compute in the operand domain and
      // convert their i1/i32 result to the byte-addressed BOOL output ABI.
      cAcc = aAcc;
    }
    const std::string aType = mlirMemrefBody(inputs[0], aTs);
    const std::string bType = mlirMemrefBody(inputs[1], bTs);
    const std::string cType = mlirMemrefBody(outputs[0], cTs);
    std::ostringstream semanticAttributes;
    if (emitter != nullptr &&
        hasVulkanScalarArgumentSchema(*emitter)) {
      double parameter = 0.0;
      double scalar0 = 0.0;
      double scalar1 = 0.0;
      const VulkanKernelRecipe semantic = semanticRecipeForSlot(*emitter, slot);
      const bool emitsScalarPair =
          semantic == VulkanKernelRecipe::AXPY ||
          semantic == VulkanKernelRecipe::BINARY_RELATIVE_ERROR ||
          semantic ==
              VulkanKernelRecipe::BINARY_MINIMUM_ABSOLUTE_RELATIVE_ERROR ||
          semantic == VulkanKernelRecipe::EPSILON_COMPARE ||
          semantic == VulkanKernelRecipe::MATCH_CONDITION;
      if (semantic == VulkanKernelRecipe::AXPY) {
        // ops.h Axpy without params is d1 + d2, i.e. alpha 1.
        scalar0 = slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0;
      } else if (semantic == VulkanKernelRecipe::BINARY_RELATIVE_ERROR) {
        scalar0 = slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 0.0;
      } else if (semantic ==
                 VulkanKernelRecipe::BINARY_MINIMUM_ABSOLUTE_RELATIVE_ERROR) {
        scalar0 = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0;
        scalar1 = slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
      } else if (semantic == VulkanKernelRecipe::EPSILON_COMPARE) {
        scalar0 = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1e-5;
      } else if (semantic == VulkanKernelRecipe::MATCH_CONDITION) {
        scalar0 = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0;
        scalar1 = slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
      }
      if (emitter->recipe == VulkanKernelRecipe::ELU_BP) {
        parameter = 1.0;
      } else if (emitter->recipe == VulkanKernelRecipe::LEAKY_RELU_BP) {
        parameter = 0.01;
      }
      if (slot.args.numTArgs == 1) parameter = slot.args.tArgs[0];
      if (emitter->recipe == VulkanKernelRecipe::THRESHOLDED_RELU_BP) {
        parameter = thresholdedReluBackwardThreshold(inputs[0]->dataType(),
                                                     parameter);
      } else if (emitter->recipe == VulkanKernelRecipe::ELU_BP ||
                 emitter->recipe == VulkanKernelRecipe::LEAKY_RELU_BP) {
        // eluDerivative / leakyReluDerivative take a float alpha and cast it
        // to the storage type (default included: 0.01f, not 0.01).
        parameter = roundToStorage(inputs[0]->dataType(),
                                   static_cast<float>(parameter));
      } else if (slot.args.numTArgs == 1) {
        parameter = static_cast<float>(parameter);
      }
      // Integer accumulator domains (e.g. BOOLEAN_AND/OR/XOR comparing a
      // scalar `comp` against integer- or BOOL-dtype operands) need a plain
      // IntegerAttr literal: MLIR's generic attribute parser rejects
      // scientific/float syntax (e.g. "1.0e+00") for an integer-typed
      // attribute. The scalar-pair attributes are always emitted as literal
      // f64 regardless of cAcc, so they are unaffected.
      const bool cAccIsInteger = !cAcc.empty() && cAcc[0] == 'i';
      if (emitsScalarPair) {
        semanticAttributes << std::scientific
                           << std::setprecision(
                                  std::numeric_limits<double>::max_digits10);
        semanticAttributes << ", nd4j.scalar0 = " << scalar0
                           << " : f64, nd4j.scalar1 = " << scalar1
                           << " : f64";
      } else if (cAccIsInteger) {
        semanticAttributes << ", nd4j.parameter = "
                           << static_cast<long long>(std::llround(parameter))
                           << " : " << cAcc;
      } else {
        semanticAttributes << std::scientific
                           << std::setprecision(
                                  std::numeric_limits<double>::max_digits10);
        semanticAttributes << ", nd4j.parameter = " << parameter
                           << " : " << cAcc;
      }
    }
    if (emitter != nullptr) {
      const VulkanKernelRecipe semantic = semanticRecipeForSlot(*emitter, slot);
      if (semantic == VulkanKernelRecipe::COMPARE_AND_SET ||
          semantic == VulkanKernelRecipe::COMPARE_AND_REPLACE) {
        semanticAttributes << compareAndSetAttributes(slot, false);
      }
    }

    auto dimList = [&]() {
      std::ostringstream text;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) text << ", ";
        text << "d" << d;
      }
      return text.str();
    };
    const std::string dims = dimList();
    auto broadcastMap = [&](NDArray* input) {
      std::ostringstream results;
      const int offset = rank - input->rankOf();
      for (int d = 0; d < input->rankOf(); ++d) {
        if (d != 0) results << ", ";
        results << (input->sizeAt(d) == 1
                        ? "0"
                        : "d" + std::to_string(offset + d));
      }
      return "affine_map<(" + dims + ") -> (" + results.str() + ")>";
    };
    const std::string affineA = broadcastMap(inputs[0]);
    const std::string affineB = broadcastMap(inputs[1]);
    const std::string affineC =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) iterTypes += ", ";
      iterTypes += "\"parallel\"";
    }

    ss << "module {\n"
       << "  func.func @main(%A: memref<" << aType << ">, "
       <<                  "%B: memref<" << bType << ">, "
       <<                  "%C: memref<" << cType << ">) {\n"
       << "    linalg.generic {" << emitterIdentityAttributes(slot)
       << ", nd4j.accumulator_type = " << cAcc
       << ", nd4j.binary = true, nd4j.input0_unsigned = "
       << (aUnsigned ? "true" : "false")
       << ", nd4j.input1_unsigned = "
       << (bUnsigned ? "true" : "false")
       << ", nd4j.output_unsigned = "
       << (cUnsigned ? "true" : "false")
       << semanticAttributes.str() << ",\n"
       << "                    indexing_maps = [" << affineA << ", " << affineB << ", " << affineC << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%A, %B : memref<" << aType << ">, memref<" << bType << ">)\n"
       << "      outs(%C : memref<" << cType << ">) {\n"
       << "      ^bb0(%av: " << aTs << ", %bv: " << bTs << ", %cv: " << cTs << "):\n"
       << "        linalg.yield %cv : " << cTs << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── unary elementwise ops ────────────────────────────────────────────────
  if constexpr (Policy::unary) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr) return "";
    int rank = inputs[0]->rankOf();
    std::string yTs;
    std::string yAccTs;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps, yTs, yAccTs,
                               outputUnsigned)) {
      return "";
    }
    std::string unaryAccTs = accTs;
    if (unaryProducesFloatingOutput(*emitter)) {
      if (accTs == "f64" || yAccTs == "f64") {
        unaryAccTs = "f64";
      } else if (accTs == "f32" || yAccTs == "f32") {
        unaryAccTs = "f32";
      } else if (accTs == "f16" || yAccTs == "f16") {
        unaryAccTs = "f16";
      } else {
        return "";
      }
    }
    const std::string xType = mlirMemrefBody(inputs[0], ts);
    const std::string yType = mlirMemrefBody(outputs[0], yTs);

    if (vulkanArgumentContractAcceptsInputCount(*emitter, 3) &&
        numIn == 3) {
      std::string lowerTs, lowerAcc, upperTs, upperAcc;
      bool lowerUnsigned = false;
      bool upperUnsigned = false;
      if (!selectMlirScalarTypes(inputs[1]->dataType(), caps, lowerTs,
                                 lowerAcc, lowerUnsigned) ||
          !selectMlirScalarTypes(inputs[2]->dataType(), caps, upperTs,
                                 upperAcc, upperUnsigned)) {
        return "";
      }
      const std::string lowerType = mlirMemrefBody(inputs[1], lowerTs);
      const std::string upperType = mlirMemrefBody(inputs[2], upperTs);
      std::ostringstream dimensions;
      std::string iterTypes;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) dimensions << ", ";
        dimensions << "d" << d;
        if (d != 0) iterTypes += ", ";
        iterTypes += "\"parallel\"";
      }
      const std::string dims = dimensions.str();
      const std::string identityMap =
          "affine_map<(" + dims + ") -> (" + dims + ")>";
      auto scalarMap = [&](NDArray* bound) {
        std::ostringstream zeros;
        // NDArray's shape accessors are historically non-const even though
        // querying the frozen view metadata does not mutate the array.
        const int boundRank = const_cast<NDArray*>(bound)->rankOf();
        for (int d = 0; d < boundRank; ++d) {
          if (d != 0) zeros << ", ";
          zeros << "0";
        }
        return "affine_map<(" + dims + ") -> (" + zeros.str() + ")>";
      };
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         << "%L: memref<" << lowerType << ">, "
         << "%U: memref<" << upperType << ">, "
         << "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {nd4j.op_hash = "
         << static_cast<long long>(slot.ident.opHash)
         << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.unary = true, nd4j.bounds_from_inputs = true"
         << ", nd4j.input0_unsigned = "
         << (isUnsigned ? "true" : "false")
         << ", nd4j.input1_unsigned = "
         << (lowerUnsigned ? "true" : "false")
         << ", nd4j.input2_unsigned = "
         << (upperUnsigned ? "true" : "false")
         << ", nd4j.output_unsigned = "
         << (outputUnsigned ? "true" : "false") << ",\n"
         << "                    indexing_maps = [" << identityMap << ", "
         << scalarMap(inputs[1]) << ", " << scalarMap(inputs[2]) << ", "
         << identityMap << "],\n"
         << "                    iterator_types = [" << iterTypes << "]}\n"
         << "      ins(%X, %L, %U : memref<" << xType << ">, memref<"
         << lowerType << ">, memref<" << upperType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << ts << ", %lv: " << lowerTs
         << ", %uv: " << upperTs << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }

    double scalar0 = 0.0;
    double scalar1 = 0.0;
    // MatchConditionBool reads {compare, eps, mode}; the third value is frozen
    // only when the caller supplied all three (CPU yields false without them).
    std::string scalar2Attribute;
    switch (semanticRecipeForSlot(*emitter, slot)) {
      case VulkanKernelRecipe::MATCH_CONDITION_UNARY:
        if (slot.args.numTArgs == 3) {
          scalar0 = slot.args.tArgs[0];
          scalar1 = slot.args.tArgs[1];
          std::ostringstream mode;
          mode << std::scientific
               << std::setprecision(std::numeric_limits<double>::max_digits10)
               << ", nd4j.scalar2 = " << slot.args.tArgs[2] << " : f64";
          scalar2Attribute = mode.str();
        }
        break;
      // The CPU ops apply these parameters through applyScalar or a
      // static_cast<T>, i.e. rounded to the storage type (lrelu first narrows
      // its alpha to float); HALF/BFLOAT16 kernels compute in f32 against that
      // rounded value.
      case VulkanKernelRecipe::LEAKY_RELU:
        scalar0 = roundToStorage(
            scalarTypeDonor->dataType(),
            static_cast<float>(slot.args.numTArgs == 1 ? slot.args.tArgs[0]
                                                       : 0.01));
        break;
      case VulkanKernelRecipe::ELU:
        scalar0 = roundToStorage(
            scalarTypeDonor->dataType(),
            slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0);
        break;
      case VulkanKernelRecipe::SCALE:
        scalar0 = slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0;
        break;
      case VulkanKernelRecipe::RELU:
      case VulkanKernelRecipe::THRESHOLDED_RELU:
      case VulkanKernelRecipe::RELU6:
        scalar0 = roundToStorage(
            scalarTypeDonor->dataType(),
            slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 0.0);
        break;
      case VulkanKernelRecipe::CLIP_BY_VALUE:
        // Both the declarable and the legacy (ops.h ClipByValue) contracts
        // admit exactly the {min, max} pair; validation rejects anything else.
        if (slot.args.numTArgs < 2) return "";
        scalar0 = slot.args.tArgs[0];
        scalar1 = slot.args.tArgs[1];
        break;
      case VulkanKernelRecipe::COMPARE_AND_SET_TRANSFORM:
        // Frozen {compare, set, eps, mode}; the contract admits exactly four.
        scalar2Attribute = compareAndSetAttributes(slot, true);
        if (scalar2Attribute.empty()) return "";
        break;
      case VulkanKernelRecipe::SCALED_TANH:
      case VulkanKernelRecipe::AFFINE:
      case VulkanKernelRecipe::SET_RANGE:
        scalar0 = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0;
        scalar1 = slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 1.0;
        break;
      case VulkanKernelRecipe::STABILIZE:
        scalar0 = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1e-5;
        break;
      default:
        break;
    }

    // Storage-sensitive HALF expm1 keeps widened AccT, but must saturate at
    // HALF's finite limit. Carry this semantic in the module/cache identity.
    if (semanticRecipeForSlot(*emitter, slot) == VulkanKernelRecipe::EXPM1 &&
        inputs[0]->dataType() == sd::DataType::HALF) {
      scalar2Attribute += ", nd4j.expm1_half_storage = true";
    }

    auto dimList = [&]() -> std::string {
      std::ostringstream s;
      for (int d = 0; d < rank; ++d) { if (d > 0) s << ", "; s << "d" << d; }
      return s.str();
    };
    std::string dims = dimList();
    std::string affineId = "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) { if (d > 0) iterTypes += ", "; iterTypes += "\"parallel\""; }

    ss << "module {\n"
       << "  func.func @main(%X: memref<" << xType << ">, "
       <<                  "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << emitterIdentityAttributes(slot)
       << ", nd4j.accumulator_type = " << unaryAccTs
       << ", nd4j.unary = true, nd4j.scalar0 = "
       << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10)
       << scalar0 << " : f64, nd4j.scalar1 = " << scalar1
       << " : f64" << scalar2Attribute << ", nd4j.input0_unsigned = "
       << (isUnsigned ? "true" : "false")
       << ", nd4j.output_unsigned = "
       << (outputUnsigned ? "true" : "false")
       << ", nd4j.input0_fp8_kind = "
       << vulkanFloat8Kind(inputs[0]->dataType()) << " : i32"
       << ", nd4j.output_fp8_kind = "
       << vulkanFloat8Kind(outputs[0]->dataType()) << " : i32"
       << ", nd4j.output_bool = "
       << (DataTypeUtils::isB(outputs[0]->dataType()) ? "true" : "false")
       << ",\n"
       << "                    indexing_maps = [" << affineId << ", " << affineId << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%X : memref<" << xType << ">)\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %yv: " << yTs << "):\n"
       << "        linalg.yield %yv : " << yTs << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── softmax ───────────────────────────────────────────────────────────────
  if constexpr (Policy::softmax) {
    // Rank-generic, last-axis-only softmax. Just like top_k above, this
    // linalg.generic is purely an ABI/attribute carrier with an identity
    // placeholder body -- the real per-row max/sum/normalize algorithm is
    // supplied entirely by SoftmaxToSpirv's lowering (VulkanOpLowerings.cpp),
    // which pattern-matches on the nd4j.op_hash marker and replaces this
    // generic op wholesale. The indexing maps only need to type-check for
    // the actual rank (identity map on both operands, since input/output
    // have identical shape); iterator_types mark every leading dimension
    // "parallel" and the trailing (softmax) dimension "reduction" to reflect
    // real semantics even though this body is never executed as written.
    const int rank = inputs[0]->rankOf();
    int64_t axis = rank - 1;
    if (slot.args.numIArgs == 1 &&
        !normalizeAxis(slot.args.iArgs[0], rank, axis)) {
      return "";
    }
    const std::string xType = mlirMemrefBody(inputs[0], ts);
    const std::string yType = mlirMemrefBody(outputs[0], ts);

    std::ostringstream dimsStream;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) dimsStream << ", ";
      dimsStream << "d" << d;
    }
    const std::string dims = dimsStream.str();
    const std::string affineId =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) iterTypes += ", ";
      iterTypes += (d == axis) ? "\"reduction\"" : "\"parallel\"";
    }

    const auto* softmaxEmitter = emitterForSlot(slot);
    if (softmaxEmitter != nullptr &&
        softmaxEmitter->recipe == VulkanKernelRecipe::SOFTMAX_BP) {
      // softmax_bp(x, gradO, softmaxOut). A one-element gradO is broadcast
      // through a constant map; SoftmaxToSpirv reads it the same way.
      const std::string gType = mlirMemrefBody(inputs[1], ts);
      const std::string sType = mlirMemrefBody(inputs[2], ts);
      std::string gMap = affineId;
      if (!inputs[1]->isSameShape(outputs[0])) {
        std::string zeros;
        for (int d = 0; d < inputs[1]->rankOf(); ++d) {
          if (d > 0) zeros += ", ";
          zeros += "0";
        }
        gMap = "affine_map<(" + dims + ") -> (" + zeros + ")>";
      }
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%G: memref<" << gType << ">, "
         <<                  "%S: memref<" << sType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = "
         << static_cast<long long>(slot.ident.opHash)
         << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.softmax_axis = " << axis << " : i64"
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << affineId << ", "
         << gMap << ", " << affineId << ", " << affineId << "],\n"
         << "                    iterator_types = [" << iterTypes << "]}\n"
         << "      ins(%X, %G, %S : memref<" << xType << ">, memref<" << gType
         << ">, memref<" << sType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << ts << ", %gv: " << ts << ", %sv: " << ts
         << ", %yv: " << ts << "):\n"
         << "        linalg.yield %yv : " << ts << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }

    ss << "module {\n"
       << "  func.func @main(%X: memref<" << xType << ">, "
       <<                  "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.softmax_axis = " << axis << " : i64"
         << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    indexing_maps = [" << affineId << ",\n"
       << "                                     " << affineId << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%X : memref<" << xType << ">)\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %yv: " << ts << "):\n"
       << "        linalg.yield %yv : " << ts << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── cumsum (prefix scan over a frozen axis set) ───────────────────────────
  // ABI/attribute carrier only, like softmax/top_k: PrefixScanToSpirv
  // replaces it wholesale using the frozen mask/exclusive/reverse below.
  if constexpr (Policy::prefixScan) {
    const int rank = inputs[0]->rankOf();
    uint64_t mask = 0;
    if (!prefixScanAxisMask(slot, rank, mask)) return "";
    const bool exclusive = slot.args.iArgs[0] == 1;
    const bool reverse = slot.args.iArgs[1] == 1;
    const std::string xType = mlirMemrefBody(inputs[0], ts);
    const std::string yType = mlirMemrefBody(outputs[0], ts);

    std::ostringstream dimsStream;
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) {
        dimsStream << ", ";
        iterTypes += ", ";
      }
      dimsStream << "d" << d;
      iterTypes += "\"parallel\"";
    }
    const std::string dims = dimsStream.str();
    const std::string affineId =
        "affine_map<(" + dims + ") -> (" + dims + ")>";

    ss << "module {\n"
       << "  func.func @main(%X: memref<" << xType << ">, "
       <<                  "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.prefix_scan = true, nd4j.scan_axis_mask = "
       << static_cast<long long>(mask) << " : i64, nd4j.exclusive = "
       << (exclusive ? "true" : "false") << ", nd4j.reverse = "
       << (reverse ? "true" : "false") << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    indexing_maps = [" << affineId << ", "
       << affineId << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%X : memref<" << xType << ">)\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %yv: " << ts << "):\n"
       << "        linalg.yield %yv : " << ts << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── Token sampler family (sampling_penalties, typical_p_filter,
  // xtc_filter, token_sample) ───────────────────────────────────────────────
  // Never emitted as ONE module: recordOp() routes every TOKEN_SAMPLER slot
  // to recordTokenSamplerStages(), which assembles a fixed sequence of
  // per-stage carrier modules (emitSamplerStageModule) whose sampling config
  // lives in the RUNTIME_PARAMS buffer, not in the kernel source.
  if constexpr (Policy::tokenSampler) {
    return "";
  }

  // ── weighted loss (frozen reduction mode) ─────────────────────────────────
  // ABI/attribute carrier only: WeightedLossToSpirv replaces it wholesale.
  // The loop domain is the labels' shape; weights map their size-1 extents to
  // 0 (a rank-0 weight has no results), and the scalar modes map the output
  // to constants.
  if constexpr (Policy::weightedLoss) {
    const sd::LongType mode = slot.args.iArgs[0];
    const int rank = inputs[0]->rankOf();
    std::ostringstream dimsStream;
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) {
        dimsStream << ", ";
        iterTypes += ", ";
      }
      dimsStream << "d" << d;
      iterTypes += mode == 0 ? "\"parallel\"" : "\"reduction\"";
    }
    const std::string dims = dimsStream.str();
    const std::string identity =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    auto broadcastMap = [&](NDArray* operand) {
      std::string results;
      const int operandRank = operand->rankOf();
      for (int d = 0; d < operandRank; ++d) {
        if (d > 0) results += ", ";
        const int loopDim = rank - operandRank + d;
        results += operand->sizeAt(d) == 1 || loopDim < 0
                       ? std::string("0")
                       : "d" + std::to_string(loopDim);
      }
      return "affine_map<(" + dims + ") -> (" + results + ")>";
    };
    const std::string pType = mlirMemrefBody(inputs[0], ts);
    const std::string wType = mlirMemrefBody(inputs[1], ts);
    const std::string lType = mlirMemrefBody(inputs[2], ts);
    const std::string yType = mlirMemrefBody(outputs[0], ts);
    const std::string yMap = mode == 0 ? identity : broadcastMap(outputs[0]);

    ss << "module {\n"
       << "  func.func @main(%P: memref<" << pType << ">, "
       <<                  "%W: memref<" << wType << ">, "
       <<                  "%L: memref<" << lType << ">, "
       <<                  "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.loss_reduction = " << mode << " : i64"
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    indexing_maps = [" << identity << ", "
       << broadcastMap(inputs[1]) << ", " << identity << ", " << yMap
       << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%P, %W, %L : memref<" << pType << ">, memref<" << wType
       << ">, memref<" << lType << ">)\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(%pv: " << ts << ", %wv: " << ts << ", %lv: " << ts
       << ", %yv: " << ts << "):\n"
       << "        linalg.yield %yv : " << ts << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── broadcastable binary backprop (add_bp / subtract_bp / multiply_bp) ────
  // ABI/attribute carrier only: BroadcastBinaryBpToSpirv replaces it
  // wholesale. Operands: (x, y, eps) -> (dLdx, dLdy); the loop domain is the
  // broadcast eps shape.
  if constexpr (Policy::broadcastBinaryBp) {
    return trainingCarrierModule(static_cast<long long>(slot.ident.opHash), ts,
                                 accTs, "", inputs[2], inputs, numIn, outputs,
                                 numOut);
  }

  // ── matmul backprop (frozen transposes and alpha) ─────────────────────────
  // ABI/attribute carrier only: MatmulBpToSpirv replaces it wholesale.
  // Operands: (x, y, eps) -> (dLdx, dLdy); the loop domain is dLdx's shape.
  if constexpr (Policy::matmulBp) {
    const int iArgCount = slot.args.numIArgs;
    const int transX =
        iArgCount > 0 && slot.args.iArgs[0] != 0 ? 1 : 0;
    const int transY =
        iArgCount > 1 && slot.args.iArgs[1] != 0 ? 1 : 0;
    const int transZ =
        iArgCount > 2 && slot.args.iArgs[2] != 0 ? 1 : 0;
    const double alpha =
        slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
    // Both gradients are block GEMV / tiled GEMM products in one launch.
    VulkanMatmulCarrierPlan plan;
    if (planSlotMatmul(slot, inputs, numIn, outputs, numOut, caps, plan) != 1) {
      return "";
    }
    std::ostringstream attrs;
    attrs << ", nd4j.trans_x = " << transX << " : i64"
          << ", nd4j.trans_y = " << transY << " : i64"
          << ", nd4j.trans_z = " << transZ << " : i64"
          << ", nd4j.alpha = " << mlirFloatLiteral(alpha) << " : f64"
          << plan.headerAttrs();
    return trainingCarrierModule(static_cast<long long>(slot.ident.opHash), ts,
                                 accTs, attrs.str(), outputs[0], inputs, numIn,
                                 outputs, numOut);
  }

  // ── weighted loss gradient (frozen reduction mode) ────────────────────────
  // ABI/attribute carrier only: WeightedLossGradToSpirv replaces it wholesale.
  // Operands: (predictions, weights, labels) -> (dLdp, dLdw, dLdl); the loop
  // domain is the labels' shape.
  if constexpr (Policy::weightedLossGrad) {
    std::ostringstream attrs;
    attrs << ", nd4j.loss_reduction = " << slot.args.iArgs[0] << " : i64"
          << rowWorkgroupSizeAttr(caps);
    return trainingCarrierModule(static_cast<long long>(slot.ident.opHash), ts,
                                 accTs, attrs.str(), inputs[2], inputs, numIn,
                                 outputs, numOut);
  }

  // ── optimizer updater (runtime-param coefficients) ────────────────────────
  // ABI/attribute carrier only: OptimizerUpdaterToSpirv replaces it
  // wholesale. Operands: (grad, state..., params) -> (update, state...) in
  // the updater op's order; the loop domain is the gradient's shape. The
  // scalar coefficients are computed host-side in T with the CPU helper's
  // exact expressions (see computeOptimizerUpdaterCoefficients) and travel
  // in the trailing RUNTIME_PARAMS word buffer (optimizerUpdaterParamWords),
  // repacked from the slot's current args before every execute/replay. Only
  // the buffer LENGTH (recipe coefficient count x 1 or 2 words, i.e. recipe
  // and dtype) reaches the kernel source, so the module text depends only on
  // recipe/dtype/shape and a new lr/iteration never recompiles.
  if constexpr (Policy::optimizerUpdater) {
    if (scalarEmitter == nullptr) return "";
    std::vector<uint32_t> paramWords;
    if (!optimizerUpdaterParamWords(slot, scalarEmitter->recipe,
                                    inputs[0]->dataType(), paramWords)) {
      return "";
    }
    return trainingCarrierModule(static_cast<long long>(slot.ident.opHash), ts,
                                 accTs, "", inputs[0], inputs, numIn,
                                 outputs, numOut,
                                 static_cast<int>(paramWords.size()));
  }

  // ── einsum (frozen equation) ──────────────────────────────────────────────
  // ABI/attribute carrier only: EinsumToSpirv replaces it wholesale using the
  // explicit equation below. The output map is the identity over the output
  // rank; inputs use constant maps because their extents are tied to the
  // output only through the equation's labels.
  if constexpr (Policy::einsum) {
    VulkanEinsumContract contract;
    std::string reason;
    if (!vulkanEinsumContract(slot, inputs, numIn, outputs[0], contract,
                              reason)) {
      return "";
    }
    const int outRank = outputs[0]->rankOf();
    std::ostringstream dimsStream;
    std::string iterTypes;
    for (int d = 0; d < outRank; ++d) {
      if (d > 0) {
        dimsStream << ", ";
        iterTypes += ", ";
      }
      dimsStream << "d" << d;
      iterTypes += "\"parallel\"";
    }
    const std::string dims = dimsStream.str();
    auto constantMap = [&](int inputRank) {
      std::string results;
      for (int d = 0; d < inputRank; ++d) {
        if (d > 0) results += ", ";
        results += "0";
      }
      return "affine_map<(" + dims + ") -> (" + results + ")>";
    };

    std::vector<std::string> inputTypes(static_cast<size_t>(numIn));
    for (int i = 0; i < numIn; ++i) {
      inputTypes[static_cast<size_t>(i)] = mlirMemrefBody(inputs[i], ts);
    }
    const std::string yType = mlirMemrefBody(outputs[0], ts);

    ss << "module {\n"
       << "  func.func @main(";
    for (int i = 0; i < numIn; ++i) {
      ss << "%I" << i << ": memref<" << inputTypes[static_cast<size_t>(i)]
         << ">, ";
    }
    ss << "%Y: memref<" << yType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.einsum = \"" << contract.equation << "\",\n"
       << "                    indexing_maps = [";
    for (int i = 0; i < numIn; ++i) {
      ss << constantMap(inputs[i]->rankOf()) << ", ";
    }
    ss << "affine_map<(" << dims << ") -> (" << dims << ")>],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "%I" << i;
    }
    ss << " : ";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "memref<" << inputTypes[static_cast<size_t>(i)] << ">";
    }
    ss << ")\n"
       << "      outs(%Y : memref<" << yType << ">) {\n"
       << "      ^bb0(";
    for (int i = 0; i < numIn; ++i) {
      ss << "%a" << i << ": " << ts << ", ";
    }
    ss << "%yv: " << ts << "):\n"
       << "        linalg.yield %yv : " << ts << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── top_k (last-dimension rank-2 selection) ───────────────────────────────
  if constexpr (Policy::topK) {
    const sd::LongType k = slot.args.iArgs[0];
    const bool sorted = slot.args.bArgs[0];
    const std::string xType = mlirMemrefBody(inputs[0], ts);
    const std::string valuesType = mlirMemrefBody(outputs[0], ts);
    const std::string indicesType = mlirMemrefBody(outputs[1], "i64");

    // One GPU invocation per row; the real compare-exchange-insertion
    // top-k selection is supplied entirely by TopKToSpirv's lowering
    // (VulkanOpLowerings.cpp), which pattern-matches on the nd4j.top_k
    // marker below and replaces this generic op wholesale -- this
    // linalg.generic is purely an ABI/attribute carrier, same as
    // softmax/layer_norm above. X's column extent (n) and the outputs'
    // column extent (k) are independent, so X/Values/Indices are all
    // indexed by the row index d0 only with a frozen column 0 -- the same
    // "degenerate map for a mismatched-shape operand" trick already used
    // above for multiOutputElementwise's "count" input and for gather's
    // table map.
    const std::string rowMap = "affine_map<(d0) -> (d0, 0)>";

    ss << "module {\n"
       << "  func.func @main(%X: memref<" << xType << ">, "
       <<                  "%Values: memref<" << valuesType << ">, "
       <<                  "%Indices: memref<" << indicesType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs
       << ", nd4j.top_k = true, nd4j.k = " << static_cast<long long>(k)
       << " : i64, nd4j.sorted = " << (sorted ? "true" : "false") << ",\n"
       << "                    indexing_maps = [" << rowMap << ", " << rowMap
       << ", " << rowMap << "],\n"
       << "                    iterator_types = [\"parallel\"]}\n"
       << "      ins(%X : memref<" << xType << ">)\n"
       << "      outs(%Values, %Indices : memref<" << valuesType << ">, "
       <<                                "memref<" << indicesType << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %vv: " << ts << ", %iv: i64):\n"
       << "        linalg.yield %vv, %iv : " << ts << ", i64\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── layer_norm ────────────────────────────────────────────────────────────
  if constexpr (Policy::layerNorm) {
    // Any rank >= 1, normalized over the last axis (fused_layer_norm, and
    // layer_norm with axis and gain dimension on the last axis): every
    // leading dimension is parallel, the last one is the reduction.
    const int rank = inputs[0]->rankOf();
    std::string dims;
    std::string iterators;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        dims += ", ";
        iterators += ", ";
      }
      dims += "d" + std::to_string(d);
      iterators += d == rank - 1 ? "\"reduction\"" : "\"parallel\"";
    }
    const std::string identityMap =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    const std::string gammaMap = "affine_map<(" + dims + ") -> (d" +
                                 std::to_string(rank - 1) + ")>";
    bool hasGamma = (numIn >= 2 && inputs[1] != nullptr);
    bool hasBeta  = (numIn >= 3 && inputs[2] != nullptr);
    const auto* emitter = emitterForSlot(slot);
    const double eps =
        emitter != nullptr &&
                hasVulkanEmitterTrait(
                    *emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER) &&
                slot.args.numTArgs == 1
            ? slot.args.tArgs[0]
            : 1.0e-5;
    const std::string epsLiteral = mlirFloatLiteral(eps);
    std::vector<std::string> inputStorageTypes;
    std::vector<std::string> outputStorageTypes;
    if (!selectMlirFloatingContract(
            inputs, numIn, outputs, numOut, caps, inputStorageTypes,
            outputStorageTypes, accTs)) {
      return "";
    }
    const std::string& xTs = inputStorageTypes[0];
    const std::string& yTs = outputStorageTypes[0];
    const std::string xType = mlirMemrefBody(inputs[0], xTs);
    const std::string yType = mlirMemrefBody(outputs[0], yTs);
    const std::string gammaType =
        hasGamma ? mlirMemrefBody(inputs[1], inputStorageTypes[1]) : "";
    const std::string betaType =
        hasBeta ? mlirMemrefBody(inputs[2], inputStorageTypes[2]) : "";

    if (hasGamma && hasBeta) {
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%gamma: memref<" << gammaType << ">, "
         <<                  "%beta: memref<" << betaType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.epsilon = " << epsLiteral << " : " << accTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identityMap << ",\n"
         << "                                     " << gammaMap << ",\n"
         << "                                     " << gammaMap << ",\n"
         << "                                     " << identityMap << "],\n"
         << "                    iterator_types = [" << iterators << "]}\n"
         << "      ins(%X, %gamma, %beta : memref<" << xType << ">, "
         <<                               "memref<" << gammaType << ">, "
         <<                               "memref<" << betaType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << xTs << ", %gv: "
         << inputStorageTypes[1] << ", %bv: " << inputStorageTypes[2]
         << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
    } else if (hasGamma) {
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%gamma: memref<" << gammaType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.epsilon = " << epsLiteral << " : " << accTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identityMap << ",\n"
         << "                                     " << gammaMap << ",\n"
         << "                                     " << identityMap << "],\n"
         << "                    iterator_types = [" << iterators << "]}\n"
         << "      ins(%X, %gamma : memref<" << xType << ">, "
         <<                         "memref<" << gammaType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << xTs << ", %gv: "
         << inputStorageTypes[1] << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
    } else {
      ss << "module {\n"
         << "  func.func @main(%X: memref<" << xType << ">, "
         <<                  "%Y: memref<" << yType << ">) {\n"
         << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.accumulator_type = " << accTs
         << ", nd4j.epsilon = " << epsLiteral << " : " << accTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identityMap << ",\n"
         << "                                     " << identityMap << "],\n"
         << "                    iterator_types = [" << iterators << "]}\n"


         << "      ins(%X : memref<" << xType << ">)\n"
         << "      outs(%Y : memref<" << yType << ">) {\n"
         << "      ^bb0(%xv: " << xTs << ", %yv: " << yTs << "):\n"
         << "        linalg.yield %yv : " << yTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
    }
    return ss.str();
  }

  // ── gather / embedding_lookup (static-axis rank-N table, vector indices) ─
  // One linalg.generic -> one GatherToSpirv dispatch for every axis: output
  // coordinate d_axis selects the id, the table is read at the output
  // coordinates with d_axis replaced by the clamped id. embedding_lookup's
  // single iArg is the partition mode, so its axis is always 0 (as admitted by
  // opIsRecordableTyped<GatherPolicy>).
  if constexpr (Policy::gather) {
    VulkanIndexStorage indexStorage;
    if (!selectVulkanIndexStorage(inputs[1]->dataType(), caps, indexStorage)) {
      return "";
    }
    const std::string& its = indexStorage.elementType;
    const auto* gatherEmitter = emitterForSlot(slot);
    int64_t axis = 0;
    if (gatherEmitter != nullptr && usesAxisIndexedLookupSchedule(*gatherEmitter) &&
        slot.args.numIArgs == 1 &&
        !normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
      return "";
    }
    if (axis < 0 || axis >= inputs[0]->rankOf()) return "";
    const std::string& fty = ts;
    const std::string tableType = mlirMemrefBody(inputs[0], fty);
    const std::string indicesType = vulkanIndexMemrefBody(inputs[1], indexStorage);
    const std::string outputType = mlirMemrefBody(outputs[0], fty);

    std::ostringstream dimensions;
    std::ostringstream iterators;
    for (int d = 0; d < outputs[0]->rankOf(); ++d) {
      if (d != 0) {
        dimensions << ", ";
        iterators << ", ";
      }
      dimensions << "d" << d;
      iterators << "\"parallel\"";
    }
    const std::string dims = dimensions.str();
    std::ostringstream tableDimensions;
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (d != 0) tableDimensions << ", ";
      tableDimensions << (d == axis ? "0" : "d" + std::to_string(d));
    }
    const std::string tableMap =
        "affine_map<(" + dims + ") -> (" + tableDimensions.str() + ")>";
    // bytePairs views the 16-bit ids as [len, 2] bytes; the lowering reads both.
    const std::string indicesMap =
        "affine_map<(" + dims + ") -> (d" + std::to_string(axis) +
        (indexStorage.bytePairs ? ", 0" : "") + ")>";
    const std::string outputMap =
        "affine_map<(" + dims + ") -> (" + dims + ")>";

    ss << "module {\n"
       << "  func.func @main("
       <<   "%table: memref<" << tableType << ">, "
       <<   "%indices: memref<" << indicesType << ">, "
       <<   "%out: memref<" << outputType << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.axis = " << static_cast<long long>(axis) << " : i64"
       // Grid-stride launch geometry (catalogDispatchGeometry dispatches
       // rowKernelGeometry(output length, 1, caps)).
       << rowWorkgroupSizeAttr(caps) << ",\n"
       // Index value semantics follow CPU/CUDA (static_cast<LongType>):
       // UINT8/UINT16 ids zero-extend, UINT32 ids compare unsigned; UINT64 ids
       // are reinterpreted as signed 64-bit, so an id above INT64_MAX is
       // negative and clamps to 0 exactly as on the host and in the CUDA
       // widening kernel (selectVulkanIndexStorage).
       << "                    nd4j.index_unsigned = "
       << (indexStorage.isUnsigned ? "true" : "false")
       << ", nd4j.index_byte_pairs = "
       << (indexStorage.bytePairs ? "true" : "false")
       << ",\n                    indexing_maps = [" << tableMap
       << ", " << indicesMap << ", " << outputMap << "],\n"
       << "                    iterator_types = [" << iterators.str()
       << "]}\n"
       << "      ins(%table, %indices : memref<" << tableType << ">, "
       <<                              "memref<" << indicesType << ">)\n"
       << "      outs(%out : memref<" << outputType << ">) {\n"
       << "      ^bb0(%tv: " << fty << ", %iv: " << its << ", %ov: " << fty << "):\n"
       << "        linalg.yield %ov : " << fty << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── concat ────────────────────────────────────────────────────────────────
  if constexpr (Policy::concat) {
    int rank = inputs[0]->rankOf();
    const std::string& fty = ts;

    int64_t axis = -1;
    if (!normalizeAxis(slot.args.iArgs[0], rank, axis)) return "";

    auto buildShape = [&](NDArray* array) {
      return mlirMemrefBody(array, fty);
    };
    const std::string outShape = mlirMemrefBody(outputs[0], fty);

    auto dimList = [&]() -> std::string {
      std::ostringstream s;
      for (int d = 0; d < rank; ++d) { if (d > 0) s << ", "; s << "d" << d; }
      return s.str();
    };
    auto zeroList = [&]() -> std::string {
      std::ostringstream s;
      for (int d = 0; d < rank; ++d) { if (d > 0) s << ", "; s << "0"; }
      return s.str();
    };
    std::string dims = dimList();
    // The linalg.generic is an ABI carrier. Concat's trait-selected lowering
    // owns the real per-input index equations, so inputs use the same inert
    // zero maps as the shared descriptor-driven movement carrier.
    std::string affineInput =
        "affine_map<(" + dims + ") -> (" + zeroList() + ")>";
    std::string affineOutput =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) { if (d > 0) iterTypes += ", "; iterTypes += "\"parallel\""; }

    ss << "module {\n"
       << "  func.func @main(";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "%in" << i << ": memref<" << buildShape(inputs[i]) << ">";
    }
    ss << ", %out: memref<" << outShape << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64, nd4j.axis = " << axis << " : i64"
       // Grid-stride launch geometry (catalogDispatchGeometry dispatches
       // rowKernelGeometry(output length, 1, caps)).
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    nd4j.num_inputs = " << numIn << " : i64,\n"
       << "                    indexing_maps = [";

    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << affineInput;
    }

    ss << ", " << affineOutput << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "%in" << i;
    }
    ss << " : ";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "memref<" << buildShape(inputs[i]) << ">";
    }
    ss << ")\n"
       << "      outs(%out : memref<" << outShape << ">) {\n"
       << "      ^bb0(";
    for (int i = 0; i < numIn; ++i) {
      if (i > 0) ss << ", ";
      ss << "%iv" << i << ": " << fty;
    }
    ss << ", %ov: " << fty << "):\n"
       << "        linalg.yield %ov : " << fty << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── transpose / permute ──────────────────────────────────────────────────
  if constexpr (Policy::transpose) {
    int rank = inputs[0]->rankOf();
    const std::string& fty = ts;
    std::vector<int64_t> perm;
    if (!permutationForSlot<Policy>(slot, rank, perm)) return "";

    // Build perm vector attribute string: [p0, p1, ...]
    auto buildShape = [&](NDArray* array) {
      return mlirMemrefBody(array, fty);
    };

    auto dimList = [&]() -> std::string {
      std::ostringstream s;
      for (int d = 0; d < rank; ++d) { if (d > 0) s << ", "; s << "d" << d; }
      return s.str();
    };
    std::string dims = dimList();
    // linalg.generic iterates the output domain.  Map those output indices back
    // to the input with the inverse permutation so MLIR can verify operands
    // whose dimensions are reordered.  The trait-selected lowering consumes
    // the same permutation attribute when it emits the device index equations.
    std::vector<int64_t> inversePermutation(static_cast<size_t>(rank));
    for (int d = 0; d < rank; ++d) {
      inversePermutation[static_cast<size_t>(perm[static_cast<size_t>(d)])] = d;
    }
    std::ostringstream inputDimensions;
    for (int d = 0; d < rank; ++d) {
      if (d > 0) inputDimensions << ", ";
      inputDimensions << "d"
                      << inversePermutation[static_cast<size_t>(d)];
    }
    std::string affineInput =
        "affine_map<(" + dims + ") -> (" + inputDimensions.str() + ")>";
    std::string affineOutput =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string iterTypes;
    for (int d = 0; d < rank; ++d) { if (d > 0) iterTypes += ", "; iterTypes += "\"parallel\""; }

    std::string permStr;
    {
      std::ostringstream ps;
      ps << "array<i64";
      if (rank > 0) ps << ": ";
      for (int d = 0; d < rank; ++d) {
        if (d > 0) ps << ", ";
        ps << perm[d];
      }
      ps << ">";
      permStr = ps.str();
    }

    ss << "module {\n"
       << "  func.func @main("
       <<   "%X: memref<" << buildShape(inputs[0]) << ">, "
       <<   "%Y: memref<" << buildShape(outputs[0]) << ">) {\n"
       << "    linalg.generic {" << "nd4j.op_hash = " << static_cast<long long>(slot.ident.opHash) << " : i64"
       // Grid-stride launch geometry (catalogDispatchGeometry dispatches
       // rowKernelGeometry(output length, 1, caps)).
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    nd4j.permutation = " << permStr << ",\n"
       << "                    indexing_maps = [" << affineInput << ", " << affineOutput << "],\n"
       << "                    iterator_types = [" << iterTypes << "]}\n"
       << "      ins(%X : memref<" << buildShape(inputs[0]) << ">)\n"
       << "      outs(%Y : memref<" << buildShape(outputs[0]) << ">) {\n"
       << "      ^bb0(%xv: " << fty << ", %yv: " << fty << "):\n"
       << "        linalg.yield %yv : " << fty << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  // ── Static equal split / unstack ─────────────────────────────────────────
  if constexpr (Policy::split) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numIn != 1 || numOut < 1) return "";
    std::string outputTs;
    std::string outputAccTs;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps, outputTs,
                               outputAccTs, outputUnsigned) ||
        outputTs != ts || outputUnsigned != isUnsigned) {
      return "";
    }
    for (int i = 1; i < numOut; ++i) {
      std::string localTs;
      std::string localAccTs;
      bool localUnsigned = false;
      if (!selectMlirScalarTypes(outputs[i]->dataType(), caps, localTs,
                                 localAccTs, localUnsigned) ||
          localTs != outputTs || localUnsigned != outputUnsigned) {
        return "";
      }
    }
    int64_t axis = 0;
    const bool removesAxis =
        outputs[0]->rankOf() + 1 == inputs[0]->rankOf();
    if (!removesAxis) {
      if (outputs[0]->rankOf() != inputs[0]->rankOf() ||
          (slot.args.numIArgs == 2 &&
           !normalizeAxis(slot.args.iArgs[1], inputs[0]->rankOf(), axis))) {
        return "";
      }
    } else if (!normalizeAxis(
                   slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
      return "";
    }
    const int loopRank = outputs[0]->rankOf();
    std::ostringstream dimensions;
    std::ostringstream iterators;
    for (int d = 0; d < loopRank; ++d) {
      if (d != 0) {
        dimensions << ", ";
        iterators << ", ";
      }
      dimensions << "d" << d;
      iterators << "\"parallel\"";
    }
    const std::string dims = dimensions.str();
    const std::string outputMap =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::ostringstream inputResults;
    for (int d = 0; d < inputs[0]->rankOf(); ++d) {
      if (d != 0) inputResults << ", ";
      inputResults << "0";
    }
    const std::string inputMap =
        "affine_map<(" + dims + ") -> (" + inputResults.str() + ")>";

    ss << "module {\n  func.func @main(%in: memref<"
       << mlirMemrefBody(inputs[0], ts) << ">";
    for (int i = 0; i < numOut; ++i) {
      ss << ", %out" << i << ": memref<"
         << mlirMemrefBody(outputs[i], outputTs) << ">";
    }
    ss << ") {\n    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.axis = " << axis << " : i64"
       << ", nd4j.num_outputs = " << numOut << " : i64"
       // Grid-stride launch geometry (catalogDispatchGeometry dispatches
       // rowKernelGeometry(outputs[0] length, 1, caps)).
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    indexing_maps = [" << inputMap;
    for (int i = 0; i < numOut; ++i) ss << ", " << outputMap;
    ss << "],\n                    iterator_types = [" << iterators.str()
       << "]}\n      ins(%in : memref<" << mlirMemrefBody(inputs[0], ts)
       << ">)\n      outs(";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "%out" << i;
    }
    ss << " : ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "memref<" << mlirMemrefBody(outputs[i], outputTs) << ">";
    }
    ss << ") {\n      ^bb0(%iv: " << ts;
    for (int i = 0; i < numOut; ++i) {
      ss << ", %ov" << i << ": " << outputTs;
    }
    ss << "):\n        linalg.yield ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "%ov" << i;
    }
    ss << " : ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << outputTs;
    }
    ss << "\n    }\n    return\n  }\n}\n";
    return ss.str();
  }

  // ── Replay-safe constant generation ─────────────────────────────────────
  if constexpr (Policy::constant) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numOut != 1) return "";
    std::string outputTs;
    std::string outputAccTs;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps, outputTs,
                               outputAccTs, outputUnsigned)) {
      return "";
    }
    const int loopRank = outputs[0]->rankOf();
    std::ostringstream dimensions;
    std::ostringstream iterators;
    for (int d = 0; d < loopRank; ++d) {
      if (d != 0) {
        dimensions << ", ";
        iterators << ", ";
      }
      dimensions << "d" << d;
      iterators << "\"parallel\"";
    }
    const std::string dims = dimensions.str();
    const std::string identity =
        "affine_map<(" + dims + ") -> (" + dims + ")>";
    if (hasVulkanEmitterTrait(
            *emitter, VULKAN_EMITTER_TRAIT_RANDOM_STATE)) {
      const bool uniformRandom =
          emitter->recipe == VulkanKernelRecipe::UNIFORM_RANDOM;
      if ((uniformRandom && (numIn != 0 || slot.args.numTArgs != 2)) ||
          (!uniformRandom && numIn > 8)) {
        return "";
      }
      const std::string stateMap =
          "affine_map<(" + dims + ") -> (0)>";
      std::vector<std::string> inputTypes;
      inputTypes.reserve(static_cast<size_t>(numIn));
      for (int i = 0; i < numIn; ++i) {
        std::string inputTs;
        std::string inputAccTs;
        bool inputUnsigned = false;
        if (vulkanInputIsStructuralIndex(*emitter, static_cast<unsigned>(i))) {
          // Shape is allocated by the shape lifecycle; this operand is
          // bound for lifetime/address refresh but never interpreted.
          inputTs = "i32";
        } else if (!selectMlirScalarTypes(inputs[i]->dataType(), caps, inputTs,
                                          inputAccTs, inputUnsigned)) {
          return "";
        }
        inputTypes.push_back(inputTs);
      }
      // The legacy identity (family and op number) is already in
      // emitterIdentityAttributes(); repeating nd4j.legacy_op_num here makes
      // the dictionary attribute unparsable.
      std::ostringstream attributes;
      attributes << ", nd4j.accumulator_type = " << outputAccTs
                 << ", nd4j.random_input_count = " << numIn << " : i64";
      const bool customRandom =
          emitter->recipe == VulkanKernelRecipe::NORMAL_RANDOM ||
          emitter->recipe == VulkanKernelRecipe::EXPONENTIAL_RANDOM ||
          emitter->recipe == VulkanKernelRecipe::BERNOULLI_RANDOM ||
          emitter->recipe == VulkanKernelRecipe::CUSTOM_UNIFORM_RANDOM;
      for (int i = 0; i < slot.args.numTArgs; ++i) {
        attributes << ", nd4j.random_arg" << i << " = ";
        if (customRandom) {
          attributes << mlirF64AttributeLiteral(slot.args.tArgs[i]);
        } else {
          attributes << mlirFloatLiteral(slot.args.tArgs[i]) << " : " << outputAccTs;
        }
      }
      if (uniformRandom) {
        attributes << ", nd4j.random_from = "
                   << mlirFloatLiteral(slot.args.tArgs[0]) << " : "
                   << outputAccTs
                   << ", nd4j.random_to = "
                   << mlirFloatLiteral(slot.args.tArgs[1]) << " : "
                   << outputAccTs;
      }
      ss << "module {\n  func.func @main(%rng: memref<"
         << kVulkanRandomStateWordCount << "xi32>";
      for (int i = 0; i < numIn; ++i) {
        ss << ", %in" << i << ": memref<"
           << mlirMemrefBody(inputs[i], inputTypes[static_cast<size_t>(i)])
           << ">";
      }
      ss << ", %out: memref<" << mlirMemrefBody(outputs[0], outputTs)
         << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << attributes.str() << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << stateMap;
      for (int i = 0; i < numIn; ++i) {
        const bool identityInput =
            inputs[i]->rankOf() == outputs[0]->rankOf() &&
            inputs[i]->isSameShape(outputs[0]);
        std::ostringstream inputMap;
        inputMap << "affine_map<(" << dims << ") -> (";
        for (int d = 0; d < inputs[i]->rankOf(); ++d) {
          if (d != 0) inputMap << ", ";
          inputMap << (identityInput ? "d" + std::to_string(d) : "0");
        }
        inputMap << ")>";
        ss << ", " << inputMap.str();
      }
      ss << ", " << identity
         << "],\n                    iterator_types = ["
         << iterators.str() << "]}\n"
         << "      ins(%rng";
      for (int i = 0; i < numIn; ++i) {
        ss << ", %in" << i;
      }
      ss << " : memref<" << kVulkanRandomStateWordCount << "xi32>";
      for (int i = 0; i < numIn; ++i) {
        ss << ", memref<"
           << mlirMemrefBody(inputs[i], inputTypes[static_cast<size_t>(i)])
           << ">";
      }
      ss << ")\n      outs(%out : memref<"
         << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
         << "      ^bb0(%rngWord: i32";
      for (int i = 0; i < numIn; ++i) {
        // Block arguments live in the linalg.generic region's own scope, but
        // name them distinctly from the enclosing func.func's %inN operands
        // anyway (MLIR's textual parser rejects the reuse as a "redefinition
        // of SSA value", since both are visible at the point the region is
        // parsed).
        ss << ", %bbIn" << i << ": " << inputTypes[static_cast<size_t>(i)];
      }
      ss << ", %ov: " << outputTs << "):\n"
         << "        linalg.yield %ov : " << outputTs
         << "\n    }\n    return\n  }\n}\n";
      return ss.str();
    }
    if (emitter->recipe == VulkanKernelRecipe::LIN_SPACE && numIn == 3) {
      std::vector<std::string> inputTypes(3);
      std::vector<bool> unsignedInputs(3, false);
      for (int i = 0; i < 3; ++i) {
        std::string accumulator;
        bool isUnsigned = false;
        if (!selectMlirScalarTypes(inputs[i]->dataType(), caps, inputTypes[i],
                                   accumulator, isUnsigned)) return "";
        unsignedInputs[i] = isUnsigned;
      }
      // lin_space.cpp reads start and stop with e<double>(0) and the count
      // with e<LongType>(0), and NDArray::linspace (linspaceFillBuffer) stores
      // static_cast<T>(start + step * e) evaluated in double for every output
      // type. A narrower accumulator rounds the step and each element before
      // the store, so the kernel computes in f64 and narrows only at the
      // store; a device without shaderFloat64 cannot produce native's values.
      if (!caps.fp64) return "";
      const std::string computeType = "f64";
      ss << "module {\n  func.func @main(";
      for (int i = 0; i < 3; ++i) {
        if (i) ss << ", ";
        ss << "%in" << i << ": memref<" << mlirMemrefBody(inputs[i], inputTypes[i]) << ">";
      }
      ss << ", %out: memref<" << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << rowWorkgroupSizeAttr(caps)
         << ", nd4j.accumulator_type = " << computeType
         << ", nd4j.linspace_end = "
         << (slot.args.numBArgs == 0 || slot.args.bArgs[0] ? "true" : "false")
         << ", nd4j.output_unsigned = " << (outputUnsigned ? "true" : "false");
      for (int i = 0; i < 3; ++i)
        ss << ", nd4j.input" << i << "_unsigned = " << (unsignedInputs[i] ? "true" : "false");
      ss << ", indexing_maps = [";
      for (int i = 0; i < 3; ++i) {
        ss << "affine_map<(" << dims << ") -> (";
        for (int d = 0; d < inputs[i]->rankOf(); ++d) {
          if (d) ss << ", ";
          ss << "0";
        }
        ss << ")>, ";
      }
      ss << identity << "], iterator_types = [" << iterators.str() << "]}\n"
         << "      ins(%in0, %in1, %in2 : ";
      for (int i = 0; i < 3; ++i) {
        if (i) ss << ", ";
        ss << "memref<" << mlirMemrefBody(inputs[i], inputTypes[i]) << ">";
      }
      ss << ") outs(%out : memref<" << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
         << "      ^bb0(%v0: " << inputTypes[0] << ", %v1: " << inputTypes[1]
         << ", %v2: " << inputTypes[2] << ", %ov: " << outputTs << "):\n"
         << "        linalg.yield %ov : " << outputTs << "\n    }\n    return\n  }\n}\n";
      return ss.str();
    }
    if (hasVulkanEmitterTrait(
            *emitter, VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED)) {
      if (numIn != 0) return "";
      std::ostringstream attributes;
      if (emitter->recipe == VulkanKernelRecipe::EYE) {
        attributes << ", nd4j.eye = true, nd4j.output_unsigned = "
                   << (outputUnsigned ? "true" : "false");
      } else if (emitter->recipe ==
                 VulkanKernelRecipe::MIN_MAX_DATATYPE) {
        double value = 0.0;
        if (!supportedScalarLimit(
                outputs[0]->dataType(), slot.args.iArgs[1] != 0, value)) {
          return "";
        }
        std::ostringstream literal;
        literal << std::scientific
                << std::setprecision(
                       std::numeric_limits<double>::max_digits10)
                << value;
        attributes << ", nd4j.constant_value = " << literal.str()
                   << " : f64, nd4j.output_unsigned = "
                   << (outputUnsigned ? "true" : "false");
      } else if (emitter->recipe == VulkanKernelRecipe::LIN_SPACE) {
        const sd::LongType steps = slot.args.iArgs[0];
        const double start = slot.args.tArgs[0];
        // lin_space.cpp: endSpecified = numB() > 0 ? B_ARG(0) : nInputs >= 2,
        // and this form has no inputs.
        const bool endSpecified =
            slot.args.numBArgs > 0 && slot.args.bArgs[0];
        const double step =
            steps == 1
                ? 0.0
                : (endSpecified
                       ? (slot.args.tArgs[1] - start) /
                             (static_cast<double>(steps) - 1.0)
                       : slot.args.tArgs[1]);
        // NDArray::linspace evaluates start + step * e in double for every
        // output type (see the tensor-control form above).
        if (!caps.fp64) return "";
        const std::string computeType = "f64";
        auto floatLiteral = [](double value) {
          std::ostringstream literal;
          literal << std::scientific
                  << std::setprecision(
                         std::numeric_limits<double>::max_digits10)
                  << value;
          return literal.str();
        };
        attributes << ", nd4j.accumulator_type = " << computeType
                   << ", nd4j.linspace_start = " << floatLiteral(start)
                   << " : " << computeType
                   << ", nd4j.linspace_step = " << floatLiteral(step)
                   << " : " << computeType
                   << ", nd4j.output_unsigned = "
                   << (outputUnsigned ? "true" : "false");
      } else {
        StaticRangeSpec range;
        if (!readStaticRangeSpec(slot, range)) return "";
        auto floatLiteral = [](double value) {
          std::ostringstream literal;
          literal << std::scientific
                  << std::setprecision(
                         std::numeric_limits<double>::max_digits10)
                  << value;
          return literal.str();
        };
        if (DataTypeUtils::isR(outputs[0]->dataType())) {
          attributes << ", nd4j.accumulator_type = " << outputAccTs;
        }
        attributes << ", nd4j.range_start = "
                   << floatLiteral(range.valueStart) << " : f64"
                   << ", nd4j.range_delta = "
                   << floatLiteral(range.valueDelta) << " : f64"
                   << ", nd4j.output_unsigned = "
                   << (outputUnsigned ? "true" : "false");
      }
      ss << "module {\n  func.func @main(%out: memref<"
         << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << attributes.str() << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    indexing_maps = [" << identity
         << "],\n                    iterator_types = ["
         << iterators.str() << "]}\n"
         << "      outs(%out : memref<"
         << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
         << "      ^bb0(%ov: " << outputTs << "):\n"
         << "        linalg.yield %ov : " << outputTs
         << "\n    }\n    return\n  }\n}\n";
      return ss.str();
    }
    if (numIn != 1) return "";
    const bool structuralInput =
        vulkanInputIsStructuralIndex(*emitter, 0);
    const std::string inputTs = structuralInput ? "i32" : ts;
    auto inputMap = [&](const std::vector<std::string>& results) {
      std::ostringstream map;
      map << "affine_map<(" << dims << ") -> (";
      for (size_t i = 0; i < results.size(); ++i) {
        if (i != 0) map << ", ";
        map << results[i];
      }
      map << ")>";
      return map.str();
    };
    std::vector<std::string> inputResults;
    std::ostringstream semanticAttributes;
    switch (emitter->recipe) {
      case VulkanKernelRecipe::FILL_AS: {
        for (int d = 0; d < inputs[0]->rankOf(); ++d) {
          inputResults.push_back("d" + std::to_string(d));
        }
        const double value =
            slot.args.numIArgs == 1
                ? static_cast<double>(slot.args.iArgs[0])
                : slot.args.tArgs[0];
        std::ostringstream literal;
        literal << std::scientific
                << std::setprecision(
                       std::numeric_limits<double>::max_digits10)
                << value;
        semanticAttributes
            << ", nd4j.constant_value = " << literal.str() << " : f64"
            << ", nd4j.output_unsigned = "
            << (outputUnsigned ? "true" : "false");
        break;
      }
      case VulkanKernelRecipe::ZEROS_AS:
      case VulkanKernelRecipe::ONES_AS:
        if (structuralInput) {
          inputResults.assign(
              static_cast<size_t>(inputs[0]->rankOf()), "0");
        } else {
          for (int d = 0; d < inputs[0]->rankOf(); ++d) {
            inputResults.push_back("d" + std::to_string(d));
          }
        }
        semanticAttributes
            << ", nd4j.constant_fill = true, nd4j.fill_one = "
            << (emitter->recipe == VulkanKernelRecipe::ONES_AS
                    ? "true"
                    : "false");
        break;
      case VulkanKernelRecipe::SHAPE_OF: {
        inputResults.assign(static_cast<size_t>(inputs[0]->rankOf()), "0");
        semanticAttributes << ", nd4j.shape_values = array<i64: ";
        for (int d = 0; d < inputs[0]->rankOf(); ++d) {
          if (d != 0) semanticAttributes << ", ";
          semanticAttributes << inputs[0]->sizeAt(d);
        }
        semanticAttributes << ">, nd4j.output_unsigned = "
                           << (outputUnsigned ? "true" : "false");
        break;
      }
      case VulkanKernelRecipe::RANK_OF:
      case VulkanKernelRecipe::SIZE_OF:
      case VulkanKernelRecipe::SIZE_AT: {
        inputResults.assign(static_cast<size_t>(inputs[0]->rankOf()), "0");
        sd::LongType value = 0;
        if (emitter->recipe == VulkanKernelRecipe::SIZE_AT) {
          int64_t axis = -1;
          if (!normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf(), axis)) {
            return "";
          }
          value = inputs[0]->sizeAt(static_cast<int>(axis));
        } else {
          value = emitter->recipe == VulkanKernelRecipe::RANK_OF
                      ? static_cast<sd::LongType>(inputs[0]->rankOf())
                      : inputs[0]->lengthOf();
        }
        semanticAttributes << ", nd4j.scalar_metadata = " << value
                           << " : i64, nd4j.output_unsigned = "
                           << (outputUnsigned ? "true" : "false");
        break;
      }
      case VulkanKernelRecipe::ONE_HOT: {
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[0], loopRank, axis)) return "";
        inputResults.reserve(static_cast<size_t>(inputs[0]->rankOf()));
        for (int d = 0; d < loopRank; ++d) {
          if (d != axis) {
            inputResults.push_back("d" + std::to_string(d));
          }
        }
        const double on =
            slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
        const double off =
            slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 0.0;
        std::ostringstream onValue;
        std::ostringstream offValue;
        onValue << std::scientific
                << std::setprecision(std::numeric_limits<double>::max_digits10)
                << on;
        offValue << std::scientific
                 << std::setprecision(std::numeric_limits<double>::max_digits10)
                 << off;
        semanticAttributes
            << ", nd4j.axis = " << axis << " : i64"
            << ", nd4j.depth = " << slot.args.iArgs[1] << " : i64"
            << ", nd4j.on_value = " << onValue.str() << " : f64"
            << ", nd4j.off_value = " << offValue.str() << " : f64"
            << ", nd4j.index_unsigned = "
            << (isUnsigned ? "true" : "false")
            << ", nd4j.output_unsigned = "
            << (outputUnsigned ? "true" : "false");
        break;
      }
      default:
        return "";
    }
    ss << "module {\n  func.func @main(%in: memref<"
       << mlirMemrefBody(inputs[0], inputTs) << ">, %out: memref<"
       << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
       << "    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64" << semanticAttributes.str()
       // Grid-stride launch geometry (catalogDispatchGeometry dispatches
       // rowKernelGeometry(output length, 1, caps)).
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    indexing_maps = [" << inputMap(inputResults)
       << ", "
       << identity << "],\n                    iterator_types = ["
       << iterators.str() << "]}\n"
       << "      ins(%in : memref<" << mlirMemrefBody(inputs[0], inputTs)
       << ">)\n      outs(%out : memref<"
       << mlirMemrefBody(outputs[0], outputTs) << ">) {\n"
       << "      ^bb0(%iv: " << inputTs << ", %ov: " << outputTs << "):\n"
       << "        linalg.yield %ov : " << outputTs
       << "\n    }\n    return\n  }\n}\n";
    return ss.str();
  }

  // ── Static rank-N data movement ─────────────────────────────────────────
  if constexpr (Policy::movement) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr || numOut != 1) return "";

    std::vector<std::string> inputStorageTypes(static_cast<size_t>(numIn));
    std::vector<bool> inputUnsigned(static_cast<size_t>(numIn), false);
    // gather_nd ids (input 1) take the gather-family index storage
    // (selectVulkanIndexStorage): every integer dtype gather_nd.cu accepts.
    const bool gatherNdCarrier =
        hasVulkanOpTrait(*emitter, sd::ops::OP_TRAIT_GATHER_ND);
    VulkanIndexStorage gatherNdIndex;
    for (int i = 0; i < numIn; ++i) {
      std::string localAccumulator;
      bool localUnsigned = false;
      if (gatherNdCarrier && i == 1) {
        if (!selectVulkanIndexStorage(inputs[i]->dataType(), caps,
                                      gatherNdIndex)) {
          return "";
        }
        inputStorageTypes[1] = gatherNdIndex.elementType;
        inputUnsigned[1] = gatherNdIndex.isUnsigned;
        continue;
      }
      if (!selectMlirScalarTypes(
              inputs[i]->dataType(), caps,
              inputStorageTypes[static_cast<size_t>(i)], localAccumulator,
              localUnsigned)) {
        return "";
      }
      inputUnsigned[static_cast<size_t>(i)] = localUnsigned;
    }
    std::string outputStorageType;
    std::string outputAccumulator;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps,
                               outputStorageType, outputAccumulator,
                               outputUnsigned) ||
        inputStorageTypes[0] != outputStorageType ||
        inputUnsigned[0] != outputUnsigned) {
      return "";
    }
    if (!hasVulkanOpTrait(*emitter, sd::ops::OP_TRAIT_GATHER_ND)) {
      for (int i = 1; i < numIn; ++i) {
        const auto inputIndex = static_cast<unsigned>(i);
        const bool hasSpecialStorageRole =
            vulkanInputUsesScalar32Storage(*emitter, inputIndex) ||
            vulkanInputUsesInteger32Storage(*emitter, inputIndex) ||
            vulkanInputUsesInteger64Storage(*emitter, inputIndex) ||
            vulkanInputUsesIntegerIndexStorage(*emitter, inputIndex) ||
            vulkanInputUsesConvertedStorage(*emitter, inputIndex) ||
            vulkanInputIsStructuralIndex(*emitter, inputIndex);
        if (!hasSpecialStorageRole &&
            (inputStorageTypes[static_cast<size_t>(i)] != outputStorageType ||
             inputUnsigned[static_cast<size_t>(i)] != outputUnsigned)) {
          return "";
        }
      }
    }

    const int loopRank = outputs[0]->rankOf();
    auto dimensionList = [](int rank) {
      std::ostringstream result;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) result << ", ";
        result << "d" << d;
      }
      return result.str();
    };
    const std::string loopDimensions = dimensionList(loopRank);
    auto affineMap = [&](const std::vector<std::string>& results) {
      std::ostringstream map;
      map << "affine_map<(" << loopDimensions << ") -> (";
      for (size_t i = 0; i < results.size(); ++i) {
        if (i != 0) map << ", ";
        map << results[i];
      }
      map << ")>";
      return map.str();
    };
    auto identityResults = [](int rank) {
      std::vector<std::string> results;
      results.reserve(static_cast<size_t>(rank));
      for (int d = 0; d < rank; ++d) {
        results.push_back("d" + std::to_string(d));
      }
      return results;
    };
    auto integerArray = [](const std::vector<sd::LongType>& values) {
      std::ostringstream attr;
      attr << "array<i64";
      if (!values.empty()) attr << ": ";
      for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) attr << ", ";
        attr << values[i];
      }
      attr << ">";
      return attr.str();
    };

    std::vector<std::string> maps;
    maps.reserve(static_cast<size_t>(numIn + 1));
    std::ostringstream semanticAttributes;
    switch (emitter->recipe) {
      case VulkanKernelRecipe::GATHER_ND: {
        const int inputRank = inputs[0]->rankOf();
        const int indicesRank = inputs[1]->rankOf();
        const int indexedRank =
            static_cast<int>(inputs[1]->sizeAt(indicesRank - 1));
        std::vector<std::string> inputMap;
        for (int d = 0; d < inputRank; ++d) {
          inputMap.push_back(
              d < indexedRank
                  ? "0"
                  : "d" + std::to_string(
                                indicesRank - 1 + d - indexedRank));
        }
        std::vector<std::string> indicesMap;
        for (int d = 0; d < indicesRank; ++d) {
          indicesMap.push_back(
              d == indicesRank - 1 ? "0" : "d" + std::to_string(d));
        }
        // bytePairs: trailing [2] byte dimension of the 16-bit id view.
        if (gatherNdIndex.bytePairs) indicesMap.push_back("0");
        maps.push_back(affineMap(inputMap));
        maps.push_back(affineMap(indicesMap));
        semanticAttributes << ", nd4j.index_unsigned = "
                           << (inputUnsigned[1] ? "true" : "false")
                           << ", nd4j.index_byte_pairs = "
                           << (gatherNdIndex.bytePairs ? "true" : "false");
        break;
      }
      case VulkanKernelRecipe::TILE: {
        maps.push_back(affineMap(std::vector<std::string>(
            static_cast<size_t>(inputs[0]->rankOf()), "0")));
        std::vector<sd::LongType> repetitions(
            slot.args.iArgs, slot.args.iArgs + slot.args.numIArgs);
        semanticAttributes << ", nd4j.repetitions = "
                           << integerArray(repetitions);
        break;
      }
      case VulkanKernelRecipe::REPEAT: {
        maps.push_back(affineMap(std::vector<std::string>(
            static_cast<size_t>(inputs[0]->rankOf()), "0")));
        int64_t axis = -1;
        if (!normalizeAxis(slot.args.iArgs[slot.args.numIArgs - 1],
                           inputs[0]->rankOf(), axis)) {
          return "";
        }
        std::vector<sd::LongType> repetitions(
            slot.args.iArgs,
            slot.args.iArgs + slot.args.numIArgs - 1);
        semanticAttributes << ", nd4j.axis = " << axis << " : i64"
                           << ", nd4j.repetitions = "
                           << integerArray(repetitions);
        break;
      }
      case VulkanKernelRecipe::REVERSE: {
        maps.push_back(affineMap(identityResults(inputs[0]->rankOf())));
        std::set<sd::LongType> normalizedAxes;
        for (int i = 0; i < slot.args.numIArgs; ++i) {
          int64_t axis = -1;
          if (!normalizeAxis(slot.args.iArgs[i], inputs[0]->rankOf(), axis)) {
            return "";
          }
          normalizedAxes.insert(axis);
        }
        std::vector<sd::LongType> axes(
            normalizedAxes.begin(), normalizedAxes.end());
        semanticAttributes << ", nd4j.reverse_axes = "
                           << integerArray(axes);
        break;
      }
      case VulkanKernelRecipe::ROLL: {
        maps.push_back(affineMap(identityResults(inputs[0]->rankOf())));
        semanticAttributes
            << ", nd4j.roll_input_fortran = "
            << (inputs[0]->ordering() == 'f' ? "true" : "false")
            << ", nd4j.roll_output_fortran = "
            << (outputs[0]->ordering() == 'f' ? "true" : "false");
        if (numIn == 1) {
          if (slot.args.numIArgs == 1) {
            sd::LongType shift = 0;
            if (!normalizeRollShift(slot.args.iArgs[0],
                                    inputs[0]->lengthOf(), shift)) {
              return "";
            }
            semanticAttributes << ", nd4j.roll_linear_shift = "
                               << shift << " : i64";
          } else {
            std::vector<sd::LongType> dimensionShifts(
                static_cast<size_t>(inputs[0]->rankOf()), 0);
            for (int i = 1; i < slot.args.numIArgs; ++i) {
              int64_t axis = -1;
              if (!normalizeAxis(slot.args.iArgs[i], inputs[0]->rankOf(),
                                 axis)) {
                return "";
              }
              const sd::LongType dimension =
                  inputs[0]->sizeAt(static_cast<int>(axis));
              sd::LongType shift = 0;
              if (!normalizeRollShift(slot.args.iArgs[0], dimension, shift)) {
                return "";
              }
              const size_t index = static_cast<size_t>(axis);
              const uint64_t combined =
                  static_cast<uint64_t>(dimensionShifts[index]) +
                  static_cast<uint64_t>(shift);
              dimensionShifts[index] = static_cast<sd::LongType>(
                  combined % static_cast<uint64_t>(dimension));
            }
            semanticAttributes << ", nd4j.roll_dimension_shifts = "
                               << integerArray(dimensionShifts);
          }
        } else {
          for (int i = 1; i < numIn; ++i) {
            maps.push_back(affineMap(std::vector<std::string>(
                static_cast<size_t>(inputs[i]->rankOf()), "0")));
          }
          semanticAttributes
              << ", nd4j.roll_tensor_controls = true"
              << ", nd4j.roll_has_axes = "
              << (numIn == 3 ? "true" : "false")
              << ", nd4j.roll_shift_unsigned = "
              << (inputUnsigned[1] ? "true" : "false")
              << ", nd4j.roll_shift_fortran = "
              << (inputs[1]->ordering() == 'f' ? "true" : "false");
          if (numIn == 3) {
            semanticAttributes
                << ", nd4j.roll_axes_unsigned = "
                << (inputUnsigned[2] ? "true" : "false")
                << ", nd4j.roll_axes_fortran = "
                << (inputs[2]->ordering() == 'f' ? "true" : "false");
          }
        }
        break;
      }
      case VulkanKernelRecipe::SLICE: {
        std::vector<std::string> inputMap(
            static_cast<size_t>(inputs[0]->rankOf()), "0");
        maps.push_back(affineMap(inputMap));
        std::vector<sd::LongType> begin;
        std::vector<sd::LongType> sizes;
        begin.reserve(static_cast<size_t>(inputs[0]->rankOf()));
        sizes.reserve(static_cast<size_t>(inputs[0]->rankOf()));
        for (int d = 0; d < inputs[0]->rankOf(); ++d) {
          begin.push_back(slot.args.iArgs[d]);
          sd::LongType size = slot.args.iArgs[inputs[0]->rankOf() + d];
          if (size == -1) size = inputs[0]->sizeAt(d) - begin.back();
          sizes.push_back(size);
        }
        semanticAttributes << ", nd4j.slice_begin = "
                           << integerArray(begin)
                           << ", nd4j.slice_sizes = "
                           << integerArray(sizes);
        break;
      }
      case VulkanKernelRecipe::STRIDED_SLICE: {
        maps.push_back(affineMap(std::vector<std::string>(
            static_cast<size_t>(inputs[0]->rankOf()), "0")));
        const int rank = inputs[0]->rankOf();
        std::vector<sd::LongType> denseIndices;
        std::vector<int> outputDimForInputDim;
        // Resolve masks (begin/end/ellipsis/new_axis/shrink_axis) against
        // the input's concrete shape -- the raw iArgs slots for a masked
        // dimension carry a meaningless sentinel (e.g. 99 / -99), never a
        // literal bound -- and derive the input-dim -> output-dim mapping
        // the lowering needs when shrink_axis/new_axis changes the rank.
        // opIsRecordable already resolved this same slot successfully, so
        // failure here would mean the two are out of sync.
        if (!resolveStridedSliceSlot(slot, inputs[0], outputs[0], denseIndices,
                                     outputDimForInputDim) ||
            denseIndices.size() != static_cast<size_t>(rank) * 3) {
          return "";
        }
        std::vector<sd::LongType> begin(static_cast<size_t>(rank));
        std::vector<sd::LongType> end(static_cast<size_t>(rank));
        std::vector<sd::LongType> strides(static_cast<size_t>(rank));
        std::vector<sd::LongType> outputDimForInput(static_cast<size_t>(rank));
        for (int d = 0; d < rank; ++d) {
          begin[static_cast<size_t>(d)] = denseIndices[static_cast<size_t>(d) * 3];
          end[static_cast<size_t>(d)] = denseIndices[static_cast<size_t>(d) * 3 + 1];
          strides[static_cast<size_t>(d)] = denseIndices[static_cast<size_t>(d) * 3 + 2];
          outputDimForInput[static_cast<size_t>(d)] =
              outputDimForInputDim[static_cast<size_t>(d)];
        }
        semanticAttributes << ", nd4j.slice_begin = "
                           << integerArray(begin)
                           << ", nd4j.slice_end = "
                           << integerArray(end)
                           << ", nd4j.slice_strides = "
                           << integerArray(strides)
                           << ", nd4j.slice_output_dim_for_input = "
                           << integerArray(outputDimForInput);
        break;
      }
      case VulkanKernelRecipe::STACK: {
        int64_t axis = 0;
        if (slot.args.numIArgs == 1 &&
            !normalizeAxis(slot.args.iArgs[0], inputs[0]->rankOf() + 1,
                           axis)) {
          return "";
        }
        for (int i = 0; i < numIn; ++i) {
          std::vector<std::string> inputMap;
          if (inputs[i]->rankOf() == 1 && inputs[0]->rankOf() == 0) {
            inputMap.push_back("0");
          } else {
            for (int d = 0; d < inputs[i]->rankOf(); ++d) {
              inputMap.push_back(
                  "d" + std::to_string(d < axis ? d : d + 1));
            }
          }
          maps.push_back(affineMap(inputMap));
        }
        semanticAttributes << ", nd4j.axis = " << axis << " : i64"
                           << ", nd4j.num_inputs = " << numIn << " : i64";
        break;
      }
      case VulkanKernelRecipe::TRIU: {
        maps.push_back(affineMap(identityResults(inputs[0]->rankOf())));
        const sd::LongType diagonal =
            slot.args.numIArgs == 1 ? slot.args.iArgs[0] : 0;
        semanticAttributes << ", nd4j.diagonal = " << diagonal << " : i64";
        break;
      }
      case VulkanKernelRecipe::MERGE_MAX: {
        for (int i = 0; i < numIn; ++i)
          maps.push_back(affineMap(identityResults(inputs[i]->rankOf())));
        semanticAttributes << ", nd4j.output_unsigned = "
                           << (outputUnsigned ? "true" : "false")
                           << ", nd4j.output_bool = "
                           << (outputs[0]->dataType() == sd::DataType::BOOL ? "true" : "false");
        break;
      }
      case VulkanKernelRecipe::TRIU_BP: {
        maps.push_back(affineMap(identityResults(inputs[0]->rankOf())));
        maps.push_back(affineMap(identityResults(inputs[1]->rankOf())));
        const sd::LongType diagonal =
            slot.args.numIArgs == 1 ? slot.args.iArgs[0] : 0;
        semanticAttributes << ", nd4j.diagonal = " << diagonal << " : i64";
        break;
      }
      default:
        return "";
    }
    maps.push_back(affineMap(identityResults(loopRank)));
    if (maps.size() != static_cast<size_t>(numIn + 1)) return "";

    std::vector<std::string> inputMemrefs(static_cast<size_t>(numIn));
    for (int i = 0; i < numIn; ++i) {
      inputMemrefs[static_cast<size_t>(i)] =
          gatherNdCarrier && i == 1
              ? vulkanIndexMemrefBody(inputs[i], gatherNdIndex)
              : mlirMemrefBody(inputs[i],
                               inputStorageTypes[static_cast<size_t>(i)]);
      if (inputMemrefs[static_cast<size_t>(i)].empty()) return "";
    }

    ss << "module {\n  func.func @main(";
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "%in" << i << ": memref<"
         << inputMemrefs[static_cast<size_t>(i)] << ">";
    }
    if (numIn != 0) ss << ", ";
    // nd4j.workgroup_size: the grid-stride launch of the movement lowering
    // (catalogDispatchGeometry dispatches rowKernelGeometry(output length)).
    ss << "%out: memref<" << mlirMemrefBody(outputs[0], outputStorageType)
       << ">) {\n    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash) << " : i64"
       << rowWorkgroupSizeAttr(caps)
       << semanticAttributes.str() << ",\n"
       << "                    indexing_maps = [";
    for (size_t i = 0; i < maps.size(); ++i) {
      if (i != 0) ss << ", ";
      ss << maps[i];
    }
    ss << "],\n                    iterator_types = [";
    for (int d = 0; d < loopRank; ++d) {
      if (d != 0) ss << ", ";
      ss << "\"parallel\"";
    }
    ss << "]}\n      ins(";
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "%in" << i;
    }
    ss << " : ";
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "memref<" << inputMemrefs[static_cast<size_t>(i)] << ">";
    }
    ss << ")\n      outs(%out : memref<"
       << mlirMemrefBody(outputs[0], outputStorageType)
       << ">) {\n      ^bb0(";
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "%iv" << i << ": "
         << inputStorageTypes[static_cast<size_t>(i)];
    }
    if (numIn != 0) ss << ", ";
    ss << "%ov: " << outputStorageType << "):\n"
       << "        linalg.yield %ov : " << outputStorageType << "\n"
       << "    }\n    return\n  }\n}\n";
    return ss.str();
  }

  // ── Structured compute kernels ────────────────────────────────────────────────────
  if constexpr (Policy::structuredCompute) {
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr) return "";

    std::vector<std::string> inputStorageTypes;
    std::vector<std::string> outputStorageTypes;
    uint16_t unsignedInputMask = 0;
    bool positionUnsigned = false;
    bool tokenUnsigned = false;
    bool dataInputUnsigned = false;
    bool typeContractSelected = false;
    if (hasVulkanMixedOperandTypeContract(*emitter)) {
      typeContractSelected = selectMlirMixedOperandContract(
          inputs, numIn, outputs, numOut, caps, *emitter,
          inputStorageTypes, outputStorageTypes, accTs, unsignedInputMask);
      positionUnsigned = (unsignedInputMask & (uint16_t{1} << 1)) != 0;
      tokenUnsigned = (unsignedInputMask & (uint16_t{1} << 2)) != 0;
    } else if (usesBroadcastBinarySchedule(*emitter)) {
      typeContractSelected = selectMlirIndexedFloatContract(
          inputs, numIn, outputs, numOut, caps, inputStorageTypes,
          outputStorageTypes, accTs, dataInputUnsigned);
    } else {
      typeContractSelected = selectMlirFloatingContract(
          inputs, numIn, outputs, numOut, caps, inputStorageTypes,
          outputStorageTypes, accTs);
    }
    if (!typeContractSelected) {
      return "";
    }

    std::vector<std::string> maps;
    std::vector<std::string> iterators;
    switch (emitter->recipe) {
      case VulkanKernelRecipe::TRIANGULAR_SOLVE: {
        const int rank = outputs[0]->rankOf();
        if (rank < 2 || inputs[0]->rankOf() != rank ||
            inputs[1]->rankOf() != rank) {
          return "";
        }
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        // The solver consumes the actual memrefs, not this generic's scalar
        // region. Inert input maps prevent A[...,N,N] from unifying N with
        // RHS[...,N,M]'s M, while the output identity defines the loop domain.
        std::ostringstream zeros;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) zeros << ", ";
          zeros << "0";
        }
        maps.assign(static_cast<size_t>(numIn),
                    "affine_map<(" + dims + ") -> (" + zeros.str() + ")>");
        maps.push_back(identity);
        break;
      }
      case VulkanKernelRecipe::WINDOW_PARTITION: {
        const sd::LongType window = slot.args.iArgs[0];
        const sd::LongType heightBlocks = inputs[0]->sizeAt(1) / window;
        const sd::LongType widthBlocks = inputs[0]->sizeAt(2) / window;
        const sd::LongType windowsPerBatch = heightBlocks * widthBlocks;
        const std::string dims = "d0, d1, d2, d3";
        maps = {
            "affine_map<(" + dims + ") -> (d0 floordiv " +
                std::to_string(windowsPerBatch) +
                ", ((d0 mod " + std::to_string(windowsPerBatch) +
                ") floordiv " + std::to_string(widthBlocks) + ") * " +
                std::to_string(window) + " + d1, (d0 mod " +
                std::to_string(widthBlocks) + ") * " +
                std::to_string(window) + " + d2, d3)>",
            "affine_map<(" + dims + ") -> (d0, d1, d2, d3)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"parallel\""};
        break;
      }
      case VulkanKernelRecipe::WINDOW_UNPARTITION: {
        const sd::LongType window = slot.args.iArgs[0];
        const sd::LongType heightBlocks = slot.args.iArgs[1] / window;
        const sd::LongType widthBlocks = slot.args.iArgs[2] / window;
        const std::string dims = "d0, d1, d2, d3";
        maps = {
            "affine_map<(" + dims + ") -> ((d0 * " +
                std::to_string(heightBlocks) + " + d1 floordiv " +
                std::to_string(window) + ") * " +
                std::to_string(widthBlocks) + " + d2 floordiv " +
                std::to_string(window) + ", d1 mod " +
                std::to_string(window) + ", d2 mod " +
                std::to_string(window) + ", d3)>",
            "affine_map<(" + dims + ") -> (d0, d1, d2, d3)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"parallel\""};
        break;
      }
      case VulkanKernelRecipe::BIAS_ADD: {
        const int rank = outputs[0]->rankOf();
        const bool nchw =
            slot.args.numBArgs == 1 && slot.args.bArgs[0];
        const int channelAxis = nchw ? 1 : rank - 1;
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        maps = {
            identity,
            "affine_map<(" + dims + ") -> (d" +
                std::to_string(channelAxis) + ")>",
            identity};
        break;
      }
      case VulkanKernelRecipe::PRELU: {
        const int rank = outputs[0]->rankOf();
        const int alphaRank = inputs[1]->rankOf();
        std::ostringstream allDimensions;
        std::ostringstream dataDimensions;
        std::ostringstream alphaDimensions;
        for (int d = 0; d < rank + alphaRank; ++d) {
          if (d != 0) allDimensions << ", ";
          allDimensions << "d" << d;
          iterators.push_back(
              d < rank ? "\"parallel\"" : "\"reduction\"");
          if (d < rank) {
            if (d != 0) dataDimensions << ", ";
            dataDimensions << "d" << d;
          } else {
            if (d != rank) alphaDimensions << ", ";
            alphaDimensions << "d" << d;
          }
        }
        const std::string all = allDimensions.str();
        const std::string dataMap =
            "affine_map<(" + all + ") -> (" +
            dataDimensions.str() + ")>";
        const std::string alphaMap =
            "affine_map<(" + all + ") -> (" +
            alphaDimensions.str() + ")>";
        maps = {dataMap, alphaMap, dataMap};
        break;
      }
      case VulkanKernelRecipe::BATCH_NORM: {
        const int rank = outputs[0]->rankOf();
        std::vector<int64_t> axes;
        if (slot.args.numIArgs == 2) {
          axes.push_back(rank - 1);
        } else {
          for (int i = 2; i < slot.args.numIArgs; ++i) {
            int64_t axis = -1;
            if (!normalizeAxis(slot.args.iArgs[i], rank, axis)) return "";
            axes.push_back(axis);
          }
        }
        std::set<int64_t> axisSet(axes.begin(), axes.end());
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        std::ostringstream parameterResult;
        if (axes.size() == 1) {
          parameterResult << "d" << axes[0];
        } else {
          for (int d = 0; d < rank; ++d) {
            if (d != 0) parameterResult << ", ";
            parameterResult <<
                (axisSet.count(d) != 0 ? "d" + std::to_string(d) : "0");
          }
        }
        const std::string parameterMap =
            "affine_map<(" + dims + ") -> (" +
            parameterResult.str() + ")>";
        maps.push_back(identity);
        for (int i = 1; i < numIn; ++i) maps.push_back(parameterMap);
        maps.push_back(identity);
        break;
      }
      case VulkanKernelRecipe::RMS_NORM_BP: {
        const int rank = outputs[0]->rankOf();
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        maps.assign(static_cast<size_t>(numIn + numOut), identity);
        break;
      }
      case VulkanKernelRecipe::FUSED_LAYER_NORM_BP: {
        const std::string identity =
            "affine_map<(d0) -> (d0)>";
        maps.assign(static_cast<size_t>(numIn + numOut), identity);
        iterators = {"\"parallel\""};
        break;
      }
      case VulkanKernelRecipe::VISION_EMBEDDING_MERGE:
        maps = {
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"reduction\""};
        break;
      case VulkanKernelRecipe::APPLY_ALIBI:
        maps = {
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"parallel\""};
        break;
      case VulkanKernelRecipe::ROPE:
      case VulkanKernelRecipe::ROPE_BP: {
        const int rank = outputs[0]->rankOf();
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        maps.assign(static_cast<size_t>(numIn + numOut), identity);
        break;
      }
      case VulkanKernelRecipe::FUSED_MROPE:
        maps = {
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"parallel\""};
        break;
      case VulkanKernelRecipe::SKIP_RMS_NORM: {
        const std::string identity =
            "affine_map<(d0, d1) -> (d0, d1)>";
        const std::string feature =
            "affine_map<(d0, d1) -> (d1)>";
        maps = {identity, identity, feature};
        if (numIn == 4) maps.push_back(feature);
        for (int i = 0; i < numOut; ++i) maps.push_back(identity);
        iterators = {"\"parallel\"", "\"reduction\""};
        break;
      }
      case VulkanKernelRecipe::RMS_NORM_LINEAR:
      case VulkanKernelRecipe::FUSED_GEMM_SWIGLU: {
        // x[d0 .. d(r-2), K] -> out[d0 .. d(r-2), P] for any x rank r >= 2:
        // loop dims = the r-1 leading dims, P (d(r-1)), K (d(r), reduced).
        const int rank = inputs[0]->rankOf();
        std::string dimVars;
        std::string leading;
        for (int d = 0; d <= rank; ++d) {
          if (d) dimVars += ", ";
          dimVars += "d" + std::to_string(d);
          if (d + 1 < rank) {
            leading += "d" + std::to_string(d) + ", ";
            iterators.push_back("\"parallel\"");
          }
        }
        iterators.push_back("\"parallel\"");
        iterators.push_back("\"reduction\"");
        const std::string pDim = "d" + std::to_string(rank - 1);
        const std::string kDim = "d" + std::to_string(rank);
        auto map = [&](const std::string& results) {
          return "affine_map<(" + dimVars + ") -> (" + results + ")>";
        };
        maps.push_back(map(leading + kDim));
        if (emitter->recipe == VulkanKernelRecipe::RMS_NORM_LINEAR) {
          maps.push_back(map(kDim));
          maps.push_back(map(kDim + ", " + pDim));
        } else {
          maps.push_back(map(kDim + ", " + pDim));
          maps.push_back(map(kDim + ", " + pDim));
        }
        maps.push_back(map(leading + pDim));
        break;
      }
      case VulkanKernelRecipe::FUSED_RMS_NORM_SWIGLU:
        maps = {
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>",
            "affine_map<(d0, d1, d2, d3) -> (d3)>",
            "affine_map<(d0, d1, d2, d3) -> (d3, d2)>",
            "affine_map<(d0, d1, d2, d3) -> (d3, d2)>",
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>"};
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"reduction\""};
        break;
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION:
        if (inputs[0]->rankOf() == 3) {
          maps = {
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>",
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>",
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d2)>"};
          if (numIn == 4) {
            maps.push_back(
                "affine_map<(d0, d1, d2, d3, d4) -> (d0, d2)>");
          }
          maps.push_back(
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>");
          if (numOut == 2) {
            maps.push_back(
                "affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d3)>");
          }
          iterators = {"\"parallel\"", "\"reduction\"",
                       "\"reduction\"", "\"parallel\"",
                       "\"parallel\""};
        } else {
          maps = {
              "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d4)>",
              "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>",
              "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d5, d3)>"};
          if (numIn == 4) {
            maps.push_back(
                "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d3)>");
          }
          maps.push_back(
              "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d5, d4)>");
          if (numOut == 2) {
            maps.push_back(
                "affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d4)>");
          }
          iterators = {"\"parallel\"", "\"parallel\"",
                       "\"reduction\"", "\"reduction\"",
                       "\"parallel\"", "\"parallel\""};
        }
        break;
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE:
      case VulkanKernelRecipe::FLASH_ATTENTION_BP:
      case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION_BP:
      case VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_BP:
      case VulkanKernelRecipe::KV_CACHE_UPDATE:
      case VulkanKernelRecipe::KV_SCATTER_DYNAMIC:
      case VulkanKernelRecipe::QUANTIZED_MATMUL:
        // The StructuredComputeToSpirv case replaces this generic with its
        // own gpu.launch (see attentionCarrierMaps).
        if (!attentionCarrierMaps(inputs, numIn, outputs, numOut, maps,
                                  iterators)) {
          return "";
        }
        break;
      case VulkanKernelRecipe::KV_SCATTER: {
        // Iteration space is out[0]'s [batch, heads, seq, dim]. Every input
        // gets an all-zero placeholder map (pairs may differ in shape); the
        // StructuredComputeToSpirv case replaces this generic with its own
        // gpu.launch that scatters every pair's last present row.
        if (outputs[0]->rankOf() != 4) return "";
        for (int i = 0; i < numIn; ++i) {
          if (inputs[i]->rankOf() != 4) return "";
          maps.push_back("affine_map<(d0, d1, d2, d3) -> (0, 0, 0, 0)>");
        }
        maps.push_back("affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>");
        iterators = {"\"parallel\"", "\"parallel\"", "\"parallel\"",
                     "\"parallel\""};
        break;
      }
      case VulkanKernelRecipe::ONNX_MULTI_HEAD_ATTENTION: {
        // d0=batch, d1=seqQ, d2=hidden, d3=seqKV, d4=kvHidden. Q and the
        // output use (d0, d1, d2), current K/V use (d0, d3, d4). Bias, past
        // K/V, cache_position and the present outputs get all-zero
        // placeholder maps; the StructuredComputeToSpirv case replaces this
        // generic with its own gpu.launch body.
        const std::string queryMap =
            "affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>";
        const std::string keyValueMap =
            "affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>";
        auto placeholderMap = [](int rank) -> std::string {
          if (rank < 0 || rank > 4) return "";
          std::ostringstream m;
          m << "affine_map<(d0, d1, d2, d3, d4) -> (";
          for (int r = 0; r < rank; ++r) {
            if (r != 0) m << ", ";
            m << "0";
          }
          m << ")>";
          return m.str();
        };
        for (int i = 0; i < numIn; ++i) {
          if (i == 0) {
            maps.push_back(queryMap);
          } else if (i == 1 || i == 2) {
            maps.push_back(keyValueMap);
          } else {
            const std::string placeholder =
                placeholderMap(inputs[i]->rankOf());
            if (placeholder.empty()) return "";
            maps.push_back(placeholder);
          }
        }
        maps.push_back(queryMap);
        for (int i = 1; i < numOut; ++i) {
          const std::string placeholder =
              placeholderMap(outputs[i]->rankOf());
          if (placeholder.empty()) return "";
          maps.push_back(placeholder);
        }
        iterators = {"\"parallel\"", "\"parallel\"", "\"parallel\"",
                     "\"reduction\"", "\"reduction\""};
        break;
      }
      case VulkanKernelRecipe::FLASH_ATTENTION:
      case VulkanKernelRecipe::GROUPED_QUERY_ATTENTION:
      case VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION:
        if (inputs[0]->rankOf() == 3) {
          maps = {
              "affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>",
              "affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>",
              "affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>",
              "affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>"};
          iterators = {"\"parallel\"", "\"parallel\"",
                       "\"reduction\"", "\"parallel\""};
        } else {
          const sd::LongType headsPerGroup =
              inputs[0]->sizeAt(2) / inputs[1]->sizeAt(2);
          const std::string kvHead =
              headsPerGroup == 1
                  ? "d2"
                  : "d2 floordiv " + std::to_string(headsPerGroup);
          maps = {
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>",
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, " +
                  kvHead + ", d4)>",
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, " +
                  kvHead + ", d4)>",
              "affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>"};
          iterators = {"\"parallel\"", "\"parallel\"",
                       "\"parallel\"", "\"reduction\"",
                       "\"parallel\""};
        }
        break;
      case VulkanKernelRecipe::FUSED_ELEMENTWISE_CHAIN: {
        const int rank = outputs[0]->rankOf();
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        // A broadcast secondary (admitted above) maps right-aligned onto the
        // iteration space with its singleton dimensions pinned to 0, the
        // same indexing the lowering applies through broadcastIndices().
        maps.assign(static_cast<size_t>(numIn + numOut), identity);
        for (int i = 1; i < numIn; ++i) {
          if (inputs[i] == nullptr || sameShapeAndType(inputs[0], inputs[i])) {
            continue;
          }
          const int secondaryRank = inputs[i]->rankOf();
          const int lead = rank - secondaryRank;
          std::ostringstream results;
          for (int d = 0; d < secondaryRank; ++d) {
            if (d != 0) results << ", ";
            if (inputs[i]->sizeAt(d) == 1 &&
                outputs[0]->sizeAt(lead + d) != 1) {
              results << "0";
            } else {
              results << "d" << (lead + d);
            }
          }
          maps[static_cast<size_t>(i)] =
              "affine_map<(" + dims + ") -> (" + results.str() + ")>";
        }
        break;
      }
      case VulkanKernelRecipe::SWISH_MUL_BP: {
        const int rank = outputs[0]->rankOf();
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        maps.assign(static_cast<size_t>(numIn + numOut), identity);
        break;
      }
      case VulkanKernelRecipe::FUSED_BIAS_DROPOUT_RESIDUAL: {
        const int rank = outputs[0]->rankOf();
        std::ostringstream dimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) dimensions << ", ";
          dimensions << "d" << d;
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string identity =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        const std::string feature =
            "affine_map<(" + dims + ") -> (d" +
            std::to_string(rank - 1) + ")>";
        maps = {identity, feature, identity, identity};
        break;
      }
      case VulkanKernelRecipe::FUSED_ATTENTION_PROJECTION:
        if (inputs[0]->rankOf() == 3) {
          maps = {
              "affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>",
              "affine_map<(d0, d1, d2, d3) -> (d3, d2)>"};
        } else {
          const sd::LongType headDim = inputs[0]->sizeAt(3);
          maps = {
              "affine_map<(d0, d1, d2, d3) -> (d0, d1, "
                  "d3 floordiv " + std::to_string(headDim) +
                  ", d3 mod " + std::to_string(headDim) + ")>",
              "affine_map<(d0, d1, d2, d3) -> (d3, d2)>"};
        }
        if (numIn == 3) {
          maps.push_back("affine_map<(d0, d1, d2, d3) -> (d2)>");
        }
        maps.push_back(
            "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>");
        iterators = {"\"parallel\"", "\"parallel\"",
                     "\"parallel\"", "\"reduction\""};
        break;
      case VulkanKernelRecipe::SWIGLU:
      case VulkanKernelRecipe::GEGLU:
      case VulkanKernelRecipe::REGLU: {
        // Traverse the full input width. Modulo the half-width maps the gate
        // element and its corresponding up-projection element onto the same
        // output coordinate, expressing the true two-halves dependency while
        // keeping the concatenated affine maps invertible.
        const int rank = outputs[0]->rankOf();
        const sd::LongType half = outputs[0]->sizeAt(rank - 1);
        std::ostringstream dimensions;
        std::ostringstream outputDimensions;
        for (int d = 0; d < rank; ++d) {
          if (d != 0) {
            dimensions << ", ";
            outputDimensions << ", ";
          }
          dimensions << "d" << d;
          outputDimensions
              << (d == rank - 1
                      ? "d" + std::to_string(d) + " mod " +
                            std::to_string(half)
                      : "d" + std::to_string(d));
          iterators.push_back("\"parallel\"");
        }
        const std::string dims = dimensions.str();
        const std::string inputMap =
            "affine_map<(" + dims + ") -> (" + dims + ")>";
        const std::string outputMap =
            "affine_map<(" + dims + ") -> (" + outputDimensions.str() + ")>";
        maps = {inputMap, outputMap};
        break;
      }
      default:
        return "";
    }

    if (maps.size() != static_cast<size_t>(numIn + numOut)) return "";
    // A call that draws from the framework RNG (vulkanDispatchRoles:
    // dot_product_attention_v2 under training dropout) binds the recorder's
    // RandomGenerator words as its FIRST operand - the order recordOp binds
    // them in - like the legacy RANDOM_STATE modules. The lowering drops it
    // from the op's inputs (nd4j.random_state_operand) and reads the
    // pre-draw node state from it on every replay.
    VulkanDispatchRoles carrierRoles;
    {
      std::string rolesWhy;
      if (!vulkanDispatchRoles(*emitter, slot, inputs, numIn, outputs, numOut,
                               carrierRoles, rolesWhy)) {
        rejectAdmission(rolesWhy);
        return "";
      }
    }
    const bool randomStateOperand = carrierRoles.randomState;
    std::string randomStateMap;
    if (randomStateOperand) {
      std::ostringstream stateMap;
      stateMap << "affine_map<(";
      for (size_t d = 0; d < iterators.size(); ++d) {
        if (d != 0) stateMap << ", ";
        stateMap << "d" << d;
      }
      stateMap << ") -> (0)>";
      randomStateMap = stateMap.str();
    }
    const double epsilon =
        slot.args.numTArgs == 1 ? slot.args.tArgs[0] : 1.0e-5;
    auto inputMemrefBody = [&](int index) {
      return mlirMemrefBody(
          inputs[index], inputStorageTypes[static_cast<size_t>(index)]);
    };
    auto outputMemrefBody = [&](int index) {
      return mlirMemrefBody(
          outputs[index], outputStorageTypes[static_cast<size_t>(index)]);
    };

    ss << "module {\n  func.func @main(";
    bool firstArgument = true;
    if (randomStateOperand) {
      ss << "%rng: memref<" << kVulkanRandomStateWordCount << "xi32>";
      firstArgument = false;
    }
    for (int i = 0; i < numIn; ++i) {
      if (!firstArgument) ss << ", ";
      firstArgument = false;
      ss << "%in" << i << ": memref<" << inputMemrefBody(i) << ">";
    }
    for (int i = 0; i < numOut; ++i) {
      if (!firstArgument) ss << ", ";
      firstArgument = false;
      ss << "%out" << i << ": memref<" << outputMemrefBody(i) << ">";
    }
    ss << ") {\n    linalg.generic {nd4j.op_hash = "
       << static_cast<long long>(slot.ident.opHash)
       << " : i64, nd4j.accumulator_type = " << accTs;
    if (emitter->recipe == VulkanKernelRecipe::WINDOW_PARTITION) {
      ss << ", nd4j.window_size = " << slot.args.iArgs[0] << " : i64";
    } else if (emitter->recipe ==
               VulkanKernelRecipe::WINDOW_UNPARTITION) {
      ss << ", nd4j.window_size = " << slot.args.iArgs[0] << " : i64"
         << ", nd4j.output_height = " << slot.args.iArgs[1] << " : i64"
         << ", nd4j.output_width = " << slot.args.iArgs[2] << " : i64";
    } else if (emitter->recipe == VulkanKernelRecipe::BIAS_ADD) {
      const bool nchw =
          slot.args.numBArgs == 1 && slot.args.bArgs[0];
      const int channelAxis = nchw ? 1 : inputs[0]->rankOf() - 1;
      ss << ", nd4j.channel_axis = " << channelAxis << " : i64"
         << ", nd4j.input0_unsigned = "
         << (dataInputUnsigned ? "true" : "false");
    } else if (emitter->recipe == VulkanKernelRecipe::PRELU) {
      ss << ", nd4j.shared_axes = array<i64";
      if (slot.args.numIArgs > 0) ss << ": ";
      for (int i = 0; i < slot.args.numIArgs; ++i) {
        if (i != 0) ss << ", ";
        sd::LongType axis = slot.args.iArgs[i];
        if (axis <= 0) axis += inputs[0]->rankOf() - 1;
        ss << axis;
      }
      ss << ">, nd4j.input0_unsigned = "
         << (dataInputUnsigned ? "true" : "false");
    } else if (emitter->recipe == VulkanKernelRecipe::BATCH_NORM) {
      const int rank = inputs[0]->rankOf();
      ss << ", nd4j.apply_scale = "
         << (slot.args.iArgs[0] != 0 ? "true" : "false")
         << ", nd4j.apply_offset = "
         << (slot.args.iArgs[1] != 0 ? "true" : "false")
         << ", nd4j.normalization_axes = array<i64: ";
      if (slot.args.numIArgs == 2) {
        ss << rank - 1;
      } else {
        for (int i = 2; i < slot.args.numIArgs; ++i) {
          if (i != 2) ss << ", ";
          int64_t axis = -1;
          if (!normalizeAxis(slot.args.iArgs[i], rank, axis)) return "";
          ss << axis;
        }
      }
      ss << ">, nd4j.epsilon = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << slot.args.tArgs[0] << " : " << accTs;
    } else if (emitter->recipe == VulkanKernelRecipe::TRIANGULAR_SOLVE) {
      const bool lower = slot.args.numBArgs == 0 || slot.args.bArgs[0];
      const bool adjoint = slot.args.numBArgs > 1 && slot.args.bArgs[1];
      ss << ", nd4j.triangular_solve = true"
         << ", nd4j.triangular_lower = " << (lower ? "true" : "false")
         << ", nd4j.triangular_adjoint = " << (adjoint ? "true" : "false");
    } else if (emitter->recipe ==
        VulkanKernelRecipe::VISION_EMBEDDING_MERGE) {
      const sd::LongType targetTokenId = slot.args.iArgs[0];
      const bool targetInRange =
          tokenUnsigned
              ? targetTokenId >= 0 &&
                    static_cast<uint64_t>(targetTokenId) <=
                        std::numeric_limits<uint32_t>::max()
              : targetTokenId >= std::numeric_limits<int32_t>::min() &&
                    targetTokenId <= std::numeric_limits<int32_t>::max();
      ss << ", nd4j.target_token_id = " << targetTokenId << " : i64"
         << ", nd4j.token_unsigned = "
         << (tokenUnsigned ? "true" : "false")
         << ", nd4j.target_in_range = "
         << (targetInRange ? "true" : "false");
    } else if (emitter->recipe == VulkanKernelRecipe::APPLY_ALIBI) {
      const sd::LongType heads = inputs[0]->sizeAt(1);
      ss << ", nd4j.num_heads = " << heads << " : i64";
    } else if (emitter->recipe == VulkanKernelRecipe::DOT_PRODUCT_ATTENTION) {
      ss << ", nd4j.attention_normalize = "
         << (slot.args.iArgs[0] != 0 ? "true" : "false")
         << ", nd4j.output_weights = "
         << (slot.args.iArgs[1] != 0 ? "true" : "false");
    } else if (emitter->recipe ==
               VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE) {
      // Resolved exactly like the op: scale = tArg0 (default 1.0), <= 0
      // means 1/sqrt(D); FlashAttentionHelper::Config::scale is a float.
      // causal = bArg0 (default false). Every mode the lowering cannot see
      // from the memrefs (empty placeholders, which input is the bias and
      // whether it is read flipped, the masks' broadcast axes, the dropout
      // draw) comes from the same analysis admission ran. Every float
      // in-place call runs forward4D's direct kernels (bound = the written
      // prefix, window rows read from the window), so the lowering needs no
      // window-layout mode.
      VulkanDpaV2Form form;
      std::string why;
      if (!analyzeDotProductAttentionV2(slot, inputs, numIn, outputs, numOut,
                                        form, why)) {
        // Unreachable after admission (same analysis); no module.
        rejectAdmission(why);
        return "";
      }
      double scale = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 1.0;
      if (scale <= 0.0) {
        scale = 1.0 / std::sqrt(static_cast<double>(form.headDim));
      }
      scale = static_cast<double>(static_cast<float>(scale));
      const bool causal = slot.args.numBArgs > 0 && slot.args.bArgs[0];
      // The dropout draw of helpers/dropout.h: rng = RandomGenerator(
      // DROPOUT_ROOT_SEED, seed) with seed = the call's framework RNG node
      // state (FlashAttentionHelper::forwardMasked: dropoutRng.nodeState()),
      // and keep(n) <=> relativeT<float>(n) < 1 - p <=> (xoroshiro32(n) >> 9)
      // < ceil((1 - p) * 2^23). The seed is runtime data, not a constant: the
      // carrier binds the call's RandomGenerator words first
      // (nd4j.random_state_operand) and the replay advances the host
      // generator by B*H*Sq*kvLen, exactly like the CPU/CUDA op body.
      const double keepProb = 1.0 - form.dropout;
      const int64_t keepThreshold =
          keepProb >= 1.0
              ? (int64_t{1} << 23)
              : static_cast<int64_t>(std::ceil(keepProb * 8388608.0));
      // FlashAttentionHelper's keptWeightScale.
      const double dropoutScale =
          form.dropout < 1.0 ? 1.0 / (1.0 - form.dropout) : 0.0;
      auto boolText = [](bool value) { return value ? "true" : "false"; };
      ss << ", nd4j.attention_scale = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << scale << " : " << accTs
         << ", nd4j.attention_causal = " << boolText(causal)
         << ", nd4j.attention_bias = " << boolText(form.biasInput >= 0)
         << ", nd4j.attention_bias_input = "
         << (form.biasInput >= 0 ? form.biasInput : 8) << " : i64"
         << ", nd4j.attention_bias_transposed = "
         << boolText(form.biasTransposed)
         << ", nd4j.attention_value_mask = " << boolText(form.valueMask)
         << ", nd4j.attention_value_mask_lifted = "
         << boolText(form.valueMaskLifted)
         << ", nd4j.attention_query_mask = " << boolText(form.queryMask)
         << ", nd4j.query_mask_batch_axis = " << form.queryMaskBatchAxis
         << " : i64"
         << ", nd4j.query_mask_step_axis = " << form.queryMaskStepAxis
         << " : i64"
         << ", nd4j.kv_cache = " << boolText(form.inPlace)
         << ", nd4j.kv_quantised = " << boolText(form.quantised)
         << ", nd4j.kv_separate_scales = " << boolText(form.separateScales)
         << ", nd4j.attention_scores_out = " << boolText(form.scoresOut)
         << ", nd4j.attention_logits_out = " << boolText(form.logitsOut)
         << ", nd4j.dropout_mask_out = " << boolText(form.keepMaskOut)
         << ", nd4j.dropout_apply = " << boolText(form.applyDropout)
         << ", nd4j.dropout_keep_threshold = " << keepThreshold << " : i64"
         << ", nd4j.dropout_scale = " << mlirF64AttributeLiteral(dropoutScale)
         << ", nd4j.dropout_root = "
         << static_cast<uint32_t>(sd::ops::helpers::DROPOUT_ROOT_SEED) << " : i64";
    } else if (emitter->recipe == VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_BP) {
      ss << ", nd4j.attention_normalize = "
         << (slot.args.iArgs[0] != 0 ? "true" : "false")
         << ", nd4j.attention_mask = "
         << (numIn > 4 && inputs[4] != nullptr && !inputs[4]->isEmpty()
                 ? "true"
                 : "false");
    } else if (emitter->recipe == VulkanKernelRecipe::KV_CACHE_UPDATE) {
      ss << ", nd4j.start_position = "
         << (slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 0) << " : i64";
    } else if (emitter->recipe == VulkanKernelRecipe::KV_SCATTER) {
      ss << ", nd4j.cache_position = " << slot.args.iArgs[0] << " : i64";
    } else if (emitter->recipe == VulkanKernelRecipe::KV_SCATTER_DYNAMIC) {
      ss << ", nd4j.kv_scatter_mode = " << slot.args.iArgs[0] << " : i64";
    } else if (emitter->recipe ==
               VulkanKernelRecipe::ONNX_MULTI_HEAD_ATTENTION) {
      // Admission fixed every shape below. The scale is resolved here the
      // way the op does it (tArg0 <= 0 means 1/sqrt(headDim)) and rounded
      // through float like FlashAttentionHelper::Config::scale.
      auto isAbsent = [&](int idx) {
        return idx >= numIn || inputs[idx] == nullptr ||
               inputs[idx]->isEmpty() || inputs[idx]->rankOf() == 0 ||
               inputs[idx]->lengthOf() <= 1;
      };
      const sd::LongType numHeads = slot.args.iArgs[0];
      const sd::LongType headDim = inputs[0]->sizeAt(2) / numHeads;
      double scale = slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0;
      if (scale <= 0.0) {
        scale = 1.0 / std::sqrt(static_cast<double>(headDim));
      }
      scale = static_cast<double>(static_cast<float>(scale));
      ss << ", nd4j.num_heads = " << numHeads << " : i64"
         << ", nd4j.attention_causal = "
         << (slot.args.iArgs[1] != 0 ? "true" : "false")
         << ", nd4j.attention_bias = " << (isAbsent(3) ? "false" : "true")
         << ", nd4j.attention_past = " << (isAbsent(4) ? "false" : "true")
         << ", nd4j.attention_scale = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << scale << " : " << accTs;
    } else if (emitter->recipe == VulkanKernelRecipe::FLASH_ATTENTION ||
               emitter->recipe ==
                   VulkanKernelRecipe::GROUPED_QUERY_ATTENTION ||
               emitter->recipe ==
                   VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION ||
               emitter->recipe == VulkanKernelRecipe::FLASH_ATTENTION_BP ||
               emitter->recipe ==
                   VulkanKernelRecipe::GROUPED_QUERY_ATTENTION_BP) {
      // Config.scale = tArg0 when any TArg is present (<= 0 derives
      // 1/sqrt(D) in the lowering); isCausal = bArg0, default true;
      // sliding_window_attention always runs causal.
      const double scale =
          slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 0.0;
      const bool causal =
          emitter->recipe == VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION ||
          slot.args.numBArgs == 0 || slot.args.bArgs[0];
      ss << ", nd4j.attention_scale = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << scale << " : " << accTs
         << ", nd4j.attention_causal = "
         << (causal ? "true" : "false");
    } else if (emitter->recipe == VulkanKernelRecipe::ROPE ||
               emitter->recipe == VulkanKernelRecipe::ROPE_BP) {
      const sd::LongType ropeType =
          slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 0;
      const sd::LongType positionOffset =
          slot.args.numIArgs > 1 ? slot.args.iArgs[1] : 0;
      const sd::LongType requestedRotaryDimensions =
          slot.args.numIArgs > 2 ? slot.args.iArgs[2] : 0;
      const sd::LongType headDimension =
          inputs[0]->sizeAt(inputs[0]->rankOf() - 1);
      const sd::LongType rotaryDimensions =
          requestedRotaryDimensions > 0 &&
                  requestedRotaryDimensions < headDimension
              ? requestedRotaryDimensions
              : headDimension;
      const double frequencyBase =
          slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 10000.0;
      const double frequencyScale =
          slot.args.numTArgs > 1 ? slot.args.tArgs[1] : 1.0;
      ss << ", nd4j.rope_type = " << ropeType << " : i64"
         << ", nd4j.position_offset = " << positionOffset << " : i64"
         << ", nd4j.rotary_dims = " << rotaryDimensions << " : i64"
         << ", nd4j.frequency_base = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << frequencyBase << " : " << accTs
         << ", nd4j.frequency_scale = " << frequencyScale
         << " : " << accTs;
    } else if (emitter->recipe ==
               VulkanKernelRecipe::FUSED_ELEMENTWISE_CHAIN) {
      ss << ", nd4j.chain_ops = array<i64: ";
      for (int i = 0; i < slot.args.numIArgs; ++i) {
        if (i != 0) ss << ", ";
        ss << slot.args.iArgs[i];
      }
      ss << ">";
      if (slot.args.numTArgs == 2) {
        ss << ", nd4j.clip_min = " << std::scientific
           << std::setprecision(std::numeric_limits<double>::max_digits10)
           << slot.args.tArgs[0] << " : " << accTs
           << ", nd4j.clip_max = " << slot.args.tArgs[1]
           << " : " << accTs;
      }
    } else if (emitter->recipe == VulkanKernelRecipe::FUSED_MROPE) {
      const sd::LongType sectionT =
          slot.args.numIArgs > 0 ? slot.args.iArgs[0] : 24;
      const sd::LongType sectionH =
          slot.args.numIArgs > 1 ? slot.args.iArgs[1] : 20;
      const sd::LongType sectionW =
          slot.args.numIArgs > 2 ? slot.args.iArgs[2] : 20;
      const bool interleaved =
          slot.args.numIArgs > 3 && slot.args.iArgs[3] != 0;
      const double frequencyBase =
          slot.args.numTArgs > 0 ? slot.args.tArgs[0] : 10000.0;
      ss << ", nd4j.section_t = " << sectionT << " : i64"
         << ", nd4j.section_h = " << sectionH << " : i64"
         << ", nd4j.section_w = " << sectionW << " : i64"
         << ", nd4j.interleaved = "
         << (interleaved ? "true" : "false")
         << ", nd4j.frequency_base = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << frequencyBase << " : " << accTs
         << ", nd4j.position_unsigned = "
         << (positionUnsigned ? "true" : "false");
    } else if (hasVulkanEmitterTrait(
                   *emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER)) {
      ss << ", nd4j.epsilon = " << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << epsilon << " : " << accTs;
    }
    {
      // Fused RMS-norm / SwiGLU projections: block GEMV / tiled GEMM schedule
      // (device-derived workgroup size, tile shape, grid) in the MLIR text.
      VulkanMatmulCarrierPlan matmulPlan;
      const int planned = planSlotMatmul(slot, inputs, numIn, outputs, numOut,
                                         caps, matmulPlan);
      if (planned < 0) return "";
      if (planned > 0) {
        ss << matmulPlan.headerAttrs();
        if (emitter->operandTypeContract.convertedInputMask != 0) {
          ss << ", nd4j.unsigned_input_mask = " << unsignedInputMask
             << " : i64";
        }
      }
    }
    {
      // Workgroup-per-row attention schedule (planAttentionSlot), plus the
      // signedness of converted-role integer inputs (positions, INT8 caches).
      VulkanAttentionSlotPlan attentionPlan;
      const int planned = planAttentionSlot(slot, inputs, numIn, outputs,
                                            numOut, caps, attentionPlan);
      if (planned < 0) return "";
      if (planned > 0) {
        ss << attentionPlanAttrs(attentionPlan);
        if (emitter->operandTypeContract.convertedInputMask != 0) {
          ss << ", nd4j.unsigned_input_mask = " << unsignedInputMask
             << " : i64";
        }
      }
    }
    // Block-per-row structured recipes and the grid-stride batchnorm plan
    // their grid from this size (catalogDispatchGeometry plans the same
    // vulkanRowSchedule).
    if (emitter->recipe == VulkanKernelRecipe::RMS_NORM_BP ||
        emitter->recipe == VulkanKernelRecipe::FUSED_LAYER_NORM_BP ||
        emitter->recipe == VulkanKernelRecipe::SKIP_RMS_NORM ||
        emitter->recipe == VulkanKernelRecipe::BATCH_NORM) {
      ss << rowWorkgroupSizeAttr(caps);
    }
    if (randomStateOperand) ss << ", nd4j.random_state_operand = true";
    ss << ",\n                    indexing_maps = [";
    if (randomStateOperand) ss << randomStateMap << ", ";
    for (size_t i = 0; i < maps.size(); ++i) {
      if (i != 0) ss << ", ";
      ss << maps[i];
    }
    ss << "],\n                    iterator_types = [";
    for (size_t i = 0; i < iterators.size(); ++i) {
      if (i != 0) ss << ", ";
      ss << iterators[i];
    }
    ss << "]}\n      ins(";
    if (randomStateOperand) ss << "%rng" << (numIn > 0 ? ", " : "");
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "%in" << i;
    }
    ss << " : ";
    if (randomStateOperand) {
      ss << "memref<" << kVulkanRandomStateWordCount << "xi32>"
         << (numIn > 0 ? ", " : "");
    }
    for (int i = 0; i < numIn; ++i) {
      if (i != 0) ss << ", ";
      ss << "memref<" << inputMemrefBody(i) << ">";
    }
    ss << ")\n      outs(";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "%out" << i;
    }
    ss << " : ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "memref<" << outputMemrefBody(i) << ">";
    }
    ss << ") {\n      ^bb0(";
    bool firstRegionArgument = true;
    if (randomStateOperand) {
      ss << "%rngWord: i32";
      firstRegionArgument = false;
    }
    for (int i = 0; i < numIn; ++i) {
      if (!firstRegionArgument) ss << ", ";
      firstRegionArgument = false;
      ss << "%iv" << i << ": "
         << inputStorageTypes[static_cast<size_t>(i)];
    }
    for (int i = 0; i < numOut; ++i) {
      if (!firstRegionArgument) ss << ", ";
      firstRegionArgument = false;
      ss << "%ov" << i << ": "
         << outputStorageTypes[static_cast<size_t>(i)];
    }
    ss << "):\n        linalg.yield ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << "%ov" << i;
    }
    ss << " : ";
    for (int i = 0; i < numOut; ++i) {
      if (i != 0) ss << ", ";
      ss << outputStorageTypes[static_cast<size_t>(i)];
    }
    ss << "\n    }\n    return\n  }\n}\n";
    return ss.str();
  }

  if constexpr (Policy::reduction) {
    const int rank = inputs[0]->rankOf();
    std::vector<int64_t> axes;
    bool keepDims = false;
    bool biasCorrected = false;
    const auto* emitter = emitterForSlot(slot);
    if (emitter == nullptr) return "";
    const bool countReduction = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_COUNT_RESULT);
    const bool pNormReduction = hasVulkanEmitterTrait(
        *emitter, VULKAN_EMITTER_TRAIT_P_NORM);
    if (emitter->recipe == VulkanKernelRecipe::REDUCE3) {
      if (numIn != 2 || inputs[1] == nullptr ||
          !inputs[0]->isSameShape(inputs[1])) {
        return "";
      }
      std::vector<int64_t> reduce3Axes;
      bool reduce3KeepDims = false;
      bool reduce3BiasCorrected = false;
      if (!reductionForSlot(slot, inputs[0], *emitter, outputs, numOut,
                            reduce3Axes, reduce3KeepDims,
                            reduce3BiasCorrected)) {
        return "";
      }
      std::string x0Ts;
      std::string x0AccTs;
      bool x0Unsigned = false;
      std::string x1Ts;
      std::string x1AccTs;
      bool x1Unsigned = false;
      std::string reduce3OutputTs;
      std::string reduce3OutputAccTs;
      bool reduce3OutputUnsigned = false;
      if (!selectMlirScalarTypes(inputs[0]->dataType(), caps, x0Ts, x0AccTs,
                                 x0Unsigned) ||
          !selectMlirScalarTypes(inputs[1]->dataType(), caps, x1Ts, x1AccTs,
                                 x1Unsigned) ||
          !selectMlirScalarTypes(outputs[0]->dataType(), caps,
                                 reduce3OutputTs, reduce3OutputAccTs,
                                 reduce3OutputUnsigned)) {
        return "";
      }
      std::string reduce3AccTs = accTs;
      if (reduce3AccTs != "f64" && reduce3AccTs != "f32" &&
          reduce3AccTs != "f16") {
        reduce3AccTs = (x0AccTs == "f64" || x1AccTs == "f64" ||
                        reduce3OutputAccTs == "f64")
                           ? "f64"
                           : "f32";
      }
      auto buildReduce3Shape = [&](NDArray* array,
                                   const std::string& storageType) {
        return mlirMemrefBody(array, storageType);
      };
      std::set<int64_t> reduce3Reduced(reduce3Axes.begin(),
                                       reduce3Axes.end());
      std::ostringstream reduce3Dims;
      std::ostringstream reduce3Iterators;
      for (int d = 0; d < rank; ++d) {
        if (d != 0) {
          reduce3Dims << ", ";
          reduce3Iterators << ", ";
        }
        reduce3Dims << "d" << d;
        reduce3Iterators << (reduce3Reduced.count(d)
                                 ? "\"reduction\""
                                 : "\"parallel\"");
      }
      const std::string reduce3DimList = reduce3Dims.str();
      const std::string reduce3InputMap =
          "affine_map<(" + reduce3DimList + ") -> (" + reduce3DimList + ")>";
      std::ostringstream reduce3OutputMap;
      reduce3OutputMap << "affine_map<(" << reduce3DimList << ") -> (";
      bool reduce3First = true;
      for (int d = 0; d < rank; ++d) {
        if (reduce3Reduced.count(d) == 0 || reduce3KeepDims) {
          if (!reduce3First) reduce3OutputMap << ", ";
          reduce3OutputMap << (reduce3Reduced.count(d) == 0
                                   ? "d" + std::to_string(d)
                                   : "0");
          reduce3First = false;
        }
      }
      reduce3OutputMap << ")>";
      std::ostringstream reduce3AxesText;
      reduce3AxesText << "array<i64";
      if (!reduce3Axes.empty()) reduce3AxesText << ": ";
      for (size_t i = 0; i < reduce3Axes.size(); ++i) {
        if (i != 0) reduce3AxesText << ", ";
        reduce3AxesText << reduce3Axes[i];
      }
      reduce3AxesText << ">";
      ss << "module {\n"
         << "  func.func @main(%X0: memref<"
         << buildReduce3Shape(inputs[0], x0Ts) << ">, %X1: memref<"
         << buildReduce3Shape(inputs[1], x1Ts) << ">, %Y: memref<"
         << buildReduce3Shape(outputs[0], reduce3OutputTs) << ">) {\n"
         << "    linalg.generic {" << emitterIdentityAttributes(slot)
         << ", nd4j.accumulator_type = " << reduce3AccTs
         << rowWorkgroupSizeAttr(caps) << ",\n"
         << "                    nd4j.nd_reduce = true,\n"
         << "                    nd4j.reduce3 = true,\n"
         << "                    nd4j.input0_unsigned = "
         << (x0Unsigned ? "true" : "false") << ",\n"
         << "                    nd4j.input1_unsigned = "
         << (x1Unsigned ? "true" : "false") << ",\n"
         << "                    nd4j.output_unsigned = "
         << (reduce3OutputUnsigned ? "true" : "false") << ",\n"
         << "                    nd4j.reduce_axes = " << reduce3AxesText.str()
         << ",\n"
         << "                    nd4j.keep_dims = "
         << (reduce3KeepDims ? "true" : "false") << ",\n"
         << "                    nd4j.bias_corrected = "
         << (reduce3BiasCorrected ? "true" : "false") << ",\n"
         << (slot.legacy.legacyOpNum == 4
                 // Full double precision: std::to_string keeps six
                 // decimals and would freeze eps = 1e-7 as zero.
                 ? (std::string("                    nd4j.scalar0 = ") +
                    mlirF64AttributeLiteral(slot.args.numTArgs > 0
                                                ? slot.args.tArgs[0]
                                                : 1e-5) +
                    ",\n")
                 : std::string())
         << "                    indexing_maps = [" << reduce3InputMap << ", "
         << reduce3InputMap << ", " << reduce3OutputMap.str() << "],\n"
         << "                    iterator_types = [" << reduce3Iterators.str()
         << "]}\n"
         << "      ins(%X0, %X1 : memref<" << buildReduce3Shape(inputs[0], x0Ts)
         << ">, memref<" << buildReduce3Shape(inputs[1], x1Ts)
         << ">)\n"
         << "      outs(%Y : memref<"
         << buildReduce3Shape(outputs[0], reduce3OutputTs) << ">) {\n"
         << "      ^bb0(%xv0: " << x0Ts << ", %xv1: " << x1Ts
         << ", %yv: " << reduce3OutputTs << "):\n"
         << "        linalg.yield %yv : " << reduce3OutputTs << "\n"
         << "    }\n"
         << "    return\n"
         << "  }\n"
         << "}\n";
      return ss.str();
    }
    if (hasVulkanEmitterTrait(*emitter, VULKAN_EMITTER_TRAIT_IMPLICIT_LAST_AXIS)) {
      axes.push_back(rank - 1);
      keepDims = slot.args.numIArgs == 0 || slot.args.iArgs[0] != 0;
    } else if (!reductionForSlot(
                   slot, inputs[0], *emitter, outputs, numOut, axes, keepDims,
                   biasCorrected)) {
      return "";
    }

    std::string outputTs;
    std::string outputAccTs;
    bool outputUnsigned = false;
    if (!selectMlirScalarTypes(outputs[0]->dataType(), caps, outputTs,
                               outputAccTs, outputUnsigned)) {
      return "";
    }
    std::string reductionAccTs = accTs;
    if (countReduction) {
      reductionAccTs = (accTs == "f64" || ts == "f64") ? "f64" : "f32";
    } else if (reductionProducesFloatingOutput(*emitter)) {
      if (accTs == "f64" || outputAccTs == "f64") {
        reductionAccTs = "f64";
      } else if (accTs == "f32" || outputAccTs == "f32") {
        reductionAccTs = "f32";
      } else if (accTs == "f16" || outputAccTs == "f16") {
        reductionAccTs = "f16";
      } else {
        return "";
      }
    }
    auto buildShape = [&](NDArray* array, const std::string& storageType) {
      return mlirMemrefBody(array, storageType);
    };
    std::ostringstream axesText;
    axesText << "array<i64";
    if (!axes.empty()) axesText << ": ";
    for (size_t i = 0; i < axes.size(); ++i) {
      if (i != 0) axesText << ", ";
      axesText << axes[i];

    }
    axesText << ">";

    std::set<int64_t> reduced(axes.begin(), axes.end());
    std::ostringstream dims;
    std::ostringstream iterators;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        dims << ", ";
        iterators << ", ";
      }
      dims << "d" << d;
      iterators << (reduced.count(d) ? "\"reduction\"" : "\"parallel\"");
    }
    const std::string dimList = dims.str();
    const std::string inputMap = "affine_map<(" + dimList + ") -> (" + dimList + ")>";
    std::ostringstream outputMap;
    outputMap << "affine_map<(" << dimList << ") -> (";
    bool first = true;
    for (int d = 0; d < rank; ++d) {
      if (reduced.count(d) == 0 || keepDims) {
        if (!first) outputMap << ", ";
        outputMap << (reduced.count(d) == 0 ? "d" + std::to_string(d) : "0");
        first = false;
      }
    }
    outputMap << ")>";

    ss << "module {\n"
       << "  func.func @main(%X: memref<" << buildShape(inputs[0], ts) << ">, "
       << "%Y: memref<" << buildShape(outputs[0], outputTs) << ">) {\n"
       << "    linalg.generic {" << emitterIdentityAttributes(slot)
       << ", nd4j.accumulator_type = " << reductionAccTs
       << rowWorkgroupSizeAttr(caps) << ",\n"
       << "                    nd4j.nd_reduce = true,\n"
       << "                    nd4j.input0_unsigned = "
       << (isUnsigned ? "true" : "false") << ",\n"
       << "                    nd4j.output_unsigned = "
       << (outputUnsigned ? "true" : "false") << ",\n"
       << "                    nd4j.reduce_axes = " << axesText.str()
       << ",\n"
       << "                    nd4j.keep_dims = " << (keepDims ? "true" : "false") << ",\n"
       << "                    nd4j.bias_corrected = "
       << (biasCorrected ? "true" : "false") << ",\n"
       << (pNormReduction
               ? (std::string("                    nd4j.p_norm = ") +
                  std::to_string(slot.args.tArgs[0]) + " : f64,\n")
               : std::string())
       << (((countReduction &&
                    slot.legacy.legacyOpNum ==
                        static_cast<int>(sd::reduce::MatchCondition)) ||
                   hasVulkanEmitterTrait(*emitter,
                                         VULKAN_EMITTER_TRAIT_INDEX_FIRST) ||
                   hasVulkanEmitterTrait(*emitter,
                                         VULKAN_EMITTER_TRAIT_INDEX_LAST)) &&
                   slot.args.numTArgs == 3
               ? matchConditionAttributes(slot.args.tArgs)
               : std::string())
       << "                    indexing_maps = [" << inputMap << ", " << outputMap.str() << "],\n"
       << "                    iterator_types = [" << iterators.str() << "]}\n"
       << "      ins(%X : memref<" << buildShape(inputs[0], ts) << ">)\n"
       << "      outs(%Y : memref<" << buildShape(outputs[0], outputTs) << ">) {\n"
       << "      ^bb0(%xv: " << ts << ", %yv: " << outputTs << "):\n"
       << "        linalg.yield %yv : " << outputTs << "\n"
       << "    }\n"
       << "    return\n"
       << "  }\n"
       << "}\n";
    return ss.str();
  }

  return "";  // Not handled — caller treats empty string as failure.
}

static std::string emitCatalogOp(const NativeSlot& slot,
                                 NDArray** inputs, int numIn,
                                 NDArray** outputs, int numOut,
                                 const VulkanDeviceCaps& caps) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return "";

  if (usesStructuredComputeSchedule(*emitter)) {
    return emitVulkanOp<StructuredComputePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }

  switch (emitter->loweringContract) {
    case VulkanLoweringContract::SOFTMAX:
      return emitVulkanOp<SoftmaxPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::LAYER_NORM:
      return emitVulkanOp<LayerNormPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::TOP_K:
      return emitVulkanOp<TopKPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::PREFIX_SCAN:
      return emitVulkanOp<PrefixScanPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::EINSUM:
      return emitVulkanOp<EinsumPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::WEIGHTED_LOSS:
      return emitVulkanOp<WeightedLossPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::BROADCAST_BINARY_BP:
      return emitVulkanOp<BroadcastBinaryBpPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::MATMUL_BP:
      return emitVulkanOp<MatmulBpPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::WEIGHTED_LOSS_GRAD:
      return emitVulkanOp<WeightedLossGradPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::OPTIMIZER_UPDATER:
      return emitVulkanOp<OptimizerUpdaterPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::TOKEN_SAMPLER:
      return emitVulkanOp<TokenSamplerPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::SORT:
      return emitVulkanOp<SortPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanLoweringContract::CONVOLUTION:
      // Never ONE module: recordOp() routes every CONVOLUTION slot to
      // recordConvolutionStages(), which records the planned stage sequence.
      return "";
    case VulkanLoweringContract::GENERAL_STAGES:
      // Never ONE module: recordOp() routes every GENERAL_STAGES slot to
      // recordGeneralOpStages(), which records the planned stage sequence.
      return "";
    case VulkanLoweringContract::FUSED_LLM:
    case VulkanLoweringContract::DEFAULT:
    case VulkanLoweringContract::LINEAR_COPY:
    case VulkanLoweringContract::INDEXED_TAD_MOVEMENT:
    case VulkanLoweringContract::TRIANGULAR_SOLVE:
      break;
  }

  if (usesBatchedMatrixListSchedule(*emitter)) {
    return emitVulkanOp<BatchedMatrixListPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesIndexedTadMovementSchedule(*emitter)) {
    return emitVulkanOp<IndexedTadMovementPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesContractMovementSchedule(*emitter)) {
    return emitVulkanOp<ContractMovementPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesRowwiseEpsilonNormalizationSchedule(*emitter)) {
    return emitVulkanOp<RmsNormPolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesMultiOutputNormalizationSchedule(*emitter)) {
    return emitVulkanOp<MultiOutputElementwisePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesCachedRotarySchedule(*emitter)) {
    return emitVulkanOp<RopePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }
  if (usesRankPermutationSchedule(*emitter)) {
    if (usesDefaultReversePermutationSchedule(*emitter)) {
      return emitVulkanOp<TransposePolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    }
    return emitVulkanOp<PermutePolicy>(
        slot, inputs, numIn, outputs, numOut, caps);
  }

  switch (emitter->family) {
    case VulkanKernelFamily::MATMUL:
      return emitVulkanOp<MatmulPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::ELEMENTWISE_BINARY:
      return emitVulkanOp<BinaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::ELEMENTWISE_UNARY:
      return emitVulkanOp<UnaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::COMPARISON:
    case VulkanKernelFamily::LOGICAL:
      if (emitter->recipe == VulkanKernelRecipe::BOOLEAN_NOT) {
        return emitVulkanOp<UnaryPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      return emitVulkanOp<BinaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::TERNARY:
      return emitVulkanOp<TernaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::NORMALIZATION:
      return "";
    case VulkanKernelFamily::DATA_MOVEMENT:
      if (usesIndexedLookupSchedule(*emitter)) {
        return emitVulkanOp<GatherPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      if (usesVariadicAxisConcatSchedule(*emitter)) {
        return emitVulkanOp<ConcatPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      if (usesMultiOutputPartitionSchedule(*emitter)) {
        return emitVulkanOp<SplitPolicy>(
            slot, inputs, numIn, outputs, numOut, caps);
      }
      return emitVulkanOp<MovementPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::REDUCTION:
      return emitVulkanOp<ReductionPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::CONSTANT_GENERATION:
      return emitVulkanOp<ConstantPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::CAST:
      return emitVulkanOp<UnaryPolicy>(
          slot, inputs, numIn, outputs, numOut, caps);
    case VulkanKernelFamily::UNKNOWN:
    case VulkanKernelFamily::ATTENTION:
      return "";
  }
  return "";
}

}  // anonymous namespace

std::string VulkanSegmentRecorder::emitMlirModule(const NativeSlot& slot,
                                                   NDArray** inputs, int numIn,
                                                   NDArray** outputs, int numOut) const {
  const VulkanDeviceCaps* caps =
      handle_ != nullptr ? handle_->getDeviceCaps() : nullptr;
  const VulkanOpHandler* handler = findVulkanHandler(slot);
  if (caps == nullptr || handler == nullptr) {
    sd_printf("VulkanSegmentRecorder::emitMlirModule: opName=%s caps=%p "
              "handler=%p (null caps or handler)\n",
              slot.ident.opName.c_str(), static_cast<const void*>(caps),
              static_cast<const void*>(handler));
    return "";
  }
  std::string mlirText =
      handler->emitMlir(slot, inputs, numIn, outputs, numOut, *caps);
  if (mlirText.empty()) {
    sd_printf("VulkanSegmentRecorder::emitMlirModule: opName=%s handler->"
              "emitMlir returned empty\n",
              slot.ident.opName.c_str());
  }
  return mlirText;
}

// ─────────────────────────────────────────────────────────────────────────────
//  placeholderBinding — storage for absent optional inputs
// ─────────────────────────────────────────────────────────────────────────────

VulkanSegmentRecorder::OperandBinding*
VulkanSegmentRecorder::placeholderBinding() {
  if (placeholderBinding_.specialToken != nullptr) return &placeholderBinding_;
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return nullptr;
  }
  // 16 bytes covers any rank-0 placeholder element (up to a 64-bit or
  // vec4 word) the MemRef ABI can declare.
  constexpr VkDeviceSize kPlaceholderBytes = 16;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  void* token = nullptr;
  try {
    token = pool.allocate(handle_->getDeviceId(), kPlaceholderBytes);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    lastRecordFailureReason_ =
        std::string("absent-input placeholder allocation failed: ") +
        error.what();
    return nullptr;
  }
  VulkanAllocRecord record;
  if (token == nullptr || !pool.queryRecord(token, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < kPlaceholderBytes) {
    if (token != nullptr) pool.freeImmediate(token);
    lastRecordFailureReason_ =
        "absent-input placeholder buffer is incompatible with replay device " +
        std::to_string(handle_->getDeviceId());
    return nullptr;
  }
  placeholderBinding_.specialToken = token;
  placeholderBinding_.generation = record.generation;
  placeholderBinding_.buffer = record.buffer;
  placeholderBinding_.bytes = record.bufferSize;
  placeholderBinding_.exactLenBytes = kPlaceholderBytes;
  // Never read by a kernel and never written; no host value to stage.
  placeholderBinding_.readBeforeWrite = false;
  placeholderBinding_.writtenBySegment = false;
  return &placeholderBinding_;
}

// ─────────────────────────────────────────────────────────────────────────────
//  allocateBinding — borrow the DataBuffer's pool-owned Vulkan storage buffer
// ─────────────────────────────────────────────────────────────────────────────

bool VulkanSegmentRecorder::allocateBinding(NDArray* arr, bool readBeforeWrite,
                                             OperandBinding& binding) {
  if (handle_ == nullptr || arr == nullptr || arr->dataBuffer() == nullptr) {
    lastRecordFailureReason_ =
        handle_ == nullptr ? "no replay handle"
                           : (arr == nullptr ? "null operand array"
                                             : "operand has no DataBuffer");
    return false;
  }

  DataBuffer* dataBuffer = arr->dataBuffer();
  const sd::LongType len = dataBuffer->getLenInBytes();
  if (len <= 0) {
    // Empty arrays never reach here: recordOp() and the stage recorders bind
    // the placeholder for them. A non-empty array over a zero-byte buffer is
    // a broken DataBuffer, not an empty tensor.
    lastRecordFailureReason_ =
        "DataBuffer has zero bytes but the array has " +
        std::to_string(static_cast<long long>(arr->lengthOf())) +
        " elements (" + describeOperand(arr) + ")";
    return false;
  }

  try {
    if (readBeforeWrite) {
      // Capture the exact value an eager CUDA/device op would see. Graph
      // execution suppresses implicit syncs, so force the normal DataBuffer H2D
      // path only when the host side is newer.
      if (!dataBuffer->isSpecialActual()) {
        dataBuffer->syncToSpecial(/*forceSync=*/true);
      } else {
        dataBuffer->allocateSpecial();
      }
    } else {
      // Output-only values need device storage but no host materialization.
      dataBuffer->allocateSpecial();
    }
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    lastRecordFailureReason_ =
        std::string("DataBuffer device allocation/sync failed: ") + error.what();
    return false;
  }

  void* specialToken = dataBuffer->special();
  VulkanAllocRecord record;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  const VkDeviceSize requiredBytes = static_cast<VkDeviceSize>(len);
  if (specialToken == nullptr || !pool.queryRecord(specialToken, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < requiredBytes) {
    lastRecordFailureReason_ =
        "DataBuffer special allocation is not a compatible Vulkan storage "
        "buffer (replayDevice=" + std::to_string(handle_->getDeviceId()) +
        " bufferDevice=" + std::to_string(dataBuffer->deviceId()) +
        " bytes=" + std::to_string(requiredBytes) +
        (specialToken == nullptr ? " special=null" : "") + ")";
    return false;
  }

  if (readBeforeWrite && !dataBuffer->isSpecialActual()) {
    lastRecordFailureReason_ = "input DataBuffer has no actual device value";
    return false;
  }

  binding.dataBuffer = dataBuffer;
  binding.specialToken = specialToken;
  binding.generation = record.generation;
  binding.buffer = record.buffer;
  // CUDA kernels receive the backing allocation's base pointer, so strided
  // views can address their full backing span. Vulkan descriptors must expose
  // that same allocation extent explicitly instead of truncating the range to
  // the view's logical DataBuffer length. The extent is the word-padded
  // VkBuffer: i8/i16 storage is addressed through its containing 32-bit word,
  // so a 1- or 2-byte range would drop every store as out of bounds.
  binding.bytes = record.bufferSize;
  binding.exactLenBytes = requiredBytes;
  binding.readBeforeWrite = readBeforeWrite;
  binding.writtenBySegment = false;
  return true;
}

int VulkanSegmentRecorder::allocateScratchBuffer(VkDeviceSize bytes,
                                                 bool readBeforeWrite) {
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return -1;
  }
  if (bytes == 0) {
    lastRecordFailureReason_ = "zero-byte scratch buffer requested";
    return -1;
  }
  tokenSamplerScratchBindings_.emplace_back();
  const size_t newIndex = tokenSamplerScratchBindings_.size() - 1;
  OperandBinding& binding = tokenSamplerScratchBindings_[newIndex];

  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  try {
    binding.specialToken = pool.allocate(handle_->getDeviceId(), bytes);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    tokenSamplerScratchBindings_.pop_back();
    lastRecordFailureReason_ =
        std::string("scratch buffer allocation failed: ") + error.what();
    return -1;
  }

  VulkanAllocRecord record;
  // Re-fetch the binding reference: the try block above cannot reallocate
  // the vector, but re-deriving it from newIndex here (rather than reusing
  // `binding` across the allocate() call) keeps this function robust if
  // that ever changes.
  OperandBinding& resolved = tokenSamplerScratchBindings_[newIndex];
  if (resolved.specialToken == nullptr || !pool.queryRecord(resolved.specialToken, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < bytes) {
    if (resolved.specialToken != nullptr) pool.freeImmediate(resolved.specialToken);
    tokenSamplerScratchBindings_.pop_back();
    lastRecordFailureReason_ =
        "scratch buffer is incompatible with replay device " +
        std::to_string(handle_->getDeviceId());
    return -1;
  }

  resolved.buffer = record.buffer;
  resolved.bytes = bytes;
  resolved.exactLenBytes = bytes;
  resolved.readBeforeWrite = readBeforeWrite;
  resolved.writtenBySegment = !readBeforeWrite;
  return static_cast<int>(newIndex);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Token sampler stage carrier MLIR + per-stage dispatch
// ─────────────────────────────────────────────────────────────────────────────
//
// recordTokenSamplerStages() / recordTokenSamplerSession() (below) emit one
// VulkanTokenSamplerStage carrier linalg.generic per dispatch -- one
// block-per-row gpu.launch each, matched/rewritten by TokenSamplerToSpirv
// (VulkanOpLowerings.cpp). Every helper here only assembles the carrier
// module's ABI (operand memref types + nd4j.* attributes); the addressing
// and compute live entirely in that lowering.

namespace {

// Contiguous row-major memref body for a recorder-owned scratch buffer
// (fresh VulkanMemoryPool allocation, never aliased/offset), e.g.
// "4x8x256xi32". Unlike mlirMemrefBody(NDArray*, ...) above, no
// strided<[...]>/offset suffix is needed because these buffers are never
// views.
std::string mlirContiguousMemrefBody(const std::vector<int64_t>& shape,
                                     const std::string& elementType) {
  std::ostringstream type;
  for (int64_t dim : shape) type << dim << "x";
  type << elementType;
  return type.str();
}

// Degenerate carrier affine map for an operand of the given memref rank,
// generalizing the old ~8173 emitter's rowMap2/rowMap1
// ("affine_map<(d0) -> (d0, 0)>" / "(d0)") to arbitrary rank: d0 in the
// first result position, constant 0 in every remaining position.
// TokenSamplerToSpirv ignores indexing_maps entirely (its own gpu.launch
// does all real addressing), so this map's only job is to satisfy
// linalg.generic's arity and loop-extent verifiers.
// `rowIndexed` = false emits an all-constant map instead. linalg infers the
// d0 extent from the first operand that references it and then requires
// every other d0-referencing operand to have exactly that leading extent, so
// operands that are not row-shaped (the runtime parameter buffer, per-stage
// scalars) must not reference d0 at all.
std::string vulkanSamplerCarrierMap(int rank, bool rowIndexed) {
  std::ostringstream map;
  map << "affine_map<(d0) -> (";
  for (int i = 0; i < rank; ++i) {
    map << (i > 0 ? ", " : "") << (i == 0 && rowIndexed ? "d0" : "0");
  }
  map << ")>";
  return map.str();
}

// One carrier-module operand: either a real caller NDArray (preserve its
// exact strided/offset memref body) or a recorder-owned scratch buffer
// (contiguous; described by shape + element type only). Exactly one of
// `realArray` / `scratchShape` is set.
struct SamplerStageOperand {
  NDArray* realArray = nullptr;
  std::vector<int64_t> scratchShape;
  std::string elementType;
  VulkanSegmentRecorder::OperandBinding* binding = nullptr;
  // Optional re-described view of `realArray` (same buffer, same base offset,
  // dimensions reordered or a rank-0 array given one unit dimension), used by
  // the legacy_sort stages; or of a scratch buffer (offset 0, any static
  // strides), used by the convolution stages. Empty = the operand's own
  // shape and strides.
  std::vector<int64_t> viewShape;
  std::vector<int64_t> viewStrides;
  // Elements added to the view's base offset (the token sampler's
  // last-sequence-position view of rank-3 logits).
  int64_t viewOffsetDelta = 0;
};

SamplerStageOperand realOperand(NDArray* array, std::string elementType,
                                VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand;
  operand.realArray = array;
  operand.elementType = std::move(elementType);
  operand.binding = binding;
  return operand;
}

SamplerStageOperand scratchOperand(std::vector<int64_t> shape, std::string elementType,
                                   VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand;
  operand.scratchShape = std::move(shape);
  operand.elementType = std::move(elementType);
  operand.binding = binding;
  return operand;
}

std::string samplerOperandMemrefBody(const SamplerStageOperand& operand) {
  // A view re-describes either a real array (its own base offset) or a
  // recorder-owned scratch buffer (offset 0), e.g. the convolution stages'
  // permuted col / GEMM-result views.
  if (!operand.viewShape.empty()) {
    if (operand.viewStrides.size() != operand.viewShape.size()) return "";
    std::ostringstream type;
    for (int64_t dim : operand.viewShape) type << dim << "x";
    type << operand.elementType << ", strided<[";
    for (size_t d = 0; d < operand.viewStrides.size(); ++d) {
      type << (d != 0 ? ", " : "") << operand.viewStrides[d];
    }
    type << "], offset: "
         << (operand.realArray != nullptr ? operand.realArray->offset() : 0) +
                operand.viewOffsetDelta
         << ">";
    return type.str();
  }
  return operand.realArray != nullptr
             ? mlirMemrefBody(operand.realArray, operand.elementType)
             : mlirContiguousMemrefBody(operand.scratchShape, operand.elementType);
}

int samplerOperandRank(const SamplerStageOperand& operand) {
  if (!operand.viewShape.empty()) {
    return static_cast<int>(operand.viewShape.size());
  }
  return operand.realArray != nullptr
             ? operand.realArray->rankOf()
             : static_cast<int>(operand.scratchShape.size());
}

int64_t samplerOperandLeadingExtent(const SamplerStageOperand& operand) {
  if (samplerOperandRank(operand) < 1) return -1;
  if (!operand.viewShape.empty()) {
    return operand.viewShape[0];
  }
  return operand.realArray != nullptr ? operand.realArray->sizeAt(0)
                                      : operand.scratchShape[0];
}

std::string emitStageCarrierModule(sd::LongType opHash, const std::string& accTs,
                                   const std::string& headerAttrs,
                                   const std::vector<SamplerStageOperand>& ins,
                                   const std::vector<SamplerStageOperand>& outs,
                                   bool pushConstant = false);

// Emit one stage's carrier module text. `extraAttrs` is pre-formatted,
// leading-comma MLIR attribute text (e.g. ", nd4j.reduce_op = 3 : i32") for
// the stage-specific discriminators (reduce_op/radix_pass/cutoff_kind) the
// corresponding lower*() function in VulkanOpLowerings.cpp requires.
std::string emitSamplerStageModule(sd::LongType opHash, const std::string& accTs,
                                   VulkanTokenSamplerStage stage,
                                   const std::vector<SamplerStageOperand>& ins,
                                   const std::vector<SamplerStageOperand>& outs,
                                   const std::string& extraAttrs) {
  return emitStageCarrierModule(
      opHash, accTs,
      ", nd4j.token_sampler = true, nd4j.sampler_stage = " +
          std::to_string(static_cast<int>(stage)) + " : i32" + extraAttrs,
      ins, outs);
}

// Shared carrier-module text for every multi-stage recorder (token sampler,
// legacy_sort): a linalg.generic whose only jobs are to carry the operand
// memref ABI and the `headerAttrs` (pre-formatted, leading-comma nd4j.*
// attributes) to the pattern that replaces it wholesale.
//
// `pushConstant` appends `%pc: i32 {nd4j.push_constant}` as the LAST function
// argument: the per-dispatch kernel argument word of
// recordCarrierStageDispatch(pushConstantWords). It is not a linalg operand
// (the lowering reads it from the enclosing func.func by its attribute), and
// being last it leaves every memref argument's descriptor binding unchanged.
std::string emitStageCarrierModule(sd::LongType opHash, const std::string& accTs,
                                   const std::string& headerAttrs,
                                   const std::vector<SamplerStageOperand>& ins,
                                   const std::vector<SamplerStageOperand>& outs,
                                   bool pushConstant) {
  std::vector<std::string> inTypes(ins.size());
  std::vector<std::string> outTypes(outs.size());
  for (size_t i = 0; i < ins.size(); ++i) {
    inTypes[i] = samplerOperandMemrefBody(ins[i]);
    if (inTypes[i].empty()) return "";
  }
  for (size_t o = 0; o < outs.size(); ++o) {
    outTypes[o] = samplerOperandMemrefBody(outs[o]);
    if (outTypes[o].empty()) return "";
  }

  std::ostringstream ss;
  ss << "module {\n  func.func @main(";
  for (size_t i = 0; i < ins.size(); ++i) {
    ss << "%in" << i << ": memref<" << inTypes[i] << ">, ";
  }
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << "%out" << o << ": memref<" << outTypes[o] << ">"
       << (o + 1 < outs.size() ? ", " : "");
  }
  // The input loop already wrote a trailing ", " when there are no outputs.
  if (pushConstant) {
    ss << (outs.empty() ? "" : ", ") << "%pc: i32 {nd4j.push_constant}";
  }
  ss << ") {\n"
     << "    linalg.generic {nd4j.op_hash = " << static_cast<long long>(opHash)
     << " : i64, nd4j.accumulator_type = " << accTs << headerAttrs << ",\n"
     << "                    indexing_maps = [";
  // The d0 extent is the leading extent of the first ranked operand (the
  // stage's row-major logits/working view); see vulkanSamplerCarrierMap.
  int64_t rowExtent = -1;
  for (const auto* list : {&ins, &outs}) {
    for (const auto& operand : *list) {
      if (rowExtent < 0) rowExtent = samplerOperandLeadingExtent(operand);
    }
  }
  const size_t total = ins.size() + outs.size();
  size_t index = 0;
  for (const auto* list : {&ins, &outs}) {
    for (const auto& operand : *list) {
      const bool rowIndexed =
          rowExtent >= 0 && samplerOperandLeadingExtent(operand) == rowExtent;
      ss << vulkanSamplerCarrierMap(samplerOperandRank(operand), rowIndexed)
         << (++index < total ? ", " : "");
    }
  }
  ss << "],\n                    iterator_types = [\"parallel\"]}\n"
     << "      ins(";
  for (size_t i = 0; i < ins.size(); ++i) {
    ss << "%in" << i << (i + 1 < ins.size() ? ", " : "");
  }
  ss << " : ";
  for (size_t i = 0; i < ins.size(); ++i) {
    ss << "memref<" << inTypes[i] << ">" << (i + 1 < ins.size() ? ", " : "");
  }
  ss << ")\n      outs(";
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << "%out" << o << (o + 1 < outs.size() ? ", " : "");
  }
  ss << " : ";
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << "memref<" << outTypes[o] << ">" << (o + 1 < outs.size() ? ", " : "");
  }
  // Block arguments carry the bare element type. Never slice it out of the
  // memref body: a real strided/offset operand's body ends in
  // "...xf32, strided<[...], offset: N>", not in the element type.
  ss << ") {\n    ^bb0(";
  for (size_t i = 0; i < ins.size(); ++i) {
    ss << "%inv" << i << ": " << ins[i].elementType << ", ";
  }
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << "%outv" << o << ": " << outs[o].elementType
       << (o + 1 < outs.size() ? ", " : "");
  }
  ss << "):\n      linalg.yield ";
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << "%outv" << o << (o + 1 < outs.size() ? ", " : "");
  }
  ss << " : ";
  for (size_t o = 0; o < outs.size(); ++o) {
    ss << outs[o].elementType << (o + 1 < outs.size() ? ", " : "");
  }
  ss << "\n    }\n    return\n  }\n}\n";
  return ss.str();
}

std::string vulkanSamplerStageName(VulkanTokenSamplerStage stage) {
  switch (stage) {
    case VulkanTokenSamplerStage::kGreedy: return "greedy";
    case VulkanTokenSamplerStage::kSampleSelect: return "sampleSelect";
    case VulkanTokenSamplerStage::kPenalties: return "penalties";
    case VulkanTokenSamplerStage::kMinP: return "minP";
    case VulkanTokenSamplerStage::kTypicalP: return "typicalP";
    case VulkanTokenSamplerStage::kXtc: return "xtc";
  }
  return "unknown";
}

}  // namespace

namespace {
// Pure bookkeeping shared by every recordSamplerStageDispatch() call: builds
// the MLIR text AND the in-signature-order OperandBinding* list in one pass,
// so the caller (recordTokenSamplerStages, below) never has to keep two
// parallel lists in sync by hand.
struct SamplerStagePlan {
  std::string mlir;
  std::vector<VulkanSegmentRecorder::OperandBinding*> operands;
};

std::string selectVulkanBindingInterface(
    const std::string& module, const VulkanDeviceCaps* caps,
    const std::vector<VulkanSegmentRecorder::OperandBinding*>& operands) {
  bool addresses = VulkanSegmentRecorder::bufferAddressPreference();
  if (caps != nullptr) {
    const uint32_t limit = vulkanMaxStorageBuffersPerDispatch(*caps);
    addresses = addresses || (limit != 0 && operands.size() > limit);
    for (auto* operand : operands) {
      if (operand != nullptr && caps->maxStorageBufferRange != 0 &&
          operand->bytes > caps->maxStorageBufferRange) addresses = true;
    }
  }
  return addresses ? VulkanPipelineCache::withBufferAddresses(module) : module;
}

SamplerStagePlan planSamplerStage(sd::LongType opHash, const std::string& accTs,
                                  VulkanTokenSamplerStage stage,
                                  const std::vector<SamplerStageOperand>& ins,
                                  const std::vector<SamplerStageOperand>& outs,
                                  const std::string& extraAttrs) {
  SamplerStagePlan plan;
  plan.mlir = emitSamplerStageModule(opHash, accTs, stage, ins, outs, extraAttrs);
  plan.operands.reserve(ins.size() + outs.size());
  for (const auto& in : ins) plan.operands.push_back(in.binding);
  for (const auto& out : outs) plan.operands.push_back(out.binding);
  return plan;
}
}  // namespace

bool VulkanSegmentRecorder::recordCarrierStageDispatch(
    const std::string& label, const std::string& pipelineKey,
    const std::string& mlir, uint32_t groupX, uint32_t groupY,
    const std::vector<OperandBinding*>& operands,
    const std::vector<uint32_t>& pushConstantWords) {
  if (mlir.empty()) {
    lastRecordFailureReason_ = label + ": MLIR emission failed";
    return false;
  }

  if (handle_->getPipelineCache() == nullptr) {
    lastRecordFailureReason_ = "null pipeline cache on replay handle";
    return false;
  }
  // The push-constant range is part of the pipeline layout and cache key.
  const uint32_t pushConstantBytes =
      static_cast<uint32_t>(pushConstantWords.size() * sizeof(uint32_t));
  const std::string effectiveMlir = selectVulkanBindingInterface(mlir, handle_->getDeviceCaps(), operands);
  if (effectiveMlir.empty()) { lastRecordFailureReason_ = label + ": invalid buffer-address module"; return false; }
  // Resolved and pinned by the handle for as long as its recorded command
  // buffer can replay this dispatch (residency LRU never evicts it).
  VulkanResolvedPipeline resolved;
  if (!handle_->acquirePipeline(pipelineKey, effectiveMlir, compilationPolicy_,
                                pushConstantBytes, resolved)) {
    const std::string& cause = VulkanPipelineCache::lastCompileFailureReason();
    lastRecordFailureReason_ =
        label + ": pipeline compilation failed: " +
        (cause.empty() ? std::string("no diagnostic") : cause);
    return false;
  }

  VkPipeline pipeline = resolved.pipeline;
  VkPipelineLayout pipelineLayout = resolved.layout;
  VkDescriptorSetLayout descSetLayout = resolved.descSetLayout;
  const std::vector<uint32_t>& descriptorBindings = resolved.descriptorBindings;
  if (pipelineLayout == VK_NULL_HANDLE || descSetLayout == VK_NULL_HANDLE ||
      descriptorBindings.empty()) {
    lastRecordFailureReason_ = label + ": invalid compiled descriptor ABI";
    return false;
  }

  for (OperandBinding* binding : operands) {
    if (binding == nullptr) {
      lastRecordFailureReason_ = label + ": null operand binding";
      return false;
    }
  }

  std::vector<OperandBinding*> capturedOperands;
  capturedOperands.reserve(descriptorBindings.size());
  for (uint32_t binding : descriptorBindings) {
    if (binding >= operands.size()) {
      lastRecordFailureReason_ =
          label + ": descriptor binding " + std::to_string(binding) +
          " outside function signature (signatureOperands=" +
          std::to_string(operands.size()) + ")";
      return false;
    }
    capturedOperands.push_back(operands[binding]);
  }

  if (!recordDispatch(pipeline, pipelineLayout, descSetLayout, descriptorBindings,
                      capturedOperands, groupX, groupY, 1u, pushConstantWords,
                      resolved.bufferAddresses)) {
    const std::string cause = lastRecordFailureReason_;
    lastRecordFailureReason_ = label + ": recordDispatch failed: " + cause;
    return false;
  }
  return true;
}

bool VulkanSegmentRecorder::recordSamplerStageDispatch(
    sd::LongType opHash, VulkanTokenSamplerStage stage, const std::string& mlir,
    int64_t grid, const std::vector<OperandBinding*>& operands) {
  const std::string label =
      "token sampler stage '" + vulkanSamplerStageName(stage) + "'";
  const std::string pipelineKey =
      "sampler:" + vulkanSamplerStageName(stage) + ":" +
      std::to_string(static_cast<long long>(opHash));

  // Grid = the carrier's nd4j.sampler_grid (one workgroup per row,
  // grid-strided). Reject (never wrap) a grid the device cannot launch;
  // maxComputeWorkGroupCount[0] == 0 means "not queried yet" on this device
  // context, not a zero-size limit.
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  const uint32_t limitX = caps != nullptr ? caps->maxComputeWorkGroupCount[0] : 0u;
  if (grid <= 0 || grid > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      (limitX != 0 && grid > static_cast<int64_t>(limitX))) {
    lastRecordFailureReason_ =
        label + ": dispatch grid " + std::to_string(grid) +
        " exceeds maxComputeWorkGroupCount[0] " + std::to_string(limitX);
    return false;
  }
  return recordCarrierStageDispatch(label, pipelineKey, mlir, static_cast<uint32_t>(grid),
                                    1u, operands);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Generic runtime-parameter buffer (VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS)
// ─────────────────────────────────────────────────────────────────────────────
//
// One small POD words buffer per recorded op. Slot-backed bindings (eager
// executor, captured plans) are REPACKED from the slot's CURRENT args by
// prepareReplayInputs() before every replay and uploaded asynchronously on
// the replay stream, so a plan replay with a new seed / learning rate /
// iteration never recompiles or re-records. Slot-less bindings (the decode
// session) are refreshed through updateRuntimeParamsWords(). Consumers:
// TOKEN_SAMPLER (VulkanTokenSampleParamWords) and OPTIMIZER_UPDATER (scalar
// coefficients: one f32 word or a lo/hi f64 word pair each). A new consumer
// adds one case to vulkanPackRuntimeParamWords() -- nothing else in this
// mechanism is contract-specific.

namespace {

// Stage-PRESENCE structure of one TOKEN_SAMPLER op, derived from its slot
// args with exactly the CPU gates (cpu/token_sample.cpp tokenSample_'s
// `greedy`, cpu/sampling_penalties.cpp's per-filter no-op returns).
// recordTokenSamplerStages() records the stage sequence from it, and the
// packer fingerprints it into RuntimeParamsBinding::structureKey so a plan
// replay whose args moved to a different structure recaptures instead of
// replaying a structurally wrong sequence. Every NUMERIC knob is a param
// word; only presence lives here.
struct VulkanTokenSamplerStructure {
  VulkanKernelRecipe recipe{};
  bool greedy = false;     // SELECT: temperature <= 0 && topK <= 0 && topP <= 0
  bool topK = false;       // SELECT (sample): topK > 0
  bool topP = false;       // SELECT (sample): 0 < topP < 1
  bool penalties = false;  // PENALTIES: rep != 1 || freq != 0 || pres != 0
  bool minP = false;       // PENALTIES: minP > 0
  bool typical = false;    // TYPICAL: 0 < typicalP < 1
  bool xtc = false;        // XTC: xtcProbability > 0

  uint64_t key() const {
    uint64_t bits = 0;
    if (greedy) bits |= 1u << 0;
    if (topK) bits |= 1u << 1;
    if (topP) bits |= 1u << 2;
    if (penalties) bits |= 1u << 3;
    if (minP) bits |= 1u << 4;
    if (typical) bits |= 1u << 5;
    if (xtc) bits |= 1u << 6;
    return (static_cast<uint64_t>(recipe) << 8) | bits;
  }
};

bool vulkanTokenSamplerStructure(const NativeSlot& slot,
                                 VulkanTokenSamplerStructure& out) {
  out = VulkanTokenSamplerStructure{};
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return false;
  out.recipe = emitter->recipe;
  const auto& args = slot.args;
  switch (emitter->recipe) {
    case VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES:
      if (args.numTArgs < 4 || args.tArgs == nullptr) return false;
      out.penalties = args.tArgs[0] != 1.0 || args.tArgs[1] != 0.0 ||
                      args.tArgs[2] != 0.0;
      out.minP = args.tArgs[3] > 0.0;
      return true;
    case VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P:
      if (args.numTArgs < 1 || args.tArgs == nullptr) return false;
      out.typical = args.tArgs[0] > 0.0 && args.tArgs[0] < 1.0;
      return true;
    case VulkanKernelRecipe::TOKEN_SAMPLE_XTC:
      if (args.numTArgs < 2 || args.tArgs == nullptr || args.numIArgs < 1 ||
          args.iArgs == nullptr) {
        return false;
      }
      out.xtc = args.tArgs[0] > 0.0;
      return true;
    case VulkanKernelRecipe::TOKEN_SAMPLE_SELECT: {
      if (args.numTArgs < 2 || args.tArgs == nullptr || args.numIArgs < 2 ||
          args.iArgs == nullptr) {
        return false;
      }
      const double temperature = args.tArgs[0];
      const double topP = args.tArgs[1];
      const sd::LongType topK = args.iArgs[0];
      out.greedy = temperature <= 0.0 && topK <= 0 && topP <= 0.0;
      out.topK = !out.greedy && topK > 0;
      out.topP = !out.greedy && topP > 0.0 && topP < 1.0;
      return true;
    }
    default:
      return false;
  }
}

void vulkanSplitSeedWords(sd::LongType seed, VulkanTokenSampleParamWords& words) {
  const uint64_t bits = static_cast<uint64_t>(seed);
  words.seedLow = static_cast<uint32_t>(bits);
  words.seedHigh = static_cast<uint32_t>(bits >> 32);
}

// Packs the full VulkanTokenSampleParamWords POD for one of the four catalog
// TOKEN_SAMPLER recipes from the slot's CURRENT args, with the CPU's exact
// host arithmetic (tokenSampleInverseTemperature, tokenSampleMinPLogThreshold,
// static_cast<float> of every double knob, resolveTokenSampleSeed once per
// execute -- cpu/token_sample.cpp resolves `greedy ? 0 : resolve(seed)`,
// cpu/sampling_penalties.cpp's applyXtcFilter resolves its own seed). Every
// field a recipe does not own stays at its disabled/no-op value. The
// optional decode-policy tail ([minNewTokens, generatedOffset, stopCount,
// stopIds...] after the recipe's own IArgs) is packed for every recipe so
// stop suppression runs on device inside the kernel that reads the logits.
bool vulkanPackTokenSamplerWords(const NativeSlot& slot,
                                 std::vector<uint32_t>& packedWords,
                                 uint64_t& structureKey) {
  packedWords.clear();
  VulkanTokenSampleParamWords words{};
  words.invTemp = 1.0f;
  words.countsReset = 1u;
  // The eager ids operand IS the history: count every id it holds.
  words.historyLength = kVulkanTokenSampleWholeHistory;
  VulkanTokenSamplerStructure structure;
  if (!vulkanTokenSamplerStructure(slot, structure)) return false;
  structureKey = structure.key();
  if (!vulkanTokenSamplerPolicyTailValid(slot, structure.recipe, nullptr)) {
    return false;
  }
  const auto& args = slot.args;
  switch (structure.recipe) {
    case VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES: {
      words.penaltiesEnabled = structure.penalties ? 1u : 0u;
      words.repPenalty = static_cast<float>(args.tArgs[0]);
      words.freqPenalty = static_cast<float>(args.tArgs[1]);
      words.presPenalty = static_cast<float>(args.tArgs[2]);
      if (structure.minP) {
        words.minPEnabled = 1u;
        // CUDA minPFilterLauncher: tokenSampleMinPLogThreshold(double minP).
        words.logMinP = sd::ops::helpers::tokenSampleMinPLogThreshold(args.tArgs[3]);
      }
      break;
    }
    case VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P: {
      words.typicalPEnabled = structure.typical ? 1u : 0u;
      words.typicalP = static_cast<float>(args.tArgs[0]);
      break;
    }
    case VulkanKernelRecipe::TOKEN_SAMPLE_XTC: {
      words.xtcEnabled = structure.xtc ? 1u : 0u;
      words.xtcProbability = static_cast<float>(args.tArgs[0]);
      words.xtcThreshold = static_cast<float>(args.tArgs[1]);
      if (structure.xtc) {
        vulkanSplitSeedWords(sd::ops::helpers::resolveTokenSampleSeed(args.iArgs[0]),
                             words);
      }
      break;
    }
    case VulkanKernelRecipe::TOKEN_SAMPLE_SELECT: {
      const double temperature = args.tArgs[0];
      const double topP = args.tArgs[1];
      const sd::LongType topK = args.iArgs[0];
      if (structure.greedy) {
        words.strategy = static_cast<uint32_t>(sd::ops::helpers::TOKEN_SAMPLE_GREEDY);
        words.temperatureIsGreedy = 1u;
        break;
      }
      words.strategy = static_cast<uint32_t>(sd::ops::helpers::TOKEN_SAMPLE_SAMPLE);
      words.temperatureIsGreedy = temperature <= 0.0 ? 1u : 0u;
      words.invTemp = sd::ops::helpers::tokenSampleInverseTemperature(temperature);
      constexpr sd::LongType kWordMax = std::numeric_limits<uint32_t>::max();
      words.topK = static_cast<uint32_t>(topK > 0 ? std::min(topK, kWordMax) : 0);
      words.topP = static_cast<float>(topP);
      vulkanSplitSeedWords(sd::ops::helpers::resolveTokenSampleSeed(args.iArgs[1]),
                           words);
      break;
    }
    default:
      return false;
  }

  const int base = vulkanTokenSamplerBaseIArgs(structure.recipe);
  if (args.numIArgs >= base + 3 && args.iArgs != nullptr) {
    const sd::LongType* tail = args.iArgs + base;
    words.minNewTokens = static_cast<uint32_t>(tail[0]);
    words.generatedOffset = static_cast<uint32_t>(tail[1]);
  }
  // Header + the device-resident stop-id block (sorted, distinct, power-of-
  // two capacity; header.stopCount = the packed id count). A replay whose
  // tail needs a larger block repacks to a different word count, which
  // prepareReplayInputs() turns into a recapture.
  packedWords = vulkanPackTokenSampleParamWords(
      words, vulkanTokenSamplerTailStopIds(slot, structure.recipe), /*capacityHint=*/0);
  return true;
}

}  // namespace

// The one contract-keyed packer. `dataTypeCode` is the op's storage dtype
// (OPTIMIZER_UPDATER: 1 word per coefficient for FLOAT32, a lo/hi pair for
// DOUBLE); `structureKey` receives the stage-presence fingerprint (0 for
// contracts whose recorded kernel never depends on arg values).
static bool vulkanPackRuntimeParamWords(VulkanLoweringContract contract,
                                        const NativeSlot& slot,
                                        int dataTypeCode,
                                        std::vector<uint32_t>& words,
                                        uint64_t& structureKey) {
  structureKey = 0;
  switch (contract) {
    case VulkanLoweringContract::TOKEN_SAMPLER:
      return vulkanPackTokenSamplerWords(slot, words, structureKey) && !words.empty();
    case VulkanLoweringContract::OPTIMIZER_UPDATER: {
      const auto* emitter = emitterForSlot(slot);
      if (emitter == nullptr) return false;
      return optimizerUpdaterParamWords(slot, emitter->recipe,
                                        static_cast<sd::DataType>(dataTypeCode),
                                        words) &&
             !words.empty();
    }
    case VulkanLoweringContract::SORT: {
      // One word: B_ARG(0) (descending), the only argument value the sort
      // kernels read at run time; it is repacked before every replay. The
      // per-pass (window, reverse) kernel arguments are recorded push
      // constants (see recordLegacySortStages). The TAD dimensions decide
      // the recorded geometry, so they form the structure key (recapture on
      // change).
      const bool descending = slot.args.numBArgs > 0 &&
                              slot.args.bArgs != nullptr && slot.args.bArgs[0];
      words.assign({descending ? 1u : 0u});
      uint64_t key = 1469598103934665603ull;
      const auto* emitter = emitterForSlot(slot);
      key = (key ^ static_cast<uint64_t>(
                       emitter != nullptr ? static_cast<int>(emitter->recipe) : -1)) *
            1099511628211ull;
      for (int i = 0; i < slot.args.numIArgs && slot.args.iArgs != nullptr; ++i) {
        key = (key ^ static_cast<uint64_t>(slot.args.iArgs[i])) * 1099511628211ull;
      }
      structureKey = key | 1u;
      return true;
    }
    default:
      return false;
  }
}

VulkanSegmentRecorder::OperandBinding* VulkanSegmentRecorder::allocateRuntimeParamsBinding(
    VulkanLoweringContract contract, const NativeSlot* slot, int dataTypeCode,
    std::vector<uint32_t> words, bool addressTable) {
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return nullptr;
  }
  uint64_t structureKey = 0;
  if (slot != nullptr) {
    words.clear();
    if (!vulkanPackRuntimeParamWords(contract, *slot, dataTypeCode, words,
                                     structureKey)) {
      words.clear();
    }
  }
  if (words.empty()) {
    lastRecordFailureReason_ =
        "runtime-params word packing failed for contract " +
        std::to_string(static_cast<int>(contract));
    return nullptr;
  }

  // Deques keep previously returned operand addresses valid when recording
  // another stage or its address table.
  auto& bindings = addressTable ? bufferAddressBindings_ : runtimeParamsBindings_;
  bindings.emplace_back();
  const size_t newIndex = bindings.size() - 1;
  RuntimeParamsBinding& binding = bindings[newIndex];
  binding.contract = contract;
  binding.slot = slot;
  binding.dataTypeCode = dataTypeCode;
  binding.structureKey = structureKey;
  binding.wordCount = words.size();

  const VkDeviceSize bytes = static_cast<VkDeviceSize>(words.size() * sizeof(uint32_t));
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  try {
    binding.operand.specialToken = pool.allocate(handle_->getDeviceId(), bytes);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    bindings.pop_back();
    lastRecordFailureReason_ =
        std::string("runtime-params buffer allocation failed: ") + error.what();
    return nullptr;
  }

  VulkanAllocRecord record;
  RuntimeParamsBinding& resolved = bindings[newIndex];
  if (resolved.operand.specialToken == nullptr ||
      !pool.queryRecord(resolved.operand.specialToken, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < bytes) {
    if (resolved.operand.specialToken != nullptr) {
      pool.freeImmediate(resolved.operand.specialToken);
    }
    bindings.pop_back();
    lastRecordFailureReason_ =
        "runtime-params buffer is incompatible with replay device " +
        std::to_string(handle_->getDeviceId());
    return nullptr;
  }

  resolved.operand.buffer = record.buffer;
  resolved.operand.bytes = bytes;
  resolved.operand.exactLenBytes = bytes;
  resolved.operand.readBeforeWrite = true;
  resolved.operand.writtenBySegment = false;
  // No upload here: prepareReplayInputs() uploads (after repacking a
  // slot-backed binding) asynchronously on the replay stream before every
  // replay, ordered ahead of the recorded dispatches.
  resolved.words = std::move(words);
  return &resolved.operand;
}

bool VulkanSegmentRecorder::updateRuntimeParamsWords(size_t bindingIndex,
                                                      const uint32_t* words,
                                                      size_t wordCount) {
  if (bindingIndex >= runtimeParamsBindings_.size() || words == nullptr) {
    lastRecordFailureReason_ = "updateRuntimeParamsWords: invalid binding/words";
    return false;
  }
  RuntimeParamsBinding& binding = runtimeParamsBindings_[bindingIndex];
  if (wordCount == 0 || wordCount != binding.wordCount) {
    lastRecordFailureReason_ =
        "updateRuntimeParamsWords: word count mismatch (expected " +
        std::to_string(binding.wordCount) + " got " + std::to_string(wordCount) + ")";
    return false;
  }
  binding.words.assign(words, words + wordCount);
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Token sampler dispatches (eager/plan ops + the decode session)
// ─────────────────────────────────────────────────────────────────────────────
//
// The CUDA token_sample.cu launch structure recorded as Vulkan dispatches:
// every stage is ONE block-per-row kernel of vulkanSamplerWorkgroupSize()
// invocations over min(rows, 65535, maxComputeWorkGroupCount[0]) workgroups
// that grid-stride over the rows (TokenSamplerToSpirv in
// VulkanOpLowerings.cpp):
//
//   token_sample           1 dispatch  kGreedy | kSampleSelect -> INT64 [rows]
//   sampling_penalties     1 dispatch  kPenalties (history histogram rebuilt
//                                      in a [rows, V] i32 scratch, min-p
//                                      fused behind the runtime word)
//   typical_p_filter       1 dispatch  kTypicalP
//   xtc_filter             1 dispatch  kXtc
//   decode session         one per present filter + 1 select; the select
//                          writes record[1,2] and appends the sampled token
//                          to the resident counts (no publish or counts
//                          dispatch).
//
// Logits are addressed through views, never copied: rank 1 [V] is one row,
// rank 2 [B, V] is B rows, rank 3 [B, S, V] samples/filters position S-1
// (the filters copy positions 0..S-2 through). Stop-token suppression runs
// inside the first kernel that reads the logits. Every numeric knob is a
// runtime param word, so retuning never re-records.

namespace {

int64_t vulkanSamplerElementBytes(const std::string& elementType) {
  if (elementType == "f64" || elementType == "i64") return 8;
  if (elementType == "f16" || elementType == "bf16" || elementType == "i16") return 2;
  return 4;
}

// MLIR storage element type for a sampler operand dtype, honoring the
// device's storage capabilities exactly like every other emitter
// (selectMlirFloatTypes). BF16 logits are bf16 memrefs (i16 bits after
// VulkanBf16StoragePass) whose values the sampler kernels extend to f32, the
// same promotion Triton applies; a dtype the device cannot store is
// reported, never silently widened.
bool vulkanSamplerElementType(sd::DataType dataType, const VulkanDeviceCaps* caps,
                              std::string& elementType, std::string& reason) {
  elementType.clear();
  if (dataType == DataType::INT32) {
    elementType = "i32";
    return true;
  }
  if (dataType == DataType::INT64) {
    if (caps != nullptr && !caps->int64) {
      reason = "INT64 storage needs shaderInt64 on this device";
      return false;
    }
    elementType = "i64";
    return true;
  }
  if (caps == nullptr) {
    reason = "replay handle has no device capabilities";
    return false;
  }
  std::string accumulator;
  if (!selectMlirFloatTypes(dataType, *caps, elementType, accumulator)) {
    reason = "dtype " + DataTypeUtils::asString(dataType) +
             " has no Vulkan storage ABI on this device";
    return false;
  }
  return true;
}

// True for every floating sampler storage type selectMlirFloatTypes yields
// (f16/f32/f64 AND bf16 -- whose name does not start with 'f'), like CUDA's
// SD_FLOAT_TYPES token_sample.cu dispatch (bfloat16 included). kGreedy and
// kSampleSelect compute in CUDA's AccType<T> (f64 for f64, f32 for the rest;
// f64 is admitted only with shaderFloat64 by selectMlirFloatTypes).
bool vulkanSamplerIsFloatElement(const std::string& elementType) {
  return elementType == "bf16" || (!elementType.empty() && elementType[0] == 'f');
}

// Workgroup memory bound of every sampler kernel, all of it per invocation
// (CUDA's blockDim-sized __shared__ arrays): at most 16 bytes -- kXtc's AccT
// minimum (f64 for f64 logits) plus its i32 index and i32 count slots
// (xtcFilterKernel's blockDim * (sizeof(AccT) + sizeof(int)) plus the count
// alias); kGreedy / kSampleSelect need an AccT value and an i32 slot, the
// penalties / min-p / typical-p stages a single AccT slot.
constexpr int64_t kVulkanSamplerSharedBytesPerInvocation = 16;
constexpr int64_t kVulkanSamplerMaxGrid = 65535;

// CUDA blockDim of the sampler kernels (token_sample.cu launches 256),
// clamped to this device and halved until the kernel's workgroup memory
// fits maxComputeSharedMemorySize. Baked as nd4j.workgroup_size.
int64_t vulkanSamplerWorkgroupSize(const VulkanDeviceCaps& caps) {
  int64_t size = vulkanWorkgroupSize(caps, 256, kVulkanSamplerSharedBytesPerInvocation);
  const int64_t shared = static_cast<int64_t>(caps.maxComputeSharedMemorySize);
  while (size > 1 && shared != 0 &&
         size * kVulkanSamplerSharedBytesPerInvocation > shared) {
    size /= 2;
  }
  return size;
}

// One workgroup per row, capped like the legacy sort grid; the kernels
// grid-stride over rows, so the cap never drops a row.
int64_t vulkanSamplerGrid(const VulkanDeviceCaps& caps, int64_t rows) {
  int64_t grid = std::min<int64_t>(rows, kVulkanSamplerMaxGrid);
  if (caps.maxComputeWorkGroupCount[0] != 0) {
    grid = std::min<int64_t>(grid, static_cast<int64_t>(caps.maxComputeWorkGroupCount[0]));
  }
  return std::max<int64_t>(grid, 1);
}

// Rows / vocab of rank-1..3 logits ([V], [B, V], [B, S, V]).
int64_t vulkanSamplerRows(NDArray* logits) {
  return logits->rankOf() == 1 ? 1 : logits->sizeAt(0);
}
int64_t vulkanSamplerVocab(NDArray* logits) {
  return logits->sizeAt(logits->rankOf() - 1);
}

// [rows, V] view of the (last-position) logits row the select kernels read.
SamplerStageOperand vulkanSamplerRowsView(NDArray* array, const std::string& elementType,
                                          VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand = realOperand(array, elementType, binding);
  const sd::LongType* strides = shape::stride(array->shapeInfo());
  const int rank = array->rankOf();
  if (rank == 1) {
    operand.viewShape = {1, array->sizeAt(0)};
    operand.viewStrides = {array->sizeAt(0) * strides[0], strides[0]};
  } else if (rank == 3) {
    operand.viewShape = {array->sizeAt(0), array->sizeAt(2)};
    operand.viewStrides = {strides[0], strides[2]};
    operand.viewOffsetDelta = (array->sizeAt(1) - 1) * strides[1];
  }
  return operand;
}

// [rows, S, V] view the filter kernels read and write (S = 1 below rank 3).
SamplerStageOperand vulkanSamplerFilterView(NDArray* array, const std::string& elementType,
                                            VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand = realOperand(array, elementType, binding);
  const sd::LongType* strides = shape::stride(array->shapeInfo());
  const int rank = array->rankOf();
  if (rank == 1) {
    const int64_t rowStride = array->sizeAt(0) * strides[0];
    operand.viewShape = {1, 1, array->sizeAt(0)};
    operand.viewStrides = {rowStride, rowStride, strides[0]};
  } else if (rank == 2) {
    operand.viewShape = {array->sizeAt(0), 1, array->sizeAt(1)};
    operand.viewStrides = {strides[0], strides[0], strides[1]};
  }
  return operand;
}

// [rows, 1, V] view of the last sequence position only (the decode
// session's first filter reads just the row it samples).
SamplerStageOperand vulkanSamplerLastPositionView(NDArray* array, const std::string& elementType,
                                                  VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand = vulkanSamplerRowsView(array, elementType, binding);
  if (operand.viewShape.empty()) {
    const sd::LongType* strides = shape::stride(array->shapeInfo());
    operand.viewShape = {array->sizeAt(0), array->sizeAt(1)};
    operand.viewStrides = {strides[0], strides[1]};
  }
  operand.viewShape.insert(operand.viewShape.begin() + 1, int64_t{1});
  operand.viewStrides.insert(operand.viewStrides.begin() + 1, operand.viewStrides[0]);
  return operand;
}

// [idsRows, L] view of the penalty history ids (rank 0..2).
SamplerStageOperand vulkanSamplerIdsView(NDArray* array, const std::string& elementType,
                                         VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand = realOperand(array, elementType, binding);
  const int rank = array->rankOf();
  if (rank == 0) {
    operand.viewShape = {1, 1};
    operand.viewStrides = {1, 1};
  } else if (rank == 1) {
    const sd::LongType* strides = shape::stride(array->shapeInfo());
    operand.viewShape = {1, array->sizeAt(0)};
    operand.viewStrides = {array->sizeAt(0) * strides[0], strides[0]};
  }
  return operand;
}

// [maskRows, W] i32 view of the token mask: rank 1 [W] is the one row every
// logits row shares, rank 2 keeps its own (any) strides.
SamplerStageOperand vulkanSamplerMaskView(NDArray* array,
                                          VulkanSegmentRecorder::OperandBinding* binding) {
  SamplerStageOperand operand = realOperand(array, "i32", binding);
  if (array->rankOf() == 1) {
    const sd::LongType* strides = shape::stride(array->shapeInfo());
    operand.viewShape = {1, array->sizeAt(0)};
    operand.viewStrides = {array->sizeAt(0) * strides[0], strides[0]};
  }
  return operand;
}

// Builder shared by the eager ops and the decode session: names the
// recorder-owned scratch (allocated once per role), appends the runtime
// param operand to every carrier, stamps the launch shape
// (nd4j.workgroup_size / nd4j.sampler_grid) and counts dispatches.
class VulkanSamplerSequence {
 public:
  using Binding = VulkanSegmentRecorder::OperandBinding;
  using AllocFn = std::function<Binding*(VkDeviceSize)>;
  using DispatchFn =
      std::function<bool(VulkanTokenSamplerStage, int64_t, const SamplerStagePlan&)>;

  VulkanSamplerSequence(sd::LongType opHash, int64_t workgroupSize, int64_t grid,
                        Binding* params, AllocFn alloc, DispatchFn dispatch)
      : opHash_(opHash),
        workgroupSize_(workgroupSize),
        grid_(grid),
        params_(params),
        alloc_(std::move(alloc)),
        dispatch_(std::move(dispatch)) {}

  bool ok() const { return ok_; }
  int dispatchCount() const { return dispatches_; }
  int64_t workgroupSize() const { return workgroupSize_; }
  int64_t grid() const { return grid_; }

  // Named recorder-owned scratch, allocated once per (role, element type).
  SamplerStageOperand buf(const std::string& role, std::vector<int64_t> shape,
                          const std::string& elementType) {
    const std::string key = role + ":" + elementType;
    auto found = scratch_.find(key);
    if (found != scratch_.end()) return found->second;
    int64_t count = 1;
    for (int64_t dim : shape) count *= dim;
    Binding* binding =
        ok_ ? alloc_(static_cast<VkDeviceSize>(count * vulkanSamplerElementBytes(elementType)))
            : nullptr;
    if (binding == nullptr) {
      ok_ = false;
      return scratchOperand(std::move(shape), elementType, nullptr);
    }
    SamplerStageOperand operand = scratchOperand(std::move(shape), elementType, binding);
    scratch_.emplace(key, operand);
    return operand;
  }

  bool stage(VulkanTokenSamplerStage stage, std::vector<SamplerStageOperand> ins,
             const std::vector<SamplerStageOperand>& outs, const std::string& attrs) {
    if (!ok_) return false;
    // Header + stop-id block: the binding's own word count (its block size is
    // the only part of the params buffer the kernel source depends on).
    ins.push_back(scratchOperand({static_cast<int64_t>(params_->bytes / sizeof(uint32_t))},
                                 "i32", params_));
    bool wide = false;
    for (const auto& operand : ins) wide = wide || operand.elementType == "f64";
    for (const auto& operand : outs) wide = wide || operand.elementType == "f64";
    const std::string launch = ", nd4j.workgroup_size = " + std::to_string(workgroupSize_) +
                               " : i64, nd4j.sampler_grid = " + std::to_string(grid_) +
                               " : i64";
    SamplerStagePlan plan =
        planSamplerStage(opHash_, wide ? "f64" : "f32", stage, ins, outs, launch + attrs);
    if (!dispatch_(stage, grid_, plan)) {
      ok_ = false;
      return false;
    }
    ++dispatches_;
    return true;
  }

  // kGreedy / kSampleSelect over a [rows, V] logits view. layout 0 writes
  // the INT64 [rows] token output, layout 1 the session record [rows, 2];
  // `counts` (session only) receives the sampled token.
  bool select(bool greedy, const SamplerStageOperand& logits, const SamplerStageOperand& result,
              int layout, const SamplerStageOperand* counts, bool suppressStops,
              const SamplerStageOperand* tokenMask = nullptr) {
    std::string attrs = ", nd4j.result_layout = " + std::to_string(layout) + " : i64";
    if (suppressStops) attrs += ", nd4j.suppress_stops = 1 : i64";
    std::vector<SamplerStageOperand> ins{logits};
    appendTokenMask(ins, attrs, tokenMask);
    std::vector<SamplerStageOperand> outs{result};
    if (counts != nullptr) {
      attrs += ", nd4j.counts_append = 1 : i64";
      outs.push_back(*counts);
    }
    return stage(greedy ? VulkanTokenSamplerStage::kGreedy
                        : VulkanTokenSamplerStage::kSampleSelect,
                 ins, outs, attrs);
  }

  // kPenalties [rows, S, V] -> [rows, S, V]; with `ids` the [rows, V] i32
  // `counts` are rebuilt from them on a countsReset step.
  bool penalties(const SamplerStageOperand& in, const SamplerStageOperand* ids,
                 const SamplerStageOperand& out, const SamplerStageOperand* counts,
                 bool suppressStops, const SamplerStageOperand* tokenMask = nullptr) {
    std::string attrs;
    if (suppressStops) attrs += ", nd4j.suppress_stops = 1 : i64";
    std::vector<SamplerStageOperand> ins{in};
    std::vector<SamplerStageOperand> outs{out};
    if (ids != nullptr && counts != nullptr) {
      attrs += ", nd4j.has_history = 1 : i64";
      ins.push_back(*ids);
      outs.push_back(*counts);
    }
    appendTokenMask(ins, attrs, tokenMask);
    return stage(VulkanTokenSamplerStage::kPenalties, ins, outs, attrs);
  }

  // kMinP / kTypicalP / kXtc [rows, S, V] -> [rows, S, V] (in place allowed).
  bool filter(VulkanTokenSamplerStage kind, const SamplerStageOperand& in,
              const SamplerStageOperand& out, bool suppressStops,
              const SamplerStageOperand* tokenMask = nullptr) {
    std::string attrs = suppressStops ? std::string(", nd4j.suppress_stops = 1 : i64")
                                      : std::string();
    std::vector<SamplerStageOperand> ins{in};
    appendTokenMask(ins, attrs, tokenMask);
    return stage(kind, ins, {out}, attrs);
  }

 private:
  // The optional token mask (TokenSamplerToSpirv::kTokenMaskAttr) is the
  // carrier input just before params, which stage() appends last.
  static void appendTokenMask(std::vector<SamplerStageOperand>& ins, std::string& attrs,
                              const SamplerStageOperand* tokenMask) {
    if (tokenMask == nullptr) return;
    ins.push_back(*tokenMask);
    attrs += ", nd4j.token_mask = 1 : i64";
  }

  sd::LongType opHash_;
  int64_t workgroupSize_;
  int64_t grid_;
  Binding* params_;
  AllocFn alloc_;
  DispatchFn dispatch_;
  std::map<std::string, SamplerStageOperand> scratch_;
  bool ok_ = true;
  int dispatches_ = 0;
};

// Upper bound on distinct scratch roles one logical sampler op allocates
// (session: working row, counts, record). Capacity is reserved up front so
// every OperandBinding* handed to the stages of the CURRENT op stays valid
// while it is recorded.
constexpr size_t kVulkanSamplerMaxScratchPerOp = 4;

}  // namespace

VulkanSegmentRecorder::OperandBinding* VulkanSegmentRecorder::bindSamplerArray(
    NDArray* array, bool isOutput, int externalInputIndex, int internalSourceSlotIndex) {
  if (array == nullptr || array->dataBuffer() == nullptr) {
    lastRecordFailureReason_ = "null sampler operand array";
    return nullptr;
  }
  OperandBinding* binding = nullptr;
  for (auto& existing : bindings_) {
    if (existing.dataBuffer == array->dataBuffer()) {
      binding = &existing;
      break;
    }
  }
  if (binding == nullptr) {
    if (bindings_.size() == bindings_.capacity()) {
      lastRecordFailureReason_ = "sampler operand bindings exceed the reserved capacity";
      return nullptr;
    }
    bindings_.emplace_back();
    binding = &bindings_.back();
    if (!allocateBinding(array, /*readBeforeWrite=*/!isOutput, *binding)) {
      bindings_.pop_back();
      return nullptr;
    }
    if (!isOutput) {
      binding->externalInputIndex = externalInputIndex;
      binding->internalSourceSlotIndex = internalSourceSlotIndex;
    }
  } else if (!isOutput && !binding->writtenBySegment) {
    binding->readBeforeWrite = true;
  }
  if (isOutput) binding->writtenBySegment = true;
  return binding;
}

bool VulkanSegmentRecorder::recordTokenSamplerStages(const NativeSlot& slot,
                                                     NDArray** inputs, int numIn,
                                                     NDArray** outputs, int numOut) {
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = cause;
    return false;
  };
  if (handle_ == nullptr) return fail("no replay handle");
  if (inputs == nullptr || outputs == nullptr || numIn < 1 || numOut != 1 ||
      inputs[0] == nullptr || outputs[0] == nullptr) {
    return fail("token sampler op needs a logits input and exactly one output");
  }
  VulkanTokenSamplerStructure structure;
  if (!vulkanTokenSamplerStructure(slot, structure)) {
    return fail("token sampler args do not match the op's recipe");
  }
  NDArray* logits = inputs[0];
  NDArray* output = outputs[0];
  const int rank = logits->rankOf();
  if (rank < 1 || rank > 3 || logits->isEmpty()) {
    return fail("token sampler needs non-empty rank-1..3 logits ([V], [B, V] or [B, S, V])");
  }
  for (int d = 0; d < rank; ++d) {
    if (logits->sizeAt(d) <= 0) return fail("token sampler logits have an empty dimension");
  }
  const int64_t rows = vulkanSamplerRows(logits);
  const int64_t cols = vulkanSamplerVocab(logits);
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  if (caps == nullptr) return fail("replay handle has no device capabilities");
  std::string logitsElem;
  std::string typeReason;
  if (!vulkanSamplerElementType(logits->dataType(), caps, logitsElem, typeReason) ||
      !vulkanSamplerIsFloatElement(logitsElem)) {
    return fail("token sampler logits: " +
                (typeReason.empty() ? std::string("not a floating-point dtype") : typeReason));
  }
  // kSampleSelect writes the INT64 token output (and, for f64 logits, uses
  // the 64-bit orderedKeyOf(double) top-k key). kTypicalP / kXtc mirror
  // CUDA typicalPFilterKernel / xtcFilterKernel in AccType<T>: for f64
  // logits their sd_exp / sd_log run in binary64, whose expansion
  // (VulkanF64MathExpansionPass) is integer bit manipulation on i64; in f32
  // (f32/f16/bf16 logits) they need no 64-bit integers. Penalties and min-p
  // have no transcendental math and no 64-bit integer state.
  const bool f64Transcendentals =
      logitsElem == "f64" && (structure.recipe == VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P ||
                              structure.recipe == VulkanKernelRecipe::TOKEN_SAMPLE_XTC);
  const bool needsInt64 =
      structure.recipe == VulkanKernelRecipe::TOKEN_SAMPLE_SELECT || f64Transcendentals;
  if (needsInt64 && !caps->int64) {
    return fail(f64Transcendentals
                    ? "token sampler: f64 typical-p / XTC exp and log (binary64 expansion) "
                      "need shaderInt64 on this device"
                    : "token sampler: the INT64 token output needs shaderInt64 on this device");
  }

  // Wiring tags, exactly recordOp()'s convention.
  auto inputTags = [&](int i, int& external, int& internal) {
    external = -1;
    internal = -1;
    if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0) {
        external = -(source + 1);
      } else {
        internal = source;
      }
    }
  };

  // logits, inputIds, token mask, output.
  bindings_.reserve(bindings_.size() + 4);
  int external = -1;
  int internal = -1;
  inputTags(0, external, internal);
  OperandBinding* logitsBinding = bindSamplerArray(logits, false, external, internal);
  if (logitsBinding == nullptr) return fail("binding logits failed: " + lastRecordFailureReason_);

  NDArray* ids = nullptr;
  OperandBinding* idsBinding = nullptr;
  std::string idsElem;
  if (structure.recipe == VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES && numIn >= 2 &&
      inputs[1] != nullptr && structure.penalties && !inputs[1]->isEmpty() &&
      inputs[1]->lengthOf() > 0) {
    ids = inputs[1];
    if (ids->rankOf() > 2 ||
        (ids->rankOf() == 2 && ids->sizeAt(0) != 1 && ids->sizeAt(0) != rows) ||
        !vulkanSamplerElementType(ids->dataType(), caps, idsElem, typeReason) ||
        idsElem[0] != 'i') {
      return fail("sampling_penalties inputIds must be rank 0..2 ([L] or [1 or rows, L]) "
                  "INT32/INT64" +
                  (typeReason.empty() ? std::string() : ": " + typeReason));
    }
    inputTags(1, external, internal);
    idsBinding = bindSamplerArray(ids, false, external, internal);
    if (idsBinding == nullptr) return fail("binding inputIds failed: " + lastRecordFailureReason_);
  }

  // The optional per-step token mask (vulkanTokenSamplerMaskValid), read by
  // the op's single dispatch as an i32 [1 | rows, W] view.
  const int maskIndex = vulkanTokenSamplerMaskInputIndex(structure.recipe);
  NDArray* tokenMask = numIn > maskIndex ? inputs[maskIndex] : nullptr;
  OperandBinding* maskBinding = nullptr;
  if (numIn > maskIndex + 1) {
    return fail("token sampler op has more inputs than its own plus the optional token mask");
  }
  if (tokenMask != nullptr) {
    std::string maskReason;
    if (!vulkanTokenSamplerMaskValid(tokenMask, rows, cols, &maskReason)) {
      return fail(slot.ident.opName + ": " + maskReason);
    }
    inputTags(maskIndex, external, internal);
    maskBinding = bindSamplerArray(tokenMask, false, external, internal);
    if (maskBinding == nullptr) return fail("binding token mask failed: " + lastRecordFailureReason_);
  }
  const SamplerStageOperand maskView =
      tokenMask != nullptr ? vulkanSamplerMaskView(tokenMask, maskBinding) : SamplerStageOperand{};
  const SamplerStageOperand* maskOperand = tokenMask != nullptr ? &maskView : nullptr;

  OperandBinding* outputBinding = bindSamplerArray(output, true, -1, -1);
  if (outputBinding == nullptr) return fail("binding output failed: " + lastRecordFailureReason_);

  OperandBinding* params = allocateRuntimeParamsBinding(
      VulkanLoweringContract::TOKEN_SAMPLER, &slot, static_cast<int>(logits->dataType()));
  if (params == nullptr) return fail("runtime-params binding failed: " + lastRecordFailureReason_);

  tokenSamplerScratchBindings_.reserve(tokenSamplerScratchBindings_.size() +
                                       kVulkanSamplerMaxScratchPerOp);
  const size_t scratchCapacity = tokenSamplerScratchBindings_.capacity();
  const sd::LongType opHash = slot.ident.opHash;
  VulkanSamplerSequence seq(
      opHash, vulkanSamplerWorkgroupSize(*caps), vulkanSamplerGrid(*caps, rows), params,
      [this, scratchCapacity](VkDeviceSize bytes) -> OperandBinding* {
        if (tokenSamplerScratchBindings_.size() >= scratchCapacity) {
          lastRecordFailureReason_ = "token sampler scratch roles exceed the per-op reservation";
          return nullptr;
        }
        const int index = allocateScratchBuffer(bytes, /*readBeforeWrite=*/false);
        return index < 0 ? nullptr : &tokenSamplerScratchBindings_[static_cast<size_t>(index)];
      },
      [this, opHash](VulkanTokenSamplerStage stage, int64_t grid, const SamplerStagePlan& plan) {
        return recordSamplerStageDispatch(opHash, stage, plan.mlir, grid, plan.operands);
      });

  // Filter outputs have the logits' shape and dtype.
  auto sameShapeOutput = [&]() {
    if (output->dataType() != logits->dataType() || output->rankOf() != rank) return false;
    for (int d = 0; d < rank; ++d) {
      if (output->sizeAt(d) != logits->sizeAt(d)) return false;
    }
    return true;
  };

  bool recorded = false;
  switch (structure.recipe) {
    case VulkanKernelRecipe::TOKEN_SAMPLE_SELECT: {
      // The INT64 [rows] token vector (rank 0 for a single row), written by
      // the kernel itself.
      const bool shapeOk = output->dataType() == DataType::INT64 &&
                           ((output->rankOf() == 1 && output->sizeAt(0) == rows) ||
                            (output->rankOf() == 0 && rows == 1));
      if (!shapeOk) {
        return fail("token_sample output must be INT64 [rows] (or a scalar for one row)");
      }
      SamplerStageOperand picked = realOperand(output, "i64", outputBinding);
      if (output->rankOf() == 0) {
        picked.viewShape = {1};
        picked.viewStrides = {1};
      }
      recorded = seq.select(structure.greedy, vulkanSamplerRowsView(logits, logitsElem, logitsBinding),
                            picked, /*layout=*/0, nullptr, /*suppressStops=*/true,
                            maskOperand);
      break;
    }
    case VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES: {
      if (!sameShapeOutput()) return fail("sampling_penalties output must match the logits");
      const SamplerStageOperand in = vulkanSamplerFilterView(logits, logitsElem, logitsBinding);
      const SamplerStageOperand out = vulkanSamplerFilterView(output, logitsElem, outputBinding);
      if (ids != nullptr) {
        const SamplerStageOperand idsView = vulkanSamplerIdsView(ids, idsElem, idsBinding);
        const SamplerStageOperand counts = seq.buf("counts", {rows, cols}, "i32");
        recorded = seq.penalties(in, &idsView, out, &counts, /*suppressStops=*/true,
                                 maskOperand);
      } else {
        recorded = seq.penalties(in, nullptr, out, nullptr, /*suppressStops=*/true,
                                 maskOperand);
      }
      break;
    }
    case VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P:
    case VulkanKernelRecipe::TOKEN_SAMPLE_XTC: {
      if (!sameShapeOutput()) return fail("sampler filter output must match the logits");
      recorded = seq.filter(structure.recipe == VulkanKernelRecipe::TOKEN_SAMPLE_XTC
                                ? VulkanTokenSamplerStage::kXtc
                                : VulkanTokenSamplerStage::kTypicalP,
                            vulkanSamplerFilterView(logits, logitsElem, logitsBinding),
                            vulkanSamplerFilterView(output, logitsElem, outputBinding),
                            /*suppressStops=*/true, maskOperand);
      break;
    }
    default:
      return fail("unrecognized token sampler recipe");
  }
  if (!recorded || !seq.ok()) {
    return fail(lastRecordFailureReason_.empty() ? "token sampler dispatch failed"
                                                 : lastRecordFailureReason_);
  }
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: token sampler op=%s recipe=%d rows=%lld vocab=%lld "
           "workgroup=%lld grid=%lld dispatches=%d",
           slot.ident.opName.c_str(), static_cast<int>(structure.recipe),
           static_cast<long long>(rows), static_cast<long long>(cols),
           static_cast<long long>(seq.workgroupSize()), static_cast<long long>(seq.grid()),
           seq.dispatchCount());
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  legacy_sort family (VulkanLoweringContract::SORT)
// ─────────────────────────────────────────────────────────────────────────────
//
// The CUDA sort design (legacy/cuda/NativeOps_sort.cu) recorded as Vulkan
// dispatches, every kernel a multi-invocation workgroup of the device-clamped
// CUDA block size (vulkanWorkgroupSize(caps, 256)):
//
//  * copy (stage 0): output <- input for every output that is not its
//    input's exact view (copyUnlessAliased), grid-strided over elements.
//  * sort / sort_by_key / sort_by_value (stage 1): the CUDA
//    bitonicArbitraryStep host loop -- for window = 2 .. padded and
//    n = window down to 2, one dispatch per (n, reverse). (n, reverse) is the
//    CUDA by-value kernel argument; here it is the dispatch's push-constant
//    word log2(n) | reverse << kVulkanSortReverseShift, so every pass shares
//    ONE pipeline and no pass state lives in device memory.
//  * sortTad / sortTadByKey / sortTadByValue (stage 2): the CUDA oesTad
//    kernel -- ONE dispatch, one workgroup per row (grid-stride over rows),
//    `length` odd-even phases separated by workgroup barriers, the row cached
//    in workgroup memory (CUDA's shared-memory cache) when it fits
//    maxComputeSharedMemorySize, sorted in place in global memory otherwise.
//
// `descending` is the op's BArg, packed into the slot-backed runtime-params
// word (vulkanPackRuntimeParamWords, SORT), so a replay with another BArg
// reuses the recording. The sort owns no other scratch.
//
// Grid: min(workgroups, 65535, maxComputeWorkGroupCount[0]); every kernel
// grid-strides over its work, so the cap never drops work. The value is baked
// into the carrier (nd4j.sort_grid) and dispatched verbatim.
namespace {
constexpr int64_t kVulkanSortMaxGrid = 65535;
constexpr int kVulkanSortStageCopy = 0;
constexpr int kVulkanSortStageBitonic = 1;
constexpr int kVulkanSortStageOddEven = 2;
// Push-constant word of a bitonic pass: bits [0, 8) log2(n), bit 8 reverse.
// Must match LegacySortToSpirv's decoding in VulkanOpLowerings.cpp.
constexpr uint32_t kVulkanSortReverseShift = 8;

// Bytes one element occupies in the oesTad workgroup cache. The lowering
// caches the compare representation (f16/bf16 widened to f32, BOOL and
// 8/16-bit integers extended to i32), so only 64-bit types take 8 bytes.
int64_t vulkanSortCacheBytes(const std::string& elementType) {
  return (elementType == "f64" || elementType == "i64") ? 8 : 4;
}
}  // namespace

bool VulkanSegmentRecorder::recordLegacySortStages(const NativeSlot& slot,
                                                   NDArray** inputs, int numIn,
                                                   NDArray** outputs, int numOut) {
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = "legacy sort: " + cause;
    return false;
  };
  if (handle_ == nullptr) return fail("no replay handle");
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  if (caps == nullptr) return fail("no device capabilities on the replay handle");
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return fail("no catalog emitter bound to the slot");
  VulkanLegacySortLayout layout;
  std::string reason;
  if (!vulkanLegacySortLayout(*emitter, slot, inputs, numIn, outputs, numOut,
                              *caps, layout, reason)) {
    return fail(reason);
  }
  const int arity = layout.pair ? 2 : 1;
  const sd::LongType opHash = slot.ident.opHash;
  const std::string hashText = std::to_string(static_cast<long long>(opHash));

  // Wiring tags, exactly recordOp()'s convention.
  auto inputTags = [&](int i, int& external, int& internal) {
    external = -1;
    internal = -1;
    if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0) {
        external = -(source + 1);
      } else {
        internal = source;
      }
    }
  };

  // Inputs first (readBeforeWrite), then outputs (writtenBySegment); an
  // in-place output interns to its input's binding.
  bindings_.reserve(bindings_.size() + static_cast<size_t>(2 * arity));
  OperandBinding* inputBindings[2] = {nullptr, nullptr};
  OperandBinding* outputBindings[2] = {nullptr, nullptr};
  for (int i = 0; i < arity; ++i) {
    int external = -1;
    int internal = -1;
    inputTags(i, external, internal);
    inputBindings[i] = bindSamplerArray(inputs[i], false, external, internal);
    if (inputBindings[i] == nullptr) {
      return fail("binding input " + std::to_string(i) + " failed: " +
                  lastRecordFailureReason_);
    }
  }
  for (int i = 0; i < arity; ++i) {
    outputBindings[i] = bindSamplerArray(outputs[i], true, -1, -1);
    if (outputBindings[i] == nullptr) {
      return fail("binding output " + std::to_string(i) + " failed: " +
                  lastRecordFailureReason_);
    }
  }

  // Every operand is addressed through the same (possibly reordered) view:
  // rows over the leading layout.rowRank dimensions, one row's elements in C
  // order over the rest. A rank-0 array is one unit dimension.
  auto sortView = [&](NDArray* array, const std::string& elementType,
                      OperandBinding* binding) {
    SamplerStageOperand operand = realOperand(array, elementType, binding);
    if (array->rankOf() == 0) {
      operand.viewShape = {1};
      operand.viewStrides = {1};
    } else if (!layout.order.empty()) {
      const sd::LongType* strides = shape::stride(array->shapeInfo());
      for (int d : layout.order) {
        operand.viewShape.push_back(array->sizeAt(d));
        operand.viewStrides.push_back(strides[d]);
      }
    }
    return operand;
  };

  const uint32_t limitX = caps->maxComputeWorkGroupCount[0];
  auto gridFor = [&](int64_t workgroups) {
    int64_t grid = std::min<int64_t>(workgroups, kVulkanSortMaxGrid);
    if (limitX != 0) grid = std::min<int64_t>(grid, static_cast<int64_t>(limitX));
    return std::max<int64_t>(grid, 1);
  };
  // CUDA blockDim of the sort kernels, clamped to this device.
  const int64_t workgroupSize = vulkanWorkgroupSize(*caps, 256);
  auto workgroupsFor = [&](int64_t workItems) {
    return (workItems + workgroupSize - 1) / workgroupSize;
  };
  const std::string& keyElement = layout.elementTypes[layout.keyIndex];
  int dispatches = 0;

  // ── Stage 0: copy input -> output where the output is a distinct buffer ──
  for (int o = 0; o < arity; ++o) {
    if (!layout.copyNeeded[o]) continue;
    const int64_t total = outputs[o]->lengthOf();
    const int64_t grid = gridFor(workgroupsFor(total));
    const std::string attrs =
        ", nd4j.legacy_sort = true, nd4j.sort_stage = " +
        std::to_string(kVulkanSortStageCopy) + " : i32, nd4j.sort_total = " +
        std::to_string(total) + " : i64, nd4j.sort_grid = " +
        std::to_string(grid) + " : i64, nd4j.workgroup_size = " +
        std::to_string(workgroupSize) + " : i64";
    const std::string mlir = emitStageCarrierModule(
        opHash, layout.elementTypes[o], attrs,
        {sortView(inputs[o], layout.elementTypes[o], inputBindings[o])},
        {sortView(outputs[o], layout.elementTypes[o], outputBindings[o])});
    if (!recordCarrierStageDispatch(
            "legacy sort copy stage (operand " + std::to_string(o) + ")",
            "sort:copy" + std::to_string(o) + ":" + hashText, mlir,
            static_cast<uint32_t>(grid), 1u,
            {inputBindings[o], outputBindings[o]})) {
      return false;
    }
    ++dispatches;
  }

  // ── Sort stage operands: ins(params) outs(keys [, values]) ────────────────
  OperandBinding* params = allocateRuntimeParamsBinding(
      VulkanLoweringContract::SORT, &slot,
      static_cast<int>(outputs[layout.keyIndex]->dataType()));
  if (params == nullptr) {
    return fail("runtime-params binding failed: " + lastRecordFailureReason_);
  }
  const int keyIndex = layout.keyIndex;
  const int companionIndex = 1 - keyIndex;
  std::vector<SamplerStageOperand> sortOuts;
  sortOuts.push_back(
      sortView(outputs[keyIndex], keyElement, outputBindings[keyIndex]));
  std::vector<OperandBinding*> operands;
  operands.reserve(3);
  operands.push_back(params);
  operands.push_back(outputBindings[keyIndex]);
  if (layout.pair) {
    sortOuts.push_back(sortView(outputs[companionIndex],
                                layout.elementTypes[companionIndex],
                                outputBindings[companionIndex]));
    operands.push_back(outputBindings[companionIndex]);
  }
  const std::vector<SamplerStageOperand> sortIns = {
      scratchOperand({1}, "i32", params)};
  std::ostringstream common;
  common << ", nd4j.legacy_sort = true, nd4j.sort_row_rank = "
         << layout.rowRank << " : i64, nd4j.sort_rows = " << layout.rows
         << " : i64, nd4j.sort_len = " << layout.length
         << " : i64, nd4j.workgroup_size = " << workgroupSize
         << " : i64, nd4j.sort_key_unsigned = "
         << (layout.unsignedTypes[keyIndex] ? "true" : "false");

  int64_t grid = 0;
  bool cached = false;
  if (layout.tad) {
    // ── Stage 2: CUDA oesTad, one dispatch ──────────────────────────────────
    int64_t cacheBytes = layout.length * vulkanSortCacheBytes(keyElement);
    if (layout.pair) {
      cacheBytes += layout.length *
                    vulkanSortCacheBytes(layout.elementTypes[companionIndex]);
    }
    cached = caps->maxComputeSharedMemorySize != 0 &&
             cacheBytes <= static_cast<int64_t>(caps->maxComputeSharedMemorySize);
    grid = gridFor(layout.rows);
    std::ostringstream attrs;
    attrs << ", nd4j.sort_stage = " << kVulkanSortStageOddEven
          << " : i32" << common.str() << ", nd4j.sort_grid = " << grid
          << " : i64, nd4j.sort_cached = " << (cached ? "true" : "false");
    const std::string mlir =
        emitStageCarrierModule(opHash, keyElement, attrs.str(), sortIns, sortOuts);
    if (!recordCarrierStageDispatch("legacy sort odd-even TAD stage",
                                    "sort:oes:" + hashText, mlir,
                                    static_cast<uint32_t>(grid), 1u, operands)) {
      return false;
    }
    ++dispatches;
  } else {
    // ── Stage 1: CUDA bitonicArbitraryStep, one dispatch per (n, reverse) ──
    // A pass touches at most padded/2 pairs (ceil(length / n) windows of n/2).
    grid = gridFor(workgroupsFor(layout.padded / 2));
    std::ostringstream attrs;
    attrs << ", nd4j.sort_stage = " << kVulkanSortStageBitonic << " : i32"
          << common.str() << ", nd4j.sort_padded = " << layout.padded
          << " : i64, nd4j.sort_grid = " << grid << " : i64";
    const std::string mlir = emitStageCarrierModule(
        opHash, keyElement, attrs.str(), sortIns, sortOuts,
        /*pushConstant=*/true);
    const std::string pipelineKey = "sort:bitonic:" + hashText;
    int64_t pass = 0;
    for (int log2Window = 1; log2Window <= layout.log2Padded; ++log2Window) {
      uint32_t reverse = 0;
      for (int log2N = log2Window; log2N >= 1; --log2N) {
        const uint32_t word = static_cast<uint32_t>(log2N) |
                              (reverse << kVulkanSortReverseShift);
        if (!recordCarrierStageDispatch(
                "legacy sort bitonic pass " + std::to_string(pass) + "/" +
                    std::to_string(layout.passes),
                pipelineKey, mlir, static_cast<uint32_t>(grid), 1u, operands,
                {word})) {
          return false;
        }
        reverse = 1;
        ++pass;
        ++dispatches;
      }
    }
  }
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: legacy sort op=%s %s rows=%lld len=%lld "
           "workgroup=%lld grid=%lld cached=%d dispatches=%d",
           slot.ident.opName.c_str(), layout.tad ? "oesTad" : "bitonic",
           static_cast<long long>(layout.rows),
           static_cast<long long>(layout.length),
           static_cast<long long>(workgroupSize), static_cast<long long>(grid),
           cached ? 1 : 0, dispatches);
  return true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  BEGIN general op stages (VulkanLoweringContract::GENERAL_STAGES)
//  Where, where_np, pad, mirror_pad, fill, sequence_mask, in_top_k,
//  toggle_bits, unique, unique_with_counts, listdiff, scatter_nd,
//  scatter_nd_add, scatter_nd_sub, scatter_nd_update, layer_norm_bp,
//  tensormmul, xw_plus_b, linear_copy, legacy_shuffle.
//
//  Each op is planned once (VulkanGeneralPlanner) as the CUDA helper's kernel
//  sequence of GeneralOpToSpirv carrier stages (VulkanOpLowerings.cpp). The
//  plan is both the admission contract (vulkanGeneralOpAdmitted) and what
//  recordGeneralOpStages records, so the two never disagree about a view, a
//  scratch buffer or a launch geometry. Views ride on the carrier's static
//  strided memref types: a broadcast is a zero stride, a TAD mask is a stride
//  on dimension 0 only, permutes and no-copy reshapes are re-described
//  strides. Anything a view cannot express (an unmergeable reshape, an
//  integer GEMM operand) is packed by a COPY stage into op-owned scratch, as
//  the CUDA helpers' permute/reshape/cast copies do.
// ═════════════════════════════════════════════════════════════════════════════

bool VulkanSegmentRecorder::allOutputsEmpty(NDArray** outputs, int numOut) {
  if (outputs == nullptr || numOut <= 0) return false;
  for (int o = 0; o < numOut; ++o) {
    if (outputs[o] == nullptr || outputs[o]->lengthOf() != 0) return false;
  }
  return true;
}

namespace {

// Stage kinds and modes; keep in sync with kGeneralStage* / kGeneralCompact*
// / kGeneralPad* in VulkanOpLowerings.cpp (GeneralOpToSpirv).
constexpr int kVulkanGeneralStageCopy = 0;
constexpr int kVulkanGeneralStageFill = 1;
constexpr int kVulkanGeneralStageSelect = 2;
constexpr int kVulkanGeneralStagePad = 3;
constexpr int kVulkanGeneralStageSequenceMask = 4;
constexpr int kVulkanGeneralStageInTopK = 5;
constexpr int kVulkanGeneralStageCompact = 6;
constexpr int kVulkanGeneralStageUniqueIndices = 7;
// scatter_nd family (CUDA scatter.cu scatterND): grouping keys, one bitonic
// pass per push-constant word, then the ordered per-target fold.
constexpr int kVulkanGeneralStageScatterKey = 8;
constexpr int kVulkanGeneralStageScatterFold = 9;
constexpr int kVulkanGeneralStageLnStats = 10;
constexpr int kVulkanGeneralStageLnChannel = 11;
constexpr int kVulkanGeneralStageLnDx = 12;
constexpr int kVulkanGeneralStageBiasAdd = 13;
constexpr int kVulkanGeneralStageGemm = 14;
// legacy_shuffle (CUDA shuffleKernel.cu packShuffleSlots / unpackShuffleSlots).
constexpr int kVulkanGeneralStageSlotGather = 15;
constexpr int kVulkanGeneralStageSlotScatter = 16;
constexpr int kVulkanGeneralStageScatterSort = 17;
// Scatter family, continued: shared-memory bitonic steps (LOCAL), the
// single-dispatch small form (FUSED), the checkIndices count (STATUS) and
// scatter_update's TAD rows (TAD).
constexpr int kVulkanGeneralStageScatterLocal = 18;
constexpr int kVulkanGeneralStageScatterFused = 19;
constexpr int kVulkanGeneralStageScatterStatus = 20;
constexpr int kVulkanGeneralStageScatterTad = 21;
// reduce_norm1_bp: gradI = sign(x) * broadcast(gradO).
constexpr int kVulkanGeneralStageSignMul = 22;
// distillation_kl_loss(_grad): per-row temperature log-softmax statistics
// (ROWS), then the batch-mean loss (LOSS) or the elementwise grads (GRAD).
constexpr int kVulkanGeneralStageKdRows = 23;
constexpr int kVulkanGeneralStageKdLoss = 24;
constexpr int kVulkanGeneralStageKdGrad = 25;
// dot_product_attention_v2_bp (FlashAttentionHelper::backward): per (b, h, q)
// row the masked softmax P, the dropout-scaled dP and dLogits = P * (dP -
// rowsum(dP * P)) (ROWS), then dQ = dS K (DQ), dK = dS^T Q and dV = Pd^T eps
// summed over the GQA group (DKV, one dispatch per gradient), and the
// broadcast-reduced dBias (DBIAS). Ids 26-29 are claimed by GENERAL_DOT_PRODUCT_ATTENTION_V2_BP; new stages
// start at 30.
constexpr int kVulkanGeneralStageDpa2Rows = 26;
constexpr int kVulkanGeneralStageDpa2Dq = 27;
constexpr int kVulkanGeneralStageDpa2Dkv = 28;
constexpr int kVulkanGeneralStageDpa2Dbias = 29;
constexpr int kVulkanGeneralStageReduceBpCheck = 30;
constexpr int kVulkanGeneralStageReduceBp = 31;
constexpr int kVulkanGeneralStagePolygammaCheck = 32;
constexpr int kVulkanGeneralStagePolygamma = 33;
constexpr int kVulkanGeneralStageMatrixBandPart = 34;
// Values per row of the distillation ROWS statistics scratch.
constexpr int64_t kVulkanGeneralKdStats = 8;

// nd4j.scatter_mode of the scatter fold stages: the scatter_nd accumulation
// (Add / Subtract), last row wins (Assign), and the per-row pairwise chains of
// the non-ND scatter ops and scatter_update (Apply*).
constexpr int kVulkanGeneralScatterAdd = 0;
constexpr int kVulkanGeneralScatterSubtract = 1;
constexpr int kVulkanGeneralScatterAssign = 2;
constexpr int kVulkanGeneralScatterApplyAdd = 3;
constexpr int kVulkanGeneralScatterApplySub = 4;
constexpr int kVulkanGeneralScatterApplyMul = 5;
constexpr int kVulkanGeneralScatterApplyDiv = 6;
constexpr int kVulkanGeneralScatterApplyRSub = 7;
constexpr int kVulkanGeneralScatterApplyRDiv = 8;
constexpr int kVulkanGeneralScatterApplyMax = 9;
constexpr int kVulkanGeneralScatterApplyMin = 10;
// nd4j.scatter_seed of the FUSED stage.
constexpr int kVulkanGeneralScatterSeedInPlace = 0;
constexpr int kVulkanGeneralScatterSeedInput = 1;
constexpr int kVulkanGeneralScatterSeedZero = 2;
// Scatter sort pass word: bits [0, 8) log2(k), bits [8, 16) log2(j), bit 16
// = the flip step of size k.
constexpr uint32_t kVulkanGeneralScatterSortJShift = 8;
constexpr uint32_t kVulkanGeneralScatterSortFlipBit = uint32_t{1} << 16;
// Bytes of workgroup memory per sorted (target, row) pair of LOCAL / FUSED.
constexpr int64_t kVulkanGeneralScatterPairBytes = 8;
// scatter_update entries per TAD stage: each entry is one statically
// unrolled load/apply in the shader, so long IArg lists split into stages
// (consecutive stages keep the per-target row order).
constexpr size_t kVulkanGeneralScatterTadEntries = 256;

constexpr int kVulkanGeneralCompactWhereCoords = 0;
constexpr int kVulkanGeneralCompactWhereNpDims = 1;
constexpr int kVulkanGeneralCompactWhereNpSelect = 2;
constexpr int kVulkanGeneralCompactUnique = 3;
constexpr int kVulkanGeneralCompactListDiff = 4;

constexpr int64_t kVulkanGeneralPadConstant = 0;
constexpr int64_t kVulkanGeneralPadMirror = 3;

// CUDA's conventional 1-D grid cap; the device's own limit narrows it.
// Every stage strides over its work, so clamping never drops items.
constexpr int64_t kVulkanGeneralMaxGrid = 65535;
// GeneralOpToSpirv rejects any operand view of 2^31 or more elements.
constexpr int64_t kVulkanGeneralElementLimit = int64_t{1} << 31;

enum class VulkanGeneralSource { kInput, kOutput, kScratch, kPlaceholder };

// One carrier operand: which buffer it binds, its storage ABI and the static
// view (shape, element strides, base-offset delta) the stage addresses.
struct VulkanGeneralOperand {
  VulkanGeneralSource source = VulkanGeneralSource::kInput;
  int index = 0;
  std::string elementType;
  bool isUnsigned = false;
  bool isBool = false;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  int64_t offsetDelta = 0;
};

struct VulkanGeneralStage {
  int stage = 0;
  std::string label;
  // Complete leading-comma header attributes once the stage is added.
  std::string attrs;
  std::string acc;
  std::vector<VulkanGeneralOperand> ins;
  std::vector<VulkanGeneralOperand> outs;
  uint32_t gx = 1;
  uint32_t gy = 1;
  // Non-empty: the carrier takes an i32 push constant and is dispatched once
  // per word, in order, all sharing one pipeline (the scatter sort passes).
  std::vector<uint32_t> pushWords;
};

// A device status word an op leaves in one of its scratch buffers (an i32
// count: 0 = success). The recorder reads it back after the op runs (eager)
// and after every replay (VulkanSegmentRecorder::checkReplayStatus) and fails
// with prefix + count + suffix when it is non-zero: CUDA's host readback of
// helpers::checkIndices, kept as the op's own error.
struct VulkanGeneralStatusCheck {
  int scratchIndex = -1;
  std::string prefix;
  std::string suffix;
  int elementBytes = 4;
};

struct VulkanGeneralPlan {
  bool noOp = false;
  bool usesPlaceholder = false;
  std::vector<int64_t> scratchBytes;
  std::vector<VulkanGeneralStage> stages;
  std::vector<VulkanGeneralStatusCheck> statusChecks;
};

int64_t vulkanGeneralElementBytes(const std::string& type) {
  if (type == "i8") return 1;
  if (type == "i16" || type == "f16" || type == "bf16") return 2;
  if (type == "i32" || type == "f32") return 4;
  if (type == "i64" || type == "f64") return 8;
  return 0;
}

bool vulkanGeneralIsFloat(const std::string& type) {
  return type == "bf16" || (!type.empty() && type[0] == 'f');
}

int64_t vulkanGeneralCount(const std::vector<int64_t>& shape) {
  int64_t count = 1;
  for (int64_t extent : shape) count *= extent;
  return count;
}

std::vector<int64_t> vulkanGeneralContiguousStrides(
    const std::vector<int64_t>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) {
    strides[static_cast<size_t>(d)] =
        strides[static_cast<size_t>(d) + 1] * shape[static_cast<size_t>(d) + 1];
  }
  return strides;
}

// An f64 FloatAttr literal (hexadecimal bit pattern for inf/NaN, which the
// decimal form cannot spell).
std::string vulkanGeneralF64Literal(double value) {
  if (std::isfinite(value)) return mlirFloatLiteral(value) + " : f64";
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  std::ostringstream hex;
  hex << "0x" << std::hex << std::uppercase << std::setw(16)
      << std::setfill('0') << bits << " : f64";
  return hex.str();
}

// `value` wrapped to the storage width and sign-extended, so the lowering's
// IntegerAttr of that width holds exactly the stored bit pattern.
int64_t vulkanGeneralWrapInteger(int64_t value, const std::string& type) {
  const int64_t bits = vulkanGeneralElementBytes(type) * 8;
  if (bits <= 0 || bits >= 64) return value;
  const uint64_t mask = (uint64_t{1} << bits) - 1;
  uint64_t raw = static_cast<uint64_t>(value) & mask;
  if ((raw & (uint64_t{1} << (bits - 1))) != 0) raw |= ~mask;
  return static_cast<int64_t>(raw);
}

// Merge `dims` (outermost first) of a view into one extent/stride pair when
// they walk a single arithmetic progression (unit dimensions ignored): the
// no-copy condition of NDArray::reshape. No dimensions = one unit element.
bool vulkanGeneralMergeDims(const VulkanGeneralOperand& view,
                            const std::vector<int>& dims, int64_t& extent,
                            int64_t& stride) {
  extent = 1;
  stride = 1;
  bool seen = false;
  int64_t innerExtent = 1;
  int64_t innerStride = 1;
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (*it < 0 || static_cast<size_t>(*it) >= view.shape.size()) return false;
    const size_t d = static_cast<size_t>(*it);
    const int64_t e = view.shape[d];
    if (e == 1) continue;
    const int64_t s = view.strides[d];
    if (!seen) {
      seen = true;
      stride = s;
    } else if (s != innerStride * innerExtent) {
      return false;
    }
    innerStride = s;
    innerExtent = e;
    extent *= e;
  }
  return true;
}

bool vulkanGeneralFlatten(VulkanGeneralOperand& view) {
  std::vector<int> dims;
  for (size_t d = 0; d < view.shape.size(); ++d) dims.push_back(static_cast<int>(d));
  int64_t extent = 1;
  int64_t stride = 1;
  if (!vulkanGeneralMergeDims(view, dims, extent, stride)) return false;
  view.shape = {extent};
  view.strides = {stride};
  return true;
}

// `view` with its dimensions taken in `order` (no dimensions: one element).
VulkanGeneralOperand vulkanGeneralPermuted(const VulkanGeneralOperand& view,
                                           const std::vector<int>& order) {
  VulkanGeneralOperand result = view;
  result.shape.clear();
  result.strides.clear();
  for (int d : order) {
    result.shape.push_back(view.shape[static_cast<size_t>(d)]);
    result.strides.push_back(view.strides[static_cast<size_t>(d)]);
  }
  if (result.shape.empty()) {
    result.shape = {1};
    result.strides = {1};
  }
  return result;
}

// NumPy right-aligned broadcast of `view` onto `target` (zero stride along
// every broadcast dimension; leading unit dimensions may be dropped).
bool vulkanGeneralBroadcastTo(VulkanGeneralOperand& view,
                              const std::vector<int64_t>& target) {
  const size_t rank = view.shape.size();
  const size_t targetRank = target.size();
  std::vector<int64_t> strides(targetRank, 0);
  for (size_t k = 0; k < std::max(rank, targetRank); ++k) {
    const int64_t extent = k < rank ? view.shape[rank - 1 - k] : 1;
    if (k >= targetRank) {
      if (extent != 1) return false;
      continue;
    }
    const size_t td = targetRank - 1 - k;
    if (extent == target[td]) {
      strides[td] = extent == 1 ? 0 : view.strides[rank - 1 - k];
    } else if (extent == 1) {
      strides[td] = 0;
    } else {
      return false;
    }
  }
  view.shape = target;
  view.strides = strides;
  return true;
}

void vulkanGeneralTranspose(VulkanGeneralOperand& view) {
  std::swap(view.shape[0], view.shape[1]);
  std::swap(view.strides[0], view.strides[1]);
}

// Plans one GENERAL_STAGES op. Every build*() mirrors the generic/CPU op's
// semantics and the CUDA helper's kernel sequence named in its comment.
class VulkanGeneralPlanner {
 public:
  VulkanGeneralPlanner(const VulkanKernelEmitterInfo& emitter,
                       const NativeSlot& slot, NDArray** inputs, int numIn,
                       NDArray** outputs, int numOut,
                       const VulkanDeviceCaps& caps)
      : emitter_(emitter),
        slot_(slot),
        inputs_(inputs),
        numIn_(numIn),
        outputs_(outputs),
        numOut_(numOut),
        caps_(caps) {}

  VulkanGeneralPlan plan;
  std::string reason;

  bool build() {
    if (inputs_ == nullptr || outputs_ == nullptr || numIn_ < 1 || numOut_ < 1) {
      return fail("needs at least one input and one output");
    }
    for (int i = 0; i < numIn_; ++i) {
      if (inputs_[i] == nullptr) return fail("input " + std::to_string(i) + " is null");
    }
    for (int o = 0; o < numOut_; ++o) {
      if (outputs_[o] == nullptr) return fail("output " + std::to_string(o) + " is null");
    }
    switch (emitter_.recipe) {
      case VulkanKernelRecipe::GENERAL_WHERE: return buildWhere();
      case VulkanKernelRecipe::GENERAL_WHERE_NP: return buildWhereNp();
      case VulkanKernelRecipe::GENERAL_PAD: return buildPad(false);
      case VulkanKernelRecipe::GENERAL_MIRROR_PAD: return buildPad(true);
      case VulkanKernelRecipe::GENERAL_FILL: return buildFill();
      case VulkanKernelRecipe::GENERAL_SEQUENCE_MASK: return buildSequenceMask();
      case VulkanKernelRecipe::GENERAL_IN_TOP_K: return buildInTopK();
      case VulkanKernelRecipe::GENERAL_TOGGLE_BITS: return buildToggleBits();
      case VulkanKernelRecipe::GENERAL_SCATTER_ND:
        return buildScatterNd(kVulkanGeneralScatterAdd, /*zeroBase=*/true, "SCATTER_ND");
      case VulkanKernelRecipe::SCATTER_ND_ADD:
        return buildScatterNd(kVulkanGeneralScatterAdd, /*zeroBase=*/false, "SCATTER_ND_ADD");
      case VulkanKernelRecipe::SCATTER_ND_SUB:
        return buildScatterNd(kVulkanGeneralScatterSubtract, /*zeroBase=*/false,
                              "SCATTER_ND_SUB");
      case VulkanKernelRecipe::GENERAL_SCATTER_ND_UPDATE:
        return buildScatterNd(kVulkanGeneralScatterAssign, /*zeroBase=*/false,
                              "SCATTER_ND_UPDATE");
      case VulkanKernelRecipe::GENERAL_SCATTER_ADD:
        return buildScatter(kVulkanGeneralScatterApplyAdd, "SCATTER_ADD");
      case VulkanKernelRecipe::GENERAL_SCATTER_SUB:
        return buildScatter(kVulkanGeneralScatterApplySub, "SCATTER_SUB");
      case VulkanKernelRecipe::GENERAL_SCATTER_MUL:
        return buildScatter(kVulkanGeneralScatterApplyMul, "SCATTER_MUL");
      case VulkanKernelRecipe::GENERAL_SCATTER_DIV:
        return buildScatter(kVulkanGeneralScatterApplyDiv, "SCATTER_DIV");
      case VulkanKernelRecipe::GENERAL_SCATTER_MAX:
        return buildScatter(kVulkanGeneralScatterApplyMax, "SCATTER_MAX");
      case VulkanKernelRecipe::GENERAL_SCATTER_MIN:
        return buildScatter(kVulkanGeneralScatterApplyMin, "SCATTER_MIN");
      case VulkanKernelRecipe::GENERAL_SCATTER_UPD:
        return buildScatter(kVulkanGeneralScatterAssign, "SCATTER_UPD");
      case VulkanKernelRecipe::GENERAL_SCATTER_UPDATE: return buildScatterUpdate();
      case VulkanKernelRecipe::GENERAL_LAYER_NORM_BP: return buildLayerNormBp();
      case VulkanKernelRecipe::GENERAL_UNIQUE:
      case VulkanKernelRecipe::GENERAL_UNIQUE_WITH_COUNTS: return buildUnique();
      case VulkanKernelRecipe::GENERAL_LISTDIFF: return buildListDiff();
      case VulkanKernelRecipe::GENERAL_TENSORMMUL: return buildTensorMmul();
      case VulkanKernelRecipe::GENERAL_XW_PLUS_B: return buildXwPlusB();
      case VulkanKernelRecipe::GENERAL_LINEAR_COPY: return buildLinearCopy();
      case VulkanKernelRecipe::GENERAL_SHUFFLE: return buildShuffle();
      case VulkanKernelRecipe::GENERAL_REDUCE_NORM1_BP: return buildReduceNorm1Bp();
      case VulkanKernelRecipe::GENERAL_REDUCE_SUM_BP: return buildReduceBp(false);
      case VulkanKernelRecipe::GENERAL_REDUCE_MEAN_BP: return buildReduceBp(true);
      case VulkanKernelRecipe::GENERAL_POLYGAMMA: return buildPolygamma();
      case VulkanKernelRecipe::MATRIX_BAND_PART: return buildMatrixBandPart();
      case VulkanKernelRecipe::GENERAL_DISTILLATION_KL_LOSS: return buildDistillation(false);
      case VulkanKernelRecipe::GENERAL_DISTILLATION_KL_LOSS_GRAD:
        return buildDistillation(true);
      case VulkanKernelRecipe::GENERAL_DOT_PRODUCT_ATTENTION_V2_BP:
        return buildDotProductAttentionV2Bp();
      default:
        return fail("recipe is not a general-stage recipe");
    }
  }

 private:
  // kMovementGridStride: the movement-lowering convention (gather / pull /
  // tile carriers) - workgroup vulkanRowWorkgroupSize, grid
  // vulkanRowSchedule(work, 1, W).gridX - for stages that only move data.
  enum class Launch { kGridStride, kPerWorkgroup, kSingle, kMovementGridStride };

  const VulkanKernelEmitterInfo& emitter_;
  const NativeSlot& slot_;
  NDArray** inputs_;
  int numIn_;
  NDArray** outputs_;
  int numOut_;
  const VulkanDeviceCaps& caps_;

  bool fail(const std::string& cause) {
    if (reason.empty()) reason = cause;
    return false;
  }

  NDArray* in(int i) const { return i >= 0 && i < numIn_ ? inputs_[i] : nullptr; }
  NDArray* out(int o) const { return o >= 0 && o < numOut_ ? outputs_[o] : nullptr; }

  int iArgCount() const {
    return slot_.args.iArgs != nullptr ? slot_.args.numIArgs : 0;
  }
  int64_t iArg(int64_t i, int64_t fallback) const {
    return i >= 0 && i < iArgCount() ? static_cast<int64_t>(slot_.args.iArgs[i])
                                     : fallback;
  }
  int tArgCount() const {
    return slot_.args.tArgs != nullptr ? slot_.args.numTArgs : 0;
  }
  double tArg(int i, double fallback) const {
    return i >= 0 && i < tArgCount() ? slot_.args.tArgs[i] : fallback;
  }
  bool bArg(int i, bool fallback) const {
    return slot_.args.bArgs != nullptr && i >= 0 && i < slot_.args.numBArgs
               ? slot_.args.bArgs[i]
               : fallback;
  }

  int64_t gridLimit() const {
    int64_t limit = kVulkanGeneralMaxGrid;
    if (caps_.maxComputeWorkGroupCount[0] != 0) {
      limit = std::min<int64_t>(
          limit, static_cast<int64_t>(caps_.maxComputeWorkGroupCount[0]));
    }
    return std::max<int64_t>(limit, 1);
  }

  // Storage ABI of a payload (selectMlirScalarTypes): every dtype the device
  // has storage for, bf16 included. FLOAT8 bytes need the cast's float8 codec
  // to mean anything as values; linear_copy moves them raw (buildLinearCopy).
  bool typeOf(NDArray* array, VulkanGeneralOperand& operand,
              const std::string& what) {
    const sd::DataType dtype = array->dataType();
    if (dtype == sd::DataType::FLOAT8 || dtype == sd::DataType::FLOAT8_E5M2) {
      return fail(what + " is a FLOAT8 payload; only cast and linear_copy move "
                         "float8 bytes (" + describeOperand(array) + ")");
    }
    std::string storage;
    std::string accumulator;
    bool isUnsigned = false;
    if (!selectMlirScalarTypes(dtype, caps_, storage, accumulator, isUnsigned)) {
      return fail(what + " has no Vulkan storage ABI on this device (" +
                  describeOperand(array) + ")");
    }
    operand.elementType = storage;
    operand.isUnsigned = isUnsigned;
    operand.isBool = DataTypeUtils::isB(dtype);
    return true;
  }

  bool checkSpan(const VulkanGeneralOperand& operand, const std::string& what) {
    if (operand.shape.empty() || operand.shape.size() != operand.strides.size()) {
      return fail(what + ": malformed view");
    }
    int64_t count = 1;
    for (int64_t extent : operand.shape) {
      if (extent < 1) return fail(what + ": view has an empty extent");
      count *= extent;
      if (count >= kVulkanGeneralElementLimit) {
        return fail(what + ": view has 2^31 or more elements");
      }
    }
    return true;
  }

  // The operand's own NDArray view (rank 0 = one unit dimension).
  bool view(bool isOutput, int index, VulkanGeneralOperand& operand,
            const std::string& what) {
    NDArray* array = isOutput ? out(index) : in(index);
    if (array == nullptr) return fail(what + " is missing");
    if (array->lengthOf() == 0) {
      return fail(what + " is empty (" + describeOperand(array) + ")");
    }
    operand = VulkanGeneralOperand{};
    operand.source = isOutput ? VulkanGeneralSource::kOutput : VulkanGeneralSource::kInput;
    operand.index = index;
    if (!typeOf(array, operand, what)) return false;
    const int rank = array->rankOf();
    if (rank == 0) {
      operand.shape = {1};
      operand.strides = {1};
    } else {
      const sd::LongType* strides = shape::stride(array->shapeInfo());
      for (int d = 0; d < rank; ++d) {
        operand.shape.push_back(static_cast<int64_t>(array->sizeAt(d)));
        operand.strides.push_back(static_cast<int64_t>(strides[d]));
      }
    }
    return checkSpan(operand, what);
  }
  bool input(int i, VulkanGeneralOperand& operand, const std::string& what) {
    return view(false, i, operand, what);
  }
  bool output(int o, VulkanGeneralOperand& operand, const std::string& what) {
    return view(true, o, operand, what);
  }

  // Op-owned contiguous scratch (word-padded, never smaller than 4 bytes).
  VulkanGeneralOperand scratch(const std::vector<int64_t>& shape,
                               const std::string& type) {
    VulkanGeneralOperand operand;
    operand.source = VulkanGeneralSource::kScratch;
    operand.index = static_cast<int>(plan.scratchBytes.size());
    operand.elementType = type;
    operand.shape = shape;
    operand.strides = vulkanGeneralContiguousStrides(shape);
    const int64_t bytes = std::max<int64_t>(
        vulkanGeneralCount(shape) * vulkanGeneralElementBytes(type), 4);
    plan.scratchBytes.push_back((bytes + 15) / 16 * 16);
    return operand;
  }

  // The recorder's never-read placeholder (an operand slot a stage requires
  // but does not load: FILL's input, an empty listdiff keep list).
  VulkanGeneralOperand placeholder(const std::string& type) {
    VulkanGeneralOperand operand;
    operand.source = VulkanGeneralSource::kPlaceholder;
    operand.elementType = type;
    operand.shape = {1};
    operand.strides = {1};
    plan.usesPlaceholder = true;
    return operand;
  }

  static VulkanGeneralStage makeStage(int kind, std::string label,
                                      std::vector<VulkanGeneralOperand> ins,
                                      std::vector<VulkanGeneralOperand> outs,
                                      std::string attrs = std::string(),
                                      std::string acc = std::string()) {
    VulkanGeneralStage stage;
    stage.stage = kind;
    stage.label = std::move(label);
    stage.ins = std::move(ins);
    stage.outs = std::move(outs);
    stage.attrs = std::move(attrs);
    stage.acc = std::move(acc);
    return stage;
  }

  // Finish a non-GEMM stage: the workgroup size from the device limits
  // (vulkanWorkgroupSize, with the stage's workgroup memory per invocation),
  // the grid (ceil(items / W) for grid-stride stages, one workgroup per row
  // for workgroup-uniform stages, one for compaction) clamped to the device,
  // and the header GeneralOpToSpirv reads, including the per-operand
  // signedness/BOOL masks (bit i = operand i, ins then outs).
  // workgroupOverride > 0 replaces the size for a stage whose workgroup is
  // tied to its own shared-memory layout (the scatter LOCAL chunk sort: one
  // invocation per comparator of a chunk the device limits sized).
  bool addStage(VulkanGeneralStage stage, Launch launch, int64_t work,
                int64_t bytesPerInvocation, int64_t workgroupOverride = 0) {
    if (stage.ins.empty() || stage.outs.empty()) {
      return fail(stage.label + ": a stage needs inputs and outputs");
    }
    if (stage.ins.size() + stage.outs.size() > 63) {
      return fail(stage.label + ": too many operands for the signedness masks");
    }
    uint64_t unsignedMask = 0;
    uint64_t boolMask = 0;
    size_t bit = 0;
    for (const auto* list : {&stage.ins, &stage.outs}) {
      for (const VulkanGeneralOperand& operand : *list) {
        if (!checkSpan(operand, stage.label)) return false;
        if (operand.isUnsigned) unsignedMask |= uint64_t{1} << bit;
        if (operand.isBool) boolMask |= uint64_t{1} << bit;
        ++bit;
      }
    }
    const int64_t workgroup =
        workgroupOverride > 0 ? workgroupOverride
        : launch == Launch::kMovementGridStride
            ? vulkanRowWorkgroupSize(caps_)
            : vulkanWorkgroupSize(caps_, 256, bytesPerInvocation);
    int64_t grid = 1;
    if (launch == Launch::kGridStride) {
      grid = (std::max<int64_t>(work, 1) + workgroup - 1) / workgroup;
    } else if (launch == Launch::kPerWorkgroup) {
      grid = std::max<int64_t>(work, 1);
    } else if (launch == Launch::kMovementGridStride) {
      grid = vulkanRowSchedule(std::max<int64_t>(work, 1), 1, workgroup).gridX;
    }
    grid = std::max<int64_t>(1, std::min(grid, gridLimit()));
    std::ostringstream attrs;
    attrs << ", nd4j.general_op = true, nd4j.general_stage = " << stage.stage
          << " : i64, nd4j.general_grid = " << grid
          << " : i64, nd4j.workgroup_size = " << workgroup
          << " : i64, nd4j.general_unsigned_mask = "
          << static_cast<long long>(unsignedMask)
          << " : i64, nd4j.general_bool_mask = " << static_cast<long long>(boolMask)
          << " : i64" << stage.attrs;
    stage.attrs = attrs.str();
    if (stage.acc.empty()) stage.acc = "i32";
    stage.gx = static_cast<uint32_t>(grid);
    stage.gy = 1;
    plan.stages.push_back(std::move(stage));
    return true;
  }

  // `gate` (optional): a one-word i32 status the stage reads first; the stage
  // writes nothing unless the word is 0 (nd4j.status_gate -- the scatter
  // checkIndices contract: a rejected call leaves z untouched, decided on the
  // device inside the same submission, with no host round trip).
  bool addCopy(const VulkanGeneralOperand& src, const VulkanGeneralOperand& dst,
               const std::string& label, bool bitNot = false,
               const VulkanGeneralOperand* gate = nullptr) {
    if (vulkanGeneralCount(src.shape) != vulkanGeneralCount(dst.shape)) {
      return fail(label + ": source and destination element counts differ");
    }
    std::vector<VulkanGeneralOperand> ins{src};
    std::string attrs = bitNot ? ", nd4j.general_not = true" : "";
    if (gate != nullptr) {
      ins.push_back(*gate);
      attrs += ", nd4j.status_gate = true";
    }
    return addStage(makeStage(kVulkanGeneralStageCopy, label, std::move(ins), {dst},
                              std::move(attrs)),
                    Launch::kGridStride, vulkanGeneralCount(dst.shape), 0);
  }

  bool addFill(const VulkanGeneralOperand& dst, const std::string& valueAttr,
               const std::string& label, const VulkanGeneralOperand* gate = nullptr) {
    std::vector<VulkanGeneralOperand> ins{placeholder(dst.elementType)};
    std::string attrs = valueAttr;
    if (gate != nullptr) {
      ins.push_back(*gate);
      attrs += ", nd4j.status_gate = true";
    }
    return addStage(makeStage(kVulkanGeneralStageFill, label, std::move(ins), {dst},
                              std::move(attrs)),
                    Launch::kGridStride, vulkanGeneralCount(dst.shape), 0);
  }

  // nd4j.fill_f / nd4j.fill_i for a double value stored into `dst`
  // (NDArray::assign(double): BOOL = value != 0, integers truncate).
  static std::string fillFloatAttr(double value, const VulkanGeneralOperand& dst) {
    if (dst.isBool) {
      return std::string(", nd4j.fill_i = ") + (value != 0.0 ? "1" : "0") + " : i64";
    }
    if (vulkanGeneralIsFloat(dst.elementType)) {
      return ", nd4j.fill_f = " + vulkanGeneralF64Literal(value);
    }
    int64_t integer = 0;
    if (!std::isnan(value)) {
      if (value >= 9.2233720368547758e18) {
        integer = std::numeric_limits<int64_t>::max();
      } else if (value <= -9.2233720368547758e18) {
        integer = std::numeric_limits<int64_t>::min();
      } else {
        integer = static_cast<int64_t>(value);
      }
    }
    return ", nd4j.fill_i = " +
           std::to_string(vulkanGeneralWrapInteger(integer, dst.elementType)) + " : i64";
  }

  static std::string fillIntegerAttr(int64_t value, const VulkanGeneralOperand& dst) {
    if (dst.isBool) {
      return std::string(", nd4j.fill_i = ") + (value != 0 ? "1" : "0") + " : i64";
    }
    if (vulkanGeneralIsFloat(dst.elementType)) {
      return ", nd4j.fill_f = " + vulkanGeneralF64Literal(static_cast<double>(value));
    }
    return ", nd4j.fill_i = " +
           std::to_string(vulkanGeneralWrapInteger(value, dst.elementType)) + " : i64";
  }

  // `cond` as a z-shaped view selecting whole TADs along dimension 0 (the
  // _whereTad / where_np TAD-mask form): the flattened condition's stride on
  // dimension 0, zero elsewhere.
  bool tadMask(const VulkanGeneralOperand& cond, NDArray* condArray, NDArray* x,
               const VulkanGeneralOperand& z, bool requireRank1,
               VulkanGeneralOperand& mask) {
    if ((requireRank1 && condArray->rankOf() != 1) || x->rankOf() < 1 ||
        condArray->lengthOf() != x->sizeAt(0) || z.shape.empty() ||
        z.shape[0] != condArray->lengthOf()) {
      return false;
    }
    VulkanGeneralOperand flat = cond;
    if (!vulkanGeneralFlatten(flat)) return false;
    mask = flat;
    mask.shape = z.shape;
    mask.strides.assign(z.shape.size(), 0);
    mask.strides[0] = flat.strides[0];
    return true;
  }

  // ── Where (generic/boolean/where.cpp; cuda where helpers) ────────────────
  // 3 inputs: z = cond ? x : y with NumPy broadcasting (_whereElementWise),
  // else a rank-1 cond selecting TADs along dim 0 (_whereTad). 1 input: the
  // [numTrue, rank] coordinates of the true elements, in C order (_where's
  // flag + scan + scatter compaction).
  bool buildWhere() {
    if (numIn_ == 3) {
      VulkanGeneralOperand cond, x, y, z;
      if (!output(0, z, "Where z") || !input(0, cond, "Where condition") ||
          !input(1, x, "Where x") || !input(2, y, "Where y")) {
        return false;
      }
      if (!vulkanGeneralBroadcastTo(x, z.shape) || !vulkanGeneralBroadcastTo(y, z.shape)) {
        return fail("x and y do not broadcast to the output shape");
      }
      VulkanGeneralOperand mask = cond;
      if (!vulkanGeneralBroadcastTo(mask, z.shape) &&
          !tadMask(cond, in(0), in(1), z, /*requireRank1=*/true, mask)) {
        return fail("condition neither broadcasts to the output nor is a rank-1 "
                    "TAD mask over dimension 0");
      }
      return addStage(makeStage(kVulkanGeneralStageSelect, "Where select",
                                {mask, x, y}, {z}),
                      Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
    }
    if (numIn_ != 1) return fail("Where takes 1 or 3 inputs");
    VulkanGeneralOperand cond, z;
    if (!input(0, cond, "Where condition") || !output(0, z, "Where coordinates")) {
      return false;
    }
    if (z.shape.size() != 2) return fail("Where coordinates must be [numTrue, rank]");
    return addStage(makeStage(kVulkanGeneralStageCompact, "Where coordinates", {cond},
                              {z}, ", nd4j.compact_mode = " +
                                       std::to_string(kVulkanGeneralCompactWhereCoords) +
                                       " : i64"),
                    Launch::kSingle, 0, 4);
  }

  // ── where_np (generic/boolean/where_np.cpp) ──────────────────────────────
  // cond shaped like x: z = cond ? (scalar y ? y[0] : y[k-th true]) : x, the
  // k-th true taking y in C order (stable compaction, COMPACT mode 2). Else a
  // TAD mask over dim 0: z = cond ? x : y. 1 input: one INT64 vector of
  // coordinates per dimension (COMPACT mode 1).
  bool buildWhereNp() {
    if (numIn_ == 3) {
      NDArray* condArray = in(0);
      NDArray* xArray = in(1);
      NDArray* yArray = in(2);
      VulkanGeneralOperand cond, x, z;
      if (!output(0, z, "where_np z") || !input(0, cond, "where_np condition") ||
          !input(1, x, "where_np x")) {
        return false;
      }
      if (condArray->isSameShape(xArray)) {
        if (!xArray->isSameShape(out(0))) {
          return fail("per-element mask needs an output of the condition's shape");
        }
        // An empty y supplies no masked values: the placeholder (never read
        // unless a position is true, where the CPU op reports y too short).
        VulkanGeneralOperand y;
        bool yScalar = false;
        if (yArray->lengthOf() == 0) {
          y = placeholder(z.elementType);
        } else {
          if (!input(2, y, "where_np y")) return false;
          yScalar = yArray->isScalar();
        }
        std::string attrs = ", nd4j.compact_mode = " +
                            std::to_string(kVulkanGeneralCompactWhereNpSelect) + " : i64";
        if (yScalar) attrs += ", nd4j.compact_y_scalar = true";
        return addStage(makeStage(kVulkanGeneralStageCompact, "where_np select",
                                  {cond, x, y}, {z}, attrs),
                        Launch::kSingle, 0, 4);
      }
      VulkanGeneralOperand y, mask;
      if (!input(2, y, "where_np y")) return false;
      if (!tadMask(cond, condArray, xArray, z, /*requireRank1=*/false, mask)) {
        return fail("condition length must equal dimension 0 of x to act as a TAD mask");
      }
      if (!vulkanGeneralBroadcastTo(x, z.shape) || !vulkanGeneralBroadcastTo(y, z.shape)) {
        return fail("x and y must have the output's shape");
      }
      return addStage(makeStage(kVulkanGeneralStageSelect, "where_np TAD select",
                                {mask, x, y}, {z}),
                      Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
    }
    if (numIn_ != 1) return fail("where_np takes 1 or 3 inputs");
    NDArray* condArray = in(0);
    if (condArray->rankOf() == 0) {
      // where_np.cpp writes rank(cond) == 0 coordinate vectors.
      plan.noOp = true;
      return true;
    }
    VulkanGeneralOperand cond;
    if (!input(0, cond, "where_np condition")) return false;
    const int width = std::min(numOut_, condArray->rankOf());
    std::vector<VulkanGeneralOperand> outs;
    for (int o = 0; o < width; ++o) {
      VulkanGeneralOperand coords;
      if (!output(o, coords, "where_np coordinates " + std::to_string(o))) return false;
      if (!vulkanGeneralFlatten(coords)) {
        return fail("where_np coordinate outputs must be vectors");
      }
      outs.push_back(coords);
    }
    return addStage(makeStage(kVulkanGeneralStageCompact, "where_np coordinates", {cond},
                              outs, ", nd4j.compact_mode = " +
                                        std::to_string(kVulkanGeneralCompactWhereNpDims) +
                                        " : i64"),
                    Launch::kSingle, 0, 4);
  }

  // ── pad / mirror_pad (helpers/cuda/pad.cu padCuda / mirrorPad_) ──────────
  // Paddings are read on the device at run time (never baked), exactly as
  // the CUDA kernels read them. CONSTANT's value is input 2 (pad.cpp
  // INPUT_VARIABLE(2)->e(0)), else T_ARG(0), else 0.
  bool buildPad(bool mirror) {
    if (numIn_ < 2) return fail("pad takes x and paddings");
    NDArray* xArray = in(0);
    NDArray* padArray = in(1);
    const std::string label = mirror ? "mirror_pad" : "pad";
    const int64_t mode = mirror ? kVulkanGeneralPadMirror : iArg(0, 0);
    if (!mirror && (mode < 0 || mode > 2)) {
      return fail("pad mode must be 0 (CONSTANT), 1 (REFLECT) or 2 (SYMMETRIC)");
    }
    VulkanGeneralOperand z;
    if (!output(0, z, label + " z")) return false;
    VulkanGeneralOperand value;
    bool haveValue = false;
    if (mode == kVulkanGeneralPadConstant && numIn_ > 2 && in(2)->lengthOf() > 0) {
      if (!input(2, value, label + " value")) return false;
      haveValue = true;
    }
    const std::string bakedValue =
        fillFloatAttr(tArgCount() > 0 ? tArg(0, 0.0) : 0.0, z);
    if (xArray->lengthOf() == 0) {
      if (mode != kVulkanGeneralPadConstant) {
        return fail(label + ": reflected padding of an empty input has no source element");
      }
      if (haveValue) {
        value.shape = z.shape;
        value.strides.assign(z.shape.size(), 0);
        return addCopy(value, z, label + " value splat");
      }
      return addFill(z, bakedValue, label + " value fill");
    }
    VulkanGeneralOperand x;
    if (!input(0, x, label + " x")) return false;
    if (!mirror && xArray->rankOf() == 0) {
      // A rank-0 pad has [0, 2] paddings: nothing to pad, z = x.
      return addCopy(x, z, label + " scalar copy");
    }
    const size_t rank = z.shape.size();
    if (x.shape.size() != rank) return fail(label + ": input and output ranks differ");
    if (padArray->lengthOf() == 0) return fail(label + ": paddings are empty");
    VulkanGeneralOperand pads;
    if (!input(1, pads, label + " paddings")) return false;
    if (pads.isBool || vulkanGeneralIsFloat(pads.elementType)) {
      return fail(label + ": paddings must be integers");
    }
    const bool exact = padArray->rankOf() == 2 && pads.shape.size() == 2 &&
                       pads.shape[0] == static_cast<int64_t>(rank) && pads.shape[1] == 2;
    if (!exact) {
      if (!mirror || xArray->rankOf() > 1) {
        return fail(label + ": paddings must be [rank, 2]");
      }
      // mirrorPad_ rank <= 1 reads only paddings.e(0) (leftSide).
      pads.shape = {1, 2};
      pads.strides = {0, 0};
    }
    std::vector<VulkanGeneralOperand> ins{x, pads};
    std::ostringstream attrs;
    attrs << ", nd4j.pad_mode = " << mode << " : i64";
    if (mirror) {
      // mirror_pad IArg0: 0 = REFLECT (reflBorder 0), else SYMMETRIC (1).
      attrs << ", nd4j.pad_refl_border = " << (iArg(0, 0) != 0 ? 1 : 0) << " : i64";
    }
    if (mode == kVulkanGeneralPadConstant) {
      if (haveValue) {
        ins.push_back(value);
      } else {
        attrs << bakedValue;
      }
    }
    return addStage(makeStage(kVulkanGeneralStagePad, label, ins, {z}, attrs.str()),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  // ── fill (generic/tensor/fill.cpp) ───────────────────────────────────────
  // Input 1: a scalar splat or NDArray::assign; else T_ARG(0); else I_ARG(0).
  bool buildFill() {
    VulkanGeneralOperand z;
    if (!output(0, z, "fill z")) return false;
    if (numIn_ > 1) {
      NDArray* valueArray = in(1);
      if (valueArray->lengthOf() == 0) return fail("fill value input is empty");
      VulkanGeneralOperand value;
      if (!input(1, value, "fill value")) return false;
      if (valueArray->lengthOf() == 1) {
        value.shape = z.shape;
        value.strides.assign(z.shape.size(), 0);
      } else if (vulkanGeneralCount(value.shape) != vulkanGeneralCount(z.shape) &&
                 !vulkanGeneralBroadcastTo(value, z.shape)) {
        return fail("fill value neither matches nor broadcasts to the output");
      }
      return addCopy(value, z, "fill assign");
    }
    if (tArgCount() > 0) return addFill(z, fillFloatAttr(tArg(0, 0.0), z), "fill");
    if (iArgCount() > 0) return addFill(z, fillIntegerAttr(iArg(0, 0), z), "fill");
    return fail("fill has neither a value input nor a T/I argument");
  }

  // ── sequence_mask (helpers/cuda/sequence_mask.cu) ────────────────────────
  // z[..., j] = j < lengths[...]: lengths viewed z-shaped with a zero stride
  // along the trailing mask dimension.
  bool buildSequenceMask() {
    NDArray* lengths = in(0);
    NDArray* zArray = out(0);
    VulkanGeneralOperand len, z;
    if (!input(0, len, "sequence_mask lengths") || !output(0, z, "sequence_mask z")) {
      return false;
    }
    const int lengthsRank = lengths->rankOf();
    if (zArray->rankOf() != lengthsRank + 1) {
      return fail("sequence_mask output rank must be the lengths rank + 1");
    }
    for (int d = 0; d < lengthsRank; ++d) {
      if (lengths->sizeAt(d) != zArray->sizeAt(d)) {
        return fail("sequence_mask output leading dimensions must match lengths");
      }
    }
    std::vector<int64_t> strides;
    if (lengthsRank > 0) strides = len.strides;
    strides.push_back(0);
    len.shape = z.shape;
    len.strides = strides;
    return addStage(makeStage(kVulkanGeneralStageSequenceMask, "sequence_mask", {len}, {z}),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  // ── in_top_k (helpers/cuda/top_k.cu inTopKCuda) ──────────────────────────
  // One workgroup per row counts classes strictly greater than the target's
  // prediction; z = target valid && count < k.
  bool buildInTopK() {
    if (numIn_ < 2) return fail("in_top_k takes predictions and targets");
    if (in(0)->rankOf() != 2) return fail("in_top_k predictions must be rank 2");
    VulkanGeneralOperand pred, targets, z;
    if (!input(0, pred, "in_top_k predictions") || !input(1, targets, "in_top_k targets") ||
        !output(0, z, "in_top_k z")) {
      return false;
    }
    if (!vulkanGeneralFlatten(targets) || !vulkanGeneralFlatten(z)) {
      return fail("in_top_k targets and output must be vectors");
    }
    const int64_t rows = pred.shape[0];
    const int64_t classes = pred.shape[1];
    if (targets.shape[0] != rows || z.shape[0] != rows) {
      return fail("in_top_k targets/output length must equal the prediction rows");
    }
    // count <= classes, so any k beyond classes + 1 behaves as classes + 1.
    const int64_t k = std::max<int64_t>(0, std::min<int64_t>(iArg(0, 1), classes + 1));
    return addStage(makeStage(kVulkanGeneralStageInTopK, "in_top_k", {pred, targets}, {z},
                              ", nd4j.top_k = " + std::to_string(k) + " : i64"),
                    Launch::kPerWorkgroup, rows, 4);
  }

  // ── toggle_bits (generic/bitwise/toggle_bits.cpp) ────────────────────────
  // z_i = ~x_i for every input/output pair.
  bool buildToggleBits() {
    const int pairs = std::min(numIn_, numOut_);
    for (int i = 0; i < pairs; ++i) {
      if (out(i)->lengthOf() == 0) continue;
      VulkanGeneralOperand x, z;
      const std::string label = "toggle_bits " + std::to_string(i);
      if (!input(i, x, label + " x") || !output(i, z, label + " z")) return false;
      if (x.isBool || z.isBool || vulkanGeneralIsFloat(x.elementType) ||
          vulkanGeneralIsFloat(z.elementType)) {
        return fail("toggle_bits needs integer operands");
      }
      if (!addCopy(x, z, label, /*bitNot=*/true)) return false;
    }
    if (plan.stages.empty()) plan.noOp = true;
    return true;
  }

  // ── The scatter family (helpers/cpu/scatter.cpp + helpers/cuda/scatter.cu:
  // the cross-backend deterministic contract) ──────────────────────────────
  // U index rows of D coordinates (bounds[d] = z.sizeAt(d)) each name a z
  // slice of S elements; rows with an out-of-range coordinate are skipped.
  // Every target's rows apply in ascending row order:
  //   Add / Subtract (scatter_nd, _add, _sub): acc = +0 in AccT, acc +/-= row
  //     in row order, z = (Y)((AccT)seed + acc) -- one rounding;
  //   Assign (scatter_nd_update, scatter_upd): the group's last row wins;
  //   Apply* (scatter_add/sub/mul/div/max/min): z = op(z, row) per row,
  //     rounded to Y each step (the CPU helper's applyPairwiseTransform chain).
  // The seed is zeros (scatter_nd), input 0 or z itself (in place).
  //
  // Rows that fit one workgroup's memory (U <= C, C = 2 x the largest
  // workgroup whose 2 pairs + 1 status word per invocation fit the device's
  // shared memory) run as ONE dispatch (SCATTER_FUSED): every workgroup
  // sorts the U (target, row) keys in workgroup memory, then folds -- for an
  // input or zero seed, every z element is written once (seed or fold), so
  // even the seed copy/fill is fused; with checkIndices it computes the
  // out-of-range count first and skips every z store unless it is 0. Larger
  // U (or checkIndices with a copy seed from an aliasing view of z):
  //   [STATUS] checkIndices' out-of-range element count, FIRST, so the stages
  //           that write z (seed, FOLD) are nd4j.status_gate'd on it and a
  //           rejected call leaves z untouched; read back after the op and
  //           after every replay;
  //   [seed]  fill zeros / copy input 0 into z;
  //   KEY     one (target, row) i32/i64 pair per row (U entries; the sort's
  //           power-of-two padding to L is virtual);
  //   LOCAL   each C-entry chunk sorted in workgroup memory (bitonic steps
  //           K = 1..log2 C);
  //   per K = log2 C + 1 .. log2 L: one SORT stage whose push words are the
  //           flip step of 2^K and the half-cleaners of distance >= C (one
  //           dispatch each, one shared pipeline), then a LOCAL merge stage
  //           running the half-cleaners below C in workgroup memory (one
  //           pipeline shared by every level): log2(2^K / C) + 1 dispatches;
  //   FOLD    one invocation per (sorted position, slice element): group
  //           heads binary-search the group end and fold it onto z.
  // (target, row) pairs are unique, so the order is total and the plan is
  // bit-identical to the CPU and CUDA paths and to every replay, with no
  // atomics. The fold inside one group is the only ordered chain: IEEE
  // arithmetic is not associative, so it cannot be split without changing
  // its bits.
  struct ScatterSpec {
    std::string opUpper;          // the op's error-text name (SCATTER_ND_ADD, ...)
    int mode = kVulkanGeneralScatterAdd;
    bool zeroBase = false;        // scatter_nd: zero seed, no input operand
    int indicesInput = 1;
    int updatesInput = 2;
    std::vector<int64_t> bounds;  // per index coordinate: z.sizeAt(d)
    int64_t rows = 0;             // U; 0 = no index rows (z is the seed alone)
    int64_t slice = 1;            // S
  };

  // Workgroup of the LOCAL chunk sort: one invocation per comparator of a
  // chunk, sized so 2 pairs + 1 status word per invocation fit shared memory.
  int64_t scatterChunkWorkgroup(int64_t pairBytes, int64_t statusBytes) const {
    return vulkanWorkgroupSize(caps_, int64_t{1} << 30,
                               2 * pairBytes + statusBytes);
  }

  bool planScatter(const ScatterSpec& spec) {
    const std::string op = slot_.ident.opName;
    NDArray* zArray = out(0);
    VulkanGeneralOperand z;
    if (!output(0, z, op + " z")) return false;
    // Every scatter / scatter_nd op declares {ALL_INTS, ALL_FLOATS}: the CPU
    // and CUDA ops reject BOOL at their dtype check, so Vulkan does too.
    if (z.isBool) return fail(op + ": BOOL is not a declared dtype of this op");

    // Seed: zeros (scatter_nd), z itself (in place), input 0 read while z is
    // written (distinct buffers), or -- a different view of z's own buffer --
    // a copy into z first.
    int seedKind = kVulkanGeneralScatterSeedZero;
    bool copySeed = false;
    VulkanGeneralOperand x;
    if (!spec.zeroBase) {
      NDArray* base = in(0);
      if (base == nullptr || base->dataType() != zArray->dataType() ||
          !base->isSameShape(zArray)) {
        return fail(op + ": input must match the output's dtype and shape");
      }
      if (sameExactView(base, zArray)) {
        seedKind = kVulkanGeneralScatterSeedInPlace;
      } else {
        if (!input(0, x, op + " input")) return false;
        if (base->dataBuffer() != zArray->dataBuffer()) {
          seedKind = kVulkanGeneralScatterSeedInput;
        } else {
          seedKind = kVulkanGeneralScatterSeedInPlace;
          copySeed = true;
        }
      }
    }
    // The seed as its own stage (the multi-stage path folds onto z); `gate`
    // = the checkIndices status word the seed must see clear before writing.
    auto addSeed = [&](const VulkanGeneralOperand* gate) -> bool {
      if (seedKind == kVulkanGeneralScatterSeedZero) {
        return addFill(z, fillFloatAttr(0.0, z), op + " zero", gate);
      }
      if (seedKind == kVulkanGeneralScatterSeedInput || copySeed) {
        return addCopy(x, z, op + " copy", /*bitNot=*/false, gate);
      }
      return true;
    };
    if (spec.rows < 1) {
      // No index rows: z is the seed alone (scatter_nd zeros, else the input).
      if (!addSeed(nullptr)) return false;
      if (plan.stages.empty()) plan.noOp = true;
      return true;
    }

    NDArray* indices = in(spec.indicesInput);
    NDArray* updates = in(spec.updatesInput);
    if (indices == nullptr || updates == nullptr) return fail(op + ": missing indices/updates");
    if (indices->dataType() == sd::DataType::BOOL || !DataTypeUtils::isZ(indices->dataType())) {
      return fail(op + ": indices must be integers");
    }
    if (indices->dataBuffer() == zArray->dataBuffer() ||
        updates->dataBuffer() == zArray->dataBuffer()) {
      return fail(op + ": indices/updates alias the output");
    }
    if (updates->dataType() != zArray->dataType()) {
      return fail(op + ": updates and output dtypes differ");
    }
    VulkanGeneralOperand idx, upd;
    if (!input(spec.indicesInput, idx, op + " indices") ||
        !input(spec.updatesInput, upd, op + " updates")) {
      return false;
    }
    if (idx.isBool || vulkanGeneralIsFloat(idx.elementType)) {
      return fail(op + ": indices must be integers");
    }
    const int64_t rows = spec.rows;
    const int64_t depth = static_cast<int64_t>(spec.bounds.size());
    const int64_t slice = spec.slice;
    if (depth < 1 || slice < 1 || rows > std::numeric_limits<int64_t>::max() / depth ||
        rows > std::numeric_limits<int64_t>::max() / slice ||
        vulkanGeneralCount(idx.shape) != rows * depth ||
        vulkanGeneralCount(upd.shape) != rows * slice) {
      return fail(op + ": indices/updates do not hold U index rows and U slices");
    }

    // Reserve the signed maximum as the skipped/padding sentinel. Counts
    // <= INT32_MAX keep the decode fast path's i32 pairs; wider target ids
    // or row positions require i64 throughout KEY/LOCAL/SORT/FOLD/FUSED.
    int64_t targetCount = 1;
    for (int64_t bound : spec.bounds) {
      if (bound < 1 || targetCount > std::numeric_limits<int64_t>::max() / bound) {
        return fail(op + ": target geometry exceeds the signed 64-bit index range");
      }
      targetCount *= bound;
    }
    const bool wideKeys = targetCount > std::numeric_limits<int32_t>::max() ||
                          rows > std::numeric_limits<int32_t>::max();
    if (wideKeys && !caps_.int64) {
      return fail(op + ": wide target/row keys need shaderInt64 on this device");
    }
    const std::string keyType = wideKeys ? "i64" : "i32";
    const int64_t pairBytes = kVulkanGeneralScatterPairBytes * (wideKeys ? 2 : 1);
    // The network's padded extent must itself be a positive signed index.
    if (rows > (int64_t{1} << 62)) {
      return fail(op + ": padded scatter sort extent exceeds the signed 64-bit index range");
    }

    std::string acc;
    if (spec.mode != kVulkanGeneralScatterAssign) {
      // AccT = AggregateType<Y>: f32 for f16/bf16, the storage type otherwise
      // (narrow integers compute in i32 and wrap to the storage width on
      // store, the same value modulo 2^width as the CPU's integer steps).
      std::string storage;
      bool isUnsigned = false;
      if (!selectMlirScalarTypes(zArray->dataType(), caps_, storage, acc, isUnsigned)) {
        return fail(op + ": no Vulkan accumulator for the output dtype");
      }
    }
    // checkIndices (B_ARG(1)): the device counts the out-of-range index
    // elements into a status word before anything writes z, and every z
    // write is gated on that word being 0 -- a rejected call leaves z
    // untouched, like the CPU/CUDA ops that validate before they write, with
    // no extra host sync on the good path. The recorder raises the op's own
    // error after the op (eager) and after every replay.
    const bool check = bArg(1, false);
    const bool wideStatus = check && rows * depth > std::numeric_limits<int32_t>::max();
    if (wideStatus && !caps_.int64) {
      return fail(op + ": wide checkIndices count needs shaderInt64 on this device");
    }
    const std::string statusType = wideStatus ? "i64" : "i32";
    const int64_t statusBytes = wideStatus ? 8 : 4;
    VulkanGeneralOperand status;
    if (check) {
      status = scratch({1}, statusType);
      plan.statusChecks.push_back(VulkanGeneralStatusCheck{
          status.index,
          spec.opUpper +
              " OP: please check elements of indices-array, total number of wrong "
              "elements is ",
          "!", static_cast<int>(statusBytes)});
    }
    std::ostringstream boundsText;
    boundsText << ", nd4j.scatter_bounds = array<i64: ";
    for (size_t d = 0; d < spec.bounds.size(); ++d) {
      boundsText << (d != 0 ? ", " : "") << spec.bounds[d];
    }
    boundsText << ">";
    std::ostringstream foldText;
    foldText << ", nd4j.scatter_u = " << rows << " : i64, nd4j.scatter_d = " << depth
             << " : i64, nd4j.scatter_s = " << slice
             << " : i64, nd4j.scatter_mode = " << spec.mode << " : i64"
             << ", nd4j.scatter_index_type = " << keyType;

    int log2Length = 0;
    while ((int64_t{1} << log2Length) < rows) ++log2Length;
    const int64_t length = int64_t{1} << log2Length;
    const int64_t chunkWorkgroup = scatterChunkWorkgroup(pairBytes, statusBytes);
    const int64_t chunk = 2 * chunkWorkgroup;

    // FUSED gates its own fold on the count it computes; a copy seed (an
    // aliasing view of z's buffer) is a separate write that must wait for the
    // count, so checkIndices + copy seed takes the staged path.
    if (rows <= chunk && !(check && copySeed)) {
      // One dispatch. Each workgroup repeats the key build and the sort, so
      // the grid gives every invocation about as many fold items as that
      // redundant sort costs it.
      if (copySeed && !addCopy(x, z, op + " copy")) return false;
      std::vector<VulkanGeneralOperand> ins{idx, upd};
      if (seedKind == kVulkanGeneralScatterSeedInput) ins.push_back(x);
      std::vector<VulkanGeneralOperand> outs{z};
      if (check) outs.push_back(status);
      std::ostringstream attrs;
      attrs << foldText.str() << boundsText.str() << ", nd4j.scatter_seed = " << seedKind
            << " : i64";
      if (check) attrs << ", nd4j.scatter_check = true";
      const int64_t bytesPerInvocation = 2 * pairBytes + statusBytes;
      const int64_t block = vulkanWorkgroupSize(caps_, 256, bytesPerInvocation);
      const int64_t comparatorRounds = (length / 2 + block - 1) / block;
      const int64_t sortSteps = static_cast<int64_t>(log2Length) * (log2Length + 1) / 2;
      const int64_t perInvocation =
          std::max<int64_t>(1, sortSteps * comparatorRounds + (length + block - 1) / block);
      const int64_t foldItems = seedKind == kVulkanGeneralScatterSeedInPlace
                                    ? rows * slice
                                    : vulkanGeneralCount(z.shape);
      return addStage(makeStage(kVulkanGeneralStageScatterFused, op + " fused", ins, outs,
                                attrs.str(), acc),
                      Launch::kGridStride, 1 + (foldItems - 1) / perInvocation,
                      bytesPerInvocation);
    }

    if (check) {
      std::ostringstream statusAttrs;
      statusAttrs << ", nd4j.scatter_u = " << rows << " : i64" << boundsText.str();
      if (!addStage(makeStage(kVulkanGeneralStageScatterStatus, op + " index check", {idx},
                              {status}, statusAttrs.str()),
                    Launch::kSingle, 1, statusBytes)) {
        return false;
      }
    }
    const VulkanGeneralOperand* gate = check ? &status : nullptr;
    if (!addSeed(gate)) return false;
    const int64_t keyBytes = pairBytes / 2;
    if (rows > (std::numeric_limits<int64_t>::max() - 15) / keyBytes) {
      return fail(op + ": scatter key scratch byte size exceeds the signed 64-bit range");
    }
    VulkanGeneralOperand targets = scratch({rows}, keyType);
    VulkanGeneralOperand rowIds = scratch({rows}, keyType);
    std::ostringstream keyAttrs;
    keyAttrs << ", nd4j.scatter_u = " << rows << " : i64" << boundsText.str();
    if (!addStage(makeStage(kVulkanGeneralStageScatterKey, op + " keys", {idx},
                            {targets, rowIds}, keyAttrs.str()),
                  Launch::kGridStride, rows, 0)) {
      return false;
    }
    int log2Chunk = 0;
    while ((int64_t{1} << log2Chunk) < chunk) ++log2Chunk;
    const int64_t chunks = 1 + (rows - 1) / chunk;
    std::ostringstream localText;
    localText << ", nd4j.scatter_u = " << rows << " : i64, nd4j.scatter_chunk = " << chunk
              << " : i64";
    auto addLocal = [&](bool merge) {
      return addStage(makeStage(kVulkanGeneralStageScatterLocal,
                                op + (merge ? " key merge" : " key chunk sort"),
                                {placeholder("i32")}, {targets, rowIds},
                                localText.str() + (merge ? ", nd4j.scatter_merge = true" : "")),
                      Launch::kPerWorkgroup, chunks, 0, chunkWorkgroup);
    };
    if (!addLocal(false)) return false;
    for (int log2K = log2Chunk + 1; log2K <= log2Length; ++log2K) {
      VulkanGeneralStage sort = makeStage(kVulkanGeneralStageScatterSort, op + " key sort",
                                          {placeholder("i32")}, {targets, rowIds});
      sort.pushWords.push_back(static_cast<uint32_t>(log2K) | kVulkanGeneralScatterSortFlipBit);
      for (int log2J = log2K - 2; log2J >= log2Chunk; --log2J) {
        sort.pushWords.push_back(static_cast<uint32_t>(log2K) |
                                 (static_cast<uint32_t>(log2J) << kVulkanGeneralScatterSortJShift));
      }
      if (!addStage(std::move(sort), Launch::kGridStride, length / 2, 0)) return false;
      if (!addLocal(true)) return false;
    }
    std::vector<VulkanGeneralOperand> foldIns{upd, targets, rowIds};
    std::string foldAttrs = foldText.str();
    if (check) {
      foldIns.push_back(status);
      foldAttrs += ", nd4j.status_gate = true";
    }
    if (!addStage(makeStage(kVulkanGeneralStageScatterFold, op + " fold", std::move(foldIns),
                            {z}, std::move(foldAttrs), acc),
                  Launch::kGridStride, rows * slice, 0)) {
      return false;
    }
    return true;
  }

  // ── scatter_nd / scatter_nd_add / scatter_nd_sub / scatter_nd_update ─────
  // indices [p..., D] name z[t0..t{D-1}] slices; updates [p..., z.shape[D..]].
  bool buildScatterNd(int mode, bool zeroBase, const char* opUpper) {
    const std::string op = slot_.ident.opName;
    if (numIn_ < 3) return fail(op + " takes three inputs");
    ScatterSpec spec;
    spec.opUpper = opUpper;
    spec.mode = mode;
    spec.zeroBase = zeroBase;
    spec.indicesInput = zeroBase ? 0 : 1;
    spec.updatesInput = zeroBase ? 1 : 2;
    NDArray* indices = in(spec.indicesInput);
    NDArray* updates = in(spec.updatesInput);
    NDArray* zArray = out(0);
    if (indices->lengthOf() == 0) return planScatter(spec);

    const int indicesRank = indices->rankOf();
    const int zRank = zArray->rankOf();
    if (indicesRank < 1) return fail(op + ": indices must have rank >= 1");
    const int64_t depth = indices->sizeAt(indicesRank - 1);
    if (depth < 1 || depth > zRank) {
      return fail(op + ": indices' last dimension must be in [1, output rank]");
    }
    const int prefixRank = indicesRank - 1;
    const int sliceRank = zRank - static_cast<int>(depth);
    if (updates->rankOf() != prefixRank + sliceRank) {
      return fail(op + ": updates rank must be (indices rank - 1) + (output rank - depth)");
    }
    int64_t rows = 1;
    for (int d = 0; d < prefixRank; ++d) {
      if (updates->sizeAt(d) != indices->sizeAt(d)) {
        return fail(op + ": updates' leading dimensions must match the indices'");
      }
      if (indices->sizeAt(d) > 0 &&
          rows > std::numeric_limits<int64_t>::max() / indices->sizeAt(d)) {
        return fail(op + ": index row count exceeds the signed 64-bit range");
      }
      rows *= indices->sizeAt(d);
    }
    int64_t slice = 1;
    for (int d = 0; d < sliceRank; ++d) {
      if (updates->sizeAt(prefixRank + d) != zArray->sizeAt(static_cast<int>(depth) + d)) {
        return fail(op + ": updates' trailing dimensions must match the output slice");
      }
      if (zArray->sizeAt(static_cast<int>(depth) + d) > 0 &&
          slice > std::numeric_limits<int64_t>::max() /
                      zArray->sizeAt(static_cast<int>(depth) + d)) {
        return fail(op + ": slice element count exceeds the signed 64-bit range");
      }
      slice *= zArray->sizeAt(static_cast<int>(depth) + d);
    }
    if (rows < 1 || slice < 1) return planScatter(spec);
    for (int64_t d = 0; d < depth; ++d) {
      spec.bounds.push_back(static_cast<int64_t>(zArray->sizeAt(static_cast<int>(d))));
    }
    spec.rows = rows;
    spec.slice = slice;
    return planScatter(spec);
  }

  // ── scatter_add / _sub / _mul / _div / _max / _min / _upd ────────────────
  // (generic/transforms/scatter_*.cpp, helpers::scatter): index element i
  // names z's dimension-0 slice; updates hold one z[0]-slice per index
  // element -- [indices shape..., z.shape[1..]], or [n, z.shape[1..]] for a
  // vector of n indices when updates and z share a rank. A rank-1 z takes one
  // element per index (updates shaped like the indices).
  bool buildScatter(int mode, const char* opUpper) {
    const std::string op = slot_.ident.opName;
    if (numIn_ < 3) return fail(op + " takes input, indices and updates");
    ScatterSpec spec;
    spec.opUpper = opUpper;
    spec.mode = mode;
    NDArray* indices = in(1);
    NDArray* updates = in(2);
    NDArray* zArray = out(0);
    const int zRank = zArray->rankOf();
    if (zRank < 1) return fail(op + ": the input must not be a scalar");
    if (indices->lengthOf() == 0) return planScatter(spec);
    const int64_t indLen = indices->lengthOf();
    int64_t slice = 1;
    if (zRank == 1) {
      if (!indices->isSameShape(updates)) {
        return fail(op + ": a rank-1 input needs indices and updates of one shape");
      }
    } else {
      const int updRank = updates->rankOf();
      const int lead = (zRank == updRank && indices->isVector()) ? 1 : indices->rankOf();
      if (updRank - lead != zRank - 1) {
        return fail(op + ": updates must be [index dims..., input dims 1..]");
      }
      int64_t leading = 1;
      for (int d = 0; d < lead; ++d) leading *= updates->sizeAt(d);
      if (leading != indLen) {
        return fail(op + ": updates hold a different number of slices than indices");
      }
      for (int d = 1; d < zRank; ++d) {
        if (updates->sizeAt(lead + d - 1) != zArray->sizeAt(d)) {
          return fail(op + ": updates' slices must match the input's dimensions 1..");
        }
        slice *= zArray->sizeAt(d);
      }
    }
    if (slice < 1) return planScatter(spec);
    spec.bounds = {static_cast<int64_t>(zArray->sizeAt(0))};
    spec.rows = indLen;
    spec.slice = slice;
    return planScatter(spec);
  }

  // ── scatter_update (generic/transforms/scatter_update.cpp, deprecated) ──
  // IArgs: op code (0 add, 1 sub, 2 mul, 3 div, 4 rsub, 5 rdiv, 6 assign),
  // the TAD dimension count and dimensions, the index count, the indices.
  // Index e names z's TAD indices[e] and updates' TAD e, each operand's TADs
  // resolved by scatterUpdateTadDims (ConstantTadHelper::tadForDimensions on
  // that operand) and numbered in C order over its outer dimensions; element
  // k of one pairs with element k of the other in C order over each TAD's own
  // shape, so the ranks and TAD shapes may differ when the lengths agree. z
  // is seeded with the operand; the entries are grouped by target in
  // ascending entry order -- the CPU helper's grouping and CUDA
  // scatter_update.cu's per-owner serial loop -- and one TAD stage per
  // kVulkanGeneralScatterTadEntries entries applies them per TAD element.
  // Validation is static (IArgs) and follows the generic op's order: what the
  // CPU/CUDA op raises (malformed IArgs, an updates/operand dtype mismatch, a
  // dimension outside an operand's rank, more indices than update TADs or
  // than the IArgs hold, an out-of-range index) is rejected here with the
  // same reason; a declared count <= 0, an unknown op code or a TAD length
  // mismatch leaves z = the operand, as on CPU and CUDA.
  //
  // ConstantTadHelper::tadForDimensions' TAD dimensions for one operand of
  // `rank`: rank 0 = one scalar TAD whatever the dims; no dims or the lone
  // -1 / SD_MAX_INT sentinel = every dimension; otherwise each dim is
  // normalized against THIS rank (out of range: false -- it raises there),
  // sorted and de-duplicated (the TAD keeps ascending dimension order).
  // `outer` = the remaining dimensions (the TAD numbering, C order).
  static bool scatterUpdateTadDims(int rank, const std::vector<int64_t>& dims,
                                   std::vector<int>& tad, std::vector<int>& outer) {
    tad.clear();
    outer.clear();
    if (rank == 0) return true;
    if (dims.empty() || (dims.size() == 1 && (dims[0] == -1 || dims[0] == SD_MAX_INT))) {
      for (int d = 0; d < rank; ++d) tad.push_back(d);
      return true;
    }
    for (int64_t d : dims) {
      if (d < 0) d += rank;
      if (d < 0 || d >= rank) return false;
      tad.push_back(static_cast<int>(d));
    }
    std::sort(tad.begin(), tad.end());
    tad.erase(std::unique(tad.begin(), tad.end()), tad.end());
    for (int d = 0; d < rank; ++d) {
      if (!std::binary_search(tad.begin(), tad.end(), d)) outer.push_back(d);
    }
    return true;
  }

  bool buildScatterUpdate() {
    const std::string op = slot_.ident.opName;
    if (numIn_ < 2) return fail(op + " takes the operand and the updates");
    NDArray* base = in(0);
    NDArray* updates = in(1);
    NDArray* zArray = out(0);
    if (base->dataType() != zArray->dataType() || !base->isSameShape(zArray)) {
      return fail(op + ": the operand must match the output's dtype and shape");
    }
    // An empty operand with non-empty updates raises on CPU/CUDA (no TADs of
    // an empty array); admission rejects it before the empty-output shortcut
    // (vulkanEmptyOutputRejected), and here for a direct planner call.
    if (zArray->lengthOf() == 0 && updates->lengthOf() != 0) {
      return fail(op + ": the operand is empty but the updates are not");
    }
    VulkanGeneralOperand z;
    if (!output(0, z, op + " z")) return false;
    auto addSeed = [&]() -> bool {
      if (sameExactView(base, zArray)) return true;
      VulkanGeneralOperand x;
      return input(0, x, op + " operand") && addCopy(x, z, op + " copy");
    };
    auto seedOnly = [&]() -> bool {
      if (!addSeed()) return false;
      if (plan.stages.empty()) plan.noOp = true;
      return true;
    };
    if (updates->lengthOf() == 0) return seedOnly();

    const int64_t argCount = iArgCount();
    if (argCount < 2) return fail(op + ": IArgs need an op code and a TAD dimension count");
    const int64_t opCode = iArg(0, -1);
    const int64_t dimCount = iArg(1, -1);
    if (dimCount < 0 || dimCount > argCount - 3) {
      return fail(op + ": IArgs do not hold the declared TAD dimensions and the index count");
    }
    if (updates->dataType() != zArray->dataType()) {
      return fail(op + ": updates and operand must have one data type");
    }
    std::vector<int64_t> dims;
    for (int64_t e = 2; e < 2 + dimCount; ++e) dims.push_back(iArg(e, -1));
    std::vector<int> zTadDims, zOuter, updTadDims, updOuter;
    if (!scatterUpdateTadDims(zArray->rankOf(), dims, zTadDims, zOuter) ||
        !scatterUpdateTadDims(updates->rankOf(), dims, updTadDims, updOuter)) {
      return fail(op + ": a TAD dimension is outside an operand's rank");
    }
    const int64_t declared = iArg(2 + dimCount, -1);
    const int64_t firstIndex = 3 + dimCount;
    // CPU and CUDA both apply the DECLARED index count and throw when the
    // IArgs hold fewer indices; trailing IArgs are ignored. A count <= 0 is
    // a no-op on both (checked first, as there).
    if (declared <= 0) return seedOnly();
    if (declared > argCount - firstIndex) {
      return fail(op + ": scatterUpdate: IArgs hold fewer indices than declared");
    }
    auto product = [](NDArray* array, const std::vector<int>& list) {
      int64_t value = 1;
      for (int d : list) value *= array->sizeAt(d);
      return value;
    };
    const int64_t zTads = product(zArray, zOuter);
    const int64_t updTads = product(updates, updOuter);
    const int64_t zTadLength = product(zArray, zTadDims);
    const int64_t updTadLength = product(updates, updTadDims);
    if (declared > updTads) {
      return fail(op + ": scatterUpdate: updates have fewer sub-arrays than indices");
    }
    std::vector<int64_t> targets;
    for (int64_t e = 0; e < declared; ++e) {
      const int64_t index = iArg(firstIndex + e, -1);
      if (index < 0 || index >= zTads) {
        return fail(op + ": scatterUpdate: index is outside the operand's sub-array range");
      }
      targets.push_back(index);
    }
    int mode;
    switch (opCode) {
      case 0: mode = kVulkanGeneralScatterApplyAdd; break;
      case 1: mode = kVulkanGeneralScatterApplySub; break;
      case 2: mode = kVulkanGeneralScatterApplyMul; break;
      case 3: mode = kVulkanGeneralScatterApplyDiv; break;
      case 4: mode = kVulkanGeneralScatterApplyRSub; break;
      case 5: mode = kVulkanGeneralScatterApplyRDiv; break;
      case 6: mode = kVulkanGeneralScatterAssign; break;
      default: return seedOnly();  // unknown op code: every entry is skipped
    }
    if (zTadLength != updTadLength) return seedOnly();
    if (updates->dataBuffer() == zArray->dataBuffer()) {
      return fail(op + ": the updates alias the output");
    }
    VulkanGeneralOperand upd;
    if (!input(1, upd, op + " updates")) return false;
    std::string acc = "i32";
    if (mode != kVulkanGeneralScatterAssign && !z.isBool) {
      std::string storage;
      bool isUnsigned = false;
      if (!selectMlirScalarTypes(zArray->dataType(), caps_, storage, acc, isUnsigned)) {
        return fail(op + ": no Vulkan accumulator for the output dtype");
      }
    }
    // Each view as [its outer dims..., its TAD dims...]: linear index
    // target * tadLength + k is element k of TAD `target` (both C order).
    // A rank-0 operand has no dimensions to order: one element.
    std::vector<int> zOrder = zOuter;
    zOrder.insert(zOrder.end(), zTadDims.begin(), zTadDims.end());
    std::vector<int> updOrder = updOuter;
    updOrder.insert(updOrder.end(), updTadDims.begin(), updTadDims.end());
    const VulkanGeneralOperand zTad = vulkanGeneralPermuted(z, zOrder);
    const VulkanGeneralOperand updTad = vulkanGeneralPermuted(upd, updOrder);
    std::vector<int64_t> entries(static_cast<size_t>(declared));
    std::iota(entries.begin(), entries.end(), int64_t{0});
    std::stable_sort(entries.begin(), entries.end(), [&](int64_t a, int64_t b) {
      return targets[static_cast<size_t>(a)] < targets[static_cast<size_t>(b)];
    });
    if (!addSeed()) return false;
    for (size_t first = 0; first < entries.size(); first += kVulkanGeneralScatterTadEntries) {
      const size_t last = std::min(entries.size(), first + kVulkanGeneralScatterTadEntries);
      std::ostringstream attrs;
      attrs << ", nd4j.scatter_targets = array<i64: ";
      for (size_t k = first; k < last; ++k) {
        attrs << (k != first ? ", " : "") << targets[static_cast<size_t>(entries[k])];
      }
      attrs << ">, nd4j.scatter_rows = array<i64: ";
      for (size_t k = first; k < last; ++k) attrs << (k != first ? ", " : "") << entries[k];
      attrs << ">, nd4j.scatter_tad = " << zTadLength << " : i64, nd4j.scatter_mode = " << mode
            << " : i64";
      if (!addStage(makeStage(kVulkanGeneralStageScatterTad, op + " rows", {updTad}, {zTad},
                              attrs.str(), acc),
                    Launch::kGridStride, zTadLength, 0)) {
        return false;
      }
    }
    return true;
  }

  // ── layer_norm_bp (generic/nn/layer_norm.cpp) ────────────────────────────
  // Views reordered [non-axis dims, axis dims]: per-row statistics (mean,
  // sqrt(popVar + 1e-5), mean(eps*g), mean(eps*g*xhat)), then dLdg/dLdb per
  // channel and dLdx elementwise.
  bool buildLayerNormBp() {
    if (numIn_ < 3 || numOut_ < 2) {
      return fail("layer_norm_bp takes x, gain, [bias,] eps and returns dLdx, dLdg [, dLdb]");
    }
    const bool hasBias = numIn_ >= 4;
    const int epsIndex = hasBias ? 3 : 2;
    NDArray* xArray = in(0);
    NDArray* gainArray = in(1);
    NDArray* epsArray = in(epsIndex);
    if (xArray->lengthOf() == 0) {
      plan.noOp = true;
      return true;
    }
    const int rank = xArray->rankOf();
    const int dimC = bArg(0, true) ? 1 : rank - 1;
    if (dimC < 0 || dimC >= rank) return fail("channel dimension is outside the input rank");
    if (gainArray->rankOf() != 1 || gainArray->sizeAt(0) != xArray->sizeAt(dimC)) {
      return fail("gain must be a [C] vector");
    }
    if (!epsArray->isSameShape(xArray) || !out(0)->isSameShape(xArray)) {
      return fail("eps and dLdx must have x's shape");
    }
    std::vector<char> isAxis(static_cast<size_t>(rank), iArgCount() == 0 ? 1 : 0);
    for (int i = 0; i < iArgCount(); ++i) {
      int64_t axis = 0;
      if (!normalizeAxis(static_cast<sd::LongType>(iArg(i, 0)), rank, axis)) {
        return fail("axis " + std::to_string(iArg(i, 0)) + " is outside the input rank");
      }
      isAxis[static_cast<size_t>(axis)] = 1;
    }
    std::vector<int> order;
    for (int d = 0; d < rank; ++d) {
      if (!isAxis[static_cast<size_t>(d)]) order.push_back(d);
    }
    const int rowRank = static_cast<int>(order.size());
    for (int d = 0; d < rank; ++d) {
      if (isAxis[static_cast<size_t>(d)]) order.push_back(d);
    }
    int chanPos = 0;
    for (int p = 0; p < rank; ++p) {
      if (order[static_cast<size_t>(p)] == dimC) chanPos = p;
    }
    VulkanGeneralOperand x, eps, dx, gain, dLdg, dLdb;
    if (!input(0, x, "layer_norm_bp x") || !input(epsIndex, eps, "layer_norm_bp eps") ||
        !input(1, gain, "layer_norm_bp gain") || !output(0, dx, "layer_norm_bp dLdx") ||
        !output(1, dLdg, "layer_norm_bp dLdg")) {
      return false;
    }
    const bool withBiasGrad = hasBias && numOut_ >= 3 && out(2)->lengthOf() > 0;
    if (withBiasGrad && !output(2, dLdb, "layer_norm_bp dLdb")) return false;
    x = vulkanGeneralPermuted(x, order);
    eps = vulkanGeneralPermuted(eps, order);
    dx = vulkanGeneralPermuted(dx, order);
    const int64_t channels = xArray->sizeAt(dimC);
    if (!vulkanGeneralFlatten(gain) || !vulkanGeneralFlatten(dLdg) ||
        dLdg.shape[0] != channels ||
        (withBiasGrad && (!vulkanGeneralFlatten(dLdb) || dLdb.shape[0] != channels))) {
      return fail("dLdg/dLdb must be [C] vectors");
    }
    bool wide = false;
    for (const VulkanGeneralOperand* operand : {&x, &eps, &gain, &dx, &dLdg}) {
      if (!vulkanGeneralIsFloat(operand->elementType)) {
        return fail("layer_norm_bp operands must be floating point");
      }
      wide = wide || operand->elementType == "f64";
    }
    const std::string acc = wide ? "f64" : "f32";
    const int64_t accBytes = wide ? 8 : 4;
    int64_t rows = 1;
    for (int p = 0; p < rowRank; ++p) rows *= x.shape[static_cast<size_t>(p)];
    VulkanGeneralOperand stats = scratch({rows, 4}, acc);
    std::ostringstream ln;
    ln << ", nd4j.ln_row_rank = " << rowRank << " : i64, nd4j.ln_chan_pos = " << chanPos
       << " : i64, nd4j.ln_epsilon = " << vulkanGeneralF64Literal(1e-5);
    if (!addStage(makeStage(kVulkanGeneralStageLnStats, "layer_norm_bp stats",
                            {x, eps, gain}, {stats}, ln.str(), acc),
                  Launch::kPerWorkgroup, rows, 3 * accBytes)) {
      return false;
    }
    std::vector<VulkanGeneralOperand> channelOuts{dLdg};
    if (withBiasGrad) channelOuts.push_back(dLdb);
    if (!addStage(makeStage(kVulkanGeneralStageLnChannel, "layer_norm_bp gain/bias grads",
                            {x, eps, stats}, channelOuts, ln.str(), acc),
                  Launch::kPerWorkgroup, channels, 2 * accBytes)) {
      return false;
    }
    return addStage(makeStage(kVulkanGeneralStageLnDx, "layer_norm_bp dLdx",
                              {x, eps, gain, stats}, {dx}, ln.str(), acc),
                    Launch::kGridStride, vulkanGeneralCount(x.shape), 0);
  }

  // gradO (non-unit extents, in order) laid onto x's non-unit dimensions:
  // `kept` (non-null) names the dimensions gradO keeps and must cover them
  // exactly; null = the reduced set is a runtime tensor, so the placement
  // must be the only one gradO's extents allow. Fills the x-shaped strides
  // (zero along every reduced or unit dimension).
  bool embedReducedGrad(const VulkanGeneralOperand& g,
                        const std::vector<int64_t>& xShape,
                        const std::vector<char>* kept,
                        std::vector<int64_t>& strides) {
    std::vector<size_t> slots;  // x dimensions gradO may occupy
    for (size_t d = 0; d < xShape.size(); ++d) {
      if (xShape[d] != 1 && (kept == nullptr || (*kept)[d])) slots.push_back(d);
    }
    std::vector<size_t> gDims;  // gradO's non-unit dimensions
    for (size_t k = 0; k < g.shape.size(); ++k) {
      if (g.shape[k] != 1) gDims.push_back(k);
    }
    const size_t n = slots.size();
    const size_t m = gDims.size();
    if (m > n || (kept != nullptr && m != n)) return false;
    // ways[i][j]: placements of gDims[j..] onto slots[i..], capped at 2.
    std::vector<int> ways((n + 1) * (m + 1), 0);
    auto at = [&](size_t i, size_t j) -> int& { return ways[i * (m + 1) + j]; };
    for (size_t i = 0; i <= n; ++i) at(i, m) = 1;
    for (size_t i = n; i-- > 0;) {
      for (size_t j = m; j-- > 0;) {
        int count = at(i + 1, j);
        if (xShape[slots[i]] == g.shape[gDims[j]]) count += at(i + 1, j + 1);
        at(i, j) = std::min(count, 2);
      }
    }
    if (at(0, 0) != 1) return false;
    strides.assign(xShape.size(), 0);
    size_t j = 0;
    for (size_t i = 0; i < n && j < m; ++i) {
      if (xShape[slots[i]] == g.shape[gDims[j]] && at(i + 1, j + 1) == 1) {
        strides[slots[i]] = g.strides[gDims[j]];
        ++j;
      }
    }
    return j == m;
  }

  // ── reduce_norm1_bp (generic/reduce/reduce_norm1.cpp) ────────────────────
  // gradI = Sign(x) * gradO. gradO broadcasts onto x right-aligned
  // (applyTrueBroadcast) when keepDims holds or it has one element; else it
  // is first reshaped to the keepDims shape -- unit extents at the reduced
  // dimensions, i.e. a zero stride there in the x-shaped view. A gradO whose
  // non-unit extents are not x's kept extents in order would need a general
  // reshape and is rejected.
  bool buildReduceNorm1Bp() {
    if (numIn_ < 2 || numIn_ > 3 || numOut_ != 1) {
      return fail("reduce_norm1_bp takes x, gradO [, axes] and returns gradI");
    }
    NDArray* xArray = in(0);
    NDArray* gArray = in(1);
    if (!out(0)->isSameShape(xArray)) return fail("gradI must have x's shape");
    if (xArray->lengthOf() == 0) {
      plan.noOp = true;
      return true;
    }
    VulkanGeneralOperand x, g, z;
    if (!input(0, x, "reduce_norm1_bp x") || !input(1, g, "reduce_norm1_bp gradO") ||
        !output(0, z, "reduce_norm1_bp gradI")) {
      return false;
    }
    if (!vulkanGeneralIsFloat(z.elementType)) {
      return fail("reduce_norm1_bp gradI must be floating point");
    }
    if (x.isBool || g.isBool) return fail("reduce_norm1_bp takes no BOOL operands");
    const int rank = xArray->rankOf();
    const bool keepDims = slot_.args.bArgs != nullptr && slot_.args.numBArgs > 0
                              ? bArg(0, false)
                              : (tArgCount() > 0 && tArg(0, 0.0) != 0.0);
    if (gArray->lengthOf() == 1) {
      g.shape = z.shape;
      g.strides.assign(z.shape.size(), 0);
    } else if (keepDims) {
      if (!vulkanGeneralBroadcastTo(g, z.shape)) {
        return fail("reduce_norm1_bp gradO does not broadcast onto x (" +
                    describeOperand(gArray) + ")");
      }
    } else {
      std::vector<int64_t> strides;
      if (numIn_ > 2) {
        // The axes tensor is runtime data; gradO's shape must fix it.
        if (!embedReducedGrad(g, z.shape, nullptr, strides)) {
          return fail("reduce_norm1_bp: the reduced dimensions come from a runtime "
                      "axes tensor and gradO's shape does not determine them (" +
                      describeOperand(gArray) + ")");
        }
      } else {
        // An empty IArg list reduces every dimension: one gradO element.
        if (iArgCount() == 0) {
          return fail("reduce_norm1_bp reduces every dimension but gradO has " +
                      std::to_string(gArray->lengthOf()) + " elements");
        }
        std::vector<char> kept(static_cast<size_t>(rank), 1);
        for (int i = 0; i < iArgCount(); ++i) {
          int64_t axis = 0;
          if (!normalizeAxis(static_cast<sd::LongType>(iArg(i, 0)), rank, axis)) {
            return fail("axis " + std::to_string(iArg(i, 0)) + " is outside the input rank");
          }
          kept[static_cast<size_t>(axis)] = 0;
        }
        if (!embedReducedGrad(g, z.shape, &kept, strides)) {
          return fail("reduce_norm1_bp gradO is not x's kept extents (" +
                      describeOperand(gArray) + ")");
        }
      }
      g.shape = z.shape;
      g.strides = strides;
    }
    const bool wide =
        x.elementType == "f64" || g.elementType == "f64" || z.elementType == "f64";
    return addStage(makeStage(kVulkanGeneralStageSignMul, "reduce_norm1_bp gradI",
                              {x, g}, {z}, std::string(), wide ? "f64" : "f32"),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  bool buildReduceBp(bool mean) {
    if (numIn_ < 2 || numIn_ > 3 || numOut_ != 1 || slot_.args.numBArgs > 1 ||
        slot_.args.numTArgs > 1 || slot_.args.numDArgs != 0 || slot_.args.numSArgs != 0 ||
        !out(0)->isSameShape(in(0))) return fail("reduction BP operand geometry/arguments");
    if (out(0)->lengthOf() == 0) { plan.noOp = true; return true; }
    VulkanGeneralOperand g, z;
    if (!input(1, g, "reduction BP gradO") || !output(0, z, "reduction BP gradI"))
      return false;
    if (!vulkanGeneralIsFloat(z.elementType))
      return fail("reduction BP needs floating gradI");
    const int rank = in(0)->rankOf();
    std::vector<int64_t> axes;
    std::vector<VulkanGeneralOperand> checkInputs{g};
    const bool tensorAxes = numIn_ == 3 && in(2)->lengthOf() != 0;
    if (tensorAxes) {
      if (in(2)->lengthOf() > rank)
        return fail("reduction BP axes count exceeds rank");
      VulkanGeneralOperand a;
      if (!input(2, a, "reduction BP live axes")) return false;
      checkInputs.push_back(a);
    } else if (numIn_ == 2) {
      if (iArgCount() > rank) return fail("too many reduction BP axes");
      for (int i = 0; i < iArgCount(); ++i) {
        int64_t d;
        if (!normalizeAxis(iArg(i, 0), rank, d)) return fail("reduction BP axis outside rank");
        // Native geometry deduplicates axes, but scalar mean's divisor
        // multiplies the original list, including repeats.
        axes.push_back(d);
      }
    }
    // Empty tensor axes replace IArgs and mean reduce-all, as in adjustAxis.
    const bool all = !tensorAxes && axes.empty();
    const bool keep = slot_.args.numBArgs > 0 ? bArg(0, false) : tArg(0, 0) != 0;
    const bool meanScalar = mean && in(1)->isScalar();
    auto arrayText = [](const std::vector<int64_t>& values) {
      std::ostringstream s;
      s << "array<i64";
      for (size_t i = 0; i < values.size(); ++i) s << (i == 0 ? ": " : ", ") << values[i];
      s << ">";
      return s.str();
    };
    std::ostringstream attrs;
    attrs << ", nd4j.bp_shape = " << arrayText(z.shape)
          << ", nd4j.bp_axes = " << arrayText(axes)
          << ", nd4j.bp_tensor_axes = " << (tensorAxes ? "true" : "false")
          << ", nd4j.bp_all = " << (all ? "true" : "false")
          << ", nd4j.bp_keep = " << (keep ? "true" : "false")
          << ", nd4j.bp_rank = " << rank << " : i64"
          << ", nd4j.bp_grad_f_order = " << (in(1)->ordering() == 'f' ? "true" : "false")
          << ", nd4j.bp_scalar_broadcast = " << ((meanScalar || keep) && in(1)->lengthOf() == 1 ? "true" : "false")
          << ", nd4j.bp_mean_scalar = " << (meanScalar ? "true" : "false")
          << ", nd4j.bp_mean = " << (mean ? "true" : "false");
    if (keep && in(1)->lengthOf() != 1 && !meanScalar) {
      auto broadcast = g;
      if (!vulkanGeneralBroadcastTo(broadcast, z.shape))
        return fail("keepDims reduction BP gradO does not broadcast to gradI");
    }
    auto mask = scratch({static_cast<int64_t>(z.shape.size()) + 1}, "i32");
    plan.statusChecks.push_back({mask.index, "reduction BP invalid axes/gradO geometry: ", "", 4});
    // The native scalar branch reads e<double>() and divides before assign.
    // Use the available double arithmetic without requiring fp64 storage
    // for ordinary FLOAT/HALF/BFLOAT16 gradients on devices without fp64.
    const std::string acc = g.elementType == "f64" || z.elementType == "f64" ||
        (meanScalar && caps_.fp64) ? "f64" : "f32";
    if (!addStage(makeStage(kVulkanGeneralStageReduceBpCheck, "reduction BP controls",
                            checkInputs, {mask}, attrs.str(), acc), Launch::kSingle, 1, 0))
      return false;
    return addStage(makeStage(kVulkanGeneralStageReduceBp, "reduction BP broadcast",
                              {g, mask}, {z}, attrs.str(), acc),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  bool buildPolygamma() {
    if (numIn_ != 2 || numOut_ != 1 || iArgCount() != 0 || tArgCount() != 0 ||
        slot_.args.numBArgs != 0 || slot_.args.numDArgs != 0 || slot_.args.numSArgs != 0 ||
        !in(0)->isSameShape(in(1)) ||
        !out(0)->isSameShape(in(0)) || in(0)->dataType() != in(1)->dataType() ||
        out(0)->dataType() != in(0)->dataType()) return fail("polygamma same-mode geometry");
    if (out(0)->lengthOf() == 0) { plan.noOp = true; return true; }
    VulkanGeneralOperand n, x, z;
    if (!input(0, n, "polygamma order") || !input(1, x, "polygamma x") ||
        !output(0, z, "polygamma result")) return false;
    if (!vulkanGeneralIsFloat(z.elementType)) return fail("polygamma needs floating storage");
    auto status = scratch({1}, "i32");
    plan.statusChecks.push_back({status.index, "POLYGAMMA: n >= 0 and x > 0 required; invalid elements: ", "", 4});
    const std::string acc = z.elementType == "f64" ? "f64" : "f32";
    if (!addStage(makeStage(kVulkanGeneralStagePolygammaCheck, "polygamma domain",
                            {n, x}, {status}, "", acc), Launch::kSingle, 1, 0)) return false;
    return addStage(makeStage(kVulkanGeneralStagePolygamma, "polygamma equation",
                              {n, x, status}, {z}, "", acc),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  // ── matrix_band_part (generic/linalg/matrix_band_part.cpp) ──
  // One stage keeps x inside the band and zeroes the rest. Integer-argument
  // bounds are admitted here against the matrix extents (N = sizeAt(-2) for
  // the lower bound, M = sizeAt(-1) for the upper), as the op's REQUIRE_TRUEs
  // check them. Scalar bound tensors are read on the device on every execution
  // and replay: the stage leaves a rejected bound in its status word, writes
  // nothing to z, and the recorder raises the op's own message with the bound.
  bool buildMatrixBandPart() {
    const bool tensorBounds = numIn_ == 3;
    if ((numIn_ != 1 && !tensorBounds) || numOut_ != 1 || tArgCount() != 0 ||
        slot_.args.numBArgs != 0 || iArgCount() != (tensorBounds ? 0 : 2) ||
        in(0)->rankOf() < 2 || !out(0)->isSameShape(in(0)) ||
        out(0)->dataType() != in(0)->dataType()) {
      return fail("matrix_band_part geometry");
    }
    const int64_t rows = in(0)->sizeAt(-2);
    const int64_t columns = in(0)->sizeAt(-1);
    VulkanGeneralOperand x, z;
    if (!input(0, x, "matrix_band_part input") || !output(0, z, "matrix_band_part output")) {
      return false;
    }
    if (!tensorBounds) {
      const int64_t lower = iArg(0, 0);
      const int64_t upper = iArg(1, 0);
      // matrix_band_part.cpp raises before computing anything, lower bound
      // first; static bounds are known here, so the rejection is that error.
      if (lower >= 0 && lower >= rows) {
        return fail("matrix_band_part: lower diagonal count " + std::to_string(lower) +
                    " should be negative (keep all) or less than " + std::to_string(rows) + ".");
      }
      if (upper >= 0 && upper >= columns) {
        return fail("matrix_band_part: upper diagonal count " + std::to_string(upper) +
                    " should be negative (keep all) or less than " + std::to_string(columns) + ".");
      }
      std::ostringstream attrs;
      attrs << ", nd4j.band_lower = " << lower << " : i64, nd4j.band_upper = " << upper << " : i64";
      return addStage(makeStage(kVulkanGeneralStageMatrixBandPart, "matrix_band_part",
                                {x}, {z}, attrs.str()),
                      Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
    }
    for (int i = 1; i <= 2; ++i) {
      const sd::DataType type = in(i)->dataType();
      if (!in(i)->isScalar() || !DataTypeUtils::isZ(type) || DataTypeUtils::isB(type)) {
        return fail("matrix_band_part bounds must be integer scalars");
      }
    }
    VulkanGeneralOperand lower, upper;
    if (!input(1, lower, "matrix_band_part lower bound") ||
        !input(2, upper, "matrix_band_part upper bound")) {
      return false;
    }
    // e<LongType>: a 64-bit or UINT32 bound can exceed INT32_MAX, so the
    // comparison and the reported value need 64-bit status words.
    auto wide = [](sd::DataType type) {
      return type == sd::DataType::INT64 || type == sd::DataType::UINT64 ||
             type == sd::DataType::UINT32;
    };
    const bool wideStatus = wide(in(1)->dataType()) || wide(in(2)->dataType());
    if (wideStatus && !caps_.int64) {
      return fail("matrix_band_part 64-bit bounds need shaderInt64 on this device");
    }
    const std::string statusType = wideStatus ? "i64" : "i32";
    const int statusBytes = wideStatus ? 8 : 4;
    auto lowerStatus = scratch({1}, statusType);
    auto upperStatus = scratch({1}, statusType);
    // Native checks the lower bound first; status checks run in this order.
    plan.statusChecks.push_back({lowerStatus.index, "matrix_band_part: lower diagonal count ",
                                 " should be negative (keep all) or less than " +
                                     std::to_string(rows) + ".",
                                 statusBytes});
    plan.statusChecks.push_back({upperStatus.index, "matrix_band_part: upper diagonal count ",
                                 " should be negative (keep all) or less than " +
                                     std::to_string(columns) + ".",
                                 statusBytes});
    return addStage(makeStage(kVulkanGeneralStageMatrixBandPart, "matrix_band_part",
                              {x, lower, upper}, {z, lowerStatus, upperStatus}),
                    Launch::kGridStride, vulkanGeneralCount(z.shape), 0);
  }

  // ── distillation_kl_loss / _grad (helpers/cpu/distillation_kl_loss.cpp) ──
  // rows = the leading dims flattened, classes = the last dim; every payload
  // is addressed by its logical C-order linear index row * classes + c (the
  // CPU helper's e<double>() / p()). ROWS: one workgroup per row computes
  // log-softmax statistics at temperature T (and at T = 1 for the hard-label
  // CE when alpha < 1 and labels are given) plus the row's KL and CE terms;
  // LOSS folds them to alpha*T^2*mean(KL) + (1-alpha)*mean(CE); GRAD writes
  // dLdStudent = (alpha*T*(ps-pt) + (1-alpha)*(softmax(s)-onehot)) / batch and
  // dLdTeacher = alpha*T*pt*((log pt - log ps) - KL_row) / batch. AccT = f64
  // for f64 payloads, f32 otherwise (CUDA's AccT).
  bool buildDistillation(bool grad) {
    const std::string name = grad ? "distillation_kl_loss_grad" : "distillation_kl_loss";
    if (numIn_ < 2 || numIn_ > 3 || numOut_ != (grad ? 2 : 1)) {
      return fail(name + " takes student, teacher [, hardLabels] and returns " +
                  (grad ? "dLdStudent, dLdTeacher" : "the scalar loss"));
    }
    NDArray* sArray = in(0);
    NDArray* tArray = in(1);
    const int rank = sArray->rankOf();
    if (rank < 2 || rank > 3) {
      return fail(name + ": input rank must be 2 or 3, got " + std::to_string(rank));
    }
    const int64_t classes = sArray->sizeAt(rank - 1);
    if (classes <= 0) return fail(name + ": class dimension must be > 0");
    const int64_t rows =
        rank == 3 ? sArray->sizeAt(0) * sArray->sizeAt(1) : sArray->sizeAt(0);
    if (tArray->lengthOf() != sArray->lengthOf()) {
      return fail(name + ": teacher logits must have the student's length");
    }
    if (grad && (out(0)->lengthOf() != sArray->lengthOf() ||
                 out(1)->lengthOf() != sArray->lengthOf())) {
      return fail(name + ": dLdStudent and dLdTeacher must have the logits' length");
    }
    if (!grad && out(0)->lengthOf() != 1) return fail(name + ": the loss is a scalar");
    const double temperature = tArg(0, 4.0);
    const double alpha = tArg(1, 0.5);
    if (rows == 0) {
      if (grad) {
        plan.noOp = true;
        return true;
      }
      // 0 / 0 batch means: klLoss and ceLoss are NaN, so is the loss.
      VulkanGeneralOperand loss;
      if (!output(0, loss, name + " loss")) return false;
      return addFill(loss, fillFloatAttr(std::numeric_limits<double>::quiet_NaN(), loss),
                     name + " empty batch");
    }
    const bool ce = numIn_ > 2 && alpha < 1.0;
    VulkanGeneralOperand s, t, labels;
    if (!input(0, s, name + " student") || !input(1, t, name + " teacher")) return false;
    if (ce) {
      if (in(2)->lengthOf() < rows) {
        return fail(name + ": hardLabels has fewer than one label per row (" +
                    describeOperand(in(2)) + ")");
      }
      // Class ids are float or integer storage (the op's declared input types); a BOOL has no
      // class-index meaning.
      if (in(2)->isB()) return fail(name + ": hardLabels must be float or integer class ids");
      if (!input(2, labels, name + " hardLabels")) return false;
    }
    std::vector<VulkanGeneralOperand> outs;
    for (int o = 0; o < numOut_; ++o) {
      VulkanGeneralOperand operand;
      if (!output(o, operand, name + " output " + std::to_string(o))) return false;
      outs.push_back(operand);
    }
    bool wide = s.elementType == "f64" || t.elementType == "f64";
    for (const VulkanGeneralOperand& operand : outs) {
      wide = wide || operand.elementType == "f64";
    }
    for (const VulkanGeneralOperand* operand : {&s, &t}) {
      if (!vulkanGeneralIsFloat(operand->elementType)) {
        return fail(name + " logits must be floating point");
      }
    }
    if (wide && !caps_.int64) {
      return fail(name + ": f64 exp/log (binary64 expansion) need shaderInt64 on this device");
    }
    const std::string acc = wide ? "f64" : "f32";
    const int64_t accBytes = wide ? 8 : 4;
    std::ostringstream kd;
    kd << ", nd4j.kd_rows = " << rows << " : i64, nd4j.kd_classes = " << classes
       << " : i64, nd4j.kd_temperature = " << vulkanGeneralF64Literal(temperature)
       << ", nd4j.kd_alpha = " << vulkanGeneralF64Literal(alpha)
       << ", nd4j.kd_ce = " << (ce ? "true" : "false");
    VulkanGeneralOperand stats = scratch({rows, kVulkanGeneralKdStats}, acc);
    std::vector<VulkanGeneralOperand> rowIns{s, t};
    if (ce) rowIns.push_back(labels);
    if (!addStage(makeStage(kVulkanGeneralStageKdRows, name + " row statistics", rowIns,
                            {stats}, kd.str(), acc),
                  Launch::kPerWorkgroup, rows, 3 * accBytes)) {
      return false;
    }
    if (!grad) {
      return addStage(makeStage(kVulkanGeneralStageKdLoss, name + " batch mean", {stats},
                                outs, kd.str(), acc),
                      Launch::kSingle, 1, 2 * accBytes);
    }
    std::vector<VulkanGeneralOperand> gradIns{s, t, stats};
    if (ce) gradIns.push_back(labels);
    return addStage(makeStage(kVulkanGeneralStageKdGrad, name + " gradients", gradIns, outs,
                              kd.str(), acc),
                    Launch::kGridStride, rows * classes, 0);
  }

  // ── dot_product_attention_v2_bp (FlashAttentionHelper::backward4D) ───────
  // The op's views: every rank runs as [B, S, heads, width] (rank 3 = one
  // head, rank 2 = one batch and one head; a rank-4 call promotes flat
  // rank-3 K/V [B, KV, Hkv*D] to [B, KV, Hkv, D]) and the gradients are
  // written through the same views. P is the softmax of the forward logits
  // (input 5, read at its C-order index n = ((b*H + h)*Sq + q)*KV + k), or of
  // scale * Q K^T + bias + exclusion(vMask) under the right-aligned causal
  // mask; training dropout replays the forward keep mask (input 7) scaled by
  // 1/(1-p). Stages:
  //   ROWS  one workgroup per (b, h, q) row: dl = P * (dP - rowsum(dP * P))
  //         and pd = P * keepScaled (P without dropout), dP = (eps V^T) *
  //         keepScaled, into two AccT scratch rows of B*H*Sq*KV;
  //   DQ    dQ = (dl * scale) K;
  //   DKV   dK = (dl * scale)^T Q and dV = pd^T eps, each summed over the
  //         query heads sharing a kv head (one dispatch per gradient);
  //   DBIAS dl summed over the bias's broadcast dims, written through the
  //         ONNX flip; the unread key tail of a wider bias is 0.
  // AccT = f64 when any float payload is f64, f32 otherwise (CUDA's AccT).
  bool buildDotProductAttentionV2Bp() {
    const std::string name = "dot_product_attention_v2_bp";
    if (numIn_ < 7 || numIn_ > 11 || numOut_ < 3 || numOut_ > 4) {
      return fail(name + " takes 7..11 inputs and returns 3 or 4 gradients (numIn=" +
                  std::to_string(numIn_) + " numOut=" + std::to_string(numOut_) + ")");
    }
    // Absent optional inputs arrive as empty arrays (the op's null checks).
    auto given = [&](int i) {
      NDArray* a = in(i);
      return a != nullptr && !a->isEmpty() && a->lengthOf() > 0;
    };
    NDArray* qA = in(0);
    NDArray* vA = in(1);
    NDArray* kA = in(2);
    NDArray* eA = in(6);
    for (NDArray* a : {qA, vA, kA, eA}) {
      if (!a->isR()) {
        return fail(name + ": queries, keys, values and eps must be floating point (" +
                    describeOperand(a) + ")");
      }
    }
    NDArray* logitsA = given(5) ? in(5) : nullptr;
    NDArray* keepA = given(7) ? in(7) : nullptr;
    // A rank-0 scalar placeholder is a null value mask, as in the forward.
    NDArray* maskA =
        numIn_ > 9 && !in(9)->isEmpty() && in(9)->rankOf() != 0 ? in(9) : nullptr;
    NDArray* biasA = given(10) ? in(10) : nullptr;
    // dL/dBias is output 3 when the bias is given; an empty output 3 (or
    // only three outputs) requests no bias gradient.
    NDArray* dBiasA = biasA != nullptr && numOut_ > 3 && !out(3)->isEmpty() &&
                              out(3)->lengthOf() > 0
                          ? out(3)
                          : nullptr;

    const int rank = qA->rankOf();
    if (rank < 2 || rank > 4) {
      return fail(name + ": queries must be rank 2, 3 or 4 (" + describeOperand(qA) + ")");
    }
    for (NDArray* a : {kA, vA, eA}) {
      const int r = a->rankOf();
      if (r != rank && !(rank == 4 && a != eA && r == 3)) {
        return fail(name + ": keys, values and eps must have the query rank (rank-4 "
                           "queries also take flat rank-3 K/V) (" +
                    describeOperand(a) + ")");
      }
    }
    const sd::LongType batch = rank == 2 ? 1 : qA->sizeAt(0);
    const sd::LongType querySteps = qA->sizeAt(rank == 2 ? 0 : 1);
    const sd::LongType heads = rank == 4 ? qA->sizeAt(2) : 1;
    const sd::LongType headDim = qA->sizeAt(rank - 1);
    // [b, s, heads, width] of a K/V/eps operand as the op views it.
    auto geometry = [&](NDArray* a, std::vector<sd::LongType>& g) {
      if (rank == 2) {
        g = {1, a->sizeAt(0), 1, a->sizeAt(1)};
      } else if (rank == 3) {
        g = {a->sizeAt(0), a->sizeAt(1), 1, a->sizeAt(2)};
      } else if (a->rankOf() == 4) {
        g = {a->sizeAt(0), a->sizeAt(1), a->sizeAt(2), a->sizeAt(3)};
      } else {
        if (headDim < 1 || a->sizeAt(2) % headDim != 0) return false;
        g = {a->sizeAt(0), a->sizeAt(1), a->sizeAt(2) / headDim, headDim};
      }
      return true;
    };
    std::vector<sd::LongType> kg, vg, eg;
    if (!geometry(kA, kg) || !geometry(vA, vg) || !geometry(eA, eg)) {
      return fail(name + ": a flat rank-3 K/V width must be a multiple of the query "
                         "headDim " + std::to_string(headDim) + " (keys " +
                  describeOperand(kA) + ", values " + describeOperand(vA) + ")");
    }
    const sd::LongType kvSteps = kg[1];
    const sd::LongType kvHeads = kg[2];
    const sd::LongType valueDim = vg[3];
    if (heads < 1 || kvHeads < 1 || heads % kvHeads != 0) {
      return fail(name + ": needs at least one head and heads % kvHeads == 0 (queries " +
                  describeOperand(qA) + ", keys " + describeOperand(kA) + ")");
    }
    if (kg[0] != batch || kg[3] != headDim || vg[0] != batch || vg[1] != kvSteps ||
        vg[2] != kvHeads) {
      return fail(name + ": key/value must be [B, KV, Hkv, D] / [B, KV, Hkv, Dv] of the "
                         "queries (queries " + describeOperand(qA) + ", keys " +
                  describeOperand(kA) + ", values " + describeOperand(vA) + ")");
    }
    if (eg != std::vector<sd::LongType>{batch, querySteps, heads, valueDim}) {
      return fail(name + ": eps must be [B, Sq, H, Dv] (" + describeOperand(eA) + ")");
    }
    if (!out(0)->isSameShape(qA) || !out(1)->isSameShape(vA) || !out(2)->isSameShape(kA)) {
      return fail(name + ": dL/dq, dL/dv, dL/dk must have the q, v, k shapes");
    }
    for (int o = 0; o < 3; ++o) {
      if (!out(o)->isR()) return fail(name + ": gradients must be floating point");
    }

    // T_ARG (scale, dropout), B_ARG (useCausalMask, training).
    const double scaleArg = tArg(0, 1.0);
    const double drop = tArg(1, 0.0);
    if (!(drop >= 0.0 && drop <= 1.0)) {
      return fail(name + ": the dropout (drop) probability must be in [0, 1], got " +
                  std::to_string(drop));
    }
    const bool causal = bArg(0, false);
    const bool dropout = bArg(1, false) && drop > 0.0;
    // Config::scale is a float; backward4D resolves a non-positive one as
    // 1/sqrt(headDim) in double. An empty contraction (D = 0) never reads it.
    const float configScale = scaleArg > 0.0 ? static_cast<float>(scaleArg) : 0.0f;
    const double scale =
        configScale > 0.0f ? static_cast<double>(configScale)
        : headDim > 0      ? 1.0 / std::sqrt(static_cast<double>(headDim))
                           : 0.0;
    // keptWeightScale: 1/(1-p), 0 for p = 1 (every weight dropped).
    const double keepScale = drop < 1.0 ? 1.0 / (1.0 - drop) : 0.0;
    const sd::LongType aux = batch * heads * querySteps * kvSteps;
    if (dropout && (keepA == nullptr || keepA->lengthOf() != aux)) {
      return fail(name + ": dropout p = " + std::to_string(drop) +
                  " needs the forward's keep mask with [B, H, Sq, KV] = " +
                  std::to_string(aux) + " elements");
    }
    if (logitsA != nullptr && logitsA->lengthOf() != aux) {
      return fail(name + ": the forward logits must have [B, H, Sq, KV] = " +
                  std::to_string(aux) + " elements (" + describeOperand(logitsA) + ")");
    }
    bool biasFlipped = false;
    bool biasWider = false;
    std::vector<sd::LongType> biasRead;
    if (biasA != nullptr) {
      std::vector<sd::LongType> shape(biasA->shapeOf(), biasA->shapeOf() + biasA->rankOf());
      if (!vulkanDpaV2BiasRead(shape, biasA->lengthOf(), batch, heads, querySteps, kvSteps,
                               biasFlipped, biasWider, biasRead)) {
        return fail(name + ": attention bias does not broadcast to [B, H, " +
                    std::to_string(querySteps) + ", " + std::to_string(kvSteps) + "] (" +
                    describeOperand(biasA) + ")");
      }
      if (dBiasA != nullptr && (!dBiasA->isSameShape(biasA) || !dBiasA->isR())) {
        return fail(name + ": dL/dBias must be a float array of the bias's shape");
      }
    }
    // Without the forward logits the value mask joins the recompute.
    const bool useMask = logitsA == nullptr && maskA != nullptr;
    const bool useBias = logitsA == nullptr && biasA != nullptr;
    bool maskLifted = false;
    if (useMask) {
      std::vector<sd::LongType> shape;
      std::string detail;
      if (!vulkanDpaV2ValueMaskShape(maskA, rank, batch, heads, querySteps, kvSteps,
                                     maskLifted, shape, detail)) {
        return fail(name + " " + detail);
      }
    }
    bool wide = false;
    for (NDArray* a : {qA, vA, kA, eA, logitsA, biasA, out(0), out(1), out(2), dBiasA}) {
      wide = wide || (a != nullptr && a->dataType() == sd::DataType::DOUBLE);
    }
    if (wide && !caps_.int64) {
      return fail(name + ": f64 exp (binary64 expansion) needs shaderInt64 on this device");
    }
    const std::string acc = wide ? "f64" : "f32";
    const int64_t accBytes = wide ? 8 : 4;

    if (aux == 0) {
      // No (b, h, q, k) pair: every contraction is empty, so each non-empty
      // gradient - the bias gradient included - is 0.
      std::vector<int> zeroed;
      for (int o = 0; o < 3; ++o) {
        if (out(o)->lengthOf() > 0) zeroed.push_back(o);
      }
      if (dBiasA != nullptr) zeroed.push_back(3);
      if (zeroed.empty()) {
        plan.noOp = true;
        return true;
      }
      for (int o : zeroed) {
        VulkanGeneralOperand z;
        if (!output(o, z, name + " gradient " + std::to_string(o)) ||
            !addFill(z, fillFloatAttr(0.0, z), name + " empty attention")) {
          return false;
        }
      }
      return true;
    }

    VulkanGeneralOperand queryStorage;
    if (!typeOf(qA, queryStorage, name + " queries")) return false;
    auto unused = [&]() { return placeholder(queryStorage.elementType); };
    auto unitAxis = [](VulkanGeneralOperand& v, size_t axis) {
      v.shape.insert(v.shape.begin() + static_cast<std::ptrdiff_t>(axis), 1);
      v.strides.insert(v.strides.begin() + static_cast<std::ptrdiff_t>(axis), 0);
    };
    // [B, S, heads, width] of q / k / v / eps or a gradient: rank 2 gains the
    // unit batch and head axes, rank 3 the unit head axis, and a flat rank-3
    // K/V of a rank-4 call splits its last axis into [kvHeads, width].
    auto headView = [&](bool isOutput, int index, sd::LongType width,
                        VulkanGeneralOperand& v, const std::string& what) {
      if (!view(isOutput, index, v, what)) return false;
      if (rank == 2) {
        unitAxis(v, 0);
        unitAxis(v, 2);
      } else if (rank == 3) {
        unitAxis(v, 2);
      } else if (v.shape.size() == 3) {
        const int64_t inner = v.strides[2];
        v.shape = {v.shape[0], v.shape[1], v.shape[2] / width, width};
        v.strides = {v.strides[0], v.strides[1], inner * width, inner};
      }
      return checkSpan(v, what);
    };
    // The bias as backward4D reads it - flipped, the key axis limited to KV -
    // with biasShape4's unit axes: rank 3 [b, 1, q, k], 2 [1, 1, q, k],
    // 1 [1, 1, 1, k], 0 [1, 1, 1, 1]. The input bias and dL/dBias share it.
    auto biasView = [&](bool isOutput, int index, VulkanGeneralOperand& v,
                        const std::string& what) {
      if (!view(isOutput, index, v, what)) return false;
      const size_t br = static_cast<size_t>(biasA->rankOf());
      if (br == 0) {
        v.shape = {1, 1, 1, 1};
        v.strides = {0, 0, 0, 0};
        return checkSpan(v, what);
      }
      if (biasFlipped) {
        std::swap(v.shape[br - 2], v.shape[br - 1]);
        std::swap(v.strides[br - 2], v.strides[br - 1]);
      }
      v.shape[br - 1] = biasRead[br - 1];
      if (br == 3) {
        unitAxis(v, 1);
      } else {
        while (v.shape.size() < 4) unitAxis(v, 0);
      }
      return checkSpan(v, what);
    };

    const std::vector<int64_t> scores4 = {batch, heads, querySteps, kvSteps};
    VulkanGeneralOperand q4, k4, v4, e4, logits, keep, mask4, bias4;
    if (headDim > 0) {
      if (!headView(false, 0, headDim, q4, name + " queries") ||
          !headView(false, 2, headDim, k4, name + " keys")) {
        return false;
      }
    } else {
      q4 = unused();
      k4 = unused();
    }
    if (valueDim > 0) {
      if (!headView(false, 1, valueDim, v4, name + " values") ||
          !headView(false, 6, valueDim, e4, name + " eps")) {
        return false;
      }
    } else {
      v4 = unused();
      e4 = unused();
    }
    if (logitsA != nullptr) {
      if (!input(5, logits, name + " forward logits")) return false;
    } else {
      logits = unused();
    }
    if (dropout) {
      if (!input(7, keep, name + " dropout keep mask")) return false;
    } else {
      keep = unused();
    }
    if (useMask) {
      // keyMaskExclusionBias4D: [k] -> [1, 1, 1, k], [b, k] -> [b, 1, 1, k],
      // [b, q, k] -> [b, 1, q, k], rank 4 as is; then broadcast.
      if (!input(9, mask4, name + " value mask")) return false;
      if (maskLifted) unitAxis(mask4, 0);
      if (mask4.shape.size() == 2) {
        unitAxis(mask4, 1);
        unitAxis(mask4, 1);
      } else if (mask4.shape.size() == 3) {
        unitAxis(mask4, 1);
      }
      if (!vulkanGeneralBroadcastTo(mask4, scores4)) {
        return fail(name + ": value mask does not broadcast to [B, H, Sq, KV] (" +
                    describeOperand(maskA) + ")");
      }
    } else {
      mask4 = unused();
    }
    if (useBias) {
      if (!biasView(false, 10, bias4, name + " attention bias")) return false;
      if (!vulkanGeneralBroadcastTo(bias4, scores4)) {
        return fail(name + ": attention bias does not broadcast to [B, H, Sq, KV] (" +
                    describeOperand(biasA) + ")");
      }
    } else {
      bias4 = unused();
    }

    std::ostringstream attrs;
    attrs << ", nd4j.dpa2_batch = " << batch << " : i64, nd4j.dpa2_heads = " << heads
          << " : i64, nd4j.dpa2_kv_heads = " << kvHeads
          << " : i64, nd4j.dpa2_q_steps = " << querySteps
          << " : i64, nd4j.dpa2_kv_steps = " << kvSteps
          << " : i64, nd4j.dpa2_head_dim = " << headDim
          << " : i64, nd4j.dpa2_value_dim = " << valueDim
          << " : i64, nd4j.dpa2_scale = " << vulkanGeneralF64Literal(scale)
          << ", nd4j.dpa2_keep_scale = " << vulkanGeneralF64Literal(keepScale)
          << ", nd4j.dpa2_causal = " << (causal ? "true" : "false")
          << ", nd4j.dpa2_logits = " << (logitsA != nullptr ? "true" : "false")
          << ", nd4j.dpa2_dropout = " << (dropout ? "true" : "false")
          << ", nd4j.dpa2_value_mask = " << (useMask ? "true" : "false")
          << ", nd4j.dpa2_bias = " << (useBias ? "true" : "false");
    const std::string common = attrs.str();

    VulkanGeneralOperand pd = scratch({aux}, acc);
    VulkanGeneralOperand dl = scratch({aux}, acc);
    if (!addStage(makeStage(kVulkanGeneralStageDpa2Rows, name + " softmax rows",
                            {q4, k4, v4, e4, logits, keep, mask4, bias4}, {pd, dl}, common,
                            acc),
                  Launch::kPerWorkgroup, batch * heads * querySteps, accBytes)) {
      return false;
    }
    if (headDim > 0) {
      VulkanGeneralOperand dq4, dk4;
      if (!headView(true, 0, headDim, dq4, name + " dL/dq") ||
          !headView(true, 2, headDim, dk4, name + " dL/dk")) {
        return false;
      }
      if (!addStage(makeStage(kVulkanGeneralStageDpa2Dq, name + " dL/dq", {dl, k4}, {dq4},
                              common, acc),
                    Launch::kGridStride, vulkanGeneralCount(dq4.shape), 0) ||
          !addStage(makeStage(kVulkanGeneralStageDpa2Dkv, name + " dL/dk", {dl, q4}, {dk4},
                              common + ", nd4j.dpa2_value = false", acc),
                    Launch::kGridStride, vulkanGeneralCount(dk4.shape), 0)) {
        return false;
      }
    }
    if (valueDim > 0) {
      VulkanGeneralOperand dv4;
      if (!headView(true, 1, valueDim, dv4, name + " dL/dv") ||
          !addStage(makeStage(kVulkanGeneralStageDpa2Dkv, name + " dL/dv", {pd, e4}, {dv4},
                              common + ", nd4j.dpa2_value = true", acc),
                    Launch::kGridStride, vulkanGeneralCount(dv4.shape), 0)) {
        return false;
      }
    }
    if (dBiasA != nullptr) {
      if (biasWider) {
        // backward4D nullifies the whole gradient before writing the read
        // slice: keys past KV were never read by the forward.
        VulkanGeneralOperand whole;
        if (!output(3, whole, name + " dL/dBias") ||
            !addFill(whole, fillFloatAttr(0.0, whole), name + " dL/dBias unread keys")) {
          return false;
        }
      }
      VulkanGeneralOperand db4;
      if (!biasView(true, 3, db4, name + " dL/dBias")) return false;
      // Many terms per bias element (a broadcast bias) reduce with one
      // workgroup per element; few terms with one invocation per element.
      constexpr int64_t kGroupReduceTerms = 256;
      int64_t terms = 1;
      for (size_t d = 0; d < 4; ++d) {
        if (db4.shape[d] == 1) terms *= scores4[d];
      }
      const bool groupReduce = terms >= kGroupReduceTerms;
      if (!addStage(makeStage(kVulkanGeneralStageDpa2Dbias, name + " dL/dBias", {dl}, {db4},
                              common + ", nd4j.dpa2_group_reduce = " +
                                  (groupReduce ? "true" : "false"),
                              acc),
                    groupReduce ? Launch::kPerWorkgroup : Launch::kGridStride,
                    vulkanGeneralCount(db4.shape), groupReduce ? accBytes : 0)) {
        return false;
      }
    }
    return true;
  }

  // ── unique / unique_with_counts (helpers/cuda/unique.cu) ─────────────────
  // First-occurrence flags + scan + scatter (values in first-occurrence
  // order, each first occurrence's rank in posOf), then every element's rank
  // via its first occurrence. One output = the uniqueCount form.
  bool buildUnique() {
    NDArray* xArray = in(0);
    if (numOut_ == 1) {
      VulkanGeneralOperand count;
      if (!output(0, count, "unique count")) return false;
      if (xArray->lengthOf() == 0) {
        return addFill(count, fillIntegerAttr(0, count), "unique count of an empty input");
      }
      VulkanGeneralOperand x;
      if (!input(0, x, "unique x")) return false;
      return addStage(makeStage(kVulkanGeneralStageCompact, "unique count", {x}, {count},
                                ", nd4j.compact_mode = " +
                                    std::to_string(kVulkanGeneralCompactUnique) +
                                    " : i64, nd4j.compact_count = true, "
                                    "nd4j.compact_count_only = true"),
                      Launch::kSingle, 0, 4);
    }
    if (xArray->lengthOf() == 0) {
      plan.noOp = true;
      return true;
    }
    const bool withCounts = numOut_ >= 3;
    VulkanGeneralOperand x, values, indices, counts;
    if (!input(0, x, "unique x") || !output(0, values, "unique values") ||
        !output(1, indices, "unique indices")) {
      return false;
    }
    if (!vulkanGeneralFlatten(values)) return fail("unique values must be a vector");
    const int64_t n = vulkanGeneralCount(x.shape);
    if (vulkanGeneralCount(indices.shape) != n) {
      return fail("unique indices must hold one entry per input element");
    }
    VulkanGeneralOperand posOf = scratch({n}, "i32");
    std::vector<VulkanGeneralOperand> outs{values, posOf};
    std::string attrs =
        ", nd4j.compact_mode = " + std::to_string(kVulkanGeneralCompactUnique) + " : i64";
    if (withCounts) {
      if (!output(2, counts, "unique counts")) return false;
      if (!vulkanGeneralFlatten(counts)) return fail("unique counts must be a vector");
      outs.push_back(counts);
      attrs += ", nd4j.compact_with_counts = true";
    }
    if (!addStage(makeStage(kVulkanGeneralStageCompact, "unique values", {x}, outs, attrs),
                  Launch::kSingle, 0, 4)) {
      return false;
    }
    return addStage(makeStage(kVulkanGeneralStageUniqueIndices, "unique indices",
                              {x, posOf}, {indices}),
                    Launch::kGridStride, n, 0);
  }

  // ── listdiff (helpers/cuda/listdiff.cu) ──────────────────────────────────
  // Membership flags against keep + scan + scatter of the values absent from
  // keep and their positions. One output = the listDiffCount form.
  bool buildListDiff() {
    if (numIn_ < 2) return fail("listdiff takes values and keep");
    NDArray* valuesArray = in(0);
    NDArray* keepArray = in(1);
    const bool countOnly = numOut_ == 1;
    if (valuesArray->lengthOf() == 0) {
      if (!countOnly) {
        plan.noOp = true;
        return true;
      }
      VulkanGeneralOperand count;
      if (!output(0, count, "listdiff count")) return false;
      return addFill(count, fillIntegerAttr(0, count), "listdiff count of empty values");
    }
    VulkanGeneralOperand values, keep;
    if (!input(0, values, "listdiff values")) return false;
    std::string attrs =
        ", nd4j.compact_mode = " + std::to_string(kVulkanGeneralCompactListDiff) + " : i64";
    if (keepArray->lengthOf() == 0) {
      // A zero-byte keep list cannot be bound: every value is absent from it.
      keep = placeholder(values.elementType);
      attrs += ", nd4j.compact_keep_empty = true";
    } else if (!input(1, keep, "listdiff keep")) {
      return false;
    }
    if (countOnly) {
      VulkanGeneralOperand count;
      if (!output(0, count, "listdiff count")) return false;
      return addStage(makeStage(kVulkanGeneralStageCompact, "listdiff count", {values, keep},
                                {count},
                                attrs + ", nd4j.compact_count = true, "
                                        "nd4j.compact_count_only = true"),
                      Launch::kSingle, 0, 4);
    }
    VulkanGeneralOperand kept, positions;
    if (!output(0, kept, "listdiff output") || !output(1, positions, "listdiff indices")) {
      return false;
    }
    if (!vulkanGeneralFlatten(kept) || !vulkanGeneralFlatten(positions)) {
      return fail("listdiff outputs must be vectors");
    }
    return addStage(makeStage(kVulkanGeneralStageCompact, "listdiff", {values, keep},
                              {kept, positions}, attrs),
                    Launch::kSingle, 0, 4);
  }

  // A matrix operand [rows, cols] over the input's `rowDims` x `colDims`
  // (the CPU permute + reshape): a re-described view when both groups merge
  // and the payload is floating point, else one COPY of the permuted view
  // into a contiguous scratch (CUDA's permute/reshape/cast copy). Integer
  // and BOOL payloads pack into the accumulator type.
  bool matrixOperand(int index, const std::vector<int>& rowDims,
                     const std::vector<int>& colDims, const std::string& acc,
                     const std::string& label, VulkanGeneralOperand& result) {
    VulkanGeneralOperand v;
    if (!input(index, v, label)) return false;
    const bool floating = vulkanGeneralIsFloat(v.elementType) && !v.isBool;
    int64_t rows = 1;
    int64_t rowStride = 1;
    int64_t cols = 1;
    int64_t colStride = 1;
    if (floating && vulkanGeneralMergeDims(v, rowDims, rows, rowStride) &&
        vulkanGeneralMergeDims(v, colDims, cols, colStride)) {
      result = v;
      result.shape = {rows, cols};
      result.strides = {rowStride, colStride};
      return true;
    }
    rows = 1;
    cols = 1;
    std::vector<int> order;
    if (in(index)->rankOf() > 0) {
      for (int d : rowDims) {
        rows *= v.shape[static_cast<size_t>(d)];
        order.push_back(d);
      }
      for (int d : colDims) {
        cols *= v.shape[static_cast<size_t>(d)];
        order.push_back(d);
      }
    }
    VulkanGeneralOperand packed = scratch({rows, cols}, floating ? v.elementType : acc);
    if (!addCopy(vulkanGeneralPermuted(v, order), packed, label + " pack")) return false;
    result = packed;
    return true;
  }

  // GEMM stage: C[M,N] = A[M,K] x B[K,N] through the shared block matmul
  // (lowerBlockMatmulCarrier), scheduled by the matmul planner.
  bool addGemm(const VulkanGeneralOperand& a, const VulkanGeneralOperand& b,
               const VulkanGeneralOperand& c, const std::string& acc,
               const std::string& label) {
    for (const VulkanGeneralOperand* operand : {&a, &b, &c}) {
      if (!checkSpan(*operand, label)) return false;
      if (operand->shape.size() != 2) return fail(label + ": GEMM operands must be matrices");
    }
    const int64_t m = a.shape[0];
    const int64_t k = a.shape[1];
    const int64_t n = b.shape[1];
    if (b.shape[0] != k || c.shape[0] != m || c.shape[1] != n) {
      return fail(label + ": GEMM operand extents disagree");
    }
    if (c.isBool || !vulkanGeneralIsFloat(c.elementType)) {
      return fail(label + ": GEMM result must be floating point");
    }
    std::string attrs = ", nd4j.general_op = true, nd4j.general_stage = " +
                        std::to_string(kVulkanGeneralStageGemm) + " : i64";
    uint32_t gx = 1;
    uint32_t gy = 1;
    uint32_t gz = 1;
    if (!vulkanBroadcastMatmulCarrierPlan(1, m, n, k, a.strides[1] == 1, a.strides[0] == 1,
                                          b.strides[0] == 1, b.strides[1] == 1, caps_,
                                          attrs, gx, gy, gz, acc == "f64" ? 8 : 4)) {
      return fail(label + ": no block-matmul schedule fits this device");
    }
    if (gz != 1) return fail(label + ": block-matmul grid needs a third dimension");
    VulkanGeneralStage stage = makeStage(kVulkanGeneralStageGemm, label, {a, b}, {c},
                                         std::string(), acc);
    stage.attrs = attrs;
    stage.gx = gx;
    stage.gy = gy;
    plan.stages.push_back(std::move(stage));
    return true;
  }

  static bool anyF64(std::initializer_list<NDArray*> arrays) {
    for (NDArray* array : arrays) {
      if (array != nullptr && array->dataType() == sd::DataType::DOUBLE) return true;
    }
    return false;
  }

  // ── tensormmul (MmulHelper::tensorDot) ───────────────────────────────────
  // A permuted to [free.., contracted..] -> [M,K], B to [contracted..,
  // free..] -> [K,N], C = [freeA.., freeB..] as [M,N]; mixed float dtypes
  // load into the accumulator directly (the CPU's cast to the higher type).
  bool buildTensorMmul() {
    if (numIn_ < 2) return fail("tensormmul takes a and b");
    NDArray* a = in(0);
    NDArray* b = in(1);
    NDArray* c = out(0);
    const int aRank = a->rankOf();
    const int bRank = b->rankOf();
    const int64_t nA = iArg(0, -1);
    if (nA < 0 || iArgCount() < nA + 2) {
      return fail("tensormmul IArgs must be nA, axesA.., nB, axesB..");
    }
    const int64_t nB = iArg(nA + 1, -1);
    if (nB != nA || iArgCount() < nA + nB + 2) {
      return fail("tensormmul operands must contract the same number of axes");
    }
    std::vector<int> axesA;
    std::vector<int> axesB;
    std::vector<char> usedA(static_cast<size_t>(aRank), 0);
    std::vector<char> usedB(static_cast<size_t>(bRank), 0);
    for (int64_t e = 0; e < nA; ++e) {
      int64_t axisA = 0;
      int64_t axisB = 0;
      if (!normalizeAxis(static_cast<sd::LongType>(iArg(1 + e, 0)), aRank, axisA) ||
          !normalizeAxis(static_cast<sd::LongType>(iArg(nA + 2 + e, 0)), bRank, axisB) ||
          usedA[static_cast<size_t>(axisA)] || usedB[static_cast<size_t>(axisB)]) {
        return fail("tensormmul contraction axes are out of range or repeated");
      }
      if (a->sizeAt(static_cast<int>(axisA)) != b->sizeAt(static_cast<int>(axisB))) {
        return fail("tensormmul contracted extents differ");
      }
      usedA[static_cast<size_t>(axisA)] = 1;
      usedB[static_cast<size_t>(axisB)] = 1;
      axesA.push_back(static_cast<int>(axisA));
      axesB.push_back(static_cast<int>(axisB));
    }
    std::vector<int> freeA;
    std::vector<int> freeB;
    int64_t m = 1;
    int64_t n = 1;
    int64_t k = 1;
    for (int d = 0; d < aRank; ++d) {
      if (!usedA[static_cast<size_t>(d)]) {
        freeA.push_back(d);
        m *= a->sizeAt(d);
      } else {
        k *= a->sizeAt(d);
      }
    }
    for (int d = 0; d < bRank; ++d) {
      if (!usedB[static_cast<size_t>(d)]) {
        freeB.push_back(d);
        n *= b->sizeAt(d);
      }
    }
    const int cRank = c->rankOf();
    if (cRank != static_cast<int>(freeA.size() + freeB.size()) && !(cRank == 0 && m * n == 1)) {
      return fail("tensormmul output rank must be the free-dimension count");
    }
    if (c->lengthOf() != m * n) return fail("tensormmul output length must be M x N");
    VulkanGeneralOperand cv;
    if (!output(0, cv, "tensormmul c")) return false;
    if (cv.isBool || !vulkanGeneralIsFloat(cv.elementType)) {
      return fail("tensormmul output must be floating point");
    }
    const std::string acc = anyF64({a, b, c}) ? "f64" : "f32";
    if (a->lengthOf() == 0 || b->lengthOf() == 0) {
      // K == 0 (an empty M or N would make c empty): the product is zeros.
      return addFill(cv, fillFloatAttr(0.0, cv), "tensormmul empty contraction");
    }
    VulkanGeneralOperand am, bm;
    if (!matrixOperand(0, freeA, axesA, acc, "tensormmul a", am) ||
        !matrixOperand(1, axesB, freeB, acc, "tensormmul b", bm)) {
      return false;
    }
    if (am.shape[0] != m || am.shape[1] != k || bm.shape[0] != k || bm.shape[1] != n) {
      return fail("tensormmul matrix views disagree with M/K/N");
    }
    std::vector<int> cRows;
    std::vector<int> cCols;
    if (cRank > 0) {
      for (size_t p = 0; p < freeA.size(); ++p) cRows.push_back(static_cast<int>(p));
      for (size_t q = 0; q < freeB.size(); ++q) {
        cCols.push_back(static_cast<int>(freeA.size() + q));
      }
    }
    int64_t rows = 1;
    int64_t rowStride = 1;
    int64_t cols = 1;
    int64_t colStride = 1;
    if (vulkanGeneralMergeDims(cv, cRows, rows, rowStride) &&
        vulkanGeneralMergeDims(cv, cCols, cols, colStride)) {
      VulkanGeneralOperand cm = cv;
      cm.shape = {m, n};
      cm.strides = {rowStride, colStride};
      return addGemm(am, bm, cm, acc, "tensormmul GEMM");
    }
    VulkanGeneralOperand product = scratch({m, n}, acc);
    if (!addGemm(am, bm, product, acc, "tensormmul GEMM")) return false;
    return addCopy(product, cv, "tensormmul result copy");
  }

  // ── xw_plus_b (generic/nn/xw_plus_b.cpp) ─────────────────────────────────
  // xEff = x as [prod(leading), last] (transposed when aT), wEff = w (bT),
  // zEff = z as [prod(leading), last] (transposed when cT); zEff = xEff x
  // wEff, then zEff[m, n] += b[n] (addiRowVector).
  bool buildXwPlusB() {
    if (numIn_ < 3) return fail("xw_plus_b takes x, w and b");
    NDArray* xArray = in(0);
    NDArray* wArray = in(1);
    NDArray* bArray = in(2);
    NDArray* zArray = out(0);
    if (xArray->lengthOf() == 0 || wArray->lengthOf() == 0 || bArray->lengthOf() == 0) {
      plan.noOp = true;
      return true;
    }
    const bool aT = iArg(0, 0) == 1;
    const bool bT = iArg(1, 0) == 1;
    const bool cT = iArg(2, 0) == 1;
    const int xRank = xArray->rankOf();
    const int zRank = zArray->rankOf();
    if (xRank < 2) return fail("xw_plus_b x must have rank >= 2");
    if (wArray->rankOf() != 2) return fail("xw_plus_b w must have rank 2");
    if (zRank < 2 || (xRank == 2 && zRank != 2)) {
      return fail("xw_plus_b output must be a matrix (or reshape to one)");
    }
    VulkanGeneralOperand z;
    if (!output(0, z, "xw_plus_b z")) return false;
    if (z.isBool || !vulkanGeneralIsFloat(z.elementType)) {
      return fail("xw_plus_b output must be floating point");
    }
    const std::string acc = anyF64({xArray, wArray, zArray}) ? "f64" : "f32";
    std::vector<int> xRows;
    for (int d = 0; d < xRank - 1; ++d) xRows.push_back(d);
    VulkanGeneralOperand xm, wm;
    if (!matrixOperand(0, xRows, {xRank - 1}, acc, "xw_plus_b x", xm) ||
        !matrixOperand(1, {0}, {1}, acc, "xw_plus_b w", wm)) {
      return false;
    }
    if (aT) vulkanGeneralTranspose(xm);
    if (bT) vulkanGeneralTranspose(wm);
    const int64_t m = xm.shape[0];
    const int64_t k = xm.shape[1];
    const int64_t n = wm.shape[1];
    if (wm.shape[0] != k) return fail("xw_plus_b x and w inner dimensions disagree");
    if (bArray->lengthOf() != n) return fail("xw_plus_b bias length must equal the output columns");
    VulkanGeneralOperand bias;
    if (!input(2, bias, "xw_plus_b b")) return false;
    std::vector<int> zRows;
    for (int d = 0; d < zRank - 1; ++d) zRows.push_back(d);
    int64_t zRowCount = 1;
    for (int d : zRows) zRowCount *= z.shape[static_cast<size_t>(d)];
    const int64_t zColCount = z.shape[static_cast<size_t>(zRank - 1)];
    if ((cT && (zRowCount != n || zColCount != m)) ||
        (!cT && (zRowCount != m || zColCount != n))) {
      return fail("xw_plus_b output shape disagrees with x x w");
    }
    int64_t rows = 1;
    int64_t rowStride = 1;
    int64_t cols = 1;
    int64_t colStride = 1;
    if (vulkanGeneralMergeDims(z, zRows, rows, rowStride) &&
        vulkanGeneralMergeDims(z, {zRank - 1}, cols, colStride)) {
      VulkanGeneralOperand zm = z;
      zm.shape = {rows, cols};
      zm.strides = {rowStride, colStride};
      if (cT) vulkanGeneralTranspose(zm);
      return addGemm(xm, wm, zm, acc, "xw_plus_b GEMM") &&
             addStage(makeStage(kVulkanGeneralStageBiasAdd, "xw_plus_b bias", {bias}, {zm},
                                std::string(), acc),
                      Launch::kGridStride, m * n, 0);
    }
    // z cannot be re-described as a matrix: compute zEff in scratch, then
    // copy it out in z's C order (zEff^T when cT).
    VulkanGeneralOperand product = scratch({m, n}, acc);
    if (!addGemm(xm, wm, product, acc, "xw_plus_b GEMM") ||
        !addStage(makeStage(kVulkanGeneralStageBiasAdd, "xw_plus_b bias", {bias}, {product},
                            std::string(), acc),
                  Launch::kGridStride, m * n, 0)) {
      return false;
    }
    VulkanGeneralOperand source = product;
    if (cT) {
      source.shape = {n, m};
      source.strides = {1, n};
    }
    return addCopy(source, z, "xw_plus_b result copy");
  }

  // ── linear_copy (generic/shape/linear_copy.cpp) ──────────────────────────
  // DataBuffer::memcpy(out, in, 0, 0): min(in, out) bytes from offset 0 of
  // each buffer regardless of either array's view, moved as raw words of the
  // widest unit dividing the length (bit-exact for every dtype, FLOAT8
  // included).
  bool buildLinearCopy() {
    NDArray* src = in(0);
    NDArray* dst = out(0);
    DataBuffer* srcBuffer = src->dataBuffer();
    DataBuffer* dstBuffer = dst->dataBuffer();
    if (srcBuffer == nullptr || dstBuffer == nullptr) {
      return fail("linear_copy operand has no DataBuffer");
    }
    if (srcBuffer == dstBuffer) {
      plan.noOp = true;
      return true;
    }
    const int64_t bytes = std::min<int64_t>(static_cast<int64_t>(srcBuffer->getLenInBytes()),
                                            static_cast<int64_t>(dstBuffer->getLenInBytes()));
    if (bytes <= 0) {
      plan.noOp = true;
      return true;
    }
    int64_t unit = 0;
    if (bytes % 4 == 0) {
      unit = 4;
    } else if (bytes % 2 == 0 && caps_.storage16 && caps_.int16) {
      unit = 2;
    } else if (caps_.storage8) {
      unit = 1;
    }
    if (unit == 0) {
      return fail("a " + std::to_string(bytes) +
                  "-byte copy needs 8- or 16-bit storage access, which this device lacks");
    }
    const std::string type = "i" + std::to_string(unit * 8);
    auto raw = [&](VulkanGeneralSource source, NDArray* array) {
      VulkanGeneralOperand operand;
      operand.source = source;
      operand.index = 0;
      operand.elementType = type;
      operand.isUnsigned = true;
      operand.shape = {bytes / unit};
      operand.strides = {1};
      // The memref offset is array->offset() + delta: buffer start.
      operand.offsetDelta = -static_cast<int64_t>(array->offset());
      return operand;
    };
    return addCopy(raw(VulkanGeneralSource::kInput, src),
                   raw(VulkanGeneralSource::kOutput, dst), "linear_copy");
  }

  // ── legacy_shuffle (CUDA shuffleKernel.cu pack/unpackShuffleSlots) ───────
  // headers/legacy_indexing.h: IArgs [N, (dimCount, dims...) x N]; inputs
  // x [0, N), z [N, 2N), INT32 slot moves [2N, 3N); outputs x [0, N),
  // z [N, 2N). Moves are [sources..., destinations...] over the slot id space
  // [x slots..., z slots...] (helpers/ShuffleSlotPlan.h; NativeOps composes
  // the ordered swaps of ANY valid map on the host, so overlapping and chained
  // maps are exact). When x and z are one view (the in-place form) ids address
  // x slots only and output z receives output x.
  // Per array: a PACK of every moved slot into scratch (reading x and z), a
  // COPY of each input into its output when they are not one view, an UNPACK
  // into the outputs - pack and unpack grid-stride over all moved TAD
  // elements (moveCount * tadLength) - and, for one payload, a COPY of
  // output x into a distinct output z. A slot is a TAD, numbered in C order
  // over the non-TAD axes (TadPack's order), or one element of a rank-1 array.
  // Every operand is addressed through its own view (shape/strides/offset),
  // so TADs of strided views are exact.
  bool buildShuffle() {
    const int64_t arrayCount = iArg(0, 0);
    if (arrayCount <= 0 || numOut_ != 2 * arrayCount || numIn_ != 3 * arrayCount) {
      return fail("legacy_shuffle expects N x arrays, N z arrays, N slot-move "
                  "vectors and 2N outputs");
    }
    const int count = static_cast<int>(arrayCount);
    int64_t argumentOffset = 1;
    for (int a = 0; a < count; ++a) {
      const std::string label = "legacy_shuffle " + std::to_string(a);
      const int64_t dimensionCount = iArg(argumentOffset++, -1);
      if (dimensionCount <= 0 || argumentOffset + dimensionCount > iArgCount()) {
        return fail(label + ": missing or truncated dimension arguments");
      }
      NDArray* source = in(a);
      NDArray* zSource = in(count + a);
      NDArray* destination = out(a);
      NDArray* zDestination = out(count + a);
      NDArray* moves = in(2 * count + a);
      const int rank = source->rankOf();
      if (rank < 1) return fail(label + ": x must have rank >= 1");
      for (NDArray* other : {zSource, destination, zDestination}) {
        if (other->rankOf() != rank || other->dataType() != source->dataType()) {
          return fail(label + ": x, z and outputs must share rank and dtype");
        }
        for (int d = 0; d < rank; ++d) {
          if (other->sizeAt(d) != source->sizeAt(d)) {
            return fail(label + ": x, z and output shapes differ");
          }
        }
      }
      std::vector<char> isTadAxis(static_cast<size_t>(rank), 0);
      for (int64_t k = 0; k < dimensionCount; ++k) {
        const int64_t d = iArg(argumentOffset++, -1);
        if (d < 0 || d >= rank || isTadAxis[static_cast<size_t>(d)]) {
          return fail(label + ": dimension is outside the rank or repeated");
        }
        isTadAxis[static_cast<size_t>(d)] = 1;
      }
      if (moves->dataType() != sd::DataType::INT32 || moves->rankOf() > 1 ||
          moves->lengthOf() % 2 != 0) {
        return fail(label + ": slot moves must be an even-length INT32 vector");
      }
      if (source->lengthOf() == 0) continue;
      const bool onePayload = sameExactView(source, zSource);

      // [item axes..., TAD axes...]; rank 1 shuffles elements.
      std::vector<int> order;
      int itemRank = 1;
      if (rank == 1) {
        order = {0};
      } else {
        for (int d = 0; d < rank; ++d) {
          if (!isTadAxis[static_cast<size_t>(d)]) order.push_back(d);
        }
        itemRank = static_cast<int>(order.size());
        for (int d = 0; d < rank; ++d) {
          if (isTadAxis[static_cast<size_t>(d)]) order.push_back(d);
        }
      }

      VulkanGeneralOperand src, zSrc, dst, zDst;
      if (!input(a, src, label + " x") || !input(count + a, zSrc, label + " z") ||
          !output(a, dst, label + " x output") ||
          !output(count + a, zDst, label + " z output")) {
        return false;
      }
      for (const VulkanGeneralOperand* other : {&zSrc, &dst, &zDst}) {
        if (src.elementType != other->elementType ||
            src.isUnsigned != other->isUnsigned || src.isBool != other->isBool) {
          return fail(label + ": x, z and output storage differ");
        }
      }

      // Payload views [item axes..., TAD axes...]: x (and z) gathered from,
      // their outputs scattered into. One payload binds x alone.
      const VulkanGeneralOperand srcSlots = vulkanGeneralPermuted(src, order);
      const VulkanGeneralOperand zSrcSlots = vulkanGeneralPermuted(zSrc, order);
      const VulkanGeneralOperand dstSlots = vulkanGeneralPermuted(dst, order);
      const VulkanGeneralOperand zDstSlots = vulkanGeneralPermuted(zDst, order);
      int64_t itemCount = 1;
      for (int k = 0; k < itemRank; ++k) itemCount *= srcSlots.shape[static_cast<size_t>(k)];
      const int64_t tadLength = vulkanGeneralCount(srcSlots.shape) / std::max<int64_t>(itemCount, 1);
      const int64_t slotIds = onePayload ? itemCount : 2 * itemCount;
      const int64_t moveCount = moves->lengthOf() / 2;
      if (moveCount > slotIds) {
        return fail(label + ": more slot moves than slots");
      }

      // 1. PACK every moved slot from the inputs before any output is
      //    written, so outputs aliasing their inputs (NativeOps) are exact.
      VulkanGeneralOperand moveIds;
      VulkanGeneralOperand staged;
      std::string attrs;
      const int64_t work = moveCount * tadLength;
      if (moveCount > 0) {
        if (!input(2 * count + a, moveIds, label + " moves")) return false;
        if (moveIds.elementType != "i32" || moveIds.isBool) {
          return fail(label + ": slot moves need i32 storage");
        }
        staged = scratch({moveCount, tadLength}, src.elementType);
        staged.isUnsigned = src.isUnsigned;
        staged.isBool = src.isBool;
        attrs = ", nd4j.shuffle_item_rank = " + std::to_string(itemRank) + " : i64";
        std::vector<VulkanGeneralOperand> gatherIns{srcSlots};
        if (!onePayload) gatherIns.push_back(zSrcSlots);
        gatherIns.push_back(moveIds);
        if (!addStage(makeStage(kVulkanGeneralStageSlotGather, label + " pack",
                                gatherIns, {staged}, attrs),
                      Launch::kMovementGridStride, work, 0)) {
          return false;
        }
      }

      // 2. Outputs start as their inputs (no-op for the aliased NativeOps
      //    outputs).
      if (!sameExactView(source, destination) &&
          !addCopy(src, dst, label + " x copy")) {
        return false;
      }
      if (!onePayload && !sameExactView(zSource, zDestination) &&
          !addCopy(zSrc, zDst, label + " z copy")) {
        return false;
      }

      // 3. UNPACK into the destination slots (distinct ids, so no races).
      if (moveCount > 0) {
        std::vector<VulkanGeneralOperand> scatterOuts{dstSlots};
        if (!onePayload) scatterOuts.push_back(zDstSlots);
        if (!addStage(makeStage(kVulkanGeneralStageSlotScatter, label + " unpack",
                                {staged, moveIds}, scatterOuts, attrs),
                      Launch::kMovementGridStride, work, 0)) {
          return false;
        }
      }

      // 4. One payload: output z is output x.
      if (onePayload && !sameExactView(destination, zDestination) &&
          !addCopy(dst, zDst, label + " z result")) {
        return false;
      }
    }
    if (argumentOffset != iArgCount()) {
      return fail("legacy_shuffle: unexpected trailing dimension arguments");
    }
    if (plan.stages.empty()) plan.noOp = true;
    return true;
  }
};

static bool vulkanGeneralOpAdmitted(const NativeSlot& slot, NDArray** inputs,
                                    int numIn, NDArray** outputs, int numOut,
                                    const VulkanDeviceCaps& caps) {
  std::string emptyReason;
  if (vulkanEmptyOutputRejected(slot, inputs, numIn, outputs, numOut, emptyReason)) {
    return rejectAdmission(emptyReason);
  }
  if (VulkanSegmentRecorder::allOutputsEmpty(outputs, numOut)) return true;
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return rejectAdmission("general op: no catalog emitter");
  VulkanGeneralPlanner planner(*emitter, slot, inputs, numIn, outputs, numOut, caps);
  if (!planner.build()) {
    return rejectAdmission("general op " + slot.ident.opName + ": " + planner.reason);
  }
  return true;
}

}  // namespace

bool VulkanSegmentRecorder::recordGeneralOpStages(const NativeSlot& slot,
                                                  NDArray** inputs, int numIn,
                                                  NDArray** outputs, int numOut) {
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = "general op " + slot.ident.opName + ": " + cause;
    return false;
  };
  if (handle_ == nullptr) return fail("no replay handle");
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  if (caps == nullptr) return fail("no device capabilities on the replay handle");
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return fail("no catalog emitter bound to the slot");
  VulkanGeneralPlanner planner(*emitter, slot, inputs, numIn, outputs, numOut, *caps);
  if (!planner.build()) return fail(planner.reason);
  const VulkanGeneralPlan& plan = planner.plan;
  if (plan.noOp || plan.stages.empty()) {
    // Nothing to compute (empty indices, empty contraction inputs, ...):
    // CUDA returns before any launch. Its outputs were still uploaded before
    // that early return (prepareSpecialUse), so the caller's device-written
    // mark keeps their values. No binding reaches prepareReplayInputs here,
    // so a newer host value is pushed to the device now; otherwise the
    // untouched output would read back as stale device bytes.
    for (int o = 0; o < numOut; ++o) {
      NDArray* array = outputs[o];
      if (array == nullptr || array->lengthOf() == 0 ||
          array->dataBuffer() == nullptr) {
        continue;
      }
      try {
        if (!array->dataBuffer()->isSpecialActual()) {
          array->dataBuffer()->syncToSpecial(/*forceSync=*/true);
        }
      } catch (const std::exception& error) {
        return fail("no-op output " + std::to_string(o) +
                    " host-to-device sync failed: " + error.what());
      }
    }
    ++deliberateNoOps_;
    DSP_DIAG(GRAPH_REPLAY,
             "VulkanSegmentRecorder: general op=%s has nothing to compute, "
             "recorded as a no-op",
             slot.ident.opName.c_str());
    return true;
  }

  // Bind only the arrays a stage references (an empty listdiff keep list,
  // fill's shape input and linear_copy's shape input are never read).
  std::vector<char> inputUsed(static_cast<size_t>(numIn), 0);
  std::vector<char> outputUsed(static_cast<size_t>(numOut), 0);
  for (const VulkanGeneralStage& stage : plan.stages) {
    for (const auto* list : {&stage.ins, &stage.outs}) {
      for (const VulkanGeneralOperand& v : *list) {
        if (v.source == VulkanGeneralSource::kInput) {
          inputUsed[static_cast<size_t>(v.index)] = 1;
        }
        if (v.source == VulkanGeneralSource::kOutput) {
          outputUsed[static_cast<size_t>(v.index)] = 1;
        }
      }
    }
  }
  bindings_.reserve(bindings_.size() + static_cast<size_t>(numIn + numOut));
  std::vector<OperandBinding*> inputBindings(static_cast<size_t>(numIn), nullptr);
  std::vector<OperandBinding*> outputBindings(static_cast<size_t>(numOut), nullptr);
  for (int i = 0; i < numIn; ++i) {
    if (!inputUsed[static_cast<size_t>(i)]) continue;
    // Wiring tags, exactly recordOp()'s convention.
    int external = -1;
    int internal = -1;
    if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0) {
        external = -(source + 1);
      } else {
        internal = source;
      }
    }
    inputBindings[static_cast<size_t>(i)] = bindSamplerArray(inputs[i], false, external, internal);
    if (inputBindings[static_cast<size_t>(i)] == nullptr) {
      return fail("binding input " + std::to_string(i) + " failed: " + lastRecordFailureReason_);
    }
  }
  for (int o = 0; o < numOut; ++o) {
    if (!outputUsed[static_cast<size_t>(o)]) continue;
    outputBindings[static_cast<size_t>(o)] = bindSamplerArray(outputs[o], true, -1, -1);
    if (outputBindings[static_cast<size_t>(o)] == nullptr) {
      return fail("binding output " + std::to_string(o) + " failed: " +
                  lastRecordFailureReason_);
    }
  }

  // Op-owned scratch (winner flags, posOf ranks, layer-norm statistics,
  // packed GEMM operands and results): capacity reserved first, pointers
  // taken only after every allocation.
  tokenSamplerScratchBindings_.reserve(tokenSamplerScratchBindings_.size() +
                                       plan.scratchBytes.size());
  std::vector<int> scratchIndices;
  scratchIndices.reserve(plan.scratchBytes.size());
  for (int64_t bytes : plan.scratchBytes) {
    const int index = allocateScratchBuffer(static_cast<VkDeviceSize>(bytes),
                                            /*readBeforeWrite=*/false);
    if (index < 0) return fail("scratch allocation failed: " + lastRecordFailureReason_);
    scratchIndices.push_back(index);
  }
  std::vector<OperandBinding*> scratchBindings;
  scratchBindings.reserve(scratchIndices.size());
  for (int index : scratchIndices) {
    scratchBindings.push_back(&tokenSamplerScratchBindings_[static_cast<size_t>(index)]);
  }
  OperandBinding* placeholder = nullptr;
  if (plan.usesPlaceholder) {
    placeholder = placeholderBinding();
    if (placeholder == nullptr) {
      return fail("placeholder allocation failed: " + lastRecordFailureReason_);
    }
  }

  auto operandFor = [&](const VulkanGeneralOperand& v) {
    SamplerStageOperand operand;
    switch (v.source) {
      case VulkanGeneralSource::kInput:
        operand = realOperand(inputs[v.index], v.elementType,
                              inputBindings[static_cast<size_t>(v.index)]);
        break;
      case VulkanGeneralSource::kOutput:
        operand = realOperand(outputs[v.index], v.elementType,
                              outputBindings[static_cast<size_t>(v.index)]);
        break;
      case VulkanGeneralSource::kScratch:
        operand = scratchOperand(v.shape, v.elementType,
                                 scratchBindings[static_cast<size_t>(v.index)]);
        break;
      case VulkanGeneralSource::kPlaceholder:
        operand = scratchOperand(v.shape, v.elementType, placeholder);
        break;
    }
    operand.viewShape = v.shape;
    operand.viewStrides = v.strides;
    operand.viewOffsetDelta = v.offsetDelta;
    return operand;
  };

  const std::string hashText = std::to_string(static_cast<long long>(slot.ident.opHash));
  size_t dispatches = 0;
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const VulkanGeneralStage& stage = plan.stages[s];
    std::vector<SamplerStageOperand> ins;
    std::vector<SamplerStageOperand> outs;
    std::vector<OperandBinding*> operands;
    for (const VulkanGeneralOperand& v : stage.ins) {
      ins.push_back(operandFor(v));
      operands.push_back(ins.back().binding);
    }
    for (const VulkanGeneralOperand& v : stage.outs) {
      outs.push_back(operandFor(v));
      operands.push_back(outs.back().binding);
    }
    const bool pushConstant = !stage.pushWords.empty();
    const std::string mlir = emitStageCarrierModule(slot.ident.opHash, stage.acc, stage.attrs,
                                                    ins, outs, pushConstant);
    const std::string label = "general op " + slot.ident.opName + " stage " +
                              std::to_string(s) + " (" + stage.label + ")";
    // The key omits the stage position: stages whose carrier MLIR is
    // identical (every scatter SORT level, every LOCAL merge tail) share one
    // compiled pipeline; the cache keys on the MLIR text as well, so stages
    // that differ never collide.
    const std::string pipelineKey = "general:" + hashText + ":" + std::to_string(stage.stage);
    if (!pushConstant) {
      if (!recordCarrierStageDispatch(label, pipelineKey, mlir, stage.gx, stage.gy, operands)) {
        return false;
      }
      ++dispatches;
      continue;
    }
    // One dispatch per word, in order, sharing the stage's single pipeline.
    for (size_t w = 0; w < stage.pushWords.size(); ++w) {
      if (!recordCarrierStageDispatch(
              label + " pass " + std::to_string(w) + "/" + std::to_string(stage.pushWords.size()),
              pipelineKey, mlir, stage.gx, stage.gy, operands, {stage.pushWords[w]})) {
        return false;
      }
      ++dispatches;
    }
  }
  // Device status words (scatter checkIndices): read back after the op runs
  // and after every replay, once the whole op is recorded.
  for (const VulkanGeneralStatusCheck& check : plan.statusChecks) {
    if (check.scratchIndex < 0 ||
        static_cast<size_t>(check.scratchIndex) >= scratchIndices.size()) {
      return fail("status check names scratch " + std::to_string(check.scratchIndex) +
                  " outside the op's " + std::to_string(scratchIndices.size()));
    }
    registerReplayStatus(scratchIndices[static_cast<size_t>(check.scratchIndex)],
                         check.prefix, check.suffix, check.elementBytes);
  }
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: general op=%s recipe=%d stages=%d dispatches=%d scratch=%d",
           slot.ident.opName.c_str(), static_cast<int>(emitter->recipe),
           static_cast<int>(plan.stages.size()), static_cast<int>(dispatches),
           static_cast<int>(plan.scratchBytes.size()));
  return true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  END general op stages (VulkanLoweringContract::GENERAL_STAGES)
// ═════════════════════════════════════════════════════════════════════════════

// ═════════════════════════════════════════════════════════════════════════════
//  BEGIN convolution family (VulkanLoweringContract::CONVOLUTION)
//  conv1d/conv2d/conv3dnew (+bp), depthwise_conv2d (+bp), sconv2d (+bp),
//  deconv2d (+bp), im2col, im2col_bp, col2im, maxpool2d/avgpool2d (+bp),
//  resize_bilinear, resize_nearest_neighbor. Owned by the conv/pool/resize
//  workstream; the stage kernels are ConvolutionToSpirv in
//  VulkanOpLowerings.cpp.
// ═════════════════════════════════════════════════════════════════════════════
//
// The CUDA ConvolutionUtils design recorded as Vulkan dispatches:
//
//  * convolutions (helpers/cuda/convolutions_conv2d.cu, _conv3d.cu,
//    _depthwiseConv2d.cu, _sconv2d.cu, deconv2d.cpp): vol2col/im2col of the
//    input into an op-owned col scratch, then ONE shared block-matmul GEMM
//    (lowerBlockMatmulCarrier, planned with vulkanBroadcastMatmulCarrierPlan)
//    against the weights, then the addBias stage. The col scratch is laid out
//    in the weights' own memory order of (kernel taps, input channel), so the
//    GEMM reads both as matrices without the permute+dup CUDA performs; an
//    operand view that cannot be addressed as a matrix is packed by a COPY
//    stage (CUDA's permute+dup), a GEMM result that cannot be addressed in
//    place goes through an accumulator scratch and a COPY.
//  * backprops (convolutions_conv2dBP.cu, _depthwiseConv2dBP.cu, conv3d.cpp,
//    deconv2d.cpp): gradW = col^T x gradO, gradB = per-channel sum of gradO,
//    gradI = col2vol(gradO x W^T). col2vol is CUDA col2im's per-element
//    gather and overwrites every element, so no output is nullified first.
//  * pooling (convolutions_pooling2d.cu / _pooling2dBP.cu): direct
//    grid-stride kernels; the backprop gathers each gradI element's
//    contributions instead of CUDA's atomicAdd scatter (no portable float
//    atomics), with the same strict-`>` first-argmax rule.
//  * resize (image_resize.cu): direct grid-stride kernels with the CUDA
//    float scales; same-size resizes are CUDA's output.assign(input) COPY.
//
// Every non-GEMM kernel is a multi-invocation workgroup of the CUDA block
// size clamped to this device (vulkanWorkgroupSize(caps, 256)) with a
// grid-stride loop, grid = min(workgroups, 65535, maxComputeWorkGroupCount[0])
// baked as nd4j.conv_grid. Geometry comes from the slot's IArgs and is frozen
// per capture. Floating stages accumulate in f32 (f64 when any operand is
// double); integer pooling computes in the storage integer domain like the
// CUDA templates instantiated on an integer T.
namespace {

// Stage kinds; keep in sync with kConvStage* in VulkanOpLowerings.cpp.
constexpr int kVulkanConvStageVol2Col = 0;
constexpr int kVulkanConvStageCol2Vol = 1;
constexpr int kVulkanConvStageCopy = 2;
constexpr int kVulkanConvStageChannelSum = 3;
constexpr int kVulkanConvStagePool = 4;
constexpr int kVulkanConvStagePoolBp = 5;
constexpr int kVulkanConvStageResize = 6;
constexpr int kVulkanConvStageBias = 7;
constexpr int kVulkanConvStageGemm = 8;
// nd4j.conv_pool_mode (helpers/convolutions.h PoolingType).
constexpr int64_t kVulkanConvPoolMax = 0;
constexpr int64_t kVulkanConvPoolAvg = 1;
// nd4j.conv_divisor.
constexpr int64_t kVulkanConvDivisorCount = 0;
constexpr int64_t kVulkanConvDivisorKernel = 1;
constexpr int64_t kVulkanConvDivisorNone = 2;
// nd4j.conv_resize.
constexpr int64_t kVulkanConvResizeBilinear = 0;
constexpr int64_t kVulkanConvResizeNearest = 1;
constexpr int64_t kVulkanConvMaxGrid = 65535;
// The stage kernels address elements with 32-bit SPIR-V indices.
constexpr int64_t kVulkanConvIndexLimit = int64_t{1} << 31;

enum class VulkanConvOperand { INPUT, OUTPUT, SCRATCH };

// One stage operand: a (re-described) view of a caller array or of an
// op-owned scratch buffer. Strides are in elements of the underlying buffer;
// a real array's view keeps the array's own base offset.
struct VulkanConvView {
  VulkanConvOperand kind = VulkanConvOperand::INPUT;
  int index = -1;
  std::string elementType;
  std::string accumulatorType;
  bool isUnsigned = false;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  size_t rank() const { return shape.size(); }
};

struct VulkanConvStageSpec {
  int stage = 0;
  std::string label;
  std::string accTs;
  std::string attrs;
  std::vector<VulkanConvView> ins;
  std::vector<VulkanConvView> outs;
  uint32_t gx = 1;
  uint32_t gy = 1;
};

struct VulkanConvPlan {
  std::vector<int64_t> scratchBytes;
  std::vector<VulkanConvStageSpec> stages;
};

// Sliding-window geometry, CUDA ConvolutionUtils convention: output position
// o and tap k read input position o * stride - pad + k * dilation.
struct VulkanConvWindow {
  int spatial = 0;
  int64_t kernel[3] = {1, 1, 1};
  int64_t stride[3] = {1, 1, 1};
  int64_t pad[3] = {0, 0, 0};
  int64_t dilation[3] = {1, 1, 1};

  bool identity() const {
    for (int d = 0; d < spatial; ++d) {
      if (kernel[d] != 1 || stride[d] != 1 || pad[d] != 0) return false;
    }
    return true;
  }

  std::string attr() const {
    std::ostringstream text;
    text << ", nd4j.conv_window = array<i64: " << spatial;
    const int64_t* rows[4] = {kernel, stride, pad, dilation};
    for (const int64_t* row : rows) {
      for (int d = 0; d < spatial; ++d) text << ", " << row[d];
    }
    text << ">";
    return text.str();
  }
};

int64_t vulkanConvElementBytes(const std::string& type) {
  if (type == "f64" || type == "i64") return 8;
  if (type == "f32" || type == "i32") return 4;
  if (type == "f16" || type == "bf16" || type == "i16") return 2;
  return 1;
}

bool vulkanConvIsFloat(const std::string& type) {
  return type == "f16" || type == "bf16" || type == "f32" || type == "f64";
}

// The compute width of a storage type (accumulator TypeAttr of stages that
// do no arithmetic: COPY, nearest RESIZE).
std::string vulkanConvComputeType(const std::string& type) {
  if (type == "f64") return "f64";
  if (vulkanConvIsFloat(type)) return "f32";
  if (type == "i64") return "i64";
  return "i32";
}

int64_t vulkanConvProduct(const std::vector<int64_t>& shape) {
  int64_t total = 1;
  for (int64_t extent : shape) total *= extent;
  return total;
}

std::vector<int> vulkanConvIota(int count, int from = 0) {
  std::vector<int> axes;
  for (int i = 0; i < count; ++i) axes.push_back(from + i);
  return axes;
}

std::vector<int> vulkanConvJoin(std::vector<int> head, const std::vector<int>& tail) {
  head.insert(head.end(), tail.begin(), tail.end());
  return head;
}

// [0, rank-1, 1 .. rank-2]: channel-last -> channel-first.
std::vector<int> vulkanConvChannelFirstPerm(int rank) {
  std::vector<int> perm{0, rank - 1};
  for (int d = 1; d < rank - 1; ++d) perm.push_back(d);
  return perm;
}

// [0, 2 .. rank-1, 1]: channel-first -> channel-last.
std::vector<int> vulkanConvChannelLastPerm(int rank) {
  std::vector<int> perm{0};
  for (int d = 2; d < rank; ++d) perm.push_back(d);
  perm.push_back(1);
  return perm;
}

// [1, 0, 2 .. rank-1]: channel-first [b, C, ...] -> [C, b, ...].
std::vector<int> vulkanConvChannelMajorPerm(int rank) {
  std::vector<int> perm{1, 0};
  for (int d = 2; d < rank; ++d) perm.push_back(d);
  return perm;
}

VulkanConvView vulkanConvPermute(const VulkanConvView& view,
                                 const std::vector<int>& perm) {
  VulkanConvView out = view;
  out.shape.assign(perm.size(), 1);
  out.strides.assign(perm.size(), 1);
  for (size_t i = 0; i < perm.size(); ++i) {
    out.shape[i] = view.shape[static_cast<size_t>(perm[i])];
    out.strides[i] = view.strides[static_cast<size_t>(perm[i])];
  }
  return out;
}

// Collapse consecutive axis groups (`counts` axes each, in order) into one
// axis each. Unit axes are skipped; consecutive non-unit axes must nest
// exactly (outer stride == inner stride * inner extent). The merged stride is
// the innermost non-unit axis's.
bool vulkanConvMerge(const VulkanConvView& view, const std::vector<int>& counts,
                     VulkanConvView& merged) {
  merged = view;
  merged.shape.clear();
  merged.strides.clear();
  size_t axis = 0;
  for (int count : counts) {
    if (count < 0 || axis + static_cast<size_t>(count) > view.rank()) return false;
    int64_t extent = 1;
    int64_t stride = 1;
    int64_t expected = -1;
    for (int j = count - 1; j >= 0; --j) {
      const size_t a = axis + static_cast<size_t>(j);
      if (view.shape[a] == 1) continue;
      if (expected >= 0 && view.strides[a] != expected) return false;
      if (expected < 0) stride = view.strides[a];
      expected = view.strides[a] * view.shape[a];
      extent *= view.shape[a];
    }
    merged.shape.push_back(extent);
    merged.strides.push_back(stride);
    axis += static_cast<size_t>(count);
  }
  return axis == view.rank();
}

// Split `axis` into [outer, inner] (row-major: index = o * inner + i).
VulkanConvView vulkanConvSplit(const VulkanConvView& view, size_t axis,
                               int64_t outer, int64_t inner) {
  VulkanConvView out = view;
  const int64_t stride = view.strides[axis];
  out.shape[axis] = outer;
  out.strides[axis] = stride * inner;
  out.shape.insert(out.shape.begin() + static_cast<std::ptrdiff_t>(axis) + 1, inner);
  out.strides.insert(out.strides.begin() + static_cast<std::ptrdiff_t>(axis) + 1, stride);
  return out;
}

VulkanConvView vulkanConvInsertAxis(const VulkanConvView& view, size_t axis,
                                    int64_t extent, int64_t stride) {
  VulkanConvView out = view;
  out.shape.insert(out.shape.begin() + static_cast<std::ptrdiff_t>(axis), extent);
  out.strides.insert(out.strides.begin() + static_cast<std::ptrdiff_t>(axis), stride);
  return out;
}

// `axes` ordered from the largest stride to the smallest (stable): the order
// they are laid out in memory.
std::vector<int> vulkanConvStrideOrder(const VulkanConvView& view,
                                       std::vector<int> axes) {
  std::stable_sort(axes.begin(), axes.end(), [&](int a, int b) {
    return view.strides[static_cast<size_t>(a)] > view.strides[static_cast<size_t>(b)];
  });
  return axes;
}

int64_t vulkanConvEffectiveKernel(int64_t k, int64_t d) { return (k - 1) * d + 1; }

// conv1d / conv2d / conv2d_bp (helpers/cuda/convolutions_conv2d.cu): SAME is
// half the total pad clamped at 0 (top/left; the extra bottom/right tap reads
// out of bounds as zero), CAUSAL is (k-1)*d (left only), VALID the IArg pad.
int64_t vulkanConvPad(int64_t mode, int64_t argPad, int64_t in, int64_t out,
                      int64_t k, int64_t s, int64_t d) {
  if (mode == 1) {
    return std::max<int64_t>(0, (out - 1) * s + vulkanConvEffectiveKernel(k, d) - in) / 2;
  }
  if (mode == 2) return (k - 1) * d;
  return argPad;
}

// ConvolutionUtils::calcPadding2D SAME branch: truncating, never clamped.
int64_t vulkanConvSamePad(int64_t in, int64_t out, int64_t k, int64_t s, int64_t d) {
  return ((out - 1) * s + vulkanConvEffectiveKernel(k, d) - in) / 2;
}

// ConvolutionUtils::calcPadding3D: VALID 0; SAME halves the total pad and,
// when the remainder is odd, recomputes it with the output extent less one.
int64_t vulkanConvPad3D(int64_t mode, int64_t in, int64_t out, int64_t k,
                        int64_t s, int64_t d) {
  if (mode == 0) return 0;
  const int64_t eK = vulkanConvEffectiveKernel(k, d);
  int64_t o = out;
  int64_t p = ((o - 1) * s + eK - in) / 2;
  const int64_t back = (o - 1) * s + eK - in - p;
  if (back != p) {
    o -= 1;
    p = ((o - 1) * s + eK - in) / 2;
  }
  return p;
}

// ConvolutionUtils::calcPaddingDeconv2D SAME branch.
int64_t vulkanConvDeconvPad(int64_t in, int64_t out, int64_t k, int64_t s, int64_t d) {
  return ((in - 1) * s + vulkanConvEffectiveKernel(k, d) - out) / 2;
}

// Weight-format permutation to the logical [k.., iC, oC] order
// (ConvolutionUtils::expectWeightsShape): 0 [k.., iC, oC], 1 [oC, iC, k..],
// 2 [oC, k.., iC]. deconv2d's [k.., oC, iC] / [iC, oC, k..] / [iC, k.., oC]
// and depthwise's [k.., iC, mC] / [mC, iC, k..] / [mC, k.., iC] permute the
// same way.
bool vulkanConvWeightPerm(int spatial, int64_t wFormat, std::vector<int>& perm) {
  perm.clear();
  if (wFormat == 0) {
    perm = vulkanConvIota(spatial + 2);
  } else if (wFormat == 1) {
    perm = vulkanConvIota(spatial, 2);
    perm.push_back(1);
    perm.push_back(0);
  } else if (wFormat == 2) {
    perm = vulkanConvIota(spatial + 1, 1);
    perm.push_back(0);
  } else {
    return false;
  }
  return true;
}

// The max-pool seed -DataTypeUtils::max<T>() of the input dtype T (CUDA's
// `T max = -DataTypeUtils::max<T>()`; for an unsigned T the negation wraps to
// 1). A float domain bakes it as an f64 FloatAttr, an integer domain as i64.
bool vulkanConvPoolLowest(sd::DataType type, bool floatDomain, std::string& attr) {
  double floatValue = 0.0;
  int64_t intValue = 0;
  bool isFloatType = false;
  switch (type) {
    case sd::DataType::HALF:
      floatValue = -static_cast<double>(DataTypeUtils::max<float16>());
      isFloatType = true;
      break;
    case sd::DataType::BFLOAT16:
      floatValue = -static_cast<double>(DataTypeUtils::max<bfloat16>());
      isFloatType = true;
      break;
    case sd::DataType::FLOAT32:
      floatValue = -static_cast<double>(DataTypeUtils::max<float>());
      isFloatType = true;
      break;
    case sd::DataType::DOUBLE:
      floatValue = -DataTypeUtils::max<double>();
      isFloatType = true;
      break;
    case sd::DataType::INT8:
      intValue = -static_cast<int64_t>(std::numeric_limits<int8_t>::max());
      break;
    case sd::DataType::INT16:
      intValue = -static_cast<int64_t>(std::numeric_limits<int16_t>::max());
      break;
    case sd::DataType::INT32:
      intValue = -static_cast<int64_t>(std::numeric_limits<int32_t>::max());
      break;
    case sd::DataType::INT64:
      intValue = -std::numeric_limits<int64_t>::max();
      break;
    case sd::DataType::UINT8:
    case sd::DataType::UINT16:
    case sd::DataType::UINT32:
    case sd::DataType::UINT64:
      intValue = 1;
      break;
    default:
      return false;
  }
  if (floatDomain) {
    attr = ", nd4j.conv_lowest = " +
           mlirFloatLiteral(isFloatType ? floatValue : static_cast<double>(intValue)) +
           " : f64";
  } else {
    if (isFloatType) return false;
    attr = ", nd4j.conv_lowest = " + std::to_string(static_cast<long long>(intValue)) +
           " : i64";
  }
  return true;
}

std::string vulkanConvShapeText(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t d = 0; d < shape.size(); ++d) {
    text += (d != 0 ? ", " : "") + std::to_string(static_cast<long long>(shape[d]));
  }
  return text + "]";
}

// Builds the stage plan of one CONVOLUTION op. Admission
// (vulkanConvolutionAdmitted) and recording (recordConvolutionStages) run the
// same planner, so every op admitted records exactly the planned stages.
struct VulkanConvPlanner {
  const VulkanKernelEmitterInfo& emitter;
  const NativeSlot& slot;
  NDArray** inputs;
  int numIn;
  NDArray** outputs;
  int numOut;
  const VulkanDeviceCaps& caps;
  VulkanConvPlan plan;
  std::string reason;
  int64_t workgroup = 1;

  VulkanConvPlanner(const VulkanKernelEmitterInfo& emitterInfo,
                    const NativeSlot& nativeSlot, NDArray** in, int inCount,
                    NDArray** out, int outCount, const VulkanDeviceCaps& deviceCaps)
      : emitter(emitterInfo), slot(nativeSlot), inputs(in), numIn(inCount),
        outputs(out), numOut(outCount), caps(deviceCaps),
        workgroup(vulkanWorkgroupSize(deviceCaps, 256)) {}

  bool fail(const std::string& why) {
    if (reason.empty()) reason = why;
    return false;
  }

  // ── Arguments ─────────────────────────────────────────────────────────────
  int numI() const { return slot.args.iArgs != nullptr ? slot.args.numIArgs : 0; }
  int64_t iArg(int i, int64_t fallback = 0) const {
    return i < numI() ? static_cast<int64_t>(slot.args.iArgs[i]) : fallback;
  }
  bool bArg(int i) const {
    return slot.args.bArgs != nullptr && i < slot.args.numBArgs && slot.args.bArgs[i];
  }
  double tArg(int i, double fallback) const {
    return slot.args.tArgs != nullptr && i < slot.args.numTArgs ? slot.args.tArgs[i]
                                                                : fallback;
  }
  NDArray* input(int i) const {
    return inputs != nullptr && i >= 0 && i < numIn ? inputs[i] : nullptr;
  }
  NDArray* output(int i) const {
    return outputs != nullptr && i >= 0 && i < numOut ? outputs[i] : nullptr;
  }

  // ── Views ─────────────────────────────────────────────────────────────────
  bool view(VulkanConvOperand kind, int index, VulkanConvView& v) {
    NDArray* array = kind == VulkanConvOperand::INPUT ? input(index) : output(index);
    const std::string role =
        std::string(kind == VulkanConvOperand::INPUT ? "input " : "output ") +
        std::to_string(index);
    if (array == nullptr || array->dataBuffer() == nullptr) {
      return fail(role + " is missing");
    }
    if (array->isEmpty() || array->lengthOf() <= 0) return fail(role + " is empty");
    v = VulkanConvView{};
    v.kind = kind;
    v.index = index;
    if (!selectMlirScalarTypes(array->dataType(), caps, v.elementType,
                               v.accumulatorType, v.isUnsigned)) {
      return fail(role + " dtype has no Vulkan storage ABI on this device (" +
                  describeOperand(array) + ")");
    }
    if (array->dataType() == sd::DataType::FLOAT8 ||
        array->dataType() == sd::DataType::FLOAT8_E5M2 ||
        DataTypeUtils::isB(array->dataType())) {
      return fail(role + " dtype is outside the CUDA convolution/pooling/resize "
                  "dispatch lists (" + describeOperand(array) + ")");
    }
    const int rank = array->rankOf();
    const sd::LongType* strides = shape::stride(array->shapeInfo());
    int64_t span = static_cast<int64_t>(array->offset());
    for (int d = 0; d < rank; ++d) {
      v.shape.push_back(static_cast<int64_t>(array->sizeAt(d)));
      v.strides.push_back(static_cast<int64_t>(strides[d]));
      span += (v.shape.back() - 1) * std::abs(v.strides.back());
    }
    if (rank == 0) {
      v.shape = {1};
      v.strides = {1};
    }
    if (span >= kVulkanConvIndexLimit) {
      return fail(role + " spans more than 2^31 elements");
    }
    return true;
  }

  bool requireRank(const VulkanConvView& v, size_t rank, const std::string& what) {
    if (v.rank() != rank) {
      return fail(what + " must have rank " + std::to_string(rank) + ", got " +
                  vulkanConvShapeText(v.shape));
    }
    return true;
  }

  bool requireFloat(const VulkanConvView& v, const std::string& what) {
    if (!vulkanConvIsFloat(v.elementType)) {
      return fail(what + " must be a floating-point array (" + v.elementType + ")");
    }
    return true;
  }

  // A rank <= 2 vector of `length` elements (bias / gradB), as one axis.
  bool vectorView(VulkanConvOperand kind, int index, int64_t length,
                  const std::string& what, VulkanConvView& v) {
    VulkanConvView raw;
    if (!view(kind, index, raw)) return false;
    NDArray* array = kind == VulkanConvOperand::INPUT ? input(index) : output(index);
    if (array->rankOf() > 2 || vulkanConvProduct(raw.shape) != length) {
      return fail(what + " must be rank <= 2 with " + std::to_string(length) +
                  " elements, got " + vulkanConvShapeText(raw.shape));
    }
    if (!vulkanConvMerge(raw, {static_cast<int>(raw.rank())}, v)) {
      return fail(what + " is not addressable as a vector");
    }
    return true;
  }

  VulkanConvView scratch(const std::vector<int64_t>& shape,
                         const std::vector<int>& physical,
                         const std::string& elementType) {
    VulkanConvView v;
    v.kind = VulkanConvOperand::SCRATCH;
    v.index = static_cast<int>(plan.scratchBytes.size());
    v.elementType = elementType;
    v.accumulatorType = vulkanConvComputeType(elementType);
    v.shape = shape;
    v.strides.assign(shape.size(), 1);
    int64_t running = 1;
    for (size_t i = physical.size(); i-- > 0;) {
      const size_t axis = static_cast<size_t>(physical[i]);
      v.strides[axis] = running;
      running *= shape[axis];
    }
    int64_t bytes = running * vulkanConvElementBytes(elementType);
    bytes = (bytes + 3) / 4 * 4;
    plan.scratchBytes.push_back(bytes);
    return v;
  }

  std::string floatAcc(std::initializer_list<const VulkanConvView*> views) const {
    for (const VulkanConvView* v : views) {
      if (v != nullptr && v->elementType == "f64") return "f64";
    }
    return "f32";
  }

  // ── Stages ────────────────────────────────────────────────────────────────
  uint32_t gridFor(int64_t workgroups) const {
    int64_t grid = std::min<int64_t>(workgroups, kVulkanConvMaxGrid);
    const uint32_t limitX = caps.maxComputeWorkGroupCount[0];
    if (limitX != 0) grid = std::min<int64_t>(grid, static_cast<int64_t>(limitX));
    return static_cast<uint32_t>(std::max<int64_t>(grid, 1));
  }

  bool checkOperand(const VulkanConvView& v, const std::string& label) {
    if (v.rank() == 0 || v.shape.size() != v.strides.size()) {
      return fail(label + ": malformed operand view");
    }
    int64_t total = 1;
    int64_t span = 0;
    for (size_t d = 0; d < v.rank(); ++d) {
      if (v.shape[d] < 1) return fail(label + ": empty operand dimension");
      total *= v.shape[d];
      span += (v.shape[d] - 1) * std::abs(v.strides[d]);
      if (total >= kVulkanConvIndexLimit || span >= kVulkanConvIndexLimit) {
        return fail(label + ": operand exceeds the 2^31-element index range");
      }
    }
    return true;
  }

  bool push(VulkanConvStageSpec spec) {
    for (const auto* list : {&spec.ins, &spec.outs}) {
      for (const VulkanConvView& v : *list) {
        if (!checkOperand(v, spec.label)) return false;
      }
    }
    plan.stages.push_back(std::move(spec));
    return true;
  }

  // A grid-stride stage over `items` work items.
  bool launch(int stage, const std::string& label, const std::string& acc,
              const std::string& attrs, std::vector<VulkanConvView> ins,
              std::vector<VulkanConvView> outs, int64_t items) {
    VulkanConvStageSpec spec;
    spec.stage = stage;
    spec.label = label;
    spec.accTs = acc;
    const uint32_t grid = gridFor((items + workgroup - 1) / workgroup);
    spec.attrs = attrs + ", nd4j.workgroup_size = " + std::to_string(workgroup) +
                 " : i64, nd4j.conv_grid = " + std::to_string(grid) + " : i64";
    spec.ins = std::move(ins);
    spec.outs = std::move(outs);
    spec.gx = grid;
    return push(std::move(spec));
  }

  bool copy(const VulkanConvView& src, const VulkanConvView& dst,
            const std::string& label) {
    if (src.shape != dst.shape) {
      return fail(label + ": copy views disagree " + vulkanConvShapeText(src.shape) +
                  " vs " + vulkanConvShapeText(dst.shape));
    }
    return launch(kVulkanConvStageCopy, label, vulkanConvComputeType(dst.elementType),
                  src.isUnsigned ? ", nd4j.conv_unsigned = true" : "", {src}, {dst},
                  vulkanConvProduct(dst.shape));
  }

  // A contiguous copy of `src` laid out in `physical` axis order
  // (ConvolutionUtils' permute + dup before mmul).
  bool pack(const VulkanConvView& src, const std::vector<int>& physical,
            const std::string& label, VulkanConvView& packed) {
    packed = scratch(src.shape, physical, src.elementType);
    packed.isUnsigned = src.isUnsigned;
    return copy(src, packed, label);
  }

  // `src` permuted by `perm` and merged into `counts` axis groups; packed
  // into that order first when the view does not merge.
  bool matrixOperand(const VulkanConvView& src, const std::vector<int>& perm,
                     const std::vector<int>& counts, const std::string& label,
                     VulkanConvView& matrix, VulkanConvView* arranged = nullptr) {
    VulkanConvView permuted = vulkanConvPermute(src, perm);
    if (vulkanConvMerge(permuted, counts, matrix)) {
      if (arranged != nullptr) *arranged = permuted;
      return true;
    }
    VulkanConvView packed;
    if (!pack(src, perm, label + " pack", packed)) return false;
    permuted = vulkanConvPermute(packed, perm);
    if (arranged != nullptr) *arranged = permuted;
    return vulkanConvMerge(permuted, counts, matrix) ||
           fail(label + ": packed operand does not form a matrix");
  }

  // A GEMM result onto `dst` permuted by `perm` and merged into `counts`.
  // When that view does not merge the GEMM writes a contiguous accumulator
  // scratch that finishTarget() unpacks with a COPY.
  struct Target {
    VulkanConvView matrix;
    VulkanConvView dest;
    VulkanConvView buffer;
    bool unpack = false;
  };

  bool target(const VulkanConvView& dst, const std::vector<int>& perm,
              const std::vector<int>& counts, const std::string& acc,
              const std::string& label, Target& t) {
    t.dest = vulkanConvPermute(dst, perm);
    t.unpack = false;
    if (vulkanConvMerge(t.dest, counts, t.matrix)) return true;
    t.buffer = scratch(t.dest.shape, vulkanConvIota(static_cast<int>(t.dest.rank())), acc);
    t.unpack = true;
    return vulkanConvMerge(t.buffer, counts, t.matrix) ||
           fail(label + ": result scratch does not form a matrix");
  }

  bool finishTarget(const Target& t, const std::string& label) {
    return !t.unpack || copy(t.buffer, t.dest, label + " unpack");
  }

  bool vol2col(const VulkanConvView& image, const VulkanConvView& col,
               const VulkanConvWindow& win, double padValue, const std::string& acc,
               const std::string& label) {
    std::string attrs = win.attr();
    if (padValue != 0.0) {
      attrs += ", nd4j.conv_pad_value = " + mlirFloatLiteral(padValue) + " : f64";
    }
    return launch(kVulkanConvStageVol2Col, label, acc, attrs, {image}, {col},
                  vulkanConvProduct(col.shape));
  }

  bool col2vol(const VulkanConvView& col, const VulkanConvView& image,
               const VulkanConvWindow& win, const std::string& acc,
               const std::string& label) {
    return launch(kVulkanConvStageCol2Vol, label, acc, win.attr(), {col}, {image},
                  vulkanConvProduct(image.shape));
  }

  bool biasStage(const VulkanConvView& bias, const VulkanConvView& out,
                 const std::string& acc, const std::string& label) {
    if (bias.rank() != 1 || out.rank() < 1 || bias.shape[0] != out.shape[0]) {
      return fail(label + ": bias length does not match the output channels");
    }
    return launch(kVulkanConvStageBias, label, acc, "", {bias}, {out},
                  vulkanConvProduct(out.shape));
  }

  // dst[c] = sum over src[c, ...]: one workgroup per channel (grid-stride over
  // channels) with the shared-memory tree reduction.
  bool channelSum(const VulkanConvView& src, const VulkanConvView& dst,
                  const std::string& acc, const std::string& label) {
    if (dst.rank() != 1 || src.rank() < 1 || src.shape[0] != dst.shape[0]) {
      return fail(label + ": gradB length does not match the output channels");
    }
    VulkanConvStageSpec spec;
    spec.stage = kVulkanConvStageChannelSum;
    spec.label = label;
    spec.accTs = acc;
    const int64_t block = vulkanWorkgroupSize(caps, 256, vulkanConvElementBytes(acc));
    const uint32_t grid = gridFor(src.shape[0]);
    spec.attrs = ", nd4j.workgroup_size = " + std::to_string(block) +
                 " : i64, nd4j.conv_grid = " + std::to_string(grid) + " : i64";
    spec.ins = {src};
    spec.outs = {dst};
    spec.gx = grid;
    return push(std::move(spec));
  }

  // C[batch.., M, N] = A[batch.., M, K] x B[batch.., K, N] through the shared
  // block matmul; either side may be rank 2 (broadcast over the batch).
  bool gemm(const VulkanConvView& a, const VulkanConvView& b, const VulkanConvView& c,
            const std::string& acc, const std::string& label) {
    const size_t r = c.rank();
    if (r < 2 || (a.rank() != 2 && a.rank() != r) || (b.rank() != 2 && b.rank() != r)) {
      return fail(label + ": GEMM operand ranks disagree");
    }
    const int64_t m = c.shape[r - 2];
    const int64_t n = c.shape[r - 1];
    const int64_t k = a.shape[a.rank() - 1];
    if (a.shape[a.rank() - 2] != m || b.shape[b.rank() - 2] != k ||
        b.shape[b.rank() - 1] != n) {
      return fail(label + ": GEMM extents disagree A" + vulkanConvShapeText(a.shape) +
                  " B" + vulkanConvShapeText(b.shape) + " C" +
                  vulkanConvShapeText(c.shape));
    }
    int64_t batch = 1;
    for (size_t d = 0; d + 2 < r; ++d) {
      if ((a.rank() == r && a.shape[d] != c.shape[d]) ||
          (b.rank() == r && b.shape[d] != c.shape[d])) {
        return fail(label + ": GEMM batch extents disagree");
      }
      batch *= c.shape[d];
    }
    std::string attrs;
    uint32_t gx = 1;
    uint32_t gy = 1;
    uint32_t gz = 1;
    if (!vulkanBroadcastMatmulCarrierPlan(
            batch, m, n, k, a.strides[a.rank() - 1] == 1, a.strides[a.rank() - 2] == 1,
            b.strides[b.rank() - 2] == 1, b.strides[b.rank() - 1] == 1, caps, attrs, gx,
            gy, gz, vulkanConvElementBytes(acc))) {
      return fail(label + ": no block matmul schedule fits this device (batch=" +
                  std::to_string(batch) + " m=" + std::to_string(m) +
                  " n=" + std::to_string(n) + " k=" + std::to_string(k) + ")");
    }
    if (gz != 1) {
      return fail(label + ": GEMM tile grid exceeds the device's two-dimensional "
                  "workgroup count");
    }
    VulkanConvStageSpec spec;
    spec.stage = kVulkanConvStageGemm;
    spec.label = label;
    spec.accTs = acc;
    spec.attrs = attrs;
    spec.ins = {a, b};
    spec.outs = {c};
    spec.gx = gx;
    spec.gy = gy;
    return push(std::move(spec));
  }

  // rows [b, O.. (S axes), K.. (kAxes)] x B[K, N] -> c [b, O.., N.. (nAxes)].
  // Rank 2 when both row groups merge, batched over b (rank 3) otherwise,
  // else through an accumulator scratch + COPY.
  bool rowsGemm(const VulkanConvView& rows, int kAxes, const VulkanConvView& b,
                const VulkanConvView& c, int nAxes, int spatial,
                const std::string& acc, const std::string& label) {
    VulkanConvView a2, a3, c2, c3;
    const bool rows2 = vulkanConvMerge(rows, {spatial + 1, kAxes}, a2);
    const bool rows3 = vulkanConvMerge(rows, {1, spatial, kAxes}, a3);
    if (rows2 && vulkanConvMerge(c, {spatial + 1, nAxes}, c2)) {
      return gemm(a2, b, c2, acc, label);
    }
    if (rows3 && vulkanConvMerge(c, {1, spatial, nAxes}, c3)) {
      return gemm(a3, b, c3, acc, label);
    }
    if (!rows2 && !rows3) return fail(label + ": GEMM rows are not addressable");
    VulkanConvView buffer =
        scratch(c.shape, vulkanConvIota(static_cast<int>(c.rank())), acc);
    VulkanConvView matrix;
    const bool merged = rows2 ? vulkanConvMerge(buffer, {spatial + 1, nAxes}, matrix)
                              : vulkanConvMerge(buffer, {1, spatial, nAxes}, matrix);
    if (!merged) return fail(label + ": result scratch does not form a matrix");
    if (!gemm(rows2 ? a2 : a3, b, matrix, acc, label)) return false;
    return copy(buffer, c, label + " unpack");
  }

  // Weights as a GEMM matrix [batch.., K, N] (or [batch.., N, K] when
  // `transposed`), K = `kAxes` taken in the weights' memory order (returned
  // in kOrder) so the col scratch can match it; packed when not addressable.
  bool weightMatrix(const VulkanConvView& w, const std::vector<int>& batch,
                    const std::vector<int>& kAxes, const std::vector<int>& nAxes,
                    bool transposed, const std::string& label,
                    std::vector<int>& kOrder, VulkanConvView& matrix) {
    kOrder = vulkanConvStrideOrder(w, kAxes);
    std::vector<int> perm = batch;
    std::vector<int> counts(batch.size(), 1);
    const std::vector<int>& first = transposed ? nAxes : kOrder;
    const std::vector<int>& second = transposed ? kOrder : nAxes;
    perm.insert(perm.end(), first.begin(), first.end());
    perm.insert(perm.end(), second.begin(), second.end());
    counts.push_back(static_cast<int>(first.size()));
    counts.push_back(static_cast<int>(second.size()));
    return matrixOperand(w, perm, counts, label + " weights", matrix);
  }

  bool checkWindow(const VulkanConvWindow& win, const std::string& label) {
    for (int d = 0; d < win.spatial; ++d) {
      if (win.kernel[d] < 1 || win.stride[d] < 1 || win.dilation[d] < 1) {
        return fail(label + ": kernel, stride and dilation must be positive");
      }
    }
    return true;
  }

  // x [b, iC, I..], w [k.., iC, oC], y [b, oC, O..].
  bool convShapes(const VulkanConvView& x, const VulkanConvView& w,
                  const VulkanConvView& y, const VulkanConvWindow& win,
                  const std::string& label) {
    const size_t rank = static_cast<size_t>(win.spatial) + 2;
    if (x.rank() != rank || w.rank() != rank || y.rank() != rank) {
      return fail(label + ": operand ranks do not match a " +
                  std::to_string(win.spatial) + "-D convolution");
    }
    for (int d = 0; d < win.spatial; ++d) {
      if (w.shape[static_cast<size_t>(d)] != win.kernel[d]) {
        return fail(label + ": weights " + vulkanConvShapeText(w.shape) +
                    " do not match the kernel size");
      }
    }
    if (w.shape[rank - 2] != x.shape[1] || w.shape[rank - 1] != y.shape[1] ||
        x.shape[0] != y.shape[0]) {
      return fail(label + ": weights " + vulkanConvShapeText(w.shape) +
                  " do not match input " + vulkanConvShapeText(x.shape) +
                  " / output " + vulkanConvShapeText(y.shape) + " channels");
    }
    return checkWindow(win, label);
  }

  bool sameSpatial(const VulkanConvView& a, const VulkanConvView& b, int spatial) const {
    for (int d = 0; d < spatial; ++d) {
      if (a.shape[static_cast<size_t>(2 + d)] != b.shape[static_cast<size_t>(2 + d)]) {
        return false;
      }
    }
    return true;
  }

  // col axis of logical weight axis `a` ([k.., iC] -> col [b, iC, k.., O..]).
  static int colAxisOfWeight(int a, int spatial) { return a < spatial ? 2 + a : 1; }

  // col scratch [b, iC, k.., O..] laid out [b, O.., kOrder]; returns the
  // physical (= GEMM row) axis order.
  VulkanConvView colScratch(const VulkanConvView& x, const VulkanConvWindow& win,
                            const VulkanConvView& outExtent, const std::vector<int>& kOrder,
                            const std::string& elementType, std::vector<int>& physical) {
    const int s = win.spatial;
    std::vector<int64_t> shape{x.shape[0], x.shape[1]};
    for (int d = 0; d < s; ++d) shape.push_back(win.kernel[d]);
    for (int d = 0; d < s; ++d) shape.push_back(outExtent.shape[static_cast<size_t>(2 + d)]);
    physical = {0};
    for (int d = 0; d < s; ++d) physical.push_back(2 + s + d);
    for (int a : kOrder) physical.push_back(colAxisOfWeight(a, s));
    return scratch(shape, physical, elementType);
  }

  // ConvolutionUtils::conv2d / conv3d forward: col = vol2col(x),
  // y = col x W (+ bias). x [b, iC, I..], w [k.., iC, oC], y [b, oC, O..].
  bool convForward(const VulkanConvView& x, const VulkanConvView& w,
                   const VulkanConvView* bias, const VulkanConvView& y,
                   const VulkanConvWindow& win, const std::string& acc,
                   const std::string& label) {
    const int s = win.spatial;
    if (!convShapes(x, w, y, win, label)) return false;
    std::vector<int> kOrder;
    VulkanConvView b;
    if (!weightMatrix(w, {}, vulkanConvIota(s + 1), {s + 1}, false, label, kOrder, b)) {
      return false;
    }
    VulkanConvView rows;
    int kAxes = 0;
    VulkanConvView probe;
    const VulkanConvView xRows = vulkanConvPermute(x, vulkanConvChannelLastPerm(s + 2));
    if (win.identity() && sameSpatial(x, y, s) &&
        (vulkanConvMerge(xRows, {s + 1, 1}, probe) ||
         vulkanConvMerge(xRows, {1, s, 1}, probe))) {
      // 1x1 / stride 1 / unpadded: the col IS x (channel-last view).
      rows = xRows;
      kAxes = 1;
    } else {
      std::vector<int> physical;
      const VulkanConvView col = colScratch(x, win, y, kOrder, x.elementType, physical);
      if (!vol2col(x, col, win, 0.0, acc, label + " vol2col")) return false;
      rows = vulkanConvPermute(col, physical);
      kAxes = s + 1;
    }
    if (!rowsGemm(rows, kAxes, b, vulkanConvPermute(y, vulkanConvChannelLastPerm(s + 2)), 1,
                  s, acc, label + " GEMM")) {
      return false;
    }
    if (bias == nullptr) return true;
    return biasStage(*bias, vulkanConvPermute(y, vulkanConvChannelMajorPerm(s + 2)), acc,
                     label + " bias");
  }

  // ConvolutionUtils::conv2dBP / conv3dBP: gradW = col^T x gradO,
  // gradB = sum(gradO), gradI = col2vol(gradO x W^T).
  bool convBackward(const VulkanConvView& x, const VulkanConvView& w,
                    const VulkanConvView& gradO, const VulkanConvView* gradI,
                    const VulkanConvView* gradW, const VulkanConvView* gradB,
                    const VulkanConvWindow& win, const std::string& acc,
                    const std::string& label) {
    const int s = win.spatial;
    if (!convShapes(x, w, gradO, win, label)) return false;
    if (gradI != nullptr && gradI->shape != x.shape) {
      return fail(label + ": gradI must match the input shape");
    }
    if (gradW != nullptr && gradW->shape != w.shape) {
      return fail(label + ": gradW must match the weights shape");
    }
    const bool identity = win.identity() && sameSpatial(x, gradO, s);
    // gradO as GEMM rows [b, O.., oC] / matrix [bM, oC].
    VulkanConvView gradORows;
    VulkanConvView gradO2;
    if (!matrixOperand(gradO, vulkanConvChannelLastPerm(s + 2), {s + 1, 1},
                       label + " gradO", gradO2, &gradORows)) {
      return false;
    }
    if (gradW != nullptr) {
      const std::vector<int> kOrderW = vulkanConvStrideOrder(*gradW, vulkanConvIota(s + 1));
      VulkanConvView a;  // [K, bM]
      bool haveA = false;
      if (identity) {
        haveA = vulkanConvMerge(
            vulkanConvPermute(x, vulkanConvChannelMajorPerm(s + 2)), {1, s + 1}, a);
      }
      if (!haveA) {
        std::vector<int> physical;
        const VulkanConvView col =
            colScratch(x, win, gradO, kOrderW, x.elementType, physical);
        if (!vol2col(x, col, win, 0.0, acc, label + " gradW vol2col")) return false;
        std::vector<int> transposed(physical.begin() + 1 + s, physical.end());
        transposed.push_back(0);
        for (int d = 0; d < s; ++d) transposed.push_back(2 + s + d);
        if (!vulkanConvMerge(vulkanConvPermute(col, transposed), {s + 1, s + 1}, a)) {
          return fail(label + ": col scratch does not form a matrix");
        }
      }
      Target t;
      if (!target(*gradW, vulkanConvJoin(kOrderW, {s + 1}), {s + 1, 1}, acc,
                  label + " gradW", t) ||
          !gemm(a, gradO2, t.matrix, acc, label + " gradW GEMM") ||
          !finishTarget(t, label + " gradW")) {
        return false;
      }
    }
    if (gradB != nullptr &&
        !channelSum(vulkanConvPermute(gradO, vulkanConvChannelMajorPerm(s + 2)), *gradB, acc,
                    label + " gradB")) {
      return false;
    }
    if (gradI != nullptr) {
      std::vector<int> kOrder;
      VulkanConvView bt;  // W^T [oC, K]
      if (!weightMatrix(w, {}, vulkanConvIota(s + 1), {s + 1}, true, label, kOrder, bt)) {
        return false;
      }
      const VulkanConvView gradIRows =
          vulkanConvPermute(*gradI, vulkanConvChannelLastPerm(s + 2));
      if (identity) {
        return rowsGemm(gradORows, 1, bt, gradIRows, 1, s, acc, label + " gradI GEMM");
      }
      std::vector<int> physical;
      const VulkanConvView colGrad = colScratch(x, win, gradO, kOrder, acc, physical);
      if (!rowsGemm(gradORows, 1, bt, vulkanConvPermute(colGrad, physical), s + 1, s, acc,
                    label + " gradI GEMM") ||
          !col2vol(colGrad, *gradI, win, acc, label + " gradI col2vol")) {
        return false;
      }
    }
    return true;
  }

  // ConvolutionUtils::depthwiseConv2d: per input channel, col x W[ic].
  // x [b, iC, iH, iW], w [kH, kW, iC, mC], y [b, iC*mC, oH, oW] (output
  // channel ic*mC + m).
  bool depthwiseForward(const VulkanConvView& x, const VulkanConvView& w,
                        const VulkanConvView* bias, const VulkanConvView& y,
                        const VulkanConvWindow& win, const std::string& acc,
                        const std::string& label) {
    if (!depthwiseShapes(x, w, y, win, label)) return false;
    const int64_t iC = x.shape[1];
    const int64_t mC = w.shape[3];
    std::vector<int> kOrder;
    VulkanConvView b;  // [iC, K, mC]
    if (!weightMatrix(w, {2}, {0, 1}, {3}, false, label, kOrder, b)) return false;
    std::vector<int> physical;
    const VulkanConvView col = depthwiseCol(x, win, y, kOrder, x.elementType, physical);
    if (!vol2col(x, col, win, 0.0, acc, label + " vol2col")) return false;
    const VulkanConvView rows = vulkanConvPermute(col, physical);  // [iC, b, O, O, K, K]
    VulkanConvView a;
    if (!vulkanConvMerge(rows, {1, 3, 2}, a)) {
      return fail(label + ": col scratch does not form a matrix");
    }
    const VulkanConvView y5 = vulkanConvPermute(vulkanConvSplit(y, 1, iC, mC), {1, 0, 3, 4, 2});
    VulkanConvView c;
    if (vulkanConvMerge(y5, {1, 3, 1}, c)) {
      if (!gemm(a, b, c, acc, label + " GEMM")) return false;
    } else {
      VulkanConvView a4, c4;
      if (vulkanConvMerge(y5, {1, 1, 2, 1}, c4) && vulkanConvMerge(rows, {1, 1, 2, 2}, a4)) {
        // Batched over (iC, b): the weights repeat across b (stride 0).
        if (!gemm(a4, vulkanConvInsertAxis(b, 1, y5.shape[1], 0), c4, acc, label + " GEMM")) {
          return false;
        }
      } else {
        Target t;
        if (!target(y5, vulkanConvIota(5), {1, 3, 1}, acc, label, t) ||
            !gemm(a, b, t.matrix, acc, label + " GEMM") || !finishTarget(t, label)) {
          return false;
        }
      }
    }
    if (bias == nullptr) return true;
    return biasStage(*bias, vulkanConvPermute(y, vulkanConvChannelMajorPerm(4)), acc,
                     label + " bias");
  }

  bool depthwiseShapes(const VulkanConvView& x, const VulkanConvView& w,
                       const VulkanConvView& y, const VulkanConvWindow& win,
                       const std::string& label) {
    if (x.rank() != 4 || w.rank() != 4 || y.rank() != 4) {
      return fail(label + ": depthwise operands must be rank 4");
    }
    if (w.shape[0] != win.kernel[0] || w.shape[1] != win.kernel[1] ||
        w.shape[2] != x.shape[1] || y.shape[1] != x.shape[1] * w.shape[3] ||
        y.shape[0] != x.shape[0]) {
      return fail(label + ": depthwise weights " + vulkanConvShapeText(w.shape) +
                  " do not match input " + vulkanConvShapeText(x.shape) + " / output " +
                  vulkanConvShapeText(y.shape));
    }
    return checkWindow(win, label);
  }

  // Depthwise col scratch [b, iC, kH, kW, oH, oW] laid out
  // [iC, b, oH, oW, kOrder]; returns that physical axis order.
  VulkanConvView depthwiseCol(const VulkanConvView& x, const VulkanConvWindow& win,
                              const VulkanConvView& outExtent, const std::vector<int>& kOrder,
                              const std::string& elementType, std::vector<int>& physical) {
    const std::vector<int64_t> shape{x.shape[0], x.shape[1], win.kernel[0], win.kernel[1],
                                     outExtent.shape[2], outExtent.shape[3]};
    physical = {1, 0, 4, 5, 2 + kOrder[0], 2 + kOrder[1]};
    return scratch(shape, physical, elementType);
  }

  // ConvolutionUtils::depthwiseConv2dBP.
  bool depthwiseBackward(const VulkanConvView& x, const VulkanConvView& w,
                         const VulkanConvView& gradO, const VulkanConvView* gradI,
                         const VulkanConvView* gradW, const VulkanConvView* gradB,
                         const VulkanConvWindow& win, const std::string& acc,
                         const std::string& label) {
    if (!depthwiseShapes(x, w, gradO, win, label)) return false;
    if (gradI != nullptr && gradI->shape != x.shape) {
      return fail(label + ": gradI must match the input shape");
    }
    if (gradW != nullptr && gradW->shape != w.shape) {
      return fail(label + ": gradW must match the weights shape");
    }
    const int64_t iC = x.shape[1];
    const int64_t mC = w.shape[3];
    VulkanConvView gradO3;  // [iC, bM, mC]
    if (!matrixOperand(vulkanConvSplit(gradO, 1, iC, mC), {1, 0, 3, 4, 2}, {1, 3, 1},
                       label + " gradO", gradO3)) {
      return false;
    }
    if (gradW != nullptr) {
      const std::vector<int> kOrderW = vulkanConvStrideOrder(*gradW, {0, 1});
      std::vector<int> physical;
      const VulkanConvView col = depthwiseCol(x, win, gradO, kOrderW, x.elementType, physical);
      if (!vol2col(x, col, win, 0.0, acc, label + " gradW vol2col")) return false;
      VulkanConvView a;  // [iC, K, bM]
      if (!vulkanConvMerge(
              vulkanConvPermute(col, {1, 2 + kOrderW[0], 2 + kOrderW[1], 0, 4, 5}),
              {1, 2, 3}, a)) {
        return fail(label + ": col scratch does not form a matrix");
      }
      Target t;
      if (!target(*gradW, {2, kOrderW[0], kOrderW[1], 3}, {1, 2, 1}, acc, label + " gradW",
                  t) ||
          !gemm(a, gradO3, t.matrix, acc, label + " gradW GEMM") ||
          !finishTarget(t, label + " gradW")) {
        return false;
      }
    }
    if (gradB != nullptr &&
        !channelSum(vulkanConvPermute(gradO, vulkanConvChannelMajorPerm(4)), *gradB, acc,
                    label + " gradB")) {
      return false;
    }
    if (gradI != nullptr) {
      std::vector<int> kOrder;
      VulkanConvView bt;  // [iC, mC, K]
      if (!weightMatrix(w, {2}, {0, 1}, {3}, true, label, kOrder, bt)) return false;
      std::vector<int> physical;
      const VulkanConvView colGrad = depthwiseCol(x, win, gradO, kOrder, acc, physical);
      VulkanConvView c;  // [iC, bM, K]
      if (!vulkanConvMerge(vulkanConvPermute(colGrad, physical), {1, 3, 2}, c)) {
        return fail(label + ": col gradient scratch does not form a matrix");
      }
      if (!gemm(gradO3, bt, c, acc, label + " gradI GEMM") ||
          !col2vol(colGrad, *gradI, win, acc, label + " gradI col2vol")) {
        return false;
      }
    }
    return true;
  }

  // ── Op front ends ─────────────────────────────────────────────────────────

  // conv1d / conv2d / conv3dnew forward and backprop. IArgs: k[S], s[S],
  // p[S], d[S], paddingMode, data format, wFormat.
  bool buildConv(int s, bool backward) {
    const std::string label = slot.ident.opName;
    const bool conv1dForward = s == 1 && !backward;
    const int modeIndex = 4 * s;
    const int64_t mode = iArg(modeIndex, 0);
    // conv1d's IArg 5 defaults to NWC in the forward op and NCW in the bp
    // op; conv2d/conv3dnew default to NCHW/NCDHW.
    const bool channelsFirst = iArg(modeIndex + 1, conv1dForward ? 1 : 0) == 0;
    const int64_t wFormat = iArg(modeIndex + 2, 0);
    if (s == 3 ? (mode < 0 || mode > 1) : (mode < 0 || mode > 2)) {
      return fail(label + ": unsupported paddingMode " + std::to_string(mode));
    }
    const bool hasBias = backward ? numIn > 3 : numIn > 2;
    VulkanConvView xRaw, wRaw;
    if (!view(VulkanConvOperand::INPUT, 0, xRaw) ||
        !view(VulkanConvOperand::INPUT, 1, wRaw) ||
        !requireRank(xRaw, static_cast<size_t>(s) + 2, label + " input") ||
        !requireRank(wRaw, static_cast<size_t>(s) + 2, label + " weights") ||
        !requireFloat(xRaw, label + " input") || !requireFloat(wRaw, label + " weights")) {
      return false;
    }
    std::vector<int> wPerm;
    // conv1d forward reshapes W to [1, w0, w1, w2] and never forwards
    // wFormat, so it always reads [kW, iC, oC].
    if (!vulkanConvWeightPerm(s, conv1dForward ? 0 : wFormat, wPerm)) {
      return fail(label + ": unsupported wFormat " + std::to_string(wFormat));
    }
    const VulkanConvView w = vulkanConvPermute(wRaw, wPerm);
    const std::vector<int> toFirst = vulkanConvChannelFirstPerm(s + 2);
    const VulkanConvView x = channelsFirst ? xRaw : vulkanConvPermute(xRaw, toFirst);
    VulkanConvView yRaw;
    const int gradOIndex = hasBias ? 3 : 2;
    if (!view(backward ? VulkanConvOperand::INPUT : VulkanConvOperand::OUTPUT,
              backward ? gradOIndex : 0, yRaw)) {
      return false;
    }
    if (!requireFloat(yRaw, label + (backward ? " gradO" : " output"))) return false;
    const int64_t oC = w.shape[static_cast<size_t>(s) + 1];
    if (backward && s == 1 && input(gradOIndex)->isScalar()) {
      return conv1dScalarGrad(yRaw, hasBias, oC);
    }
    if (!requireRank(yRaw, static_cast<size_t>(s) + 2,
                     label + (backward ? " gradO" : " output"))) {
      return false;
    }
    const VulkanConvView y = channelsFirst ? yRaw : vulkanConvPermute(yRaw, toFirst);
    VulkanConvWindow win;
    win.spatial = s;
    for (int d = 0; d < s; ++d) {
      const int64_t k = iArg(d, 0);
      win.kernel[d] = k > 0 ? k : w.shape[static_cast<size_t>(d)];
      win.stride[d] = iArg(s + d, 1);
      win.dilation[d] = iArg(3 * s + d, 1);
      const int64_t in = x.shape[static_cast<size_t>(2 + d)];
      const int64_t out = y.shape[static_cast<size_t>(2 + d)];
      win.pad[d] = s == 3 ? vulkanConvPad3D(mode, in, out, win.kernel[d], win.stride[d],
                                             win.dilation[d])
                          : vulkanConvPad(mode, iArg(2 * s + d, 0), in, out, win.kernel[d],
                                          win.stride[d], win.dilation[d]);
    }
    VulkanConvView bias;
    if (hasBias && !vectorView(VulkanConvOperand::INPUT, 2, oC, label + " bias", bias)) {
      return false;
    }
    if (!backward) {
      return convForward(x, w, hasBias ? &bias : nullptr, y, win,
                         floatAcc({&x, &w, &y, hasBias ? &bias : nullptr}), label);
    }
    VulkanConvView gradIRaw, gradWRaw, gradB;
    if (!view(VulkanConvOperand::OUTPUT, 0, gradIRaw) ||
        !view(VulkanConvOperand::OUTPUT, 1, gradWRaw) ||
        !requireFloat(gradIRaw, label + " gradI") || !requireFloat(gradWRaw, label + " gradW")) {
      return false;
    }
    const bool hasGradB = hasBias && numOut > 2;
    if (hasGradB && !vectorView(VulkanConvOperand::OUTPUT, 2, oC, label + " gradB", gradB)) {
      return false;
    }
    if (gradIRaw.rank() != xRaw.rank() || gradWRaw.rank() != wRaw.rank()) {
      return fail(label + ": gradient ranks do not match the input / weights");
    }
    const VulkanConvView gradI =
        channelsFirst ? gradIRaw : vulkanConvPermute(gradIRaw, toFirst);
    const VulkanConvView gradW = vulkanConvPermute(gradWRaw, wPerm);
    return convBackward(x, w, y, &gradI, &gradW, hasGradB ? &gradB : nullptr, win,
                        floatAcc({&x, &w, &y, &gradI, &gradW, hasGradB ? &gradB : nullptr}),
                        label);
  }

  // conv1d_bp with a scalar gradO: gradI, gradW (and gradB) = gradO
  // broadcast (the op's assign branch).
  bool conv1dScalarGrad(const VulkanConvView& gradO, bool hasBias, int64_t oC) {
    const std::string label = slot.ident.opName;
    for (int o = 0; o < (hasBias ? 3 : 2) && o < numOut; ++o) {
      VulkanConvView dst;
      if (!view(VulkanConvOperand::OUTPUT, o, dst)) return false;
      if (o == 2 && vulkanConvProduct(dst.shape) != oC) {
        return fail(label + ": gradB length does not match the output channels");
      }
      VulkanConvView src = gradO;
      src.shape = dst.shape;
      src.strides.assign(dst.rank(), 0);
      if (!copy(src, dst, label + " scalar gradient " + std::to_string(o))) return false;
    }
    return true;
  }

  // Depthwise IArgs (also sconv2d): k, s, p, d (2 each), paddingMode,
  // data format (default NCHW), wFormat. SAME uses calcPadding2D; any other
  // mode (CAUSAL included) the IArg pads.
  bool depthwiseWindow(const VulkanConvView& x, const VulkanConvView& y, int64_t kH,
                       int64_t kW, VulkanConvWindow& win) {
    win.spatial = 2;
    win.kernel[0] = kH;
    win.kernel[1] = kW;
    const int64_t mode = iArg(8, 0);
    for (int d = 0; d < 2; ++d) {
      win.stride[d] = iArg(2 + d, 1);
      win.dilation[d] = iArg(6 + d, 1);
      win.pad[d] = mode == 1
                       ? vulkanConvSamePad(x.shape[static_cast<size_t>(2 + d)],
                                           y.shape[static_cast<size_t>(2 + d)], win.kernel[d],
                                           win.stride[d], win.dilation[d])
                       : iArg(4 + d, 0);
    }
    return checkWindow(win, slot.ident.opName);
  }

  bool channelFirst4(VulkanConvOperand kind, int index, bool channelsFirst,
                     const std::string& what, VulkanConvView& v) {
    VulkanConvView raw;
    if (!view(kind, index, raw) || !requireRank(raw, 4, what) || !requireFloat(raw, what)) {
      return false;
    }
    v = channelsFirst ? raw : vulkanConvPermute(raw, vulkanConvChannelFirstPerm(4));
    return true;
  }

  bool weights4(int index, int64_t wFormat, const std::string& what, VulkanConvView& w,
                std::vector<int>& perm) {
    VulkanConvView raw;
    if (!view(VulkanConvOperand::INPUT, index, raw) || !requireRank(raw, 4, what) ||
        !requireFloat(raw, what)) {
      return false;
    }
    if (!vulkanConvWeightPerm(2, wFormat, perm)) {
      return fail(what + ": unsupported wFormat " + std::to_string(wFormat));
    }
    w = vulkanConvPermute(raw, perm);
    return true;
  }

  bool buildDepthwise(bool backward) {
    const std::string label = slot.ident.opName;
    const bool channelsFirst = iArg(9, 0) == 0;
    const int64_t wFormat = iArg(10, 0);
    const bool hasBias = backward ? numIn > 3 : numIn > 2;
    VulkanConvView x, w, y;
    std::vector<int> wPerm;
    if (!channelFirst4(VulkanConvOperand::INPUT, 0, channelsFirst, label + " input", x) ||
        !weights4(1, wFormat, label + " weights", w, wPerm) ||
        !channelFirst4(backward ? VulkanConvOperand::INPUT : VulkanConvOperand::OUTPUT,
                       backward ? (hasBias ? 3 : 2) : 0, channelsFirst,
                       label + (backward ? " gradO" : " output"), y)) {
      return false;
    }
    VulkanConvWindow win;
    const int64_t kH = iArg(0, 0) > 0 ? iArg(0, 0) : w.shape[0];
    const int64_t kW = iArg(1, 0) > 0 ? iArg(1, 0) : w.shape[1];
    if (!depthwiseWindow(x, y, kH, kW, win)) return false;
    const int64_t channels = x.shape[1] * w.shape[3];
    VulkanConvView bias;
    if (hasBias && !vectorView(VulkanConvOperand::INPUT, 2, channels, label + " bias", bias)) {
      return false;
    }
    if (!backward) {
      return depthwiseForward(x, w, hasBias ? &bias : nullptr, y, win,
                              floatAcc({&x, &w, &y, hasBias ? &bias : nullptr}), label);
    }
    VulkanConvView gradI, gradWRaw, gradB;
    if (!channelFirst4(VulkanConvOperand::OUTPUT, 0, channelsFirst, label + " gradI", gradI) ||
        !view(VulkanConvOperand::OUTPUT, 1, gradWRaw) ||
        !requireRank(gradWRaw, 4, label + " gradW") ||
        !requireFloat(gradWRaw, label + " gradW")) {
      return false;
    }
    const bool hasGradB = hasBias && numOut > 2;
    if (hasGradB &&
        !vectorView(VulkanConvOperand::OUTPUT, 2, channels, label + " gradB", gradB)) {
      return false;
    }
    const VulkanConvView gradW = vulkanConvPermute(gradWRaw, wPerm);
    return depthwiseBackward(x, w, y, &gradI, &gradW, hasGradB ? &gradB : nullptr, win,
                             floatAcc({&x, &w, &y, &gradI, &gradW,
                                       hasGradB ? &gradB : nullptr}),
                             label);
  }

  // conv2d's own IArg geometry for a 2-D convolution (sconv2d's iC == 1
  // path and the deconv2d_bp gradI convolution).
  void conv2dWindow(const VulkanConvView& x, const VulkanConvView& y, int64_t kH,
                    int64_t kW, int64_t mode, VulkanConvWindow& win) {
    win.spatial = 2;
    win.kernel[0] = kH;
    win.kernel[1] = kW;
    for (int d = 0; d < 2; ++d) {
      win.stride[d] = iArg(2 + d, 1);
      win.dilation[d] = iArg(6 + d, 1);
      win.pad[d] = vulkanConvPad(mode, iArg(4 + d, 0), x.shape[static_cast<size_t>(2 + d)],
                                 y.shape[static_cast<size_t>(2 + d)], win.kernel[d],
                                 win.stride[d], win.dilation[d]);
    }
  }

  static VulkanConvWindow pointwiseWindow() {
    VulkanConvWindow win;
    win.spatial = 2;
    return win;
  }

  // sconv2d (helpers/cuda/convolutions_sconv2d.cu): depthwise into an
  // intermediate of iC*mC channels (bias there only without pointwise
  // weights), then a 1x1 conv2d with the pointwise weights and the bias.
  bool buildSconv(bool backward) {
    const std::string label = slot.ident.opName;
    const bool channelsFirst = iArg(9, 0) == 0;
    const int64_t wFormat = iArg(10, 0);
    // Operand roles: forward x, wD, [wP], [bias]; bp x, gradO, wD, [wP], [bias].
    const int first = backward ? 3 : 2;
    int wPIndex = -1;
    int biasIndex = -1;
    if (numIn == first + 1) {
      NDArray* extra = input(first);
      if (extra != nullptr && extra->rankOf() == 4) {
        wPIndex = first;
      } else {
        biasIndex = first;
      }
    } else if (numIn >= first + 2) {
      wPIndex = first;
      biasIndex = first + 1;
    }
    VulkanConvView x, wD, y;
    std::vector<int> wDPerm;
    if (!channelFirst4(VulkanConvOperand::INPUT, 0, channelsFirst, label + " input", x) ||
        !weights4(backward ? 2 : 1, wFormat, label + " depth weights", wD, wDPerm) ||
        !channelFirst4(backward ? VulkanConvOperand::INPUT : VulkanConvOperand::OUTPUT,
                       backward ? 1 : 0, channelsFirst,
                       label + (backward ? " gradO" : " output"), y)) {
      return false;
    }
    VulkanConvView wP;
    std::vector<int> wPPerm;
    if (wPIndex >= 0 && !weights4(wPIndex, wFormat, label + " point weights", wP, wPPerm)) {
      return false;
    }
    const int64_t iC = x.shape[1];
    const int64_t mC = wD.shape[3];
    const int64_t oC = y.shape[1];
    VulkanConvView bias;
    if (biasIndex >= 0 &&
        !vectorView(VulkanConvOperand::INPUT, biasIndex, wPIndex >= 0 ? oC : iC * mC,
                    label + " bias", bias)) {
      return false;
    }
    const VulkanConvView* biasPtr = biasIndex >= 0 ? &bias : nullptr;
    const int64_t kH = iArg(0, 0);
    const int64_t kW = iArg(1, 0);
    const std::string acc = floatAcc({&x, &wD, &y, wPIndex >= 0 ? &wP : nullptr, biasPtr});
    if (!backward && iC == 1) {
      // The op runs conv2d(x, weightsDepth, bias) for a single input channel.
      if (oC != mC) {
        return fail(label + ": a single-channel input convolves with the depth "
                    "weights, so the output must have mC channels");
      }
      VulkanConvWindow win;
      conv2dWindow(x, y, kH, kW, iArg(8, 0), win);
      return convForward(x, wD, biasPtr, y, win, acc, label);
    }
    VulkanConvWindow win;
    if (!depthwiseWindow(x, y, kH, kW, win)) return false;
    // The depthwise intermediate in the input dtype, in the data format.
    const std::vector<int64_t> depthShape{x.shape[0], iC * mC, y.shape[2], y.shape[3]};
    const std::vector<int> depthPhysical =
        channelsFirst ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 2, 3, 1};
    if (!backward) {
      if (wPIndex < 0) return depthwiseForward(x, wD, biasPtr, y, win, acc, label);
      const VulkanConvView depth = scratch(depthShape, depthPhysical, x.elementType);
      return depthwiseForward(x, wD, nullptr, depth, win, acc, label + " depthwise") &&
             convForward(depth, wP, biasPtr, y, pointwiseWindow(), acc, label + " pointwise");
    }
    VulkanConvView gradI, gradWDRaw;
    if (!channelFirst4(VulkanConvOperand::OUTPUT, 0, channelsFirst, label + " gradI", gradI) ||
        !view(VulkanConvOperand::OUTPUT, 1, gradWDRaw) ||
        !requireRank(gradWDRaw, 4, label + " gradWD")) {
      return false;
    }
    const VulkanConvView gradWD = vulkanConvPermute(gradWDRaw, wDPerm);
    int nextOutput = 2;
    VulkanConvView gradWP, gradB;
    bool hasGradWP = false;
    if (wPIndex >= 0 && numOut > nextOutput) {
      VulkanConvView raw;
      if (!view(VulkanConvOperand::OUTPUT, nextOutput++, raw) ||
          !requireRank(raw, 4, label + " gradWP")) {
        return false;
      }
      gradWP = vulkanConvPermute(raw, wPPerm);
      hasGradWP = true;
    }
    bool hasGradB = false;
    if (biasIndex >= 0 && numOut > nextOutput) {
      if (!vectorView(VulkanConvOperand::OUTPUT, nextOutput, wPIndex >= 0 ? oC : iC * mC,
                      label + " gradB", gradB)) {
        return false;
      }
      hasGradB = true;
    }
    if (wPIndex < 0) {
      return depthwiseBackward(x, wD, y, &gradI, &gradWD, hasGradB ? &gradB : nullptr, win,
                               acc, label);
    }
    // resultFF = depthwise(x, wD); conv2dBP(resultFF, wP, bias, gradO) ->
    // gradIDepth, gradWP, gradB; depthwiseBP(x, wD, gradIDepth) -> gradI, gradWD.
    const VulkanConvView depth = scratch(depthShape, depthPhysical, x.elementType);
    const VulkanConvView gradDepth = scratch(depthShape, depthPhysical, acc);
    return depthwiseForward(x, wD, nullptr, depth, win, acc, label + " depthwise") &&
           convBackward(depth, wP, y, &gradDepth, hasGradWP ? &gradWP : nullptr,
                        hasGradB ? &gradB : nullptr, pointwiseWindow(), acc,
                        label + " pointwise bp") &&
           depthwiseBackward(x, wD, gradDepth, &gradI, &gradWD, nullptr, win, acc,
                             label + " depthwise bp");
  }

  // deconv2d (generic/nn/convo/deconv2d.cpp): cols = W x x over iC, then
  // col2im into the output, then the bias. IArgs as conv2d; IArg 9 = data
  // format (default NCHW); W [kH, kW, oC, iC] / [iC, oC, kH, kW] /
  // [iC, kH, kW, oC].
  bool buildDeconv(bool backward) {
    const std::string label = slot.ident.opName;
    const bool channelsFirst = iArg(9, 0) == 0;
    const int64_t wFormat = iArg(10, 0);
    const int64_t sameMode = iArg(8, 0);
    const bool hasBias = backward ? numIn > 3 : numIn > 2;
    VulkanConvView x, w, y;
    std::vector<int> wPerm;
    if (!channelFirst4(VulkanConvOperand::INPUT, 0, channelsFirst, label + " input", x) ||
        !weights4(1, wFormat, label + " weights", w, wPerm) ||
        !channelFirst4(backward ? VulkanConvOperand::INPUT : VulkanConvOperand::OUTPUT,
                       backward ? (hasBias ? 3 : 2) : 0, channelsFirst,
                       label + (backward ? " gradO" : " output"), y)) {
      return false;
    }
    // w is [kH, kW, oC, iC]; y is [b, oC, oH, oW].
    const int64_t iC = x.shape[1];
    const int64_t oC = y.shape[1];
    if (w.shape[2] != oC || w.shape[3] != iC || x.shape[0] != y.shape[0]) {
      return fail(label + ": weights " + vulkanConvShapeText(w.shape) +
                  " do not match input " + vulkanConvShapeText(x.shape) + " / output " +
                  vulkanConvShapeText(y.shape));
    }
    VulkanConvWindow win;
    win.spatial = 2;
    for (int d = 0; d < 2; ++d) {
      const int64_t k = iArg(d, 0);
      win.kernel[d] = k > 0 ? k : w.shape[static_cast<size_t>(d)];
      win.stride[d] = iArg(2 + d, 1);
      win.dilation[d] = iArg(6 + d, 1);
      win.pad[d] = sameMode != 0
                       ? vulkanConvDeconvPad(x.shape[static_cast<size_t>(2 + d)],
                                             y.shape[static_cast<size_t>(2 + d)], win.kernel[d],
                                             win.stride[d], win.dilation[d])
                       : iArg(4 + d, 0);
      if (w.shape[static_cast<size_t>(d)] != win.kernel[d]) {
        return fail(label + ": weights do not match the kernel size");
      }
    }
    if (!checkWindow(win, label)) return false;
    VulkanConvView bias;
    if (hasBias && !vectorView(VulkanConvOperand::INPUT, 2, oC, label + " bias", bias)) {
      return false;
    }
    const VulkanConvView* biasPtr = hasBias ? &bias : nullptr;
    if (!backward) {
      const std::string acc = floatAcc({&x, &w, &y, biasPtr});
      // Free weight axes in the weights' own dimension order (the tensorDot
      // result order).
      std::vector<int> freeAxes;
      for (int raw = 0; raw < 4; ++raw) {
        const int logical = static_cast<int>(
            std::find(wPerm.begin(), wPerm.end(), raw) - wPerm.begin());
        if (logical != 3) freeAxes.push_back(logical);
      }
      VulkanConvView b;  // [iC, F]
      if (!matrixOperand(w, vulkanConvJoin({3}, freeAxes), {1, 3}, label + " weights", b)) {
        return false;
      }
      VulkanConvView a;  // [b*iH*iW, iC]
      if (!matrixOperand(x, vulkanConvChannelLastPerm(4), {3, 1}, label + " input", a)) {
        return false;
      }
      const int64_t rows = a.shape[0];
      const int64_t f = b.shape[1];
      VulkanConvView cols = scratch({rows, f}, {0, 1}, acc);
      if (!gemm(a, b, cols, acc, label + " GEMM")) return false;
      // CUDA permutes the tensorDot result as [kH, kW, oC, b, iH, iW] for
      // every wFormat: view the [b, iH, iW, F] buffer the same way.
      const int64_t kW = win.kernel[1];
      const int64_t iH = x.shape[2];
      const int64_t iW = x.shape[3];
      VulkanConvView col = cols;
      col.shape = {x.shape[0], oC, win.kernel[0], kW, iH, iW};
      col.strides = {iH * iW * f, 1, kW * oC, oC, iW * f, f};
      if (!col2vol(col, y, win, acc, label + " col2im")) return false;
      if (biasPtr == nullptr) return true;
      return biasStage(bias, vulkanConvPermute(y, vulkanConvChannelMajorPerm(4)), acc,
                       label + " bias");
    }
    VulkanConvView gradI, gradWRaw, gradB;
    if (!channelFirst4(VulkanConvOperand::OUTPUT, 0, channelsFirst, label + " gradI", gradI) ||
        !view(VulkanConvOperand::OUTPUT, 1, gradWRaw) ||
        !requireRank(gradWRaw, 4, label + " gradW") ||
        !requireFloat(gradWRaw, label + " gradW")) {
      return false;
    }
    const bool hasGradB = hasBias && numOut > 2;
    if (hasGradB && !vectorView(VulkanConvOperand::OUTPUT, 2, oC, label + " gradB", gradB)) {
      return false;
    }
    const VulkanConvView gradW = vulkanConvPermute(gradWRaw, wPerm);
    if (gradI.shape != x.shape || gradW.shape != w.shape) {
      return fail(label + ": gradient shapes do not match the input / weights");
    }
    const std::string acc =
        floatAcc({&x, &w, &y, &gradI, &gradW, hasGradB ? &gradB : nullptr});
    // gradI = conv2d(gradO, W): deconv weights [kH, kW, oC, iC] are conv2d
    // weights with conv-iC = oC, conv-oC = iC.
    VulkanConvWindow convWin;
    conv2dWindow(y, gradI, win.kernel[0], win.kernel[1], sameMode, convWin);
    if (!convForward(y, w, nullptr, gradI, convWin, acc, label + " gradI")) return false;
    // gradW[ic, kc] = sum x[b, ic, i] * im2col(gradO)[b, kc, i] with
    // kc = (oC, kH, kW) taken in gradW's memory order.
    const std::vector<int> kcOrder = vulkanConvStrideOrder(gradW, {0, 1, 2});
    auto colAxis = [](int a) { return a == 2 ? 1 : 2 + a; };
    const std::vector<int64_t> colShape{y.shape[0], oC, win.kernel[0], win.kernel[1],
                                        x.shape[2], x.shape[3]};
    std::vector<int> physical{0, 4, 5};
    for (int a : kcOrder) physical.push_back(colAxis(a));
    const VulkanConvView col = scratch(colShape, physical, y.elementType);
    if (!vol2col(y, col, win, 0.0, acc, label + " gradW im2col")) return false;
    VulkanConvView bm;  // [b*iH*iW, Kc]
    if (!vulkanConvMerge(vulkanConvPermute(col, physical), {3, 3}, bm)) {
      return fail(label + ": col scratch does not form a matrix");
    }
    VulkanConvView a;  // [iC, b*iH*iW]
    if (!matrixOperand(x, vulkanConvChannelMajorPerm(4), {1, 3}, label + " input", a)) {
      return false;
    }
    Target t;
    if (!target(gradW, vulkanConvJoin({3}, kcOrder), {1, 3}, acc, label + " gradW", t) ||
        !gemm(a, bm, t.matrix, acc, label + " gradW GEMM") ||
        !finishTarget(t, label + " gradW")) {
      return false;
    }
    if (hasGradB) {
      return channelSum(vulkanConvPermute(y, vulkanConvChannelMajorPerm(4)), gradB, acc,
                        label + " gradB");
    }
    return true;
  }

  // im2col (generic/nn/convo/im2col.cpp): IArgs kH, kW, sH, sW, pH, pW, dH,
  // dW (the IArg pads, always), TArg 0 the out-of-image value.
  bool buildIm2col() {
    const std::string label = slot.ident.opName;
    VulkanConvView x, col;
    if (!view(VulkanConvOperand::INPUT, 0, x) || !view(VulkanConvOperand::OUTPUT, 0, col) ||
        !requireRank(x, 4, label + " input") || !requireRank(col, 6, label + " output") ||
        !requireFloat(x, label + " input") || !requireFloat(col, label + " output")) {
      return false;
    }
    VulkanConvWindow win;
    if (!colWindow(0, 2, 4, 6, win)) return false;
    if (col.shape[0] != x.shape[0] || col.shape[1] != x.shape[1] ||
        col.shape[2] != win.kernel[0] || col.shape[3] != win.kernel[1]) {
      return fail(label + ": output " + vulkanConvShapeText(col.shape) +
                  " does not match [b, iC, kH, kW, oH, oW]");
    }
    return vol2col(x, col, win, tArg(0, 0.0), floatAcc({&x, &col}), label);
  }

  bool colWindow(int kernelIndex, int strideIndex, int padIndex, int dilationIndex,
                 VulkanConvWindow& win) {
    win.spatial = 2;
    for (int d = 0; d < 2; ++d) {
      if (kernelIndex >= 0) win.kernel[d] = iArg(kernelIndex + d, 1);
      win.stride[d] = iArg(strideIndex + d, 1);
      win.pad[d] = iArg(padIndex + d, 0);
      win.dilation[d] = iArg(dilationIndex + d, 1);
    }
    return checkWindow(win, slot.ident.opName);
  }

  // im2col_bp (in1 = col gradient, IArgs as im2col) and col2im (IArgs sH,
  // sW, pH, pW, imgH, imgW, dH, dW; kernel from the col shape): col2im
  // gather into the image.
  bool buildCol2im(bool im2colBp) {
    const std::string label = slot.ident.opName;
    VulkanConvView col, image;
    if (!view(VulkanConvOperand::INPUT, im2colBp ? 1 : 0, col) ||
        !view(VulkanConvOperand::OUTPUT, 0, image) || !requireRank(col, 6, label + " col") ||
        !requireRank(image, 4, label + " output") || !requireFloat(col, label + " col") ||
        !requireFloat(image, label + " output")) {
      return false;
    }
    VulkanConvWindow win;
    if (im2colBp) {
      if (!colWindow(0, 2, 4, 6, win)) return false;
      if (col.shape[2] != win.kernel[0] || col.shape[3] != win.kernel[1]) {
        return fail(label + ": col gradient does not match the kernel size");
      }
    } else {
      win.kernel[0] = col.shape[2];
      win.kernel[1] = col.shape[3];
      if (!colWindow(-1, 0, 2, 6, win)) return false;
    }
    if (col.shape[0] != image.shape[0] || col.shape[1] != image.shape[1]) {
      return fail(label + ": col " + vulkanConvShapeText(col.shape) +
                  " does not match image " + vulkanConvShapeText(image.shape));
    }
    return col2vol(col, image, win, floatAcc({&col, &image}), label);
  }

  // maxpool2d / avgpool2d (+bp), generic/nn/pooling: IArgs kH, kW, sH, sW,
  // pH, pW, dH, dW, isSameMode (cast to bool), extraParam0, data format.
  bool buildPool(bool average, bool backward) {
    const std::string label = slot.ident.opName;
    const bool channelsFirst = iArg(10, 0) == 0;
    const int64_t extraParam0 = iArg(9, 0);
    VulkanConvView xRaw, yRaw;
    if (!view(VulkanConvOperand::INPUT, 0, xRaw) || !requireRank(xRaw, 4, label + " input") ||
        !view(backward ? VulkanConvOperand::INPUT : VulkanConvOperand::OUTPUT,
              backward ? 1 : 0, yRaw) ||
        !requireRank(yRaw, 4, label + (backward ? " gradO" : " output"))) {
      return false;
    }
    const std::vector<int> toFirst = vulkanConvChannelFirstPerm(4);
    const VulkanConvView x = channelsFirst ? xRaw : vulkanConvPermute(xRaw, toFirst);
    const VulkanConvView y = channelsFirst ? yRaw : vulkanConvPermute(yRaw, toFirst);
    if (x.shape[0] != y.shape[0] || x.shape[1] != y.shape[1]) {
      return fail(label + ": input " + vulkanConvShapeText(xRaw.shape) +
                  " and pooled " + vulkanConvShapeText(yRaw.shape) + " disagree");
    }
    VulkanConvWindow win;
    if (!colWindow(0, 2, 4, 6, win)) return false;
    if (iArg(8, 0) != 0) {
      for (int d = 0; d < 2; ++d) {
        win.pad[d] = vulkanConvSamePad(x.shape[static_cast<size_t>(2 + d)],
                                       y.shape[static_cast<size_t>(2 + d)], win.kernel[d],
                                       win.stride[d], win.dilation[d]);
      }
    }
    const int64_t mode = average ? kVulkanConvPoolAvg : kVulkanConvPoolMax;
    std::string attrs = win.attr() + ", nd4j.conv_pool_mode = " + std::to_string(mode) + " : i64";
    if (x.isUnsigned) attrs += ", nd4j.conv_unsigned = true";
    const sd::DataType xType = input(0)->dataType();
    if (!backward) {
      // CUDA avgPooling2d: extraParam0 == 1 divides by kH*kW, anything else
      // by the in-bounds tap count.
      const int64_t divisor =
          extraParam0 == 1 ? kVulkanConvDivisorKernel : kVulkanConvDivisorCount;
      attrs += ", nd4j.conv_divisor = " + std::to_string(divisor) + " : i64";
      const std::string acc = x.accumulatorType;
      if (!average) {
        std::string lowest;
        if (!vulkanConvPoolLowest(xType, vulkanConvIsFloat(acc), lowest)) {
          return fail(label + ": no max-pool seed for the input dtype");
        }
        attrs += lowest;
      }
      return launch(kVulkanConvStagePool, label, acc, attrs, {x}, {y},
                    vulkanConvProduct(y.shape));
    }
    VulkanConvView gradIRaw;
    if (!view(VulkanConvOperand::OUTPUT, 0, gradIRaw) ||
        !requireFloat(yRaw, label + " gradO") || !requireFloat(gradIRaw, label + " gradI")) {
      return false;
    }
    const VulkanConvView gradI = channelsFirst ? gradIRaw : vulkanConvPermute(gradIRaw, toFirst);
    if (gradI.shape != x.shape) return fail(label + ": gradI must match the input shape");
    // CUDA pooling2dBP: 0 -> in-bounds count, 1 -> kH*kW, else no division.
    const int64_t divisor = extraParam0 == 0   ? kVulkanConvDivisorCount
                            : extraParam0 == 1 ? kVulkanConvDivisorKernel
                                               : kVulkanConvDivisorNone;
    attrs += ", nd4j.conv_divisor = " + std::to_string(divisor) + " : i64";
    if (!average) {
      std::string lowest;
      if (!vulkanConvPoolLowest(xType, true, lowest)) {
        return fail(label + ": no max-pool seed for the input dtype");
      }
      attrs += lowest;
    }
    return launch(kVulkanConvStagePoolBp, label, floatAcc({&x, &y, &gradI}), attrs, {x, y},
                  {gradI}, vulkanConvProduct(gradI.shape));
  }

  // resize_bilinear / resize_nearest_neighbor (helpers/cuda/image_resize.cu):
  // NHWC images (rank 3 = one image); BArg 0 alignCorners, BArg 1
  // halfPixelCenters. The size operand is never read (the output carries it).
  bool buildResize(bool nearest) {
    const std::string label = slot.ident.opName;
    VulkanConvView in, out;
    if (!view(VulkanConvOperand::INPUT, 0, in) || !view(VulkanConvOperand::OUTPUT, 0, out)) {
      return false;
    }
    NDArray* image = input(0);
    NDArray* result = output(0);
    if ((image->rankOf() != 3 && image->rankOf() != 4) ||
        result->rankOf() != image->rankOf()) {
      return fail(label + ": images and output must both be rank 3 or rank 4");
    }
    if (image->rankOf() == 3) {
      in = vulkanConvInsertAxis(in, 0, 1, 1);
      out = vulkanConvInsertAxis(out, 0, 1, 1);
    }
    if (in.shape[0] != out.shape[0] || in.shape[3] != out.shape[3]) {
      return fail(label + ": output " + vulkanConvShapeText(out.shape) +
                  " must keep the batch and channels of " + vulkanConvShapeText(in.shape));
    }
    const bool align = bArg(0);
    const bool half = bArg(1);
    if (align && half) {
      return fail(label + ": halfPixelCenters cannot be combined with alignCorners");
    }
    if (nearest && image->dataType() != result->dataType()) {
      return fail(label + ": input and output dtypes must match");
    }
    if (!nearest && !requireFloat(out, label + " output")) return false;
    if (in.shape[1] == out.shape[1] && in.shape[2] == out.shape[2]) {
      return copy(in, out, label + " (same size)");
    }
    // calculateResizeScale, in float like the CUDA helpers.
    float scale[2];
    for (int axis = 0; axis < 2; ++axis) {
      const int64_t inExtent = in.shape[static_cast<size_t>(1 + axis)];
      const int64_t outExtent = out.shape[static_cast<size_t>(1 + axis)];
      scale[axis] = (align && outExtent > 1)
                        ? static_cast<float>(inExtent - 1) / static_cast<float>(outExtent - 1)
                        : static_cast<float>(inExtent) / static_cast<float>(outExtent);
    }
    std::string attrs =
        ", nd4j.conv_resize = " +
        std::to_string(nearest ? kVulkanConvResizeNearest : kVulkanConvResizeBilinear) +
        " : i64, nd4j.conv_resize_scale = array<f64: " +
        mlirFloatLiteral(static_cast<double>(scale[0])) + ", " +
        mlirFloatLiteral(static_cast<double>(scale[1])) + ">";
    if (align) attrs += ", nd4j.conv_align_corners = true";
    if (half) attrs += ", nd4j.conv_half_pixel = true";
    if (in.isUnsigned) attrs += ", nd4j.conv_unsigned = true";
    const std::string acc = nearest ? in.accumulatorType : floatAcc({&out});
    return launch(kVulkanConvStageResize, label, acc, attrs, {in}, {out},
                  vulkanConvProduct(out.shape));
  }

  bool build() {
    if (numOut < 1 || numIn < 1) return fail("convolution op without operands");
    switch (emitter.recipe) {
      case VulkanKernelRecipe::CONV_CONV1D: return buildConv(1, false);
      case VulkanKernelRecipe::CONV_CONV1D_BP: return buildConv(1, true);
      case VulkanKernelRecipe::CONV_CONV2D: return buildConv(2, false);
      case VulkanKernelRecipe::CONV_CONV2D_BP: return buildConv(2, true);
      case VulkanKernelRecipe::CONV_CONV3D: return buildConv(3, false);
      case VulkanKernelRecipe::CONV_CONV3D_BP: return buildConv(3, true);
      case VulkanKernelRecipe::CONV_DEPTHWISE2D: return buildDepthwise(false);
      case VulkanKernelRecipe::CONV_DEPTHWISE2D_BP: return buildDepthwise(true);
      case VulkanKernelRecipe::CONV_SCONV2D: return buildSconv(false);
      case VulkanKernelRecipe::CONV_SCONV2D_BP: return buildSconv(true);
      case VulkanKernelRecipe::CONV_DECONV2D: return buildDeconv(false);
      case VulkanKernelRecipe::CONV_DECONV2D_BP: return buildDeconv(true);
      case VulkanKernelRecipe::CONV_IM2COL: return buildIm2col();
      case VulkanKernelRecipe::CONV_IM2COL_BP: return buildCol2im(true);
      case VulkanKernelRecipe::CONV_COL2IM: return buildCol2im(false);
      case VulkanKernelRecipe::CONV_MAXPOOL2D: return buildPool(false, false);
      case VulkanKernelRecipe::CONV_MAXPOOL2D_BP: return buildPool(false, true);
      case VulkanKernelRecipe::CONV_AVGPOOL2D: return buildPool(true, false);
      case VulkanKernelRecipe::CONV_AVGPOOL2D_BP: return buildPool(true, true);
      case VulkanKernelRecipe::CONV_RESIZE_BILINEAR: return buildResize(false);
      case VulkanKernelRecipe::CONV_RESIZE_NEAREST: return buildResize(true);
      default:
        return fail("recipe is not a convolution-family recipe");
    }
  }
};

static bool vulkanConvolutionAdmitted(const NativeSlot& slot, NDArray** inputs,
                                      int numIn, NDArray** outputs, int numOut,
                                      const VulkanDeviceCaps& caps) {
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return rejectAdmission("convolution: no catalog emitter");
  VulkanConvPlanner planner(*emitter, slot, inputs, numIn, outputs, numOut, caps);
  if (!planner.build()) {
    return rejectAdmission("convolution " + slot.ident.opName + ": " + planner.reason);
  }
  return true;
}

}  // namespace

bool VulkanSegmentRecorder::recordConvolutionStages(const NativeSlot& slot,
                                                    NDArray** inputs, int numIn,
                                                    NDArray** outputs, int numOut) {
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = "convolution " + slot.ident.opName + ": " + cause;
    return false;
  };
  if (handle_ == nullptr) return fail("no replay handle");
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  if (caps == nullptr) return fail("no device capabilities on the replay handle");
  const auto* emitter = emitterForSlot(slot);
  if (emitter == nullptr) return fail("no catalog emitter bound to the slot");
  VulkanConvPlanner planner(*emitter, slot, inputs, numIn, outputs, numOut, *caps);
  if (!planner.build()) return fail(planner.reason);
  const VulkanConvPlan& plan = planner.plan;

  // Bind only the operands a stage references (resize's size input and
  // im2col_bp's shape-only x are never read).
  std::vector<char> inputUsed(static_cast<size_t>(numIn), 0);
  std::vector<char> outputUsed(static_cast<size_t>(numOut), 0);
  for (const auto& spec : plan.stages) {
    for (const auto* list : {&spec.ins, &spec.outs}) {
      for (const VulkanConvView& v : *list) {
        if (v.kind == VulkanConvOperand::INPUT) inputUsed[static_cast<size_t>(v.index)] = 1;
        if (v.kind == VulkanConvOperand::OUTPUT) outputUsed[static_cast<size_t>(v.index)] = 1;
      }
    }
  }
  bindings_.reserve(bindings_.size() + static_cast<size_t>(numIn + numOut));
  std::vector<OperandBinding*> inputBindings(static_cast<size_t>(numIn), nullptr);
  std::vector<OperandBinding*> outputBindings(static_cast<size_t>(numOut), nullptr);
  for (int i = 0; i < numIn; ++i) {
    if (!inputUsed[static_cast<size_t>(i)]) continue;
    // Wiring tags, exactly recordOp()'s convention.
    int external = -1;
    int internal = -1;
    if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0) {
        external = -(source + 1);
      } else {
        internal = source;
      }
    }
    inputBindings[static_cast<size_t>(i)] =
        bindSamplerArray(inputs[i], false, external, internal);
    if (inputBindings[static_cast<size_t>(i)] == nullptr) {
      return fail("binding input " + std::to_string(i) + " failed: " +
                  lastRecordFailureReason_);
    }
  }
  for (int o = 0; o < numOut; ++o) {
    if (!outputUsed[static_cast<size_t>(o)]) continue;
    outputBindings[static_cast<size_t>(o)] = bindSamplerArray(outputs[o], true, -1, -1);
    if (outputBindings[static_cast<size_t>(o)] == nullptr) {
      return fail("binding output " + std::to_string(o) + " failed: " +
                  lastRecordFailureReason_);
    }
  }

  // Op-owned scratch (col buffers, packed operands, GEMM results). Capacity
  // is reserved first and pointers are taken only after every allocation.
  tokenSamplerScratchBindings_.reserve(tokenSamplerScratchBindings_.size() +
                                       plan.scratchBytes.size());
  std::vector<int> scratchIndices;
  scratchIndices.reserve(plan.scratchBytes.size());
  for (int64_t bytes : plan.scratchBytes) {
    const int index = allocateScratchBuffer(static_cast<VkDeviceSize>(bytes),
                                            /*readBeforeWrite=*/false);
    if (index < 0) return fail("scratch allocation failed: " + lastRecordFailureReason_);
    scratchIndices.push_back(index);
  }
  std::vector<OperandBinding*> scratchBindings;
  scratchBindings.reserve(scratchIndices.size());
  for (int index : scratchIndices) {
    scratchBindings.push_back(&tokenSamplerScratchBindings_[static_cast<size_t>(index)]);
  }

  auto operandFor = [&](const VulkanConvView& v) {
    SamplerStageOperand operand;
    if (v.kind == VulkanConvOperand::INPUT) {
      operand = realOperand(inputs[v.index], v.elementType,
                            inputBindings[static_cast<size_t>(v.index)]);
    } else if (v.kind == VulkanConvOperand::OUTPUT) {
      operand = realOperand(outputs[v.index], v.elementType,
                            outputBindings[static_cast<size_t>(v.index)]);
    } else {
      operand = scratchOperand(v.shape, v.elementType,
                               scratchBindings[static_cast<size_t>(v.index)]);
    }
    operand.viewShape = v.shape;
    operand.viewStrides = v.strides;
    return operand;
  };

  const std::string hashText = std::to_string(static_cast<long long>(slot.ident.opHash));
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const VulkanConvStageSpec& spec = plan.stages[s];
    std::vector<SamplerStageOperand> ins;
    std::vector<SamplerStageOperand> outs;
    std::vector<OperandBinding*> operands;
    for (const VulkanConvView& v : spec.ins) {
      ins.push_back(operandFor(v));
      operands.push_back(ins.back().binding);
    }
    for (const VulkanConvView& v : spec.outs) {
      outs.push_back(operandFor(v));
      operands.push_back(outs.back().binding);
    }
    const std::string mlir = emitStageCarrierModule(
        slot.ident.opHash, spec.accTs,
        ", nd4j.conv_stage = " + std::to_string(spec.stage) + " : i64" + spec.attrs, ins,
        outs);
    if (!recordCarrierStageDispatch("convolution " + slot.ident.opName + " stage " +
                                        std::to_string(s) + " (" + spec.label + ")",
                                    "conv:" + std::to_string(s) + ":" + hashText, mlir,
                                    spec.gx, spec.gy, operands)) {
      return false;
    }
  }
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: convolution op=%s recipe=%d dispatches=%d scratch=%d "
           "workgroup=%lld",
           slot.ident.opName.c_str(), static_cast<int>(emitter->recipe),
           static_cast<int>(plan.stages.size()), static_cast<int>(plan.scratchBytes.size()),
           static_cast<long long>(planner.workgroup));
  return true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  END convolution family (VulkanLoweringContract::CONVOLUTION)
// ═════════════════════════════════════════════════════════════════════════════


bool VulkanSegmentRecorder::recordTokenSamplerSession(sd::LongType opHash, NDArray* logitsRow,
                                                      NDArray* promptIds,
                                                      const TokenSamplerSessionPlan& plan,
                                                      const std::vector<uint32_t>& initialWords,
                                                      int& recordScratchIndex) {
  recordScratchIndex = -1;
  lastRecordFailureReason_.clear();
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = "token sampler session: " + cause;
    return false;
  };
  if (handle_ == nullptr) return fail("no replay handle");
  if (logitsRow == nullptr || logitsRow->rankOf() < 1 || logitsRow->rankOf() > 3 ||
      logitsRow->isEmpty() || vulkanSamplerRows(logitsRow) != 1 ||
      vulkanSamplerVocab(logitsRow) <= 0 ||
      (logitsRow->rankOf() == 3 && logitsRow->sizeAt(1) <= 0)) {
    return fail("logits must be one non-empty row ([V], [1, V] or [1, S, V])");
  }
  if (!vulkanTokenSampleParamWordCountValid(initialWords.size())) {
    return fail("initial runtime words must be one VulkanTokenSampleParamWords header plus a "
                "power-of-two stop-id block (vulkanPackTokenSampleParamWords)");
  }
  const int64_t cols = vulkanSamplerVocab(logitsRow);
  const VulkanDeviceCaps* caps = handle_->getDeviceCaps();
  if (caps == nullptr) return fail("replay handle has no device capabilities");
  std::string logitsElem;
  std::string typeReason;
  if (!vulkanSamplerElementType(logitsRow->dataType(), caps, logitsElem, typeReason) ||
      !vulkanSamplerIsFloatElement(logitsElem)) {
    return fail("logits: " +
                (typeReason.empty() ? std::string("not a floating-point dtype") : typeReason));
  }
  if (!caps->int64) {
    return fail("the INT64 token record (and f64 binary64 exp/log expansion) needs "
                "shaderInt64 on this device");
  }
  if (plan.penalties &&
      (promptIds == nullptr || promptIds->rankOf() != 2 || promptIds->sizeAt(0) != 1 ||
       promptIds->sizeAt(1) <= 0 || promptIds->dataType() != DataType::INT64)) {
    return fail("penalties need a session-owned rank-2 [1, L] INT64 prompt-id buffer");
  }

  bindings_.reserve(bindings_.size() + 2);
  // The logits row is the session's external input 0, re-resolved per step
  // through refreshExternalInputBindings().
  OperandBinding* logitsBinding = bindSamplerArray(logitsRow, false, 0, -1);
  if (logitsBinding == nullptr) return fail("binding logits failed: " + lastRecordFailureReason_);
  OperandBinding* promptBinding = nullptr;
  if (plan.penalties) {
    promptBinding = bindSamplerArray(promptIds, false, -1, -1);
    if (promptBinding == nullptr) {
      return fail("binding prompt ids failed: " + lastRecordFailureReason_);
    }
  }

  OperandBinding* params = allocateRuntimeParamsBinding(
      VulkanLoweringContract::TOKEN_SAMPLER, nullptr, static_cast<int>(logitsRow->dataType()),
      initialWords);
  if (params == nullptr) return fail("runtime-params binding failed: " + lastRecordFailureReason_);

  tokenSamplerScratchBindings_.reserve(tokenSamplerScratchBindings_.size() +
                                       kVulkanSamplerMaxScratchPerOp);
  const size_t scratchCapacity = tokenSamplerScratchBindings_.capacity();
  VulkanSamplerSequence seq(
      opHash, vulkanSamplerWorkgroupSize(*caps), /*grid=*/1, params,
      [this, scratchCapacity](VkDeviceSize bytes) -> OperandBinding* {
        if (tokenSamplerScratchBindings_.size() >= scratchCapacity) {
          lastRecordFailureReason_ = "token sampler scratch roles exceed the per-op reservation";
          return nullptr;
        }
        const int index = allocateScratchBuffer(bytes, /*readBeforeWrite=*/false);
        return index < 0 ? nullptr : &tokenSamplerScratchBindings_[static_cast<size_t>(index)];
      },
      [this, opHash](VulkanTokenSamplerStage stage, int64_t grid, const SamplerStagePlan& plan) {
        return recordSamplerStageDispatch(opHash, stage, plan.mlir, grid, plan.operands);
      });

  const SamplerStageOperand raw2D = vulkanSamplerRowsView(logitsRow, logitsElem, logitsBinding);
  const SamplerStageOperand raw3D = vulkanSamplerLastPositionView(logitsRow, logitsElem, logitsBinding);
  const SamplerStageOperand record = seq.buf("record", {1, 2}, "i64");
  bool recorded = seq.ok();

  if (plan.greedy) {
    // GREEDY strategy: one argmax kernel on the raw row, stop suppression
    // folded in, values compared as f32 like the CPU.
    recorded = recorded && seq.select(/*greedy=*/true, raw2D, record, /*layout=*/1, nullptr,
                                      /*suppressStops=*/true);
  } else {
    // Penalties and filters run in the logits' own dtype (the CPU applies
    // them to T) on one [1, 1, V] working row; the first of them reads the
    // raw logits (with stop suppression), the rest run in place.
    SamplerStageOperand counts;
    SamplerStageOperand selectIn = raw2D;
    bool suppress = true;
    const bool filters = plan.penalties || plan.minP || plan.typicalP || plan.xtc;
    if (filters) {
      const SamplerStageOperand workT = seq.buf("workT", {1, 1, cols}, logitsElem);
      SamplerStageOperand source = raw3D;
      if (plan.penalties) {
        // Counts stay resident: rebuilt from the prompt ids on the
        // countsReset step, then extended by the select's append.
        counts = seq.buf("counts", {1, cols}, "i32");
        const SamplerStageOperand ids = realOperand(promptIds, "i64", promptBinding);
        recorded = recorded && seq.penalties(source, &ids, workT, &counts, suppress);
        source = workT;
        suppress = false;
      } else if (plan.minP) {
        recorded = recorded && seq.filter(VulkanTokenSamplerStage::kMinP, source, workT, suppress);
        source = workT;
        suppress = false;
      }
      if (plan.typicalP) {
        recorded = recorded &&
                   seq.filter(VulkanTokenSamplerStage::kTypicalP, source, workT, suppress);
        source = workT;
        suppress = false;
      }
      if (plan.xtc) {
        recorded = recorded && seq.filter(VulkanTokenSamplerStage::kXtc, source, workT, suppress);
        source = workT;
        suppress = false;
      }
      selectIn = scratchOperand({1, cols}, logitsElem, workT.binding);
    }
    // Inner tokenSample: greedy argmax or the fused temperature / top-k /
    // top-p / CDF kernel; it writes the record and appends the token to the
    // resident counts (zeroing them first on the countsReset step, so step
    // k+1 sees exactly the generated tokens [0, k]).
    recorded = recorded && seq.select(plan.selectGreedy, selectIn, record, /*layout=*/1,
                                      plan.penalties ? &counts : nullptr, suppress);
  }
  if (!recorded || !seq.ok()) {
    return fail(lastRecordFailureReason_.empty() ? "stage sequence failed"
                                                 : lastRecordFailureReason_);
  }
  recordScratchIndex = static_cast<int>(record.binding - tokenSamplerScratchBindings_.data());
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: token sampler session vocab=%lld workgroup=%lld "
           "dispatches=%d",
           static_cast<long long>(cols), static_cast<long long>(seq.workgroupSize()),
           seq.dispatchCount());
  return true;
}

const VulkanSegmentRecorder::OperandBinding* VulkanSegmentRecorder::tokenSamplerScratchBinding(
    int index) const {
  if (index < 0 || static_cast<size_t>(index) >= tokenSamplerScratchBindings_.size()) {
    return nullptr;
  }
  return &tokenSamplerScratchBindings_[static_cast<size_t>(index)];
}

// ─────────────────────────────────────────────────────────────────────────────
//  recordDispatch — allocate descriptor set, write buffers, cmd dispatch
// ─────────────────────────────────────────────────────────────────────────────

bool VulkanSegmentRecorder::recordDispatch(
    VkPipeline pipeline,
    VkPipelineLayout pipelineLayout,
    VkDescriptorSetLayout descSetLayout,
    const std::vector<uint32_t>& descriptorBindings,
    const std::vector<OperandBinding*>& operands,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ,
    const std::vector<uint32_t>& pushConstantWords, bool bufferAddresses) {
  if (descriptorBindings.empty() ||
      descriptorBindings.size() != operands.size() ||
      operands.size() > std::numeric_limits<uint32_t>::max()) {
    lastRecordFailureReason_ =
        "descriptor ABI/operand mismatch (bindings=" +
        std::to_string(descriptorBindings.size()) +
        " operands=" + std::to_string(operands.size()) + ")";
    return false;
  }

  VkDevice dev = handle_->getDevice();

  std::vector<OperandBinding*> addressOperands;
  std::vector<uint32_t> addressBindings{0u};
  if (bufferAddresses) {
    auto* context = VulkanDeviceContext::getContext(handle_->getDeviceId());
    if (context == nullptr || !context->caps().bufferDeviceAddress ||
        operands.size() > std::numeric_limits<size_t>::max() / (2 * sizeof(uint32_t))) {
      lastRecordFailureReason_ = "buffer-address binding is unavailable or too large";
      return false;
    }
    const VkDeviceSize tableBytes = operands.size() * 2 * sizeof(uint32_t);
    if (context->caps().maxStorageBufferRange != 0 && tableBytes > context->caps().maxStorageBufferRange) {
      lastRecordFailureReason_ = "buffer-address table itself exceeds the storage-buffer range";
      return false;
    }
    std::vector<uint32_t> words;
    words.reserve(operands.size() * 2);
    for (auto* operand : operands) {
      const VkDeviceAddress address = operand != nullptr ? context->bufferAddress(operand->buffer) : 0;
      if (address == 0) { lastRecordFailureReason_ = "operand has no bound GPU buffer address"; return false; }
      words.push_back(static_cast<uint32_t>(address));
      words.push_back(static_cast<uint32_t>(address >> 32));
    }
    auto* table = allocateRuntimeParamsBinding(VulkanLoweringContract::DEFAULT, nullptr, 0,
                                               std::move(words), true);
    if (table == nullptr) return false;
    addressOperands.push_back(table);
  }
  const auto& deviceOperands = bufferAddresses ? addressOperands : operands;
  const auto& deviceBindings = bufferAddresses ? addressBindings : descriptorBindings;
  for (auto* operand : deviceOperands) {
    const auto* caps = handle_->getDeviceCaps();
    if (operand == nullptr || operand->buffer == VK_NULL_HANDLE || operand->bytes == 0 ||
        (caps != nullptr && caps->maxStorageBufferRange != 0 && operand->bytes > caps->maxStorageBufferRange)) {
      lastRecordFailureReason_ = "invalid or oversized logical storage-buffer descriptor";
      return false;
    }
  }

  // Allocate exactly the descriptors declared by this shader interface.
  VkDescriptorPoolSize poolSize = {};
  poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  poolSize.descriptorCount = static_cast<uint32_t>(deviceOperands.size());


  VkDescriptorPoolCreateInfo poolInfo = {};
  poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  poolInfo.maxSets = 1;
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes = &poolSize;

  VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
  const VkResult poolResult =
      vkCreateDescriptorPool(dev, &poolInfo, nullptr, &descriptorPool);
  if (poolResult != VK_SUCCESS) {
    lastRecordFailureReason_ = "vkCreateDescriptorPool failed (result=" +
                               std::to_string(static_cast<int>(poolResult)) +
                               ")";
    return false;
  }

  VkDescriptorSetAllocateInfo dsAllocInfo = {};
  dsAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsAllocInfo.descriptorPool = descriptorPool;
  dsAllocInfo.descriptorSetCount = 1;
  dsAllocInfo.pSetLayouts = &descSetLayout;

  VkDescriptorSet ds = VK_NULL_HANDLE;
  const VkResult setResult = vkAllocateDescriptorSets(dev, &dsAllocInfo, &ds);
  if (setResult != VK_SUCCESS) {
    lastRecordFailureReason_ = "vkAllocateDescriptorSets failed (result=" +
                               std::to_string(static_cast<int>(setResult)) +
                               ")";
    vkDestroyDescriptorPool(dev, descriptorPool, nullptr);
    return false;
  }
  descriptorPools_.push_back(descriptorPool);

  std::vector<VkDescriptorBufferInfo> bufInfos(deviceOperands.size());
  std::vector<VkWriteDescriptorSet> writes(deviceOperands.size());
  for (size_t i = 0; i < deviceOperands.size(); ++i) {
    bufInfos[i].buffer = deviceOperands[i]->buffer;
    bufInfos[i].offset = 0;
    bufInfos[i].range = deviceOperands[i]->bytes;

    writes[i] = {};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ds;
    writes[i].dstBinding = deviceBindings[i];
    writes[i].dstArrayElement = 0;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &bufInfos[i];
  }
  vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()),
                         writes.data(), 0, nullptr);

  // Dependency-aware ordering against earlier dispatches in this command
  // buffer (the explicit form of CUDA's in-order stream semantics).
  if (bufferAddresses) {
    auto tracked = operands;
    tracked.push_back(addressOperands.front());
    auto* savedWrites = declaredDispatchWrites_;
    std::vector<uint8_t> writes;
    if (savedWrites != nullptr && savedWrites->size() == operands.size()) writes = *savedWrites;
    else writes.assign(operands.size(), 1u);
    writes.push_back(0u);  // The address table is read-only.
    declaredDispatchWrites_ = &writes;
    recordHazardBarriers(tracked);
    declaredDispatchWrites_ = savedWrites;
  } else {
    recordHazardBarriers(operands);
  }

  // Record the exact workgroup grid encoded by this operation's GPU kernel,
  // with its per-dispatch push-constant words (if any).
  handle_->recordDispatch(
      pipeline, pipelineLayout, ds, groupCountX, groupCountY, groupCountZ,
      pushConstantWords.empty() ? nullptr : pushConstantWords.data(),
      static_cast<uint32_t>(pushConstantWords.size() * sizeof(uint32_t)));

  // No unconditional barrier here: the next dispatch emits exactly the
  // dependency its operands need (recordHazardBarriers), and endCapture's
  // trailing barrier publishes this buffer's writes to later queue work.
  return true;
}

void VulkanSegmentRecorder::recordHazardBarriers(
    const std::vector<OperandBinding*>& operands) {
  // A new capture starts with no dispatch in flight inside the command buffer
  // (the handle's leading barrier orders it after earlier queue work).
  if (hazardEpoch_ != handle_->captureEpoch()) {
    hazardEpoch_ = handle_->captureEpoch();
    hazardWrites_.clear();
    hazardReads_.clear();
  }
  const std::vector<uint8_t>* declared = declaredDispatchWrites_;
  const bool exact = declared != nullptr && declared->size() == operands.size();

  auto contains = [](const std::vector<VkBuffer>& set, VkBuffer buffer) {
    return std::find(set.begin(), set.end(), buffer) != set.end();
  };

  std::vector<VkBuffer> rawOrWaw;  // earlier writes this dispatch touches
  bool war = false;                // this dispatch overwrites an earlier read
  for (size_t i = 0; i < operands.size(); ++i) {
    const OperandBinding* operand = operands[i];
    if (operand == nullptr || operand->buffer == VK_NULL_HANDLE) continue;
    // Undeclared dispatches (carrier and sampler stages) are treated as
    // writing every operand: correct for any stage, never under-ordered.
    const bool writes = exact ? (*declared)[i] != 0 : true;
    if (contains(hazardWrites_, operand->buffer)) {
      if (!contains(rawOrWaw, operand->buffer)) rawOrWaw.push_back(operand->buffer);
    } else if (writes && contains(hazardReads_, operand->buffer)) {
      war = true;
    }
  }

  if (!rawOrWaw.empty()) {
    // RAW / WAW: make the earlier writes to these buffers available and
    // visible. The barrier is also a full compute-stage execution dependency,
    // so every earlier read (WAR) is ordered and the read set restarts. Writes
    // to buffers outside this barrier were not made visible by it and stay
    // tracked for a later memory dependency.
    handle_->recordHazardBarrier(rawOrWaw.data(),
                                 static_cast<uint32_t>(rawOrWaw.size()), true);
    hazardWrites_.erase(
        std::remove_if(hazardWrites_.begin(), hazardWrites_.end(),
                       [&](VkBuffer buffer) { return contains(rawOrWaw, buffer); }),
        hazardWrites_.end());
    hazardReads_.clear();
  } else if (war) {
    // WAR only: an execution dependency suffices (no cache operation).
    // Earlier writes are not made visible by it, so they stay tracked.
    handle_->recordHazardBarrier(nullptr, 0, false);
    hazardReads_.clear();
  }

  for (size_t i = 0; i < operands.size(); ++i) {
    const OperandBinding* operand = operands[i];
    if (operand == nullptr || operand->buffer == VK_NULL_HANDLE) continue;
    const bool writes = exact ? (*declared)[i] != 0 : true;
    std::vector<VkBuffer>& set = writes ? hazardWrites_ : hazardReads_;
    if (!contains(set, operand->buffer)) set.push_back(operand->buffer);
  }
}

// Stage carrier of a split reduction (ReduceNDToSpirv's nd4j.reduce_stage):
// the single-dispatch reduction carrier text plus the stage attributes and
// the trailing `%partials: memref<Nxi32> {nd4j.reduce_partials}` argument.
// The argument is last, so every other descriptor binding keeps its number.
// Empty when the carrier lacks the anchors the reduction emitter writes.
static std::string vulkanReduceStageModule(const std::string& carrier,
                                           int stage, int64_t chunks,
                                           int64_t partialWords) {
  static const std::string kSignatureEnd = ") {\n    linalg.generic {";
  static const std::string kReduceAttr = "nd4j.nd_reduce = true,\n";
  const size_t signature = carrier.find(kSignatureEnd);
  const size_t attr = carrier.find(kReduceAttr);
  if (signature == std::string::npos || attr == std::string::npos ||
      attr < signature ||
      carrier.find(kSignatureEnd, signature + 1) != std::string::npos ||
      carrier.find(kReduceAttr, attr + 1) != std::string::npos) {
    return "";
  }
  std::string text = carrier;
  text.replace(attr, kReduceAttr.size(),
               "nd4j.nd_reduce = true, nd4j.reduce_stage = " +
                   std::to_string(stage) + " : i64, nd4j.reduce_chunks = " +
                   std::to_string(static_cast<long long>(chunks)) +
                   " : i64,\n");
  text.insert(signature,
              ", %partials: memref<" +
                  std::to_string(static_cast<long long>(partialWords)) +
                  "xi32> {nd4j.reduce_partials}");
  return text;
}

// ─────────────────────────────────────────────────────────────────────────────
//  recordOp — main entry point called once per slot during capture
// ─────────────────────────────────────────────────────────────────────────────

bool VulkanSegmentRecorder::recordOp(const NativeSlot& slot,
                                      NDArray** inputs, int numIn,
                                      NDArray** outputs, int numOut,
                                      RandomGenerator* randomState) {
  const std::string& opName = slot.ident.opName;
  lastRecordFailureReason_.clear();
  // Every failure exit below records "<op>: <cause>" so eager and plan callers
  // report the exact cause instead of a generic "recordOp failed".
  const auto fail = [&](const std::string& cause) {
    const std::string identity =
        slot.legacy.legacyOpType != LEGACY_NOT_SET
            ? "legacyType=" + std::to_string(slot.legacy.legacyOpType) +
                  " opNum=" + std::to_string(slot.legacy.legacyOpNum)
            : "descriptorHash=" + std::to_string(slot.ident.opHash);
    lastRecordFailureReason_ = "op '" + opName + "' (" + identity + "): " +
                               cause;
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: recordOp failed: %s",
             lastRecordFailureReason_.c_str());
    return false;
  };
  const VulkanOpHandler* handler = findVulkanHandler(slot);
  const auto* emitter = emitterForSlot(slot);
  if (handler == nullptr || emitter == nullptr) {
    return fail(handler == nullptr ? "no Vulkan handler for descriptor"
                                   : "no Vulkan emitter for descriptor");
  }
  // Every output empty: CUDA returns before any launch, so record nothing and
  // count the deliberate no-op (callers accept a zero-dispatch recording
  // when deliberateNoOpCount() is positive) -- unless the CPU/CUDA op raises
  // for that empty output (vulkanEmptyOutputRejected).
  {
    std::string emptyReason;
    if (vulkanEmptyOutputRejected(slot, inputs, numIn, outputs, numOut, emptyReason)) {
      return fail(emptyReason);
    }
  }
  if (allOutputsEmpty(outputs, numOut)) {
    ++deliberateNoOps_;
    DSP_DIAG(GRAPH_REPLAY,
             "VulkanSegmentRecorder::recordOp opName=%s: every output is "
             "empty, recorded as a no-op",
             opName.c_str());
    return true;
  }
  // General multi-stage ops (Where, pad, unique, scatter_nd_update,
  // layer_norm_bp, tensormmul, ...): recorded by recordGeneralOpStages().
  if (emitter->loweringContract == VulkanLoweringContract::GENERAL_STAGES) {
    if (!recordGeneralOpStages(slot, inputs, numIn, outputs, numOut)) {
      return fail(lastRecordFailureReason_.empty()
                      ? "recordGeneralOpStages failed"
                      : lastRecordFailureReason_);
    }
    return true;
  }
  // TOKEN_SAMPLER ops are a fixed, multi-dispatch stage SEQUENCE (deviation
  // #1), not the one-emitMlirModule/one-dispatch shape every other emitter
  // below assumes -- hand off to the dedicated recorder entirely before
  // emitMlirModule/randomState/the generic binding loop are ever reached.
  // recordTokenSamplerStages() never calls back into recordOp().
  if (emitter->loweringContract == VulkanLoweringContract::TOKEN_SAMPLER) {
    if (!recordTokenSamplerStages(slot, inputs, numIn, outputs, numOut)) {
      return fail(lastRecordFailureReason_.empty()
                      ? "recordTokenSamplerStages failed"
                      : lastRecordFailureReason_);
    }
    return true;
  }
  // legacy_sort family: the same multi-dispatch shape (copy, then bitonic
  // passes or one oesTad dispatch), recorded by recordLegacySortStages().
  if (emitter->loweringContract == VulkanLoweringContract::SORT) {
    if (!recordLegacySortStages(slot, inputs, numIn, outputs, numOut)) {
      return fail(lastRecordFailureReason_.empty()
                      ? "recordLegacySortStages failed"
                      : lastRecordFailureReason_);
    }
    return true;
  }
  // Convolution / pooling / resize: the CUDA ConvolutionUtils stage sequence
  // (vol2col + block-matmul GEMMs + col2vol/bias/channel-sum, direct pooling
  // and resize kernels), recorded by recordConvolutionStages().
  if (emitter->loweringContract == VulkanLoweringContract::CONVOLUTION) {
    if (!recordConvolutionStages(slot, inputs, numIn, outputs, numOut)) {
      return fail(lastRecordFailureReason_.empty()
                      ? "recordConvolutionStages failed"
                      : lastRecordFailureReason_);
    }
    return true;
  }
  // This call's operand roles (in-place writes, RNG draw) - derived from the
  // operands, not the catalog's static masks (vulkanDispatchRoles).
  VulkanDispatchRoles roles;
  {
    std::string rolesWhy;
    if (!vulkanDispatchRoles(*emitter, slot, inputs, numIn, outputs, numOut,
                             roles, rolesWhy)) {
      return fail("operand roles: " + rolesWhy);
    }
  }
  const bool usesRandomState = roles.randomState;
  if (usesRandomState && (randomState == nullptr || roles.randomSteps <= 0)) {
    return fail(randomState == nullptr
                    ? "runtime random-state contract is incomplete: the call "
                      "draws random numbers but its context RandomGenerator "
                      "was not passed to the recorder"
                    : "runtime random-state contract is incomplete: no "
                      "positive draw count");
  }
  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder::recordOp opName=%s numIn=%d numOut=%d",
           opName.c_str(), numIn, numOut);

  // Emit MLIR module text.
  std::string mlir = emitMlirModule(slot, inputs, numIn, outputs, numOut);
  if (mlir.empty()) {
    return fail("MLIR emission returned an empty module");
  }

  // Bind inputs first, then outputs so descriptor order matches the MLIR
  // function signature. A graph value must retain one VkBuffer across producer
  // and consumer dispatches, just as CUDA graph capture retains one device
  // pointer. Intern by DataBuffer identity instead of allocating per op.
  // Reserve the maximum number of new bindings up front so pointers collected
  // below remain stable while this op is assembled.
  bindings_.reserve(bindings_.size() + static_cast<size_t>(numIn + numOut));

  auto findBinding = [&](NDArray* array) -> OperandBinding* {
    if (array == nullptr || array->dataBuffer() == nullptr) return nullptr;
    for (auto& existing : bindings_) {
      if (existing.dataBuffer == array->dataBuffer()) {
        return &existing;
      }
    }
    return nullptr;
  };

  const bool usesRuntimeParams = hasVulkanEmitterTrait(
      *emitter, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS);
  std::vector<OperandBinding*> operands;
  operands.reserve(static_cast<size_t>(numIn + numOut +
                                       (usesRandomState ? 1 : 0) +
                                       (usesRuntimeParams ? 1 : 0)));
  // Operands this dispatch writes (outputs, in-place inputs, RNG state): the
  // write set of the dependency-aware barrier tracking in recordDispatch.
  std::vector<const OperandBinding*> dispatchWrites;
  dispatchWrites.reserve(static_cast<size_t>(numOut + 1));

  if (usesRandomState) {
    randomStateBindings_.emplace_back();
    RandomStateBinding& stateBinding = randomStateBindings_.back();
    stateBinding.hostState = randomState;
    stateBinding.steps = roles.randomSteps;

    VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
    const VkDeviceSize stateBytes = sizeof(VulkanRandomStateWords);
    try {
      stateBinding.operand.specialToken =
          pool.allocate(handle_->getDeviceId(), stateBytes);
    } catch (const std::exception& error) {
      safeSetErrorContext(1, error.what());
      randomStateBindings_.pop_back();
      return fail(std::string("random-state allocation failed: ") +
                  error.what());
    }

    VulkanAllocRecord record;
    if (stateBinding.operand.specialToken == nullptr ||
        !pool.queryRecord(stateBinding.operand.specialToken, record) ||
        record.buffer == VK_NULL_HANDLE ||
        record.logicalDevice != handle_->getDevice() ||
        record.deviceId != handle_->getDeviceId() ||
        record.logicalSize < stateBytes) {
      if (stateBinding.operand.specialToken != nullptr) {
        pool.freeImmediate(stateBinding.operand.specialToken);
      }
      randomStateBindings_.pop_back();
      return fail("random-state buffer is incompatible with replay device " +
                  std::to_string(handle_->getDeviceId()));
    }

    stateBinding.operand.buffer = record.buffer;
    stateBinding.operand.bytes = stateBytes;
    stateBinding.operand.readBeforeWrite = true;
    operands.push_back(&stateBinding.operand);
    dispatchWrites.push_back(&stateBinding.operand);
  }

  const auto* bindingEmitter = emitterForSlot(slot);
  for (int i = 0; i < numIn; ++i) {
    if (bindingEmitter != nullptr && inputs[i] != nullptr &&
        (inputs[i]->isEmpty() ||
         hasVulkanOpTrait(*bindingEmitter,
                          sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT)) &&
        vulkanInputIsAbsentPlaceholder(*bindingEmitter,
                                       static_cast<unsigned>(i))) {
      // Admission accepted this input as either an absent optional input or
      // a metadata-only producer's (OP_TRAIT_SHAPE_ONLY_OUTPUT) input whose
      // values are baked into the MLIR module as constants and never read
      // from the bound buffer. Either way, bind the recorder-owned,
      // always-local placeholder instead of the real (possibly
      // cross-device) array — this is what makes the input need no
      // residency/storage on the execution device. Since the placeholder
      // binding never sets externalInputIndex, refreshExternalInputBindings
      // correctly never re-points it at the real array on replay either.
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) {
        return fail("binding absent input " + std::to_string(i) +
                    " failed: " + lastRecordFailureReason_);
      }
      operands.push_back(placeholder);
      continue;
    }
    if (inputs[i] != nullptr && inputs[i]->lengthOf() == 0) {
      // An empty operand has no elements to read (CUDA passes its null
      // device pointer and the kernel's loops run zero times over it): bind
      // the placeholder so the descriptor ABI stays complete without a
      // zero-byte buffer.
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) {
        return fail("binding empty input " + std::to_string(i) +
                    " failed: " + lastRecordFailureReason_);
      }
      operands.push_back(placeholder);
      continue;
    }
    OperandBinding* binding = findBinding(inputs[i]);
    if (binding == nullptr) {
      bindings_.emplace_back();
      binding = &bindings_.back();
      if (!allocateBinding(inputs[i], /*readBeforeWrite=*/true, *binding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding input " + std::to_string(i) + " failed: " + cause);
      }
      // Tag direct external-input origin (negative wiring source index, per
      // the plan's "-(source+1) == external index" convention -- see
      // NativeDynamicShapePlan.cpp's collectOperands) so
      // prepareReplayInputs() can re-resolve this binding's DataBuffer from
      // the CURRENT caller-supplied externalInputs[] on every replay instead
      // of trusting this capture-time pointer forever.
      // Eager-mode slots (VulkanEagerExecutor.cpp) set wiring.numInputs but
      // never allocate wiring.inputSourceIndices -- there is no segment to
      // source operands from, the caller's NDArray*s ARE the operands. Guard
      // the pointer, not just the count: externalInputIndex simply stays -1
      // for those bindings, which is correct since eager recordings are not
      // replayed/refreshed across calls the way captured segments are.
      if (slot.wiring.inputSourceIndices != nullptr &&
          i < slot.wiring.numInputs) {
        const int source = slot.wiring.inputSourceIndices[i];
        if (source < 0) {
          binding->externalInputIndex = -(source + 1);
        } else {
          // Intra-segment producer slot (e.g. a view-producer's reshape/
          // permute/slice output). Tag it so refreshExternalInputBindings()
          // can re-resolve `dataBuffer` from the live outputSlots_[source]
          // on every replay -- this value's DataBuffer object is not
          // guaranteed to outlive the call that produced it (it may share
          // storage with, and be destroyed alongside, a caller-supplied
          // array that gets closed between calls).
          binding->internalSourceSlotIndex = source;
        }
      }
    } else if (!binding->writtenBySegment) {
      // This value originates outside the recorded command buffer.
      binding->readBeforeWrite = true;
    }
    if (roles.inputWritten(i)) {
      // The kernel updates this input's storage in place; replay must publish
      // the device copy as authoritative (markReplayOutputs), or the caller's
      // host view keeps the pre-replay bytes. Only this call's real writes
      // are published (vulkanDispatchRoles): an unchanged buffer marked
      // written would cost a sync on every replay.
      binding->writtenBySegment = true;
      dispatchWrites.push_back(binding);
    }
    operands.push_back(binding);
  }
  if (usesRuntimeParams) {
    // RUNTIME_PARAMS carriers (OPTIMIZER_UPDATER via trainingCarrierModule)
    // declare the word buffer as the trailing INPUT, between the op's inputs
    // and its outputs. Words are packed from this slot's current args and
    // repacked before every replay (prepareReplayInputs).
    const int dataTypeCode =
        numIn > 0 && inputs[0] != nullptr ? static_cast<int>(inputs[0]->dataType()) : 0;
    OperandBinding* params = allocateRuntimeParamsBinding(
        emitter->loweringContract, &slot, dataTypeCode);
    if (params == nullptr) {
      return fail("runtime-params binding failed: " + lastRecordFailureReason_);
    }
    operands.push_back(params);
  }
  // matmul's beta * C term reads the output's prior contents (the GEMM
  // epilogue C = alpha*AB + beta*C), so a fresh C binding must be uploaded.
  const bool outputsReadBeforeWrite =
      emitter != nullptr && emitter->recipe == VulkanKernelRecipe::MATMUL &&
      slot.args.numTArgs > 1 && slot.args.tArgs[1] != 0.0;
  for (int i = 0; i < numOut; ++i) {
    if (outputs[i] != nullptr && outputs[i]->lengthOf() == 0) {
      // Nothing is written to an empty output (some other output is not
      // empty, or allOutputsEmpty() would have made this a no-op).
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) {
        return fail("binding empty output " + std::to_string(i) +
                    " failed: " + lastRecordFailureReason_);
      }
      operands.push_back(placeholder);
      continue;
    }
    OperandBinding* binding = findBinding(outputs[i]);
    if (binding == nullptr) {
      bindings_.emplace_back();
      binding = &bindings_.back();
      if (!allocateBinding(outputs[i], outputsReadBeforeWrite, *binding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding output " + std::to_string(i) + " failed: " +
                    cause);
      }
    } else if (outputsReadBeforeWrite && !binding->writtenBySegment) {
      // C's prior contents originate outside the recorded command buffer.
      binding->readBeforeWrite = true;
    }
    binding->writtenBySegment = true;
    operands.push_back(binding);
    dispatchWrites.push_back(binding);
  }

  // Long single-output reductions: the CUDA two-stage reduce. The carrier is
  // recorded twice over the operands bound above plus a recorder-owned
  // partials buffer (the trailing argument): nd4j.reduce_stage = 1 runs one
  // workgroup per chunk and writes each chunk's AccT state tuple, then
  // nd4j.reduce_stage = 2 runs one workgroup that merges the chunk tuples and
  // stores the result (ReduceNDToSpirv). Both grids come from the same
  // VulkanRowSchedule split the lowering plans.
  if (routesToReductionCarrier(*emitter)) {
    const VulkanDeviceCaps* splitCaps = handle_->getDeviceCaps();
    uint64_t splitRows = 0;
    uint64_t splitLength = 0;
    if (splitCaps == nullptr) {
      return fail("no device caps for the reduction schedule");
    }
    const int64_t splitBlock = vulkanRowWorkgroupSize(*splitCaps);
    if (reductionRowShape(slot, *emitter, inputs, numIn, outputs, numOut,
                          splitRows, splitLength) &&
        splitRows == 1 &&
        splitLength <= static_cast<uint64_t>(INT64_MAX)) {
      const VulkanRowSchedule split = vulkanRowSchedule(
          1, static_cast<int64_t>(splitLength), splitBlock,
          /*allowSplit=*/true);
      if (split.split()) {
        const int64_t partialWords = vulkanRowSplitPartialWords(split.chunks);
        const int scratchIndex = allocateScratchBuffer(
            static_cast<VkDeviceSize>(partialWords) * sizeof(uint32_t),
            /*readBeforeWrite=*/false);
        if (scratchIndex < 0) {
          return fail("split reduction partials allocation failed: " +
                      lastRecordFailureReason_);
        }
        OperandBinding* partialsBinding =
            &tokenSamplerScratchBindings_[static_cast<size_t>(scratchIndex)];
        std::vector<OperandBinding*> stageOperands = operands;
        stageOperands.push_back(partialsBinding);
        if (handle_->getPipelineCache() == nullptr) {
          return fail("null pipeline cache on replay handle");
        }
        const std::string baseKey = emitterPipelineKey(slot);
        if (baseKey.empty()) return fail("empty emitter pipeline key");
        for (int stage = 1; stage <= 2; ++stage) {
          const std::string label =
              "split reduction stage " + std::to_string(stage);
          const std::string stageMlir = vulkanReduceStageModule(
              mlir, stage, split.chunks, partialWords);
          if (stageMlir.empty()) {
            return fail(label + ": reduction carrier anchors not found");
          }
          const std::string stageKey =
              baseKey + ":reduce_stage" + std::to_string(stage) + ":" +
              std::to_string(static_cast<long long>(split.chunks));
          const std::string effectiveStageMlir = selectVulkanBindingInterface(
              stageMlir, handle_->getDeviceCaps(), stageOperands);
          if (effectiveStageMlir.empty()) return fail(label + ": invalid buffer-address module");
          VulkanResolvedPipeline stageResolved;
          if (!handle_->acquirePipeline(stageKey, effectiveStageMlir,
                                        compilationPolicy_,
                                        /*pushConstantBytes=*/0,
                                        stageResolved)) {
            const std::string& cause =
                VulkanPipelineCache::lastCompileFailureReason();
            return fail(label + ": pipeline compilation failed: " +
                        (cause.empty() ? std::string("no diagnostic") : cause));
          }
          VkPipeline stagePipeline = stageResolved.pipeline;
          VkPipelineLayout stageLayout = stageResolved.layout;
          VkDescriptorSetLayout stageSetLayout = stageResolved.descSetLayout;
          const std::vector<uint32_t>& stageBindings =
              stageResolved.descriptorBindings;
          if (stageLayout == VK_NULL_HANDLE ||
              stageSetLayout == VK_NULL_HANDLE || stageBindings.empty()) {
            return fail(label + ": invalid compiled descriptor ABI");
          }
          std::vector<OperandBinding*> stageCaptured;
          std::vector<uint8_t> stageWrites;
          stageCaptured.reserve(stageBindings.size());
          stageWrites.reserve(stageBindings.size());
          for (uint32_t binding : stageBindings) {
            if (binding >= stageOperands.size()) {
              return fail(label + ": descriptor binding " +
                          std::to_string(binding) +
                          " outside function signature");
            }
            OperandBinding* captured = stageOperands[binding];
            stageCaptured.push_back(captured);
            // Stage 1 writes only the partials; stage 2 only the outputs.
            const bool writes =
                stage == 1
                    ? captured == partialsBinding
                    : std::find(dispatchWrites.begin(), dispatchWrites.end(),
                                captured) != dispatchWrites.end();
            stageWrites.push_back(writes ? 1 : 0);
          }
          const VulkanRowSchedule stageSchedule =
              stage == 1 ? vulkanRowSchedule(split.chunks, split.chunkLength,
                                             splitBlock)
                         : vulkanRowSchedule(1, split.chunks, splitBlock);
          declaredDispatchWrites_ = &stageWrites;
          const bool stageRecorded = recordDispatch(
              stagePipeline, stageLayout, stageSetLayout, stageBindings,
              stageCaptured, static_cast<uint32_t>(stageSchedule.gridX), 1u,
              1u, {}, stageResolved.bufferAddresses);
          declaredDispatchWrites_ = nullptr;
          if (!stageRecorded) {
            const std::string cause = lastRecordFailureReason_;
            return fail(label + ": recordDispatch failed: " + cause);
          }
        }
        DSP_DIAG(GRAPH_REPLAY,
                 "VulkanSegmentRecorder: split reduction opName=%s len=%llu "
                 "chunks=%lld chunkLength=%lld workgroup=%lld",
                 opName.c_str(), static_cast<unsigned long long>(splitLength),
                 static_cast<long long>(split.chunks),
                 static_cast<long long>(split.chunkLength),
                 static_cast<long long>(splitBlock));
        return true;
      }
    }
  }

  // Compile (or retrieve cached) pipeline via the handle's pipeline cache;
  // the handle pins it for as long as its recorded command buffer can replay.
  if (handle_->getPipelineCache() == nullptr) {
    return fail("null pipeline cache on replay handle");
  }

  const std::string pipelineKey = emitterPipelineKey(slot);
  if (pipelineKey.empty()) return fail("empty emitter pipeline key");
  const std::string effectiveMlir = selectVulkanBindingInterface(mlir, handle_->getDeviceCaps(), operands);
  if (effectiveMlir.empty()) return fail("invalid buffer-address module");
  VulkanResolvedPipeline resolved;
  if (!handle_->acquirePipeline(pipelineKey, effectiveMlir, compilationPolicy_,
                                /*pushConstantBytes=*/0, resolved)) {
    const std::string& cause = VulkanPipelineCache::lastCompileFailureReason();
    return fail("pipeline compilation failed: " +
                (cause.empty() ? std::string("no diagnostic") : cause));
  }

  VkPipeline pipeline = resolved.pipeline;
  VkPipelineLayout pipelineLayout = resolved.layout;
  VkDescriptorSetLayout descSetLayout = resolved.descSetLayout;
  const std::vector<uint32_t>& descriptorBindings = resolved.descriptorBindings;
  if (pipelineLayout == VK_NULL_HANDLE || descSetLayout == VK_NULL_HANDLE ||
      descriptorBindings.empty()) {
    return fail("invalid compiled descriptor ABI (bindings=" +
                std::to_string(descriptorBindings.size()) +
                " signatureOperands=" + std::to_string(operands.size()) + ")");
  }

  // MLIR GPU outlining captures only the function arguments used by a kernel.
  // Descriptor binding numbers retain their original function-signature indices,
  // so select the corresponding runtime operands instead of forcing unused
  // arguments into the shader interface.
  std::vector<OperandBinding*> capturedOperands;
  capturedOperands.reserve(descriptorBindings.size());
  for (uint32_t binding : descriptorBindings) {
    if (binding >= operands.size()) {
      return fail("descriptor binding " + std::to_string(binding) +
                  " outside function signature (signatureOperands=" +
                  std::to_string(operands.size()) + ")");
    }
    capturedOperands.push_back(operands[binding]);
  }

  DispatchGeometry geometry;
  const VulkanDeviceCaps* geometryCaps = handle_->getDeviceCaps();
  if (geometryCaps == nullptr) {
    return fail("no device caps for the dispatch geometry");
  }
  if (!handler->dispatchGeometry(
          slot, inputs, numIn, outputs, numOut, *geometryCaps, geometry)) {
    return fail("invalid dispatch geometry");
  }

  // Record the dispatch (and only the barriers its hazards need) into the
  // command buffer. Declared per-descriptor write flags let recordDispatch
  // tell reads from writes exactly instead of assuming every operand written.
  std::vector<uint8_t> capturedWrites(capturedOperands.size(), 0);
  for (size_t c = 0; c < capturedOperands.size(); ++c) {
    capturedWrites[c] =
        std::find(dispatchWrites.begin(), dispatchWrites.end(), capturedOperands[c]) !=
                dispatchWrites.end()
            ? 1
            : 0;
  }
  declaredDispatchWrites_ = &capturedWrites;
  const bool dispatchRecorded =
      recordDispatch(pipeline, pipelineLayout, descSetLayout,
                     descriptorBindings, capturedOperands,
                     geometry.x, geometry.y, geometry.z, {},
                     resolved.bufferAddresses);
  declaredDispatchWrites_ = nullptr;
  if (!dispatchRecorded) {
    const std::string cause = lastRecordFailureReason_;
    return fail("recordDispatch failed: " + cause);
  }

  DSP_DIAG(GRAPH_REPLAY,
           "VulkanSegmentRecorder: recorded opName=%s bindings=%d "
           "signatureOperands=%d",
           opName.c_str(), static_cast<int>(capturedOperands.size()),
           static_cast<int>(operands.size()));
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Device actuality around replay
// ─────────────────────────────────────────────────────────────────────────────

void VulkanSegmentRecorder::refreshExternalInputBindings(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** internalSlotOutputs, int numInternalSlotOutputs) {
  const bool haveExternals = externalInputs != nullptr && numExternalInputs > 0;
  const bool haveInternals =
      internalSlotOutputs != nullptr && numInternalSlotOutputs > 0;
  if (!haveExternals && !haveInternals) return;
  for (auto& binding : bindings_) {
    NDArray* currentExt = nullptr;
    if (haveExternals && binding.externalInputIndex >= 0 &&
        binding.externalInputIndex < numExternalInputs) {
      currentExt = externalInputs[binding.externalInputIndex];
    } else if (haveInternals && binding.internalSourceSlotIndex >= 0 &&
               binding.internalSourceSlotIndex < numInternalSlotOutputs) {
      currentExt = internalSlotOutputs[binding.internalSourceSlotIndex];
    } else {
      continue;
    }
    if (currentExt == nullptr) continue;
    DataBuffer* currentBuf = currentExt->dataBuffer();
    if (currentBuf == nullptr || currentBuf == binding.dataBuffer) continue;
    DSP_DIAG(GRAPH_REPLAY,
             "VulkanSegmentRecorder: refreshed %s binding idx=%d oldDb=%p newDb=%p",
             binding.externalInputIndex >= 0 ? "external input"
                                             : "internal producer-slot",
             binding.externalInputIndex >= 0 ? binding.externalInputIndex
                                             : binding.internalSourceSlotIndex,
             (void*)binding.dataBuffer, (void*)currentBuf);
    binding.dataBuffer = currentBuf;
  }
  if (!haveExternals) return;
  for (auto& stateBinding : randomStateBindings_) {
    OperandBinding& binding = stateBinding.operand;
    if (binding.externalInputIndex < 0 ||
        binding.externalInputIndex >= numExternalInputs) {
      continue;
    }
    NDArray* currentExt = externalInputs[binding.externalInputIndex];
    if (currentExt == nullptr) continue;
    DataBuffer* currentBuf = currentExt->dataBuffer();
    if (currentBuf == nullptr || currentBuf == binding.dataBuffer) continue;
    binding.dataBuffer = currentBuf;
  }
}

std::string VulkanSegmentRecorder::bindingStaleReason(
    const OperandBinding& binding) const {
  if (binding.dataBuffer == nullptr) {
    return "dataBuffer is null";
  }
  if (binding.dataBuffer->special() != binding.specialToken) {
    return "DataBuffer::special() no longer matches the captured device "
           "token (buffer was rebound/reallocated since capture)";
  }
  VulkanAllocRecord record;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  if (!pool.queryRecord(binding.specialToken, record)) {
    return "pool has no record for the captured device token (allocation "
           "was freed and untracked since capture)";
  }
  if (record.buffer != binding.buffer) {
    return "pool record's VkBuffer handle differs from the one captured "
           "(reallocated under the same token with a new handle)";
  }
  if (record.generation != binding.generation) {
    // The token AND the VkBuffer handle both still compare equal to what was
    // captured, yet this is a different allocation than the one this binding
    // was recorded against: the token is a raw VA reservation and the handle
    // is driver-managed, and both are independently reusable once freed (ABA).
    // Without this check, the stale-but-coincidentally-matching binding would
    // fall through to a forced syncToSpecial()/allocateSpecial() later in
    // prepareReplayInputs, which throws "invalid Vulkan allocation identity"
    // from inside the allocator instead of being caught here and routed
    // through the existing, correct tryRebindDriftedInput() recovery path.
    return "pool record's allocation generation differs from the one "
           "captured (token/handle were reused by a different allocation "
           "since capture)";
  }
  if (record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId()) {
    return "pool record now resolves to a different Vulkan device than "
           "captured";
  }
  if (record.bufferSize < binding.bytes) {
    return "pool record's VkBuffer is now smaller than the captured "
           "binding size";
  }
  return std::string();
}

bool VulkanSegmentRecorder::prepareReplayInputs(VulkanExecutionStream* stream) {
  lastPrepareReplayInputsFailureReason_.clear();
  lastPrepareReplayInputsNeedsRecapture_ = false;
  lastPrepareReboundCopyBytes_.clear();
  if (handle_ == nullptr || stream == nullptr || !stream->isActive() ||
      stream->deviceId() != handle_->getDeviceId()) {
    lastPrepareReplayInputsFailureReason_ =
        "replay requires the captured exact-device execution stream";
    sd_printf("VulkanSegmentRecorder: replay requires the captured exact-device "
              "execution stream\n");
    return false;
  }

  for (auto& binding : randomStateBindings_) {
    binding.replayPending = false;
  }

  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();

  // ── Live rebind for a drifted frozen external input ─────────────────────
  // Mirrors NativeDynamicShapePlan_cudagraph.cu's refreshCapturedManagedAddress
  // (CUDA graph replay): a caller legitimately rebinding a frozen external
  // input or view base (e.g. associateArrayWithVariable on the Java side) is
  // NOT a staleness bug. CUDA does not patch its captured graph's kernel
  // node args when this happens -- it refreshes the bytes at the address
  // baked into the graph from the new live source via an async copy, leaving
  // the capture itself untouched. Mirror that here: copy fresh bytes from the
  // caller's new live buffer into the SAME VkBuffer this segment's recorded
  // command buffer already reads via its descriptor set (binding.buffer /
  // binding.specialToken). No descriptor rewrite, no re-record.
  //
  // Returns true when the rebind-by-copy succeeded and this binding is now
  // safe to replay against. Returns false (and records the precise reason)
  // when it is not: either the captured destination is truly gone with no
  // successor to refresh onto, the caller's replacement is not a valid
  // Vulkan allocation, or the shape/size genuinely changed since capture --
  // sets lastPrepareReplayInputsNeedsRecapture_ in that last case so the
  // caller invalidates this segment's captures and re-records instead of
  // treating it as an unrecoverable error.
  auto tryRebindDriftedInput = [&](OperandBinding& binding,
                                   const std::string& reason) -> bool {
    if (binding.writtenBySegment) {
      // A refresh-by-copy only moves bytes INTO the captured buffer. The
      // segment also writes this operand (an in-place state update), and that
      // write would land in the captured buffer instead of the caller's live
      // one, so the command buffer must be re-recorded against the live buffer.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "in-place written input moved before replay: " + reason +
          " -- needs segment recapture";
      return false;
    }
    // A caller's replacement array that was never previously touched by any
    // device op (e.g. a brand-new host-built NDArray handed straight to
    // sd.output(), such as a test that constructs a fresh input every call)
    // has no special()/device allocation yet, or has one that predates this
    // run and was never registered. CUDA graph replay's equivalent path
    // (refreshCapturedManagedAddress) never hits this because CUDA's
    // tickHostWrite()/lazy allocator always materializes a device pointer
    // the first time any op reads the array, well before replay sees it.
    // Vulkan's staging path (ensureAndSyncStagingBuffers) does the same for
    // the common contiguous case, but deliberately skips staging -- and so
    // skips that forced materialization -- for inputs whose layout fails
    // strideDescendingCAscendingF (e.g. an array with a stride-0 unit
    // dimension, which reads as "non-contiguous" even though it is): those
    // are bound directly to the caller's raw buffer instead, on the
    // assumption that its device allocation already exists and is address-
    // stable. That assumption does not hold for a freshly constructed
    // caller array. Force the allocation/sync here -- mirroring CUDA's
    // tickHostWrite/syncToSpecial guarantee -- before concluding there is no
    // valid successor to rebind onto.
    if (!binding.dataBuffer->isSpecialActual()) {
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
    }
    void* newToken = binding.dataBuffer->special();
    // Resolve the caller's replacement FIRST. Whether the old captured
    // buffer is still alive only matters once we know a valid successor
    // actually exists to recover onto -- if there is no usable replacement
    // at all, nothing can be done regardless of the old buffer's state, and
    // this is the one case that must remain a hard, unrecoverable failure.
    if (newToken == nullptr) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (the caller supplied no replacement buffer at all -- no "
          "successor to rebind onto)";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    VulkanAllocRecord newRecord;
    bool newTracked =
        pool.queryRecord(newToken, newRecord) &&
        newRecord.logicalDevice == handle_->getDevice() &&
        newRecord.deviceId == handle_->getDeviceId();
    if (!newTracked) {
      // Still not tracked even after the sync-on-demand above: the first
      // attempt may have been a no-op because isSpecialActual() already
      // (wrongly, for a never-allocated buffer) reported true, or the
      // buffer was allocated on a different logical device. Force a real
      // allocation pass once more and re-check before giving up -- this
      // matches allocateSpecial() being idempotent/cheap when a valid
      // allocation already exists.
      binding.dataBuffer->allocateSpecial();
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
      newToken = binding.dataBuffer->special();
      newTracked = newToken != nullptr &&
          pool.queryRecord(newToken, newRecord) &&
          newRecord.logicalDevice == handle_->getDevice() &&
          newRecord.deviceId == handle_->getDeviceId();
    }
    if (!newTracked) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (the caller's replacement buffer is not a valid Vulkan "
          "allocation on the captured device -- no successor to rebind "
          "onto)";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }

    // A valid successor exists. Now check whether the buffer this segment's
    // recorded command buffer is actually bound to (via its descriptor set)
    // still exists.
    VulkanAllocRecord oldRecord;
    const bool oldStillTracked =
        pool.queryRecord(binding.specialToken, oldRecord) &&
        oldRecord.buffer == binding.buffer &&
        oldRecord.generation == binding.generation &&
        oldRecord.logicalDevice == handle_->getDevice() &&
        oldRecord.deviceId == handle_->getDeviceId() &&
        oldRecord.bufferSize >= binding.bytes;
    if (!oldStillTracked) {
      // The captured VkBuffer itself was destroyed (freed/reallocated under
      // us), not merely re-pointed to new bytes. We cannot refresh bytes
      // into a destroyed buffer, and the segment's already-recorded command
      // buffer still references that destroyed handle via its descriptor
      // set, so replaying it verbatim is unsafe regardless of this binding.
      // Unlike the "no successor" case above, a valid live replacement DOES
      // exist here -- so this is recoverable, just not via a byte copy: fall
      // back to a full segment recapture, which will rebuild the command
      // buffer (and its descriptor set) against the caller's current live
      // buffer.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "frozen input's captured Vulkan buffer was destroyed before "
          "replay: " + reason +
          " (a valid successor buffer exists, but the destroyed buffer is "
          "still referenced by this segment's recorded command buffer -- "
          "needs segment recapture)";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    const VkDeviceSize currentLenBytes =
        static_cast<VkDeviceSize>(binding.dataBuffer->getLenInBytes());
    if (currentLenBytes != binding.exactLenBytes ||
        newRecord.bufferSize < currentLenBytes) {
      // Genuine shape/size change: the recorded command buffer's pipeline
      // and indexing were built for the OLD length. A byte copy cannot fix
      // this -- the segment must be invalidated and re-recorded instead.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "frozen input size changed before replay: " + reason +
          " (capturedLenBytes=" + std::to_string(binding.exactLenBytes) +
          " liveLenBytes=" + std::to_string(currentLenBytes) +
          " -- needs segment recapture)";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    if (!binding.dataBuffer->isSpecialActual()) {
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
    }
    if (!pool.copyDeviceToDeviceAsync(binding.specialToken, newToken,
                                      binding.exactLenBytes, stream)) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (live rebind copy into the captured Vulkan buffer failed)";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    lastPrepareReboundCopyBytes_.push_back(
        static_cast<uint64_t>(binding.exactLenBytes));
    DSP_DIAG(GRAPH_REPLAY,
             "VulkanSegmentRecorder: rebound frozen input -- refreshed "
             "captured buffer from drifted live binding (%s)",
             reason.c_str());
    return true;
  };

  for (auto& binding : bindings_) {
    const char* role = binding.readBeforeWrite ? "input" : "output";
    try {
      std::string reason = bindingStaleReason(binding);
      if (!reason.empty()) {
        if (binding.readBeforeWrite && tryRebindDriftedInput(binding, reason)) {
          continue;
        }
        if (lastPrepareReplayInputsFailureReason_.empty()) {
          lastPrepareReplayInputsFailureReason_ =
              std::string("frozen ") + role + " device binding changed before "
              "replay: " + reason;
          sd_printf("VulkanSegmentRecorder: frozen %s device binding changed "
                    "before replay: %s\n",
                    role, reason.c_str());
        }
        return false;
      }

      // CUDA uploads every operand before a launch, outputs included. An
      // output may be a view or may be written only in part, so a newer host
      // value must reach the device first; otherwise the next device-to-host
      // copy discards the host elements outside the written region.
      // Like CUDA's cudaMemcpyAsync on the launch stream, the upload is
      // enqueued on the replay stream ahead of the recorded dispatches (the
      // replay's leading barrier orders it) -- no host wait per operand.
      if (!binding.dataBuffer->isSpecialActual()) {
        void* hostBytes = binding.dataBuffer->primary();
        const VkDeviceSize hostLen =
            static_cast<VkDeviceSize>(binding.dataBuffer->getLenInBytes());
        if (hostBytes != nullptr && hostLen > 0 &&
            binding.dataBuffer->special() == binding.specialToken) {
          if (!pool.copyHostToDeviceAsync(binding.specialToken, hostBytes,
                                          hostLen, stream)) {
            lastPrepareReplayInputsFailureReason_ =
                std::string(role) + " host-to-device upload on the replay stream failed";
            sd_printf("VulkanSegmentRecorder: %s\n",
                      lastPrepareReplayInputsFailureReason_.c_str());
            return false;
          }
          binding.dataBuffer->readSpecial();
        } else {
          binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
        }
      }
      reason = bindingStaleReason(binding);
      if (!reason.empty() ||
          (binding.readBeforeWrite &&
           !binding.dataBuffer->isSpecialActual())) {
        lastPrepareReplayInputsFailureReason_ =
            std::string(role) + " could not be synchronized to its captured "
            "Vulkan buffer" + (reason.empty() ? "" : (": " + reason));
        sd_printf("VulkanSegmentRecorder: %s could not be synchronized to "
                  "its captured Vulkan buffer%s%s\n",
                  role, reason.empty() ? "" : ": ", reason.c_str());
        return false;
      }
      if (binding.readBeforeWrite) binding.dataBuffer->readSpecial();
    } catch (const std::exception& error) {
      safeSetErrorContext(1, error.what());
      lastPrepareReplayInputsFailureReason_ =
          std::string(role) + " device synchronization failed: " + error.what();
      sd_printf("VulkanSegmentRecorder: %s device synchronization failed: %s\n",
                role, error.what());
      return false;
    }
  }

  // Small per-replay words (runtime params, RNG state) into recorder-owned
  // buffers that only this handle's command buffer reads. Host-visible
  // coherent memory is written in place once the previous replay finished
  // (UMA: no transfer at all; the submission that follows makes the host
  // write visible). VulkanMemoryPool maps device memory only on UMA devices,
  // so a discrete GPU always takes the staged path: the bytes are
  // snapshotted into a staging copy
  // enqueued on the replay stream, which joins the step submission and is
  // ordered ahead of the dispatches by the replay's leading barrier.
  auto uploadReplayWords = [&](const OperandBinding& operand,
                               const VulkanAllocRecord& record,
                               const void* words, size_t bytes) -> bool {
    if (record.hostVisible && record.mappedPtr != nullptr &&
        (record.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
        pool.isHostAddressable(operand.specialToken) &&
        handle_->isReplayComplete()) {
      std::memcpy(operand.specialToken, words, bytes);
      return true;
    }
    return pool.copyHostToDeviceAsync(operand.specialToken, words,
                                      static_cast<VkDeviceSize>(bytes), stream);
  };

  // ── Runtime parameter words (VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS) ───────
  // Slot-backed bindings are repacked from the slot's CURRENT args (a plan
  // replay with a new seed / temperature / learning rate / iteration);
  // slot-less bindings upload whatever updateRuntimeParamsWords() staged.
  // The copy is enqueued on the replay stream, so it is ordered ahead of the
  // recorded dispatches with no extra synchronization.
  auto prepareParameterBinding = [&](RuntimeParamsBinding& binding) -> bool {
    if (binding.slot != nullptr) {
      std::vector<uint32_t> repacked;
      uint64_t structureKey = 0;
      if (!vulkanPackRuntimeParamWords(binding.contract, *binding.slot,
                                       binding.dataTypeCode, repacked,
                                       structureKey)) {
        lastPrepareReplayInputsFailureReason_ =
            "runtime-params repack failed for contract " +
            std::to_string(static_cast<int>(binding.contract));
        sd_printf("VulkanSegmentRecorder: %s\n",
                  lastPrepareReplayInputsFailureReason_.c_str());
        return false;
      }
      if (repacked.size() != binding.wordCount ||
          structureKey != binding.structureKey) {
        // The slot's args now select a different stage sequence (or a
        // different coefficient layout) than the one recorded.
        lastPrepareReplayInputsNeedsRecapture_ = true;
        lastPrepareReplayInputsFailureReason_ =
            "runtime-params structure changed since capture (contract " +
            std::to_string(static_cast<int>(binding.contract)) +
            ") -- needs segment recapture";
        return false;
      }
      binding.words = std::move(repacked);
    }
    VulkanAllocRecord record;
    if (binding.operand.specialToken == nullptr ||
        binding.words.size() != binding.wordCount ||
        !pool.queryRecord(binding.operand.specialToken, record) ||
        record.buffer != binding.operand.buffer ||
        record.deviceId != handle_->getDeviceId()) {
      lastPrepareReplayInputsFailureReason_ =
          "captured runtime-params binding changed before replay";
      sd_printf("VulkanSegmentRecorder: %s\n",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    // CUDA refreshes its argument table only when argTableGeneration moved;
    // the words buffer is read-only to the recorded stages, so unchanged words
    // in the same allocation are already resident.
    if (binding.uploaded && binding.uploadedGeneration == record.generation &&
        binding.uploadedWords == binding.words) {
      return true;
    }
    if (!uploadReplayWords(binding.operand, record, binding.words.data(),
                           binding.words.size() * sizeof(uint32_t))) {
      lastPrepareReplayInputsFailureReason_ = "runtime-params upload failed";
      sd_printf("VulkanSegmentRecorder: runtime-params upload failed\n");
      return false;
    }
    binding.uploadedWords = binding.words;
    binding.uploadedGeneration = record.generation;
    binding.uploaded = true;
    return true;
  };
  for (auto& binding : runtimeParamsBindings_)
    if (!prepareParameterBinding(binding)) return false;
  for (auto& binding : bufferAddressBindings_)
    if (!prepareParameterBinding(binding)) return false;

  std::unordered_map<RandomGenerator*, RandomGenerator> stagedStates;
  for (auto& binding : randomStateBindings_) {
    VulkanAllocRecord record;
    if (binding.hostState == nullptr ||
        binding.operand.specialToken == nullptr ||
        !pool.queryRecord(binding.operand.specialToken, record) ||
        record.buffer != binding.operand.buffer ||
        record.logicalDevice != handle_->getDevice() ||
        record.deviceId != handle_->getDeviceId() ||
        record.logicalSize < binding.operand.bytes) {
      lastPrepareReplayInputsFailureReason_ =
          "captured random-state binding changed before replay";
      sd_printf("VulkanSegmentRecorder: captured random-state binding changed "
                "before replay\n");
      for (auto& pending : randomStateBindings_) {
        pending.replayPending = false;
      }
      return false;
    }

    auto staged = stagedStates.emplace(binding.hostState, *binding.hostState);
    VulkanRandomStateWords words = randomStateWords(staged.first->second);
    if (!uploadReplayWords(binding.operand, record, &words, sizeof(words))) {
      lastPrepareReplayInputsFailureReason_ = "random-state upload failed";
      sd_printf("VulkanSegmentRecorder: random-state upload failed\n");
      for (auto& pending : randomStateBindings_) {
        pending.replayPending = false;
      }
      return false;
    }

    binding.replayPending = true;
    staged.first->second.rewindH(static_cast<uint64_t>(binding.steps));
  }

  return true;
}

void VulkanSegmentRecorder::markReplayOutputs() {
  for (auto& binding : bindings_) {
    if (binding.writtenBySegment && binding.dataBuffer != nullptr) {
      binding.dataBuffer->writeSpecial();
    }
  }

  // Advance caller-owned state only after replay completion. This mirrors CUDA's
  // successful-launch lifecycle and makes duplicate post-replay fixups harmless.
  for (auto& binding : randomStateBindings_) {
    if (binding.replayPending && binding.hostState != nullptr) {
      binding.hostState->rewindH(static_cast<uint64_t>(binding.steps));
      binding.replayPending = false;
    }
  }
}

void VulkanSegmentRecorder::registerReplayStatus(int scratchIndex, std::string prefix, std::string suffix,
                                                int elementBytes) {
  replayStatusChecks_.push_back(ReplayStatusCheck{scratchIndex, std::move(prefix), std::move(suffix), elementBytes});
}

bool VulkanSegmentRecorder::checkReplayStatus(VulkanExecutionStream* stream) {
  lastReplayStatusFailure_.clear();
  for (const auto& check : replayStatusChecks_) {
    const OperandBinding* binding = tokenSamplerScratchBinding(check.scratchIndex);
    int32_t count32 = 0;
    int64_t count64 = 0;
    void* destination = check.elementBytes == 8 ? static_cast<void*>(&count64) : static_cast<void*>(&count32);
    // Read exactly the typed status word, without truncating wide counts or
    // making a little-endian assumption when copying a narrow count.
    if ((check.elementBytes != 4 && check.elementBytes != 8) ||
        binding == nullptr || binding->specialToken == nullptr || stream == nullptr ||
        binding->exactLenBytes < static_cast<VkDeviceSize>(check.elementBytes) ||
        !stream->enqueueCopy(destination, binding->specialToken, check.elementBytes, /*direction=*/2) ||
        !stream->synchronize()) {
      lastReplayStatusFailure_ = check.prefix + "<device status readback failed>" + check.suffix;
      return false;
    }
    const int64_t count = check.elementBytes == 8 ? count64 : count32;
    if (count != 0) {
      lastReplayStatusFailure_ = check.prefix + std::to_string(count) + check.suffix;
      return false;
    }
  }
  return true;
}

}  // namespace graph
}  // namespace sd

#endif  // defined(HAVE_VULKAN) && HAVE_VULKAN
