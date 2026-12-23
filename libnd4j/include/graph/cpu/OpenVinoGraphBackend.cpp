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

#include <config.h>

#if HAVE_OPENVINO

#include <exceptions/ErrorContextProbeGuard.h>
#include <execution/Threads.h>
#include <graph/cpu/OpenVinoGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/OpenVinoElements.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/IndexReadSlot.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/cpu/OpenVinoKernelExprLane.h>
#include <helpers/cpu/x86_cpu_features.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/ReplayCacheManager.h>
#include <helpers/ContentDigest.h>
#include <helpers/shape.h>
#include <helpers/ConstantShapeHelper.h>

namespace sd {
namespace detail {
void parkCpuSpinPoolForExternalPool();
}  // namespace detail
}  // namespace sd
#include <helpers/IntegerScalar.h>
#include <array/ArrayOptions.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <openvino/core/no_contraction.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/select.hpp>
#include <openvino/core/version.hpp>
#include <openvino/op/util/multi_subgraph_base.hpp>
#include <openvino/pass/serialize.hpp>
#include <openvino/runtime/intel_cpu/properties.hpp>
#include <openvino/runtime/properties.hpp>
#include <system/Environment.h>
#include <system/common.h>

#if defined(__F16C__) || defined(__AVX2__) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
#include <immintrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

#if HAVE_ONEDNN
#include <dnnl.h>
#include <graph/kernelspec/OneDnnElements.h>
#endif

namespace sd {
namespace kernelspec {
void beginBuildSegmentsShapeMemo(const graph::NativeSlot* slots);
void endBuildSegmentsShapeMemo();
}  // namespace kernelspec

namespace graph {

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2,f16c")))
static void ovConvertF16ToF32Avx2(const ov::float16* src, float* dst, size_t from, size_t to) {
  size_t e = from;
  for (; e + 8 <= to; e += 8) {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + e));
    __m256 f8 = _mm256_cvtph_ps(h8);
    _mm256_storeu_ps(dst + e, f8);
  }
  for (; e < to; e++) dst[e] = static_cast<float>(src[e]);
}
#endif

void OpenVinoGraphBackend::OvArtifact::publish(kernelspec::CentralLaneEvidenceStage stage) {
  using Stage = kernelspec::CentralLaneEvidenceStage;
  // recordCentralLaneEvidence's one THROW (a COMPILED / EXECUTED fact without an artifact identity) is checked before
  // the call_once, as NnapiGraphBackend::CompiledModel::publish checks it, so the callable cannot throw and
  // std::call_once's retry after a throw is never relied on (libstdc++ PR 66146).
  if ((stage == Stage::COMPILED || stage == Stage::EXECUTED) && identity.empty())
    THROW_EXCEPTION("OpenVINO evidence: a successful compilation/execution requires an artifact identity");
  auto& once = stage == Stage::COMPILED ? compiledEvidence :
               stage == Stage::EXECUTED ? executedEvidence : reusedEvidence;
  std::call_once(once, [&]() {
    for (const auto& dispatch : dispatches)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineOpenVino, dispatch, stage, identity);
  });
}

// ─── ISA detection ─────────────────────────────────────────────────────────
// Whether the OpenVINO CPU plugin computes f16 on this host: its own rule,
// ov::intel_cpu::hasHardwareSupport(f16) (OpenVINO 2026.0.0
// src/plugins/intel_cpu/src/utils/precision_support.cpp:16-25: avx512_core_fp16
// || avx2_vnni_2), through kernelspec::openVinoCpuIsaComputes. If not, the
// OpenVINO backend must promote f16 parameters to f32 so ALL ops compute in
// f32. Without this, CPUs like AMD Ryzen (neither level) silently produce zeros
// for f16 matmul/compute.
static bool cpuHasNativeFp16() {
#if HAVE_ONEDNN
  return kernelspec::openVinoCpuIsaComputes(DataType::HALF);
#else
  return false;  // conservative: assume no FP16 if we can't check
#endif
}

// Whether to request an EXPLICIT bf16 compile-time inference_precision
// override for one segment (see the compile_model call site below): the
// plugin's own bf16 rule, ov::intel_cpu::hasHardwareSupport(bf16)
// (precision_support.cpp:27-34: avx512_core || avx2_vnni_2), through
// kernelspec::openVinoCpuIsaComputes -- the same predicate the OpenVINO lane's
// openVinoIsaComputes reads, so lane and backend ask one question.
// This never changes the CPU plugin's GLOBAL inference_precision, which
// stays pinned to f32 in the constructor below for every segment that does
// not explicitly ask otherwise.
static bool cpuHasNativeBf16() {
#if HAVE_ONEDNN
  return kernelspec::openVinoCpuIsaComputes(DataType::BFLOAT16);
#else
  return false;  // conservative: assume no BF16 if we can't check
#endif
}

static const bool kCpuHasNativeFp16 = cpuHasNativeFp16();
static const bool kCpuHasNativeBf16 = cpuHasNativeBf16();

static thread_local const std::vector<bool>* gCurrentPlanExternalVariableFlags = nullptr;

static bool isCurrentPlanImmutableWeightExternal(int srcIdx) {
  if (srcIdx >= 0 || gCurrentPlanExternalVariableFlags == nullptr || gCurrentPlanExternalVariableFlags->empty()) {
    return false;
  }
  const int extIdx = -(srcIdx + 1);
  if (extIdx < 0 || static_cast<size_t>(extIdx) >= gCurrentPlanExternalVariableFlags->size()) {
    return false;
  }
  return !(*gCurrentPlanExternalVariableFlags)[static_cast<size_t>(extIdx)];
}

const std::vector<bool>* OpenVinoGraphBackend::setCurrentPlanExternalVariableFlags(const std::vector<bool>* flags) {
  const std::vector<bool>* prev = gCurrentPlanExternalVariableFlags;
  gCurrentPlanExternalVariableFlags = flags;
  return prev;
}

// ─── Denormal preservation ──────────────────────────────────────────────────
// `ov::intel_cpu::denormals_optimization(false)` (openVinoCompileOptions,
// below) is DO_Off. The CPU plugin's only MXCSR write is in compile_model,
// on the compiling thread, which DO_Off CLEARS (intel_cpu plugin.cpp:404-414).
// No worker or executor path writes MXCSR, and oneTBB does not propagate FP
// settings unless asked (task_group.h default_traits=0), so OpenVINO itself
// never leaves a thread flushing. FTZ/DAZ are still per-thread hardware state
// that a thread can carry in from elsewhere, so this guard stays as
// belt-and-braces: any
// arithmetic that runs for the duration of one infer() call -- the plugin's
// own compiled ops -- observes that state and silently rounds denormal
// results to zero even where the op is otherwise exact --
// softmax's Exp legally produces a subnormal float32 that native keeps and
// an unguarded compiled island returns 0.0 for. runIsland wraps every
// request.infer() call in ScopedOvDenormalsEnabled so the whole island's
// execution observes gradual underflow regardless of which thread runs it.
#if defined(__x86_64__) || defined(_M_X64)
class ScopedOvDenormalsEnabled {
 public:
  ScopedOvDenormalsEnabled()
      : savedFlush_(_MM_GET_FLUSH_ZERO_MODE()), savedDaz_(_MM_GET_DENORMALS_ZERO_MODE()) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
  }
  ~ScopedOvDenormalsEnabled() {
    _MM_SET_FLUSH_ZERO_MODE(savedFlush_);
    _MM_SET_DENORMALS_ZERO_MODE(savedDaz_);
  }
  ScopedOvDenormalsEnabled(const ScopedOvDenormalsEnabled&) = delete;
  ScopedOvDenormalsEnabled& operator=(const ScopedOvDenormalsEnabled&) = delete;

 private:
  unsigned int savedFlush_;
  unsigned int savedDaz_;
};
#else
// Non-x86 CPU targets do not expose FTZ/DAZ through these intrinsics, and
// whether the OpenVINO CPU plugin's threadpool sets equivalent FPCR state on
// those targets has not been measured; extending this guard there needs that
// measurement first rather than an untested bit-twiddle.
class ScopedOvDenormalsEnabled {
 public:
  ScopedOvDenormalsEnabled() = default;
};
#endif

// Physical dimension order of an island boundary array whose strides pack it
// in some dimension order: C order, F order (batched_gemm outputs) or a
// permute view. Dimensions are sorted by descending stride; size-1 dimensions
// go first because their strides never contribute to an address. OpenVINO
// binds the array zero-copy as the dense C tensor of the physical shape.
// `order` is left empty when the logical order already is packed C. Returns
// false, with `order` empty, when no order packs the array (a stepped slice):
// the island then takes it as packed C and runIsland stages it.
static bool ovPhysicalOrder(const LongType* shapeInfo, std::vector<int>& order) {
  order.clear();
  if (shapeInfo == nullptr || shape::isEmptyConst(shapeInfo)) return true;
  const int rank = shape::rank(shapeInfo);
  if (rank == 0 || shape::length(shapeInfo) == 0 || shape::isDenseRowMajor(shapeInfo)) return true;
  const LongType* dims = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  for (int d = 0; d < rank; ++d) {
    if (dims[d] == 1) order.push_back(d);
  }
  const auto unitDims = static_cast<std::ptrdiff_t>(order.size());
  for (int d = 0; d < rank; ++d) {
    if (dims[d] != 1) order.push_back(d);
  }
  std::stable_sort(order.begin() + unitDims, order.end(),
                   [strides](int a, int b) { return strides[a] > strides[b]; });
  LongType expected = 1;
  for (int k = rank - 1; k >= unitDims; --k) {
    if (strides[order[k]] != expected) {
      order.clear();
      return false;
    }
    expected *= dims[order[k]];
  }
  return true;
}

// True when the strides of `array` pack it in the physical `order` an island
// was compiled for.
static bool ovMatchesPhysicalOrder(NDArray* array, const std::vector<int>& order) {
  if (array->isEmpty() || array->lengthOf() == 0 || array->rankOf() == 0) return true;
  if (order.empty()) return shape::isDenseRowMajor(array->shapeInfo());
  if (static_cast<int>(order.size()) != array->rankOf()) return false;
  LongType expected = 1;
  for (int k = array->rankOf() - 1; k >= 0; --k) {
    const LongType dim = array->sizeAt(order[k]);
    if (dim != 1 && array->strideAt(order[k]) != expected) return false;
    expected *= dim;
  }
  return true;
}

static void ovPhysicalShape(NDArray* array, const std::vector<int>& order, ov::Shape& shape) {
  const int rank = array->rankOf();
  shape.resize(rank);
  for (int k = 0; k < rank; ++k) {
    shape[k] = static_cast<size_t>(array->sizeAt(order.empty() ? k : order[k]));
  }
}

// A boundary array that does not pack in its compiled physical order (a
// stepped or row-padded slice, or a layout that changed after compile) moves
// through a packed tensor of that order. The OpenVINO CPU plugin rejects a
// non-unit innermost stride and reorders every other strided tensor into a
// packed one internally, so this copy is the reorder the plugin would make.
// `packed` holds the physical shape in `stagedType`; assign converts the
// element type exactly as the eager cast does.
static void ovCopyPhysical(NDArray* array, const std::vector<int>& order, NDArray& packed,
                           bool toPacked) {
  NDArray* physical = array;
  if (!order.empty()) {
    std::vector<LongType> perm(order.begin(), order.end());
    physical = array->permute(perm, false, false);
  }
  if (toPacked) {
    packed.assign(physical);
  } else {
    packed.tickWriteHost();
    physical->assign(&packed);
  }
  if (physical != array) delete physical;
}

static void ovStageInput(NDArray* array, const std::vector<int>& order, ov::Tensor& staged,
                         DataType stagedType) {
  std::vector<LongType> shape(staged.get_shape().begin(), staged.get_shape().end());
  NDArray packed(staged.data(), 'c', shape, stagedType, array->getContext(), false);
  ovCopyPhysical(array, order, packed, true);
}

static void ovUnstageOutput(ov::Tensor& staged, DataType stagedType, NDArray* array,
                            const std::vector<int>& order) {
  if (stagedType == array->dataType() && order.empty() && array->buffer() != nullptr &&
      !array->isEmpty() && shape::isDenseRowMajor(array->shapeInfo())) {
    const size_t expectedBytes = static_cast<size_t>(array->lengthOf()) * DataTypeUtils::sizeOf(stagedType);
    if (expectedBytes > 0 && staged.get_byte_size() == expectedBytes) {
      std::memcpy(array->buffer(), staged.data(), expectedBytes);
      array->tickWriteHost();
      return;
    }
  }
  std::vector<LongType> shape(static_cast<size_t>(array->rankOf()));
  for (int k = 0; k < array->rankOf(); ++k) {
    shape[k] = array->sizeAt(order.empty() ? k : order[k]);
  }
  NDArray packed(staged.data(), 'c', shape, stagedType, array->getContext(), false);
  ovCopyPhysical(array, order, packed, false);
}

// BAND_MASK DOUBLE/INT64/UINT64 storage transport: oneDNN has no f64/i64/u64
// memory descriptor at all, so the compiled island's real Parameter/Result
// element type for these sources is i32 with one extra trailing extent of 2
// -- the byte-for-byte reinterpretation of each original 8-byte element as
// two adjacent i32 lanes (see OvIsland::inputIsBandWideStorage/
// outputIsBandWideStorage and emitOpenVinoBandMask's wide-storage-carrier
// branch in OpenVinoKernelExprLane.cpp). ovStageInput/ovUnstageOutput cannot
// be reused here: their `stagedType` parameter feeds NDArray::assign, which
// performs a NUMERIC cast between differing dtypes, exactly what "no float
// conversion of wide data" forbids. These two instead move the identical
// bytes a same-dtype ovCopyPhysical staging pass already produced in packed
// physical order, with a final raw std::memcpy standing in for the dtype
// relabel -- never a value conversion, and never touching wide-storage bits
// through any oneDNN-backed OpenVINO primitive.
static void ovStageBandWideStorageInput(NDArray* array, const std::vector<int>& order,
                                        ov::Tensor& staged) {
  const size_t totalBytes = staged.get_byte_size();
  if (order.empty() && shape::isDenseRowMajor(array->shapeInfo())) {
    std::memcpy(staged.data(), array->buffer(), totalBytes);
    return;
  }
  std::vector<LongType> physicalShape(array->rankOf());
  for (int k = 0; k < array->rankOf(); ++k) {
    physicalShape[k] = array->sizeAt(order.empty() ? k : order[k]);
  }
  NDArray packed('c', physicalShape, array->dataType(), array->getContext());
  ovCopyPhysical(array, order, packed, true);
  std::memcpy(staged.data(), packed.buffer(), totalBytes);
}

static void ovUnstageBandWideStorageOutput(ov::Tensor& staged, NDArray* array,
                                           const std::vector<int>& order) {
  const size_t totalBytes = staged.get_byte_size();
  if (order.empty() && shape::isDenseRowMajor(array->shapeInfo())) {
    std::memcpy(array->buffer(), staged.data(), totalBytes);
    array->tickWriteHost();
    return;
  }
  std::vector<LongType> physicalShape(array->rankOf());
  for (int k = 0; k < array->rankOf(); ++k) {
    physicalShape[k] = array->sizeAt(order.empty() ? k : order[k]);
  }
  NDArray packed('c', physicalShape, array->dataType(), array->getContext());
  packed.tickWriteHost();
  std::memcpy(packed.buffer(), staged.data(), totalBytes);
  ovCopyPhysical(array, order, packed, false);
}

// Bit-exact copy of `source` into `dest` when the two arrays have the same
// element width and different dtypes: the pass-through Result of a storage-view
// island (a Parameter and a Result of the same view element type over arrays of
// different dtype, e.g. a HALF source and an INT16 array). NDArray::assign
// converts values between differing dtypes, which would change the bits, so the
// source is packed in its own dtype and re-read under dest's dtype over the same
// bytes (equal width), and only that same-dtype copy goes through assign().
static void ovCopyStorageBits(NDArray* source, NDArray* dest) {
  std::vector<LongType>* sourceOwned = source->getShapeAsVector();
  std::vector<LongType> sourceShape = *sourceOwned;
  delete sourceOwned;
  NDArray packed('c', sourceShape, source->dataType(), source->getContext());
  packed.assign(source);
  NDArray bits(packed.buffer(), 'c', sourceShape, dest->dataType(), dest->getContext(), false);
  if (bits.isSameShape(dest)) {
    dest->assign(&bits);
    return;
  }
  std::vector<LongType>* destOwned = dest->getShapeAsVector();
  std::vector<LongType> destShape = *destOwned;
  delete destOwned;
  NDArray* view = bits.reshape(dest->ordering(), destShape, false);
  dest->assign(view);
  if (view != &bits) delete view;
}

// The permutation is axis ordinals, so it is built in the i32 the CPU plugin's
// oneDNN backend requires instead of relying on ConvertPrecision to narrow it:
// copy_runtime_info below carries StorageExact from a BAND_MASK storage root
// onto an output-side Transpose, and patch_openvino.cmake's ConvertPrecision
// skips every StorageExact node, constant inputs included ("CPU plugin does
// not support i64 for use with oneDNN" on every F-order storage-gather output).
static ov::Output<ov::Node> ovTranspose(const ov::Output<ov::Node>& x,
                                        const std::vector<int64_t>& perm) {
  const std::vector<int32_t> order(perm.begin(), perm.end());
  auto permConst = ov::op::v0::Constant::create(ov::element::i32, {order.size()}, order);
  auto result = std::make_shared<ov::op::v1::Transpose>(x, permConst);
  ov::copy_runtime_info(x.get_node_shared_ptr(), result);
  return result->output(0);
}

// ─── Numeric contract ──────────────────────────────────────────────────────
// OpenVINO CPU plugin arithmetic, probed against the bundled runtime with
// inference_precision=f32:
//  - f32 and boolean arithmetic matches eager. Integer values are not
//    exact as OpenVINO's own ops compute them: a fused eltwise chain runs in
//    a precision every op in it supports, and comparisons and logical ops
//    exist only in f32, so i32 compares, a Select fused with one, i32
//    Divide and i32 ReduceSum/Max/Min round past 2^24; i16/u16 are held in
//    i32 between nodes without wrapping; u32 is held as i32 bits and a
//    folded u32 constant of 2^31 or more saturates. The KernelExpr lane
//    therefore computes an 8/16/32-bit INTEGRAL body on an i32 carrier
//    whose every statement is a measured-exact composition (wrapping
//    Add/Subtract/Multiply, the bitwise ops, compares and selects from bit
//    patterns), and a 32-bit body that divides is the quotient formulation
//    the lane's table declares (OpenVinoKernelExprLane.cpp, "The INTEGRAL
//    carrier", quotientsThrough). Integer reductions do not lower.
//  - f16/bf16 values are computed in f32: an intermediate Convert to f16/bf16
//    that the precision pass re-types does not round (70000 stays finite), so
//    a plain Convert does not honour narrow storage inside an island. The
//    lane's own storage conversions (its NARROW token and STORAGE_ROUND) carry
//    ov::StorageExact, which the patched pass leaves at their type
//    (patch_openvino.cmake): those round once, with the overflow selection
//    narrowRealDeviceNan adds, and are how a central dispatch stores HALF /
//    BFLOAT16.
//  - f64 is computed in f32; i64/u64 are computed in 32 bits.
//  - i8/u8 add/sub saturate where eager wraps.
// Up-conversion of a narrow value into f32/i32 is exact, so narrow values may
// enter an island, but a slot that computes in one runs natively.
// These facts are the lane's own declarations (OpenVinoKernelExprLane.cpp's
// tensor table holdsInputs/holdsOutputs/holdsRoundedOutput and its bindTypes,
// ADR-0141), checked centrally for every dispatch.
// The exception is a matmul whose eager product is one f32 product rounded
// once into HALF/BFLOAT16 storage: it ends its island and runIsland makes
// that rounding with the eager conversion (see the MatMul contract).
// ConvertDivide (a / b becomes a * b^-1) breaks IEEE f32, so every Divide
// carries the real ov::disable_divide_conversion opt-out (exactDivide).
// FMA contraction obeys the per-node NoContraction metadata in the pinned
// vendor compiler, which the KernelExpr lane sets on every float MUL / ADD /
// SUB (the native CPU build contracts none); snippets and unrelated fusion
// remain enabled.
// The plugin's scale/shift
// post-op fusing also reads a constant on either port of a Divide or Subtract
// as the divisor or subtrahend (Divide(1, x) after a Reduce runs as x), so a
// constant left operand is presented as runtime data (the lane's
// leftOperand, through ovExactDivide). Sqrt, Log, Sin, Cos, Tan, the
// inverse trigonometric and the hyperbolic ops other than Tanh then match
// glibc bit-for-bit; Exp and Tanh are the plugin's own polynomial emitters and
// Power with a constant exponent is its static power kernel, so no ULP bound
// against native is declared for them (TranscendentalUlpBounds.h names no
// evaluator for this lane) and the lane lists them only under the
// approximate-transcendental permission (OpenVinoKernelExprLane.cpp's
// admitOpenVinoTranscendental and admitOpenVinoPower). Erf is not listed: its
// emitter is an absolute-error polynomial that returns 0 for a tiny input, a
// deviation no ULP bound covers. Mod and FloorMod derive from a rounded
// quotient, so FMOD is rejected with that reason and REMAINDER's rejection is
// derived from it; Round's half-away mode is oneDNN's floor(|x| + 0.5), not
// roundf, so ROUND is rejected too (all in OpenVinoKernelExprLane.cpp's
// expression table).

// Output-slot indices and plan-slot indices are distinct index spaces once a
// multi-output op precedes a consumer; map each output slot to its producing
// plan slot and output ordinal.
static std::unordered_map<int, std::pair<int, int>> mapOutputProducers(
    NativeSlot* slots, int lastSlot) {
  std::unordered_map<int, std::pair<int, int>> producers;
  for (int slot = 0; slot <= lastSlot; ++slot) {
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      producers[slots[slot].wiring.outputSlotIndices[output]] = {slot, output};
    }
  }
  return producers;
}

// Eager storage dtype of output ordinal `ordinal` of plan slot `slotIndex`:
// the bound array when present, else the cached inferred shape.
static bool resolveSlotOutputDataType(NativeSlot* slots, int slotIndex,
                                      int ordinal, NDArray** outputSlots,
                                      int totalOutputSlots, DataType& type) {
  const int outputSlot = slots[slotIndex].wiring.outputSlotIndices[ordinal];
  if (outputSlots != nullptr && outputSlot >= 0 &&
      outputSlot < totalOutputSlots && outputSlots[outputSlot] != nullptr) {
    type = outputSlots[outputSlot]->dataType();
    return true;
  }
  const auto& cached = slots[slotIndex].shapeCache.cachedOutputShapes;
  if (ordinal < static_cast<int>(cached.size()) && cached[ordinal] != nullptr) {
    type = ArrayOptions::dataType(cached[ordinal]);
    return true;
  }
  return false;
}

// ADR-0141 "A storage view operand": a kernel operand may read an array as the
// same-width signed integer of its storage (type = the INTn the kernel reads and
// writes, liveType = the array's real dtype). The island types that operand's
// Parameter/Result as `type`, so the compiled model's element type is the view
// type while the bound array keeps its own dtype. The bytes cross unchanged:
// no Convert, no promotion, no numeric staging.
//
// True when `operand` is a storage view that binds an array of dtype `live`
// (kernelspec::operandBindsLive) and, when `model` is given, whose view type is
// exactly the element type the island was compiled with.
static bool ovViewOperandBinds(const kernelspec::SlotOperand& operand, DataType live,
                               const ov::element::Type* model) {
  if (operand.liveType == DataType::UNKNOWN || !kernelspec::operandBindsLive(operand, live)) return false;
  if (model == nullptr) return true;
  ov::element::Type viewType;
  return kernelspec::openVinoStorageElements().find(operand.type, viewType) && viewType == *model;
}

// True when one of the island's central dispatches carries a storage-view
// operand of exactly this (live dtype, model element type) pairing: the island
// was compiled for that view, so binding the live array under `model` is the
// byte reinterpretation it asked for and not a dtype mismatch.
static bool ovIslandBindsStorageView(const std::vector<kernelspec::RowDispatch>& dispatches, DataType live,
                                     const ov::element::Type& model) {
  for (const auto& dispatch : dispatches) {
    for (const auto& operand : dispatch.slot.inputs)
      if (ovViewOperandBinds(operand, live, &model)) return true;
    for (const auto& operand : dispatch.slot.outputs)
      if (ovViewOperandBinds(operand, live, &model)) return true;
  }
  return false;
}

// Static per-compiled-model port metadata cached once per OvArtifact identity so
// steady-state runIsland() avoids repeated CompiledModel::input()/output() port
// queries, PartialShape->Shape element-count recomputation, and O(dispatches)
// storage-view scans on models that have no storage-view operands.
struct OvArtifactPortMeta {
  std::vector<ov::Output<const ov::Node>> inputPorts;
  std::vector<ov::Output<const ov::Node>> outputPorts;
  std::vector<ov::element::Type> inputTypes;
  std::vector<ov::element::Type> outputTypes;
  std::vector<uint8_t> outputShapeIsStatic;
  std::vector<ov::Shape> outputStaticShapes;
  std::vector<size_t> outputStaticElements;
  bool allOutputsStatic = false;
  size_t totalStaticOutputBytes = 0;
  bool hasStorageViewOperand = false;
  bool singleThreaded = false;
};

struct OvBoundPortRecord {
  const void* buf = nullptr;
  ov::element::Type type;
  ov::Shape shape;
  size_t byteSize = 0;
};

struct OvBoundRequestState {
  std::string artifactIdentity;
  int startSlot = -1;
  int endSlot = -1;
  std::vector<OvBoundPortRecord> inputs;
  std::vector<OvBoundPortRecord> outputs;
};

static std::mutex& ovPortMetaCacheMutex() {
  static std::mutex mtx;
  return mtx;
}

struct OvArtifactBuildMeta {
  std::vector<int> outputAliasesInputIdx;
  std::vector<int> outputSharesResultIdx;
  // Relative slot offset (slot - startSlot) -> register-pressure cut count.
  std::vector<std::pair<int, int>> relativeRegisterPressureCuts;
};

static std::unordered_map<std::string, std::shared_ptr<const OvArtifactBuildMeta>>& ovBuildMetaCacheMap() {
  static std::unordered_map<std::string, std::shared_ptr<const OvArtifactBuildMeta>> map;
  return map;
}

static std::shared_ptr<const OvArtifactBuildMeta> findOvArtifactBuildMeta(const std::string& artifactIdentity) {
  if (artifactIdentity.empty()) return nullptr;
  std::lock_guard<std::mutex> lock(ovPortMetaCacheMutex());
  auto& map = ovBuildMetaCacheMap();
  auto it = map.find(artifactIdentity);
  return it != map.end() ? it->second : nullptr;
}

static void storeOvArtifactBuildMeta(const std::string& artifactIdentity,
                                     std::shared_ptr<const OvArtifactBuildMeta> meta) {
  if (artifactIdentity.empty() || !meta) return;
  std::lock_guard<std::mutex> lock(ovPortMetaCacheMutex());
  auto& map = ovBuildMetaCacheMap();
  if (map.size() > 512) map.clear();
  map[artifactIdentity] = std::move(meta);
}

static std::unordered_map<std::string, std::shared_ptr<const OvArtifactPortMeta>>& ovPortMetaCacheMap() {
  static std::unordered_map<std::string, std::shared_ptr<const OvArtifactPortMeta>> map;
  return map;
}

static std::mutex& ovBoundStateMutex() {
  static std::mutex mtx;
  return mtx;
}

static std::unordered_map<const ov::InferRequest*, std::shared_ptr<OvBoundRequestState>>& ovBoundStateMap() {
  static std::unordered_map<const ov::InferRequest*, std::shared_ptr<OvBoundRequestState>> map;
  return map;
}

static std::shared_ptr<OvBoundRequestState> getOvBoundRequestState(const ov::InferRequest* reqPtr) {
  struct TlBoundEntry {
    const ov::InferRequest* ptr = nullptr;
    std::shared_ptr<OvBoundRequestState> state;
  };
  thread_local std::array<TlBoundEntry, 512> tlBoundCache;
  const size_t h = reinterpret_cast<uintptr_t>(reqPtr) >> 6;
  const size_t slotIdx = (h ^ (h >> 9)) & 511u;
  auto& entry = tlBoundCache[slotIdx];
  if (entry.ptr == reqPtr && entry.state) {
    return entry.state;
  }
  std::shared_ptr<OvBoundRequestState> state;
  {
    std::lock_guard<std::mutex> lock(ovBoundStateMutex());
    auto& map = ovBoundStateMap();
    if (map.size() > 512) map.clear();
    auto& slot = map[reqPtr];
    if (!slot) slot = std::make_shared<OvBoundRequestState>();
    state = slot;
  }
  entry.ptr = reqPtr;
  entry.state = state;
  return state;
}

static void clearOvPortMetaCache() {
  {
    std::lock_guard<std::mutex> lock(ovPortMetaCacheMutex());
    ovPortMetaCacheMap().clear();
    ovBuildMetaCacheMap().clear();
  }
  {
    std::lock_guard<std::mutex> lock(ovBoundStateMutex());
    ovBoundStateMap().clear();
  }
}

static std::shared_ptr<const OvArtifactPortMeta> getOvArtifactPortMeta(
    const void* artifactPtr, const std::string& artifactIdentity,
    const ov::CompiledModel& compiledModel,
    const std::vector<kernelspec::RowDispatch>& dispatches) {
  struct TlEntry {
    const void* ptr = nullptr;
    std::string identity;
    std::shared_ptr<const OvArtifactPortMeta> meta;
  };
  thread_local std::array<TlEntry, 256> tlCache;
  const size_t h = reinterpret_cast<uintptr_t>(artifactPtr) >> 6;
  const size_t slotIdx = (h ^ (h >> 8)) & 255u;
  auto& entry = tlCache[slotIdx];
  if (entry.ptr == artifactPtr && entry.meta && entry.identity == artifactIdentity) {
    return entry.meta;
  }

  std::shared_ptr<const OvArtifactPortMeta> meta;
  {
    std::lock_guard<std::mutex> lock(ovPortMetaCacheMutex());
    auto& map = ovPortMetaCacheMap();
    auto it = map.find(artifactIdentity);
    if (it != map.end()) {
      meta = it->second;
    }
  }
  if (!meta) {
    auto built = std::make_shared<OvArtifactPortMeta>();
    built->inputPorts = compiledModel.inputs();
    built->inputTypes.reserve(built->inputPorts.size());
    for (const auto& port : built->inputPorts) {
      built->inputTypes.push_back(port.get_element_type());
    }
    built->outputPorts = compiledModel.outputs();
    built->outputTypes.reserve(built->outputPorts.size());
    built->outputShapeIsStatic.reserve(built->outputPorts.size());
    built->outputStaticShapes.resize(built->outputPorts.size());
    built->outputStaticElements.assign(built->outputPorts.size(), 0);
    bool allStatic = !built->outputPorts.empty();
    size_t totalOutBytes = 0;
    for (size_t i = 0; i < built->outputPorts.size(); ++i) {
      const auto outType = built->outputPorts[i].get_element_type();
      built->outputTypes.push_back(outType);
      const auto ps = built->outputPorts[i].get_partial_shape();
      if (ps.is_static()) {
        built->outputShapeIsStatic.push_back(1);
        built->outputStaticShapes[i] = ps.get_shape();
        size_t elems = 1;
        for (auto d : built->outputStaticShapes[i]) elems *= d;
        built->outputStaticElements[i] = elems;
        totalOutBytes += elems * outType.size();
      } else {
        built->outputShapeIsStatic.push_back(0);
        allStatic = false;
      }
    }
    built->allOutputsStatic = allStatic;
    built->totalStaticOutputBytes = totalOutBytes;
    bool hasView = false;
    for (const auto& dispatch : dispatches) {
      for (const auto& op : dispatch.slot.inputs) {
        if (op.liveType != DataType::UNKNOWN) {
          hasView = true;
          break;
        }
      }
      if (hasView) break;
      for (const auto& op : dispatch.slot.outputs) {
        if (op.liveType != DataType::UNKNOWN) {
          hasView = true;
          break;
        }
      }
      if (hasView) break;
    }
    built->hasStorageViewOperand = hasView;
    try {
      built->singleThreaded = (compiledModel.get_property(ov::inference_num_threads) == 1);
    } catch (const std::exception&) {
      built->singleThreaded = false;
    }
    meta = std::move(built);
    {
      std::lock_guard<std::mutex> lock(ovPortMetaCacheMutex());
      auto& map = ovPortMetaCacheMap();
      if (map.size() > 512) map.clear();
      map[artifactIdentity] = meta;
    }
  }
  entry.ptr = artifactPtr;
  entry.identity = artifactIdentity;
  entry.meta = meta;
  return meta;
}

// Shape info of input `input` of plan slot `slotIndex`: the bound graph input,
// the bound producer output, else the producer's cached inferred shape (or,
// at admission, the plan's owned record of a graph input); null when none is
// known.
static const LongType* resolveSlotInputShapeInfo(
    NativeSlot* slots, int slotIndex, int input,
    const std::unordered_map<int, std::pair<int, int>>& producers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    const GraphBackendRequest* admission = nullptr) {
  const int source = slots[slotIndex].wiring.inputSourceIndices[input];
  if (source < 0) {
    const int index = -(source + 1);
    if (externalInputs != nullptr && index < numExternalInputs && externalInputs[index] != nullptr) {
      return externalInputs[index]->shapeInfo();
    }
    if (admission == nullptr || admission->externalInputShapeInfos == nullptr ||
        index >= admission->numExternalInputShapeInfos) {
      return nullptr;
    }
    return admission->externalInputShapeInfos[index];
  }
  if (outputSlots != nullptr && source < totalOutputSlots && outputSlots[source] != nullptr) {
    return outputSlots[source]->shapeInfo();
  }
  const auto producer = producers.find(source);
  if (producer == producers.end()) return nullptr;
  const auto& cached = slots[producer->second.first].shapeCache.cachedOutputShapes;
  const int ordinal = producer->second.second;
  return ordinal < static_cast<int>(cached.size()) ? cached[ordinal] : nullptr;
}

static bool isOvNarrowFloatType(DataType type) {
  return type == DataType::HALF || type == DataType::BFLOAT16;
}

// Native aliases resolve once through metaOpRow. Diagnostic names are never
// canonicalized or used to select a vendor primitive.

// MATMUL/CONTRACT and BAND_MASK admission (ovContractsMatmulRow/
// ovMatMulNativeReason/ovBandMaskRow/ovBandWideStorageDtype/
// ovBandBoundSourceReason/ovBandMaskContractReason, formerly here) are
// deleted: CONTRACT is the central dispatcher's own category (RowDispatch.h
// Sec.4, admitDispatch over this lane's registered tables, which already
// `.covers`/`.require` CONTRACT above), and BAND_MASK's real semantics
// (triangular masking) are the central BELOW expansion over the lane's IOTA
// and its SELECT statement (OpenVinoKernelExprLane.cpp), never a per-category
// builder here. A row either of those tables does not translate runs
// NATIVE -- the central dispatcher decides that, this backend does not.
// Operand storage and compute exactness (ovPrecisionNativeReason/
// isOvExactType/ovConstantFitsInt32, formerly here) are likewise the lane's
// own declarations, checked centrally (ADR-0141).

// ADR-0141: bridges OpenVinoKernelExprLane's shared_ptr<void>-wrapped Value
// (ov::Output<ov::Node>) to buildIsland's native ov::Output<ov::Node>
// convention, mirroring the typed-deleter pattern OpenVinoKernelExprLane.cpp
// already uses internally. The wrapper is the lane header's type-erased ABI
// (it keeps <openvino/...> out of OpenVinoKernelExprLane.h); the value it
// holds is itself the vendor's reference-counted ov::Output handle.
static std::shared_ptr<void> ovWrap(const ov::Output<ov::Node>& value) {
  return std::shared_ptr<void>(new ov::Output<ov::Node>(value),
                               [](void* p) { delete static_cast<ov::Output<ov::Node>*>(p); });
}
static ov::Output<ov::Node> ovUnwrap(const std::shared_ptr<void>& value) {
  return *static_cast<ov::Output<ov::Node>*>(value.get());
}

// Thread-local native executor for mixed-segment interleaving
thread_local OpenVinoGraphBackend::NativeSlotExecutor OpenVinoGraphBackend::nativeExecutor_ = nullptr;

void OpenVinoGraphBackend::setNativeSlotExecutor(NativeSlotExecutor executor) {
  nativeExecutor_ = std::move(executor);
}

void OpenVinoGraphBackend::clearNativeSlotExecutor() {
  nativeExecutor_ = nullptr;
}

// ADR-0144: thread-local data-dependent-extent resizer, set only around the
// executeSegment() call for a segment the plan admitted through the
// capability-aware path (see the resizer-carrying executeSegment overload
// below).
thread_local DynamicOutputResizer* OpenVinoGraphBackend::dynamicOutputResizer_ = nullptr;

// ─── Device profile ─────────────────────────────────────────────────────────

// The one device this backend's lane runs on (kernelLaneEngine();
// GraphBackend::slotDeviceProfile's default reads it back via
// kernelspec::findDeviceProfile). This backend always binds the one CPU
// engine core_ compiles against, never GPU/NPU (every compile_model/
// set_property call in this file names "CPU" explicitly) -- ordinal 0 is
// nd4j's own single host "device" for a CPU-only backend; registration
// throws without an ordinal >= 0. Every fact below is this TU's ISA
// detection or the SDK's own opset list: none needs an ov::Core.
static kernelspec::DeviceProfile buildOpenVinoCpuDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineOpenVino;
  profile.deviceId = "openvino:cpu";
  profile.acceleratorName = "OpenVINO CPU plugin";
  profile.ordinal = 0;
  // The host class's facts for HostCpuLane::OPENVINO
  // (kernelspec::applyHostCpuDeviceFacts, DeviceClassFacts.h), which the
  // canonical OpenVINO CPU sample applies too, with this TU's ISA probes:
  //  - fp16 / bf16 are the device facts (this CPU's ISA computes the type),
  //    not whether the GLOBAL CPU plugin property defaults to it: that stays
  //    pinned to f32 for determinism. OpenVinoExprLane::bindTypes
  //    (OpenVinoKernelExprLane.cpp) gates admission on the same ISA fact, and
  //    the compile_model call site below requests an EXPLICIT per-segment bf16
  //    inference_precision override only when a segment's own central
  //    dispatches resolved to BFLOAT16;
  //  - compute is always FLOAT32 (or the i32 INTEGRAL carrier): the plugin
  //    narrows f64 to f32 and this backend pins f32 inference precision in its
  //    constructor, so DOUBLE/INT64/UINT64 never reach this lane's own compute
  //    path (a slot that computes in one is declined, and its segment's native
  //    range runs it). storageTypes/computeTypes
  //    are empty ("every type"); the capability flags gate compute (and the 8 /
  //    16-bit storage widths), never which 64-bit element a tensor holds;
  //  - fp64 and int64 are ARITHMETIC facts (DeviceProfile.h): they gate a DOUBLE
  //    or 64-bit integer COMPUTE (deviceTypeRejection, DeviceProfile.cpp) and are
  //    the host CPU's, so they stay true. Storage is the empty list above:
  //    OpenVINO's IR genuinely holds a DOUBLE element (ov::element::f64;
  //    OpenVinoElements.h's VendorElementMap: "F64 IS mapped here, a
  //    tensor-level fact") and OpenVinoKernelExprLane.cpp's own lane table
  //    holds DOUBLE storage (holdsInputs/holdsOutputs, grouped with
  //    INT64/UINT64): "DOUBLE payloads retain their bits through
  //    gather/selection ...; bindTypes independently gates floating arithmetic
  //    precision." bindTypes's own width guard declines a real DOUBLE compute
  //    regardless of this flag. deviceTypeRejection is the one
  //    compute predicate both the registry (KernelLaneCoverage.cpp) and the
  //    real setSegmentBackendOverride admission read;
  //  - the plugin holds i64/u64 tensors (parameters, results, TopK's i64
  //    indices) and i8 / u8 tensors; only its INT64/UINT64 arithmetic
  //    truncates to i32. That is the lane's compute fact
  //    (OpenVinoExprLane::bindTypes declines an INT64 compute) and its storage
  //    declarations (holdsInputs/holdsOutputs over kHoldableCarriers), so the device
  //    withholds no 64-bit integer storage (ADR-0141). The lane emits no
  //    packed int8 dot;
  //  - no subgroup/warp collective and no per-element atomic: this lane
  //    builds one whole-tensor graph;
  //  - oneDNN's CPU GEMM is this backend's one matrix-contraction path
  //    (tokenContract, OpenVinoKernelExprLane.cpp): FLOAT32 only, every narrow
  //    float type rounded through it first (the numeric contract documented
  //    throughout this file).
  kernelspec::applyHostCpuDeviceFacts(profile, kernelspec::HostCpuLane::OPENVINO,
                                      kernelspec::HostCpuIsa{kCpuHasNativeFp16, kCpuHasNativeBf16});
  profile.apis = openVinoAvailableApis();
  // floatEnvironment (DeviceProfile.h) is the all-preserved default
  // (arithmetic, comparisons and conversions keep subnormals; signed zero,
  // infinities and NaNs kept), and that is this backend's configured fact,
  // not an absence of evidence: the constructor sets
  // denormals_optimization(false) and runIsland wraps every infer() in
  // ScopedOvDenormalsEnabled (FTZ / DAZ off). A build that ever enables the
  // plugin's denormal optimization must register arithmetic / comparison /
  // conversion flushing here instead, and the central walk then takes over.
  return profile;
}

// Registered at load, the way the oneDNN Graph, ACL and MLX lanes register
// theirs, not in the backend's constructor. The coverage census
// (kernelspec::coverageDeviceProfiles) answers for the canonical sample
// devices plus the registry, and the constructor runs only when the first
// OpenVINO plan or probe asks for the backend: a census taken before that
// answered for this lane from the samples alone. The samples list the pinned
// SDK's opsets (openVinoPinnedDeviceApis) but are fixed values, not this CPU's
// detected ISA and compute types, so a sample could take another route than
// this device (matmul_bp: a native supply on a sample where this device
// compiles the row), and its cells changed once any OpenVINO plan had run.
static const bool kOpenVinoDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineOpenVino, buildOpenVinoCpuDeviceProfile());

// ─── Singleton ──────────────────────────────────────────────────────────────

OpenVinoGraphBackend& OpenVinoGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws (a core that cannot hold the numeric
  // contract's properties) leaves it null and the next call constructs again. std::call_once's retry after a throw is
  // not relied on (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the construction.
  static std::atomic<OpenVinoGraphBackend*> instance{nullptr};
  OpenVinoGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new OpenVinoGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

// The compile configuration of one OpenVINO compile: every property that
// changes how the CPU plugin tokenizes or generates code for a model. One
// source for the values a compile runs under and the values its cache
// identity carries (compileIslandModel's rt_info stamp): OpenVINO's cache_dir
// key keeps only the plugin's caching properties (device full name) of a
// compile's options, so a blob written under one thread count or precision
// would otherwise be imported under another.
struct OpenVinoCompileConfig {
  int numThreads = 1;
  ov::element::Type precision = ov::element::f32;
};

// Pure deterministic classifier of the ov::Model alone (ADR-0184/INC-bf9c95e8cda8):
// Tiny control/layout/pad/gather micro-islands (e.g. Piper encoder relative-position Pad
// and shape-control Gather/NonZero/Convert islands, 8-80 us total) cost ~1000 us of oneTBB
// worker spin-down contention on the immediately following MmulM1SpinPool_ spin_sgemm when
// compiled with 16 threads. Running them with inference_num_threads=1 executes inline on the
// caller thread with zero TBB worker wakeups, zero spin-pool parking, and exact config keying
// via dl4j_ov_compile_config.
static bool isLightweightSingleThreadOvModel(const std::shared_ptr<ov::Model>& model, int baseThreads) {
  if (!model) return false;
  const auto ops = model->get_ordered_ops();
  if (ops.size() > 64u) return false;
  auto isStr = [](const char* s, const char* lit) { return s != nullptr && std::strcmp(s, lit) == 0; };
  constexpr size_t kMaxStaticElements = 524288u;    // 2 MB FP32 (~50 us single-thread memcpy/pad)
  constexpr size_t kMaxSingleThreadMatMulMacs = 16777216u;  // 16M MACs (~300 us 1T vs ~115 us + 1000 us TBB spin-down)
  size_t totalMatMulMacs = 0;
  for (const auto& op : ops) {
    if (!op) continue;
    const char* t = op->get_type_info().name;
    if (isStr(t, "Parameter") || isStr(t, "Constant") || isStr(t, "Result")) continue;
    if (isStr(t, "MatMul")) {
      // Only fold small static MatMuls into single-threaded execution on wide multi-core CPUs
      // (baseThreads >= 8) where waking oneTBB incurs ~1 ms spin-down contention on the next
      // MmulM1SpinPool_ spin_sgemm; keep 4-core ARM64 (Pi 4B) MatMuls multi-threaded.
      if (baseThreads < 8 || op->get_input_size() < 2u || op->get_output_size() < 1u) return false;
      const ov::PartialShape& psA = op->get_input_partial_shape(0);
      const ov::PartialShape& psB = op->get_input_partial_shape(1);
      const ov::PartialShape& psOut = op->get_output_partial_shape(0);
      if (!psA.is_static() || !psB.is_static() || !psOut.is_static()) return false;
      const ov::Shape shA = psA.to_shape();
      const ov::Shape shOut = psOut.to_shape();
      if (shA.size() < 2u || shOut.size() < 2u) return false;
      const size_t mDim = shOut[shOut.size() - 2u];
      if (mDim == 0u) continue;
      const size_t kDim = (shA[shA.size() - 2u] * shA[shA.size() - 1u]) / mDim;
      const size_t outElems = ov::shape_size(shOut);
      if (kDim > 0u && outElems > kMaxSingleThreadMatMulMacs / kDim) return false;
      totalMatMulMacs += outElems * kDim;
      if (totalMatMulMacs > kMaxSingleThreadMatMulMacs) return false;
      continue;
    }
    if (isStr(t, "Convolution") || isStr(t, "GroupConvolution") ||
        isStr(t, "ConvolutionBackpropData") || isStr(t, "GroupConvolutionBackpropData") ||
        isStr(t, "LSTMSequence") || isStr(t, "GRUSequence") || isStr(t, "RNNSequence") ||
        isStr(t, "LSTMCell") || isStr(t, "GRUCell") || isStr(t, "RNNCell") ||
        isStr(t, "ScaledDotProductAttention") || isStr(t, "DFT") || isStr(t, "IDFT") ||
        isStr(t, "RDFT") || isStr(t, "IRDFT") || isStr(t, "Einsum") ||
        isStr(t, "MaxPool") || isStr(t, "AvgPool") || isStr(t, "Interpolate")) {
      return false;
    }
    for (size_t i = 0; i < op->get_output_size(); ++i) {
      const ov::PartialShape& ps = op->get_output_partial_shape(i);
      if (ps.is_static()) {
        if (ov::shape_size(ps.to_shape()) > kMaxStaticElements) return false;
      } else {
        if (ps.rank().is_static()) {
          for (int64_t d = 0; d < ps.rank().get_length(); ++d) {
            if (ps[d].is_static() && static_cast<size_t>(ps[d].get_length()) > kMaxStaticElements) return false;
          }
        }
        if (op->get_output_element_type(i).is_real()) {
          if (isStr(t, "Sin") || isStr(t, "Cos") || isStr(t, "Tan") || isStr(t, "Exp") ||
              isStr(t, "Log") || isStr(t, "Tanh") || isStr(t, "Sigmoid") || isStr(t, "Softmax") ||
              isStr(t, "ReduceSum") || isStr(t, "ReduceMean") || isStr(t, "ReduceProd") ||
              isStr(t, "ReduceMax") || isStr(t, "ReduceMin") || isStr(t, "MVN") ||
              isStr(t, "NormalizeL2") || isStr(t, "Erf") || isStr(t, "Pow") ||
              isStr(t, "Sqrt") || isStr(t, "Gelu") || isStr(t, "Swish") || isStr(t, "Mish")) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

static OpenVinoCompileConfig openVinoCompileConfig(const ov::element::Type& precision) {
  OpenVinoCompileConfig config;
  config.numThreads = sd::Environment::getInstance().maxMasterThreads();
  if (config.numThreads <= 0) config.numThreads = static_cast<int>(std::thread::hardware_concurrency());
  config.precision = precision;
  return config;
}

// The numeric contract of every compile (ADR-0184 section 5: strict accumulation, no reduced precision, no
// run-time quantization, deterministic): the one map the core default (the constructor) and every compile
// (compileIslandModel) read, and the one the compile fingerprint is printed from, so a knob named here is part of
// the cache key by construction. Every entry is a property the vendored OpenVINO 2026.0.0 headers declare
// (runtime/properties.hpp, runtime/intel_cpu/properties.hpp) and the CPU plugin accepts (intel_cpu src/config.cpp,
// Config::readProperties); none is assumed:
//  - inference_precision: this compile's own precision, f32, or an explicit bf16 only for an island whose central
//    dispatches all resolved to BFLOAT16 compute on a host that computes it. f64 cannot be requested: the plugin
//    takes bf16, f16, f32 and undefined for this property and throws on any other value, so a DOUBLE node is never
//    handed to it (admitOpenVinoNodePolicy declines it).
//  - execution_mode(ACCURACY): the plugin defaults to PERFORMANCE, which allows properties that slightly affect
//    accuracy (ARM Compute fast math among them). ACCURACY is the plugin's own switch for "disable dynamic
//    quantization and kv quantization for best accuracy" (config.cpp).
//  - dynamic_quantization_group_size(0): 0 disables the run-time int8 quantization of a compressed-weight
//    FullyConnected's activations, which the plugin otherwise runs at group size 32 (config.h) and which changes the
//    result's bits.
//  - kv_cache_precision(f32): the plugin's default is u8 on x86.
//    (These two are named even though ACCURACY already defaults them: a property named here wins over the model's
//    own rt_info "runtime_options" entry, Config::applyRtInfo; a default does not.)
//  - denormals_optimization(false): gradual underflow is part of the floating contract (see
//    ScopedOvDenormalsEnabled).
static ov::AnyMap openVinoCompileOptions(const OpenVinoCompileConfig& config) {
  return ov::AnyMap{ov::hint::inference_precision(config.precision),
                    ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY),
                    ov::hint::dynamic_quantization_group_size(uint64_t{0}),
                    ov::hint::kv_cache_precision(ov::element::f32),
                    ov::intel_cpu::denormals_optimization(false),
                    ov::inference_num_threads(config.numThreads),
                    ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                    ov::hint::num_requests(1),
                    ov::hint::enable_hyper_threading(false),
                    ov::hint::enable_cpu_pinning(false),
                    ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY)};
}

// ov::AnyMap is a std::map, so the text is in one deterministic order.
static std::string openVinoCompileFingerprint(const OpenVinoCompileConfig& config) {
  std::string text;
  for (const auto& [name, value] : openVinoCompileOptions(config)) {
    text += name;
    text += '=';
    text += value.as<std::string>();
    text += ';';
  }
  return text;
}

OpenVinoGraphBackend::OpenVinoGraphBackend() {
  // The numeric contract's properties (below) are not best-effort: a core
  // that cannot hold them must not compile islands at all.
  //  - Every custom op the KernelExpr lane can place in a model (the
  //    dl4j_expr dtype-carrier primitives), so a model cache entry holding
  //    any of them deserializes.
  for (const std::shared_ptr<void>& extension : openVinoLaneOpExtensions())
    core_.add_extension(std::static_pointer_cast<ov::Extension>(extension));
  //  - f32 inference precision: the plugin otherwise defaults to bf16 on
  //    AMX/AVX512_BF16 machines, so f32 islands would diverge from eager by
  //    machine. This is the GLOBAL default every compile_model call inherits
  //    unless it names its own ov::hint::inference_precision override (the
  //    compile_model call site below does so explicitly, and only, when a
  //    segment's own central dispatches resolved to BFLOAT16 compute and
  //    kCpuHasNativeBf16 confirms the device): an implicit, plugin-chosen
  //    bf16 would still be machine-dependent non-determinism; an explicit,
  //    KernelSpec-resolved one is not, because it is requested by the same
  //    central compute-type decision eager and DSP execution already agree
  //    on, never by the plugin's own heuristic.
  //  - ACCURACY execution mode, no dynamic quantization (group size 0) and
  //    an f32 kv cache: the plugin's PERFORMANCE defaults quantize
  //    activations to int8 at run time and the kv cache to u8, which change
  //    bits (openVinoCompileOptions states each knob and its source).
  // The same map compileIslandModel passes per compile (openVinoCompileOptions), so the
  // core default and every compile hold identical values.
  core_.set_property("CPU", openVinoCompileOptions(openVinoCompileConfig(ov::element::f32)));
  // No global snippets/fusion switch: the patched compiler consumes the
  // KernelExpr lane's per-node NoContraction metadata at contraction sites.
  // Gradual underflow is part of the floating contract, not a tuning choice
  // (denormals_optimization(false), in openVinoCompileOptions).
  // This property alone does not hold it: it selects the plugin's own kernel
  // numeric mode, not the MXCSR FTZ/DAZ bits the plugin's engine sets on the
  // inferring thread. runIsland's ScopedOvDenormalsEnabled (near
  // ovPhysicalOrder, above) closes that gap around every infer() call -- see
  // the "Denormal preservation" comment there.

  // Configure OpenVINO for low-latency single-request inference (autoregressive decode).
  try {
    // The thread count every compile passes and is keyed by
    // (openVinoCompileConfig); the core properties below come from the same
    // helper (one set_property at the contract site above).
    const int numThreads = openVinoCompileConfig(ov::element::f32).numThreads;

    // openVinoCompileOptions: LATENCY mode = single stream, all threads for intra-op parallelism.
    // THROUGHPUT mode replicates model buffers per stream → OOM on large models.
    // For autoregressive decode (single request), LATENCY with many threads
    // gives maximum parallelism within each matmul/attention op.

    // openVinoCompileOptions: single outstanding infer request — no queuing overhead for sequential decode.

    // openVinoCompileOptions: disable hyper-threading: use physical cores only.
    // HT siblings share execution units and memory bandwidth — using both
    // halves effective per-thread bandwidth for memory-bound matmul/attention.

    // openVinoCompileOptions: pin threads to physical cores to eliminate OS scheduler jitter between
    // decode steps. On Linux this is the default with LATENCY hint, but
    // setting explicitly ensures it's active regardless of platform.

    // openVinoCompileOptions: on hybrid CPUs (Intel Alder Lake+), prefer P-cores only.
    // E-cores have lower IPC and clock speed — mixing them in slows down
    // the critical path for latency-sensitive decode.

    // No ov::cache_dir: compiled models are ADR-0191 kernel artifacts
    // (compileIslandModel exports and imports them through KernelArtifactStore,
    // like Triton's and Vulkan's), so they share the store's gates, digest,
    // size budget, inventory, bundle and export directories.
    DSP_DIAG(COMPILE, "OpenVINO: configured CPU with %d threads, LATENCY mode, "
             "HT=off, pinning=off, P-core-only; compiled models: tier %s, compiler %s",
             numThreads, openVinoModelArtifactLayout(compilerAbi()).cacheDir.c_str(), compilerAbi().c_str());
    DSP_DIAG(COMPILE, "OpenVINO: CPU native FP16 ISA: %s (f16 island inputs %s; "
             "inference precision f32)",
             kCpuHasNativeFp16 ? "YES" : "NO",
             kCpuHasNativeFp16 ? "converted by the plugin" : "converted to f32 on the host");
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "OpenVINO: failed to set properties: %s", e.what());
  }

  // The device this backend compiles for is the one registered at load
  // (kOpenVinoDeviceProfileRegistered, above).
  openVinoCpuDeviceProfile_ = buildOpenVinoCpuDeviceProfile();
  // The CPU identity OpenVINO's own cache keys a blob by (the plugin's only caching property). Unreadable: no
  // persistent key can be formed, so every island compiles and nothing is stored (modelArtifactKey).
  try {
    cpuDeviceFullName_ = core_.get_property("CPU", ov::device::full_name);
  } catch (const std::exception& e) {
    cpuDeviceFullName_.clear();
    DSP_DIAG(COMPILE, "OpenVINO: CPU full_name unreadable (%s); compiled models will not be stored", e.what());
  }

  // The "CPU" device is present or not for the lifetime of core_.
  try {
    for (const auto& dev : core_.get_available_devices()) {
      if (dev == "CPU") cpuDeviceAvailable_ = true;
    }
  } catch (const std::exception& e) {
    deviceEnumerationFailed_ = true;
    DSP_DIAG(COMPILE, "OpenVINO: failed to enumerate available devices: %s", e.what());
  } catch (...) {
    deviceEnumerationFailed_ = true;
    DSP_DIAG(COMPILE, "OpenVINO: failed to enumerate available devices");
  }
}

OpenVinoGraphBackend::~OpenVinoGraphBackend() = default;

// The precisions an island holding `dispatch` can be compiled under. An EXPLICIT
// per-segment bf16 inference_precision override is requested only when every one
// of the segment's own central dispatches resolved to BFLOAT16 compute
// (dispatch.compute, already mixed into buildIsland's topologyKey, so a segment
// that would choose a different precision already hashes to a different cache
// entry) and this host's ISA actually computes it (kCpuHasNativeBf16); every
// other island is compiled under the constructor's GLOBAL f32 default. A
// dispatch that qualifies for bf16 is compiled under it alone in its island and
// under f32 beside a dispatch that does not, so the set holds both, most
// specialised first. Nothing here changes the GLOBAL default: an implicit,
// plugin-chosen bf16 would still be machine-dependent non-determinism, but this
// request is the same central KernelSpec compute-type decision eager and DSP
// execution already agree on.
std::vector<ov::element::Type> OpenVinoGraphBackend::islandPrecisionsOf(const kernelspec::RowDispatch& dispatch) {
  if (kCpuHasNativeBf16 && dispatch.compute == DataType::BFLOAT16) return {ov::element::bf16, ov::element::f32};
  return {ov::element::f32};
}

// The precision the island made of `dispatches` is compiled under: the most
// specialised precision that every one of its dispatches can be compiled under
// (islandPrecisionsOf), f32 for an island with no central dispatch.
static ov::element::Type islandPrecision(const std::vector<kernelspec::RowDispatch>& dispatches) {
  if (dispatches.empty()) return ov::element::f32;
  for (const ov::element::Type& candidate : OpenVinoGraphBackend::islandPrecisionsOf(dispatches.front())) {
    bool everyDispatch = true;
    for (const auto& dispatch : dispatches) {
      const std::vector<ov::element::Type> precisions = OpenVinoGraphBackend::islandPrecisionsOf(dispatch);
      everyDispatch = everyDispatch && std::find(precisions.begin(), precisions.end(), candidate) != precisions.end();
    }
    if (everyDispatch) return candidate;
  }
  return ov::element::f32;
}

// An island's allowed precisions as one report token, "bf16,f32" for a set, in
// the order islandPrecisionsOf states them.
static std::string islandPrecisionNames(const std::vector<ov::element::Type>& precisions) {
  std::string names;
  for (const ov::element::Type& precision : precisions)
    names += (names.empty() ? "" : ",") + precision.get_type_name();
  return names;
}

// Native evidence for islandPrecision (OpenVinoGraphBackend.h): islands built
// from the dispatches this lane admits for the catalog's rows, each judged by the
// two facts an island's precision owes its dispatches.
//  - It is a member of every dispatch's islandPrecisionsOf set. The emission
//    probe compiles a row under each member of its set, so the row has been
//    compiled under the precision the island build picks.
//  - It is the most specialised member the sets share: bf16 when every set holds
//    it, f32 otherwise (f32 for an island with no dispatch). An island that can
//    be compiled under bf16 is not compiled under f32 for want of a choice.
// The islands: the empty one, one FLOAT32-compute dispatch alone, each
// BFLOAT16-compute dispatch alone, each BFLOAT16-compute dispatch ahead of and
// behind that FLOAT32 dispatch, and every BFLOAT16-compute dispatch together.
// The OpenVINO CPU coverage sample (DeviceProfile.cpp, canonicalProfiles) claims
// BFLOAT16 arithmetic whatever this host's ISA is; the host's ISA
// (kCpuHasNativeBf16) decides whether islandPrecisionsOf lists bf16 for a
// BFLOAT16-compute dispatch. The sweep is a dry run: no evidence of it reaches
// the coverage store (KernelSpecCensusProbeScope), and the error context an
// admission trial leaves is restored (ErrorContextProbeGuard).
std::string OpenVinoGraphBackend::islandPrecisionSelfCheckReport() {
  const kernelspec::KernelSpecCensusProbeScope censusProbeScope;
  kernelspec::registerBuiltinKernelSpecs();
  const std::vector<kernelspec::DeviceProfile> devices =
      kernelspec::coverageDeviceProfiles(kernelspec::kEngineOpenVino);

  // The admitted dispatches the islands are made of: every BFLOAT16-compute one,
  // and the first FLOAT32-compute one (the island shapes need a companion, not a
  // census of them).
  struct Member {
    std::string row;
    std::string device;
    kernelspec::RowDispatch dispatch;
  };
  std::vector<Member> narrow;
  std::vector<Member> wide;
  for (const kernelspec::KernelSpec* row : kernelspec::KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr) continue;
    const uint32_t declared = kernelspec::effectiveKernelSpecDtypes(row);
    for (const kernelspec::DeviceProfile& device : devices) {
      for (const DataType dtype : {DataType::BFLOAT16, DataType::FLOAT32}) {
        const bool narrowType = dtype == DataType::BFLOAT16;
        if ((declared & (narrowType ? kernelspec::KDT_BF16 : kernelspec::KDT_F32)) == 0) continue;
        if (!narrowType && !wide.empty()) continue;
        // Typed-admission probing reads an exception as an ordinary decline
        // (exceptions/ErrorContextProbeGuard.h): the row yields no admitted
        // dispatch.
        try {
          const ErrorContextProbeGuard trialGuard;
          kernelspec::SlotDescriptor sample = kernelspec::describeRowSample(*row, dtype, device);
          sample.device = device;
          if (!sample.rejection.empty()) continue;
          const kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(sample);
          if (!dispatch.hasProgram() || dispatch.compute != dtype) continue;
          const kernelspec::AdmissionDeviceScope scope(device);
          if (!kernelspec::admitOnRegisteredLane(kernelspec::kEngineOpenVino, dispatch).admitted()) continue;
          (narrowType ? narrow : wide).push_back(Member{row->name, device.deviceId, dispatch});
        } catch (const std::exception&) {
          // A decline, as above.
        }
      }
    }
  }

  struct Shape {
    explicit Shape(const char* shapeName) : name(shapeName) {}
    const char* name;
    size_t cases = 0;
    size_t failures = 0;
  };
  Shape emptyIsland("empty");
  Shape f32Alone("f32-alone");
  Shape bf16Alone("bf16-alone");
  Shape bf16ThenF32("bf16-then-f32");
  Shape f32ThenBf16("f32-then-bf16");
  Shape bf16All("bf16-all");
  std::string lines;
  size_t failures = 0;

  // One island of `members`: the precision islandPrecision picks for it, and
  // whether that precision holds both facts.
  const auto judge = [&](Shape& shape, const std::vector<const Member*>& members) {
    std::vector<kernelspec::RowDispatch> island;
    island.reserve(members.size());
    for (const Member* member : members) island.push_back(member->dispatch);
    const ov::element::Type chosen = islandPrecision(island);
    bool allowedByEvery = true;
    bool bf16Shared = !island.empty();
    std::vector<std::string> devicesSeen, rowsSeen, computesSeen, allowedSeen;
    const auto note = [](std::vector<std::string>& seen, const std::string& value) {
      if (std::find(seen.begin(), seen.end(), value) == seen.end()) seen.push_back(value);
    };
    const auto joined = [](const std::vector<std::string>& values, const char* separator) {
      std::string text;
      for (const std::string& value : values) text += (text.empty() ? "" : separator) + value;
      return text.empty() ? std::string("-") : text;
    };
    for (size_t i = 0; i < members.size(); ++i) {
      const std::vector<ov::element::Type> allowed = islandPrecisionsOf(island[i]);
      allowedByEvery = allowedByEvery && std::find(allowed.begin(), allowed.end(), chosen) != allowed.end();
      bf16Shared = bf16Shared && std::find(allowed.begin(), allowed.end(), ov::element::bf16) != allowed.end();
      note(devicesSeen, members[i]->device);
      note(rowsSeen, members[i]->row);
      note(computesSeen, DataTypeUtils::asString(island[i].compute));
      note(allowedSeen, islandPrecisionNames(allowed));
    }
    const bool mostSpecialised = chosen == (bf16Shared ? ov::element::bf16 : ov::element::f32);
    const bool holds = allowedByEvery && mostSpecialised;
    lines += std::string("ISLAND_PRECISION ") + (holds ? "OK" : "FAIL") + " shape=" + shape.name +
             " members=" + std::to_string(island.size()) + " devices=" + joined(devicesSeen, "+") +
             " rows=" + (island.size() > 2 ? std::string("*") : joined(rowsSeen, "+")) +
             " compute=" + joined(computesSeen, "+") + " precision=" + chosen.get_type_name() +
             " allowed=" + joined(allowedSeen, "|") + " member=" + (allowedByEvery ? "1" : "0") +
             " mostSpecialised=" + (mostSpecialised ? "1" : "0") + "\n";
    ++shape.cases;
    if (!holds) {
      ++shape.failures;
      ++failures;
    }
  };

  judge(emptyIsland, {});
  if (!wide.empty()) judge(f32Alone, {&wide.front()});
  std::vector<const Member*> everyNarrow;
  for (const Member& narrowMember : narrow) {
    everyNarrow.push_back(&narrowMember);
    judge(bf16Alone, {&narrowMember});
    if (wide.empty()) continue;
    judge(bf16ThenF32, {&narrowMember, &wide.front()});
    judge(f32ThenBf16, {&wide.front(), &narrowMember});
  }
  if (!narrow.empty()) judge(bf16All, everyNarrow);

  std::string report = std::string("ISLAND_PRECISION_SELF_CHECK openvino=compiled nativeBf16=") +
                       (kCpuHasNativeBf16 ? "1" : "0") + " devices=" + std::to_string(devices.size()) +
                       " bf16Dispatches=" + std::to_string(narrow.size()) +
                       " f32Companion=" + (wide.empty() ? std::string("none") : wide.front().row) + "\n" + lines;
  for (const Shape* shape : {&emptyIsland, &f32Alone, &bf16Alone, &bf16ThenF32, &f32ThenBf16, &bf16All})
    report += std::string("ISLAND_PRECISION_SHAPE shape=") + shape->name + " cases=" + std::to_string(shape->cases) +
              " failures=" + std::to_string(shape->failures) + "\n";
  report += "ISLAND_PRECISION_ISSUES count=" + std::to_string(failures) + "\n";
  return report;
}

std::string OpenVinoGraphBackend::compilerAbi() {
  static const std::string abi = [] {
    const ov::Version version = ov::get_openvino_version();
    return std::string("openvino=") + (version.buildNumber != nullptr ? version.buildNumber : "unknown") +
           ";patch=" + SD_OPENVINO_COMPILER_PATCH_ID;
  }();
  return abi;
}

// Every op of `model` and, depth first, of every body its multi-subgraph ops
// hold, in topological order.
static void collectModelIdentityOps(const std::shared_ptr<ov::Model>& model,
                                    std::vector<std::shared_ptr<ov::Node>>& ops) {
  if (!model) return;
  for (const std::shared_ptr<ov::Node>& op : model->get_ordered_ops()) {
    ops.push_back(op);
    if (const auto subgraphs = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op))
      for (const std::shared_ptr<ov::Model>& body : subgraphs->get_functions()) collectModelIdentityOps(body, ops);
  }
}

// Contract: no v1::Select that reaches compile_model carries ov::StorageExact.
// The patched ConvertPrecision (patch_openvino.cmake) skips a StorageExact
// node, so it never re-types that Select. A Select re-infers its output from
// its data inputs, so a held Select keeps the storage type its arms arrive in
// (u8 and the like) while the plugin's Select node accepts only the types it
// computes. Nothing on this side marks a Select on purpose:
// markStorageExactIfNarrow excludes it, and the lane's held selections are
// StorageSelectOp. A mark found here therefore comes from a lane or backend
// copy_runtime_info site, and that site is the bug to trace. The walk covers
// every body (Loop / TensorIterator / If) and runs before any import, so a
// cached or bundled artifact of an invalid model is not served either.
static void requireNoStorageExactSelect(const std::shared_ptr<ov::Model>& model, const std::string& modelName) {
  std::vector<std::shared_ptr<ov::Node>> ops;
  collectModelIdentityOps(model, ops);
  for (const std::shared_ptr<ov::Node>& op : ops) {
    if (!ov::is_type<ov::op::v1::Select>(op)) continue;
    if (op->get_rt_info().count(ov::StorageExact::get_type_info_static()) == 0) continue;
    std::string inputs;
    for (size_t i = 0; i < op->get_input_size(); i++) {
      if (i > 0) inputs += ",";
      inputs += op->get_input_element_type(i).get_type_name();
    }
    const std::string message = "OpenVinoGraphBackend: " + modelName + " model holds v1::Select '" +
                                op->get_friendly_name() + "' (inputs " + inputs + ", output " +
                                op->get_output_element_type(0).get_type_name() +
                                ") marked ov::StorageExact; a Select must stay subject to ConvertPrecision "
                                "(markStorageExactIfNarrow excludes it), so a copy_runtime_info site carried the mark";
    THROW_EXCEPTION(message.c_str());
  }
}

bool OpenVinoGraphBackend::forEachModelIdentityPart(const std::shared_ptr<ov::Model>& model,
                                                    const std::function<void(const std::string&)>& part) {
  if (!model) return false;
  std::vector<std::shared_ptr<ov::Node>> ops;
  collectModelIdentityOps(model, ops);
  // The names go back on every exit: the model is the one the caller compiles,
  // and an emission defect names its nodes in the decline it reports.
  struct NamesRestored {
    ov::Model& model;
    const std::string modelName;
    const std::vector<std::shared_ptr<ov::Node>>& ops;
    std::vector<std::string> names;
    ~NamesRestored() {
      for (size_t i = 0; i < names.size(); ++i) ops[i]->set_friendly_name(names[i]);
      model.set_friendly_name(modelName);
    }
  } restored{*model, model->get_friendly_name(), ops, {}};
  restored.names.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    restored.names.push_back(ops[i]->get_friendly_name());
    ops[i]->set_friendly_name("op_" + std::to_string(i));
  }
  model->set_friendly_name("model");
  std::ostringstream xml;
  std::ostringstream bin;
  try {
    ov::pass::Serialize(xml, bin).run_on_model(model);
  } catch (const std::exception&) {
    return false;
  }
  part(xml.str());
  part(bin.str());
  for (const std::shared_ptr<ov::Node>& op : ops) {
    for (const auto& [name, attribute] : op->get_rt_info()) {
      if (attribute.is<ov::RuntimeAttribute>() && !attribute.as<ov::RuntimeAttribute>().is_deterministic()) continue;
      part(name);
      std::ostringstream text;
      attribute.print(text);
      part(text.str());
    }
  }
  return true;
}

std::string OpenVinoGraphBackend::modelArtifactKey(const std::shared_ptr<ov::Model>& model,
                                                   const ov::element::Type& precision) const {
  if (cpuDeviceFullName_.empty()) return "";
  ContentDigest digest;
  const auto part = [&digest](const std::string& text) {
    const uint64_t size = text.size();
    digest.update(&size, sizeof(size));
    digest.update(text.data(), text.size());
  };
  part("openvino-model-key-v1");
  part(cpuDeviceFullName_);
  part(openVinoCpuDeviceProfile_.profileKey());
  part(compileConfigFingerprint(precision));
  if (!forEachModelIdentityPart(model, part)) return "";
  return digest.hexDigest();
}

// The .meta fields every stored or exported compiled model records (informational: the key holds all of them).
static KernelArtifactFieldList modelArtifactFields(const std::string& modelName, const ov::element::Type& precision,
                                                   const std::string& cpuDevice,
                                                   const std::string& compileConfigOverride = std::string()) {
  return {{"modelName", modelName},
          {"precision", precision.get_type_name()},
          {"compileConfig",
           compileConfigOverride.empty() ? OpenVinoGraphBackend::compileConfigFingerprint(precision)
                                         : compileConfigOverride},
          {"cpuDevice", cpuDevice}};
}

bool OpenVinoGraphBackend::exportIslandArtifact(const OvArtifact& artifact, const std::string& outputDirectory,
                                                std::string& reason) {
  if (artifact.artifactKey.empty() || !artifact.compiled) {
    reason = "the island model has no persistent key (it does not serialize or the CPU identity is unknown)";
    return false;
  }
  std::string blob;
  try {
    std::ostringstream out;
    artifact.compiled->export_model(out);
    blob = out.str();
  } catch (const std::exception& e) {
    reason = std::string("export_model failed: ") + e.what();
    return false;
  }
  const KernelArtifactLayout layout = openVinoModelArtifactLayout(compilerAbi());
  if (blob.empty() ||
      !KernelArtifactStore::storeToDirectory(layout, outputDirectory, artifact.artifactKey, blob.data(), blob.size(),
                                             modelArtifactFields("island", artifact.precision, cpuDeviceFullName_),
                                             layout.loweringAbi)) {
    reason = "could not write compiled model " + artifact.artifactKey + " to " + outputDirectory;
    return false;
  }
  return true;
}

static const char* modelSourceName(OpenVinoGraphBackend::ModelSource source) {
  switch (source) {
    case OpenVinoGraphBackend::ModelSource::CACHE: return "cache";
    case OpenVinoGraphBackend::ModelSource::BUNDLE: return "bundle";
    case OpenVinoGraphBackend::ModelSource::COMPILED: break;
  }
  return "compile";
}

// Every node of `model`, and of each Loop / TensorIterator / If body, named by its place: "<Type>#<i>" at the top
// level and "<Type>#<p>/<b>#<i>" inside body b of node p, the get_ordered_ops ordinals OPENVINO_REFUSED_MODEL prints.
// OpenVINO's default friendly name is "<Type>_<instance id>", a process-global counter, so a refusal (compile_model's
// validation text, a plugin pass naming its operands) that names a default differs between processes for the same
// model. A place name is a function of the model alone, and unique within it as the default was. Names are diagnostic
// only here: an island's inputs and outputs bind by index, and the artifact key names every node op_<i>
// (forEachModelIdentityPart), so the key does not change.
static void nameModelNodesByPlace(const std::shared_ptr<ov::Model>& model, const std::string& scope) {
  const auto ops = model->get_ordered_ops();
  for (size_t i = 0; i < ops.size(); ++i) {
    const std::string place = scope + "#" + std::to_string(i);
    ops[i]->set_friendly_name(std::string(ops[i]->get_type_info().name) + place);
    if (const auto subgraphs = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(ops[i]))
      for (size_t b = 0; b < subgraphs->get_internal_subgraphs_size(); ++b)
        nameModelNodesByPlace(subgraphs->get_function(static_cast<int>(b)), place + "/" + std::to_string(b));
  }
}

// Whether the identifier at `at` of `text` stands where a refusal names a node: right after "<Type>/" (the Snippets
// register refusal's "#k <Type>/<name>" live list, patch_openvino.cmake's assign_registers hunk), "node=" (this
// lane's construction checks: StorageBitcast, StorageSelect, StorageWords), "friendly_name '" or "<opset>::<Type> "
// (OpenVINO's node description, "opset1::Select Select_12 (opset1::Parameter Parameter_3[0]:boolean[2], ...)"). An
// identifier anywhere else is left as it is, whatever its form.
static bool atNodeNamePosition(const std::string& text, size_t at) {
  const auto identifierChar = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
  const auto after = [&text, at](const char* prefix) {
    const size_t n = std::strlen(prefix);
    return at >= n && text.compare(at - n, n, prefix) == 0;
  };
  if (after("node=") || after("friendly_name '")) return true;
  if (at >= 2 && text[at - 1] == '/' && identifierChar(text[at - 2])) return true;
  if (at < 1 || text[at - 1] != ' ') return false;
  size_t start = at - 1;
  while (start > 0 && identifierChar(text[start - 1])) --start;
  return start < at - 1 && start >= 2 && text.compare(start - 2, 2, "::") == 0;
}

// Whether the whole identifier `token` has OpenVINO's default node-name form "<Type>_<instance id>": an upper-case
// letter, letters and digits, one '_', then digits only.
static bool defaultNodeNameForm(const std::string& token) {
  if (token.empty() || std::isupper(static_cast<unsigned char>(token[0])) == 0) return false;
  const size_t underscore = token.find('_');
  if (underscore == std::string::npos || underscore + 1 == token.size()) return false;
  if (token.find('_', underscore + 1) != std::string::npos) return false;
  return std::all_of(token.begin() + static_cast<std::ptrdiff_t>(underscore) + 1, token.end(),
                     [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
}

// `text` with every default node name at a node-name position renumbered by first appearance ("<Type>_~1",
// "<Type>_~2", ...); `renumbered` receives each distinct default name and its number.
static std::string renumberNodeNames(const std::string& text, std::unordered_map<std::string, size_t>& renumbered) {
  const auto identifierChar = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
  std::string out;
  out.reserve(text.size());
  size_t at = 0;
  while (at < text.size()) {
    if (!identifierChar(text[at])) {
      out += text[at++];
      continue;
    }
    size_t end = at;
    while (end < text.size() && identifierChar(text[end])) ++end;
    const std::string token = text.substr(at, end - at);
    if (defaultNodeNameForm(token) && atNodeNamePosition(text, at)) {
      const auto entry = renumbered.emplace(token, renumbered.size() + 1).first;
      out += token.substr(0, token.find('_')) + "_~" + std::to_string(entry->second);
    } else {
      out += token;
    }
    at = end;
  }
  return out;
}

// A refusal's text free of OpenVINO's process-global node counters, so the census reports the same text for the same
// model in every process. compileIslandModel names each node of the model it is handed by its place
// (nameModelNodesByPlace), but a node the plugin's passes insert during compile_model (a ConvertSaturation, a Snippets
// Subgraph, a precision Convert) and a node an emission check names before compileIslandModel (StorageBitcast's
// "node=") carry OpenVINO's default "<Type>_<instance id>". Each such name, at a node-name position only
// (atNodeNamePosition), is renumbered by first appearance: one name keeps one number and distinct names stay distinct,
// so a name-aligned diff of a refusal still pairs its operands.
std::string OpenVinoGraphBackend::withoutProcessNodeCounters(const std::string& text) {
  std::unordered_map<std::string, size_t> renumbered;
  return renumberNodeNames(text, renumbered);
}

// The deterministic refusal withoutProcessNodeCounters is witnessed on: one invalid v1::Select (a boolean condition,
// f32 and i32 arms) constructed twice. OpenVINO's own validation refuses each construction ("Argument 1 and 2 element
// types must match") naming the Select and its Parameters by their default names, whose counters differ between the
// two. The check holds when both are refused, the raw texts name default nodes and differ, and the reported texts are
// equal and name no default node.
std::string OpenVinoGraphBackend::refusalNamesSelfCheckReport() {
  const auto refusal = []() -> std::string {
    const auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::PartialShape{2});
    const auto whenTrue = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    const auto whenFalse = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2});
    try {
      (void)std::make_shared<ov::op::v1::Select>(condition, whenTrue, whenFalse);
    } catch (const std::exception& e) {
      return e.what();
    }
    return std::string();
  };
  const std::string first = refusal();
  const std::string second = refusal();
  std::unordered_map<std::string, size_t> namedFirst, namedSecond, left;
  const std::string reportedFirst = renumberNodeNames(first, namedFirst);
  const std::string reportedSecond = renumberNodeNames(second, namedSecond);
  (void)renumberNodeNames(reportedFirst, left);
  const bool refused = !first.empty() && !second.empty();
  const bool rawDiffers = first != second;
  const bool reportedEqual = reportedFirst == reportedSecond;
  const bool counterFree = left.empty();
  const bool holds = refused && !namedFirst.empty() && rawDiffers && reportedEqual && counterFree;
  std::string flat = reportedFirst;
  std::replace(flat.begin(), flat.end(), '\n', ' ');
  std::replace(flat.begin(), flat.end(), '\r', ' ');
  return std::string("OPENVINO_REFUSAL_NAMES_SELF_CHECK ") + (holds ? "OK" : "FAIL") +
         " trigger=v1::Select(boolean,f32,i32) refused=" + (refused ? "1" : "0") +
         " named=" + std::to_string(namedFirst.size()) + " rawDiffers=" + (rawDiffers ? "1" : "0") +
         " reportedEqual=" + (reportedEqual ? "1" : "0") + " counterFree=" + (counterFree ? "1" : "0") +
         " reported=" + flat + "\n";
}

// Under -Dnd4j.dsp.diagnostics=COMPILE at level full, every model compileIslandModel is handed goes to
// <diagnosticsFile>.ov-model-<n>.xml / .bin (ov::pass::Serialize, IR the plugin's read_model takes back) before any
// import_model or compile_model touches it. A compile that dies inside the plugin -- the CompiledModel constructor's
// Graph::Activate runs for both -- then names its model: the full-level event is echoed when it is recorded, before
// the call that crashes. The file is the one the diagnostics report already uses (nd4j.dsp.diagnostics.file, read
// from DspConfig as DspDiagnostics::applyDspConfig does); with none configured the event says so and nothing is
// written. Serialization reads the model only, and a failure to write is reported, never thrown: a diagnostic must
// not change whether the island compiles.
static void dumpOpenVinoModelForDiagnostics(const std::shared_ptr<ov::Model>& model, const std::string& modelName,
                                            const std::string& key, const ov::element::Type& precision) {
  if (!DSP_DIAG_ENABLED(COMPILE) || DspDiagnostics::getInstance().getLevel() < DSP_LEVEL_FULL) return;
  const std::string prefix = sd::Environment::getInstance().dsp().diagnosticsFile();
  const char* keyText = key.empty() ? "<none>" : key.c_str();
  if (prefix.empty()) {
    DSP_DIAG(COMPILE, "OPENVINO_MODEL_DUMP model=%s key=%s not written: no diagnostics file is configured",
             modelName.c_str(), keyText);
    return;
  }
  static std::atomic<uint64_t> sequence{0};
  const std::string base = prefix + ".ov-model-" + std::to_string(sequence.fetch_add(1));
  const std::string xmlPath = base + ".xml";
  const std::string binPath = base + ".bin";
  try {
    ov::pass::Serialize(xmlPath, binPath).run_on_model(model);
  } catch (const std::exception& e) {
    DSP_DIAG(COMPILE, "OPENVINO_MODEL_DUMP model=%s key=%s not written to %s: %s", modelName.c_str(), keyText,
             xmlPath.c_str(), e.what());
    return;
  }
  DSP_DIAG(COMPILE, "OPENVINO_MODEL_DUMP model=%s precision=%s key=%s nodes=%zu xml=%s bin=%s", modelName.c_str(),
           precision.get_type_name().c_str(), keyText, model->get_ordered_ops().size(), xmlPath.c_str(),
           binPath.c_str());
}

ov::CompiledModel OpenVinoGraphBackend::compileIslandModel(const std::shared_ptr<ov::Model>& model,
                                                           const ov::element::Type& precision,
                                                           const GraphCompilationPolicy& policy,
                                                           const std::string& cacheRoot, const char* modelLabel,
                                                           ModelSource* source, std::string* artifactKey) {
  if (precision != ov::element::bf16 && precision != ov::element::f32)
    THROW_EXCEPTION("OpenVinoGraphBackend: an island compiles under f32 or an explicit bf16 request only");
  if (!model || model->get_results().empty())
    THROW_EXCEPTION("OpenVinoGraphBackend: compileIslandModel needs a model with at least one result");
  nameModelNodesByPlace(model, "");
  // The names the model reaches the plugin with, in collectModelIdentityOps order, before any import or compile: the
  // evidence that every node is named by its place. A DSP_DIAG message holds DSP_DIAG_MSG_LEN bytes, so the list goes
  // out in numbered parts (the "[part i/n]" form); concatenating parts 1..n of one model recovers it.
  if (DSP_DIAG_ENABLED(COMPILE)) {
    std::vector<std::shared_ptr<ov::Node>> named;
    collectModelIdentityOps(model, named);
    std::string names;
    for (const std::shared_ptr<ov::Node>& op : named) names += (names.empty() ? "" : ",") + op->get_friendly_name();
    const char* label = modelLabel != nullptr ? modelLabel : "model";
    constexpr size_t kPart = 384;
    const size_t parts = names.empty() ? 1 : (names.size() + kPart - 1) / kPart;
    for (size_t part = 0; part < parts; ++part) {
      const std::string piece = names.substr(part * kPart, kPart);
      DSP_DIAG(COMPILE, "OPENVINO_MODEL_NODE_NAMES model=%s nodes=%zu [part %zu/%zu]: %s", label, named.size(),
               part + 1, parts, piece.c_str());
    }
  }
  requireNoStorageExactSelect(model, modelLabel != nullptr ? modelLabel : "model");
  OpenVinoCompileConfig config = openVinoCompileConfig(precision);
  if (isLightweightSingleThreadOvModel(model, config.numThreads)) {
    config.numThreads = 1;
  }
  ov::AnyMap options = openVinoCompileOptions(config);
  const std::string configFp = openVinoCompileFingerprint(config);
  // The configuration is part of the model's identity (ADR-0115 OpenVINO section): the plugin keys none of a
  // compile's options, so it is stamped into rt_info, which forEachModelIdentityPart reads. Stamped before the key.
  model->get_results().front()->get_rt_info()["dl4j_ov_compile_config"] = configFp;
  const std::string key = modelArtifactKey(model, precision);
  const std::string modelName = modelLabel != nullptr ? modelLabel : "model";
  const bool enableNodeProfiling =
      DSP_DIAG_ENABLED(TIMING) && DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL && modelName == "island";
  if (enableNodeProfiling) {
    options[ov::enable_profiling.name()] = true;
  }
  dumpOpenVinoModelForDiagnostics(model, modelName, key, precision);

  // The cache tier lives under the DSP persistent root, which the request names when it carries one (as NNAPI's
  // driver cache does). A root another plan already sealed is not this plan's: nothing is persisted then.
  bool cacheRootUsable = true;
  if (!cacheRoot.empty() && !ReplayCacheManager::getInstance().configureCacheRoot(cacheRoot)) {
    cacheRootUsable = false;
    DSP_DIAG(COMPILE, "OPENVINO_MODEL_ARTIFACT cache root %s refused (the process root is already %s); "
             "compiled models of this plan are not persisted",
             cacheRoot.c_str(), ReplayCacheManager::getInstance().getCacheDir().c_str());
  }
  KernelArtifactLayout layout = openVinoModelArtifactLayout(compilerAbi());
  if (!cacheRootUsable) layout.cacheDir.clear();
  const std::string& bundleDir = policy.runtimeArtifactDirectory;
  const std::string& exportDir = policy.artifactOutputDirectory;

  auto importBlob = [&](const std::string& blob) {
    std::istringstream in(blob);
    return core_.import_model(in, "CPU", options);
  };
  const KernelArtifactFieldList fields = modelArtifactFields(modelName, precision, cpuDeviceFullName_, configFp);

  ModelSource from = ModelSource::COMPILED;
  std::string blob;
  std::optional<ov::CompiledModel> compiled;
  // Probe calls only verify whether this exact keyed model compiles under `options` and immediately
  // discard the returned ov::CompiledModel. Once KernelArtifactStore::loadFromDirectory validates
  // the ABI/ISA/config-keyed cached or bundled artifact, calling core_.import_model() to deserialize
  // and re-JIT a model that is never executed wastes ~20-60 ms per probe (~2+ s on Vision Frame 0).
  const bool isProbeOnly = (modelName == "probe" || modelName == "probe-bisect");
  bool probeVerified = false;
  if (!key.empty() && !enableNodeProfiling) {
    KernelArtifactFields found;
    if (!bundleDir.empty() &&
        KernelArtifactStore::loadFromDirectory(layout, bundleDir, key, KernelArtifactGate::CACHED, blob, found)) {
      if (isProbeOnly && !blob.empty()) {
        probeVerified = true;
        from = ModelSource::BUNDLE;
      } else {
        try {
          compiled = importBlob(blob);
          from = ModelSource::BUNDLE;
        } catch (const std::exception& e) {
          // A bundle is immutable: never evicted here. The compiled-model tier is tried next; past it the
          // compilation policy decides whether compile_model may run (below).
          DSP_DIAG(COMPILE, "OPENVINO_MODEL_ARTIFACT bundle entry %s in %s refused by import_model (%s)",
                   key.c_str(), bundleDir.c_str(), e.what());
          blob.clear();
        }
      }
    }
    if (!compiled && !probeVerified && !layout.cacheDir.empty() &&
        KernelArtifactStore::loadFromDirectory(layout, layout.cacheDir, key, KernelArtifactGate::CACHED, blob,
                                               found)) {
      if (isProbeOnly && !blob.empty()) {
        probeVerified = true;
        from = ModelSource::CACHE;
      } else {
        try {
          compiled = importBlob(blob);
          from = ModelSource::CACHE;
        } catch (const std::exception& e) {
          // Passed every store gate but the plugin will not load it (another plugin revision under one build
          // number, a truncated export): drop it so the next process does not retry it, and recompile once.
          DSP_DIAG(COMPILE, "OPENVINO_MODEL_ARTIFACT cache entry %s refused by import_model (%s); evicted, compiling",
                   key.c_str(), e.what());
          KernelArtifactStore::evict(layout, key);
          blob.clear();
        }
      }
    }
  }
  // Bundle-only (GraphCompilationPolicy::requiresPrecompiledArtifact): no code generation at run time, the
  // contract every compiler lane keeps (Triton's compileFresh, NVRTC, Vulkan's pipeline cache). A model
  // neither the bundle nor the compiled-model tier serves is a missing artifact, never a compile_model.
  if (!compiled && !probeVerified && policy.requiresPrecompiledArtifact()) {
    throw MissingArtifact(
        "OpenVinoGraphBackend: runtime compilation is forbidden (bundle-only policy) and no bundle or "
        "compiled-model tier artifact " +
        (key.empty() ? std::string("(the model has no persistent key)") : key) + " is servable" +
        (bundleDir.empty() ? std::string(" (the policy names no bundle directory)") : " from " + bundleDir) +
        " (" + modelName + " model)");
  }
  if (!compiled && !probeVerified) {
    compiled = core_.compile_model(model, "CPU", options);
    if (!key.empty() && !enableNodeProfiling) {
      try {
        std::ostringstream out;
        compiled->export_model(out);
        blob = out.str();
      } catch (const std::exception& e) {
        blob.clear();
        DSP_DIAG(COMPILE, "OPENVINO_MODEL_ARTIFACT export_model failed for %s (%s); not stored", key.c_str(),
                 e.what());
      }
      if (!blob.empty() && !layout.cacheDir.empty())
        KernelArtifactStore::store(layout, key, blob.data(), blob.size(), fields);
    }
  }
  // Offline bundle generation publishes the exact blob behind the returned model, whichever source served it.
  if (!exportDir.empty()) {
    if (key.empty() || blob.empty())
      OPENVINO_THROW("OpenVinoGraphBackend: bundle export to ", exportDir, " needs a keyed, exportable model (",
                     key.empty() ? "the model does not serialize or the CPU identity is unknown"
                                 : "export_model produced no blob",
                     ")");
    if (!KernelArtifactStore::storeToDirectory(layout, exportDir, key, blob.data(), blob.size(), fields,
                                               layout.loweringAbi))
      OPENVINO_THROW("OpenVinoGraphBackend: bundle export of compiled model ", key, " to ", exportDir, " failed");
  }
  DSP_DIAG(COMPILE, "OPENVINO_MODEL_ARTIFACT source=%s key=%s model=%s bytes=%zu cacheDir=%s",
           modelSourceName(from), key.empty() ? "<none>" : key.c_str(), modelName.c_str(), blob.size(),
           layout.cacheDir.empty() ? "<none>" : layout.cacheDir.c_str());
  if (source != nullptr) *source = from;
  if (artifactKey != nullptr) *artifactKey = key;
  return compiled ? *compiled : ov::CompiledModel{};
}

std::string OpenVinoGraphBackend::compileConfigFingerprint(const ov::element::Type& precision) {
  const OpenVinoCompileConfig config = openVinoCompileConfig(precision);
  struct CachedFingerprint {
    int numThreads = -1;
    ov::element::Type precision;
    std::string text;
  };
  thread_local std::array<CachedFingerprint, 4> tlFpCache;
  for (const auto& entry : tlFpCache) {
    if (entry.numThreads == config.numThreads && entry.precision == config.precision && !entry.text.empty()) {
      return entry.text;
    }
  }
  std::string text = openVinoCompileFingerprint(config);
  thread_local size_t tlFpNext = 0;
  tlFpCache[tlFpNext & 3u] = CachedFingerprint{config.numThreads, config.precision, text};
  ++tlFpNext;
  return text;
}

// f16 parameters: without a native FP16 ISA the island reads them as f32 and
// runIsland converts on the host; with it, the plugin converts under the pinned
// f32 inference precision. The conversion is exact either way. A central
// dispatch reads the f32 Parameter as the HALF operand it is
// (emitOpenVinoDispatch presents it as f16 again, exactly), so a program that
// forwards stored values hands on HALF, not f32. A BAND_MASK storage-data
// source keeps its stored element type: emitOpenVinoBandMask reads its bytes.
ov::element::Type OpenVinoGraphBackend::islandParameterElementOf(const ov::element::Type& dtype, bool storageData) {
  if (!kCpuHasNativeFp16 && dtype == ov::element::f16 && !storageData) return ov::element::f32;
  return dtype;
}

// oneDNN's missing f64/i64/u64 descriptor (buildIsland's band-wide storage
// disguise) is a compute-kernel limitation, not a reason for ConvertPrecision
// to touch a boundary tensor's declared element type: this backend's compute
// path already converts explicitly where it needs f32 (OpenVinoKernelExprLane.cpp's
// realOf/narrowRealDeviceNan), and a data-movement-only Parameter
// (reshape/concat/cast with no arithmetic in its island) has no such explicit
// conversion to rely on. Without this mark, the global inference_precision(f32)
// property set on this backend's ov::Core silently downcasts the Parameter's
// bits during compile_model(), which a StorageBitcast's StorageExact mark alone
// cannot undo once the Parameter itself has already been retyped. The same rule
// covers f16/bf16, not only the three widths oneDNN rejects outright: on
// hardware with a native FP16 ISA (kCpuHasNativeFp16), the f32 promotion in
// islandParameterElementOf never fires, so an f16 Parameter stays f16 here too,
// and bf16 has no promotion at all -- either one left unmarked is exactly the
// mismatched-sibling hazard markStorageExactIfNarrow (OpenVinoKernelExprLane.cpp)
// guards every other f16/bf16 join in this backend against.
std::shared_ptr<ov::op::v0::Parameter> OpenVinoGraphBackend::islandParameter(const ov::element::Type& element,
                                                                             const ov::PartialShape& shape) {
  auto parameter = std::make_shared<ov::op::v0::Parameter>(element, shape);
  if (element == ov::element::f16 || element == ov::element::bf16 || element == ov::element::f64 ||
      element == ov::element::i64 || element == ov::element::u64) {
    parameter->get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
  }
  return parameter;
}

// ─── Availability ───────────────────────────────────────────────────────────

bool OpenVinoGraphBackend::isAvailable() const {
  if (deviceEnumerationFailed_) {
    safeSetErrorContext(1, "OpenVinoGraphBackend: failed to enumerate available devices");
    return false;
  }
  return cpuDeviceAvailable_;
}

bool OpenVinoGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  if (!request.runtimeCompilationAllowed && request.runtimeArtifactDirectory.empty()) {
    return false;
  }
  return request.executionMode == GraphExecutionMode::GEM_OPENVINO ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int OpenVinoGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_OPENVINO ? 1000 : 600;
}

// ─── Data type mapping ──────────────────────────────────────────────────────

// The one ElementKind -> ov::element::Type table for the whole OpenVINO
// vendor (ADR-0154; kernelspec::openVinoStorageElements(), kernelspec/
// OpenVinoElements.h) -- shared with OpenVinoKernelExprLane.cpp's
// resultDtype / integerType / storageOf, so this backend no longer carries
// its own copy of the thirteen-entry correspondence.
ov::element::Type OpenVinoGraphBackend::mapDataType(DataType dt) {
  ov::element::Type out;
  if (kernelspec::openVinoStorageElements().find(dt, out)) return out;
  const std::string message = "OpenVINO has no element type for " + DataTypeUtils::asString(dt);
  THROW_EXCEPTION(message.c_str());
  return {};
}

// ─── Op mappability check ───────────────────────────────────────────────────

bool OpenVinoGraphBackend::isOpenVinoMappable(const NativeSlot& slot, const kernelspec::RowDispatch& dispatch) {
  const std::string reason = openVinoMappingRejection(slot, dispatch);
  if (reason.empty()) return true;
  DSP_DIAG(BACKEND, "OpenVinoGraphBackend: op '%s' is a segment boundary: %s",
           slot.ident.opName.c_str(), reason.c_str());
  return false;
}

std::string OpenVinoGraphBackend::openVinoMappingRejection(const NativeSlot& /*slot*/,
                                                            const kernelspec::RowDispatch& dispatch) {
  // ADR-0141 / ADR-0184: every operand is an edge of the one ov::Model, so
  // the lane's operand storage and compute types gate the slot. The lane
  // answers them (its table's holds* declarations, its bindTypes, both inside
  // the central admission below); this backend keeps no dtype list of its own.
  // Every family -- elementwise MAP bodies and index reads (the shared
  // planKernelExprMap program), layout, fills, casts, constant generation,
  // compaction, windows, contractions, reductions, normalizations, band
  // masks, attention -- is admitted by the central dispatcher alone
  // (RowDispatch.h Sec.4 admitDispatch over this lane's registered
  // expression/tensor tables and ProgramApiMappings) and produced by
  // emitOpenVinoDispatch. No backend family list re-admits a row the
  // dispatcher declined; such a row is a segment boundary and runs natively.
  // A program the dispatcher declines (rope and recurrent scans included)
  // has no backend-local exception: compileSegment runs it as a NativeRange
  // inside a segment that holds it.
  // ADR-0145 checkIndices: the host-side value guard runs centrally on every
  // execution and replay (NativeDynamicShapePlan_segments.cpp's
  // checkExternalInputRuntimeGuardsForReplay, called from
  // executeSegmentWithGraphBackend before backend->executeSegment() for every
  // backend with no capture/replay lane of its own, OpenVINO included).
  // DEVICE_PRODUCED admission is declined centrally too (dispatchSlot's
  // describeSlot -> inPlanCheckOperandRejection). Neither needs a backend-local
  // re-check here.
  // A program the central dispatch admits is compiled in the island. Admission
  // bound every stage's own types (admitSlot), and a stage that only moves
  // stored values binds storage-only: kv_cache_update, kv_scatter and
  // scatter_update hold DOUBLE and compute nothing in it, so a row-level
  // compute type is no gate of its own here.
  const kernelspec::RouteVerdict centralRejection = openVinoDispatchRejection(dispatch);
  if (centralRejection.empty()) return "";
  return "central dispatch declined it: " + centralRejection.text();
}

// ─── computeIslandTopologyKey ───────────────────────────────────────────────
// Produces a slot-index-agnostic hash from canonical operation identity,
// normalized dataflow, exact tensor layouts, frozen arguments, and visible
// outputs. Segments from different transformer layers share a CompiledModel
// only when their complete lowering contract is identical.

std::string OpenVinoGraphBackend::computeIslandTopologyKey(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    const std::vector<int>& inputSourceMap,
    const std::vector<bool>& inputIsBandBound,
    const std::unordered_map<int, std::vector<int>>& slotControlInputs,
    const std::vector<int>& outputSourceMap,
    const std::vector<kernelspec::RowDispatch>& emitted, uint64_t& topologyHash) {

  std::string key;
  uint64_t h = 0xcbf29ce484222325ULL;
  auto mix = [&](uint64_t v) {
    key.append(reinterpret_cast<const char*>(&v), sizeof(v));
    h ^= v;
    h *= 0x100000001b3ULL;
  };
  const auto text = [&](const std::string& value) {
    mix(value.size());
    for (unsigned char c : value) mix(c);
  };
  text(SD_OPENVINO_COMPILER_PATCH_ID);
  text(openVinoCpuDeviceProfile_.profileKey());
  // Program-body axis: a floating SUM lowered in native order bakes native's
  // threadRange chunk partition, numberOfThreads(nativeCpuReduceThreadCap(),
  // count), into the ov::Model (KernelLaneTables.h:nativeCpuReduceOrder's own
  // cache-key rule). The count is already in the hashed shapes, so the cap
  // completes the key.
  mix(static_cast<uint64_t>(kernelspec::nativeCpuReduceThreadCap()));
  // OpenVINO compile axis: the configuration compileIslandModel compiles this
  // island under (thread count, precision, scheduling hints), so a shared
  // in-process artifact is never reused under another configuration.
  text(compileConfigFingerprint(islandPrecision(emitted)));

  int numSlots = endSlot - startSlot + 1;
  mix(static_cast<uint64_t>(numSlots));

  // Normalize absolute output-slot and external/boundary source indices so
  // equivalent transformer layers still share despite different slot numbers.
  std::unordered_map<int, uint64_t> internalOutputIdentity;
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
      const int outputSlot = slots[s].wiring.outputSlotIndices[output];
      internalOutputIdentity[outputSlot] =
          (static_cast<uint64_t>(s - startSlot) << 32) |
          static_cast<uint32_t>(output);
    }
  }
  // A source read in its storage and as a guard-normalized INT32 control has one
  // Parameter of each kind; a slot's input names the kind it reads.
  std::unordered_map<int, size_t> parameterIdentity;
  std::unordered_map<int, size_t> controlIdentity;
  for (size_t parameter = 0; parameter < inputSourceMap.size(); ++parameter) {
    const bool control = parameter < inputIsBandBound.size() && inputIsBandBound[parameter];
    (control ? controlIdentity : parameterIdentity).emplace(inputSourceMap[parameter], parameter);
  }

  // buildIsland types an unbound source from its producer's cached inferred
  // shape, so that shape distinguishes otherwise-identical topologies. Build
  // the producer map lazily: on live decoded/prefilled plans every boundary
  // array is non-null and the map is never consulted.
  std::unordered_map<int, std::pair<int, int>> preIslandProducers;
  bool preIslandProducersBuilt = false;
  auto findPreIslandProducer = [&](int srcIdx) -> const std::pair<int, int>* {
    if (!preIslandProducersBuilt) {
      preIslandProducers = mapOutputProducers(slots, startSlot - 1);
      preIslandProducersBuilt = true;
    }
    const auto it = preIslandProducers.find(srcIdx);
    return it != preIslandProducers.end() ? &it->second : nullptr;
  };
  auto mixCachedDescriptor = [&](int producerSlot, int ordinal) {
    const auto& cached = slots[producerSlot].shapeCache.cachedOutputShapes;
    if (ordinal >= static_cast<int>(cached.size()) || cached[ordinal] == nullptr) {
      mix(0);
      return;
    }
    const LongType* shapeInfo = cached[ordinal];
    mix(2);
    mix(static_cast<uint64_t>(ArrayOptions::dataType(shapeInfo)));
    const int rank = shape::rank(shapeInfo);
    mix(static_cast<uint64_t>(rank));
    mix(static_cast<uint64_t>(shape::order(shapeInfo)));
    for (int dimension = 0; dimension < rank; ++dimension) {
      mix(static_cast<uint64_t>(shape::shapeOf(shapeInfo)[dimension]));
      mix(static_cast<uint64_t>(shape::stride(shapeInfo)[dimension]));
    }
  };
  auto mixArrayDescriptor = [&](NDArray* array) {
    if (array == nullptr) {
      mix(0);
      return;
    }
    mix(1);
    mix(static_cast<uint64_t>(array->dataType()));
    mix(static_cast<uint64_t>(array->rankOf()));
    mix(static_cast<uint64_t>(array->ordering()));
    for (int dimension = 0; dimension < array->rankOf(); ++dimension) {
      mix(static_cast<uint64_t>(array->sizeAt(dimension)));
      mix(static_cast<uint64_t>(array->strideAt(dimension)));
    }
  };

  for (int s = startSlot; s <= endSlot; s++) {
    mix(static_cast<uint64_t>(slots[s].ident.opHash));
    mix(static_cast<uint64_t>(slots[s].legacy.legacyOpType));
    mix(static_cast<uint64_t>(slots[s].legacy.legacyOpNum));

    // Hash number of inputs and outputs
    mix(static_cast<uint64_t>(slots[s].wiring.numInputs));
    mix(static_cast<uint64_t>(slots[s].wiring.numOutputs));

    // Hash normalized producer identity and the exact bound layout.
    for (int i = 0; i < slots[s].wiring.numInputs; i++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[i];
      const auto internal = internalOutputIdentity.find(srcIdx);
      if (internal != internalOutputIdentity.end()) {
        mix(0x11);
        mix(internal->second);
      } else {
        const auto controls = slotControlInputs.find(s);
        const bool control = controls != slotControlInputs.end() &&
                             std::find(controls->second.begin(), controls->second.end(), i) != controls->second.end();
        const auto& identities = control ? controlIdentity : parameterIdentity;
        const auto parameter = identities.find(srcIdx);
        mix(control ? 0x23 : 0x22);
        mix(parameter != identities.end()
                ? static_cast<uint64_t>(parameter->second)
                : std::numeric_limits<uint64_t>::max());
      }
      if (slots[s].wiring.inputSourceTypes != nullptr) {
        mix(static_cast<uint64_t>(slots[s].wiring.inputSourceTypes[i]));
      }
      NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (arr == nullptr) {
        const auto* producer = findPreIslandProducer(srcIdx);
        if (producer != nullptr) {
          mixCachedDescriptor(producer->first, producer->second);
        } else {
          mixArrayDescriptor(arr);
        }
      } else {
        mixArrayDescriptor(arr);
      }
    }

    for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
      const int outputSlot = slots[s].wiring.outputSlotIndices[output];
      NDArray* outputArray = outputSlot >= 0 && outputSlot < totalOutputSlots
                                 ? outputSlots[outputSlot]
                                 : nullptr;
      if (outputArray == nullptr) {
        mixCachedDescriptor(s, output);
      } else {
        mixArrayDescriptor(outputArray);
      }
    }

    // ADR-0194: the IArgs' compilation classes, never a runtime value -- the projection the plan's
    // segment key and every binding check apply (kernelspec::slotCompilationIArgs).
    const std::vector<LongType> compilationIArgs = kernelspec::slotCompilationIArgs(
        slots, s, endSlot + 1, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    mix(static_cast<uint64_t>(compilationIArgs.size()));
    for (const LongType value : compilationIArgs) mix(static_cast<uint64_t>(value));
    // ADR-0194 BOUND_WORDS: the tArgs through the same projection (kernelspec::slotCompilationTArgs).
    const std::vector<double> compilationTArgs = kernelspec::slotCompilationTArgs(
        slots, s, endSlot + 1, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    mix(static_cast<uint64_t>(compilationTArgs.size()));
    for (const double value : compilationTArgs) {
      uint64_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      mix(bits);
    }
    mix(static_cast<uint64_t>(slots[s].args.numBArgs));
    for (int a = 0; a < slots[s].args.numBArgs; ++a) {
      mix(slots[s].args.bArgs[a] ? 1 : 0);
    }
    mix(static_cast<uint64_t>(slots[s].args.numDArgs));
    for (int a = 0; a < slots[s].args.numDArgs; ++a) {
      mix(static_cast<uint64_t>(slots[s].args.dArgs[a]));
    }
    mix(static_cast<uint64_t>(slots[s].args.numSArgs));
    for (int a = 0; a < slots[s].args.numSArgs; ++a) text(slots[s].args.sArgs[a]);
  }

  mix(static_cast<uint64_t>(inputSourceMap.size()));
  mix(static_cast<uint64_t>(outputSourceMap.size()));
  for (int outputSlot : outputSourceMap) {
    const auto output = internalOutputIdentity.find(outputSlot);
    mix(output != internalOutputIdentity.end()
            ? output->second
            : std::numeric_limits<uint64_t>::max());
  }

  // A model may be shared only with the exact central observations it
  // realizes. Native aliases / legacy identities are not replaced by a row,
  // and a compute/storage tuple cannot inherit another tuple's evidence.
  const auto operands = [&](const std::vector<kernelspec::SlotOperand>& values) {
    mix(values.size());
    for (const auto& value : values) {
      mix(static_cast<uint64_t>(value.role));
      mix(static_cast<uint64_t>(value.type));
      // A storage view (type=INT16 over a HALF array) builds a different
      // model than the real INT16 operand, so liveType is part of the key.
      mix(static_cast<uint64_t>(value.liveType));
      mix(static_cast<uint64_t>(value.quantFormat));
      mix(static_cast<uint64_t>(value.order));
      mix(value.shape.size());
      for (LongType extent : value.shape) mix(static_cast<uint64_t>(extent));
      mix(value.strides.size());
      for (LongType stride : value.strides) mix(static_cast<uint64_t>(stride));
      mix(value.valuesKnown);
      mix(value.values.size());
      for (double scalar : value.values) {
        uint64_t bits = 0;
        std::memcpy(&bits, &scalar, sizeof(bits));
        mix(bits);
      }
    }
  };
  mix(emitted.size());
  for (const auto& dispatch : emitted) {
    mix(static_cast<uint64_t>(dispatch.slot.opHash));
    mix(static_cast<uint64_t>(dispatch.slot.legacyFamily));
    mix(static_cast<uint64_t>(dispatch.slot.legacyOpNum));
    mix(static_cast<uint64_t>(dispatch.kind));
    mix(static_cast<uint64_t>(dispatch.compute));
    mix(static_cast<uint64_t>(dispatch.storage));
    text(dispatch.row == nullptr ? "" : dispatch.row->name);
    text(dispatch.programSpec == nullptr ? "" : dispatch.programSpec->name);
    operands(dispatch.slot.inputs);
    operands(dispatch.slot.outputs);
  }
  topologyHash = h;
  return key;
}

// ─── logOpenVinoRuntimeModel ────────────────────────────────────────────────
// Reusable BACKEND diagnostic: walks a freshly compiled model's executable
// graph (compiledModel.get_runtime_model()) and emits one DSP_DIAG BACKEND
// event per node actually scheduled by the plugin -- friendly name, layerType,
// runtimePrecision and the originalLayersNames rt_info (the comma-separated
// list of IR layers the plugin fused/merged into that one executable
// primitive). This is the only way to see, from outside the plugin, whether
// a MatMul epilogue's Multiply/Add pair survived as separate nodes or was
// folded into a combined primitive (EltwiseMulAdd, FullyConnected-with-bias,
// etc.) by the plugin's own graph_optimizer passes. Entirely gated behind
// DSP_DIAG_ENABLED so it costs nothing -- no get_runtime_model() call, no
// node walk, no string formatting -- when BACKEND diagnostics are off.
static void logOpenVinoRuntimeModel(const ov::CompiledModel& compiledModel, int startSlot, int endSlot) {
  if (!DSP_DIAG_ENABLED(BACKEND)) return;
  try {
    const std::shared_ptr<const ov::Model> runtimeModel = compiledModel.get_runtime_model();
    if (!runtimeModel) {
      DSP_DIAG(BACKEND, "OpenVINO: island [%d-%d] runtime model unavailable", startSlot, endSlot);
      return;
    }
    for (const auto& node : runtimeModel->get_ordered_ops()) {
      const auto& rtInfo = node->get_rt_info();
      std::string layerType;
      std::string runtimePrecision;
      std::string originalNames;
      // ov::exec_model_info:: constants live in a dev_api-only OpenVINO header that is
      // not installed on this build's public SDK include path (confirmed absent from
      // libnd4j/blasbuild/cpu/openvino_install). Use the literal rt_info key strings
      // instead -- these are stable, publicly-documented keys written by the CPU
      // plugin's graph_dumper.cpp (ORIGINAL_NAMES="originalLayersNames",
      // LAYER_TYPE="layerType", RUNTIME_PRECISION="runtimePrecision").
      auto itType = rtInfo.find("layerType");
      if (itType != rtInfo.end()) layerType = itType->second.as<std::string>();
      auto itPrecision = rtInfo.find("runtimePrecision");
      if (itPrecision != rtInfo.end()) runtimePrecision = itPrecision->second.as<std::string>();
      auto itOriginal = rtInfo.find("originalLayersNames");
      if (itOriginal != rtInfo.end()) originalNames = itOriginal->second.as<std::string>();
      DSP_DIAG(BACKEND,
               "OpenVINO: island [%d-%d] runtime node name=%s layerType=%s runtimePrecision=%s "
               "originalLayers=%s",
               startSlot, endSlot, node->get_friendly_name().c_str(), layerType.c_str(),
               runtimePrecision.c_str(), originalNames.c_str());
    }
  } catch (const std::exception& e) {
    DSP_DIAG(BACKEND, "OpenVINO: island [%d-%d] runtime model dump failed: %s", startSlot, endSlot, e.what());
  }
}

// For each compiled output, the compiled input whose memory the CPU plugin
// gives it (-1: the plugin computes it): a runtime-model Result fed by a
// Parameter directly or only through the plugin's in-place Reshape nodes.
// The plugin fixes that association on the first infer() and does not
// re-derive it from later set_input_tensor() rebinds, so neither
// get_output_tensor() nor get_input_tensor() reads such an output correctly on
// every call; runIsland copies it from the array bound to that input instead.
// Throws when the runtime model's parameters cannot be matched to the
// compiled inputs -- buildIsland then refuses the island.
static std::vector<int> ovPassThroughOutputInputs(const ov::CompiledModel& compiledModel,
                                                  const std::shared_ptr<const ov::Model>& runtimeModel) {
  std::vector<int> aliases(compiledModel.outputs().size(), -1);
  if (!runtimeModel) throw std::runtime_error("OpenVINO compiled model has no runtime model");
  const auto& parameters = runtimeModel->get_parameters();
  const auto& results = runtimeModel->get_results();
  if (parameters.size() != compiledModel.inputs().size() || results.size() != aliases.size())
    throw std::runtime_error("OpenVINO runtime model has " + std::to_string(parameters.size()) + " parameters and " +
                             std::to_string(results.size()) + " results for " +
                             std::to_string(compiledModel.inputs().size()) + " inputs and " +
                             std::to_string(aliases.size()) + " outputs");
  const auto layerTypeOf = [](const std::shared_ptr<ov::Node>& node) -> std::string {
    const auto& rtInfo = node->get_rt_info();
    const auto found = rtInfo.find("layerType");
    return found == rtInfo.end() ? std::string() : found->second.as<std::string>();
  };
  for (size_t o = 0; o < results.size(); ++o) {
    std::shared_ptr<ov::Node> producer = results[o]->input_value(0).get_node_shared_ptr();
    while (producer && !ov::is_type<ov::op::v0::Parameter>(producer) && layerTypeOf(producer) == "Reshape" &&
           producer->get_input_size() >= 1)
      producer = producer->input_value(0).get_node_shared_ptr();
    const auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(producer);
    if (!parameter) {
      // OpenVINO's CPU plugin may return an internally allocated or input-aliased
      // tensor (rather than writing into a pre-bound user buffer) for a dynamic-
      // shaped output port (e.g. Broadcast/Pad/8-byte Concat over a dynamic input)
      // or a Concat node whose other inputs are 0-element tensors at runtime.
      // Mark such outputs with -2 so runIsland copies from the returned tensor
      // when outTensorDataPtrs[i] != arr->buffer(), while keeping strict zero-copy
      // checks on static non-Concat computed outputs (-1).
      if (!compiledModel.output(static_cast<int>(o)).get_partial_shape().is_static() ||
          (producer && layerTypeOf(producer) == "Concat")) {
        aliases[o] = -2;
      }
      continue;
    }
    const int64_t index = runtimeModel->get_parameter_index(parameter);
    if (index < 0 || static_cast<size_t>(index) >= parameters.size())
      throw std::runtime_error("OpenVINO runtime model Result " + std::to_string(o) +
                               " reads a Parameter outside the runtime model");
    aliases[o] = static_cast<int>(index);
  }
  return aliases;
}

// For each compiled output that the plugin computes (passThrough[o] < 0), the
// first earlier computed output whose runtime-model Result reads the same edge,
// directly or only through the plugin's in-place Reshape nodes (-1: none). The
// CPU plugin gives one edge one memory, so it can honour only one user tensor
// for all the Results on that edge; the others are left on other storage.
// runIsland binds the first and copies the rest from its tensor.
static std::vector<int> ovSharedEdgeOutputs(const ov::CompiledModel& compiledModel,
                                            const std::shared_ptr<const ov::Model>& runtimeModel,
                                            const std::vector<int>& passThrough) {
  std::vector<int> shares(compiledModel.outputs().size(), -1);
  if (!runtimeModel) throw std::runtime_error("OpenVINO compiled model has no runtime model");
  const auto& results = runtimeModel->get_results();
  if (results.size() != shares.size() || passThrough.size() != shares.size())
    throw std::runtime_error("OpenVINO runtime model has " + std::to_string(results.size()) + " results for " +
                             std::to_string(shares.size()) + " outputs");
  const auto layerTypeOf = [](const std::shared_ptr<ov::Node>& node) -> std::string {
    const auto& rtInfo = node->get_rt_info();
    const auto found = rtInfo.find("layerType");
    return found == rtInfo.end() ? std::string() : found->second.as<std::string>();
  };
  std::vector<ov::Output<ov::Node>> edges(results.size());
  for (size_t o = 0; o < results.size(); ++o) {
    ov::Output<ov::Node> edge = results[o]->input_value(0);
    while (!ov::is_type<ov::op::v0::Parameter>(edge.get_node_shared_ptr()) &&
           layerTypeOf(edge.get_node_shared_ptr()) == "Reshape" && edge.get_node()->get_input_size() >= 1)
      edge = edge.get_node()->input_value(0);
    edges[o] = edge;
    if (passThrough[o] >= 0) continue;
    for (size_t p = 0; p < o; ++p) {
      if (passThrough[p] < 0 && shares[p] < 0 && edges[p] == edge) {
        shares[o] = static_cast<int>(p);
        break;
      }
    }
  }
  return shares;
}

// Resolves a concat slot's axis exactly as concat.cpp does: INT_ARG(0)
// normally, or the live value of the last (isAxisInLastArr) input at
// compile time -- that input is a tensor operand to concat but a build-time
// attribute to OV's Concat, so it must be read from the slot's actual bound
// NDArray (an external/constant binding or an already-materialized producer
// output), never from a runtime OV node. Not rank-normalized here; callers
// normalize against whichever data-input rank they have in hand. Extracted
// as a free function (ADR-0141) so ovConcatDynamicDims /
// ovSegmentMayBeDynamic (admission-side) and buildIsland's own dynamic-dims
// pre-scan and concat build branch all resolve the identical axis from the
// identical bound arrays, instead of a second, possibly diverging copy.

// Scans [startSlot, endSlot] for concat ops and collects which (srcIdx, dim)
// pairs buildIsland will mark OV-dynamic -- concat inputs on the concat axis
// may have different sizes (e.g. KV cache [1,3,0,64] vs new token
// [1,3,679,64]), so that axis must stay dynamic or OpenVINO's concat shape
// inference fails. srcIdx -> {-1} means every dim of that source is dynamic
// (negative-axis sentinel, resolved later once rank is known). Extracted as
// a free function (ADR-0141) so admission (ovSegmentMayBeDynamic)
// and buildIsland compute the identical set from the identical bound arrays,
// instead of admission guessing at a second approximation of the same rule.
static std::unordered_map<int, std::unordered_set<int>> ovConcatDynamicDims(
    const kernelspec::DeviceProfile& profile, NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, const GraphBackendRequest* admission = nullptr) {
  std::unordered_map<int, std::unordered_set<int>> dynamicDims;
  for (int s = startSlot; s <= endSlot; s++) {
    const auto* row = kernelspec::metaOpRow(slots[s]);
    if (row != nullptr) {
      // `profile` is this backend's own registered device profile
      // (openVinoCpuDeviceProfile_), the same one buildIsland/compileSegment
      // pass to every other kernelspec::dispatchSlot call in this file --
      // never a default-constructed DeviceProfile{} (ordinal -1, no dtype
      // facts), which would silently answer every capability/dtype question
      // against an unregistered, unrestricted stand-in device. LAYOUT's own
      // contract never gates on device capability, so this never changes the
      // answer for CONCAT specifically. dispatch.kind/dispatch.layout.expansion,
      // never row->layoutExpansion, decides whether this slot is CONCAT --
      // the same translator every other LAYOUT-family site in this file uses.
      const kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(
          profile, slots, s, endSlot + 1, outputSlots, totalOutputSlots, externalInputs,
          numExternalInputs, admission ? admission->externalInputShapeInfos : nullptr,
          admission ? admission->numExternalInputShapeInfos : 0);
      const kernelspec::LayoutContract& contract = dispatch.layout;
      if (dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
          dispatch.layout.expansion == kernelspec::LayoutExpansion::CONCAT && contract.supported())
        for (int source : contract.dataSrcs) dynamicDims[source].insert(contract.axis);
      // If the layout contract does not resolve here, leave dynamicDims
      // unmarked for this slot's inputs; central admission declines it.
    }
  }
  return dynamicDims;
}

// ADR-0141 admission-side dynamic-operand prediction: the
// post-bind counterpart of buildIsland's own boundary-Parameter dynamism
// decision (ovConcatDynamicDims plus the zero-extent/declared-dynamic rule
// just below), forward-propagated through the segment's own producer chain
// so a slot several ops downstream of a dynamic boundary input (e.g.
// matmul -> mul_scalar -> add, all consuming one dynamic right operand) is
// still flagged, not just the immediate boundary Parameter.
//
// Deliberately coarse (one bool per srcIdx, not per axis) and deliberately
// conservative in both inputs it folds in:
//  1. Zero-extent / declared-dynamic sources: resolveSlotInputShapeInfo's
//     shapeInfo carries a literal non-positive extent (<=0) exactly when
//     buildIsland's own `dimVal <= 0` rule (the same check, the same three
//     sources) would mark that boundary Parameter dynamic -- this is the
//     case a plain SameDiff placeholder's own declared-dynamic axis
//     (shapeInfo's `-1` sentinel) hits before any concrete array is bound
//     for a given replay.
//  2. Concat-axis dynamism, via the shared ovConcatDynamicDims predicate.
// Admission resolves external sources from the request's owned shape records;
// compilation resolves them from bound arrays. Concat wiring and transitive
// propagation are shared, so pre-bind admission does not lose that dynamism.
//
// Build rejects are a subset of admission rejects for this case: buildIsland
// marks a boundary Parameter dynamic using exactly the same two rules over
// exactly the same bound arrays this function reads, and propagates it
// forward through the island's ov::Node graph the same way the forward pass
// below does through slot wiring -- so any operand buildIsland's own
// dynamicDims/dimVal<=0 logic would mark dynamic for a CONTRACT row is
// already in this set by the time ovMatMulNativeReason's operandShape lambda
// consults it, and gets declined here instead of ever reaching buildIsland.
static std::unordered_set<int> ovSegmentMayBeDynamicFromConcatDims(
    NativeSlot* slots, int segStart, int segEnd,
    const std::unordered_map<int, std::unordered_set<int>>& concatDynamicDims,
    const std::unordered_map<int, std::pair<int, int>>* prebuiltProducers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, const GraphBackendRequest* admission = nullptr) {
  std::unordered_set<int> dynamicSrc;
  for (const auto& entry : concatDynamicDims) {
    if (!entry.second.empty()) dynamicSrc.insert(entry.first);
  }

  std::unordered_map<int, std::pair<int, int>> lazyProducers;
  bool lazyProducersBuilt = false;
  auto resolveInputShape = [&](int s, int inp) -> const LongType* {
    const int source = slots[s].wiring.inputSourceIndices[inp];
    if (source < 0) {
      const int index = -(source + 1);
      if (externalInputs != nullptr && index < numExternalInputs && externalInputs[index] != nullptr) {
        return externalInputs[index]->shapeInfo();
      }
      if (admission == nullptr || admission->externalInputShapeInfos == nullptr ||
          index >= admission->numExternalInputShapeInfos) {
        return nullptr;
      }
      return admission->externalInputShapeInfos[index];
    }
    if (outputSlots != nullptr && source < totalOutputSlots && outputSlots[source] != nullptr) {
      return outputSlots[source]->shapeInfo();
    }
    const std::unordered_map<int, std::pair<int, int>>* prodMap = prebuiltProducers;
    if (prodMap == nullptr) {
      if (!lazyProducersBuilt) {
        lazyProducers = mapOutputProducers(slots, segEnd);
        lazyProducersBuilt = true;
      }
      prodMap = &lazyProducers;
    }
    const auto producer = prodMap->find(source);
    if (producer == prodMap->end()) return nullptr;
    const auto& cached = slots[producer->second.first].shapeCache.cachedOutputShapes;
    const int ordinal = producer->second.second;
    return ordinal < static_cast<int>(cached.size()) ? cached[ordinal] : nullptr;
  };

  for (int s = segStart; s <= segEnd; ++s) {
    for (int inp = 0; inp < slots[s].wiring.numInputs; ++inp) {
      const int srcIdx = slots[s].wiring.inputSourceIndices[inp];
      if (dynamicSrc.count(srcIdx)) continue;
      const LongType* shapeInfo = resolveInputShape(s, inp);
      if (shapeInfo == nullptr) continue;
      const int rank = shape::rank(shapeInfo);
      const LongType* dims = shape::shapeOf(shapeInfo);
      for (int d = 0; d < rank; ++d) {
        if (dims[d] <= 0) {
          dynamicSrc.insert(srcIdx);
          break;
        }
      }
    }
  }

  // Forward + sideways pass to a fixed point (ADR-0141):
  // once any input source of a slot is dynamic, every output that slot
  // produces is dynamic too, the same way OV's own shape inference
  // propagates a dynamic input forward through whatever op consumes it once
  // the island is actually built. The sideways half covers a case the
  // forward-only pass missed: for a per-element (broadcast) op --
  // isPerElementCategory, numpy/KernelOperandAlignment::TRAILING, the one
  // row-derived vocabulary every emitter already shares -- a dynamic
  // operand also pins every OTHER operand of that SAME op dynamic, because
  // broadcast equality requires them to match at replay. Without this, a
  // boundary source numpy-broadcast-tied to a concat-grown operand (e.g. an
  // attention mask tied to the same KV axis as a concat-grown K/V) stays
  // static here while OpenVINO's own Add/Multiply shape inference actually
  // narrows the dynamic side down to that static value once buildIsland
  // builds the real node -- so a later slot whose emission builds from this
  // call's concrete extents (e.g. softmax(Q.K^T) x V) sees one operand
  // pinned to this call's concrete extent and the other genuinely dynamic
  // from the SAME real KV axis, and the extent its emission froze for the
  // dynamic side then collides with the live one at replay. Fixed-pointed because
  // dynamism may chain through more than one per-element op (e.g.
  // mul_scalar -> add). buildIsland folds this function's result into its
  // own dynamicDims (ADR-0141) for every boundary source
  // ovConcatDynamicDims did not already track per-axis, so the Parameter it
  // actually builds agrees with what this predicate declines/admits.
  if (!dynamicSrc.empty()) {
    bool changed = true;
    while (changed) {
      changed = false;
      for (int s = segStart; s <= segEnd; ++s) {
        bool anyDynamicInput = false;
        for (int inp = 0; inp < slots[s].wiring.numInputs && !anyDynamicInput; ++inp) {
          if (dynamicSrc.count(slots[s].wiring.inputSourceIndices[inp])) anyDynamicInput = true;
        }
        if (!anyDynamicInput) continue;
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
          if (dynamicSrc.insert(slots[s].wiring.outputSlotIndices[o]).second) changed = true;
        }
        if (slots[s].wiring.numInputs >= 2 &&
            kernelspec::isPerElementCategory(kernelspec::metaCategory(slots[s]))) {
          for (int inp = 0; inp < slots[s].wiring.numInputs; ++inp) {
            if (dynamicSrc.insert(slots[s].wiring.inputSourceIndices[inp]).second) changed = true;
          }
        }
      }
    }
  }
  return dynamicSrc;
}

static std::unordered_set<int> ovSegmentMayBeDynamic(
    const kernelspec::DeviceProfile& profile, NativeSlot* slots, int segStart, int segEnd,
    const std::unordered_map<int, std::pair<int, int>>& producers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, const GraphBackendRequest* admission = nullptr) {
  const auto concatDynamicDims =
      ovConcatDynamicDims(profile, slots, segStart, segEnd, externalInputs, numExternalInputs, outputSlots,
                          totalOutputSlots, admission);
  return ovSegmentMayBeDynamicFromConcatDims(slots, segStart, segEnd, concatDynamicDims, &producers, externalInputs,
                                             numExternalInputs, outputSlots, totalOutputSlots, admission);
}

// canResolveSlot / slotRejection / canResolveSegment / canFuseSegment /
// segmentRejection are NOT overridden any more: GraphBackend's own defaults
// (GraphBackend.h) answer every one of them from the central dispatcher
// (kernelspec::kernelLaneSlotRejection / kernelLaneSegmentRejection,
// RowDispatch.h) through kernelLaneEngine() + slotDeviceProfile() below --
// ADR-0137 addendum / ADR-0141. This backend owns lowering (its
// KernelLane tables), never per-op or per-segment admission.

const char* OpenVinoGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineOpenVino; }

// D3 (ADR-0141 audit propagation): DspDiagEvent::message is a fixed
// DSP_DIAG_MSG_LEN(=512)-byte slot (DspDiagnostics.h) -- a single DSP_DIAG
// call with "%s" of a full ov::Exception::what() silently truncates past
// that length. This never shortens the real declineReason/audit.reason
// std::string, which carries the exception text through compilationAudit
// to GraphBackendResolver::compilationFailureMessage uncapped (that is a
// plain std::string concatenation, not printf-formatted); it only shortens
// what a human reading the DSP_DIAG ring/JSON report sees. Mirrors the
// chunking already established for the same fixed-size-buffer constraint in
// NativeDynamicShapePlan_cudagraph.cu's BUF_FP ring report: split into
// multiple part=N DSP_DIAG lines instead of growing the shared buffer (that
// struct is embedded in every ring slot, so growing it inflates every
// category's memory footprint for one caller's long text).
static void dspDiagLogFullText(const char* context, int startSlot, int endSlot, const std::string& text) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  if (text.empty()) {
    DSP_DIAG(COMPILE, "OpenVINO: %s island[%d-%d]: (empty exception text)", context, startSlot, endSlot);
    return;
  }
  // Leaves headroom inside DSP_DIAG_MSG_LEN for the "OpenVINO: %s island[%d-%d] part=%d: "
  // prefix plus the vsnprintf NUL terminator.
  constexpr size_t kChunk = 400;
  int part = 0;
  for (size_t off = 0; off < text.size(); off += kChunk) {
    const size_t len = std::min(kChunk, text.size() - off);
    DSP_DIAG(COMPILE, "OpenVINO: %s island[%d-%d] part=%d: %.*s", context, startSlot, endSlot, part,
             static_cast<int>(len), text.c_str() + off);
    ++part;
  }
}

// Thread-local handoff of compileSegmentWith's already-computed per-slot
// RowDispatch table into buildIsland so buildIsland never re-runs
// kernelspec::dispatchSlot across [startSlot..endSlot] on cache hits or builds.
static thread_local const std::unordered_map<int, kernelspec::RowDispatch>* tlPrecomputedIslandDispatch = nullptr;

struct ScopedPrecomputedIslandDispatch {
  const std::unordered_map<int, kernelspec::RowDispatch>* prev;
  explicit ScopedPrecomputedIslandDispatch(const std::unordered_map<int, kernelspec::RowDispatch>* table)
      : prev(tlPrecomputedIslandDispatch) {
    tlPrecomputedIslandDispatch = table;
  }
  ~ScopedPrecomputedIslandDispatch() { tlPrecomputedIslandDispatch = prev; }
};

// ─── buildIsland ────────────────────────────────────────────────────────────
// Builds an OV model from a contiguous range of OV-compilable slots.

OpenVinoGraphBackend::OvIsland OpenVinoGraphBackend::buildIsland(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int totalSlots,
    const int* requestedOutputSlotIndices,
    int numRequestedOutputs,
    const GraphBackendRequest* request) {

  const bool profileOvBuild = DSP_DIAG_ENABLED(TIMING);
  const auto ovBuildT0 = profileOvBuild ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  OvIsland result;
  result.startSlot = startSlot;
  result.endSlot = endSlot;

  // Track tensor nodes by their source index (slot output index or external input)
  // Key: >=0 = outputSlot index, <0 = -(externalInputIndex+1)
  std::unordered_map<int, ov::Output<ov::Node>> tensorMap;

  // Collect which slot outputs are produced within this segment
  std::unordered_set<int> segmentOutputs;
  for (int s = startSlot; s <= endSlot; s++) {
    for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
      segmentOutputs.insert(slots[s].wiring.outputSlotIndices[o]);
    }
  }

  // The central dispatch for every slot in this island, computed exactly
  // once (kernelspec::dispatchSlot, RowDispatch.h Sec.2) and read for every
  // purpose this function needs a row's program/contract for below: the
  // concat dynamic-dims pre-scan immediately after this, and the per-slot
  // ov::op construction further down. Admission's own ovSegmentMayBeDynamic
  // (pre-bind, a different NativeSlot snapshot) still resolves its own copy;
  // this collapses only the double computation that used to happen twice
  // inside one buildIsland call (once here, once again at construction).
  std::unordered_map<int, kernelspec::RowDispatch> ownedSlotDispatch;
  const std::unordered_map<int, kernelspec::RowDispatch>* activeSlotDispatch = tlPrecomputedIslandDispatch;
  if (activeSlotDispatch == nullptr) {
    struct OvShapeMemoGuard {
      explicit OvShapeMemoGuard(const NativeSlot* s) : active_(s != nullptr) {
        if (active_) kernelspec::beginBuildSegmentsShapeMemo(s);
      }
      ~OvShapeMemoGuard() {
        if (active_) kernelspec::endBuildSegmentsShapeMemo();
      }
      bool active_;
    } memoGuard(slots);
    for (int s = startSlot; s <= endSlot; s++) {
      kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(openVinoCpuDeviceProfile_, slots, s, totalSlots,
                                                                  outputSlots, totalOutputSlots, externalInputs,
                                                                  numExternalInputs);
      // The build re-asks admission (isOpenVinoMappable, openVinoDispatchRejection); its emission probe follows
      // the plan's artifact policy, as central admission's did (describeLaneSlot).
      if (request != nullptr) dispatch.slot.compilation = request->compilationPolicy();
      ownedSlotDispatch.emplace(s, std::move(dispatch));
    }
    activeSlotDispatch = &ownedSlotDispatch;
  }
  const std::unordered_map<int, kernelspec::RowDispatch>& slotDispatch = *activeSlotDispatch;

  // The operands each centrally dispatched slot reads as guard-normalized INT32
  // controls (matrix_band_part's tensor bounds, openVinoGuardNormalizedControls):
  // each is its own INT32 scalar island input that runIsland feeds from the
  // array's host value, after the plan has checked the row's runtime guards.
  // Admission is asked once per such slot here, and the build below reads the
  // same answer.
  std::unordered_map<int, std::vector<int>> slotControlInputs;
  std::unordered_map<int, kernelspec::RouteVerdict> slotControlAdmission;
  for (int s = startSlot; s <= endSlot; s++) {
    const kernelspec::RowDispatch& dispatch = slotDispatch.at(s);
    std::vector<int> controls = openVinoGuardNormalizedControls(dispatch);
    if (controls.empty()) continue;
    const kernelspec::RouteVerdict admission = openVinoDispatchRejection(dispatch);
    slotControlAdmission.emplace(s, admission);
    if (admission.empty()) slotControlInputs.emplace(s, std::move(controls));
  }
  const auto isControlInput = [&slotControlInputs](int slot, int input) {
    const auto controls = slotControlInputs.find(slot);
    return controls != slotControlInputs.end() &&
           std::find(controls->second.begin(), controls->second.end(), input) != controls->second.end();
  };

  // Scan for concat ops in the segment and collect which (srcIdx, dim) pairs
  // need dynamic dims. Concat inputs on the concat axis may have different sizes
  // (e.g. KV cache [1,3,0,64] vs new token [1,3,679,64]) — marking that axis
  // dynamic prevents OpenVINO's concat shape inference from failing. Reads
  // the island's own dispatch map above instead of re-describing each slot
  // (ovConcatDynamicDims still does that for admission's separate,
  // pre-bind ovSegmentMayBeDynamic call, which has no island dispatch map
  // of its own to read).
  std::unordered_map<int, std::unordered_set<int>> dynamicDims;
  for (int s = startSlot; s <= endSlot; s++) {
    const kernelspec::RowDispatch& dispatch = slotDispatch.at(s);
    if (dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
        dispatch.layout.expansion == kernelspec::LayoutExpansion::CONCAT && dispatch.layout.supported()) {
      for (int source : dispatch.layout.dataSrcs) dynamicDims[source].insert(dispatch.layout.axis);
    }
  }

  // ADR-0141: fold in the SAME admission/compileSegment
  // dynamism prediction (ovSegmentMayBeDynamic's sideways broadcast-coupling
  // pass, e.g. an attention mask tied to the same KV axis as a concat-grown
  // K/V -- see that function's doc comment) for every boundary source
  // ovConcatDynamicDims did not already track per-axis, so the Parameter
  // this island actually builds agrees with what admission already decided
  // was dynamic instead of a second, narrower approximation that only knows
  // about concat axes. A source ovConcatDynamicDims already tracked keeps
  // that finer per-axis shape; this only adds sources the concat-only scan
  // never saw. In-segment (non-boundary) sources this also marks are inert
  // here: the Parameter loop below only ever reads dynamicDims for an
  // external or pre-segment srcIdx.
  {
    const std::unordered_set<int> segmentDynamicSrc = ovSegmentMayBeDynamicFromConcatDims(
        slots, startSlot, endSlot, dynamicDims, /*prebuiltProducers=*/nullptr, externalInputs, numExternalInputs,
        outputSlots, totalOutputSlots);
    for (int srcIdx : segmentDynamicSrc) {
      if (!dynamicDims.count(srcIdx)) dynamicDims[srcIdx].insert(-1);
    }
  }

  // Create OV parameters for external inputs and pre-segment slot outputs.
  // Build preIslandProducers lazily: live decode/prefill arrays are non-null
  // and never consult cachedOutputShapes through this map.
  std::unordered_map<int, std::pair<int, int>> preIslandProducers;
  bool preIslandProducersBuilt = false;
  auto findPreIslandProducer = [&](int srcIdx) -> const std::pair<int, int>* {
    if (!preIslandProducersBuilt) {
      preIslandProducers = mapOutputProducers(slots, startSlot - 1);
      preIslandProducersBuilt = true;
    }
    const auto it = preIslandProducers.find(srcIdx);
    return it != preIslandProducers.end() ? &it->second : nullptr;
  };
  ov::ParameterVector params;
  // RUNTIME_STATE Parameters (OvIsland::runtimeMembers), after every `params`.
  ov::ParameterVector runtimeParams;
  // What each central dispatch emitted, for the island sweep once every Result exists (sweepOpenVinoIsland).
  std::vector<OpenVinoSlotEmission> slotEmissions;
  std::vector<int> inputSourceMap;  // maps param index -> source index
  std::vector<bool> inputIsImmutable;
  std::vector<bool> inputIsWeightVariable;
  std::vector<bool> inputIsBandBound;
  std::vector<bool> inputIsBandWideStorage;
  std::vector<std::vector<int>> inputPhysicalOrders;
  // A BAND_MASK row is an ordinary central dispatch (the lane's BELOW/SELECT
  // tokens over ordinary parameters); the backend's own triangular-mask
  // builder and its wide-storage disguise are gone, so storageDataSources
  // below is always empty. It stays a plain empty container so OvIsland's
  // inputIsBandWideStorage bookkeeping (read further down this function)
  // stays in step with every other input. bandBounds holds the INT32 scalar
  // Parameter of each source a slot reads as a guard-normalized control
  // (slotControlInputs above), keyed by source: the dispatch is handed that
  // Parameter for the control, never the source's own tensorMap value, so a
  // source another slot reads in its storage keeps its own Parameter.
  std::unordered_map<int, ov::Output<ov::Node>> bandBounds;
  std::unordered_set<int> storageDataSources;
  // Boundary HALF sources whose readers inside this island only inspect exact
  // storage bits (forward MAX_POOL via openVinoWindowMaxFold's StorageBitcastOp)
  // must stay ov::element::f16 rather than being promoted to f32 on CPUs without
  // native FP16 ISA — promoting f16 -> f32 -> f16 quiets signalling NaNs
  // (0x7c01 -> 0x7e01) before openVinoWindowMaxFold sees their bits.
  std::unordered_set<int> f16BitExactSources;
  {
    std::unordered_map<int, bool> allBitExactReaders;
    for (int s = startSlot; s <= endSlot; ++s) {
      const kernelspec::RowDispatch& readerDispatch = slotDispatch.at(s);
      const bool slotReadsExactF16Bits =
          readerDispatch.kind == kernelspec::RowProgramKind::WINDOW && readerDispatch.window.pooling &&
          readerDispatch.window.pool.maximum() && !readerDispatch.window.pool.backward();
      for (int inp = 0; inp < slots[s].wiring.numInputs; ++inp) {
        if (isControlInput(s, inp)) continue;
        const int srcIdx = slots[s].wiring.inputSourceIndices[inp];
        auto it = allBitExactReaders.find(srcIdx);
        if (it == allBitExactReaders.end()) {
          allBitExactReaders.emplace(srcIdx, slotReadsExactF16Bits);
        } else {
          it->second = it->second && slotReadsExactF16Bits;
        }
      }
    }
    for (const auto& entry : allBitExactReaders) {
      if (entry.second) f16BitExactSources.insert(entry.first);
    }
  }
  // Source/output slot index -> the view element type its island value is held
  // in, for every value held at a storage view's type: a Parameter that view
  // operands read, the output a view operand writes. The array behind such a
  // value keeps its own dtype; only the value's element type is the view's. A
  // value absent here is held at its own dtype.
  std::unordered_map<int, DataType> viewValueType;
  // ADR-0141 storage-view edges: an operand that reads a value at the other of
  // its two types (the array's own dtype, the view's same-width signed integer)
  // is handed a RETYPE of it, never a conversion. openVinoStorageRetype is the
  // lane's one bit-exact primitive (OpenVinoKernelExprLane.cpp states what it
  // builds and which pairs it refuses, with the reason). One value read at one
  // type by several readers is retyped once, so every reader shares the node.
  std::unordered_map<int, std::vector<std::pair<DataType, ov::Output<ov::Node>>>> retypedValues;
  const auto valueAs = [&retypedValues](int srcIdx, const ov::Output<ov::Node>& held, DataType target,
                                        ov::Output<ov::Node>& out, std::string& reason) -> bool {
    for (const auto& entry : retypedValues[srcIdx]) {
      if (entry.first != target) continue;
      out = entry.second;
      return true;
    }
    const std::shared_ptr<void> retyped = openVinoStorageRetype(ovWrap(held), target, reason);
    if (!retyped) return false;
    out = ovUnwrap(retyped);
    retypedValues[srcIdx].emplace_back(target, out);
    return true;
  };

  for (int s = startSlot; s <= endSlot; s++) {
    for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[inp];
      if (isControlInput(s, inp)) {
        // The plan checks the control's guard on the host before every execution,
        // and a bound produced inside the plan is declined centrally (describeSlot,
        // inPlanCheckOperandRejection), so the control is a caller array.
        if (srcIdx >= 0 && segmentOutputs.find(srcIdx) != segmentOutputs.end())
          THROW_EXCEPTION(("OpenVINO: slot " + std::to_string(s) + " op '" + slots[s].ident.opName +
                           "' reads input " + std::to_string(inp) +
                           " as a guard-normalized control, but the island produces it")
                              .c_str());
        if (bandBounds.count(srcIdx)) continue;
        // One scalar of the host's normalized value (negative -> -1, otherwise the
        // value): runIsland feeds it from the array on every call.
        auto control = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{});
        params.push_back(control);
        bandBounds[srcIdx] = control->output(0);
        inputSourceMap.push_back(srcIdx);
        inputIsBandBound.push_back(true);
        inputIsBandWideStorage.push_back(false);
        inputPhysicalOrders.push_back({});
        inputIsImmutable.push_back(false);
        inputIsWeightVariable.push_back(false);
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] guard-normalized control srcIdx=%d dtype=i32", startSlot,
                 endSlot, srcIdx);
        continue;
      }
      if (tensorMap.count(srcIdx)) continue;

      bool isExternal = (srcIdx < 0);
      bool isPreSegment = (!isExternal && segmentOutputs.find(srcIdx) == segmentOutputs.end());

      if (isExternal || isPreSegment) {
        NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        // Use actual shapes for static dims (best performance), with these dims
        // marked dynamic:
        //  1. Concat axes (collected in dynamicDims above)
        //  2. Any dim where compile-time value is 0 (empty placeholder) — these
        //     are typically uninitialized buffers that get populated at runtime
        //  3. If ANY dim of an input is 0, mark ALL dims of that input dynamic
        //     because the whole tensor is "uninitialized" and may grow.
        auto& dynSet = dynamicDims[srcIdx];
        bool allDynamic = dynSet.count(-1) > 0;
        ov::PartialShape pshape;
        ov::element::Type dtype = ov::element::f32;
        DataType rawDtype = DataType::UNKNOWN;
        bool hasViewType = false;
        int rank = 0;
        const LongType* shapeSrc = nullptr;
        std::vector<int> physicalOrder;
        if (arr) {
          if (!ovPhysicalOrder(arr->shapeInfo(), physicalOrder)) {
            DSP_DIAG(COMPILE,
                     "OpenVINO: parameter source %d is a stepped view; runIsland stages it "
                     "through a packed C tensor",
                     srcIdx);
          }
          rank = arr->rankOf();
          rawDtype = arr->dataType();
          // Detect empty tensor — any dim == 0
          for (int d = 0; d < rank; d++) {
            if (arr->sizeAt(d) == 0) { allDynamic = true; break; }
          }
        } else if (!isExternal) {
          const auto* producer = findPreIslandProducer(srcIdx);
          const auto* cached = producer == nullptr
                                   ? nullptr
                                   : &slots[producer->first].shapeCache.cachedOutputShapes;
          const int ordinal = producer == nullptr ? 0 : producer->second;
          if (cached != nullptr && ordinal < static_cast<int>(cached->size()) &&
              (*cached)[ordinal] != nullptr) {
            shapeSrc = (*cached)[ordinal];
            if (!ovPhysicalOrder(shapeSrc, physicalOrder)) {
              DSP_DIAG(COMPILE,
                       "OpenVINO: parameter source %d is a stepped view; runIsland stages it "
                       "through a packed C tensor",
                       srcIdx);
            }
            rank = shape::rank(shapeSrc);
            rawDtype = ArrayOptions::dataType(shapeSrc);
            for (int d = 0; d < rank; d++) {
              if (shape::shapeOf(shapeSrc)[d] == 0) { allDynamic = true; break; }
            }
          }
        }
        // ADR-0141 storage-view operand: a kernel operand that reads this source
        // as the same-width signed integer of its storage (type = INTn,
        // liveType = the array's dtype) is fed from a value of that view type,
        // not the array's own element type. Equal width keeps every extent and
        // byte count; the array's bytes enter the island unchanged (runIsland
        // binds the live buffer under the view type, never a conversion).
        //
        // A source read at both types still has ONE Parameter: at the view type
        // when a slot this island builds reads it as a view. Each reader of the
        // other type is handed a bit-exact retype of it (valueAs at the operand
        // read below), never a second Parameter and never a Convert. BOOL alone
        // stays at its own type when a plain reader exists: boolean -> its
        // signed byte is exact (a Convert of a 0-or-1 value), the reverse is not
        // (a Convert maps every nonzero byte to 1; openVinoStorageRetype refuses
        // it), so the BOOL Parameter is the type every reader is reachable from.
        {
          const DataType liveDtype = arr != nullptr ? arr->dataType()
                                                    : (shapeSrc != nullptr ? ArrayOptions::dataType(shapeSrc)
                                                                           : DataType::UNKNOWN);
          DataType viewType = DataType::UNKNOWN;
          DataType viewLive = DataType::UNKNOWN;
          // Every reader of this source, in plan order: (slot, reads it as a view).
          std::vector<std::pair<int, bool>> readers;
          std::string viewConflict;
          for (int rs = startSlot; rs <= endSlot && viewConflict.empty(); ++rs) {
            const kernelspec::RowDispatch& readerDispatch = slotDispatch.at(rs);
            for (int ri = 0; ri < slots[rs].wiring.numInputs; ++ri) {
              if (slots[rs].wiring.inputSourceIndices[ri] != srcIdx || isControlInput(rs, ri)) continue;
              const kernelspec::SlotOperand* operand =
                  ri < static_cast<int>(readerDispatch.slot.inputs.size()) ? &readerDispatch.slot.inputs[ri] : nullptr;
              if (operand == nullptr || operand->liveType == DataType::UNKNOWN) {
                readers.emplace_back(rs, false);
                continue;
              }
              // The equal-width guarantee of every retype below: the view names
              // the array it reads (kernelspec::operandBindsLive).
              if (liveDtype != DataType::UNKNOWN && !kernelspec::operandBindsLive(*operand, liveDtype)) {
                viewConflict = "slot " + std::to_string(rs) + " reads source " + std::to_string(srcIdx) + " as a " +
                               DataTypeUtils::asString(operand->type) + " view of " +
                               DataTypeUtils::asString(operand->liveType) + " but the array is " +
                               DataTypeUtils::asString(liveDtype);
                break;
              }
              readers.emplace_back(rs, true);
              if (viewType == DataType::UNKNOWN) {
                viewType = operand->type;
                viewLive = operand->liveType;
              }
            }
          }
          if (!viewConflict.empty()) {
            result.declineReason = "island [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) + "]: " +
                                   viewConflict;
            DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
            return result;
          }
          if (viewType != DataType::UNKNOWN) {
            // Only a slot this island builds reads the Parameter (the build loop
            // below skips an unmappable one), and only those dispatches are
            // hashed into the island's topology key. Asked here, for a source a
            // view reads, never for the many that none does.
            bool builtViewReader = false;
            bool builtPlainReader = false;
            for (const auto& reader : readers) {
              if (tlPrecomputedIslandDispatch == nullptr &&
                  !isOpenVinoMappable(slots[reader.first], slotDispatch.at(reader.first)))
                continue;
              (reader.second ? builtViewReader : builtPlainReader) = true;
            }
            const bool boolSource =
                kernelspec::elementTypeInfo(liveDtype != DataType::UNKNOWN ? liveDtype : viewLive).isBool();
            if (builtViewReader && !(boolSource && builtPlainReader)) {
              dtype = mapDataType(viewType);
              viewValueType[srcIdx] = viewType;
              hasViewType = true;
            }
          }
        }
        if (!hasViewType && rawDtype != DataType::UNKNOWN) {
          dtype = mapDataType(rawDtype);
        }
        for (int d = 0; d < rank; d++) {
          int64_t dimVal = arr ? arr->sizeAt(d) : (shapeSrc ? shape::shapeOf(shapeSrc)[d] : -1);
          if (dimVal <= 0 || allDynamic || dynSet.count(d) > 0) {
            pshape.push_back(ov::Dimension::dynamic());
          } else {
            pshape.push_back(dimVal);
          }
        }
        // rank == 0 → empty pshape (true scalar)
        // Use the dtype we already computed (may be from cachedOutputShapes when arr is null)
        //
        // The element type the operand is bound as (islandParameterElementOf:
        // f16 is read as f32 without a native FP16 ISA).
        const bool keepExactF16 = dtype == ov::element::f16 && f16BitExactSources.count(srcIdx) > 0;
        auto paramDtype = islandParameterElementOf(dtype, storageDataSources.count(srcIdx) > 0 || keepExactF16);
        // oneDNN has no f64/i64/u64 memory descriptor at all (dnnl_extension_utils.cpp:114
        // rejects every node using one, not just arithmetic). A BAND_MASK data source of
        // one of these widths cannot be admitted as its real dtype. Disguise it instead as
        // i32 with one extra trailing extent of 2: each original 8-byte element becomes two
        // adjacent i32 "lanes", reinterpreted byte-for-byte (never a numeric cast) at the
        // runIsland staging boundary via ovStageBandWideStorageInput/ovUnstageBandWideStorageOutput.
        // emitOpenVinoBandMask's wideStorageCarrier branch (OpenVinoKernelExprLane.cpp) is the
        // only consumer and expects exactly this representation.
        const bool bandWideStorage = storageDataSources.count(srcIdx) > 0 &&
            (dtype == ov::element::f64 || dtype == ov::element::i64 || dtype == ov::element::u64);
        if (bandWideStorage) paramDtype = ov::element::i32;
        // A permuted dense array binds in physical order; transpose it to the
        // logical order the island's ops read.
        ov::PartialShape physicalShape = pshape;
        std::vector<int64_t> toLogical(physicalOrder.size());
        for (size_t k = 0; k < physicalOrder.size(); ++k) {
          physicalShape[k] = pshape[physicalOrder[k]];
          toLogical[physicalOrder[k]] = static_cast<int64_t>(k);
        }
        if (bandWideStorage) {
          // The wide-storage lane axis is always physically last, in both
          // physical and logical order — append an identity-mapped extent so
          // ovTranspose still receives a valid full-rank permutation.
          physicalShape.push_back(ov::Dimension(2));
          if (!physicalOrder.empty()) toLogical.push_back(static_cast<int64_t>(physicalOrder.size()));
        }
        // StorageExact for an f16/bf16/f64/i64/u64 element (islandParameter).
        auto param = islandParameter(paramDtype, physicalShape);
        params.push_back(param);
        tensorMap[srcIdx] = physicalOrder.empty() ? param->output(0)
                                                  : ovTranspose(param->output(0), toLogical);
        inputSourceMap.push_back(srcIdx);
        inputIsBandBound.push_back(false);
        inputIsBandWideStorage.push_back(bandWideStorage);
        inputPhysicalOrders.push_back(physicalOrder);
        inputIsImmutable.push_back(
            isExternal && slots[s].wiring.inputSourceTypes != nullptr &&
            slots[s].wiring.inputSourceTypes[inp] == SOURCE_CONSTANT);
        inputIsWeightVariable.push_back(
            isExternal && slots[s].wiring.inputSourceTypes != nullptr &&
            slots[s].wiring.inputSourceTypes[inp] == SOURCE_VARIABLE);
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] param srcIdx=%d shape=%s dtype=%s%s allDynamic=%d hasArr=%d",
                 startSlot, endSlot, srcIdx, pshape.to_string().c_str(),
                 paramDtype.get_type_name().c_str(),
                 bandWideStorage ? " (disguised wide BAND_MASK storage as i32 x2 lanes)"
                                  : ((paramDtype != dtype) ? " (promoted from f16 — no native FP16 ISA)" : ""),
                 allDynamic, (arr != nullptr));
      }
    }
  }

  // Materialize only values that cross this island boundary, are requested
  // graph outputs, or are terminal. Computing this once up front lets us
  // probe the in-process topology cache before constructing any ov::Node IR
  // or running sweepOpenVinoIsland on duplicate transformer layers.
  const auto externallyConsumed = computeExternallyVisibleOutputSlots(
      slots, startSlot, endSlot, totalSlots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      requestedOutputSlotIndices, numRequestedOutputs);

  // Fast early in-process topology-cache hit: computeIslandTopologyKey depends
  // solely on slot dispatches and boundary I/O metadata, never on emitted
  // ov::Nodes. When a prior layer already compiled and cached this exact
  // topology (and its pass-through/cut metadata), reuse the CompiledModel
  // directly and skip per-slot IR emission, register-pressure sweep, and
  // get_runtime_model() traversal.
  {
    bool earlyEligible = true;
    std::vector<kernelspec::RowDispatch> earlyCentralDispatches;
    std::unordered_set<int> earlyProducedSlots;
    earlyCentralDispatches.reserve(static_cast<size_t>(endSlot - startSlot + 1));
    for (int s = startSlot; s <= endSlot; ++s) {
      const kernelspec::RowDispatch& dispatch = slotDispatch.at(s);
      if (tlPrecomputedIslandDispatch == nullptr && !isOpenVinoMappable(slots[s], dispatch)) continue;
      if (!dispatch.runtimeState.empty()) {
        earlyEligible = false;
        break;
      }
      for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
        if (kernelspec::slotOutputElided(dispatch.slot, static_cast<size_t>(o))) continue;
        earlyProducedSlots.insert(slots[s].wiring.outputSlotIndices[o]);
      }
      earlyCentralDispatches.push_back(dispatch);
    }
    if (earlyEligible && !earlyCentralDispatches.empty()) {
      std::vector<int> earlyOutputSourceMap;
      std::vector<std::vector<int>> earlyOutputPhysicalOrders;
      std::vector<bool> earlyOutputIsBandWideStorage;
      std::vector<bool> earlyOutputIsRoundedAnchor;
      std::unordered_set<int> earlyEmittedOutputs;
      for (int s = startSlot; s <= endSlot && earlyEligible; ++s) {
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
          const int outIdx = slots[s].wiring.outputSlotIndices[o];
          if (externallyConsumed.count(outIdx) == 0 || !earlyEmittedOutputs.insert(outIdx).second) {
            continue;
          }
          if (earlyProducedSlots.count(outIdx) == 0) {
            earlyEligible = false;
            break;
          }
          DataType eagerOutputType = DataType::UNKNOWN;
          if (!resolveSlotOutputDataType(slots, s, o, outputSlots, totalOutputSlots, eagerOutputType)) {
            earlyEligible = false;
            break;
          }
          NDArray* outArr = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) ? outputSlots[outIdx] : nullptr;
          const auto& cachedOutputs = slots[s].shapeCache.cachedOutputShapes;
          const LongType* outShapeInfo =
              outArr != nullptr ? outArr->shapeInfo()
                                : (o < static_cast<int>(cachedOutputs.size()) ? cachedOutputs[o] : nullptr);
          std::vector<int> physicalOrder;
          ovPhysicalOrder(outShapeInfo, physicalOrder);
          const bool roundedOutput = openVinoOutputIsRounded(slotDispatch.at(s), static_cast<size_t>(o));
          earlyOutputSourceMap.push_back(outIdx);
          earlyOutputPhysicalOrders.push_back(std::move(physicalOrder));
          earlyOutputIsBandWideStorage.push_back(false);
          earlyOutputIsRoundedAnchor.push_back(roundedOutput);
        }
      }
      if (earlyEligible && !earlyOutputSourceMap.empty()) {
        uint64_t earlyTopoHash = 0;
        const std::string earlyTopologyKey = computeIslandTopologyKey(
            slots, startSlot, endSlot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
            inputSourceMap, inputIsBandBound, slotControlInputs, earlyOutputSourceMap, earlyCentralDispatches,
            earlyTopoHash);
        std::shared_ptr<OvArtifact> sharedArtifact;
        {
          std::lock_guard<std::mutex> lock(modelCacheMtx_);
          auto it = modelCache_.find(earlyTopologyKey);
          if (it != modelCache_.end()) sharedArtifact = it->second.lock();
        }
        std::shared_ptr<const OvArtifactBuildMeta> buildMeta =
            sharedArtifact ? findOvArtifactBuildMeta(sharedArtifact->identity) : nullptr;
        if (sharedArtifact && buildMeta) {
          for (const auto& d : earlyCentralDispatches) {
            kernelspec::recordCentralLaneEvidence(kernelspec::kEngineOpenVino, d,
                                                  kernelspec::CentralLaneEvidenceStage::GENERATED);
          }
          sharedArtifact->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
          kernelspec::witnessDelegatedSharedLookup(kernelspec::kEngineOpenVino, startSlot, endSlot, earlyTopoHash,
                                                   true);
          if (request != nullptr && !request->artifactOutputDirectory.empty()) {
            std::string exportFailure;
            if (!exportIslandArtifact(*sharedArtifact, request->artifactOutputDirectory, exportFailure))
              OPENVINO_THROW("OpenVinoGraphBackend: bundle export of a shared island failed: ", exportFailure);
          }
          result.artifact = sharedArtifact;
          result.centralDispatches.clear();
          result.compiled = sharedArtifact->compiled;
          result.request = sharedArtifact->request;
          result.inputSlotMap = std::move(inputSourceMap);
          result.inputIsImmutable = std::move(inputIsImmutable);
          result.inputIsWeightVariable = std::move(inputIsWeightVariable);
          result.inputIsBandBound = std::move(inputIsBandBound);
          result.inputIsBandWideStorage = std::move(inputIsBandWideStorage);
          result.outputSlotMap = std::move(earlyOutputSourceMap);
          result.inputPhysicalOrder = std::move(inputPhysicalOrders);
          result.outputPhysicalOrder = std::move(earlyOutputPhysicalOrders);
          result.outputIsBandWideStorage = std::move(earlyOutputIsBandWideStorage);
          result.outputIsRoundedAnchor = std::move(earlyOutputIsRoundedAnchor);
          result.outputAliasesInputIdx = buildMeta->outputAliasesInputIdx;
          result.outputSharesResultIdx = buildMeta->outputSharesResultIdx;
          for (const auto& relCut : buildMeta->relativeRegisterPressureCuts) {
            result.registerPressureCutsBySlot[startSlot + relCut.first] = relCut.second;
          }
          if (profileOvBuild) {
            const double ovTotalMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ovBuildT0).count();
            DSP_DIAG(TIMING,
                     "ov_build_island_profile seg=[%d-%d] nodes=0 total_ms=%.2f pre_ms=%.2f compile_import_ms=0.00 post_ms=0.00 source=mem_cache_fast ops=",
                     startSlot, endSlot, ovTotalMs, ovTotalMs);
          }
          return result;
        }
      }
    }
  }

  // Build OV ops for each slot
  ov::ResultVector results;
  std::vector<int> outputSourceMap;  // maps result index -> outputSlot index
  std::vector<std::vector<int>> outputPhysicalOrders;
  // Mirrors inputIsBandWideStorage: true when this Result is a BAND_MASK
  // output of real dtype DOUBLE/INT64/UINT64, disguised through the island
  // as i32 with a trailing lane-pair extent; runIsland reconstructs the true
  // bytes with ovUnstageBandWideStorageOutput, never a numeric Convert.
  std::vector<bool> outputIsBandWideStorage;
  // OvIsland::outputIsRoundedAnchor, per Result.
  std::vector<bool> outputIsRoundedAnchor;

  for (int s = startSlot; s <= endSlot; s++) {
    // `opName` is diagnostics only; every routing decision below reads the
    // slot's central dispatch.
    const std::string opName = slots[s].ident.opName;
    const kernelspec::RowDispatch& dispatch = slotDispatch.at(s);

    if (tlPrecomputedIslandDispatch == nullptr && !isOpenVinoMappable(slots[s], dispatch)) {
      DSP_DIAG(COMPILE, "OpenVINO: skipping unmappable op '%s' at slot %d", opName.c_str(), s);
      continue;
    }

    // Gather input nodes. If any input is missing from tensorMap, that means
    // an upstream slot failed to compile. We do NOT create on-the-fly Parameters
    // for missing inputs — that just creates ghost Parameters that have no source
    // at runtime and cascade into broken models. Fail the segment cleanly so DSP
    // can pick another backend.
    std::vector<ov::Output<ov::Node>> inputs;
    if (DSP_DIAG_ENABLED(COMPILE)) {
      std::string inputInfo;
      for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
        int srcIdx = slots[s].wiring.inputSourceIndices[inp];
        if (!inputInfo.empty()) inputInfo += ", ";
        inputInfo += "src" + std::to_string(srcIdx);
        auto it2 = tensorMap.find(srcIdx);
        if (it2 != tensorMap.end()) {
          inputInfo += "=" + it2->second.get_partial_shape().to_string();
        } else {
          inputInfo += "=MISSING";
        }
      }
      DSP_DIAG(COMPILE, "OpenVINO: buildIsland slot %d op '%s' inputs=[%s] numOut=%d outSlots=[%s]",
               s, opName.c_str(), inputInfo.c_str(), slots[s].wiring.numOutputs,
               [&]() -> std::string {
                 std::string r;
                 for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
                   if (!r.empty()) r += ",";
                   r += std::to_string(slots[s].wiring.outputSlotIndices[o]);
                 }
                 return r;
               }().c_str());

      // Diagnostic-only (no functional change): dump the frozen args this
      // slot carries into the lowering above, plus its legacy-op identity.
      // Added while root-causing the AUTO-vs-SLOT_BY_SLOT numeric divergence
      // on bgeEncoder/attnSingleLayer (legacy-first Mean/scalar resolution
      // suspected of feeding the OpenVINO lowering different args than the
      // declarable-op contract the lowering above was written against).
      {
        const auto& dArgsRef = slots[s].args;
        std::string iStr, tStr, bStr;
        for (int a = 0; a < dArgsRef.numIArgs; a++) { if (a) iStr += ","; iStr += std::to_string(dArgsRef.iArgs[a]); }
        for (int a = 0; a < dArgsRef.numTArgs; a++) { if (a) tStr += ","; tStr += std::to_string(dArgsRef.tArgs[a]); }
        for (int a = 0; a < dArgsRef.numBArgs; a++) { if (a) bStr += ","; bStr += (dArgsRef.bArgs[a] ? "1" : "0"); }
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland slot %d args legacyOpType=%d legacyOpNum=%d "
                 "iArgs[%d]=(%s) tArgs[%d]=(%s) bArgs[%d]=(%s)",
                 s, slots[s].legacy.legacyOpType, slots[s].legacy.legacyOpNum,
                 dArgsRef.numIArgs, iStr.c_str(), dArgsRef.numTArgs, tStr.c_str(),
                 dArgsRef.numBArgs, bStr.c_str());
      }
    }
    for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[inp];
      if (isControlInput(s, inp)) {
        // The INT32 Parameter built above for this control, the operand the
        // lane's program is told to read (guardNormalizedControlInputs).
        inputs.push_back(bandBounds.at(srcIdx));
        continue;
      }
      auto it = tensorMap.find(srcIdx);
      if (it == tensorMap.end()) {
        std::string msg = "OpenVINO: slot " + std::to_string(s) + " op '" + opName +
                          "' missing input source " + std::to_string(srcIdx) +
                          " (upstream slot must have failed to compile)";
        DSP_DIAG(COMPILE, "%s", msg.c_str());
        THROW_EXCEPTION(msg.c_str());
      }
      // ADR-0141 storage-view edge: a value held at the view's type meets a plain
      // operand, or a value held at its own dtype meets a view operand. Either is
      // a pure reinterpretation of the same bytes, so the operand is handed a
      // retype of the value at the type it reads (valueAs), never a Convert,
      // which would round or widen the bits. An operand and value that already
      // agree, and every edge no view touches, pass through exactly as before.
      ov::Output<ov::Node> operandValue = it->second;
      {
        const auto& operandsOfSlot = dispatch.slot.inputs;
        const kernelspec::SlotOperand* operand =
            inp < static_cast<int>(operandsOfSlot.size()) ? &operandsOfSlot[inp] : nullptr;
        const bool operandIsView = operand != nullptr && operand->liveType != DataType::UNKNOWN;
        const bool valueIsView = viewValueType.count(srcIdx) != 0;
        if (operand != nullptr && (operandIsView || valueIsView)) {
          ov::element::Type wanted;
          std::string retypeReason;
          bool readable = kernelspec::openVinoStorageElements().find(operand->type, wanted);
          if (!readable) {
            retypeReason = "OpenVINO has no element type for " + DataTypeUtils::asString(operand->type);
          } else if (it->second.get_element_type() != wanted) {
            const std::string heldName = it->second.get_element_type().get_type_name();
            readable = valueAs(srcIdx, it->second, operand->type, operandValue, retypeReason);
            if (readable) {
              DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] slot %d op '%s' input %d retypes %s -> %s over the same bytes",
                       startSlot, endSlot, s, opName.c_str(), inp, heldName.c_str(), wanted.get_type_name().c_str());
            }
          }
          if (!readable) {
            result.declineReason = "island [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) +
                                   "]: slot " + std::to_string(s) + " op '" + opName + "' reads input " +
                                   std::to_string(inp) + " as " + DataTypeUtils::asString(operand->type) +
                                   (operandIsView ? " (a storage view of " + DataTypeUtils::asString(operand->liveType) + ")"
                                                  : std::string()) +
                                   " but its producer holds the value as " +
                                   it->second.get_element_type().get_type_name() + ": " + retypeReason;
            DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
            return result;
          }
        }
      }
      inputs.push_back(operandValue);
    }

    // ADR-0141 / ADR-0184: the central dispatcher decides every row once, at
    // admission (openVinoMappingRejection), and this build emits exactly what
    // it admitted. A slot that reaches here unadmitted is an admission/build
    // parity bug: it throws, attributed, rather than leaving a tensorMap hole
    // or running the slot's own native op inside the island at this call's
    // shape.
    {
      // The central dispatcher owns family semantics, elementwise MAP bodies
      // and index reads included. The lane supplies only registered
      // tensor/expression primitives and generic vendor API calls.
      const auto controlAdmission = slotControlAdmission.find(s);
      const kernelspec::RouteVerdict admission =
          controlAdmission != slotControlAdmission.end()
              ? controlAdmission->second
              : (tlPrecomputedIslandDispatch != nullptr ? kernelspec::RouteVerdict{}
                                                        : openVinoDispatchRejection(dispatch));
      if (admission.empty()) {
        std::vector<std::shared_ptr<void>> bound;
        for (const auto& input : inputs) bound.push_back(ovWrap(input));
        // RUNTIME_STATE operands follow the tensor inputs (dispatchKernelOf),
        // as Parameters runIsland feeds every call.
        if (!dispatch.runtimeState.empty()) {
          OvIsland::RuntimeMember member;
          member.slot = s;
          member.dispatch = dispatch;
          member.firstParameter = static_cast<int>(params.size() + runtimeParams.size());
          for (const auto& state : dispatch.runtimeState) {
            ov::Shape shape;
            for (LongType extent : state.shape) shape.push_back(static_cast<size_t>(extent));
            auto parameter = std::make_shared<ov::op::v0::Parameter>(mapDataType(state.type), shape);
            runtimeParams.push_back(parameter);
            bound.push_back(ovWrap(parameter->output(0)));
          }
          result.runtimeMembers.push_back(std::move(member));
        }
        OpenVinoSlotEmission emission;
        emission.slot = s;
        const auto generated = emitOpenVinoDispatch(dispatch, bound, emission);
        slotEmissions.push_back(std::move(emission));
        if (generated.size() != static_cast<size_t>(slots[s].wiring.numOutputs))
          THROW_EXCEPTION("OpenVINO dispatch did not write the complete slot signature");
        for (size_t output = 0; output < generated.size(); ++output) {
          // An output the plan elided (ADR-0141): the lane gives it no node and nothing reads it.
          if (kernelspec::slotOutputElided(dispatch.slot, output)) continue;
          const int producedSlot = slots[s].wiring.outputSlotIndices[output];
          tensorMap[producedSlot] = ovUnwrap(generated[output]);
          // A storage-view output holds the view type; the array allocated
          // for it keeps its own dtype (kernelspec::operandLiveType).
          if (output < dispatch.slot.outputs.size() && dispatch.slot.outputs[output].liveType != DataType::UNKNOWN)
            viewValueType[producedSlot] = dispatch.slot.outputs[output].type;
        }
        result.centralDispatches.push_back(dispatch);
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineOpenVino, dispatch,
                                              kernelspec::CentralLaneEvidenceStage::GENERATED);
        continue;
      }
      THROW_EXCEPTION(("OpenVINO: slot " + std::to_string(s) + " op '" + opName +
                       "' was admitted without a central dispatch: " + admission.text())
                          .c_str());
    }
  }

  // externallyConsumed was computed before the early modelCache_ check above.
  std::unordered_set<int> emittedOutputs;

  // Create Results in producer order. Deterministic ordering is required because
  // topology-equivalent islands share CompiledModels across transformer layers.
  // If the graph's compute type diverged from the expected output type (e.g. an
  // f32 computation feeding an i32 output), insert a Convert node before the
  // Result. This is a graph-level cast — OpenVINO fuses it into the last kernel
  // so there's no runtime temporary buffer.
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int outIdx = slots[s].wiring.outputSlotIndices[o];
      if (externallyConsumed.count(outIdx) == 0 ||
          !emittedOutputs.insert(outIdx).second) {
        continue;
      }
      auto it = tensorMap.find(outIdx);
      if (it == tensorMap.end()) {
        // An externally visible output has no producer node in this island
        // -- slot s's KernelExpr body declined earlier in this build and
        // logged its own reason via DSP_DIAG only. Silently skipping this
        // Result would compile a "successful" island missing one of its
        // outputs; decline the whole island instead so the caller runs it
        // natively.
        result.declineReason = "output slot " + std::to_string(outIdx) + " of op '" +
                                slots[s].ident.opName + "' (plan slot " + std::to_string(s) +
                                ") has no producer node in this island -- that op's own "
                                "OpenVINO lowering must have declined earlier in this build";
        DSP_DIAG(COMPILE, "OpenVINO: %s -- declining island", result.declineReason.c_str());
        return result;
      }

      auto graphOutput = it->second;
      auto graphType = graphOutput.get_element_type();

      // Determine expected output type from the NDArray that warmup populated
      NDArray* outArr = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots)
                        ? outputSlots[outIdx] : nullptr;
      const auto& cachedOutputs = slots[s].shapeCache.cachedOutputShapes;
      const LongType* outShapeInfo =
          outArr != nullptr ? outArr->shapeInfo()
                            : (o < static_cast<int>(cachedOutputs.size()) ? cachedOutputs[o] : nullptr);
      std::vector<int> physicalOrder;
      if (!ovPhysicalOrder(outShapeInfo, physicalOrder)) {
        DSP_DIAG(COMPILE,
                 "OpenVINO: boundary output slot %d is a stepped view; runIsland stages it "
                 "through a packed C tensor",
                 outIdx);
      }
      // Without a bound array the cached inferred shape carries the eager
      // dtype; runIsland binds the array only when the two types agree.
      DataType eagerOutputType = DataType::UNKNOWN;
      if (!resolveSlotOutputDataType(slots, s, o, outputSlots, totalOutputSlots,
                                     eagerOutputType)) {
        result.declineReason = "boundary output slot " + std::to_string(outIdx) + " of op '" +
                                slots[s].ident.opName + "' has no known dtype";
        DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
        return result;
      }
      // A storage-view output (kernel operand type = the same-width signed
      // integer, liveType = the array's dtype) leaves the island as that view
      // type: the array keeps its own dtype, runIsland binds its buffer under
      // the view type, and no Convert may touch the bits.
      const auto viewedOutput = viewValueType.find(outIdx);
      const bool viewOutput = viewedOutput != viewValueType.end();
      auto expectedType = mapDataType(viewOutput ? viewedOutput->second : eagerOutputType);
      // No emitter produces the i32 lane-pair disguise of a DOUBLE/INT64/UINT64
      // band-mask output any more (the backend's triangular-mask builder is
      // gone; a BAND_MASK row is an ordinary central dispatch), so this is
      // always false. A wide output the CPU plugin has no descriptor for fails
      // compile_model, which declines the island below.
      const bool bandWideStorageOutput = false;
      // Held only as its wide value (holdsRoundedOutput): the island ends
      // here (compileSegment) and runIsland rounds the Result into storage.
      const bool roundedOutput = openVinoOutputIsRounded(slotDispatch.at(s), static_cast<size_t>(o));
      if (bandWideStorageOutput) {
        // Nothing to convert -- see comment above.
      } else if (roundedOutput) {
        if (graphType != ov::element::f32) {
          result.declineReason = "output slot " + std::to_string(outIdx) + " of op '" + slots[s].ident.opName +
                                 "' is held as its f32 value but the graph produced " + graphType.get_type_name();
          DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
          return result;
        }
      } else if (viewOutput && graphType != expectedType) {
        // ADR-0141 storage-view edge at the island boundary: a view output is
        // bits, not a value -- a Convert would round or widen them -- so the
        // Result is the graph value retyped to the view's type over the same
        // bytes (runIsland binds the array's buffer under that type). This
        // precedes the narrow-float rule below: a view over a HALF/BFLOAT16
        // array is an integer Result, which that rule would refuse as a
        // narrowing mismatch.
        std::string retypeReason;
        const std::shared_ptr<void> retyped =
            openVinoStorageRetype(ovWrap(graphOutput), viewedOutput->second, retypeReason);
        if (!retyped) {
          result.declineReason = "output slot " + std::to_string(outIdx) + " of op '" + slots[s].ident.opName +
                                 "' is a " + expectedType.get_type_name() + " storage view but the graph produced " +
                                 graphType.get_type_name() + ": " + retypeReason;
          DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
          return result;
        }
        DSP_DIAG(COMPILE, "OpenVINO: output slot %d retypes %s -> %s over the same bytes", outIdx,
                 graphType.get_type_name().c_str(), expectedType.get_type_name().c_str());
        graphOutput = ovUnwrap(retyped);
      } else if (isOvNarrowFloatType(eagerOutputType) && graphType != expectedType) {
        // Every central dispatch narrows to its own storage through the
        // lane's NARROW token, so a narrow (HALF/BFLOAT16) output is already
        // the expected element type here. A mismatch has no exact narrowing
        // path at this boundary (a Convert would round where native does
        // not), so the island declines.
        result.declineReason = "output slot " + std::to_string(outIdx) + " of op '" +
                                slots[s].ident.opName + "' has narrow dtype " +
                                expectedType.get_type_name() + " from graph type " +
                                graphType.get_type_name();
        DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
        return result;
      } else if (graphType != expectedType) {
        DSP_DIAG(COMPILE, "OpenVINO: output slot %d type mismatch: graph=%s expected=%s, inserting Convert",
                 outIdx, graphType.get_type_name().c_str(), expectedType.get_type_name().c_str());
        graphOutput = std::make_shared<ov::op::v0::Convert>(graphOutput, expectedType)->output(0);
      }
      if (!physicalOrder.empty()) {
        std::vector<int64_t> outPerm(physicalOrder.begin(), physicalOrder.end());
        // The wide-storage lane axis rides along, un-permuted, always last.
        if (bandWideStorageOutput) outPerm.push_back(static_cast<int64_t>(physicalOrder.size()));
        graphOutput = ovTranspose(graphOutput, outPerm);
      }

      auto resultNode = std::make_shared<ov::op::v0::Result>(graphOutput);
      ov::copy_runtime_info(graphOutput.get_node_shared_ptr(), resultNode);
      results.push_back(resultNode);
      outputSourceMap.push_back(outIdx);
      outputPhysicalOrders.push_back(physicalOrder);
      outputIsBandWideStorage.push_back(bandWideStorageOutput);
      outputIsRoundedAnchor.push_back(roundedOutput);
    }
  }

  // ADR-0141 admission/build parity: a zero-Parameter island (every slot in
  // range is CONSTANT_GENERATION with compile-time-constant operands, e.g.
  // range()->mul_scalar->add with no external/pre-segment source) is a legal
  // OV model -- ov::Model never requires a non-empty ParameterVector
  // (openvino/core/src/model.cpp has no such assertion), and the CPU plugin
  // compiles Constant/Result-only graphs by folding them to their Result(s)
  // at compile time. The only hard requirement is at least one output: a
  // segment with no results could never have been admitted in the first
  // place, since every GraphSegment carries >=1 externally visible output
  // slot (computeExternallyVisibleOutputSlots above). Admission
  // (ovSegmentRejection) does not reject a segment for having zero external
  // operands, so neither does build. dispatch.kind's resolved RowProgramKind
  // and its *RowAdmissionReason/describe*Contract predicates decide whether a
  // CONSTANT_GENERATION op may be embedded as an OV Constant.
  if (results.empty()) {
    result.declineReason = "island [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) +
                            "] produced an empty model (params=" + std::to_string(params.size()) +
                            ", results=" + std::to_string(results.size()) + ")";
    DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
    return result;
  }

  ov::ParameterVector modelParams = params;
  modelParams.insert(modelParams.end(), runtimeParams.begin(), runtimeParams.end());

  // The Snippets register-pressure cuts and fusion groups, once per island now that every Result exists
  // (sweepOpenVinoIsland), before the topology lookup so every island reports its slots' cuts.
  double ovSweepMs = 0.0;
  {
    const auto sweepT0 = profileOvBuild ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<std::shared_ptr<void>> sweepRoots;
    sweepRoots.reserve(results.size() + modelParams.size());
    for (const auto& resultNode : results) sweepRoots.push_back(ovWrap(resultNode->output(0)));
    for (const auto& parameter : modelParams) sweepRoots.push_back(ovWrap(parameter->output(0)));
    result.registerPressureCutsBySlot = sweepOpenVinoIsland(slotEmissions, sweepRoots);
    if (profileOvBuild) {
      ovSweepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sweepT0).count();
    }
  }

  // Build the model — check topology cache first to share CompiledModels
  // across segments with identical op structure (e.g. transformer layers).
  try {
    uint64_t topoHash = 0;
    const std::string topologyKey = computeIslandTopologyKey(
        slots, startSlot, endSlot, externalInputs, numExternalInputs,
        outputSlots, totalOutputSlots, inputSourceMap, inputIsBandBound, slotControlInputs, outputSourceMap,
        result.centralDispatches, topoHash);

    std::shared_ptr<OvArtifact> sharedArtifact;
    {
      std::lock_guard<std::mutex> lock(modelCacheMtx_);
      auto it = modelCache_.find(topologyKey);
      if (it != modelCache_.end()) sharedArtifact = it->second.lock();
      if (sharedArtifact) sharedArtifact->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
      // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, openvino): the shared compiled-model cache, keyed by the
      // island's topology content.
      kernelspec::witnessDelegatedSharedLookup(kernelspec::kEngineOpenVino, startSlot, endSlot, topoHash,
                                               sharedArtifact != nullptr);
    }
    // Offline bundle generation publishes the blob behind every island it returns, an in-process share included.
    if (sharedArtifact && request != nullptr && !request->artifactOutputDirectory.empty()) {
      std::string exportFailure;
      if (!exportIslandArtifact(*sharedArtifact, request->artifactOutputDirectory, exportFailure))
        OPENVINO_THROW("OpenVinoGraphBackend: bundle export of a shared island failed: ", exportFailure);
    }

    double ovPreCompileMs = 0.0;
    double ovCompileMs = 0.0;
    size_t ovNodeCount = 0;
    const char* ovSourceName = "mem_cache";
    if (!sharedArtifact) {
      auto model = std::make_shared<ov::Model>(results, modelParams, "dsp_segment");
      // The compile step the emission probe also takes (compileIslandModel), under
      // the precision this island's own central dispatches decide
      // (islandPrecision, one of islandPrecisionsOf for each of them -- the set
      // the probe compiled every row under).
      const ov::element::Type precision = islandPrecision(result.centralDispatches);
      ModelSource source = ModelSource::COMPILED;
      std::string artifactKey;
      const auto ovCompileT0 = profileOvBuild ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (profileOvBuild) {
        ovPreCompileMs = std::chrono::duration<double, std::milli>(ovCompileT0 - ovBuildT0).count();
        ovNodeCount = model->get_ops().size();
      }
      auto compiledModel = compileIslandModel(
          model, precision,
          request != nullptr ? request->compilationPolicy() : GraphCompilationPolicy::standaloneEagerOp(),
          request != nullptr ? request->deviceCompilationCacheDirectory : std::string(), "island", &source,
          &artifactKey);
      if (profileOvBuild) {
        ovCompileMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ovCompileT0).count();
        ovSourceName = source == ModelSource::COMPILED
                           ? "compiled"
                           : (source == ModelSource::BUNDLE ? "bundle" : "cache");
      }
      const bool imported = source != ModelSource::COMPILED;
      // loaded_from_cache=1: imported from the compiled-model tier or a bundle (OPENVINO_MODEL_ARTIFACT names which).
      DSP_DIAG(COMPILE, "OPENVINO_MODEL_CACHE compiler_patch=%s loaded_from_cache=%d config=%s",
               SD_OPENVINO_COMPILER_PATCH_ID, static_cast<int>(imported),
               compileConfigFingerprint(precision).c_str());
      logOpenVinoRuntimeModel(compiledModel, startSlot, endSlot);
      sharedArtifact = std::make_shared<OvArtifact>();
      sharedArtifact->compiled = std::make_shared<ov::CompiledModel>(compiledModel);
      sharedArtifact->request = std::make_shared<ov::InferRequest>(sharedArtifact->compiled->create_infer_request());
      sharedArtifact->artifactKey = artifactKey;
      sharedArtifact->precision = precision;
      sharedArtifact->dispatches = std::move(result.centralDispatches);
      static std::atomic<uint64_t> nextArtifact{1};
      sharedArtifact->identity = std::string("openvino/") + SD_OPENVINO_COMPILER_PATCH_ID + "/" +
          std::to_string(topoHash) + "/" + std::to_string(nextArtifact.fetch_add(1));
      sharedArtifact->publish(imported ? kernelspec::CentralLaneEvidenceStage::CACHE_REUSED :
                                          kernelspec::CentralLaneEvidenceStage::COMPILED);
      {
        std::lock_guard<std::mutex> lock(modelCacheMtx_);
        for (auto entry = modelCache_.begin(); entry != modelCache_.end();) {
          entry = entry->second.expired() ? modelCache_.erase(entry) : std::next(entry);
        }
        modelCache_[topologyKey] = sharedArtifact;
      }
      DSP_DIAG(COMPILE, "OpenVINO: compiled island [%d-%d] with %zu params, %zu results (hash=0x%llx)",
               startSlot, endSlot, modelParams.size(), results.size(), (unsigned long long)topoHash);
    }

    result.artifact = sharedArtifact;
    result.centralDispatches.clear();
    result.compiled = sharedArtifact->compiled;
    result.request = sharedArtifact->request;
    result.inputSlotMap = inputSourceMap;
    result.inputIsImmutable = inputIsImmutable;
    result.inputIsWeightVariable = inputIsWeightVariable;
    result.inputIsBandBound = inputIsBandBound;
    result.inputIsBandWideStorage = inputIsBandWideStorage;
    result.outputSlotMap = outputSourceMap;
    result.inputPhysicalOrder = inputPhysicalOrders;
    result.outputPhysicalOrder = outputPhysicalOrders;
    result.outputIsBandWideStorage = outputIsBandWideStorage;
    result.outputIsRoundedAnchor = outputIsRoundedAnchor;
    try {
      std::shared_ptr<const OvArtifactBuildMeta> cachedBuildMeta = findOvArtifactBuildMeta(sharedArtifact->identity);
      if (cachedBuildMeta) {
        result.outputAliasesInputIdx = cachedBuildMeta->outputAliasesInputIdx;
        result.outputSharesResultIdx = cachedBuildMeta->outputSharesResultIdx;
      } else {
        const std::shared_ptr<const ov::Model> runtimeModel = result.compiled->get_runtime_model();
        result.outputAliasesInputIdx = ovPassThroughOutputInputs(*result.compiled, runtimeModel);
        result.outputSharesResultIdx = ovSharedEdgeOutputs(*result.compiled, runtimeModel, result.outputAliasesInputIdx);
        auto meta = std::make_shared<OvArtifactBuildMeta>();
        meta->outputAliasesInputIdx = result.outputAliasesInputIdx;
        meta->outputSharesResultIdx = result.outputSharesResultIdx;
        meta->relativeRegisterPressureCuts.reserve(result.registerPressureCutsBySlot.size());
        for (const auto& entry : result.registerPressureCutsBySlot) {
          meta->relativeRegisterPressureCuts.emplace_back(entry.first - startSlot, entry.second);
        }
        storeOvArtifactBuildMeta(sharedArtifact->identity, std::move(meta));
      }
    } catch (const ov::Exception&) {
      throw;
    } catch (const std::exception& e) {
      result.request.reset();
      result.compiled.reset();
      result.artifact.reset();
      result.declineReason = "island [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) +
                             "] has no readable pass-through classification: " + e.what();
      DSP_DIAG(COMPILE, "OpenVINO: %s", result.declineReason.c_str());
      return result;
    }
    if (profileOvBuild) {
      const double ovTotalMs =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ovBuildT0).count();
      const double ovPostMs = std::max(0.0, ovTotalMs - ovPreCompileMs - ovCompileMs);
      std::string opSummary;
      if (ovNodeCount > 200) {
        for (int s = startSlot; s <= endSlot; ++s) {
          if (!opSummary.empty()) opSummary += ',';
          opSummary += std::to_string(s) + ':' + slots[s].ident.opName;
        }
      }
      DSP_DIAG(TIMING,
               "ov_build_island_profile seg=[%d-%d] nodes=%zu total_ms=%.2f pre_ms=%.2f sweep_ms=%.2f compile_import_ms=%.2f post_ms=%.2f source=%s ops=%s",
               startSlot, endSlot, ovNodeCount, ovTotalMs, ovPreCompileMs, ovSweepMs, ovCompileMs, ovPostMs, ovSourceName,
               opSummary.c_str());
    }
    for (size_t o = 0; o < result.outputAliasesInputIdx.size(); ++o)
      if (result.outputAliasesInputIdx[o] >= 0)
        DSP_DIAG(COMPILE, "OpenVINO: island [%d-%d] output[%zu] is the plugin's pass-through of input[%d]; "
                 "runIsland copies it from that input's bound array",
                 startSlot, endSlot, o, result.outputAliasesInputIdx[o]);
    for (size_t o = 0; o < result.outputSharesResultIdx.size(); ++o)
      if (result.outputSharesResultIdx[o] >= 0)
        DSP_DIAG(COMPILE, "OpenVINO: island [%d-%d] output[%zu] reads the same runtime edge as output[%d]; "
                 "runIsland copies it from that output's tensor",
                 startSlot, endSlot, o, result.outputSharesResultIdx[o]);
  } catch (const ov::Exception& e) {
    // Request construction can fail after a model compiled successfully.
    // Never publish a half-initialized island as runnable in that case.
    result.request.reset();
    result.compiled.reset();
    result.artifact.reset();
    result.declineReason = "island [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) +
                            "] refused by OpenVINO's compile_model: " + e.what();
    DSP_DIAG(COMPILE, "OpenVINO: compile_model FAILED island[%d-%d] (%zu params, %zu results)",
             startSlot, endSlot, params.size(), results.size());
    dspDiagLogFullText("compile_model FAILED", startSlot, endSlot, e.what());
  }

  return result;
}

// ─── compileSegment ─────────────────────────────────────────────────────────

bool OpenVinoGraphBackend::compileSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey,
    int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {
  return compileSegmentWith(nullptr, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                            shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

bool OpenVinoGraphBackend::compileSegment(
    const GraphBackendRequest& request,
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey, int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {
  return compileSegmentWith(&request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                            shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

bool OpenVinoGraphBackend::compileSegmentWith(
    const GraphBackendRequest* request,
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey,
    int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledSegment>(
        seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> executionLock(*existing->executionMtx);
    bool hasNewlyFrozenIslandSlot = false;
    if (existing->valid && slots != nullptr && (request == nullptr || !request->explicitSegmentOverride)) {
      for (const auto& island : existing->ovIslands) {
        for (int s = island.startSlot; s <= island.endSlot; ++s) {
          if (slots[s].frozenConstantSlot()) {
            hasNewlyFrozenIslandSlot = true;
            break;
          }
        }
        if (hasNewlyFrozenIslandSlot) break;
      }
    }
    if (existing->valid && !hasNewlyFrozenIslandSlot) {
      // Offline bundle generation publishes every island's blob, also when the segment was compiled earlier.
      if (request != nullptr && !request->artifactOutputDirectory.empty()) {
        for (auto& island : existing->ovIslands) {
          std::string exportFailure;
          if (island.artifact &&
              !exportIslandArtifact(*island.artifact, request->artifactOutputDirectory, exportFailure)) {
            DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: bundle export failed: %s",
                     seg.def.startSlot, seg.def.endSlot, exportFailure.c_str());
            return false;
          }
        }
      }
      lastCompilationAudit_.set(existing->compilationAudit);
      for (auto& island : existing->ovIslands)
        if (island.artifact) island.artifact->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
      kernelspec::witnessDelegatedSegmentLookup(kernelspec::kEngineOpenVino, &seg, seg.def.startSlot, seg.def.endSlot,
                                                shapeKey, true);
      return true;
    }
  }

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, openvino): the segment's own islands missed.
  kernelspec::witnessDelegatedSegmentLookup(kernelspec::kEngineOpenVino, &seg, seg.def.startSlot, seg.def.endSlot,
                                            shapeKey, false);

  auto compiled = std::make_shared<CompiledSegment>();
  compiled->shapeKey = shapeKey;

  const int segStart = seg.def.startSlot;
  const int segEnd   = seg.def.endSlot;

  // Every decline publishes its audit, so the plan names the rejected slots
  // and why (describeRejectedLowering) instead of a stale or empty audit.
  auto publishAudit = [&]() { lastCompilationAudit_.set(compiled->compilationAudit); };
  auto declineAtSlot = [&](int slotIndex, const std::string& reason) -> bool {
    CompilationAuditEntry audit;
    audit.slotIndex = slotIndex;
    audit.opName = slots[slotIndex].ident.opName;
    audit.reason = reason;
    compiled->compilationAudit.push_back(audit);
    publishAudit();
    throw std::runtime_error("OpenVINO admitted slot " + std::to_string(slotIndex) +
                             " but its build contract failed: " + reason);
  };
  // Publish this build's (still empty) audit before anything can throw: an
  // island build that throws must not leave the previous segment's audit to be
  // reported as this one's.
  publishAudit();

  // This segment's own central dispatch, one kernelspec::dispatchSlot per
  // slot, computed once for the admission scan below.
  std::unordered_map<int, kernelspec::RowDispatch> segmentDispatch;
  {
    struct OvShapeMemoGuard {
      explicit OvShapeMemoGuard(const NativeSlot* s) : active_(s != nullptr) {
        if (active_) kernelspec::beginBuildSegmentsShapeMemo(s);
      }
      ~OvShapeMemoGuard() {
        if (active_) kernelspec::endBuildSegmentsShapeMemo();
      }
      bool active_;
    } memoGuard(slots);
    for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
      kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(openVinoCpuDeviceProfile_, slots, slotIndex,
                                                                  totalSlots, outputSlots, totalOutputSlots,
                                                                  externalInputs, numExternalInputs);
      // The admission scan below probes under the plan's artifact policy, as central admission did.
      if (request != nullptr) dispatch.slot.compilation = request->compilationPolicy();
      segmentDispatch.emplace(slotIndex, std::move(dispatch));
    }
  }

  // Scan the segment and identify contiguous OV-compilable ranges vs native ranges.
  // A slot is "native" when openVinoMappingRejection declines it on this lane
  // -- its operand storage and compute types included (the lane table's
  // holds* declarations and bindTypes, ADR-0141) -- or when it is an index read
  // over an operand that may be dynamic (below); otherwise it's
  // OV-compilable. Framework elementwise fusion remains atomic: a native fused
  // tail skips because its head executes the complete chain.  If any member is
  // native, assign the complete chain to the native range rather than leaving
  // a stale tail output.
  std::vector<bool> nativeSlot(
      static_cast<size_t>(segEnd - segStart + 1), false);
  std::vector<std::string> nativeReason(
      static_cast<size_t>(segEnd - segStart + 1));
  for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
    const size_t local = static_cast<size_t>(slotIndex - segStart);
    // Frozen constant slots (e.g. tied lm_head 1.02 GB permute or weight casts)
    // never change between decode steps. Route them to NativeSlotExecutor so
    // executeSegmentSlotBySlot skips them in O(1) once populated instead of
    // compiling and re-executing them inside an OpenVINO island every token.
    if (slots[slotIndex].frozenConstantSlot() &&
        (request == nullptr || !request->explicitSegmentOverride)) {
      nativeSlot[local] = true;
      nativeReason[local] = "frozen-constant";
      continue;
    }
    const kernelspec::RowDispatch& dispatch = segmentDispatch.at(slotIndex);
    const std::string reason =
        OpenVinoGraphBackend::openVinoMappingRejection(slots[slotIndex], dispatch);
    if (reason.empty()) {
      continue;
    }
    DSP_DIAG(COMPILE, "OpenVINO: slot %d '%s' runs natively: %s", slotIndex,
             slots[slotIndex].ident.opName.c_str(), reason.c_str());
    nativeSlot[local] = true;
    nativeReason[local] = "admission: " + reason;
  }
  // ADR-0184 admission == build: an index read builds its positions from the
  // framework shapes at build, which a dynamic operand's later extents would
  // leave stale, so emitOpenVinoDispatch refuses to build one. The segment's own
  // dynamism prediction (ovSegmentMayBeDynamic, a conservative superset of the
  // dynamism buildIsland gives its Parameters) is asked once, only for a
  // segment that holds an index read, and a slot it flags is this segment's
  // native range, not an island member.
  {
    const auto readsByIndex = [&](int slotIndex) {
      const kernelspec::RowDispatch& dispatch = segmentDispatch.at(slotIndex);
      return !nativeSlot[static_cast<size_t>(slotIndex - segStart)] &&
             dispatch.kind == kernelspec::RowProgramKind::MAP && dispatch.map.indexRead.present;
    };
    bool holdsIndexRead = false;
    for (int slotIndex = segStart; slotIndex <= segEnd && !holdsIndexRead; ++slotIndex)
      holdsIndexRead = readsByIndex(slotIndex);
    if (holdsIndexRead) {
      const std::unordered_set<int> dynamicSources =
          ovSegmentMayBeDynamic(openVinoCpuDeviceProfile_, slots, segStart, segEnd, mapOutputProducers(slots, segEnd),
                                externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
        if (!readsByIndex(slotIndex)) continue;
        for (int inp = 0; inp < slots[slotIndex].wiring.numInputs; ++inp) {
          if (dynamicSources.count(slots[slotIndex].wiring.inputSourceIndices[inp]) == 0) continue;
          const std::string reason =
              "a dynamic operand leaves the positions its index read is built with stale";
          DSP_DIAG(COMPILE, "OpenVINO: slot %d '%s' runs natively: %s", slotIndex,
                   slots[slotIndex].ident.opName.c_str(), reason.c_str());
          const size_t local = static_cast<size_t>(slotIndex - segStart);
          nativeSlot[local] = true;
          nativeReason[local] = "admission: " + reason;
          break;
        }
      }
    }
  }
  for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
    const FusedChain& chain = slots[slotIndex].fusedChain;
    if (!chain.isFusedChainHead || chain.fusedChainLength < 2) continue;

    bool chainNative = false;
    for (int chainIndex = 0; chainIndex < chain.fusedChainLength; ++chainIndex) {
      const int chainSlot = chain.fusedChainSlots[chainIndex];
      if (chainSlot < segStart || chainSlot > segEnd) {
        DSP_DIAG(COMPILE,
                 "OpenVINO: fused chain head=%d crosses segment [%d-%d] "
                 "at slot=%d; rejecting partial-chain lowering",
                 slotIndex, segStart, segEnd, chainSlot);
        return declineAtSlot(slotIndex, "fused chain crosses the segment at slot " + std::to_string(chainSlot));
      }
      chainNative = chainNative ||
          nativeSlot[static_cast<size_t>(chainSlot - segStart)];
    }
    if (!chainNative) continue;

    DSP_DIAG(COMPILE,
             "OpenVINO: fused chain head=%d length=%d contains a native "
             "operation; assigning the complete chain to native execution",
             slotIndex, chain.fusedChainLength);
    for (int chainIndex = 0; chainIndex < chain.fusedChainLength; ++chainIndex) {
      const int chainSlot = chain.fusedChainSlots[chainIndex];
      nativeSlot[static_cast<size_t>(chainSlot - segStart)] = true;
    }
  }

  int s = segStart;
  while (s <= segEnd) {
    if (nativeSlot[static_cast<size_t>(s - segStart)]) {
      // Start a native range — extend until an OV-compilable op
      int nativeStart = s;
      while (s <= segEnd &&
             nativeSlot[static_cast<size_t>(s - segStart)]) {
        // Build audit entry for native slot
        CompilationAuditEntry audit;
        audit.slotIndex = s;
        audit.opName = slots[s].ident.opName;
        audit.wasCompiled = false;
        audit.isNativeHandled = true;
        const std::string& reason =
            nativeReason[static_cast<size_t>(s - segStart)];
        audit.reason = !reason.empty()
                           ? reason
                           : "fused chain assigned atomically to native execution";
        compiled->compilationAudit.push_back(audit);
        s++;
      }
      int nativeEnd = s - 1;
      int nativeIdx = static_cast<int>(compiled->nativeRanges.size());
      compiled->nativeRanges.push_back({nativeStart, nativeEnd});
      compiled->executionSchedule.push_back({true, nativeIdx});
      DSP_DIAG(COMPILE, "OpenVINO: native range [%d-%d]", nativeStart, nativeEnd);
    } else {
      // Start an OV island — extend until a native range. Every member's
      // central program NARROWs its result to storage inside the graph, so a
      // narrow product is rounded before any island consumer reads it.
      // A slot whose output the lane holds only as its wide value
      // (openVinoOutputIsRounded) ends the island: its consumers read the
      // value runIsland rounded into storage, never the wide one.
      int islandStart = s;
      while (s <= segEnd &&
             !nativeSlot[static_cast<size_t>(s - segStart)]) {
        const kernelspec::RowDispatch& dispatch = segmentDispatch.at(s);
        bool rounded = false;
        for (size_t output = 0; output < dispatch.slot.outputs.size(); ++output)
          rounded = rounded || openVinoOutputIsRounded(dispatch, output);
        s++;
        if (rounded) break;
      }
      int islandEnd = s - 1;

      // An OpenVINO node refusing the emitted graph declines the segment; a
      // libnd4j THROW (admitted op emitted no node, ...) is a bug and propagates.
      OvIsland island;
      try {
        const ScopedPrecomputedIslandDispatch dispatchGuard(&segmentDispatch);
        island = buildIsland(slots, islandStart, islandEnd,
                             externalInputs, numExternalInputs,
                             outputSlots, totalOutputSlots,
                             totalSlots, requestedOutputSlotIndices,
                             numRequestedOutputs, request);
      } catch (const ov::Exception& e) {
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] refused by OpenVINO", islandStart, islandEnd);
        dspDiagLogFullText("buildIsland refused", islandStart, islandEnd, e.what());
        return declineAtSlot(islandStart, "OpenVINO refused island [" + std::to_string(islandStart) + "-" +
                                              std::to_string(islandEnd) + "]: " + e.what());
      }

      bool islandOk = (island.compiled != nullptr && island.request != nullptr);

      // Build audit entries for slots in this island
      for (int sl = islandStart; sl <= islandEnd; sl++) {
        CompilationAuditEntry audit;
        audit.slotIndex = sl;
        audit.opName = slots[sl].ident.opName;
        if (!islandOk) {
          // Every buildIsland path that returns without a compiled model and an
          // infer request sets declineReason (empty model, a boundary output with
          // no producer node, a narrow-dtype output mismatch, OpenVINO's
          // compile_model refusal); an island without one is a buildIsland bug.
          if (island.declineReason.empty()) {
            const std::string message = "OpenVINO: buildIsland returned island [" + std::to_string(islandStart) +
                                        "-" + std::to_string(islandEnd) + "] uncompiled without a decline reason";
            THROW_EXCEPTION(message.c_str());
          }
          audit.reason = island.declineReason;
        } else {
          audit.wasCompiled = true;
          const auto cutIt = island.registerPressureCutsBySlot.find(sl);
          if (cutIt != island.registerPressureCutsBySlot.end()) audit.registerPressureCuts = cutIt->second;
        }
        compiled->compilationAudit.push_back(audit);
      }

      if (!islandOk) {
        DSP_DIAG(COMPILE, "OpenVINO: island [%d-%d] failed to compile", islandStart, islandEnd);
        publishAudit();
        throw std::runtime_error("OpenVINO admitted island [" + std::to_string(islandStart) + "-" +
                                 std::to_string(islandEnd) + "] but its build failed: " + island.declineReason);
      }

      int islandIdx = static_cast<int>(compiled->ovIslands.size());
      compiled->ovIslands.push_back(std::move(island));
      compiled->executionSchedule.push_back({false, islandIdx});
      DSP_DIAG(COMPILE, "OpenVINO: OV island [%d-%d] compiled (island %d)",
               islandStart, islandEnd, islandIdx);
    }
  }

  // Segment is valid if at least one OV island compiled successfully, OR every
  // slot in the segment was a sealed frozenConstantSlot() delegated to the O(1)
  // native skip path (so zero OV islands are needed or compiled).
  bool allSlotsFrozenConstant = (segEnd >= segStart);
  for (int slotIndex = segStart; slotIndex <= segEnd && allSlotsFrozenConstant; ++slotIndex) {
    if (!slots[slotIndex].frozenConstantSlot()) allSlotsFrozenConstant = false;
  }
  compiled->valid = !compiled->ovIslands.empty() || allSlotsFrozenConstant;
  if (!compiled->valid) {
    // With no island the segment is declined, so each slot's native reason is
    // why: a rejection, not native handling inside an island.
    for (auto& audit : compiled->compilationAudit) audit.isNativeHandled = false;
  }
  publishAudit();

  if (!compiled->valid) {
    DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: no OV islands compiled",
             segStart, segEnd);
    throw std::runtime_error("OpenVINO admitted segment [" + std::to_string(segStart) + "-" +
                             std::to_string(segEnd) + "] but produced no compiled island");
  }

  DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: SUCCESS islands=%d nativeRanges=%d",
           segStart, segEnd, (int)compiled->ovIslands.size(),
           (int)compiled->nativeRanges.size());

  compiledArtifacts_.publish(compiled);
  seg.compilationAudit = compiled->compilationAudit;
  seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);

  seg.def.shapeKeyState.markCompiled(shapeKey);
  return true;
}

// ─── executeSegment ─────────────────────────────────────────────────────────

// ADR-0144: entry point the plan actually calls for a segment whose
// resolvedGraphBackendPolicy.supportsDataDependentExtents is true (this
// backend's planningPolicy() opts in). Stashes the resizer thread-locally,
// mirroring setNativeSlotExecutor/nativeExecutor_ above, around the real
// (request-less) executeSegment() -- the post-infer output handling below
// reads dynamicOutputResizer_ to report a data-dependent output's actual
// shape instead of failing closed on a capacity mismatch.
Status OpenVinoGraphBackend::executeSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream,
    DynamicOutputResizer* dynamicOutputResizer) {
  (void)request;
  dynamicOutputResizer_ = dynamicOutputResizer;
  Status status;
  try {
    status = executeSegment(seg, slots, externalInputs, numExternalInputs,
                            outputSlots, totalOutputSlots, stream);
  } catch (...) {
    dynamicOutputResizer_ = nullptr;
    throw;
  }
  dynamicOutputResizer_ = nullptr;
  return status;
}

Status OpenVinoGraphBackend::executeSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {

  if (seg.compiledGraphBackendArtifactOwner != this ||
      !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "OpenVINO: seg[%d-%d] has no owned compiled artifact",
             seg.def.startSlot, seg.def.endSlot);
    return Status::BAD_GRAPH;
  }
  auto compiledHandle = std::static_pointer_cast<CompiledSegment>(
      seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(*compiledHandle->executionMtx);
  // shapeKey-only validity: safe because every operand tensor is re-bound
  // from the live externalInputs/outputSlots arrays on each infer() call
  // below, not cached inside CompiledSegment. Any future cross-execution
  // pointer/handle cache here must gate on seg.exec.needsArgRefresh()
  // (GraphSegmentExec, NativeDynamicShapePlan.h ~1426-1486) rather than a
  // new private staleness flag.
  if (!compiledHandle->valid ||
      compiledHandle->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != compiledHandle->shapeKey) {
    DSP_DIAG(EXECUTE, "OpenVINO: seg[%d-%d] has stale compiled artifact",
             seg.def.startSlot, seg.def.endSlot);
    return Status::BAD_GRAPH;
  }

  auto& compiled = *compiledHandle;
  const bool segNeedsArgRefresh = seg.exec.needsArgRefresh();
  auto fail = [&](const std::string& reason, Status status = Status::KERNEL_FAILURE) {
    const std::string message =
        reason + " [OpenVINO segment " +
        std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) +
        ", status=" + statusName(status) + " (" +
        std::to_string(static_cast<int>(status)) + ")]";
    safeSetErrorContext(static_cast<int>(status), message.c_str());
    return status;
  };

  // Lazy pre-segment frozen constant output table: populated only if an island
  // input actually enters the promoted/staged/wide-storage branch (e.g. FP16
  // model weights). FP32 zero-copy decode avoids scanning [0..seg.def.endSlot]
  // on every segment.
  std::vector<uint8_t> frozenPreSegOutputs;
  bool frozenPreSegBuilt = false;
  auto isFrozenPreSegOutput = [&](int srcIdx) -> bool {
    if (srcIdx < 0) return false;
    if (!frozenPreSegBuilt) {
      frozenPreSegBuilt = true;
      if (slots != nullptr && seg.def.endSlot >= 0) {
        frozenPreSegOutputs.reserve(static_cast<size_t>(seg.def.endSlot) + 1);
        for (int s = 0; s <= seg.def.endSlot; ++s) {
          if (!slots[s].frozenConstantSlot()) continue;
          for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
            const int outIdx = slots[s].wiring.outputSlotIndices[o];
            if (outIdx >= 0) {
              if (static_cast<size_t>(outIdx) >= frozenPreSegOutputs.size()) {
                frozenPreSegOutputs.resize(static_cast<size_t>(outIdx) + 1, 0);
              }
              frozenPreSegOutputs[static_cast<size_t>(outIdx)] = 1;
            }
          }
        }
      }
    }
    return static_cast<size_t>(srcIdx) < frozenPreSegOutputs.size() &&
           frozenPreSegOutputs[static_cast<size_t>(srcIdx)] != 0;
  };

  const bool profileTiming = DSP_DIAG_ENABLED(TIMING) &&
                             (seg.exec.executionCount == 1 || seg.exec.executionCount == 4) &&
                             !compiled.executionSchedule.empty();
  double profTotalInferMs = 0.0;
  double profTotalIslandMs = 0.0;
  double profTotalNativeMs = 0.0;
  double profTotalInBindMs = 0.0;
  double profTotalOutBindMs = 0.0;
  double profTotalPostMs = 0.0;
  int profStageHits = 0;
  int profStageMisses = 0;
  struct OvIslandTiming {
    int startSlot = 0;
    int endSlot = 0;
    double totalMs = 0.0;
    double inferMs = 0.0;
    int stageMisses = 0;
  };
  std::vector<OvIslandTiming> profIslands;
  if (profileTiming) profIslands.reserve(compiled.ovIslands.size());

  auto runIsland = [&](OvIsland& island) -> Status {
    // Fast skip if every slot in this island was sealed as frozenConstantSlot() after
    // warmup compile and every island output is already populated.
    if (slots != nullptr && !island.outputSlotMap.empty()) {
      bool allFrozen = true;
      for (int s = island.startSlot; s <= island.endSlot; ++s) {
        if (!slots[s].frozenConstantSlot()) {
          allFrozen = false;
          break;
        }
      }
      if (allFrozen) {
        bool allPopulated = true;
        for (int outIdx : island.outputSlotMap) {
          if (outIdx < 0 || outIdx >= totalOutputSlots || outputSlots[outIdx] == nullptr) {
            allPopulated = false;
            break;
          }
        }
        if (allPopulated) {
          if (island.artifact) island.artifact->publish(kernelspec::CentralLaneEvidenceStage::EXECUTED);
          return Status::OK;
        }
      }
    }
    auto ovDtype = [](DataType dt) { return mapDataType(dt); };
    std::unique_lock<std::mutex> inferLock;
    if (island.artifact) inferLock = std::unique_lock<std::mutex>(island.artifact->inferMtx);
    auto& compiledModel = *island.compiled;
    const std::shared_ptr<const OvArtifactPortMeta> portMeta =
        island.artifact != nullptr
            ? getOvArtifactPortMeta(island.artifact.get(), island.artifact->identity, compiledModel,
                                    island.artifact->dispatches)
            : nullptr;
    const bool islandHasStorageView =
        portMeta != nullptr ? portMeta->hasStorageViewOperand : (island.artifact != nullptr);

    // When multiple decode-sized static islands share one topology-reused
    // OvArtifact (e.g. 30 identical transformer layers), give each island its
    // own InferRequest lazily on first execution. The CompiledModel's Graph
    // stays shared; set_tensor() below immediately replaces & frees any
    // default init_tensor() allocations so steady-state overhead is ~KB while
    // allowing each layer to keep its zero-copy external pointers bound across
    // decode steps without 90x per-token set_tensor() churn.
    if (island.artifact != nullptr && island.request == island.artifact->request &&
        island.request.use_count() > 2 && portMeta != nullptr && portMeta->allOutputsStatic &&
        portMeta->totalStaticOutputBytes <= (4ULL * 1024ULL * 1024ULL) &&
        island.runtimeMembers.empty()) {
      try {
        island.request = std::make_shared<ov::InferRequest>(compiledModel.create_infer_request());
      } catch (const std::exception&) {
        // Keep shared request on any unexpected allocation error.
      }
    }
    auto& request = *island.request;
    const std::shared_ptr<OvBoundRequestState> boundState =
        (island.artifact != nullptr && portMeta != nullptr)
            ? getOvBoundRequestState(island.request.get())
            : nullptr;
    const bool allowReuseBoundPorts =
        boundState != nullptr && !segNeedsArgRefresh && !DSP_DIAG_ENABLED(VERIFY) &&
        island.runtimeMembers.empty() && portMeta->allOutputsStatic;
    if (boundState != nullptr) {
      const bool identityMatches =
          boundState->artifactIdentity == island.artifact->identity &&
          boundState->startSlot == island.startSlot &&
          boundState->endSlot == island.endSlot &&
          boundState->inputs.size() == island.inputSlotMap.size() &&
          boundState->outputs.size() == island.outputSlotMap.size();
      if (!identityMatches || !allowReuseBoundPorts) {
        boundState->artifactIdentity = island.artifact->identity;
        boundState->startSlot = island.startSlot;
        boundState->endSlot = island.endSlot;
        boundState->inputs.assign(island.inputSlotMap.size(), OvBoundPortRecord{});
        boundState->outputs.assign(island.outputSlotMap.size(), OvBoundPortRecord{});
      }
    }
    auto setInputPort = [&](size_t idx, const ov::Tensor& t) {
      if (portMeta != nullptr && idx < portMeta->inputPorts.size()) {
        request.set_tensor(portMeta->inputPorts[idx], t);
      } else {
        request.set_input_tensor(static_cast<int>(idx), t);
      }
    };
    auto setOutputPort = [&](size_t idx, const ov::Tensor& t) {
      if (portMeta != nullptr && idx < portMeta->outputPorts.size()) {
        request.set_tensor(portMeta->outputPorts[idx], t);
      } else {
        request.set_output_tensor(static_cast<int>(idx), t);
      }
    };
    auto getOutputPort = [&](size_t idx) -> ov::Tensor {
      if (portMeta != nullptr && idx < portMeta->outputPorts.size()) {
        return request.get_tensor(portMeta->outputPorts[idx]);
      }
      return request.get_output_tensor(static_cast<int>(idx));
    };

    // Initialize caches on first execution
    if (!island.promotionInitialized) {
      island.cachedPromotedInputs.resize(island.inputSlotMap.size());
      island.promotionInitialized = true;
    }
    if (!island.steadyStateCachesInitialized) {
      island.cachedInputShapes.resize(island.inputSlotMap.size());
      island.cachedOutputShapes.resize(island.outputSlotMap.size());
      island.cachedNarrowedOutputs.resize(island.outputSlotMap.size());
      island.steadyStateCachesInitialized = true;
    }

    // VERIFY: the caller-owned (externally-sourced) inputs' own bytes, hashed
    // at entry, again just before infer() and again after the outputs are
    // copied out, so a write into caller memory is attributed to the stage
    // that made it: before this call, input/output binding, infer(), or the
    // copy-out. Dense arrays only; a stepped view is reported as skipped.
    auto callerInputHashes = [&]() {
      std::vector<std::pair<int, uint64_t>> hashes;
      for (size_t i = 0; i < island.inputSlotMap.size(); i++) {
        const int srcIdx = island.inputSlotMap[i];
        if (srcIdx >= 0) continue;
        NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        uint64_t h = 0;
        // VERIFY-only content hash: reads the host mirror through the observation
        // accessor and only while it is current (INC-a446361bea71); a non-current
        // mirror hashes 0 and is reported SKIPPED, as a stepped view is.
        const void* hostMirror = DSP_HOST_BUF(arr);
        if (hostMirror != nullptr && !arr->isEmpty() && arr->dataBuffer()->isPrimaryActual() &&
            shape::strideDescendingCAscendingF(arr->shapeInfo())) {
          h = 1469598103934665603ULL;
          const auto* p = static_cast<const uint8_t*>(hostMirror);
          const size_t bytes = static_cast<size_t>(arr->lengthOf()) * DataTypeUtils::sizeOf(arr->dataType());
          for (size_t b = 0; b < bytes; ++b) h = (h ^ p[b]) * 1099511628211ULL;
        }
        hashes.emplace_back(static_cast<int>(i), h);
      }
      return hashes;
    };
    const auto logCallerInputHashes = [&](const char* stage,
                                          const std::vector<std::pair<int, uint64_t>>& entry) {
      const auto now = callerInputHashes();
      for (size_t k = 0; k < now.size() && k < entry.size(); k++) {
        const int i = now[k].first;
        NDArray* arr = planSourceArray(island.inputSlotMap[i], externalInputs, numExternalInputs, outputSlots,
                                       totalOutputSlots);
        DSP_DIAG(VERIFY, "OpenVINO: island [%d-%d] caller input[%d] (source %d, buffer %p) %s: %s entry=0x%llx now=0x%llx",
                 island.startSlot, island.endSlot, i, island.inputSlotMap[i],
                 DSP_HOST_BUF(arr), stage,
                 now[k].second == 0 ? "SKIPPED" : (now[k].second == entry[k].second ? "UNCHANGED" : "WRITTEN"),
                 static_cast<unsigned long long>(entry[k].second), static_cast<unsigned long long>(now[k].second));
      }
    };
    std::vector<std::pair<int, uint64_t>> callerInputsAtEntry;
    if (DSP_DIAG_ENABLED(VERIFY)) callerInputsAtEntry = callerInputHashes();

    // BAND_MASK's host-known-operand guard loop (ADR-0145) is gone from here:
    // a BAND_MASK row is an ordinary central dispatch whose tensor bounds are
    // guard-normalized INT32 island inputs (the band-bound loop below), and the
    // plan checked their runtime guard on the host before this call
    // (bandBoundGuardCandidateSlots, checkExternalInputRuntimeGuardsForReplay).
    // ADR-0145 checkIndices host-value guard (FROZEN_CONSTANT/EXTERNAL_INPUT
    // index operands) is gone from here: NativeDynamicShapePlan_segments.cpp's
    // checkExternalInputRuntimeGuardsForReplay already ran this exact check
    // (same two guard cases, same BAD_PARAMS-on-violation contract) from
    // executeSegmentWithGraphBackend before this executeSegment was ever
    // called -- for both first execution and replay, since OpenVINO has no
    // capture/replay lane of its own that could skip that call. A
    // backend-local re-check here would only duplicate it.
    // Set input tensors (zero-copy from NDArray host buffers).
    // Record bound input byte spans on the stack so the output overlap scan
    // avoids O(numOutputs * numInputs) request.get_input_tensor() plugin calls.
    struct BoundInputSpan {
      const uint8_t* begin = nullptr;
      const uint8_t* end = nullptr;
    };
    constexpr size_t kStackInputs = 64;
    BoundInputSpan stackBoundInputs[kStackInputs];
    std::vector<BoundInputSpan> heapBoundInputs;
    const size_t numIslandInputs = island.inputSlotMap.size();
    BoundInputSpan* boundInputs = stackBoundInputs;
    if (numIslandInputs > kStackInputs) {
      heapBoundInputs.resize(numIslandInputs);
      boundInputs = heapBoundInputs.data();
    }
    const auto tInBind0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (size_t i = 0; i < numIslandInputs; i++) {
      int srcIdx = island.inputSlotMap[i];
      NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (!arr) {
        DSP_DIAG(EXECUTE, "OpenVINO: missing input array for source %d", srcIdx);
        return Status::BAD_INPUT;
      }
      const auto modelInputType =
          (portMeta != nullptr && i < portMeta->inputTypes.size())
              ? portMeta->inputTypes[i]
              : compiledModel.input(static_cast<int>(i)).get_element_type();
      if (i < island.inputIsBandBound.size() && island.inputIsBandBound[i]) {
        // The plan checked the row's runtime guard on this value before this call
        // (bandBoundGuardCandidateSlots): negative -- a whole side kept, carried
        // as -1 -- or below the limit the control was admitted under, which is at
        // most INT32_MAX (kernelspec::row_dispatch::positionControlNormalized). The value is
        // read as native reads it (integerScalarAsLong: every integer width, a UINT64 above
        // the signed range saturating); an OpenVINO cast would not. OpenVINO normalizes on the
        // host, so it serves only host-actual bounds: the lane is linked only into the CPU
        // artifact, where every host copy is current, and claims no device record. A bound
        // whose host copy is not current is refused before inference, never read back.
        if (!arr->isActualOnHostSide() || arr->buffer() == nullptr || !isIntegerScalarType(arr->dataType()))
          return fail("OpenVINO guard-normalized band control is not a host-actual integer scalar (it needs the "
                      "device record OpenVINO does not claim): source=" + std::to_string(srcIdx));
        const LongType raw = integerScalarAsLong(arr->buffer(), arr->dataType());
        if (raw > std::numeric_limits<int32_t>::max())
          return fail("OpenVINO guard-normalized band control exceeds the INT32 it was admitted under: source=" +
                      std::to_string(srcIdx) + ", value=" + std::to_string(raw));
        const int32_t bound = raw < 0 ? -1 : static_cast<int32_t>(raw);
        // This is a genuinely live control (it is re-read from the host array
        // every call, including repeated calls on the same island with the
        // array mutated in place between them). Do NOT bind a persistently
        // reused ov::Tensor object here: a CPU-plugin InferRequest is allowed
        // to treat a repeated set_input_tensor() call on the identical Tensor
        // handle as "already registered for this port" and skip re-deriving
        // whatever per-call state it builds from the port (this is exactly
        // the class of staleness this op's F-order/EXTERNAL-bound regression
        // chases: a value-dependent decision surviving a later, different
        // live value on the same compiled island). A fresh small Tensor per
        // call removes that identity-keyed path entirely; the allocation is
        // one scalar int32 and is negligible next to the inference itself.
        ov::Tensor freshBound(ov::element::i32, ov::Shape{});
        std::memcpy(freshBound.data(), &bound, sizeof(bound));
        const auto* fb = static_cast<const uint8_t*>(freshBound.data());
        boundInputs[i] = {fb, fb + freshBound.get_byte_size()};
        if (boundState != nullptr) boundState->inputs[i].buf = nullptr;
        setInputPort(i, freshBound);
        DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] band bound input[%zu] source=%d raw=%lld fed=%d",
                 island.startSlot, island.endSlot, i, srcIdx, static_cast<long long>(raw), bound);
        continue;
      }
      // A storage-view operand reads this array as its same-width signed
      // integer: the Parameter is that view type and the array keeps its own
      // dtype. The island was compiled for exactly this (array dtype, view
      // type) pairing (kernelspec::operandBindsLive over its dispatches), so
      // the bytes bind as they are: no promotion, no numeric staging.
      // Check the view binding before calling ovDtype so view-only types such
      // as FLOAT8 / FLOAT8_E5M2 never fail mapDataType.
      const bool viewInput = islandHasStorageView && island.artifact != nullptr &&
                             ovIslandBindsStorageView(island.artifact->dispatches, arr->dataType(), modelInputType);
      const auto arrType = viewInput ? modelInputType : ovDtype(arr->dataType());
      // oneDNN has no f64/i64/u64 memory descriptor; buildIsland disguised
      // this source as an i32 Parameter with a trailing lane-pair extent (see
      // ovBandWideStorageDtype / OvIsland::inputIsBandWideStorage above). The
      // model/array dtype mismatch below is therefore expected and exempt.
      const bool bandWideStorageInput =
          i < island.inputIsBandWideStorage.size() && island.inputIsBandWideStorage[i];
      // The only representation change an island input admits is the exact
      // f16→f32 parameter promotion chosen by buildIsland.
      const bool promotedInput =
          arrType == ov::element::f16 && modelInputType == ov::element::f32;
      if (modelInputType != arrType && !promotedInput && !bandWideStorageInput && !viewInput) {
        return fail("OpenVINO input dtype differs from the compiled model: source=" +
                    std::to_string(srcIdx) + ", model=" +
                    modelInputType.get_type_name() + ", array=" +
                    arrType.get_type_name());
      }
      const auto& physicalOrder = island.inputPhysicalOrder[i];
      const bool stagedLayout = !ovMatchesPhysicalOrder(arr, physicalOrder);
      if (arr->buffer() == nullptr) {
        if (arr->isEmpty() || arr->lengthOf() == 0) {
          // Empty array — provide a dummy non-null pointer for OV
          static int8_t dummyBuf[8] = {0};
          auto& shape = island.cachedInputShapes[i];
          ovPhysicalShape(arr, physicalOrder, shape);
          if (bandWideStorageInput) shape.push_back(2);
          ov::Tensor emptyTensor(modelInputType, shape, dummyBuf);
          const auto* eb = static_cast<const uint8_t*>(emptyTensor.data());
          boundInputs[i] = {eb, eb + emptyTensor.get_byte_size()};
          if (boundState != nullptr) boundState->inputs[i].buf = nullptr;
          setInputPort(i, emptyTensor);
          continue;
        }
        DSP_DIAG(EXECUTE, "OpenVINO: input array for source %d has NULL buffer (len=%lld)",
                 srcIdx, (long long)arr->lengthOf());
        return fail("OpenVINO input has a null host buffer: source=" +
                    std::to_string(srcIdx) + ", length=" +
                    std::to_string(arr->lengthOf()));
      }
      auto& shape = island.cachedInputShapes[i];
      ovPhysicalShape(arr, physicalOrder, shape);
      if (bandWideStorageInput) {
        // Byte-reinterpret, never a numeric Convert (NDArray::assign casts
        // values; ovStageInput's stagedType parameter is unusable here for
        // the same reason). Mirrors the isConstantInput cache contract below
        // exactly so an immutable source is not restaged every call.
        auto& cached = island.cachedPromotedInputs[i];
        ov::Shape wideShape = shape;
        wideShape.push_back(2);
        const bool isConstantInput =
            isFrozenPreSegOutput(srcIdx) ||
            (i < island.inputIsImmutable.size() && island.inputIsImmutable[i]) ||
            (i < island.inputIsWeightVariable.size() && island.inputIsWeightVariable[i] &&
             isCurrentPlanImmutableWeightExternal(srcIdx));
        if (isConstantInput && cached.lastSourceBuffer == arr->buffer() &&
            cached.tensor && cached.tensor.get_shape() == wideShape) {
          const auto* cb = static_cast<const uint8_t*>(cached.tensor.data());
          const size_t cBytes = cached.tensor.get_byte_size();
          boundInputs[i] = {cb, cb + cBytes};
          if (boundState != nullptr && allowReuseBoundPorts &&
              boundState->inputs[i].buf == cb &&
              boundState->inputs[i].type == modelInputType &&
              boundState->inputs[i].shape == wideShape) {
            // Already bound on this InferRequest
          } else {
            setInputPort(i, cached.tensor);
            if (boundState != nullptr) {
              boundState->inputs[i] = {cb, modelInputType, wideShape, cBytes};
            }
          }
        } else {
          if (!cached.tensor || cached.tensor.get_shape() != wideShape) {
            cached.tensor = ov::Tensor(modelInputType, wideShape);
          }
          ovStageBandWideStorageInput(arr, physicalOrder, cached.tensor);
          cached.lastSourceBuffer = arr->buffer();
          const auto* cb = static_cast<const uint8_t*>(cached.tensor.data());
          const size_t cBytes = cached.tensor.get_byte_size();
          boundInputs[i] = {cb, cb + cBytes};
          if (boundState != nullptr) boundState->inputs[i].buf = nullptr;
          setInputPort(i, cached.tensor);
        }
        continue;
      }

      if (promotedInput || stagedLayout) {
        // Model expects f32 where the NDArray holds f16, or the array does
        // not pack in the compiled physical order. Use the cached staged
        // tensor to avoid per-infer() malloc.
        auto& cached = island.cachedPromotedInputs[i];
        size_t numElems = 1;
        for (auto d : shape) numElems *= d;

        // Skip conversion for immutable SOURCE_CONSTANT externals and for
        // frozen SOURCE_VARIABLE inference weights (not marked mutable via
        // NativeDynamicShapePlan::markExternalInputVariable). Internal output
        // slots (srcIdx >= 0), placeholders, and training/mutated variables
        // re-convert on every call.
        const bool isConstantInput =
            isFrozenPreSegOutput(srcIdx) ||
            (i < island.inputIsImmutable.size() && island.inputIsImmutable[i]) ||
            (i < island.inputIsWeightVariable.size() && island.inputIsWeightVariable[i] &&
             isCurrentPlanImmutableWeightExternal(srcIdx));
        if (isConstantInput && cached.lastSourceBuffer == arr->buffer() &&
            cached.tensor && cached.tensor.get_shape() == shape) {
          if (profileTiming) ++profStageHits;
          const auto* cb = static_cast<const uint8_t*>(cached.tensor.data());
          const size_t cBytes = cached.tensor.get_byte_size();
          boundInputs[i] = {cb, cb + cBytes};
          if (boundState != nullptr && allowReuseBoundPorts &&
              boundState->inputs[i].buf == cb &&
              boundState->inputs[i].type == modelInputType &&
              boundState->inputs[i].shape == shape) {
            // Already bound on this InferRequest
          } else {
            setInputPort(i, cached.tensor);
            if (boundState != nullptr) {
              boundState->inputs[i] = {cb, modelInputType, shape, cBytes};
            }
          }
        } else {
          if (profileTiming) ++profStageMisses;
          // Allocate or reuse the promoted tensor. A dynamic parameter can
          // change shape at a constant element count, so compare shapes.
          if (!cached.tensor || cached.tensor.get_shape() != shape) {
            cached.tensor = ov::Tensor(modelInputType, shape);
          }
          if (stagedLayout) {
            // The packed copy is typed by the ARRAY's dtype over the tensor's
            // memory, so for a storage view assign() moves raw same-width
            // elements (the tensor is the view type, equal width): never a
            // numeric conversion.
            ovStageInput(arr, physicalOrder, cached.tensor,
                         promotedInput ? DataType::FLOAT32 : arr->dataType());
          } else {
            auto* src = static_cast<const ov::float16*>(arr->buffer());
            auto* dst = cached.tensor.data<float>();
            auto convertRange = [src, dst](size_t from, size_t to) {
#if defined(__F16C__) || defined(__AVX2__)
              size_t e = from;
              for (; e + 8 <= to; e += 8) {
                __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + e));
                __m256 f8 = _mm256_cvtph_ps(h8);
                _mm256_storeu_ps(dst + e, f8);
              }
              for (; e < to; e++) dst[e] = static_cast<float>(src[e]);
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
              static const bool hasAvx2F16c =
                  __builtin_cpu_supports("avx2") && cpuSupportsF16c();
              if (hasAvx2F16c) {
                ovConvertF16ToF32Avx2(src, dst, from, to);
              } else {
                for (size_t e = from; e < to; e++) dst[e] = static_cast<float>(src[e]);
              }
#else
              for (size_t e = from; e < to; e++) dst[e] = static_cast<float>(src[e]);
#endif
            };
            if (numElems >= 32768) {
              samediff::Threads::parallel_for(
                  [&convertRange](sd::LongType /*threadId*/, sd::LongType start, sd::LongType stop,
                                  sd::LongType /*inc*/) {
                    convertRange(static_cast<size_t>(start), static_cast<size_t>(stop));
                  },
                  0, static_cast<sd::LongType>(numElems), 1);
            } else {
              convertRange(0, numElems);
            }
          }
          cached.lastSourceBuffer = arr->buffer();
          const auto* cb = static_cast<const uint8_t*>(cached.tensor.data());
          const size_t cBytes = cached.tensor.get_byte_size();
          boundInputs[i] = {cb, cb + cBytes};
          if (boundState != nullptr) boundState->inputs[i].buf = nullptr;
          setInputPort(i, cached.tensor);
        }
      } else {
        // Zero-copy over the live buffer; a storage view binds it under the
        // view's element type (same width, same bytes).
        const auto bindType = viewInput ? modelInputType : arrType;
        const void* liveBuf = arr->buffer();
        if (boundState != nullptr && allowReuseBoundPorts &&
            boundState->inputs[i].buf == liveBuf &&
            boundState->inputs[i].type == bindType &&
            boundState->inputs[i].shape == shape) {
          const auto* lb = static_cast<const uint8_t*>(liveBuf);
          boundInputs[i] = {lb, lb + boundState->inputs[i].byteSize};
        } else {
          ov::Tensor liveTensor(bindType, shape, arr->buffer());
          const auto* lb = static_cast<const uint8_t*>(liveTensor.data());
          const size_t lBytes = liveTensor.get_byte_size();
          boundInputs[i] = {lb, lb + lBytes};
          setInputPort(i, liveTensor);
          if (boundState != nullptr) {
            boundState->inputs[i] = {liveBuf, bindType, shape, lBytes};
          }
        }
      }
    }
    if (profileTiming) {
      profTotalInBindMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tInBind0).count();
    }

    // Set output tensors: zero-copy — wrap the NDArray host buffer directly in
    // an OV tensor. Every Result already has its array's dtype (a narrow one
    // through the central NARROW token; buildIsland declines any other). An
    // array that does not pack in its compiled physical order, or that
    // overlaps a bound input, is staged and copied into the array after infer().
    //
    // Shape selection: use the model output shape when it fits in the NDArray buffer
    // (handles rank differences like [4,1] vs [4]). If the model shape requires MORE
    // elements than the NDArray buffer holds, fall back to the NDArray's own shape
    // to prevent buffer overruns (can happen during frozen execution when the NDArray
    // was allocated for a different shape than the compiled model expects).
    //
    // ADR-0144: a data-dependent-extent output (where_np/NonZero-style) cannot be
    // sized from the NDArray/model PartialShape at all -- its real extent is only
    // known after infer() completes. Resolve once per island, by output index `i`,
    // which outputs are such a case: find the producer NativeSlot within this
    // island's own [startSlot, endSlot] range via its wiring, and check the op-local
    // trait the producer's own addTraits() set (OP_TRAIT_DYNAMIC_OUTPUT_SIZE). No
    // OvIsland-level producer map exists, so this is a direct slot-wiring scan,
    // bounded to this island's slot range, done once rather than per-loop.
    const auto tOutBind0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t numIslandOutputs = island.outputSlotMap.size();
    constexpr size_t kStackOutputs = 32;
    uint8_t stackIsDynamicExtent[kStackOutputs] = {};
    int stackDynProdSlot[kStackOutputs];
    int stackDynProdOutIdx[kStackOutputs];
    uint8_t stackOverlapStaged[kStackOutputs] = {};
    uint8_t stackOverlapsCaller[kStackOutputs] = {};
    uint8_t stackProducerIsPlanView[kStackOutputs] = {};
    const void* stackOutDataPtrs[kStackOutputs] = {};

    std::vector<uint8_t> heapIsDynamicExtent;
    std::vector<int> heapDynProdSlot;
    std::vector<int> heapDynProdOutIdx;
    std::vector<uint8_t> heapOverlapStaged;
    std::vector<uint8_t> heapOverlapsCaller;
    std::vector<uint8_t> heapProducerIsPlanView;
    std::vector<const void*> heapOutDataPtrs;

    uint8_t* isDynamicExtentOutput = stackIsDynamicExtent;
    int* dynamicExtentProducerSlot = stackDynProdSlot;
    int* dynamicExtentProducerOutputIndex = stackDynProdOutIdx;
    uint8_t* overlapStagedOutput = stackOverlapStaged;
    uint8_t* overlapsCallerOwnedInput = stackOverlapsCaller;
    uint8_t* producerIsPlanView = stackProducerIsPlanView;
    const void** outTensorDataPtrs = stackOutDataPtrs;

    if (numIslandOutputs > kStackOutputs) {
      heapIsDynamicExtent.assign(numIslandOutputs, 0);
      heapDynProdSlot.assign(numIslandOutputs, -1);
      heapDynProdOutIdx.assign(numIslandOutputs, -1);
      heapOverlapStaged.assign(numIslandOutputs, 0);
      heapOverlapsCaller.assign(numIslandOutputs, 0);
      heapProducerIsPlanView.assign(numIslandOutputs, 0);
      heapOutDataPtrs.assign(numIslandOutputs, nullptr);
      isDynamicExtentOutput = heapIsDynamicExtent.data();
      dynamicExtentProducerSlot = heapDynProdSlot.data();
      dynamicExtentProducerOutputIndex = heapDynProdOutIdx.data();
      overlapStagedOutput = heapOverlapStaged.data();
      overlapsCallerOwnedInput = heapOverlapsCaller.data();
      producerIsPlanView = heapProducerIsPlanView.data();
      outTensorDataPtrs = heapOutDataPtrs.data();
    } else {
      for (size_t k = 0; k < numIslandOutputs; ++k) {
        stackDynProdSlot[k] = -1;
        stackDynProdOutIdx[k] = -1;
      }
    }
    const auto sharesEarlierResult = [&island](size_t output) {
      return output < island.outputSharesResultIdx.size() && island.outputSharesResultIdx[output] >= 0;
    };
    for (size_t i = 0; i < numIslandOutputs; i++) {
      const int outIdx = island.outputSlotMap[i];
      int producerSlot = -1;
      int producerOutputIndex = -1;
      for (int s = island.startSlot; s <= island.endSlot && producerSlot < 0; s++) {
        const auto& wiring = slots[s].wiring;
        for (int o = 0; o < wiring.numOutputs; o++) {
          if (wiring.outputSlotIndices[o] == outIdx) {
            producerSlot = s;
            producerOutputIndex = o;
            break;
          }
        }
      }
      const bool producerDataDependent = producerSlot >= 0 && slots[producerSlot].hasDynamicOutputSize();
      // A host-shaped extent (kernelspec::hostShapesDataDependentExtent: a segment
      // program, sized by its own shape function over the ids its guard holds on the
      // host) is exact before infer(): size it now through the shared grow step and
      // bind it like any fixed-extent output. Only a compaction extent is left for
      // OpenVINO to report after infer().
      const bool producerHostShaped =
          producerDataDependent && kernelspec::hostShapesDataDependentExtent(slots[producerSlot]);
      if (producerHostShaped) {
        if (dynamicOutputResizer_ == nullptr) {
          return fail("OpenVINO output slot " + std::to_string(outIdx) +
                      " has a host-shaped data-dependent extent but this segment executed without a "
                      "DynamicOutputResizer");
        }
        std::string growReason;
        if (kernelspec::growDataDependentOutputs(kernelspec::kEngineOpenVino, /*deviceOrdinal=*/0, slots, producerSlot,
                                                 producerSlot, externalInputs, numExternalInputs, outputSlots,
                                                 totalOutputSlots, dynamicOutputResizer_, growReason) != Status::OK) {
          return fail("OpenVINO could not size host-shaped output slot " + std::to_string(outIdx) + ": " +
                      growReason);
        }
      }
      isDynamicExtentOutput[i] = (producerDataDependent && !producerHostShaped) ? 1 : 0;
      producerIsPlanView[i] = (producerSlot >= 0 && (slots[producerSlot].slotPhase.isViewProducer ||
                                                     slots[producerSlot].isIdentityOp()))
                                  ? 1
                                  : 0;
      if (isDynamicExtentOutput[i]) {
        dynamicExtentProducerSlot[i] = producerSlot;
        dynamicExtentProducerOutputIndex[i] = producerOutputIndex;
      }
    }

    for (size_t i = 0; i < numIslandOutputs; i++) {
      int outIdx = island.outputSlotMap[i];
      if (outIdx < 0 || outIdx >= totalOutputSlots || !outputSlots[outIdx]) {
        DSP_DIAG(EXECUTE, "OpenVINO: missing output slot %d", outIdx);
        return Status::BAD_OUTPUT;
      }
      NDArray* arr = outputSlots[outIdx];
      // A genuinely empty output legitimately has no host buffer: e.g. a zero-extent
      // dimension that is NOT among a reduction's excluded/reduced axes passes straight
      // through (ShapeUtils::evalReduceShapeInfoEmpty keeps it 0), so the result can
      // still have a 0 in its shape even though every REDUCED axis always collapses to 1
      // under keepDims (reducing a zero-extent axis still writes the op's identity value
      // into the surviving slot -- it is never itself preserved as 0). That is not a
      // missing/failed output; there is simply nothing to copy. Only a non-empty output
      // with a null buffer is a real error.
      const bool outputIsEmpty = arr->isEmpty() || arr->lengthOf() == 0;
      if (arr->buffer() == nullptr && !outputIsEmpty) {
        DSP_DIAG(EXECUTE, "OpenVINO: output slot %d has NULL buffer", outIdx);
        return fail("OpenVINO output has a null host buffer: slot=" +
                    std::to_string(outIdx));
      }

      const auto modelOutType =
          (portMeta != nullptr && i < portMeta->outputTypes.size())
              ? portMeta->outputTypes[i]
              : compiledModel.output(static_cast<int>(i)).get_element_type();
      // A storage-view operand wrote this Result as its same-width signed
      // integer; the array keeps its own dtype and its buffer is bound under
      // the view's element type (ovIslandBindsStorageView). Never converted.
      // Check the view binding before calling ovDtype so view-only types such
      // as FLOAT8 / FLOAT8_E5M2 never fail mapDataType.
      const bool viewOutput = islandHasStorageView && island.artifact != nullptr &&
                              ovIslandBindsStorageView(island.artifact->dispatches, arr->dataType(), modelOutType);
      const auto arrType = viewOutput ? modelOutType : ovDtype(arr->dataType());
      // oneDNN has no f64/i64/u64 memory descriptor; this Result stayed the
      // disguised i32-with-trailing-lane-pair type all the way through the
      // island (see OvIsland::outputIsBandWideStorage / the Result-building
      // comment above). The dtype mismatch below is therefore expected.
      const bool bandWideStorageOutput =
          i < island.outputIsBandWideStorage.size() && island.outputIsBandWideStorage[i];
      // An f32 Result rounded into the array's narrow storage after infer().
      const bool roundedAnchor = i < island.outputIsRoundedAnchor.size() && island.outputIsRoundedAnchor[i];
      if (roundedAnchor && modelOutType != ov::element::f32) {
        return fail("OpenVINO rounded output is not an f32 Result: slot=" + std::to_string(outIdx) +
                    ", model=" + modelOutType.get_type_name());
      }
      if (modelOutType != arrType && !bandWideStorageOutput && !roundedAnchor && !viewOutput) {
        return fail("OpenVINO output dtype differs from the compiled model: slot=" +
                    std::to_string(outIdx) + ", model=" +
                    modelOutType.get_type_name() + ", array=" +
                    arrType.get_type_name());
      }

      if (isDynamicExtentOutput[i]) {
        // ADR-0144: do not pre-bind a host buffer for a data-dependent output --
        // its real extent is unknown until infer() completes. Leave this output
        // unbound so OV allocates its own tensor sized to the actual runtime
        // extent; the post-inference loop below reports that shape back through
        // dynamicOutputResizer_ and copies the data into the (possibly newly
        // resized) NDArray.
        if (boundState != nullptr) boundState->outputs[i].buf = nullptr;
        continue;
      }

      const auto& physicalOrder = island.outputPhysicalOrder[i];
      const bool stagedLayout = !ovMatchesPhysicalOrder(arr, physicalOrder);

      auto& shape = island.cachedOutputShapes[i];
      const bool hasCachedStaticShape =
          portMeta != nullptr && i < portMeta->outputShapeIsStatic.size() &&
          portMeta->outputShapeIsStatic[i] != 0;
      if (bandWideStorageOutput) {
        // The model shape here already carries the trailing lane-pair
        // extent (2x the array's true element count); the generic
        // modelElements-vs-arrElements comparison below does not apply --
        // always derive the wide shape directly from the array's own
        // physical shape instead.
        ovPhysicalShape(arr, physicalOrder, shape);
        shape.push_back(2);
      } else if (hasCachedStaticShape && !outputIsEmpty) {
        const size_t modelElements = portMeta->outputStaticElements[i];
        const size_t arrElements = static_cast<size_t>(arr->lengthOf());
        const size_t bufBytes = arr->getDataBuffer() != nullptr ? arr->getDataBuffer()->getLenInBytes() : 0;
        const size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
        const size_t arrOffset = static_cast<size_t>(arr->offset());
        const size_t bufCapacityElements = elemSize > 0 ? (bufBytes / elemSize) - arrOffset : 0;
        if (modelElements <= arrElements && modelElements <= bufCapacityElements) {
          shape = portMeta->outputStaticShapes[i];
        } else {
          DSP_DIAG(EXECUTE, "OpenVINO: output slot %d model shape exceeds buffer "
                   "(modelElems=%zu arrElems=%zu bufCapElems=%zu) — using NDArray shape",
                   outIdx, modelElements, arrElements, bufCapacityElements);
          ovPhysicalShape(arr, physicalOrder, shape);
        }
      } else if (portMeta != nullptr && i < portMeta->outputShapeIsStatic.size()) {
        ovPhysicalShape(arr, physicalOrder, shape);
      } else {
        auto modelOutputShape = compiledModel.output(static_cast<int>(i)).get_partial_shape();
        if (modelOutputShape.is_static() && !outputIsEmpty) {
          auto modelShape = modelOutputShape.get_shape();
          size_t modelElements = 1;
          for (auto d : modelShape) modelElements *= d;
          size_t arrElements = static_cast<size_t>(arr->lengthOf());
          size_t bufBytes = arr->getDataBuffer() != nullptr ? arr->getDataBuffer()->getLenInBytes() : 0;
          size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
          size_t arrOffset = static_cast<size_t>(arr->offset());
          size_t bufCapacityElements = elemSize > 0 ? (bufBytes / elemSize) - arrOffset : 0;
          if (modelElements <= arrElements && modelElements <= bufCapacityElements) {
            shape = modelShape;
          } else {
            DSP_DIAG(EXECUTE, "OpenVINO: output slot %d model shape exceeds buffer "
                     "(modelElems=%zu arrElems=%zu bufCapElems=%zu) — using NDArray shape",
                     outIdx, modelElements, arrElements, bufCapacityElements);
            ovPhysicalShape(arr, physicalOrder, shape);
          }
        } else {
          ovPhysicalShape(arr, physicalOrder, shape);
        }
      }

      if (!stagedLayout && !bandWideStorageOutput && arr->buffer() != nullptr && !outputIsEmpty) {
        const auto* outBegin = static_cast<const uint8_t*>(arr->buffer());
        const auto* outEnd = outBegin + static_cast<size_t>(arr->lengthOf()) * DataTypeUtils::sizeOf(arr->dataType());
        // Scan every bound input (no early exit) using the byte spans recorded
        // during input binding — avoids O(numOutputs * numInputs)
        // request.get_input_tensor() plugin calls.
        for (size_t j = 0; j < numIslandInputs; j++) {
          const auto& span = boundInputs[j];
          const bool overlaps = outBegin < span.end && span.begin < outEnd;
          if (!overlaps) continue;
          overlapStagedOutput[i] = 1;
          if (island.inputSlotMap[j] < 0) overlapsCallerOwnedInput[i] = 1;
        }
      }

      // A pass-through Result (ovPassThroughOutputInputs) shares its Parameter's
      // memory inside the plugin. Binding a user tensor here moves that shared
      // memory off the bound input: measured on add_bp's gradient pass-through,
      // the Parameter's tensor became output 1's array (aliasedOutput=1, its
      // stale bytes) and the caller's input buffer was overwritten before the
      // copy-out finished. The copy-out serves this output from the bound input
      // array, so the plugin is never given a tensor for this port.
      if (i < island.outputAliasesInputIdx.size() && island.outputAliasesInputIdx[i] >= 0) {
        if (boundState != nullptr) boundState->outputs[i].buf = nullptr;
        continue;
      }
      // A second Result on an already-bound edge (ovSharedEdgeOutputs): the
      // plugin honours one user tensor per edge, so this port gets none and
      // the copy-out fills it from the first Result's tensor.
      if (sharesEarlierResult(i)) {
        if (boundState != nullptr) boundState->outputs[i].buf = nullptr;
        continue;
      }

      try {
        if (stagedLayout || bandWideStorageOutput || overlapStagedOutput[i] || roundedAnchor) {
          auto& staged = island.cachedNarrowedOutputs[i];
          if (!staged || staged.get_element_type() != modelOutType ||
              staged.get_shape() != shape) {
            staged = ov::Tensor(modelOutType, shape);
          }
          if (boundState != nullptr) boundState->outputs[i].buf = nullptr;
          setOutputPort(i, staged);
        } else {
          void* outBuf = arr->buffer();
          if (outBuf == nullptr && outputIsEmpty) {
            // Zero-element output — OV's Tensor ctor still requires a
            // non-null host pointer even though no bytes will ever be
            // read/written through it. Mirrors the dummy-buffer handling
            // used for empty inputs above.
            static int8_t dummyOutBuf[8] = {0};
            outBuf = dummyOutBuf;
          }
          const auto bindOutType = viewOutput ? modelOutType : arrType;
          if (!outputIsEmpty && boundState != nullptr && allowReuseBoundPorts &&
              boundState->outputs[i].buf == outBuf &&
              boundState->outputs[i].type == bindOutType &&
              boundState->outputs[i].shape == shape) {
            // Already bound zero-copy on this InferRequest
          } else {
            ov::Tensor outTensor(bindOutType, shape, outBuf);
            setOutputPort(i, outTensor);
            if (boundState != nullptr) {
              if (!outputIsEmpty) {
                boundState->outputs[i] = {outBuf, bindOutType, shape, outTensor.get_byte_size()};
              } else {
                boundState->outputs[i].buf = nullptr;
              }
            }
          }
        }
      } catch (const std::exception& e) {
        if (boundState != nullptr) boundState->outputs[i].buf = nullptr;
        const std::string shapeText = compiledModel.output(static_cast<int>(i)).get_partial_shape().to_string();
        DSP_DIAG(EXECUTE, "OpenVINO: set_output_tensor[%zu] FAILED for slot %d: %s "
                 "(modelShape=%s arrLen=%lld)",
                 i, outIdx, e.what(),
                 shapeText.c_str(),
                 (long long)arr->lengthOf());
        return fail("OpenVINO set_output_tensor failed for output " +
                    std::to_string(i) + ", slot=" +
                    std::to_string(outIdx) + ": " + e.what());
      }
    }
    if (profileTiming) {
      profTotalOutBindMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tOutBind0).count();
    }

    // RUNTIME_STATE operands: this call's central runtimeStateBytes, staged
    // (kernelspec::RuntimeStateStaging) in member order and committed only
    // once the island has run. A fresh tensor per call, never a reused one.
    kernelspec::RuntimeStateStaging runtimeStaging;
    for (const auto& member : island.runtimeMembers) {
      const NativeSlot& live = slots[member.slot];
      const auto liveIArgs = live.args.runtimeIArgs();
      const auto liveTArgs = live.args.runtimeTArgs();
      const std::string binding = kernelspec::runtimeStateBindingRejection(member.dispatch, liveIArgs, liveTArgs);
      if (!binding.empty()) return fail("OpenVINO runtime operand of slot " + std::to_string(member.slot) + ": " + binding);
      if (kernelspec::runtimeStateMemberNeedsGenerator(member.dispatch) && live.runtimeRandomGenerator == nullptr)
        return fail("OpenVINO generator operand of slot " + std::to_string(member.slot) + " has no live plan generator");
      const auto bytes = runtimeStaging.bind(member.dispatch, live.runtimeRandomGenerator, liveIArgs, liveTArgs);
      for (size_t state = 0; state < bytes.size(); ++state) {
        const int parameter = member.firstParameter + static_cast<int>(state);
        const auto port = compiledModel.input(parameter);
        ov::Tensor tensor(port.get_element_type(), port.get_shape());
        if (tensor.get_byte_size() != bytes[state].size())
          return fail("OpenVINO runtime operand " + std::to_string(state) + " of slot " + std::to_string(member.slot) +
                      " has " + std::to_string(bytes[state].size()) + " bytes for a " +
                      std::to_string(tensor.get_byte_size()) + "-byte Parameter");
        std::memcpy(tensor.data(), bytes[state].data(), bytes[state].size());
        request.set_input_tensor(parameter, tensor);
      }
    }

    // VERIFY: snapshot every bound input before inference, so the check below
    // can tell an input buffer the plugin wrote during infer() (in-place
    // memory shared between a Parameter and a downstream edge) apart from
    // state the plugin carries across calls.
    auto fnv = [](const ov::Tensor& t) {
      uint64_t h = 1469598103934665603ULL;
      const auto* p = static_cast<const uint8_t*>(t.data());
      for (size_t b = 0; b < t.get_byte_size(); ++b) h = (h ^ p[b]) * 1099511628211ULL;
      return h;
    };
    std::vector<ov::Tensor> verifyInputCopies;
    std::vector<uint64_t> verifyInputHashes;
    if (DSP_DIAG_ENABLED(VERIFY)) {
      logCallerInputHashes("after binding, before infer", callerInputsAtEntry);
      for (size_t i = 0; i < compiledModel.inputs().size(); i++) {
        const auto bound = request.get_input_tensor(static_cast<int>(i));
        ov::Tensor copy(bound.get_element_type(), bound.get_shape());
        std::memcpy(copy.data(), bound.data(), bound.get_byte_size());
        verifyInputHashes.push_back(fnv(bound));
        verifyInputCopies.push_back(copy);
      }
    }

    // Run inference. ScopedOvDenormalsEnabled (above) holds FTZ/DAZ off for
    // the whole call so every op in the island -- the plugin's own compiled
    // kernels -- keeps denormal results instead of silently rounding them to
    // zero.
    const bool ovSingleThreaded = (portMeta != nullptr && portMeta->singleThreaded);
    try {
      const auto tInfer0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (!ovSingleThreaded) {
        sd::detail::parkCpuSpinPoolForExternalPool();
      }
      const ScopedOvDenormalsEnabled denormalsEnabled;
      request.infer();
      if (profileTiming) {
        const auto tInfer1 = std::chrono::steady_clock::now();
        profTotalInferMs += std::chrono::duration<double, std::milli>(tInfer1 - tInfer0).count();
        if (DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL) {
          auto infos = request.get_profiling_info();
          std::sort(infos.begin(), infos.end(), [](const ov::ProfilingInfo& a, const ov::ProfilingInfo& b) {
            return a.real_time > b.real_time;
          });
          long long totalRealUs = 0;
          for (const auto& info : infos) totalRealUs += info.real_time.count();
          DSP_DIAG(TIMING, "ov_node_profile_summary total_real_us=%lld nodes=%zu", totalRealUs, infos.size());
          for (size_t idx = 0; idx < infos.size() && idx < 30; ++idx) {
            const auto& info = infos[idx];
            if (info.real_time.count() == 0 && info.cpu_time.count() == 0) continue;
            DSP_DIAG(TIMING, "ov_node_profile [%zu] real_us=%lld cpu_us=%lld type=%s exec=%s name=%s",
                     idx, static_cast<long long>(info.real_time.count()),
                     static_cast<long long>(info.cpu_time.count()), info.node_type.c_str(),
                     info.exec_type.c_str(), info.node_name.c_str());
          }
        }
      }
    } catch (const std::exception& e) {
      DSP_DIAG(EXECUTE, "OpenVINO: infer() failed: %s", e.what());
      return fail(std::string("OpenVINO InferRequest::infer threw: ") + e.what());
    }

    // VERIFY: replay this call's pre-inference input bytes on a fresh
    // InferRequest of the same compiled model, into freshly allocated
    // poisoned output tensors, twice, and compare output bytes. An input
    // whose hash moved across infer() was written by the plugin. A MISMATCH
    // between the live and fresh outputs places the stale result in the live
    // request's bound buffers or runtime state; fresh runs that disagree with
    // each other on identical inputs place it in state the compiled model
    // shares across requests; a MATCH on a wrong result places it in the
    // compiled graph or in the values fed above.
    if (DSP_DIAG_ENABLED(VERIFY)) {
      logCallerInputHashes("after infer", callerInputsAtEntry);
      for (size_t i = 0; i < verifyInputHashes.size(); i++) {
        const auto bound = request.get_input_tensor(static_cast<int>(i));
        const uint64_t after = fnv(bound);
        const auto* inBegin = static_cast<const uint8_t*>(bound.data());
        const auto* inEnd = inBegin + bound.get_byte_size();
        int aliasedOutput = -1;
        for (size_t o = 0; o < island.outputSlotMap.size(); o++) {
          const auto out = request.get_output_tensor(static_cast<int>(o));
          const auto* outBegin = static_cast<const uint8_t*>(out.data());
          if (outBegin < inEnd && inBegin < outBegin + out.get_byte_size()) aliasedOutput = static_cast<int>(o);
        }
        DSP_DIAG(VERIFY, "OpenVINO: island [%d-%d] input[%zu] across infer %s before=0x%llx after=0x%llx bytes=%zu aliasedOutput=%d",
                 island.startSlot, island.endSlot, i, after == verifyInputHashes[i] ? "UNCHANGED" : "WRITTEN",
                 static_cast<unsigned long long>(verifyInputHashes[i]), static_cast<unsigned long long>(after),
                 bound.get_byte_size(), aliasedOutput);
      }
      // A pass-through Result (outputAliasesInputIdx) is never given a tensor by
      // the live binding: the plugin keeps it on its Parameter's memory and the
      // copy-out serves it from the bound input. The replay follows the same rule,
      // so its value is the replayed copy of that input, not a poisoned tensor the
      // plugin never writes.
      const auto passThroughInput = [&](size_t output) {
        return output < island.outputAliasesInputIdx.size() ? island.outputAliasesInputIdx[output] : -1;
      };
      try {
        auto fresh = compiledModel.create_infer_request();
        std::vector<uint64_t> freshHashes[2];
        for (int run = 0; run < 2; run++) {
          for (size_t i = 0; i < verifyInputCopies.size(); i++) {
            ov::Tensor input(verifyInputCopies[i].get_element_type(), verifyInputCopies[i].get_shape());
            std::memcpy(input.data(), verifyInputCopies[i].data(), verifyInputCopies[i].get_byte_size());
            fresh.set_input_tensor(static_cast<int>(i), input);
          }
          for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
            // A second Result on a shared edge is never given a tensor (ovSharedEdgeOutputs).
            if (isDynamicExtentOutput[i] || sharesEarlierResult(i) || passThroughInput(i) >= 0) continue;
            const auto live = request.get_output_tensor(static_cast<int>(i));
            ov::Tensor poisoned(live.get_element_type(), live.get_shape());
            std::memset(poisoned.data(), 0xA5, poisoned.get_byte_size());
            fresh.set_output_tensor(static_cast<int>(i), poisoned);
          }
          {
            if (!ovSingleThreaded) {
              sd::detail::parkCpuSpinPoolForExternalPool();
            }
            const ScopedOvDenormalsEnabled denormalsEnabled;
            fresh.infer();
          }
          for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
            const int input = passThroughInput(i);
            if (isDynamicExtentOutput[i] || sharesEarlierResult(i))
              freshHashes[run].push_back(0);
            else if (input >= 0 && static_cast<size_t>(input) < verifyInputCopies.size())
              freshHashes[run].push_back(fnv(verifyInputCopies[static_cast<size_t>(input)]));
            else
              freshHashes[run].push_back(fnv(fresh.get_output_tensor(static_cast<int>(i))));
          }
        }
        for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
          if (isDynamicExtentOutput[i] || sharesEarlierResult(i)) continue;
          const auto live = request.get_output_tensor(static_cast<int>(i));
          const uint64_t liveHash = fnv(live);
          DSP_DIAG(VERIFY, "OpenVINO: island [%d-%d] output[%zu] fresh-request check %s live=0x%llx fresh=0x%llx fresh2=0x%llx %s bytes=%zu",
                   island.startSlot, island.endSlot, i,
                   liveHash == freshHashes[0][i] ? "MATCH" : "MISMATCH",
                   static_cast<unsigned long long>(liveHash), static_cast<unsigned long long>(freshHashes[0][i]),
                   static_cast<unsigned long long>(freshHashes[1][i]),
                   freshHashes[0][i] == freshHashes[1][i] ? "FRESH-STABLE" : "FRESH-DRIFT",
                   live.get_byte_size());
        }
      } catch (const std::exception& e) {
        DSP_DIAG(VERIFY, "OpenVINO: island [%d-%d] fresh-request check could not run: %s",
                 island.startSlot, island.endSlot, e.what());
      }
    }

    // Post-inference output validation: OV may infer a dynamic output shape that differs
    // from the PartialShape used at set_output_tensor time. Validate that the actual
    // shape reported by each output tensor after infer() fits within the bound NDArray
    // buffer. This catches overruns BEFORE corrupted data can propagate.
    const auto tPost0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (size_t i = 0; i < numIslandOutputs; i++) {
      auto outTensor = getOutputPort(i);
      const auto& actualShape = outTensor.get_shape();
      size_t actualElements = 1;
      for (auto d : actualShape) actualElements *= d;
      outTensorDataPtrs[i] = (!isDynamicExtentOutput[i] && actualElements > 0) ? outTensor.data() : nullptr;
      int outIdx = island.outputSlotMap[i];
      NDArray* arr = outputSlots[outIdx];

      if (isDynamicExtentOutput[i]) {
        // ADR-0144: report the real post-infer extent back to the plan instead
        // of validating it against the bound NDArray's already-allocated capacity.
        // This segment is admitted here because its resolvedGraphBackendPolicy set
        // supportsDataDependentExtents, which is the contract that a
        // DynamicOutputResizer is always supplied -- fail closed rather than
        // silently reusing a stale buffer if that contract was somehow violated.
        if (dynamicOutputResizer_ == nullptr) {
          DSP_DIAG(EXECUTE, "OpenVINO: output slot %d has a data-dependent extent "
                   "but no DynamicOutputResizer is installed", outIdx);
          return fail("OpenVINO output slot " + std::to_string(outIdx) +
                      " has a data-dependent extent (ADR-0144, where_np/NonZero-style) "
                      "but this segment executed without a DynamicOutputResizer");
        }
        const DataType outDt = arr->dataType();
        // The copy below is byte-for-byte, so OV's produced element type must be
        // exactly the slot's dtype (where_np: NonZero/Gather i64 into INT64).
        // A storage-view output is the view's element type over an array of
        // the same width; the bytes copy unchanged (ovIslandBindsStorageView).
        if (!(island.artifact != nullptr &&
              ovIslandBindsStorageView(island.artifact->dispatches, outDt, outTensor.get_element_type())) &&
            outTensor.get_element_type() != mapDataType(outDt)) {
          DSP_DIAG(EXECUTE, "OpenVINO: data-dependent output slot %d produced %s for a %s slot",
                   outIdx, outTensor.get_element_type().get_type_name().c_str(),
                   DataTypeUtils::asString(outDt).c_str());
          return fail("OpenVINO data-dependent output slot " + std::to_string(outIdx) + " produced element type " +
                      outTensor.get_element_type().get_type_name() + " but the slot is " +
                      DataTypeUtils::asString(outDt));
        }
        // ADR-0144/G1: build the true shape through the SAME lane-neutral step
        // Triton/NVRTC/PTX/Vulkan use for their post-launch shrink
        // (kernelspec::buildCompactionOutputShapeInfo), keyed by the compiled
        // dispatcher's own compaction kind/rank rather than a parallel,
        // OpenVINO-only reimplementation of where_np's DECLARE_SHAPE_FN
        // convention. OpenVINO keeps its own, genuinely different allocation
        // model (the vendor already produced and owns actualElements by the
        // time this runs; there is no grow/upper-bound phase here, only this
        // shared shape-construction step) -- only this one step is shared.
        kernelspec::CoordinateCompactionContract contract;
        std::string contractReason;
        if (!kernelspec::resolveCompactionContractForSlot(
                kernelspec::kEngineOpenVino, /*deviceOrdinal=*/0, slots, dynamicExtentProducerSlot[i],
                externalInputs, numExternalInputs, outputSlots, totalOutputSlots, contract, contractReason)) {
          return fail("OpenVINO data-dependent output slot " + std::to_string(outIdx) +
                      " has no resolvable compaction contract: " + contractReason);
        }
        // buildCompactionOutputShapeInfo takes the compacted COUNT. A
        // coordinate table holds `rank` elements per kept position
        // ([count, rank]), so its count is the tensor's leading extent, not
        // its element total; every other kind's output is one value per kept
        // position.
        LongType compactedCount = static_cast<LongType>(actualElements);
        if (contract.kind == kernelspec::KernelSpec::CompactionKind::WHERE_COORDINATES) {
          if (actualShape.size() != 2 || static_cast<LongType>(actualShape[1]) != static_cast<LongType>(contract.rank)) {
            return fail("OpenVINO data-dependent output slot " + std::to_string(outIdx) +
                        " produced a coordinate table of rank " + std::to_string(actualShape.size()) +
                        " that is not [count, " + std::to_string(contract.rank) + "]");
          }
          compactedCount = static_cast<LongType>(actualShape[0]);
        }
        std::string shapeReason;
        const LongType* newShapeInfo = kernelspec::buildCompactionOutputShapeInfo(
            contract.kind, dynamicExtentProducerOutputIndex[i], contract.rank, outDt, compactedCount, shapeReason);
        if (newShapeInfo == nullptr) {
          return fail("OpenVINO data-dependent output slot " + std::to_string(outIdx) +
                      " could not build its true output shape: " + shapeReason);
        }
        NDArray* resized =
            dynamicOutputResizer_->resizeDynamicOutputSlot(outIdx, newShapeInfo);
        if (resized == nullptr) {
          return fail("OpenVINO: resizeDynamicOutputSlot returned null for slot " +
                      std::to_string(outIdx));
        }
        outputSlots[outIdx] = resized;
        if (actualElements > 0) {
          std::memcpy(resized->buffer(), outTensor.data(),
                      actualElements * DataTypeUtils::sizeOf(outDt));
        }
        continue;
      }

      // A legitimately empty output (zero-length reduced axis or empty rank-0
      // array whose ov::Shape{} has shape_size == 1, see the dummy-buffer
      // handling above) has no DataBuffer to size or validate.
      if (arr->isEmpty() || arr->lengthOf() == 0) {
        continue;
      }
      if (i < island.outputIsBandWideStorage.size() && island.outputIsBandWideStorage[i]) {
        // actualShape carries the trailing lane-pair extent -- two i32
        // elements (4 bytes each) per original 8-byte DOUBLE/INT64/UINT64
        // element -- so validate against the array's true byte capacity
        // rather than comparing element counts directly.
        size_t bufBytes = arr->getDataBuffer() != nullptr ? arr->getDataBuffer()->getLenInBytes() : 0;
        size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
        size_t arrOffset = static_cast<size_t>(arr->offset());
        size_t bufCapacityBytes = elemSize > 0 ? bufBytes - arrOffset * elemSize : 0;
        size_t actualBytes = actualElements * sizeof(int32_t);
        if (actualBytes > bufCapacityBytes) {
          DSP_DIAG(EXECUTE, "OpenVINO: POST-INFER wide-storage output[%zu] slot %d actual bytes "
                   "exceed buffer! actualBytes=%zu bufCapBytes=%zu",
                   i, outIdx, actualBytes, bufCapacityBytes);
          return fail("OpenVINO inferred wide-storage output exceeds its NDArray buffer: output=" +
                      std::to_string(i) + ", slot=" + std::to_string(outIdx));
        }
        continue;
      }
      if (!ovMatchesPhysicalOrder(arr, island.outputPhysicalOrder[i])) {
        // A staged output is copied element for element into the array.
        if (actualElements != static_cast<size_t>(arr->lengthOf())) {
          return fail("OpenVINO staged output length differs from its NDArray: output=" +
                      std::to_string(i) + ", slot=" + std::to_string(outIdx) +
                      ", actualElements=" + std::to_string(actualElements) +
                      ", arrayLength=" + std::to_string(arr->lengthOf()));
        }
        continue;
      }
      size_t bufBytes = arr->getDataBuffer() != nullptr ? arr->getDataBuffer()->getLenInBytes() : 0;
      size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
      size_t arrOffset = static_cast<size_t>(arr->offset());
      size_t bufCapacity = elemSize > 0 ? (bufBytes / elemSize) - arrOffset : 0;
      if (actualElements > bufCapacity) {
        DSP_DIAG(EXECUTE, "OpenVINO: POST-INFER output[%zu] slot %d actual shape exceeds buffer! "
                 "actualElems=%zu bufCap=%zu",
                 i, outIdx, actualElements, bufCapacity);
        return fail("OpenVINO inferred output exceeds its NDArray buffer: output=" +
                    std::to_string(i) + ", slot=" + std::to_string(outIdx) +
                    ", actualElements=" + std::to_string(actualElements) +
                    ", capacity=" + std::to_string(bufCapacity));
      }
    }

    // Copy each staged output into its array.
    for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
      if (isDynamicExtentOutput[i]) {
        // Already resized and copied from OV's own output tensor in the
        // post-inference loop above (ADR-0144); outputPhysicalOrder staging
        // below refers to the OLD array's layout and does not apply to a
        // freshly (re)allocated dense output.
        continue;
      }
      NDArray* arr = outputSlots[island.outputSlotMap[i]];
      if (arr == nullptr || arr->isEmpty() || arr->lengthOf() == 0) {
        continue;
      }
      if (i < island.outputIsBandWideStorage.size() && island.outputIsBandWideStorage[i] && !sharesEarlierResult(i)) {
        // Byte-reinterpret, never a numeric Convert -- ovUnstageOutput's
        // stagedType parameter feeds NDArray::assign, which casts values;
        // that is exactly what "no float conversion of wide data" forbids.
        auto outTensor = request.get_output_tensor(static_cast<int>(i));
        ovUnstageBandWideStorageOutput(outTensor, arr, island.outputPhysicalOrder[i]);
        continue;
      }
      if (overlapsCallerOwnedInput[i] && producerIsPlanView[i]) {
        // The plan's own view over this call's input: the value is the input's
        // storage, in place, and infer() wrote only the staged tensor. Nothing
        // is copied, so no caller memory is written.
        DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] output[%zu] slot %d is the plan's view over an "
                 "externally-sourced input -- value already in place",
                 island.startSlot, island.endSlot, i, island.outputSlotMap[i]);
        continue;
      }
      if (overlapsCallerOwnedInput[i]) {
        // overlapStagedOutput[i] already routed this output through OV's
        // execution safely (infer() wrote `staged`, never arr->buffer()), so
        // OpenVINO's own graph execution never touched caller memory. But
        // copying the correct result into arr->buffer() now would: that
        // buffer is the exact same memory as an externally-sourced input
        // (island.inputSlotMap[j] < 0 for some j), which the DSP's own
        // in-place fusion contract never aliases onto an op's output
        // (NativePlanCompiler.cpp / FusionPass.cpp restrict role-matched
        // output aliasing to internal, non-external producer sources). A
        // delegation engine must never write caller-owned input memory --
        // this is a plan/slot-assignment contract violation, not something
        // this backend can silently paper over by choosing which buffer to
        // land the correct value in.
        DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] output[%zu] slot %d shares memory with "
                 "an externally-sourced input -- refusing to overwrite caller-owned memory",
                 island.startSlot, island.endSlot, i, island.outputSlotMap[i]);
        return fail("OpenVINO output aliases an externally-sourced input's buffer: output=" +
                    std::to_string(i) + ", slot=" + std::to_string(island.outputSlotMap[i]) +
                    " -- refusing to overwrite caller-owned memory");
      }
      // The plugin gives this output its input's memory (ovPassThroughOutputInputs,
      // classified from the compiled runtime model): its value is that input's,
      // read from the array this call bound, never from an OpenVINO tensor.
      if (i < island.outputAliasesInputIdx.size() && island.outputAliasesInputIdx[i] >= 0) {
        const int input = island.outputAliasesInputIdx[i];
        const int srcIdx = island.inputSlotMap.at(static_cast<size_t>(input));
        NDArray* source = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        if (source == nullptr || arr == nullptr || source->lengthOf() != arr->lengthOf())
          return fail("OpenVINO pass-through output " + std::to_string(i) + " (slot " +
                      std::to_string(island.outputSlotMap[i]) + ") has no bound input " + std::to_string(input) +
                      " of its length");
        if (source != arr && source->dataType() != arr->dataType() &&
            DataTypeUtils::sizeOf(source->dataType()) == DataTypeUtils::sizeOf(arr->dataType())) {
          // A storage-view pass-through (the Parameter and the Result share one
          // view element type over arrays of different dtype): the bits move
          // unchanged, never through assign()'s numeric conversion.
          ovCopyStorageBits(source, arr);
        } else if (source != arr) {
          if (source->dataType() == arr->dataType() && source->buffer() != nullptr && arr->buffer() != nullptr &&
              !source->isEmpty() && shape::isDenseRowMajor(source->shapeInfo()) &&
              shape::isDenseRowMajor(arr->shapeInfo())) {
            const size_t copyBytes = static_cast<size_t>(arr->lengthOf()) * DataTypeUtils::sizeOf(arr->dataType());
            if (copyBytes > 0 && source->buffer() != arr->buffer()) {
              std::memmove(arr->buffer(), source->buffer(), copyBytes);
            }
            arr->tickWriteHost();
          } else if (source->isSameShape(arr)) {
            arr->assign(source);
          } else {
            std::vector<LongType>* owned = arr->getShapeAsVector();
            std::vector<LongType> shape = *owned;
            delete owned;
            NDArray* view = source->reshape(arr->ordering(), shape, false);
            arr->assign(view);
            if (view != source) delete view;
          }
        }
        DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] output[%zu] slot %d copied from pass-through input[%d] "
                 "(source buffer %p -> output buffer %p)",
                 island.startSlot, island.endSlot, i, island.outputSlotMap[i], input, DSP_HOST_BUF(source),
                 DSP_HOST_BUF(arr));
        continue;
      }
      // A second Result on the edge an earlier output was bound to
      // (ovSharedEdgeOutputs): its value is that output's, read from the tensor
      // the plugin wrote, in that tensor's representation.
      if (sharesEarlierResult(i)) {
        const int primary = island.outputSharesResultIdx[i];
        if (isDynamicExtentOutput[static_cast<size_t>(primary)])
          return fail("OpenVINO output " + std::to_string(i) + " (slot " + std::to_string(island.outputSlotMap[i]) +
                      ") shares its runtime edge with data-dependent-extent output " + std::to_string(primary));
        auto primaryTensor = request.get_output_tensor(primary);
        const auto& primaryOrder = island.outputPhysicalOrder[static_cast<size_t>(primary)];
        if (i < island.outputIsBandWideStorage.size() && island.outputIsBandWideStorage[i]) {
          ovUnstageBandWideStorageOutput(primaryTensor, arr, primaryOrder);
        } else if (i < island.outputIsRoundedAnchor.size() && island.outputIsRoundedAnchor[i]) {
          ovUnstageOutput(primaryTensor, DataType::FLOAT32, arr, primaryOrder);
        } else {
          ovUnstageOutput(primaryTensor, arr->dataType(), arr, primaryOrder);
        }
        DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] output[%zu] slot %d copied from output[%d]'s tensor (shared edge)",
                 island.startSlot, island.endSlot, i, island.outputSlotMap[i], primary);
        continue;
      }
      if (i < island.outputIsRoundedAnchor.size() && island.outputIsRoundedAnchor[i]) {
        // The eager conversion rounds the f32 product into storage, once.
        auto outTensor = request.get_output_tensor(static_cast<int>(i));
        ovUnstageOutput(outTensor, DataType::FLOAT32, arr, island.outputPhysicalOrder[i]);
        continue;
      }
      if (overlapStagedOutput[i] || !ovMatchesPhysicalOrder(arr, island.outputPhysicalOrder[i])) {
        auto outTensor = request.get_output_tensor(static_cast<int>(i));
        ovUnstageOutput(outTensor, arr->dataType(), arr, island.outputPhysicalOrder[i]);
      } else if (!arr->isEmpty() && arr->lengthOf() != 0 && arr->buffer() != nullptr) {
        // Zero-copy: set_output_tensor(arr->buffer()) above bound this output
        // to the caller's array. Reuse outTensorDataPtrs[i] captured during
        // post-inference validation to avoid a duplicate request.get_output_tensor() call.
        if (outTensorDataPtrs[i] != arr->buffer()) {
          if (i < island.outputAliasesInputIdx.size() && island.outputAliasesInputIdx[i] == -2) {
            auto outTensor = request.get_output_tensor(static_cast<int>(i));
            ovUnstageOutput(outTensor, arr->dataType(), arr, island.outputPhysicalOrder[i]);
          } else {
            DSP_DIAG(EXECUTE, "OpenVINO: island [%d-%d] output[%zu] slot %d: the plugin gave the Result other "
                     "storage than the bound array, and the compiled model classified it as no pass-through",
                     island.startSlot, island.endSlot, i, island.outputSlotMap[i]);
            return fail("OpenVINO output " + std::to_string(i) + " (slot " + std::to_string(island.outputSlotMap[i]) +
                        ") was not written through its zero-copy binding, and the compiled model classified it as no "
                        "pass-through");
          }
        }
      }
    }

    if (DSP_DIAG_ENABLED(VERIFY)) logCallerInputHashes("after the outputs are copied out", callerInputsAtEntry);

    // Mark output arrays as host-authoritative
    for (size_t i = 0; i < numIslandOutputs; i++) {
      int outIdx = island.outputSlotMap[i];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
        outputSlots[outIdx]->tickWriteHost();
      }
    }
    runtimeStaging.commit();
    if (island.artifact) island.artifact->publish(kernelspec::CentralLaneEvidenceStage::EXECUTED);
    if (profileTiming) {
      profTotalPostMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tPost0).count();
    }
    return Status::OK;
  };

  try {
    // Walk the execution schedule in order: OV islands and native ranges interleaved
    for (const auto& step : compiled.executionSchedule) {
      if (!step.isNative) {
        // OV island step
        auto& island = compiled.ovIslands[step.index];
        const auto t0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const double inferBefore = profTotalInferMs;
        const int missesBefore = profStageMisses;
        Status st = runIsland(island);
        if (st != Status::OK) {
          DSP_DIAG(EXECUTE, "OpenVINO: island %d execution failed", step.index);
          return st;
        }
        if (profileTiming) {
          const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          profTotalIslandMs += dt;
          profIslands.push_back(OvIslandTiming{island.startSlot, island.endSlot, dt, profTotalInferMs - inferBefore,
                                               profStageMisses - missesBefore});
        }
      } else {
        // Native range step
        auto& range = compiled.nativeRanges[step.index];
        if (!nativeExecutor_) {
          DSP_DIAG(EXECUTE, "OpenVINO: native range [%d-%d] requires NativeSlotExecutor but none is set",
                   range.startSlot, range.endSlot);
          return fail("OpenVINO mixed segment requires NativeSlotExecutor for range " +
                      std::to_string(range.startSlot) + "-" +
                      std::to_string(range.endSlot) + " but none is installed");
        }
        const auto t0 = profileTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Status st = nativeExecutor_(range.startSlot, range.endSlot);
        if (st != Status::OK) {
          DSP_DIAG(EXECUTE, "OpenVINO: native range [%d-%d] execution failed",
                   range.startSlot, range.endSlot);
          return st;
        }
        if (profileTiming) {
          profTotalNativeMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
      }
    }

    if (profileTiming) {
      const double totalMs = profTotalIslandMs + profTotalNativeMs;
      if (totalMs >= 0.5 || seg.def.startSlot <= 46 || compiled.executionSchedule.size() >= 10) {
        const double stageMs = profTotalIslandMs - profTotalInferMs;
        DSP_DIAG(TIMING,
                 "ov_seg_profile SUMMARY seg=[%d-%d] islands=%zu nativeRanges=%zu total_ms=%.3f infer_ms=%.3f "
                 "stage_ms=%.3f (in_ms=%.3f out_ms=%.3f post_ms=%.3f) native_ms=%.3f stageHits=%d stageMisses=%d frozenPreSeg=%zu",
                 seg.def.startSlot, seg.def.endSlot, compiled.ovIslands.size(), compiled.nativeRanges.size(),
                 totalMs, profTotalInferMs, stageMs, profTotalInBindMs, profTotalOutBindMs, profTotalPostMs,
                 profTotalNativeMs, profStageHits, profStageMisses, frozenPreSegOutputs.size());
        std::sort(profIslands.begin(), profIslands.end(),
                  [](const OvIslandTiming& a, const OvIslandTiming& b) { return a.totalMs > b.totalMs; });
        const size_t topN = std::min<size_t>(profIslands.size(), 10);
        for (size_t k = 0; k < topN; ++k) {
          const auto& t = profIslands[k];
          const char* firstOp = (slots != nullptr && t.startSlot >= 0) ? slots[t.startSlot].ident.opName.c_str() : "?";
          const char* lastOp = (slots != nullptr && t.endSlot >= 0) ? slots[t.endSlot].ident.opName.c_str() : "?";
          DSP_DIAG(TIMING, "ov_seg_profile TOP[%zu] slots=[%d-%d] ops=%s..%s total_ms=%.3f infer_ms=%.3f stage_ms=%.3f misses=%d",
                   k, t.startSlot, t.endSlot, firstOp, lastOp, t.totalMs, t.inferMs, t.totalMs - t.inferMs, t.stageMisses);
        }
      }
    }

    if (segNeedsArgRefresh) {
      seg.exec.markArgsCurrent();
    }
    return Status::OK;

  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "OpenVINO: executeSegment[%d-%d] exception: %s",
             seg.def.startSlot, seg.def.endSlot, e.what());
    return fail(std::string("OpenVINO segment execution threw: ") + e.what());
  } catch (...) {
    DSP_DIAG(EXECUTE, "OpenVINO: executeSegment[%d-%d] unknown exception",
             seg.def.startSlot, seg.def.endSlot);
    return fail("OpenVINO segment execution threw an unknown exception");
  }
}

// ─── invalidateCache ────────────────────────────────────────────────────────

void OpenVinoGraphBackend::invalidateCache() {
  compiledArtifacts_.invalidateAll();
  {
    std::lock_guard<std::mutex> lock(modelCacheMtx_);
    modelCache_.clear();
  }
  clearOvPortMetaCache();
}

// ─── getLastCompilationAudit ────────────────────────────────────────────────

std::vector<CompilationAuditEntry> OpenVinoGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_OPENVINO
