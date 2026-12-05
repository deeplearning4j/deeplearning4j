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

// The target device's capability, as a value (RowDispatch.h, ADR-0137
// addendum). A lane's table entries declare the capabilities a
// statement needs as data (ExprLaneTable::requires / TensorLaneTable::
// requires); admission checks them against the profile of the device the
// plan layer chose for the segment. Device PLACEMENT stays in the DSP plan
// layer (DeviceMemoryManager, failover): the dispatcher only receives the
// chosen device's profile. No lane reads a global device context inside
// admission.

#ifndef LIBND4J_KERNELSPEC_DEVICE_PROFILE_H
#define LIBND4J_KERNELSPEC_DEVICE_PROFILE_H

#include <array/DataType.h>
#include <graph/kernelspec/RouteVerdict.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The CPU-MLIR / Hexagon capability ABI boundary, revision 3: the serialized
// capability fact every consumer of a DeviceProfile reads. profileKey() emits
// exactly these members, in this order, ';' separated, each '<name>=<value>':
//   engine, device, accel, storage, compute, caps, float, subgroup, workgroup,
//   shared, workingSet, matrix, atomic, quant, apis
// Revision 2 added `float` (DeviceProfile::floatEnvironment). Revision 3 split
// `float` into the seven FloatEnvironment facts, emitted as seven digits in
// member order: arithmetic, comparisons, conversions, HALF conversions,
// BFLOAT16 conversions (each 1 when subnormals are preserved), signed zero,
// infinities / NaNs.
// A consumer (the CPU exporter's AOT artifact identity, the Hexagon runtime's
// admission) that needs a capability compares the emitted text; two consumers
// asking the same query therefore observe byte-identical answers -- the
// exporter and the runtime never re-derive the facts from their own tables.
// Bump the revision on ANY member, order, encoding or capability-fact change:
// profile keys then compare unequal across the boundary, so artifacts and
// compiled programs keyed on one side are never replayed by the other.
// Revision 5 added the storage8 and int8Dot capability facts (caps= gains two
// digits after storage16, in member order).
// Revision 6 added mapExtentsFromShapeTable ("mapExtents=1;" after
// positions=, emitted only when set).
inline constexpr const char* kCapabilityAbi = "capab-v6";

// The capability facts of one Hexagon HVX architecture version: the ONE
// derivation the canonical "hexagon:v<arch>" profiles and the on-device
// measured profile both name. The values are the architecture's instruction
// set as Qualcomm's generated intrinsic table lists it
// (llvm/IR/IntrinsicsHexagonDep.td, by its "V<arch> HVX/Scalar Instructions"
// sections; IntrinsicsHexagon.td for the locked memory ops):
//   fp16       V68 HVX: V6_vadd_hf_hf, V6_vmpy_hf_hf.
//   bf16       V73 HVX: V6_vadd_sf_bf, V6_vcvt_bf_sf, V6_vmpy_sf_bf (no V75
//              section adds one).
//   fp8        V79 HVX: V6_vadd_hf_f8, V6_vcvt_f8_hf, V6_vmpy_hf_f8.
//   fp64       V66 scalar F2_dfadd / F2_dfsub, V67 F2_dfmpyfix / dfmpyll / lh /
//              hh (no HVX f64 lane).
//   int64      scalar register pairs: A2_addp, M2_dpmpyss_s0.
//   int8, storage16  HVX byte / halfword lanes: V6_vmpybus, V6_vaddh.
//   atomics    locked load / store on 32- and 64-bit words only
//              (L2_loadw_locked, S2_storew_locked, L4_loadd_locked,
//              S4_stored_locked).
//   subgroups  none: no HVX intrinsic is a cross-thread collective.
// No public Qualcomm table lists HMX operand types, so no profile carries a
// matrix unit.
struct HexagonArchCapability {
  int archVersion = 0;  // the dsp.archVersion HexagonRuntimeManager reports
  bool fp16 = false;
  bool bf16 = false;
  bool fp8 = false;
  // fp64 / int64 / int8 / storage16 / atomics hold for every arch in the
  // canonical set; only the arch-conditional members are stored here.
  bool bf16Of(int arch) const { return arch >= 73; }
  // fp8: HVX fp8 arithmetic and conversion from V79 (V6_vadd_hf_f8,
  // V6_vmpy_hf_f8, V6_vcvt_f8_hf). The one derivation canonicalProfiles()
  // and measureHexagonDevice() both call, so neither keeps its own ">= 79"
  // literal.
  bool fp8Of(int arch) const { return arch >= 79; }
};

// The ONE arch -> capability fact table, in ascending arch order. Every
// canonical Hexagon profile (canonicalProfiles) and every measured on-device
// profile (HexagonGraphBackend::measureHexagonDevice, once its session lands
// the change) derive their members from these entries, never from a local
// copy of the intrinsic facts. Returns nullptr for an arch with no entry: a
// device outside the canonical set stays undescribed (its backend then names
// "no canonical profile"), never synthesized.
const HexagonArchCapability* hexagonArchCapability(int archVersion);

// The first canonical Hexagon archVersion at or above `archVersion`, 0 when
// none. The measured-device path uses it to name the canonical profile a
// newer-than-published device maps onto; it never invents capabilities for an
// unlisted arch.
int nearestCanonicalHexagonArch(int archVersion);

// One device capability a table statement may require.
enum class DeviceCapability : uint8_t {
  FP16 = 0,    // half-precision arithmetic
  BF16,        // bfloat16 arithmetic
  FP8,         // fp8 (e4m3 / e5m2) arithmetic or storage conversion
  FP64,        // double-precision arithmetic
  INT64,       // 64-bit integer arithmetic
  INT8,        // 8-bit integer arithmetic
  STORAGE16,   // 16-bit storage loads / stores
  SUBGROUP,    // subgroup (warp / wave) collectives
  ATOMICS,     // device atomics on the statement's type
  MATRIX_UNIT,  // a matrix unit (tensor core / XMX / MMA) for the statement's operand types
  STORAGE8,     // 8-bit storage loads / stores (Vulkan storageBuffer8BitAccess)
  INT8_DOT      // packed 8-bit integer dot product into an int32 accumulator
};

inline constexpr int kDeviceCapabilityCount = static_cast<int>(DeviceCapability::INT8_DOT) + 1;

const char* deviceCapabilityName(DeviceCapability capability);

// A bit set of DeviceCapability values (table entry requirement data).
using DeviceCapabilityMask = uint32_t;

inline constexpr DeviceCapabilityMask deviceCapabilityBit(DeviceCapability capability) {
  return DeviceCapabilityMask{1} << static_cast<int>(capability);
}

// The device-type legalizations (ADR-0184): a type a device cannot hold or
// compute natively is converted IN THE LANE'S LOWERING, never declined at
// admission and NEVER NARROWED (a DOUBLE computed in FLOAT32 differs from
// native by a whole binary32 rounding per operation, which bit-exact parity
// cannot allow). ONE shared policy, driven by the device's declared capability
// facts: a missing capability whose engine's lowering carries the matching
// legalization is admitted (deviceTypeRejection, holdsStorage, computesIn,
// lacks), and the lowering binds the carrier types the plan names
// (DeviceTypeLegalization.h's planDeviceTypes). Integers keep their exact
// semantics -- 64-bit integers are exact (low, high) 32-bit word pairs, 8- and
// 16-bit storage is packed into 32-bit words with an exact extract / insert,
// never a truncation; DOUBLE on a device with no f64 is computed EXACTLY from
// integer operations on its 64-bit IEEE pattern (SoftFloat64.h, the one
// algorithm definition every lane lowers through), the same bits native's
// binary64 gives for every operand, subnormals, infinities and NaNs included;
// FP8 widens to FLOAT32 for compute and narrows back by the central
// round-to-nearest-even + saturation rule (ConversionCompositions.h), a HALF
// value on a device with no native HALF storage is its UINT16 code, widened to
// FLOAT32 and narrowed back by the same central compositions (never a
// narrower float), and BFLOAT16 storage computes in FLOAT32 and rounds back
// to nearest even.
enum class TypeLegalization : uint8_t {
  FP64_SOFT_EXACT = 0,  // DOUBLE computes exactly as IEEE binary64 from integer ops on its 64-bit pattern word (SoftFloat64.h); needs 64-bit integers (INT64 or INT64_WORD_PAIR)
  INT64_WORD_PAIR,        // INT64 / UINT64 compute on exact (low, high) 32-bit word pairs
  STORAGE8_PACKED,        // BOOL / INT8 / UINT8 / FP8 storage packed four to a 32-bit word, exact extract / insert
  STORAGE16_PACKED,       // INT16 / UINT16 / BFLOAT16 storage packed two to a 32-bit word, exact extract / insert
  FP8_WIDEN_NARROW,       // FP8 storage widens to FLOAT32 for compute and narrows by the central RNE + saturation rule
  FP16_WIDEN_NARROW       // HALF with no native storage is its UINT16 code: widens to FLOAT32 and narrows by the central RNE rule (native's NaN / overflow / subnormal bits)
};

inline constexpr int kTypeLegalizationCount = static_cast<int>(TypeLegalization::FP16_WIDEN_NARROW) + 1;

const char* typeLegalizationName(TypeLegalization legalization);

// A bit set of TypeLegalization values.
using TypeLegalizationMask = uint32_t;

inline constexpr TypeLegalizationMask typeLegalizationBit(TypeLegalization legalization) {
  return TypeLegalizationMask{1} << static_cast<int>(legalization);
}

// Declares the legalizations `engine`'s LOWERING carries, from the lane's own
// registration (next to its registerLaneTables call, beside the code that
// applies each one): a legalization exists as a claim only where a lowering
// applies it, so admission == build. Idempotent and additive per engine;
// returns true so a TU can register from a namespace-scope initializer.
bool registerEngineTypeLegalizations(const std::string& engine, TypeLegalizationMask legalizations);

// The legalizations `engine`'s lowering declared (registerEngineTypeLegalizations);
// 0 for an engine whose lowering legalizes nothing (native CPU / CUDA hold every
// type natively) and for an unnamed or unregistered engine.
TypeLegalizationMask engineTypeLegalizations(const std::string& engine);

// The legalization that stands in for a missing `capability`, when one exists
// (FP64 -> FP64_SOFT_EXACT, INT64 -> INT64_WORD_PAIR, STORAGE8 -> STORAGE8_PACKED,
// STORAGE16 -> STORAGE16_PACKED, FP8 -> FP8_WIDEN_NARROW); false for every other
// capability, whose absence no lowering can stand in for. FP16_WIDEN_NARROW has no
// capability of its own: it stands in for a device's NATIVE HALF storage (a member of
// its storage list), which is not one capability bit (DeviceProfile::legalizes).
bool typeLegalizationOfCapability(DeviceCapability capability, TypeLegalization& legalization);

// The block- or affine-quantized storage an operand holds, beyond its
// DataType (a packed ggml weight is INT8 bytes whose meaning is the block
// format). NONE: the DataType alone describes the storage. The GGML_* values
// are, in order, the formats helpers/ggml_dequantize decodes (GgmlQuantType
// ordinal + 1); that header holds the ONE block-decode definition and no lane
// holds a second one. AFFINE_*: per-tensor affine-quantized storage (an
// accelerator's quantized tensor types).
enum class QuantFormat : uint8_t {
  NONE = 0,
  GGML_Q4_0,
  GGML_Q4_1,
  GGML_Q5_0,
  GGML_Q5_1,
  GGML_Q8_0,
  GGML_Q8_1,
  GGML_Q2_K,
  GGML_Q3_K,
  GGML_Q4_K,
  GGML_Q5_K,
  GGML_Q6_K,
  GGML_Q8_K,
  GGML_IQ2_XXS,
  GGML_IQ2_XS,
  GGML_IQ3_XXS,
  GGML_IQ1_S,
  GGML_IQ4_NL,
  GGML_IQ3_S,
  GGML_IQ2_S,
  GGML_IQ4_XS,
  GGML_IQ1_M,
  GGML_TQ1_0,
  GGML_TQ2_0,
  AFFINE_ASYMM_U8,
  AFFINE_SYMM_I8
};

inline constexpr int kQuantFormatCount = static_cast<int>(QuantFormat::AFFINE_SYMM_I8) + 1;

const char* quantFormatName(QuantFormat format);

// The QuantFormat of a ggml quant-type code (the GgmlQuantType value an op's
// format iArg holds); NONE for a code outside that enum.
QuantFormat quantFormatOfGgml(LongType ggmlQuantType);

// The device's IEEE-754 float environment for the lane's compiled float code,
// as facts of the device and its runtime (not of one op), one per operation
// class. Native CPU and CUDA keep every one, which is the reference; each
// defaults to preserved. A lane that knows its device's environment records it
// here at registration; it never keeps a private flag. Data movement (load,
// store, select of values, BITCAST) never flushes in any registered runtime
// (the Vulkan spec lists OpLoad / OpStore / OpSelect / OpBitcast among the
// instructions that must not flush), so it has no fact of its own.
//
// What admission does with each fact (the one central answer):
//  - arithmeticPreservesSubnormals false (+, -, *, /, fma, every
//    transcendental may read a subnormal operand as, or round a subnormal
//    result to, a zero of the same sign): ADMITTED as a declared numeric
//    property, like a TF32 contraction reading. Bound: every flushed
//    arithmetic result is native's result for operands each perturbed by less
//    than the smallest normal of the compute type, then itself perturbed by
//    less than that. DSP diagnostics name it per emitted member
//    (floatEnvironmentNumericProperties). A program whose result reads the
//    representation of a computed float (ExprOp::BITCAST of anything but a
//    stored value) still declines: the integer it yields differs from native's
//    by a whole bit pattern, not by a value below the smallest normal
//    (floatEnvironmentNodeRejection, KernelExprEmitter.h).
//  - comparisonsPreserveSubnormals false (CMP_*, TRUTH and the comparisons
//    inside MIN / MAX / a SELECT predicate read a subnormal operand as 0):
//    the program stays exact. The central walk decides every float CMP_* and
//    TRUTH on the operands' bit patterns (ConversionCompositions.h's
//    composeIeeeCompareBits / composeTruth) and expands MIN / MAX into
//    SELECT over those comparisons; a lane without a BITCAST conversion lane
//    declines the comparison on such a device, with a reason.
//  - The conversion facts, one per format leg, because a device converts each
//    format its own way (Vulkan: HALF through OpFConvert under the 16-bit
//    float controls, BFLOAT16 through integer shifts and a round-to-nearest-
//    even on its bit pattern, which no float mode touches). A conversion
//    between two float formats is judged as its legs through FLOAT32 -- each
//    side other than FLOAT32 contributes its leg's fact:
//    halfConversionsPreserveSubnormals (HALF <-> FLOAT32),
//    bfloat16ConversionsPreserveSubnormals (BFLOAT16 <-> FLOAT32) and
//    conversionsPreserveSubnormals (FLOAT32 <-> every other float format:
//    DOUBLE, the FP8 formats). A false leg (it reads a subnormal operand as, or
//    rounds a subnormal result to, zero -- or, for a registered leg, cannot keep
//    a NaN or infinity its width may assume away) declines every program that
//    converts across it (floatConversionRejection); a conversion that cannot
//    meet a subnormal on either side (float <-> integer, integer -> float,
//    BOOL) stays exact.
//  - preservesSignedZero false (an operation may produce +0 where native
//    produces -0): admitted as a declared numeric property -- every admitted
//    result compares equal to native's (IEEE ==) -- except a program whose
//    result the sign of a zero changes beyond that: DIV whose divisor is not
//    a nonzero literal (x / -0 = -inf), POW whose exponent is not a literal
//    other than a negative odd integer (pow(-0, -1) = -inf), ATAN2
//    (atan2(+0, -0) = pi) and BITCAST of a computed float, all of which
//    decline (floatEnvironmentNodeRejection).
//  - preservesInfNan false (the runtime may assume no operand or result is
//    an infinity or NaN -- Vulkan's default without the
//    SignedZeroInfNanPreserve execution mode): no bound exists, since one
//    NaN input already changes every downstream value. Every float
//    arithmetic, transcendental, rounding or conversion node declines; data
//    movement, logical ops and the bit-pattern comparisons stay admitted. A
//    runtime that registers this false must also register its comparisons as
//    not preserved (a NaN-folding comparison is no more exact than a flushing
//    one), so the walk decides them on bit patterns.
struct FloatEnvironment {
  bool arithmeticPreservesSubnormals = true;          // arithmetic / transcendental operands and results
  bool comparisonsPreserveSubnormals = true;          // CMP_*, TRUTH, MIN / MAX, SELECT predicates
  bool conversionsPreserveSubnormals = true;          // FLOAT32 <-> DOUBLE / FP8 conversions
  bool halfConversionsPreserveSubnormals = true;      // HALF <-> FLOAT32 conversions
  bool bfloat16ConversionsPreserveSubnormals = true;  // BFLOAT16 <-> FLOAT32 conversions
  bool preservesSignedZero = true;                    // -0.0 kept through arithmetic and conversion
  bool preservesInfNan = true;                        // infinities / NaNs kept through arithmetic

  // The conversion-leg fact for float format `type` (FLOAT32 has no leg).
  bool conversionLegPreserves(DataType type) const {
    if (type == DataType::FLOAT32) return true;
    if (type == DataType::HALF) return halfConversionsPreserveSubnormals;
    if (type == DataType::BFLOAT16) return bfloat16ConversionsPreserveSubnormals;
    return conversionsPreserveSubnormals;
  }

  // True when every fact is native's.
  bool native() const {
    return arithmeticPreservesSubnormals && comparisonsPreserveSubnormals && conversionsPreserveSubnormals &&
           halfConversionsPreserveSubnormals && bfloat16ConversionsPreserveSubnormals && preservesSignedZero &&
           preservesInfNan;
  }
};

// Enumerated ABI availability, not an op catalog. Revision is exact: a newer
// SDK is not assumed to retain an older ABI unless both revisions are listed.
struct DeviceApi {
  std::string name;
  int revision = 0;
};

struct DeviceProfile {
  std::string engine;           // the kEngineXxx lane this device runs
  std::string deviceId;         // "cuda:sm_89", "vulkan:<vendor>:<device>:<driver>", "nnapi:google-edgetpu"
  std::string acceleratorName;  // human-readable device / driver name
  // The plan layer's device index this profile describes (the value a slot's
  // targetDeviceId names once placed); -1 for a coverage sample that
  // describes no enumerated device.
  int ordinal = -1;
  // Storage / compute types the device holds; empty means every type.
  std::vector<DataType> storageTypes;
  std::vector<DataType> computeTypes;
  bool fp16 = true;
  bool bf16 = true;
  bool fp8 = false;
  bool fp64 = true;
  bool int64 = true;
  bool int8 = true;
  bool storage16 = true;
  // Fail closed: a named profile claims these only when its builder proves
  // them (an unnamed, unrestricted() profile withholds nothing, as for
  // MATRIX_UNIT). storage8: 8-bit loads / stores. int8Dot: a packed 8-bit
  // integer dot product into int32 (CUDA dp4a sm_61+, Vulkan
  // shaderIntegerDotProduct, Triton tl.dot int8 via IMMA sm_80+).
  bool storage8 = false;
  bool int8Dot = false;
  bool subgroups = true;
  bool atomics = true;
  // The device computes on host-addressable memory, so a NativeSlotRegion (a
  // framework op over host buffers, NativeSlotRegion.h) can run inside its
  // graph. A lane's native-region mechanism (LaneTableTraits::nativeRegions)
  // admits a native supply only on such a device; an MLX GPU stream, an NNAPI
  // accelerator or a CUDA device declines it.
  bool hostMemory = false;
  FloatEnvironment floatEnvironment;  // subnormal / signed-zero handling (FloatEnvironment)
  int subgroupSize = 0;          // 0: unknown / not applicable
  int maxWorkgroupSize = 0;      // 0: unknown / not applicable
  // The device's own group-count-per-dimension (dispatch-grid-X) ceiling
  // (Vulkan VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0], Level Zero
  // ze_device_compute_properties_t::maxGroupCountX, CUDA
  // cudaDeviceProp::maxGridSize[0]); 0: unknown / not queried, same
  // convention as maxWorkgroupSize. A SPIR-V SIMT lane's beginKernel
  // schedule (kernelspec::spirvDeviceScheduleLimits, StageSchedule.h) falls
  // back to the Vulkan 1.0 spec-guaranteed minimum (65535) only when this
  // is 0, so a real queried value always wins over the conservative default.
  LongType maxGroupCountX = 0;
  LongType sharedMemoryBytes = 0;  // 0: unknown / not applicable
  // The bytes one fused kernel's whole working set (every DispatchKernel
  // input, output and stage scratch) may occupy in the device's local memory
  // (Hexagon TCM, an NNAPI accelerator's SRAM); 0: unbounded. Distinct from
  // sharedMemoryBytes, which bounds one stage's scratch.
  LongType fusedWorkingSetBytes = 0;
  // The register file one workgroup/block may hold, in bytes (CUDA:
  // cudaDeviceProp::regsPerBlock * 4); 0: unknown / not reported (Vulkan
  // exposes no such query). Bounds how many loop-carried accumulators a
  // cooperative fold keeps live per invocation before it must tile into more
  // walks (attention_family::attentionDeviceFeatureTileWidth); 0 never tiles.
  LongType registerFileBytes = 0;
  // Triton-dialect register/compile-time-tensor-size ceiling for ONE scan
  // tile (ScanContract.h's scanTileWidthExceedsTritonLimit); 0 means the
  // lane has no such ceiling (every non-Triton engine, and any Triton
  // target that has not set one). Set once by the Triton profile builder
  // (graph/gpu/TritonGraphBackend.cpp), not kept as a kernelspec-wide
  // constant, so admission and emission read the same device fact instead
  // of two copies that could diverge.
  LongType maxScanTileWidth = 0;
  // The most ops a Triton segment planner may chain into one fused kernel
  // range on this device (TritonSegmentPlanner.h's planCompileSegment): a
  // register-pressure/codegen-cost ceiling, not a hardware fact query --
  // NVIDIA/AMD/Intel GPU Triton targets set this to
  // TritonGraphBackend::MAX_COMPILABLE_OPS (graph/gpu/TritonGraphBackend.cpp),
  // the host CPU Triton target to its own, much smaller
  // TritonCpuGraphBackend.cpp::kMaxRangeOps. 0 means the lane has no such
  // ceiling (every non-Triton engine). Set once by each Triton profile
  // builder, not kept as a per-backend constant inside the shared planner,
  // so every target's admission reads the same device fact instead of two
  // copies that could diverge.
  int maxFusedOps = 0;
  // The positions one Triton positions program presents
  // (ScheduleLimits::positionsPerProgram, tritonDeviceScheduleLimits): a
  // codegen-cost bound, not a hardware fact query. The host CPU Triton target
  // sets its own (TritonCpuGraphBackend.cpp), since its pinned pipeline
  // scalarizes every tile-wide tensor op into straight-line code; 0 keeps
  // the Triton GPU default. Part of profileKey when set, since it changes the
  // compiled kernel.
  LongType positionsPerProgram = 0;
  std::vector<DataType> matrixUnitTypes;   // operand types a matrix unit takes
  std::vector<DataType> atomicTypes;       // types with device atomics; empty means every type
  // Quantized storage formats the device reads natively; a CONTRACT over an
  // operand of another format declines ("device <id> does not read storage
  // <format>") unless the lane's table covers it by expansion.
  std::vector<QuantFormat> quantizedFormats;
  bool readsQuantFormat(QuantFormat format) const;
  std::vector<DeviceApi> apis;
  // Empty availability never means every vendor API is installed, even on
  // an unrestricted/offline profile. Admission cannot invent runtime proof.
  bool hasApi(const std::string& name, int revision) const;
  // ADR-0194 section 7 amendment (ruling 80608be6): the device's lane reads a
  // positions MAP's index space from the dispatch's SHAPE_TABLE
  // (RowDispatch::mapReadsShapeTableExtents). describeRuntimeState appends the
  // table for such a MAP only when it is described for this device, so every
  // other device's dispatch, and its kernel text, is unchanged. A per-lane
  // capability of the MAP family's conversion, set by the lane's own profile
  // builder (applyHostCpuDeviceFacts, CPU_MLIR) and deleted once every lane
  // that admits a MAP reads its extents. Part of profileKey when set.
  bool mapExtentsFromShapeTable = false;

  // True for the default-constructed profile: no device was named, so no
  // capability is withheld (a host lane, an offline sample).
  bool unrestricted() const { return engine.empty() && deviceId.empty(); }

  // Whether a NativeSlotRegion can run inside this device's graph (hostMemory;
  // an unrestricted sample withholds nothing).
  bool hostsNativeRegions() const { return unrestricted() || hostMemory; }

  // The device's NATIVE capability fact (the flag the profile builder derived
  // from the hardware / runtime), never a legalization: a lowering that picks
  // between a native instruction and its legalized form reads this.
  bool has(DeviceCapability capability) const;

  // True when the device lacks the native capability `legalization` stands in
  // for AND its engine's lowering carries the legalization
  // (engineTypeLegalizations): the lowering converts instead of declining
  // (TypeLegalization). False on an unrestricted profile (it withholds nothing)
  // and on a device that has the capability natively. FP64_SOFT_EXACT also
  // needs the 64-bit integers its pattern words are computed with: the device
  // has INT64 or its engine legalizes INT64_WORD_PAIR (hasOrLegalizes).
  // FP16_WIDEN_NARROW needs no capability bit: it holds when the device's storage
  // list has no HALF (no native f16 storage, however its profile builder decided
  // that) and the device holds the UINT16 code the HALF value is carried as
  // (holdsStorage(UINT16): native 16-bit integer storage, or STORAGE16_PACKED).
  bool legalizes(TypeLegalization legalization) const;

  // has(capability), or the engine's lowering legalizes its absence: what
  // admission asks ("can this lane run a statement needing `capability` on this
  // device"), as against has(), which only a lowering's choice of instruction
  // asks.
  bool hasOrLegalizes(DeviceCapability capability) const;

  // The device holds `type` as storage: its storage list (empty means every
  // type) or the engine's storage legalization (a DOUBLE as its 64-bit IEEE
  // pattern word, a 64-bit integer as word pairs, 8- / 16-bit and FP8
  // storage packed into 32-bit words).
  bool holdsStorage(DataType type) const;

  // The device computes in `type`: its compute list (empty means every type) or
  // the engine's compute legalization (DOUBLE exactly from integer operations on
  // its pattern word, a 64-bit integer on word pairs).
  bool computesIn(DataType type) const;

  // Empty iff the device has every capability in `mask` (hasOrLegalizes: a
  // capability the engine's lowering legalizes is not lacked); otherwise
  // "device <id> lacks <capability>" for the first one it lacks.
  std::string lacks(DeviceCapabilityMask mask) const;

  // Empty iff `measured` provides everything `this` (the canonical/exported
  // profile) claims; otherwise the first claim `measured` does not meet, with
  // both values. Unlike `lacks` (one profile against a capability mask, by
  // name only), this compares two full profiles, including the operand-typed
  // claims (matrixUnitTypes, atomicTypes), fusedWorkingSetBytes and the numeric
  // limits (subgroupSize, maxWorkgroupSize, sharedMemoryBytes, maxGroupCountX:
  // each a positive lower bound the measured device must meet, 0 stating none)
  // that a bare capability bit cannot express. Moved here from
  // HexagonGraphBackend.cpp's file-local unmetCanonicalClaim (originally
  // Hexagon-only) so any lane that admits against an exported canonical
  // profile -- Hexagon's TCM/HVX measurement today, Level Zero's device
  // measurement the same way -- checks the device against its profile with
  // one shared definition instead of a second hand-written copy.
  std::string unmetClaim(const DeviceProfile& measured) const;

  // A stable key over every capability field: plan-cache and
  // compiled-artifact keys include it so an artifact compiled for one device
  // is never replayed on another. `ordinal` is placement, not capability, and
  // is not part of the key: two identical devices share artifacts.
  //
  // The emitted text is the consumer ABI boundary: exactly kCapabilityAbi's
  // members, in its order, ';' separated, '<name>=<value>' each. Consumers on
  // both sides of the exporter / runtime boundary read only this text, so the
  // same capability query yields byte-identical answers for the CPU exporter
  // and the Hexagon runtime.
  std::string profileKey() const;
};

// The profile of the device whose admission is running on this thread, or
// null outside any admission (then no requirement is withheld). Set only by
// the dispatcher's AdmissionDeviceScope; table legality() reads it.
const DeviceProfile* activeAdmissionDevice();

// Binds `device` as the active admission device for this thread for the
// scope's lifetime, restoring the previous binding after.
class AdmissionDeviceScope {
 public:
  explicit AdmissionDeviceScope(const DeviceProfile& device);
  ~AdmissionDeviceScope();
  AdmissionDeviceScope(const AdmissionDeviceScope&) = delete;
  AdmissionDeviceScope& operator=(const AdmissionDeviceScope&) = delete;

 private:
  const DeviceProfile* previous_;
};

// Empty iff the active admission device has every capability in `mask`.
std::string admissionDeviceLacks(DeviceCapabilityMask mask);

// The DeviceCapability ordinal admissionDeviceLacks(mask) names (the first
// capability of `mask` the active admission device lacks), or -1 when it has
// them all or no admission device is active. The typed twin of that text, so a
// RouteVerdict carries the capability its producer knew (ADR-0168).
int admissionDeviceLacksCapability(DeviceCapabilityMask mask);

// The ONE device type-admission rule every type binding asks (through
// RowDispatch.h's bindLaneTypes / laneTypesRejection), next to admitKernelExpr: empty when
// `device` can compute in `compute` and hold `storage`'s width, otherwise why not,
// naming `laneName`. FP64 and INT64 are ARITHMETIC: a DOUBLE or a 64-bit integer COMPUTE
// needs them. Holding a 64-bit STORAGE type is the device's storageTypes list (holdsStorage),
// asked after the walk (operandDeviceRejection). A storage needs only its width's capability:
// STORAGE8 (a byte type) or STORAGE16 (HALF, BFLOAT16, INT16, UINT16); a HALF storage the device
// has no native 16-bit storage for is admitted when its engine legalizes FP16_WIDEN_NARROW (the
// value is its UINT16 code, carried by the packed 16-bit storage). Which storage types a
// lane's tensors hold stays the tensor table's answer (operandStorageRejection), and the
// computeTypes list (computesIn) is asked after the walk too. An unrestricted profile
// withholds nothing; UNKNOWN (no such value) needs nothing.
// A missing capability the device's engine legalizes (DeviceProfile::legalizes, the
// TypeLegalization table) is NOT a decline: the lowering converts (DOUBLE exactly from
// integer operations, 64-bit integers on word pairs, 8- / 16-bit storage packed into
// 32-bit words). Only a
// type no legalization represents declines, with the capability it needs.
// DECLINE / DEVICE_LIMIT carrying the missing DeviceCapability when it declines.
RouteVerdict deviceTypeRejection(const DeviceProfile& device, DataType compute, DataType storage,
                                 const char* laneName);

// The type-level part of the float-environment admission (FloatEnvironment):
// empty unless the stage converts between two different float formats --
// `storage` widened into `compute` on load, `compute` narrowed into `storage`
// on store or STORAGE_ROUND (floatConversionRejection, both directions) -- on
// a device whose conversion leg for either format flushes subnormals. Arithmetic flushing and signed
// zero are per-node facts (floatEnvironmentNodeRejection, KernelExprEmitter.h),
// never a whole-type rejection. Integer and BOOL programs never observe the
// float environment.
std::string floatEnvironmentRejection(const DeviceProfile& device, DataType compute, DataType storage,
                                      const char* laneName);

// Empty unless converting a `from` value to `to` on `device` can differ from
// native's conversion: a conversion between two different float formats (each
// side can hold, and a flushing conversion would zero, a subnormal -- a 16-bit
// float widened to FLOAT32 reads a subnormal operand, FLOAT32 narrowed to HALF
// rounds into the subnormal range) across a conversion leg the device flushes
// (FloatEnvironment::conversionLegPreserves of `from` or `to`). float
// <-> integer, integer -> float and BOOL conversions are exact on every
// environment: an integer result truncates a subnormal to 0 either way, and no
// integer converts to a subnormal. On a device that may assume no infinity or
// NaN (FloatEnvironment::preservesInfNan false) every conversion from a float
// declines: the source's NaN / infinity decides native's result.
std::string floatConversionRejection(const DeviceProfile& device, DataType from, DataType to, const char* laneName);

// The declared numeric properties (FloatEnvironment) a program computing in
// `compute` runs under on `device`, as the diagnostic text DSP diagnostics
// report next to the emitted member ("arithmetic flushes subnormals to zero
// (|error| < smallest FLOAT32 normal per operation); signed zero may become
// +0"); empty for an integer / BOOL compute type or a native environment.
std::string floatEnvironmentNumericProperties(const DeviceProfile& device, DataType compute);

// True when the active admission device (activeAdmissionDevice) is named and
// its float comparisons flush subnormals: the central walk then decides
// every float comparison on bit patterns (KernelExprEmitter.h).
bool activeDeviceComparisonsFlush();

// Registers a device a backend enumerated (at its device enumeration). The
// profile must name its ordinal (throws otherwise); one profile per
// (engine, ordinal), a re-registration replacing the previous one.
bool registerDeviceProfile(const std::string& engine, const DeviceProfile& profile);

// The devices registered for `engine`, in registration order.
std::vector<DeviceProfile> registeredDeviceProfiles(const std::string& engine);

// The registered profile of `engine` whose ordinal is `ordinal`; an ordinal
// below 0 (a slot not yet placed: targetDeviceId -1, "auto") names the
// thread's current device (AffinityManager::currentDeviceId()), the device an
// unplaced slot runs on. Empty when `out` is set; otherwise
// "no DeviceProfile registered for <engine> device <ordinal>" -- never an
// unrestricted stand-in, so a backend that registered no device admits
// nothing.
std::string findDeviceProfile(const std::string& engine, int ordinal, DeviceProfile& out);

// Fills every CUDA compute-capability-derived fact on `profile`: the bare
// "cuda:sm_<NN>" deviceId, the scalar arithmetic flags (fp16/bf16/fp8/fp64/
// int64/int8/storage16/subgroups/atomics), the matrix-unit operand types a
// tensor core takes at this sm version, and the device-atomic type list.
// This is the ONE sm -> capability derivation both GPU JIT lanes that
// target CUDA via sm version use: the Triton lane (graph/gpu/
// TritonGraphBackend.cpp, NVIDIA target case) and the NVRTC/PTX lane
// (graph/gpu/JitGraphBackendCommon.cu's jitDeviceProfile). Neither keeps a
// separate copy of the sm thresholds, so they cannot register two
// disagreeing profiles for the same physical device. Does not touch
// `engine`, `ordinal`, `acceleratorName`, `subgroupSize`,
// `maxWorkgroupSize`, `sharedMemoryBytes` or `maxScanTileWidth` -- those
// come from the caller's own device-attribute query (the two lanes reach
// the driver differently: CUDA runtime `cudaDeviceProp` vs Triton's driver-
// dispatch wrapper) or are lane-specific (maxScanTileWidth is Triton-only).
void applyCudaSmCapabilities(int smMajor, int smMinor, DeviceProfile& profile);

// Whether Triton lowers an int8 x int8 -> int32 tl.dot on this CUDA sm to an
// integer matrix instruction (IMMA, sm_80+). The ONE Triton fact both the live
// Triton profile builder (TritonGraphBackend.cpp) and the Triton canonical
// coverage samples apply over applyCudaSmCapabilities' dp4a-based int8Dot.
bool tritonCudaInt8Dot(int smMajor, int smMinor);

// Fills profile.sharedMemoryBytes with the CUDA per-block dynamic-shared-memory
// ceiling for `ordinal`, querying the opt-in maximum first (cudaDevAttrMaxShared-
// MemoryPerBlockOptin, up to ~163 KiB on sm_80+) and falling back to the static
// per-block default (cudaDevAttrMaxSharedMemoryPerBlock, 48 KiB) only if that query
// fails. Used by the NVRTC/PTX lane's jitDeviceProfile (graph/gpu/
// JitGraphBackendCommon.cu) -- the plain CUDA runtime query that lane and any future
// CUDA-only caller can share. The Triton lane's own tritonDeviceProfile (graph/gpu/
// TritonGraphBackend.cpp) keeps its separate tritonCudaDeviceGetAttribute-based
// query instead: Triton also targets non-NVIDIA backends through that dispatch
// wrapper (HIP/ZLUDA), which this direct cudaDeviceGetAttribute call does not go
// through. Leaves sharedMemoryBytes untouched (0 on a freshly constructed profile)
// on a non-CUDA build or when both queries fail; the caller decides its own further
// fallback (e.g. a cudaDeviceProp field already in hand).
void applyCudaSharedMemoryBudget(int ordinal, DeviceProfile& profile);

// Raises `cuFunction`'s per-launch dynamic shared memory ceiling to `requestedBytes`
// via CUDA's opt-in attribute (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) --
// required before cuLaunchKernel for any request above the static 48 KiB default a
// kernel may use without opting in. `cuFunction` is a raw CUfunction erased to
// void* so this header never includes the CUDA driver API. The ONE choke point both
// CUDA-targeting GPU JIT lanes call before launching a kernel that might need more
// than 48 KiB: Triton's configureCudaKernelSharedMemory (graph/gpu/
// TritonGraphBackend_internal.h) delegates its NVIDIA-target case here, and the
// NVRTC/PTX lane's GpuKernelLauncher::launchKernel (graph/gpu/GpuKernelLauncher.cu)
// calls it directly -- neither keeps a separate copy of the opt-in rule or the
// device's ceiling query, so a >48KB request is honored (or rejected with the same
// reason) identically regardless of which lane compiled the kernel. No-op (returns
// true) when requestedBytes is within the static 48 KiB default or cuFunction is
// null. On a non-CUDA build there is no opt-in mechanism, so a request above the
// static default always fails. `reason`, if non-null, is set to a diagnostic string
// whenever this returns false (the device's opt-in ceiling query failed, the
// request exceeds that ceiling, or cuFuncSetAttribute itself failed).
bool requestCudaDynamicSharedMemory(void* cuFunction, LongType requestedBytes, int ordinal, std::string* reason);

// Fills every capability fact a StableHLO/PJRT TPU device profile names:
// the scalar arithmetic flags, the storage/compute type lists stableHlo
// element types map to, and the MXU operand types. TPU hardware has no f64
// execution unit, so fp64 is false. PJRT does expose the vendor's device-
// kind string (PJRT_DeviceDescription_Kind, e.g. libtpu's "v5e-8") and a
// NamedValue attribute list, but NEITHER names a per-generation precision /
// MXU-type list the admission could read as DeviceCapability facts -- the
// live registration (PjrtClientManager.cpp) names the reported kind in
// deviceId/acceleratorName as evidence and applies this ONE derivation to
// every generation, as do the offline coverage samples (canonicalProfiles'
// "tpu:v4"/"tpu:v5e"). A per-generation split needs a fact source; when one
// exists, both callers must switch to it together. Does not touch `engine`,
// `ordinal`, `deviceId` or `acceleratorName`.
void applyStableHloCapabilities(DeviceProfile& profile);

// The canonical sample profiles offline coverage reports for `engine`
// (CUDA sm_75 / sm_86 / sm_89; Vulkan desktop and Mali; NNAPI Edge TPU and
// GPU; ...), followed by every registered profile of that engine not already
// among them. Empty for an engine with neither: the census then reports it
// as "no device profile" with nothing translated -- coverage is never
// counted against a device that does not exist.
std::vector<DeviceProfile> coverageDeviceProfiles(const std::string& engine);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DEVICE_PROFILE_H
