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

#include <graph/kernelspec/AclElements.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/OneDnnElements.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

// `profile`'s storage list without `type`; the list must already be the explicit one.
void withholdStorage(DeviceProfile& profile, DataType type) {
  std::vector<DataType>& list = profile.storageTypes;
  list.erase(std::remove(list.begin(), list.end(), type), list.end());
}

}  // namespace

std::vector<DataType> storageTypesWithout(const std::vector<DataType>& excluded) {
  std::vector<DataType> types;
  if (excluded.empty()) return types;
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType type = dataTypeOf(static_cast<ElementKind>(kind));
    if (std::find(excluded.begin(), excluded.end(), type) == excluded.end()) types.push_back(type);
  }
  return types;
}

std::vector<DataType> spirvStorageTypesOf(const DeviceProfile& profile) {
  std::vector<DataType> excluded;
  // A 64-bit type the device lacks natively but the engine's lowering legalizes (DeviceProfile::legalizes:
  // DOUBLE exactly from integer operations, a 64-bit integer as word pairs) is held, not excluded: the
  // lowering converts.
  if (!profile.hasOrLegalizes(DeviceCapability::FP64)) excluded.push_back(DataType::DOUBLE);
  if (!profile.hasOrLegalizes(DeviceCapability::INT64)) {
    excluded.push_back(DataType::INT64);
    excluded.push_back(DataType::UINT64);
  }
  if (!profile.fp16) excluded.push_back(DataType::HALF);
  return storageTypesWithout(excluded);
}

void applyHostCpuDeviceFacts(DeviceProfile& profile, HostCpuLane lane, const HostCpuIsa& isa) {
  profile.hostMemory = true;
  profile.mapExtentsFromShapeTable = false;
  profile.fp16 = isa.fp16;
  profile.bf16 = isa.bf16;
  profile.fp8 = false;
  profile.fp64 = true;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.matrixUnitTypes.clear();
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  switch (lane) {
    case HostCpuLane::CPU_MLIR:
      // ADR-0194 section 7 amendment (ruling 80608be6): CpuKernelExprLane bounds a positions MAP's row loop by
      // stageRowCount and addresses every operand through its SHAPE_TABLE record (argumentExtent, argumentStride),
      // so a positions MAP described for this lane reads its index space from the table.
      profile.mapExtentsFromShapeTable = true;
      break;
    case HostCpuLane::TRITON_CPU:
      profile.matrixUnitTypes = {DataType::FLOAT32, DataType::DOUBLE};
      break;
    case HostCpuLane::ONEDNN_GRAPH:
      profile.storageTypes = oneDnnGraphStorageTypes();
      profile.computeTypes = {DataType::FLOAT32};
      // The operand types the lane's CONTRACT covers (OneDnnGraphKernelExprLane.cpp: FLOAT32, then
      // oneDnnIsaHalfTypes' BFLOAT16 and HALF where the ISA computes them), in that order.
      profile.matrixUnitTypes = {DataType::FLOAT32};
      if (isa.bf16) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
      if (isa.fp16) profile.matrixUnitTypes.push_back(DataType::HALF);
      break;
    case HostCpuLane::OPENVINO:
      profile.matrixUnitTypes = {DataType::FLOAT32};
      break;
    case HostCpuLane::MLX:
      // MLX's CPU matmul reaches cblas_sgemm for FLOAT32 and cblas_dgemm for DOUBLE (mlx/backend/cpu/gemms/cblas.cpp),
      // the operand types the lane's CONTRACT covers (MlxKernelExprLane.cpp's mlxTensorTable), as TRITON_CPU's above.
      profile.matrixUnitTypes = {DataType::FLOAT32, DataType::DOUBLE};
      break;
  }
}

void applyAclNeonDeviceFacts(DeviceProfile& profile, const AclNeonIsa& isa) {
  profile.hostMemory = true;
  // The ACL tensor storage table, less HALF on a CPU without FP16. The lane moves a HALF tensor in
  // and out of its FLOAT32 compute only through aclCastConvert (AclKernelExprLane.cpp: NECast and
  // NEDepthConvertLayer, which validate through cpu::CpuCast), and the cast kernel's validate
  // declines a HALF tensor when the CPU has no FP16: ARM_COMPUTE_RETURN_ERROR_ON_CPU_F16_UNSUPPORTED
  // on src and dst, src/cpu/kernels/CpuCastKernel.cpp:78-79 of the pinned ACL v25.04
  // (cmake/Dependencies.cmake), which tests CPUInfo::has_fp16() (src/core/CPP/Validate.h). No lane
  // rule states that ISA fact, so this list is where the device does.
  profile.storageTypes = aclStorageTypes();
  if (!isa.fp16) withholdStorage(profile, DataType::HALF);
  profile.computeTypes = {DataType::FLOAT32, DataType::INT32, DataType::BOOL};
  profile.fp16 = isa.fp16;
  profile.bf16 = isa.bf16;
  profile.fp8 = false;
  profile.fp64 = false;
  profile.int64 = false;
  profile.int8 = isa.int8;
  // 16-bit loads / stores hold on every AArch64 CPU: which 16-bit types the device holds is the
  // list above, not this flag.
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  // The operand types the lane's CONTRACT takes onto NEGEMM (AclKernelExprLane.cpp's aclTensorTable):
  // FLOAT32 directly, HALF and BFLOAT16 widened to it and narrowed back.
  profile.matrixUnitTypes = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
}

void applyNnapiDeviceFacts(DeviceProfile& profile, bool edgeTpu) {
  profile.hostMemory = false;
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.fp16 = true;
  profile.bf16 = false;
  profile.fp8 = false;
  profile.fp64 = false;
  profile.int64 = false;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  profile.matrixUnitTypes = {DataType::FLOAT32};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  if (edgeTpu) profile.quantizedFormats.push_back(QuantFormat::GGML_Q4_K);
}

void applyMlxDeviceFacts(DeviceProfile& profile, MlxBackendKind kind) {
  if (kind == MlxBackendKind::CPU) {
    applyHostCpuDeviceFacts(profile, HostCpuLane::MLX, kHostCpuLibraryIsa);
    return;
  }
  profile.hostMemory = false;
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.fp16 = true;
  profile.bf16 = true;
  profile.fp8 = false;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = true;
  profile.subgroupSize = 32;
  profile.atomics = true;
  profile.matrixUnitTypes = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  profile.floatEnvironment = FloatEnvironment();
  // No MLX GPU device computes or holds float64. mlx/array.cpp's array constructor throws "float64 is not
  // supported on the GPU" for every primitive whose stream device is mx::Device::gpu, and that one enumerator is
  // both Metal and MLX's CUDA backend (mlx/backend/cuda/cholesky.cu: "float64 is rejected on GPU streams at array
  // construction"). It is the MLX library's rule, not the silicon's: a CUDA part has f64, the MLX device on it does
  // not. Nor does MLX have an 8-bit float dtype. So both GPU kinds withhold DOUBLE and FP8 from their storage list
  // rather than naming types the device cannot hold, and the lane's lowering legalizes them (MlxKernelExprLane.cpp
  // registers FP64_SOFT_EXACT and FP8_WIDEN_NARROW): a DOUBLE is carried as its 64-bit IEEE pattern (a uint64
  // array) and computed EXACTLY from integer operations by the central SoftFloat64, an FP8 value is its UINT8 code
  // widened to FLOAT32 and narrowed back by the central compositions, so a DOUBLE or FP8 cell is admitted
  // (DeviceProfile::holdsStorage / computesIn through the legalization), never declined and never narrowed.
  profile.fp64 = false;
  profile.storageTypes = storageTypesWithout({DataType::DOUBLE, DataType::FLOAT8, DataType::FLOAT8_E5M2});
  if (kind == MlxBackendKind::METAL) {
    // Metal's matrix-unit types are simdgroup_matrix's operand types: tokenContract's CONTRACT EMIT
    // (MlxKernelExprLane.cpp's mlxTensorTable, which also covers CONTRACT to FLOAT32-accumulation only).
    // Metal's float comparisons and cast-to-bool read a subnormal float32 /
    // bfloat16 operand as zero (ml-explore/mlx#4205). The central walk decides every
    // float CMP_* / TRUTH on bit patterns for this device (KernelExprEmitter.h's
    // emitPredicateOnBits over MlxExprLane::exprConversionLane) and expands
    // MIN / MAX into SELECT over those comparisons. The lane's own MAX / MIN /
    // ARGMAX / ARGMIN reduction over floats decides on the operands' monotone
    // integer key (mlxsoft::orderKey), which it declares to the table through
    // comparesFloatFoldsOnBits, so TensorLaneTable's comparison-flush rule
    // admits it with the NaN-first rule and the lowest-position tie intact.
    profile.floatEnvironment.comparisonsPreserveSubnormals = false;
    // Metal's ALU also flushes a subnormal float32 arithmetic/transcendental
    // RESULT to a zero of the same sign (same ml-explore/mlx#4205 hardware
    // behavior as the comparison leg above; this is NOT the same fact and must
    // not be inferred from comparisonsPreserveSubnormals -- the SDK can flush
    // one leg without the other). EXP(x) for very negative x (e.g. sdExp's own
    // -88 clamp bound, KernelExpr.cpp) rounds to a FLOAT32 result below 2^-126
    // and is flushed here to exactly 0 rather than kept as the true subnormal
    // native preserves. Declared false (rather than left at the true default)
    // so central admission's declared-numeric-property bound (DeviceProfile.h's
    // FloatEnvironment doc, floatEnvironmentNumericProperties) applies: every
    // row whose FLOAT32 compute runs an arithmetic/transcendental op on this
    // device is reported, next to its proof line, as admitted only within
    // "operands and result inside the smallest FLOAT32 normal of native's" --
    // not silently treated as bit-exact with native. This does NOT by itself
    // resolve the specific 0 * infinity = NaN divergence that the
    // flushed-to-zero EXP-derived factor in softplus_bp / selu_bp /
    // LogSigmoidDerivative's backward row can reach when the OTHER multiplicand
    // (the upstream gradient) is itself infinite: that is a special-value
    // (NaN-vs-finite/infinite) mismatch, never covered by a magnitude bound, and
    // remains a separately-tracked gap in those three rows' composition (see
    // KernelPrimitiveValueTest's MLX inf-gradient cases for softplus_bp /
    // selu_bp / log_sigmoid_bp) -- declaring this fact here only stops every
    // OTHER FLOAT32 arithmetic/transcendental row on this device from being
    // wrongly held to raw-bit-exact comparison against native.
    profile.floatEnvironment.arithmeticPreservesSubnormals = false;
  }
  // MLX's CUDA backend keeps every default float-environment fact: its kernels are built by nvcc and its JIT by
  // NVRTC with neither -ftz nor --use_fast_math (mlx/backend/cuda/CMakeLists.txt, jit_module.cpp). Its matrix
  // units are tensor cores plus cuBLAS fp32 -- HALF, BFLOAT16 and FLOAT32, the list set above.
}

void applyLevelZeroDeviceFacts(DeviceProfile& profile, const LevelZeroReportedFacts& reported) {
  profile.hostMemory = false;
  profile.fp16 = reported.fp16;
  // No module flag reports bfloat16 or fp8 arithmetic: neither is claimed.
  profile.bf16 = false;
  profile.fp8 = false;
  // The hardware fact. A device without it computes DOUBLE exactly through the lane's FP64_SOFT_EXACT legalization.
  profile.fp64 = reported.fp64;
  // The Kernel environment's base capabilities (Int64, Int8, Int16): arithmetic and byte / halfword access hold on
  // every device, and BOOL is one byte (i8 on the SPIR-V wire), so 8-bit storage follows int8.
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = profile.int8;
  profile.int8Dot = reported.int8Dot;
  profile.subgroups = true;
  profile.atomics = true;
  profile.atomicTypes = {DataType::INT32, DataType::UINT32};
  if (reported.int64Atomics) {
    profile.atomicTypes.push_back(DataType::INT64);
    profile.atomicTypes.push_back(DataType::UINT64);
  }
  // The float environment, from what each hardware float width reports (DeviceClassFacts.h). A width without
  // hardware floats is computed exactly from integer operations (FP64_SOFT_EXACT, FP16_WIDEN_NARROW), so it holds
  // every fact.
  const bool f16Denorms = !reported.fp16 || reported.fp16Denorms;
  const bool f16InfNan = !reported.fp16 || reported.fp16InfNan;
  const bool f64Denorms = !reported.fp64 || reported.fp64Denorms;
  const bool f64InfNan = !reported.fp64 || reported.fp64InfNan;
  const bool denorms = f16Denorms && reported.fp32Denorms && f64Denorms;
  const bool infNan = f16InfNan && reported.fp32InfNan && f64InfNan;
  FloatEnvironment& environment = profile.floatEnvironment;
  environment = FloatEnvironment();
  environment.arithmeticPreservesSubnormals = denorms;
  // A width that may fold an unordered compare is no more exact than a flushing one (FloatEnvironment's contract).
  environment.comparisonsPreserveSubnormals = denorms && infNan;
  // FLOAT32 <-> DOUBLE / FP8 and HALF <-> FLOAT32 are exact on every device: the lowering's legalized facts, as
  // VulkanDeviceContext states them for the same passes. The float-controls masks (LevelZeroKernelProducer::
  // targetProfileOf) are the hardware widths when `denorms` holds (and, for the signed-zero / Inf / NaN mask,
  // `infNan` too), else 0. So:
  //  - when `denorms` and `infNan` both hold, the hardware OpFConvert legs are exact natively (the raw facts
  //    fp32Denorms && f64Denorms and f16Denorms && fp32Denorms && f16InfNan are both true);
  //  - otherwise addSpirvLegalizationPasses adds the shared f32 <-> f64 legalization (the Float32 mask bit is clear)
  //    and the f16 <-> f32 one (both legs are not native-exact), and those return native's bits for every
  //    subnormal operand and result.
  // A device that may assume no NaN or infinity still declines every float conversion, through preservesInfNan
  // (floatConversionRejection). Soft binary64 and FP16_WIDEN_NARROW convert on integer bits.
  environment.conversionsPreserveSubnormals = true;
  environment.halfConversionsPreserveSubnormals = true;
  // BFLOAT16 is stored as its raw 16 bits and widened / narrowed with integer shifts and rounding (the shared BF16
  // lowering): no float instruction converts it.
  environment.bfloat16ConversionsPreserveSubnormals = true;
  environment.preservesSignedZero = true;
  environment.preservesInfNan = infNan;
  profile.subgroupSize = reported.subgroupSize;
  profile.maxWorkgroupSize = reported.maxWorkgroupSize;
  profile.maxGroupCountX = reported.maxGroupCountX;
  profile.sharedMemoryBytes = reported.sharedMemoryBytes;
  profile.computeTypes.clear();
  profile.matrixUnitTypes.clear();
  profile.quantizedFormats.clear();
  // A module declares Float64, Int64 and Float16 only from these facts, so the storage list follows them. The list is
  // legalization-aware (a type the engine's lowering converts is held), which is the engine's: `profile.engine` is
  // already set, as this function's contract states.
  profile.storageTypes = spirvStorageTypesOf(profile);
}

LevelZeroReportedFacts levelZeroClassFacts(LevelZeroGpuClass tier, LevelZeroFloatTier floats) {
  LevelZeroReportedFacts facts;
  facts.fp16 = true;
  facts.int8Dot = true;
  facts.int64Atomics = true;
  facts.subgroupSize = 32;
  switch (tier) {
    case LevelZeroGpuClass::XE_LP:
      // Gen12LP: ftrSupportsFP64 and ftrSupportsFP64Emulation are both false, maxProgrammableSlmSize is 64 KiB. The
      // workgroup limit is SKU-dependent (an 8-EU subslice holds 8 EUs x 7 threads x SIMD8 = 448 invocations), so the
      // tier claims the power of two below it.
      facts.fp64 = false;
      facts.maxWorkgroupSize = 256;
      facts.sharedMemoryBytes = 64 * 1024;
      break;
    case LevelZeroGpuClass::XE_HPG:
      facts.fp64 = false;
      facts.maxWorkgroupSize = 1024;
      facts.sharedMemoryBytes = 64 * 1024;
      break;
    case LevelZeroGpuClass::XE_HPC:
      facts.fp64 = true;
      facts.maxWorkgroupSize = 1024;
      facts.sharedMemoryBytes = 128 * 1024;
      break;
  }
  // Every tier claims INF_NAN for each width it computes in hardware: a device that may assume no infinity or NaN
  // declines every float conversion and comparison, so no tier is built for it, and it meets none. A native tier
  // also claims DENORM there. A flushing tier claims it nowhere, so a device that flushes on any width meets it, and
  // its kernels take the shared subnormal legalizations at every hardware width (float-controls masks 0,
  // LevelZeroKernelProducer::targetProfileOf). DeviceProfile::unmetClaim compares these facts as lower bounds, so a
  // device is never admitted under a claim it does not keep.
  const bool denorms = floats == LevelZeroFloatTier::PRESERVES_SUBNORMALS;
  facts.fp16Denorms = facts.fp16 && denorms;
  facts.fp16InfNan = facts.fp16;
  facts.fp32Denorms = denorms;
  facts.fp32InfNan = true;
  facts.fp64Denorms = facts.fp64 && denorms;
  facts.fp64InfNan = facts.fp64;
  return facts;
}

const char* levelZeroClassDeviceId(LevelZeroGpuClass tier, LevelZeroFloatTier floats) {
  const bool flushes = floats == LevelZeroFloatTier::FLUSHES_SUBNORMALS;
  switch (tier) {
    case LevelZeroGpuClass::XE_LP: return flushes ? "levelzero:xe-lp-ftz" : "levelzero:xe-lp";
    case LevelZeroGpuClass::XE_HPG: return flushes ? "levelzero:xe-hpg-ftz" : "levelzero:xe-hpg";
    case LevelZeroGpuClass::XE_HPC: return flushes ? "levelzero:xe-hpc-ftz" : "levelzero:xe-hpc";
  }
  return "levelzero:unknown";
}

const char* levelZeroClassName(LevelZeroGpuClass tier, LevelZeroFloatTier floats) {
  const bool flushes = floats == LevelZeroFloatTier::FLUSHES_SUBNORMALS;
  switch (tier) {
    case LevelZeroGpuClass::XE_LP:
      return flushes ? "Intel Xe-LP integrated GPU, flushing subnormals (Level Zero)"
                     : "Intel Xe-LP integrated GPU (Level Zero)";
    case LevelZeroGpuClass::XE_HPG:
      return flushes ? "Intel Xe-HPG GPU, flushing subnormals (Level Zero)" : "Intel Xe-HPG GPU (Level Zero)";
    case LevelZeroGpuClass::XE_HPC:
      return flushes ? "Intel Xe-HPC GPU, flushing subnormals (Level Zero)" : "Intel Xe-HPC GPU (Level Zero)";
  }
  return "Intel GPU (Level Zero)";
}

void applyTritonIntelDeviceFacts(DeviceProfile& profile, const LevelZeroReportedFacts& reported,
                                 const LevelZeroFloatAtomics& floatAtomics, int threadsPerWarp) {
  profile.hostMemory = false;
  profile.fp16 = reported.fp16;
  profile.fp64 = reported.fp64;
  // The lowering annotates bf16 conversion instructions, DPAS and 2D block IO false (Level Zero core reports none of
  // them), so no bf16 arithmetic, fp8 or matrix unit is claimed.
  profile.bf16 = false;
  profile.fp8 = false;
  profile.matrixUnitTypes.clear();
  // Triton has no soft binary64: a device without fp64 hardware stores no DOUBLE.
  if (!profile.fp64) profile.storageTypes = storageTypesWithout({DataType::DOUBLE});
  // Byte loads and stores; no integer tl.dot is claimed until it is verified on XPU.
  profile.storage8 = true;
  profile.int8Dot = false;
  // The width every kernel is compiled for (ttg.threads-per-warp), which the launch's work-group is a multiple of.
  profile.subgroupSize = threadsPerWarp;
  profile.maxWorkgroupSize = reported.maxWorkgroupSize;
  profile.maxGroupCountX = reported.maxGroupCountX;
  profile.sharedMemoryBytes = reported.sharedMemoryBytes;

  profile.atomics = true;
  profile.atomicTypes = {DataType::INT32, DataType::UINT32};
  if (reported.int64Atomics) {
    profile.atomicTypes.push_back(DataType::INT64);
    profile.atomicTypes.push_back(DataType::UINT64);
  }
  if (floatAtomics.fp32GlobalAdd) profile.atomicTypes.push_back(DataType::FLOAT32);
  if (reported.fp16 && floatAtomics.fp16GlobalAdd) profile.atomicTypes.push_back(DataType::HALF);
  if (reported.fp64 && floatAtomics.fp64GlobalAdd) profile.atomicTypes.push_back(DataType::DOUBLE);

  // The hardware float environment: Triton's kernels compute and convert with hardware instructions, so each fact
  // holds only where every hardware width involved reports it.
  const bool f16Denorms = !reported.fp16 || reported.fp16Denorms;
  const bool f16InfNan = !reported.fp16 || reported.fp16InfNan;
  const bool f64Denorms = !reported.fp64 || reported.fp64Denorms;
  const bool f64InfNan = !reported.fp64 || reported.fp64InfNan;
  const bool denorms = f16Denorms && reported.fp32Denorms && f64Denorms;
  const bool infNan = f16InfNan && reported.fp32InfNan && f64InfNan;
  FloatEnvironment& environment = profile.floatEnvironment;
  environment = FloatEnvironment();
  environment.arithmeticPreservesSubnormals = denorms;
  environment.comparisonsPreserveSubnormals = denorms && infNan;
  environment.conversionsPreserveSubnormals = reported.fp32Denorms && f64Denorms;
  environment.halfConversionsPreserveSubnormals = f16Denorms && reported.fp32Denorms;
  environment.bfloat16ConversionsPreserveSubnormals = reported.fp32Denorms;
  environment.preservesInfNan = infNan;
}

namespace {
bool amdArchStartsWith(const std::string& arch, const std::string& prefix) {
  return arch.compare(0, prefix.size(), prefix) == 0;
}

// global_atomic_add_f64 (FLATInstructions.td: SubtargetPredicate HasFlatBufferGlobalAtomicFaddF64Inst). AMDGPU.td
// enables FeatureFlatBufferGlobalAtomicFaddF64Inst in FeatureISAVersion9_0_A (gfx90a), FeatureISAVersion9_4_Common
// (gfx942, gfx9-4-generic, and gfx950 through FeatureISAVersion9_5_Common) and FeatureISAVersion12_50 (gfx1250,
// gfx1251); FeatureISAVersion11_Common (gfx11xx) and the gfx10 / consumer gfx9 sets do not carry it.
bool amdHasGlobalAtomicFaddF64(const std::string& arch) {
  return arch == "gfx90a" || arch == "gfx9-4-generic" || amdArchStartsWith(arch, "gfx94") ||
         amdArchStartsWith(arch, "gfx95") || amdArchStartsWith(arch, "gfx125");
}

// The LDS one work-group addresses (AMDGPU.td FeatureAddressableLocalMemorySize*, the value LLVM AMDGPU's
// getAddressableLocalMemorySize reports for the architecture):
//   gfx6xx  32768   FeatureSouthernIslands
//   gfx950  163840  FeatureISAVersion9_5_Common
//   gfx1250 327680  FeatureISAVersion12_50 (gfx1251 lists its features)
//   every other gfx7 / gfx8 / gfx9 (gfx9xx through FeatureISAVersion9_0_Common, gfx942 FeatureISAVersion9_4_2,
//   gfx9-4-generic FeatureISAVersion9_4_Generic), gfx10, gfx11 and gfx12: 65536 (FeatureSeaIslands,
//   FeatureVolcanicIslands, FeatureGFX10, FeatureGFX11, FeatureISAVersion12).
LongType amdAddressableLocalMemoryBytes(const std::string& arch) {
  if (amdArchStartsWith(arch, "gfx95")) return 163840;
  if (amdArchStartsWith(arch, "gfx125")) return 327680;
  if (amdArchStartsWith(arch, "gfx6")) return 32768;
  return 65536;
}

// MFMA (AMDGPU.td FeatureMAIInsts): FeatureISAVersion9_0_MI_Common (:1716), which FeatureISAVersion9_0_8 (gfx908,
// :1744-1745) and FeatureISAVersion9_0_A (gfx90a, :1758-1759) extend, and FeatureISAVersion9_4_Common (:1801: gfx942,
// gfx9-4-generic, gfx950). The consumer gfx9 sets (FeatureISAVersion9_0_Consumer_Common: gfx900, gfx902, gfx904,
// gfx906, gfx909, gfx90c, gfx9-generic) carry none.
bool amdHasMfma(const std::string& arch) {
  return arch == "gfx908" || arch == "gfx90a" || arch == "gfx9-4-generic" || amdArchStartsWith(arch, "gfx94") ||
         amdArchStartsWith(arch, "gfx95");
}

// MFMA over bf16 in the forms Triton lowers to (the _1k variants, VOP3PInstructions.td SubtargetPredicate
// isGFX90APlus :1186): every MFMA architecture except gfx908.
bool amdHasMfmaBf16(const std::string& arch) { return amdHasMfma(arch) && arch != "gfx908"; }

// WMMA over f16 and bf16 (VOP3PInstructions.td): GFX11 under isGFX11Only (:1427-1457), GFX12 under
// isGFX12PlusNot12_50 (:1993-2027) and gfx1250 / gfx1251 under isGFX125xOnly (:2047-2061, the 16x16x32 forms). These
// are generation predicates, not features: the generations are FeatureGFX11 (AMDGPU.td:1563) and FeatureGFX12
// (:1586), whose processors are exactly the gfx11xx / gfx12xx names (GCNProcessors.td: gfx1100-gfx1153 and
// gfx11-generic :291-309; gfx1200, gfx1201, gfx12-generic, gfx1250, gfx1251 :316-330).
bool amdHasWmma(const std::string& arch) {
  return amdArchStartsWith(arch, "gfx11") || amdArchStartsWith(arch, "gfx12");
}

// fp8 / bf8: FeatureFP8Insts on gfx942 (FeatureISAVersion9_4_2 :1844) and gfx950 (FeatureISAVersion9_5_Common :1825);
// GFX12's FeatureFP8ConversionInsts (FeatureISAVersion12 :2047, FeatureISAVersion12_50 :2089) with the fp8 WMMA forms
// (VOP3PInstructions.td :2000, :2027, :2052). gfx9-4-generic (FeatureISAVersion9_4_Generic :1850-1853) does not add
// FeatureFP8Insts.
bool amdHasFp8(const std::string& arch) {
  return amdArchStartsWith(arch, "gfx94") || amdArchStartsWith(arch, "gfx95") || amdArchStartsWith(arch, "gfx12");
}
}  // namespace

void applyTritonAmdDeviceFacts(DeviceProfile& profile, const std::string& arch) {
  profile.deviceId = "hip:" + arch;
  // GFX9 is wave64 only (FeatureGFX9, AMDGPU.td:1520); GFX10 and later run wave32.
  const bool gfx9 = amdArchStartsWith(arch, "gfx9");
  const bool wmma = amdHasWmma(arch);
  profile.subgroupSize = gfx9 ? 64 : 32;
  profile.sharedMemoryBytes = amdAddressableLocalMemoryBytes(arch);
  profile.bf16 = amdHasMfmaBf16(arch) || wmma;
  profile.fp8 = amdHasFp8(arch);
  profile.matrixUnitTypes.clear();
  if (amdHasMfma(arch) || wmma) profile.matrixUnitTypes.push_back(DataType::HALF);
  if (amdHasMfmaBf16(arch) || wmma) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
  profile.atomicTypes = {DataType::FLOAT32, DataType::INT32, DataType::INT64, DataType::UINT32, DataType::UINT64};
  if (amdHasGlobalAtomicFaddF64(arch)) profile.atomicTypes.push_back(DataType::DOUBLE);
  // Byte loads / stores; no integer tl.dot is claimed until it is verified on HIP.
  profile.storage8 = true;
  profile.int8Dot = false;
}

}  // namespace kernelspec
}  // namespace sd
