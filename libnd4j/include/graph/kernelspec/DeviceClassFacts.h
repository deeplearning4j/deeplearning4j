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

#ifndef LIBND4J_KERNELSPEC_DEVICECLASSFACTS_H
#define LIBND4J_KERNELSPEC_DEVICECLASSFACTS_H

#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>
#include <vector>

namespace sd {
namespace kernelspec {

// The capability facts of the device classes the CPU-side graph lanes run on, declared with no
// vendor SDK, no LLVM and no device query, so that the profile a backend registers and the
// canonical sample of the same class (canonicalProfiles, DeviceProfile.cpp) read ONE definition.
// A function below sets every DeviceProfile field its class fixes: the capability booleans, the
// storage / compute / matrix-unit / atomic type sets, the quantized formats, the float environment
// and the host-memory fact. What it leaves alone is what a registered device reads live (the
// machine's ISA probe, the linked runtime's API list, the selected device's name and ordinal) and
// the sample's identity (deviceId, acceleratorName, ordinal); the builder applies the probed
// values through the function's parameters, the sample the documented constants named next to
// each parameter. A fact a function sets is written nowhere else.
//
// An admission rule keyed on one of these facts is the rule's, not the function's: ADMISSION ==
// BUILD (ADR-0141) means a lane admits exactly what it emits, so a fact that says the device
// holds a type or has a unit is a statement about the device as the lane uses it.

// The lanes that run on a host CPU. The device is the same machine for each; the lane decides the
// one set-valued fact the machine does not fix: which operand types its CONTRACT multiplies
// natively.
//   CPU_MLIR      no matrix unit: CONTRACT is a vector inner-product tile
//                 (CpuKernelExprMetadata.h SD_CPU_TENSOR_CAPABILITIES), never a unit's primitive.
//   TRITON_CPU    FLOAT32 and DOUBLE, both through the FMA / dot lowering the pinned pipeline
//                 selects (TritonCpuGraphBackend.cpp).
//   ONEDNN_GRAPH  FLOAT32, plus BFLOAT16 where isa.bf16 and HALF where isa.fp16: oneDNN's own GEMM
//                 over the types oneDnnIsaHalfTypes lists (OneDnnGraphKernelExprLane.cpp's
//                 tokenContract and CONTRACT coverage); the storage set is the Graph API's
//                 (oneDnnGraphStorageTypes) and compute is FLOAT32.
//   OPENVINO      FLOAT32, the CPU plugin's GEMM (OpenVinoKernelExprLane.cpp's tokenContract).
//   MLX           FLOAT32, MLX's no_gpu CPU backend (MlxKernelExprLane.cpp's contraction).
enum class HostCpuLane : uint8_t { CPU_MLIR, TRITON_CPU, ONEDNN_GRAPH, OPENVINO, MLX };

// The vector-ISA facts of a host CPU: native half-precision and native bfloat16 arithmetic. For
// HostCpuLane::ONEDNN_GRAPH they are oneDnnIsaComputes(HALF, OneDnnTypeCheck::DATA_TYPE) and
// oneDnnIsaComputes(BFLOAT16, OneDnnTypeCheck::DATA_TYPE) (OneDnnElements.h; OneDnnGraphBackend.cpp's
// device profile), which also name the 16-bit operand types of the device's matrix unit.
struct HostCpuIsa {
  bool fp16;
  bool bf16;
};

// The ISA of the MLX CPU backend (applyMlxDeviceFacts): MLX selects its own kernels per instruction
// set and the lane's tables gate each primitive, so the device claims both.
constexpr HostCpuIsa kHostCpuLibraryIsa = {true, true};

// A host CPU as `lane` runs on it: host-addressable memory (a NativeSlotRegion runs inside its
// graph), every scalar type held (FP64, INT64, INT8), byte and 16-bit loads / stores (STORAGE8,
// STORAGE16), no FP8, no packed int8 dot, no cross-lane collective and no device atomic (a row is
// one thread, or the lane hands the whole tensor to a library), and the native float environment.
// `isa` gives FP16 and BF16 (and, for ONEDNN_GRAPH, the 16-bit matrix-unit types).
void applyHostCpuDeviceFacts(DeviceProfile& profile, HostCpuLane lane, const HostCpuIsa& isa);

// The ISA facts the ARM Compute Library runtime reports for the CPU it runs on.
struct AclNeonIsa {
  bool fp16;   // HelperCapability::FLOAT16_COMPUTE
  bool bf16;   // HelperCapability::BFLOAT16_COMPUTE
  bool int8;   // HelperCapability::INT8_COMPUTE
};

// An ARM Compute Library NEON / SVE device: host memory; storage is the ACL tensor storage table
// (aclStorageTypes(), AclElements.h) without HALF when the CPU has no FP16, and the lane's own
// domain (aclLaneStorageDomain) decides which rows it binds; compute in FLOAT32 / INT32 / BOOL
// (HALF and BFLOAT16 compute through FLOAT32); no FP64 / INT64 arithmetic; no subgroup or atomic.
// FLOAT32, HALF and BFLOAT16 are the matrix-unit types: the operand types the lane's CONTRACT
// takes onto NEGEMM (HALF and BFLOAT16 widened to FLOAT32 and narrowed back). Byte storage holds
// because BOOL (held as U8), INT8 and UINT8 are each one byte, and 16-bit storage (STORAGE16)
// because every AArch64 CPU loads and stores a halfword: which 16-bit types the device holds is its
// list, and `isa.fp16` decides whether HALF is in it.
void applyAclNeonDeviceFacts(DeviceProfile& profile, const AclNeonIsa& isa);

// An Android NNAPI device: it declares no storage or compute type list, so holdsStorage and
// computesIn hold every type. FP64 and INT64 arithmetic are absent (the flags are false), and no
// BFLOAT16 tensor type exists. Which storage types the lane binds, none of them 64-bit, is the
// lane's own four-entry table (nnapiStorageElements: FLOAT32, FLOAT16, INT32, BOOL), not a device
// list. Byte storage holds because BOOL is ANEURALNETWORKS_TENSOR_BOOL8. There is no subgroup and
// no atomic (the lane hands a whole graph to the driver), FLOAT32 is the one matrix-unit type
// (ANEURALNETWORKS_BATCH_MATMUL), and on the Edge TPU the GGML Q4_K per-channel CONV_2D path's
// quantized format is read. That path's packed weight is INT8 / UINT8 with GGML_Q4_K, which the
// central route admits only because the device holds every storage type and reads GGML_Q4_K: a
// four-type storage list would decline it, so the lists stay empty.
void applyNnapiDeviceFacts(DeviceProfile& profile, bool edgeTpu);

// The backend a registered MLX device runs on.
enum class MlxBackendKind : uint8_t { CPU, METAL, CUDA };

// An MLX device: the CPU backend is the host CPU of HostCpuLane::MLX; Metal and CUDA are
// accelerators with simdgroup / warp collectives (width 32), HALF / BFLOAT16 / FLOAT32 matrix-unit
// types, and byte storage. Metal has no FP64, so it computes no DOUBLE and its storage list
// withholds DOUBLE, and it flushes subnormals in arithmetic and comparisons; MLX's CUDA backend
// runs on the CUDA device and keeps FP64 and the native float environment.
void applyMlxDeviceFacts(DeviceProfile& profile, MlxBackendKind kind);

// Every storage type except `excluded`, for a device whose storageTypes list withholds some. An
// empty `excluded` gives the empty list, which holdsStorage reads as "every type".
std::vector<DataType> storageTypesWithout(const std::vector<DataType>& excluded);

// The storage list of a SPIR-V device (Vulkan, Level Zero): a module declares Float64, Int64 and
// Float16 only from the profile's fp64, int64 and fp16 facts (SpirvTargetProfile.cpp), so a type
// whose capability the profile lacks is not held (DOUBLE without fp64, INT64 and UINT64 without
// int64, HALF without fp16); empty, "every type", when none is withheld.
std::vector<DataType> spirvStorageTypesOf(const DeviceProfile& profile);

// What one Level Zero device reports through its property queries, with no ze header: the quantities
// ze_device_module_properties_t's flags and ze_device_compute_properties_t carry. The live decode of those
// structs (deviceProfileFromLevelZeroProperties, graph/levelzero/LevelZeroDeviceProfile.cpp) and the canonical
// capability tiers below both state their device as one of these, and applyLevelZeroDeviceFacts turns it into the
// DeviceProfile, so a measured device and a canonical sample of its tier are built by one definition.
struct LevelZeroReportedFacts {
  bool fp16 = false;               // ZE_DEVICE_MODULE_FLAG_FP16
  bool fp64 = false;               // ZE_DEVICE_MODULE_FLAG_FP64: binary64 arithmetic in the hardware
  bool int8Dot = false;            // ZE_DEVICE_MODULE_FLAG_DP4A: the packed 8-bit dot product
  bool int64Atomics = false;       // ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS
  int subgroupSize = 0;            // the widest of ze_device_compute_properties_t::subGroupSizes
  int maxWorkgroupSize = 0;        // ze_device_compute_properties_t::maxTotalGroupSize
  LongType maxGroupCountX = 0;     // ze_device_compute_properties_t::maxGroupCountX (0: not stated)
  LongType sharedMemoryBytes = 0;  // ze_device_compute_properties_t::maxSharedLocalMemory
  // ze_device_module_properties_t::fp16flags / fp32flags / fp64flags, decoded per width. A width the device
  // does not compute in hardware (no FP16 / FP64 module flag) reports nothing, and its facts stay false.
  bool fp16Denorms = false;        // ZE_DEVICE_FP_FLAG_DENORM on fp16flags
  bool fp16InfNan = false;         // ZE_DEVICE_FP_FLAG_INF_NAN on fp16flags
  bool fp32Denorms = false;        // ZE_DEVICE_FP_FLAG_DENORM on fp32flags
  bool fp32InfNan = false;         // ZE_DEVICE_FP_FLAG_INF_NAN on fp32flags
  bool fp64Denorms = false;        // ZE_DEVICE_FP_FLAG_DENORM on fp64flags
  bool fp64InfNan = false;         // ZE_DEVICE_FP_FLAG_INF_NAN on fp64flags
};

// A Level Zero device (the KERNEL-flavor SPIR-V lane: Kernel + Addresses, CrossWorkgroup buffers). The facts
// `reported` states come from the query; the rest are the lane's own, fixed for every Level Zero device:
//  - Int64, Int8 and Int16 are base capabilities of the Kernel environment the lane's modules declare
//    (SpirvTargetProfile.cpp's buildSpirvTargetEnv), so INT64 arithmetic and byte / halfword access hold on every
//    device, and 8-bit storage follows int8 (BOOL is one byte, i8 on the SPIR-V wire).
//  - Subgroups and device atomics hold: 32-bit integer atomics are core to the environment, and the 64-bit widths
//    join them exactly when `reported.int64Atomics`.
//  - No module flag reports bfloat16 or fp8 arithmetic, a matrix unit or a quantized format, so none is claimed.
//  - `fp64` is the HARDWARE fact (a device without it computes DOUBLE EXACTLY through the lane's FP64_SOFT_EXACT
//    legalization: the shared soft binary64 passes of the MLIR pipeline, graph/vulkan/VulkanSoftFloat64.cpp over
//    the central kernelspec/SoftFloat64.h, which LevelZeroKernelProducer.cpp inserts and declares with
//    registerEngineTypeLegalizations beside the pipeline that applies it, so it is a claim only where it is built),
//    and the storage list follows it (spirvStorageTypesOf).
// The float environment is what the device reports, per width it computes in hardware (f32 always, f16 with
// `fp16`, f64 with `fp64`), except the two conversion legs the lane's lowering legalizes. Facts:
//  - Arithmetic subnormals follow ZE_DEVICE_FP_FLAG_DENORM; infinities and NaNs follow ZE_DEVICE_FP_FLAG_INF_NAN.
//    These stay the RAW facts: they are what separates a flushing tier from a native one, and the float-controls
//    masks the lowering reads are derived from them (LevelZeroKernelProducer::targetProfileOf).
//  - Comparisons need both, as Vulkan's do.
//  - FLOAT32 <-> DOUBLE and HALF <-> FLOAT32 conversions are exact on every device (ADR-0191 phase 7). Unless the
//    environment is native (every hardware width preserves subnormals, infinities and NaNs), the masks are 0, and
//    addSpirvLegalizationPasses runs the shared f32 <-> f64 and f16 <-> f32 legalizations; when it is native, the
//    hardware conversions are exact. VulkanDeviceContext states the same legalized facts for the same passes.
//  - Signed zeros are kept: the Kernel (OpenCL) environment keeps IEEE signed zeros unless an instruction carries
//    the NSZ fast-math mode, and this lane emits no fast-math decoration.
//  - A width computed without hardware floats constrains nothing: DOUBLE through FP64_SOFT_EXACT, HALF through
//    FP16_WIDEN_NARROW, and BFLOAT16, which is integer bits plus f32 compute, are exact by construction.
// DeviceProfile::unmetClaim compares these facts as lower bounds, so a device that flushes subnormals meets only a
// flushing tier (LevelZeroFloatTier::FLUSHES_SUBNORMALS), never one that claims native.
// Precondition: `profile.engine` is already kEngineLevelZero, because the storage list is legalization-aware and the
// legalization is the engine's (a caller sets the engine first, as canonicalProfiles and the live decode both do).
void applyLevelZeroDeviceFacts(DeviceProfile& profile, const LevelZeroReportedFacts& reported);

// The capability tiers of the Intel GPUs a Level Zero device is classified into, named for the generation whose
// hardware sets the tier's floor. A tier is a set of lower bounds (levelZeroClassFacts): a device is classified by
// the capabilities its queries report meeting a tier's claims (DeviceProfile::unmetClaim), never by its PCI
// identity, so a later generation that reports at least a tier's facts lands in that tier.
//   XE_LP    integrated Xe-LP / Gen12LP (Tiger Lake, Alder Lake graphics): no hardware binary64, 64 KiB of
//            workgroup memory, a workgroup limit that depends on the SKU's EU count (256 is the floor).
//   XE_HPG   Xe-HPG (Arc / DG2): no hardware binary64 (emulation is a driver opt-in the module flag does not
//            report), 64 KiB of workgroup memory, 1024 invocations per workgroup.
//   XE_HPC   Xe-HPC (Ponte Vecchio): hardware binary64, 128 KiB of workgroup memory, 1024 invocations.
// Ascending capability, the order canonicalProfiles lists them in and levelZeroDeviceProfile classifies against
// (the last tier whose claims the device meets).
enum class LevelZeroGpuClass : uint8_t { XE_LP, XE_HPG, XE_HPC };

constexpr int kLevelZeroGpuClassCount = 3;

// The float environment a canonical tier claims, beside its hardware class. PRESERVES_SUBNORMALS claims DENORM and
// INF_NAN on every width the class computes in hardware. FLUSHES_SUBNORMALS claims INF_NAN only, so a device whose
// fp*flags lack DENORM on some width meets it. Its kernels are compiled with float-controls masks of 0, so the
// shared subnormal-arithmetic and conversion legalizations return native's results (ADR-0191 phase 7). Within a
// class the flushing tier comes first (it claims less), so a device that preserves subnormals keeps classifying
// into the native tier.
enum class LevelZeroFloatTier : uint8_t { FLUSHES_SUBNORMALS, PRESERVES_SUBNORMALS };

constexpr int kLevelZeroFloatTierCount = 2;

// The facts a tier guarantees. Subgroup width 32 is the widest size every tier's driver family reports
// ({8, 16, 32} for Xe-LP and Xe-HPG, {16, 32} for Xe-HPC; intel/compute-runtime's per-family subgroup tables), the
// width the lane folds a key tile across (attention_family::attentionDeviceFoldOrderFor); the workgroup-memory
// sizes are the families' maxProgrammableSlmSize (gen12lp 64, xe_hpg_core 64, xe_hpc_core 128 KiB); every tier
// reports FP16, DP4A and 64-bit integer atomics through the module flags. maxGroupCountX is left unstated (0): the
// lane's schedule then clamps to the SPIR-V minimum (spirvDeviceScheduleLimits), a bound no device is below.
LevelZeroReportedFacts levelZeroClassFacts(LevelZeroGpuClass tier, LevelZeroFloatTier floats);

// The tier's canonical deviceId ("levelzero:xe-lp", "levelzero:xe-hpg", "levelzero:xe-hpc", with "-ftz" appended for
// a flushing tier) and its accelerator name.
const char* levelZeroClassDeviceId(LevelZeroGpuClass tier, LevelZeroFloatTier floats);
const char* levelZeroClassName(LevelZeroGpuClass tier, LevelZeroFloatTier floats);

// The float atomics a Level Zero device reports: ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD on
// ze_float_atomic_ext_properties_t's fp16Flags / fp32Flags / fp64Flags. A canonical tier claims none (a lower bound:
// the extension is not part of the tier's guaranteed facts).
struct LevelZeroFloatAtomics {
  bool fp16GlobalAdd = false;
  bool fp32GlobalAdd = false;
  bool fp64GlobalAdd = false;
};

// The Intel Triton target's device (deviceId "xpu:...", TritonKernelExprLane.cpp's tritonTargetOf) as Level Zero
// reports it. The ONE definition the measured device (graph/levelzero/TritonLevelZeroDevice.cpp's
// applyTritonLevelZeroDeviceFacts) and the canonical Triton samples of each Level Zero tier (canonicalProfiles) both
// apply, so a sample and a live device cannot drift apart. Unlike applyLevelZeroDeviceFacts (the SPIR-V lane), Triton
// computes and converts with hardware instructions: no FP64_SOFT_EXACT, so a device without fp64 stores no DOUBLE, and
// each float-environment fact holds only where every hardware width reports it. The lowering annotates bf16
// conversions, DPAS and 2D block IO false, so no bf16 arithmetic, fp8 or matrix unit is claimed. `threadsPerWarp` is
// the subgroup width every kernel is compiled for (TritonIntelDeviceFacts::threadsPerWarp). Sets the device facts
// only: deviceId and acceleratorName are the caller's.
void applyTritonIntelDeviceFacts(DeviceProfile& profile, const LevelZeroReportedFacts& reported,
                                 const LevelZeroFloatAtomics& floatAtomics, int threadsPerWarp);

// The AMD Triton target's device (deviceId "hip:<arch>", tritonTargetOf) from its gfx architecture: the ONE
// definition the live HIP device (TritonGraphBackend.cpp's tritonDeviceProfile) and the canonical hip: samples
// (canonicalProfiles) both apply. Every fact is the LLVM AMDGPU feature table's for the architecture, never a
// lexical comparison of names: GFX9 runs wave64, GFX10 and later wave32; MFMA (FeatureMAIInsts: gfx908, gfx90a,
// gfx942, gfx9-4-generic, gfx950; bf16 from gfx90a) and WMMA (GFX11, GFX12 including gfx1250) take f16 / bf16; fp8 on
// gfx942, gfx950 and GFX12. Shared memory is the LDS one work-group
// addresses (AMDGPU.td FeatureAddressableLocalMemorySize*: 163840 on gfx950, 327680 on gfx1250, 32768 on gfx6, else
// 65536). Device atomics are the hardware global
// atomic instructions LLVM AMDGPU selects for the architecture (llvm/lib/Target/AMDGPU, the LLVM Triton pins):
// 32/64-bit integer atomics everywhere, FLOAT32 add, and DOUBLE add exactly where the architecture has
// FeatureFlatBufferGlobalAtomicFaddF64Inst (global_atomic_add_f64: gfx90a, gfx94x, gfx950, gfx1250; not gfx11).
// Byte loads / stores; no integer tl.dot is claimed until it is verified on HIP. Sets deviceId and the architecture's
// facts; the measured quantities (workgroup limit, register file) and acceleratorName are the caller's.
void applyTritonAmdDeviceFacts(DeviceProfile& profile, const std::string& arch);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DEVICECLASSFACTS_H
