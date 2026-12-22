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
#include <graph/vulkan/VulkanOpLowerings.h>
#include <graph/vulkan/VulkanLaneMetadata.h>
#include <graph/vulkan/VulkanRowSchedule.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
// The contract headers this lowering reads. Not KernelLaneCoverage.h: the coverage census it declares is recorded by
// VulkanGraphBackend's admission, never by the lowering, and it includes NativeDynamicShapePlan.h, which put the
// whole DSP runtime in the "vulkan" lowering ABI's hashed closure.
#include <execution/KernelStatusRecord.h>
#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/IndexReadInputs.h>
#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/KernelSpecConsistency.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/SpirvRowDispatchLowering.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/kernelspec/ValueText.h>
#include <math/KernelMathConstants.h>
#include <system/op_enums.h>
#include <types/saturating_cast.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(HAVE_VULKAN) && HAVE_VULKAN
namespace sd {
namespace graph {

enum class VulkanTiledGemmEpilogueKind : int {
  NONE = 0,
  CAST = 1,
  ADD = 2,
  PRECISE_GELU = 3,
  SIGMOID = 4,
  TANH = 5,
};

struct VulkanTiledGemmPlan {
  int64_t gridX = 0;
  int64_t blockSize = 256;
  int64_t threadM = 16;
  int64_t threadN = 16;
  int64_t regM = 1;
  int64_t regN = 1;
  int64_t tileM = 16;
  int64_t tileN = 16;
  int64_t tileK = 16;
  LongType aStrideM = 0;
  LongType aStrideK = 1;
  LongType bStrideK = 1;
  LongType bStrideN = 1;
  LongType cStrideM = 0;
  LongType cStrideN = 1;
  bool hasBias = false;
  int biasInput = -1;
  LongType biasStrideN = 1;
  VulkanTiledGemmEpilogueKind epilogueKind = VulkanTiledGemmEpilogueKind::NONE;
  int epExtArgIdx = -1;
  int epExtInputIdx = -1;
  LongType epExtStrideM = 0;
  LongType epExtStrideN = 0;
  bool dynamicShapeTable = false;
  int shapeTableArgIdx = -1;
  int aM = 0;
  int aK = 1;
  int bK = 0;
  int bN = 1;
  int cM = 0;
  int cN = 1;
  bool epExtBroadcastM = false;
  bool epExtBroadcastN = false;
};

SD_LIB_HIDDEN bool buildVulkanTiledGemmPlan(const kernelspec::RowDispatch& d,
                                            const kernelspec::KernelStages& stages,
                                            size_t stageIndex,
                                            const kernelspec::DeviceProfile& device,
                                            VulkanTiledGemmPlan& plan);

SD_LIB_HIDDEN bool buildVulkanTiledGemmRangePlan(const std::vector<kernelspec::RowDispatch>& members,
                                                 const kernelspec::DispatchRangePlan& rangePlan,
                                                 const kernelspec::KernelStages& matmulStages,
                                                 const kernelspec::DeviceProfile& device,
                                                 VulkanTiledGemmPlan& plan);

enum class VulkanDynamicReduceKind {
  NONE = 0,
  BOOL_ANY = 1,
  BOOL_ALL = 2,
  FLOAT_SUM = 3,
  FLOAT_MEAN = 4,
  FLOAT_MEAN_SQUARE = 5,
};

enum class VulkanReduceEpilogueOp {
  ADD_EXT = 0,
  MUL_EXT = 1,
  SQRT = 2,
  RSQRT = 3,
  CAST = 4,
};

struct VulkanDynamicReduceEpilogueStep {
  VulkanReduceEpilogueOp op = VulkanReduceEpilogueOp::CAST;
  int extArgIdx = -1;
  bool extIsScalar = false;
  DataType extType = DataType::FLOAT32;
  DataType outType = DataType::FLOAT32;
  // Length == yRank when !extIsScalar: 1 means broadcast-1 axis (stride 0).
  std::vector<uint8_t> extBroadcastAxis;
  // Length == yRank when !extIsScalar: index into extOp's axes (or -1 if leading-broadcast).
  std::vector<int> extAxisForOutAxis;
};

struct VulkanDynamicReduceRangePlan {
  VulkanDynamicReduceKind reduceKind = VulkanDynamicReduceKind::NONE;
  int64_t gridX = 0;
  int64_t blockSize = 0;
  int xArgIdx = -1;
  int shapeTableArgIdx = -1;
  std::vector<VulkanDynamicReduceEpilogueStep> epilogues;
};

SD_LIB_HIDDEN bool planVulkanDynamicNorm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize);

SD_LIB_HIDDEN bool buildVulkanDynamicReduceRangePlan(const std::vector<kernelspec::RowDispatch>& members,
                                                     const kernelspec::DispatchRangePlan& rangePlan,
                                                     const kernelspec::KernelStages& reduceStages,
                                                     const kernelspec::DeviceProfile& device,
                                                     VulkanDynamicReduceRangePlan& plan);

}  // namespace graph
}  // namespace sd
#endif

#if defined(HAVE_VULKAN) && HAVE_VULKAN && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/MlirNarrowing.h>
#include <graph/kernelspec/SpirvExprLane.h>
#include <graph/kernelspec/SpirvRowDispatchLowering.h>
#include <graph/kernelspec/SpirvNumericPrimitives.h>
#include <graph/kernelspec/SpirvSimtPrimitives.h>

// ── MLIR pass infrastructure ──────────────────────────────────────────────────
#include <graph/MlirContextSetup.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OperationSupport.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Verifier.h>
#include <llvm/ADT/APInt.h>
#include <mlir/Transforms/DialectConversion.h>
#include <mlir/Pass/Pass.h>

// ── Dialects the lane writes ──────────────────────────────────────────────────
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

// getElementType/emitF64ToF32RoundedToOdd/emitIntegerToF32RoundedToOdd/
// convertFloat/convertScalar/floatConst/loadAsScalar/storeScalar/
// emitExpF32Core/F32Ops/emitErfF32/emitAtanF32/emitAtan/emitSinCosF32/
// emitSinCos/emitSin/emitCos/emitLogF32/emitLogAccurate/selectIeeeBits/
// IeeeOps/emitFmodExact/roundToStoragePrecision/emitLog1pIeee/emitPowF32/
// emitPow/kSeparatelyRoundedLocName/emitRoundedDivide/TangentOps/emitTan
// moved to the shared graph/kernelspec/SpirvNumericPrimitives.h
// (ADR-0141/0154 lane-sharing cleanup): every one of them is written in
// MLIR arith/math ops with no Vulkan API or SPIR-V-target-specific op in
// it, so Level Zero's future Kernel-flavor producer reuses them verbatim
// (same names, now kernelspec::) instead of a per-backend copy.
// vulkanSeparatelyRoundedLoc is the one renamed entry point
// (kernelspec::spirvSeparatelyRoundedLoc below, called unqualified via the
// using-declaration); isVulkanSeparatelyRoundedLoc stays Vulkan-named right
// below, since VulkanOpLowerings.h declares it for VulkanPipelineCache.cpp to
// call. VulkanF64Math.cpp calls kernelspec::emitErfF32 directly (it is shared
// with the Level Zero chip, which does not compile this file).
using kernelspec::convertFloat;
using kernelspec::convertScalar;
using kernelspec::emitAtan;
using kernelspec::emitCos;
using kernelspec::emitErfF32;
using kernelspec::emitFmodExact;
using kernelspec::emitLog1pIeee;
using kernelspec::emitLogAccurate;
using kernelspec::emitPow;
using kernelspec::emitRoundedDivide;
using kernelspec::emitSin;
using kernelspec::emitTan;
using kernelspec::floatConst;
using kernelspec::IeeeOps;
using kernelspec::kSeparatelyRoundedLocName;
using kernelspec::loadAsScalar;
using kernelspec::roundToStoragePrecision;
using kernelspec::selectIeeeBits;
using kernelspec::spirvSeparatelyRoundedLoc;
using kernelspec::storeScalar;

namespace {

// idxConst/createGpuLaunch/addWorkgroupScratch/RowKernelContext/rowScratch
// moved to the shared kernelspec/SpirvSimtPrimitives.h (ADR-0141/0154
// lane-sharing cleanup): nothing in them called a Vulkan API, so Level Zero's
// future lane reuses them verbatim as spirvIdxConst/spirvCreateGpuLaunch/
// spirvAddWorkgroupScratch/RowKernelContext/spirvRowScratch instead of a
// per-backend copy. `RowKernelContext` keeps its name (never Vulkan-branded);
// brought into this file's unqualified scope below, same as every call site
// below that now says the shared spirv* name directly.
using kernelspec::RowKernelContext;
using kernelspec::spirvCreateGpuLaunch;
using kernelspec::spirvIdxConst;
using kernelspec::spirvRowScratch;

// emitNanPropagatingMinMax (the NaN-safe, driver-robust reconstruction of
// arith.maximumf/minimumf) used to carry its own sign-magnitude bit-ordering
// key here -- a hand-rolled duplicate of composeIeeeCompareBits
// (ConversionCompositions.h). ADR-0141's single-source audit
// confirmed the central KernelExprEmitter.h walk already routes Vulkan's
// ordinary float CMP_* through that same composition on a device whose
// comparisons flush (kexprCompare's own comment, below: "the central walk
// decides each float CMP_* on bit patterns"), so the duplicate carried no
// case composeIeeeCompareBits did not already cover; it is deleted, and
// emitNanPropagatingMinMax itself (moved beside its one caller,
// legalizeNanPropagatingMinMax, once kspecFloatDataType/MlirConversionLane
// are in scope) composes directly from it instead.

}  // namespace

bool isVulkanSeparatelyRoundedLoc(mlir::Location loc) {
  return loc->walk([](mlir::Location inner) {
               auto name = llvm::dyn_cast<mlir::NameLoc>(inner);
               return name && name.getName() == kSeparatelyRoundedLocName
                          ? mlir::WalkResult::interrupt()
                          : mlir::WalkResult::advance();
             })
      .wasInterrupted();
}

// ─────────────────────────────────────────────────────────────────────────────
//  The scalar statement state
//
//  SpirvExprLane is the per-invocation scalar state the ExprOp statements
//  emit against: the builder, the bound compute / storage types, the bound
//  scalar parameters and the walk's INPUT values. It is not a lane of its
//  own: VulkanSimtLane wraps it (kernelspec::SimtLane<SpirvExprLane>) and
//  the ONE ExprLaneTable<VulkanSimtLane> below calls these statements on it.
// ─────────────────────────────────────────────────────────────────────────────

namespace {

using kernelspec::ExprOp;

// C3 (ADR-0141/0154 lane-sharing cleanup): SpirvExprLane/SpirvExprArgs and
// the lane-taking kexpr* statements now live in
// graph/kernelspec/SpirvExprLane.h. Brought into unqualified scope here so
// vulkanNarrowScalar/VulkanSimtLane/VulkanScalarStatement/
// vulkanExpressionRegister below -- which stay Vulkan-named per the lead's
// C3 scoping -- can keep calling them unqualified, same
// convention as the C1/C2 using-decls above. kspecFloatDataType(mlir::Value),
// kexprOperandDataType and notBool had lane-independent local definitions
// with identical signatures (no per-invocation lane parameter to
// distinguish an overload), so they could not coexist with a
// using-declaration of the same name; their local definitions are now
// deleted and these three are brought in unqualified here too.
using kernelspec::kexprArithmetic;
using kernelspec::kexprBitcast;
using kernelspec::kexprBitwise;
using kernelspec::kexprCompare;
using kernelspec::kexprConstant;
using kernelspec::kexprConvert;
using kernelspec::kexprFma;
using kernelspec::kexprFmodExact;
using kernelspec::kexprInput;
using kernelspec::kexprInputGather;
using kernelspec::kexprLogical;
using kernelspec::kexprMulHi;
using kernelspec::kexprOperandDataType;
using kernelspec::kexprOutputCoord;
using kernelspec::kexprPositionWord;
using kernelspec::kexprSelect;
using kernelspec::kexprShift;
using kernelspec::kexprStorageRound;
using kernelspec::kexprSum;
using kernelspec::kexprTruth;
using kernelspec::kexprUnary;
using kernelspec::kspecFloatDataType;
using kernelspec::notBool;
using kernelspec::SpirvExprArgs;
using kernelspec::SpirvExprLane;

// kernelExprUnsigned/vulkanSaturatingFloatToInt/VulkanNarrowConversionLane
// moved to the shared graph/kernelspec/SpirvNumericPrimitives.h
// (ADR-0141/0154 lane-sharing cleanup), keeping their original names (not
// renamed): nothing in them called a Vulkan API.
using kernelspec::kernelExprUnsigned;
using kernelspec::vulkanSaturatingFloatToInt;
using kernelspec::VulkanNarrowConversionLane;

// The value static_cast<T> leaves, held in T (`to`). The operand is held in
// `from`, or in the compute type when `from` is UNKNOWN. A float narrows on
// the bits (roundToStoragePrecision), so a driver folding the FConvert pair of
// a NARROW and its WIDEN cannot drop the rounding; an integer the compute type
// holds exactly rounds once through it, likewise on the bits, and bfloat16
// keeps convertScalar's one rounding. A real source into an integer
// destination runs the saturating rule above. A BOOL destination is
// ConversionRule::TO_BOOL (composeTruth): native's static_cast<bool>, x != 0,
// NaN true, decided on the operand's bit pattern (BITCAST, never a float
// compare) so a driver without DenormPreserve/SignedZeroInfNanPreserve
// cannot flush a subnormal/-0 operand into the wrong truth value, the same
// composition ExprOp::TRUTH (kexprTruth, above) runs.
//
// The float-storage branches (FLOAT_NARROW / FLOAT_WIDEN / INTEGER_TO_FLOAT)
// dispatch on kernelspec::conversionRuleOf, like every other lane's NARROW
// (StableHloKernelExprEmitter.cpp's StableHloLane::convertShaped), through
// composeNarrowFloat / composeIntegerToFloat over VulkanNarrowConversionLane
// above -- the DOUBLE -> 16-bit-float and 32-bit-or-wider-integer -> BFLOAT16
// round-to-odd steps now run ConversionCompositions.h's generic
// composeRoundToOddDoubleToFloat / composeRoundToOddIntegerToFloat (the same
// documented algorithm this lane's own kspecF64ToF32RoundedToOdd /
// kspecIntegerToF32RoundedToOdd calls (emitF64ToF32RoundedToOdd,
// emitIntegerToF32RoundedToOdd above) already ran, independently implemented
// generically instead of MLIR-direct) rather than this lane's own call sites;
// VulkanNarrowConversionLane's convert() override keeps every other step --
// including the bit-exact FLOAT32 -> HALF / integer -> HALF rounding -- the
// exact primitive this NARROW already called. Not verified bit-for-bit
// against the prior double-recursive roundToStoragePrecision(DOUBLE, HALF)
// path without a build; VulkanF64MathExpansionTest exercises exactly this.
// vulkanNarrowScalar/VulkanSimtPrimitives/vulkanAdmissionBuilder moved
// verbatim to the shared graph/kernelspec/SpirvSimtLane.h (ADR-0141/0154/0160
// lane-sharing cleanup): none of them called a Vulkan API, so Level Zero's
// own producer reuses them unchanged instead of a per-backend copy. Kept
// Vulkan-named per the lead's C3 scoping (vulkanNarrowScalar), or already
// kernelspec-named (SpirvSimtPrimitives, now the direct base of
// kernelspec::SpirvSimtLane<Flavor> below).
using kernelspec::vulkanAdmissionBuilder;
using kernelspec::vulkanNarrowScalar;

// ─────────────────────────────────────────────────────────────────────────────
//  VulkanSimtLane: Vulkan's ONE lane (kernelspec/RowDispatch.h section 5)
//
//  Moved verbatim to the shared graph/kernelspec/SpirvSimtLane.h as
//  kernelspec::SpirvSimtLane<Flavor> (ADR-0141/0154/0160 lane-sharing
//  cleanup): the class body never read SpirvFlavor, so Vulkan is simply the
//  SHADER instantiation, and Level Zero's own producer
//  (graph/levelzero/LevelZeroOpLowerings.cpp) is the KERNEL instantiation of
//  the identical code, never a per-backend copy.
// ─────────────────────────────────────────────────────────────────────────────

using VulkanSimtLane = kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>;

// ─────────────────────────────────────────────────────────────────────────────
//  The ONE ExprLaneTable<VulkanSimtLane>
//
//  Every statement/helper VulkanSimtLane's ExprLaneTable needs
//  (VulkanSimtValue/Args/ScalarStatement, vulkanExpressionRegister,
//  vulkanStatement, SpirvNodeScope, vulkanRegister*, emitVulkanNodePolicy,
//  vulkanBoundedLoop) moved verbatim to the shared
//  graph/kernelspec/SpirvSimtLane.h (ADR-0141/0154/0160 lane-sharing
//  cleanup), each now templated on its lane type (deduced) instead of
//  hardcoding VulkanSimtLane, so LevelZeroOpLowerings.cpp's own table
//  builder instantiates the identical definitions over LevelZeroSimtLane --
//  never a per-backend copy. Kept Vulkan-named per the lead's C3 scoping.
// ─────────────────────────────────────────────────────────────────────────────

using kernelspec::emitVulkanNodePolicy;
using kernelspec::vulkanAffineRounds;
using kernelspec::vulkanAsIndex;
using kernelspec::vulkanBoundedLoop;
using kernelspec::vulkanReduceOrdinal;
using kernelspec::vulkanBranch;
using kernelspec::vulkanCarriedAs;
using kernelspec::vulkanExpressionRegister;
using kernelspec::vulkanMapRegisters;
using kernelspec::vulkanRegisterComponent;
using kernelspec::vulkanRegisterPack;
using kernelspec::vulkanRegisterWidth;
using kernelspec::vulkanRegsOf;
using kernelspec::vulkanRunWidth;
using kernelspec::vulkanStatement;
using kernelspec::SpirvNodeScope;
using kernelspec::VulkanScalarStatement;
using kernelspec::VulkanSimtArgs;
using kernelspec::VulkanSimtValue;
using kernelspec::VulkanTensorArgs;
using kernelspec::VulkanTensorValue;
using kernelspec::vulkanTensorBelow;
using kernelspec::vulkanTensorBroadcast;
using kernelspec::vulkanTensorChunk;
using kernelspec::vulkanTensorContract;
using kernelspec::vulkanTensorFill;
using kernelspec::vulkanTensorHalves;
using kernelspec::vulkanTensorHalvingLoop;
using kernelspec::vulkanTensorLoop;
using kernelspec::vulkanTensorNarrow;
using kernelspec::vulkanTensorOffset;
using kernelspec::vulkanTensorPad;
using kernelspec::vulkanTensorPositions;
using kernelspec::vulkanTensorPrecedes;
using kernelspec::vulkanTensorRead;
using kernelspec::vulkanTensorReshape;
using kernelspec::vulkanTensorSelect;
using kernelspec::vulkanTensorTake;
using kernelspec::vulkanTensorValueType;
using kernelspec::vulkanTensorWhen;
using kernelspec::vulkanTensorWiden;

const kernelspec::ExprLaneTable<VulkanSimtLane>& vulkanExprTable() {
  static const kernelspec::ExprLaneTable<VulkanSimtLane> table = [] {
    kernelspec::ExprLaneTable<VulkanSimtLane> lane;
    // SD_VULKAN_EXPR_TRANSLATIONS (VulkanLaneMetadata.h): the same entries the
    // admission tables expand, bound here to their MLIR statements.
#define SD_VULKAN_NODE_POLICY(STATEMENT, ADMISSION) lane.nodePolicy(STATEMENT, ADMISSION<VulkanSimtLane>, true);
#define SD_VULKAN_MAP(OP, STATEMENT) lane.map(ExprOp::OP, vulkanStatement<STATEMENT>);
#define SD_VULKAN_ADMIT(OP, STATEMENT, ADMISSION) \
    lane.map(ExprOp::OP, vulkanStatement<STATEMENT>, ADMISSION<VulkanSimtLane>);
#define SD_VULKAN_DIRECT(OP, STATEMENT) lane.map(ExprOp::OP, STATEMENT);
#define SD_VULKAN_COMPOSE(OP) lane.compose(ExprOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) lane.require(ExprOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_EXPR_TRANSLATIONS(SD_VULKAN_NODE_POLICY, SD_VULKAN_MAP, SD_VULKAN_ADMIT, SD_VULKAN_DIRECT,
                                SD_VULKAN_COMPOSE, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_NODE_POLICY
#undef SD_VULKAN_MAP
#undef SD_VULKAN_ADMIT
#undef SD_VULKAN_DIRECT
#undef SD_VULKAN_COMPOSE
#undef SD_VULKAN_REQUIRE
    lane.seal(kernelspec::kEngineVulkan);
    return lane;
  }();
  return table;
}

// ─────────────────────────────────────────────────────────────────────────────
//  The ONE TensorLaneTable<VulkanSimtLane>
//
//  WIDEN/NARROW/FILL/BROADCAST/RESHAPE/HALVES/BELOW/SELECT/CHUNK/POSITIONS/
//  PRECEDES are SimtTokens.h's generic statements over the Primitives leaves
//  above. READ, TAKE and CHUNK load only through the dispatcher's bound
//  streams; OFFSET is a position of the MAP position. LOOP and WHEN are
//  scf.for/scf.if every invocation of the row runs. REDUCE expands through
//  shared fold trees. CONTRACT translates a short-vector inner product;
//  unsupported types and SERIAL_FMA retain the central ordered expansion.
// ─────────────────────────────────────────────────────────────────────────────

// VulkanTensorValue/Args and every WIDEN..PRECEDES statement above are the
// using-declarations at the top of this file (kernelspec::vulkanTensorWiden
// etc.) -- moved verbatim to graph/kernelspec/SpirvSimtLane.h.

// vulkanTensorContract (the reusable K-vector inner product) is the
// using-declaration above -- moved verbatim to SpirvSimtLane.h.

const kernelspec::TensorLaneTable<VulkanSimtLane>& vulkanTensorTable() {
  static const kernelspec::TensorLaneTable<VulkanSimtLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<VulkanSimtLane> t;
    // SD_VULKAN_TENSOR_TRANSLATIONS (VulkanLaneMetadata.h), bound to the SIMT
    // statements above.
#define SD_VULKAN_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, &STATEMENT);
#define SD_VULKAN_EXPAND(OP) t.expand(TensorOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) t.require(TensorOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_TENSOR_TRANSLATIONS(SD_VULKAN_EMIT, SD_VULKAN_EXPAND, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_EMIT
#undef SD_VULKAN_EXPAND
#undef SD_VULKAN_REQUIRE
    SD_VULKAN_TENSOR_POSITIONAL_REJECTIONS(t)
    vulkanTensorTypeCoverage(t);
    t.declareValueType(&vulkanTensorValueType);
    // LOOP's run-time trip count (ADR-0194): vulkanTensorLoop's scf.for upper bound.
    t.runtimeLoopRounds();
    t.seal(kernelspec::kEngineVulkan);
    return t;
  }();
  return table;
}

// Vulkan's ONE emission KernelLane. Admission for kEngineVulkan is the
// metadata tables registered in every Vulkan build (end of this file):
// emitDispatchStage re-admits on these tables, which expand the same
// declarations, so export and a precompiled-only device decide alike.
const kernelspec::KernelLane<VulkanSimtLane>& vulkanKernelLane() {
  static const kernelspec::KernelLane<VulkanSimtLane> lane{vulkanExprTable(), vulkanTensorTable(),
                                                           vulkanLaneTableTraits()};
  return lane;
}

// The type-level facts admission templates branch on agree between the
// emission lane and the admission lane (RowDispatchTemplates.h: LaneWholeSpace,
// Value vs Index, mapped-call support).
static_assert(kernelspec::LaneWholeSpace<VulkanSimtLane>::value ==
                  kernelspec::LaneWholeSpace<VulkanMetadataLane>::value,
              "Vulkan admission and emission lanes disagree on whole-space values");
static_assert(std::is_same<VulkanSimtLane::Value, VulkanSimtLane::Index>::value ==
                  std::is_same<VulkanMetadataLane::Value, VulkanMetadataLane::Index>::value,
              "Vulkan admission and emission lanes disagree on whether a value is an index");
static_assert(std::is_same<decltype(VulkanSimtLane::Value::reg), VulkanSimtLane::Index>::value ==
                  std::is_same<decltype(VulkanMetadataLane::Value::reg), VulkanMetadataLane::Index>::value,
              "Vulkan admission and emission lanes disagree on whether a register is an index");
static_assert(kernelspec::LaneIndexBridge<VulkanSimtLane>::available ==
                  kernelspec::LaneIndexBridge<VulkanMetadataLane>::available,
              "Vulkan admission and emission lanes disagree on the exact index/value bridge");
static_assert(kernelspec::HasMappedProgramCall<VulkanSimtLane>::value ==
                  kernelspec::HasMappedProgramCall<VulkanMetadataLane>::value,
              "Vulkan admission and emission lanes disagree on mapped program calls");
// laneComparesOnBits (KernelExprEmitter.h): admission on the registered
// metadata tables must offer exactly the bit-pattern predicates emission
// decides a flushing device's float comparisons with (vulkanStatement).
static_assert(kernelspec::detail::LaneInnerBitPredicates<VulkanSimtLane>::value,
              "Vulkan's emission lane must offer the bit-pattern predicate primitives");
static_assert(kernelspec::detail::LaneInnerBitPredicates<VulkanSimtLane>::value ==
                  kernelspec::detail::LaneInnerBitPredicates<VulkanMetadataLane>::value,
              "Vulkan admission and emission lanes disagree on bit-pattern float predicates");
// EmissionProbe.h: the registered lane dry-runs the emission lane's probe.
static_assert(kernelspec::HasProbeEmission<VulkanSimtLane>::value &&
                  kernelspec::HasProbeEmission<VulkanMetadataLane>::value,
              "Vulkan admission and emission lanes disagree on the emission probe");

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
//  The pass
// ─────────────────────────────────────────────────────────────────────────────

// arith.maximumf / minimumf as MLIR defines them: a NaN operand yields NaN
// and -0 orders below +0, decided on each operand's own bit pattern through
// composeIeeeCompareBits (ConversionCompositions.h) -- the same central
// composition the walk already routes Vulkan's ordinary float CMP_* through
// on a device whose comparisons flush (KernelExprEmitter.h's
// emitPredicateOnBits over SpirvExprLane::exprConversionLane; see
// kexprCompare's own comment above). This file no longer carries a second,
// hand-rolled sign-magnitude key for the same decision (ADR-0141
// single-source audit): CMP_NE(x, x) is composeIeeeCompareBits's own
// unordered-NaN test, so isNaN needs no separate bit extraction either, and
// selectIeeeBits (above) reconstructs the chosen branch's bits unchanged,
// exactly as the eventual store needs. Exact on the bit pattern for binary32
// and narrower -- the only widths legalizeNanPropagatingMinMax below ever
// calls this for.
static mlir::Value emitNanPropagatingMinMax(mlir::OpBuilder& b,
                                            mlir::Location l, mlir::Value a,
                                            mlir::Value u, bool greater) {
  const sd::DataType type = kspecFloatDataType(a);
  kernelspec::MlirConversionLane conv{b, l, a.getType()};
  const mlir::Value ordered = kernelspec::composeIeeeCompareBits(
      conv, greater ? kernelspec::ExprOp::CMP_GT : kernelspec::ExprOp::CMP_LT, a, u, type);
  const mlir::Value nanA =
      kernelspec::composeIeeeCompareBits(conv, kernelspec::ExprOp::CMP_NE, a, a, type);
  const mlir::Value nanU =
      kernelspec::composeIeeeCompareBits(conv, kernelspec::ExprOp::CMP_NE, u, u, type);
  const mlir::Value chosen = selectIeeeBits(b, l, ordered, a, u);
  return selectIeeeBits(b, l, nanA, a, selectIeeeBits(b, l, nanU, u, chosen));
}

// ArithToSPIRV lowers arith.maximumf/minimumf to GL FMax/FMin wrapped in IsNan
// selects, which a driver without SignedZeroInfNanPreserve may fold away. The
// clamps written with these ops would then send a NaN to the bound instead of
// propagating it. After the kernel patterns ran, every binary32-or-narrower
// scalar instance is rewritten on the bit pattern; binary64 stays with
// ArithToSPIRV, whose IEEE compares are kept.
static void legalizeNanPropagatingMinMax(mlir::ModuleOp module) {
  mlir::SmallVector<mlir::Operation*> minMax;
  module.walk([&](mlir::Operation* op) {
    if (!mlir::isa<mlir::arith::MaximumFOp, mlir::arith::MinimumFOp>(op)) return;
    auto floatType = llvm::dyn_cast<mlir::FloatType>(op->getResult(0).getType());
    if (floatType && floatType.getWidth() <= 32) minMax.push_back(op);
  });
  for (mlir::Operation* op : minMax) {
    mlir::OpBuilder b(op);
    mlir::Value exact = emitNanPropagatingMinMax(
        b, op->getLoc(), op->getOperand(0), op->getOperand(1),
        mlir::isa<mlir::arith::MaximumFOp>(op));
    op->getResult(0).replaceAllUsesWith(exact);
    op->erase();
  }
}

namespace {

// Returns i1 true iff `v` (f32) is +/-0.0, +/-Inf, NaN, or finite with
// biased exponent >= minBiasedExp (i.e. |v| >= 2^(minBiasedExp - 127)).
// Under the S_126 closure theorem (minBiasedExp = 76 => |v| >= 2^-51):
//   - Any product of two such values is 0 or >= 2^-102 (in S_126, never subnormal).
//   - Any arbitrary sum/difference of values in S_126 stays in S_126 (0 or >= 2^-126,
//     never subnormal).
mlir::Value emitIsSafeF32(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, uint32_t minBiasedExp) {
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](uint32_t c) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32, b.getI32IntegerAttr(static_cast<int32_t>(c)));
  };
  const mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32, v);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(loc, bits, ci32(0x7FFFFFFFu));
  // Unsigned wraparound trick: (mag - 1u) >= ((minBiasedExp << 23) - 1u) is true
  // iff mag == 0 (0xFFFFFFFFu >= thresh) OR mag >= (minBiasedExp << 23), in 2 ops.
  const mlir::Value magMinus1 = b.create<mlir::arith::SubIOp>(loc, mag, ci32(1u));
  return b.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::uge, magMinus1, ci32((minBiasedExp << 23) - 1u));
}

// Returns i1 true iff `v` (f32) is +/-0.0 or finite with biased exponent >= minBiasedExp
// (excludes subnormals, tiny normals < 2^(minBiasedExp-127), +/-Inf, and NaN).
// Used by tiled kernels where padded elements are 0.0f so (+0.0f) * finite_w == +/-0.0f
// leaves any non-(-0.0f) accumulator bit-exact without per-lane select inside the inner loop.
mlir::Value emitIsFiniteSafeF32(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, uint32_t minBiasedExp) {
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](uint32_t c) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32, b.getI32IntegerAttr(static_cast<int32_t>(c)));
  };
  const mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32, v);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(loc, bits, ci32(0x7FFFFFFFu));
  const mlir::Value isZero = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, mag, ci32(0u));
  const uint32_t lo = minBiasedExp << 23;
  const mlir::Value shifted = b.create<mlir::arith::SubIOp>(loc, mag, ci32(lo));
  const mlir::Value inFiniteRange =
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, shifted, ci32(0x7F800000u - lo));
  return b.create<mlir::arith::OrIOp>(loc, isZero, inFiniteRange);
}

mlir::Value tagSubnormalFree(mlir::OpBuilder& b, mlir::Value v, bool fast) {
  if (fast) {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
  }
  return v;
}

// ── Wave 40: 0-ULP HW-FP32 (nd4j.subnormal_free) exp / tanh / sigmoid / gelu ──
// Matches ADR-0196 sd::math::kernel::composeExpF32 / composeTanhF32 bit-for-bit
// with NoContraction (spirvSeparatelyRoundedLoc) and nd4j.subnormal_free on
// provably subnormal-free ranges so VulkanSubnormalArithmeticPass emits zero
// SoftFloat32 instructions on desktop NVIDIA/AMD GPUs.
struct SubnormalFreeF32Ops {
  mlir::OpBuilder& b;
  mlir::Location l;
  mlir::Location exactL;
  bool fast = true;

  mlir::FloatType f32() const { return b.getF32Type(); }
  mlir::Type i32() const { return b.getI32Type(); }
  mlir::Value tag(mlir::Value v) const { return tagSubnormalFree(b, v, fast); }
  mlir::Value c(double value) const {
    return kernelspec::floatConst(b, l, llvm::cast<mlir::FloatType>(f32()), value);
  }
  mlir::Value ci(int32_t value) const {
    return b.create<mlir::arith::ConstantOp>(l, i32(), b.getI32IntegerAttr(value));
  }
  mlir::Value cu(uint64_t x) const { return ci(static_cast<int32_t>(x)); }
  mlir::Value add(mlir::Value x, mlir::Value y) const { return tag(b.create<mlir::arith::AddFOp>(exactL, x, y)); }
  mlir::Value sub(mlir::Value x, mlir::Value y) const { return tag(b.create<mlir::arith::SubFOp>(exactL, x, y)); }
  mlir::Value mul(mlir::Value x, mlir::Value y) const { return tag(b.create<mlir::arith::MulFOp>(exactL, x, y)); }
  mlir::Value div(mlir::Value x, mlir::Value y) const { return tag(b.create<mlir::arith::DivFOp>(exactL, x, y)); }
  mlir::Value bits(mlir::Value x) const { return b.create<mlir::arith::BitcastOp>(l, i32(), x); }
  mlir::Value fromBits(mlir::Value x) const { return b.create<mlir::arith::BitcastOp>(l, f32(), x); }
  mlir::Value select(mlir::Value p, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(l, p, x, y);
  }
  mlir::Value iadd(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AddIOp>(l, x, y); }
  mlir::Value isub(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::SubIOp>(l, x, y); }
  mlir::Value iand(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AndIOp>(l, x, y); }
  mlir::Value ior(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::OrIOp>(l, x, y); }
  mlir::Value ishl(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShLIOp>(l, x, y); }
  mlir::Value ishr(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRSIOp>(l, x, y); }
  mlir::Value ieq(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::eq, x, y);
  }
  mlir::Value iult(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ult, x, y);
  }
  mlir::Value both(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::AndIOp>(l, p, q); }
  mlir::Value either(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::OrIOp>(l, p, q); }
};

// Unconditionally subnormal-free ADR-0196 composeTanhF32 across all 2^32 binary32 inputs:
// masking axSmall to 0 for |x| < 2^-12 guarantees every small-branch intermediate is 0 or >= 2^-40,
// and the mid branch runs composeExpF32 on eArg in [-18.022, -1.25] where every intermediate is >= 2^-26.
mlir::Value emitTanhF32Fast(mlir::OpBuilder& b, mlir::Location loc, mlir::Value x) {
  SubnormalFreeF32Ops m{b, loc, kernelspec::spirvSeparatelyRoundedLoc(loc), /*fast=*/true};
  const mlir::Value xb = m.bits(x);
  const mlir::Value signMask = m.cu(0x80000000u);
  const mlir::Value absMask = m.cu(0x7fffffffu);
  const mlir::Value infBits = m.cu(0x7f800000u);
  const mlir::Value signBits = m.iand(xb, signMask);
  const mlir::Value absBits = m.iand(xb, absMask);
  const mlir::Value ax = m.fromBits(absBits);
  const mlir::Value isNan = m.iult(infBits, absBits);
  const mlir::Value isTiny = m.iult(absBits, m.cu(0x39800000u));   // |x| < 2^-12: tanh(x) == x exact
  const mlir::Value isSmall = m.iult(absBits, m.cu(0x3f200000u));  // |x| < 0.625
  const mlir::Value isLarge = m.iult(m.cu(0x41102cb3u), absBits);  // |x| >= 9.01091385 (incl. inf)
  const mlir::Value trueI1 = b.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
  const mlir::Value notTiny = b.create<mlir::arith::XOrIOp>(loc, isTiny, trueI1);
  const mlir::Value inPolyRange = m.both(isSmall, notTiny);

  const mlir::Value axSmall = m.select(inPolyRange, ax, m.c(0.0));
  const mlir::Value x2 = m.mul(axSmall, axSmall);
  mlir::Value poly = m.c(-443861162.0 / 1856156927625.0);
  poly = m.add(m.mul(poly, x2), m.c(6404582.0 / 10854718875.0));
  poly = m.add(m.mul(poly, x2), m.c(-929569.0 / 638512875.0));
  poly = m.add(m.mul(poly, x2), m.c(21844.0 / 6081075.0));
  poly = m.add(m.mul(poly, x2), m.c(-1382.0 / 155925.0));
  poly = m.add(m.mul(poly, x2), m.c(62.0 / 2835.0));
  poly = m.add(m.mul(poly, x2), m.c(-17.0 / 315.0));
  poly = m.add(m.mul(poly, x2), m.c(2.0 / 15.0));
  poly = m.add(m.mul(poly, x2), m.c(-1.0 / 3.0));
  const mlir::Value tSmall = m.add(axSmall, m.mul(axSmall, m.mul(x2, poly)));

  const mlir::Value isMid = m.both(m.iult(m.cu(0x3f1fffffu), absBits), m.iult(absBits, m.cu(0x41102cb4u)));
  const mlir::Value eArg = m.select(isMid, m.mul(m.c(-2.0), ax), m.c(-2.0));
  const mlir::Value e = sd::math::kernel::composeExpF32(m, eArg);
  const mlir::Value tMid = m.sub(m.c(1.0), m.div(m.add(e, e), m.add(m.c(1.0), e)));

  mlir::Value mag = m.select(isSmall, tSmall, m.select(isLarge, m.c(1.0), tMid));
  mag = m.select(isTiny, ax, mag);
  const mlir::Value signedRes = m.fromBits(m.ior(m.bits(mag), signBits));
  return m.select(isNan, x, signedRes);
}

// 0-ULP HW-FP32 sigmoid(x) = 1 / (1 + exp(-x)):
// For |x| <= 60 and (x == 0 || |x| >= 2^-51), composeExpF32(-x) lies in [2^-87, 2^87],
// denom = 1 + e lies in [1, 2^87], and Newton-corrected 1/denom keeps every intermediate
// (q, q*denom, 1 - q*denom, err/denom, q + err/denom) >= 2^-111 (100% subnormal-free).
mlir::Value emitSigmoidF32Fast(mlir::OpBuilder& b, mlir::Location loc, mlir::Value x,
                               bool clamp88, bool fp64) {
  const mlir::FloatType f32Ty = b.getF32Type();
  const mlir::IntegerType i32Ty = b.getI32Type();
  const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
  auto ci32 = [&](uint32_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32Ty, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  auto cf32 = [&](float v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(f32Ty, v));
  };
  const mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, x);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(loc, bits, ci32(0x7FFFFFFFu));
  const mlir::Value inMag = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, mag, ci32(0x42700000u));
  const mlir::Value sigFast = b.create<mlir::arith::AndIOp>(loc, inMag, emitIsSafeF32(b, loc, x, 76u));

  auto sigIf = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, sigFast, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(&sigIf.getThenRegion().front());
    SubnormalFreeF32Ops m{b, loc, exactLoc, /*fast=*/true};
    const mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, x);
    const mlir::Value e = sd::math::kernel::composeExpF32(m, negX);
    const mlir::Value one = cf32(1.0f);
    const mlir::Value denom = m.add(one, e);
    const mlir::Value q = m.div(one, denom);
    const mlir::Value rem = m.sub(one, m.mul(q, denom));
    const mlir::Value res = m.add(q, m.div(rem, denom));
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res});

    b.setInsertionPointToStart(&sigIf.getElseRegion().front());
    mlir::Value negCold = b.create<mlir::arith::NegFOp>(loc, x);
    if (clamp88) {
      const mlir::Value lo = cf32(-88.0f);
      const mlir::Value hi = cf32(88.0f);
      negCold = b.create<mlir::arith::SelectOp>(
          loc, b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, negCold, lo), lo, negCold);
      negCold = b.create<mlir::arith::SelectOp>(
          loc, b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, negCold, hi), hi, negCold);
    }
    const mlir::Value eCold = kernelspec::emitExpAccurate(b, loc, negCold, fp64);
    const mlir::Value denomCold = tagSubnormalFree(b, b.create<mlir::arith::AddFOp>(exactLoc, cf32(1.0f), eCold), true);
    const mlir::Value resCold = kernelspec::emitRoundedDivide(b, loc, cf32(1.0f), denomCold);
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{resCold});
  }
  return sigIf.getResult(0);
}

// PreciseGELU: (x / 2) * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
// Matches KernelSpecBuiltinRegistration.h preciseGeluEquation(x) with HW-FP32 on normal inputs.
mlir::Value emitPreciseGeluF32Fast(mlir::OpBuilder& b, mlir::Location loc, mlir::Value x) {
  const mlir::FloatType f32Ty = b.getF32Type();
  const mlir::IntegerType i32Ty = b.getI32Type();
  const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
  auto ci32 = [&](uint32_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32Ty, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  auto cf32 = [&](float v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(f32Ty, v));
  };
  const float spVal = std::sqrt(2.0f / static_cast<float>(sd::math::kernel::kPi));
  const float cubicVal = static_cast<float>(sd::math::kernel::kTanhGeluCubic);
  const mlir::Value spC = cf32(spVal);
  const mlir::Value cubicC = cf32(cubicVal);
  const mlir::Value halfC = cf32(0.5f);
  const mlir::Value oneC = cf32(1.0f);

  const mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, x);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(loc, bits, ci32(0x7FFFFFFFu));
  // For |x| <= 20 and (x == 0 || |x| >= 2^-17), x^3 is 0 or in [2^-51, 8000] and every op is subnormal-free.
  const mlir::Value inHi = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, mag, ci32(0x41A00000u));
  const mlir::Value inLo = emitIsSafeF32(b, loc, x, 110u);
  const mlir::Value fastCond = b.create<mlir::arith::AndIOp>(loc, inHi, inLo);

  auto emitBody = [&](bool fast) -> mlir::Value {
    auto t = [&](mlir::Value v) { return tagSubnormalFree(b, v, fast); };
    const mlir::Value x2 = t(b.create<mlir::arith::MulFOp>(exactLoc, x, x));
    const mlir::Value x3 = t(b.create<mlir::arith::MulFOp>(exactLoc, x2, x));
    const mlir::Value xp = t(b.create<mlir::arith::AddFOp>(exactLoc, x, t(b.create<mlir::arith::MulFOp>(exactLoc, cubicC, x3))));
    const mlir::Value inner = t(b.create<mlir::arith::MulFOp>(exactLoc, spC, xp));
    const mlir::Value th = emitTanhF32Fast(b, loc, inner);
    const mlir::Value onePlusTh = t(b.create<mlir::arith::AddFOp>(exactLoc, oneC, th));
    const mlir::Value halfX = t(b.create<mlir::arith::MulFOp>(exactLoc, x, halfC));
    return t(b.create<mlir::arith::MulFOp>(exactLoc, halfX, onePlusTh));
  };

  auto geluIf = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, fastCond, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(&geluIf.getThenRegion().front());
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitBody(/*fast=*/true)});
    b.setInsertionPointToStart(&geluIf.getElseRegion().front());
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitBody(/*fast=*/false)});
  }
  return geluIf.getResult(0);
}

mlir::LogicalResult emitVulkanTiledGemm(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, const VulkanTiledGemmPlan& plan,
    unsigned aArgIdx, unsigned bArgIdx, int biasArgIdx, int epExtArgIdx,
    unsigned cArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp,
    const kernelspec::SlotOperand* epExtOp,
    const kernelspec::RuntimeShapeTableLayout* rangeShapeLayout = nullptr);

mlir::LogicalResult emitVulkanCoalescedMatmul(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, const VulkanCoalescedMatmulPlan& plan,
    unsigned aArgIdx, unsigned bArgIdx, unsigned cArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp);

mlir::LogicalResult emitVulkanDynamicReduce(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, VulkanDynamicReduceKind reduceKind,
    unsigned xArgIdx, unsigned shapeTableArgIdx, unsigned yArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp,
    const kernelspec::RuntimeShapeTableLayout& layout,
    const std::vector<VulkanDynamicReduceEpilogueStep>& epilogues);

/// The fused-range analogue of RowDispatchToSpirv: decodes
/// kVulkanRowDispatchRangeAttr's list of carrier-normalized SlotDescriptors
/// plus kVulkanRowDispatchRangeOutputsAttr's externally-visible output ids,
/// dispatches each member (kernelspec::dispatchSlot), and emits the WHOLE
/// range's stage in one call -- kernelspec::emitDispatchRangeStage, the same
/// generic entry VulkanSegmentRecorder::recordRange()'s carrier targets, never
/// a per-member loop re-admitting single dispatches. Mutually exclusive with
/// RowDispatchToSpirv on one carrier op (VulkanOpLoweringPass's legality check
/// excludes both attributes).
struct RowDispatchRangeToSpirv : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
  using mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::ArrayAttr>(kVulkanRowDispatchRangeAttr);
    auto outputs = op->getAttrOfType<mlir::ArrayAttr>(kVulkanRowDispatchRangeOutputsAttr);
    auto stage = op->getAttrOfType<mlir::IntegerAttr>(kVulkanRowDispatchStageAttr);
    if (!encoded || !outputs || !stage) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return op.emitOpError("Vulkan row-dispatch-range carrier is not inside the kernel function");
    std::vector<kernelspec::RowDispatch> members;
    members.reserve(encoded.size());
    for (mlir::Attribute attr : encoded) {
      auto text = mlir::dyn_cast<mlir::StringAttr>(attr);
      if (!text) return op.emitOpError("Vulkan row-dispatch-range carrier member is not a string attribute");
      kernelspec::SlotDescriptor slot;
      std::string why;
      if (!vulkanDecodeSlotDescriptor(text.getValue().str(), slot, why))
        return op.emitOpError("Vulkan row-dispatch-range carrier descriptor: " + why);
      const kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(slot);
      if (!dispatch.hasProgram())
        return op.emitOpError("op '" + slot.opName + "' has no primitive program on Vulkan: " + dispatch.nativeReason);
      members.push_back(dispatch);
    }
    if (members.empty()) return op.emitOpError("Vulkan row-dispatch-range carrier lists no members");
    std::vector<LongType> segmentOutputs;
    segmentOutputs.reserve(outputs.size());
    for (mlir::Attribute attr : outputs) {
      auto value = mlir::dyn_cast<mlir::IntegerAttr>(attr);
      if (!value) return op.emitOpError("Vulkan row-dispatch-range carrier output id is not an integer attribute");
      segmentOutputs.push_back(static_cast<LongType>(value.getInt()));
    }
    // Dedicated coalesced shared-memory [matmul, cast] epilogue fusion: avoids
    // materializing the intermediate matmul output buffer and cuts ~187 cast
    // dispatches + barriers on mixed-precision LLM decoders while preserving
    // bit-exact intermediate matmul output rounding before the cast.
    if (stage.getInt() == 0 && members.size() == 2 &&
        members[0].kind == kernelspec::RowProgramKind::MATMUL &&
        (members[0].slot.opName == "matmul" || members[0].slot.opName == "xw_plus_b")) {
      const kernelspec::DispatchRangePlan rangePlan = kernelspec::planDispatchRange(members, segmentOutputs);
      const kernelspec::KernelStages mStages = kernelspec::dispatchStages(members[0], vulkanKernelLane().traits);
      const size_t numRangeInputs = rangePlan.kernel.inputs.size();
      const size_t numRangeOutputs = rangePlan.kernel.outputs.size();
      const kernelspec::MatmulAddressing& ma = members[0].matmulAddressing;
      const bool argsValid =
          func.getNumArguments() == numRangeInputs + numRangeOutputs + 1 &&
          !rangePlan.inputs.empty() &&
          static_cast<size_t>(ma.leftInput) < rangePlan.inputs[0].size() &&
          !ma.rightInputs.empty() &&
          static_cast<size_t>(ma.rightInputs[0]) < rangePlan.inputs[0].size();
      if (argsValid) {
        const int aArg = rangePlan.inputs[0][static_cast<size_t>(ma.leftInput)].argument;
        const int bArg = rangePlan.inputs[0][static_cast<size_t>(ma.rightInputs[0])].argument;
        VulkanCoalescedMatmulPlan coalescedPlan;
        if (members[0].slot.opName == "matmul" && aArg >= 0 && bArg >= 0 &&
            planVulkanCoalescedMatmulRange(members, rangePlan, mStages, members[0].slot.device, coalescedPlan)) {
          if (mlir::succeeded(emitVulkanCoalescedMatmul(
                  op, rewriter, func, members[0], coalescedPlan,
                  static_cast<unsigned>(aArg), static_cast<unsigned>(bArg),
                  static_cast<unsigned>(numRangeInputs),
                  static_cast<unsigned>(numRangeInputs + numRangeOutputs),
                  members[1].slot.outputs[0]))) {
            return mlir::success();
          }
        }
        VulkanTiledGemmPlan tiledPlan;
        if (aArg >= 0 && bArg >= 0 &&
            buildVulkanTiledGemmRangePlan(members, rangePlan, mStages, members[0].slot.device, tiledPlan)) {
          int biasArg = -1;
          if (tiledPlan.hasBias) {
            if (static_cast<size_t>(tiledPlan.biasInput) < rangePlan.inputs[0].size()) {
              biasArg = rangePlan.inputs[0][static_cast<size_t>(tiledPlan.biasInput)].argument;
            }
          }
          const kernelspec::SlotOperand* epExtOp =
              (tiledPlan.epExtInputIdx >= 0 &&
               static_cast<size_t>(tiledPlan.epExtInputIdx) < members[1].slot.inputs.size())
                  ? &members[1].slot.inputs[static_cast<size_t>(tiledPlan.epExtInputIdx)]
                  : nullptr;
          if ((!tiledPlan.hasBias || biasArg >= 0) &&
              mlir::succeeded(emitVulkanTiledGemm(
                  op, rewriter, func, members[0], tiledPlan,
                  static_cast<unsigned>(aArg), static_cast<unsigned>(bArg),
                  biasArg, tiledPlan.epExtArgIdx,
                  static_cast<unsigned>(numRangeInputs),
                  static_cast<unsigned>(numRangeInputs + numRangeOutputs),
                  members[1].slot.outputs[0], epExtOp,
                  tiledPlan.dynamicShapeTable ? &rangePlan.kernel.shapeTableLayout : nullptr))) {
            return mlir::success();
          }
        }
      }
    }
    if (stage.getInt() == 0 && members.size() >= 2 && members.size() <= 4 &&
        members[0].kind == kernelspec::RowProgramKind::REDUCE) {
      const kernelspec::DispatchRangePlan rangePlan = kernelspec::planDispatchRange(members, segmentOutputs);
      const kernelspec::KernelStages rStages = kernelspec::dispatchStages(members[0], vulkanKernelLane().traits);
      const size_t numRangeInputs = rangePlan.kernel.inputs.size();
      const size_t numRangeOutputs = rangePlan.kernel.outputs.size();
      VulkanDynamicReduceRangePlan reduceRangePlan;
      if (func.getNumArguments() == numRangeInputs + numRangeOutputs + 1 &&
          buildVulkanDynamicReduceRangePlan(members, rangePlan, rStages, members[0].slot.device, reduceRangePlan)) {
        if (mlir::succeeded(emitVulkanDynamicReduce(
                op, rewriter, func, members[0], reduceRangePlan.reduceKind,
                static_cast<unsigned>(reduceRangePlan.xArgIdx),
                static_cast<unsigned>(reduceRangePlan.shapeTableArgIdx),
                static_cast<unsigned>(numRangeInputs),
                static_cast<unsigned>(numRangeInputs + numRangeOutputs),
                members.back().slot.outputs[0],
                rangePlan.kernel.shapeTableLayout,
                reduceRangePlan.epilogues))) {
          return mlir::success();
        }
      }
    }
    std::vector<mlir::Value> arguments(func.getArguments().begin(), func.getArguments().end());
    rewriter.setInsertionPoint(op);
    try {
      VulkanSimtLane lane(rewriter, op.getLoc(), std::move(arguments), members.front().slot.device);
      kernelspec::emitDispatchRangeStage(lane, vulkanKernelLane(), members, segmentOutputs,
                                         static_cast<size_t>(stage.getInt()));
    } catch (const std::exception& error) {
      return op.emitOpError(std::string("Vulkan emission of a fused range, stage ") +
                            std::to_string(stage.getInt()) + ": " + error.what());
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Coalesced shared-memory K-slab matmul lowering helper for Vulkan. Shared by
/// `VulkanCoalescedMatmulToSpirv` (standalone `matmul`) and
/// `RowDispatchRangeToSpirv` (fused `[matmul, cast]` epilogue). Supports both
/// single-row (`plan.mTile == 1`) and multi-row B-reuse (`plan.mTile in [2, 8]`,
/// e.g. MTP K=4 verifier M=5 where one workgroup loads each B K-slab ONCE and
/// updates all M rows in registers with bit-exact strictly ascending K order).
mlir::LogicalResult emitVulkanCoalescedMatmul(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, const VulkanCoalescedMatmulPlan& plan,
    unsigned aArgIdx, unsigned bArgIdx, unsigned cArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp) {
  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& matmulOutOp = d.slot.outputs[0];
  constexpr int64_t kWarpLanes = 32;
  const int64_t blockSize = plan.blockSize;
  const int64_t colsPerWg = plan.colsPerWg;
  const int64_t rowsPerStep = plan.rowsPerStep;
  const int64_t rowSteps = plan.rowSteps;
  const int64_t kVec = plan.kVec;
  const int64_t tileK = plan.tileK;
  const int64_t bShStride = plan.bShStride;
  const int64_t mTile = plan.mTile;
  const LongType bStrideN = plan.bStrideN;
  const LongType aStrideK = plan.aStrideK;
  const LongType aStrideM = plan.aStrideM;
  const LongType cStrideM = plan.cStrideM;
  const bool singleRow = plan.singleRow;
  const bool nExact = plan.nExact;

  if (aArgIdx >= func.getNumArguments() || bArgIdx >= func.getNumArguments() ||
      cArgIdx >= func.getNumArguments() || offArgIdx >= func.getNumArguments()) {
    return mlir::failure();
  }
  mlir::Value aMem = func.getArgument(aArgIdx);
  mlir::Value bMem = func.getArgument(bArgIdx);
  mlir::Value cMem = func.getArgument(cArgIdx);
  mlir::Value offsetsMem = func.getArgument(offArgIdx);
  auto aMemTy = llvm::dyn_cast<mlir::MemRefType>(aMem.getType());
  auto bMemTy = llvm::dyn_cast<mlir::MemRefType>(bMem.getType());
  auto cMemTy = llvm::dyn_cast<mlir::MemRefType>(cMem.getType());
  auto offMemTy = llvm::dyn_cast<mlir::MemRefType>(offsetsMem.getType());
  if (!aMemTy || !bMemTy || !cMemTy || !offMemTy ||
      aMemTy.getRank() != 1 || bMemTy.getRank() != 1 || cMemTy.getRank() != 1 || offMemTy.getRank() != 1) {
    return mlir::failure();
  }
  const mlir::Type aElemTy = aMemTy.getElementType();
  const mlir::Type bElemTy = bMemTy.getElementType();
  const mlir::Type cElemTy = cMemTy.getElementType();
  if (!llvm::isa<mlir::FloatType>(aElemTy) || !llvm::isa<mlir::FloatType>(bElemTy) ||
      !llvm::isa<mlir::FloatType>(cElemTy)) {
    return mlir::failure();
  }

  rewriter.setInsertionPoint(op);
  const mlir::Location loc = op.getLoc();
  const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
  const mlir::FloatType f32Ty = rewriter.getF32Type();
  const mlir::FloatType matmulOutMlirTy =
      matmulOutOp.type == DataType::HALF ? mlir::FloatType(rewriter.getF16Type()) : f32Ty;
  auto convertMatmulOut = [&](mlir::OpBuilder& builder, mlir::Value accVal) -> mlir::Value {
    if (matmulOutOp.type == DataType::FLOAT32) {
      if (storeOutOp.type == DataType::FLOAT32) return accVal;
      return kernelspec::convertFloat(builder, loc, accVal, llvm::cast<mlir::FloatType>(cElemTy));
    }
    // Round on the bits via roundToStoragePrecision so a HALF->FLOAT fused
    // epilogue cannot have its f32->f16->f32 FConvert pair folded away by the driver.
    mlir::Value rounded = kernelspec::roundToStoragePrecision(builder, loc, accVal, matmulOutMlirTy);
    if (storeOutOp.type == matmulOutOp.type) {
      return kernelspec::convertFloat(builder, loc, rounded, matmulOutMlirTy);
    }
    return (cElemTy == f32Ty)
               ? rounded
               : kernelspec::convertFloat(builder, loc, rounded, llvm::cast<mlir::FloatType>(cElemTy));
  };
  auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
  auto addIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
    return rewriter.create<mlir::arith::AddIOp>(loc, x, y);
  };
  auto mulIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
    return rewriter.create<mlir::arith::MulIOp>(loc, x, y);
  };
  auto divIdx = [&](mlir::Value x, int64_t dval) -> mlir::Value {
    return dval == 1 ? x : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, x, idxConst(dval)));
  };
  auto remIdx = [&](mlir::Value x, int64_t mval) -> mlir::Value {
    return rewriter.create<mlir::arith::RemUIOp>(loc, x, idxConst(mval));
  };

  mlir::gpu::LaunchOp launch =
      kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(plan.gridX), blockSize);
  mlir::Block& body = launch.getBody().front();
  rewriter.setInsertionPointToStart(&body);

  const mlir::Value tid = launch.getThreadIds().x;
  const mlir::Value group = launch.getBlockIds().x;

  auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
    mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
    return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
  };

  // Derive workgroup-uniform (batchIdx, mIdx, nBase) and per-lane nIdx.
  mlir::Value batchIdx = idxConst(0);
  mlir::Value mIdx = idxConst(0);
  mlir::Value nBase = mulIdx(group, idxConst(colsPerWg));
  if (mTile > 1) {
    // Workgroup covers ALL mTile == a.m rows of one (batch, nTile) block.
    const int64_t groupsPerRow = (a.n + colsPerWg - 1) / colsPerWg;
    if (a.batch > 1) {
      batchIdx = divIdx(group, groupsPerRow);
      nBase = mulIdx(remIdx(group, groupsPerRow), idxConst(colsPerWg));
    }
  } else if (!singleRow) {
    const int64_t groupsPerRow = a.n / colsPerWg;
    const mlir::Value rowLinear = divIdx(group, groupsPerRow);
    const mlir::Value nTile = remIdx(group, groupsPerRow);
    nBase = mulIdx(nTile, idxConst(colsPerWg));
    if (a.batch > 1) {
      batchIdx = divIdx(rowLinear, a.m);
      mIdx = a.m > 1 ? remIdx(rowLinear, a.m) : idxConst(0);
    } else {
      mIdx = rowLinear;
    }
  }

  const bool mParallel = (plan.kContiguous && mTile >= 2 && colsPerWg * mTile <= blockSize);
  const mlir::Value colLane =
      mParallel ? remIdx(tid, colsPerWg) : ((plan.kContiguous || plan.kLanes == 1) ? tid : remIdx(tid, colsPerWg));
  const mlir::Value rowMId = mParallel ? divIdx(tid, colsPerWg) : idxConst(0);
  const mlir::Value nIdx = addIdx(nBase, colLane);

  auto dimOffset = [&](const std::vector<kernelspec::MatmulDim>& dims, const std::vector<LongType>& strides,
                       bool includeN, bool includeM, bool includeBatch) -> mlir::Value {
    mlir::Value acc = idxConst(0);
    for (size_t i = 0; i < dims.size(); ++i) {
      const LongType stride = strides[i];
      if (stride == 0) continue;
      const kernelspec::MatmulDim& dim = dims[i];
      mlir::Value coord;
      if (dim.component == kernelspec::MatmulDim::ZERO) {
        if (dim.at == 0) continue;
        coord = idxConst(dim.at);
      } else if (dim.component == kernelspec::MatmulDim::BATCH && includeBatch) {
        coord = remIdx(divIdx(batchIdx, dim.divisor), dim.extent);
      } else if (dim.component == kernelspec::MatmulDim::M && includeM) {
        coord = remIdx(divIdx(mIdx, dim.divisor), dim.extent);
      } else if (dim.component == kernelspec::MatmulDim::N && includeN) {
        coord = remIdx(divIdx(nIdx, dim.divisor), dim.extent);
      } else {
        continue;
      }
      mlir::Value term = stride == 1 ? coord : mulIdx(coord, idxConst(stride));
      acc = addIdx(acc, term);
    }
    return acc;
  };

  const mlir::Value aRowBase = addIdx(loadArgOffset(aArgIdx), dimOffset(a.left, leftOp.strides, false, mTile == 1, true));
  const mlir::Value bBatchBase = addIdx(loadArgOffset(bArgIdx), dimOffset(a.rights[0], rightOp.strides, false, false, true));
  const mlir::Value cElemAddr = addIdx(loadArgOffset(cArgIdx), dimOffset(a.output, storeOutOp.strides, true, mTile == 1, true));

    // High-occupancy N-contiguous ([K, N], bStrideN == 1) TILED_DOT GEMV:
    // - Large-N (kLanes == 1, e.g. lm_head): 64 cols/WG, 4-way load-first pipelining
    //   + 4 independent F32 accumulators, zero shared memory and zero barriers.
    // - Small-N (kLanes > 1): `colsPerWg` coalesced N-lanes x `kLanes` K-reduction lanes,
    //   4-way load-first pipelining + subgroup XOR shuffle reduction + 1 tiny barrier.
    if (!plan.kContiguous) {
      const int64_t kLanes = plan.kLanes;
      const LongType bStrideK = plan.bStrideK;
      const mlir::Value kLane = kLanes == 1 ? idxConst(0) : divIdx(tid, colsPerWg);
      const mlir::Value bColBase = addIdx(bBatchBase, nIdx);
      const mlir::Value zeroF32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, 0.0));

      auto emitKAccum = [&](mlir::OpBuilder& builder) -> mlir::Value {
        auto computeAOff = [&](mlir::OpBuilder& inner, mlir::Value kk) -> mlir::Value {
          return aStrideK == 0 ? aRowBase
                 : (aStrideK == 1 ? mlir::Value(inner.create<mlir::arith::AddIOp>(loc, aRowBase, kk))
                                  : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                        loc, aRowBase,
                                        inner.create<mlir::arith::MulIOp>(
                                            loc, kk, kernelspec::spirvIdxConst(inner, loc, aStrideK)))));
        };
        auto computeBOff = [&](mlir::OpBuilder& inner, mlir::Value kk) -> mlir::Value {
          return inner.create<mlir::arith::AddIOp>(
              loc, bColBase,
              inner.create<mlir::arith::MulIOp>(loc, kk, kernelspec::spirvIdxConst(inner, loc, bStrideK)));
        };
        auto widenA = [&](mlir::OpBuilder& inner, mlir::Value raw) -> mlir::Value {
          return (aElemTy == f32Ty) ? raw : mlir::Value(inner.create<mlir::arith::ExtFOp>(loc, f32Ty, raw));
        };
        auto widenB = [&](mlir::OpBuilder& inner, mlir::Value raw) -> mlir::Value {
          return (bElemTy == f32Ty) ? raw : mlir::Value(inner.create<mlir::arith::ExtFOp>(loc, f32Ty, raw));
        };

        mlir::Value cur = zeroF32;
        const int64_t kStep = 4 * kLanes;
        const int64_t kFull = (a.k / kStep) * kStep;
        if (kFull > 0) {
          // 4-way load-first pipelining with 4 independent accumulators breaks the
          // FP32 addf dependency chain and keeps 4 global memory transactions in flight.
          // Carry `accSafe` (i1, initially true) across iterations so the S_126 induction
          // remains sound: if any earlier iteration saw an unsafe input and took the cold
          // subnormal arm, accumulators may hold subnormals and later iterations must stay
          // on the cold arm instead of running `nd4j.subnormal_free` hardware addf.
          const mlir::Value trueI1 = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
          auto kLoop = builder.create<mlir::scf::ForOp>(
              loc, kernelspec::spirvIdxConst(builder, loc, 0),
              kernelspec::spirvIdxConst(builder, loc, kFull),
              kernelspec::spirvIdxConst(builder, loc, kStep),
              mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32, trueI1});
          {
            mlir::OpBuilder::InsertionGuard g(builder);
            builder.setInsertionPointToStart(kLoop.getBody());
            mlir::Value kBase = kLoop.getInductionVar();
            mlir::Value ks[4];
            ks[0] = kLanes == 1 ? kBase : mlir::Value(builder.create<mlir::arith::AddIOp>(loc, kBase, kLane));
            for (int u = 1; u < 4; ++u) {
              ks[u] = builder.create<mlir::arith::AddIOp>(
                  loc, ks[0], kernelspec::spirvIdxConst(builder, loc, u * kLanes));
            }
            mlir::Value aRaw[4], bRaw[4];
            for (int u = 0; u < 4; ++u) {
              aRaw[u] = builder.create<mlir::memref::LoadOp>(loc, aMem, mlir::ValueRange{computeAOff(builder, ks[u])});
              bRaw[u] = builder.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{computeBOff(builder, ks[u])});
            }
            mlir::Value next[4];
            mlir::Value nextSafe = kLoop.getRegionIterArg(4);
            if (aElemTy == f32Ty || bElemTy == f32Ty) {
              mlir::Value aVals[4], bVals[4];
              for (int u = 0; u < 4; ++u) {
                aVals[u] = widenA(builder, aRaw[u]);
                bVals[u] = widenB(builder, bRaw[u]);
              }
              // S_126 induction-closed block-level subnormal guard: accumulators start at 0.0
              // and by induction remain non-subnormal (0 or >= 2^-126) whenever every FP32
              // input so far is 0 or >= 2^-51 (biased exp >= 76): every product is 0 or >= 2^-102,
              // and adding any non-subnormal accumulator to a value >= 2^-102 can cancel at
              // most to 2^-126 (normal), never subnormal.
              mlir::Value blockSafe = nextSafe;
              auto foldSafe76 = [&](mlir::Value v) {
                mlir::Value ok = emitIsSafeF32(builder, loc, v, 76u);
                blockSafe = builder.create<mlir::arith::AndIOp>(loc, blockSafe, ok);
              };
              if (aElemTy == f32Ty) {
                for (int u = 0; u < 4; ++u) foldSafe76(aVals[u]);
              }
              if (bElemTy == f32Ty) {
                for (int u = 0; u < 4; ++u) foldSafe76(bVals[u]);
              }
              nextSafe = blockSafe;
              auto ifFast = builder.create<mlir::scf::IfOp>(
                  loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, blockSafe, /*withElseRegion=*/true);
              auto emitFourAccum = [&](bool fast) {
                mlir::Value res[4];
                for (int u = 0; u < 4; ++u) {
                  mlir::Value prod = tagSubnormalFree(
                      builder, builder.create<mlir::arith::MulFOp>(exactLoc, aVals[u], bVals[u]), fast);
                  res[u] = tagSubnormalFree(
                      builder, builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(u), prod), fast);
                }
                builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res[0], res[1], res[2], res[3]});
              };
              {
                mlir::OpBuilder::InsertionGuard gIf(builder);
                builder.setInsertionPointToStart(ifFast.thenBlock());
                emitFourAccum(/*fast=*/true);
              }
              {
                mlir::OpBuilder::InsertionGuard gIf(builder);
                builder.setInsertionPointToStart(ifFast.elseBlock());
                // Compact register-only 4-iter loop on the cold subnormal arm:
                // 1 SoftFloat32 mul+add call site (ZERO shared memory, ZERO 4x
                // inliner bloat on the hot fast path).
                auto slowLoop = builder.create<mlir::scf::ForOp>(
                    loc, kernelspec::spirvIdxConst(builder, loc, 0),
                    kernelspec::spirvIdxConst(builder, loc, 4),
                    kernelspec::spirvIdxConst(builder, loc, 1),
                    mlir::ValueRange{kLoop.getRegionIterArg(0), kLoop.getRegionIterArg(1),
                                     kLoop.getRegionIterArg(2), kLoop.getRegionIterArg(3)});
                {
                  mlir::OpBuilder::InsertionGuard gSlow(builder);
                  builder.setInsertionPointToStart(slowLoop.getBody());
                  mlir::Value uIdx = slowLoop.getInductionVar();
                  mlir::Value is1 = builder.create<mlir::arith::CmpIOp>(
                      loc, mlir::arith::CmpIPredicate::eq, uIdx, kernelspec::spirvIdxConst(builder, loc, 1));
                  mlir::Value is2 = builder.create<mlir::arith::CmpIOp>(
                      loc, mlir::arith::CmpIPredicate::eq, uIdx, kernelspec::spirvIdxConst(builder, loc, 2));
                  mlir::Value is3 = builder.create<mlir::arith::CmpIOp>(
                      loc, mlir::arith::CmpIPredicate::eq, uIdx, kernelspec::spirvIdxConst(builder, loc, 3));
                  auto pick4 = [&](mlir::Value v0, mlir::Value v1, mlir::Value v2, mlir::Value v3) -> mlir::Value {
                    mlir::Value s = builder.create<mlir::arith::SelectOp>(loc, is1, v1, v0);
                    s = builder.create<mlir::arith::SelectOp>(loc, is2, v2, s);
                    return builder.create<mlir::arith::SelectOp>(loc, is3, v3, s);
                  };
                  mlir::Value av = pick4(aVals[0], aVals[1], aVals[2], aVals[3]);
                  mlir::Value bv = pick4(bVals[0], bVals[1], bVals[2], bVals[3]);
                  mlir::Value c0 = slowLoop.getRegionIterArg(0);
                  mlir::Value c1 = slowLoop.getRegionIterArg(1);
                  mlir::Value c2 = slowLoop.getRegionIterArg(2);
                  mlir::Value c3 = slowLoop.getRegionIterArg(3);
                  mlir::Value cv = pick4(c0, c1, c2, c3);
                  mlir::Value prod = builder.create<mlir::arith::MulFOp>(exactLoc, av, bv);
                  mlir::Value sum = builder.create<mlir::arith::AddFOp>(exactLoc, cv, prod);
                  mlir::Value is0 = builder.create<mlir::arith::CmpIOp>(
                      loc, mlir::arith::CmpIPredicate::eq, uIdx, kernelspec::spirvIdxConst(builder, loc, 0));
                  mlir::Value n0 = builder.create<mlir::arith::SelectOp>(loc, is0, sum, c0);
                  mlir::Value n1 = builder.create<mlir::arith::SelectOp>(loc, is1, sum, c1);
                  mlir::Value n2 = builder.create<mlir::arith::SelectOp>(loc, is2, sum, c2);
                  mlir::Value n3 = builder.create<mlir::arith::SelectOp>(loc, is3, sum, c3);
                  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
                }
                builder.create<mlir::scf::YieldOp>(
                    loc, mlir::ValueRange{slowLoop.getResult(0), slowLoop.getResult(1),
                                          slowLoop.getResult(2), slowLoop.getResult(3)});
              }
              for (int u = 0; u < 4; ++u) next[u] = ifFast.getResult(u);
            } else {
              for (int u = 0; u < 4; ++u) {
                mlir::Value prod = builder.create<mlir::arith::MulFOp>(
                    exactLoc, widenA(builder, aRaw[u]), widenB(builder, bRaw[u]));
                next[u] = builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(u), prod);
              }
            }
            builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next[0], next[1], next[2], next[3], nextSafe});
          }
          if (aElemTy == f32Ty || bElemTy == f32Ty) {
            mlir::Value accSafe = emitIsSafeF32(builder, loc, kLoop.getResult(0), 25u);
            for (int u = 1; u < 4; ++u) {
              accSafe = builder.create<mlir::arith::AndIOp>(
                  loc, accSafe, emitIsSafeF32(builder, loc, kLoop.getResult(static_cast<unsigned>(u)), 25u));
            }
            auto ifMerge = builder.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, accSafe, /*withElseRegion=*/true);
            auto emitMerge = [&](bool fast) {
              mlir::Value s01 = tagSubnormalFree(
                  builder, builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getResult(0), kLoop.getResult(1)), fast);
              mlir::Value s23 = tagSubnormalFree(
                  builder, builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getResult(2), kLoop.getResult(3)), fast);
              mlir::Value tot = tagSubnormalFree(
                  builder, builder.create<mlir::arith::AddFOp>(exactLoc, s01, s23), fast);
              builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tot});
            };
            {
              mlir::OpBuilder::InsertionGuard gM(builder);
              builder.setInsertionPointToStart(ifMerge.thenBlock());
              emitMerge(/*fast=*/true);
              builder.setInsertionPointToStart(ifMerge.elseBlock());
              emitMerge(/*fast=*/false);
            }
            cur = ifMerge.getResult(0);
          } else {
            mlir::Value s01 = builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getResult(0), kLoop.getResult(1));
            mlir::Value s23 = builder.create<mlir::arith::AddFOp>(exactLoc, kLoop.getResult(2), kLoop.getResult(3));
            cur = builder.create<mlir::arith::AddFOp>(exactLoc, s01, s23);
          }
        }
        if (kFull < a.k) {
          mlir::Value tailStart = kLanes == 1
                                      ? kernelspec::spirvIdxConst(builder, loc, kFull)
                                      : mlir::Value(builder.create<mlir::arith::AddIOp>(
                                            loc, kernelspec::spirvIdxConst(builder, loc, kFull), kLane));
          auto tailLoop = builder.create<mlir::scf::ForOp>(
              loc, tailStart, kernelspec::spirvIdxConst(builder, loc, a.k),
              kernelspec::spirvIdxConst(builder, loc, kLanes), mlir::ValueRange{cur});
          {
            mlir::OpBuilder::InsertionGuard g(builder);
            builder.setInsertionPointToStart(tailLoop.getBody());
            mlir::Value kk = tailLoop.getInductionVar();
            mlir::Value aRaw = builder.create<mlir::memref::LoadOp>(loc, aMem, mlir::ValueRange{computeAOff(builder, kk)});
            mlir::Value bRaw = builder.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{computeBOff(builder, kk)});
            mlir::Value prod = builder.create<mlir::arith::MulFOp>(exactLoc, widenA(builder, aRaw), widenB(builder, bRaw));
            mlir::Value next = builder.create<mlir::arith::AddFOp>(exactLoc, tailLoop.getRegionIterArg(0), prod);
            builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
          }
          cur = tailLoop.getResult(0);
        }
        return cur;
      };

      // Fast path for large-N (kLanes == 1): zero shared memory, zero barriers.
      if (kLanes == 1) {
        auto emitDirect = [&](mlir::OpBuilder& builder) {
          mlir::Value sum = emitKAccum(builder);
          builder.create<mlir::memref::StoreOp>(loc, convertMatmulOut(builder, sum), cMem, mlir::ValueRange{cElemAddr});
        };
        if (nExact) {
          emitDirect(rewriter);
        } else {
          mlir::Value nInBounds = rewriter.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::ult, nIdx, idxConst(a.n));
          auto ifN = rewriter.create<mlir::scf::IfOp>(loc, nInBounds, /*withElseRegion=*/false);
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifN.thenBlock());
          emitDirect(rewriter);
        }
        rewriter.create<mlir::gpu::TerminatorOp>(loc);
        rewriter.eraseOp(op);
        return mlir::success();
      }

      mlir::Value laneAcc;
      mlir::Value nInBounds;
      if (nExact) {
        laneAcc = emitKAccum(rewriter);
      } else {
        nInBounds = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, nIdx, idxConst(a.n));
        auto ifN = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, nInBounds, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(&ifN.getThenRegion().front());
          mlir::Value v = emitKAccum(rewriter);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{v});
          rewriter.setInsertionPointToStart(&ifN.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
        }
        laneAcc = ifN.getResult(0);
      }

      // When subgroupSize is 16 (Broadcom V3D 4.2) or 32 (NVIDIA/AMD) and colsPerWg
      // divides subgroupSize (e.g. colsPerWg = 8 -> 2 kLanes on V3D, 4 kLanes on 32-wide),
      // reduce across kLanes inside each subgroup via gpu.shuffle xor first so shared
      // memory shrinks by (subgroupSize / colsPerWg)x and final merge does fewer serial adds.
      const int64_t sgSize = d.slot.device.subgroupSize;
      const bool useWarpShuffle = d.slot.device.subgroups && (sgSize == 16 || sgSize == 32) &&
                                  colsPerWg < sgSize && (sgSize % colsPerWg) == 0 && (blockSize % sgSize) == 0;
      if (useWarpShuffle) {
        const int64_t numWarps = blockSize / sgSize;
        mlir::Value cur = laneAcc;
        const mlir::Value wSg = rewriter.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(sgSize), 32);
        auto emitWarpAdd = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
          if (aElemTy != f32Ty && bElemTy != f32Ty) {
            return rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs);
          }
          mlir::Value safe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, lhs, 25u), emitIsSafeF32(rewriter, loc, rhs, 25u));
          auto ifS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, safe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard gA(rewriter);
            rewriter.setInsertionPointToStart(ifS.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs), true));
            rewriter.setInsertionPointToStart(ifS.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs).getResult());
          }
          return ifS.getResult(0);
        };
        for (int32_t offset = static_cast<int32_t>(sgSize / 2); offset >= static_cast<int32_t>(colsPerWg);
             offset >>= 1) {
          mlir::Value offVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, offset, 32);
          mlir::Value peer =
              rewriter.create<mlir::gpu::ShuffleOp>(loc, cur, offVal, wSg, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
          cur = emitWarpAdd(cur, peer);
        }
        const mlir::Value warpId = divIdx(tid, sgSize);
        const mlir::Value laneInWarp = remIdx(tid, sgSize);
        const mlir::Value isWarpColLeader =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, laneInWarp, idxConst(colsPerWg));
        if (numWarps == 1) {
          mlir::Value doWrite =
              nExact ? isWarpColLeader : mlir::Value(rewriter.create<mlir::arith::AndIOp>(loc, isWarpColLeader, nInBounds));
          auto ifWrite = rewriter.create<mlir::scf::IfOp>(loc, doWrite, /*withElseRegion=*/false);
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifWrite.thenBlock());
          rewriter.create<mlir::memref::StoreOp>(loc, convertMatmulOut(rewriter, cur), cMem, mlir::ValueRange{cElemAddr});
        } else {
          const mlir::Value kSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, numWarps * colsPerWg);
          auto ifStore = rewriter.create<mlir::scf::IfOp>(loc, isWarpColLeader, /*withElseRegion=*/false);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifStore.thenBlock());
            mlir::Value shSlot = addIdx(mulIdx(warpId, idxConst(colsPerWg)), colLane);
            rewriter.create<mlir::memref::StoreOp>(loc, cur, kSh, mlir::ValueRange{shSlot});
          }
          rewriter.create<mlir::gpu::BarrierOp>(loc);

          mlir::Value isLeader = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, kLane, idxConst(0));
          mlir::Value doWrite =
              nExact ? isLeader : mlir::Value(rewriter.create<mlir::arith::AndIOp>(loc, isLeader, nInBounds));
          auto ifWrite = rewriter.create<mlir::scf::IfOp>(loc, doWrite, /*withElseRegion=*/false);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifWrite.thenBlock());
            mlir::Value sum = cur;
            for (int64_t w = 1; w < numWarps; ++w) {
              mlir::Value shIdx = rewriter.create<mlir::arith::AddIOp>(loc, colLane, idxConst(w * colsPerWg));
              mlir::Value part = rewriter.create<mlir::memref::LoadOp>(loc, kSh, mlir::ValueRange{shIdx});
              sum = emitWarpAdd(sum, part);
            }
            rewriter.create<mlir::memref::StoreOp>(loc, convertMatmulOut(rewriter, sum), cMem, mlir::ValueRange{cElemAddr});
          }
        }
      } else {
        const mlir::Value kSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, blockSize);
        rewriter.create<mlir::memref::StoreOp>(loc, laneAcc, kSh, mlir::ValueRange{tid});
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        mlir::Value isLeader = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, kLane, idxConst(0));
        mlir::Value doWrite = nExact ? isLeader : mlir::Value(rewriter.create<mlir::arith::AndIOp>(loc, isLeader, nInBounds));
        auto ifWrite = rewriter.create<mlir::scf::IfOp>(loc, doWrite, /*withElseRegion=*/false);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifWrite.thenBlock());
          mlir::Value sum = rewriter.create<mlir::memref::LoadOp>(loc, kSh, mlir::ValueRange{colLane});
          for (int64_t r = 1; r < kLanes; ++r) {
            mlir::Value shIdx = rewriter.create<mlir::arith::AddIOp>(loc, colLane, idxConst(r * colsPerWg));
            mlir::Value part = rewriter.create<mlir::memref::LoadOp>(loc, kSh, mlir::ValueRange{shIdx});
            sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, sum, part);
          }
          rewriter.create<mlir::memref::StoreOp>(loc, convertMatmulOut(rewriter, sum), cMem, mlir::ValueRange{cElemAddr});
        }
      }

      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    // Workgroup shared tiles in storage precision (preserves HALF -> F32 FMA provenance
    // and keeps shared memory footprint 2x smaller for maximum SM occupancy).
    // When kVec >= 4 and storage is native f16/f32, store shared tiles as vector<4 x T>
    // so shared loads/stores lower to 64-bit LDS.64/STS.64 (f16) or 128-bit LDS.128/STS.128
    // (f32) with 4x fewer shared instructions and load-first pipelining before FMA.
    const bool nativeHalf = d.slot.device.fp16 && d.slot.device.storage16;
    const bool useVec4Shmem = (kVec >= 4) && (tileK % 4 == 0) && (bShStride % 4 == 0) &&
                              (aElemTy == f32Ty || (aElemTy.isF16() && nativeHalf)) &&
                              (bElemTy == f32Ty || (bElemTy.isF16() && nativeHalf));
    const int64_t tileKVec = tileK / 4;
    const int64_t bShStrideVec = bShStride / 4;
    const int64_t kVec4 = kVec / 4;
    const mlir::Type aShElemTy = useVec4Shmem ? mlir::Type(mlir::VectorType::get({4}, aElemTy)) : aElemTy;
    const mlir::Type bShElemTy = useVec4Shmem ? mlir::Type(mlir::VectorType::get({4}, bElemTy)) : bElemTy;
    const int64_t aShElems = useVec4Shmem ? (mTile * tileKVec) : (mTile * tileK);
    const int64_t bShElems = useVec4Shmem ? (colsPerWg * bShStrideVec) : (colsPerWg * bShStride);
    const mlir::Value aSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, aShElemTy, aShElems);
    const mlir::Value bSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, bShElemTy, bShElems);
    const mlir::Value bTileBase = addIdx(bBatchBase, mulIdx(nBase, idxConst(bStrideN)));

    // Precompute cooperative load coordinates (32-lane coalesced, kVec contiguous K elems per lane).
    const mlir::Value kLane = blockSize == kWarpLanes ? tid : remIdx(tid, kWarpLanes);
    const mlir::Value rowInStep = blockSize == kWarpLanes ? idxConst(0) : divIdx(tid, kWarpLanes);
    const mlir::Value kLaneOff = kVec == 1 ? kLane : mulIdx(kLane, idxConst(kVec));
    const mlir::Value kLaneOffVec = kVec4 <= 1 ? kLane : mulIdx(kLane, idxConst(kVec4));
    const mlir::Value bLaneBase =
        blockSize == kWarpLanes
            ? addIdx(bTileBase, kLaneOff)
            : addIdx(addIdx(bTileBase, mulIdx(rowInStep, idxConst(bStrideN))), kLaneOff);
    const mlir::Value bShLaneBase =
        blockSize == kWarpLanes
            ? (useVec4Shmem ? kLaneOffVec : kLaneOff)
            : addIdx(mulIdx(rowInStep, idxConst(useVec4Shmem ? bShStrideVec : bShStride)),
                     useVec4Shmem ? kLaneOffVec : kLaneOff);
    const mlir::Value bShReadBase = mulIdx(colLane, idxConst(useVec4Shmem ? bShStrideVec : bShStride));
    const mlir::Value aShReadBase =
        mParallel ? mulIdx(rowMId, idxConst(useVec4Shmem ? tileKVec : tileK)) : idxConst(0);
    const int64_t numAccs = mParallel ? 1 : mTile;
    const int64_t activeLaneCount = mParallel ? (colsPerWg * mTile) : colsPerWg;
    const bool allLanesLoadA = (blockSize == kWarpLanes);
    const mlir::Value tidLoadsA =
        allLanesLoadA ? mlir::Value{}
                      : mlir::Value(rewriter.create<mlir::arith::CmpIOp>(
                            loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(kWarpLanes)));
    const bool subWarpCols = (activeLaneCount < blockSize);
    mlir::Value laneActive;
    if (subWarpCols && !nExact) {
      mlir::Value inCols = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(activeLaneCount));
      mlir::Value inN = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ult, nIdx, idxConst(a.n));
      laneActive = rewriter.create<mlir::arith::AndIOp>(loc, inCols, inN);
    } else if (subWarpCols) {
      laneActive = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(activeLaneCount));
    } else if (!nExact) {
      laneActive = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ult, nIdx, idxConst(a.n));
    }

    const bool serialFma = d.matmul.kind == kernelspec::MatmulProgramKind::SERIAL_FMA;

    auto emitComputeSlab = [&](mlir::OpBuilder& builder, const llvm::SmallVector<mlir::Value, 8>& accIn,
                               int64_t activeK) -> llvm::SmallVector<mlir::Value, 8> {
      auto emitScalarAccum = [&](mlir::OpBuilder& inner, mlir::Value aRaw, mlir::Value bRaw,
                                 mlir::Value acc) -> mlir::Value {
        // Direct f16 -> f32 widening avoids 2x (cmpf uno + select) per FMA inside
        // the inner K loop: arith.extf is exact on every non-NaN f16 (including
        // subnormals via hardware halfConv=1) and propagates NaN through fma/mulf/addf,
        // while keeping Wave 9A's isF16WidenedOrZeroF32 provenance proof intact.
        mlir::Value bF32 = (bElemTy == f32Ty)
                               ? bRaw
                               : mlir::Value(inner.create<mlir::arith::ExtFOp>(loc, f32Ty, bRaw));
        mlir::Value aF32 = (aElemTy == f32Ty)
                               ? aRaw
                               : mlir::Value(inner.create<mlir::arith::ExtFOp>(loc, f32Ty, aRaw));
        if (serialFma) {
          return inner.create<mlir::math::FmaOp>(exactLoc, aF32, bF32, acc);
        }
        mlir::Value prod = inner.create<mlir::arith::MulFOp>(exactLoc, aF32, bF32);
        return inner.create<mlir::arith::AddFOp>(exactLoc, acc, prod);
      };
      auto runBody = [&](mlir::OpBuilder& inner, const llvm::SmallVector<mlir::Value, 8>& initAccs)
          -> llvm::SmallVector<mlir::Value, 8> {
        if (useVec4Shmem) {
          const int64_t vecSteps = activeK / 4;
          const int64_t kRem = activeK - vecSteps * 4;
          llvm::SmallVector<mlir::Value, 8> cur = initAccs;
          if (vecSteps > 0) {
            const int64_t vecUnroll = (numAccs > 1) ? 1 : ((vecSteps % 2 == 0) ? 2 : 1);
            auto kkLoop = inner.create<mlir::scf::ForOp>(
                loc, kernelspec::spirvIdxConst(inner, loc, 0), kernelspec::spirvIdxConst(inner, loc, vecSteps),
                kernelspec::spirvIdxConst(inner, loc, vecUnroll), mlir::ValueRange(cur));
            {
              mlir::OpBuilder::InsertionGuard g(inner);
              inner.setInsertionPointToStart(kkLoop.getBody());
              mlir::Value kkBase = kkLoop.getInductionVar();
              llvm::SmallVector<mlir::Value, 8> loopCur;
              loopCur.reserve(static_cast<size_t>(numAccs));
              for (int64_t m = 0; m < numAccs; ++m) loopCur.push_back(kkLoop.getRegionIterArg(static_cast<unsigned>(m)));
              // Load-first pipelining: issue all vector<4> shared loads for B and A
              // up front (2x LDS.64 = 8 f16s per operand when vecUnroll == 2) before
              // the dependent FMA chain, matching CUDA's ld.shared.v4 schedule.
              mlir::Value bVecs[2];
              mlir::Value aVecs[8][2];
              for (int64_t u = 0; u < vecUnroll; ++u) {
                mlir::Value kkVec = u == 0
                                        ? kkBase
                                        : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                              loc, kkBase, kernelspec::spirvIdxConst(inner, loc, u)));
                mlir::Value bShIdx = inner.create<mlir::arith::AddIOp>(loc, bShReadBase, kkVec);
                bVecs[u] = inner.create<mlir::memref::LoadOp>(loc, bSh, mlir::ValueRange{bShIdx});
                for (int64_t m = 0; m < numAccs; ++m) {
                  mlir::Value aShIdx = mParallel
                                           ? mlir::Value(inner.create<mlir::arith::AddIOp>(loc, aShReadBase, kkVec))
                                           : (m == 0 ? kkVec
                                                     : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                                           loc, kkVec, kernelspec::spirvIdxConst(inner, loc, m * tileKVec))));
                  aVecs[m][u] = inner.create<mlir::memref::LoadOp>(loc, aSh, mlir::ValueRange{aShIdx});
                }
              }
              for (int64_t u = 0; u < vecUnroll; ++u) {
                for (int64_t e = 0; e < 4; ++e) {
                  mlir::Value bRaw = inner.create<mlir::vector::ExtractOp>(loc, bVecs[u], llvm::ArrayRef<int64_t>{e});
                  for (int64_t m = 0; m < numAccs; ++m) {
                    mlir::Value aRaw =
                        inner.create<mlir::vector::ExtractOp>(loc, aVecs[m][u], llvm::ArrayRef<int64_t>{e});
                    loopCur[static_cast<size_t>(m)] =
                        emitScalarAccum(inner, aRaw, bRaw, loopCur[static_cast<size_t>(m)]);
                  }
                }
              }
              inner.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(loopCur));
            }
            for (int64_t m = 0; m < numAccs; ++m) cur[static_cast<size_t>(m)] = kkLoop.getResult(static_cast<unsigned>(m));
          }
          if (kRem > 0) {
            mlir::Value tailVecIdx = kernelspec::spirvIdxConst(inner, loc, vecSteps);
            mlir::Value bVec = inner.create<mlir::memref::LoadOp>(
                loc, bSh, mlir::ValueRange{inner.create<mlir::arith::AddIOp>(loc, bShReadBase, tailVecIdx)});
            mlir::Value aVecs[8];
            for (int64_t m = 0; m < numAccs; ++m) {
              mlir::Value aShIdx = mParallel
                                       ? mlir::Value(inner.create<mlir::arith::AddIOp>(loc, aShReadBase, tailVecIdx))
                                       : (m == 0 ? tailVecIdx
                                                 : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                                       loc, tailVecIdx, kernelspec::spirvIdxConst(inner, loc, m * tileKVec))));
              aVecs[m] = inner.create<mlir::memref::LoadOp>(loc, aSh, mlir::ValueRange{aShIdx});
            }
            for (int64_t e = 0; e < kRem; ++e) {
              mlir::Value bRaw = inner.create<mlir::vector::ExtractOp>(loc, bVec, llvm::ArrayRef<int64_t>{e});
              for (int64_t m = 0; m < numAccs; ++m) {
                mlir::Value aRaw = inner.create<mlir::vector::ExtractOp>(loc, aVecs[m], llvm::ArrayRef<int64_t>{e});
                cur[static_cast<size_t>(m)] = emitScalarAccum(inner, aRaw, bRaw, cur[static_cast<size_t>(m)]);
              }
            }
          }
          return cur;
        }
        const int64_t unroll = (numAccs > 1) ? ((activeK % 4 == 0) ? 4 : 1)
                                             : ((activeK % 8 == 0) ? 8 : ((activeK % 4 == 0) ? 4 : 1));
        auto kkLoop = inner.create<mlir::scf::ForOp>(
            loc, kernelspec::spirvIdxConst(inner, loc, 0), kernelspec::spirvIdxConst(inner, loc, activeK),
            kernelspec::spirvIdxConst(inner, loc, unroll), mlir::ValueRange(initAccs));
        {
          mlir::OpBuilder::InsertionGuard g(inner);
          inner.setInsertionPointToStart(kkLoop.getBody());
          mlir::Value kkBase = kkLoop.getInductionVar();
          llvm::SmallVector<mlir::Value, 8> cur;
          cur.reserve(static_cast<size_t>(numAccs));
          for (int64_t m = 0; m < numAccs; ++m) cur.push_back(kkLoop.getRegionIterArg(static_cast<unsigned>(m)));
          for (int64_t u = 0; u < unroll; ++u) {
            mlir::Value kkIdx = u == 0
                                    ? kkBase
                                    : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                          loc, kkBase, kernelspec::spirvIdxConst(inner, loc, u)));
            mlir::Value bShIdx = inner.create<mlir::arith::AddIOp>(loc, bShReadBase, kkIdx);
            mlir::Value bRaw = inner.create<mlir::memref::LoadOp>(loc, bSh, mlir::ValueRange{bShIdx});
            for (int64_t m = 0; m < numAccs; ++m) {
              mlir::Value aShIdx = mParallel
                                       ? mlir::Value(inner.create<mlir::arith::AddIOp>(loc, aShReadBase, kkIdx))
                                       : (m == 0 ? kkIdx
                                                 : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                                       loc, kkIdx, kernelspec::spirvIdxConst(inner, loc, m * tileK))));
              mlir::Value aRaw = inner.create<mlir::memref::LoadOp>(loc, aSh, mlir::ValueRange{aShIdx});
              cur[static_cast<size_t>(m)] = emitScalarAccum(inner, aRaw, bRaw, cur[static_cast<size_t>(m)]);
            }
          }
          inner.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(cur));
        }
        llvm::SmallVector<mlir::Value, 8> res;
        res.reserve(static_cast<size_t>(numAccs));
        for (int64_t m = 0; m < numAccs; ++m) res.push_back(kkLoop.getResult(static_cast<unsigned>(m)));
        return res;
      };
      if (!laneActive) return runBody(builder, accIn);
      llvm::SmallVector<mlir::Type, 8> resTypes(static_cast<size_t>(numAccs), f32Ty);
      auto ifValid = builder.create<mlir::scf::IfOp>(loc, resTypes, laneActive, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g(builder);
        builder.setInsertionPointToStart(ifValid.thenBlock());
        auto thenRes = runBody(builder, accIn);
        builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(thenRes));
        builder.setInsertionPointToStart(ifValid.elseBlock());
        builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(accIn));
      }
      llvm::SmallVector<mlir::Value, 8> out;
      out.reserve(static_cast<size_t>(numAccs));
      for (int64_t m = 0; m < numAccs; ++m) out.push_back(ifValid.getResult(static_cast<unsigned>(m)));
      return out;
    };

    auto emitLoadSlab = [&](mlir::OpBuilder& builder, mlir::Value kBase, int64_t activeK, bool fullSlab) {
      const mlir::Value zeroA = builder.create<mlir::arith::ConstantOp>(loc, builder.getZeroAttr(aElemTy));
      const mlir::Value zeroB = builder.create<mlir::arith::ConstantOp>(loc, builder.getZeroAttr(bElemTy));
      // Cooperative coalesced load of A_sh[0..mTile, 0..activeK) by the first 32 lanes (kVec elems/lane).
      // Load all kVec contiguous elements per row FIRST so the driver coalesces into LDG.E.64/128,
      // then store into aSh as vector<4> (STS.64/128) when useVec4Shmem is active.
      auto emitABody = [&](mlir::OpBuilder& aBuilder) {
        mlir::Value aLocalBase = kVec == 1
                                     ? tid
                                     : mlir::Value(aBuilder.create<mlir::arith::MulIOp>(
                                           loc, tid, kernelspec::spirvIdxConst(aBuilder, loc, kVec)));
        mlir::Value aLocalBaseVec =
            kVec4 <= 1 ? tid
                       : mlir::Value(aBuilder.create<mlir::arith::MulIOp>(
                             loc, tid, kernelspec::spirvIdxConst(aBuilder, loc, kVec4)));
        mlir::Value kAbsBase = aBuilder.create<mlir::arith::AddIOp>(loc, kBase, aLocalBase);
        mlir::Value kDeltaBase =
            aStrideK == 1 ? kAbsBase
                          : mlir::Value(aBuilder.create<mlir::arith::MulIOp>(
                                loc, kAbsBase, kernelspec::spirvIdxConst(aBuilder, loc, aStrideK)));
        mlir::Value aOffBase0 = aBuilder.create<mlir::arith::AddIOp>(loc, aRowBase, kDeltaBase);
        if (useVec4Shmem) {
          for (int64_t m = 0; m < mTile; ++m) {
            mlir::Value aRowOff = (m == 0 || aStrideM == 0)
                                      ? aOffBase0
                                      : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                            loc, aOffBase0, kernelspec::spirvIdxConst(aBuilder, loc, m * aStrideM)));
            llvm::SmallVector<mlir::Value, 8> aVals;
            aVals.reserve(static_cast<size_t>(kVec));
            for (int64_t c = 0; c < kVec; ++c) {
              mlir::Value aOff = c == 0
                                     ? aRowOff
                                     : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                           loc, aRowOff, kernelspec::spirvIdxConst(aBuilder, loc, c * aStrideK)));
              if (fullSlab) {
                aVals.push_back(aBuilder.create<mlir::memref::LoadOp>(loc, aMem, mlir::ValueRange{aOff}));
              } else {
                mlir::Value kLocal = c == 0
                                         ? aLocalBase
                                         : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                               loc, aLocalBase, kernelspec::spirvIdxConst(aBuilder, loc, c)));
                mlir::Value inTail = aBuilder.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::ult, kLocal, kernelspec::spirvIdxConst(aBuilder, loc, activeK));
                auto ifTail = aBuilder.create<mlir::scf::IfOp>(loc, mlir::TypeRange{aElemTy}, inTail,
                                                               /*withElseRegion=*/true);
                {
                  mlir::OpBuilder::InsertionGuard gT(aBuilder);
                  aBuilder.setInsertionPointToStart(ifTail.thenBlock());
                  aBuilder.create<mlir::scf::YieldOp>(
                      loc, mlir::Value(aBuilder.create<mlir::memref::LoadOp>(loc, aMem, mlir::ValueRange{aOff})));
                  aBuilder.setInsertionPointToStart(ifTail.elseBlock());
                  aBuilder.create<mlir::scf::YieldOp>(loc, zeroA);
                }
                aVals.push_back(ifTail.getResult(0));
              }
            }
            for (int64_t v = 0; v < kVec4; ++v) {
              mlir::Value vecVal = aBuilder.create<mlir::vector::FromElementsOp>(
                  loc, aShElemTy,
                  mlir::ValueRange{aVals[static_cast<size_t>(4 * v)], aVals[static_cast<size_t>(4 * v + 1)],
                                   aVals[static_cast<size_t>(4 * v + 2)], aVals[static_cast<size_t>(4 * v + 3)]});
              mlir::Value shBase = m == 0
                                       ? aLocalBaseVec
                                       : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                             loc, aLocalBaseVec, kernelspec::spirvIdxConst(aBuilder, loc, m * tileKVec)));
              mlir::Value shIdx = v == 0
                                      ? shBase
                                      : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                            loc, shBase, kernelspec::spirvIdxConst(aBuilder, loc, v)));
              aBuilder.create<mlir::memref::StoreOp>(loc, vecVal, aSh, mlir::ValueRange{shIdx});
            }
          }
          return;
        }
        auto emitALoadStore = [&](mlir::OpBuilder& inner, int64_t c) {
          mlir::Value kLocal = c == 0
                                   ? aLocalBase
                                   : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                         loc, aLocalBase, kernelspec::spirvIdxConst(inner, loc, c)));
          mlir::Value kIdx = inner.create<mlir::arith::AddIOp>(loc, kBase, kLocal);
          mlir::Value kDelta = aStrideK == 1
                                   ? kIdx
                                   : mlir::Value(inner.create<mlir::arith::MulIOp>(
                                         loc, kIdx, kernelspec::spirvIdxConst(inner, loc, aStrideK)));
          mlir::Value aOff0 = inner.create<mlir::arith::AddIOp>(loc, aRowBase, kDelta);
          for (int64_t m = 0; m < mTile; ++m) {
            mlir::Value aOff = (m == 0 || aStrideM == 0)
                                   ? aOff0
                                   : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                         loc, aOff0, kernelspec::spirvIdxConst(inner, loc, m * aStrideM)));
            mlir::Value aShIdx = m == 0 ? kLocal
                                        : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                              loc, kLocal, kernelspec::spirvIdxConst(inner, loc, m * tileK)));
            mlir::Value aVal = inner.create<mlir::memref::LoadOp>(loc, aMem, mlir::ValueRange{aOff});
            inner.create<mlir::memref::StoreOp>(loc, aVal, aSh, mlir::ValueRange{aShIdx});
          }
        };
        for (int64_t c = 0; c < kVec; ++c) {
          if (fullSlab) {
            emitALoadStore(aBuilder, c);
          } else {
            mlir::Value kLocal = c == 0
                                     ? aLocalBase
                                     : mlir::Value(aBuilder.create<mlir::arith::AddIOp>(
                                           loc, aLocalBase, kernelspec::spirvIdxConst(aBuilder, loc, c)));
            mlir::Value inTail = aBuilder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ult, kLocal, kernelspec::spirvIdxConst(aBuilder, loc, activeK));
            auto ifTail = aBuilder.create<mlir::scf::IfOp>(loc, inTail, /*withElseRegion=*/false);
            mlir::OpBuilder::InsertionGuard gTail(aBuilder);
            aBuilder.setInsertionPoint(ifTail.thenBlock()->getTerminator());
            emitALoadStore(aBuilder, c);
          }
        }
      };
      if (allLanesLoadA) {
        emitABody(builder);
      } else {
        auto ifA = builder.create<mlir::scf::IfOp>(loc, tidLoadsA, /*withElseRegion=*/false);
        mlir::OpBuilder::InsertionGuard g(builder);
        builder.setInsertionPoint(ifA.thenBlock()->getTerminator());
        emitABody(builder);
      }

      // Cooperative coalesced load of B_sh[0..colsPerWg, 0..activeK):
      // rowSteps row iterations, each lane loading kVec contiguous K elements per row.
      const mlir::Value bLoadPtr = builder.create<mlir::arith::AddIOp>(loc, bLaneBase, kBase);
      const int64_t bShRowStride = useVec4Shmem ? bShStrideVec : bShStride;
      if (fullSlab && nExact) {
        int64_t rowUnroll = std::min<int64_t>(rowSteps, (kVec >= 4) ? 4 : 8);
        while (rowUnroll > 1 && (rowSteps % rowUnroll) != 0) --rowUnroll;
        auto emitUnrolledRows = [&](mlir::OpBuilder& rBuilder, mlir::Value step) {
          mlir::Value baseRowDelta =
              rowsPerStep == 1 ? step
                               : mlir::Value(rBuilder.create<mlir::arith::MulIOp>(
                                     loc, step, kernelspec::spirvIdxConst(rBuilder, loc, rowsPerStep)));
          mlir::Value baseAddr = rBuilder.create<mlir::arith::AddIOp>(
              loc, bLoadPtr,
              rBuilder.create<mlir::arith::MulIOp>(loc, baseRowDelta, kernelspec::spirvIdxConst(rBuilder, loc, bStrideN)));
          mlir::Value baseShIdx = rBuilder.create<mlir::arith::AddIOp>(
              loc, bShLaneBase,
              rBuilder.create<mlir::arith::MulIOp>(loc, baseRowDelta, kernelspec::spirvIdxConst(rBuilder, loc, bShRowStride)));
          llvm::SmallVector<mlir::Value, 32> vals;
          llvm::SmallVector<mlir::Value, 32> shIdxs;
          vals.reserve(static_cast<size_t>(rowUnroll * kVec));
          shIdxs.reserve(static_cast<size_t>(rowUnroll * (useVec4Shmem ? kVec4 : kVec)));
          for (int64_t u = 0; u < rowUnroll; ++u) {
            const int64_t uRows = u * rowsPerStep;
            mlir::Value rowAddr = u == 0
                                      ? baseAddr
                                      : mlir::Value(rBuilder.create<mlir::arith::AddIOp>(
                                            loc, baseAddr, kernelspec::spirvIdxConst(rBuilder, loc, uRows * bStrideN)));
            mlir::Value rowSh = u == 0
                                    ? baseShIdx
                                    : mlir::Value(rBuilder.create<mlir::arith::AddIOp>(
                                          loc, baseShIdx, kernelspec::spirvIdxConst(rBuilder, loc, uRows * bShRowStride)));
            for (int64_t c = 0; c < kVec; ++c) {
              mlir::Value addr = c == 0
                                     ? rowAddr
                                     : mlir::Value(rBuilder.create<mlir::arith::AddIOp>(
                                           loc, rowAddr, kernelspec::spirvIdxConst(rBuilder, loc, c)));
              vals.push_back(rBuilder.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{addr}));
              if (!useVec4Shmem) {
                mlir::Value shIdx = c == 0
                                        ? rowSh
                                        : mlir::Value(rBuilder.create<mlir::arith::AddIOp>(
                                              loc, rowSh, kernelspec::spirvIdxConst(rBuilder, loc, c)));
                shIdxs.push_back(shIdx);
              }
            }
            if (useVec4Shmem) {
              for (int64_t v = 0; v < kVec4; ++v) {
                mlir::Value shIdx = v == 0
                                        ? rowSh
                                        : mlir::Value(rBuilder.create<mlir::arith::AddIOp>(
                                              loc, rowSh, kernelspec::spirvIdxConst(rBuilder, loc, v)));
                shIdxs.push_back(shIdx);
              }
            }
          }
          if (useVec4Shmem) {
            for (size_t vIdx = 0; vIdx < shIdxs.size(); ++vIdx) {
              const size_t base = vIdx * 4;
              mlir::Value vecVal = rBuilder.create<mlir::vector::FromElementsOp>(
                  loc, bShElemTy,
                  mlir::ValueRange{vals[base], vals[base + 1], vals[base + 2], vals[base + 3]});
              rBuilder.create<mlir::memref::StoreOp>(loc, vecVal, bSh, mlir::ValueRange{shIdxs[vIdx]});
            }
          } else {
            for (size_t idx = 0; idx < vals.size(); ++idx) {
              rBuilder.create<mlir::memref::StoreOp>(loc, vals[idx], bSh, mlir::ValueRange{shIdxs[idx]});
            }
          }
        };
        if (rowSteps == rowUnroll) {
          emitUnrolledRows(builder, kernelspec::spirvIdxConst(builder, loc, 0));
        } else {
          auto stepLoop = builder.create<mlir::scf::ForOp>(
              loc, kernelspec::spirvIdxConst(builder, loc, 0), kernelspec::spirvIdxConst(builder, loc, rowSteps),
              kernelspec::spirvIdxConst(builder, loc, rowUnroll));
          mlir::OpBuilder::InsertionGuard g(builder);
          builder.setInsertionPoint(stepLoop.getBody()->getTerminator());
          emitUnrolledRows(builder, stepLoop.getInductionVar());
        }
      } else {
        auto stepLoop = builder.create<mlir::scf::ForOp>(
            loc, kernelspec::spirvIdxConst(builder, loc, 0), kernelspec::spirvIdxConst(builder, loc, rowSteps),
            kernelspec::spirvIdxConst(builder, loc, 1));
        mlir::OpBuilder::InsertionGuard gLoop(builder);
        builder.setInsertionPoint(stepLoop.getBody()->getTerminator());
        mlir::Value step = stepLoop.getInductionVar();
        mlir::Value rowDelta =
            rowsPerStep == 1 ? step
                             : mlir::Value(builder.create<mlir::arith::MulIOp>(
                                   loc, step, kernelspec::spirvIdxConst(builder, loc, rowsPerStep)));
        mlir::Value rowAddr = builder.create<mlir::arith::AddIOp>(
            loc, bLoadPtr,
            builder.create<mlir::arith::MulIOp>(loc, rowDelta, kernelspec::spirvIdxConst(builder, loc, bStrideN)));
        mlir::Value rowSh = builder.create<mlir::arith::AddIOp>(
            loc, bShLaneBase,
            builder.create<mlir::arith::MulIOp>(loc, rowDelta, kernelspec::spirvIdxConst(builder, loc, bShRowStride)));
        auto emitKCols = [&](mlir::OpBuilder& inner) {
          if (useVec4Shmem) {
            llvm::SmallVector<mlir::Value, 8> bVals;
            bVals.reserve(static_cast<size_t>(kVec));
            for (int64_t c = 0; c < kVec; ++c) {
              mlir::Value addr = c == 0
                                     ? rowAddr
                                     : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                           loc, rowAddr, kernelspec::spirvIdxConst(inner, loc, c)));
              if (fullSlab) {
                bVals.push_back(inner.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{addr}));
              } else {
                mlir::Value kOff = c == 0
                                       ? kLaneOff
                                       : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                             loc, kLaneOff, kernelspec::spirvIdxConst(inner, loc, c)));
                mlir::Value kOk = inner.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::ult, kOff, kernelspec::spirvIdxConst(inner, loc, activeK));
                auto ifK = inner.create<mlir::scf::IfOp>(loc, mlir::TypeRange{bElemTy}, kOk,
                                                         /*withElseRegion=*/true);
                {
                  mlir::OpBuilder::InsertionGuard gK(inner);
                  inner.setInsertionPointToStart(ifK.thenBlock());
                  inner.create<mlir::scf::YieldOp>(
                      loc, mlir::Value(inner.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{addr})));
                  inner.setInsertionPointToStart(ifK.elseBlock());
                  inner.create<mlir::scf::YieldOp>(loc, zeroB);
                }
                bVals.push_back(ifK.getResult(0));
              }
            }
            for (int64_t v = 0; v < kVec4; ++v) {
              mlir::Value vecVal = inner.create<mlir::vector::FromElementsOp>(
                  loc, bShElemTy,
                  mlir::ValueRange{bVals[static_cast<size_t>(4 * v)], bVals[static_cast<size_t>(4 * v + 1)],
                                   bVals[static_cast<size_t>(4 * v + 2)], bVals[static_cast<size_t>(4 * v + 3)]});
              mlir::Value shIdx = v == 0
                                      ? rowSh
                                      : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                            loc, rowSh, kernelspec::spirvIdxConst(inner, loc, v)));
              inner.create<mlir::memref::StoreOp>(loc, vecVal, bSh, mlir::ValueRange{shIdx});
            }
            return;
          }
          for (int64_t c = 0; c < kVec; ++c) {
            mlir::Value addr = c == 0
                                   ? rowAddr
                                   : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                         loc, rowAddr, kernelspec::spirvIdxConst(inner, loc, c)));
            mlir::Value shIdx = c == 0
                                    ? rowSh
                                    : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                          loc, rowSh, kernelspec::spirvIdxConst(inner, loc, c)));
            if (fullSlab) {
              mlir::Value v = inner.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{addr});
              inner.create<mlir::memref::StoreOp>(loc, v, bSh, mlir::ValueRange{shIdx});
            } else {
              mlir::Value kOff = c == 0
                                     ? kLaneOff
                                     : mlir::Value(inner.create<mlir::arith::AddIOp>(
                                           loc, kLaneOff, kernelspec::spirvIdxConst(inner, loc, c)));
              mlir::Value kOk = inner.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::ult, kOff, kernelspec::spirvIdxConst(inner, loc, activeK));
              auto ifK = inner.create<mlir::scf::IfOp>(loc, kOk, /*withElseRegion=*/false);
              mlir::OpBuilder::InsertionGuard gK(inner);
              inner.setInsertionPoint(ifK.thenBlock()->getTerminator());
              mlir::Value v = inner.create<mlir::memref::LoadOp>(loc, bMem, mlir::ValueRange{addr});
              inner.create<mlir::memref::StoreOp>(loc, v, bSh, mlir::ValueRange{shIdx});
            }
          }
        };
        if (nExact) {
          emitKCols(builder);
        } else {
          mlir::Value rowIdx = builder.create<mlir::arith::AddIOp>(
              loc, nBase, builder.create<mlir::arith::AddIOp>(loc, rowInStep, rowDelta));
          mlir::Value rOk = builder.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::ult, rowIdx, kernelspec::spirvIdxConst(builder, loc, a.n));
          auto ifR = builder.create<mlir::scf::IfOp>(loc, rOk, /*withElseRegion=*/false);
          mlir::OpBuilder::InsertionGuard g2(builder);
          builder.setInsertionPoint(ifR.thenBlock()->getTerminator());
          emitKCols(builder);
        }
      }
    };

    const mlir::Value zeroAcc = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, 0.0));
    llvm::SmallVector<mlir::Value, 8> accs(static_cast<size_t>(numAccs), zeroAcc);
    const int64_t kFull = (a.k / tileK) * tileK;
    const int64_t kTail = a.k - kFull;

    if (kFull > 0) {
      auto kLoop = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), idxConst(kFull), idxConst(tileK), mlir::ValueRange(accs));
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(kLoop.getBody());
        const mlir::Value kBase = kLoop.getInductionVar();
        llvm::SmallVector<mlir::Value, 8> loopAccs;
        loopAccs.reserve(static_cast<size_t>(numAccs));
        for (int64_t m = 0; m < numAccs; ++m) loopAccs.push_back(kLoop.getRegionIterArg(static_cast<unsigned>(m)));
        emitLoadSlab(rewriter, kBase, tileK, /*fullSlab=*/true);
        rewriter.create<mlir::gpu::BarrierOp>(loc);
        auto nextAccs = emitComputeSlab(rewriter, loopAccs, tileK);
        rewriter.create<mlir::gpu::BarrierOp>(loc);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange(nextAccs));
      }
      for (int64_t m = 0; m < numAccs; ++m) accs[static_cast<size_t>(m)] = kLoop.getResult(static_cast<unsigned>(m));
    }

    if (kTail > 0) {
      emitLoadSlab(rewriter, idxConst(kFull), kTail, /*fullSlab=*/false);
      rewriter.create<mlir::gpu::BarrierOp>(loc);
      accs = emitComputeSlab(rewriter, accs, kTail);
    }

    auto emitStore = [&](mlir::OpBuilder& builder) {
      if (mParallel) {
        mlir::Value dstAddr = (cStrideM == 0)
                                  ? cElemAddr
                                  : mlir::Value(builder.create<mlir::arith::AddIOp>(
                                        loc, cElemAddr,
                                        builder.create<mlir::arith::MulIOp>(
                                            loc, rowMId, kernelspec::spirvIdxConst(builder, loc, cStrideM))));
        builder.create<mlir::memref::StoreOp>(
            loc, convertMatmulOut(builder, accs[0]), cMem, mlir::ValueRange{dstAddr});
      } else {
        for (int64_t m = 0; m < mTile; ++m) {
          mlir::Value dstAddr = (m == 0 || cStrideM == 0)
                                    ? cElemAddr
                                    : mlir::Value(builder.create<mlir::arith::AddIOp>(
                                          loc, cElemAddr, kernelspec::spirvIdxConst(builder, loc, m * cStrideM)));
          builder.create<mlir::memref::StoreOp>(
              loc, convertMatmulOut(builder, accs[static_cast<size_t>(m)]), cMem, mlir::ValueRange{dstAddr});
        }
      }
    };
    if (!laneActive) {
      emitStore(rewriter);
    } else {
      auto ifStore = rewriter.create<mlir::scf::IfOp>(loc, laneActive, /*withElseRegion=*/false);
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifStore.thenBlock());
      emitStore(rewriter);
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
}

/// Thread-local cache avoiding repeated decode + dispatchSlot + dispatchStages across the
/// 8 lowering patterns and all stages 0..S-1 of a multi-stage RowGraph on the same carrier.
/// Keyed by (encoded, emissionOracleStamp()) and replays captured EmissionOracleRecord
/// entries onto any active EmissionOracleTape so ADR-0192 oracle-tape parity is exact.
struct CachedVulkanDecodedDispatch {
  std::string encoded;
  const kernelspec::EmissionOracleTape* tapePtr = nullptr;
  bool hasDynamicOracles = false;
  kernelspec::RowDispatch dispatch;
  std::vector<kernelspec::EmissionOracleRecord> dispatchOracles;
  bool hasStages = false;
  kernelspec::KernelStages stages;
  std::vector<kernelspec::EmissionOracleRecord> stageOracles;
  bool admitChecked = false;
  kernelspec::RouteVerdict admitVerdict;
  std::vector<kernelspec::EmissionOracleRecord> admitOracles;
};

bool hasAnyDynamicOracle(const std::vector<kernelspec::EmissionOracleRecord>& records) {
  for (const kernelspec::EmissionOracleRecord& r : records) {
    if (r.oracle.rfind("op.", 0) != 0) return true;
  }
  return false;
}

void replayOracleRecords(const std::vector<kernelspec::EmissionOracleRecord>& records) {
  if (records.empty()) return;
  if (kernelspec::EmissionOracleTape* tape = kernelspec::boundEmissionOracleTape()) {
    for (const kernelspec::EmissionOracleRecord& r : records) {
      tape->record(r.oracle, r.query, r.answer);
    }
  }
}

CachedVulkanDecodedDispatch* cachedVulkanDecodeAndDispatch(
    const std::string& encoded, bool needStages, std::string& why) {
  constexpr size_t kSlots = 4;
  thread_local std::array<CachedVulkanDecodedDispatch, kSlots> cache;
  thread_local size_t nextSlot = 0;
  const kernelspec::EmissionOracleTape* activeTape = kernelspec::boundEmissionOracleTape();
  for (CachedVulkanDecodedDispatch& entry : cache) {
    if (entry.encoded == encoded &&
        (!entry.hasDynamicOracles || (activeTape != nullptr && entry.tapePtr == activeTape))) {
      replayOracleRecords(entry.dispatchOracles);
      if (needStages) {
        if (!entry.hasStages) {
          kernelspec::EmissionOracleTape stageTape;
          {
            kernelspec::EmissionOracleScope scope(&stageTape);
            entry.stages = kernelspec::dispatchStages(entry.dispatch, vulkanKernelLane().traits);
          }
          entry.stageOracles = stageTape.records();
          if (hasAnyDynamicOracle(entry.stageOracles)) entry.hasDynamicOracles = true;
          entry.hasStages = true;
        }
        replayOracleRecords(entry.stageOracles);
      }
      return &entry;
    }
  }
  kernelspec::SlotDescriptor slot;
  if (!vulkanDecodeSlotDescriptor(encoded, slot, why)) return nullptr;
  CachedVulkanDecodedDispatch& entry = cache[nextSlot % kSlots];
  nextSlot = (nextSlot + 1) % kSlots;
  entry.encoded = encoded;
  entry.tapePtr = activeTape;
  {
    kernelspec::EmissionOracleTape dispatchTape;
    {
      kernelspec::EmissionOracleScope scope(&dispatchTape);
      entry.dispatch = kernelspec::dispatchSlot(slot);
    }
    entry.dispatchOracles = dispatchTape.records();
  }
  entry.hasDynamicOracles = hasAnyDynamicOracle(entry.dispatchOracles);
  entry.hasStages = false;
  entry.stageOracles.clear();
  entry.admitChecked = false;
  entry.admitVerdict = {};
  entry.admitOracles.clear();
  replayOracleRecords(entry.dispatchOracles);
  if (needStages) {
    kernelspec::EmissionOracleTape stageTape;
    {
      kernelspec::EmissionOracleScope scope(&stageTape);
      entry.stages = kernelspec::dispatchStages(entry.dispatch, vulkanKernelLane().traits);
    }
    entry.stageOracles = stageTape.records();
    if (hasAnyDynamicOracle(entry.stageOracles)) entry.hasDynamicOracles = true;
    entry.hasStages = true;
    replayOracleRecords(entry.stageOracles);
  }
  return &entry;
}

/// Pattern wrapper dispatching standalone `matmul` carriers to `emitVulkanCoalescedMatmul`.
class VulkanCoalescedMatmulToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanCoalescedMatmulToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/3) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::MATMUL) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    VulkanCoalescedMatmulPlan plan;
    if (!planVulkanCoalescedMatmul(d, stages, 0, d.slot.device, plan)) return mlir::failure();

    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();
    const kernelspec::MatmulAddressing& a = d.matmulAddressing;
    return emitVulkanCoalescedMatmul(
        op, rewriter, func, d, plan,
        static_cast<unsigned>(a.leftInput), static_cast<unsigned>(a.rightInputs[0]),
        static_cast<unsigned>(numInputs), static_cast<unsigned>(numInputs + numOutputs),
        d.slot.outputs[0]);
  }
};

// ── Wave 40 + Wave 43: General 2D shared-memory tiled S_126 HW-FP32 GEMM (static + dynamic SHAPE_TABLE) ──
mlir::LogicalResult emitVulkanTiledGemm(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, const VulkanTiledGemmPlan& plan,
    unsigned aArgIdx, unsigned bArgIdx, int biasArgIdx, int epExtArgIdx,
    unsigned cArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp,
    const kernelspec::SlotOperand* epExtOp,
    const kernelspec::RuntimeShapeTableLayout* rangeShapeLayout) {
  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& matmulOutOp = d.slot.outputs[0];

  mlir::Value aMem = func.getArgument(aArgIdx);
  mlir::Value bMem = func.getArgument(bArgIdx);
  mlir::Value cMem = func.getArgument(cArgIdx);
  mlir::Value offsetsMem = func.getArgument(offArgIdx);
  mlir::Value shapeTableMem =
      (plan.dynamicShapeTable && plan.shapeTableArgIdx >= 0)
          ? func.getArgument(static_cast<unsigned>(plan.shapeTableArgIdx))
          : mlir::Value();
  mlir::Value biasMem = (plan.hasBias && biasArgIdx >= 0) ? func.getArgument(static_cast<unsigned>(biasArgIdx)) : mlir::Value();
  mlir::Value epExtMem = (plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD && epExtArgIdx >= 0)
                             ? func.getArgument(static_cast<unsigned>(epExtArgIdx))
                             : mlir::Value();

  auto checkFloat1D = [](mlir::Value mem) -> mlir::FloatType {
    auto mt = llvm::dyn_cast<mlir::MemRefType>(mem.getType());
    if (!mt || mt.getRank() != 1) return mlir::FloatType();
    return llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
  };
  const mlir::FloatType aElemTy = checkFloat1D(aMem);
  const mlir::FloatType bElemTy = checkFloat1D(bMem);
  const mlir::FloatType cElemTy = checkFloat1D(cMem);
  auto offMemTy = llvm::dyn_cast<mlir::MemRefType>(offsetsMem.getType());
  if (!aElemTy || !bElemTy || !cElemTy || !offMemTy || offMemTy.getRank() != 1) {
    return mlir::failure();
  }
  if (plan.dynamicShapeTable) {
    if (!shapeTableMem) return mlir::failure();
    auto stTy = llvm::dyn_cast<mlir::MemRefType>(shapeTableMem.getType());
    if (!stTy || stTy.getRank() != 1 || !stTy.getElementType().isInteger(32)) return mlir::failure();
  }
  mlir::FloatType biasElemTy;
  if (plan.hasBias) {
    if (!biasMem) return mlir::failure();
    biasElemTy = checkFloat1D(biasMem);
    if (!biasElemTy) return mlir::failure();
  }
  mlir::FloatType epExtElemTy;
  if (plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD) {
    if (!epExtMem || epExtOp == nullptr) return mlir::failure();
    epExtElemTy = checkFloat1D(epExtMem);
    if (!epExtElemTy) return mlir::failure();
  }

  rewriter.setInsertionPoint(op);
  const mlir::Location loc = op.getLoc();
  const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
  const mlir::FloatType f32Ty = rewriter.getF32Type();
  const mlir::IntegerType i32Ty = rewriter.getI32Type();
  const mlir::Type idxTy = rewriter.getIndexType();
  const mlir::FloatType matmulOutMlirTy =
      matmulOutOp.type == DataType::HALF ? mlir::FloatType(rewriter.getF16Type()) : f32Ty;

  auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
  auto i32Const = [&](int32_t v) -> mlir::Value {
    return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
  };
  auto addIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
    return rewriter.create<mlir::arith::AddIOp>(loc, x, y);
  };
  auto mulIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
    return rewriter.create<mlir::arith::MulIOp>(loc, x, y);
  };
  auto divIdx = [&](mlir::Value x, int64_t dval) -> mlir::Value {
    return dval == 1 ? x : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, x, idxConst(dval)));
  };
  auto remIdx = [&](mlir::Value x, int64_t mval) -> mlir::Value {
    return rewriter.create<mlir::arith::RemUIOp>(loc, x, idxConst(mval));
  };
  auto widenF = [&](mlir::OpBuilder& b, mlir::Value v, mlir::FloatType ty) -> mlir::Value {
    return ty == f32Ty ? v : mlir::Value(b.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
  };

  const int64_t blockSize = plan.blockSize;
  const int64_t threadM = plan.threadM;
  const int64_t threadN = plan.threadN;
  const int64_t regM = plan.regM;
  const int64_t regN = plan.regN;
  const int64_t tileM = plan.tileM;
  const int64_t tileN = plan.tileN;
  const int64_t tileK = plan.tileK;
  const int64_t padK = tileK + 1;
  const int64_t padN = tileN + 1;
  const int64_t mTiles = (a.m + tileM - 1) / tileM;
  const int64_t nTiles = (a.n + tileN - 1) / tileN;
  const bool serialFma = d.matmul.kind == kernelspec::MatmulProgramKind::SERIAL_FMA;
  const bool dyn = plan.dynamicShapeTable;

  mlir::Value launchGridX = idxConst(plan.gridX);
  if (dyn) {
    const mlir::Value rawGrid =
        rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(0)});
    launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
  }
  mlir::gpu::LaunchOp launch =
      kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, blockSize);
  mlir::Block& body = launch.getBody().front();
  rewriter.setInsertionPointToStart(&body);

  const mlir::Value shA = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, tileM * padK);
  const mlir::Value shB = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, tileK * padN);
  const mlir::Value shSafe = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, i32Ty, 1);

  const mlir::Value tid = launch.getThreadIds().x;
  const mlir::Value ty = divIdx(tid, threadN);
  const mlir::Value tx = remIdx(tid, threadN);
  const mlir::Value c0 = idxConst(0);
  const mlir::Value c1 = idxConst(1);
  const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
  const mlir::Value zeroF32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, 0.0f));

  mlir::Value mVal = idxConst(a.m);
  mlir::Value nVal = idxConst(a.n);
  mlir::Value kVal = idxConst(a.k);
  mlir::Value aStrideMVal = idxConst(plan.aStrideM);
  mlir::Value aStrideKVal = idxConst(plan.aStrideK);
  mlir::Value bStrideKVal = idxConst(plan.bStrideK);
  mlir::Value bStrideNVal = idxConst(plan.bStrideN);
  mlir::Value cStrideMVal = idxConst(plan.cStrideM);
  mlir::Value cStrideNVal = idxConst(plan.cStrideN);
  mlir::Value biasStrideNVal = idxConst(plan.biasStrideN);
  mlir::Value epExtStrideMVal = idxConst(plan.epExtStrideM);
  mlir::Value epExtStrideNVal = idxConst(plan.epExtStrideN);
  mlir::Value nTilesVal = idxConst(nTiles);
  mlir::Value totalTilesVal = idxConst(mTiles * nTiles);

  if (dyn) {
    const kernelspec::RuntimeShapeTableLayout layout =
        rangeShapeLayout != nullptr
            ? *rangeShapeLayout
            : kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();
    auto loadExtIdx = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      auto ld = rewriter.create<mlir::memref::LoadOp>(
          loc, shapeTableMem, mlir::ValueRange{idxConst(layout.extentWord(ref, axis))});
      if (extRangeAttr) ld->setAttr(kernelspec::kSpirvIndexRangeAttribute, extRangeAttr);
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ld.getResult());
    };
    auto loadStrIdx = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
          loc, shapeTableMem, mlir::ValueRange{idxConst(layout.strideWord(ref, axis))});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };
    const kernelspec::ShapeTableOperandRef aRef{kernelspec::ShapeTableOperandKind::INPUT, static_cast<int>(aArgIdx)};
    const kernelspec::ShapeTableOperandRef bRef{kernelspec::ShapeTableOperandKind::INPUT, static_cast<int>(bArgIdx)};
    const kernelspec::ShapeTableOperandRef cRef{kernelspec::ShapeTableOperandKind::OUTPUT, 0};
    mVal = loadExtIdx(cRef, plan.cM);
    nVal = loadExtIdx(cRef, plan.cN);
    kVal = loadExtIdx(aRef, plan.aK);
    aStrideMVal = loadStrIdx(aRef, plan.aM);
    aStrideKVal = loadStrIdx(aRef, plan.aK);
    bStrideKVal = loadStrIdx(bRef, plan.bK);
    bStrideNVal = loadStrIdx(bRef, plan.bN);
    cStrideMVal = loadStrIdx(cRef, plan.cM);
    cStrideNVal = loadStrIdx(cRef, plan.cN);
    if (plan.hasBias) {
      const kernelspec::ShapeTableOperandRef biasRef{kernelspec::ShapeTableOperandKind::INPUT, biasArgIdx};
      biasStrideNVal = loadStrIdx(biasRef, 0);
    }
    if (plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD && epExtOp != nullptr) {
      const kernelspec::ShapeTableOperandRef epRef{kernelspec::ShapeTableOperandKind::INPUT, epExtArgIdx};
      const size_t extRank = epExtOp->shape.size();
      epExtStrideMVal = (plan.epExtBroadcastM || extRank < 2) ? c0 : loadStrIdx(epRef, plan.cM);
      epExtStrideNVal =
          (plan.epExtBroadcastN || extRank == 0) ? c0 : loadStrIdx(epRef, extRank == 1 ? 0 : plan.cN);
    }
    const mlir::Value mTilesVal =
        rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(mVal, idxConst(tileM - 1)), idxConst(tileM));
    nTilesVal =
        rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(nVal, idxConst(tileN - 1)), idxConst(tileN));
    totalTilesVal = mulIdx(mTilesVal, nTilesVal);
  }

  auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
    mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
    return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
  };
  const mlir::Value aBaseOff = loadArgOffset(aArgIdx);
  const mlir::Value bBaseOff = loadArgOffset(bArgIdx);
  const mlir::Value cBaseOff = loadArgOffset(cArgIdx);
  mlir::Value biasBase;
  if (plan.hasBias) {
    biasBase = loadArgOffset(biasArgIdx);
  }
  mlir::Value epExtBaseOff;
  if (plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD) {
    epExtBaseOff = loadArgOffset(epExtArgIdx);
  }

  mlir::scf::ForOp dynGroupLoop;
  mlir::Value group = launch.getBlockIds().x;
  if (dyn) {
    dynGroupLoop =
        rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTilesVal, launch.getGridSize().x);
    rewriter.setInsertionPointToStart(dynGroupLoop.getBody());
    group = dynGroupLoop.getInductionVar();
  }

  const mlir::Value nTile = dyn ? mlir::Value(rewriter.create<mlir::arith::RemUIOp>(loc, group, nTilesVal))
                                : remIdx(group, nTiles);
  const mlir::Value tmpGroup = dyn ? mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, group, nTilesVal))
                                   : divIdx(group, nTiles);
  const mlir::Value mTileIdx = dyn ? tmpGroup : remIdx(tmpGroup, mTiles);
  const mlir::Value batchIdx = (!dyn && a.batch > 1) ? divIdx(tmpGroup, mTiles) : c0;
  const mlir::Value mBase = mulIdx(mTileIdx, idxConst(tileM));
  const mlir::Value nBase = mulIdx(nTile, idxConst(tileN));

  auto batchDimOffset = [&](const std::vector<kernelspec::MatmulDim>& dims,
                            const std::vector<LongType>& strides) -> mlir::Value {
    mlir::Value acc = c0;
    for (size_t i = 0; i < dims.size(); ++i) {
      const LongType stride = strides[i];
      if (stride == 0) continue;
      const kernelspec::MatmulDim& dim = dims[i];
      mlir::Value coord;
      if (dim.component == kernelspec::MatmulDim::ZERO) {
        if (dim.at == 0) continue;
        coord = idxConst(dim.at);
      } else if (dim.component == kernelspec::MatmulDim::BATCH) {
        if (dim.extent <= 1) continue;
        coord = remIdx(divIdx(batchIdx, dim.divisor), dim.extent);
      } else {
        continue;
      }
      acc = addIdx(acc, stride == 1 ? coord : mulIdx(coord, idxConst(stride)));
    }
    return acc;
  };

  const mlir::Value aBatchBase = dyn ? aBaseOff : addIdx(aBaseOff, batchDimOffset(a.left, leftOp.strides));
  const mlir::Value bBatchBase = dyn ? bBaseOff : addIdx(bBaseOff, batchDimOffset(a.rights[0], rightOp.strides));
  const mlir::Value cBatchBase = dyn ? cBaseOff : addIdx(cBaseOff, batchDimOffset(a.output, storeOutOp.strides));
  mlir::Value epExtBatchBase = epExtBaseOff;
  if (!dyn && plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD) {
    const size_t outRank = a.output.size();
    const size_t extRank = epExtOp->shape.size();
    const size_t rankDiff = outRank - extRank;
    for (size_t i = 0; i < outRank; ++i) {
      if (i < rankDiff) continue;
      const size_t ei = i - rankDiff;
      if (epExtOp->shape[ei] <= 1 || epExtOp->strides[ei] == 0) continue;
      const kernelspec::MatmulDim& dim = a.output[i];
      if (dim.component == kernelspec::MatmulDim::BATCH && dim.extent > 1) {
        mlir::Value coord = remIdx(divIdx(batchIdx, dim.divisor), dim.extent);
        const LongType st = epExtOp->strides[ei];
        epExtBatchBase = addIdx(epExtBatchBase, st == 1 ? coord : mulIdx(coord, idxConst(st)));
      }
    }
  }

  auto scaleByStride = [&](mlir::Value coord, LongType staticStride, mlir::Value dynStrideVal) -> mlir::Value {
    if (!dyn) {
      return staticStride == 1 ? coord : mulIdx(coord, idxConst(staticStride));
    }
    return mulIdx(coord, dynStrideVal);
  };

  // Initialize workgroup-uniform monotonic S_126 safety latch.
  const mlir::Value isTid0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, c0);
  auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
  rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
  rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{c0});
  rewriter.setInsertionPointAfter(initSafeIf);
  rewriter.create<mlir::gpu::BarrierOp>(loc);

  llvm::SmallVector<mlir::Value, 8> rowIdx(regM), rowValid(regM), aRowBase(regM), shARowBase(regM);
  for (int64_t r = 0; r < regM; ++r) {
    const mlir::Value localR = (r == 0) ? ty : addIdx(ty, idxConst(r * threadM));
    rowIdx[static_cast<size_t>(r)] = addIdx(mBase, localR);
    rowValid[static_cast<size_t>(r)] =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, rowIdx[static_cast<size_t>(r)], mVal);
    aRowBase[static_cast<size_t>(r)] =
        addIdx(aBatchBase, scaleByStride(rowIdx[static_cast<size_t>(r)], plan.aStrideM, aStrideMVal));
    shARowBase[static_cast<size_t>(r)] = mulIdx(localR, idxConst(padK));
  }
  llvm::SmallVector<mlir::Value, 8> colIdx(regN), colValid(regN), bColBase(regN), shBColOff(regN);
  for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
    const mlir::Value localC = (cIdx == 0) ? tx : addIdx(tx, idxConst(cIdx * threadN));
    colIdx[static_cast<size_t>(cIdx)] = addIdx(nBase, localC);
    colValid[static_cast<size_t>(cIdx)] =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, colIdx[static_cast<size_t>(cIdx)], nVal);
    bColBase[static_cast<size_t>(cIdx)] =
        addIdx(bBatchBase, scaleByStride(colIdx[static_cast<size_t>(cIdx)], plan.bStrideN, bStrideNVal));
    shBColOff[static_cast<size_t>(cIdx)] = localC;
  }
  const mlir::Value shBStoreRowBase = mulIdx(ty, idxConst(padN));

  const int64_t numAccs = regM * regN;
  llvm::SmallVector<mlir::Value, 16> initAccs(static_cast<size_t>(numAccs), zeroF32);
  llvm::SmallVector<mlir::Type, 16> accTypes(static_cast<size_t>(numAccs), f32Ty);
  const mlir::Value numKTilesVal =
      dyn ? mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(kVal, idxConst(tileK - 1)), idxConst(tileK)))
          : idxConst((a.k + tileK - 1) / tileK);

  auto kTileLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, numKTilesVal, c1, initAccs);
  rewriter.setInsertionPointToStart(kTileLoop.getBody());
  {
    const mlir::Value kBase = mulIdx(kTileLoop.getInductionVar(), idxConst(tileK));
    mlir::Value localSafe = trueI1;

    // Cooperative load of shA[tileM][padK] (tx in [0, tileK)).
    const mlir::Value aKCoord = addIdx(kBase, tx);
    const mlir::Value aKOk = rewriter.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::ult, aKCoord, kVal);
    const mlir::Value aKTerm = scaleByStride(aKCoord, plan.aStrideK, aStrideKVal);
    for (int64_t r = 0; r < regM; ++r) {
      const mlir::Value loadOk = rewriter.create<mlir::arith::AndIOp>(loc, rowValid[static_cast<size_t>(r)], aKOk);
      auto aIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, loadOk, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&aIf.getThenRegion().front());
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
          loc, aMem, mlir::ValueRange{addIdx(aRowBase[static_cast<size_t>(r)], aKTerm)});
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{widenF(rewriter, raw, aElemTy)});
      rewriter.setInsertionPointToStart(&aIf.getElseRegion().front());
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
      rewriter.setInsertionPointAfter(aIf);
      const mlir::Value loadedA = aIf.getResult(0);
      localSafe = rewriter.create<mlir::arith::AndIOp>(loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, loadedA, 76u));
      rewriter.create<mlir::memref::StoreOp>(
          loc, loadedA, shA, mlir::ValueRange{addIdx(shARowBase[static_cast<size_t>(r)], tx)});
    }

    // Cooperative load of shB[tileK][padN] (ty in [0, tileK), coalesced along tx/N when bStrideN == 1).
    const mlir::Value bKCoord = addIdx(kBase, ty);
    const mlir::Value bKOk = rewriter.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::ult, bKCoord, kVal);
    const mlir::Value bKTerm = scaleByStride(bKCoord, plan.bStrideK, bStrideKVal);
    for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
      const mlir::Value loadOk = rewriter.create<mlir::arith::AndIOp>(loc, colValid[static_cast<size_t>(cIdx)], bKOk);
      auto bIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, loadOk, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&bIf.getThenRegion().front());
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
          loc, bMem, mlir::ValueRange{addIdx(bColBase[static_cast<size_t>(cIdx)], bKTerm)});
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{widenF(rewriter, raw, bElemTy)});
      rewriter.setInsertionPointToStart(&bIf.getElseRegion().front());
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
      rewriter.setInsertionPointAfter(bIf);
      const mlir::Value loadedB = bIf.getResult(0);
      localSafe = rewriter.create<mlir::arith::AndIOp>(loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, loadedB, 76u));
      rewriter.create<mlir::memref::StoreOp>(
          loc, loadedB, shB, mlir::ValueRange{addIdx(shBStoreRowBase, shBColOff[static_cast<size_t>(cIdx)])});
    }

    const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
    auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
    rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{c0});
    rewriter.setInsertionPointAfter(unsafeIf);

    rewriter.create<mlir::gpu::BarrierOp>(loc);

    const mlir::Value remK = rewriter.create<mlir::arith::SubIOp>(loc, kVal, kBase);
    const mlir::Value isFullTile = rewriter.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::uge, remK, idxConst(tileK));
    const mlir::Value kLim = rewriter.create<mlir::arith::SelectOp>(loc, isFullTile, idxConst(tileK), remK);
    const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::ne,
        rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{c0}), i32Const(0));

    auto emitKStep = [&](mlir::Value kVal, llvm::SmallVector<mlir::Value, 16>& curAccs, bool fast) {
      const mlir::Value shBRowBase = mulIdx(kVal, idxConst(padN));
      llvm::SmallVector<mlir::Value, 4> av(regM), bv(regN);
      for (int64_t r = 0; r < regM; ++r) {
        av[static_cast<size_t>(r)] = rewriter.create<mlir::memref::LoadOp>(
            loc, shA, mlir::ValueRange{addIdx(shARowBase[static_cast<size_t>(r)], kVal)});
      }
      for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
        bv[static_cast<size_t>(cIdx)] = rewriter.create<mlir::memref::LoadOp>(
            loc, shB, mlir::ValueRange{addIdx(shBRowBase, shBColOff[static_cast<size_t>(cIdx)])});
      }
      for (int64_t r = 0; r < regM; ++r) {
        for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
          const size_t idx = static_cast<size_t>(r * regN + cIdx);
          if (serialFma) {
            curAccs[idx] = tagSubnormalFree(
                rewriter,
                rewriter.create<mlir::math::FmaOp>(exactLoc, av[static_cast<size_t>(r)], bv[static_cast<size_t>(cIdx)], curAccs[idx]),
                fast);
          } else {
            const mlir::Value prod = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, av[static_cast<size_t>(r)], bv[static_cast<size_t>(cIdx)]),
                fast);
            curAccs[idx] = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, curAccs[idx], prod), fast);
          }
        }
      }
    };

    auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, tileSafe, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
    {
      auto fullIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, isFullTile, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&fullIf.getThenRegion().front());
      {
        auto kLoop2 = rewriter.create<mlir::scf::ForOp>(
            loc, c0, idxConst(tileK), idxConst(2), kTileLoop.getRegionIterArgs());
        rewriter.setInsertionPointToStart(kLoop2.getBody());
        llvm::SmallVector<mlir::Value, 16> cur(kLoop2.getRegionIterArgs().begin(), kLoop2.getRegionIterArgs().end());
        const mlir::Value k0 = kLoop2.getInductionVar();
        emitKStep(k0, cur, /*fast=*/true);
        emitKStep(addIdx(k0, c1), cur, /*fast=*/true);
        rewriter.create<mlir::scf::YieldOp>(loc, cur);
        rewriter.setInsertionPointAfter(kLoop2);
        rewriter.create<mlir::scf::YieldOp>(loc, kLoop2.getResults());
      }
      rewriter.setInsertionPointToStart(&fullIf.getElseRegion().front());
      {
        auto kLoopTail = rewriter.create<mlir::scf::ForOp>(
            loc, c0, kLim, c1, kTileLoop.getRegionIterArgs());
        rewriter.setInsertionPointToStart(kLoopTail.getBody());
        llvm::SmallVector<mlir::Value, 16> cur(kLoopTail.getRegionIterArgs().begin(), kLoopTail.getRegionIterArgs().end());
        emitKStep(kLoopTail.getInductionVar(), cur, /*fast=*/true);
        rewriter.create<mlir::scf::YieldOp>(loc, cur);
        rewriter.setInsertionPointAfter(kLoopTail);
        rewriter.create<mlir::scf::YieldOp>(loc, kLoopTail.getResults());
      }
      rewriter.setInsertionPointAfter(fullIf);
      rewriter.create<mlir::scf::YieldOp>(loc, fullIf.getResults());
    }
    rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
    {
      auto kLoopSlow = rewriter.create<mlir::scf::ForOp>(
          loc, c0, kLim, c1, kTileLoop.getRegionIterArgs());
      rewriter.setInsertionPointToStart(kLoopSlow.getBody());
      llvm::SmallVector<mlir::Value, 16> cur(kLoopSlow.getRegionIterArgs().begin(), kLoopSlow.getRegionIterArgs().end());
      emitKStep(kLoopSlow.getInductionVar(), cur, /*fast=*/false);
      rewriter.create<mlir::scf::YieldOp>(loc, cur);
      rewriter.setInsertionPointAfter(kLoopSlow);
      rewriter.create<mlir::scf::YieldOp>(loc, kLoopSlow.getResults());
    }
    rewriter.setInsertionPointAfter(safeIf);

    rewriter.create<mlir::gpu::BarrierOp>(loc);
    rewriter.create<mlir::scf::YieldOp>(loc, safeIf.getResults());
  }
  rewriter.setInsertionPointAfter(kTileLoop);

  // Load 1D bias values once per output column (reused across all regM rows).
  llvm::SmallVector<mlir::Value, 4> biasVals(regN);
  if (plan.hasBias) {
    for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
      auto bIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, colValid[static_cast<size_t>(cIdx)],
                                                  /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&bIf.getThenRegion().front());
      const mlir::Value bOff = addIdx(
          biasBase, scaleByStride(colIdx[static_cast<size_t>(cIdx)], plan.biasStrideN, biasStrideNVal));
      mlir::Value bv = widenF(rewriter, rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bOff}), biasElemTy);
      if (matmulOutOp.type == DataType::HALF) {
        bv = kernelspec::roundToStoragePrecision(rewriter, loc, bv, matmulOutMlirTy);
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{bv});
      rewriter.setInsertionPointToStart(&bIf.getElseRegion().front());
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
      rewriter.setInsertionPointAfter(bIf);
      biasVals[static_cast<size_t>(cIdx)] = bIf.getResult(0);
    }
  }

  auto emitGuardedAdd = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
    const mlir::Value safe = rewriter.create<mlir::arith::AndIOp>(
        loc, emitIsSafeF32(rewriter, loc, lhs, 25u), emitIsSafeF32(rewriter, loc, rhs, 25u));
    auto addIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, safe, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&addIf.getThenRegion().front());
    rewriter.create<mlir::scf::YieldOp>(
        loc, mlir::ValueRange{tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs), true)});
    rewriter.setInsertionPointToStart(&addIf.getElseRegion().front());
    rewriter.create<mlir::scf::YieldOp>(
        loc, mlir::ValueRange{rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs)});
    rewriter.setInsertionPointAfter(addIf);
    return addIf.getResult(0);
  };

  for (int64_t r = 0; r < regM; ++r) {
    auto rowIf = rewriter.create<mlir::scf::IfOp>(loc, rowValid[static_cast<size_t>(r)], /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&rowIf.getThenRegion().front());
    const mlir::Value cRowBase =
        addIdx(cBatchBase, scaleByStride(rowIdx[static_cast<size_t>(r)], plan.cStrideM, cStrideMVal));
    mlir::Value epExtRowBase;
    if (plan.epilogueKind == VulkanTiledGemmEpilogueKind::ADD) {
      const bool zeroM = dyn ? plan.epExtBroadcastM : (plan.epExtStrideM == 0);
      epExtRowBase = zeroM ? epExtBatchBase
                           : addIdx(epExtBatchBase,
                                    scaleByStride(rowIdx[static_cast<size_t>(r)], plan.epExtStrideM, epExtStrideMVal));
    }
    for (int64_t cIdx = 0; cIdx < regN; ++cIdx) {
      auto colIf = rewriter.create<mlir::scf::IfOp>(loc, colValid[static_cast<size_t>(cIdx)], /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(&colIf.getThenRegion().front());
      mlir::Value val = kTileLoop.getResult(static_cast<unsigned>(r * regN + cIdx));
      if (plan.hasBias) {
        if (matmulOutOp.type == DataType::HALF) {
          val = kernelspec::roundToStoragePrecision(rewriter, loc, val, matmulOutMlirTy);
        }
        val = emitGuardedAdd(val, biasVals[static_cast<size_t>(cIdx)]);
      }
      if (matmulOutOp.type == DataType::HALF) {
        val = kernelspec::roundToStoragePrecision(rewriter, loc, val, matmulOutMlirTy);
      }
      switch (plan.epilogueKind) {
        case VulkanTiledGemmEpilogueKind::NONE:
        case VulkanTiledGemmEpilogueKind::CAST:
          break;
        case VulkanTiledGemmEpilogueKind::ADD: {
          const bool zeroN = dyn ? plan.epExtBroadcastN : (plan.epExtStrideN == 0);
          const mlir::Value extOff =
              zeroN ? epExtRowBase
                    : addIdx(epExtRowBase,
                             scaleByStride(colIdx[static_cast<size_t>(cIdx)], plan.epExtStrideN, epExtStrideNVal));
          const mlir::Value extVal = widenF(
              rewriter, rewriter.create<mlir::memref::LoadOp>(loc, epExtMem, mlir::ValueRange{extOff}), epExtElemTy);
          val = emitGuardedAdd(val, extVal);
          break;
        }
        case VulkanTiledGemmEpilogueKind::PRECISE_GELU:
          val = emitPreciseGeluF32Fast(rewriter, loc, val);
          break;
        case VulkanTiledGemmEpilogueKind::SIGMOID:
          val = emitSigmoidF32Fast(rewriter, loc, val, /*clamp88=*/false, d.slot.device.fp64);
          break;
        case VulkanTiledGemmEpilogueKind::TANH:
          val = emitTanhF32Fast(rewriter, loc, val);
          break;
      }
      const mlir::Value outVal = (storeOutOp.type == DataType::FLOAT32)
                                     ? val
                                     : kernelspec::convertFloat(rewriter, loc, val, cElemTy);
      const mlir::Value cOff =
          addIdx(cRowBase, scaleByStride(colIdx[static_cast<size_t>(cIdx)], plan.cStrideN, cStrideNVal));
      rewriter.create<mlir::memref::StoreOp>(loc, outVal, cMem, mlir::ValueRange{cOff});
      rewriter.setInsertionPointAfter(colIf);
    }
    rewriter.setInsertionPointAfter(rowIf);
  }

  if (dyn) {
    rewriter.create<mlir::gpu::BarrierOp>(loc);
    rewriter.setInsertionPointAfter(dynGroupLoop);
  }

  rewriter.create<mlir::gpu::TerminatorOp>(loc);
  rewriter.eraseOp(op);
  return mlir::success();
}

class VulkanTiledGemmToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanTiledGemmToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::MATMUL) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    VulkanCoalescedMatmulPlan coalescedPlan;
    if (planVulkanCoalescedMatmul(d, stages, 0, d.slot.device, coalescedPlan)) return mlir::failure();
    VulkanTiledGemmPlan plan;
    if (!buildVulkanTiledGemmPlan(d, stages, 0, d.slot.device, plan)) return mlir::failure();

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    const size_t numInputs = kernel.inputs.size();
    const size_t numOutputs = kernel.outputs.size();
    if (numOutputs != 1 || func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();
    const kernelspec::MatmulAddressing& a = d.matmulAddressing;
    return emitVulkanTiledGemm(
        op, rewriter, func, d, plan,
        static_cast<unsigned>(a.leftInput), static_cast<unsigned>(a.rightInputs[0]),
        plan.hasBias ? plan.biasInput : -1, -1,
        static_cast<unsigned>(numInputs), static_cast<unsigned>(numInputs + numOutputs),
        d.slot.outputs[0], nullptr, nullptr);
  }
};

/// Fused single-pass coalesced warp online-softmax attention lowering for Vulkan.
/// Handles:
///   1. Split-K Stage A (`kAttentionSplitKPart`, e.g. SmolDocling `onnx_multi_head_attention:2`):
///      1 warp (32 lanes) per (row, split), early-exiting immediately when `lo >= hi`
///      (skipping empty tail splits beyond `cachePos`), loading `Q` once into registers,
///      doing 100% coalesced 32-lane `K`/`V` reads + `gpu.shuffle xor` butterfly dot +
///      1-`exp` online softmax, and coalesced-storing `[partialMax, partialMass, partialPv]`
///      into scratch 0 with ZERO shared memory and ZERO barriers.
///   2. Split-K Stage B (`kAttentionSplitKCombinePart`, e.g. `onnx_multi_head_attention:3`):
///      1 warp (32 lanes) per row, butterfly-reducing `partialMax` and `partialMass`,
///      skipping zero-weight splits, and coalesced-summing `partialPv` into `out`.
///   3. Single-stage device-block attention (`stage.part == -1`, e.g. Qwen3.5
///      `dot_product_attention_v2:2` with `headDim=256, valueDim=256`):
///      `numWarps = blockSize / 32` warps per row partitioned across `[lo, hi)`, each warp
///      performing single-pass coalesced online softmax in registers, followed by a single
///      workgroup-barrier reduction across warps when `numWarps > 1`.
class VulkanFusedDecodeAttentionToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanFusedDecodeAttentionToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr) return mlir::failure();
    const int64_t stageIdx = stageAttr.getInt();
    if (stageIdx < 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::ATTENTION) return mlir::failure();
    const kernelspec::AttentionContract& c = d.attention;
    if (!c.supported() || c.projected || c.channelFirst ||
        kernelspec::attention_family::attentionKeysSplit(c)) {
      return mlir::failure();
    }
    if (!d.slot.device.subgroups || d.slot.device.subgroupSize != 32) return mlir::failure();

    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::KernelStages& stages = cached->stages;
    if (!stages.ok() || static_cast<size_t>(stageIdx) >= stages.stages.size()) return mlir::failure();
    const kernelspec::KernelStage& stage = stages.stages[static_cast<size_t>(stageIdx)];
    const bool isSplitK = (stage.part == kernelspec::attention_family::kAttentionSplitKPart);
    const bool isSplitKCombine = (stage.part == kernelspec::attention_family::kAttentionSplitKCombinePart);
    const bool isSingleStage = (stage.part == -1);
    if (!isSplitK && !isSplitKCombine && !isSingleStage) return mlir::failure();

    const kernelspec::attention_family::AttentionHostRowOperands operands =
        kernelspec::attention_family::attentionHostRowOperands(d);
    if (!operands.ok()) return mlir::failure();
    if (operands.queryRank != 3 && operands.queryRank != 4) return mlir::failure();
    if (!c.cacheBhsd && operands.keyRank != 3 && operands.keyRank != 4) return mlir::failure();

    const kernelspec::LaneTypes ambientTypes = kernelspec::dispatchLaneTypes(d, stage);
    if (ambientTypes.compute != DataType::FLOAT32) return mlir::failure();

    const LongType D = c.headDim;
    const LongType DV = c.valueDim;
    if (D < 32 || D > 256 || (D % 32) != 0 || DV < 32 || DV > 256 || (DV % 32) != 0) {
      return mlir::failure();
    }

    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    const size_t outArgBase = kernel.inputs.size();
    if (outArgBase < numInputs ||
        operands.query < 0 || static_cast<size_t>(operands.query) >= numInputs ||
        operands.key < 0 || static_cast<size_t>(operands.key) >= numInputs ||
        operands.value < 0 || static_cast<size_t>(operands.value) >= numInputs ||
        operands.output < 0 || static_cast<size_t>(operands.output) >= numOutputs) {
      return mlir::failure();
    }
    if (operands.bias >= 0 && static_cast<size_t>(operands.bias) >= numInputs) return mlir::failure();
    if (c.gguf && (c.cachePosSrc < 0 || static_cast<size_t>(c.cachePosSrc) >= numInputs)) return mlir::failure();

    const kernelspec::SlotOperand& qOp = d.slot.inputs[static_cast<size_t>(operands.query)];
    const kernelspec::SlotOperand& kOp = d.slot.inputs[static_cast<size_t>(operands.key)];
    const kernelspec::SlotOperand& vOp = d.slot.inputs[static_cast<size_t>(operands.value)];
    const kernelspec::SlotOperand& outOp = d.slot.outputs[static_cast<size_t>(operands.output)];
    auto isF16OrF32 = [](DataType dt) { return dt == DataType::HALF || dt == DataType::FLOAT32; };
    if (!isF16OrF32(qOp.type) || qOp.type != kOp.type || kOp.type != vOp.type || vOp.type != outOp.type) {
      return mlir::failure();
    }
    const bool normalizeBeforePv = kernelspec::attentionNormalizeBeforePv(qOp.type);

    auto validContigStrides = [](const std::vector<LongType>& strides, size_t expectedRank) {
      if (strides.size() != expectedRank || expectedRank == 0) return false;
      for (LongType s : strides) if (s < 0) return false;
      return strides.back() == 1;
    };
    if (operands.queryRank < 3 || operands.keyRank < 3) return mlir::failure();
    const size_t kExpectedRank = c.cacheBhsd ? 4u : static_cast<size_t>(operands.keyRank);
    if (!validContigStrides(qOp.strides, static_cast<size_t>(operands.queryRank)) ||
        !validContigStrides(kOp.strides, kExpectedRank) ||
        !validContigStrides(vOp.strides, kExpectedRank) ||
        !validContigStrides(outOp.strides, static_cast<size_t>(operands.queryRank))) {
      return mlir::failure();
    }
    if (operands.bias >= 0) {
      const kernelspec::SlotOperand& biasOp = d.slot.inputs[static_cast<size_t>(operands.bias)];
      if (!isF16OrF32(biasOp.type) || c.biasShape.empty() || c.biasShape.size() > 4 ||
          biasOp.strides.size() != c.biasShape.size()) {
        return mlir::failure();
      }
      for (LongType s : biasOp.strides) if (s < 0) return mlir::failure();
    }

    const VulkanRowSchedule schedule =
        vulkanStageSchedule(stage.rows, stage.lanes, d.slot.device, !stage.rowExtents.empty());
    if (schedule.gridX != stage.rows || schedule.gridX < 1 ||
        schedule.blockSize < 32 || (schedule.blockSize % 32) != 0 || schedule.blockSize > 256) {
      return mlir::failure();
    }
    const int64_t numWarps = schedule.blockSize / 32;

    const int splitK = (isSplitK || isSplitKCombine)
                           ? kernelspec::attention_family::attentionSplitKCount(d, vulkanKernelLane().traits)
                           : 1;
    if (isSplitK) {
      if (splitK <= 1 || schedule.blockSize != 32 || stage.scratch.size() != 1 ||
          func.getNumArguments() != outArgBase + numOutputs + 2) {
        return mlir::failure();
      }
    } else if (isSplitKCombine) {
      if (splitK != 32 || schedule.blockSize != 32 || stage.scratch.size() != 1 ||
          func.getNumArguments() != outArgBase + numOutputs + 2) {
        return mlir::failure();
      }
    } else {
      if (!stage.scratch.empty() || func.getNumArguments() != outArgBase + numOutputs + 1) {
        return mlir::failure();
      }
      if (numWarps > 1) {
        const int64_t shMemCap =
            d.slot.device.sharedMemoryBytes > 8192 ? d.slot.device.sharedMemoryBytes - 1024 : 16000;
        if ((numWarps * (DV + 2)) * 4 > shMemCap) return mlir::failure();
      }
    }

    mlir::Value qMem = func.getArgument(static_cast<unsigned>(operands.query));
    mlir::Value kMem = func.getArgument(static_cast<unsigned>(operands.key));
    mlir::Value vMem = func.getArgument(static_cast<unsigned>(operands.value));
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(outArgBase + operands.output));
    mlir::Value scratchMem = (isSplitK || isSplitKCombine)
                                 ? mlir::Value(func.getArgument(static_cast<unsigned>(outArgBase + numOutputs)))
                                 : mlir::Value{};
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(func.getNumArguments() - 1));
    mlir::Value biasMem = operands.bias >= 0
                              ? mlir::Value(func.getArgument(static_cast<unsigned>(operands.bias)))
                              : mlir::Value{};
    mlir::Value cachePosMem = c.gguf
                                  ? mlir::Value(func.getArgument(static_cast<unsigned>(c.cachePosSrc)))
                                  : mlir::Value{};

    auto check1DMemRef = [](mlir::Value v) -> mlir::MemRefType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      return (mt && mt.getRank() == 1) ? mt : mlir::MemRefType{};
    };
    auto qMemTy = check1DMemRef(qMem);
    auto kMemTy = check1DMemRef(kMem);
    auto vMemTy = check1DMemRef(vMem);
    auto outMemTy = check1DMemRef(outMem);
    auto offMemTy = check1DMemRef(offsetsMem);
    if (!qMemTy || !kMemTy || !vMemTy || !outMemTy || !offMemTy) return mlir::failure();
    const mlir::Type qElemTy = qMemTy.getElementType();
    const mlir::Type outElemTy = outMemTy.getElementType();
    if (!llvm::isa<mlir::FloatType>(qElemTy) || !llvm::isa<mlir::FloatType>(outElemTy)) return mlir::failure();
    if (scratchMem) {
      auto scTy = check1DMemRef(scratchMem);
      if (!scTy || !scTy.getElementType().isF32()) return mlir::failure();
    }
    mlir::Type biasElemTy;
    if (biasMem) {
      auto bmTy = check1DMemRef(biasMem);
      if (!bmTy || !llvm::isa<mlir::FloatType>(bmTy.getElementType())) return mlir::failure();
      biasElemTy = bmTy.getElementType();
    }
    mlir::Type cachePosElemTy;
    if (cachePosMem) {
      auto cpTy = check1DMemRef(cachePosMem);
      if (!cpTy || !(cpTy.getElementType().isInteger(32) || cpTy.getElementType().isInteger(64))) {
        return mlir::failure();
      }
      cachePosElemTy = cpTy.getElementType();
    }

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::IntegerType i64Ty = rewriter.getI64Type();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto i64Const = [&](int64_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantIntOp>(loc, v, 64);
    };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, v));
    };
    auto negInfF32 = [&]() -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getFloatAttr(f32Ty, llvm::APFloat::getInf(f32Ty.getFloatSemantics(), true)));
    };
    auto addIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, x, y);
    };
    auto mulIdx = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, x, y);
    };
    auto divIdx = [&](mlir::Value x, int64_t dval) -> mlir::Value {
      return dval == 1 ? x : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, x, idxConst(dval)));
    };
    auto remIdx = [&](mlir::Value x, int64_t mval) -> mlir::Value {
      return rewriter.create<mlir::arith::RemUIOp>(loc, x, idxConst(mval));
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
    };
    auto widenToF32 = [&](mlir::OpBuilder& b, mlir::Value v, mlir::Type ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(b.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrowFromF32 = [&](mlir::OpBuilder& b, mlir::Value v, mlir::Type ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(b, loc, v, llvm::cast<mlir::FloatType>(ty));
    };
    auto warpReduceSum = [&](mlir::OpBuilder& b, mlir::Value val) -> mlir::Value {
      mlir::Value w32 = b.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
      mlir::Value cur = val;
      for (int32_t s : {16, 8, 4, 2, 1}) {
        mlir::Value sVal = b.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        mlir::Value peer = b.create<mlir::gpu::ShuffleOp>(loc, cur, sVal, w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        cur = b.create<mlir::arith::AddFOp>(loc, cur, peer);
      }
      return cur;
    };
    auto warpReduceMax = [&](mlir::OpBuilder& b, mlir::Value val) -> mlir::Value {
      mlir::Value w32 = b.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
      mlir::Value cur = val;
      for (int32_t s : {16, 8, 4, 2, 1}) {
        mlir::Value sVal = b.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        mlir::Value peer = b.create<mlir::gpu::ShuffleOp>(loc, cur, sVal, w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        mlir::Value gt = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, peer, cur);
        cur = b.create<mlir::arith::SelectOp>(loc, gt, peer, cur);
      }
      return cur;
    };

    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(schedule.gridX), schedule.blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value stageRow = launch.getBlockIds().x;
    const mlir::Value origRow = isSplitK ? divIdx(stageRow, splitK) : stageRow;
    const mlir::Value splitIdx = isSplitK ? remIdx(stageRow, splitK) : idxConst(0);

    // attentionQueryPosition(origRow, c.qHeads, c.kvHeads, c.seqQ):
    // head = origRow % qHeads; batchRow = origRow / qHeads;
    // batch = batchRow / seqQ; row = batchRow % seqQ; kvHead = head / (qHeads / kvHeads).
    const mlir::Value posHead = remIdx(origRow, c.qHeads);
    const mlir::Value batchRow = divIdx(origRow, c.qHeads);
    const mlir::Value posBatch = divIdx(batchRow, c.seqQ);
    const mlir::Value posRow = c.seqQ == 1 ? idxConst(0) : remIdx(batchRow, c.seqQ);
    const mlir::Value posKvHead = divIdx(posHead, c.qHeads / c.kvHeads);

    auto computeBshdBase = [&](int64_t argOrdinal, const std::vector<LongType>& strides, int rank,
                               LongType features, mlir::Value bCoord, mlir::Value rCoord,
                               mlir::Value hCoord) -> mlir::Value {
      mlir::Value addr = loadArgOffset(argOrdinal);
      if (strides[0] != 0) addr = addIdx(addr, strides[0] == 1 ? bCoord : mulIdx(bCoord, idxConst(strides[0])));
      if (strides[1] != 0) addr = addIdx(addr, strides[1] == 1 ? rCoord : mulIdx(rCoord, idxConst(strides[1])));
      if (rank == 4) {
        if (strides[2] != 0) addr = addIdx(addr, strides[2] == 1 ? hCoord : mulIdx(hCoord, idxConst(strides[2])));
      } else {
        if (strides[2] != 0) {
          mlir::Value hFeat = mulIdx(hCoord, idxConst(features));
          addr = addIdx(addr, strides[2] == 1 ? hFeat : mulIdx(hFeat, idxConst(strides[2])));
        }
      }
      return addr;
    };

    const int64_t qRegs = D / 32;
    const int64_t vRegs = DV / 32;
    const mlir::Value zeroF = f32Const(0.0);
    const mlir::Value oneF = f32Const(1.0);
    const mlir::Value negInf = negInfF32();

    // ── Path 1: Split-K Stage B Combine (`kAttentionSplitKCombinePart`) ───────
    if (isSplitKCombine) {
      const LongType stride = DV + 2;
      const LongType rowStride = static_cast<LongType>(splitK) * stride;
      const mlir::Value rowScratchBase = mulIdx(origRow, idxConst(rowStride));
      const mlir::Value outBase =
          computeBshdBase(static_cast<int64_t>(outArgBase + operands.output), outOp.strides,
                          operands.queryRank, DV, posBatch, posRow, posHead);

      const mlir::Value myScratchOff = addIdx(rowScratchBase, mulIdx(tid, idxConst(stride)));
      const mlir::Value pMax = rewriter.create<mlir::memref::LoadOp>(loc, scratchMem, mlir::ValueRange{myScratchOff});
      const mlir::Value pMass = rewriter.create<mlir::memref::LoadOp>(
          loc, scratchMem, mlir::ValueRange{addIdx(myScratchOff, idxConst(1))});

      const mlir::Value gMax = warpReduceMax(rewriter, pMax);
      const mlir::Value pMaxIsNegInf = rewriter.create<mlir::arith::CmpFOp>(
          loc, mlir::arith::CmpFPredicate::OEQ, pMax, negInf);
      const mlir::Value gMaxIsNegInf = rewriter.create<mlir::arith::CmpFOp>(
          loc, mlir::arith::CmpFPredicate::OEQ, gMax, negInf);
      const mlir::Value skipSplit = rewriter.create<mlir::arith::OrIOp>(loc, pMaxIsNegInf, gMaxIsNegInf);
      mlir::Value diffSafe = rewriter.create<mlir::arith::AndIOp>(
          loc, emitIsSafeF32(rewriter, loc, pMax, 25u), emitIsSafeF32(rewriter, loc, gMax, 25u));
      auto ifDiff = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, diffSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard gD(rewriter);
        rewriter.setInsertionPointToStart(ifDiff.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, pMax, gMax), true));
        rewriter.setInsertionPointToStart(ifDiff.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, rewriter.create<mlir::arith::SubFOp>(loc, pMax, gMax).getResult());
      }
      const mlir::Value diff = ifDiff.getResult(0);
      const mlir::Value expDiff = rewriter.create<mlir::math::ExpOp>(loc, diff);
      const mlir::Value w = rewriter.create<mlir::arith::SelectOp>(loc, skipSplit, zeroF, expDiff);

      const mlir::Value wSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, splitK);
      if (!normalizeBeforePv) {
        rewriter.create<mlir::memref::StoreOp>(loc, w, wSh, mlir::ValueRange{tid});
      }
      mlir::Value massMulSafe = rewriter.create<mlir::arith::AndIOp>(
          loc, emitIsSafeF32(rewriter, loc, w, 76u), emitIsSafeF32(rewriter, loc, pMass, 76u));
      auto ifSM = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, massMulSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard gM(rewriter);
        rewriter.setInsertionPointToStart(ifSM.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, w, pMass), true));
        rewriter.setInsertionPointToStart(ifSM.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, rewriter.create<mlir::arith::MulFOp>(loc, w, pMass).getResult());
      }
      const mlir::Value scaledMass = ifSM.getResult(0);
      // Warp-AND S_126 safety of scaledMass across all 32 lanes for hardware warpReduceSum.
      mlir::Value massLaneSafe = emitIsSafeF32(rewriter, loc, scaledMass, 25u);
      const mlir::Value w32Comb = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
      mlir::Value massSafeI32 = rewriter.create<mlir::arith::ExtUIOp>(loc, rewriter.getI32Type(), massLaneSafe);
      for (int32_t off : {16, 8, 4, 2, 1}) {
        mlir::Value offV = rewriter.create<mlir::arith::ConstantIntOp>(loc, off, 32);
        mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
            loc, massSafeI32, offV, w32Comb, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        massSafeI32 = rewriter.create<mlir::arith::AndIOp>(loc, massSafeI32, peer);
      }
      mlir::Value massAllSafe = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ne, massSafeI32, rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32));
      auto ifG = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, massAllSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard gG(rewriter);
        rewriter.setInsertionPointToStart(ifG.thenBlock());
        mlir::Value cur = scaledMass;
        for (int32_t s : {16, 8, 4, 2, 1}) {
          mlir::Value sVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, s, 32);
          mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
              loc, cur, sVal, w32Comb, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
          cur = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, cur, peer), true);
        }
        rewriter.create<mlir::scf::YieldOp>(loc, cur);
        rewriter.setInsertionPointToStart(ifG.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, warpReduceSum(rewriter, scaledMass));
      }
      const mlir::Value gMass = ifG.getResult(0);
      const mlir::Value massPos = rewriter.create<mlir::arith::CmpFOp>(
          loc, mlir::arith::CmpFPredicate::OGT, gMass, zeroF);
      // 1.0 / gMass is subnormal-free when 2^-102 <= gMass < 2^125 (result in [2^-125, 2^102]).
      const mlir::Value gMassBits = rewriter.create<mlir::arith::BitcastOp>(loc, rewriter.getI32Type(), gMass);
      const mlir::Value gMassMag = rewriter.create<mlir::arith::AndIOp>(
          loc, gMassBits, rewriter.create<mlir::arith::ConstantIntOp>(loc, 0x7FFFFFFF, 32));
      const mlir::Value divSafe = rewriter.create<mlir::arith::AndIOp>(
          loc, emitIsSafeF32(rewriter, loc, gMass, 25u),
          rewriter.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::ult, gMassMag,
              rewriter.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(252u << 23), 32)));
      auto ifDiv = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, divSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard gDv(rewriter);
        rewriter.setInsertionPointToStart(ifDiv.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::DivFOp>(loc, oneF, gMass), true));
        rewriter.setInsertionPointToStart(ifDiv.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(
            loc, rewriter.create<mlir::arith::DivFOp>(loc, oneF, gMass).getResult());
      }
      const mlir::Value rawInv = ifDiv.getResult(0);
      const mlir::Value invMass = rewriter.create<mlir::arith::SelectOp>(loc, massPos, rawInv, zeroF);
      if (normalizeBeforePv) {
        mlir::Value wNorm = rewriter.create<mlir::arith::MulFOp>(loc, scaledMass, invMass);
        rewriter.create<mlir::memref::StoreOp>(loc, wNorm, wSh, mlir::ValueRange{tid});
      }
      rewriter.create<mlir::gpu::BarrierOp>(loc);

      llvm::SmallVector<mlir::Value, 8> initAccs(static_cast<size_t>(vRegs), zeroF);
      auto sLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), idxConst(splitK), idxConst(1), initAccs);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(sLoop.getBody());
        mlir::Value s = sLoop.getInductionVar();
        mlir::Value ws = rewriter.create<mlir::memref::LoadOp>(loc, wSh, mlir::ValueRange{s});
        mlir::Value active = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, ws, zeroF);
        llvm::SmallVector<mlir::Type, 8> accTypes(static_cast<size_t>(vRegs), f32Ty);
        auto ifActive = rewriter.create<mlir::scf::IfOp>(loc, accTypes, active, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard gIf(rewriter);
          rewriter.setInsertionPointToStart(&ifActive.getThenRegion().front());
          mlir::Value pvBase = addIdx(addIdx(rowScratchBase, mulIdx(s, idxConst(stride))), idxConst(2));
          llvm::SmallVector<mlir::Value, 8> pvs;
          pvs.reserve(static_cast<size_t>(vRegs));
          mlir::Value combSafe = emitIsSafeF32(rewriter, loc, ws, 76u);
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value feat = j == 0 ? tid : addIdx(tid, idxConst(32 * j));
            mlir::Value pv = rewriter.create<mlir::memref::LoadOp>(
                loc, scratchMem, mlir::ValueRange{addIdx(pvBase, feat)});
            pvs.push_back(pv);
            combSafe = rewriter.create<mlir::arith::AndIOp>(loc, combSafe, emitIsSafeF32(rewriter, loc, pv, 76u));
            combSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, combSafe, emitIsSafeF32(rewriter, loc, sLoop.getRegionIterArg(static_cast<unsigned>(j)), 25u));
          }
          auto ifFastComb = rewriter.create<mlir::scf::IfOp>(loc, accTypes, combSafe, /*withElseRegion=*/true);
          auto emitCombStep = [&](bool fast) {
            llvm::SmallVector<mlir::Value, 8> nextAccs;
            nextAccs.reserve(static_cast<size_t>(vRegs));
            for (int64_t j = 0; j < vRegs; ++j) {
              mlir::Value prod = tagSubnormalFree(
                  rewriter, rewriter.create<mlir::arith::MulFOp>(loc, ws, pvs[static_cast<size_t>(j)]), fast);
              nextAccs.push_back(tagSubnormalFree(
                  rewriter,
                  rewriter.create<mlir::arith::AddFOp>(loc, sLoop.getRegionIterArg(static_cast<unsigned>(j)), prod),
                  fast));
            }
            rewriter.create<mlir::scf::YieldOp>(loc, nextAccs);
          };
          {
            mlir::OpBuilder::InsertionGuard gFc(rewriter);
            rewriter.setInsertionPointToStart(ifFastComb.thenBlock());
            emitCombStep(/*fast=*/true);
            rewriter.setInsertionPointToStart(ifFastComb.elseBlock());
            emitCombStep(/*fast=*/false);
          }
          rewriter.create<mlir::scf::YieldOp>(loc, ifFastComb.getResults());
          rewriter.setInsertionPointToStart(&ifActive.getElseRegion().front());
          llvm::SmallVector<mlir::Value, 8> sameAccs;
          for (int64_t j = 0; j < vRegs; ++j) sameAccs.push_back(sLoop.getRegionIterArg(static_cast<unsigned>(j)));
          rewriter.create<mlir::scf::YieldOp>(loc, sameAccs);
        }
        rewriter.create<mlir::scf::YieldOp>(loc, ifActive.getResults());
      }
      if (normalizeBeforePv) {
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value feat = j == 0 ? tid : addIdx(tid, idxConst(32 * j));
          mlir::Value accVal = sLoop.getResult(static_cast<unsigned>(j));
          mlir::Value outVal = narrowFromF32(rewriter, accVal, outElemTy);
          rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
        }
      } else {
        mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invMass, 76u);
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value feat = j == 0 ? tid : addIdx(tid, idxConst(32 * j));
          mlir::Value accVal = sLoop.getResult(static_cast<unsigned>(j));
          mlir::Value nSafe = rewriter.create<mlir::arith::AndIOp>(loc, invSafe, emitIsSafeF32(rewriter, loc, accVal, 76u));
          auto ifN = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, nSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard gN(rewriter);
            rewriter.setInsertionPointToStart(ifN.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, accVal, invMass), true));
            rewriter.setInsertionPointToStart(ifN.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, rewriter.create<mlir::arith::MulFOp>(loc, accVal, invMass).getResult());
          }
          mlir::Value outVal = narrowFromF32(rewriter, ifN.getResult(0), outElemTy);
          rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
        }
      }
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    // ── Paths 2 & 3: Single-pass online softmax (Split-K Stage A & single-stage) ──
    const mlir::Value laneId = numWarps == 1 ? tid : remIdx(tid, 32);
    const mlir::Value warpId = numWarps == 1 ? idxConst(0) : divIdx(tid, 32);

    // Exact signed i64 key range [kLo, kHi) matching AttentionStageHooks.cpp:477-564.
    auto minI64 = [&](mlir::Value aVal, mlir::Value bVal) -> mlir::Value {
      mlir::Value lt = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, aVal, bVal);
      return rewriter.create<mlir::arith::SelectOp>(loc, lt, aVal, bVal);
    };
    auto maxI64 = [&](mlir::Value aVal, mlir::Value bVal) -> mlir::Value {
      mlir::Value gt = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, aVal, bVal);
      return rewriter.create<mlir::arith::SelectOp>(loc, gt, aVal, bVal);
    };
    const mlir::Value zeroI64 = i64Const(0);
    mlir::Value kMinI64 = zeroI64;
    mlir::Value kMaxI64 = i64Const(c.seqK);
    const mlir::Value posRowI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, posRow);
    if (c.gguf) {
      mlir::Value cpOff = loadArgOffset(c.cachePosSrc);
      mlir::Value cpRaw = rewriter.create<mlir::memref::LoadOp>(loc, cachePosMem, mlir::ValueRange{cpOff});
      mlir::Value posI64 = cachePosElemTy.isInteger(64)
                               ? cpRaw
                               : mlir::Value(rewriter.create<mlir::arith::ExtSIOp>(loc, i64Ty, cpRaw));
      const LongType maxStart = c.cacheMaxSeq - c.curSeq;
      mlir::Value ltZero = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, posI64, zeroI64);
      mlir::Value gtMax =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, posI64, i64Const(maxStart));
      mlir::Value refused = rewriter.create<mlir::arith::OrIOp>(loc, ltZero, gtMax);
      // When curSeq == 0, appendAttentionAuxStages omits the 0-row cache-write stage, so the primary
      // attention stage records a refused window into KernelStatusRecord from thread (0, 0).
      if (c.curSeq == 0 && d.kernelStatusCode != 0 && kernel.statusRecordInput >= 0 && !isSplitKCombine) {
        const mlir::IntegerType i32Ty = rewriter.getI32Type();
        mlir::Value isBlock0 =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, stageRow, idxConst(0));
        mlir::Value isTid0 =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, idxConst(0));
        mlir::Value shouldClaim = rewriter.create<mlir::arith::AndIOp>(
            loc, refused, rewriter.create<mlir::arith::AndIOp>(loc, isBlock0, isTid0));
        auto claimIf = rewriter.create<mlir::scf::IfOp>(loc, shouldClaim, /*withElseRegion=*/false);
        mlir::OpBuilder::InsertionGuard gClaim(rewriter);
        rewriter.setInsertionPointToStart(claimIf.thenBlock());
        mlir::Value statusMem = func.getArgument(static_cast<unsigned>(kernel.statusRecordInput));
        mlir::Value idx0 = idxConst(0);
        mlir::Value claimBit = rewriter.create<mlir::arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(KERNEL_STATUS_CLAIM_BIT));
        mlir::Value okVal =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(KERNEL_STATUS_OK));
        mlir::Value prev = rewriter.create<mlir::memref::AtomicRMWOp>(
            loc, i32Ty, mlir::arith::AtomicRMWKind::ori, claimBit, statusMem, mlir::ValueRange{idx0});
        mlir::Value won = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, prev, okVal);
        auto fillIf = rewriter.create<mlir::scf::IfOp>(loc, won, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(fillIf.thenBlock());
        mlir::Value posLo = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, posI64);
        mlir::Value posHi = rewriter.create<mlir::arith::TruncIOp>(
            loc, i32Ty, rewriter.create<mlir::arith::ShRUIOp>(loc, posI64, i64Const(32)));
        mlir::Value limI64 = i64Const(maxStart);
        mlir::Value limLo = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, limI64);
        mlir::Value limHi = rewriter.create<mlir::arith::TruncIOp>(
            loc, i32Ty, rewriter.create<mlir::arith::ShRUIOp>(loc, limI64, i64Const(32)));
        rewriter.create<mlir::memref::StoreOp>(loc, posLo, statusMem, mlir::ValueRange{idxConst(1)});
        rewriter.create<mlir::memref::StoreOp>(loc, posHi, statusMem, mlir::ValueRange{idxConst(2)});
        rewriter.create<mlir::memref::StoreOp>(loc, limLo, statusMem, mlir::ValueRange{idxConst(3)});
        rewriter.create<mlir::memref::StoreOp>(loc, limHi, statusMem, mlir::ValueRange{idxConst(4)});
        mlir::Value codeVal =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(d.kernelStatusCode));
        rewriter.create<mlir::memref::AtomicRMWOp>(loc, i32Ty, mlir::arith::AtomicRMWKind::ori, codeVal, statusMem,
                                                   mlir::ValueRange{idx0});
      }
      mlir::Value cap = minI64(rewriter.create<mlir::arith::AddIOp>(loc, posI64, i64Const(c.curSeq)),
                               i64Const(c.cacheMaxSeq));
      kMaxI64 = rewriter.create<mlir::arith::SelectOp>(loc, refused, zeroI64, minI64(kMaxI64, cap));
      if (c.causal) {
        mlir::Value qBaseI64 =
            maxI64(rewriter.create<mlir::arith::AddIOp>(loc, posI64, i64Const(c.curSeq - c.seqQ)), zeroI64);
        mlir::Value causalExcl = rewriter.create<mlir::arith::AddIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, qBaseI64, posRowI64), i64Const(1));
        kMaxI64 = minI64(kMaxI64, causalExcl);
      }
    } else {
      const LongType shift = std::max<LongType>(c.seqK - c.seqQ, 0);
      mlir::Value qPosI64 = shift == 0 ? posRowI64
                                       : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, posRowI64, i64Const(shift)));
      if (c.causal) {
        kMaxI64 = minI64(kMaxI64, rewriter.create<mlir::arith::AddIOp>(loc, qPosI64, i64Const(1)));
      }
      if (c.window > 0) {
        const LongType reach = c.window - 1;
        kMinI64 = maxI64(kMinI64, rewriter.create<mlir::arith::SubIOp>(loc, qPosI64, i64Const(reach)));
        if (!c.causal) {
          kMaxI64 = minI64(kMaxI64, rewriter.create<mlir::arith::AddIOp>(loc, qPosI64, i64Const(reach + 1)));
        }
      }
    }
    kMinI64 = maxI64(kMinI64, zeroI64);
    kMaxI64 = maxI64(kMaxI64, kMinI64);
    if (isSplitK) {
      // Dynamic Split-K over the live [kMin, kMax) window (e.g. cachePos rather than
      // full cache capacity seqK): distributes active keys evenly across all splitK
      // workgroups instead of leaving tail splits idle and stalling active splits on
      // 4x longer serial loops. Stage B combines any disjoint partition identically.
      mlir::Value activeLen = rewriter.create<mlir::arith::SubIOp>(loc, kMaxI64, kMinI64);
      mlir::Value dynChunk = rewriter.create<mlir::arith::DivUIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(loc, activeLen, i64Const(splitK - 1)),
          i64Const(splitK));
      mlir::Value splitIdxI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, splitIdx);
      mlir::Value splitStartI64 = rewriter.create<mlir::arith::AddIOp>(
          loc, kMinI64, rewriter.create<mlir::arith::MulIOp>(loc, splitIdxI64, dynChunk));
      mlir::Value splitEndI64 = rewriter.create<mlir::arith::AddIOp>(loc, splitStartI64, dynChunk);
      kMinI64 = splitStartI64;
      kMaxI64 = minI64(kMaxI64, splitEndI64);
      kMaxI64 = maxI64(kMaxI64, kMinI64);
    }
    const mlir::Value kLo = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), kMinI64);
    const mlir::Value kHi = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), kMaxI64);
    const mlir::Value hasWork = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, kLo, kHi);

    // Precompute invariant Q/K/V/bias base offsets and key strides.
    const mlir::Value qBase =
        computeBshdBase(operands.query, qOp.strides, operands.queryRank, D, posBatch, posRow, posHead);
    auto computeKvBaseAndStride = [&](int64_t argOrdinal, const std::vector<LongType>& strides, LongType features) {
      mlir::Value addr = loadArgOffset(argOrdinal);
      LongType keyStride = 0;
      if (strides[0] != 0) addr = addIdx(addr, strides[0] == 1 ? posBatch : mulIdx(posBatch, idxConst(strides[0])));
      if (c.cacheBhsd) {
        if (strides[1] != 0) addr = addIdx(addr, strides[1] == 1 ? posKvHead : mulIdx(posKvHead, idxConst(strides[1])));
        keyStride = strides[2];
      } else if (operands.keyRank == 4) {
        keyStride = strides[1];
        if (strides[2] != 0) addr = addIdx(addr, strides[2] == 1 ? posKvHead : mulIdx(posKvHead, idxConst(strides[2])));
      } else {
        keyStride = strides[1];
        if (strides[2] != 0) {
          mlir::Value hFeat = mulIdx(posKvHead, idxConst(features));
          addr = addIdx(addr, strides[2] == 1 ? hFeat : mulIdx(hFeat, idxConst(strides[2])));
        }
      }
      return std::pair<mlir::Value, LongType>{addr, keyStride};
    };
    const auto [kBase, kKeyStride] = computeKvBaseAndStride(operands.key, kOp.strides, D);
    const auto [vBase, vKeyStride] = computeKvBaseAndStride(operands.value, vOp.strides, DV);

    mlir::Value biasBase;
    LongType biasKeyStride = 0;
    if (operands.bias >= 0) {
      const kernelspec::SlotOperand& biasOp = d.slot.inputs[static_cast<size_t>(operands.bias)];
      biasBase = loadArgOffset(operands.bias);
      auto addBiasAxis = [&](size_t aIdx, mlir::Value coord) {
        if (c.biasShape[aIdx] != 1 && biasOp.strides[aIdx] != 0) {
          biasBase = addIdx(biasBase, biasOp.strides[aIdx] == 1 ? coord : mulIdx(coord, idxConst(biasOp.strides[aIdx])));
        }
      };
      const size_t br = c.biasShape.size();
      const bool biasTransposed = c.seqQ != c.seqK && br >= 2 &&
                                  c.biasShape[br - 2] == c.seqK && c.biasShape.back() == c.seqQ;
      if (br == 4) {
        addBiasAxis(0, posBatch);
        addBiasAxis(1, posHead);
        addBiasAxis(biasTransposed ? 3 : 2, posRow);
      } else if (br == 3) {
        addBiasAxis(0, posBatch);
        addBiasAxis(biasTransposed ? 2 : 1, posRow);
      } else if (br == 2) {
        addBiasAxis(biasTransposed ? 1 : 0, posRow);
      }
      const size_t keyAxis = biasTransposed ? (br - 2) : (br - 1);
      biasKeyStride = c.biasShape[keyAxis] == 1 ? 0 : biasOp.strides[keyAxis];
    }

    const mlir::Value scaleF = f32Const(c.scale);
    const size_t stateCount = static_cast<size_t>(2 + vRegs);
    llvm::SmallVector<mlir::Type, 10> stateTypes(stateCount, f32Ty);
    llvm::SmallVector<mlir::Value, 10> emptyState;
    emptyState.reserve(stateCount);
    emptyState.push_back(negInf);
    emptyState.push_back(zeroF);
    for (int64_t j = 0; j < vRegs; ++j) emptyState.push_back(zeroF);

    // Workgroup-uniform early-exit guard: when kLo == kHi (e.g. 75% of Split-K workgroups
    // past cachePos on SmolDocling!), skip loading Q and entering the K loop entirely!
    auto ifHasWork = rewriter.create<mlir::scf::IfOp>(loc, stateTypes, hasWork, /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard gIf(rewriter);
      rewriter.setInsertionPointToStart(&ifHasWork.getThenRegion().front());

      // Load Q[posBatch, posRow, posHead, laneId + 32*j] once into registers.
      llvm::SmallVector<mlir::Value, 8> qVals;
      qVals.reserve(static_cast<size_t>(qRegs));
      for (int64_t j = 0; j < qRegs; ++j) {
        mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
        mlir::Value qRaw = rewriter.create<mlir::memref::LoadOp>(loc, qMem, mlir::ValueRange{addIdx(qBase, feat)});
        qVals.push_back(widenToF32(rewriter, qRaw, qElemTy));
      }

      mlir::Value loopStart = numWarps == 1 ? kLo : addIdx(kLo, warpId);
      mlir::Value loopStep = idxConst(numWarps);
      mlir::Value tailStart = loopStart;
      llvm::SmallVector<mlir::Value, 10> tailInit(emptyState.begin(), emptyState.end());

      // Emit the 4-way block online-softmax loop only for small F32 head dims (qRegs <= 2,
      // vRegs <= 2, e.g. D=64/DV=64). Larger heads (D=256 -> qRegs=8, vRegs=8) already issue
      // 8 coalesced K/V loads per key, and unrolling 4x on F16 inflates HalfSoftwareLowering
      // (~88 extf expansions per function -> ~150s SPIR-V compile + register spills).
      const bool useBlock4 = (qRegs <= 2 && vRegs <= 2 && qElemTy == f32Ty);
      if (useBlock4) {
        mlir::Value step4 = idxConst(4 * numWarps);
        mlir::Value hasWarpWork = rewriter.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::ult, loopStart, kHi);
        mlir::Value remKeys = rewriter.create<mlir::arith::SubIOp>(loc, kHi, loopStart);
        mlir::Value safeRem = rewriter.create<mlir::arith::SelectOp>(loc, hasWarpWork, remKeys, idxConst(0));
        mlir::Value numBlocks4 = rewriter.create<mlir::arith::DivUIOp>(loc, safeRem, step4);
        mlir::Value kFullEnd = addIdx(loopStart, mulIdx(numBlocks4, step4));

        auto mainLoop = rewriter.create<mlir::scf::ForOp>(loc, loopStart, kFullEnd, step4, emptyState);
        {
          mlir::OpBuilder::InsertionGuard gLoop(rewriter);
          rewriter.setInsertionPointToStart(mainLoop.getBody());
          mlir::Value kBaseIdx = mainLoop.getInductionVar();
          mlir::Value mPrev = mainLoop.getRegionIterArg(0);
          mlir::Value lPrev = mainLoop.getRegionIterArg(1);

          mlir::Value ks[4];
          ks[0] = kBaseIdx;
        for (int u = 1; u < 4; ++u) ks[u] = addIdx(kBaseIdx, idxConst(u * numWarps));

        // 1. Issue all 4 K-row loads back-to-back (4x MLP across DRAM latency).
        llvm::SmallVector<mlir::Value, 8> kVals[4];
        for (int u = 0; u < 4; ++u) {
          kVals[u].reserve(static_cast<size_t>(qRegs));
          mlir::Value kRowBase = kKeyStride == 0 ? kBase
                                 : addIdx(kBase, kKeyStride == 1 ? ks[u] : mulIdx(ks[u], idxConst(kKeyStride)));
          for (int64_t j = 0; j < qRegs; ++j) {
            mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
            mlir::Value kRaw = rewriter.create<mlir::memref::LoadOp>(loc, kMem, mlir::ValueRange{addIdx(kRowBase, feat)});
            kVals[u].push_back(widenToF32(rewriter, kRaw, qElemTy));
          }
        }
        mlir::Value bVals[4];
        if (operands.bias >= 0) {
          for (int u = 0; u < 4; ++u) {
            mlir::Value bAddr = biasKeyStride == 0 ? biasBase
                                : addIdx(biasBase, biasKeyStride == 1 ? ks[u] : mulIdx(ks[u], idxConst(biasKeyStride)));
            mlir::Value bRaw = rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr});
            bVals[u] = widenToF32(rewriter, bRaw, biasElemTy);
          }
        }

        // 2. Compute 4 dot products and scaled/biased scores.
        mlir::Value qkSafe;
        if (qElemTy == f32Ty) {
          qkSafe = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
          for (int64_t j = 0; j < qRegs; ++j) {
            qkSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, qkSafe, emitIsSafeF32(rewriter, loc, qVals[static_cast<size_t>(j)], 76u));
            for (int u = 0; u < 4; ++u) {
              qkSafe = rewriter.create<mlir::arith::AndIOp>(
                  loc, qkSafe, emitIsSafeF32(rewriter, loc, kVals[u][static_cast<size_t>(j)], 76u));
            }
          }
          // Warp-AND qkSafe across all 32 lanes so warpReduceSum is also S_126-safe.
          const mlir::Value w32Shuf = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
          mlir::Value safeI32 = rewriter.create<mlir::arith::ExtUIOp>(loc, rewriter.getI32Type(), qkSafe);
          for (int32_t off : {16, 8, 4, 2, 1}) {
            mlir::Value offV = rewriter.create<mlir::arith::ConstantIntOp>(loc, off, 32);
            mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
                loc, safeI32, offV, w32Shuf, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
            safeI32 = rewriter.create<mlir::arith::AndIOp>(loc, safeI32, peer);
          }
          qkSafe = rewriter.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::ne, safeI32, rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32));
        }
        auto emitDots = [&](bool fast) -> llvm::SmallVector<mlir::Value, 4> {
          llvm::SmallVector<mlir::Value, 4> outScores;
          outScores.reserve(4);
          for (int u = 0; u < 4; ++u) {
            mlir::Value partialDot = zeroF;
            for (int64_t j = 0; j < qRegs; ++j) {
              mlir::Value qk = tagSubnormalFree(
                  rewriter,
                  rewriter.create<mlir::arith::MulFOp>(
                      loc, qVals[static_cast<size_t>(j)], kVals[u][static_cast<size_t>(j)]),
                  fast);
              partialDot = tagSubnormalFree(
                  rewriter, rewriter.create<mlir::arith::AddFOp>(loc, partialDot, qk), fast);
            }
            mlir::Value dot = partialDot;
            const mlir::Value w32S = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
            for (int32_t off : {16, 8, 4, 2, 1}) {
              mlir::Value offV = rewriter.create<mlir::arith::ConstantIntOp>(loc, off, 32);
              mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
                  loc, dot, offV, w32S, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
              dot = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, dot, peer), fast);
            }
            mlir::Value sc;
            if (fast) {
              mlir::Value scSafe = rewriter.create<mlir::arith::AndIOp>(
                  loc, emitIsSafeF32(rewriter, loc, dot, 76u), emitIsSafeF32(rewriter, loc, scaleF, 76u));
              if (operands.bias >= 0) {
                scSafe = rewriter.create<mlir::arith::AndIOp>(loc, scSafe, emitIsSafeF32(rewriter, loc, bVals[u], 25u));
              }
              auto ifSc = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, scSafe, /*withElseRegion=*/true);
              {
                mlir::OpBuilder::InsertionGuard gSc(rewriter);
                rewriter.setInsertionPointToStart(ifSc.thenBlock());
                mlir::Value v = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, dot, scaleF), true);
                if (operands.bias >= 0) {
                  v = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, v, bVals[u]), true);
                }
                rewriter.create<mlir::scf::YieldOp>(loc, v);
                rewriter.setInsertionPointToStart(ifSc.elseBlock());
                mlir::Value ve = rewriter.create<mlir::arith::MulFOp>(loc, dot, scaleF);
                if (operands.bias >= 0) ve = rewriter.create<mlir::arith::AddFOp>(loc, ve, bVals[u]);
                rewriter.create<mlir::scf::YieldOp>(loc, ve);
              }
              sc = ifSc.getResult(0);
            } else {
              sc = rewriter.create<mlir::arith::MulFOp>(loc, dot, scaleF);
              if (operands.bias >= 0) sc = rewriter.create<mlir::arith::AddFOp>(loc, sc, bVals[u]);
            }
            outScores.push_back(sc);
          }
          return outScores;
        };
        mlir::Value scores[4];
        if (qElemTy == f32Ty) {
          auto ifQk = rewriter.create<mlir::scf::IfOp>(
              loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, qkSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifQk.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, emitDots(/*fast=*/true));
          }
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifQk.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, emitDots(/*fast=*/false));
          }
          for (int u = 0; u < 4; ++u) scores[u] = ifQk.getResult(static_cast<unsigned>(u));
        } else {
          auto s = emitDots(/*fast=*/false);
          for (int u = 0; u < 4; ++u) scores[u] = s[static_cast<size_t>(u)];
        }

        // 3. Block-4 online softmax: single mBlock and single rescale of running state.
        auto maxF32 = [&](mlir::Value aV, mlir::Value bV) -> mlir::Value {
          mlir::Value gt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, aV, bV);
          return rewriter.create<mlir::arith::SelectOp>(loc, gt, aV, bV);
        };
        mlir::Value m01 = maxF32(scores[0], scores[1]);
        mlir::Value m23 = maxF32(scores[2], scores[3]);
        mlir::Value mBlock = maxF32(mPrev, maxF32(m01, m23));
        mlir::Value mBlockNegInf = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OEQ, mBlock, negInf);
        mlir::Value mPrevNegInf = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OEQ, mPrev, negInf);
        // S_126 guard for the 5 score-mBlock subtractions in block-4 softmax.
        mlir::Value subSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, mPrev, 25u), emitIsSafeF32(rewriter, loc, mBlock, 25u));
        for (int u = 0; u < 4; ++u) {
          subSafe = rewriter.create<mlir::arith::AndIOp>(loc, subSafe, emitIsSafeF32(rewriter, loc, scores[u], 25u));
        }
        auto ifSub = rewriter.create<mlir::scf::IfOp>(
            loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty, f32Ty}, subSafe, /*withElseRegion=*/true);
        auto emitSubs = [&](bool fast) {
          mlir::Value dPrev = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, mPrev, mBlock), fast);
          mlir::Value d0 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, scores[0], mBlock), fast);
          mlir::Value d1 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, scores[1], mBlock), fast);
          mlir::Value d2 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, scores[2], mBlock), fast);
          mlir::Value d3 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, scores[3], mBlock), fast);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{dPrev, d0, d1, d2, d3});
        };
        {
          mlir::OpBuilder::InsertionGuard gS(rewriter);
          rewriter.setInsertionPointToStart(ifSub.thenBlock());
          emitSubs(/*fast=*/true);
          rewriter.setInsertionPointToStart(ifSub.elseBlock());
          emitSubs(/*fast=*/false);
        }
        mlir::Value expPrev = rewriter.create<mlir::math::ExpOp>(loc, ifSub.getResult(0));
        mlir::Value alphaPrev = rewriter.create<mlir::arith::SelectOp>(
            loc, mBlockNegInf, oneF,
            rewriter.create<mlir::arith::SelectOp>(loc, mPrevNegInf, zeroF, expPrev));

        mlir::Value pVals[4];
        for (int u = 0; u < 4; ++u) {
          mlir::Value sNegInf = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OEQ, scores[u], negInf);
          mlir::Value skipU = rewriter.create<mlir::arith::OrIOp>(loc, sNegInf, mBlockNegInf);
          mlir::Value expU = rewriter.create<mlir::math::ExpOp>(loc, ifSub.getResult(static_cast<unsigned>(1 + u)));
          pVals[u] = rewriter.create<mlir::arith::SelectOp>(loc, skipU, zeroF, expU);
        }
        mlir::Value lSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, lPrev, 76u), emitIsSafeF32(rewriter, loc, alphaPrev, 76u));
        for (int u = 0; u < 4; ++u) {
          lSafe = rewriter.create<mlir::arith::AndIOp>(loc, lSafe, emitIsSafeF32(rewriter, loc, pVals[u], 25u));
        }
        auto ifL = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty, f32Ty}, lSafe, /*withElseRegion=*/true);
        auto emitLNext = [&](bool fast) {
          mlir::Value pSum01 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pVals[0], pVals[1]), fast);
          mlir::Value pSum23 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pVals[2], pVals[3]), fast);
          mlir::Value pSum = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pSum01, pSum23), fast);
          mlir::Value lScaled = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, lPrev, alphaPrev), fast);
          mlir::Value lOut = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, lScaled, pSum), fast);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{lOut, lScaled});
        };
        {
          mlir::OpBuilder::InsertionGuard gL(rewriter);
          rewriter.setInsertionPointToStart(ifL.thenBlock());
          emitLNext(/*fast=*/true);
          rewriter.setInsertionPointToStart(ifL.elseBlock());
          emitLNext(/*fast=*/false);
        }
        mlir::Value lNext = ifL.getResult(0);
        mlir::Value lScaledPrev = ifL.getResult(1);
        mlir::Value accScale = alphaPrev;
        mlir::Value wVals[4] = {pVals[0], pVals[1], pVals[2], pVals[3]};
        if (normalizeBeforePv) {
          mlir::Value lPos = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lNext, zeroF);
          mlir::Value invL = rewriter.create<mlir::arith::SelectOp>(
              loc, lPos, rewriter.create<mlir::arith::DivFOp>(loc, oneF, lNext), zeroF);
          accScale = rewriter.create<mlir::arith::MulFOp>(loc, lScaledPrev, invL);
          for (int u = 0; u < 4; ++u) {
            wVals[u] = rewriter.create<mlir::arith::MulFOp>(loc, pVals[u], invL);
          }
        }

        // 4. Issue all 4 V-row loads back-to-back, then rescale + accumulate once.
        llvm::SmallVector<mlir::Value, 8> vVals[4];
        for (int u = 0; u < 4; ++u) {
          vVals[u].reserve(static_cast<size_t>(vRegs));
          mlir::Value vRowBase = vKeyStride == 0 ? vBase
                                 : addIdx(vBase, vKeyStride == 1 ? ks[u] : mulIdx(ks[u], idxConst(vKeyStride)));
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
            mlir::Value vRaw = rewriter.create<mlir::memref::LoadOp>(loc, vMem, mlir::ValueRange{addIdx(vRowBase, feat)});
            vVals[u].push_back(widenToF32(rewriter, vRaw, qElemTy));
          }
        }
        // S_126 block-level subnormal guard: when accScale, wVals[0..3],
        // acc[0..vRegs-1], and (for f32 V) vVals are all 0 or >= 2^-51 (exp >= 76),
        // every product is >= 2^-102 and every sum stays in S_126 (zero subnormals
        // mathematically possible). On the fast path all 4*vRegs ops run in native
        // hardware without per-op SoftFloat32 inlining; on any tiny/subnormal block
        // the else arm runs exact guarded ops.
        mlir::Value blockSafe = emitIsSafeF32(rewriter, loc, accScale, 76u);
        for (int u = 0; u < 4; ++u) {
          blockSafe = rewriter.create<mlir::arith::AndIOp>(loc, blockSafe, emitIsSafeF32(rewriter, loc, wVals[u], 76u));
        }
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value prevAcc = mainLoop.getRegionIterArg(static_cast<unsigned>(2 + j));
          blockSafe = rewriter.create<mlir::arith::AndIOp>(loc, blockSafe, emitIsSafeF32(rewriter, loc, prevAcc, 76u));
          if (qElemTy == f32Ty) {
            for (int u = 0; u < 4; ++u) {
              blockSafe = rewriter.create<mlir::arith::AndIOp>(
                  loc, blockSafe, emitIsSafeF32(rewriter, loc, vVals[u][static_cast<size_t>(j)], 76u));
            }
          }
        }

        llvm::SmallVector<mlir::Type, 8> accTypes(static_cast<size_t>(vRegs), f32Ty);
        auto ifAcc = rewriter.create<mlir::scf::IfOp>(loc, accTypes, blockSafe, /*withElseRegion=*/true);
        auto emitAccBlock = [&](bool fast) {
          llvm::SmallVector<mlir::Value, 8> res;
          res.reserve(static_cast<size_t>(vRegs));
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value accJ = tagSubnormalFree(
                rewriter,
                rewriter.create<mlir::arith::MulFOp>(
                    loc, mainLoop.getRegionIterArg(static_cast<unsigned>(2 + j)), accScale),
                fast);
            mlir::Value pv0 = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(loc, wVals[0], vVals[0][static_cast<size_t>(j)]), fast);
            mlir::Value pv1 = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(loc, wVals[1], vVals[1][static_cast<size_t>(j)]), fast);
            mlir::Value pv2 = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(loc, wVals[2], vVals[2][static_cast<size_t>(j)]), fast);
            mlir::Value pv3 = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(loc, wVals[3], vVals[3][static_cast<size_t>(j)]), fast);
            mlir::Value pv01 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pv0, pv1), fast);
            mlir::Value pv23 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pv2, pv3), fast);
            mlir::Value pvSum = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, pv01, pv23), fast);
            res.push_back(tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, accJ, pvSum), fast));
          }
          rewriter.create<mlir::scf::YieldOp>(loc, res);
        };
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifAcc.thenBlock());
          emitAccBlock(/*fast=*/true);
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifAcc.elseBlock());
          emitAccBlock(/*fast=*/false);
        }

        llvm::SmallVector<mlir::Value, 10> nextState;
        nextState.reserve(stateCount);
        nextState.push_back(mBlock);
        nextState.push_back(lNext);
        for (int64_t j = 0; j < vRegs; ++j) {
          nextState.push_back(ifAcc.getResult(static_cast<unsigned>(j)));
        }
        rewriter.create<mlir::scf::YieldOp>(loc, nextState);
      }
        tailStart = kFullEnd;
        tailInit.assign(mainLoop.getResults().begin(), mainLoop.getResults().end());
      }

      // 1-key online-softmax loop (either full range when !useBlock4, or 0..3 key tail).
      auto kLoop = rewriter.create<mlir::scf::ForOp>(loc, tailStart, kHi, loopStep, tailInit);
      {
        mlir::OpBuilder::InsertionGuard gLoop(rewriter);
        rewriter.setInsertionPointToStart(kLoop.getBody());
        mlir::Value kIdx = kLoop.getInductionVar();
        mlir::Value mPrev = kLoop.getRegionIterArg(0);
        mlir::Value lPrev = kLoop.getRegionIterArg(1);

        mlir::Value kRowBase = kKeyStride == 0 ? kBase
                               : addIdx(kBase, kKeyStride == 1 ? kIdx : mulIdx(kIdx, idxConst(kKeyStride)));
        mlir::Value partialDot = zeroF;
        const bool qkIsF16 = qElemTy.isF16();
        for (int64_t j = 0; j < qRegs; ++j) {
          mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
          mlir::Value kRaw = rewriter.create<mlir::memref::LoadOp>(loc, kMem, mlir::ValueRange{addIdx(kRowBase, feat)});
          mlir::Value kF32 = widenToF32(rewriter, kRaw, qElemTy);
          mlir::Value qk = tagSubnormalFree(
              rewriter, rewriter.create<mlir::arith::MulFOp>(loc, qVals[static_cast<size_t>(j)], kF32), qkIsF16);
          partialDot = tagSubnormalFree(
              rewriter, rewriter.create<mlir::arith::AddFOp>(loc, partialDot, qk), qkIsF16);
        }
        mlir::Value dot = partialDot;
        if (qkIsF16) {
          const mlir::Value w32Tail = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
          for (int32_t off : {16, 8, 4, 2, 1}) {
            mlir::Value offV = rewriter.create<mlir::arith::ConstantIntOp>(loc, off, 32);
            mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
                loc, dot, offV, w32Tail, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
            dot = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, dot, peer), true);
          }
        } else {
          dot = warpReduceSum(rewriter, partialDot);
        }
        mlir::Value bValS;
        if (operands.bias >= 0) {
          mlir::Value bAddr = biasKeyStride == 0 ? biasBase
                              : addIdx(biasBase, biasKeyStride == 1 ? kIdx : mulIdx(kIdx, idxConst(biasKeyStride)));
          mlir::Value bRaw = rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr});
          bValS = widenToF32(rewriter, bRaw, biasElemTy);
        }
        mlir::Value scSafeS = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, dot, 76u), emitIsSafeF32(rewriter, loc, scaleF, 76u));
        if (operands.bias >= 0) {
          scSafeS = rewriter.create<mlir::arith::AndIOp>(loc, scSafeS, emitIsSafeF32(rewriter, loc, bValS, 25u));
        }
        auto ifScS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, scSafeS, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard gScS(rewriter);
          rewriter.setInsertionPointToStart(ifScS.thenBlock());
          mlir::Value s = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, dot, scaleF), true);
          if (operands.bias >= 0) s = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, s, bValS), true);
          rewriter.create<mlir::scf::YieldOp>(loc, s);
          rewriter.setInsertionPointToStart(ifScS.elseBlock());
          mlir::Value se = rewriter.create<mlir::arith::MulFOp>(loc, dot, scaleF);
          if (operands.bias >= 0) se = rewriter.create<mlir::arith::AddFOp>(loc, se, bValS);
          rewriter.create<mlir::scf::YieldOp>(loc, se);
        }
        mlir::Value score = ifScS.getResult(0);

        // Single-exp online softmax update (immune to (-inf)-(-inf) NaNs).
        mlir::Value scoreIsNegInf = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OEQ, score, negInf);
        mlir::Value gtM = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, score, mPrev);
        mlir::Value mCand = rewriter.create<mlir::arith::SelectOp>(loc, gtM, score, mPrev);
        mlir::Value mNext = rewriter.create<mlir::arith::SelectOp>(loc, scoreIsNegInf, mPrev, mCand);
        mlir::Value smSubSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, mPrev, 25u), emitIsSafeF32(rewriter, loc, score, 25u));
        auto ifSmSub = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, smSubSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard gSm(rewriter);
          rewriter.setInsertionPointToStart(ifSmSub.thenBlock());
          mlir::Value dGt = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, mPrev, score), true);
          mlir::Value dLe = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, score, mPrev), true);
          rewriter.create<mlir::scf::YieldOp>(loc, rewriter.create<mlir::arith::SelectOp>(loc, gtM, dGt, dLe).getResult());
          rewriter.setInsertionPointToStart(ifSmSub.elseBlock());
          mlir::Value dGtE = rewriter.create<mlir::arith::SubFOp>(loc, mPrev, score);
          mlir::Value dLeE = rewriter.create<mlir::arith::SubFOp>(loc, score, mPrev);
          rewriter.create<mlir::scf::YieldOp>(loc, rewriter.create<mlir::arith::SelectOp>(loc, gtM, dGtE, dLeE).getResult());
        }
        mlir::Value expArg = ifSmSub.getResult(0);
        mlir::Value eVal = rewriter.create<mlir::math::ExpOp>(loc, expArg);
        mlir::Value mWasNegInf = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OEQ, mPrev, negInf);
        mlir::Value alphaGt = rewriter.create<mlir::arith::SelectOp>(loc, mWasNegInf, zeroF, eVal);
        mlir::Value alphaCand = rewriter.create<mlir::arith::SelectOp>(loc, gtM, alphaGt, oneF);
        mlir::Value alpha = rewriter.create<mlir::arith::SelectOp>(loc, scoreIsNegInf, oneF, alphaCand);
        mlir::Value pCand = rewriter.create<mlir::arith::SelectOp>(loc, gtM, oneF, eVal);
        mlir::Value p = rewriter.create<mlir::arith::SelectOp>(loc, scoreIsNegInf, zeroF, pCand);
        mlir::Value lSafeS = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::AndIOp>(loc, emitIsSafeF32(rewriter, loc, lPrev, 76u),
                                                 emitIsSafeF32(rewriter, loc, alpha, 76u)),
            emitIsSafeF32(rewriter, loc, p, 25u));
        auto ifLS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty, f32Ty}, lSafeS, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard gLS(rewriter);
          rewriter.setInsertionPointToStart(ifLS.thenBlock());
          mlir::Value ls = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, lPrev, alpha), true);
          mlir::Value lOut = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, ls, p), true);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{lOut, ls});
          rewriter.setInsertionPointToStart(ifLS.elseBlock());
          mlir::Value lse = rewriter.create<mlir::arith::MulFOp>(loc, lPrev, alpha);
          mlir::Value lOutE = rewriter.create<mlir::arith::AddFOp>(loc, lse, p);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{lOutE, lse});
        }
        mlir::Value lNext = ifLS.getResult(0);
        mlir::Value lScaledPrevS = ifLS.getResult(1);
        mlir::Value kAccScale = alpha;
        mlir::Value kPvScale = p;
        if (normalizeBeforePv) {
          mlir::Value lPosS = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lNext, zeroF);
          mlir::Value invLS = rewriter.create<mlir::arith::SelectOp>(
              loc, lPosS, rewriter.create<mlir::arith::DivFOp>(loc, oneF, lNext), zeroF);
          kAccScale = rewriter.create<mlir::arith::MulFOp>(loc, lScaledPrevS, invLS);
          kPvScale = rewriter.create<mlir::arith::MulFOp>(loc, p, invLS);
        }

        mlir::Value vRowBase = vKeyStride == 0 ? vBase
                               : addIdx(vBase, vKeyStride == 1 ? kIdx : mulIdx(kIdx, idxConst(vKeyStride)));
        llvm::SmallVector<mlir::Value, 8> vVals;
        vVals.reserve(static_cast<size_t>(vRegs));
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
          mlir::Value vRaw = rewriter.create<mlir::memref::LoadOp>(loc, vMem, mlir::ValueRange{addIdx(vRowBase, feat)});
          vVals.push_back(widenToF32(rewriter, vRaw, qElemTy));
        }
        mlir::Value kAccSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, kAccScale, 76u), emitIsSafeF32(rewriter, loc, kPvScale, 76u));
        for (int64_t j = 0; j < vRegs; ++j) {
          kAccSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, kAccSafe, emitIsSafeF32(rewriter, loc, kLoop.getRegionIterArg(static_cast<unsigned>(2 + j)), 76u));
          if (qElemTy == f32Ty) {
            kAccSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, kAccSafe, emitIsSafeF32(rewriter, loc, vVals[static_cast<size_t>(j)], 76u));
          }
        }
        llvm::SmallVector<mlir::Type, 8> accTypes(static_cast<size_t>(vRegs), f32Ty);
        auto ifKAcc = rewriter.create<mlir::scf::IfOp>(loc, accTypes, kAccSafe, /*withElseRegion=*/true);
        auto emitKAcc = [&](bool fast) {
          llvm::SmallVector<mlir::Value, 8> res;
          res.reserve(static_cast<size_t>(vRegs));
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value scaledAcc = tagSubnormalFree(
                rewriter,
                rewriter.create<mlir::arith::MulFOp>(
                    loc, kLoop.getRegionIterArg(static_cast<unsigned>(2 + j)), kAccScale),
                fast);
            mlir::Value pvProd = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::MulFOp>(loc, kPvScale, vVals[static_cast<size_t>(j)]), fast);
            res.push_back(tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::AddFOp>(loc, scaledAcc, pvProd), fast));
          }
          rewriter.create<mlir::scf::YieldOp>(loc, res);
        };
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifKAcc.thenBlock());
          emitKAcc(/*fast=*/true);
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifKAcc.elseBlock());
          emitKAcc(/*fast=*/false);
        }
        llvm::SmallVector<mlir::Value, 10> nextState;
        nextState.reserve(stateCount);
        nextState.push_back(mNext);
        nextState.push_back(lNext);
        for (int64_t j = 0; j < vRegs; ++j) {
          nextState.push_back(ifKAcc.getResult(static_cast<unsigned>(j)));
        }
        rewriter.create<mlir::scf::YieldOp>(loc, nextState);
      }
      rewriter.create<mlir::scf::YieldOp>(loc, kLoop.getResults());

      rewriter.setInsertionPointToStart(&ifHasWork.getElseRegion().front());
      rewriter.create<mlir::scf::YieldOp>(loc, emptyState);
    }

    const mlir::Value wMax = ifHasWork.getResult(0);
    const mlir::Value wMass = ifHasWork.getResult(1);

    if (isSplitK) {
      // Write (partialMax, partialMass, partialPv[0..DV-1]) to scratch 0 at stageRow * (DV + 2).
      const mlir::Value scBase = mulIdx(stageRow, idxConst(DV + 2));
      const mlir::Value isLane0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, laneId, idxConst(0));
      auto ifL0 = rewriter.create<mlir::scf::IfOp>(loc, isLane0, /*withElseRegion=*/false);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifL0.thenBlock());
        rewriter.create<mlir::memref::StoreOp>(loc, wMax, scratchMem, mlir::ValueRange{scBase});
        rewriter.create<mlir::memref::StoreOp>(loc, wMass, scratchMem, mlir::ValueRange{addIdx(scBase, idxConst(1))});
      }
      const mlir::Value pvBase = addIdx(scBase, idxConst(2));
      for (int64_t j = 0; j < vRegs; ++j) {
        mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
        rewriter.create<mlir::memref::StoreOp>(
            loc, ifHasWork.getResult(static_cast<unsigned>(2 + j)), scratchMem, mlir::ValueRange{addIdx(pvBase, feat)});
      }
    } else if (numWarps == 1) {
      const mlir::Value outBase =
          computeBshdBase(static_cast<int64_t>(outArgBase + operands.output), outOp.strides,
                          operands.queryRank, DV, posBatch, posRow, posHead);
      if (normalizeBeforePv) {
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
          mlir::Value outVal = narrowFromF32(rewriter, ifHasWork.getResult(static_cast<unsigned>(2 + j)), outElemTy);
          rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
        }
      } else {
        const mlir::Value massPos = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OGT, wMass, zeroF);
        const mlir::Value rawInv = rewriter.create<mlir::arith::DivFOp>(loc, oneF, wMass);
        const mlir::Value invMass = rewriter.create<mlir::arith::SelectOp>(loc, massPos, rawInv, zeroF);
        for (int64_t j = 0; j < vRegs; ++j) {
          mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
          mlir::Value norm = rewriter.create<mlir::arith::MulFOp>(
              loc, ifHasWork.getResult(static_cast<unsigned>(2 + j)), invMass);
          mlir::Value outVal = narrowFromF32(rewriter, norm, outElemTy);
          rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
        }
      }
    } else {
      // Multi-warp single-stage reduction in workgroup shared memory (1 barrier).
      const mlir::Value mSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, numWarps);
      const mlir::Value lSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, numWarps);
      const mlir::Value accSh = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, numWarps * DV);
      const mlir::Value isLane0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, laneId, idxConst(0));
      auto ifL0 = rewriter.create<mlir::scf::IfOp>(loc, isLane0, /*withElseRegion=*/false);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifL0.thenBlock());
        rewriter.create<mlir::memref::StoreOp>(loc, wMax, mSh, mlir::ValueRange{warpId});
        rewriter.create<mlir::memref::StoreOp>(loc, wMass, lSh, mlir::ValueRange{warpId});
      }
      const mlir::Value myAccBase = mulIdx(warpId, idxConst(DV));
      for (int64_t j = 0; j < vRegs; ++j) {
        mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
        rewriter.create<mlir::memref::StoreOp>(
            loc, ifHasWork.getResult(static_cast<unsigned>(2 + j)), accSh, mlir::ValueRange{addIdx(myAccBase, feat)});
      }
      rewriter.create<mlir::gpu::BarrierOp>(loc);

      const mlir::Value isWarp0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, warpId, idxConst(0));
      auto ifW0 = rewriter.create<mlir::scf::IfOp>(loc, isWarp0, /*withElseRegion=*/false);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifW0.thenBlock());
        mlir::Value gMaxInit = rewriter.create<mlir::memref::LoadOp>(loc, mSh, mlir::ValueRange{idxConst(0)});
        auto maxLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(1), idxConst(numWarps), idxConst(1), mlir::ValueRange{gMaxInit});
        {
          mlir::OpBuilder::InsertionGuard gMax(rewriter);
          rewriter.setInsertionPointToStart(maxLoop.getBody());
          mlir::Value wIdx = maxLoop.getInductionVar();
          mlir::Value curMax = maxLoop.getRegionIterArg(0);
          mlir::Value mw = rewriter.create<mlir::memref::LoadOp>(loc, mSh, mlir::ValueRange{wIdx});
          mlir::Value gt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, mw, curMax);
          mlir::Value nextMax = rewriter.create<mlir::arith::SelectOp>(loc, gt, mw, curMax);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextMax});
        }
        mlir::Value gMax = maxLoop.getResult(0);
        mlir::Value gMaxIsNegInf = rewriter.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::OEQ, gMax, negInf);

        mlir::Value preInvMass;
        if (normalizeBeforePv) {
          auto massLoop = rewriter.create<mlir::scf::ForOp>(
              loc, idxConst(0), idxConst(numWarps), idxConst(1), mlir::ValueRange{zeroF});
          {
            mlir::OpBuilder::InsertionGuard gM(rewriter);
            rewriter.setInsertionPointToStart(massLoop.getBody());
            mlir::Value wIdx = massLoop.getInductionVar();
            mlir::Value curMass = massLoop.getRegionIterArg(0);
            mlir::Value mw = rewriter.create<mlir::memref::LoadOp>(loc, mSh, mlir::ValueRange{wIdx});
            mlir::Value lw = rewriter.create<mlir::memref::LoadOp>(loc, lSh, mlir::ValueRange{wIdx});
            mlir::Value mwNegInf = rewriter.create<mlir::arith::CmpFOp>(
                loc, mlir::arith::CmpFPredicate::OEQ, mw, negInf);
            mlir::Value skip = rewriter.create<mlir::arith::OrIOp>(loc, mwNegInf, gMaxIsNegInf);
            mlir::Value diff = rewriter.create<mlir::arith::SubFOp>(loc, mw, gMax);
            mlir::Value expD = rewriter.create<mlir::math::ExpOp>(loc, diff);
            mlir::Value scale = rewriter.create<mlir::arith::SelectOp>(loc, skip, zeroF, expD);
            mlir::Value scaledLw = rewriter.create<mlir::arith::MulFOp>(loc, lw, scale);
            mlir::Value nextMass = rewriter.create<mlir::arith::AddFOp>(loc, curMass, scaledLw);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextMass});
          }
          mlir::Value gMassPre = massLoop.getResult(0);
          mlir::Value massPosPre = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OGT, gMassPre, zeroF);
          preInvMass = rewriter.create<mlir::arith::SelectOp>(
              loc, massPosPre, rewriter.create<mlir::arith::DivFOp>(loc, oneF, gMassPre), zeroF);
        }

        llvm::SmallVector<mlir::Value, 9> combInit;
        combInit.reserve(static_cast<size_t>(1 + vRegs));
        combInit.push_back(zeroF);
        for (int64_t j = 0; j < vRegs; ++j) combInit.push_back(zeroF);
        auto combLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), idxConst(numWarps), idxConst(1), combInit);
        {
          mlir::OpBuilder::InsertionGuard gComb(rewriter);
          rewriter.setInsertionPointToStart(combLoop.getBody());
          mlir::Value wIdx = combLoop.getInductionVar();
          mlir::Value curMass = combLoop.getRegionIterArg(0);
          mlir::Value mw = rewriter.create<mlir::memref::LoadOp>(loc, mSh, mlir::ValueRange{wIdx});
          mlir::Value lw = rewriter.create<mlir::memref::LoadOp>(loc, lSh, mlir::ValueRange{wIdx});
          mlir::Value mwNegInf = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OEQ, mw, negInf);
          mlir::Value skip = rewriter.create<mlir::arith::OrIOp>(loc, mwNegInf, gMaxIsNegInf);
          mlir::Value mwDiffSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, mw, 25u), emitIsSafeF32(rewriter, loc, gMax, 25u));
          auto ifMwD = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, mwDiffSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard gMd(rewriter);
            rewriter.setInsertionPointToStart(ifMwD.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(loc, mw, gMax), true));
            rewriter.setInsertionPointToStart(ifMwD.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, rewriter.create<mlir::arith::SubFOp>(loc, mw, gMax).getResult());
          }
          mlir::Value expD = rewriter.create<mlir::math::ExpOp>(loc, ifMwD.getResult(0));
          mlir::Value scale = rewriter.create<mlir::arith::SelectOp>(loc, skip, zeroF, expD);
          mlir::Value accWeight =
              normalizeBeforePv
                  ? mlir::Value(rewriter.create<mlir::arith::MulFOp>(
                        loc, rewriter.create<mlir::arith::MulFOp>(loc, lw, scale), preInvMass))
                  : scale;

          mlir::Value wBase = addIdx(mulIdx(wIdx, idxConst(DV)), laneId);
          llvm::SmallVector<mlir::Value, 8> aws;
          aws.reserve(static_cast<size_t>(vRegs));
          mlir::Value combSafeW = rewriter.create<mlir::arith::AndIOp>(
              loc,
              rewriter.create<mlir::arith::AndIOp>(loc, emitIsSafeF32(rewriter, loc, accWeight, 76u),
                                                   emitIsSafeF32(rewriter, loc, lw, 76u)),
              emitIsSafeF32(rewriter, loc, curMass, 25u));
          if (normalizeBeforePv) {
            combSafeW = rewriter.create<mlir::arith::AndIOp>(loc, combSafeW, emitIsSafeF32(rewriter, loc, scale, 76u));
          }
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value shIdx = j == 0 ? wBase : addIdx(wBase, idxConst(32 * j));
            mlir::Value aw = rewriter.create<mlir::memref::LoadOp>(loc, accSh, mlir::ValueRange{shIdx});
            aws.push_back(aw);
            combSafeW = rewriter.create<mlir::arith::AndIOp>(loc, combSafeW, emitIsSafeF32(rewriter, loc, aw, 76u));
            combSafeW = rewriter.create<mlir::arith::AndIOp>(
                loc, combSafeW, emitIsSafeF32(rewriter, loc, combLoop.getRegionIterArg(static_cast<unsigned>(1 + j)), 25u));
          }
          llvm::SmallVector<mlir::Type, 9> combTypes(static_cast<size_t>(1 + vRegs), f32Ty);
          auto ifCombW = rewriter.create<mlir::scf::IfOp>(loc, combTypes, combSafeW, /*withElseRegion=*/true);
          auto emitCombW = [&](bool fast) {
            mlir::Value scaledLw = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, lw, scale), fast);
            mlir::Value nextMass = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(loc, curMass, scaledLw), fast);
            llvm::SmallVector<mlir::Value, 9> nextComb;
            nextComb.reserve(static_cast<size_t>(1 + vRegs));
            nextComb.push_back(nextMass);
            for (int64_t j = 0; j < vRegs; ++j) {
              mlir::Value scaledAw = tagSubnormalFree(
                  rewriter, rewriter.create<mlir::arith::MulFOp>(loc, accWeight, aws[static_cast<size_t>(j)]), fast);
              nextComb.push_back(tagSubnormalFree(
                  rewriter,
                  rewriter.create<mlir::arith::AddFOp>(loc, combLoop.getRegionIterArg(static_cast<unsigned>(1 + j)), scaledAw),
                  fast));
            }
            rewriter.create<mlir::scf::YieldOp>(loc, nextComb);
          };
          {
            mlir::OpBuilder::InsertionGuard gCw(rewriter);
            rewriter.setInsertionPointToStart(ifCombW.thenBlock());
            emitCombW(/*fast=*/true);
            rewriter.setInsertionPointToStart(ifCombW.elseBlock());
            emitCombW(/*fast=*/false);
          }
          rewriter.create<mlir::scf::YieldOp>(loc, ifCombW.getResults());
        }
        mlir::Value gMass = combLoop.getResult(0);
        const mlir::Value outBase =
            computeBshdBase(static_cast<int64_t>(outArgBase + operands.output), outOp.strides,
                            operands.queryRank, DV, posBatch, posRow, posHead);
        if (normalizeBeforePv) {
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
            mlir::Value accVal = combLoop.getResult(static_cast<unsigned>(1 + j));
            mlir::Value outVal = narrowFromF32(rewriter, accVal, outElemTy);
            rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
          }
        } else {
          const mlir::Value massPos = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OGT, gMass, zeroF);
          const mlir::Value gMassBitsW = rewriter.create<mlir::arith::BitcastOp>(loc, rewriter.getI32Type(), gMass);
          const mlir::Value gMassMagW = rewriter.create<mlir::arith::AndIOp>(
              loc, gMassBitsW, rewriter.create<mlir::arith::ConstantIntOp>(loc, 0x7FFFFFFF, 32));
          const mlir::Value divSafeW = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, gMass, 25u),
              rewriter.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::ult, gMassMagW,
                  rewriter.create<mlir::arith::ConstantIntOp>(loc, static_cast<int32_t>(252u << 23), 32)));
          auto ifDivW = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, divSafeW, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard gDw(rewriter);
            rewriter.setInsertionPointToStart(ifDivW.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::DivFOp>(loc, oneF, gMass), true));
            rewriter.setInsertionPointToStart(ifDivW.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, rewriter.create<mlir::arith::DivFOp>(loc, oneF, gMass).getResult());
          }
          const mlir::Value rawInv = ifDivW.getResult(0);
          const mlir::Value invMass = rewriter.create<mlir::arith::SelectOp>(loc, massPos, rawInv, zeroF);
          mlir::Value invSafeW = emitIsSafeF32(rewriter, loc, invMass, 76u);
          for (int64_t j = 0; j < vRegs; ++j) {
            mlir::Value feat = j == 0 ? laneId : addIdx(laneId, idxConst(32 * j));
            mlir::Value accVal = combLoop.getResult(static_cast<unsigned>(1 + j));
            mlir::Value nSafeW = rewriter.create<mlir::arith::AndIOp>(loc, invSafeW, emitIsSafeF32(rewriter, loc, accVal, 76u));
            auto ifNW = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, nSafeW, /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard gNw(rewriter);
              rewriter.setInsertionPointToStart(ifNW.thenBlock());
              rewriter.create<mlir::scf::YieldOp>(
                  loc, tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(loc, accVal, invMass), true));
              rewriter.setInsertionPointToStart(ifNW.elseBlock());
              rewriter.create<mlir::scf::YieldOp>(
                  loc, rewriter.create<mlir::arith::MulFOp>(loc, accVal, invMass).getResult());
            }
            mlir::Value outVal = narrowFromF32(rewriter, ifNW.getResult(0), outElemTy);
            rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{addIdx(outBase, feat)});
          }
        }
      }
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Shared-memory, zero-spill SPIR-V lowering for GATED_DELTA_RULE and
/// GATED_DELTA_RULE_WITH_PREFIX when the stage runs 32-lane workgroups aligned
/// to C (e.g. Qwen3.5 decode B=1, H=16, D_k=128, D_v=128 -> grid=64, block=32).
///
/// The generic ScanTemplates lowering unrolls all R=128 state rows and rowVec
/// entries into 256+ live SSA registers per thread, causing heavy local-memory
/// DRAM spilling on GPU. Keeping the [R, 32] state tile, [R] K/Q vectors, and
/// [R/8, 32] pairwise chunk sums in workgroup memory keeps register pressure
/// ~24 regs/thread with zero spill while preserving bit-exact NoContraction
/// arithmetic, composeFastExpReproducible, and PAIRWISE_BINARY_COUNTER order.
class VulkanGatedDeltaRuleToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanGatedDeltaRuleToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::RECURRENT_SCAN) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    VulkanGatedDeltaRulePlan gdrPlan;
    if (!planVulkanGatedDeltaRule(d, stages, 0, d.slot.device, gdrPlan)) return mlir::failure();
    const kernelspec::RecurrentScanContract& c = d.recurrentScan;
    const int64_t R = c.r;
    const int64_t C = c.c;
    const bool singleStep = (c.seqLen == 1);
    const int64_t rSplits = gdrPlan.rSplits;
    const bool splitR = gdrPlan.splitR;
    const int64_t colTile = gdrPlan.colTile;
    const int64_t rHalf = gdrPlan.rHalf;
    const int64_t chunks = rHalf / 8;

    const kernelspec::RecurrentScanOperands o = kernelspec::carried::recurrentScanOperands(d);
    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };
    mlir::Value qMem = func.getArgument(static_cast<unsigned>(o.outWeight));
    mlir::Value kMem = func.getArgument(static_cast<unsigned>(o.row));
    mlir::Value vMem = func.getArgument(static_cast<unsigned>(o.col));
    mlir::Value betaMem = func.getArgument(static_cast<unsigned>(o.beta));
    mlir::Value gateMem = func.getArgument(static_cast<unsigned>(o.decay));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numInputs + o.output));
    mlir::Value stateOutMem = func.getArgument(static_cast<unsigned>(numInputs + o.stateOut));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs));
    auto offTy = llvm::dyn_cast<mlir::MemRefType>(offsetsMem.getType());
    if (!offTy || offTy.getRank() != 1) return mlir::failure();

    mlir::FloatType qElemTy = check1DFloat(qMem);
    mlir::FloatType kElemTy = check1DFloat(kMem);
    mlir::FloatType vElemTy = check1DFloat(vMem);
    mlir::FloatType betaElemTy = check1DFloat(betaMem);
    mlir::FloatType gateElemTy = check1DFloat(gateMem);
    mlir::FloatType yElemTy = check1DFloat(yMem);
    mlir::FloatType stateOutElemTy = check1DFloat(stateOutMem);
    if (!qElemTy || !kElemTy || !vElemTy || !betaElemTy || !gateElemTy || !yElemTy || !stateOutElemTy) {
      return mlir::failure();
    }

    mlir::Value stateInMem;
    mlir::FloatType stateInElemTy;
    if (o.stateIn >= 0) {
      stateInMem = func.getArgument(static_cast<unsigned>(o.stateIn));
      stateInElemTy = check1DFloat(stateInMem);
      if (!stateInElemTy || d.slot.inputs[static_cast<size_t>(o.stateIn)].strides.size() != 4) return mlir::failure();
    }
    mlir::Value prefixMem;
    mlir::FloatType prefixElemTy;
    if (o.prefix >= 0) {
      prefixMem = func.getArgument(static_cast<unsigned>(numInputs + o.prefix));
      prefixElemTy = check1DFloat(prefixMem);
      if (!prefixElemTy || d.slot.outputs[static_cast<size_t>(o.prefix)].strides.size() != 5) return mlir::failure();
    }
    mlir::Value actualLenMem;
    mlir::Type actualLenElemTy;
    if (o.actualLen >= 0) {
      actualLenMem = func.getArgument(static_cast<unsigned>(o.actualLen));
      auto mt = llvm::dyn_cast<mlir::MemRefType>(actualLenMem.getType());
      if (!mt || mt.getRank() != 1 || !(mt.getElementType().isInteger(32) || mt.getElementType().isInteger(64))) {
        return mlir::failure();
      }
      actualLenElemTy = mt.getElementType();
    }
    mlir::Value commitFlagMem;
    if (o.commitFlag >= 0) {
      commitFlagMem = func.getArgument(static_cast<unsigned>(o.commitFlag));
      auto mt = llvm::dyn_cast<mlir::MemRefType>(commitFlagMem.getType());
      if (!mt || mt.getRank() != 1 || !mt.getElementType().isInteger(32)) return mlir::failure();
    }

    const auto& qStrides = d.slot.inputs[static_cast<size_t>(o.outWeight)].strides;
    const auto& kStrides = d.slot.inputs[static_cast<size_t>(o.row)].strides;
    const auto& vStrides = d.slot.inputs[static_cast<size_t>(o.col)].strides;
    const auto& betaStrides = d.slot.inputs[static_cast<size_t>(o.beta)].strides;
    const auto& gateStrides = d.slot.inputs[static_cast<size_t>(o.decay)].strides;
    const auto& yStrides = d.slot.outputs[static_cast<size_t>(o.output)].strides;
    const auto& sOutStrides = d.slot.outputs[static_cast<size_t>(o.stateOut)].strides;
    if (qStrides.size() != 4 || kStrides.size() != 4 || vStrides.size() != 4 ||
        betaStrides.size() != 3 || gateStrides.size() != 3 || yStrides.size() != 4 || sOutStrides.size() != 4) {
      return mlir::failure();
    }

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::IntegerType i64Ty = rewriter.getI64Type();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(v)));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto divIdx = [&](mlir::Value a, int64_t dv) -> mlir::Value {
      return dv == 1 ? a : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, a, idxConst(dv)));
    };
    auto remIdx = [&](mlir::Value a, int64_t mv) -> mlir::Value {
      return rewriter.create<mlir::arith::RemUIOp>(loc, a, idxConst(mv));
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };
    auto mulExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b);
    };
    auto addExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b);
    };
    auto subExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::SubFOp>(exactLoc, a, b);
    };
    auto divExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::DivFOp>(exactLoc, a, b);
    };
    auto strideOffset = [&](mlir::Value base, const std::vector<LongType>& st,
                            const std::vector<mlir::Value>& coords) -> mlir::Value {
      mlir::Value acc = base;
      for (size_t i = 0; i < coords.size(); ++i) {
        if (st[i] == 0) continue;
        mlir::Value term = st[i] == 1 ? coords[i] : mulIdx(coords[i], idxConst(st[i]));
        acc = addIdx(acc, term);
      }
      return acc;
    };

    // Exact composeFastExpReproducible (KernelExprMath.cpp:2181-2198) in f32
    // under NoContraction (`exactLoc`).
    auto emitFastExpReproducibleF32 = [&](mlir::Value x) -> mlir::Value {
      const mlir::Value isNan = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::UNE, x, x);
      const mlir::Value pos88 = f32Const(88.0);
      const mlir::Value neg88 = f32Const(-88.0);
      const mlir::Value ltNeg = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OLT, x, neg88);
      const mlir::Value loClamped = rewriter.create<mlir::arith::SelectOp>(exactLoc, ltNeg, neg88, x);
      const mlir::Value gtPos = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGT, x, pos88);
      const mlir::Value clamped = rewriter.create<mlir::arith::SelectOp>(exactLoc, gtPos, pos88, loClamped);

      const mlir::Value scaled = mulExact(clamped, f32Const(static_cast<double>(math::kernel::kLog2E)));
      const mlir::Value geZero = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGE, scaled, f32Const(0.0));
      const mlir::Value bias = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, geZero, f32Const(0.5), f32Const(-0.5));
      const mlir::Value k = rewriter.create<mlir::math::TruncOp>(exactLoc, addExact(scaled, bias));
      const mlir::Value reduced = subExact(clamped, mulExact(k, f32Const(static_cast<double>(math::kernel::kLn2))));

      constexpr auto coeff = math::kernel::kExpCoefficients;
      const int degree = math::kernel::kExpFloatDegree;
      mlir::Value poly = f32Const(static_cast<double>(coeff[degree]));
      for (int i = degree - 1; i >= 0; --i) {
        poly = addExact(mulExact(poly, reduced), f32Const(static_cast<double>(coeff[i])));
      }

      // Exact 2^k for integer k in [-127, 127]: k == -127 => 2^-127 (0x00400000), else (k + 127) << 23.
      const mlir::IntegerType i32Ty = rewriter.getI32Type();
      auto ci32 = [&](int32_t v) -> mlir::Value {
        return rewriter.create<mlir::arith::ConstantOp>(exactLoc, i32Ty, rewriter.getI32IntegerAttr(v));
      };
      const mlir::Value ki = rewriter.create<mlir::arith::FPToSIOp>(exactLoc, i32Ty, k);
      const mlir::Value isMinK =
          rewriter.create<mlir::arith::CmpIOp>(exactLoc, mlir::arith::CmpIPredicate::eq, ki, ci32(-127));
      const mlir::Value normBits = rewriter.create<mlir::arith::ShLIOp>(
          exactLoc, rewriter.create<mlir::arith::AddIOp>(exactLoc, ki, ci32(127)), ci32(23));
      const mlir::Value powBits =
          rewriter.create<mlir::arith::SelectOp>(exactLoc, isMinK, ci32(0x00400000), normBits);
      const mlir::Value scale = rewriter.create<mlir::arith::BitcastOp>(exactLoc, f32Ty, powBits);
      return rewriter.create<mlir::arith::SelectOp>(exactLoc, isNan, x, mulExact(poly, scale));
    };

    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(gdrPlan.gridX), gdrPlan.blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value bx = launch.getBlockIds().x;
    const mlir::Value tid = launch.getThreadIds().x;
    // Always stage state in shState (zero-bank-conflict rLocal * 32 + tid) so
    // even singleStep reads stateIn from HBM only ONCE (instead of Pass 1 + Pass 2)
    // and checks S_126 stateSafe in that single load.
    const mlir::Value shState = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, rHalf * 32);
    const mlir::Value shK = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, R);
    const mlir::Value shQ = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, R);
    const mlir::Value shRed = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, chunks * 32);

    const mlir::Value c0 = idxConst(0);
    const mlir::Value c1 = idxConst(1);
    const mlir::Value c8 = idxConst(8);
    const mlir::Value c32 = idxConst(32);
    const mlir::Value rConst = idxConst(R);
    const mlir::Value rHalfConst = idxConst(rHalf);
    const mlir::Value chunksConst = idxConst(chunks);
    const mlir::Value zeroF = f32Const(0.0);
    const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::Value zeroI32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
    const mlir::Value shufW32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
    const mlir::Value shufOff8 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 8, 32);
    const mlir::Value shufOff16 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 16, 32);

    auto mulOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b), fast);
    };
    auto addOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b), fast);
    };
    auto andAcrossSplits = [&](mlir::Value flagI1) -> mlir::Value {
      if (!splitR) return flagI1;
      mlir::Value v = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, flagI1);
      if (rSplits == 4) {
        mlir::Value p8 = rewriter.create<mlir::gpu::ShuffleOp>(loc, v, shufOff8, shufW32, mlir::gpu::ShuffleMode::XOR)
                             .getShuffleResult();
        v = rewriter.create<mlir::arith::AndIOp>(loc, v, p8);
      }
      mlir::Value p16 = rewriter.create<mlir::gpu::ShuffleOp>(loc, v, shufOff16, shufW32, mlir::gpu::ShuffleMode::XOR)
                            .getShuffleResult();
      v = rewriter.create<mlir::arith::AndIOp>(loc, v, p16);
      return rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, v, zeroI32);
    };
    auto andAcrossWarp = [&](mlir::Value flagI1) -> mlir::Value {
      mlir::Value v = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, flagI1);
      for (int32_t off : {16, 8, 4, 2, 1}) {
        mlir::Value offV = rewriter.create<mlir::arith::ConstantIntOp>(loc, off, 32);
        mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(loc, v, offV, shufW32, mlir::gpu::ShuffleMode::XOR)
                               .getShuffleResult();
        v = rewriter.create<mlir::arith::AndIOp>(loc, v, peer);
      }
      return rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, v, zeroI32);
    };

    // Every workgroup covers colTile consecutive columns of ONE (b, h) pair,
    // split across rSplits chunks of R (rSplits in {1, 2, 4}).
    const mlir::Value bh = divIdx(bx, C / colTile);
    const mlir::Value colBlock = remIdx(bx, C / colTile);
    const mlir::Value lane = splitR ? remIdx(tid, colTile) : tid;
    const mlir::Value half = splitR ? divIdx(tid, colTile) : c0;
    const mlir::Value rStart = splitR ? mulIdx(half, rHalfConst) : c0;
    const mlir::Value col = addIdx(mulIdx(colBlock, idxConst(colTile)), lane);
    const mlir::Value h = remIdx(bh, c.heads);
    const mlir::Value b = divIdx(bh, c.heads);
    const mlir::Value hq = c.qkGroup > 1 ? divIdx(h, c.qkGroup) : h;

    const mlir::Value qOff = loadArgOffset(o.outWeight);
    const mlir::Value kOff = loadArgOffset(o.row);
    const mlir::Value vOff = loadArgOffset(o.col);
    const mlir::Value betaOff = loadArgOffset(o.beta);
    const mlir::Value gateOff = loadArgOffset(o.decay);
    const mlir::Value yOff = loadArgOffset(static_cast<int64_t>(numInputs + o.output));
    const mlir::Value sOutOff = loadArgOffset(static_cast<int64_t>(numInputs + o.stateOut));
    const mlir::Value sInOff = o.stateIn >= 0 ? loadArgOffset(o.stateIn) : c0;
    const mlir::Value prefixOff = o.prefix >= 0 ? loadArgOffset(static_cast<int64_t>(numInputs + o.prefix)) : c0;

    mlir::Value actualLenI64;
    if (o.actualLen >= 0) {
      const mlir::Value lenOff = loadArgOffset(o.actualLen);
      mlir::Value rawLen = rewriter.create<mlir::memref::LoadOp>(loc, actualLenMem, mlir::ValueRange{lenOff});
      actualLenI64 = actualLenElemTy.isInteger(64)
                         ? rawLen
                         : mlir::Value(rewriter.create<mlir::arith::ExtSIOp>(loc, i64Ty, rawLen));
    }

    mlir::Value sInBase = c0;
    int64_t sInRStride = 0;
    if (o.stateIn >= 0) {
      const auto& sInStrides = d.slot.inputs[static_cast<size_t>(o.stateIn)].strides;
      sInBase = strideOffset(sInOff, {sInStrides[0], sInStrides[1], sInStrides[3]}, {b, h, col});
      sInRStride = sInStrides[2];
    }
    const mlir::Value sOutBase = strideOffset(sOutOff, {sOutStrides[0], sOutStrides[1], sOutStrides[3]}, {b, h, col});
    const int64_t sOutRStride = sOutStrides[2];

    mlir::Value doCommit;
    if (o.commitFlag >= 0 && o.stateIn >= 0) {
      const mlir::Value flagOff = loadArgOffset(o.commitFlag);
      const mlir::Value flagVal = rewriter.create<mlir::memref::LoadOp>(loc, commitFlagMem, mlir::ValueRange{flagOff});
      doCommit = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, flagVal, zeroI32);
    }

    // Seed shState[rLocal * 32 + tid] once from stateIn (or 0.0) and check
    // stateSafe (all elements 0 or >= 2^-44, biased exp >= 83) in the same pass.
    mlir::Value initStateSafe = trueI1;
    {
      auto initLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, rHalfConst, c1, mlir::ValueRange{trueI1});
      rewriter.setInsertionPointToStart(initLoop.getBody());
      const mlir::Value rLocal = initLoop.getInductionVar();
      const mlir::Value r = splitR ? addIdx(rStart, rLocal) : rLocal;
      mlir::Value val = zeroF;
      mlir::Value nextSafe = initLoop.getRegionIterArg(0);
      if (o.stateIn >= 0) {
        mlir::Value addr = sInRStride == 0 ? sInBase : addIdx(sInBase, mulIdx(r, idxConst(sInRStride)));
        mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, stateInMem, mlir::ValueRange{addr});
        val = widen(raw, stateInElemTy);
        if (stateInElemTy == f32Ty) {
          nextSafe = rewriter.create<mlir::arith::AndIOp>(loc, nextSafe, emitIsSafeF32(rewriter, loc, val, 91u));
        }
      }
      const mlir::Value shIdx = addIdx(mulIdx(rLocal, c32), tid);
      rewriter.create<mlir::memref::StoreOp>(loc, val, shState, mlir::ValueRange{shIdx});
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextSafe});
      rewriter.setInsertionPointAfter(initLoop);
      initStateSafe = andAcrossSplits(initLoop.getResult(0));
    }

    auto reduceShRed = [&](bool fast) -> mlir::Value {
      for (int64_t active = chunks; active > 1; active >>= 1) {
        const int64_t pairs = active >> 1;
        for (int64_t i = 0; i < pairs; ++i) {
          const mlir::Value i0 = addIdx(idxConst((2 * i) * 32), tid);
          const mlir::Value i1 = addIdx(idxConst((2 * i + 1) * 32), tid);
          const mlir::Value v0 = rewriter.create<mlir::memref::LoadOp>(loc, shRed, mlir::ValueRange{i0});
          const mlir::Value v1 = rewriter.create<mlir::memref::LoadOp>(loc, shRed, mlir::ValueRange{i1});
          const mlir::Value sum = addOpt(v0, v1, fast);
          rewriter.create<mlir::memref::StoreOp>(loc, sum, shRed, mlir::ValueRange{addIdx(idxConst(i * 32), tid)});
        }
      }
      return rewriter.create<mlir::memref::LoadOp>(loc, shRed, mlir::ValueRange{tid});
    };

    auto combineHalvesIfSplit = [&](mlir::Value partVal, bool fast) -> mlir::Value {
      if (!splitR) return partVal;
      mlir::Value acc = partVal;
      if (rSplits == 4) {
        const mlir::Value peer8 =
            rewriter.create<mlir::gpu::ShuffleOp>(loc, acc, shufOff8, shufW32, mlir::gpu::ShuffleMode::XOR)
                .getShuffleResult();
        acc = addOpt(acc, peer8, fast);
      }
      const mlir::Value peer16 =
          rewriter.create<mlir::gpu::ShuffleOp>(loc, acc, shufOff16, shufW32, mlir::gpu::ShuffleMode::XOR)
              .getShuffleResult();
      return addOpt(acc, peer16, fast);
    };

    auto loadPreState = [&](mlir::Value rLocal, mlir::Value /*r*/) -> mlir::Value {
      return rewriter.create<mlir::memref::LoadOp>(loc, shState, mlir::ValueRange{addIdx(mulIdx(rLocal, c32), tid)});
    };

    mlir::scf::ForOp tLoop;
    mlir::Value t = c0;
    mlir::Value stateSafe = initStateSafe;
    if (!singleStep) {
      tLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, idxConst(c.seqLen), c1, mlir::ValueRange{initStateSafe});
      rewriter.setInsertionPointToStart(tLoop.getBody());
      t = tLoop.getInductionVar();
      stateSafe = tLoop.getRegionIterArg(0);
    }

    // Cooperatively load K[b, t, hq, 0..R-1] and Q[b, t, hq, 0..R-1] into shK/shQ
    // and track kqSafe (all elements 0 or >= 2^-26, biased exp >= 101).
    mlir::Value kqSafe = trueI1;
    {
      const mlir::Value kBase = strideOffset(kOff, {kStrides[0], kStrides[1], kStrides[2]}, {b, t, hq});
      const mlir::Value qBase = strideOffset(qOff, {qStrides[0], qStrides[1], qStrides[2]}, {b, t, hq});
      const int64_t kRStride = kStrides[3];
      const int64_t qRStride = qStrides[3];
      auto loadKQ = rewriter.create<mlir::scf::ForOp>(loc, tid, rConst, c32, mlir::ValueRange{trueI1});
      rewriter.setInsertionPointToStart(loadKQ.getBody());
      const mlir::Value r = loadKQ.getInductionVar();
      const mlir::Value kAddr = kRStride == 1 ? addIdx(kBase, r) : addIdx(kBase, mulIdx(r, idxConst(kRStride)));
      const mlir::Value qAddr = qRStride == 1 ? addIdx(qBase, r) : addIdx(qBase, mulIdx(r, idxConst(qRStride)));
      const mlir::Value kVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, kMem, mlir::ValueRange{kAddr}), kElemTy);
      const mlir::Value qVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, qMem, mlir::ValueRange{qAddr}), qElemTy);
      rewriter.create<mlir::memref::StoreOp>(loc, kVal, shK, mlir::ValueRange{r});
      rewriter.create<mlir::memref::StoreOp>(loc, qVal, shQ, mlir::ValueRange{r});
      mlir::Value nextSafe = loadKQ.getRegionIterArg(0);
      if (kElemTy == f32Ty) {
        nextSafe = rewriter.create<mlir::arith::AndIOp>(loc, nextSafe, emitIsSafeF32(rewriter, loc, kVal, 103u));
      }
      if (qElemTy == f32Ty) {
        nextSafe = rewriter.create<mlir::arith::AndIOp>(loc, nextSafe, emitIsSafeF32(rewriter, loc, qVal, 103u));
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextSafe});
      rewriter.setInsertionPointAfter(loadKQ);
      kqSafe = andAcrossWarp(loadKQ.getResult(0));
      rewriter.create<mlir::gpu::BarrierOp>(loc);
    }

    // Load gate, beta, v for (b, t, h, col) and compute decay = fastExpReproducible(gate).
    const mlir::Value gateAddr = strideOffset(gateOff, gateStrides, {b, t, h});
    const mlir::Value betaAddr = strideOffset(betaOff, betaStrides, {b, t, h});
    const mlir::Value vAddr = strideOffset(vOff, vStrides, {b, t, h, col});
    const mlir::Value gateVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, gateMem, mlir::ValueRange{gateAddr}), gateElemTy);
    const mlir::Value betaVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, betaMem, mlir::ValueRange{betaAddr}), betaElemTy);
    const mlir::Value vVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, vMem, mlir::ValueRange{vAddr}), vElemTy);
    const mlir::Value decay = emitFastExpReproducibleF32(gateVal);

    // Pass 1: prediction = pairwise_sum_r(shK[r] * state_pre[r, col]) in 8-way chunks.
    // Under pass1Safe (kqSafe >= 2^-26 && stateSafe >= 2^-28), every product is
    // 0 or >= 2^-54 >> 2^-102 (in S_126), so the entire pairwise reduction stays in S_126.
    const mlir::Value pass1Safe = rewriter.create<mlir::arith::AndIOp>(loc, kqSafe, stateSafe);
    auto emitPass1 = [&](bool fast) -> mlir::Value {
      auto predLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, chunksConst, c1);
      rewriter.setInsertionPointToStart(predLoop.getBody());
      const mlir::Value g = predLoop.getInductionVar();
      const mlir::Value rLocalBase = mulIdx(g, c8);
      const mlir::Value rBase = splitR ? addIdx(rStart, rLocalBase) : rLocalBase;
      mlir::Value p[8];
      for (int j = 0; j < 8; ++j) {
        const mlir::Value rLocal = j == 0 ? rLocalBase : addIdx(rLocalBase, idxConst(j));
        const mlir::Value r = j == 0 ? rBase : addIdx(rBase, idxConst(j));
        const mlir::Value kv = rewriter.create<mlir::memref::LoadOp>(loc, shK, mlir::ValueRange{r});
        const mlir::Value sv = loadPreState(rLocal, r);
        p[j] = mulOpt(kv, sv, fast);
      }
      const mlir::Value s01 = addOpt(p[0], p[1], fast);
      const mlir::Value s23 = addOpt(p[2], p[3], fast);
      const mlir::Value s45 = addOpt(p[4], p[5], fast);
      const mlir::Value s67 = addOpt(p[6], p[7], fast);
      const mlir::Value cSum = addOpt(addOpt(s01, s23, fast), addOpt(s45, s67, fast), fast);
      rewriter.create<mlir::memref::StoreOp>(loc, cSum, shRed, mlir::ValueRange{addIdx(mulIdx(g, c32), tid)});
      rewriter.setInsertionPointAfter(predLoop);
      return combineHalvesIfSplit(reduceShRed(fast), fast);
    };
    auto ifP1 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, pass1Safe, /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifP1.thenBlock());
      rewriter.create<mlir::scf::YieldOp>(loc, emitPass1(/*fast=*/true));
    }
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifP1.elseBlock());
      rewriter.create<mlir::scf::YieldOp>(loc, emitPass1(/*fast=*/false));
    }
    const mlir::Value prediction = ifP1.getResult(0);
    const mlir::Value colVec = mulExact(betaVal, subExact(vVal, mulExact(decay, prediction)));

    mlir::Value live;
    mlir::Value checkpoint;
    if (o.actualLen >= 0) {
      const mlir::Value tI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, t);
      live = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, tI64, actualLenI64);
      if (o.prefix >= 0) {
        const mlir::Value nextI64 = rewriter.create<mlir::arith::AddIOp>(
            loc, tI64, rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 64));
        checkpoint = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, nextI64, actualLenI64);
      }
    }

    // Pass 2: fused state update + output pairwise 8-way accumulation.
    // Under pass2Safe (|state| >= 2^-36 [91u], |k|,|q| >= 2^-24 [103u], |decay| >= 2^-20 [107u], |colVec| >= 2^-32 [95u]):
    //   decay * pre >= 2^-56 (S_79), kv * colVec >= 2^-56 (S_79) => post in S_79
    //   => qv * post >= 2^-103 (S_126) => pairwise y closed in S_126.
    mlir::Value prefBase = c0;
    int64_t prefRStride = 0;
    if (o.prefix >= 0) {
      const auto& pStrides = d.slot.outputs[static_cast<size_t>(o.prefix)].strides;
      prefBase = strideOffset(prefixOff, {pStrides[0], pStrides[1], pStrides[2], pStrides[4]}, {t, b, h, col});
      prefRStride = pStrides[3];
    }
    const mlir::Value decayAndColSafe = rewriter.create<mlir::arith::AndIOp>(
        loc, emitIsSafeF32(rewriter, loc, decay, 107u), emitIsSafeF32(rewriter, loc, colVec, 95u));
    const mlir::Value pass2Safe = rewriter.create<mlir::arith::AndIOp>(loc, pass1Safe, decayAndColSafe);
    auto emitPass2 = [&](bool fast) -> std::pair<mlir::Value, mlir::Value> {
      auto updLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, chunksConst, c1, mlir::ValueRange{trueI1});
      rewriter.setInsertionPointToStart(updLoop.getBody());
      const mlir::Value g = updLoop.getInductionVar();
      const mlir::Value rLocalBase = mulIdx(g, c8);
      const mlir::Value rBase = splitR ? addIdx(rStart, rLocalBase) : rLocalBase;
      mlir::Value postVals[8];
      mlir::Value rVals[8];
      mlir::Value qProd[8];
      mlir::Value nextSafe = updLoop.getRegionIterArg(0);
      for (int j = 0; j < 8; ++j) {
        const mlir::Value rLocal = j == 0 ? rLocalBase : addIdx(rLocalBase, idxConst(j));
        const mlir::Value r = j == 0 ? rBase : addIdx(rBase, idxConst(j));
        rVals[j] = r;
        const mlir::Value pre = loadPreState(rLocal, r);
        const mlir::Value kv = rewriter.create<mlir::memref::LoadOp>(loc, shK, mlir::ValueRange{r});
        const mlir::Value qv = rewriter.create<mlir::memref::LoadOp>(loc, shQ, mlir::ValueRange{r});
        mlir::Value post = addOpt(mulOpt(decay, pre, fast), mulOpt(kv, colVec, fast), fast);
        if (o.actualLen >= 0) {
          post = rewriter.create<mlir::arith::SelectOp>(exactLoc, live, post, pre);
        }
        postVals[j] = post;
        if (!singleStep) {
          nextSafe = rewriter.create<mlir::arith::AndIOp>(loc, nextSafe, emitIsSafeF32(rewriter, loc, post, 91u));
        }
        if (singleStep) {
          const mlir::Value outAddr = sOutRStride == 0 ? sOutBase : addIdx(sOutBase, mulIdx(r, idxConst(sOutRStride)));
          rewriter.create<mlir::memref::StoreOp>(loc, narrow(post, stateOutElemTy), stateOutMem, mlir::ValueRange{outAddr});
        } else {
          rewriter.create<mlir::memref::StoreOp>(loc, post, shState, mlir::ValueRange{addIdx(mulIdx(rLocal, c32), tid)});
        }
        qProd[j] = mulOpt(qv, post, fast);
      }
      if (singleStep && o.commitFlag >= 0 && o.stateIn >= 0) {
        auto ifC = rewriter.create<mlir::scf::IfOp>(loc, doCommit, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(ifC.thenBlock());
        for (int j = 0; j < 8; ++j) {
          const mlir::Value inAddr = sInRStride == 0 ? sInBase : addIdx(sInBase, mulIdx(rVals[j], idxConst(sInRStride)));
          rewriter.create<mlir::memref::StoreOp>(loc, narrow(postVals[j], stateInElemTy), stateInMem, mlir::ValueRange{inAddr});
        }
        rewriter.setInsertionPointAfter(ifC);
      }
      if (o.prefix >= 0) {
        auto ifPref = rewriter.create<mlir::scf::IfOp>(loc, checkpoint, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(ifPref.thenBlock());
        for (int j = 0; j < 8; ++j) {
          const mlir::Value pAddr = prefRStride == 0 ? prefBase : addIdx(prefBase, mulIdx(rVals[j], idxConst(prefRStride)));
          rewriter.create<mlir::memref::StoreOp>(loc, narrow(postVals[j], prefixElemTy), prefixMem, mlir::ValueRange{pAddr});
        }
        rewriter.setInsertionPointAfter(ifPref);
      }
      const mlir::Value s01 = addOpt(qProd[0], qProd[1], fast);
      const mlir::Value s23 = addOpt(qProd[2], qProd[3], fast);
      const mlir::Value s45 = addOpt(qProd[4], qProd[5], fast);
      const mlir::Value s67 = addOpt(qProd[6], qProd[7], fast);
      const mlir::Value cSum = addOpt(addOpt(s01, s23, fast), addOpt(s45, s67, fast), fast);
      rewriter.create<mlir::memref::StoreOp>(loc, cSum, shRed, mlir::ValueRange{addIdx(mulIdx(g, c32), tid)});
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextSafe});
      rewriter.setInsertionPointAfter(updLoop);
      const mlir::Value yOut = combineHalvesIfSplit(reduceShRed(fast), fast);
      const mlir::Value nextStSafe = singleStep ? trueI1 : andAcrossSplits(updLoop.getResult(0));
      return {yOut, nextStSafe};
    };
    auto ifP2 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty, rewriter.getI1Type()}, pass2Safe,
                                                 /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifP2.thenBlock());
      auto res = emitPass2(/*fast=*/true);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res.first, res.second});
    }
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifP2.elseBlock());
      auto res = emitPass2(/*fast=*/false);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res.first, res.second});
    }
    const mlir::Value yVal = ifP2.getResult(0);
    const mlir::Value nextStateSafe = ifP2.getResult(1);
    const mlir::Value yAddr = strideOffset(yOff, yStrides, {b, t, h, col});
    if (splitR) {
      const mlir::Value isHalf0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, half, c0);
      auto ifH0 = rewriter.create<mlir::scf::IfOp>(loc, isHalf0, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(ifH0.thenBlock());
      rewriter.create<mlir::memref::StoreOp>(loc, narrow(yVal, yElemTy), yMem, mlir::ValueRange{yAddr});
      rewriter.setInsertionPointAfter(ifH0);
    } else {
      rewriter.create<mlir::memref::StoreOp>(loc, narrow(yVal, yElemTy), yMem, mlir::ValueRange{yAddr});
    }

    if (!singleStep) {
      rewriter.create<mlir::gpu::BarrierOp>(loc);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextStateSafe});
      rewriter.setInsertionPointAfter(tLoop);

      // Store final stateOut[b, h, r, col] once (and commit to stateIn if commitFlag != 0).
      auto storeOut = rewriter.create<mlir::scf::ForOp>(loc, c0, rHalfConst, c1);
      rewriter.setInsertionPointToStart(storeOut.getBody());
      const mlir::Value rLocal = storeOut.getInductionVar();
      const mlir::Value r = splitR ? addIdx(rStart, rLocal) : rLocal;
      const mlir::Value finalVal = rewriter.create<mlir::memref::LoadOp>(
          loc, shState, mlir::ValueRange{addIdx(mulIdx(rLocal, c32), tid)});
      const mlir::Value outAddr = sOutRStride == 0 ? sOutBase : addIdx(sOutBase, mulIdx(r, idxConst(sOutRStride)));
      rewriter.create<mlir::memref::StoreOp>(loc, narrow(finalVal, stateOutElemTy), stateOutMem, mlir::ValueRange{outAddr});
      if (o.commitFlag >= 0 && o.stateIn >= 0) {
        auto ifC = rewriter.create<mlir::scf::IfOp>(loc, doCommit, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(ifC.thenBlock());
        const mlir::Value inAddr = sInRStride == 0 ? sInBase : addIdx(sInBase, mulIdx(r, idxConst(sInRStride)));
        rewriter.create<mlir::memref::StoreOp>(loc, narrow(finalVal, stateInElemTy), stateInMem, mlir::ValueRange{inAddr});
        rewriter.setInsertionPointAfter(ifC);
      }
      rewriter.setInsertionPointAfter(storeOut);
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Subgroup-shuffle + register-cached single-barrier SPIR-V lowering for
/// rms_norm (cols <= 1024, FLOAT32 compute, 32-lane subgroups, 256-lane block).
///
/// Replaces the 8-barrier workgroup reduction and double global load of x with
/// 1-4 register-cached elements per thread, 5-step warp xor shuffle, 8-float
/// sWarp + 1 single gpu.barrier, 3-step cross-warp xor shuffle + idx broadcast,
/// and exact composeRoundedSqrt (KernelExprMath.cpp:2237-2261).
class VulkanFastRmsNormToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanFastRmsNormToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    if (d.row == nullptr ||
        (d.row->normExpansion != kernelspec::NormExpansion::RMS_NORM &&
         d.row->normExpansion != kernelspec::NormExpansion::SKIP_RMS_NORM)) {
      return mlir::failure();
    }
    const bool isSkip = (d.row->normExpansion == kernelspec::NormExpansion::SKIP_RMS_NORM);
    const kernelspec::NormContract& c = d.norm;
    if (!c.supported() || c.accumulatorType != DataType::FLOAT32) return mlir::failure();
    if (!d.slot.device.subgroups || d.slot.device.subgroupSize != 32) return mlir::failure();
    if (c.axes.size() != 1 || !c.paramOutSlots.empty() || c.scalars.empty()) return mlir::failure();
    if (!isSkip && (c.params.size() > 1 || c.hiddenSlot >= 0)) return mlir::failure();
    if (isSkip && (c.params.size() < 2 || c.params.size() > 3)) return mlir::failure();

    const int xInputIdx = kernelspec::dispatchInputOf(d, c.dataSrc);
    const int outIdx = kernelspec::dispatchOutputOf(d, c.outSlot);
    if (xInputIdx < 0 || outIdx < 0) return mlir::failure();
    const int skipInputIdx = isSkip ? kernelspec::dispatchInputOf(d, c.params[0].src) : -1;
    if (isSkip && skipInputIdx < 0) return mlir::failure();
    const bool hasGamma = isSkip ? true : !c.params.empty();
    const int gammaParamIdx = isSkip ? 1 : 0;
    const int gammaInputIdx = hasGamma ? kernelspec::dispatchInputOf(d, c.params[static_cast<size_t>(gammaParamIdx)].src) : -1;
    if (hasGamma && gammaInputIdx < 0) return mlir::failure();
    const bool hasBias = isSkip && c.params.size() == 3;
    const int biasInputIdx = hasBias ? kernelspec::dispatchInputOf(d, c.params[2].src) : -1;
    if (hasBias && biasInputIdx < 0) return mlir::failure();
    const bool hasHidden = isSkip && c.hiddenSlot >= 0;
    const int hiddenOutIdx = hasHidden ? kernelspec::dispatchOutputOf(d, c.hiddenSlot) : -1;
    if (hasHidden && hiddenOutIdx < 0) return mlir::failure();

    const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(xInputIdx)];
    const kernelspec::SlotOperand& outOp = d.slot.outputs[static_cast<size_t>(outIdx)];
    const int rank = static_cast<int>(xOp.shape.size());
    if (rank < 1 || c.axes[0] != rank - 1 || static_cast<int>(outOp.shape.size()) != rank ||
        static_cast<int>(xOp.strides.size()) != rank || static_cast<int>(outOp.strides.size()) != rank) {
      return mlir::failure();
    }
    const int64_t cols = xOp.shape[static_cast<size_t>(rank - 1)];
    if (cols <= 0 || cols > 1024 || xOp.strides[static_cast<size_t>(rank - 1)] != 1 ||
        outOp.strides[static_cast<size_t>(rank - 1)] != 1) {
      return mlir::failure();
    }
    if (isSkip) {
      const kernelspec::SlotOperand& sOp = d.slot.inputs[static_cast<size_t>(skipInputIdx)];
      if (sOp.shape != xOp.shape || static_cast<int>(sOp.strides.size()) != rank ||
          sOp.strides[static_cast<size_t>(rank - 1)] != 1) {
        return mlir::failure();
      }
    }
    if (hasHidden) {
      const kernelspec::SlotOperand& hOp = d.slot.outputs[static_cast<size_t>(hiddenOutIdx)];
      if (hOp.shape != xOp.shape || static_cast<int>(hOp.strides.size()) != rank ||
          hOp.strides[static_cast<size_t>(rank - 1)] != 1) {
        return mlir::failure();
      }
    }
    if (hasGamma) {
      if (c.params[static_cast<size_t>(gammaParamIdx)].axis != rank - 1) return mlir::failure();
      const kernelspec::SlotOperand& gOp = d.slot.inputs[static_cast<size_t>(gammaInputIdx)];
      if (gOp.shape.size() != 1 || gOp.shape[0] != cols || gOp.strides.size() != 1) return mlir::failure();
    }
    if (hasBias) {
      if (c.params[2].axis != rank - 1) return mlir::failure();
      const kernelspec::SlotOperand& bOp = d.slot.inputs[static_cast<size_t>(biasInputIdx)];
      if (bOp.shape.size() != 1 || bOp.shape[0] != cols || bOp.strides.size() != 1) return mlir::failure();
    }

    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::KernelStages& stages = cached->stages;
    if (!stages.ok() || stages.stages.size() != 1) return mlir::failure();
    const kernelspec::KernelStage& stage = stages.stages[0];
    if (!stage.scratch.empty() || stage.lanes != 256 || !stage.rowExtents.empty() || stage.rows <= 0) {
      return mlir::failure();
    }
    const VulkanRowSchedule sched = vulkanStageSchedule(stage.rows, stage.lanes, d.slot.device, false);
    if (sched.blockSize != 256 || sched.lanesPerRow != 256 || sched.rowsPerGroup != 1 || sched.gridStrides()) {
      return mlir::failure();
    }

    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };
    mlir::Value xMem = func.getArgument(static_cast<unsigned>(xInputIdx));
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(numInputs + outIdx));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs));
    mlir::FloatType xElemTy = check1DFloat(xMem);
    mlir::FloatType outElemTy = check1DFloat(outMem);
    auto offTy = llvm::dyn_cast<mlir::MemRefType>(offsetsMem.getType());
    if (!xElemTy || !outElemTy || !offTy || offTy.getRank() != 1) return mlir::failure();
    mlir::Value gammaMem, skipMem, biasMem, hiddenOutMem;
    mlir::FloatType gammaElemTy, skipElemTy, biasElemTy, hiddenOutElemTy;
    if (isSkip) {
      skipMem = func.getArgument(static_cast<unsigned>(skipInputIdx));
      skipElemTy = check1DFloat(skipMem);
      if (!skipElemTy) return mlir::failure();
    }
    if (hasGamma) {
      gammaMem = func.getArgument(static_cast<unsigned>(gammaInputIdx));
      gammaElemTy = check1DFloat(gammaMem);
      if (!gammaElemTy) return mlir::failure();
    }
    if (hasBias) {
      biasMem = func.getArgument(static_cast<unsigned>(biasInputIdx));
      biasElemTy = check1DFloat(biasMem);
      if (!biasElemTy) return mlir::failure();
    }
    if (hasHidden) {
      hiddenOutMem = func.getArgument(static_cast<unsigned>(numInputs + hiddenOutIdx));
      hiddenOutElemTy = check1DFloat(hiddenOutMem);
      if (!hiddenOutElemTy) return mlir::failure();
    }

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(v)));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto divIdx = [&](mlir::Value a, int64_t dv) -> mlir::Value {
      return dv == 1 ? a : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, a, idxConst(dv)));
    };
    auto remIdx = [&](mlir::Value a, int64_t mv) -> mlir::Value {
      return rewriter.create<mlir::arith::RemUIOp>(loc, a, idxConst(mv));
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };
    auto mulExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b);
    };
    auto addExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b);
    };
    auto subExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::SubFOp>(exactLoc, a, b);
    };
    auto divExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::DivFOp>(exactLoc, a, b);
    };

    // Exact composeRoundedSqrt (KernelExprMath.cpp:2237-2261) in f32 so even
    // mobile GPUs without IEEE-rounded spirv.GL.Sqrt remain bit-exact.
    auto emitRoundedSqrtF32 = [&](mlir::Value x) -> mlir::Value {
      const double bound = std::ldexp(1.0, 60);
      const double lift = std::ldexp(1.0, 64);
      const double liftRoot = std::ldexp(1.0, -32);
      const mlir::Value posInf = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getFloatAttr(f32Ty, llvm::APFloat::getInf(f32Ty.getFloatSemantics(), false)));
      const mlir::Value zeroF = f32Const(0.0);
      const mlir::Value oneF = f32Const(1.0);
      const mlir::Value gtZero = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, zeroF);
      const mlir::Value ltInf = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, posInf);
      const mlir::Value general = rewriter.create<mlir::arith::AndIOp>(exactLoc, gtZero, ltInf);
      const mlir::Value small = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, f32Const(1.0 / bound));
      const mlir::Value large = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, f32Const(bound));
      const mlir::Value scale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(lift),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0 / lift), oneF));
      const mlir::Value unscale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(liftRoot),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0 / liftRoot), oneF));
      const mlir::Value m = mulExact(x, scale);
      const mlir::Value s0 = rewriter.create<mlir::math::SqrtOp>(exactLoc, m);
      const mlir::Value negS0 = rewriter.create<mlir::arith::NegFOp>(exactLoc, s0);
      const mlir::Value rem = rewriter.create<mlir::math::FmaOp>(exactLoc, negS0, s0, m);
      const mlir::Value s1 = addExact(s0, divExact(rem, mulExact(s0, f32Const(2.0))));
      const double phi = std::ldexp(1.0, -24) * (1.0 + std::ldexp(1.0, -23));
      const mlir::Value step = mulExact(s1, f32Const(phi));
      const mlir::Value up = addExact(s1, step);
      const mlir::Value down = subExact(s1, step);
      const mlir::Value negM = rewriter.create<mlir::arith::NegFOp>(exactLoc, m);
      const mlir::Value goUp = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OLT,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, up, negM), zeroF);
      const mlir::Value goDown = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGE,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, down, negM), zeroF);
      const mlir::Value rooted = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, goUp, up, rewriter.create<mlir::arith::SelectOp>(exactLoc, goDown, down, s1));
      const mlir::Value fallback = rewriter.create<mlir::math::SqrtOp>(exactLoc, x);
      return rewriter.create<mlir::arith::SelectOp>(exactLoc, general, mulExact(rooted, unscale), fallback);
    };

    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(sched.gridX), 256);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value rowId = launch.getBlockIds().x;
    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value sWarp = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, 8);
    const mlir::Value c0 = idxConst(0);
    const mlir::Value colsIdx = idxConst(cols);
    const mlir::Value zeroF = f32Const(0.0);

    // Compute row base address for x and out (fast path for row-contiguous).
    auto computeRowBase = [&](int64_t argOrdinal, const kernelspec::SlotOperand& oper) -> mlir::Value {
      mlir::Value base = loadArgOffset(argOrdinal);
      if (rank == 1) return base;
      bool contiguous = true;
      int64_t expectedStride = cols;
      for (int dIdx = rank - 2; dIdx >= 0; --dIdx) {
        if (oper.shape[static_cast<size_t>(dIdx)] > 1 && oper.strides[static_cast<size_t>(dIdx)] != expectedStride) {
          contiguous = false;
          break;
        }
        expectedStride *= oper.shape[static_cast<size_t>(dIdx)];
      }
      if (contiguous) return addIdx(base, mulIdx(rowId, idxConst(cols)));
      mlir::Value rem = rowId;
      for (int dIdx = rank - 2; dIdx >= 0; --dIdx) {
        const int64_t ext = oper.shape[static_cast<size_t>(dIdx)];
        mlir::Value coord = ext == 1 ? c0 : remIdx(rem, ext);
        if (ext > 1) rem = divIdx(rem, ext);
        const int64_t st = oper.strides[static_cast<size_t>(dIdx)];
        if (ext > 1 && st != 0) base = addIdx(base, st == 1 ? coord : mulIdx(coord, idxConst(st)));
      }
      return base;
    };

    const mlir::Value xRowBase = computeRowBase(xInputIdx, xOp);
    const mlir::Value outRowBase = computeRowBase(static_cast<int64_t>(numInputs + outIdx), outOp);
    const mlir::Value skipRowBase =
        isSkip ? computeRowBase(skipInputIdx, d.slot.inputs[static_cast<size_t>(skipInputIdx)]) : c0;
    const mlir::Value hiddenRowBase =
        hasHidden ? computeRowBase(static_cast<int64_t>(numInputs + hiddenOutIdx),
                                   d.slot.outputs[static_cast<size_t>(hiddenOutIdx)])
                  : c0;
    const mlir::Value gammaOff = hasGamma ? loadArgOffset(gammaInputIdx) : c0;
    const int64_t gammaStride = hasGamma ? d.slot.inputs[static_cast<size_t>(gammaInputIdx)].strides[0] : 0;
    const mlir::Value biasOff = hasBias ? loadArgOffset(biasInputIdx) : c0;
    const int64_t biasStride = hasBias ? d.slot.inputs[static_cast<size_t>(biasInputIdx)].strides[0] : 0;

    // Step 1: Load 1..4 elements into registers (forming residual v = x + skip [+ bias]
    // for skip_rms_norm and storing hiddenOut if present) and accumulate sum(v^2).
    const int64_t nRegs = (cols + 255) / 256;
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::Value w32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 32, 32);
    const mlir::Value zeroI32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
    const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
    auto mulOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b), fast);
    };
    auto addOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b), fast);
    };
    auto emitLoadElem = [&](mlir::Value c) -> mlir::Value {
      mlir::Value xRaw = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{addIdx(xRowBase, c)});
      mlir::Value xv = widen(xRaw, xElemTy);
      if (!isSkip) return xv;
      mlir::Value sRaw = rewriter.create<mlir::memref::LoadOp>(loc, skipMem, mlir::ValueRange{addIdx(skipRowBase, c)});
      mlir::Value sv = widen(sRaw, skipElemTy);
      mlir::Value bv;
      if (hasBias) {
        const mlir::Value bAddr = biasStride == 1 ? addIdx(biasOff, c) : addIdx(biasOff, mulIdx(c, idxConst(biasStride)));
        mlir::Value bRaw = rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr});
        bv = widen(bRaw, biasElemTy);
      }
      mlir::Value res;
      if (xElemTy == f32Ty || skipElemTy == f32Ty || (hasBias && biasElemTy == f32Ty)) {
        mlir::Value addSafe = trueI1;
        if (xElemTy == f32Ty) addSafe = rewriter.create<mlir::arith::AndIOp>(loc, addSafe, emitIsSafeF32(rewriter, loc, xv, 76u));
        if (skipElemTy == f32Ty) addSafe = rewriter.create<mlir::arith::AndIOp>(loc, addSafe, emitIsSafeF32(rewriter, loc, sv, 76u));
        if (hasBias && biasElemTy == f32Ty) {
          addSafe = rewriter.create<mlir::arith::AndIOp>(loc, addSafe, emitIsSafeF32(rewriter, loc, bv, 76u));
        }
        auto ifAdd = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, addSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifAdd.thenBlock());
          mlir::Value r = addOpt(xv, sv, /*fast=*/true);
          if (hasBias) r = addOpt(r, bv, /*fast=*/true);
          rewriter.create<mlir::scf::YieldOp>(loc, r);
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifAdd.elseBlock());
          mlir::Value r = addOpt(xv, sv, /*fast=*/false);
          if (hasBias) r = addOpt(r, bv, /*fast=*/false);
          rewriter.create<mlir::scf::YieldOp>(loc, r);
        }
        res = ifAdd.getResult(0);
      } else {
        res = addExact(xv, sv);
        if (hasBias) res = addExact(res, bv);
      }
      if (hasHidden) {
        rewriter.create<mlir::memref::StoreOp>(
            loc, narrow(res, hiddenOutElemTy), hiddenOutMem, mlir::ValueRange{addIdx(hiddenRowBase, c)});
      }
      return res;
    };
    const bool needDynamicXSafe = (xElemTy == f32Ty) || isSkip;
    mlir::Value xRegs[4];
    mlir::Value myXSafe = trueI1;
    for (int64_t k = 0; k < nRegs; ++k) {
      const mlir::Value c = k == 0 ? tid : addIdx(tid, idxConst(k * 256));
      const bool alwaysInBounds = (k + 1) * 256 <= cols;
      mlir::Value xv;
      if (alwaysInBounds) {
        xv = emitLoadElem(c);
      } else {
        const mlir::Value inB = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, c, colsIdx);
        auto ifIn = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, inB, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(ifIn.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitLoadElem(c));
        rewriter.setInsertionPointToStart(ifIn.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, zeroF);
        rewriter.setInsertionPointAfter(ifIn);
        xv = ifIn.getResult(0);
      }
      xRegs[k] = xv;
      if (needDynamicXSafe) {
        myXSafe = rewriter.create<mlir::arith::AndIOp>(loc, myXSafe, emitIsSafeF32(rewriter, loc, xv, 76u));
      }
    }

    // Step 2: sum(x^2) + 5-step warp xor-shuffle reduction (S_126 fast path for f32;
    // f16 inputs are already statically subnormal-free via S_48).
    auto emitWarpSqSum = [&](bool fast) -> mlir::Value {
      mlir::Value sumSq = zeroF;
      for (int64_t k = 0; k < nRegs; ++k) {
        const mlir::Value sq = mulOpt(xRegs[k], xRegs[k], fast);
        sumSq = k == 0 ? sq : addOpt(sumSq, sq, fast);
      }
      mlir::Value ws = sumSq;
      for (int32_t s : {16, 8, 4, 2, 1}) {
        const mlir::Value sVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
            loc, ws, sVal, w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        ws = addOpt(ws, peer, fast);
      }
      return ws;
    };
    mlir::Value warpSum;
    if (needDynamicXSafe) {
      mlir::Value wsI = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, myXSafe);
      for (int32_t s : {16, 8, 4, 2, 1}) {
        mlir::Value sVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(loc, wsI, sVal, w32, mlir::gpu::ShuffleMode::XOR)
                               .getShuffleResult();
        wsI = rewriter.create<mlir::arith::AndIOp>(loc, wsI, peer);
      }
      const mlir::Value warpSafe = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, wsI, zeroI32);
      auto ifWs = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, warpSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifWs.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitWarpSqSum(/*fast=*/true));
      }
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifWs.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitWarpSqSum(/*fast=*/false));
      }
      warpSum = ifWs.getResult(0);
    } else {
      warpSum = emitWarpSqSum(/*fast=*/false);
    }

    // Step 3: Lane 0 of each warp stores to sWarp[warpId]; 1 single barrier.
    const mlir::Value laneId = remIdx(tid, 32);
    const mlir::Value warpId = divIdx(tid, 32);
    const mlir::Value isLane0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, laneId, c0);
    {
      auto ifL0 = rewriter.create<mlir::scf::IfOp>(loc, isLane0, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(ifL0.thenBlock());
      rewriter.create<mlir::memref::StoreOp>(loc, warpSum, sWarp, mlir::ValueRange{warpId});
      rewriter.setInsertionPointAfter(ifL0);
    }
    rewriter.create<mlir::gpu::BarrierOp>(loc);

    // Step 4: Every warp reduces sWarp[0..7] in parallel (3 xor steps + idx 0
    // broadcast), eliminating the second workgroup barrier completely!
    const mlir::Value lt8 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, laneId, idxConst(8));
    auto ifLt8 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, lt8, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(ifLt8.thenBlock());
    rewriter.create<mlir::scf::YieldOp>(
        loc, mlir::Value(rewriter.create<mlir::memref::LoadOp>(loc, sWarp, mlir::ValueRange{laneId})));
    rewriter.setInsertionPointToStart(ifLt8.elseBlock());
    rewriter.create<mlir::scf::YieldOp>(loc, zeroF);
    rewriter.setInsertionPointAfter(ifLt8);
    mlir::Value total = ifLt8.getResult(0);
    auto emitCrossWarpReduce = [&](mlir::Value initVal, bool fast) -> mlir::Value {
      mlir::Value acc = initVal;
      for (int32_t s : {4, 2, 1}) {
        const mlir::Value sVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
            loc, acc, sVal, w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        acc = addOpt(acc, peer, fast);
      }
      return acc;
    };
    if (!needDynamicXSafe) {
      // Every sWarp[i] is a non-negative sum of squares of f16 values (0 or >= 2^-48),
      // so the 3 cross-warp adds are strictly in S_48 (never subnormal).
      total = emitCrossWarpReduce(total, /*fast=*/true);
    } else {
      mlir::Value swI = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, emitIsSafeF32(rewriter, loc, total, 76u));
      for (int32_t s : {4, 2, 1}) {
        const mlir::Value sVal = rewriter.create<mlir::arith::ConstantIntOp>(loc, s, 32);
        const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
            loc, swI, sVal, w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
        swI = rewriter.create<mlir::arith::AndIOp>(loc, swI, peer);
      }
      const mlir::Value swSafe = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, swI, zeroI32);
      auto ifSw = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, swSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifSw.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitCrossWarpReduce(total, /*fast=*/true));
        rewriter.setInsertionPointToStart(ifSw.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitCrossWarpReduce(total, /*fast=*/false));
      }
      total = ifSw.getResult(0);
    }
    total = rewriter.create<mlir::gpu::ShuffleOp>(
        loc, total, zeroI32, w32, mlir::gpu::ShuffleMode::IDX).getShuffleResult();

    // Step 5: Exact invRms = 1.0f / roundedSqrt(total / cols + eps).
    // On devices with hardware f64 (fp64 && int64), binary64 div and sqrt
    // rounded to binary32 never double-round (Figueroa 1995 / Boldo-Melquiond),
    // avoiding 3x SoftFloat32::fma (~1,140 SPIR-V instructions) per rms_norm.
    const double epsVal = c.scalars[0];
    const bool epsSafe = std::isfinite(epsVal) && epsVal >= std::ldexp(1.0, -50);
    auto emitAddEps = [&](mlir::Value meanSq) -> mlir::Value {
      const mlir::Value epsF = f32Const(epsVal);
      if (!needDynamicXSafe && epsSafe) {
        // f16 sum of squares >= 0 (0 or >= 2^-48), cols <= 1024 => meanSq is 0 or >= 2^-58,
        // and eps >= 2^-50 => meanSq + eps >= 2^-50 (strictly non-subnormal).
        return addOpt(meanSq, epsF, /*fast=*/true);
      }
      if (epsSafe) {
        const mlir::Value mSafe = emitIsSafeF32(rewriter, loc, meanSq, 76u);
        auto ifV = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, mSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifV.thenBlock());
          rewriter.create<mlir::scf::YieldOp>(loc, addOpt(meanSq, epsF, /*fast=*/true));
          rewriter.setInsertionPointToStart(ifV.elseBlock());
          rewriter.create<mlir::scf::YieldOp>(loc, addOpt(meanSq, epsF, /*fast=*/false));
        }
        return ifV.getResult(0);
      }
      return addExact(meanSq, epsF);
    };
    mlir::Value invRms;
    if (d.slot.device.fp64 && d.slot.device.int64) {
      const mlir::FloatType f64Ty = rewriter.getF64Type();
      auto f64Const = [&](double v) -> mlir::Value {
        return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f64Ty, v));
      };
      const mlir::Value total64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, total);
      const mlir::Value meanSq = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty,
          rewriter.create<mlir::arith::DivFOp>(exactLoc, total64, f64Const(static_cast<double>(cols))));
      const mlir::Value variance = emitAddEps(meanSq);
      const mlir::Value var64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, variance);
      const mlir::Value rms32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty, rewriter.create<mlir::math::SqrtOp>(exactLoc, var64));
      const mlir::Value rms64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, rms32);
      invRms = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty, rewriter.create<mlir::arith::DivFOp>(exactLoc, f64Const(1.0), rms64));
    } else {
      const mlir::Value meanSq = divExact(total, f32Const(static_cast<double>(cols)));
      const mlir::Value variance = emitAddEps(meanSq);
      invRms = divExact(f32Const(1.0), emitRoundedSqrtF32(variance));
    }

    // Step 6: Normalize from register-cached xRegs and write out once.
    // Under invSafe (|invRms| >= 2^-35), |x| >= 2^-35, |gamma| >= 2^-35:
    //   |x * invRms| >= 2^-70, |x * invRms * gamma| >= 2^-105 >> 2^-126.
    const mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invRms, 92u);
    for (int64_t k = 0; k < nRegs; ++k) {
      const mlir::Value c = k == 0 ? tid : addIdx(tid, idxConst(k * 256));
      const bool alwaysInBounds = (k + 1) * 256 <= cols;
      auto emitStore = [&]() {
        mlir::Value gVal;
        mlir::Value elemSafe =
            rewriter.create<mlir::arith::AndIOp>(loc, invSafe, emitIsSafeF32(rewriter, loc, xRegs[k], 92u));
        if (hasGamma) {
          const mlir::Value gAddr = gammaStride == 1
                                        ? addIdx(gammaOff, c)
                                        : addIdx(gammaOff, mulIdx(c, idxConst(gammaStride)));
          const mlir::Value gRaw = rewriter.create<mlir::memref::LoadOp>(loc, gammaMem, mlir::ValueRange{gAddr});
          gVal = widen(gRaw, gammaElemTy);
          if (gammaElemTy == f32Ty) {
            elemSafe = rewriter.create<mlir::arith::AndIOp>(loc, elemSafe, emitIsSafeF32(rewriter, loc, gVal, 92u));
          }
        }
        auto ifN = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, elemSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifN.thenBlock());
          mlir::Value n = mulOpt(xRegs[k], invRms, /*fast=*/true);
          if (hasGamma) n = mulOpt(n, gVal, /*fast=*/true);
          rewriter.create<mlir::scf::YieldOp>(loc, n);
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifN.elseBlock());
          mlir::Value n = mulOpt(xRegs[k], invRms, /*fast=*/false);
          if (hasGamma) n = mulOpt(n, gVal, /*fast=*/false);
          rewriter.create<mlir::scf::YieldOp>(loc, n);
        }
        rewriter.create<mlir::memref::StoreOp>(
            loc, narrow(ifN.getResult(0), outElemTy), outMem, mlir::ValueRange{addIdx(outRowBase, c)});
      };
      if (alwaysInBounds) {
        emitStore();
      } else {
        const mlir::Value inB = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, c, colsIdx);
        auto ifOut = rewriter.create<mlir::scf::IfOp>(loc, inB, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(ifOut.thenBlock());
        emitStore();
        rewriter.setInsertionPointAfter(ifOut);
      }
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Single-stage per-channel fused SPIR-V lowering for `causal_conv1d` and
/// `causal_conv1d_with_prefix` (L <= 8, K <= 8, FLOAT32 accumulator).
///
/// Collapses the 3 separate per-output stages (y output, prefix snapshots,
/// retained history state) into 1 dispatch with 1 thread per (batch, channel):
/// loads history[b, d, 0..K-2], weights[d, 0..K-1], bias[d], and x[b, 0..L-1]
/// ONCE into registers, computes y in exact lag order (NoContraction, separate
/// mul/add, matching ConvolutionSchedule.cpp:1089-1104) with optional exact
/// SiLU epilogue (activation == 1), then writes prefix snapshots and updated
/// history state (100% safe under in-place history == historyOut aliasing).
class VulkanCausalConv1dToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanCausalConv1dToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::CONVOLUTION) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    VulkanCausalConv1dPlan plan;
    if (!planVulkanCausalConv1d(d, stages, d.slot.device, plan)) return mlir::failure();

    const kernelspec::ConvolutionContract& c = d.convolution;
    const kernelspec::ConvolutionBindings& b = c.bindings;
    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(b.data));
    mlir::Value wMem = func.getArgument(static_cast<unsigned>(b.weights));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numInputs + 0));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs));
    mlir::FloatType xElemTy = check1DFloat(xMem);
    mlir::FloatType wElemTy = check1DFloat(wMem);
    mlir::FloatType yElemTy = check1DFloat(yMem);
    if (!xElemTy || !wElemTy || !yElemTy) return mlir::failure();

    mlir::Value biasMem, histInMem, histOutMem, prefixOutMem, lenMem;
    mlir::FloatType biasElemTy, histInElemTy, histOutElemTy, prefixOutElemTy;
    if (b.bias >= 0) {
      biasMem = func.getArgument(static_cast<unsigned>(b.bias));
      biasElemTy = check1DFloat(biasMem);
      if (!biasElemTy) return mlir::failure();
    }
    if (b.history >= 0) {
      histInMem = func.getArgument(static_cast<unsigned>(b.history));
      histInElemTy = check1DFloat(histInMem);
      if (!histInElemTy) return mlir::failure();
    }
    if (b.historyOutput >= 0) {
      histOutMem = func.getArgument(static_cast<unsigned>(numInputs + b.historyOutput));
      histOutElemTy = check1DFloat(histOutMem);
      if (!histOutElemTy) return mlir::failure();
    }
    if (c.prefixCapture && b.prefixOutput >= 0) {
      prefixOutMem = func.getArgument(static_cast<unsigned>(numInputs + b.prefixOutput));
      prefixOutElemTy = check1DFloat(prefixOutMem);
      if (!prefixOutElemTy) return mlir::failure();
    }
    if (b.length >= 0) {
      lenMem = func.getArgument(static_cast<unsigned>(b.length));
      auto mt = llvm::dyn_cast<mlir::MemRefType>(lenMem.getType());
      if (!mt || mt.getRank() != 1 || !(mt.getElementType().isInteger(64) || mt.getElementType().isInteger(32))) {
        return mlir::failure();
      }
    }

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const int64_t B = plan.batch;
    const int64_t L = plan.steps;
    const int64_t D = plan.channels;
    const int64_t K = plan.kernel;
    const int64_t Km1 = K - 1;
    const int64_t W = plan.prefixSlots;
    const int64_t totalChannels = B * D;

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(v)));
    };
    auto i32Const = [&](int32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, i32Ty, rewriter.getI32IntegerAttr(v));
    };
    auto addIdx = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, lhs, rhs);
    };
    auto mulIdx = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, lhs, rhs);
    };
    auto mulExact = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return rewriter.create<mlir::arith::MulFOp>(exactLoc, lhs, rhs);
    };
    auto addExact = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs);
    };
    auto subExact = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return rewriter.create<mlir::arith::SubFOp>(exactLoc, lhs, rhs);
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };
    auto strideOff = [&](mlir::Value base, const std::vector<LongType>& st,
                         const std::vector<mlir::Value>& coords) -> mlir::Value {
      mlir::Value acc = base;
      for (size_t i = 0; i < coords.size(); ++i) {
        if (st[i] == 0) continue;
        mlir::Value term = st[i] == 1 ? coords[i] : mulIdx(coords[i], idxConst(st[i]));
        acc = addIdx(acc, term);
      }
      return acc;
    };

    // Bit-exact composeFastExpReproducible in f32 (used only when activation == 1).
    auto emitFastExpReproducibleF32 = [&](mlir::Value x) -> mlir::Value {
      const mlir::Value isNan =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::UNE, x, x);
      const mlir::Value pos88 = f32Const(88.0);
      const mlir::Value neg88 = f32Const(-88.0);
      const mlir::Value ltNeg =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, neg88);
      const mlir::Value loClamped = rewriter.create<mlir::arith::SelectOp>(exactLoc, ltNeg, neg88, x);
      const mlir::Value gtPos =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, pos88);
      const mlir::Value clamped = rewriter.create<mlir::arith::SelectOp>(exactLoc, gtPos, pos88, loClamped);
      const mlir::Value scaled = mulExact(clamped, f32Const(static_cast<double>(math::kernel::kLog2E)));
      const mlir::Value geZero =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGE, scaled, f32Const(0.0));
      const mlir::Value bias =
          rewriter.create<mlir::arith::SelectOp>(exactLoc, geZero, f32Const(0.5), f32Const(-0.5));
      const mlir::Value kf = rewriter.create<mlir::math::TruncOp>(exactLoc, addExact(scaled, bias));
      const mlir::Value reduced =
          subExact(clamped, mulExact(kf, f32Const(static_cast<double>(math::kernel::kLn2))));
      constexpr auto coeff = math::kernel::kExpCoefficients;
      const int degree = math::kernel::kExpFloatDegree;
      mlir::Value poly = f32Const(static_cast<double>(coeff[degree]));
      for (int i = degree - 1; i >= 0; --i) {
        poly = addExact(mulExact(poly, reduced), f32Const(static_cast<double>(coeff[i])));
      }
      // Exact 2^k for integer k in [-127, 127]: k == -127 => 2^-127 (0x00400000), else (k + 127) << 23.
      const mlir::Value ki = rewriter.create<mlir::arith::FPToSIOp>(exactLoc, i32Ty, kf);
      const mlir::Value isMinK =
          rewriter.create<mlir::arith::CmpIOp>(exactLoc, mlir::arith::CmpIPredicate::eq, ki, i32Const(-127));
      const mlir::Value normBits = rewriter.create<mlir::arith::ShLIOp>(
          exactLoc, rewriter.create<mlir::arith::AddIOp>(exactLoc, ki, i32Const(127)), i32Const(23));
      const mlir::Value powBits =
          rewriter.create<mlir::arith::SelectOp>(exactLoc, isMinK, i32Const(0x00400000), normBits);
      const mlir::Value pow2 = rewriter.create<mlir::arith::BitcastOp>(exactLoc, f32Ty, powBits);
      return rewriter.create<mlir::arith::SelectOp>(exactLoc, isNan, x, mulExact(poly, pow2));
    };

    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(plan.gridX), plan.blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value gid = addIdx(mulIdx(launch.getBlockIds().x, idxConst(plan.blockSize)), launch.getThreadIds().x);
    const mlir::Value inBounds =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, gid, idxConst(totalChannels));
    auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, inBounds, /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());

    const mlir::Value bIdx =
        B == 1 ? idxConst(0) : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, gid, idxConst(D)));
    const mlir::Value dIdx =
        B == 1 ? gid : mlir::Value(rewriter.create<mlir::arith::RemUIOp>(loc, gid, idxConst(D)));
    const mlir::Value zeroF = f32Const(0.0);

    const auto& xStrides = d.slot.inputs[static_cast<size_t>(b.data)].strides;
    const auto& wStrides = d.slot.inputs[static_cast<size_t>(b.weights)].strides;
    const auto& yStrides = d.slot.outputs[0].strides;

    const mlir::Value xBase = loadArgOffset(b.data);
    const mlir::Value wBase = loadArgOffset(b.weights);
    const mlir::Value yBase = loadArgOffset(static_cast<int64_t>(numInputs + 0));

    // 1. Load carried history h[0..K-2] into registers BEFORE any output writes
    //    (guarantees race-free execution even when historyOut aliases historyIn).
    llvm::SmallVector<mlir::Value, 8> stream;
    stream.reserve(static_cast<size_t>(Km1 + L));
    if (b.history >= 0) {
      const mlir::Value histInBase = loadArgOffset(b.history);
      const auto& hInStrides = d.slot.inputs[static_cast<size_t>(b.history)].strides;
      for (int64_t j = 0; j < Km1; ++j) {
        const mlir::Value addr = strideOff(histInBase, hInStrides, {bIdx, dIdx, idxConst(j)});
        const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, histInMem, mlir::ValueRange{addr});
        stream.push_back(widen(raw, histInElemTy));
      }
    } else {
      for (int64_t j = 0; j < Km1; ++j) stream.push_back(zeroF);
    }

    // 2. Load x[b, 0..L-1, d] into stream[Km1 .. Km1 + L - 1].
    for (int64_t t = 0; t < L; ++t) {
      const mlir::Value addr = strideOff(xBase, xStrides, {bIdx, idxConst(t), dIdx});
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{addr});
      stream.push_back(widen(raw, xElemTy));
    }

    // 3. Load weights[d, 0..K-1] (or [0..K-1, d]) and optional bias[d].
    llvm::SmallVector<mlir::Value, 8> wRegs;
    wRegs.reserve(static_cast<size_t>(K));
    for (int64_t tap = 0; tap < K; ++tap) {
      const mlir::Value addr =
          c.wFormat == 0 ? strideOff(wBase, wStrides, {dIdx, idxConst(tap)})
                         : strideOff(wBase, wStrides, {idxConst(tap), dIdx});
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{addr});
      wRegs.push_back(widen(raw, wElemTy));
    }
    mlir::Value biasVal;
    if (b.bias >= 0) {
      const mlir::Value biasBase = loadArgOffset(b.bias);
      const auto& biasStrides = d.slot.inputs[static_cast<size_t>(b.bias)].strides;
      const mlir::Value addr = strideOff(biasBase, biasStrides, {dIdx});
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{addr});
      biasVal = widen(raw, biasElemTy);
    }

    // 4. Compute and store y[b, t, d] in exact lag order k = 0..K-1.
    const mlir::Value oneF = f32Const(1.0);
    // S_126 check across all inputs (stream, wRegs, bias): when all are 0 or >= 2^-51,
    // every product is >= 2^-102 and the lag-order dot product + bias stays in S_126.
    mlir::Value convSafe = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
    for (mlir::Value v : stream) {
      convSafe = rewriter.create<mlir::arith::AndIOp>(loc, convSafe, emitIsSafeF32(rewriter, loc, v, 76u));
    }
    for (mlir::Value v : wRegs) {
      convSafe = rewriter.create<mlir::arith::AndIOp>(loc, convSafe, emitIsSafeF32(rewriter, loc, v, 76u));
    }
    if (b.bias >= 0) {
      convSafe = rewriter.create<mlir::arith::AndIOp>(loc, convSafe, emitIsSafeF32(rewriter, loc, biasVal, 76u));
    }
    auto mulOpt = [&](mlir::Value lhs, mlir::Value rhs, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, lhs, rhs), fast);
    };
    auto addOpt = [&](mlir::Value lhs, mlir::Value rhs, bool fast) -> mlir::Value {
      return tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, lhs, rhs), fast);
    };
    auto emitConvDot = [&](int64_t t, bool fast) -> mlir::Value {
      mlir::Value sum = zeroF;
      for (int64_t k = 0; k < K; ++k) {
        const int64_t streamPos = Km1 + t - k;
        const mlir::Value prod =
            mulOpt(wRegs[static_cast<size_t>(Km1 - k)], stream[static_cast<size_t>(streamPos)], fast);
        sum = addOpt(sum, prod, fast);
      }
      if (b.bias >= 0) sum = addOpt(sum, biasVal, fast);
      return sum;
    };

    for (int64_t t = 0; t < L; ++t) {
      auto ifDot = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, convSafe, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifDot.thenBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitConvDot(t, /*fast=*/true));
      }
      {
        mlir::OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(ifDot.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, emitConvDot(t, /*fast=*/false));
      }
      mlir::Value sum = ifDot.getResult(0);
      if (c.activation == 1) {
        const mlir::Value negSum = rewriter.create<mlir::arith::NegFOp>(exactLoc, sum);
        const mlir::Value denom = addExact(oneF, emitFastExpReproducibleF32(negSum));
        const mlir::Value sig = kernelspec::emitRoundedDivide(rewriter, loc, oneF, denom);
        sum = mulExact(sum, sig);
      }
      const mlir::Value outAddr = strideOff(yBase, yStrides, {bIdx, idxConst(t), dIdx});
      rewriter.create<mlir::memref::StoreOp>(loc, narrow(sum, yElemTy), yMem, mlir::ValueRange{outAddr});
    }

    // 5. Resolve effLen = clamp(actualLen, 0, L) in i32.
    mlir::Value effLen = i32Const(static_cast<int32_t>(L));
    if (b.length >= 0) {
      const mlir::Value lenAddr = loadArgOffset(b.length);
      mlir::Value rawLen = rewriter.create<mlir::memref::LoadOp>(loc, lenMem, mlir::ValueRange{lenAddr});
      if (rawLen.getType().isInteger(64)) {
        const mlir::Value zero64 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 64);
        const mlir::Value l64 = rewriter.create<mlir::arith::ConstantIntOp>(loc, L, 64);
        const mlir::Value tooHigh =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, rawLen, l64);
        mlir::Value clamped64 = rewriter.create<mlir::arith::SelectOp>(loc, tooHigh, l64, rawLen);
        const mlir::Value tooLow =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, clamped64, zero64);
        clamped64 = rewriter.create<mlir::arith::SelectOp>(loc, tooLow, zero64, clamped64);
        effLen = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, clamped64);
      } else {
        const mlir::Value zero32 = i32Const(0);
        const mlir::Value l32 = i32Const(static_cast<int32_t>(L));
        const mlir::Value tooHigh =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, rawLen, l32);
        mlir::Value clamped32 = rewriter.create<mlir::arith::SelectOp>(loc, tooHigh, l32, rawLen);
        const mlir::Value tooLow =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, clamped32, zero32);
        effLen = rewriter.create<mlir::arith::SelectOp>(loc, tooLow, zero32, clamped32);
      }
    }

    // 6. Write prefix snapshots [W, B, D, K-1]: slot w covers consumed = w + 1 <= effLen.
    if (c.prefixCapture && b.prefixOutput >= 0) {
      const mlir::Value prefixBase = loadArgOffset(static_cast<int64_t>(numInputs + b.prefixOutput));
      const auto& pStrides = d.slot.outputs[static_cast<size_t>(b.prefixOutput)].strides;
      for (int64_t wIdx = 0; wIdx < W; ++wIdx) {
        const int64_t consumed = wIdx + 1;
        const mlir::Value covered = rewriter.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::sle, i32Const(static_cast<int32_t>(consumed)), effLen);
        for (int64_t j = 0; j < Km1; ++j) {
          const int64_t streamPos = consumed + j;
          const mlir::Value val =
              (streamPos >= 0 && streamPos < Km1 + L)
                  ? mlir::Value(rewriter.create<mlir::arith::SelectOp>(
                        loc, covered, stream[static_cast<size_t>(streamPos)], zeroF))
                  : zeroF;
          const mlir::Value addr = strideOff(prefixBase, pStrides, {idxConst(wIdx), bIdx, dIdx, idxConst(j)});
          rewriter.create<mlir::memref::StoreOp>(loc, narrow(val, prefixOutElemTy), prefixOutMem,
                                                 mlir::ValueRange{addr});
        }
      }
    }

    // 7. Write retained history state [B, D, K-1]: element j reads stream[effLen + j].
    if (b.historyOutput >= 0) {
      const mlir::Value histOutBase = loadArgOffset(static_cast<int64_t>(numInputs + b.historyOutput));
      const auto& hOutStrides = d.slot.outputs[static_cast<size_t>(b.historyOutput)].strides;
      for (int64_t j = 0; j < Km1; ++j) {
        mlir::Value val = stream[static_cast<size_t>(L + j)];
        if (b.length >= 0) {
          val = stream[static_cast<size_t>(j)];  // effLen == 0
          for (int64_t e = 1; e <= L; ++e) {
            const mlir::Value eqE = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::eq, effLen, i32Const(static_cast<int32_t>(e)));
            val = rewriter.create<mlir::arith::SelectOp>(loc, eqE, stream[static_cast<size_t>(e + j)], val);
          }
        }
        const mlir::Value addr = strideOff(histOutBase, hOutStrides, {bIdx, dIdx, idxConst(j)});
        rewriter.create<mlir::memref::StoreOp>(loc, narrow(val, histOutElemTy), histOutMem, mlir::ValueRange{addr});
      }
    }

    rewriter.setInsertionPointAfter(ifOp);
    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Dynamic-spatial ADR-0194 SPIR-V lowering for forward `conv1d`/`conv2d`/
/// `depthwise_conv2d` and transposed `deconv2d` carrying a NARROW (INT32)
/// SHAPE_TABLE. Reads batch, input/output spatial extents, and all operand
/// strides from the runtime SHAPE_TABLE plus live element offsets from the
/// trailing offsets table, so one compiled SPIR-V pipeline serves every
/// dynamic sequence/frame length (zero per-utterance recompilation) with pure
/// 32-bit index arithmetic and zero divisions inside the inner channel loop.
class VulkanDynamicConvToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicConvToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::CONVOLUTION) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size()) {
      return mlir::failure();
    }
    if (kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }

    const kernelspec::ConvolutionContract& c = d.convolution;
    const kernelspec::ConvolutionBindings& b = c.bindings;
    if (!c.supported() || !b.supported() || c.temporalHistory || c.activation != 0 ||
        c.wFormat < 0 || c.wFormat > 2) {
      return mlir::failure();
    }
    const bool isForward = c.expansion == kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM ||
                           c.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    const bool isDepthwise = c.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    const bool isDeconv = c.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
    if (!isForward && !isDeconv) return mlir::failure();
    const int spatial = static_cast<int>(c.rank);
    if (spatial != 1 && spatial != 2) return mlir::failure();
    if (c.padMode == kernelspec::ConvPadMode::CAUSAL) {
      return mlir::failure();
    }

    const kernelspec::ConvolutionSchedule schedule = kernelspec::dispatchConvolutionSchedule(d, 0);
    if (!schedule.ok() || schedule.quantized) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(b.data));
    mlir::Value wMem = func.getArgument(static_cast<unsigned>(b.weights));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    mlir::FloatType xElemTy = check1DFloat(xMem);
    mlir::FloatType wElemTy = check1DFloat(wMem);
    mlir::FloatType yElemTy = check1DFloat(yMem);
    if (!xElemTy || !wElemTy || !yElemTy) return mlir::failure();
    {
      auto stMt = llvm::dyn_cast<mlir::MemRefType>(shapeTableMem.getType());
      if (!stMt || stMt.getRank() != 1 || !stMt.getElementType().isInteger(32)) return mlir::failure();
    }
    mlir::Value biasMem;
    mlir::FloatType biasElemTy;
    if (b.bias >= 0) {
      biasMem = func.getArgument(static_cast<unsigned>(b.bias));
      biasElemTy = check1DFloat(biasMem);
      if (!biasElemTy) return mlir::failure();
    }

    const size_t rank = static_cast<size_t>(2 + spatial);
    const bool isNCHW = c.isNCHW;
    const size_t cAxis = isNCHW ? 1u : (rank - 1u);
    const auto& xOp = d.slot.inputs[static_cast<size_t>(b.data)];
    const auto& yOp = d.slot.outputs[0];
    if (xOp.shape.size() != rank || yOp.shape.size() != rank) return mlir::failure();
    const int64_t xChannels = xOp.shape[cAxis];
    const int64_t yChannels = yOp.shape[cAxis];
    if (xChannels <= 0 || yChannels <= 0) return mlir::failure();
    const int64_t groups = isDepthwise ? xChannels : 1;
    if (xChannels % groups != 0 || yChannels % groups != 0) return mlir::failure();
    const int64_t outPerGroup = yChannels / groups;

    size_t wTapAxis[2] = {0, 0};
    size_t wInAxis = 0;
    size_t wOutAxis = 0;
    if (c.wFormat == 0) {
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(dim);
      wInAxis = static_cast<size_t>(spatial);
      wOutAxis = static_cast<size_t>(spatial + 1);
    } else if (c.wFormat == 1) {
      wOutAxis = 0;
      wInAxis = 1;
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(2 + dim);
    } else {
      wOutAxis = 0;
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(1 + dim);
      wInAxis = static_cast<size_t>(spatial + 1);
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    const kernelspec::StageSchedule sched =
        kernelspec::spirvStageSchedule(stages.stages[0].rows, stages.stages[0].lanes, /*dynamicRows=*/true,
                                       d.slot.device);

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f16Ty = rewriter.getF16Type();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::Type idxTy = rewriter.getIndexType();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto i32Const = [&](int32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
    };
    auto f32Const = [&](float v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, v));
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };

    // Feed a non-constant gridX into gpu.launch (matching SpirvSimtLane::beginKernel) so
    // MLIR FoldLaunchArguments never folds block_id.x / grid_dim.x when canonical rows <= 4.
    const mlir::Value rawGrid =
        rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(0)});
    const mlir::Value launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, sched.blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    int64_t extLow = 0;
    int64_t extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    auto loadExtentI32 = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      const int32_t word = layout.extentWord(ref, axis);
      auto load = rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{idxConst(word)});
      if (extRangeAttr) load->setAttr(kernelspec::kSpirvIndexRangeAttribute, extRangeAttr);
      return load;
    };
    auto loadStrideIdx = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      const int32_t word = layout.strideWord(ref, axis);
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{idxConst(word)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, b.data};
    const kernelspec::ShapeTableOperandRef wRef{kernelspec::ShapeTableOperandKind::INPUT, b.weights};
    const kernelspec::ShapeTableOperandRef yRef{kernelspec::ShapeTableOperandKind::OUTPUT, 0};

    std::vector<mlir::Value> xExtI32(rank), xStrIdx(rank), wExtI32(rank), wStrIdx(rank), yExtI32(rank), yStrIdx(rank);
    for (size_t a = 0; a < rank; ++a) {
      xExtI32[a] = loadExtentI32(xRef, static_cast<int32_t>(a));
      xStrIdx[a] = loadStrideIdx(xRef, static_cast<int32_t>(a));
      wExtI32[a] = loadExtentI32(wRef, static_cast<int32_t>(a));
      wStrIdx[a] = loadStrideIdx(wRef, static_cast<int32_t>(a));
      yExtI32[a] = loadExtentI32(yRef, static_cast<int32_t>(a));
      yStrIdx[a] = loadStrideIdx(yRef, static_cast<int32_t>(a));
    }
    // Dynamic channel and kernel loop bounds from SHAPE_TABLE: keeps one SPIR-V
    // pipeline across all channel widths (canonicalized in VulkanSegmentRecorder)
    // and prevents Mesa V3D NIR from unrolling nested (kernel x channels) loops
    // (e.g. 16 x 512 deconv2d taking 134s in V3D VIR register allocation).
    const mlir::Value xChannelsIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xExtI32[cAxis]);
    mlir::Value kDimIdx[2];
    mlir::Value kDimMinus1[2];
    for (int dim = 0; dim < spatial; ++dim) {
      kDimIdx[dim] = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, wExtI32[wTapAxis[dim]]);
      kDimMinus1[dim] = rewriter.create<mlir::arith::SubIOp>(loc, kDimIdx[dim], idxConst(1));
    }
    mlir::Value biasStr0;
    if (b.bias >= 0) {
      const kernelspec::ShapeTableOperandRef biasRef{kernelspec::ShapeTableOperandKind::INPUT, b.bias};
      biasStr0 = loadStrideIdx(biasRef, 0);
    }

    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, b.data);
    const mlir::Value wOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, b.weights);
    const mlir::Value yOff =
        kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<int>(numKernelInputs));
    mlir::Value biasOff;
    if (b.bias >= 0) {
      biasOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, b.bias);
    }

    const size_t spAxis[2] = {isNCHW ? 2u : 1u, isNCHW ? 3u : 2u};
    const bool stageIsHalf = schedule.stageType() == DataType::HALF;
    const bool hasForwardRuntimePadDil =
        isForward && d.shapeTableIArgs.size() == static_cast<size_t>(2 * spatial);
    const bool hasDeconv1dRuntimeSP =
        isDeconv && spatial == 2 && d.shapeTableIArgs.size() == 2u &&
        d.shapeTableIArgs[0] == 3 && d.shapeTableIArgs[1] == 5;
    auto loadArgI32 = [&](size_t argOrdinal) -> mlir::Value {
      const int32_t word = layout.argumentWord(argOrdinal);
      return rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{idxConst(word)});
    };
    mlir::Value strideI32[2];
    mlir::Value dilI32[2];
    mlir::Value padBeforeI32[2];
    for (int dim = 0; dim < spatial; ++dim) {
      const bool runtimeStrideDim = hasDeconv1dRuntimeSP && dim == 1;
      const bool runtimePadDim = hasForwardRuntimePadDil || (hasDeconv1dRuntimeSP && dim == 1);
      strideI32[dim] = runtimeStrideDim
                           ? loadArgI32(0)
                           : i32Const(static_cast<int32_t>(c.stride[dim]));
      dilI32[dim] = hasForwardRuntimePadDil
                        ? loadArgI32(static_cast<size_t>(spatial + dim))
                        : i32Const(static_cast<int32_t>(c.dilation[dim]));
      if (c.padMode == kernelspec::ConvPadMode::SAME) {
        const mlir::Value kMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, wExtI32[wTapAxis[dim]], i32Const(1));
        const mlir::Value effK = rewriter.create<mlir::arith::AddIOp>(
            loc,
            (!hasForwardRuntimePadDil && c.dilation[dim] == 1)
                ? kMinus1
                : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kMinus1, dilI32[dim])),
            i32Const(1));
        if (isForward) {
          const mlir::Value yMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, yExtI32[spAxis[dim]], i32Const(1));
          const mlir::Value span = (!runtimeStrideDim && c.stride[dim] == 1)
              ? yMinus1
              : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, yMinus1, strideI32[dim]));
          const mlir::Value rawPad = rewriter.create<mlir::arith::SubIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, span, effK), xExtI32[spAxis[dim]]);
          const mlir::Value pos =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, rawPad, i32Const(0));
          const mlir::Value clamped = rewriter.create<mlir::arith::SelectOp>(loc, pos, rawPad, i32Const(0));
          padBeforeI32[dim] = rewriter.create<mlir::arith::DivUIOp>(loc, clamped, i32Const(2));
        } else {
          const mlir::Value xMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, xExtI32[spAxis[dim]], i32Const(1));
          const mlir::Value span = (!runtimeStrideDim && c.stride[dim] == 1)
              ? xMinus1
              : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, xMinus1, strideI32[dim]));
          const mlir::Value rawPad = rewriter.create<mlir::arith::SubIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, span, effK), yExtI32[spAxis[dim]]);
          padBeforeI32[dim] = rewriter.create<mlir::arith::DivSIOp>(loc, rawPad, i32Const(2));
        }
      } else {
        padBeforeI32[dim] = runtimePadDim
                                ? loadArgI32(hasDeconv1dRuntimeSP ? 1u : static_cast<size_t>(dim))
                                : i32Const(static_cast<int32_t>(c.padBefore[dim]));
      }
    }

    auto loadBias = [&](mlir::Value ocIdxVal) -> mlir::Value {
      if (b.bias < 0) return mlir::Value();
      const mlir::Value bAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, biasOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdxVal, biasStr0));
      return widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr}), biasElemTy);
    };
    auto finalizeAndStore = [&](mlir::Value v, mlir::Value addr, mlir::Value bv) {
      if (stageIsHalf) v = widen(narrow(v, f16Ty), f16Ty);
      if (b.bias >= 0) v = rewriter.create<mlir::arith::AddFOp>(exactLoc, v, bv);
      if (stageIsHalf && yElemTy != f16Ty) {
        v = widen(narrow(v, f16Ty), f16Ty);
      }
      rewriter.create<mlir::memref::StoreOp>(loc, narrow(v, yElemTy), yMem, mlir::ValueRange{addr});
    };

    // Narrow-subgroup / register-constrained GPUs (e.g. Broadcom V3D 4.2 on Pi 4B,
    // subgroupSize == 16, 64 physical registers) suffer multi-minute VIR register
    // allocation and runtime TMU register spilling on 4-pixel tiled multi-branch
    // conv/deconv shaders. Emit compact single-loop kernels for subgroupSize <= 16
    // and keep 4-pixel tiling (with dynamic tail/boundary bounds) for >= 32-lane GPUs.
    const bool narrowSubgroupGpu = d.slot.device.subgroupSize > 0 && d.slot.device.subgroupSize <= 16;
    const bool is1DLiftedDeconv = isDeconv && spatial == 2 && c.padMode == kernelspec::ConvPadMode::VALID &&
                                  c.kernel[0] == 1 && c.stride[0] == 1 && c.dilation[0] == 1 && c.padBefore[0] == 0 &&
                                  c.dilation[1] == 1 && (hasDeconv1dRuntimeSP || c.stride[1] > 1) && c.padBefore[1] >= 0;
    const bool useSharedTiledConv1d =
        !narrowSubgroupGpu && isForward && !isDepthwise && spatial == 1 && c.stride[0] == 1 && sched.blockSize == 256;
    const bool useTiledConv1d =
        !useSharedTiledConv1d && !narrowSubgroupGpu && isForward && !isDepthwise && spatial == 1 && c.stride[0] == 1;
    const bool useSharedTiledDeconv1d = !narrowSubgroupGpu && is1DLiftedDeconv && sched.blockSize == 256;
    const bool useTiledDeconv1d = !useSharedTiledDeconv1d && !narrowSubgroupGpu && is1DLiftedDeconv;
    const bool useCompactDeconv1d = narrowSubgroupGpu && is1DLiftedDeconv;

    if (useSharedTiledConv1d) {
      // Wave 26A-3 / Wave 47: Split 64x64x16 (4x4 register-blocked, 16 outputs/thread)
      // vs 32x32x16+16x64x16+16x16x16 into two separate SPIR-V binaries so ptxas never
      // contaminates 32x32x16 warp occupancy with 64x64x16's 16 accumulators.
      // When device shared memory >= 24 KB, double-buffer shW/shX/shSafe with software-
      // pipelined register prefetch of icTile+1 overlapping 4-way unrolled K=16 compute
      // (1 workgroup barrier per icTile instead of 2).
      constexpr int64_t kBigTileM = 64;
      constexpr int64_t kMidTileM = 32;
      constexpr int64_t kTileK = 16;
      constexpr int64_t kPadW = 17;
      constexpr int64_t kBigPadX = 65;
      constexpr int64_t kPadX = 33;
      constexpr int64_t kSmallTile = 16;
      constexpr int64_t kSmallPad = 17;
      const int64_t slotBatch = yOp.shape[0];
      const int64_t slotOC = yOp.shape[cAxis];
      const int64_t slotOW = yOp.shape[spAxis[0]];
      const bool useBigTileStatic =
          slotBatch > 0 && slotOC >= 64 && slotOW >= 64 &&
          slotBatch * ((slotOC + 63) / 64) * ((slotOW + 63) / 64) >= 48;
      const bool useDoubleBufConv1d =
          (d.slot.device.sharedMemoryBytes == 0 || d.slot.device.sharedMemoryBytes >= 24576);
      const int64_t shWPlane = (useBigTileStatic ? kBigTileM : kMidTileM) * kPadW;
      const int64_t shXPlane = kTileK * kBigPadX;
      const int64_t numShBufs = useDoubleBufConv1d ? 2 : 1;
      const mlir::Value shW = kernelspec::spirvAddWorkgroupScratch(
          rewriter, loc, f32Ty, numShBufs * shWPlane);
      const mlir::Value shX = kernelspec::spirvAddWorkgroupScratch(
          rewriter, loc, f32Ty, numShBufs * shXPlane);
      const mlir::Value shSafe = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, i32Ty, numShBufs);

      const mlir::Value tid = launch.getThreadIds().x;
      const mlir::Value isTid0 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, idxConst(0));
      const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      const mlir::Value ty = rewriter.create<mlir::arith::DivUIOp>(loc, tid, idxConst(kSmallTile));
      const mlir::Value tx = rewriter.create<mlir::arith::RemUIOp>(loc, tid, idxConst(kSmallTile));
      const mlir::Value tyI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, ty);
      const mlir::Value txI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tx);

      const mlir::Value bExtI32 = yExtI32[0];
      const mlir::Value oCI32 = yExtI32[cAxis];
      const mlir::Value oWI32 = yExtI32[spAxis[0]];
      const mlir::Value iCI32 = xExtI32[cAxis];
      const mlir::Value inExtWI32 = xExtI32[spAxis[0]];
      const mlir::Value numIcTiles = rewriter.create<mlir::arith::IndexCastOp>(
          loc, idxTy,
          rewriter.create<mlir::arith::DivUIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, iCI32, i32Const(15)), i32Const(16)));
      const mlir::Value zeroF32 = f32Const(0.0f);
      const mlir::Value xStrC = xStrIdx[cAxis];
      const mlir::Value xStrW = xStrIdx[spAxis[0]];
      const mlir::Value wStrIn = wStrIdx[wInAxis];
      const mlir::Value wStrOut = wStrIdx[wOutAxis];
      const mlir::Value wStrTap = wStrIdx[wTapAxis[0]];

      auto emitRegBlockedTile = [&](int regM, int regN, int64_t tilePadX, mlir::Value ocTiles, mlir::Value owTiles,
                                    mlir::Value totalTilesI32) {
        const int numAcc = regM * regN;
        const mlir::Value totalTiles = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalTilesI32);
        auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles, launch.getGridSize().x);
        rewriter.setInsertionPointToStart(groupLoop.getBody());

        // Initialize monotonic S_126 workgroup safety flag(s) once per output tile.
        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{idxConst(0)});
        if (useDoubleBufConv1d) {
          rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{idxConst(1)});
        }
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value gI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, groupLoop.getInductionVar());
        const mlir::Value owTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, gI32, owTiles);
        const mlir::Value remOC = rewriter.create<mlir::arith::DivUIOp>(loc, gI32, owTiles);
        const mlir::Value ocTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remOC, ocTiles);
        const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remOC, ocTiles);

        const mlir::Value oc0I32 = rewriter.create<mlir::arith::MulIOp>(loc, ocTileI32, i32Const(regM * 16));
        const mlir::Value ow0I32 = rewriter.create<mlir::arith::MulIOp>(loc, owTileI32, i32Const(regN * 16));
        const mlir::Value bIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
        const mlir::Value xBatchBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, xStrIdx[0]));
        const mlir::Value baseW0I32 = rewriter.create<mlir::arith::SubIOp>(loc, ow0I32, padBeforeI32[0]);
        const mlir::Value ocTileFull = rewriter.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::sle,
            rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, i32Const(regM * 16)), oCI32);
        const mlir::Value owTileFull = rewriter.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::sle,
            rewriter.create<mlir::arith::AddIOp>(loc, ow0I32, i32Const(regN * 16)), oWI32);
        const mlir::Value outTileFull = rewriter.create<mlir::arith::AndIOp>(loc, ocTileFull, owTileFull);

        // Coalesced global load modes:
        // - wFormat == 0 ([kW, iC, oC]): oC is innermost (unit stride), so load tx along oC
        //   and ty along iC into shW[(r*16 + tx) * kPadW + ty] (zero bank conflicts since kPadW=17 is odd).
        // - !isNCHW ([B, iW, iC]): iC is innermost (unit stride), so load tx along iC
        //   and ty along iW into shX[tx * tilePadX + cIdx*16 + ty] (zero bank conflicts since tilePadX is odd).
        const bool coalesceWByOut = (c.wFormat == 0);
        const bool coalesceXByCh = !c.isNCHW;

        llvm::SmallVector<mlir::Value, 4> ocI32(regM), ocValid(regM);
        llvm::SmallVector<mlir::Value, 4> wLoadOcValid(regM), wLoadOutBase(regM);
        llvm::SmallVector<mlir::Value, 4> owI32(regN), owValid(regN), baseWI32(regN);
        llvm::SmallVector<mlir::Value, 4> xLoadOwValid(regN), xLoadBaseWI32(regN);
        const mlir::Value shWRowBase0 = rewriter.create<mlir::arith::MulIOp>(loc, ty, idxConst(kPadW));
        const mlir::Value shWStoreBase0 = coalesceWByOut
            ? rewriter.create<mlir::arith::AddIOp>(
                  loc, rewriter.create<mlir::arith::MulIOp>(loc, tx, idxConst(kPadW)), ty)
            : rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase0, tx);
        const mlir::Value shXStoreBase0 = coalesceXByCh
            ? rewriter.create<mlir::arith::AddIOp>(
                  loc, rewriter.create<mlir::arith::MulIOp>(loc, tx, idxConst(tilePadX)), ty)
            : rewriter.create<mlir::arith::AddIOp>(
                  loc, rewriter.create<mlir::arith::MulIOp>(loc, ty, idxConst(tilePadX)), tx);
        auto shWStoreIdxAt = [&](int r) -> mlir::Value {
          return (r == 0)
              ? shWStoreBase0
              : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, shWStoreBase0, idxConst(r * 16 * kPadW)));
        };
        auto shXStoreIdxAt = [&](int cIdx) -> mlir::Value {
          return (cIdx == 0)
              ? shXStoreBase0
              : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, shXStoreBase0, idxConst(cIdx * 16)));
        };
        for (int r = 0; r < regM; ++r) {
          const mlir::Value rOff = i32Const(r * 16);
          ocI32[r] = rewriter.create<mlir::arith::AddIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, tyI32), rOff);
          ocValid[r] = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ocI32[r], oCI32);
          if (coalesceWByOut) {
            const mlir::Value ocLoadI32 = rewriter.create<mlir::arith::AddIOp>(
                loc, rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, txI32), rOff);
            wLoadOcValid[r] =
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ocLoadI32, oCI32);
            const mlir::Value ocLoadIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocLoadI32);
            wLoadOutBase[r] = rewriter.create<mlir::arith::AddIOp>(
                loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocLoadIdx, wStrOut));
          } else {
            wLoadOcValid[r] = ocValid[r];
            const mlir::Value ocLoadIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32[r]);
            wLoadOutBase[r] = rewriter.create<mlir::arith::AddIOp>(
                loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocLoadIdx, wStrOut));
          }
        }
        for (int cIdx = 0; cIdx < regN; ++cIdx) {
          const mlir::Value cOff = i32Const(cIdx * 16);
          owI32[cIdx] = rewriter.create<mlir::arith::AddIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, ow0I32, txI32), cOff);
          owValid[cIdx] =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, owI32[cIdx], oWI32);
          baseWI32[cIdx] = rewriter.create<mlir::arith::SubIOp>(loc, owI32[cIdx], padBeforeI32[0]);
          if (coalesceXByCh) {
            const mlir::Value owLoadI32 = rewriter.create<mlir::arith::AddIOp>(
                loc, rewriter.create<mlir::arith::AddIOp>(loc, ow0I32, tyI32), cOff);
            xLoadOwValid[cIdx] =
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, owLoadI32, oWI32);
            xLoadBaseWI32[cIdx] = rewriter.create<mlir::arith::SubIOp>(loc, owLoadI32, padBeforeI32[0]);
          } else {
            xLoadOwValid[cIdx] = owValid[cIdx];
            xLoadBaseWI32[cIdx] = baseWI32[cIdx];
          }
        }

        llvm::SmallVector<mlir::Value, 17> initKwArgs(static_cast<size_t>(numAcc), zeroF32);
        llvm::SmallVector<mlir::Type, 16> accTypes(static_cast<size_t>(numAcc), f32Ty);
        llvm::SmallVector<mlir::Type, 17> kwArgTypes(static_cast<size_t>(numAcc), f32Ty);
        if (useDoubleBufConv1d) {
          initKwArgs.push_back(trueI1);
          kwArgTypes.push_back(rewriter.getI1Type());
        }
        auto kwLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), kDimIdx[0], idxConst(1), initKwArgs);
        rewriter.setInsertionPointToStart(kwLoop.getBody());
        {
          const mlir::Value kwIdx = kwLoop.getInductionVar();
          const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
          const mlir::Value stepW = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
              ? kwI32
              : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32, dilI32[0]));
          const mlir::Value iwTileMin = rewriter.create<mlir::arith::AddIOp>(loc, baseW0I32, stepW);
          const mlir::Value iwTileMax = rewriter.create<mlir::arith::AddIOp>(loc, iwTileMin, i32Const(regN * 16 - 1));
          const mlir::Value tileAnyIn = rewriter.create<mlir::arith::AndIOp>(
              loc,
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwTileMax, i32Const(0)),
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwTileMin, inExtWI32));
          const mlir::Value tapTileFull = rewriter.create<mlir::arith::AndIOp>(
              loc, outTileFull,
              rewriter.create<mlir::arith::AndIOp>(
                  loc,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwTileMin, i32Const(0)),
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwTileMax, inExtWI32)));
          auto tapIf = rewriter.create<mlir::scf::IfOp>(loc, kwArgTypes, tileAnyIn, /*withElseRegion=*/true);

          rewriter.setInsertionPointToStart(&tapIf.getThenRegion().front());
          llvm::SmallVector<mlir::Value, 4> iwValid(regN), xLoadIwValid(regN), xTapColBase(regN), wTapBase(regM);
          for (int cIdx = 0; cIdx < regN; ++cIdx) {
            const mlir::Value iwI32 = rewriter.create<mlir::arith::AddIOp>(loc, baseWI32[cIdx], stepW);
            iwValid[cIdx] = rewriter.create<mlir::arith::AndIOp>(
                loc, owValid[cIdx],
                rewriter.create<mlir::arith::AndIOp>(
                    loc,
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0)),
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inExtWI32)));
            if (coalesceXByCh) {
              const mlir::Value iwLoadI32 = rewriter.create<mlir::arith::AddIOp>(loc, xLoadBaseWI32[cIdx], stepW);
              xLoadIwValid[cIdx] = rewriter.create<mlir::arith::AndIOp>(
                  loc, xLoadOwValid[cIdx],
                  rewriter.create<mlir::arith::AndIOp>(
                      loc,
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwLoadI32, i32Const(0)),
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwLoadI32, inExtWI32)));
              const mlir::Value safeIwI32 =
                  rewriter.create<mlir::arith::SelectOp>(loc, xLoadIwValid[cIdx], iwLoadI32, i32Const(0));
              const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
              xTapColBase[cIdx] = rewriter.create<mlir::arith::AddIOp>(
                  loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
            } else {
              xLoadIwValid[cIdx] = iwValid[cIdx];
              const mlir::Value safeIwI32 =
                  rewriter.create<mlir::arith::SelectOp>(loc, iwValid[cIdx], iwI32, i32Const(0));
              const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
              xTapColBase[cIdx] = rewriter.create<mlir::arith::AddIOp>(
                  loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
            }
          }
          const mlir::Value wTapOff = rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrTap);
          for (int r = 0; r < regM; ++r) {
            wTapBase[r] = rewriter.create<mlir::arith::AddIOp>(loc, wLoadOutBase[r], wTapOff);
          }

          llvm::SmallVector<mlir::Type, 8> loadValTypes(static_cast<size_t>(regM + regN), f32Ty);
          auto emitLoadTileToRegs = [&](mlir::Value tileI32) -> llvm::SmallVector<mlir::Value, 8> {
            const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(loc, tileI32, i32Const(16));
            const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
            const mlir::Value fullKTile =
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, remIcI32, i32Const(16));
            const mlir::Value allInBounds = rewriter.create<mlir::arith::AndIOp>(loc, tapTileFull, fullKTile);
            const mlir::Value wIcI32 =
                rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, coalesceWByOut ? tyI32 : txI32);
            const mlir::Value wIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, wIcI32);
            const mlir::Value wIcTerm = rewriter.create<mlir::arith::MulIOp>(loc, wIcIdx, wStrIn);
            const mlir::Value xIcI32 =
                rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, coalesceXByCh ? txI32 : tyI32);
            const mlir::Value xIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xIcI32);
            const mlir::Value xIcTerm = rewriter.create<mlir::arith::MulIOp>(loc, xIcIdx, xStrC);

            // Workgroup-uniform interior fast load path: issues all regM weight loads and all regN
            // activation loads back-to-back into registers with zero inner branches.
            auto loadIf = rewriter.create<mlir::scf::IfOp>(loc, loadValTypes, allInBounds, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&loadIf.getThenRegion().front());
            {
              llvm::SmallVector<mlir::Value, 8> outVals;
              outVals.reserve(static_cast<size_t>(regM + regN));
              for (int r = 0; r < regM; ++r) {
                const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(loc, wTapBase[r], wIcTerm);
                outVals.push_back(widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy));
              }
              for (int cIdx = 0; cIdx < regN; ++cIdx) {
                const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(loc, xTapColBase[cIdx], xIcTerm);
                outVals.push_back(widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy));
              }
              rewriter.create<mlir::scf::YieldOp>(loc, outVals);
            }
            rewriter.setInsertionPointToStart(&loadIf.getElseRegion().front());
            {
              llvm::SmallVector<mlir::Value, 8> outVals;
              outVals.reserve(static_cast<size_t>(regM + regN));
              const mlir::Value wIcOk =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, wIcI32, iCI32);
              for (int r = 0; r < regM; ++r) {
                const mlir::Value wLoadOk = rewriter.create<mlir::arith::AndIOp>(loc, wLoadOcValid[r], wIcOk);
                auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wLoadOk, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
                const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(loc, wTapBase[r], wIcTerm);
                const mlir::Value wVal =
                    widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wVal});
                rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
                rewriter.setInsertionPointAfter(wIf);
                outVals.push_back(wIf.getResult(0));
              }
              const mlir::Value xIcOk =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, xIcI32, iCI32);
              for (int cIdx = 0; cIdx < regN; ++cIdx) {
                const mlir::Value xLoadOk = rewriter.create<mlir::arith::AndIOp>(loc, xLoadIwValid[cIdx], xIcOk);
                auto xIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, xLoadOk, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&xIf.getThenRegion().front());
                const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(loc, xTapColBase[cIdx], xIcTerm);
                const mlir::Value xVal =
                    widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{xVal});
                rewriter.setInsertionPointToStart(&xIf.getElseRegion().front());
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
                rewriter.setInsertionPointAfter(xIf);
                outVals.push_back(xIf.getResult(0));
              }
              rewriter.create<mlir::scf::YieldOp>(loc, outVals);
            }
            rewriter.setInsertionPointAfter(loadIf);
            return llvm::SmallVector<mlir::Value, 8>(loadIf.getResults().begin(), loadIf.getResults().end());
          };

          auto emitStoreRegsToShared = [&](mlir::ValueRange vals, mlir::Value dstWBufOff, mlir::Value dstXBufOff,
                                           mlir::Value dstSafeIdx, mlir::Value prevSafe) {
            mlir::Value localSafe = prevSafe;
            for (int r = 0; r < regM; ++r) {
              const mlir::Value v = vals[static_cast<size_t>(r)];
              localSafe = rewriter.create<mlir::arith::AndIOp>(loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, v, 76u));
              const mlir::Value dstIdx =
                  rewriter.create<mlir::arith::AddIOp>(loc, dstWBufOff, shWStoreIdxAt(r));
              rewriter.create<mlir::memref::StoreOp>(loc, v, shW, mlir::ValueRange{dstIdx});
            }
            for (int cIdx = 0; cIdx < regN; ++cIdx) {
              const mlir::Value v = vals[static_cast<size_t>(regM + cIdx)];
              localSafe = rewriter.create<mlir::arith::AndIOp>(loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, v, 76u));
              const mlir::Value dstIdx =
                  rewriter.create<mlir::arith::AddIOp>(loc, dstXBufOff, shXStoreIdxAt(cIdx));
              rewriter.create<mlir::memref::StoreOp>(loc, v, shX, mlir::ValueRange{dstIdx});
            }
            // Monotonic latch: any subnormal/tiny/Inf/NaN operand drops the workgroup to the
            // exact SoftFloat32 cold arm for this and all subsequent tiles of the output block.
            const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
            auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
            rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{dstSafeIdx});
            rewriter.setInsertionPointAfter(unsafeIf);
          };

          auto emitComputeTile = [&](mlir::Value curWBufOff, mlir::Value curXBufOff, mlir::Value tileSafe,
                                     mlir::Value fullKTile, mlir::Value kLimIdx,
                                     mlir::ValueRange inAccs) -> llvm::SmallVector<mlir::Value, 16> {
            const mlir::Value curWReadBase = rewriter.create<mlir::arith::AddIOp>(loc, curWBufOff, shWRowBase0);
            const mlir::Value curXReadBase = rewriter.create<mlir::arith::AddIOp>(loc, curXBufOff, tx);
            auto curShWReadIdx = [&](int r, mlir::Value kVal) -> mlir::Value {
              const mlir::Value base = (r == 0)
                  ? curWReadBase
                  : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, curWReadBase, idxConst(r * 16 * kPadW)));
              return rewriter.create<mlir::arith::AddIOp>(loc, base, kVal);
            };
            auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, tileSafe, /*withElseRegion=*/true);

            // Hot arm (workgroup-uniform): pure hardware FP32 FMUL+FADD (nd4j.subnormal_free),
            // 0 inner selects (all w finite + padded x == +0.0f + acc starts at +0.0f => bit-exact).
            // 4-way unrolled full K=16 loop minimizes branch/index overhead and maximizes LDS/FP32 overlap.
            rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
            {
              auto emitFastKStep = [&](mlir::Value kVal, llvm::SmallVector<mlir::Value, 16>& curAccs) {
                const mlir::Value shXRowBase = rewriter.create<mlir::arith::AddIOp>(
                    loc, curXReadBase, rewriter.create<mlir::arith::MulIOp>(loc, kVal, idxConst(tilePadX)));
                llvm::SmallVector<mlir::Value, 4> wv(regM), xv(regN);
                for (int r = 0; r < regM; ++r) {
                  wv[r] = rewriter.create<mlir::memref::LoadOp>(loc, shW, mlir::ValueRange{curShWReadIdx(r, kVal)});
                }
                for (int cIdx = 0; cIdx < regN; ++cIdx) {
                  const mlir::Value xIdx = (cIdx == 0)
                      ? shXRowBase
                      : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, shXRowBase, idxConst(cIdx * 16)));
                  xv[cIdx] = rewriter.create<mlir::memref::LoadOp>(loc, shX, mlir::ValueRange{xIdx});
                }
                for (int r = 0; r < regM; ++r) {
                  for (int cIdx = 0; cIdx < regN; ++cIdx) {
                    const size_t slot = static_cast<size_t>(r * regN + cIdx);
                    const mlir::Value prod = tagSubnormalFree(
                        rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv[cIdx], wv[r]), true);
                    curAccs[slot] = tagSubnormalFree(
                        rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, curAccs[slot], prod), true);
                  }
                }
              };

              auto fullKIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, fullKTile, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&fullKIf.getThenRegion().front());
              {
                auto kLoop4 = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), idxConst(16), idxConst(4), inAccs);
                rewriter.setInsertionPointToStart(kLoop4.getBody());
                const mlir::Value k0 = kLoop4.getInductionVar();
                const mlir::Value k1 = rewriter.create<mlir::arith::AddIOp>(loc, k0, idxConst(1));
                const mlir::Value k2 = rewriter.create<mlir::arith::AddIOp>(loc, k0, idxConst(2));
                const mlir::Value k3 = rewriter.create<mlir::arith::AddIOp>(loc, k0, idxConst(3));
                llvm::SmallVector<mlir::Value, 16> curAccs(kLoop4.getRegionIterArgs().begin(),
                                                           kLoop4.getRegionIterArgs().end());
                emitFastKStep(k0, curAccs);
                emitFastKStep(k1, curAccs);
                emitFastKStep(k2, curAccs);
                emitFastKStep(k3, curAccs);
                rewriter.create<mlir::scf::YieldOp>(loc, curAccs);
                rewriter.setInsertionPointAfter(kLoop4);
                rewriter.create<mlir::scf::YieldOp>(loc, kLoop4.getResults());
              }
              rewriter.setInsertionPointToStart(&fullKIf.getElseRegion().front());
              {
                auto kLoopTail = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), kLimIdx, idxConst(1), inAccs);
                rewriter.setInsertionPointToStart(kLoopTail.getBody());
                llvm::SmallVector<mlir::Value, 16> curAccs(kLoopTail.getRegionIterArgs().begin(),
                                                           kLoopTail.getRegionIterArgs().end());
                emitFastKStep(kLoopTail.getInductionVar(), curAccs);
                rewriter.create<mlir::scf::YieldOp>(loc, curAccs);
                rewriter.setInsertionPointAfter(kLoopTail);
                rewriter.create<mlir::scf::YieldOp>(loc, kLoopTail.getResults());
              }
              rewriter.setInsertionPointAfter(fullKIf);
              rewriter.create<mlir::scf::YieldOp>(loc, fullKIf.getResults());
            }

            // Cold arm (exact SoftFloat32): 1 mul + 1 add call site via compact regM*regN slot loop.
            rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
            {
              auto kLoopSlow = rewriter.create<mlir::scf::ForOp>(
                  loc, idxConst(0), kLimIdx, idxConst(1), inAccs);
              rewriter.setInsertionPointToStart(kLoopSlow.getBody());
              const mlir::Value k = kLoopSlow.getInductionVar();
              const mlir::Value shXRowBase = rewriter.create<mlir::arith::AddIOp>(
                  loc, curXReadBase, rewriter.create<mlir::arith::MulIOp>(loc, k, idxConst(tilePadX)));
              llvm::SmallVector<mlir::Value, 4> wv(regM), xv(regN);
              for (int r = 0; r < regM; ++r) {
                wv[r] = rewriter.create<mlir::memref::LoadOp>(loc, shW, mlir::ValueRange{curShWReadIdx(r, k)});
              }
              for (int cIdx = 0; cIdx < regN; ++cIdx) {
                const mlir::Value xIdx = (cIdx == 0)
                    ? shXRowBase
                    : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, shXRowBase, idxConst(cIdx * 16)));
                xv[cIdx] = rewriter.create<mlir::memref::LoadOp>(loc, shX, mlir::ValueRange{xIdx});
              }
              auto slotLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, idxConst(0), idxConst(numAcc), idxConst(1), kLoopSlow.getRegionIterArgs());
              rewriter.setInsertionPointToStart(slotLoop.getBody());
              {
                const mlir::Value s = slotLoop.getInductionVar();
                const mlir::Value rIdx = rewriter.create<mlir::arith::DivUIOp>(loc, s, idxConst(regN));
                const mlir::Value cIdxVal = rewriter.create<mlir::arith::RemUIOp>(loc, s, idxConst(regN));
                mlir::Value wSel = wv[0];
                for (int r = 1; r < regM; ++r) {
                  const mlir::Value isR =
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, rIdx, idxConst(r));
                  wSel = rewriter.create<mlir::arith::SelectOp>(loc, isR, wv[r], wSel);
                }
                mlir::Value xSel = xv[0];
                mlir::Value iwSel = iwValid[0];
                for (int cIdx = 1; cIdx < regN; ++cIdx) {
                  const mlir::Value isC =
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, cIdxVal, idxConst(cIdx));
                  xSel = rewriter.create<mlir::arith::SelectOp>(loc, isC, xv[cIdx], xSel);
                  iwSel = rewriter.create<mlir::arith::SelectOp>(loc, isC, iwValid[cIdx], iwSel);
                }
                mlir::Value prev = slotLoop.getRegionIterArg(0);
                for (int slot = 1; slot < numAcc; ++slot) {
                  const mlir::Value isSlot =
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(slot));
                  prev = rewriter.create<mlir::arith::SelectOp>(
                      loc, isSlot, slotLoop.getRegionIterArg(static_cast<unsigned>(slot)), prev);
                }
                const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xSel, wSel);
                const mlir::Value sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, prev, prod);
                const mlir::Value updated = rewriter.create<mlir::arith::SelectOp>(loc, iwSel, sum, prev);
                llvm::SmallVector<mlir::Value, 16> nextAccs(static_cast<size_t>(numAcc));
                for (int slot = 0; slot < numAcc; ++slot) {
                  const mlir::Value isSlot =
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(slot));
                  nextAccs[static_cast<size_t>(slot)] = rewriter.create<mlir::arith::SelectOp>(
                      loc, isSlot, updated, slotLoop.getRegionIterArg(static_cast<unsigned>(slot)));
                }
                rewriter.create<mlir::scf::YieldOp>(loc, nextAccs);
              }
              rewriter.setInsertionPointAfter(slotLoop);
              rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
              rewriter.setInsertionPointAfter(kLoopSlow);
              rewriter.create<mlir::scf::YieldOp>(loc, kLoopSlow.getResults());
            }

            rewriter.setInsertionPointAfter(safeIf);
            return llvm::SmallVector<mlir::Value, 16>(safeIf.getResults().begin(), safeIf.getResults().end());
          };

          if (useDoubleBufConv1d) {
            const mlir::Value hasAnyIc =
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, numIcTiles, idxConst(0));
            auto anyIcIf = rewriter.create<mlir::scf::IfOp>(loc, kwArgTypes, hasAnyIc, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&anyIcIf.getThenRegion().front());
            {
              const mlir::Value kwPrevSafe = kwLoop.getRegionIterArg(static_cast<unsigned>(numAcc));
              // Prologue: load icTile 0 into buffer 0, update shSafe[0], single barrier.
              const auto tile0Vals = emitLoadTileToRegs(i32Const(0));
              emitStoreRegsToShared(tile0Vals, idxConst(0), idxConst(0), idxConst(0), kwPrevSafe);
              rewriter.create<mlir::gpu::BarrierOp>(loc);

              auto icTileLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, idxConst(0), numIcTiles, idxConst(1), kwLoop.getRegionIterArgs());
              rewriter.setInsertionPointToStart(icTileLoop.getBody());
              {
                const mlir::Value icTileIdx = icTileLoop.getInductionVar();
                const mlir::Value icTileI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, icTileIdx);
                const mlir::Value curBufBit = rewriter.create<mlir::arith::AndIOp>(loc, icTileI32, i32Const(1));
                const mlir::Value curBufIs0 =
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, curBufBit, i32Const(0));
                const mlir::Value curBufIdx =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(0), idxConst(1));
                const mlir::Value nextBufIdx =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(1), idxConst(0));
                const mlir::Value curWBufOff =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(0), idxConst(shWPlane));
                const mlir::Value curXBufOff =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(0), idxConst(shXPlane));
                const mlir::Value nextWBufOff =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(shWPlane), idxConst(0));
                const mlir::Value nextXBufOff =
                    rewriter.create<mlir::arith::SelectOp>(loc, curBufIs0, idxConst(shXPlane), idxConst(0));

                const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(loc, icTileI32, i32Const(16));
                const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
                const mlir::Value fullKTile =
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, remIcI32, i32Const(16));
                const mlir::Value kLimI32 =
                    rewriter.create<mlir::arith::SelectOp>(loc, fullKTile, i32Const(16), remIcI32);
                const mlir::Value kLimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kLimI32);

                // Read curBuf safety flag (strictly read-only during this iteration; next tile writes nextBuf).
                const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::ne,
                    rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{curBufIdx}),
                    i32Const(0));

                // Step A: Issue global loads for icTile+1 into registers BEFORE k=0..15 compute
                // so DRAM/L2 load latency overlaps with 4-way unrolled FP32 arithmetic.
                const mlir::Value nextIcTileIdx = rewriter.create<mlir::arith::AddIOp>(loc, icTileIdx, idxConst(1));
                const mlir::Value hasNext = rewriter.create<mlir::arith::CmpIOp>(
                    loc, mlir::arith::CmpIPredicate::ult, nextIcTileIdx, numIcTiles);
                auto prefetchIf =
                    rewriter.create<mlir::scf::IfOp>(loc, loadValTypes, hasNext, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&prefetchIf.getThenRegion().front());
                {
                  const mlir::Value nextIcTileI32 = rewriter.create<mlir::arith::AddIOp>(loc, icTileI32, i32Const(1));
                  const auto nextVals = emitLoadTileToRegs(nextIcTileI32);
                  rewriter.create<mlir::scf::YieldOp>(loc, nextVals);
                }
                rewriter.setInsertionPointToStart(&prefetchIf.getElseRegion().front());
                {
                  llvm::SmallVector<mlir::Value, 8> zeros(static_cast<size_t>(regM + regN), zeroF32);
                  rewriter.create<mlir::scf::YieldOp>(loc, zeros);
                }
                rewriter.setInsertionPointAfter(prefetchIf);

                // Step B: Compute icTile from curBuf while next tile's global loads are in flight.
                const auto inAccs = icTileLoop.getRegionIterArgs().take_front(static_cast<size_t>(numAcc));
                const auto updatedAccs = emitComputeTile(curWBufOff, curXBufOff, tileSafe, fullKTile, kLimIdx, inAccs);

                // Step C: Store prefetched icTile+1 registers into nextBuf + propagate safety latch.
                auto storeNextIf = rewriter.create<mlir::scf::IfOp>(loc, hasNext, /*withElseRegion=*/false);
                rewriter.setInsertionPointToStart(&storeNextIf.getThenRegion().front());
                emitStoreRegsToShared(prefetchIf.getResults(), nextWBufOff, nextXBufOff, nextBufIdx, tileSafe);
                rewriter.setInsertionPointAfter(storeNextIf);

                // Step D: Single barrier per icTile (publishes nextBuf for icTile+1, and drains curBuf
                // reads before icTile+2 or the next kw prologue overwrites buffer 0).
                rewriter.create<mlir::gpu::BarrierOp>(loc);

                llvm::SmallVector<mlir::Value, 17> yieldVals(updatedAccs.begin(), updatedAccs.end());
                yieldVals.push_back(tileSafe);
                rewriter.create<mlir::scf::YieldOp>(loc, yieldVals);
              }
              rewriter.setInsertionPointAfter(icTileLoop);
              rewriter.create<mlir::scf::YieldOp>(loc, icTileLoop.getResults());
            }
            rewriter.setInsertionPointToStart(&anyIcIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, kwLoop.getRegionIterArgs());
            rewriter.setInsertionPointAfter(anyIcIf);
            rewriter.create<mlir::scf::YieldOp>(loc, anyIcIf.getResults());
          } else {
            auto icTileLoop = rewriter.create<mlir::scf::ForOp>(
                loc, idxConst(0), numIcTiles, idxConst(1), kwLoop.getRegionIterArgs());
            rewriter.setInsertionPointToStart(icTileLoop.getBody());
            {
              const mlir::Value icTileI32 =
                  rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, icTileLoop.getInductionVar());
              const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(loc, icTileI32, i32Const(16));
              const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
              const mlir::Value fullKTile =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, remIcI32, i32Const(16));
              const mlir::Value kLimI32 =
                  rewriter.create<mlir::arith::SelectOp>(loc, fullKTile, i32Const(16), remIcI32);
              const mlir::Value kLimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kLimI32);

              const auto tileVals = emitLoadTileToRegs(icTileI32);
              emitStoreRegsToShared(tileVals, idxConst(0), idxConst(0), idxConst(0), trueI1);
              rewriter.create<mlir::gpu::BarrierOp>(loc);

              const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::ne,
                  rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                  i32Const(0));
              const auto updatedAccs =
                  emitComputeTile(idxConst(0), idxConst(0), tileSafe, fullKTile, kLimIdx, icTileLoop.getRegionIterArgs());

              rewriter.create<mlir::gpu::BarrierOp>(loc);
              rewriter.create<mlir::scf::YieldOp>(loc, updatedAccs);
            }
            rewriter.setInsertionPointAfter(icTileLoop);
            rewriter.create<mlir::scf::YieldOp>(loc, icTileLoop.getResults());
          }

          rewriter.setInsertionPointToStart(&tapIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, kwLoop.getRegionIterArgs());
          rewriter.setInsertionPointAfter(tapIf);
          rewriter.create<mlir::scf::YieldOp>(loc, tapIf.getResults());
        }
        rewriter.setInsertionPointAfter(kwLoop);

        const mlir::Value yBatchBase = rewriter.create<mlir::arith::AddIOp>(
            loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, yStrIdx[0]));
        for (int r = 0; r < regM; ++r) {
          auto rowIf = rewriter.create<mlir::scf::IfOp>(loc, ocValid[r], /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(&rowIf.getThenRegion().front());
          const mlir::Value ocOutIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32[r]);
          const mlir::Value biasVal = loadBias(ocOutIdx);
          const mlir::Value yRowBase = rewriter.create<mlir::arith::AddIOp>(
              loc, yBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, ocOutIdx, yStrIdx[cAxis]));
          for (int cIdx = 0; cIdx < regN; ++cIdx) {
            auto colIf = rewriter.create<mlir::scf::IfOp>(loc, owValid[cIdx], /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(&colIf.getThenRegion().front());
            const mlir::Value owOutIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, owI32[cIdx]);
            const mlir::Value yAddr = rewriter.create<mlir::arith::AddIOp>(
                loc, yRowBase, rewriter.create<mlir::arith::MulIOp>(loc, owOutIdx, yStrIdx[spAxis[0]]));
            finalizeAndStore(kwLoop.getResult(static_cast<unsigned>(r * regN + cIdx)), yAddr, biasVal);
            rewriter.setInsertionPointAfter(colIf);
          }
          rewriter.setInsertionPointAfter(rowIf);
        }
      };

      if (useBigTileStatic) {
        // ── Big-tile SPIR-V binary: 64x64x16 (4x4, 16 outputs/thread, 8.5 KB smem) ──
        const mlir::Value ocTiles64 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(63)), i32Const(64));
        const mlir::Value owTiles64 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, i32Const(63)), i32Const(64));
        const mlir::Value totalTiles64I32 = rewriter.create<mlir::arith::MulIOp>(
            loc, rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, ocTiles64), owTiles64);
        emitRegBlockedTile(/*regM=*/4, /*regN=*/4, kBigPadX, ocTiles64, owTiles64, totalTiles64I32);
      } else {
        // ── Medium/small SPIR-V binary: 32x32x16 (2x2) + 16x64x16 (1x4) + 16x16x16 ──
        const mlir::Value ocTiles32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(31)), i32Const(32));
        const mlir::Value owTiles32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, i32Const(31)), i32Const(32));
        const mlir::Value totalTiles32I32 = rewriter.create<mlir::arith::MulIOp>(
            loc, rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, ocTiles32), owTiles32);
        const mlir::Value useMidTile = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::AndIOp>(
                loc,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, oCI32, i32Const(32)),
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, oWI32, i32Const(32))),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, totalTiles32I32, i32Const(64)));

        auto tileModeIf = rewriter.create<mlir::scf::IfOp>(loc, useMidTile, /*withElseRegion=*/true);

        rewriter.setInsertionPointToStart(&tileModeIf.getThenRegion().front());
        emitRegBlockedTile(/*regM=*/2, /*regN=*/2, kPadX, ocTiles32, owTiles32, totalTiles32I32);

        rewriter.setInsertionPointToStart(&tileModeIf.getElseRegion().front());
        {
        // Narrow-channel wide-spatial fast path (e.g. Kokoro conv_post oC=22, oW=10080;
        // Piper conv_post oC=1, oW=50000+): 16x64x16 (regM=1, regN=4 = 4 outputs/thread,
        // same 4 accumulators as 32x32x16 -> 4x fewer tiles, weight loads & barriers).
        const mlir::Value ocTiles16Narrow = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(15)), i32Const(16));
        const mlir::Value owTiles64Narrow = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, i32Const(63)), i32Const(64));
        const mlir::Value totalTiles16x64I32 = rewriter.create<mlir::arith::MulIOp>(
            loc, rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, ocTiles16Narrow), owTiles64Narrow);
        const mlir::Value useNarrowTile = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, oWI32, i32Const(64)),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, totalTiles16x64I32, i32Const(32)));
        auto narrowModeIf = rewriter.create<mlir::scf::IfOp>(loc, useNarrowTile, /*withElseRegion=*/true);

        rewriter.setInsertionPointToStart(&narrowModeIf.getThenRegion().front());
        emitRegBlockedTile(/*regM=*/1, /*regN=*/4, kBigPadX, ocTiles16Narrow, owTiles64Narrow, totalTiles16x64I32);

        // ── Fallback path: 16x16x16 shared-memory tile for tiny shapes ────────
        rewriter.setInsertionPointToStart(&narrowModeIf.getElseRegion().front());
        {
        const mlir::Value shWRowBase = rewriter.create<mlir::arith::MulIOp>(loc, ty, idxConst(kSmallPad));
        const mlir::Value shStoreIdx = rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase, tx);
        const mlir::Value ocTilesI32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(15)), i32Const(16));
        const mlir::Value owTilesI32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, i32Const(15)), i32Const(16));
        const mlir::Value totalTilesI32 = rewriter.create<mlir::arith::MulIOp>(
            loc, rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, ocTilesI32), owTilesI32);
        const mlir::Value totalTiles = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalTilesI32);

        auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles, launch.getGridSize().x);
        rewriter.setInsertionPointToStart(groupLoop.getBody());

        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{idxConst(0)});
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value gI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, groupLoop.getInductionVar());
        const mlir::Value owTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, gI32, owTilesI32);
        const mlir::Value remOC = rewriter.create<mlir::arith::DivUIOp>(loc, gI32, owTilesI32);
        const mlir::Value ocTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remOC, ocTilesI32);
        const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remOC, ocTilesI32);

        const mlir::Value oc0I32 = rewriter.create<mlir::arith::MulIOp>(loc, ocTileI32, i32Const(16));
        const mlir::Value ow0I32 = rewriter.create<mlir::arith::MulIOp>(loc, owTileI32, i32Const(16));
        const mlir::Value ocI32 = rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, tyI32);
        const mlir::Value owI32 = rewriter.create<mlir::arith::AddIOp>(loc, ow0I32, txI32);
        const mlir::Value ocValid =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ocI32, oCI32);
        const mlir::Value owValid =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, owI32, oWI32);

        const mlir::Value bIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
        const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
        const mlir::Value owIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, owI32);
        const mlir::Value xBatchBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, xStrIdx[0]));
        const mlir::Value wOutBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrOut));
        const mlir::Value baseW0I32 = rewriter.create<mlir::arith::SubIOp>(loc, ow0I32, padBeforeI32[0]);
        const mlir::Value baseWI32 = rewriter.create<mlir::arith::SubIOp>(loc, owI32, padBeforeI32[0]);

        auto kwLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{zeroF32});
        rewriter.setInsertionPointToStart(kwLoop.getBody());
        {
          const mlir::Value kwIdx = kwLoop.getInductionVar();
          const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
          const mlir::Value stepW = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
              ? kwI32
              : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32, dilI32[0]));
          const mlir::Value iwTileMin = rewriter.create<mlir::arith::AddIOp>(loc, baseW0I32, stepW);
          const mlir::Value iwTileMax = rewriter.create<mlir::arith::AddIOp>(loc, iwTileMin, i32Const(15));
          const mlir::Value tileAnyIn = rewriter.create<mlir::arith::AndIOp>(
              loc,
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwTileMax, i32Const(0)),
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwTileMin, inExtWI32));
          auto tapIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tileAnyIn, /*withElseRegion=*/true);

          rewriter.setInsertionPointToStart(&tapIf.getThenRegion().front());
          const mlir::Value iwI32 = rewriter.create<mlir::arith::AddIOp>(loc, baseWI32, stepW);
          const mlir::Value iwValid = rewriter.create<mlir::arith::AndIOp>(
              loc, owValid,
              rewriter.create<mlir::arith::AndIOp>(
                  loc,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0)),
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inExtWI32)));
          const mlir::Value safeIwI32 = rewriter.create<mlir::arith::SelectOp>(loc, iwValid, iwI32, i32Const(0));
          const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
          const mlir::Value xTapColBase = rewriter.create<mlir::arith::AddIOp>(
              loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
          const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
              loc, wOutBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrTap));
          const mlir::Value activeFma = rewriter.create<mlir::arith::AndIOp>(loc, ocValid, iwValid);

          auto icTileLoop = rewriter.create<mlir::scf::ForOp>(
              loc, idxConst(0), numIcTiles, idxConst(1), mlir::ValueRange{kwLoop.getRegionIterArg(0)});
          rewriter.setInsertionPointToStart(icTileLoop.getBody());
          {
            const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(
                loc, rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, icTileLoop.getInductionVar()), i32Const(16));

            const mlir::Value wIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, txI32);
            const mlir::Value wLoadOk = rewriter.create<mlir::arith::AndIOp>(
                loc, ocValid,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, wIcI32, iCI32));
            auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wLoadOk, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
            const mlir::Value wIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, wIcI32);
            const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
                loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, wIcIdx, wStrIn));
            const mlir::Value wVal =
                widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wVal});
            rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
            rewriter.setInsertionPointAfter(wIf);
            const mlir::Value loadedW = wIf.getResult(0);
            rewriter.create<mlir::memref::StoreOp>(loc, loadedW, shW, mlir::ValueRange{shStoreIdx});

            const mlir::Value xIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, tyI32);
            const mlir::Value xLoadOk = rewriter.create<mlir::arith::AndIOp>(
                loc, iwValid,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, xIcI32, iCI32));
            auto xIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, xLoadOk, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&xIf.getThenRegion().front());
            const mlir::Value xIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xIcI32);
            const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
                loc, xTapColBase, rewriter.create<mlir::arith::MulIOp>(loc, xIcIdx, xStrC));
            const mlir::Value xVal =
                widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{xVal});
            rewriter.setInsertionPointToStart(&xIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
            rewriter.setInsertionPointAfter(xIf);
            const mlir::Value loadedX = xIf.getResult(0);
            rewriter.create<mlir::memref::StoreOp>(loc, loadedX, shX, mlir::ValueRange{shStoreIdx});

            const mlir::Value localSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, emitIsSafeF32(rewriter, loc, loadedW, 76u), emitIsSafeF32(rewriter, loc, loadedX, 76u));
            const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
            auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
            rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{idxConst(0)});
            rewriter.setInsertionPointAfter(unsafeIf);

            rewriter.create<mlir::gpu::BarrierOp>(loc);

            const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
            const mlir::Value kLimI32 = rewriter.create<mlir::arith::SelectOp>(
                loc,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remIcI32, i32Const(16)),
                remIcI32, i32Const(16));
            const mlir::Value kLimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kLimI32);

            const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne,
                rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                i32Const(0));
            auto fmaIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, activeFma, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&fmaIf.getThenRegion().front());
            auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tileSafe, /*withElseRegion=*/true);
            auto emitSmallKLoop = [&](bool fast) -> mlir::Value {
              auto kLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, idxConst(0), kLimIdx, idxConst(1), mlir::ValueRange{icTileLoop.getRegionIterArg(0)});
              rewriter.setInsertionPointToStart(kLoop.getBody());
              const mlir::Value k = kLoop.getInductionVar();
              const mlir::Value wv = rewriter.create<mlir::memref::LoadOp>(
                  loc, shW, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase, k)});
              const mlir::Value xv = rewriter.create<mlir::memref::LoadOp>(
                  loc, shX,
                  mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(
                      loc, rewriter.create<mlir::arith::MulIOp>(loc, k, idxConst(kSmallPad)), tx)});
              const mlir::Value prod =
                  tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv), fast);
              const mlir::Value nextAcc = tagSubnormalFree(
                  rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(0), prod), fast);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextAcc});
              rewriter.setInsertionPointAfter(kLoop);
              return kLoop.getResult(0);
            };
            rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitSmallKLoop(/*fast=*/true)});
            rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitSmallKLoop(/*fast=*/false)});
            rewriter.setInsertionPointAfter(safeIf);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{safeIf.getResult(0)});
            rewriter.setInsertionPointToStart(&fmaIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{icTileLoop.getRegionIterArg(0)});
            rewriter.setInsertionPointAfter(fmaIf);

            rewriter.create<mlir::gpu::BarrierOp>(loc);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{fmaIf.getResult(0)});
          }
          rewriter.setInsertionPointAfter(icTileLoop);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{icTileLoop.getResult(0)});

          rewriter.setInsertionPointToStart(&tapIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kwLoop.getRegionIterArg(0)});
          rewriter.setInsertionPointAfter(tapIf);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapIf.getResult(0)});
        }
        rewriter.setInsertionPointAfter(kwLoop);

        const mlir::Value outValid = rewriter.create<mlir::arith::AndIOp>(loc, ocValid, owValid);
        auto storeIf = rewriter.create<mlir::scf::IfOp>(loc, outValid, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&storeIf.getThenRegion().front());
        const mlir::Value yAddr = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc,
                rewriter.create<mlir::arith::AddIOp>(
                    loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, yStrIdx[0])),
                rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, yStrIdx[cAxis])),
            rewriter.create<mlir::arith::MulIOp>(loc, owIdx, yStrIdx[spAxis[0]]));
        finalizeAndStore(kwLoop.getResult(0), yAddr, loadBias(ocIdx));
        }
        }
      }

      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    if (useTiledConv1d) {
      // Wave 6: 4-pixel spatial register-tiled 1D forward convolution.
      // Reuses each loaded weight across 4 adjacent spatial output positions (4x lower
      // weight-fetch DRAM bandwidth on Broadcom V3D and subgroup-broadcast friendly in NCHW)
      // while preserving exact IEEE-754 F32 accumulation order per output pixel.
      const mlir::Value oWI32 = yExtI32[spAxis[0]];
      const mlir::Value inExtWI32 = xExtI32[spAxis[0]];
      const mlir::Value wTilesI32 =
          rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, i32Const(3)),
                                                i32Const(4));
      const mlir::Value totalWorkI32 = rewriter.create<mlir::arith::MulIOp>(
          loc, rewriter.create<mlir::arith::MulIOp>(loc, yExtI32[0], yExtI32[cAxis]), wTilesI32);
      const mlir::Value totalWork = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalWorkI32);
      const mlir::Value rowsPerGroup = idxConst(sched.rowsPerGroup);
      const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, totalWork, rewriter.create<mlir::arith::SubIOp>(loc, rowsPerGroup, idxConst(1))),
          rowsPerGroup);

      auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowGroups, launch.getGridSize().x);
      rewriter.setInsertionPointToStart(groupLoop.getBody());

      const mlir::Value work = rewriter.create<mlir::arith::AddIOp>(
          loc, rewriter.create<mlir::arith::MulIOp>(loc, groupLoop.getInductionVar(), rowsPerGroup),
          launch.getThreadIds().x);
      const mlir::Value workValid =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, work, totalWork);
      auto validIf = rewriter.create<mlir::scf::IfOp>(loc, workValid, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(&validIf.getThenRegion().front());

      const mlir::Value workI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, work);
      const mlir::Value wTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, workI32, wTilesI32);
      const mlir::Value remOC = rewriter.create<mlir::arith::DivUIOp>(loc, workI32, wTilesI32);
      const mlir::Value ocI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remOC, yExtI32[cAxis]);
      const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remOC, yExtI32[cAxis]);

      const mlir::Value batchIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
      const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
      const mlir::Value outW0I32 = rewriter.create<mlir::arith::MulIOp>(loc, wTileI32, i32Const(4));
      const mlir::Value outW0Idx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outW0I32);
      const mlir::Value xBatchBase = rewriter.create<mlir::arith::AddIOp>(
          loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, xStrIdx[0]));
      const mlir::Value wOutBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrIdx[wOutAxis]));
      const mlir::Value yBase = rewriter.create<mlir::arith::AddIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, yStrIdx[0])),
          rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, yStrIdx[cAxis]));
      const mlir::Value yAddr0 = rewriter.create<mlir::arith::AddIOp>(
          loc, yBase, rewriter.create<mlir::arith::MulIOp>(loc, outW0Idx, yStrIdx[spAxis[0]]));
      const mlir::Value bv = loadBias(ocIdx);
      const mlir::Value xStrW = xStrIdx[spAxis[0]];
      const mlir::Value xStrW2 = rewriter.create<mlir::arith::AddIOp>(loc, xStrW, xStrW);
      const mlir::Value xStrW3 = rewriter.create<mlir::arith::AddIOp>(loc, xStrW2, xStrW);
      const mlir::Value yStrW = yStrIdx[spAxis[0]];

      const mlir::Value outW3I32 = rewriter.create<mlir::arith::AddIOp>(loc, outW0I32, i32Const(3));
      const mlir::Value fullTile =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outW3I32, oWI32);
      auto tileIf = rewriter.create<mlir::scf::IfOp>(loc, fullTile, /*withElseRegion=*/true);

      // Full 4-pixel tile (99%+ of spatial positions).
      rewriter.setInsertionPointToStart(&tileIf.getThenRegion().front());
      const mlir::Value baseW0I32 = rewriter.create<mlir::arith::SubIOp>(loc, outW0I32, padBeforeI32[0]);
      const mlir::Value z0 = f32Const(0.0f);
      auto kwLoop = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{z0, z0, z0, z0});
      rewriter.setInsertionPointToStart(kwLoop.getBody());
      const mlir::Value kwIdx = kwLoop.getInductionVar();
      const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
      const mlir::Value stepW = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
          ? kwI32
          : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32, dilI32[0]));
      const mlir::Value iw0I32 = rewriter.create<mlir::arith::AddIOp>(loc, baseW0I32, stepW);
      const mlir::Value iw3I32 = rewriter.create<mlir::arith::AddIOp>(loc, iw0I32, i32Const(3));
      const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wOutBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[0]]));
      const mlir::Value allIn = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iw0I32, i32Const(0)),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iw3I32, inExtWI32));
      auto allInIf = rewriter.create<mlir::scf::IfOp>(
          loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, allIn, /*withElseRegion=*/true);

      // Fast interior: all 4 pixels in bounds -> zero per-pixel branching inside icLoop.
      rewriter.setInsertionPointToStart(&allInIf.getThenRegion().front());
      const mlir::Value iw0Idx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iw0I32);
      const mlir::Value xTapBase0 = rewriter.create<mlir::arith::AddIOp>(
          loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, iw0Idx, xStrW));
      auto icLoopFast = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), xChannelsIdx, idxConst(1),
          mlir::ValueRange{kwLoop.getRegionIterArg(0), kwLoop.getRegionIterArg(1),
                           kwLoop.getRegionIterArg(2), kwLoop.getRegionIterArg(3)});
      rewriter.setInsertionPointToStart(icLoopFast.getBody());
      {
        const mlir::Value ic = icLoopFast.getInductionVar();
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, ic, wStrIdx[wInAxis]));
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value xBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBase0, rewriter.create<mlir::arith::MulIOp>(loc, ic, xStrIdx[cAxis]));
        const mlir::Value xAddrs[4] = {
            xBase,
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW),
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW2),
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW3),
        };
        mlir::Value nexts[4];
        for (int p = 0; p < 4; ++p) {
          const mlir::Value xv =
              widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddrs[p]}), xElemTy);
          const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
          nexts[p] = rewriter.create<mlir::arith::AddFOp>(exactLoc, icLoopFast.getRegionIterArg(p), prod);
        }
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nexts[0], nexts[1], nexts[2], nexts[3]});
      }
      rewriter.setInsertionPointAfter(icLoopFast);
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{icLoopFast.getResult(0), icLoopFast.getResult(1),
                                icLoopFast.getResult(2), icLoopFast.getResult(3)});

      // Partial-boundary tap: mask out-of-bounds lanes without touching accumulator bits.
      rewriter.setInsertionPointToStart(&allInIf.getElseRegion().front());
      const mlir::Value anyIn = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iw3I32, i32Const(0)),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iw0I32, inExtWI32));
      auto anyInIf = rewriter.create<mlir::scf::IfOp>(
          loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, anyIn, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&anyInIf.getThenRegion().front());
      mlir::Value laneOk[4];
      mlir::Value laneXTapBase[4];
      for (int p = 0; p < 4; ++p) {
        const mlir::Value iwPI32 = p == 0
            ? iw0I32
            : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, iw0I32, i32Const(p)));
        laneOk[p] = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwPI32, i32Const(0)),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwPI32, inExtWI32));
        const mlir::Value safeIwI32 = rewriter.create<mlir::arith::SelectOp>(loc, laneOk[p], iwPI32, i32Const(0));
        const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
        laneXTapBase[p] = rewriter.create<mlir::arith::AddIOp>(
            loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
      }
      auto icLoopBound = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), xChannelsIdx, idxConst(1),
          mlir::ValueRange{kwLoop.getRegionIterArg(0), kwLoop.getRegionIterArg(1),
                           kwLoop.getRegionIterArg(2), kwLoop.getRegionIterArg(3)});
      rewriter.setInsertionPointToStart(icLoopBound.getBody());
      {
        const mlir::Value ic = icLoopBound.getInductionVar();
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, ic, wStrIdx[wInAxis]));
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value icXStr = rewriter.create<mlir::arith::MulIOp>(loc, ic, xStrIdx[cAxis]);
        mlir::Value nexts[4];
        for (int p = 0; p < 4; ++p) {
          const mlir::Value cur = icLoopBound.getRegionIterArg(p);
          const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(loc, laneXTapBase[p], icXStr);
          const mlir::Value xv =
              widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
          const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
          const mlir::Value added = rewriter.create<mlir::arith::AddFOp>(exactLoc, cur, prod);
          nexts[p] = rewriter.create<mlir::arith::SelectOp>(loc, laneOk[p], added, cur);
        }
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nexts[0], nexts[1], nexts[2], nexts[3]});
      }
      rewriter.setInsertionPointAfter(icLoopBound);
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{icLoopBound.getResult(0), icLoopBound.getResult(1),
                                icLoopBound.getResult(2), icLoopBound.getResult(3)});
      rewriter.setInsertionPointToStart(&anyInIf.getElseRegion().front());
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{kwLoop.getRegionIterArg(0), kwLoop.getRegionIterArg(1),
                                kwLoop.getRegionIterArg(2), kwLoop.getRegionIterArg(3)});
      rewriter.setInsertionPointAfter(anyInIf);
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{anyInIf.getResult(0), anyInIf.getResult(1),
                                anyInIf.getResult(2), anyInIf.getResult(3)});
      rewriter.setInsertionPointAfter(allInIf);
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{allInIf.getResult(0), allInIf.getResult(1),
                                allInIf.getResult(2), allInIf.getResult(3)});
      rewriter.setInsertionPointAfter(kwLoop);
      for (int p = 0; p < 4; ++p) {
        const mlir::Value addr = p == 0
            ? yAddr0
            : mlir::Value(rewriter.create<mlir::arith::AddIOp>(
                  loc, yAddr0, rewriter.create<mlir::arith::MulIOp>(loc, idxConst(p), yStrW)));
        finalizeAndStore(kwLoop.getResult(p), addr, bv);
      }

      // Tail (< 4 remaining spatial pixels).
      rewriter.setInsertionPointToStart(&tileIf.getElseRegion().front());
      const mlir::Value remCount =
          rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rewriter.create<mlir::arith::SubIOp>(loc, oWI32, outW0I32));
      auto tailLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), remCount, idxConst(1));
      rewriter.setInsertionPointToStart(tailLoop.getBody());
      const mlir::Value pIdx = tailLoop.getInductionVar();
      const mlir::Value pI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, pIdx);
      const mlir::Value outWPI32 = rewriter.create<mlir::arith::AddIOp>(loc, outW0I32, pI32);
      const mlir::Value baseWPI32 = rewriter.create<mlir::arith::SubIOp>(loc, outWPI32, padBeforeI32[0]);
      auto tailKwLoop = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{f32Const(0.0f)});
      rewriter.setInsertionPointToStart(tailKwLoop.getBody());
      {
        const mlir::Value kwIdxT = tailKwLoop.getInductionVar();
        const mlir::Value kwI32T = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdxT);
        const mlir::Value stepWT = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
            ? kwI32T
            : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32T, dilI32[0]));
        const mlir::Value iwI32T = rewriter.create<mlir::arith::AddIOp>(loc, baseWPI32, stepWT);
        const mlir::Value okT = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32T, i32Const(0)),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32T, inExtWI32));
        auto tapIfT = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, okT, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&tapIfT.getThenRegion().front());
        const mlir::Value iwIdxT = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32T);
        const mlir::Value xTapBaseT = rewriter.create<mlir::arith::AddIOp>(
            loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdxT, xStrW));
        const mlir::Value wTapBaseT = rewriter.create<mlir::arith::AddIOp>(
            loc, wOutBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdxT, wStrIdx[wTapAxis[0]]));
        auto icLoopT = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{tailKwLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointToStart(icLoopT.getBody());
        const mlir::Value icT = icLoopT.getInductionVar();
        const mlir::Value xAddrT = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBaseT, rewriter.create<mlir::arith::MulIOp>(loc, icT, xStrIdx[cAxis]));
        const mlir::Value wAddrT = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBaseT, rewriter.create<mlir::arith::MulIOp>(loc, icT, wStrIdx[wInAxis]));
        const mlir::Value xvT =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddrT}), xElemTy);
        const mlir::Value wvT =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddrT}), wElemTy);
        const mlir::Value prodT = rewriter.create<mlir::arith::MulFOp>(exactLoc, xvT, wvT);
        const mlir::Value nextT = rewriter.create<mlir::arith::AddFOp>(exactLoc, icLoopT.getRegionIterArg(0), prodT);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextT});
        rewriter.setInsertionPointAfter(icLoopT);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{icLoopT.getResult(0)});
        rewriter.setInsertionPointToStart(&tapIfT.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tailKwLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(tapIfT);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapIfT.getResult(0)});
      }
      rewriter.setInsertionPointAfter(tailKwLoop);
      const mlir::Value tailYAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, yAddr0, rewriter.create<mlir::arith::MulIOp>(loc, pIdx, yStrW));
      finalizeAndStore(tailKwLoop.getResult(0), tailYAddr, bv);

      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    if (useCompactDeconv1d) {
      // Wave 7: compact single-pixel 1D-lifted transposed convolution for narrow-subgroup /
      // register-constrained GPUs (e.g. Broadcom V3D 4.2, subgroupSize == 16).
      // Single descending stride-aligned tap loop (0 divisions inside loops, 0 inner branches,
      // 1 accumulator, ~14 live registers) compiles in <0.2s in Mesa V3D VIR with 0 spills.
      const mlir::Value sWI32 = strideI32[1];
      const mlir::Value oHI32 = yExtI32[spAxis[0]];
      const mlir::Value oWI32 = yExtI32[spAxis[1]];
      const mlir::Value inHI32 = xExtI32[spAxis[0]];
      const mlir::Value inWI32 = xExtI32[spAxis[1]];
      const mlir::Value kWI32 = wExtI32[wTapAxis[1]];

      mlir::Value totalRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, yExtI32[0], yExtI32[cAxis]);
      totalRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalRowsI32, oHI32);
      totalRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalRowsI32, oWI32);
      const mlir::Value totalRows = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalRowsI32);
      const mlir::Value rowsPerGroup = idxConst(sched.rowsPerGroup);
      const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, totalRows, rewriter.create<mlir::arith::SubIOp>(loc, rowsPerGroup, idxConst(1))),
          rowsPerGroup);

      auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowGroups, launch.getGridSize().x);
      rewriter.setInsertionPointToStart(groupLoop.getBody());

      const mlir::Value row = rewriter.create<mlir::arith::AddIOp>(
          loc, rewriter.create<mlir::arith::MulIOp>(loc, groupLoop.getInductionVar(), rowsPerGroup),
          launch.getThreadIds().x);
      const mlir::Value rowValid =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, row, totalRows);
      auto validIf = rewriter.create<mlir::scf::IfOp>(loc, rowValid, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(&validIf.getThenRegion().front());

      mlir::Value remW = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, row);
      const mlir::Value outWI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, oWI32);
      remW = rewriter.create<mlir::arith::DivUIOp>(loc, remW, oWI32);
      const mlir::Value outHI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, oHI32);
      remW = rewriter.create<mlir::arith::DivUIOp>(loc, remW, oHI32);
      const mlir::Value ocI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, yExtI32[cAxis]);
      const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remW, yExtI32[cAxis]);

      const mlir::Value batchIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
      const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
      const mlir::Value outHIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outHI32);
      const mlir::Value outWIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outWI32);

      const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, xStrIdx[0])),
          rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, xStrIdx[spAxis[0]]));
      const mlir::Value wYBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrIdx[wInAxis]));
      const mlir::Value yAddr = rewriter.create<mlir::arith::AddIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc,
              rewriter.create<mlir::arith::AddIOp>(
                  loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, yStrIdx[0])),
              rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, yStrIdx[cAxis])),
          rewriter.create<mlir::arith::AddIOp>(
              loc,
              rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, yStrIdx[spAxis[0]]),
              rewriter.create<mlir::arith::MulIOp>(loc, outWIdx, yStrIdx[spAxis[1]])));
      const mlir::Value bv = loadBias(ocIdx);
      const mlir::Value xStrW = xStrIdx[spAxis[1]];

      const mlir::Value sumPosI32 = rewriter.create<mlir::arith::AddIOp>(loc, outWI32, padBeforeI32[1]);
      const mlir::Value remTapI32 = rewriter.create<mlir::arith::RemUIOp>(loc, sumPosI32, sWI32);
      const mlir::Value qBaseI32 = rewriter.create<mlir::arith::DivUIOp>(loc, sumPosI32, sWI32);
      const mlir::Value hasValidTap = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remTapI32, kWI32),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outHI32, inHI32));
      const mlir::Value kRemDiff = rewriter.create<mlir::arith::SubIOp>(
          loc, rewriter.create<mlir::arith::SubIOp>(loc, kWI32, i32Const(1)), remTapI32);
      const mlir::Value safeKRemDiff = rewriter.create<mlir::arith::SelectOp>(loc, hasValidTap, kRemDiff, i32Const(0));
      const mlir::Value tKwMaxI32 = rewriter.create<mlir::arith::DivUIOp>(loc, safeKRemDiff, sWI32);
      const mlir::Value tMaxLt =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, qBaseI32, tKwMaxI32);
      const mlir::Value tMaxI32 = rewriter.create<mlir::arith::SelectOp>(loc, tMaxLt, qBaseI32, tKwMaxI32);
      const mlir::Value tMinRaw = rewriter.create<mlir::arith::SubIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, qBaseI32, i32Const(1)), inWI32);
      const mlir::Value tMinPos =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, tMinRaw, i32Const(0));
      const mlir::Value tMinI32 = rewriter.create<mlir::arith::SelectOp>(loc, tMinPos, tMinRaw, i32Const(0));
      const mlir::Value hasAny = rewriter.create<mlir::arith::AndIOp>(
          loc, hasValidTap,
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, tMaxI32, tMinI32));
      const mlir::Value countI32 = rewriter.create<mlir::arith::SelectOp>(
          loc, hasAny,
          rewriter.create<mlir::arith::AddIOp>(loc, rewriter.create<mlir::arith::SubIOp>(loc, tMaxI32, tMinI32), i32Const(1)),
          i32Const(0));
      const mlir::Value countIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, countI32);

      auto tapLoop = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), countIdx, idxConst(1), mlir::ValueRange{f32Const(0.0f)});
      rewriter.setInsertionPointToStart(tapLoop.getBody());
      const mlir::Value stepI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tapLoop.getInductionVar());
      const mlir::Value tI32 = rewriter.create<mlir::arith::SubIOp>(loc, tMaxI32, stepI32);
      const mlir::Value kwI32 = rewriter.create<mlir::arith::AddIOp>(
          loc, remTapI32, rewriter.create<mlir::arith::MulIOp>(loc, tI32, sWI32));
      const mlir::Value iwI32 = rewriter.create<mlir::arith::SubIOp>(loc, qBaseI32, tI32);
      const mlir::Value kwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kwI32);
      const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
      const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
          loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrW));
      const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[1]]));
      const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      auto xcLoop = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{f32Const(0.0f), trueI1});
      rewriter.setInsertionPointToStart(xcLoop.getBody());
      const mlir::Value xc = xcLoop.getInductionVar();
      const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, xTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, xStrIdx[cAxis]));
      const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, wStrIdx[wOutAxis]));
      const mlir::Value xv =
          widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
      const mlir::Value wv =
          widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
      const mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
          loc, xcLoop.getRegionIterArg(1),
          rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, xv, 76u), emitIsSafeF32(rewriter, loc, wv, 76u)));
      auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, iterSafe, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
      {
        const mlir::Value prod = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv), true);
        const mlir::Value next =
            tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, xcLoop.getRegionIterArg(0), prod), true);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
      }
      rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
      {
        const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
        const mlir::Value next = rewriter.create<mlir::arith::AddFOp>(exactLoc, xcLoop.getRegionIterArg(0), prod);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
      }
      rewriter.setInsertionPointAfter(safeIf);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{safeIf.getResult(0), iterSafe});
      rewriter.setInsertionPointAfter(xcLoop);
      mlir::Value col = xcLoop.getResult(0);
      if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
      const mlir::Value accNext = rewriter.create<mlir::arith::AddFOp>(exactLoc, tapLoop.getRegionIterArg(0), col);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{accNext});
      rewriter.setInsertionPointAfter(tapLoop);
      finalizeAndStore(tapLoop.getResult(0), yAddr, bv);

      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    if (useSharedTiledDeconv1d) {
      // Wave 19B: Adaptive 32x32x16 (2x2 register-blocked, 4 same-phase outputs/thread) with
      // 16x16x16 fallback for small shapes on 1D-lifted transposed convolution (kH=1, sH=1,
      // pH=0, dW=1, sW>1, VALID), sharing 4.2 KB of bank-conflict-free workgroup memory and a
      // workgroup-uniform monotonic S_126 subnormal guard (shSafe[0]) with exact per-tap col2im
      // accumulation order and SoftFloat32 cold fallback.
      constexpr int64_t kTileM = 32;
      constexpr int64_t kTileN = 32;
      constexpr int64_t kTileK = 16;
      constexpr int64_t kPadW = 17;
      constexpr int64_t kPadX = 33;
      constexpr int64_t kSmallTile = 16;
      constexpr int64_t kSmallPad = 17;
      const mlir::Value shW = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kTileM * kPadW);
      const mlir::Value shX = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kTileK * kPadX);
      const mlir::Value shSafe = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, i32Ty, 1);

      const mlir::Value tid = launch.getThreadIds().x;
      const mlir::Value isTid0 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, idxConst(0));
      const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      const mlir::Value ty = rewriter.create<mlir::arith::DivUIOp>(loc, tid, idxConst(kSmallTile));
      const mlir::Value tx = rewriter.create<mlir::arith::RemUIOp>(loc, tid, idxConst(kSmallTile));
      const mlir::Value tyI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, ty);
      const mlir::Value txI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tx);

      const mlir::Value bExtI32 = yExtI32[0];
      const mlir::Value oCI32 = yExtI32[cAxis];
      const mlir::Value oHI32 = yExtI32[spAxis[0]];
      const mlir::Value oWI32 = yExtI32[spAxis[1]];
      const mlir::Value iCI32 = xExtI32[cAxis];
      const mlir::Value inHI32 = xExtI32[spAxis[0]];
      const mlir::Value inWI32 = xExtI32[spAxis[1]];
      const mlir::Value kWI32 = wExtI32[wTapAxis[1]];
      const mlir::Value sWI32 = strideI32[1];
      const mlir::Value sWMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, sWI32, i32Const(1));
      const mlir::Value qCountI32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, sWMinus1), sWI32);
      const mlir::Value numIcTiles = rewriter.create<mlir::arith::IndexCastOp>(
          loc, idxTy,
          rewriter.create<mlir::arith::DivUIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, iCI32, i32Const(15)), i32Const(16)));
      const mlir::Value zeroF32 = f32Const(0.0f);
      const mlir::Value xStrC = xStrIdx[cAxis];
      const mlir::Value xStrW = xStrIdx[spAxis[1]];
      // DECONV_GEMM_COL2IM weight axes: wInAxis = output channels (oc), wOutAxis = input channels (ic).
      const mlir::Value wStrOutCh = wStrIdx[wInAxis];
      const mlir::Value wStrInCh = wStrIdx[wOutAxis];
      const mlir::Value wStrTap = wStrIdx[wTapAxis[1]];

      const mlir::Value ocTiles32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(31)), i32Const(32));
      const mlir::Value qTiles32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, qCountI32, i32Const(31)), i32Const(32));
      mlir::Value totalTiles32I32 = rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, oHI32);
      totalTiles32I32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTiles32I32, sWI32);
      totalTiles32I32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTiles32I32, ocTiles32);
      totalTiles32I32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTiles32I32, qTiles32);
      const mlir::Value useMidTile = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::AndIOp>(
              loc,
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, oCI32, i32Const(32)),
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, qCountI32, i32Const(32))),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, totalTiles32I32, i32Const(64)));

      auto tileModeIf = rewriter.create<mlir::scf::IfOp>(loc, useMidTile, /*withElseRegion=*/true);

      // ── Fast path: 32x32x16 (2x2 register-blocked, 4 same-phase outputs/thread) ──
      rewriter.setInsertionPointToStart(&tileModeIf.getThenRegion().front());
      {
        const mlir::Value totalTiles32 = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalTiles32I32);
        auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles32, launch.getGridSize().x);
        rewriter.setInsertionPointToStart(groupLoop.getBody());

        // Initialize monotonic S_126 workgroup safety flag once per output tile.
        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{idxConst(0)});
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        mlir::Value remG = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, groupLoop.getInductionVar());
        const mlir::Value qTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, qTiles32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, qTiles32);
        const mlir::Value ocTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, ocTiles32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, ocTiles32);
        const mlir::Value phaseI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, sWI32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, sWI32);
        const mlir::Value outHI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, oHI32);
        const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remG, oHI32);

        const mlir::Value oc0I32 = rewriter.create<mlir::arith::MulIOp>(loc, ocTileI32, i32Const(32));
        const mlir::Value q0I32 = rewriter.create<mlir::arith::MulIOp>(loc, qTileI32, i32Const(32));
        const mlir::Value bIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
        const mlir::Value outHIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outHI32);
        const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, xStrIdx[0])),
            rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, xStrIdx[spAxis[0]]));

        const mlir::Value sumPhaseI32 = (!hasDeconv1dRuntimeSP && c.padBefore[1] == 0)
            ? phaseI32
            : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, phaseI32, padBeforeI32[1]));
        const mlir::Value remTapI32 = rewriter.create<mlir::arith::RemUIOp>(loc, sumPhaseI32, sWI32);
        const mlir::Value qBasePadI32 = rewriter.create<mlir::arith::DivUIOp>(loc, sumPhaseI32, sWI32);
        const mlir::Value qBase0I32 = rewriter.create<mlir::arith::AddIOp>(loc, qBasePadI32, q0I32);
        const mlir::Value hasValidTap = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remTapI32, kWI32),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outHI32, inHI32));

        mlir::Value ocI32[2], ocValid[2], ocIdx[2], wYBase[2], shWRowBase[2];
        mlir::Value qBaseI32[2], owValid[2], owIdx[2], shXColOff[2];
        for (int r = 0; r < 2; ++r) {
          const mlir::Value rOff = i32Const(r * 16);
          ocI32[r] = rewriter.create<mlir::arith::AddIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, tyI32), rOff);
          ocValid[r] = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ocI32[r], oCI32);
          ocIdx[r] = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32[r]);
          wYBase[r] = rewriter.create<mlir::arith::AddIOp>(
              loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx[r], wStrOutCh));
          shWRowBase[r] = rewriter.create<mlir::arith::MulIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, ty, idxConst(r * 16)), idxConst(kPadW));
        }
        for (int cIdx = 0; cIdx < 2; ++cIdx) {
          const mlir::Value cOff = i32Const(cIdx * 16);
          const mlir::Value qColI32 = rewriter.create<mlir::arith::AddIOp>(
              loc, rewriter.create<mlir::arith::AddIOp>(loc, q0I32, txI32), cOff);
          const mlir::Value outWI32 = rewriter.create<mlir::arith::AddIOp>(
              loc, phaseI32, rewriter.create<mlir::arith::MulIOp>(loc, qColI32, sWI32));
          owValid[cIdx] =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outWI32, oWI32);
          owIdx[cIdx] = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outWI32);
          qBaseI32[cIdx] = rewriter.create<mlir::arith::AddIOp>(loc, qBasePadI32, qColI32);
          shXColOff[cIdx] = rewriter.create<mlir::arith::AddIOp>(loc, tx, idxConst(cIdx * 16));
        }
        const mlir::Value shXStoreRowBase = rewriter.create<mlir::arith::MulIOp>(loc, ty, idxConst(kPadX));

        const mlir::Value initAccs[4] = {zeroF32, zeroF32, zeroF32, zeroF32};
        const mlir::Type accTypes[4] = {f32Ty, f32Ty, f32Ty, f32Ty};
        auto validTapIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, hasValidTap, /*withElseRegion=*/true);

        rewriter.setInsertionPointToStart(&validTapIf.getThenRegion().front());
        {
          const mlir::Value tKwMaxI32 = rewriter.create<mlir::arith::DivUIOp>(
              loc,
              rewriter.create<mlir::arith::SubIOp>(
                  loc, rewriter.create<mlir::arith::SubIOp>(loc, kWI32, i32Const(1)), remTapI32),
              sWI32);
          const mlir::Value tapCountIdx = rewriter.create<mlir::arith::IndexCastOp>(
              loc, idxTy, rewriter.create<mlir::arith::AddIOp>(loc, tKwMaxI32, i32Const(1)));

          auto tapLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), tapCountIdx, idxConst(1), initAccs);
          rewriter.setInsertionPointToStart(tapLoop.getBody());
          {
            const mlir::Value stepI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tapLoop.getInductionVar());
            const mlir::Value tI32 = rewriter.create<mlir::arith::SubIOp>(loc, tKwMaxI32, stepI32);
            const mlir::Value kwI32 = rewriter.create<mlir::arith::AddIOp>(
                loc, remTapI32, rewriter.create<mlir::arith::MulIOp>(loc, tI32, sWI32));
            const mlir::Value kwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kwI32);
            const mlir::Value iwTileMin = rewriter.create<mlir::arith::SubIOp>(loc, qBase0I32, tI32);
            const mlir::Value iwTileMax = rewriter.create<mlir::arith::AddIOp>(loc, iwTileMin, i32Const(31));
            const mlir::Value tileAnyIn = rewriter.create<mlir::arith::AndIOp>(
                loc,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwTileMax, i32Const(0)),
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwTileMin, inWI32));
            auto tapIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, tileAnyIn, /*withElseRegion=*/true);

            rewriter.setInsertionPointToStart(&tapIf.getThenRegion().front());
            mlir::Value iwValid[2], xTapColBase[2], wTapBase[2];
            for (int cIdx = 0; cIdx < 2; ++cIdx) {
              const mlir::Value iwI32 = rewriter.create<mlir::arith::SubIOp>(loc, qBaseI32[cIdx], tI32);
              iwValid[cIdx] = rewriter.create<mlir::arith::AndIOp>(
                  loc, owValid[cIdx],
                  rewriter.create<mlir::arith::AndIOp>(
                      loc,
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0)),
                      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inWI32)));
              const mlir::Value safeIwI32 =
                  rewriter.create<mlir::arith::SelectOp>(loc, iwValid[cIdx], iwI32, i32Const(0));
              const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
              xTapColBase[cIdx] = rewriter.create<mlir::arith::AddIOp>(
                  loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
            }
            const mlir::Value wTapOff = rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrTap);
            for (int r = 0; r < 2; ++r) {
              wTapBase[r] = rewriter.create<mlir::arith::AddIOp>(loc, wYBase[r], wTapOff);
            }

            // Per-tap ic reduction starts from +0.0f to preserve exact DECONV_GEMM_COL2IM order.
            auto icTileLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), numIcTiles, idxConst(1), initAccs);
            rewriter.setInsertionPointToStart(icTileLoop.getBody());
            {
              const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(
                  loc, rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, icTileLoop.getInductionVar()), i32Const(16));

              mlir::Value localSafe = trueI1;

              // Cooperative load of shW[32][17]: 2 loads/thread, coalesced along ic (tx).
              const mlir::Value wIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, txI32);
              const mlir::Value wIcOk =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, wIcI32, iCI32);
              const mlir::Value wIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, wIcI32);
              const mlir::Value wIcTerm = rewriter.create<mlir::arith::MulIOp>(loc, wIcIdx, wStrInCh);
              for (int r = 0; r < 2; ++r) {
                const mlir::Value wLoadOk = rewriter.create<mlir::arith::AndIOp>(loc, ocValid[r], wIcOk);
                auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wLoadOk, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
                const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(loc, wTapBase[r], wIcTerm);
                const mlir::Value wVal =
                    widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wVal});
                rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
                rewriter.setInsertionPointAfter(wIf);
                const mlir::Value loadedW = wIf.getResult(0);
                localSafe = rewriter.create<mlir::arith::AndIOp>(
                    loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, loadedW, 76u));
                const mlir::Value shWStoreIdx = rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase[r], tx);
                rewriter.create<mlir::memref::StoreOp>(loc, loadedW, shW, mlir::ValueRange{shWStoreIdx});
              }

              // Cooperative load of shX[16][33]: 2 loads/thread, coalesced along iw (tx).
              const mlir::Value xIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, tyI32);
              const mlir::Value xIcOk =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, xIcI32, iCI32);
              const mlir::Value xIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xIcI32);
              const mlir::Value xIcTerm = rewriter.create<mlir::arith::MulIOp>(loc, xIcIdx, xStrC);
              for (int cIdx = 0; cIdx < 2; ++cIdx) {
                const mlir::Value xLoadOk = rewriter.create<mlir::arith::AndIOp>(loc, iwValid[cIdx], xIcOk);
                auto xIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, xLoadOk, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&xIf.getThenRegion().front());
                const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(loc, xTapColBase[cIdx], xIcTerm);
                const mlir::Value xVal =
                    widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{xVal});
                rewriter.setInsertionPointToStart(&xIf.getElseRegion().front());
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
                rewriter.setInsertionPointAfter(xIf);
                const mlir::Value loadedX = xIf.getResult(0);
                localSafe = rewriter.create<mlir::arith::AndIOp>(
                    loc, localSafe, emitIsFiniteSafeF32(rewriter, loc, loadedX, 76u));
                const mlir::Value shXStoreIdx = rewriter.create<mlir::arith::AddIOp>(loc, shXStoreRowBase, shXColOff[cIdx]);
                rewriter.create<mlir::memref::StoreOp>(loc, loadedX, shX, mlir::ValueRange{shXStoreIdx});
              }

              const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
              auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
              rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
              rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{idxConst(0)});
              rewriter.setInsertionPointAfter(unsafeIf);

              rewriter.create<mlir::gpu::BarrierOp>(loc);

              const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
              const mlir::Value kLimI32 = rewriter.create<mlir::arith::SelectOp>(
                  loc,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remIcI32, i32Const(16)),
                  remIcI32, i32Const(16));
              const mlir::Value kLimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kLimI32);

              const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::ne,
                  rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                  i32Const(0));
              auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, tileSafe, /*withElseRegion=*/true);

              // Hot arm (workgroup-uniform): pure hardware FP32 FMUL+FADD (nd4j.subnormal_free).
              rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
              {
                auto kLoopFast = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), kLimIdx, idxConst(1), icTileLoop.getRegionIterArgs());
                rewriter.setInsertionPointToStart(kLoopFast.getBody());
                const mlir::Value k = kLoopFast.getInductionVar();
                const mlir::Value shXRowBase = rewriter.create<mlir::arith::MulIOp>(loc, k, idxConst(kPadX));
                mlir::Value wv[2], xv[2];
                for (int r = 0; r < 2; ++r) {
                  wv[r] = rewriter.create<mlir::memref::LoadOp>(
                      loc, shW, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase[r], k)});
                }
                for (int cIdx = 0; cIdx < 2; ++cIdx) {
                  xv[cIdx] = rewriter.create<mlir::memref::LoadOp>(
                      loc, shX, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shXRowBase, shXColOff[cIdx])});
                }
                mlir::Value nextAccs[4];
                for (int r = 0; r < 2; ++r) {
                  for (int cIdx = 0; cIdx < 2; ++cIdx) {
                    const unsigned slot = static_cast<unsigned>(r * 2 + cIdx);
                    const mlir::Value prod = tagSubnormalFree(
                        rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv[cIdx], wv[r]), true);
                    nextAccs[slot] = tagSubnormalFree(
                        rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, kLoopFast.getRegionIterArg(slot), prod),
                        true);
                  }
                }
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextAccs[0], nextAccs[1], nextAccs[2], nextAccs[3]});
                rewriter.setInsertionPointAfter(kLoopFast);
                rewriter.create<mlir::scf::YieldOp>(loc, kLoopFast.getResults());
              }

              // Cold arm (exact SoftFloat32): 1 mul + 1 add call site via compact 4-iter slot loop.
              rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
              {
                auto kLoopSlow = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), kLimIdx, idxConst(1), icTileLoop.getRegionIterArgs());
                rewriter.setInsertionPointToStart(kLoopSlow.getBody());
                const mlir::Value k = kLoopSlow.getInductionVar();
                const mlir::Value shXRowBase = rewriter.create<mlir::arith::MulIOp>(loc, k, idxConst(kPadX));
                mlir::Value wv[2], xv[2];
                for (int r = 0; r < 2; ++r) {
                  wv[r] = rewriter.create<mlir::memref::LoadOp>(
                      loc, shW, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase[r], k)});
                }
                for (int cIdx = 0; cIdx < 2; ++cIdx) {
                  xv[cIdx] = rewriter.create<mlir::memref::LoadOp>(
                      loc, shX, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shXRowBase, shXColOff[cIdx])});
                }
                auto slotLoop = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), idxConst(4), idxConst(1), kLoopSlow.getRegionIterArgs());
                rewriter.setInsertionPointToStart(slotLoop.getBody());
                {
                  const mlir::Value s = slotLoop.getInductionVar();
                  const mlir::Value is0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(0));
                  const mlir::Value is1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(1));
                  const mlir::Value is2 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(2));
                  const mlir::Value is3 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, s, idxConst(3));
                  const mlir::Value rIs1 = rewriter.create<mlir::arith::OrIOp>(loc, is2, is3);
                  const mlir::Value cIs1 = rewriter.create<mlir::arith::OrIOp>(loc, is1, is3);
                  const mlir::Value wSel = rewriter.create<mlir::arith::SelectOp>(loc, rIs1, wv[1], wv[0]);
                  const mlir::Value xSel = rewriter.create<mlir::arith::SelectOp>(loc, cIs1, xv[1], xv[0]);
                  const mlir::Value iwSel = rewriter.create<mlir::arith::SelectOp>(loc, cIs1, iwValid[1], iwValid[0]);
                  const mlir::Value a0 = slotLoop.getRegionIterArg(0);
                  const mlir::Value a1 = slotLoop.getRegionIterArg(1);
                  const mlir::Value a2 = slotLoop.getRegionIterArg(2);
                  const mlir::Value a3 = slotLoop.getRegionIterArg(3);
                  mlir::Value prev = rewriter.create<mlir::arith::SelectOp>(loc, is1, a1, a0);
                  prev = rewriter.create<mlir::arith::SelectOp>(loc, is2, a2, prev);
                  prev = rewriter.create<mlir::arith::SelectOp>(loc, is3, a3, prev);
                  const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xSel, wSel);
                  const mlir::Value sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, prev, prod);
                  const mlir::Value updated = rewriter.create<mlir::arith::SelectOp>(loc, iwSel, sum, prev);
                  const mlir::Value n0 = rewriter.create<mlir::arith::SelectOp>(loc, is0, updated, a0);
                  const mlir::Value n1 = rewriter.create<mlir::arith::SelectOp>(loc, is1, updated, a1);
                  const mlir::Value n2 = rewriter.create<mlir::arith::SelectOp>(loc, is2, updated, a2);
                  const mlir::Value n3 = rewriter.create<mlir::arith::SelectOp>(loc, is3, updated, a3);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
                }
                rewriter.setInsertionPointAfter(slotLoop);
                rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
                rewriter.setInsertionPointAfter(kLoopSlow);
                rewriter.create<mlir::scf::YieldOp>(loc, kLoopSlow.getResults());
              }

              rewriter.setInsertionPointAfter(safeIf);
              rewriter.create<mlir::gpu::BarrierOp>(loc);
              rewriter.create<mlir::scf::YieldOp>(loc, safeIf.getResults());
            }
            rewriter.setInsertionPointAfter(icTileLoop);

            // Accumulate per-tap column result into tapLoop only for valid iw columns.
            mlir::Value tapCols[4];
            for (unsigned slot = 0; slot < 4; ++slot) {
              mlir::Value col = icTileLoop.getResult(slot);
              if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
              tapCols[slot] = col;
            }
            const mlir::Value tapSafe = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne,
                rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                i32Const(0));
            auto tapAddIf = rewriter.create<mlir::scf::IfOp>(loc, accTypes, tapSafe, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&tapAddIf.getThenRegion().front());
            {
              mlir::Value updatedS[4];
              for (int r = 0; r < 2; ++r) {
                for (int cIdx = 0; cIdx < 2; ++cIdx) {
                  const unsigned slot = static_cast<unsigned>(r * 2 + cIdx);
                  const mlir::Value prev = tapLoop.getRegionIterArg(slot);
                  const mlir::Value sum = tagSubnormalFree(
                      rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, prev, tapCols[slot]), true);
                  updatedS[slot] = rewriter.create<mlir::arith::SelectOp>(loc, iwValid[cIdx], sum, prev);
                }
              }
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updatedS[0], updatedS[1], updatedS[2], updatedS[3]});
            }
            rewriter.setInsertionPointToStart(&tapAddIf.getElseRegion().front());
            {
              mlir::Value updatedS[4];
              for (int r = 0; r < 2; ++r) {
                for (int cIdx = 0; cIdx < 2; ++cIdx) {
                  const unsigned slot = static_cast<unsigned>(r * 2 + cIdx);
                  const mlir::Value prev = tapLoop.getRegionIterArg(slot);
                  const mlir::Value sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, prev, tapCols[slot]);
                  updatedS[slot] = rewriter.create<mlir::arith::SelectOp>(loc, iwValid[cIdx], sum, prev);
                }
              }
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updatedS[0], updatedS[1], updatedS[2], updatedS[3]});
            }
            rewriter.setInsertionPointAfter(tapAddIf);
            rewriter.create<mlir::scf::YieldOp>(loc, tapAddIf.getResults());

            rewriter.setInsertionPointToStart(&tapIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, tapLoop.getRegionIterArgs());
            rewriter.setInsertionPointAfter(tapIf);
            rewriter.create<mlir::scf::YieldOp>(loc, tapIf.getResults());
          }
          rewriter.setInsertionPointAfter(tapLoop);
          rewriter.create<mlir::scf::YieldOp>(loc, tapLoop.getResults());
        }
        rewriter.setInsertionPointToStart(&validTapIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32});
        rewriter.setInsertionPointAfter(validTapIf);

        const mlir::Value yHBase = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, yStrIdx[0])),
            rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, yStrIdx[spAxis[0]]));
        for (int r = 0; r < 2; ++r) {
          auto rowIf = rewriter.create<mlir::scf::IfOp>(loc, ocValid[r], /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(&rowIf.getThenRegion().front());
          const mlir::Value biasVal = loadBias(ocIdx[r]);
          const mlir::Value yRowBase = rewriter.create<mlir::arith::AddIOp>(
              loc, yHBase, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx[r], yStrIdx[cAxis]));
          for (int cIdx = 0; cIdx < 2; ++cIdx) {
            auto colIf = rewriter.create<mlir::scf::IfOp>(loc, owValid[cIdx], /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(&colIf.getThenRegion().front());
            const mlir::Value yAddr = rewriter.create<mlir::arith::AddIOp>(
                loc, yRowBase, rewriter.create<mlir::arith::MulIOp>(loc, owIdx[cIdx], yStrIdx[spAxis[1]]));
            finalizeAndStore(validTapIf.getResult(static_cast<unsigned>(r * 2 + cIdx)), yAddr, biasVal);
            rewriter.setInsertionPointAfter(colIf);
          }
          rewriter.setInsertionPointAfter(rowIf);
        }
      }

      // ── Fallback path: 16x16x16 shared-memory tile for small shapes ────────
      rewriter.setInsertionPointToStart(&tileModeIf.getElseRegion().front());
      {
        const mlir::Value shWRowBase = rewriter.create<mlir::arith::MulIOp>(loc, ty, idxConst(kSmallPad));
        const mlir::Value shStoreIdx = rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase, tx);
        const mlir::Value ocTilesI32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, oCI32, i32Const(15)), i32Const(16));
        const mlir::Value qTilesI32 = rewriter.create<mlir::arith::DivUIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, qCountI32, i32Const(15)), i32Const(16));
        mlir::Value totalTilesI32 = rewriter.create<mlir::arith::MulIOp>(loc, bExtI32, oHI32);
        totalTilesI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTilesI32, sWI32);
        totalTilesI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTilesI32, ocTilesI32);
        totalTilesI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalTilesI32, qTilesI32);
        const mlir::Value totalTiles = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalTilesI32);

        auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles, launch.getGridSize().x);
        rewriter.setInsertionPointToStart(groupLoop.getBody());

        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{idxConst(0)});
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        mlir::Value remG = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, groupLoop.getInductionVar());
        const mlir::Value qTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, qTilesI32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, qTilesI32);
        const mlir::Value ocTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, ocTilesI32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, ocTilesI32);
        const mlir::Value phaseI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, sWI32);
        remG = rewriter.create<mlir::arith::DivUIOp>(loc, remG, sWI32);
        const mlir::Value outHI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remG, oHI32);
        const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remG, oHI32);

        const mlir::Value oc0I32 = rewriter.create<mlir::arith::MulIOp>(loc, ocTileI32, i32Const(16));
        const mlir::Value q0I32 = rewriter.create<mlir::arith::MulIOp>(loc, qTileI32, i32Const(16));
        const mlir::Value ocI32 = rewriter.create<mlir::arith::AddIOp>(loc, oc0I32, tyI32);
        const mlir::Value qColI32 = rewriter.create<mlir::arith::AddIOp>(loc, q0I32, txI32);
        const mlir::Value outWI32 = rewriter.create<mlir::arith::AddIOp>(
            loc, phaseI32, rewriter.create<mlir::arith::MulIOp>(loc, qColI32, sWI32));
        const mlir::Value ocValid =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ocI32, oCI32);
        const mlir::Value owValid =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outWI32, oWI32);

        const mlir::Value bIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
        const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
        const mlir::Value outHIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outHI32);
        const mlir::Value owIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outWI32);
        const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, xStrIdx[0])),
            rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, xStrIdx[spAxis[0]]));
        const mlir::Value wYBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrOutCh));

        const mlir::Value sumPhaseI32 = (!hasDeconv1dRuntimeSP && c.padBefore[1] == 0)
            ? phaseI32
            : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, phaseI32, padBeforeI32[1]));
        const mlir::Value remTapI32 = rewriter.create<mlir::arith::RemUIOp>(loc, sumPhaseI32, sWI32);
        const mlir::Value qBasePadI32 = rewriter.create<mlir::arith::DivUIOp>(loc, sumPhaseI32, sWI32);
        const mlir::Value qBase0I32 = rewriter.create<mlir::arith::AddIOp>(loc, qBasePadI32, q0I32);
        const mlir::Value qBaseColI32 = rewriter.create<mlir::arith::AddIOp>(loc, qBasePadI32, qColI32);
        const mlir::Value hasValidTap = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remTapI32, kWI32),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outHI32, inHI32));

        auto validTapIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, hasValidTap, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&validTapIf.getThenRegion().front());
        {
          const mlir::Value tKwMaxI32 = rewriter.create<mlir::arith::DivUIOp>(
              loc,
              rewriter.create<mlir::arith::SubIOp>(
                  loc, rewriter.create<mlir::arith::SubIOp>(loc, kWI32, i32Const(1)), remTapI32),
              sWI32);
          const mlir::Value tapCountIdx = rewriter.create<mlir::arith::IndexCastOp>(
              loc, idxTy, rewriter.create<mlir::arith::AddIOp>(loc, tKwMaxI32, i32Const(1)));

          auto tapLoop = rewriter.create<mlir::scf::ForOp>(
              loc, idxConst(0), tapCountIdx, idxConst(1), mlir::ValueRange{zeroF32});
          rewriter.setInsertionPointToStart(tapLoop.getBody());
          {
            const mlir::Value stepI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tapLoop.getInductionVar());
            const mlir::Value tI32 = rewriter.create<mlir::arith::SubIOp>(loc, tKwMaxI32, stepI32);
            const mlir::Value kwI32 = rewriter.create<mlir::arith::AddIOp>(
                loc, remTapI32, rewriter.create<mlir::arith::MulIOp>(loc, tI32, sWI32));
            const mlir::Value kwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kwI32);
            const mlir::Value iwTileMin = rewriter.create<mlir::arith::SubIOp>(loc, qBase0I32, tI32);
            const mlir::Value iwTileMax = rewriter.create<mlir::arith::AddIOp>(loc, iwTileMin, i32Const(15));
            const mlir::Value tileAnyIn = rewriter.create<mlir::arith::AndIOp>(
                loc,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwTileMax, i32Const(0)),
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwTileMin, inWI32));
            auto tapIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tileAnyIn, /*withElseRegion=*/true);

            rewriter.setInsertionPointToStart(&tapIf.getThenRegion().front());
            const mlir::Value iwI32 = rewriter.create<mlir::arith::SubIOp>(loc, qBaseColI32, tI32);
            const mlir::Value iwValid = rewriter.create<mlir::arith::AndIOp>(
                loc, owValid,
                rewriter.create<mlir::arith::AndIOp>(
                    loc,
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0)),
                    rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inWI32)));
            const mlir::Value safeIwI32 = rewriter.create<mlir::arith::SelectOp>(loc, iwValid, iwI32, i32Const(0));
            const mlir::Value safeIwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeIwI32);
            const mlir::Value xTapColBase = rewriter.create<mlir::arith::AddIOp>(
                loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, safeIwIdx, xStrW));
            const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
                loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrTap));
            const mlir::Value activeFma = rewriter.create<mlir::arith::AndIOp>(loc, ocValid, iwValid);

            auto icTileLoop = rewriter.create<mlir::scf::ForOp>(
                loc, idxConst(0), numIcTiles, idxConst(1), mlir::ValueRange{zeroF32});
            rewriter.setInsertionPointToStart(icTileLoop.getBody());
            {
              const mlir::Value icBaseI32 = rewriter.create<mlir::arith::MulIOp>(
                  loc, rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, icTileLoop.getInductionVar()), i32Const(16));

              const mlir::Value wIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, txI32);
              const mlir::Value wLoadOk = rewriter.create<mlir::arith::AndIOp>(
                  loc, ocValid,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, wIcI32, iCI32));
              auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wLoadOk, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
              const mlir::Value wIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, wIcI32);
              const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
                  loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, wIcIdx, wStrInCh));
              const mlir::Value wVal =
                  widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wVal});
              rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
              rewriter.setInsertionPointAfter(wIf);
              const mlir::Value loadedW = wIf.getResult(0);
              rewriter.create<mlir::memref::StoreOp>(loc, loadedW, shW, mlir::ValueRange{shStoreIdx});

              const mlir::Value xIcI32 = rewriter.create<mlir::arith::AddIOp>(loc, icBaseI32, tyI32);
              const mlir::Value xLoadOk = rewriter.create<mlir::arith::AndIOp>(
                  loc, iwValid,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, xIcI32, iCI32));
              auto xIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, xLoadOk, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&xIf.getThenRegion().front());
              const mlir::Value xIcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xIcI32);
              const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
                  loc, xTapColBase, rewriter.create<mlir::arith::MulIOp>(loc, xIcIdx, xStrC));
              const mlir::Value xVal =
                  widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{xVal});
              rewriter.setInsertionPointToStart(&xIf.getElseRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
              rewriter.setInsertionPointAfter(xIf);
              const mlir::Value loadedX = xIf.getResult(0);
              rewriter.create<mlir::memref::StoreOp>(loc, loadedX, shX, mlir::ValueRange{shStoreIdx});

              const mlir::Value localSafe = rewriter.create<mlir::arith::AndIOp>(
                  loc, emitIsFiniteSafeF32(rewriter, loc, loadedW, 76u),
                  emitIsFiniteSafeF32(rewriter, loc, loadedX, 76u));
              const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
              auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
              rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
              rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{idxConst(0)});
              rewriter.setInsertionPointAfter(unsafeIf);

              rewriter.create<mlir::gpu::BarrierOp>(loc);

              const mlir::Value remIcI32 = rewriter.create<mlir::arith::SubIOp>(loc, iCI32, icBaseI32);
              const mlir::Value kLimI32 = rewriter.create<mlir::arith::SelectOp>(
                  loc,
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remIcI32, i32Const(16)),
                  remIcI32, i32Const(16));
              const mlir::Value kLimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kLimI32);

              const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
                  loc, mlir::arith::CmpIPredicate::ne,
                  rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                  i32Const(0));
              auto fmaIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, activeFma, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&fmaIf.getThenRegion().front());
              auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tileSafe, /*withElseRegion=*/true);
              auto emitSmallKLoop = [&](bool fast) -> mlir::Value {
                auto kLoop = rewriter.create<mlir::scf::ForOp>(
                    loc, idxConst(0), kLimIdx, idxConst(1), mlir::ValueRange{icTileLoop.getRegionIterArg(0)});
                rewriter.setInsertionPointToStart(kLoop.getBody());
                const mlir::Value k = kLoop.getInductionVar();
                const mlir::Value wv = rewriter.create<mlir::memref::LoadOp>(
                    loc, shW, mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(loc, shWRowBase, k)});
                const mlir::Value xv = rewriter.create<mlir::memref::LoadOp>(
                    loc, shX,
                    mlir::ValueRange{rewriter.create<mlir::arith::AddIOp>(
                        loc, rewriter.create<mlir::arith::MulIOp>(loc, k, idxConst(kSmallPad)), tx)});
                const mlir::Value prod =
                    tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv), fast);
                const mlir::Value nextAcc = tagSubnormalFree(
                    rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(0), prod), fast);
                rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextAcc});
                rewriter.setInsertionPointAfter(kLoop);
                return kLoop.getResult(0);
              };
              rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitSmallKLoop(/*fast=*/true)});
              rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitSmallKLoop(/*fast=*/false)});
              rewriter.setInsertionPointAfter(safeIf);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{safeIf.getResult(0)});
              rewriter.setInsertionPointToStart(&fmaIf.getElseRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{icTileLoop.getRegionIterArg(0)});
              rewriter.setInsertionPointAfter(fmaIf);

              rewriter.create<mlir::gpu::BarrierOp>(loc);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{fmaIf.getResult(0)});
            }
            rewriter.setInsertionPointAfter(icTileLoop);

            mlir::Value col = icTileLoop.getResult(0);
            if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
            const mlir::Value prevAcc = tapLoop.getRegionIterArg(0);
            const mlir::Value tapSafe = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne,
                rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{idxConst(0)}),
                i32Const(0));
            auto tapAddIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tapSafe, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&tapAddIf.getThenRegion().front());
            rewriter.create<mlir::scf::YieldOp>(
                loc, mlir::ValueRange{tagSubnormalFree(
                         rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, prevAcc, col), true)});
            rewriter.setInsertionPointToStart(&tapAddIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(
                loc, mlir::ValueRange{rewriter.create<mlir::arith::AddFOp>(exactLoc, prevAcc, col)});
            rewriter.setInsertionPointAfter(tapAddIf);
            const mlir::Value accNext =
                rewriter.create<mlir::arith::SelectOp>(loc, activeFma, tapAddIf.getResult(0), prevAcc);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{accNext});

            rewriter.setInsertionPointToStart(&tapIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapLoop.getRegionIterArg(0)});
            rewriter.setInsertionPointAfter(tapIf);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapIf.getResult(0)});
          }
          rewriter.setInsertionPointAfter(tapLoop);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapLoop.getResult(0)});
        }
        rewriter.setInsertionPointToStart(&validTapIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
        rewriter.setInsertionPointAfter(validTapIf);

        const mlir::Value outValid = rewriter.create<mlir::arith::AndIOp>(loc, ocValid, owValid);
        auto storeIf = rewriter.create<mlir::scf::IfOp>(loc, outValid, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&storeIf.getThenRegion().front());
        const mlir::Value yAddr = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc,
                rewriter.create<mlir::arith::AddIOp>(
                    loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, bIdx, yStrIdx[0])),
                rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, yStrIdx[cAxis])),
            rewriter.create<mlir::arith::AddIOp>(
                loc,
                rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, yStrIdx[spAxis[0]]),
                rewriter.create<mlir::arith::MulIOp>(loc, owIdx, yStrIdx[spAxis[1]])));
        finalizeAndStore(validTapIf.getResult(0), yAddr, loadBias(ocIdx));
      }

      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    if (useTiledDeconv1d) {
      // Wave 6+7: 1D-lifted transposed convolution (kH=1, sH=1, pH=0, dW=1, sW>1, VALID).
      // Collapses the trivial H=1 tap loop, replaces the kW-iteration DivUI/RemUI loop
      // with direct stride-aligned descending taps (0 divisions inside loops), and tiles
      // 4 same-phase output pixels per thread on >=32-lane GPUs with dynamic tail bounds
      // so driver NIR compilers never unroll the boundary/zero loops.
      const mlir::Value sWI32 = strideI32[1];
      const mlir::Value sWIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, sWI32);
      const mlir::Value oHI32 = yExtI32[spAxis[0]];
      const mlir::Value oWI32 = yExtI32[spAxis[1]];
      const mlir::Value inHI32 = xExtI32[spAxis[0]];
      const mlir::Value inWI32 = xExtI32[spAxis[1]];
      const mlir::Value kWI32 = wExtI32[wTapAxis[1]];

      const mlir::Value sWMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, sWI32, i32Const(1));
      const mlir::Value qCountI32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, oWI32, sWMinus1), sWI32);
      const mlir::Value qTilesI32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::AddIOp>(loc, qCountI32, i32Const(3)), i32Const(4));
      mlir::Value totalWorkI32 = rewriter.create<mlir::arith::MulIOp>(loc, yExtI32[0], yExtI32[cAxis]);
      totalWorkI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalWorkI32, oHI32);
      totalWorkI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalWorkI32, sWI32);
      totalWorkI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalWorkI32, qTilesI32);
      const mlir::Value totalWork = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalWorkI32);
      const mlir::Value rowsPerGroup = idxConst(sched.rowsPerGroup);
      const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, totalWork, rewriter.create<mlir::arith::SubIOp>(loc, rowsPerGroup, idxConst(1))),
          rowsPerGroup);

      auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowGroups, launch.getGridSize().x);
      rewriter.setInsertionPointToStart(groupLoop.getBody());

      const mlir::Value work = rewriter.create<mlir::arith::AddIOp>(
          loc, rewriter.create<mlir::arith::MulIOp>(loc, groupLoop.getInductionVar(), rowsPerGroup),
          launch.getThreadIds().x);
      const mlir::Value workValid =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, work, totalWork);
      auto validIf = rewriter.create<mlir::scf::IfOp>(loc, workValid, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(&validIf.getThenRegion().front());

      // qTile innermost so subgroup lanes share (b, oc, outH, phase) and broadcast weights.
      mlir::Value remW = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, work);
      const mlir::Value qTileI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, qTilesI32);
      remW = rewriter.create<mlir::arith::DivUIOp>(loc, remW, qTilesI32);
      const mlir::Value phaseI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, sWI32);
      remW = rewriter.create<mlir::arith::DivUIOp>(loc, remW, sWI32);
      const mlir::Value outHI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, oHI32);
      remW = rewriter.create<mlir::arith::DivUIOp>(loc, remW, oHI32);
      const mlir::Value ocI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remW, yExtI32[cAxis]);
      const mlir::Value bI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remW, yExtI32[cAxis]);

      const mlir::Value batchIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bI32);
      const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
      const mlir::Value outHIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outHI32);
      const mlir::Value q0I32 = rewriter.create<mlir::arith::MulIOp>(loc, qTileI32, i32Const(4));
      const mlir::Value outW0I32 = rewriter.create<mlir::arith::AddIOp>(
          loc, phaseI32, rewriter.create<mlir::arith::MulIOp>(loc, q0I32, sWI32));
      const mlir::Value outW0Idx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outW0I32);

      const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, xStrIdx[0])),
          rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, xStrIdx[spAxis[0]]));
      const mlir::Value wYBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrIdx[wInAxis]));
      const mlir::Value yAddr0 = rewriter.create<mlir::arith::AddIOp>(
          loc,
          rewriter.create<mlir::arith::AddIOp>(
              loc,
              rewriter.create<mlir::arith::AddIOp>(
                  loc, yOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, yStrIdx[0])),
              rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, yStrIdx[cAxis])),
          rewriter.create<mlir::arith::AddIOp>(
              loc,
              rewriter.create<mlir::arith::MulIOp>(loc, outHIdx, yStrIdx[spAxis[0]]),
              rewriter.create<mlir::arith::MulIOp>(loc, outW0Idx, yStrIdx[spAxis[1]])));
      const mlir::Value bv = loadBias(ocIdx);
      const mlir::Value xStrW = xStrIdx[spAxis[1]];
      const mlir::Value xStrW2 = rewriter.create<mlir::arith::AddIOp>(loc, xStrW, xStrW);
      const mlir::Value xStrW3 = rewriter.create<mlir::arith::AddIOp>(loc, xStrW2, xStrW);
      const mlir::Value yStepW = rewriter.create<mlir::arith::MulIOp>(loc, sWIdx, yStrIdx[spAxis[1]]);

      const mlir::Value sumPos0I32 = (!hasDeconv1dRuntimeSP && c.padBefore[1] == 0)
          ? outW0I32
          : mlir::Value(rewriter.create<mlir::arith::AddIOp>(loc, outW0I32, padBeforeI32[1]));
      const mlir::Value remTapI32 = rewriter.create<mlir::arith::RemUIOp>(loc, sumPos0I32, sWI32);
      const mlir::Value qBase0I32 = rewriter.create<mlir::arith::DivUIOp>(loc, sumPos0I32, sWI32);
      const mlir::Value hasValidTap = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remTapI32, kWI32),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outHI32, inHI32));

      // Dynamic tile trip count (min(4, qCount - q0)) prevents driver NIR loop
      // unrollers from cloning bndLoop/zeroLoop 4x into the shader body.
      const mlir::Value remQRaw = rewriter.create<mlir::arith::SubIOp>(loc, qCountI32, q0I32);
      const mlir::Value remQLt4 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, remQRaw, i32Const(4));
      const mlir::Value remQI32 = rewriter.create<mlir::arith::SelectOp>(loc, remQLt4, remQRaw, i32Const(4));
      const mlir::Value remQIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, remQI32);

      auto validTapIf = rewriter.create<mlir::scf::IfOp>(loc, hasValidTap, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&validTapIf.getThenRegion().front());
      const mlir::Value tKwMaxI32 = rewriter.create<mlir::arith::DivUIOp>(
          loc, rewriter.create<mlir::arith::SubIOp>(loc, rewriter.create<mlir::arith::SubIOp>(loc, kWI32, i32Const(1)), remTapI32),
          sWI32);
      const mlir::Value outW3I32 = rewriter.create<mlir::arith::AddIOp>(
          loc, outW0I32, rewriter.create<mlir::arith::MulIOp>(loc, i32Const(3), sWI32));
      const mlir::Value qBase3I32 = rewriter.create<mlir::arith::AddIOp>(loc, qBase0I32, i32Const(3));
      const mlir::Value fastInterior = rewriter.create<mlir::arith::AndIOp>(
          loc,
          rewriter.create<mlir::arith::AndIOp>(
              loc,
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outW3I32, oWI32),
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, qBase0I32, tKwMaxI32)),
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, qBase3I32, inWI32));
      auto fastIf = rewriter.create<mlir::scf::IfOp>(loc, fastInterior, /*withElseRegion=*/true);

      // Fast interior: all 4 same-phase pixels use all taps t = tKwMax..0 with 4 contiguous x loads.
      rewriter.setInsertionPointToStart(&fastIf.getThenRegion().front());
      const mlir::Value tapCountIdx = rewriter.create<mlir::arith::IndexCastOp>(
          loc, idxTy, rewriter.create<mlir::arith::AddIOp>(loc, tKwMaxI32, i32Const(1)));
      const mlir::Value z0 = f32Const(0.0f);
      auto tapLoopFast = rewriter.create<mlir::scf::ForOp>(
          loc, idxConst(0), tapCountIdx, idxConst(1), mlir::ValueRange{z0, z0, z0, z0});
      rewriter.setInsertionPointToStart(tapLoopFast.getBody());
      {
        const mlir::Value stepI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tapLoopFast.getInductionVar());
        const mlir::Value tI32 = rewriter.create<mlir::arith::SubIOp>(loc, tKwMaxI32, stepI32);
        const mlir::Value kwI32 = rewriter.create<mlir::arith::AddIOp>(
            loc, remTapI32, rewriter.create<mlir::arith::MulIOp>(loc, tI32, sWI32));
        const mlir::Value iw0I32 = rewriter.create<mlir::arith::SubIOp>(loc, qBase0I32, tI32);
        const mlir::Value kwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kwI32);
        const mlir::Value iw0Idx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iw0I32);
        const mlir::Value xTapBase0 = rewriter.create<mlir::arith::AddIOp>(
            loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, iw0Idx, xStrW));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[1]]));

        const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
        auto xcLoopFast = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{z0, z0, z0, z0, trueI1});
        rewriter.setInsertionPointToStart(xcLoopFast.getBody());
        const mlir::Value xc = xcLoopFast.getInductionVar();
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, wStrIdx[wOutAxis]));
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value xBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBase0, rewriter.create<mlir::arith::MulIOp>(loc, xc, xStrIdx[cAxis]));
        const mlir::Value xAddrs[4] = {
            xBase,
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW),
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW2),
            rewriter.create<mlir::arith::AddIOp>(loc, xBase, xStrW3),
        };
        mlir::Value xvs[4];
        mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, xcLoopFast.getRegionIterArg(4), emitIsSafeF32(rewriter, loc, wv, 76u));
        for (int p = 0; p < 4; ++p) {
          xvs[p] = widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddrs[p]}), xElemTy);
          iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, xvs[p], 76u));
        }
        auto safeIf = rewriter.create<mlir::scf::IfOp>(
            loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, iterSafe, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
        {
          mlir::Value nextC[4];
          for (int p = 0; p < 4; ++p) {
            const mlir::Value prod =
                tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xvs[p], wv), true);
            nextC[p] = tagSubnormalFree(
                rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, xcLoopFast.getRegionIterArg(p), prod), true);
          }
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextC[0], nextC[1], nextC[2], nextC[3]});
        }
        rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
        {
          auto slotLoop = rewriter.create<mlir::scf::ForOp>(
              loc, idxConst(0), idxConst(4), idxConst(1),
              mlir::ValueRange{xcLoopFast.getRegionIterArg(0), xcLoopFast.getRegionIterArg(1),
                               xcLoopFast.getRegionIterArg(2), xcLoopFast.getRegionIterArg(3)});
          rewriter.setInsertionPointToStart(slotLoop.getBody());
          const mlir::Value pIdx = slotLoop.getInductionVar();
          const mlir::Value is0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, pIdx, idxConst(0));
          const mlir::Value is1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, pIdx, idxConst(1));
          const mlir::Value is2 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, pIdx, idxConst(2));
          const mlir::Value is3 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, pIdx, idxConst(3));
          auto pick4 = [&](mlir::Value v0, mlir::Value v1, mlir::Value v2, mlir::Value v3) -> mlir::Value {
            mlir::Value s = rewriter.create<mlir::arith::SelectOp>(loc, is1, v1, v0);
            s = rewriter.create<mlir::arith::SelectOp>(loc, is2, v2, s);
            return rewriter.create<mlir::arith::SelectOp>(loc, is3, v3, s);
          };
          const mlir::Value xvSel = pick4(xvs[0], xvs[1], xvs[2], xvs[3]);
          const mlir::Value a0 = slotLoop.getRegionIterArg(0);
          const mlir::Value a1 = slotLoop.getRegionIterArg(1);
          const mlir::Value a2 = slotLoop.getRegionIterArg(2);
          const mlir::Value a3 = slotLoop.getRegionIterArg(3);
          const mlir::Value accSel = pick4(a0, a1, a2, a3);
          const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xvSel, wv);
          const mlir::Value sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, accSel, prod);
          const mlir::Value n0 = rewriter.create<mlir::arith::SelectOp>(loc, is0, sum, a0);
          const mlir::Value n1 = rewriter.create<mlir::arith::SelectOp>(loc, is1, sum, a1);
          const mlir::Value n2 = rewriter.create<mlir::arith::SelectOp>(loc, is2, sum, a2);
          const mlir::Value n3 = rewriter.create<mlir::arith::SelectOp>(loc, is3, sum, a3);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
          rewriter.setInsertionPointAfter(slotLoop);
          rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
        }
        rewriter.setInsertionPointAfter(safeIf);
        rewriter.create<mlir::scf::YieldOp>(
            loc, mlir::ValueRange{safeIf.getResult(0), safeIf.getResult(1), safeIf.getResult(2), safeIf.getResult(3),
                                  iterSafe});
        rewriter.setInsertionPointAfter(xcLoopFast);

        mlir::Value updatedS[4];
        for (int p = 0; p < 4; ++p) {
          mlir::Value col = xcLoopFast.getResult(p);
          if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
          updatedS[p] = rewriter.create<mlir::arith::AddFOp>(exactLoc, tapLoopFast.getRegionIterArg(p), col);
        }
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updatedS[0], updatedS[1], updatedS[2], updatedS[3]});
      }
      rewriter.setInsertionPointAfter(tapLoopFast);
      for (int p = 0; p < 4; ++p) {
        const mlir::Value addr = p == 0
            ? yAddr0
            : mlir::Value(rewriter.create<mlir::arith::AddIOp>(
                  loc, yAddr0, rewriter.create<mlir::arith::MulIOp>(loc, idxConst(p), yStepW)));
        finalizeAndStore(tapLoopFast.getResult(p), addr, bv);
      }

      // Boundary/tail pixels: stride-aligned scalar tap loop (0 inner divisions, dynamic bound).
      rewriter.setInsertionPointToStart(&fastIf.getElseRegion().front());
      auto bndLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), remQIdx, idxConst(1));
      rewriter.setInsertionPointToStart(bndLoop.getBody());
      {
        const mlir::Value pIdx = bndLoop.getInductionVar();
        const mlir::Value pI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, pIdx);
        const mlir::Value outWpI32 = rewriter.create<mlir::arith::AddIOp>(
            loc, outW0I32, rewriter.create<mlir::arith::MulIOp>(loc, pI32, sWI32));
        const mlir::Value inRange =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outWpI32, oWI32);
        auto outIf = rewriter.create<mlir::scf::IfOp>(loc, inRange, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&outIf.getThenRegion().front());
        const mlir::Value qBasePI32 = rewriter.create<mlir::arith::AddIOp>(loc, qBase0I32, pI32);
        const mlir::Value tMaxLt =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, qBasePI32, tKwMaxI32);
        const mlir::Value tMaxI32 = rewriter.create<mlir::arith::SelectOp>(loc, tMaxLt, qBasePI32, tKwMaxI32);
        const mlir::Value tMinRaw = rewriter.create<mlir::arith::SubIOp>(
            loc, rewriter.create<mlir::arith::AddIOp>(loc, qBasePI32, i32Const(1)), inWI32);
        const mlir::Value tMinPos =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, tMinRaw, i32Const(0));
        const mlir::Value tMinI32 = rewriter.create<mlir::arith::SelectOp>(loc, tMinPos, tMinRaw, i32Const(0));
        const mlir::Value hasAny =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, tMaxI32, tMinI32);
        const mlir::Value countI32 = rewriter.create<mlir::arith::SelectOp>(
            loc, hasAny,
            rewriter.create<mlir::arith::AddIOp>(loc, rewriter.create<mlir::arith::SubIOp>(loc, tMaxI32, tMinI32), i32Const(1)),
            i32Const(0));
        const mlir::Value countIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, countI32);
        auto tapLoopBnd = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), countIdx, idxConst(1), mlir::ValueRange{f32Const(0.0f)});
        rewriter.setInsertionPointToStart(tapLoopBnd.getBody());
        const mlir::Value stepI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tapLoopBnd.getInductionVar());
        const mlir::Value tI32 = rewriter.create<mlir::arith::SubIOp>(loc, tMaxI32, stepI32);
        const mlir::Value kwI32 = rewriter.create<mlir::arith::AddIOp>(
            loc, remTapI32, rewriter.create<mlir::arith::MulIOp>(loc, tI32, sWI32));
        const mlir::Value iwI32 = rewriter.create<mlir::arith::SubIOp>(loc, qBasePI32, tI32);
        const mlir::Value kwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kwI32);
        const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
        const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrW));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[1]]));
        auto xcLoopBnd = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{f32Const(0.0f)});
        rewriter.setInsertionPointToStart(xcLoopBnd.getBody());
        const mlir::Value xc = xcLoopBnd.getInductionVar();
        const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, xStrIdx[cAxis]));
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, wStrIdx[wOutAxis]));
        const mlir::Value xv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
        const mlir::Value next = rewriter.create<mlir::arith::AddFOp>(exactLoc, xcLoopBnd.getRegionIterArg(0), prod);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
        rewriter.setInsertionPointAfter(xcLoopBnd);
        mlir::Value col = xcLoopBnd.getResult(0);
        if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
        const mlir::Value accNext = rewriter.create<mlir::arith::AddFOp>(exactLoc, tapLoopBnd.getRegionIterArg(0), col);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{accNext});
        rewriter.setInsertionPointAfter(tapLoopBnd);
        const mlir::Value addr = rewriter.create<mlir::arith::AddIOp>(
            loc, yAddr0, rewriter.create<mlir::arith::MulIOp>(loc, pIdx, yStepW));
        finalizeAndStore(tapLoopBnd.getResult(0), addr, bv);
      }

      // No valid tap for this phase/H: emit 0 (+ optional bias) for in-range outputs.
      rewriter.setInsertionPointToStart(&validTapIf.getElseRegion().front());
      auto zeroLoop = rewriter.create<mlir::scf::ForOp>(loc, idxConst(0), remQIdx, idxConst(1));
      rewriter.setInsertionPointToStart(zeroLoop.getBody());
      {
        const mlir::Value pIdx = zeroLoop.getInductionVar();
        const mlir::Value pI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, pIdx);
        const mlir::Value outWpI32 = rewriter.create<mlir::arith::AddIOp>(
            loc, outW0I32, rewriter.create<mlir::arith::MulIOp>(loc, pI32, sWI32));
        const mlir::Value inRange =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, outWpI32, oWI32);
        auto outIf = rewriter.create<mlir::scf::IfOp>(loc, inRange, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&outIf.getThenRegion().front());
        const mlir::Value addr = rewriter.create<mlir::arith::AddIOp>(
            loc, yAddr0, rewriter.create<mlir::arith::MulIOp>(loc, pIdx, yStepW));
        finalizeAndStore(f32Const(0.0f), addr, bv);
      }

      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    mlir::Value totalRowsI32 = yExtI32[0];
    for (size_t a = 1; a < rank; ++a) {
      totalRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, totalRowsI32, yExtI32[a]);
    }
    const mlir::Value totalRows = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, totalRowsI32);
    const mlir::Value rowsPerGroup = idxConst(sched.rowsPerGroup);
    const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
        loc,
        rewriter.create<mlir::arith::AddIOp>(
            loc, totalRows, rewriter.create<mlir::arith::SubIOp>(loc, rowsPerGroup, idxConst(1))),
        rowsPerGroup);

    auto groupLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowGroups, launch.getGridSize().x);
    rewriter.setInsertionPointToStart(groupLoop.getBody());

    const mlir::Value row = rewriter.create<mlir::arith::AddIOp>(
        loc, rewriter.create<mlir::arith::MulIOp>(loc, groupLoop.getInductionVar(), rowsPerGroup),
        launch.getThreadIds().x);
    const mlir::Value rowValid =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, row, totalRows);
    auto validIf = rewriter.create<mlir::scf::IfOp>(loc, rowValid, /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&validIf.getThenRegion().front());

    // Decompose linear output index `row` into C-order output coordinates using runtime yExt.
    mlir::Value remI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, row);
    std::vector<mlir::Value> yCoordI32(rank);
    for (size_t a = rank; a-- > 0;) {
      if (a == 0) {
        yCoordI32[0] = remI32;
      } else {
        yCoordI32[a] = rewriter.create<mlir::arith::RemUIOp>(loc, remI32, yExtI32[a]);
        remI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remI32, yExtI32[a]);
      }
    }
    mlir::Value yAddr = yOff;
    for (size_t a = 0; a < rank; ++a) {
      const mlir::Value cIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, yCoordI32[a]);
      yAddr = rewriter.create<mlir::arith::AddIOp>(loc, yAddr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, yStrIdx[a]));
    }

    const mlir::Value batchIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, yCoordI32[0]);
    const mlir::Value ocI32 = yCoordI32[cAxis];
    const mlir::Value ocIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ocI32);
    mlir::Value outSpI32[2];
    mlir::Value inExtSpI32[2];
    for (int dim = 0; dim < spatial; ++dim) {
      outSpI32[dim] = yCoordI32[spAxis[dim]];
      inExtSpI32[dim] = xExtI32[spAxis[dim]];
    }

    const mlir::Value xBatchBase = rewriter.create<mlir::arith::AddIOp>(
        loc, xOff, rewriter.create<mlir::arith::MulIOp>(loc, batchIdx, xStrIdx[0]));
    mlir::Value sum = f32Const(0.0f);

    if (isForward) {
      mlir::Value xChannelBase = xBatchBase;
      mlir::Value wOutBase;
      mlir::Value wDepthInIdx;
      if (isDepthwise) {
        const mlir::Value groupI32 =
            outPerGroup == 1 ? ocI32
                             : mlir::Value(rewriter.create<mlir::arith::DivUIOp>(
                                   loc, ocI32, i32Const(static_cast<int32_t>(outPerGroup))));
        const mlir::Value multI32 =
            outPerGroup == 1 ? i32Const(0)
                             : mlir::Value(rewriter.create<mlir::arith::RemUIOp>(
                                   loc, ocI32, i32Const(static_cast<int32_t>(outPerGroup))));
        wDepthInIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, groupI32);
        const mlir::Value multIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, multI32);
        xChannelBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, wDepthInIdx, xStrIdx[cAxis]));
        wOutBase = rewriter.create<mlir::arith::AddIOp>(
            loc,
            rewriter.create<mlir::arith::AddIOp>(
                loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, wDepthInIdx, wStrIdx[wInAxis])),
            rewriter.create<mlir::arith::MulIOp>(loc, multIdx, wStrIdx[wOutAxis]));
      } else {
        wOutBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrIdx[wOutAxis]));
      }

      mlir::Value baseSpI32[2];
      for (int dim = 0; dim < spatial; ++dim) {
        mlir::Value pos = outSpI32[dim];
        if (c.stride[dim] != 1) {
          pos = rewriter.create<mlir::arith::MulIOp>(loc, pos, strideI32[dim]);
        }
        if (hasForwardRuntimePadDil || c.padMode == kernelspec::ConvPadMode::SAME || c.padBefore[dim] != 0) {
          pos = rewriter.create<mlir::arith::SubIOp>(loc, pos, padBeforeI32[dim]);
        }
        baseSpI32[dim] = pos;
      }

      auto emitInnerChannelLoop = [&](mlir::Value xTapBase, mlir::Value wTapBase, mlir::Value curAcc) -> mlir::Value {
        if (isDepthwise) {
          const mlir::Value xv =
              widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xTapBase}), xElemTy);
          const mlir::Value wv =
              widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wTapBase}), wElemTy);
          const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
          return rewriter.create<mlir::arith::AddFOp>(exactLoc, curAcc, prod);
        }
        const mlir::Value initSafe = emitIsSafeF32(rewriter, loc, curAcc, 1u);
        auto icLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{curAcc, initSafe});
        rewriter.setInsertionPointToStart(icLoop.getBody());
        const mlir::Value ic = icLoop.getInductionVar();
        const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBase, rewriter.create<mlir::arith::MulIOp>(loc, ic, xStrIdx[cAxis]));
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, ic, wStrIdx[wInAxis]));
        const mlir::Value xv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, icLoop.getRegionIterArg(1),
            rewriter.create<mlir::arith::AndIOp>(
                loc, emitIsSafeF32(rewriter, loc, xv, 76u), emitIsSafeF32(rewriter, loc, wv, 76u)));
        auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, iterSafe, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
        {
          const mlir::Value prod = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv), true);
          const mlir::Value next =
              tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, icLoop.getRegionIterArg(0), prod), true);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
        }
        rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
        {
          const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
          const mlir::Value next = rewriter.create<mlir::arith::AddFOp>(exactLoc, icLoop.getRegionIterArg(0), prod);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
        }
        rewriter.setInsertionPointAfter(safeIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{safeIf.getResult(0), iterSafe});
        rewriter.setInsertionPointAfter(icLoop);
        return icLoop.getResult(0);
      };

      if (spatial == 1) {
        auto kwLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{sum});
        rewriter.setInsertionPointToStart(kwLoop.getBody());
        const mlir::Value kwIdx = kwLoop.getInductionVar();
        const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
        const mlir::Value stepW = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
                                      ? kwI32
                                      : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32, dilI32[0]));
        const mlir::Value iwI32 = rewriter.create<mlir::arith::AddIOp>(loc, baseSpI32[0], stepW);
        const mlir::Value ge0 =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0));
        const mlir::Value ltW =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inExtSpI32[0]);
        const mlir::Value inBounds = rewriter.create<mlir::arith::AndIOp>(loc, ge0, ltW);
        auto tapIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, inBounds, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&tapIf.getThenRegion().front());
        const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
        const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xChannelBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrIdx[spAxis[0]]));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wOutBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[0]]));
        const mlir::Value updated = emitInnerChannelLoop(xTapBase, wTapBase, kwLoop.getRegionIterArg(0));
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updated});
        rewriter.setInsertionPointToStart(&tapIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kwLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(tapIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tapIf.getResult(0)});
        rewriter.setInsertionPointAfter(kwLoop);
        sum = kwLoop.getResult(0);
      } else {
        auto khLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{sum});
        rewriter.setInsertionPointToStart(khLoop.getBody());
        const mlir::Value khIdx = khLoop.getInductionVar();
        const mlir::Value khI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, khIdx);
        const mlir::Value stepH = (!hasForwardRuntimePadDil && c.dilation[0] == 1)
                                      ? khI32
                                      : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, khI32, dilI32[0]));
        const mlir::Value ihI32 = rewriter.create<mlir::arith::AddIOp>(loc, baseSpI32[0], stepH);
        const mlir::Value hOk = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, ihI32, i32Const(0)),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ihI32, inExtSpI32[0]));
        auto hIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, hOk, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&hIf.getThenRegion().front());
        const mlir::Value ihIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ihI32);
        const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xChannelBase, rewriter.create<mlir::arith::MulIOp>(loc, ihIdx, xStrIdx[spAxis[0]]));
        const mlir::Value wHBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wOutBase, rewriter.create<mlir::arith::MulIOp>(loc, khIdx, wStrIdx[wTapAxis[0]]));
        auto kwLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[1], idxConst(1), mlir::ValueRange{khLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointToStart(kwLoop.getBody());
        const mlir::Value kwIdx = kwLoop.getInductionVar();
        const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
        const mlir::Value stepW = (!hasForwardRuntimePadDil && c.dilation[1] == 1)
                                      ? kwI32
                                      : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, kwI32, dilI32[1]));
        const mlir::Value iwI32 = rewriter.create<mlir::arith::AddIOp>(loc, baseSpI32[1], stepW);
        const mlir::Value wOk = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iwI32, i32Const(0)),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iwI32, inExtSpI32[1]));
        auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wOk, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
        const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
        const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrIdx[spAxis[1]]));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wHBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[1]]));
        const mlir::Value updated = emitInnerChannelLoop(xTapBase, wTapBase, kwLoop.getRegionIterArg(0));
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updated});
        rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kwLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(wIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wIf.getResult(0)});
        rewriter.setInsertionPointAfter(kwLoop);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kwLoop.getResult(0)});
        rewriter.setInsertionPointToStart(&hIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{khLoop.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(hIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{hIf.getResult(0)});
        rewriter.setInsertionPointAfter(khLoop);
        sum = khLoop.getResult(0);
      }
    } else {
      // Transposed convolution (DECONV_GEMM_COL2IM, 2D): x[B, xC, inH, inW] -> y[B, yC, outH, outW],
      // weights carry `in = yC` (at wInAxis) and `out = xC` (at wOutAxis). Taps walk descending
      // (matching ConvolutionSchedule.cpp's col2im gather order) and skip invalid/unaligned taps
      // outside the inner xC loop.
      const mlir::Value wYBase = rewriter.create<mlir::arith::AddIOp>(
          loc, wOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, wStrIdx[wInAxis]));

      auto solveBackwardTap = [&](int dim, mlir::Value tapI32, mlir::Value& outInCoordI32) -> mlir::Value {
        mlir::Value num = outSpI32[dim];
        if ((hasDeconv1dRuntimeSP && dim == 1) || c.padMode == kernelspec::ConvPadMode::SAME || c.padBefore[dim] != 0) {
          num = rewriter.create<mlir::arith::AddIOp>(loc, num, padBeforeI32[dim]);
        }
        const mlir::Value tapScaled = (c.dilation[dim] == 1)
                                          ? tapI32
                                          : mlir::Value(rewriter.create<mlir::arith::MulIOp>(loc, tapI32, dilI32[dim]));
        num = rewriter.create<mlir::arith::SubIOp>(loc, num, tapScaled);
        const mlir::Value nonNeg =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, num, i32Const(0));
        mlir::Value coord = num;
        mlir::Value aligned = nonNeg;
        if ((hasDeconv1dRuntimeSP && dim == 1) || c.stride[dim] != 1) {
          const mlir::Value safeNum = rewriter.create<mlir::arith::SelectOp>(loc, nonNeg, num, i32Const(0));
          const mlir::Value sVal = strideI32[dim];
          coord = rewriter.create<mlir::arith::DivUIOp>(loc, safeNum, sVal);
          const mlir::Value rem = rewriter.create<mlir::arith::RemUIOp>(loc, safeNum, sVal);
          const mlir::Value remZero =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, rem, i32Const(0));
          aligned = rewriter.create<mlir::arith::AndIOp>(loc, nonNeg, remZero);
        }
        const mlir::Value ltIn =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, coord, inExtSpI32[dim]);
        outInCoordI32 = coord;
        return rewriter.create<mlir::arith::AndIOp>(loc, aligned, ltIn);
      };

      auto emitDeconvChannelLoop = [&](mlir::Value xTapBase, mlir::Value wTapBase, mlir::Value curAcc) -> mlir::Value {
        auto xcLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), xChannelsIdx, idxConst(1), mlir::ValueRange{f32Const(0.0f)});
        rewriter.setInsertionPointToStart(xcLoop.getBody());
        const mlir::Value xc = xcLoop.getInductionVar();
        const mlir::Value xAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, xTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, xStrIdx[cAxis]));
        const mlir::Value wAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, wTapBase, rewriter.create<mlir::arith::MulIOp>(loc, xc, wStrIdx[wOutAxis]));
        const mlir::Value xv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
        const mlir::Value wv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{wAddr}), wElemTy);
        const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, xv, wv);
        const mlir::Value next = rewriter.create<mlir::arith::AddFOp>(exactLoc, xcLoop.getRegionIterArg(0), prod);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
        rewriter.setInsertionPointAfter(xcLoop);
        mlir::Value col = xcLoop.getResult(0);
        if (stageIsHalf) col = widen(narrow(col, f16Ty), f16Ty);
        return rewriter.create<mlir::arith::AddFOp>(exactLoc, curAcc, col);
      };

      if (spatial == 1) {
        auto revW = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{sum});
        rewriter.setInsertionPointToStart(revW.getBody());
        const mlir::Value kwIdx =
            rewriter.create<mlir::arith::SubIOp>(loc, kDimMinus1[0], revW.getInductionVar());
        const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
        mlir::Value iwI32;
        const mlir::Value wOk = solveBackwardTap(0, kwI32, iwI32);
        auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wOk, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
        const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
        const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrIdx[spAxis[0]]));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[0]]));
        const mlir::Value updated = emitDeconvChannelLoop(xTapBase, wTapBase, revW.getRegionIterArg(0));
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updated});
        rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{revW.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(wIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wIf.getResult(0)});
        rewriter.setInsertionPointAfter(revW);
        sum = revW.getResult(0);
      } else {
        auto revH = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[0], idxConst(1), mlir::ValueRange{sum});
        rewriter.setInsertionPointToStart(revH.getBody());
        const mlir::Value khIdx =
            rewriter.create<mlir::arith::SubIOp>(loc, kDimMinus1[0], revH.getInductionVar());
        const mlir::Value khI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, khIdx);
        mlir::Value ihI32;
        const mlir::Value hOk = solveBackwardTap(0, khI32, ihI32);
        auto hIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, hOk, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&hIf.getThenRegion().front());
        const mlir::Value ihIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, ihI32);
        const mlir::Value xHBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xBatchBase, rewriter.create<mlir::arith::MulIOp>(loc, ihIdx, xStrIdx[spAxis[0]]));
        const mlir::Value wHBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wYBase, rewriter.create<mlir::arith::MulIOp>(loc, khIdx, wStrIdx[wTapAxis[0]]));
        auto revW = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), kDimIdx[1], idxConst(1), mlir::ValueRange{revH.getRegionIterArg(0)});
        rewriter.setInsertionPointToStart(revW.getBody());
        const mlir::Value kwIdx =
            rewriter.create<mlir::arith::SubIOp>(loc, kDimMinus1[1], revW.getInductionVar());
        const mlir::Value kwI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, kwIdx);
        mlir::Value iwI32;
        const mlir::Value wOk = solveBackwardTap(1, kwI32, iwI32);
        auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wOk, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
        const mlir::Value iwIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, iwI32);
        const mlir::Value xTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, xHBase, rewriter.create<mlir::arith::MulIOp>(loc, iwIdx, xStrIdx[spAxis[1]]));
        const mlir::Value wTapBase = rewriter.create<mlir::arith::AddIOp>(
            loc, wHBase, rewriter.create<mlir::arith::MulIOp>(loc, kwIdx, wStrIdx[wTapAxis[1]]));
        const mlir::Value updated = emitDeconvChannelLoop(xTapBase, wTapBase, revW.getRegionIterArg(0));
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{updated});
        rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{revW.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(wIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wIf.getResult(0)});
        rewriter.setInsertionPointAfter(revW);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{revW.getResult(0)});
        rewriter.setInsertionPointToStart(&hIf.getElseRegion().front());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{revH.getRegionIterArg(0)});
        rewriter.setInsertionPointAfter(hIf);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{hIf.getResult(0)});
        rewriter.setInsertionPointAfter(revH);
        sum = revH.getResult(0);
      }
    }

    if (stageIsHalf) sum = widen(narrow(sum, f16Ty), f16Ty);
    if (b.bias >= 0) {
      const mlir::Value bAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, biasOff, rewriter.create<mlir::arith::MulIOp>(loc, ocIdx, biasStr0));
      const mlir::Value bv =
          widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr}), biasElemTy);
      sum = rewriter.create<mlir::arith::AddFOp>(exactLoc, sum, bv);
    }
    if (stageIsHalf && yElemTy != f16Ty) {
      sum = widen(narrow(sum, f16Ty), f16Ty);
    }
    rewriter.create<mlir::memref::StoreOp>(loc, narrow(sum, yElemTy), yMem, mlir::ValueRange{yAddr});

    rewriter.setInsertionPointToEnd(&body);
    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

namespace {

mlir::Value emitDynamicScalarConvert(mlir::PatternRewriter& rewriter, mlir::Location loc,
                                     mlir::Value value, sd::DataType fromType, sd::DataType toType) {
  if (fromType == toType) return value;
  kernelspec::SpirvExprLane exprLane(rewriter, loc);
  exprLane.compute = rewriter.getF32Type();
  exprLane.computeSigned = !kernelspec::kernelExprUnsigned(fromType);
  return kernelspec::vulkanNarrowScalar(exprLane, value, toType, fromType);
}

bool memrefMatchesDataType(mlir::Value mem, sd::DataType dt) {
  auto mt = llvm::dyn_cast<mlir::MemRefType>(mem.getType());
  if (!mt || mt.getRank() != 1) return false;
  mlir::Type elem = mt.getElementType();
  switch (dt) {
    case sd::DataType::FLOAT32: return elem.isF32();
    case sd::DataType::HALF: return elem.isF16();
    case sd::DataType::INT32:
    case sd::DataType::UINT32: return elem.isInteger(32);
    case sd::DataType::INT64: return elem.isInteger(64);
    case sd::DataType::BOOL: return elem.isInteger(8) || elem.isInteger(1);
    default: return false;
  }
}

mlir::Value emitDynamicStridedAddr(mlir::PatternRewriter& rewriter, mlir::Location loc,
                                   mlir::Value rowI32, const std::vector<mlir::Value>& extI32,
                                   const std::vector<mlir::Value>& strIdx, mlir::Value baseOff) {
  const mlir::Type idxTy = rewriter.getIndexType();
  const size_t rank = extI32.size();
  mlir::Value remI32 = rowI32;
  std::vector<mlir::Value> coordI32(rank);
  for (size_t a = rank; a-- > 0;) {
    if (a == 0) {
      coordI32[0] = remI32;
    } else {
      coordI32[a] = rewriter.create<mlir::arith::RemUIOp>(loc, remI32, extI32[a]);
      remI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remI32, extI32[a]);
    }
  }
  mlir::Value addr = baseOff;
  for (size_t a = 0; a < rank; ++a) {
    const mlir::Value cIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, coordI32[a]);
    addr = rewriter.create<mlir::arith::AddIOp>(loc, addr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, strIdx[a]));
  }
  return addr;
}

struct DynamicLaunchHelper {
  mlir::gpu::LaunchOp launch;
  mlir::Value totalRowsI32;
  mlir::Value row;
  mlir::Value rowI32;
  std::vector<mlir::Value> yExtI32;
  std::vector<mlir::Value> yStrIdx;
  std::vector<mlir::Value> yCoordI32;
  mlir::Value yOff;
  mlir::Value yAddr;

  static mlir::Value loadExtentI32(mlir::PatternRewriter& rewriter, mlir::Location loc,
                                   mlir::Value shapeTableMem, const kernelspec::RuntimeShapeTableLayout& layout,
                                   mlir::DenseI64ArrayAttr extRangeAttr,
                                   const kernelspec::ShapeTableOperandRef& ref, int32_t axis) {
    const int32_t word = layout.extentWord(ref, axis);
    auto load = rewriter.create<mlir::memref::LoadOp>(
        loc, shapeTableMem, mlir::ValueRange{kernelspec::spirvIdxConst(rewriter, loc, word)});
    if (extRangeAttr) load->setAttr(kernelspec::kSpirvIndexRangeAttribute, extRangeAttr);
    return load;
  }

  static mlir::Value loadStrideIdx(mlir::PatternRewriter& rewriter, mlir::Location loc,
                                   mlir::Value shapeTableMem, const kernelspec::RuntimeShapeTableLayout& layout,
                                   const kernelspec::ShapeTableOperandRef& ref, int32_t axis) {
    const int32_t word = layout.strideWord(ref, axis);
    mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
        loc, shapeTableMem, mlir::ValueRange{kernelspec::spirvIdxConst(rewriter, loc, word)});
    return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
  }

  static DynamicLaunchHelper open(mlir::PatternRewriter& rewriter, mlir::Location loc,
                                  const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                                  const kernelspec::RuntimeShapeTableLayout& layout,
                                  mlir::Value shapeTableMem, mlir::Value offsetsMem,
                                  size_t numKernelInputs, size_t yRank, size_t outputIdx = 0) {
    DynamicLaunchHelper h;
    const mlir::Type idxTy = rewriter.getIndexType();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const kernelspec::StageSchedule sched =
        kernelspec::spirvStageSchedule(stages.stages[outputIdx].rows, stages.stages[outputIdx].lanes,
                                       /*dynamicRows=*/true, d.slot.device);
    const mlir::Value rawGrid = rewriter.create<mlir::memref::LoadOp>(
        loc, offsetsMem, mlir::ValueRange{kernelspec::spirvIdxConst(rewriter, loc, 0)});
    const mlir::Value launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
    h.launch = kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, sched.blockSize);
    rewriter.setInsertionPointToStart(&h.launch.getBody().front());

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef yRef{kernelspec::ShapeTableOperandKind::OUTPUT,
                                                static_cast<int32_t>(outputIdx)};
    h.yExtI32.resize(yRank);
    h.yStrIdx.resize(yRank);
    for (size_t a = 0; a < yRank; ++a) {
      h.yExtI32[a] = loadExtentI32(rewriter, loc, shapeTableMem, layout, extRangeAttr, yRef, static_cast<int32_t>(a));
      h.yStrIdx[a] = loadStrideIdx(rewriter, loc, shapeTableMem, layout, yRef, static_cast<int32_t>(a));
    }
    h.yOff = kernelspec::spirvArgumentElementOffset(
        rewriter, loc, offsetsMem, static_cast<int>(numKernelInputs + outputIdx));

    h.totalRowsI32 = h.yExtI32[0];
    for (size_t a = 1; a < yRank; ++a) {
      h.totalRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, h.totalRowsI32, h.yExtI32[a]);
    }
    const mlir::Value totalRows = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.totalRowsI32);
    const mlir::Value rowsPerGroup = kernelspec::spirvIdxConst(rewriter, loc, sched.rowsPerGroup);
    const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
        loc,
        rewriter.create<mlir::arith::AddIOp>(
            loc, totalRows,
            rewriter.create<mlir::arith::SubIOp>(loc, rowsPerGroup, kernelspec::spirvIdxConst(rewriter, loc, 1))),
        rowsPerGroup);

    auto groupLoop =
        rewriter.create<mlir::scf::ForOp>(loc, h.launch.getBlockIds().x, rowGroups, h.launch.getGridSize().x);
    rewriter.setInsertionPointToStart(groupLoop.getBody());

    h.row = rewriter.create<mlir::arith::AddIOp>(
        loc, rewriter.create<mlir::arith::MulIOp>(loc, groupLoop.getInductionVar(), rowsPerGroup),
        h.launch.getThreadIds().x);
    const mlir::Value rowValid =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, h.row, totalRows);
    auto validIf = rewriter.create<mlir::scf::IfOp>(loc, rowValid, /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&validIf.getThenRegion().front());

    h.rowI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, h.row);
    h.yCoordI32.resize(yRank);
    mlir::Value remI32 = h.rowI32;
    for (size_t a = yRank; a-- > 0;) {
      if (a == 0) {
        h.yCoordI32[0] = remI32;
      } else {
        h.yCoordI32[a] = rewriter.create<mlir::arith::RemUIOp>(loc, remI32, h.yExtI32[a]);
        remI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remI32, h.yExtI32[a]);
      }
    }
    h.yAddr = h.yOff;
    for (size_t a = 0; a < yRank; ++a) {
      const mlir::Value cIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[a]);
      h.yAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, h.yAddr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, h.yStrIdx[a]));
    }
    return h;
  }

  void finish(mlir::PatternRewriter& rewriter, mlir::Location loc, mlir::scf::ExecuteRegionOp op) {
    rewriter.setInsertionPointToEnd(&launch.getBody().front());
    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
  }
};

}  // namespace

/// Dynamic-extent ADR-0194 SPIR-V lowering for Gaussian RANDOM_GENERATION
/// (`random_normal` / `randomnormal`): reads output extents/strides from
/// SHAPE_TABLE, computes `middle = (total + 1) / 2` at runtime, and runs a
/// compact 10-round Philox4x32 `scf.for` loop (~1k SPIR-V words instead of 27k)
/// with exact Box-Muller rounding matching `RandomGenerationContract.cpp`.
class VulkanDynamicRandomGaussianToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicRandomGaussianToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::RANDOM_GENERATION) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const bool legacyPerElement =
        d.row != nullptr && d.row->identity == kernelspec::KernelIdentityKind::LEGACY &&
        !d.slot.inputs.empty() && DataTypeUtils::isR(kernelspec::operandLiveType(d.slot.inputs[0]));
    if (!d.randomGeneration.ok() || d.randomGeneration.kind != kernelspec::ConstantGenRngKind::GAUSSIAN ||
        legacyPerElement || d.slot.inputs.size() > 1 ||
        d.slot.tArgs.size() < 2 || d.slot.outputs.size() != 1) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    int genStateIdx = -1;
    for (size_t s = 0; s < d.runtimeState.size(); ++s) {
      if (kernelspec::runtimeStateContent(d, s) == kernelspec::RuntimeStateContent::GENERATOR) {
        genStateIdx = static_cast<int>(s);
        break;
      }
    }
    if (genStateIdx < 0) return mlir::failure();
    const size_t genArgIdx = d.slot.inputs.size() + static_cast<size_t>(genStateIdx);
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    if (yOp.shape.empty() || (yOp.type != DataType::FLOAT32 && yOp.type != DataType::HALF)) return mlir::failure();

    mlir::Value genMem = func.getArgument(static_cast<unsigned>(genArgIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(genMem, DataType::UINT32) || !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f16Ty = rewriter.getF16Type();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const bool isHalf = yOp.type == DataType::HALF;

    auto i32Const = [&](uint32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(static_cast<int32_t>(v)));
    };
    auto f32Const = [&](float v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(exactLoc, rewriter.getFloatAttr(f32Ty, v));
    };
    auto storageRoundF32 = [&](mlir::Value v) -> mlir::Value {
      if (!isHalf) return v;
      const mlir::Value h = kernelspec::convertFloat(rewriter, exactLoc, v, f16Ty);
      return rewriter.create<mlir::arith::ExtFOp>(exactLoc, f32Ty, h);
    };

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, yOp.shape.size());

    // Load Philox4x32 state [rootLo, rootHi, nodeLo, nodeHi] from GENERATOR operand.
    const mlir::Value genOff =
        kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<int>(genArgIdx));
    auto loadGen = [&](int64_t idx) -> mlir::Value {
      const mlir::Value pos = rewriter.create<mlir::arith::AddIOp>(
          loc, genOff, kernelspec::spirvIdxConst(rewriter, loc, idx));
      return rewriter.create<mlir::memref::LoadOp>(loc, genMem, mlir::ValueRange{pos});
    };
    const mlir::Value rootLo = loadGen(0);
    const mlir::Value rootHi = loadGen(1);
    const mlir::Value nodeLo = loadGen(2);
    const mlir::Value nodeHi = loadGen(3);

    // middle = total / 2 + total % 2 (unsigned-safe for all positive narrow INT32 totals).
    const mlir::Value oneI32 = i32Const(1u);
    const mlir::Value middleI32 = rewriter.create<mlir::arith::AddIOp>(
        loc, rewriter.create<mlir::arith::ShRUIOp>(loc, h.totalRowsI32, oneI32),
        rewriter.create<mlir::arith::AndIOp>(loc, h.totalRowsI32, oneI32));
    const mlir::Value isSine =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::uge, h.rowI32, middleI32);
    const mlir::Value firstI32 = rewriter.create<mlir::arith::SelectOp>(
        loc, isSine, rewriter.create<mlir::arith::SubIOp>(loc, h.rowI32, middleI32), h.rowI32);
    const mlir::Value secondI32 = rewriter.create<mlir::arith::AddIOp>(loc, firstI32, middleI32);

    const mlir::Value zeroI32 = i32Const(0u);
    const mlir::Value kWeyl0 = i32Const(0x9E3779B9u);
    const mlir::Value kWeyl1 = i32Const(0xBB67AE85u);
    const mlir::Value kMul0 = i32Const(0xD2511F53u);
    const mlir::Value kMul1 = i32Const(0xCD9E8D57u);

    auto emitPhiloxWord0 = [&](mlir::Value counterLo) -> mlir::Value {
      auto loop = rewriter.create<mlir::scf::ForOp>(
          loc, kernelspec::spirvIdxConst(rewriter, loc, 0), kernelspec::spirvIdxConst(rewriter, loc, 10),
          kernelspec::spirvIdxConst(rewriter, loc, 1),
          mlir::ValueRange{counterLo, zeroI32, nodeLo, nodeHi, rootLo, rootHi});
      rewriter.setInsertionPointToStart(loop.getBody());
      const mlir::Value gt0 = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ugt, loop.getInductionVar(),
          kernelspec::spirvIdxConst(rewriter, loc, 0));
      const mlir::Value w0 = loop.getRegionIterArg(0);
      const mlir::Value w1 = loop.getRegionIterArg(1);
      const mlir::Value w2 = loop.getRegionIterArg(2);
      const mlir::Value w3 = loop.getRegionIterArg(3);
      const mlir::Value k0In = loop.getRegionIterArg(4);
      const mlir::Value k1In = loop.getRegionIterArg(5);
      const mlir::Value k0 = rewriter.create<mlir::arith::SelectOp>(
          loc, gt0, rewriter.create<mlir::arith::AddIOp>(loc, k0In, kWeyl0), k0In);
      const mlir::Value k1 = rewriter.create<mlir::arith::SelectOp>(
          loc, gt0, rewriter.create<mlir::arith::AddIOp>(loc, k1In, kWeyl1), k1In);
      auto mul0 = rewriter.create<mlir::arith::MulUIExtendedOp>(loc, w0, kMul0);
      auto mul1 = rewriter.create<mlir::arith::MulUIExtendedOp>(loc, w2, kMul1);
      const mlir::Value next0 = rewriter.create<mlir::arith::XOrIOp>(
          loc, rewriter.create<mlir::arith::XOrIOp>(loc, mul1.getHigh(), w1), k0);
      const mlir::Value next2 = rewriter.create<mlir::arith::XOrIOp>(
          loc, rewriter.create<mlir::arith::XOrIOp>(loc, mul0.getHigh(), w3), k1);
      rewriter.create<mlir::scf::YieldOp>(
          loc, mlir::ValueRange{next0, mul1.getLow(), next2, mul0.getLow(), k0, k1});
      rewriter.setInsertionPointAfter(loop);
      return loop.getResult(0);
    };

    const mlir::Value shift9 = i32Const(9u);
    const mlir::Value inv2p23 = f32Const(1.0f / 8388608.0f);
    const mlir::Value epsF = storageRoundF32(f32Const(1e-5f));
    const mlir::Value spanF = storageRoundF32(rewriter.create<mlir::arith::SubFOp>(exactLoc, f32Const(1.0f), epsF));

    auto wordToRangedFloat = [&](mlir::Value word0) -> mlir::Value {
      const mlir::Value shifted = rewriter.create<mlir::arith::ShRUIOp>(loc, word0, shift9);
      const mlir::Value rawF = rewriter.create<mlir::arith::MulFOp>(
          exactLoc, rewriter.create<mlir::arith::UIToFPOp>(exactLoc, f32Ty, shifted), inv2p23);
      return storageRoundF32(rewriter.create<mlir::arith::AddFOp>(
          exactLoc, epsF, storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, rawF, spanF))));
    };

    const mlir::Value r0 = wordToRangedFloat(emitPhiloxWord0(firstI32));
    const mlir::Value r1 = wordToRangedFloat(emitPhiloxWord0(secondI32));
    const mlir::Value meanF = storageRoundF32(f32Const(static_cast<float>(d.slot.tArgs[0])));
    const mlir::Value stddevF = storageRoundF32(f32Const(static_cast<float>(d.slot.tArgs[1])));
    const mlir::Value piF = storageRoundF32(f32Const(static_cast<float>(3.14159265358979323846)));
    const mlir::Value twoPiF = storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, piF, f32Const(2.0f)));
    const mlir::Value logR0 = storageRoundF32(emitLogAccurate(rewriter, exactLoc, r0));
    const mlir::Value radArg = storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, logR0, f32Const(-2.0f)));
    // Exact composeRoundedSqrt (KernelExprMath.cpp:2237-2261) in f32: GLSL.std.450 Sqrt
    // inherits 1/rsqrt precision (1 ulp low on NVIDIA/mobile Vulkan), so refine the seed
    // to the correctly rounded IEEE-754 square root for bit-exact Gaussian parity.
    auto emitRoundedSqrtF32 = [&](mlir::Value x) -> mlir::Value {
      const float bound = static_cast<float>(std::ldexp(1.0, 60));
      const float lift = static_cast<float>(std::ldexp(1.0, 64));
      const float liftRoot = static_cast<float>(std::ldexp(1.0, -32));
      const mlir::Value posInf = rewriter.create<mlir::arith::ConstantOp>(
          exactLoc, rewriter.getFloatAttr(f32Ty, llvm::APFloat::getInf(f32Ty.getFloatSemantics(), false)));
      const mlir::Value zeroF = f32Const(0.0f);
      const mlir::Value oneF = f32Const(1.0f);
      const mlir::Value gtZero =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, zeroF);
      const mlir::Value ltInf =
          rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, posInf);
      const mlir::Value general = rewriter.create<mlir::arith::AndIOp>(exactLoc, gtZero, ltInf);
      const mlir::Value small = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OLT, x, f32Const(1.0f / bound));
      const mlir::Value large = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGT, x, f32Const(bound));
      const mlir::Value scale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(lift),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0f / lift), oneF));
      const mlir::Value unscale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(liftRoot),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0f / liftRoot), oneF));
      const mlir::Value m = rewriter.create<mlir::arith::MulFOp>(exactLoc, x, scale);
      const mlir::Value s0 = rewriter.create<mlir::math::SqrtOp>(exactLoc, m);
      const mlir::Value negS0 = rewriter.create<mlir::arith::NegFOp>(exactLoc, s0);
      const mlir::Value rem = rewriter.create<mlir::math::FmaOp>(exactLoc, negS0, s0, m);
      const mlir::Value twoS0 = rewriter.create<mlir::arith::MulFOp>(exactLoc, s0, f32Const(2.0f));
      const mlir::Value s1 = rewriter.create<mlir::arith::AddFOp>(
          exactLoc, s0, rewriter.create<mlir::arith::DivFOp>(exactLoc, rem, twoS0));
      const float phi = static_cast<float>(std::ldexp(1.0, -24) * (1.0 + std::ldexp(1.0, -23)));
      const mlir::Value step = rewriter.create<mlir::arith::MulFOp>(exactLoc, s1, f32Const(phi));
      const mlir::Value up = rewriter.create<mlir::arith::AddFOp>(exactLoc, s1, step);
      const mlir::Value down = rewriter.create<mlir::arith::SubFOp>(exactLoc, s1, step);
      const mlir::Value negM = rewriter.create<mlir::arith::NegFOp>(exactLoc, m);
      const mlir::Value goUp = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OLT,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, up, negM), zeroF);
      const mlir::Value goDown = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGE,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, down, negM), zeroF);
      const mlir::Value rooted = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, goUp, up, rewriter.create<mlir::arith::SelectOp>(exactLoc, goDown, down, s1));
      const mlir::Value fallback = rewriter.create<mlir::math::SqrtOp>(exactLoc, x);
      const mlir::Value scaledRoot = rewriter.create<mlir::arith::MulFOp>(exactLoc, rooted, unscale);
      return rewriter.create<mlir::arith::SelectOp>(exactLoc, general, scaledRoot, fallback);
    };
    const mlir::Value radius = storageRoundF32(emitRoundedSqrtF32(radArg));
    const mlir::Value angle = storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, r1, twoPiF));
    const std::pair<mlir::Value, mlir::Value> sc =
        kernelspec::emitSinCos(rewriter, exactLoc, angle, d.slot.device.fp64 && d.slot.device.int64);
    const mlir::Value trig =
        storageRoundF32(rewriter.create<mlir::arith::SelectOp>(exactLoc, isSine, sc.first, sc.second));
    const mlir::Value scaled = storageRoundF32(rewriter.create<mlir::arith::MulFOp>(
        exactLoc, storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, radius, trig)), stddevF));
    const mlir::Value valF32 = storageRoundF32(rewriter.create<mlir::arith::AddFOp>(exactLoc, scaled, meanF));
    const mlir::Value stored = isHalf ? kernelspec::convertFloat(rewriter, exactLoc, valF32, f16Ty) : valF32;
    rewriter.create<mlir::memref::StoreOp>(loc, stored, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for `shape_of` (`SHAPE_METADATA`):
/// reads input 0's runtime extents directly from SHAPE_TABLE (`extentWord(INPUT 0, row)`).
class VulkanDynamicShapeOfToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicShapeOfToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::SHAPE_METADATA) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    if (!d.shapeMetadata.ok() || d.shapeMetadata.kind != kernelspec::ConstantGenIotaKind::SHAPE_OF ||
        d.slot.inputs.empty() || d.slot.outputs.size() != 1) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    if (yOp.shape.size() != 1 || d.slot.inputs[0].shape.empty() ||
        (yOp.type != DataType::INT32 && yOp.type != DataType::INT64)) {
      return mlir::failure();
    }
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(yMem, yOp.type)) return mlir::failure();

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    const int32_t baseExtentWord = layout.extentWord({kernelspec::ShapeTableOperandKind::INPUT, 0}, 0);

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, 1);

    const mlir::Value tableIdx = rewriter.create<mlir::arith::AddIOp>(
        loc, kernelspec::spirvIdxConst(rewriter, loc, baseExtentWord), h.row);
    mlir::Value extVal = rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{tableIdx});
    if (yOp.type == DataType::INT64) {
      extVal = rewriter.create<mlir::arith::ExtSIOp>(loc, rewriter.getI64Type(), extVal);
    }
    rewriter.create<mlir::memref::StoreOp>(loc, extVal, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for `range` (`ARITHMETIC_SEQUENCE`):
/// reads sequence length and output stride from SHAPE_TABLE so one compiled SPIR-V
/// pipeline serves all runtime lengths.
class VulkanDynamicRangeToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicRangeToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::ArithmeticSequenceContract& c = d.arithmeticSequence;
    if (!c.ok() || d.slot.outputs.size() != 1) return mlir::failure();
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    if (yOp.shape.size() != 1) return mlir::failure();

    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(yMem, yOp.type)) return mlir::failure();
    if (c.startFromTensorInput &&
        (d.slot.inputs.empty() || !memrefMatchesDataType(func.getArgument(0), d.slot.inputs[0].type))) {
      return mlir::failure();
    }
    if (c.deltaFromTensorInput &&
        (d.slot.inputs.size() <= 2 || !memrefMatchesDataType(func.getArgument(2), d.slot.inputs[2].type))) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f16Ty = rewriter.getF16Type();

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, 1);

    const bool isReal = DataTypeUtils::isR(yOp.type);
    const bool isHalf = yOp.type == DataType::HALF;
    auto loadTensorScalar = [&](int inputIdx) -> mlir::Value {
      const mlir::Value mem = func.getArgument(static_cast<unsigned>(inputIdx));
      const mlir::Value off = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, inputIdx);
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, mem, mlir::ValueRange{off});
      return emitDynamicScalarConvert(rewriter, loc, raw, d.slot.inputs[static_cast<size_t>(inputIdx)].type, yOp.type);
    };

    mlir::Value result;
    if (!isReal) {
      mlir::Type intTy = yOp.type == DataType::INT64 ? rewriter.getI64Type() : rewriter.getI32Type();
      mlir::Value startV = c.startFromTensorInput
                               ? loadTensorScalar(0)
                               : rewriter.create<mlir::arith::ConstantOp>(
                                     loc, rewriter.getIntegerAttr(intTy, c.integerStart)).getResult();
      mlir::Value deltaV = c.deltaFromTensorInput
                               ? loadTensorScalar(2)
                               : rewriter.create<mlir::arith::ConstantOp>(
                                     loc, rewriter.getIntegerAttr(intTy, c.integerDelta)).getResult();
      mlir::Value rowV = yOp.type == DataType::INT64
                             ? rewriter.create<mlir::arith::ExtUIOp>(loc, intTy, h.rowI32).getResult()
                             : h.rowI32;
      result = rewriter.create<mlir::arith::AddIOp>(
          loc, startV, rewriter.create<mlir::arith::MulIOp>(loc, rowV, deltaV));
    } else {
      auto storageRoundF32 = [&](mlir::Value v) -> mlir::Value {
        if (!isHalf) return v;
        return rewriter.create<mlir::arith::ExtFOp>(exactLoc, f32Ty,
                                                    kernelspec::convertFloat(rewriter, exactLoc, v, f16Ty));
      };
      auto widen = [&](mlir::Value v) -> mlir::Value {
        return isHalf ? rewriter.create<mlir::arith::ExtFOp>(exactLoc, f32Ty, v).getResult() : v;
      };
      mlir::Value startV = c.startFromTensorInput
                               ? widen(loadTensorScalar(0))
                               : storageRoundF32(rewriter.create<mlir::arith::ConstantOp>(
                                     exactLoc, rewriter.getFloatAttr(f32Ty, static_cast<float>(c.start))));
      mlir::Value deltaV = c.deltaFromTensorInput
                               ? widen(loadTensorScalar(2))
                               : storageRoundF32(rewriter.create<mlir::arith::ConstantOp>(
                                     exactLoc, rewriter.getFloatAttr(f32Ty, static_cast<float>(c.delta))));
      mlir::Value rowF = storageRoundF32(rewriter.create<mlir::arith::SIToFPOp>(exactLoc, f32Ty, h.rowI32));
      mlir::Value prod = storageRoundF32(rewriter.create<mlir::arith::MulFOp>(exactLoc, rowF, deltaV));
      mlir::Value sum = storageRoundF32(rewriter.create<mlir::arith::AddFOp>(exactLoc, startV, prod));
      result = isHalf ? kernelspec::convertFloat(rewriter, exactLoc, sum, f16Ty) : sum;
    }
    rewriter.create<mlir::memref::StoreOp>(loc, result, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for `FILL` / `SCALAR_FILL`
/// (`create`, `zeroslike`, `ones_as`, `fill`).
class VulkanDynamicFillToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicFillToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || (cached->dispatch.kind != kernelspec::RowProgramKind::FILL &&
                              cached->dispatch.kind != kernelspec::RowProgramKind::SCALAR_FILL)) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    if (yOp.shape.empty()) return mlir::failure();
    const int srcIdx = d.kind == kernelspec::RowProgramKind::SCALAR_FILL ? d.scalarFill.tensorValueInput : -1;

    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(yMem, yOp.type)) return mlir::failure();
    if (srcIdx >= 0 && (static_cast<size_t>(srcIdx) >= d.slot.inputs.size() ||
                        !memrefMatchesDataType(func.getArgument(static_cast<unsigned>(srcIdx)),
                                               d.slot.inputs[static_cast<size_t>(srcIdx)].type))) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, yOp.shape.size());

    mlir::Value fillVal;
    if (srcIdx >= 0) {
      const mlir::Value srcMem = func.getArgument(static_cast<unsigned>(srcIdx));
      const mlir::Value srcOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, srcIdx);
      const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, srcMem, mlir::ValueRange{srcOff});
      fillVal = emitDynamicScalarConvert(rewriter, loc, raw,
                                         d.slot.inputs[static_cast<size_t>(srcIdx)].type, yOp.type);
    } else {
      const mlir::Type elemTy = llvm::cast<mlir::MemRefType>(yMem.getType()).getElementType();
      if (d.kind == kernelspec::RowProgramKind::SCALAR_FILL && d.scalarFill.integerValued) {
        const int64_t iv = yOp.type == DataType::BOOL ? (d.scalarFill.integerValue != 0 ? 1 : 0)
                                                      : static_cast<int64_t>(d.scalarFill.integerValue);
        fillVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getIntegerAttr(elemTy, iv));
      } else {
        const double cv = d.kind == kernelspec::RowProgramKind::FILL ? d.fill.fillValue : d.scalarFill.value;
        if (yOp.type == DataType::FLOAT32) {
          fillVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, static_cast<float>(cv)));
        } else if (yOp.type == DataType::HALF) {
          const mlir::Value f32v = rewriter.create<mlir::arith::ConstantOp>(
              loc, rewriter.getFloatAttr(rewriter.getF32Type(), static_cast<float>(cv)));
          fillVal = kernelspec::convertFloat(rewriter, loc, f32v, rewriter.getF16Type());
        } else if (yOp.type == DataType::BOOL) {
          fillVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getIntegerAttr(elemTy, cv != 0.0 ? 1 : 0));
        } else {
          fillVal = rewriter.create<mlir::arith::ConstantOp>(
              loc, rewriter.getIntegerAttr(elemTy, static_cast<int64_t>(cv)));
        }
      }
    }
    rewriter.create<mlir::memref::StoreOp>(loc, fillVal, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for single-pair `CAST` (`cast`, `identity`, `assign`):
/// reads input and output extents/strides from SHAPE_TABLE and converts via `vulkanNarrowScalar`.
class VulkanDynamicCastToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicCastToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::CAST) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    if (d.castPairs.size() != 1 || d.slot.outputs.size() != 1) return mlir::failure();
    const int srcIdx = d.castPairs[0].source;
    if (srcIdx < 0 || static_cast<size_t>(srcIdx) >= d.slot.inputs.size()) return mlir::failure();
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(srcIdx)];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    if (xOp.shape.empty() || yOp.shape.empty()) return mlir::failure();

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(srcIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, yOp.shape.size());

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, srcIdx};
    const size_t xRank = xOp.shape.size();
    std::vector<mlir::Value> xExtI32(xRank), xStrIdx(xRank);
    for (size_t a = 0; a < xRank; ++a) {
      xExtI32[a] = DynamicLaunchHelper::loadExtentI32(rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef,
                                                      static_cast<int32_t>(a));
      xStrIdx[a] = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, xRef,
                                                      static_cast<int32_t>(a));
    }
    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, srcIdx);
    const mlir::Value xAddr = emitDynamicStridedAddr(rewriter, loc, h.rowI32, xExtI32, xStrIdx, xOff);
    const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr});
    const mlir::Value converted = emitDynamicScalarConvert(rewriter, loc, raw, xOp.type, yOp.type);
    rewriter.create<mlir::memref::StoreOp>(loc, converted, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

int64_t vulkanDynamicReduceBlockSize(const kernelspec::DeviceProfile& device) {
  const bool narrowSubgroupGpu = device.subgroupSize > 0 && device.subgroupSize <= 16;
  int64_t blockSize = narrowSubgroupGpu ? 64 : 256;
  if (device.maxWorkgroupSize > 0 && blockSize > device.maxWorkgroupSize) {
    int64_t pow2 = 1;
    while (pow2 * 2 <= device.maxWorkgroupSize) pow2 *= 2;
    blockSize = pow2;
  }
  return blockSize;
}

VulkanDynamicReduceKind classifyVulkanDynamicReduce(const kernelspec::RowDispatch& d,
                                                    const kernelspec::DeviceProfile& device) {
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::REDUCE || d.row == nullptr) {
    return VulkanDynamicReduceKind::NONE;
  }
  if (d.reduceOutputs.size() != 1 || d.slot.outputs.size() != 1 || d.slot.inputs.empty()) {
    return VulkanDynamicReduceKind::NONE;
  }
  const kernelspec::ReduceContract& c = d.reduceOutputs[0];
  if (!c.supported() || c.identity || c.outputScratch >= 0 || c.inputViaOutput ||
      c.dataSrcs.size() != 1 || c.dataSrcs[0] != 0 || c.count <= 0 || c.axes.empty()) {
    return VulkanDynamicReduceKind::NONE;
  }
  const kernelspec::SlotOperand& xOp = d.slot.inputs[0];
  const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
  if (xOp.empty() || xOp.shape.empty() || yOp.empty() || yOp.elements() <= 0) {
    return VulkanDynamicReduceKind::NONE;
  }
  if (d.row->legacyFamily == graph::LEGACY_REDUCE_BOOL) {
    if (yOp.type != DataType::BOOL) return VulkanDynamicReduceKind::NONE;
    if (d.row->legacyOpNum == static_cast<int>(reduce::Any)) return VulkanDynamicReduceKind::BOOL_ANY;
    if (d.row->legacyOpNum == static_cast<int>(reduce::All)) return VulkanDynamicReduceKind::BOOL_ALL;
    return VulkanDynamicReduceKind::NONE;
  }
  if (d.compute != DataType::FLOAT32) return VulkanDynamicReduceKind::NONE;
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  if (!isSupportedFloat(xOp.type) || !isSupportedFloat(yOp.type)) {
    return VulkanDynamicReduceKind::NONE;
  }
  if (d.row->name == "reduce_mean" ||
      (d.row->legacyFamily == graph::LEGACY_REDUCE_FLOAT &&
       d.row->legacyOpNum == static_cast<int>(reduce::Mean))) {
    return VulkanDynamicReduceKind::FLOAT_MEAN;
  }
  if (d.row->name == "reduce_sum" ||
      (d.row->legacyFamily == graph::LEGACY_REDUCE_SAME &&
       d.row->legacyOpNum == static_cast<int>(reduce::Sum))) {
    return VulkanDynamicReduceKind::FLOAT_SUM;
  }
  if (d.row->name == "mean_square") {
    return VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE;
  }
  return VulkanDynamicReduceKind::NONE;
}

mlir::LogicalResult emitVulkanDynamicReduce(
    mlir::scf::ExecuteRegionOp op, mlir::PatternRewriter& rewriter, mlir::func::FuncOp func,
    const kernelspec::RowDispatch& d, VulkanDynamicReduceKind reduceKind,
    unsigned xArgIdx, unsigned shapeTableArgIdx, unsigned yArgIdx, unsigned offArgIdx,
    const kernelspec::SlotOperand& storeOutOp,
    const kernelspec::RuntimeShapeTableLayout& layout,
    const std::vector<VulkanDynamicReduceEpilogueStep>& epilogues) {
  if (reduceKind == VulkanDynamicReduceKind::NONE) return mlir::failure();
  const bool isBool =
      reduceKind == VulkanDynamicReduceKind::BOOL_ANY || reduceKind == VulkanDynamicReduceKind::BOOL_ALL;
  const bool isAll = reduceKind == VulkanDynamicReduceKind::BOOL_ALL;
  if (isBool && !epilogues.empty()) return mlir::failure();
  if (d.reduceOutputs.size() != 1 || d.slot.inputs.empty() || d.slot.outputs.empty()) {
    return mlir::failure();
  }
  const kernelspec::ReduceContract& c = d.reduceOutputs[0];
  const kernelspec::SlotOperand& xOp = d.slot.inputs[0];
  const size_t xRank = xOp.shape.size();
  const size_t yRank = storeOutOp.shape.size();
  if (xRank == 0) return mlir::failure();
  if (isBool && storeOutOp.type != DataType::BOOL) return mlir::failure();

  std::vector<uint8_t> isReducedAxis(xRank, 0);
  for (int ax : c.axes) {
    if (ax < 0 || static_cast<size_t>(ax) >= xRank || isReducedAxis[static_cast<size_t>(ax)] != 0) {
      return mlir::failure();
    }
    isReducedAxis[static_cast<size_t>(ax)] = 1;
  }
  std::vector<size_t> keptAxes;
  keptAxes.reserve(xRank);
  for (size_t a = 0; a < xRank; ++a) {
    if (isReducedAxis[a] == 0) keptAxes.push_back(a);
  }

  if (xArgIdx >= func.getNumArguments() || shapeTableArgIdx >= func.getNumArguments() ||
      yArgIdx >= func.getNumArguments() || offArgIdx >= func.getNumArguments()) {
    return mlir::failure();
  }
  mlir::Value xMem = func.getArgument(xArgIdx);
  mlir::Value shapeTableMem = func.getArgument(shapeTableArgIdx);
  mlir::Value yMem = func.getArgument(yArgIdx);
  mlir::Value offsetsMem = func.getArgument(offArgIdx);
  if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(yMem, storeOutOp.type)) {
    return mlir::failure();
  }
  for (const auto& step : epilogues) {
    if (step.op == VulkanReduceEpilogueOp::ADD_EXT || step.op == VulkanReduceEpilogueOp::MUL_EXT) {
      if (step.extArgIdx < 0 || static_cast<unsigned>(step.extArgIdx) >= func.getNumArguments()) {
        return mlir::failure();
      }
      if (!memrefMatchesDataType(func.getArgument(static_cast<unsigned>(step.extArgIdx)), step.extType)) {
        return mlir::failure();
      }
    }
  }

  const int64_t blockSize = vulkanDynamicReduceBlockSize(d.slot.device);
  rewriter.setInsertionPoint(op);
  const mlir::Location loc = op.getLoc();
  const mlir::Type idxTy = rewriter.getIndexType();
  const mlir::Type i32Ty = rewriter.getI32Type();
  const mlir::Type f32Ty = rewriter.getF32Type();
  const mlir::Type f16Ty = rewriter.getF16Type();
  auto idxConst = [&](int64_t v) -> mlir::Value {
    return rewriter.create<mlir::arith::ConstantIndexOp>(loc, v);
  };
  auto i32Const = [&](int32_t v) -> mlir::Value {
    return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
  };
  auto f32Const = [&](float v) -> mlir::Value {
    return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, v));
  };

  const mlir::Value rawGrid =
      rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(0)});
  const mlir::Value launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
  mlir::gpu::LaunchOp launch = kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, blockSize);
  rewriter.setInsertionPointToStart(&launch.getBody().front());

  const mlir::Value shBuf = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, isBool ? i32Ty : f32Ty, blockSize);
  const mlir::Value tid = launch.getThreadIds().x;

  int64_t extLow = 0, extHigh = 0;
  const bool haveExtRange =
      kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
  const mlir::DenseI64ArrayAttr extRangeAttr =
      haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

  const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, static_cast<int>(xArgIdx)};
  const kernelspec::ShapeTableOperandRef yRef{kernelspec::ShapeTableOperandKind::OUTPUT, 0};
  std::vector<mlir::Value> xExtI32(xRank), xStrIdx(xRank);
  for (size_t a = 0; a < xRank; ++a) {
    xExtI32[a] = DynamicLaunchHelper::loadExtentI32(rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef,
                                                    static_cast<int32_t>(a));
    xStrIdx[a] = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, xRef,
                                                    static_cast<int32_t>(a));
  }
  std::vector<mlir::Value> yExtI32(yRank), yStrIdx(yRank);
  for (size_t a = 0; a < yRank; ++a) {
    yExtI32[a] = DynamicLaunchHelper::loadExtentI32(rewriter, loc, shapeTableMem, layout, extRangeAttr, yRef,
                                                    static_cast<int32_t>(a));
    yStrIdx[a] = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, yRef,
                                                    static_cast<int32_t>(a));
  }
  const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<int>(xArgIdx));
  const mlir::Value yOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<int>(yArgIdx));

  // Pre-load epilogue external operand offsets & strides once per workgroup.
  std::vector<mlir::Value> epOffsets(epilogues.size());
  std::vector<std::vector<mlir::Value>> epStrIdx(epilogues.size());
  for (size_t ei = 0; ei < epilogues.size(); ++ei) {
    const auto& step = epilogues[ei];
    if (step.op != VulkanReduceEpilogueOp::ADD_EXT && step.op != VulkanReduceEpilogueOp::MUL_EXT) continue;
    epOffsets[ei] = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, step.extArgIdx);
    if (!step.extIsScalar) {
      const kernelspec::ShapeTableOperandRef eRef{kernelspec::ShapeTableOperandKind::INPUT, step.extArgIdx};
      epStrIdx[ei].resize(yRank);
      for (size_t oa = 0; oa < yRank; ++oa) {
        if (!step.extBroadcastAxis[oa] && step.extAxisForOutAxis[oa] >= 0) {
          epStrIdx[ei][oa] = DynamicLaunchHelper::loadStrideIdx(
              rewriter, loc, shapeTableMem, layout, eRef, static_cast<int32_t>(step.extAxisForOutAxis[oa]));
        }
      }
    }
  }

  mlir::Value outRowsI32 = i32Const(1);
  for (size_t a : keptAxes) {
    outRowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, outRowsI32, xExtI32[a]);
  }
  mlir::Value redCountI32 = i32Const(1);
  std::vector<mlir::Value> redExtI32;
  std::vector<mlir::Value> redStrIdx;
  redExtI32.reserve(c.axes.size());
  redStrIdx.reserve(c.axes.size());
  for (int ax : c.axes) {
    const size_t a = static_cast<size_t>(ax);
    redCountI32 = rewriter.create<mlir::arith::MulIOp>(loc, redCountI32, xExtI32[a]);
    redExtI32.push_back(xExtI32[a]);
    redStrIdx.push_back(xStrIdx[a]);
  }

  const mlir::Value outRowsIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, outRowsI32);
  const mlir::Value redCountIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, redCountI32);
  const mlir::Value initAcc = isBool ? i32Const(isAll ? 1 : 0) : f32Const(0.0f);
  const mlir::Type yElemTy = llvm::cast<mlir::MemRefType>(yMem.getType()).getElementType();
  const bool reducesAllAxes = keptAxes.empty();
  const mlir::Value zeroF32 = f32Const(0.0f);
  const mlir::Value oneF32 = f32Const(1.0f);
  const mlir::Value zeroF16 =
      (isBool && xOp.type == DataType::HALF)
          ? mlir::Value(rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f16Ty, 0.0)))
          : mlir::Value();
  const mlir::Value zeroI32 = i32Const(0);
  const mlir::Value zeroI64 =
      (isBool && xOp.type == DataType::INT64)
          ? mlir::Value(rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(0)))
          : mlir::Value();
  const mlir::Value redCountF32 =
      (!isBool && (reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN ||
                   reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE))
          ? mlir::Value(rewriter.create<mlir::arith::UIToFPOp>(loc, f32Ty, redCountI32))
          : mlir::Value();

  auto groupLoop =
      rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, outRowsIdx, launch.getGridSize().x);
  rewriter.setInsertionPointToStart(groupLoop.getBody());

  const mlir::Value rowIdx = groupLoop.getInductionVar();
  const mlir::Value rowI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, rowIdx);

  mlir::Value xBaseAddr = xOff;
  mlir::Value yAddr = yOff;
  std::vector<mlir::Value> outCoordIdx(yRank);
  if (!reducesAllAxes) {
    std::vector<mlir::Value> keptCoordIdx(keptAxes.size());
    mlir::Value remI32 = rowI32;
    for (size_t k = keptAxes.size(); k-- > 0;) {
      mlir::Value coordI32;
      if (k == 0) {
        coordI32 = remI32;
      } else {
        coordI32 = rewriter.create<mlir::arith::RemUIOp>(loc, remI32, xExtI32[keptAxes[k]]);
        remI32 = rewriter.create<mlir::arith::DivUIOp>(loc, remI32, xExtI32[keptAxes[k]]);
      }
      keptCoordIdx[k] = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, coordI32);
      xBaseAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, xBaseAddr, rewriter.create<mlir::arith::MulIOp>(loc, keptCoordIdx[k], xStrIdx[keptAxes[k]]));
    }
    if (c.keepDims && yRank == xRank) {
      for (size_t k = 0; k < keptAxes.size(); ++k) {
        outCoordIdx[keptAxes[k]] = keptCoordIdx[k];
        yAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, yAddr, rewriter.create<mlir::arith::MulIOp>(loc, keptCoordIdx[k], yStrIdx[keptAxes[k]]));
      }
    } else if (!c.keepDims && yRank == keptAxes.size()) {
      for (size_t k = 0; k < keptAxes.size(); ++k) {
        outCoordIdx[k] = keptCoordIdx[k];
        yAddr = rewriter.create<mlir::arith::AddIOp>(
            loc, yAddr, rewriter.create<mlir::arith::MulIOp>(loc, keptCoordIdx[k], yStrIdx[k]));
      }
    } else if (yRank > 0) {
      yAddr = emitDynamicStridedAddr(rewriter, loc, rowI32, yExtI32, yStrIdx, yOff);
    }
  }

  auto innerLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, redCountIdx, idxConst(blockSize),
                                                     mlir::ValueRange{initAcc});
  rewriter.setInsertionPointToStart(innerLoop.getBody());
  const mlir::Value redIdx = innerLoop.getInductionVar();
  mlir::Value xAddr;
  if (redExtI32.size() == 1) {
    xAddr = rewriter.create<mlir::arith::AddIOp>(
        loc, xBaseAddr, rewriter.create<mlir::arith::MulIOp>(loc, redIdx, redStrIdx[0]));
  } else {
    const mlir::Value redIdxI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, redIdx);
    xAddr = emitDynamicStridedAddr(rewriter, loc, redIdxI32, redExtI32, redStrIdx, xBaseAddr);
  }
  const mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr});
  const mlir::Value prevAcc = innerLoop.getRegionIterArg(0);
  mlir::Value nextAcc;
  if (isBool) {
    mlir::Value truthyI1;
    switch (xOp.type) {
      case DataType::FLOAT32:
        truthyI1 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, raw, zeroF32);
        break;
      case DataType::HALF:
        truthyI1 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, raw, zeroF16);
        break;
      case DataType::INT32:
      case DataType::UINT32:
        truthyI1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, raw, zeroI32);
        break;
      case DataType::INT64:
        truthyI1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, raw, zeroI64);
        break;
      case DataType::BOOL: {
        const mlir::Type rawTy = raw.getType();
        if (rawTy.isInteger(1)) {
          truthyI1 = raw;
        } else {
          const mlir::Value zeroBool =
              rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getIntegerAttr(rawTy, 0));
          truthyI1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, raw, zeroBool);
        }
        break;
      }
      default:
        return mlir::failure();
    }
    const mlir::Value truthyI32 = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, truthyI1);
    nextAcc = isAll ? mlir::Value(rewriter.create<mlir::arith::AndIOp>(loc, prevAcc, truthyI32))
                    : mlir::Value(rewriter.create<mlir::arith::OrIOp>(loc, prevAcc, truthyI32));
  } else {
    mlir::Value valF32;
    if (xOp.type == DataType::HALF) {
      if (reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE) {
        // mean_square contract: storageRound(x * x) before adding to accumulator.
        const mlir::Value sq16 = rewriter.create<mlir::arith::MulFOp>(loc, raw, raw);
        valF32 = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, sq16);
      } else {
        valF32 = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, raw);
      }
    } else {
      valF32 = (reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE)
                   ? mlir::Value(rewriter.create<mlir::arith::MulFOp>(loc, raw, raw))
                   : raw;
    }
    nextAcc = rewriter.create<mlir::arith::AddFOp>(loc, prevAcc, valF32);
  }
  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextAcc});

  rewriter.setInsertionPointAfter(innerLoop);
  rewriter.create<mlir::memref::StoreOp>(loc, innerLoop.getResult(0), shBuf, mlir::ValueRange{tid});
  rewriter.create<mlir::gpu::BarrierOp>(loc);

  for (int64_t step = blockSize / 2; step > 0; step /= 2) {
    const mlir::Value active =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(step));
    auto stepIf = rewriter.create<mlir::scf::IfOp>(loc, active, /*withElseRegion=*/false);
    rewriter.setInsertionPointToStart(&stepIf.getThenRegion().front());
    const mlir::Value peerIdx = rewriter.create<mlir::arith::AddIOp>(loc, tid, idxConst(step));
    const mlir::Value lhs = rewriter.create<mlir::memref::LoadOp>(loc, shBuf, mlir::ValueRange{tid});
    const mlir::Value rhs = rewriter.create<mlir::memref::LoadOp>(loc, shBuf, mlir::ValueRange{peerIdx});
    mlir::Value merged;
    if (isBool) {
      merged = isAll ? mlir::Value(rewriter.create<mlir::arith::AndIOp>(loc, lhs, rhs))
                     : mlir::Value(rewriter.create<mlir::arith::OrIOp>(loc, lhs, rhs));
    } else {
      merged = rewriter.create<mlir::arith::AddFOp>(loc, lhs, rhs);
    }
    rewriter.create<mlir::memref::StoreOp>(loc, merged, shBuf, mlir::ValueRange{tid});
    rewriter.setInsertionPointAfter(stepIf);
    rewriter.create<mlir::gpu::BarrierOp>(loc);
  }

  const mlir::Value isTid0 =
      rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, idxConst(0));
  auto storeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
  rewriter.setInsertionPointToStart(&storeIf.getThenRegion().front());
  if (isBool) {
    const mlir::Value finalI32 = rewriter.create<mlir::memref::LoadOp>(loc, shBuf, mlir::ValueRange{idxConst(0)});
    const mlir::Value finalBool = rewriter.create<mlir::arith::TruncIOp>(loc, yElemTy, finalI32);
    rewriter.create<mlir::memref::StoreOp>(loc, finalBool, yMem, mlir::ValueRange{yAddr});
  } else {
    mlir::Value res = rewriter.create<mlir::memref::LoadOp>(loc, shBuf, mlir::ValueRange{idxConst(0)});
    if (reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN ||
        reduceKind == VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE) {
      res = rewriter.create<mlir::arith::DivFOp>(loc, res, redCountF32);
    }
    // If member 0's logical output was HALF and an epilogue follows, match its narrowing boundary.
    if (!epilogues.empty() && d.slot.outputs[0].type == DataType::HALF) {
      const mlir::Value trunc16 = rewriter.create<mlir::arith::TruncFOp>(loc, f16Ty, res);
      res = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, trunc16);
    }
    for (size_t ei = 0; ei < epilogues.size(); ++ei) {
      const auto& step = epilogues[ei];
      switch (step.op) {
        case VulkanReduceEpilogueOp::ADD_EXT:
        case VulkanReduceEpilogueOp::MUL_EXT: {
          mlir::Value extMem = func.getArgument(static_cast<unsigned>(step.extArgIdx));
          mlir::Value extAddr = epOffsets[ei];
          if (!step.extIsScalar) {
            for (size_t oa = 0; oa < yRank; ++oa) {
              if (!step.extBroadcastAxis[oa] && outCoordIdx[oa]) {
                extAddr = rewriter.create<mlir::arith::AddIOp>(
                    loc, extAddr, rewriter.create<mlir::arith::MulIOp>(loc, outCoordIdx[oa], epStrIdx[ei][oa]));
              }
            }
          }
          mlir::Value extVal = rewriter.create<mlir::memref::LoadOp>(loc, extMem, mlir::ValueRange{extAddr});
          if (step.extType == DataType::HALF) {
            extVal = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, extVal);
          }
          res = (step.op == VulkanReduceEpilogueOp::ADD_EXT)
                    ? mlir::Value(rewriter.create<mlir::arith::AddFOp>(loc, res, extVal))
                    : mlir::Value(rewriter.create<mlir::arith::MulFOp>(loc, res, extVal));
          break;
        }
        case VulkanReduceEpilogueOp::SQRT:
          res = rewriter.create<mlir::math::SqrtOp>(loc, res);
          break;
        case VulkanReduceEpilogueOp::RSQRT: {
          const mlir::Value sq = rewriter.create<mlir::math::SqrtOp>(loc, res);
          res = rewriter.create<mlir::arith::DivFOp>(loc, oneF32, sq);
          break;
        }
        case VulkanReduceEpilogueOp::CAST:
          break;
      }
      if (ei + 1 < epilogues.size() && step.outType == DataType::HALF) {
        const mlir::Value trunc16 = rewriter.create<mlir::arith::TruncFOp>(loc, f16Ty, res);
        res = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, trunc16);
      }
    }
    const mlir::Value stored =
        (storeOutOp.type == DataType::HALF)
            ? mlir::Value(rewriter.create<mlir::arith::TruncFOp>(loc, f16Ty, res))
            : res;
    rewriter.create<mlir::memref::StoreOp>(loc, stored, yMem, mlir::ValueRange{yAddr});
  }
  rewriter.setInsertionPointAfter(storeIf);
  rewriter.create<mlir::gpu::BarrierOp>(loc);

  rewriter.setInsertionPointAfter(groupLoop);
  rewriter.create<mlir::gpu::TerminatorOp>(loc);
  rewriter.eraseOp(op);
  return mlir::success();
}

/// Dynamic-extent ADR-0194 SPIR-V lowering for BOOL (`reduce::Any`/`All`) and FP32/FP16
/// float reductions (`reduce_mean`, `reduce_sum`, `mean_square`, legacy `Mean`/`Sum`):
/// reads all input/output extents and strides from SHAPE_TABLE and executes one workgroup-parallel
/// shared-memory tree reduction per output element, eliminating per-length SPIR-V recompiles.
class VulkanDynamicReduceToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicReduceToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::REDUCE) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || !stages.stages[0].scratch.empty()) return mlir::failure();
    const VulkanDynamicReduceKind reduceKind = classifyVulkanDynamicReduce(d, d.slot.device);
    if (reduceKind == VulkanDynamicReduceKind::NONE) return mlir::failure();

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    const std::vector<VulkanDynamicReduceEpilogueStep> noEpilogues;
    return emitVulkanDynamicReduce(
        op, rewriter, func, d, reduceKind,
        /*xArgIdx=*/0u,
        static_cast<unsigned>(kernel.shapeTableInput),
        static_cast<unsigned>(numKernelInputs),
        static_cast<unsigned>(numKernelInputs + numKernelOutputs),
        d.slot.outputs[0], layout, noEpilogues);
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for constant-mode `pad` (`LAYOUT`):
/// reads input/output extents and strides from SHAPE_TABLE; after-paddings never
/// appear in the kernel, so one pipeline serves all input lengths and right-pads.
class VulkanDynamicPadToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicPadToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::LAYOUT) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::LayoutContract& c = d.layout;
    if (!c.supported() || c.expansion != kernelspec::LayoutExpansion::PAD ||
        c.boundary != kernelspec::LayoutBoundaryRule::CONSTANT || c.padValueInput >= 0 ||
        d.slot.inputs.size() < 2 || d.slot.outputs.size() != 1) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& xOp = d.slot.inputs[0];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    const size_t rank = yOp.shape.size();
    if (rank == 0 || xOp.shape.size() != rank || c.padAxes.size() != rank || xOp.type != yOp.type) {
      return mlir::failure();
    }

    mlir::Value xMem = func.getArgument(0);
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Type idxTy = rewriter.getIndexType();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::Type elemTy = llvm::cast<mlir::MemRefType>(yMem.getType()).getElementType();

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, rank);

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, 0};
    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, 0);
    mlir::Value xAddr = xOff;
    mlir::Value inBounds = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
    for (size_t a = 0; a < rank; ++a) {
      const mlir::Value xExt = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef, static_cast<int32_t>(a));
      const mlir::Value xStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, xRef, static_cast<int32_t>(a));
      const mlir::Value beforeI32 = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getI32IntegerAttr(static_cast<int32_t>(c.padAxes[a].before)));
      const mlir::Value geBefore = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::uge, h.yCoordI32[a], beforeI32);
      const mlir::Value inC = rewriter.create<mlir::arith::SubIOp>(loc, h.yCoordI32[a], beforeI32);
      const mlir::Value ltExt = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::ult, inC, xExt);
      inBounds = rewriter.create<mlir::arith::AndIOp>(
          loc, inBounds, rewriter.create<mlir::arith::AndIOp>(loc, geBefore, ltExt));
      const mlir::Value inCIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, inC);
      xAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, xAddr, rewriter.create<mlir::arith::MulIOp>(loc, inCIdx, xStr));
    }

    auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{elemTy}, inBounds, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    const mlir::Value loaded = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr});
    rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{loaded});
    rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
    mlir::Value padVal;
    if (yOp.type == DataType::FLOAT32) {
      padVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, static_cast<float>(c.padConstant)));
    } else if (yOp.type == DataType::HALF) {
      const mlir::Value f32v = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getFloatAttr(rewriter.getF32Type(), static_cast<float>(c.padConstant)));
      padVal = kernelspec::convertFloat(rewriter, loc, f32v, rewriter.getF16Type());
    } else if (yOp.type == DataType::BOOL) {
      padVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getIntegerAttr(elemTy, c.padConstant != 0.0 ? 1 : 0));
    } else {
      padVal = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getIntegerAttr(elemTy, static_cast<int64_t>(c.padConstant)));
    }
    rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{padVal});
    rewriter.setInsertionPointAfter(ifOp);
    rewriter.create<mlir::memref::StoreOp>(loc, ifOp.getResult(0), yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for `broadcast_to` (`LAYOUT`
/// `LayoutExpansion::BROADCAST`): reads input/output extents and strides from
/// SHAPE_TABLE so one compiled pipeline serves all tensor lengths and broadcast
/// shapes per `(inRank, outRank, dtype)`.
class VulkanDynamicBroadcastToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicBroadcastToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::LAYOUT) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::LayoutContract& c = d.layout;
    if (!c.supported() || c.expansion != kernelspec::LayoutExpansion::BROADCAST ||
        c.fillValueSrc < 0 || d.slot.outputs.size() != 1) {
      return mlir::failure();
    }
    const int dataIdx = kernelspec::dispatchInputOf(d, c.fillValueSrc);
    if (dataIdx < 0 || static_cast<size_t>(dataIdx) >= d.slot.inputs.size()) return mlir::failure();

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(dataIdx)];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    const size_t inRank = xOp.shape.size();
    const size_t outRank = yOp.shape.size();
    if (outRank == 0 || inRank > outRank || xOp.type != yOp.type) return mlir::failure();

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(dataIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Type idxTy = rewriter.getIndexType();

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, outRank);

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                static_cast<int32_t>(dataIdx)};
    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem,
                                                                    static_cast<size_t>(dataIdx));
    const mlir::Value zeroI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(0));
    const mlir::Value oneI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(1));
    mlir::Value xAddr = xOff;
    const size_t lead = outRank - inRank;
    for (size_t a = 0; a < inRank; ++a) {
      const mlir::Value xExt = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef, static_cast<int32_t>(a));
      const mlir::Value xStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, xRef, static_cast<int32_t>(a));
      const mlir::Value isBcast =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, xExt, oneI32);
      const mlir::Value coordI32 =
          rewriter.create<mlir::arith::SelectOp>(loc, isBcast, zeroI32, h.yCoordI32[lead + a]);
      const mlir::Value coordIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, coordI32);
      xAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, xAddr, rewriter.create<mlir::arith::MulIOp>(loc, coordIdx, xStr));
    }
    const mlir::Value val = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr});
    rewriter.create<mlir::memref::StoreOp>(loc, val, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for axis `gather` (`MAP` with
/// `indexRead.present`): reads table/index/output extents and strides from
/// SHAPE_TABLE with exact `clamp`/`zeroFill`/`statusCode` parity.
class VulkanDynamicGatherToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicGatherToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::MAP ||
        !cached->dispatch.map.indexRead.present) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (d.row == nullptr || !d.map.admitted() || d.slot.outputs.size() != 1 ||
        stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::KernelExprIndexRead& r = d.map.indexRead;
    if (r.allZero || r.tableStreams.size() != 1 || r.idStream < 0 || r.idScales.size() != 1) {
      return mlir::failure();
    }
    const int tableIdx = r.tableStreams[0];
    const int idIdx = r.idStream;
    if (tableIdx < 0 || static_cast<size_t>(tableIdx) >= d.slot.inputs.size() ||
        idIdx < 0 || static_cast<size_t>(idIdx) >= d.slot.inputs.size()) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    if (r.statusCode != 0 &&
        (kernel.statusRecordInput < 0 || static_cast<size_t>(kernel.statusRecordInput) >= kernel.inputs.size())) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& tableOp = d.slot.inputs[static_cast<size_t>(tableIdx)];
    const kernelspec::SlotOperand& idOp = d.slot.inputs[static_cast<size_t>(idIdx)];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    const size_t tableRank = tableOp.shape.size();
    const size_t idRank = idOp.shape.size();
    const size_t outRank = yOp.shape.size();
    if (tableRank == 0 || outRank == 0 || tableRank - 1u + idRank != outRank || tableOp.type != yOp.type) {
      return mlir::failure();
    }
    if (idOp.type != DataType::INT32 && idOp.type != DataType::INT64) return mlir::failure();

    // Resolve exact gather axis via the shared central IndexReadProgram descriptor.
    std::vector<std::vector<LongType>> inShapes;
    std::vector<DataType> inTypes;
    inShapes.reserve(d.slot.inputs.size());
    inTypes.reserve(d.slot.inputs.size());
    for (const auto& inp : d.slot.inputs) {
      inShapes.push_back(inp.shape);
      inTypes.push_back(inp.type);
    }
    const std::optional<LongType> shapeAxis = kernelspec::indexReadShapeAxis(d.slot);
    const kernelspec::IndexReadProgram p = kernelspec::describeIndexReadProgram(
        d.row, inShapes, inTypes, yOp.shape, yOp.type,
        d.slot.iArgs.empty() ? nullptr : d.slot.iArgs.data(), static_cast<int>(d.slot.iArgs.size()),
        kernelspec::indexReadHasAxisTensor(d.row, static_cast<int>(inTypes.size())), shapeAxis);
    if (!p.supported() || p.tupleDepth != 0 || p.literalIndicesPresent ||
        p.indexOperandShape != p.indexShape || p.axis < 0 || static_cast<size_t>(p.axis) >= tableRank) {
      return mlir::failure();
    }
    const size_t axis = static_cast<size_t>(p.axis);

    mlir::Value tableMem = func.getArgument(static_cast<unsigned>(tableIdx));
    mlir::Value idMem = func.getArgument(static_cast<unsigned>(idIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value statusMem =
        r.statusCode != 0 ? func.getArgument(static_cast<unsigned>(kernel.statusRecordInput)) : mlir::Value();
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(tableMem, tableOp.type) || !memrefMatchesDataType(idMem, idOp.type) ||
        !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Type idxTy = rewriter.getIndexType();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::IntegerType i64Ty = rewriter.getI64Type();
    const mlir::Type elemTy = llvm::cast<mlir::MemRefType>(yMem.getType()).getElementType();

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, outRank);

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef tableRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                    static_cast<int32_t>(tableIdx)};
    const kernelspec::ShapeTableOperandRef idRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                 static_cast<int32_t>(idIdx)};
    const mlir::Value tableOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem,
                                                                        static_cast<size_t>(tableIdx));
    const mlir::Value idOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem,
                                                                     static_cast<size_t>(idIdx));

    // Compute index element address over outCoords[axis .. axis + idRank - 1].
    mlir::Value idAddr = idOff;
    for (size_t k = 0; k < idRank; ++k) {
      const mlir::Value idStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, idRef, static_cast<int32_t>(k));
      const mlir::Value cIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[axis + k]);
      idAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, idAddr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, idStr));
    }
    const mlir::Value rawId = rewriter.create<mlir::memref::LoadOp>(loc, idMem, mlir::ValueRange{idAddr});
    const mlir::Value axisExtI32 = DynamicLaunchHelper::loadExtentI32(
        rewriter, loc, shapeTableMem, layout, extRangeAttr, tableRef, static_cast<int32_t>(axis));
    const mlir::Value zeroI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(0));
    const mlir::Value oneI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(1));

    mlir::Value inRange;
    mlir::Value safeAxisIdx;
    mlir::Value idLoI32;
    mlir::Value idHiI32;
    if (idOp.type == DataType::INT64) {
      const mlir::Value zeroI64 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(0));
      const mlir::Value oneI64 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(1));
      const mlir::Value axisExtI64 = rewriter.create<mlir::arith::ExtSIOp>(loc, i64Ty, axisExtI32);
      const mlir::Value maxIdxI64 = rewriter.create<mlir::arith::SubIOp>(loc, axisExtI64, oneI64);
      const mlir::Value ge0 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, rawId, zeroI64);
      const mlir::Value ltExt =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, rawId, axisExtI64);
      inRange = rewriter.create<mlir::arith::AndIOp>(loc, ge0, ltExt);
      const mlir::Value clampLo = rewriter.create<mlir::arith::MaxSIOp>(loc, rawId, zeroI64);
      const mlir::Value clampBoth = rewriter.create<mlir::arith::MinSIOp>(loc, clampLo, maxIdxI64);
      const mlir::Value safeI32 = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, clampBoth);
      safeAxisIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, safeI32);
      idLoI32 = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, rawId);
      const mlir::Value shift32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(32));
      const mlir::Value shifted = rewriter.create<mlir::arith::ShRUIOp>(loc, rawId, shift32);
      idHiI32 = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, shifted);
    } else {
      const mlir::Value maxIdxI32 = rewriter.create<mlir::arith::SubIOp>(loc, axisExtI32, oneI32);
      const mlir::Value ge0 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, rawId, zeroI32);
      const mlir::Value ltExt =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, rawId, axisExtI32);
      inRange = rewriter.create<mlir::arith::AndIOp>(loc, ge0, ltExt);
      const mlir::Value clampLo = rewriter.create<mlir::arith::MaxSIOp>(loc, rawId, zeroI32);
      const mlir::Value clampBoth = rewriter.create<mlir::arith::MinSIOp>(loc, clampLo, maxIdxI32);
      safeAxisIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, clampBoth);
      idLoI32 = rawId;
      const mlir::Value shift31 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(31));
      idHiI32 = rewriter.create<mlir::arith::ShRSIOp>(loc, rawId, shift31);
    }

    // Compute gathered element address over prefix, gathered axis, and suffix.
    mlir::Value tableAddr = tableOff;
    for (size_t a = 0; a < axis; ++a) {
      const mlir::Value tStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, tableRef, static_cast<int32_t>(a));
      const mlir::Value cIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[a]);
      tableAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, tableAddr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, tStr));
    }
    {
      const mlir::Value axisStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, tableRef, static_cast<int32_t>(axis));
      tableAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, tableAddr, rewriter.create<mlir::arith::MulIOp>(loc, safeAxisIdx, axisStr));
    }
    for (size_t a = axis + 1; a < tableRank; ++a) {
      const mlir::Value tStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, tableRef, static_cast<int32_t>(a));
      const mlir::Value cIdx =
          rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[a + idRank - 1]);
      tableAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, tableAddr, rewriter.create<mlir::arith::MulIOp>(loc, cIdx, tStr));
    }

    mlir::Value outVal;
    if (r.clamp) {
      outVal = rewriter.create<mlir::memref::LoadOp>(loc, tableMem, mlir::ValueRange{tableAddr});
    } else {
      auto ifIn = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{elemTy}, inRange, /*withElseRegion=*/true);
      rewriter.setInsertionPointToStart(&ifIn.getThenRegion().front());
      const mlir::Value loaded = rewriter.create<mlir::memref::LoadOp>(loc, tableMem, mlir::ValueRange{tableAddr});
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{loaded});
      rewriter.setInsertionPointToStart(&ifIn.getElseRegion().front());
      if (r.statusCode != 0) {
        const mlir::Value w0 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
        const mlir::Value claimBit =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(KERNEL_STATUS_CLAIM_BIT));
        const mlir::Value okWord =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(KERNEL_STATUS_OK));
        const mlir::Value prev = rewriter.create<mlir::memref::AtomicRMWOp>(
            loc, i32Ty, mlir::arith::AtomicRMWKind::ori, claimBit, statusMem, mlir::ValueRange{w0});
        const mlir::Value won =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, prev, okWord);
        auto fillIf = rewriter.create<mlir::scf::IfOp>(loc, won, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&fillIf.getThenRegion().front());
        const mlir::Value payload[4] = {idLoI32, idHiI32, axisExtI32, zeroI32};
        for (int at = 0; at < 4; ++at) {
          rewriter.create<mlir::memref::StoreOp>(
              loc, payload[at], statusMem,
              mlir::ValueRange{rewriter.create<mlir::arith::ConstantIndexOp>(loc, at + 1)});
        }
        const mlir::Value codeWord =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(r.statusCode));
        rewriter.create<mlir::memref::AtomicRMWOp>(
            loc, i32Ty, mlir::arith::AtomicRMWKind::ori, codeWord, statusMem, mlir::ValueRange{w0});
        rewriter.setInsertionPointAfter(fillIf);
      }
      mlir::Value zeroVal;
      if (llvm::isa<mlir::FloatType>(elemTy)) {
        zeroVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, 0.0));
      } else {
        zeroVal = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getIntegerAttr(elemTy, 0));
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroVal});
      rewriter.setInsertionPointAfter(ifIn);
      outVal = ifIn.getResult(0);
    }
    rewriter.create<mlir::memref::StoreOp>(loc, outVal, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for last-axis `fused_layer_norm`,
/// `rms_norm`, and `skip_rms_norm` (`FLOAT32`/`HALF`, `FLOAT32` accumulator):
/// - Fast subgroup-32 register-cached path (`cols <= 1024`, unit inner stride):
///   1 global read of `x`, 5-step warp XOR shuffle + 1-barrier cross-warp
///   reduction per moment (2 barriers for `fused_layer_norm` vs 16; 1 barrier
///   for `rms_norm`/`skip_rms_norm`), S_126 HW-FP32 guarded hot arm.
/// - General shared-memory tree streaming fallback (`cols > 1024`, non-unit
///   stride, or narrow-subgroup GPUs such as Pi 4B V3D): exact 0-ULP for any
///   extent and stride from the same SHAPE_TABLE SPIR-V binary.
class VulkanDynamicNormToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicNormToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/3) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::NORM) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    int64_t planGridX = 0;
    int64_t blockSize = 0;
    if (!planVulkanDynamicNorm(d, stages, 0, d.slot.device, planGridX, blockSize)) {
      return mlir::failure();
    }
    const kernelspec::NormExpansion exp = d.row->normExpansion;
    const bool isLayerNorm = exp == kernelspec::NormExpansion::FUSED_LAYER_NORM;
    const bool isSkip = exp == kernelspec::NormExpansion::SKIP_RMS_NORM;
    const kernelspec::NormContract& c = d.norm;

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) return mlir::failure();

    const int xInputIdx = kernelspec::dispatchInputOf(d, c.dataSrc);
    const int outIdx = kernelspec::dispatchOutputOf(d, c.outSlot);
    const int skipInputIdx = isSkip ? kernelspec::dispatchInputOf(d, c.params[0].src) : -1;
    const bool hasGamma = isSkip ? true : !c.params.empty();
    const int gammaParamIdx = isSkip ? 1 : 0;
    const int gammaInputIdx =
        hasGamma ? kernelspec::dispatchInputOf(d, c.params[static_cast<size_t>(gammaParamIdx)].src) : -1;
    const bool hasPreBias = isSkip && c.params.size() == 3;
    const bool hasPostBias = isLayerNorm && c.params.size() == 2;
    const int biasInputIdx = hasPreBias
        ? kernelspec::dispatchInputOf(d, c.params[2].src)
        : (hasPostBias ? kernelspec::dispatchInputOf(d, c.params[1].src) : -1);
    const bool hasHidden = isSkip && c.hiddenSlot >= 0;
    const int hiddenOutIdx = hasHidden ? kernelspec::dispatchOutputOf(d, c.hiddenSlot) : -1;

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(xInputIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(numKernelInputs + static_cast<size_t>(outIdx)));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    const mlir::FloatType xElemTy = check1DFloat(xMem);
    const mlir::FloatType outElemTy = check1DFloat(outMem);
    if (!xElemTy || !outElemTy) return mlir::failure();

    mlir::Value gammaMem, skipMem, biasMem, hiddenOutMem;
    mlir::FloatType gammaElemTy, skipElemTy, biasElemTy, hiddenOutElemTy;
    if (hasGamma) {
      gammaMem = func.getArgument(static_cast<unsigned>(gammaInputIdx));
      gammaElemTy = check1DFloat(gammaMem);
      if (!gammaElemTy) return mlir::failure();
    }
    if (isSkip) {
      skipMem = func.getArgument(static_cast<unsigned>(skipInputIdx));
      skipElemTy = check1DFloat(skipMem);
      if (!skipElemTy) return mlir::failure();
    }
    if (hasPreBias || hasPostBias) {
      biasMem = func.getArgument(static_cast<unsigned>(biasInputIdx));
      biasElemTy = check1DFloat(biasMem);
      if (!biasElemTy) return mlir::failure();
    }
    if (hasHidden) {
      hiddenOutMem = func.getArgument(static_cast<unsigned>(numKernelInputs + static_cast<size_t>(hiddenOutIdx)));
      hiddenOutElemTy = check1DFloat(hiddenOutMem);
      if (!hiddenOutElemTy) return mlir::failure();
    }

    const int rank = static_cast<int>(d.slot.inputs[static_cast<size_t>(xInputIdx)].shape.size());
    const int gammaRank =
        hasGamma ? static_cast<int>(d.slot.inputs[static_cast<size_t>(gammaInputIdx)].shape.size()) : 0;
    const int biasRank =
        (hasPreBias || hasPostBias) ? static_cast<int>(d.slot.inputs[static_cast<size_t>(biasInputIdx)].shape.size())
                                    : 0;
    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::Type idxTy = rewriter.getIndexType();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::FloatType f32Ty = rewriter.getF32Type();

    auto idxConst = [&](int64_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantIndexOp>(loc, v);
    };
    auto i32Const = [&](int32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
    };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(v)));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto divIdx = [&](mlir::Value a, int64_t b) -> mlir::Value {
      return rewriter.create<mlir::arith::DivUIOp>(loc, a, idxConst(b));
    };
    auto remIdx = [&](mlir::Value a, int64_t b) -> mlir::Value {
      return rewriter.create<mlir::arith::RemUIOp>(loc, a, idxConst(b));
    };
    auto widen = [&](mlir::Value v, mlir::FloatType srcTy) -> mlir::Value {
      return srcTy == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, f32Ty);
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType dstTy) -> mlir::Value {
      return dstTy == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, dstTy);
    };
    auto addOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      auto addOp = rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b);
      return fast ? tagSubnormalFree(rewriter, addOp, true) : mlir::Value(addOp);
    };
    auto subOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      auto subOp = rewriter.create<mlir::arith::SubFOp>(exactLoc, a, b);
      return fast ? tagSubnormalFree(rewriter, subOp, true) : mlir::Value(subOp);
    };
    auto mulOpt = [&](mlir::Value a, mlir::Value b, bool fast) -> mlir::Value {
      auto mulOp = rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b);
      return fast ? tagSubnormalFree(rewriter, mulOp, true) : mlir::Value(mulOp);
    };
    auto divExact = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::DivFOp>(exactLoc, a, b);
    };
    auto emitRoundedSqrtF32 = [&](mlir::Value x) -> mlir::Value {
      const double bound = std::ldexp(1.0, 60);
      const double lift = std::ldexp(1.0, 64);
      const double liftRoot = std::ldexp(1.0, -32);
      const mlir::Value posInf = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getFloatAttr(f32Ty, llvm::APFloat::getInf(f32Ty.getFloatSemantics(), false)));
      const mlir::Value zeroVal = f32Const(0.0);
      const mlir::Value oneVal = f32Const(1.0);
      const mlir::Value gtZero = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, zeroVal);
      const mlir::Value ltInf = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, posInf);
      const mlir::Value general = rewriter.create<mlir::arith::AndIOp>(exactLoc, gtZero, ltInf);
      const mlir::Value small = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OLT, x, f32Const(1.0 / bound));
      const mlir::Value large = rewriter.create<mlir::arith::CmpFOp>(exactLoc, mlir::arith::CmpFPredicate::OGT, x, f32Const(bound));
      const mlir::Value scale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(lift),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0 / lift), oneVal));
      const mlir::Value unscale = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, small, f32Const(liftRoot),
          rewriter.create<mlir::arith::SelectOp>(exactLoc, large, f32Const(1.0 / liftRoot), oneVal));
      const mlir::Value m = mulOpt(x, scale, /*fast=*/false);
      const mlir::Value s0 = rewriter.create<mlir::math::SqrtOp>(exactLoc, m);
      const mlir::Value negS0 = rewriter.create<mlir::arith::NegFOp>(exactLoc, s0);
      const mlir::Value rem = rewriter.create<mlir::math::FmaOp>(exactLoc, negS0, s0, m);
      const mlir::Value s1 = addOpt(s0, divExact(rem, mulOpt(s0, f32Const(2.0), /*fast=*/false)), /*fast=*/false);
      const double phi = std::ldexp(1.0, -24) * (1.0 + std::ldexp(1.0, -23));
      const mlir::Value step = mulOpt(s1, f32Const(phi), /*fast=*/false);
      const mlir::Value up = addOpt(s1, step, /*fast=*/false);
      const mlir::Value down = subOpt(s1, step, /*fast=*/false);
      const mlir::Value negM = rewriter.create<mlir::arith::NegFOp>(exactLoc, m);
      const mlir::Value goUp = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OLT,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, up, negM), zeroVal);
      const mlir::Value goDown = rewriter.create<mlir::arith::CmpFOp>(
          exactLoc, mlir::arith::CmpFPredicate::OGE,
          rewriter.create<mlir::math::FmaOp>(exactLoc, s1, down, negM), zeroVal);
      const mlir::Value rooted = rewriter.create<mlir::arith::SelectOp>(
          exactLoc, goUp, up, rewriter.create<mlir::arith::SelectOp>(exactLoc, goDown, down, s1));
      const mlir::Value fallback = rewriter.create<mlir::math::SqrtOp>(exactLoc, x);
      return rewriter.create<mlir::arith::SelectOp>(exactLoc, general, mulOpt(rooted, unscale, /*fast=*/false), fallback);
    };

    const mlir::Value c0 = idxConst(0);
    const mlir::Value c1 = idxConst(1);
    const mlir::Value zeroI32 = i32Const(0);
    const mlir::Value zeroF = f32Const(0.0);
    const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);

    const mlir::Value rawGrid = rewriter.create<mlir::memref::LoadOp>(
        loc, offsetsMem, mlir::ValueRange{kernelspec::spirvIdxConst(rewriter, loc, 0)});
    const mlir::Value launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
    mlir::gpu::LaunchOp launch = kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value sScratch = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, blockSize);
    const mlir::Value tid = launch.getThreadIds().x;

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                static_cast<int32_t>(xInputIdx)};
    const kernelspec::ShapeTableOperandRef outRef{kernelspec::ShapeTableOperandKind::OUTPUT,
                                                  static_cast<int32_t>(outIdx)};
    const kernelspec::ShapeTableOperandRef skipRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                   static_cast<int32_t>(skipInputIdx)};
    const kernelspec::ShapeTableOperandRef hiddenRef{kernelspec::ShapeTableOperandKind::OUTPUT,
                                                     static_cast<int32_t>(hiddenOutIdx)};
    const kernelspec::ShapeTableOperandRef gammaRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                    static_cast<int32_t>(gammaInputIdx)};
    const kernelspec::ShapeTableOperandRef biasRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                   static_cast<int32_t>(biasInputIdx)};

    llvm::SmallVector<mlir::Value, 6> xExtI32(static_cast<size_t>(rank));
    llvm::SmallVector<mlir::Value, 6> xStrIdx(static_cast<size_t>(rank));
    llvm::SmallVector<mlir::Value, 6> outStrIdx(static_cast<size_t>(rank));
    llvm::SmallVector<mlir::Value, 6> skipStrIdx(static_cast<size_t>(rank));
    llvm::SmallVector<mlir::Value, 6> hiddenStrIdx(static_cast<size_t>(rank));
    for (int a = 0; a < rank; ++a) {
      xExtI32[static_cast<size_t>(a)] = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef, a);
      xStrIdx[static_cast<size_t>(a)] = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, xRef, a);
      outStrIdx[static_cast<size_t>(a)] = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, outRef, a);
      if (isSkip) {
        skipStrIdx[static_cast<size_t>(a)] =
            DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, skipRef, a);
      }
      if (hasHidden) {
        hiddenStrIdx[static_cast<size_t>(a)] =
            DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, hiddenRef, a);
      }
    }
    mlir::Value rowsI32 = i32Const(1);
    for (int a = 0; a < rank - 1; ++a) {
      rowsI32 = rewriter.create<mlir::arith::MulIOp>(loc, rowsI32, xExtI32[static_cast<size_t>(a)]);
    }
    const mlir::Value rowsIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rowsI32);
    const mlir::Value colsI32 = xExtI32[static_cast<size_t>(rank - 1)];
    const mlir::Value colsIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, colsI32);
    const mlir::Value colsF32 = rewriter.create<mlir::arith::SIToFPOp>(loc, f32Ty, colsI32);
    const mlir::Value gammaStrIdx = hasGamma
        ? DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, gammaRef, gammaRank - 1)
        : mlir::Value();
    const mlir::Value biasStrIdx = (hasPreBias || hasPostBias)
        ? DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, biasRef, biasRank - 1)
        : mlir::Value();

    const mlir::Value xOff =
        kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<size_t>(xInputIdx));
    const mlir::Value outOff = kernelspec::spirvArgumentElementOffset(
        rewriter, loc, offsetsMem, numKernelInputs + static_cast<size_t>(outIdx));
    const mlir::Value gammaOff = hasGamma
        ? kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<size_t>(gammaInputIdx))
        : mlir::Value();
    const mlir::Value skipOff = isSkip
        ? kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<size_t>(skipInputIdx))
        : mlir::Value();
    const mlir::Value biasOff = (hasPreBias || hasPostBias)
        ? kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, static_cast<size_t>(biasInputIdx))
        : mlir::Value();
    const mlir::Value hiddenOff = hasHidden
        ? kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem,
                                                 numKernelInputs + static_cast<size_t>(hiddenOutIdx))
        : mlir::Value();

    const double epsVal = c.scalars[0];
    const bool epsSafe = std::isfinite(epsVal) && epsVal >= std::ldexp(1.0, -50);
    const bool hasFp64 = d.slot.device.fp64 && d.slot.device.int64;
    const bool hasSubgroup32 = d.slot.device.subgroups && d.slot.device.subgroupSize == 32 && blockSize == 256;
    const bool needDynamicXSafe = (xElemTy == f32Ty) || isSkip;

    auto emitDivByCols = [&](mlir::Value sumVal) -> mlir::Value {
      if (hasFp64) {
        const mlir::FloatType f64Ty = rewriter.getF64Type();
        const mlir::Value sum64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, sumVal);
        const mlir::Value cols64 = rewriter.create<mlir::arith::SIToFPOp>(exactLoc, f64Ty, colsI32);
        return rewriter.create<mlir::arith::TruncFOp>(
            exactLoc, f32Ty, rewriter.create<mlir::arith::DivFOp>(exactLoc, sum64, cols64));
      }
      return divExact(sumVal, colsF32);
    };
    auto emitInvStdFromSum = [&](mlir::Value sumSqVal) -> mlir::Value {
      const mlir::Value meanSq = emitDivByCols(sumSqVal);
      mlir::Value variance;
      const mlir::Value epsF = f32Const(epsVal);
      if (epsSafe) {
        const mlir::Value mSafe = emitIsSafeF32(rewriter, loc, meanSq, 76u);
        auto ifV = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, mSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifV.thenBlock());
          rewriter.create<mlir::scf::YieldOp>(loc, addOpt(meanSq, epsF, /*fast=*/true));
          rewriter.setInsertionPointToStart(ifV.elseBlock());
          rewriter.create<mlir::scf::YieldOp>(loc, addOpt(meanSq, epsF, /*fast=*/false));
        }
        variance = ifV.getResult(0);
      } else {
        variance = addOpt(meanSq, epsF, /*fast=*/false);
      }
      if (hasFp64) {
        const mlir::FloatType f64Ty = rewriter.getF64Type();
        const mlir::Value one64 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f64Ty, 1.0));
        const mlir::Value var64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, variance);
        const mlir::Value root32 =
            rewriter.create<mlir::arith::TruncFOp>(exactLoc, f32Ty, rewriter.create<mlir::math::SqrtOp>(exactLoc, var64));
        const mlir::Value root64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, root32);
        return rewriter.create<mlir::arith::TruncFOp>(
            exactLoc, f32Ty, rewriter.create<mlir::arith::DivFOp>(exactLoc, one64, root64));
      }
      return divExact(f32Const(1.0), emitRoundedSqrtF32(variance));
    };

    auto rowLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowsIdx, launch.getGridSize().x);
    rewriter.setInsertionPointToStart(rowLoop.getBody());
    {
      mlir::Value xRowBase = xOff;
      mlir::Value outRowBase = outOff;
      mlir::Value skipRowBase = skipOff;
      mlir::Value hiddenRowBase = hiddenOff;
      if (rank > 1) {
        mlir::Value rem = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, rowLoop.getInductionVar());
        for (int a = rank - 2; a >= 0; --a) {
          const mlir::Value dimI32 = xExtI32[static_cast<size_t>(a)];
          const mlir::Value coordI32 = rewriter.create<mlir::arith::RemUIOp>(loc, rem, dimI32);
          rem = rewriter.create<mlir::arith::DivUIOp>(loc, rem, dimI32);
          const mlir::Value coordIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, coordI32);
          xRowBase = addIdx(xRowBase, mulIdx(coordIdx, xStrIdx[static_cast<size_t>(a)]));
          outRowBase = addIdx(outRowBase, mulIdx(coordIdx, outStrIdx[static_cast<size_t>(a)]));
          if (isSkip) skipRowBase = addIdx(skipRowBase, mulIdx(coordIdx, skipStrIdx[static_cast<size_t>(a)]));
          if (hasHidden) hiddenRowBase = addIdx(hiddenRowBase, mulIdx(coordIdx, hiddenStrIdx[static_cast<size_t>(a)]));
        }
      }

      const mlir::Value xLastStr = xStrIdx[static_cast<size_t>(rank - 1)];
      const mlir::Value outLastStr = outStrIdx[static_cast<size_t>(rank - 1)];
      const mlir::Value skipLastStr = isSkip ? skipStrIdx[static_cast<size_t>(rank - 1)] : mlir::Value();
      const mlir::Value hiddenLastStr = hasHidden ? hiddenStrIdx[static_cast<size_t>(rank - 1)] : mlir::Value();

      auto emitLoadElem = [&](mlir::Value colIdx, bool unitStride, bool writeHidden) -> mlir::Value {
        const mlir::Value xAddr = unitStride ? addIdx(xRowBase, colIdx) : addIdx(xRowBase, mulIdx(colIdx, xLastStr));
        const mlir::Value xv = widen(rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr}), xElemTy);
        if (!isSkip) return xv;
        const mlir::Value sAddr =
            unitStride ? addIdx(skipRowBase, colIdx) : addIdx(skipRowBase, mulIdx(colIdx, skipLastStr));
        const mlir::Value sv =
            widen(rewriter.create<mlir::memref::LoadOp>(loc, skipMem, mlir::ValueRange{sAddr}), skipElemTy);
        mlir::Value bv;
        if (hasPreBias) {
          const mlir::Value bAddr = addIdx(biasOff, mulIdx(colIdx, biasStrIdx));
          bv = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr}), biasElemTy);
        }
        mlir::Value safe = rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, xv, 76u), emitIsSafeF32(rewriter, loc, sv, 76u));
        if (hasPreBias) {
          safe = rewriter.create<mlir::arith::AndIOp>(loc, safe, emitIsSafeF32(rewriter, loc, bv, 76u));
        }
        auto ifAdd = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, safe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifAdd.thenBlock());
          mlir::Value r = addOpt(xv, sv, /*fast=*/true);
          if (hasPreBias) r = addOpt(r, bv, /*fast=*/true);
          rewriter.create<mlir::scf::YieldOp>(loc, r);
          rewriter.setInsertionPointToStart(ifAdd.elseBlock());
          mlir::Value rSlow = addOpt(xv, sv, /*fast=*/false);
          if (hasPreBias) rSlow = addOpt(rSlow, bv, /*fast=*/false);
          rewriter.create<mlir::scf::YieldOp>(loc, rSlow);
        }
        const mlir::Value res = ifAdd.getResult(0);
        if (hasHidden && writeHidden) {
          const mlir::Value hAddr =
              unitStride ? addIdx(hiddenRowBase, colIdx) : addIdx(hiddenRowBase, mulIdx(colIdx, hiddenLastStr));
          rewriter.create<mlir::memref::StoreOp>(loc, narrow(res, hiddenOutElemTy), hiddenOutMem, mlir::ValueRange{hAddr});
        }
        return res;
      };

      auto emitStoreNormalized = [&](mlir::Value colIdx, mlir::Value val, mlir::Value invScale,
                                     mlir::Value invSafe, bool unitStride) {
        mlir::Value gVal, bVal;
        mlir::Value elemSafe =
            rewriter.create<mlir::arith::AndIOp>(loc, invSafe, emitIsSafeF32(rewriter, loc, val, 92u));
        if (hasGamma) {
          const mlir::Value gAddr = addIdx(gammaOff, mulIdx(colIdx, gammaStrIdx));
          gVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, gammaMem, mlir::ValueRange{gAddr}), gammaElemTy);
          if (gammaElemTy == f32Ty) {
            elemSafe = rewriter.create<mlir::arith::AndIOp>(loc, elemSafe, emitIsSafeF32(rewriter, loc, gVal, 92u));
          }
        }
        if (hasPostBias) {
          const mlir::Value bAddr = addIdx(biasOff, mulIdx(colIdx, biasStrIdx));
          bVal = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{bAddr}), biasElemTy);
          if (biasElemTy == f32Ty) {
            elemSafe = rewriter.create<mlir::arith::AndIOp>(loc, elemSafe, emitIsSafeF32(rewriter, loc, bVal, 92u));
          }
        }
        auto ifN = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, elemSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifN.thenBlock());
          mlir::Value n = mulOpt(val, invScale, /*fast=*/true);
          if (hasGamma) n = mulOpt(n, gVal, /*fast=*/true);
          if (hasPostBias) n = addOpt(n, bVal, /*fast=*/true);
          rewriter.create<mlir::scf::YieldOp>(loc, n);
          rewriter.setInsertionPointToStart(ifN.elseBlock());
          mlir::Value nSlow = mulOpt(val, invScale, /*fast=*/false);
          if (hasGamma) nSlow = mulOpt(nSlow, gVal, /*fast=*/false);
          if (hasPostBias) nSlow = addOpt(nSlow, bVal, /*fast=*/false);
          rewriter.create<mlir::scf::YieldOp>(loc, nSlow);
        }
        const mlir::Value outAddr =
            unitStride ? addIdx(outRowBase, colIdx) : addIdx(outRowBase, mulIdx(colIdx, outLastStr));
        rewriter.create<mlir::memref::StoreOp>(loc, narrow(ifN.getResult(0), outElemTy), outMem, mlir::ValueRange{outAddr});
      };

      // Exact two-level RowBlockFold (group=32) workgroup sum across blockSize threads:
      // uses subgroup shuffle when available (32-lane warp XOR 16..1 + cross-warp XOR 4..1,
      // 1 barrier), or exact 32-lane group shared-memory tree + cross-group tree on narrow
      // subgroup GPUs (e.g. Pi 4B V3D). Matches nativeNormOrder bit-for-bit on any stride/cols.
      const mlir::Value w32 = hasSubgroup32 ? i32Const(32) : mlir::Value();
      const mlir::Value laneId = remIdx(tid, 32);
      const mlir::Value warpId = divIdx(tid, 32);
      const mlir::Value isLane0 =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, laneId, c0);
      const mlir::Value lt8 =
          hasSubgroup32 ? rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, laneId, idxConst(8))
                        : mlir::Value();

      auto emitSubgroupWorkgroupSum = [&](mlir::Value localVal, mlir::Value localSafe,
                                          int64_t scratchBase) -> mlir::Value {
        const mlir::Value valSafe = rewriter.create<mlir::arith::AndIOp>(
            loc, localSafe, emitIsSafeF32(rewriter, loc, localVal, 76u));
        mlir::Value wsI = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, valSafe);
        for (int32_t s : {16, 8, 4, 2, 1}) {
          const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
              loc, wsI, i32Const(s), w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
          wsI = rewriter.create<mlir::arith::AndIOp>(loc, wsI, peer);
        }
        const mlir::Value warpSafe =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, wsI, zeroI32);
        auto ifWs = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, warpSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          for (int arm = 0; arm < 2; ++arm) {
            rewriter.setInsertionPointToStart(arm == 0 ? ifWs.thenBlock() : ifWs.elseBlock());
            mlir::Value ws = localVal;
            for (int32_t s : {16, 8, 4, 2, 1}) {
              const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
                  loc, ws, i32Const(s), w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
              ws = addOpt(ws, peer, arm == 0);
            }
            rewriter.create<mlir::scf::YieldOp>(loc, ws);
          }
        }
        const mlir::Value warpSum = ifWs.getResult(0);
        const mlir::Value stIdx = scratchBase == 0 ? warpId : addIdx(warpId, idxConst(scratchBase));
        auto ifL0 = rewriter.create<mlir::scf::IfOp>(loc, isLane0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(ifL0.thenBlock());
        rewriter.create<mlir::memref::StoreOp>(loc, warpSum, sScratch, mlir::ValueRange{stIdx});
        rewriter.setInsertionPointAfter(ifL0);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value ldIdx = scratchBase == 0 ? laneId : addIdx(laneId, idxConst(scratchBase));
        auto ifLt8 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, lt8, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(ifLt8.thenBlock());
          rewriter.create<mlir::scf::YieldOp>(
              loc, mlir::Value(rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{ldIdx})));
          rewriter.setInsertionPointToStart(ifLt8.elseBlock());
          rewriter.create<mlir::scf::YieldOp>(loc, zeroF);
        }
        mlir::Value total = ifLt8.getResult(0);
        mlir::Value swI = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, emitIsSafeF32(rewriter, loc, total, 76u));
        for (int32_t s : {4, 2, 1}) {
          const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
              loc, swI, i32Const(s), w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
          swI = rewriter.create<mlir::arith::AndIOp>(loc, swI, peer);
        }
        const mlir::Value swSafe =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, swI, zeroI32);
        auto ifSw = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, swSafe, /*withElseRegion=*/true);
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          for (int arm = 0; arm < 2; ++arm) {
            rewriter.setInsertionPointToStart(arm == 0 ? ifSw.thenBlock() : ifSw.elseBlock());
            mlir::Value acc = total;
            for (int32_t s : {4, 2, 1}) {
              const mlir::Value peer = rewriter.create<mlir::gpu::ShuffleOp>(
                  loc, acc, i32Const(s), w32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
              acc = addOpt(acc, peer, arm == 0);
            }
            rewriter.create<mlir::scf::YieldOp>(loc, acc);
          }
        }
        return rewriter.create<mlir::gpu::ShuffleOp>(
            loc, ifSw.getResult(0), zeroI32, w32, mlir::gpu::ShuffleMode::IDX).getShuffleResult();
      };

      auto emitTreeSum = [&](mlir::Value localSum, int64_t scratchBase = 0) -> mlir::Value {
        if (hasSubgroup32) {
          return emitSubgroupWorkgroupSum(localSum, trueI1, scratchBase);
        }
        rewriter.create<mlir::memref::StoreOp>(loc, localSum, sScratch, mlir::ValueRange{tid});
        rewriter.create<mlir::gpu::BarrierOp>(loc);
        // Level 1: exact 32-lane group tree (step = 16, 8, 4, 2, 1 within each 32-lane chunk).
        const int64_t groupSize = blockSize >= 32 ? 32 : blockSize;
        for (int64_t step = groupSize / 2; step >= 1; step /= 2) {
          const mlir::Value stepIdx = idxConst(step);
          const mlir::Value active =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, laneId, stepIdx);
          auto ifA = rewriter.create<mlir::scf::IfOp>(loc, active, /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(ifA.thenBlock());
          const mlir::Value a = rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{tid});
          const mlir::Value b =
              rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{addIdx(tid, stepIdx)});
          const mlir::Value pairSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, a, 76u), emitIsSafeF32(rewriter, loc, b, 76u));
          auto ifS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, pairSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifS.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(a, b, /*fast=*/true));
            rewriter.setInsertionPointToStart(ifS.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(a, b, /*fast=*/false));
          }
          rewriter.create<mlir::memref::StoreOp>(loc, ifS.getResult(0), sScratch, mlir::ValueRange{tid});
          rewriter.setInsertionPointAfter(ifA);
          rewriter.create<mlir::gpu::BarrierOp>(loc);
        }
        // Level 2: exact cross-group tree across blockSize / 32 groups.
        const int64_t numGroups = blockSize / groupSize;
        if (numGroups > 1) {
          mlir::Value groupVal;
          {
            auto ifL0 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, isLane0, /*withElseRegion=*/true);
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifL0.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(
                loc, mlir::Value(rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{tid})));
            rewriter.setInsertionPointToStart(ifL0.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, zeroF);
            groupVal = ifL0.getResult(0);
          }
          rewriter.create<mlir::gpu::BarrierOp>(loc);
          auto ifSt = rewriter.create<mlir::scf::IfOp>(loc, isLane0, /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(ifSt.thenBlock());
          rewriter.create<mlir::memref::StoreOp>(loc, groupVal, sScratch, mlir::ValueRange{warpId});
          rewriter.setInsertionPointAfter(ifSt);
          rewriter.create<mlir::gpu::BarrierOp>(loc);
          for (int64_t step = numGroups / 2; step >= 1; step /= 2) {
            const mlir::Value stepIdx = idxConst(step);
            const mlir::Value active =
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tid, stepIdx);
            auto ifA = rewriter.create<mlir::scf::IfOp>(loc, active, /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(ifA.thenBlock());
            const mlir::Value a = rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{tid});
            const mlir::Value b =
                rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{addIdx(tid, stepIdx)});
            const mlir::Value pairSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, emitIsSafeF32(rewriter, loc, a, 76u), emitIsSafeF32(rewriter, loc, b, 76u));
            auto ifS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, pairSafe, /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard g(rewriter);
              rewriter.setInsertionPointToStart(ifS.thenBlock());
              rewriter.create<mlir::scf::YieldOp>(loc, addOpt(a, b, /*fast=*/true));
              rewriter.setInsertionPointToStart(ifS.elseBlock());
              rewriter.create<mlir::scf::YieldOp>(loc, addOpt(a, b, /*fast=*/false));
            }
            rewriter.create<mlir::memref::StoreOp>(loc, ifS.getResult(0), sScratch, mlir::ValueRange{tid});
            rewriter.setInsertionPointAfter(ifA);
            rewriter.create<mlir::gpu::BarrierOp>(loc);
          }
        }
        return rewriter.create<mlir::memref::LoadOp>(loc, sScratch, mlir::ValueRange{c0});
      };

      auto emitStreamingGeneral = [&]() {
        const mlir::Value cBlock = idxConst(blockSize);
        if (isLayerNorm) {
          auto sumLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, colsIdx, cBlock, mlir::ValueRange{zeroF});
          rewriter.setInsertionPointToStart(sumLoop.getBody());
          const mlir::Value xv = emitLoadElem(sumLoop.getInductionVar(), /*unitStride=*/false, /*writeHidden=*/false);
          const mlir::Value acc = sumLoop.getRegionIterArg(0);
          const mlir::Value sSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, acc, 76u), emitIsSafeF32(rewriter, loc, xv, 76u));
          auto ifS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, sSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifS.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(acc, xv, /*fast=*/true));
            rewriter.setInsertionPointToStart(ifS.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(acc, xv, /*fast=*/false));
          }
          rewriter.create<mlir::scf::YieldOp>(loc, ifS.getResult(0));
          rewriter.setInsertionPointAfter(sumLoop);
          const mlir::Value mean = emitDivByCols(emitTreeSum(sumLoop.getResult(0)));
          const mlir::Value meanSafe = emitIsSafeF32(rewriter, loc, mean, 76u);

          auto varLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, colsIdx, cBlock, mlir::ValueRange{zeroF});
          rewriter.setInsertionPointToStart(varLoop.getBody());
          const mlir::Value xv2 = emitLoadElem(varLoop.getInductionVar(), /*unitStride=*/false, /*writeHidden=*/false);
          const mlir::Value devSafe0 = rewriter.create<mlir::arith::AndIOp>(
              loc, meanSafe, emitIsSafeF32(rewriter, loc, xv2, 76u));
          auto ifDev = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, devSafe0, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifDev.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xv2, mean, /*fast=*/true));
            rewriter.setInsertionPointToStart(ifDev.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xv2, mean, /*fast=*/false));
          }
          const mlir::Value dev = ifDev.getResult(0);
          const mlir::Value accV = varLoop.getRegionIterArg(0);
          const mlir::Value vSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, accV, 76u), emitIsSafeF32(rewriter, loc, dev, 76u));
          auto ifV = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, vSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifV.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(accV, mulOpt(dev, dev, true), true));
            rewriter.setInsertionPointToStart(ifV.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(accV, mulOpt(dev, dev, false), false));
          }
          rewriter.create<mlir::scf::YieldOp>(loc, ifV.getResult(0));
          rewriter.setInsertionPointAfter(varLoop);

          const mlir::Value invStd = emitInvStdFromSum(emitTreeSum(varLoop.getResult(0), /*scratchBase=*/8));
          const mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invStd, 92u);

          auto outLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, colsIdx, cBlock);
          rewriter.setInsertionPointToStart(outLoop.getBody());
          const mlir::Value cIdx = outLoop.getInductionVar();
          const mlir::Value xv3 = emitLoadElem(cIdx, /*unitStride=*/false, /*writeHidden=*/false);
          const mlir::Value dSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, meanSafe, emitIsSafeF32(rewriter, loc, xv3, 76u));
          auto ifD = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, dSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifD.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xv3, mean, /*fast=*/true));
            rewriter.setInsertionPointToStart(ifD.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xv3, mean, /*fast=*/false));
          }
          emitStoreNormalized(cIdx, ifD.getResult(0), invStd, invSafe, /*unitStride=*/false);
          rewriter.setInsertionPointAfter(outLoop);
        } else {
          auto sqLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, colsIdx, cBlock, mlir::ValueRange{zeroF});
          rewriter.setInsertionPointToStart(sqLoop.getBody());
          const mlir::Value xv = emitLoadElem(sqLoop.getInductionVar(), /*unitStride=*/false, /*writeHidden=*/true);
          const mlir::Value acc = sqLoop.getRegionIterArg(0);
          const mlir::Value sSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, acc, 76u), emitIsSafeF32(rewriter, loc, xv, 76u));
          auto ifS = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, sSafe, /*withElseRegion=*/true);
          {
            mlir::OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPointToStart(ifS.thenBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(acc, mulOpt(xv, xv, true), true));
            rewriter.setInsertionPointToStart(ifS.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, addOpt(acc, mulOpt(xv, xv, false), false));
          }
          rewriter.create<mlir::scf::YieldOp>(loc, ifS.getResult(0));
          rewriter.setInsertionPointAfter(sqLoop);

          const mlir::Value invRms = emitInvStdFromSum(emitTreeSum(sqLoop.getResult(0)));
          const mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invRms, 92u);

          auto outLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, colsIdx, cBlock);
          rewriter.setInsertionPointToStart(outLoop.getBody());
          const mlir::Value cIdx = outLoop.getInductionVar();
          const mlir::Value xv2 = emitLoadElem(cIdx, /*unitStride=*/false, /*writeHidden=*/false);
          emitStoreNormalized(cIdx, xv2, invRms, invSafe, /*unitStride=*/false);
          rewriter.setInsertionPointAfter(outLoop);
        }
        rewriter.create<mlir::gpu::BarrierOp>(loc);
      };

      if (hasSubgroup32) {
        mlir::Value canFast = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sle, colsI32, i32Const(1024)),
            rewriter.create<mlir::arith::AndIOp>(
                loc,
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, xLastStr, c1),
                rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, outLastStr, c1)));
        if (isSkip) {
          canFast = rewriter.create<mlir::arith::AndIOp>(
              loc, canFast, rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, skipLastStr, c1));
        }
        if (hasHidden) {
          canFast = rewriter.create<mlir::arith::AndIOp>(
              loc, canFast,
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, hiddenLastStr, c1));
        }

        auto fastIf = rewriter.create<mlir::scf::IfOp>(loc, canFast, /*withElseRegion=*/true);
        rewriter.setInsertionPointToStart(fastIf.thenBlock());
        {
          mlir::Value xRegs[4];
          mlir::Value inB[4];
          mlir::Value myXSafe = trueI1;
          for (int64_t k = 0; k < 4; ++k) {
            const mlir::Value cIdx = k == 0 ? tid : addIdx(tid, idxConst(k * 256));
            inB[k] = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, cIdx, colsIdx);
            auto ifIn = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, inB[k], /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard g(rewriter);
              rewriter.setInsertionPointToStart(ifIn.thenBlock());
              rewriter.create<mlir::scf::YieldOp>(loc, emitLoadElem(cIdx, /*unitStride=*/true, /*writeHidden=*/true));
              rewriter.setInsertionPointToStart(ifIn.elseBlock());
              rewriter.create<mlir::scf::YieldOp>(loc, zeroF);
            }
            xRegs[k] = ifIn.getResult(0);
            if (needDynamicXSafe) {
              myXSafe = rewriter.create<mlir::arith::AndIOp>(loc, myXSafe, emitIsSafeF32(rewriter, loc, xRegs[k], 76u));
            }
          }

          if (isLayerNorm) {
            auto ifSum = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, myXSafe, /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard g(rewriter);
              for (int arm = 0; arm < 2; ++arm) {
                rewriter.setInsertionPointToStart(arm == 0 ? ifSum.thenBlock() : ifSum.elseBlock());
                mlir::Value s = zeroF;
                for (int64_t k = 0; k < 4; ++k) {
                  const mlir::Value next = addOpt(s, xRegs[k], arm == 0);
                  s = rewriter.create<mlir::arith::SelectOp>(loc, inB[k], next, s);
                }
                rewriter.create<mlir::scf::YieldOp>(loc, s);
              }
            }
            const mlir::Value totalX = emitSubgroupWorkgroupSum(ifSum.getResult(0), myXSafe, /*scratchBase=*/0);
            const mlir::Value mean = emitDivByCols(totalX);
            const mlir::Value meanSafe = emitIsSafeF32(rewriter, loc, mean, 76u);

            mlir::Value devRegs[4];
            mlir::Value myDevSafe = trueI1;
            const mlir::Value subSafe = rewriter.create<mlir::arith::AndIOp>(loc, myXSafe, meanSafe);
            for (int64_t k = 0; k < 4; ++k) {
              auto ifD = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, subSafe, /*withElseRegion=*/true);
              {
                mlir::OpBuilder::InsertionGuard g(rewriter);
                rewriter.setInsertionPointToStart(ifD.thenBlock());
                rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xRegs[k], mean, /*fast=*/true));
                rewriter.setInsertionPointToStart(ifD.elseBlock());
                rewriter.create<mlir::scf::YieldOp>(loc, subOpt(xRegs[k], mean, /*fast=*/false));
              }
              devRegs[k] = rewriter.create<mlir::arith::SelectOp>(loc, inB[k], ifD.getResult(0), zeroF);
              myDevSafe =
                  rewriter.create<mlir::arith::AndIOp>(loc, myDevSafe, emitIsSafeF32(rewriter, loc, devRegs[k], 76u));
            }
            auto ifSq = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, myDevSafe, /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard g(rewriter);
              for (int arm = 0; arm < 2; ++arm) {
                rewriter.setInsertionPointToStart(arm == 0 ? ifSq.thenBlock() : ifSq.elseBlock());
                mlir::Value s = zeroF;
                for (int64_t k = 0; k < 4; ++k) {
                  const mlir::Value dk = mulOpt(devRegs[k], devRegs[k], arm == 0);
                  const mlir::Value next = addOpt(s, dk, arm == 0);
                  s = rewriter.create<mlir::arith::SelectOp>(loc, inB[k], next, s);
                }
                rewriter.create<mlir::scf::YieldOp>(loc, s);
              }
            }
            // Pass 2 uses sScratch[8..15] so Pass 1's sScratch[0..7] reads never race.
            const mlir::Value varSum = emitSubgroupWorkgroupSum(ifSq.getResult(0), myDevSafe, /*scratchBase=*/8);
            const mlir::Value invStd = emitInvStdFromSum(varSum);
            const mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invStd, 92u);

            for (int64_t k = 0; k < 4; ++k) {
              const mlir::Value cIdx = k == 0 ? tid : addIdx(tid, idxConst(k * 256));
              auto ifOut = rewriter.create<mlir::scf::IfOp>(loc, inB[k], /*withElseRegion=*/false);
              rewriter.setInsertionPointToStart(ifOut.thenBlock());
              emitStoreNormalized(cIdx, devRegs[k], invStd, invSafe, /*unitStride=*/true);
              rewriter.setInsertionPointAfter(ifOut);
            }
          } else {
            auto ifSq = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, myXSafe, /*withElseRegion=*/true);
            {
              mlir::OpBuilder::InsertionGuard g(rewriter);
              for (int arm = 0; arm < 2; ++arm) {
                rewriter.setInsertionPointToStart(arm == 0 ? ifSq.thenBlock() : ifSq.elseBlock());
                mlir::Value s = zeroF;
                for (int64_t k = 0; k < 4; ++k) {
                  const mlir::Value sk = mulOpt(xRegs[k], xRegs[k], arm == 0);
                  const mlir::Value next = addOpt(s, sk, arm == 0);
                  s = rewriter.create<mlir::arith::SelectOp>(loc, inB[k], next, s);
                }
                rewriter.create<mlir::scf::YieldOp>(loc, s);
              }
            }
            const mlir::Value sumSq = emitSubgroupWorkgroupSum(ifSq.getResult(0), myXSafe, /*scratchBase=*/0);
            const mlir::Value invRms = emitInvStdFromSum(sumSq);
            const mlir::Value invSafe = emitIsSafeF32(rewriter, loc, invRms, 92u);
            for (int64_t k = 0; k < 4; ++k) {
              const mlir::Value cIdx = k == 0 ? tid : addIdx(tid, idxConst(k * 256));
              auto ifOut = rewriter.create<mlir::scf::IfOp>(loc, inB[k], /*withElseRegion=*/false);
              rewriter.setInsertionPointToStart(ifOut.thenBlock());
              emitStoreNormalized(cIdx, xRegs[k], invRms, invSafe, /*unitStride=*/true);
              rewriter.setInsertionPointAfter(ifOut);
            }
          }
          rewriter.create<mlir::gpu::BarrierOp>(loc);
        }
        rewriter.setInsertionPointToStart(fastIf.elseBlock());
        emitStreamingGeneral();
        rewriter.setInsertionPointAfter(fastIf);
      } else {
        emitStreamingGeneral();
      }
    }
    rewriter.setInsertionPointToEnd(&body);
    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for `split` / `split_v` (`LAYOUT`):
/// reads input/output extents, strides, and `chunkOffset = sum_{j<stage} yExt[j][axis]`
/// from SHAPE_TABLE so one compiled pipeline serves all tensor lengths and split sizes.
class VulkanDynamicSplitToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicSplitToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() < 0) return mlir::failure();
    const size_t stageIdx = static_cast<size_t>(stageAttr.getInt());
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::LAYOUT) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    if (stageIdx >= stages.stages.size() || stages.stages[stageIdx].rowExtents.empty() ||
        !stages.stages[stageIdx].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::LayoutContract& c = d.layout;
    if (!c.supported() ||
        (c.expansion != kernelspec::LayoutExpansion::SPLIT_V && c.expansion != kernelspec::LayoutExpansion::SPLIT)) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    const int dataIdx = !c.dataSrcs.empty() ? c.dataSrcs[0] : -1;
    if (stageIdx >= numKernelOutputs || dataIdx < 0 ||
        static_cast<size_t>(dataIdx) >= d.slot.inputs.size() ||
        func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(dataIdx)];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[stageIdx];
    const size_t rank = yOp.shape.size();
    if (rank == 0 || xOp.shape.size() != rank || c.axis < 0 || static_cast<size_t>(c.axis) >= rank ||
        xOp.type != yOp.type) {
      return mlir::failure();
    }

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(dataIdx));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs + stageIdx));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Type idxTy = rewriter.getIndexType();

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, rank, stageIdx);

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    mlir::Value chunkOffsetI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(0));
    for (size_t prev = 0; prev < stageIdx; ++prev) {
      const kernelspec::ShapeTableOperandRef prevRef{kernelspec::ShapeTableOperandKind::OUTPUT,
                                                     static_cast<int32_t>(prev)};
      const mlir::Value prevExt = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, prevRef, static_cast<int32_t>(c.axis));
      chunkOffsetI32 = rewriter.create<mlir::arith::AddIOp>(loc, chunkOffsetI32, prevExt);
    }

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT,
                                                static_cast<int32_t>(dataIdx)};
    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, dataIdx);
    mlir::Value xAddr = xOff;
    for (size_t a = 0; a < rank; ++a) {
      const mlir::Value xStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, xRef, static_cast<int32_t>(a));
      mlir::Value xc = h.yCoordI32[a];
      if (static_cast<int>(a) == c.axis && stageIdx > 0) {
        xc = rewriter.create<mlir::arith::AddIOp>(loc, xc, chunkOffsetI32);
      }
      const mlir::Value xcIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, xc);
      xAddr = rewriter.create<mlir::arith::AddIOp>(
          loc, xAddr, rewriter.create<mlir::arith::MulIOp>(loc, xcIdx, xStr));
    }
    const mlir::Value val = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{xAddr});
    rewriter.create<mlir::memref::StoreOp>(loc, val, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

/// Dynamic-extent ADR-0194 SPIR-V lowering for general non-GEMV `matmul`:
/// reads batch, M, N, K extents and all A/B/C strides from SHAPE_TABLE and
/// accumulates K in strictly ascending SERIAL_FMA / TILED_DOT order.
class VulkanDynamicMatmulToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicMatmulToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::MATMUL) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    if (d.slot.opName != "matmul") return mlir::failure();
    const kernelspec::KernelStages& stages = cached->stages;
    if (stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() || !stages.stages[0].scratch.empty()) {
      return mlir::failure();
    }
    const kernelspec::MatmulAddressing& a = d.matmulAddressing;
    if (!a.supported() || !d.matmulParts.empty() || !d.matmulProgram.passes.empty() ||
        d.matmulProgram.hasLeftPrologue() || a.rightInputs.size() != 1 || !a.paramInputs.empty() ||
        a.outputScratch >= 0 || d.matmul.alpha != 1.0 || d.matmul.beta != 0.0 ||
        d.matmulProgram.epilogue.nodes().size() > 1 || d.compute != DataType::FLOAT32) {
      return mlir::failure();
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }
    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    if (numKernelOutputs != 1 || func.getNumArguments() != numKernelInputs + numKernelOutputs + 1) {
      return mlir::failure();
    }
    const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
    const kernelspec::SlotOperand& wOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
    const kernelspec::SlotOperand& yOp = d.slot.outputs[0];
    const size_t rank = yOp.shape.size();
    if (rank < 2 || xOp.shape.size() != rank || wOp.shape.size() != rank ||
        a.left.size() != rank || a.rights[0].size() != rank || a.output.size() != rank) {
      return mlir::failure();
    }

    int aM = -1, aK = -1, bK = -1, bN = -1, cM = -1, cN = -1;
    for (size_t i = rank - 2; i < rank; ++i) {
      if (a.left[i].component == kernelspec::MatmulDim::M) aM = static_cast<int>(i);
      else if (a.left[i].component == kernelspec::MatmulDim::K) aK = static_cast<int>(i);
      if (a.rights[0][i].component == kernelspec::MatmulDim::K) bK = static_cast<int>(i);
      else if (a.rights[0][i].component == kernelspec::MatmulDim::N) bN = static_cast<int>(i);
      if (a.output[i].component == kernelspec::MatmulDim::M) cM = static_cast<int>(i);
      else if (a.output[i].component == kernelspec::MatmulDim::N) cN = static_cast<int>(i);
    }
    if (aM < 0 || aK < 0 || bK < 0 || bN < 0 || cM < 0 || cN < 0) return mlir::failure();

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(a.leftInput));
    mlir::Value wMem = func.getArgument(static_cast<unsigned>(a.rightInputs[0]));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value yMem = func.getArgument(static_cast<unsigned>(numKernelInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
    if (!memrefMatchesDataType(xMem, xOp.type) || !memrefMatchesDataType(wMem, wOp.type) ||
        !memrefMatchesDataType(yMem, yOp.type)) {
      return mlir::failure();
    }

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::Type idxTy = rewriter.getIndexType();
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f16Ty = rewriter.getF16Type();
    const bool serialFma = d.matmul.kind == kernelspec::MatmulProgramKind::SERIAL_FMA;

    DynamicLaunchHelper h = DynamicLaunchHelper::open(
        rewriter, loc, d, stages, layout, shapeTableMem, offsetsMem, numKernelInputs, rank);

    int64_t extLow = 0, extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, a.leftInput};
    const kernelspec::ShapeTableOperandRef wRef{kernelspec::ShapeTableOperandKind::INPUT, a.rightInputs[0]};
    const mlir::Value xOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, a.leftInput);
    const mlir::Value wOff = kernelspec::spirvArgumentElementOffset(rewriter, loc, offsetsMem, a.rightInputs[0]);

    const mlir::Value zeroI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(0));
    const mlir::Value oneI32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(1));
    mlir::Value aBase = xOff;
    mlir::Value bBase = wOff;
    for (size_t b = 0; b + 2 < rank; ++b) {
      const mlir::Value xBExt = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef, static_cast<int32_t>(b));
      const mlir::Value wBExt = DynamicLaunchHelper::loadExtentI32(
          rewriter, loc, shapeTableMem, layout, extRangeAttr, wRef, static_cast<int32_t>(b));
      const mlir::Value xBStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, xRef, static_cast<int32_t>(b));
      const mlir::Value wBStr = DynamicLaunchHelper::loadStrideIdx(
          rewriter, loc, shapeTableMem, layout, wRef, static_cast<int32_t>(b));
      const mlir::Value aBC = rewriter.create<mlir::arith::SelectOp>(
          loc, rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, xBExt, oneI32),
          zeroI32, h.yCoordI32[b]);
      const mlir::Value bBC = rewriter.create<mlir::arith::SelectOp>(
          loc, rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, wBExt, oneI32),
          zeroI32, h.yCoordI32[b]);
      aBase = rewriter.create<mlir::arith::AddIOp>(
          loc, aBase,
          rewriter.create<mlir::arith::MulIOp>(
              loc, rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, aBC), xBStr));
      bBase = rewriter.create<mlir::arith::AddIOp>(
          loc, bBase,
          rewriter.create<mlir::arith::MulIOp>(
              loc, rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, bBC), wBStr));
    }

    const mlir::Value aMStr = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, xRef, aM);
    const mlir::Value aKStr = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, xRef, aK);
    const mlir::Value bKStr = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, wRef, bK);
    const mlir::Value bNStr = DynamicLaunchHelper::loadStrideIdx(rewriter, loc, shapeTableMem, layout, wRef, bN);
    const mlir::Value kDimI32 = DynamicLaunchHelper::loadExtentI32(
        rewriter, loc, shapeTableMem, layout, extRangeAttr, xRef, aK);
    const mlir::Value kDimIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, kDimI32);

    const mlir::Value mIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[static_cast<size_t>(cM)]);
    const mlir::Value nIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, h.yCoordI32[static_cast<size_t>(cN)]);
    aBase = rewriter.create<mlir::arith::AddIOp>(loc, aBase, rewriter.create<mlir::arith::MulIOp>(loc, mIdx, aMStr));
    bBase = rewriter.create<mlir::arith::AddIOp>(loc, bBase, rewriter.create<mlir::arith::MulIOp>(loc, nIdx, bNStr));

    const mlir::Value zeroF32 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, 0.0f));
    const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
    auto kLoop = rewriter.create<mlir::scf::ForOp>(
        loc, kernelspec::spirvIdxConst(rewriter, loc, 0), kDimIdx,
        kernelspec::spirvIdxConst(rewriter, loc, 1), mlir::ValueRange{zeroF32, trueI1});
    rewriter.setInsertionPointToStart(kLoop.getBody());
    const mlir::Value kIdx = kLoop.getInductionVar();
    const mlir::Value aAddr = rewriter.create<mlir::arith::AddIOp>(
        loc, aBase, rewriter.create<mlir::arith::MulIOp>(loc, kIdx, aKStr));
    const mlir::Value bAddr = rewriter.create<mlir::arith::AddIOp>(
        loc, bBase, rewriter.create<mlir::arith::MulIOp>(loc, kIdx, bKStr));
    mlir::Value aVal = rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{aAddr});
    mlir::Value bVal = rewriter.create<mlir::memref::LoadOp>(loc, wMem, mlir::ValueRange{bAddr});
    if (xOp.type == DataType::HALF) aVal = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, aVal);
    if (wOp.type == DataType::HALF) bVal = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, bVal);
    const mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
        loc, kLoop.getRegionIterArg(1),
        rewriter.create<mlir::arith::AndIOp>(
            loc, emitIsSafeF32(rewriter, loc, aVal, 76u), emitIsSafeF32(rewriter, loc, bVal, 76u)));
    auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, iterSafe, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
    {
      mlir::Value nextFast;
      if (serialFma) {
        nextFast = tagSubnormalFree(
            rewriter, rewriter.create<mlir::math::FmaOp>(exactLoc, aVal, bVal, kLoop.getRegionIterArg(0)), true);
      } else {
        const mlir::Value prod = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, aVal, bVal), true);
        nextFast = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(0), prod), true);
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextFast});
    }
    rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
    {
      mlir::Value nextSlow;
      if (serialFma) {
        nextSlow = rewriter.create<mlir::math::FmaOp>(exactLoc, aVal, bVal, kLoop.getRegionIterArg(0));
      } else {
        const mlir::Value prod = rewriter.create<mlir::arith::MulFOp>(exactLoc, aVal, bVal);
        nextSlow = rewriter.create<mlir::arith::AddFOp>(exactLoc, kLoop.getRegionIterArg(0), prod);
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextSlow});
    }
    rewriter.setInsertionPointAfter(safeIf);
    rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{safeIf.getResult(0), iterSafe});
    rewriter.setInsertionPointAfter(kLoop);

    const mlir::Value outVal = yOp.type == DataType::HALF
                                   ? kernelspec::convertFloat(rewriter, exactLoc, kLoop.getResult(0), f16Ty)
                                   : kLoop.getResult(0);
    rewriter.create<mlir::memref::StoreOp>(loc, outVal, yMem, mlir::ValueRange{h.yAddr});

    h.finish(rewriter, loc, op);
    return mlir::success();
  }
};

}  // namespace

SD_LIB_HIDDEN bool planVulkanDynamicLstm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize,
                                         bool& outParallelDirs);

namespace {

/// Workgroup-parallel dynamic-extent ADR-0194 SPIR-V lowering for `lstmLayer`
/// (`DENSE_RECURRENCE`): launches one workgroup per `(batch, [direction])` with
/// `128` (V3D / narrow subgroup) or `256` threads cooperating across the hidden
/// units `j = tid, tid + blockSize, ... < H`. All 4 gates `(i, f, g, o)` are
/// accumulated in a single pass over `x[actualT, b, k]` and `hPrev[m]` with
/// coalesced unit-stride `Wx`/`Wh` loads across threads and double-buffered
/// workgroup shared memory (`sharedH[2][1024]` + `sharedC[1024]`, 12 KB total,
/// falling back to `scratch0` when `H > 1024`). Reads all extents and strides
/// from `SHAPE_TABLE` so one compiled SPIR-V pipeline serves every `T, B, nIn, H`.
class VulkanDynamicLstmLayerToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanDynamicLstmLayerToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr) return mlir::failure();
    const int64_t stageId = stageAttr.getInt();
    if (stageId != 0 && stageId != 100 && stageId != 101 && stageId != 102) return mlir::failure();
    const bool isPrecompStage = (stageId == 100 || stageId == 101 || stageId == 102);
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::DENSE_RECURRENCE) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();

    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    int64_t planGridX = 0;
    int64_t blockSize = 0;
    bool parallelDirs = false;
    if (!planVulkanDynamicLstm(d, stages, 0, d.slot.device, planGridX, blockSize, parallelDirs)) {
      return mlir::failure();
    }

    const kernelspec::DenseRecurrenceContract& c = d.denseRecurrence;
    const kernelspec::DenseRecurrenceProgram& prog = c.program;
    const kernelspec::DenseRecurrenceGeometry s = kernelspec::carried::denseRecurrenceGeometryOf(d);
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
      return mlir::failure();
    }

    const size_t numKernelInputs = kernel.inputs.size();
    const size_t numKernelOutputs = kernel.outputs.size();
    const bool hasScratch = !stages.stages[0].scratch.empty();
    const size_t expectedArgs = numKernelInputs + numKernelOutputs + (hasScratch ? 1u : 0u) + (isPrecompStage ? 2u : 0u) + 1u;
    if (func.getNumArguments() != expectedArgs) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };

    mlir::Value xMem = func.getArgument(static_cast<unsigned>(s.x));
    mlir::Value wxMem = func.getArgument(static_cast<unsigned>(s.wx));
    mlir::Value whMem = func.getArgument(static_cast<unsigned>(s.wh));
    mlir::Value shapeTableMem = func.getArgument(static_cast<unsigned>(kernel.shapeTableInput));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(expectedArgs - 1u));
    mlir::Value wxProjMem, whTransMem;
    if (isPrecompStage) {
      wxProjMem = func.getArgument(static_cast<unsigned>(expectedArgs - 3u));
      whTransMem = func.getArgument(static_cast<unsigned>(expectedArgs - 2u));
      auto pTy = check1DFloat(wxProjMem);
      auto tTy = check1DFloat(whTransMem);
      if (!pTy || !pTy.isF32() || !tTy || !tTy.isF32()) return mlir::failure();
    }
    mlir::Value scratchMem;
    if (hasScratch) {
      scratchMem = func.getArgument(static_cast<unsigned>(numKernelInputs + numKernelOutputs));
      auto scTy = check1DFloat(scratchMem);
      if (!scTy || !scTy.isF32()) return mlir::failure();
    }
    mlir::FloatType xElemTy = check1DFloat(xMem);
    mlir::FloatType wxElemTy = check1DFloat(wxMem);
    mlir::FloatType whElemTy = check1DFloat(whMem);
    if (!xElemTy || !wxElemTy || !whElemTy) return mlir::failure();
    {
      auto stMt = llvm::dyn_cast<mlir::MemRefType>(shapeTableMem.getType());
      auto offMt = llvm::dyn_cast<mlir::MemRefType>(offsetsMem.getType());
      if (!stMt || stMt.getRank() != 1 || !stMt.getElementType().isInteger(32) ||
          !offMt || offMt.getRank() != 1 || !offMt.getElementType().isInteger(64)) {
        return mlir::failure();
      }
    }

    mlir::Value biasMem, wpMem, hInitMem, cInitMem, seqLenMem;
    mlir::FloatType biasElemTy, wpElemTy, hInitElemTy, cInitElemTy;
    mlir::Type seqLenElemTy;
    if (s.bias >= 0) {
      biasMem = func.getArgument(static_cast<unsigned>(s.bias));
      biasElemTy = check1DFloat(biasMem);
      if (!biasElemTy) return mlir::failure();
    }
    if (prog.hasPeephole && s.wp >= 0) {
      wpMem = func.getArgument(static_cast<unsigned>(s.wp));
      wpElemTy = check1DFloat(wpMem);
      if (!wpElemTy) return mlir::failure();
    }
    if (s.hInit >= 0) {
      hInitMem = func.getArgument(static_cast<unsigned>(s.hInit));
      hInitElemTy = check1DFloat(hInitMem);
      if (!hInitElemTy) return mlir::failure();
    }
    if (s.cInit >= 0) {
      cInitMem = func.getArgument(static_cast<unsigned>(s.cInit));
      cInitElemTy = check1DFloat(cInitMem);
      if (!cInitElemTy) return mlir::failure();
    }
    if (s.seqLenMask >= 0) {
      seqLenMem = func.getArgument(static_cast<unsigned>(s.seqLenMask));
      auto slMt = llvm::dyn_cast<mlir::MemRefType>(seqLenMem.getType());
      if (!slMt || slMt.getRank() != 1) return mlir::failure();
      seqLenElemTy = slMt.getElementType();
      if (!seqLenElemTy.isInteger(32) && !seqLenElemTy.isInteger(64) &&
          !seqLenElemTy.isF32() && !seqLenElemTy.isF16()) {
        return mlir::failure();
      }
    }

    mlir::Value hSeqMem, hLastMem, cLastMem;
    mlir::FloatType hSeqElemTy, hLastElemTy, cLastElemTy;
    if (s.hSeq >= 0) {
      hSeqMem = func.getArgument(static_cast<unsigned>(numKernelInputs + static_cast<size_t>(s.hSeq)));
      hSeqElemTy = check1DFloat(hSeqMem);
      if (!hSeqElemTy) return mlir::failure();
    }
    if (s.hLast >= 0) {
      hLastMem = func.getArgument(static_cast<unsigned>(numKernelInputs + static_cast<size_t>(s.hLast)));
      hLastElemTy = check1DFloat(hLastMem);
      if (!hLastElemTy) return mlir::failure();
    }
    if (s.cLast >= 0) {
      cLastMem = func.getArgument(static_cast<unsigned>(numKernelInputs + static_cast<size_t>(s.cLast)));
      cLastElemTy = check1DFloat(cLastMem);
      if (!cLastElemTy) return mlir::failure();
    }

    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f16Ty = rewriter.getF16Type();
    const mlir::FloatType storageFloatTy = (prog.outputType == DataType::HALF) ? f16Ty : f32Ty;
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::Type idxTy = rewriter.getIndexType();

    const bool backward = s.direction == kernelspec::DenseRecurrenceDirection::BACKWARD;
    const bool bidirectional = s.direction != kernelspec::DenseRecurrenceDirection::FORWARD && !backward;
    const bool hasSeqLenMask = s.seqLenMask >= 0;
    const bool hasPeephole = prog.hasPeephole && s.wp >= 0;
    constexpr int64_t kSharedMaxH = 1024;

    const kernelspec::RuntimeShapeTableLayout layout =
        kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto i32Const = [&](int32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
    };
    auto f32Const = [&](float v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, v));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto subIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::SubIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto exactAdd = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddFOp>(exactLoc, a, b);
    };
    auto exactSub = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::SubFOp>(exactLoc, a, b);
    };
    auto exactMul = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulFOp>(exactLoc, a, b);
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };
    auto storeRound = [&](mlir::Value v) -> mlir::Value {
      return storageFloatTy == f32Ty ? v : widen(narrow(v, storageFloatTy), storageFloatTy);
    };
    auto clampF32 = [&](mlir::Value x, mlir::Value lo, mlir::Value hi) -> mlir::Value {
      mlir::Value gtHi = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
      mlir::Value ltLo = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
      mlir::Value clampedLo = rewriter.create<mlir::arith::SelectOp>(loc, ltLo, lo, x);
      return rewriter.create<mlir::arith::SelectOp>(loc, gtHi, hi, clampedLo);
    };
    auto emitSdExp = [&](mlir::Value x) -> mlir::Value {
      return kernelspec::emitExpAccurate(rewriter, loc, clampF32(x, f32Const(-88.0f), f32Const(88.0f)),
                                         d.slot.device.fp64);
    };
    auto emitSdExpm1 = [&](mlir::Value x) -> mlir::Value {
      mlir::Value xc = clampF32(x, f32Const(-88.0f), f32Const(88.0f));
      mlir::Value absX = rewriter.create<mlir::math::AbsFOp>(loc, xc);
      mlir::Value isTiny = rewriter.create<mlir::arith::CmpFOp>(
          loc, mlir::arith::CmpFPredicate::OLT, absX, f32Const(1.0e-4f));
      mlir::Value taylor = exactAdd(xc, exactMul(f32Const(0.5f), exactMul(xc, xc)));
      mlir::Value expM1 = exactSub(kernelspec::emitExpAccurate(rewriter, loc, xc, d.slot.device.fp64), f32Const(1.0f));
      return rewriter.create<mlir::arith::SelectOp>(loc, isTiny, taylor, expM1);
    };
    auto emitActivation = [&](int actId, double alphaD, double betaD, mlir::Value x) -> mlir::Value {
      const float alphaF = static_cast<float>(alphaD);
      const float betaF = static_cast<float>(betaD);
      switch (static_cast<kernelspec::DenseRecurrenceActivationId>(actId)) {
        case kernelspec::DenseRecurrenceActivationId::TANH:
          return storeRound(emitTanhF32Fast(rewriter, loc, x));
        case kernelspec::DenseRecurrenceActivationId::RELU: {
          mlir::Value zero = f32Const(0.0f);
          mlir::Value lt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, zero);
          return rewriter.create<mlir::arith::SelectOp>(loc, lt, zero, x);
        }
        case kernelspec::DenseRecurrenceActivationId::SIGMOID: {
          return emitSigmoidF32Fast(rewriter, loc, x, /*clamp88=*/true, d.slot.device.fp64);
        }
        case kernelspec::DenseRecurrenceActivationId::AFFINE: {
          mlir::Value sA = storeRound(f32Const(alphaF));
          mlir::Value sB = storeRound(f32Const(betaF));
          return exactAdd(storeRound(exactMul(sA, x)), sB);
        }
        case kernelspec::DenseRecurrenceActivationId::LEAKY_RELU: {
          mlir::Value zero = f32Const(0.0f);
          mlir::Value lt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, zero);
          return rewriter.create<mlir::arith::SelectOp>(
              loc, lt, exactMul(storeRound(f32Const(alphaF)), x), x);
        }
        case kernelspec::DenseRecurrenceActivationId::THRESHOLDED_RELU: {
          mlir::Value thresh = storeRound(f32Const(alphaF));
          mlir::Value gt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, thresh);
          return rewriter.create<mlir::arith::SelectOp>(loc, gt, x, f32Const(0.0f));
        }
        case kernelspec::DenseRecurrenceActivationId::SCALED_TANH: {
          mlir::Value sA = storeRound(f32Const(alphaF));
          mlir::Value sB = storeRound(f32Const(betaF));
          mlir::Value inner = storeRound(exactMul(sB, x));
          return exactMul(sA, storeRound(kernelspec::emitTanhAccurate(rewriter, loc, inner)));
        }
        case kernelspec::DenseRecurrenceActivationId::HARD_SIGMOID: {
          if (kernelspec::denseRecurrenceActivationNeedsAggregate(actId, alphaD, betaD)) {
            mlir::Value lin = exactAdd(exactMul(f32Const(alphaF), x), f32Const(betaF));
            return clampF32(lin, f32Const(0.0f), f32Const(1.0f));
          }
          mlir::Value scaled = storeRound(exactMul(storeRound(f32Const(0.2f)), x));
          mlir::Value y = storeRound(exactAdd(scaled, f32Const(0.5f)));
          mlir::Value gt0 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, y, f32Const(0.0f));
          mlir::Value max0 = rewriter.create<mlir::arith::SelectOp>(loc, gt0, y, f32Const(0.0f));
          mlir::Value lt1 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, max0, f32Const(1.0f));
          return rewriter.create<mlir::arith::SelectOp>(loc, lt1, max0, f32Const(1.0f));
        }
        case kernelspec::DenseRecurrenceActivationId::ELU: {
          mlir::Value ge = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OGE, x, f32Const(0.0f));
          mlir::Value negArm = exactMul(storeRound(f32Const(alphaF)), storeRound(emitSdExpm1(x)));
          return rewriter.create<mlir::arith::SelectOp>(loc, ge, x, negArm);
        }
        case kernelspec::DenseRecurrenceActivationId::SOFTSIGN: {
          mlir::Value absX = rewriter.create<mlir::math::AbsFOp>(loc, x);
          return kernelspec::emitRoundedDivide(rewriter, loc, x, exactAdd(f32Const(1.0f), absX));
        }
        case kernelspec::DenseRecurrenceActivationId::SOFTPLUS: {
          mlir::Value zero = f32Const(0.0f);
          mlir::Value lt0 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, zero);
          mlir::Value gt0 = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, zero);
          mlir::Value negX = rewriter.create<mlir::arith::NegFOp>(loc, x);
          mlir::Value absX = rewriter.create<mlir::arith::SelectOp>(loc, lt0, negX, x);
          mlir::Value maxVal = rewriter.create<mlir::arith::SelectOp>(loc, gt0, x, zero);
          mlir::Value negAbs = rewriter.create<mlir::arith::NegFOp>(loc, absX);
          mlir::Value eVal = storeRound(emitSdExp(negAbs));
          mlir::Value eqM1 = rewriter.create<mlir::arith::CmpFOp>(
              loc, mlir::arith::CmpFPredicate::OEQ, eVal, f32Const(-1.0f));
          mlir::Value pole = kernelspec::emitLogAccurate(rewriter, loc, storeRound(f32Const(static_cast<float>(SD_EPSILON))));
          mlir::Value log1pV = kernelspec::emitLog1pIeee(rewriter, loc, eVal);
          mlir::Value tail = storeRound(rewriter.create<mlir::arith::SelectOp>(loc, eqM1, pole, log1pV));
          return storeRound(exactAdd(maxVal, tail));
        }
      }
      return x;
    };

    // Feed a non-constant gridX into gpu.launch so FoldLaunchArguments never folds block_id.x.
    const mlir::Value rawGrid =
        rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(0)});
    const mlir::Value launchGridX = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, rawGrid);
    const bool narrowSubgroup = d.slot.device.subgroupSize > 0 && d.slot.device.subgroupSize <= 16;
    // Wave 40: 256-thread 4-gate-per-thread register-blocked recurrence (255 regs/thread
    // budget -> zero VRAM register spills, 4x sharedH reuse, 4x ILP, 0 sharedGates, and
    // 3-slot shHSafe ring buffer -> 1 barrier per timestep instead of 2).
    const bool useHighOccRecur = stageId == 102 && !narrowSubgroup && blockSize == 256;
    const int64_t launchBlockSize = (stageId == 100 || stageId == 101) ? 256 : blockSize;
    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, launchGridX, launchBlockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value sharedH = (stageId == 100 || stageId == 101)
        ? mlir::Value()
        : kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, 2 * kSharedMaxH);
    const mlir::Value sharedC = (stageId == 100 || stageId == 101)
        ? mlir::Value()
        : kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kSharedMaxH);
    const mlir::Value shWhSafe = useHighOccRecur
        ? kernelspec::spirvAddWorkgroupScratch(rewriter, loc, rewriter.getI32Type(), 1)
        : mlir::Value();
    const mlir::Value shHSafe = useHighOccRecur
        ? kernelspec::spirvAddWorkgroupScratch(rewriter, loc, rewriter.getI32Type(), 3)
        : mlir::Value();

    int64_t extLow = 0;
    int64_t extHigh = 0;
    const bool haveExtRange =
        kernelspec::runtimeShapeTableExtentRange(kernelspec::IndexWidthClass::NARROW, extLow, extHigh);
    const mlir::DenseI64ArrayAttr extRangeAttr =
        haveExtRange ? rewriter.getDenseI64ArrayAttr({extLow, extHigh}) : mlir::DenseI64ArrayAttr();

    auto loadExtentI32 = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      const int32_t word = layout.extentWord(ref, axis);
      auto load = rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{idxConst(word)});
      if (extRangeAttr) load->setAttr(kernelspec::kSpirvIndexRangeAttribute, extRangeAttr);
      return load;
    };
    auto loadStrideIdx = [&](const kernelspec::ShapeTableOperandRef& ref, int32_t axis) -> mlir::Value {
      const int32_t word = layout.strideWord(ref, axis);
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, shapeTableMem, mlir::ValueRange{idxConst(word)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };
    auto loadOffIdx = [&](size_t ordinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(static_cast<int64_t>(ordinal))});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };

    const kernelspec::ShapeTableOperandRef xRef{kernelspec::ShapeTableOperandKind::INPUT, s.x};
    const kernelspec::ShapeTableOperandRef wxRef{kernelspec::ShapeTableOperandKind::INPUT, s.wx};
    const kernelspec::ShapeTableOperandRef whRef{kernelspec::ShapeTableOperandKind::INPUT, s.wh};

    int32_t xTimeAxis = 0, xBatchAxis = 1, xFeatAxis = 2;
    if (s.dataFormat == kernelspec::DenseRecurrenceDataFormat::NTS) {
      xBatchAxis = 0; xTimeAxis = 1; xFeatAxis = 2;
    } else if (s.dataFormat == kernelspec::DenseRecurrenceDataFormat::NST) {
      xBatchAxis = 0; xFeatAxis = 1; xTimeAxis = 2;
    }
    const mlir::Value seqLenI32 = loadExtentI32(xRef, xTimeAxis);
    const mlir::Value batchI32 = loadExtentI32(xRef, xBatchAxis);
    const mlir::Value nInI32 = loadExtentI32(xRef, xFeatAxis);
    const mlir::Value fourHI32 = loadExtentI32(wxRef, bidirectional ? 2 : 1);
    const mlir::Value hI32 = rewriter.create<mlir::arith::DivUIOp>(loc, fourHI32, i32Const(4));

    const mlir::Value seqLenIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, seqLenI32);
    const mlir::Value batchCountIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, batchI32);
    const mlir::Value nInIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, nInI32);
    const mlir::Value hIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, hI32);
    const mlir::Value h2Idx = addIdx(hIdx, hIdx);
    const mlir::Value h3Idx = addIdx(h2Idx, hIdx);

    const mlir::Value xOff = loadOffIdx(static_cast<size_t>(s.x));
    const mlir::Value xStrTime = loadStrideIdx(xRef, xTimeAxis);
    const mlir::Value xStrBatch = loadStrideIdx(xRef, xBatchAxis);
    const mlir::Value xStrFeat = loadStrideIdx(xRef, xFeatAxis);

    const mlir::Value wxOff = loadOffIdx(static_cast<size_t>(s.wx));
    const mlir::Value wxStrPass = bidirectional ? loadStrideIdx(wxRef, 0) : idxConst(0);
    const mlir::Value wxStrK = loadStrideIdx(wxRef, bidirectional ? 1 : 0);
    const mlir::Value wxStrCol = loadStrideIdx(wxRef, bidirectional ? 2 : 1);

    const mlir::Value whOff = loadOffIdx(static_cast<size_t>(s.wh));
    const mlir::Value whStrPass = bidirectional ? loadStrideIdx(whRef, 0) : idxConst(0);
    const mlir::Value whStrM = loadStrideIdx(whRef, bidirectional ? 1 : 0);
    const mlir::Value whStrCol = loadStrideIdx(whRef, bidirectional ? 2 : 1);
    const mlir::Value fourHIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, fourHI32);

    // Micro-stage 100 (Wave 11C): parallel all-SM 16x16x16 tiled GEMM computing
    // wxProj[((pass * seqLen + t) * batch + b) * 4H + col] = sum_k X[t, b, k] * Wx[pass, k, col]
    // with coalesced loads along k (col-major Wx) and 0-ULP sequential k=0..nIn-1 accumulation.
    if (stageId == 100) {
      constexpr int64_t kTile = 16;
      constexpr int64_t kPad = 17;
      const mlir::Value shX = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kTile * kPad);
      const mlir::Value shW = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kTile * kPad);
      const mlir::Value shSafe = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, i32Ty, 1);
      const mlir::Value tid = launch.getThreadIds().x;
      const mlir::Value isTid0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, idxConst(0));
      const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      const mlir::Value ty = rewriter.create<mlir::arith::DivUIOp>(loc, tid, idxConst(kTile));
      const mlir::Value tx = rewriter.create<mlir::arith::RemUIOp>(loc, tid, idxConst(kTile));
      const mlir::Value tyRowBase = mulIdx(ty, idxConst(kPad));
      const mlir::Value txRowBase = mulIdx(tx, idxConst(kPad));
      const mlir::Value shStoreIdx = addIdx(tyRowBase, tx);
      const mlir::Value c0 = idxConst(0);
      const mlir::Value c1 = idxConst(1);
      const mlir::Value c15 = idxConst(15);
      const mlir::Value c16 = idxConst(16);
      const mlir::Value zeroF32 = f32Const(0.0f);
      const mlir::Value dirsIdx = idxConst(bidirectional ? 2 : 1);
      const mlir::Value tbCount = mulIdx(seqLenIdx, batchCountIdx);
      const mlir::Value tbTiles = rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(tbCount, c15), c16);
      const mlir::Value colTiles = rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(fourHIdx, c15), c16);
      const mlir::Value totalTiles = mulIdx(mulIdx(dirsIdx, tbTiles), colTiles);

      auto tileLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles, launch.getGridSize().x);
      rewriter.setInsertionPointToStart(tileLoop.getBody());
      {
        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shSafe, mlir::ValueRange{c0});
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value tileIdx = tileLoop.getInductionVar();
        const mlir::Value colTile = rewriter.create<mlir::arith::RemUIOp>(loc, tileIdx, colTiles);
        const mlir::Value rem0 = rewriter.create<mlir::arith::DivUIOp>(loc, tileIdx, colTiles);
        const mlir::Value tbTile = rewriter.create<mlir::arith::RemUIOp>(loc, rem0, tbTiles);
        const mlir::Value passIdx = rewriter.create<mlir::arith::DivUIOp>(loc, rem0, tbTiles);

        const mlir::Value tbBase = mulIdx(tbTile, c16);
        const mlir::Value colBase = mulIdx(colTile, c16);
        const mlir::Value tbLoad = addIdx(tbBase, ty);
        const mlir::Value tbValid = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tbLoad, tbCount);
        const mlir::Value safeTb = rewriter.create<mlir::arith::SelectOp>(loc, tbValid, tbLoad, c0);
        const mlir::Value tLoad = rewriter.create<mlir::arith::DivUIOp>(loc, safeTb, batchCountIdx);
        const mlir::Value bLoad = rewriter.create<mlir::arith::RemUIOp>(loc, safeTb, batchCountIdx);
        const mlir::Value xRowBase = addIdx(xOff, addIdx(mulIdx(tLoad, xStrTime), mulIdx(bLoad, xStrBatch)));

        const mlir::Value colLoad = addIdx(colBase, ty);
        const mlir::Value colLoadValid = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, colLoad, fourHIdx);
        const mlir::Value colOut = addIdx(colBase, tx);
        const mlir::Value colOutValid = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, colOut, fourHIdx);
        const mlir::Value wxPassBase = addIdx(wxOff, mulIdx(passIdx, wxStrPass));
        const mlir::Value wxRowBase = addIdx(wxPassBase, mulIdx(colLoad, wxStrCol));
        const mlir::Value outActive = rewriter.create<mlir::arith::AndIOp>(loc, tbValid, colOutValid);

        auto kTileLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, nInIdx, c16, mlir::ValueRange{zeroF32});
        rewriter.setInsertionPointToStart(kTileLoop.getBody());
        {
          const mlir::Value kBase = kTileLoop.getInductionVar();
          const mlir::Value kLoad = addIdx(kBase, tx);
          const mlir::Value kValid = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, kLoad, nInIdx);

          const mlir::Value xOk = rewriter.create<mlir::arith::AndIOp>(loc, tbValid, kValid);
          auto xIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, xOk, true);
          rewriter.setInsertionPointToStart(&xIf.getThenRegion().front());
          const mlir::Value xv = widen(
              rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{addIdx(xRowBase, mulIdx(kLoad, xStrFeat))}),
              xElemTy);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{xv});
          rewriter.setInsertionPointToStart(&xIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
          rewriter.setInsertionPointAfter(xIf);
          const mlir::Value loadedX = xIf.getResult(0);
          rewriter.create<mlir::memref::StoreOp>(loc, loadedX, shX, mlir::ValueRange{shStoreIdx});

          const mlir::Value wOk = rewriter.create<mlir::arith::AndIOp>(loc, colLoadValid, kValid);
          auto wIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, wOk, true);
          rewriter.setInsertionPointToStart(&wIf.getThenRegion().front());
          const mlir::Value wv = widen(
              rewriter.create<mlir::memref::LoadOp>(loc, wxMem, mlir::ValueRange{addIdx(wxRowBase, mulIdx(kLoad, wxStrK))}),
              wxElemTy);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{wv});
          rewriter.setInsertionPointToStart(&wIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{zeroF32});
          rewriter.setInsertionPointAfter(wIf);
          const mlir::Value loadedW = wIf.getResult(0);
          rewriter.create<mlir::memref::StoreOp>(loc, loadedW, shW, mlir::ValueRange{shStoreIdx});

          const mlir::Value localSafe = rewriter.create<mlir::arith::AndIOp>(
              loc, emitIsSafeF32(rewriter, loc, loadedX, 76u), emitIsSafeF32(rewriter, loc, loadedW, 76u));
          const mlir::Value localUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, localSafe, trueI1);
          auto unsafeIf = rewriter.create<mlir::scf::IfOp>(loc, localUnsafe, /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(&unsafeIf.getThenRegion().front());
          rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shSafe, mlir::ValueRange{c0});
          rewriter.setInsertionPointAfter(unsafeIf);

          rewriter.create<mlir::gpu::BarrierOp>(loc);

          const mlir::Value remK = subIdx(nInIdx, kBase);
          const mlir::Value kLim = rewriter.create<mlir::arith::SelectOp>(
              loc, rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, remK, c16), remK, c16);
          const mlir::Value prevAcc = kTileLoop.getRegionIterArg(0);

          const mlir::Value tileSafe = rewriter.create<mlir::arith::CmpIOp>(
              loc, mlir::arith::CmpIPredicate::ne,
              rewriter.create<mlir::memref::LoadOp>(loc, shSafe, mlir::ValueRange{c0}),
              i32Const(0));
          auto safeIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, tileSafe, /*withElseRegion=*/true);
          auto emitDLoop = [&](bool fast) -> mlir::Value {
            auto dLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, kLim, c1, mlir::ValueRange{prevAcc});
            rewriter.setInsertionPointToStart(dLoop.getBody());
            {
              const mlir::Value dIdx = dLoop.getInductionVar();
              const mlir::Value sx = rewriter.create<mlir::memref::LoadOp>(loc, shX, mlir::ValueRange{addIdx(tyRowBase, dIdx)});
              const mlir::Value sw = rewriter.create<mlir::memref::LoadOp>(loc, shW, mlir::ValueRange{addIdx(txRowBase, dIdx)});
              const mlir::Value prod = tagSubnormalFree(rewriter, exactMul(sx, sw), fast);
              const mlir::Value next = tagSubnormalFree(rewriter, exactAdd(dLoop.getRegionIterArg(0), prod), fast);
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
            }
            rewriter.setInsertionPointAfter(dLoop);
            return dLoop.getResult(0);
          };
          rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitDLoop(/*fast=*/true)});
          rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{emitDLoop(/*fast=*/false)});
          rewriter.setInsertionPointAfter(safeIf);

          const mlir::Value nextAcc = rewriter.create<mlir::arith::SelectOp>(loc, outActive, safeIf.getResult(0), prevAcc);
          rewriter.create<mlir::gpu::BarrierOp>(loc);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextAcc});
        }
        rewriter.setInsertionPointAfter(kTileLoop);

        auto stIf = rewriter.create<mlir::scf::IfOp>(loc, outActive, false);
        rewriter.setInsertionPointToStart(&stIf.getThenRegion().front());
        const mlir::Value outAddr = addIdx(
            mulIdx(addIdx(mulIdx(passIdx, tbCount), tbLoad), fourHIdx),
            colOut);
        rewriter.create<mlir::memref::StoreOp>(loc, kTileLoop.getResult(0), wxProjMem, mlir::ValueRange{outAddr});
        rewriter.setInsertionPointAfter(stIf);
      }
      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    // Micro-stage 101 (Wave 11C): parallel 16x16 shared-memory transpose packing
    // Wh[pass, m, col] -> contiguous row-major whTrans[(pass * H + m) * 4H + col]
    // so stage 102's recurrence reads 100% unit-stride coalesced 128-byte cache lines.
    if (stageId == 101) {
      constexpr int64_t kTile = 16;
      constexpr int64_t kPad = 17;
      const mlir::Value shT = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, f32Ty, kTile * kPad);
      const mlir::Value tid = launch.getThreadIds().x;
      const mlir::Value ty = rewriter.create<mlir::arith::DivUIOp>(loc, tid, idxConst(kTile));
      const mlir::Value tx = rewriter.create<mlir::arith::RemUIOp>(loc, tid, idxConst(kTile));
      const mlir::Value shLoadIdx = addIdx(mulIdx(ty, idxConst(kPad)), tx);
      const mlir::Value shReadIdx = addIdx(mulIdx(tx, idxConst(kPad)), ty);
      const mlir::Value c15 = idxConst(15);
      const mlir::Value c16 = idxConst(16);
      const mlir::Value dirsIdx = idxConst(bidirectional ? 2 : 1);
      const mlir::Value mTiles = rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(hIdx, c15), c16);
      const mlir::Value colTiles = rewriter.create<mlir::arith::DivUIOp>(loc, addIdx(fourHIdx, c15), c16);
      const mlir::Value totalTiles = mulIdx(mulIdx(dirsIdx, mTiles), colTiles);

      auto tileLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, totalTiles, launch.getGridSize().x);
      rewriter.setInsertionPointToStart(tileLoop.getBody());
      {
        const mlir::Value tileIdx = tileLoop.getInductionVar();
        const mlir::Value colTile = rewriter.create<mlir::arith::RemUIOp>(loc, tileIdx, colTiles);
        const mlir::Value rem0 = rewriter.create<mlir::arith::DivUIOp>(loc, tileIdx, colTiles);
        const mlir::Value mTile = rewriter.create<mlir::arith::RemUIOp>(loc, rem0, mTiles);
        const mlir::Value passIdx = rewriter.create<mlir::arith::DivUIOp>(loc, rem0, mTiles);

        const mlir::Value mBase = mulIdx(mTile, c16);
        const mlir::Value colBase = mulIdx(colTile, c16);
        const mlir::Value colLoad = addIdx(colBase, ty);
        const mlir::Value mLoad = addIdx(mBase, tx);
        const mlir::Value loadOk = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, colLoad, fourHIdx),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, mLoad, hIdx));
        auto ldIf = rewriter.create<mlir::scf::IfOp>(loc, loadOk, false);
        rewriter.setInsertionPointToStart(&ldIf.getThenRegion().front());
        const mlir::Value srcAddr = addIdx(
            addIdx(whOff, mulIdx(passIdx, whStrPass)),
            addIdx(mulIdx(mLoad, whStrM), mulIdx(colLoad, whStrCol)));
        const mlir::Value val = widen(rewriter.create<mlir::memref::LoadOp>(loc, whMem, mlir::ValueRange{srcAddr}), whElemTy);
        rewriter.create<mlir::memref::StoreOp>(loc, val, shT, mlir::ValueRange{shLoadIdx});
        rewriter.setInsertionPointAfter(ldIf);

        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value mOut = addIdx(mBase, ty);
        const mlir::Value colOut = addIdx(colBase, tx);
        const mlir::Value stOk = rewriter.create<mlir::arith::AndIOp>(
            loc,
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, mOut, hIdx),
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, colOut, fourHIdx));
        auto stIf = rewriter.create<mlir::scf::IfOp>(loc, stOk, false);
        rewriter.setInsertionPointToStart(&stIf.getThenRegion().front());
        const mlir::Value outVal = rewriter.create<mlir::memref::LoadOp>(loc, shT, mlir::ValueRange{shReadIdx});
        // Wave 48: Pack whTrans in 16-byte-aligned 4-gate-interleaved [pass, H, H, 4] layout
        // so stage 102 reads all 4 gates for (m, j) at 4 consecutive floats (LDG.E.128 vectorizable,
        // 1 base address instead of 4, 100% coalesced 512B warp bursts).
        const mlir::Value gOut = rewriter.create<mlir::arith::DivUIOp>(loc, colOut, hIdx);
        const mlir::Value jOut = rewriter.create<mlir::arith::RemUIOp>(loc, colOut, hIdx);
        const mlir::Value dstAddr = addIdx(
            mulIdx(addIdx(mulIdx(addIdx(mulIdx(passIdx, hIdx), mOut), hIdx), jOut), idxConst(4)), gOut);
        rewriter.create<mlir::memref::StoreOp>(loc, outVal, whTransMem, mlir::ValueRange{dstAddr});
        rewriter.setInsertionPointAfter(stIf);

        rewriter.create<mlir::gpu::BarrierOp>(loc);
      }
      rewriter.setInsertionPointToEnd(&body);
      rewriter.create<mlir::gpu::TerminatorOp>(loc);
      rewriter.eraseOp(op);
      return mlir::success();
    }

    mlir::Value bOff, bStrPass, bStrCol;
    if (s.bias >= 0) {
      const kernelspec::ShapeTableOperandRef bRef{kernelspec::ShapeTableOperandKind::INPUT, s.bias};
      bOff = loadOffIdx(static_cast<size_t>(s.bias));
      bStrPass = bidirectional ? loadStrideIdx(bRef, 0) : idxConst(0);
      bStrCol = loadStrideIdx(bRef, bidirectional ? 1 : 0);
    }
    mlir::Value wpOff, wpStrPass, wpStrCol;
    if (hasPeephole) {
      const kernelspec::ShapeTableOperandRef wpRef{kernelspec::ShapeTableOperandKind::INPUT, s.wp};
      wpOff = loadOffIdx(static_cast<size_t>(s.wp));
      wpStrPass = bidirectional ? loadStrideIdx(wpRef, 0) : idxConst(0);
      wpStrCol = loadStrideIdx(wpRef, bidirectional ? 1 : 0);
    }
    mlir::Value hIOff, hIStrPass, hIStrB, hIStrH;
    if (s.hInit >= 0) {
      const kernelspec::ShapeTableOperandRef hIRef{kernelspec::ShapeTableOperandKind::INPUT, s.hInit};
      hIOff = loadOffIdx(static_cast<size_t>(s.hInit));
      hIStrPass = bidirectional ? loadStrideIdx(hIRef, 0) : idxConst(0);
      hIStrB = loadStrideIdx(hIRef, bidirectional ? 1 : 0);
      hIStrH = loadStrideIdx(hIRef, bidirectional ? 2 : 1);
    }
    mlir::Value cIOff, cIStrPass, cIStrB, cIStrH;
    if (s.cInit >= 0) {
      const kernelspec::ShapeTableOperandRef cIRef{kernelspec::ShapeTableOperandKind::INPUT, s.cInit};
      cIOff = loadOffIdx(static_cast<size_t>(s.cInit));
      cIStrPass = bidirectional ? loadStrideIdx(cIRef, 0) : idxConst(0);
      cIStrB = loadStrideIdx(cIRef, bidirectional ? 1 : 0);
      cIStrH = loadStrideIdx(cIRef, bidirectional ? 2 : 1);
    }
    mlir::Value slOff, slStrB;
    if (hasSeqLenMask) {
      const kernelspec::ShapeTableOperandRef slRef{kernelspec::ShapeTableOperandKind::INPUT, s.seqLenMask};
      slOff = loadOffIdx(static_cast<size_t>(s.seqLenMask));
      slStrB = loadStrideIdx(slRef, 0);
    }

    mlir::Value hSeqOff, hSeqStr0, hSeqStr1, hSeqStr2, hSeqStr3;
    if (s.hSeq >= 0) {
      const kernelspec::ShapeTableOperandRef outRef{kernelspec::ShapeTableOperandKind::OUTPUT, s.hSeq};
      hSeqOff = loadOffIdx(numKernelInputs + static_cast<size_t>(s.hSeq));
      hSeqStr0 = loadStrideIdx(outRef, 0);
      hSeqStr1 = loadStrideIdx(outRef, 1);
      hSeqStr2 = loadStrideIdx(outRef, 2);
      if (s.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM) {
        hSeqStr3 = loadStrideIdx(outRef, 3);
      }
    }
    mlir::Value hLastOff, hLStrPass, hLStrB, hLStrH;
    if (s.hLast >= 0) {
      const kernelspec::ShapeTableOperandRef outRef{kernelspec::ShapeTableOperandKind::OUTPUT, s.hLast};
      hLastOff = loadOffIdx(numKernelInputs + static_cast<size_t>(s.hLast));
      hLStrPass = bidirectional ? loadStrideIdx(outRef, 0) : idxConst(0);
      hLStrB = loadStrideIdx(outRef, bidirectional ? 1 : 0);
      hLStrH = loadStrideIdx(outRef, bidirectional ? 2 : 1);
    }
    mlir::Value cLastOff, cLStrPass, cLStrB, cLStrH;
    if (s.cLast >= 0) {
      const kernelspec::ShapeTableOperandRef outRef{kernelspec::ShapeTableOperandKind::OUTPUT, s.cLast};
      cLastOff = loadOffIdx(numKernelInputs + static_cast<size_t>(s.cLast));
      cLStrPass = bidirectional ? loadStrideIdx(outRef, 0) : idxConst(0);
      cLStrB = loadStrideIdx(outRef, bidirectional ? 1 : 0);
      cLStrH = loadStrideIdx(outRef, bidirectional ? 2 : 1);
    }

    const mlir::Value bid = launch.getBlockIds().x;
    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value c0 = idxConst(0);
    const mlir::Value c1 = idxConst(1);
    const mlir::Value c2 = idxConst(2);
    const mlir::Value c3 = idxConst(3);
    const mlir::Value cBlock = idxConst(blockSize);
    const mlir::Value cSharedMaxH = idxConst(kSharedMaxH);
    const mlir::Value zeroF32 = f32Const(0.0f);

    const mlir::Value batchIdx = parallelDirs
        ? mlir::Value(rewriter.create<mlir::arith::DivUIOp>(loc, bid, c2))
        : bid;
    const mlir::Value wgPassIdx = parallelDirs
        ? mlir::Value(rewriter.create<mlir::arith::RemUIOp>(loc, bid, c2))
        : c0;

    // Uniform number of hidden-unit passes per workgroup so every gpu.barrier is uniform.
    const mlir::Value numJPasses = rewriter.create<mlir::arith::DivUIOp>(
        loc, subIdx(addIdx(hIdx, cBlock), c1), cBlock);
    const mlir::Value useShared = hasScratch
        ? mlir::Value(rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, hIdx, cSharedMaxH))
        : mlir::Value(rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1));

    // Load per-batch seqLen limit if wired (uniform across the workgroup).
    mlir::Value seqLimitI32;
    mlir::Value nonEmptyMask;
    if (hasSeqLenMask) {
      const mlir::Value slAddr = addIdx(slOff, mulIdx(batchIdx, slStrB));
      mlir::Value rawSl = rewriter.create<mlir::memref::LoadOp>(loc, seqLenMem, mlir::ValueRange{slAddr});
      if (seqLenElemTy.isInteger(32)) {
        seqLimitI32 = rawSl;
      } else if (seqLenElemTy.isInteger(64)) {
        seqLimitI32 = rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, rawSl);
      } else if (seqLenElemTy.isF32()) {
        seqLimitI32 = rewriter.create<mlir::arith::FPToSIOp>(loc, i32Ty, rawSl);
      } else {
        mlir::Value f32Sl = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, rawSl);
        seqLimitI32 = rewriter.create<mlir::arith::FPToSIOp>(loc, i32Ty, f32Sl);
      }
      nonEmptyMask = rewriter.create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, i32Const(0), seqLimitI32);
    }

    const mlir::Value xBatchBase = addIdx(xOff, mulIdx(batchIdx, xStrBatch));
    const mlir::Value batchTimesH = mulIdx(batchCountIdx, hIdx);
    const mlir::Value batchRowH = mulIdx(batchIdx, hIdx);

    auto emitPass = [&](mlir::Value passIdx, mlir::Value passIsBackward, bool isSumSecondPass) {
      const mlir::Value wxPassBase = bidirectional ? addIdx(wxOff, mulIdx(passIdx, wxStrPass)) : wxOff;
      const mlir::Value whPassBase = bidirectional ? addIdx(whOff, mulIdx(passIdx, whStrPass)) : whOff;
      const mlir::Value bPassBase =
          (s.bias >= 0) ? (bidirectional ? addIdx(bOff, mulIdx(passIdx, bStrPass)) : bOff) : mlir::Value();
      const mlir::Value wpPassBase =
          hasPeephole ? (bidirectional ? addIdx(wpOff, mulIdx(passIdx, wpStrPass)) : wpOff) : mlir::Value();
      const mlir::Value hIPassBase =
          (s.hInit >= 0)
              ? addIdx(bidirectional ? addIdx(hIOff, mulIdx(passIdx, hIStrPass)) : hIOff, mulIdx(batchIdx, hIStrB))
              : mlir::Value();
      const mlir::Value cIPassBase =
          (s.cInit >= 0)
              ? addIdx(bidirectional ? addIdx(cIOff, mulIdx(passIdx, cIStrPass)) : cIOff, mulIdx(batchIdx, cIStrB))
              : mlir::Value();

      // Scratch ring offsets for fallback when H > 1024 (identical layout to DenseRecurrenceTemplates.h).
      const mlir::Value scPassBase = hasScratch ? mulIdx(mulIdx(passIdx, c3), batchTimesH) : c0;
      auto ringScratchAddr = [&](mlir::Value slot, mlir::Value u) -> mlir::Value {
        return addIdx(scPassBase, addIdx(mulIdx(addIdx(mulIdx(slot, batchCountIdx), batchIdx), hIdx), u));
      };
      auto cScratchAddr = [&](mlir::Value u) -> mlir::Value {
        return addIdx(scPassBase, addIdx(addIdx(mulIdx(c2, batchTimesH), batchRowH), u));
      };
      auto loadHState = [&](mlir::Value slot, mlir::Value u) -> mlir::Value {
        if (!hasScratch) {
          return rewriter.create<mlir::memref::LoadOp>(
              loc, sharedH, mlir::ValueRange{addIdx(mulIdx(slot, cSharedMaxH), u)});
        }
        auto selIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, useShared, true);
        rewriter.setInsertionPointToStart(&selIf.getThenRegion().front());
        mlir::Value vSh = rewriter.create<mlir::memref::LoadOp>(
            loc, sharedH, mlir::ValueRange{addIdx(mulIdx(slot, cSharedMaxH), u)});
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{vSh});
        rewriter.setInsertionPointToStart(&selIf.getElseRegion().front());
        mlir::Value vSc = rewriter.create<mlir::memref::LoadOp>(
            loc, scratchMem, mlir::ValueRange{ringScratchAddr(slot, u)});
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{vSc});
        rewriter.setInsertionPointAfter(selIf);
        return selIf.getResult(0);
      };
      auto storeHState = [&](mlir::Value slot, mlir::Value u, mlir::Value val) {
        if (!hasScratch) {
          rewriter.create<mlir::memref::StoreOp>(
              loc, val, sharedH, mlir::ValueRange{addIdx(mulIdx(slot, cSharedMaxH), u)});
          return;
        }
        auto selIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, useShared, true);
        rewriter.setInsertionPointToStart(&selIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(
            loc, val, sharedH, mlir::ValueRange{addIdx(mulIdx(slot, cSharedMaxH), u)});
        rewriter.setInsertionPointToStart(&selIf.getElseRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, val, scratchMem, mlir::ValueRange{ringScratchAddr(slot, u)});
        rewriter.setInsertionPointAfter(selIf);
      };
      auto loadCState = [&](mlir::Value u) -> mlir::Value {
        if (!hasScratch) {
          return rewriter.create<mlir::memref::LoadOp>(loc, sharedC, mlir::ValueRange{u});
        }
        auto selIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, useShared, true);
        rewriter.setInsertionPointToStart(&selIf.getThenRegion().front());
        mlir::Value vSh = rewriter.create<mlir::memref::LoadOp>(loc, sharedC, mlir::ValueRange{u});
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{vSh});
        rewriter.setInsertionPointToStart(&selIf.getElseRegion().front());
        mlir::Value vSc = rewriter.create<mlir::memref::LoadOp>(
            loc, scratchMem, mlir::ValueRange{cScratchAddr(u)});
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{vSc});
        rewriter.setInsertionPointAfter(selIf);
        return selIf.getResult(0);
      };
      auto storeCState = [&](mlir::Value u, mlir::Value val) {
        if (!hasScratch) {
          rewriter.create<mlir::memref::StoreOp>(loc, val, sharedC, mlir::ValueRange{u});
          return;
        }
        auto selIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, useShared, true);
        rewriter.setInsertionPointToStart(&selIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, val, sharedC, mlir::ValueRange{u});
        rewriter.setInsertionPointToStart(&selIf.getElseRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, val, scratchMem, mlir::ValueRange{cScratchAddr(u)});
        rewriter.setInsertionPointAfter(selIf);
      };

      // Wave 16B: For high-occupancy recurrence, cooperatively scan whTrans[pass, 0..H*4H-1]
      // once per pass into shWhSafe[0] and hInit[0..H-1] into shHSafe[0] so the inner mLoop4
      // runs pure hardware FP32 FMUL+FADD with zero per-iteration S_126 checks or branches.
      const mlir::Value trueI1Init = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      if (useHighOccRecur) {
        const mlir::Value isTid0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, c0);
        auto initSafeIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&initSafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shWhSafe, mlir::ValueRange{c0});
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shHSafe, mlir::ValueRange{c0});
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shHSafe, mlir::ValueRange{c1});
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shHSafe, mlir::ValueRange{c2});
        rewriter.setInsertionPointAfter(initSafeIf);
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value whPassElems = mulIdx(hIdx, fourHIdx);
        const mlir::Value whPassBase0 = mulIdx(passIdx, whPassElems);
        const mlir::Value whPassQuads = mulIdx(hIdx, hIdx);
        const mlir::Value numWhQuadPasses = rewriter.create<mlir::arith::DivUIOp>(
            loc, subIdx(addIdx(whPassQuads, cBlock), c1), cBlock);
        const mlir::Value c4Scan = idxConst(4);
        auto whScan = rewriter.create<mlir::scf::ForOp>(loc, c0, numWhQuadPasses, c1, mlir::ValueRange{trueI1Init});
        rewriter.setInsertionPointToStart(whScan.getBody());
        {
          const mlir::Value qIdx = addIdx(mulIdx(whScan.getInductionVar(), cBlock), tid);
          const mlir::Value inWh =
              rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, qIdx, whPassQuads);
          auto whIf =
              rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{rewriter.getI1Type()}, inWh, /*withElseRegion=*/true);
          rewriter.setInsertionPointToStart(&whIf.getThenRegion().front());
          const mlir::Value qBase = addIdx(whPassBase0, mulIdx(qIdx, c4Scan));
          const mlir::Value u0 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{qBase});
          const mlir::Value u1 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(qBase, c1)});
          const mlir::Value u2 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(qBase, c2)});
          const mlir::Value u3 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(qBase, c3)});
          mlir::Value ok = rewriter.create<mlir::arith::AndIOp>(
              loc, whScan.getRegionIterArg(0), emitIsSafeF32(rewriter, loc, u0, 76u));
          ok = rewriter.create<mlir::arith::AndIOp>(loc, ok, emitIsSafeF32(rewriter, loc, u1, 76u));
          ok = rewriter.create<mlir::arith::AndIOp>(loc, ok, emitIsSafeF32(rewriter, loc, u2, 76u));
          ok = rewriter.create<mlir::arith::AndIOp>(loc, ok, emitIsSafeF32(rewriter, loc, u3, 76u));
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{ok});
          rewriter.setInsertionPointToStart(&whIf.getElseRegion().front());
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{whScan.getRegionIterArg(0)});
          rewriter.setInsertionPointAfter(whIf);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{whIf.getResult(0)});
        }
        rewriter.setInsertionPointAfter(whScan);
        const mlir::Value whUnsafe = rewriter.create<mlir::arith::XOrIOp>(loc, whScan.getResult(0), trueI1Init);
        auto whUnsafeIf = rewriter.create<mlir::scf::IfOp>(loc, whUnsafe, /*withElseRegion=*/false);
        rewriter.setInsertionPointToStart(&whUnsafeIf.getThenRegion().front());
        rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shWhSafe, mlir::ValueRange{c0});
        rewriter.setInsertionPointAfter(whUnsafeIf);
      }

      // Initialize hState(slot=0) and cState in parallel across the workgroup.
      auto initLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, numJPasses, c1);
      rewriter.setInsertionPointToStart(initLoop.getBody());
      {
        const mlir::Value j = addIdx(mulIdx(initLoop.getInductionVar(), cBlock), tid);
        const mlir::Value inH = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, j, hIdx);
        auto guard = rewriter.create<mlir::scf::IfOp>(loc, inH, false);
        rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
        mlir::Value h0 = zeroF32;
        if (s.hInit >= 0) {
          mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
              loc, hInitMem, mlir::ValueRange{addIdx(hIPassBase, mulIdx(j, hIStrH))});
          h0 = widen(raw, hInitElemTy);
        }
        mlir::Value c0v = zeroF32;
        if (s.cInit >= 0) {
          mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(
              loc, cInitMem, mlir::ValueRange{addIdx(cIPassBase, mulIdx(j, cIStrH))});
          c0v = widen(raw, cInitElemTy);
        }
        storeHState(c0, j, h0);
        storeCState(j, c0v);
        if (useHighOccRecur) {
          const mlir::Value h0Unsafe =
              rewriter.create<mlir::arith::XOrIOp>(loc, emitIsSafeF32(rewriter, loc, h0, 76u), trueI1Init);
          auto h0UnsafeIf = rewriter.create<mlir::scf::IfOp>(loc, h0Unsafe, /*withElseRegion=*/false);
          rewriter.setInsertionPointToStart(&h0UnsafeIf.getThenRegion().front());
          rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shHSafe, mlir::ValueRange{c0});
          rewriter.setInsertionPointAfter(h0UnsafeIf);
        }
        rewriter.setInsertionPointAfter(guard);
      }
      rewriter.setInsertionPointAfter(initLoop);
      rewriter.create<mlir::gpu::BarrierOp>(loc);

      // Main time loop: t = 0 .. seqLen - 1.
      auto tLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, seqLenIdx, c1);
      rewriter.setInsertionPointToStart(tLoop.getBody());
      {
        const mlir::Value t = tLoop.getInductionVar();
        const mlir::Value slot = rewriter.create<mlir::arith::RemUIOp>(loc, t, c2);
        const mlir::Value nextSlot = subIdx(c1, slot);
        const mlir::Value tI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, t);

        mlir::Value liveCond;
        if (hasSeqLenMask) {
          liveCond = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, tI32, seqLimitI32);
        }

        // Compute actual time index matching DenseRecurrenceTemplates.h actualTimeOf().
        mlir::Value revTime;
        if (bidirectional && hasSeqLenMask) {
          mlir::Value limMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, seqLimitI32, i32Const(1));
          mlir::Value revI32 = rewriter.create<mlir::arith::SubIOp>(loc, limMinus1, tI32);
          mlir::Value revIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, revI32);
          revTime = rewriter.create<mlir::arith::SelectOp>(loc, liveCond, revIdx, t);
        } else {
          revTime = subIdx(subIdx(seqLenIdx, c1), t);
        }
        const mlir::Value actualT = rewriter.create<mlir::arith::SelectOp>(loc, passIsBackward, revTime, t);
        const mlir::Value xTimeBase = addIdx(xBatchBase, mulIdx(actualT, xStrTime));

        auto emitGateFinalize = [&](mlir::Value j, mlir::Value preI, mlir::Value preF,
                                    mlir::Value preG, mlir::Value preO) {
          const mlir::Value jCol0 = j;
          const mlir::Value jCol1 = addIdx(hIdx, j);
          const mlir::Value jCol2 = addIdx(h2Idx, j);
          const mlir::Value jCol3 = addIdx(h3Idx, j);

          if (s.bias >= 0) {
            const mlir::Value bI = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{addIdx(bPassBase, mulIdx(jCol0, bStrCol))}), biasElemTy);
            const mlir::Value bF = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{addIdx(bPassBase, mulIdx(jCol1, bStrCol))}), biasElemTy);
            const mlir::Value bG = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{addIdx(bPassBase, mulIdx(jCol2, bStrCol))}), biasElemTy);
            const mlir::Value bO = widen(rewriter.create<mlir::memref::LoadOp>(loc, biasMem, mlir::ValueRange{addIdx(bPassBase, mulIdx(jCol3, bStrCol))}), biasElemTy);
            mlir::Value bSafe = rewriter.create<mlir::arith::AndIOp>(loc, emitIsSafeF32(rewriter, loc, preI, 25u), emitIsSafeF32(rewriter, loc, bI, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, preF, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, bF, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, preG, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, bG, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, preO, 25u));
            bSafe = rewriter.create<mlir::arith::AndIOp>(loc, bSafe, emitIsSafeF32(rewriter, loc, bO, 25u));
            auto bIf = rewriter.create<mlir::scf::IfOp>(
                loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, bSafe, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&bIf.getThenRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{
                tagSubnormalFree(rewriter, exactAdd(preI, bI), true),
                tagSubnormalFree(rewriter, exactAdd(preF, bF), true),
                tagSubnormalFree(rewriter, exactAdd(preG, bG), true),
                tagSubnormalFree(rewriter, exactAdd(preO, bO), true),
            });
            rewriter.setInsertionPointToStart(&bIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{
                exactAdd(preI, bI), exactAdd(preF, bF), exactAdd(preG, bG), exactAdd(preO, bO),
            });
            rewriter.setInsertionPointAfter(bIf);
            preI = bIf.getResult(0);
            preF = bIf.getResult(1);
            preG = bIf.getResult(2);
            preO = bIf.getResult(3);
          }

          const mlir::Value cPrev = loadCState(j);
          if (hasPeephole) {
            mlir::Value wpI = widen(rewriter.create<mlir::memref::LoadOp>(loc, wpMem, mlir::ValueRange{addIdx(wpPassBase, mulIdx(jCol0, wpStrCol))}), wpElemTy);
            mlir::Value wpF = widen(rewriter.create<mlir::memref::LoadOp>(loc, wpMem, mlir::ValueRange{addIdx(wpPassBase, mulIdx(jCol1, wpStrCol))}), wpElemTy);
            preI = exactAdd(preI, exactMul(cPrev, wpI));
            preF = exactAdd(preF, exactMul(cPrev, wpF));
          }

          const mlir::Value ig = storeRound(emitActivation(c.gateAct, c.gateAlpha, c.gateBeta, preI));
          const mlir::Value fg = storeRound(emitActivation(c.gateAct, c.gateAlpha, c.gateBeta, preF));
          const mlir::Value cg = storeRound(emitActivation(c.cellAct, c.cellAlpha, c.cellBeta, preG));

          mlir::Value rawState;
          {
            mlir::Value sSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, emitIsSafeF32(rewriter, loc, fg, 76u), emitIsSafeF32(rewriter, loc, cPrev, 76u));
            sSafe = rewriter.create<mlir::arith::AndIOp>(loc, sSafe, emitIsSafeF32(rewriter, loc, ig, 76u));
            sSafe = rewriter.create<mlir::arith::AndIOp>(loc, sSafe, emitIsSafeF32(rewriter, loc, cg, 76u));
            auto sIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, sSafe, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&sIf.getThenRegion().front());
            const mlir::Value p0 = storeRound(tagSubnormalFree(rewriter, exactMul(fg, cPrev), true));
            const mlir::Value p1 = storeRound(tagSubnormalFree(rewriter, exactMul(ig, cg), true));
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tagSubnormalFree(rewriter, exactAdd(p0, p1), true)});
            rewriter.setInsertionPointToStart(&sIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(
                loc, mlir::ValueRange{exactAdd(storeRound(exactMul(fg, cPrev)), storeRound(exactMul(ig, cg)))});
            rewriter.setInsertionPointAfter(sIf);
            rawState = sIf.getResult(0);
          }
          if (prog.hasCellClip) {
            const float clipF = static_cast<float>(c.clipValue);
            rawState = clampF32(rawState, f32Const(-clipF), f32Const(clipF));
          }
          const mlir::Value state = storeRound(rawState);

          if (hasPeephole) {
            mlir::Value wpO = widen(rewriter.create<mlir::memref::LoadOp>(loc, wpMem, mlir::ValueRange{addIdx(wpPassBase, mulIdx(jCol2, wpStrCol))}), wpElemTy);
            preO = exactAdd(preO, exactMul(state, wpO));
          }
          const mlir::Value og = storeRound(emitActivation(c.gateAct, c.gateAlpha, c.gateBeta, preO));
          const mlir::Value activated = prog.hasOutActivation
              ? storeRound(emitActivation(c.outAct, c.outAlpha, c.outBeta, state))
              : state;
          mlir::Value outVal = activated;
          if (prog.hasOutputCombine) {
            const mlir::Value oSafe = rewriter.create<mlir::arith::AndIOp>(
                loc, emitIsSafeF32(rewriter, loc, og, 76u), emitIsSafeF32(rewriter, loc, activated, 76u));
            auto oIf = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty}, oSafe, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&oIf.getThenRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{tagSubnormalFree(rewriter, exactMul(og, activated), true)});
            rewriter.setInsertionPointToStart(&oIf.getElseRegion().front());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{exactMul(og, activated)});
            rewriter.setInsertionPointAfter(oIf);
            outVal = oIf.getResult(0);
          }
          const mlir::Value roundedOut = storeRound(outVal);

          mlir::Value cCarry = state;
          mlir::Value hCarry = roundedOut;
          mlir::Value hStore = roundedOut;
          if (hasSeqLenMask) {
            cCarry = rewriter.create<mlir::arith::SelectOp>(loc, liveCond, state, cPrev);
            hCarry = rewriter.create<mlir::arith::SelectOp>(loc, liveCond, roundedOut, loadHState(slot, j));
            hStore = rewriter.create<mlir::arith::SelectOp>(loc, liveCond, roundedOut, zeroF32);
          }

          storeCState(j, cCarry);
          storeHState(nextSlot, j, hCarry);

          if (s.hSeq >= 0) {
            mlir::Value hAddr;
            if (s.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM) {
              hAddr = addIdx(hSeqOff, addIdx(mulIdx(actualT, hSeqStr0),
                                             addIdx(mulIdx(passIdx, hSeqStr1),
                                                    addIdx(mulIdx(batchIdx, hSeqStr2), mulIdx(j, hSeqStr3)))));
            } else {
              mlir::Value featCoord = j;
              if (s.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT) {
                featCoord = addIdx(j, mulIdx(passIdx, hIdx));
              }
              if (s.dataFormat == kernelspec::DenseRecurrenceDataFormat::NTS) {
                hAddr = addIdx(hSeqOff, addIdx(mulIdx(batchIdx, hSeqStr0),
                                               addIdx(mulIdx(actualT, hSeqStr1), mulIdx(featCoord, hSeqStr2))));
              } else if (s.dataFormat == kernelspec::DenseRecurrenceDataFormat::NST) {
                hAddr = addIdx(hSeqOff, addIdx(mulIdx(batchIdx, hSeqStr0),
                                               addIdx(mulIdx(featCoord, hSeqStr1), mulIdx(actualT, hSeqStr2))));
              } else {
                hAddr = addIdx(hSeqOff, addIdx(mulIdx(actualT, hSeqStr0),
                                               addIdx(mulIdx(batchIdx, hSeqStr1), mulIdx(featCoord, hSeqStr2))));
              }
            }
            mlir::Value toWrite = hStore;
            if (isSumSecondPass) {
              mlir::Value existing = widen(
                  rewriter.create<mlir::memref::LoadOp>(loc, hSeqMem, mlir::ValueRange{hAddr}), hSeqElemTy);
              toWrite = storeRound(exactAdd(existing, hStore));
            }
            rewriter.create<mlir::memref::StoreOp>(loc, narrow(toWrite, hSeqElemTy), hSeqMem, mlir::ValueRange{hAddr});
          }
          return hCarry;
        };

        auto emitStandardJLoop = [&]() {
          auto jLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, numJPasses, c1);
          rewriter.setInsertionPointToStart(jLoop.getBody());
          {
            const mlir::Value j = addIdx(mulIdx(jLoop.getInductionVar(), cBlock), tid);
            const mlir::Value inH = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, j, hIdx);
            auto guard = rewriter.create<mlir::scf::IfOp>(loc, inH, false);
            rewriter.setInsertionPointToStart(&guard.getThenRegion().front());

            const mlir::Value jCol0 = j;
            const mlir::Value jCol1 = addIdx(hIdx, j);
            const mlir::Value jCol2 = addIdx(h2Idx, j);
            const mlir::Value jCol3 = addIdx(h3Idx, j);

            mlir::Value kRes0, kRes1, kRes2, kRes3;
            mlir::Value mRes0, mRes1, mRes2, mRes3;
            if (stageId == 102) {
              // Read precomputed X @ Wx directly (4 unit-stride coalesced floats).
              const mlir::Value wxProjBase = mulIdx(
                  addIdx(mulIdx(addIdx(mulIdx(passIdx, seqLenIdx), actualT), batchCountIdx), batchIdx),
                  fourHIdx);
              kRes0 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol0)});
              kRes1 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol1)});
              kRes2 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol2)});
              kRes3 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol3)});

              // h-side contraction over m = 0 .. H - 1 reading 4-gate-interleaved [pass, H, H, 4] whTransMem.
              const mlir::Value whJBase = mulIdx(addIdx(mulIdx(mulIdx(passIdx, hIdx), hIdx), j), idxConst(4));
              const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
              auto mLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, c0, hIdx, c1, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32, trueI1});
              rewriter.setInsertionPointToStart(mLoop.getBody());
              {
                const mlir::Value m = mLoop.getInductionVar();
                const mlir::Value hm = loadHState(slot, m);
                const mlir::Value rowAddr = addIdx(whJBase, mulIdx(m, fourHIdx));
                const mlir::Value u0 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{rowAddr});
                const mlir::Value u1 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c1)});
                const mlir::Value u2 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c2)});
                const mlir::Value u3 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c3)});
                mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
                    loc, mLoop.getRegionIterArgs()[4], emitIsSafeF32(rewriter, loc, hm, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u0, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u1, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u2, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u3, 76u));
                auto safeIf = rewriter.create<mlir::scf::IfOp>(
                    loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, iterSafe, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
                {
                  const mlir::Value r0 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[0], tagSubnormalFree(rewriter, exactMul(hm, u0), true)), true);
                  const mlir::Value r1 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[1], tagSubnormalFree(rewriter, exactMul(hm, u1), true)), true);
                  const mlir::Value r2 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[2], tagSubnormalFree(rewriter, exactMul(hm, u2), true)), true);
                  const mlir::Value r3 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[3], tagSubnormalFree(rewriter, exactMul(hm, u3), true)), true);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{r0, r1, r2, r3});
                }
                rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
                {
                  auto slotLoop = rewriter.create<mlir::scf::ForOp>(
                      loc, c0, idxConst(4), c1,
                      mlir::ValueRange{mLoop.getRegionIterArgs()[0], mLoop.getRegionIterArgs()[1],
                                       mLoop.getRegionIterArgs()[2], mLoop.getRegionIterArgs()[3]});
                  rewriter.setInsertionPointToStart(slotLoop.getBody());
                  const mlir::Value gIdx = slotLoop.getInductionVar();
                  const mlir::Value is0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c0);
                  const mlir::Value is1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c1);
                  const mlir::Value is2 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c2);
                  const mlir::Value is3 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c3);
                  auto pick4 = [&](mlir::Value v0, mlir::Value v1, mlir::Value v2, mlir::Value v3) -> mlir::Value {
                    mlir::Value s = rewriter.create<mlir::arith::SelectOp>(loc, is1, v1, v0);
                    s = rewriter.create<mlir::arith::SelectOp>(loc, is2, v2, s);
                    return rewriter.create<mlir::arith::SelectOp>(loc, is3, v3, s);
                  };
                  const mlir::Value uSel = pick4(u0, u1, u2, u3);
                  const mlir::Value a0 = slotLoop.getRegionIterArg(0);
                  const mlir::Value a1 = slotLoop.getRegionIterArg(1);
                  const mlir::Value a2 = slotLoop.getRegionIterArg(2);
                  const mlir::Value a3 = slotLoop.getRegionIterArg(3);
                  const mlir::Value accSel = pick4(a0, a1, a2, a3);
                  const mlir::Value sum = exactAdd(accSel, exactMul(hm, uSel));
                  const mlir::Value n0 = rewriter.create<mlir::arith::SelectOp>(loc, is0, sum, a0);
                  const mlir::Value n1 = rewriter.create<mlir::arith::SelectOp>(loc, is1, sum, a1);
                  const mlir::Value n2 = rewriter.create<mlir::arith::SelectOp>(loc, is2, sum, a2);
                  const mlir::Value n3 = rewriter.create<mlir::arith::SelectOp>(loc, is3, sum, a3);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
                  rewriter.setInsertionPointAfter(slotLoop);
                  rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
                }
                rewriter.setInsertionPointAfter(safeIf);
                rewriter.create<mlir::scf::YieldOp>(
                    loc, mlir::ValueRange{safeIf.getResult(0), safeIf.getResult(1), safeIf.getResult(2), safeIf.getResult(3),
                                          iterSafe});
              }
              rewriter.setInsertionPointAfter(mLoop);
              mRes0 = mLoop.getResult(0);
              mRes1 = mLoop.getResult(1);
              mRes2 = mLoop.getResult(2);
              mRes3 = mLoop.getResult(3);
            } else {
              const mlir::Value wxCol0 = addIdx(wxPassBase, mulIdx(jCol0, wxStrCol));
              const mlir::Value wxCol1 = addIdx(wxPassBase, mulIdx(jCol1, wxStrCol));
              const mlir::Value wxCol2 = addIdx(wxPassBase, mulIdx(jCol2, wxStrCol));
              const mlir::Value wxCol3 = addIdx(wxPassBase, mulIdx(jCol3, wxStrCol));
              const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);

              // x-side contraction over k = 0 .. nIn - 1 for all 4 gates in one pass (S_126 HW FP32).
              auto kLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, c0, nInIdx, c1, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32, trueI1});
              rewriter.setInsertionPointToStart(kLoop.getBody());
              {
                const mlir::Value k = kLoop.getInductionVar();
                const mlir::Value xk = widen(
                    rewriter.create<mlir::memref::LoadOp>(loc, xMem, mlir::ValueRange{addIdx(xTimeBase, mulIdx(k, xStrFeat))}),
                    xElemTy);
                const mlir::Value kOff = mulIdx(k, wxStrK);
                const mlir::Value w0 = widen(rewriter.create<mlir::memref::LoadOp>(loc, wxMem, mlir::ValueRange{addIdx(wxCol0, kOff)}), wxElemTy);
                const mlir::Value w1 = widen(rewriter.create<mlir::memref::LoadOp>(loc, wxMem, mlir::ValueRange{addIdx(wxCol1, kOff)}), wxElemTy);
                const mlir::Value w2 = widen(rewriter.create<mlir::memref::LoadOp>(loc, wxMem, mlir::ValueRange{addIdx(wxCol2, kOff)}), wxElemTy);
                const mlir::Value w3 = widen(rewriter.create<mlir::memref::LoadOp>(loc, wxMem, mlir::ValueRange{addIdx(wxCol3, kOff)}), wxElemTy);
                mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
                    loc, kLoop.getRegionIterArgs()[4], emitIsSafeF32(rewriter, loc, xk, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, w0, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, w1, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, w2, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, w3, 76u));
                auto safeIf = rewriter.create<mlir::scf::IfOp>(
                    loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, iterSafe, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
                {
                  const mlir::Value a0 = tagSubnormalFree(
                      rewriter, exactAdd(kLoop.getRegionIterArgs()[0], tagSubnormalFree(rewriter, exactMul(xk, w0), true)), true);
                  const mlir::Value a1 = tagSubnormalFree(
                      rewriter, exactAdd(kLoop.getRegionIterArgs()[1], tagSubnormalFree(rewriter, exactMul(xk, w1), true)), true);
                  const mlir::Value a2 = tagSubnormalFree(
                      rewriter, exactAdd(kLoop.getRegionIterArgs()[2], tagSubnormalFree(rewriter, exactMul(xk, w2), true)), true);
                  const mlir::Value a3 = tagSubnormalFree(
                      rewriter, exactAdd(kLoop.getRegionIterArgs()[3], tagSubnormalFree(rewriter, exactMul(xk, w3), true)), true);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{a0, a1, a2, a3});
                }
                rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
                {
                  auto slotLoop = rewriter.create<mlir::scf::ForOp>(
                      loc, c0, idxConst(4), c1,
                      mlir::ValueRange{kLoop.getRegionIterArgs()[0], kLoop.getRegionIterArgs()[1],
                                       kLoop.getRegionIterArgs()[2], kLoop.getRegionIterArgs()[3]});
                  rewriter.setInsertionPointToStart(slotLoop.getBody());
                  const mlir::Value gIdx = slotLoop.getInductionVar();
                  const mlir::Value is0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c0);
                  const mlir::Value is1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c1);
                  const mlir::Value is2 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c2);
                  const mlir::Value is3 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c3);
                  auto pick4 = [&](mlir::Value v0, mlir::Value v1, mlir::Value v2, mlir::Value v3) -> mlir::Value {
                    mlir::Value s = rewriter.create<mlir::arith::SelectOp>(loc, is1, v1, v0);
                    s = rewriter.create<mlir::arith::SelectOp>(loc, is2, v2, s);
                    return rewriter.create<mlir::arith::SelectOp>(loc, is3, v3, s);
                  };
                  const mlir::Value wSel = pick4(w0, w1, w2, w3);
                  const mlir::Value a0 = slotLoop.getRegionIterArg(0);
                  const mlir::Value a1 = slotLoop.getRegionIterArg(1);
                  const mlir::Value a2 = slotLoop.getRegionIterArg(2);
                  const mlir::Value a3 = slotLoop.getRegionIterArg(3);
                  const mlir::Value sum = exactAdd(pick4(a0, a1, a2, a3), exactMul(xk, wSel));
                  const mlir::Value n0 = rewriter.create<mlir::arith::SelectOp>(loc, is0, sum, a0);
                  const mlir::Value n1 = rewriter.create<mlir::arith::SelectOp>(loc, is1, sum, a1);
                  const mlir::Value n2 = rewriter.create<mlir::arith::SelectOp>(loc, is2, sum, a2);
                  const mlir::Value n3 = rewriter.create<mlir::arith::SelectOp>(loc, is3, sum, a3);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
                  rewriter.setInsertionPointAfter(slotLoop);
                  rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
                }
                rewriter.setInsertionPointAfter(safeIf);
                rewriter.create<mlir::scf::YieldOp>(
                    loc, mlir::ValueRange{safeIf.getResult(0), safeIf.getResult(1), safeIf.getResult(2), safeIf.getResult(3),
                                          iterSafe});
              }
              rewriter.setInsertionPointAfter(kLoop);
              kRes0 = kLoop.getResult(0);
              kRes1 = kLoop.getResult(1);
              kRes2 = kLoop.getResult(2);
              kRes3 = kLoop.getResult(3);

              const mlir::Value whCol0 = addIdx(whPassBase, mulIdx(jCol0, whStrCol));
              const mlir::Value whCol1 = addIdx(whPassBase, mulIdx(jCol1, whStrCol));
              const mlir::Value whCol2 = addIdx(whPassBase, mulIdx(jCol2, whStrCol));
              const mlir::Value whCol3 = addIdx(whPassBase, mulIdx(jCol3, whStrCol));

              // h-side contraction over m = 0 .. H - 1 for all 4 gates in one pass (S_126 HW FP32).
              auto mLoop = rewriter.create<mlir::scf::ForOp>(
                  loc, c0, hIdx, c1, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32, trueI1});
              rewriter.setInsertionPointToStart(mLoop.getBody());
              {
                const mlir::Value m = mLoop.getInductionVar();
                const mlir::Value hm = loadHState(slot, m);
                const mlir::Value mOff = mulIdx(m, whStrM);
                const mlir::Value u0 = widen(rewriter.create<mlir::memref::LoadOp>(loc, whMem, mlir::ValueRange{addIdx(whCol0, mOff)}), whElemTy);
                const mlir::Value u1 = widen(rewriter.create<mlir::memref::LoadOp>(loc, whMem, mlir::ValueRange{addIdx(whCol1, mOff)}), whElemTy);
                const mlir::Value u2 = widen(rewriter.create<mlir::memref::LoadOp>(loc, whMem, mlir::ValueRange{addIdx(whCol2, mOff)}), whElemTy);
                const mlir::Value u3 = widen(rewriter.create<mlir::memref::LoadOp>(loc, whMem, mlir::ValueRange{addIdx(whCol3, mOff)}), whElemTy);
                mlir::Value iterSafe = rewriter.create<mlir::arith::AndIOp>(
                    loc, mLoop.getRegionIterArgs()[4], emitIsSafeF32(rewriter, loc, hm, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u0, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u1, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u2, 76u));
                iterSafe = rewriter.create<mlir::arith::AndIOp>(loc, iterSafe, emitIsSafeF32(rewriter, loc, u3, 76u));
                auto safeIf = rewriter.create<mlir::scf::IfOp>(
                    loc, mlir::TypeRange{f32Ty, f32Ty, f32Ty, f32Ty}, iterSafe, /*withElseRegion=*/true);
                rewriter.setInsertionPointToStart(&safeIf.getThenRegion().front());
                {
                  const mlir::Value r0 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[0], tagSubnormalFree(rewriter, exactMul(hm, u0), true)), true);
                  const mlir::Value r1 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[1], tagSubnormalFree(rewriter, exactMul(hm, u1), true)), true);
                  const mlir::Value r2 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[2], tagSubnormalFree(rewriter, exactMul(hm, u2), true)), true);
                  const mlir::Value r3 = tagSubnormalFree(
                      rewriter, exactAdd(mLoop.getRegionIterArgs()[3], tagSubnormalFree(rewriter, exactMul(hm, u3), true)), true);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{r0, r1, r2, r3});
                }
                rewriter.setInsertionPointToStart(&safeIf.getElseRegion().front());
                {
                  auto slotLoop = rewriter.create<mlir::scf::ForOp>(
                      loc, c0, idxConst(4), c1,
                      mlir::ValueRange{mLoop.getRegionIterArgs()[0], mLoop.getRegionIterArgs()[1],
                                       mLoop.getRegionIterArgs()[2], mLoop.getRegionIterArgs()[3]});
                  rewriter.setInsertionPointToStart(slotLoop.getBody());
                  const mlir::Value gIdx = slotLoop.getInductionVar();
                  const mlir::Value is0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c0);
                  const mlir::Value is1 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c1);
                  const mlir::Value is2 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c2);
                  const mlir::Value is3 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, gIdx, c3);
                  auto pick4 = [&](mlir::Value v0, mlir::Value v1, mlir::Value v2, mlir::Value v3) -> mlir::Value {
                    mlir::Value s = rewriter.create<mlir::arith::SelectOp>(loc, is1, v1, v0);
                    s = rewriter.create<mlir::arith::SelectOp>(loc, is2, v2, s);
                    return rewriter.create<mlir::arith::SelectOp>(loc, is3, v3, s);
                  };
                  const mlir::Value uSel = pick4(u0, u1, u2, u3);
                  const mlir::Value a0 = slotLoop.getRegionIterArg(0);
                  const mlir::Value a1 = slotLoop.getRegionIterArg(1);
                  const mlir::Value a2 = slotLoop.getRegionIterArg(2);
                  const mlir::Value a3 = slotLoop.getRegionIterArg(3);
                  const mlir::Value sum = exactAdd(pick4(a0, a1, a2, a3), exactMul(hm, uSel));
                  const mlir::Value n0 = rewriter.create<mlir::arith::SelectOp>(loc, is0, sum, a0);
                  const mlir::Value n1 = rewriter.create<mlir::arith::SelectOp>(loc, is1, sum, a1);
                  const mlir::Value n2 = rewriter.create<mlir::arith::SelectOp>(loc, is2, sum, a2);
                  const mlir::Value n3 = rewriter.create<mlir::arith::SelectOp>(loc, is3, sum, a3);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{n0, n1, n2, n3});
                  rewriter.setInsertionPointAfter(slotLoop);
                  rewriter.create<mlir::scf::YieldOp>(loc, slotLoop.getResults());
                }
                rewriter.setInsertionPointAfter(safeIf);
                rewriter.create<mlir::scf::YieldOp>(
                    loc, mlir::ValueRange{safeIf.getResult(0), safeIf.getResult(1), safeIf.getResult(2), safeIf.getResult(3),
                                          iterSafe});
              }
              rewriter.setInsertionPointAfter(mLoop);
              mRes0 = mLoop.getResult(0);
              mRes1 = mLoop.getResult(1);
              mRes2 = mLoop.getResult(2);
              mRes3 = mLoop.getResult(3);
            }

            emitGateFinalize(j, exactAdd(kRes0, mRes0), exactAdd(kRes1, mRes1),
                             exactAdd(kRes2, mRes2), exactAdd(kRes3, mRes3));
            rewriter.setInsertionPointAfter(guard);
          }
          rewriter.setInsertionPointAfter(jLoop);
        };

        if (useHighOccRecur) {
          // Wave 40: 256-thread 4-gate-per-thread register-blocked recurrence with hoisted
          // workgroup-uniform S_126 safety (shWhSafe + 3-slot shHSafe ring buffer -> 1 barrier
          // per timestep, zero sharedGates smem, 4x less sharedH traffic, 4x ILP, 255 regs/thread).
          auto emitHighOccShared = [&]() {
            const mlir::Value slotShBase = mulIdx(slot, cSharedMaxH);
            const mlir::Value wxProjBase = mulIdx(
                addIdx(mulIdx(addIdx(mulIdx(passIdx, seqLenIdx), actualT), batchCountIdx), batchIdx),
                fourHIdx);
            const mlir::Value whPassBase = mulIdx(mulIdx(passIdx, hIdx), hIdx);
            const mlir::Value c4 = idxConst(4);
            const mlir::Value c8 = idxConst(8);
            const mlir::Value hFloor8 = mulIdx(rewriter.create<mlir::arith::DivUIOp>(loc, hIdx, c8), c8);
            const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);

            const mlir::Value safeSlotCur = rewriter.create<mlir::arith::RemUIOp>(loc, t, c3);
            const mlir::Value safeSlotNext = rewriter.create<mlir::arith::RemUIOp>(loc, addIdx(t, c1), c3);
            const mlir::Value safeSlotClear = rewriter.create<mlir::arith::RemUIOp>(loc, addIdx(t, c2), c3);

            const mlir::Value isTid0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, c0);
            auto clearFutureIf = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
            rewriter.setInsertionPointToStart(&clearFutureIf.getThenRegion().front());
            rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shHSafe, mlir::ValueRange{safeSlotClear});
            rewriter.setInsertionPointAfter(clearFutureIf);

            const mlir::Value whSafeOk = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne,
                rewriter.create<mlir::memref::LoadOp>(loc, shWhSafe, mlir::ValueRange{c0}), i32Const(0));
            const mlir::Value hSafeOk = rewriter.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne,
                rewriter.create<mlir::memref::LoadOp>(loc, shHSafe, mlir::ValueRange{safeSlotCur}), i32Const(0));
            const mlir::Value stepSafe = rewriter.create<mlir::arith::AndIOp>(loc, whSafeOk, hSafeOk);

            auto jLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, numJPasses, c1);
            rewriter.setInsertionPointToStart(jLoop.getBody());
            {
              const mlir::Value j = addIdx(mulIdx(jLoop.getInductionVar(), cBlock), tid);
              const mlir::Value inH =
                  rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, j, hIdx);
              auto jGuard = rewriter.create<mlir::scf::IfOp>(loc, inH, false);
              rewriter.setInsertionPointToStart(&jGuard.getThenRegion().front());

              const mlir::Value jCol0 = j;
              const mlir::Value jCol1 = addIdx(hIdx, j);
              const mlir::Value jCol2 = addIdx(h2Idx, j);
              const mlir::Value jCol3 = addIdx(h3Idx, j);
              const mlir::Value whJBase = mulIdx(addIdx(whPassBase, j), c4);

              const std::array<mlir::Type, 4> fourF32{f32Ty, f32Ty, f32Ty, f32Ty};
              auto safeStepIf = rewriter.create<mlir::scf::IfOp>(loc, fourF32, stepSafe, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&safeStepIf.getThenRegion().front());
              {
                // Wave 48: 8-way unrolled hoisted-load mLoop8 reading 4-gate-interleaved [pass, H, H, 4]
                // whTransMem: issues all 8 sharedH + 32 contiguous whTrans loads (LDG.E.128 vectorizable)
                // BEFORE the first FMUL+FADD so 8x more L2 requests overlap simultaneously while preserving
                // exact sequential m = 0..H-1 accumulation order (0-ULP bit-exact).
                auto mLoop8 = rewriter.create<mlir::scf::ForOp>(
                    loc, c0, hFloor8, c8, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32});
                rewriter.setInsertionPointToStart(mLoop8.getBody());
                {
                  const mlir::Value m = mLoop8.getInductionVar();
                  const mlir::Value hBase = addIdx(slotShBase, m);
                  mlir::Value hm[8];
                  for (int u = 0; u < 8; ++u) {
                    const mlir::Value hIdxU = (u == 0) ? hBase : addIdx(hBase, idxConst(u));
                    hm[u] = rewriter.create<mlir::memref::LoadOp>(loc, sharedH, mlir::ValueRange{hIdxU});
                  }
                  mlir::Value rowBase = addIdx(whJBase, mulIdx(m, fourHIdx));
                  mlir::Value w[8][4];
                  for (int u = 0; u < 8; ++u) {
                    if (u > 0) rowBase = addIdx(rowBase, fourHIdx);
                    w[u][0] = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{rowBase});
                    w[u][1] = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowBase, c1)});
                    w[u][2] = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowBase, c2)});
                    w[u][3] = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowBase, c3)});
                  }
                  mlir::Value a0 = mLoop8.getRegionIterArg(0);
                  mlir::Value a1 = mLoop8.getRegionIterArg(1);
                  mlir::Value a2 = mLoop8.getRegionIterArg(2);
                  mlir::Value a3 = mLoop8.getRegionIterArg(3);
                  for (int u = 0; u < 8; ++u) {
                    a0 = tagSubnormalFree(rewriter, exactAdd(a0, tagSubnormalFree(rewriter, exactMul(hm[u], w[u][0]), true)), true);
                    a1 = tagSubnormalFree(rewriter, exactAdd(a1, tagSubnormalFree(rewriter, exactMul(hm[u], w[u][1]), true)), true);
                    a2 = tagSubnormalFree(rewriter, exactAdd(a2, tagSubnormalFree(rewriter, exactMul(hm[u], w[u][2]), true)), true);
                    a3 = tagSubnormalFree(rewriter, exactAdd(a3, tagSubnormalFree(rewriter, exactMul(hm[u], w[u][3]), true)), true);
                  }
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{a0, a1, a2, a3});
                }
                rewriter.setInsertionPointAfter(mLoop8);

                auto mLoopTail = rewriter.create<mlir::scf::ForOp>(
                    loc, hFloor8, hIdx, c1, mLoop8.getResults());
                rewriter.setInsertionPointToStart(mLoopTail.getBody());
                {
                  const mlir::Value m = mLoopTail.getInductionVar();
                  const mlir::Value hm = rewriter.create<mlir::memref::LoadOp>(
                      loc, sharedH, mlir::ValueRange{addIdx(slotShBase, m)});
                  const mlir::Value rowAddr = addIdx(whJBase, mulIdx(m, fourHIdx));
                  const mlir::Value w0 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{rowAddr});
                  const mlir::Value w1 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c1)});
                  const mlir::Value w2 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c2)});
                  const mlir::Value w3 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c3)});
                  const mlir::Value a0 = tagSubnormalFree(rewriter, exactAdd(mLoopTail.getRegionIterArg(0), tagSubnormalFree(rewriter, exactMul(hm, w0), true)), true);
                  const mlir::Value a1 = tagSubnormalFree(rewriter, exactAdd(mLoopTail.getRegionIterArg(1), tagSubnormalFree(rewriter, exactMul(hm, w1), true)), true);
                  const mlir::Value a2 = tagSubnormalFree(rewriter, exactAdd(mLoopTail.getRegionIterArg(2), tagSubnormalFree(rewriter, exactMul(hm, w2), true)), true);
                  const mlir::Value a3 = tagSubnormalFree(rewriter, exactAdd(mLoopTail.getRegionIterArg(3), tagSubnormalFree(rewriter, exactMul(hm, w3), true)), true);
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{a0, a1, a2, a3});
                }
                rewriter.setInsertionPointAfter(mLoopTail);
                rewriter.create<mlir::scf::YieldOp>(loc, mLoopTail.getResults());
              }
              rewriter.setInsertionPointToStart(&safeStepIf.getElseRegion().front());
              {
                auto mLoopSlow = rewriter.create<mlir::scf::ForOp>(
                    loc, c0, hIdx, c1, mlir::ValueRange{zeroF32, zeroF32, zeroF32, zeroF32});
                rewriter.setInsertionPointToStart(mLoopSlow.getBody());
                {
                  const mlir::Value m = mLoopSlow.getInductionVar();
                  const mlir::Value hm = rewriter.create<mlir::memref::LoadOp>(
                      loc, sharedH, mlir::ValueRange{addIdx(slotShBase, m)});
                  const mlir::Value rowAddr = addIdx(whJBase, mulIdx(m, fourHIdx));
                  const mlir::Value w0 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{rowAddr});
                  const mlir::Value w1 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c1)});
                  const mlir::Value w2 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c2)});
                  const mlir::Value w3 = rewriter.create<mlir::memref::LoadOp>(loc, whTransMem, mlir::ValueRange{addIdx(rowAddr, c3)});
                  const mlir::Value a0 = exactAdd(mLoopSlow.getRegionIterArg(0), exactMul(hm, w0));
                  const mlir::Value a1 = exactAdd(mLoopSlow.getRegionIterArg(1), exactMul(hm, w1));
                  const mlir::Value a2 = exactAdd(mLoopSlow.getRegionIterArg(2), exactMul(hm, w2));
                  const mlir::Value a3 = exactAdd(mLoopSlow.getRegionIterArg(3), exactMul(hm, w3));
                  rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{a0, a1, a2, a3});
                }
                rewriter.setInsertionPointAfter(mLoopSlow);
                rewriter.create<mlir::scf::YieldOp>(loc, mLoopSlow.getResults());
              }
              rewriter.setInsertionPointAfter(safeStepIf);

              const mlir::Value wx0 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol0)});
              const mlir::Value wx1 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol1)});
              const mlir::Value wx2 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol2)});
              const mlir::Value wx3 = rewriter.create<mlir::memref::LoadOp>(loc, wxProjMem, mlir::ValueRange{addIdx(wxProjBase, jCol3)});
              const mlir::Value m0 = safeStepIf.getResult(0);
              const mlir::Value m1 = safeStepIf.getResult(1);
              const mlir::Value m2 = safeStepIf.getResult(2);
              const mlir::Value m3 = safeStepIf.getResult(3);
              mlir::Value pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, emitIsSafeF32(rewriter, loc, wx0, 25u), emitIsSafeF32(rewriter, loc, m0, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, wx1, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, m1, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, wx2, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, m2, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, wx3, 25u));
              pgSafe = rewriter.create<mlir::arith::AndIOp>(loc, pgSafe, emitIsSafeF32(rewriter, loc, m3, 25u));
              auto pgIf = rewriter.create<mlir::scf::IfOp>(loc, fourF32, pgSafe, /*withElseRegion=*/true);
              rewriter.setInsertionPointToStart(&pgIf.getThenRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{
                  tagSubnormalFree(rewriter, exactAdd(wx0, m0), true),
                  tagSubnormalFree(rewriter, exactAdd(wx1, m1), true),
                  tagSubnormalFree(rewriter, exactAdd(wx2, m2), true),
                  tagSubnormalFree(rewriter, exactAdd(wx3, m3), true),
              });
              rewriter.setInsertionPointToStart(&pgIf.getElseRegion().front());
              rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{
                  exactAdd(wx0, m0), exactAdd(wx1, m1), exactAdd(wx2, m2), exactAdd(wx3, m3),
              });
              rewriter.setInsertionPointAfter(pgIf);

              const mlir::Value hCarry = emitGateFinalize(
                  j, pgIf.getResult(0), pgIf.getResult(1), pgIf.getResult(2), pgIf.getResult(3));
              const mlir::Value hCarryUnsafe =
                  rewriter.create<mlir::arith::XOrIOp>(loc, emitIsSafeF32(rewriter, loc, hCarry, 76u), trueI1);
              auto hCarryUnsafeIf = rewriter.create<mlir::scf::IfOp>(loc, hCarryUnsafe, /*withElseRegion=*/false);
              rewriter.setInsertionPointToStart(&hCarryUnsafeIf.getThenRegion().front());
              rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shHSafe, mlir::ValueRange{safeSlotNext});
              rewriter.setInsertionPointAfter(hCarryUnsafeIf);
              rewriter.setInsertionPointAfter(jGuard);
            }
            rewriter.setInsertionPointAfter(jLoop);
          };

          if (hasScratch) {
            auto shIf = rewriter.create<mlir::scf::IfOp>(loc, useShared, /*withElseRegion=*/true);
            rewriter.setInsertionPointToStart(&shIf.getThenRegion().front());
            emitHighOccShared();
            rewriter.setInsertionPointToStart(&shIf.getElseRegion().front());
            emitStandardJLoop();
            rewriter.setInsertionPointAfter(shIf);
          } else {
            emitHighOccShared();
          }
        } else {
          emitStandardJLoop();
        }
        // Uniform workgroup barrier before next timestep reads nextSlot.
        rewriter.create<mlir::gpu::BarrierOp>(loc);
      }
      rewriter.setInsertionPointAfter(tLoop);

      // Write final hLast / cLast if requested.
      if (s.hLast >= 0 || s.cLast >= 0) {
        const mlir::Value finalSlot = rewriter.create<mlir::arith::RemUIOp>(loc, seqLenIdx, c2);
        const mlir::Value hLPassBase =
            (s.hLast >= 0)
                ? addIdx(bidirectional ? addIdx(hLastOff, mulIdx(passIdx, hLStrPass)) : hLastOff,
                         mulIdx(batchIdx, hLStrB))
                : mlir::Value();
        const mlir::Value cLPassBase =
            (s.cLast >= 0)
                ? addIdx(bidirectional ? addIdx(cLastOff, mulIdx(passIdx, cLStrPass)) : cLastOff,
                         mulIdx(batchIdx, cLStrB))
                : mlir::Value();
        auto outLoop = rewriter.create<mlir::scf::ForOp>(loc, c0, numJPasses, c1);
        rewriter.setInsertionPointToStart(outLoop.getBody());
        {
          const mlir::Value j = addIdx(mulIdx(outLoop.getInductionVar(), cBlock), tid);
          const mlir::Value inH = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, j, hIdx);
          auto guard = rewriter.create<mlir::scf::IfOp>(loc, inH, false);
          rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
          if (s.hLast >= 0) {
            mlir::Value fH = loadHState(finalSlot, j);
            if (hasSeqLenMask) {
              fH = rewriter.create<mlir::arith::SelectOp>(loc, nonEmptyMask, fH, zeroF32);
            }
            rewriter.create<mlir::memref::StoreOp>(
                loc, narrow(fH, hLastElemTy), hLastMem, mlir::ValueRange{addIdx(hLPassBase, mulIdx(j, hLStrH))});
          }
          if (s.cLast >= 0) {
            mlir::Value fC = loadCState(j);
            if (hasSeqLenMask) {
              fC = rewriter.create<mlir::arith::SelectOp>(loc, nonEmptyMask, fC, zeroF32);
            }
            rewriter.create<mlir::memref::StoreOp>(
                loc, narrow(fC, cLastElemTy), cLastMem, mlir::ValueRange{addIdx(cLPassBase, mulIdx(j, cLStrH))});
          }
          rewriter.setInsertionPointAfter(guard);
        }
        rewriter.setInsertionPointAfter(outLoop);
      }
    };

    if (parallelDirs) {
      const mlir::Value isBwdPass =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, wgPassIdx, c0);
      emitPass(wgPassIdx, isBwdPass, false);
    } else if (bidirectional) {
      // BIDIRECTIONAL_SUM: run forward pass 0 then backward pass 1 in the same workgroup (race-free hSeq +=).
      const mlir::Value falseI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 1);
      const mlir::Value trueI1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      emitPass(c0, falseI1, false);
      rewriter.create<mlir::gpu::BarrierOp>(loc);
      emitPass(c1, trueI1, true);
    } else {
      const mlir::Value isBwd = rewriter.create<mlir::arith::ConstantIntOp>(loc, backward ? 1 : 0, 1);
      emitPass(c0, isBwd, false);
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Dedicated single-pass SPIR-V lowering for `fused_rope` (and `rope`):
/// 1 workgroup per (batch, seq, head). Threads `0..halfDims-1` rotate one
/// (d0, d1) pair each using hardware-f64 invFreq + a single `emitSinCosF32FastF64`
/// call (eliminating redundant per-element sin/cos and pow/div); threads
/// `halfDims..activeThreads-1` directly copy the unrotated tail `d >= rotaryDims`
/// with zero trig work (skipping 75% of Qwen3.5's head dims!).
class VulkanFusedRopeToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanFusedRopeToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kVulkanRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr || cached->dispatch.kind != kernelspec::RowProgramKind::ROTATION) return mlir::failure();
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    const kernelspec::KernelStages& stages = cached->stages;
    VulkanFusedRopePlan plan;
    if (!planVulkanFusedRope(d, stages, 0, d.slot.device, plan)) return mlir::failure();

    const kernelspec::RotationContract& c = d.rotation;
    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != numInputs + numOutputs + 1) return mlir::failure();

    auto check1DFloat = [](mlir::Value v) -> mlir::FloatType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      if (!mt || mt.getRank() != 1) return {};
      auto ft = llvm::dyn_cast<mlir::FloatType>(mt.getElementType());
      if (!ft || (ft.getWidth() != 16 && ft.getWidth() != 32)) return {};
      return ft;
    };

    mlir::Value dataMem = func.getArgument(static_cast<unsigned>(c.dataInput));
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(numInputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs));
    const mlir::FloatType dataElemTy = check1DFloat(dataMem);
    const mlir::FloatType outElemTy = check1DFloat(outMem);
    if (!dataElemTy || !outElemTy) return mlir::failure();

    mlir::Value posMem;
    mlir::Type posElemTy;
    if (c.positionInput >= 0) {
      posMem = func.getArgument(static_cast<unsigned>(c.positionInput));
      auto mt = llvm::dyn_cast<mlir::MemRefType>(posMem.getType());
      if (!mt || mt.getRank() != 1) return mlir::failure();
      posElemTy = mt.getElementType();
    }

    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f64Ty = rewriter.getF64Type();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto f32Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(v)));
    };
    auto f64Const = [&](double v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f64Ty, v));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto divIdx = [&](mlir::Value a, int64_t dv) -> mlir::Value {
      return rewriter.create<mlir::arith::DivUIOp>(loc, a, idxConst(dv));
    };
    auto remIdx = [&](mlir::Value a, int64_t dv) -> mlir::Value {
      return rewriter.create<mlir::arith::RemUIOp>(loc, a, idxConst(dv));
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), raw);
    };
    auto widen = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, v));
    };
    auto narrow = [&](mlir::Value v, mlir::FloatType ty) -> mlir::Value {
      return ty == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, ty);
    };
    auto strideOff = [&](mlir::Value base, const std::vector<LongType>& st,
                         const std::vector<mlir::Value>& coords) -> mlir::Value {
      mlir::Value acc = base;
      for (size_t i = 0; i < coords.size(); ++i) {
        if (st[i] == 0) continue;
        mlir::Value term = st[i] == 1 ? coords[i] : mulIdx(coords[i], idxConst(st[i]));
        acc = addIdx(acc, term);
      }
      return acc;
    };

    const auto& dataStrides = d.slot.inputs[static_cast<size_t>(c.dataInput)].strides;
    const auto& outStrides = d.slot.outputs[0].strides;

    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(plan.gridX), plan.blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value bx = launch.getBlockIds().x;
    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value hIdx = remIdx(bx, plan.heads);
    const mlir::Value bs = divIdx(bx, plan.heads);
    const mlir::Value sIdx = remIdx(bs, plan.seq);
    const mlir::Value bIdx = plan.batch == 1 ? idxConst(0) : divIdx(bs, plan.seq);

    const mlir::Value dataBase = strideOff(loadArgOffset(c.dataInput),
                                           {dataStrides[0], dataStrides[1], dataStrides[2]}, {bIdx, sIdx, hIdx});
    const mlir::Value outBase = strideOff(loadArgOffset(static_cast<int64_t>(numInputs)),
                                          {outStrides[0], outStrides[1], outStrides[2]}, {bIdx, sIdx, hIdx});
    const int64_t dataDStride = dataStrides[3];
    const int64_t outDStride = outStrides[3];
    auto dataElemAddr = [&](mlir::Value dCoord) -> mlir::Value {
      return dataDStride == 1 ? addIdx(dataBase, dCoord) : addIdx(dataBase, mulIdx(dCoord, idxConst(dataDStride)));
    };
    auto outElemAddr = [&](mlir::Value dCoord) -> mlir::Value {
      return outDStride == 1 ? addIdx(outBase, dCoord) : addIdx(outBase, mulIdx(dCoord, idxConst(outDStride)));
    };

    const mlir::Value isRotPair =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(plan.halfDims));
    auto ifRot = rewriter.create<mlir::scf::IfOp>(loc, isRotPair, /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifRot.thenBlock());

      // Compute position in f32 matching ShapeConstantStageHooks.h:848-854.
      const mlir::Value sI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, sIdx);
      const mlir::Value sF32 = rewriter.create<mlir::arith::SIToFPOp>(loc, f32Ty, sI32);
      mlir::Value posF32;
      if (c.positionInput >= 0) {
        const mlir::Value posOff = loadArgOffset(c.positionInput);
        const mlir::Value posRaw = rewriter.create<mlir::memref::LoadOp>(loc, posMem, mlir::ValueRange{posOff});
        mlir::Value posBase;
        if (posElemTy.isF32()) {
          posBase = posRaw;
        } else if (posElemTy.isF16()) {
          posBase = rewriter.create<mlir::arith::ExtFOp>(loc, f32Ty, posRaw);
        } else if (posElemTy.isF64()) {
          posBase = rewriter.create<mlir::arith::TruncFOp>(loc, f32Ty, posRaw);
        } else {
          posBase = rewriter.create<mlir::arith::SIToFPOp>(loc, f32Ty, posRaw);
        }
        posF32 = rewriter.create<mlir::arith::AddFOp>(exactLoc, posBase, sF32);
      } else {
        posF32 = rewriter.create<mlir::arith::AddFOp>(
            exactLoc, sF32, f32Const(static_cast<double>(c.positionOffset)));
      }

      // Exact inverseFrequencyRotationAngle in hardware f64 -> f32:
      //   exponent = (2.0f * float(pair)) / float(rotaryDims)
      //   powVal   = powf(baseF, exponent) via exp64(double(exponent) * ln(baseF))
      //   invFreq  = scaleF / powVal
      //   theta    = posF32 * invFreq
      const mlir::Value pI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, tid);
      const mlir::Value pF64 = rewriter.create<mlir::arith::SIToFPOp>(loc, f64Ty, pI32);
      const mlir::Value exp32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty,
          rewriter.create<mlir::arith::DivFOp>(
              exactLoc, rewriter.create<mlir::arith::MulFOp>(exactLoc, f64Const(2.0), pF64),
              f64Const(static_cast<double>(static_cast<float>(plan.rotaryDims)))));
      const mlir::Value exp64 = rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, exp32);
      const double baseD = static_cast<double>(static_cast<float>(c.frequencyBase));
      const double scaleD = static_cast<double>(static_cast<float>(c.frequencyScale));
      const mlir::Value powArg32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty, rewriter.create<mlir::arith::MulFOp>(exactLoc, exp64, f64Const(std::log(baseD))));
      // Exact exp(exp64 * ln(baseD)) in f64 (since exp64 >= 0 and baseD > 0):
      // reuse Cody-Waite f64 exp directly on exp64 * ln(baseD).
      (void)powArg32;
      const mlir::Value logProd = rewriter.create<mlir::arith::MulFOp>(exactLoc, exp64, f64Const(std::log(baseD)));
      const mlir::Value kExp = rewriter.create<mlir::math::RoundEvenOp>(
          exactLoc, rewriter.create<mlir::arith::MulFOp>(exactLoc, logProd, f64Const(0x1.71547652b82fep+0)));
      const mlir::Value negKExp = rewriter.create<mlir::arith::NegFOp>(exactLoc, kExp);
      mlir::Value rExp = rewriter.create<mlir::math::FmaOp>(exactLoc, negKExp, f64Const(0x1.62e42fefa39efp-1), logProd);
      rExp = rewriter.create<mlir::math::FmaOp>(exactLoc, negKExp, f64Const(0x1.abc9e3b39803fp-56), rExp);
      static constexpr double kInvFact[11] = {
          1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0,
          1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0,
      };
      mlir::Value pPoly = f64Const(kInvFact[0]);
      for (int i = 1; i < 11; ++i) {
        pPoly = rewriter.create<mlir::math::FmaOp>(exactLoc, pPoly, rExp, f64Const(kInvFact[i]));
      }
      pPoly = rewriter.create<mlir::math::FmaOp>(exactLoc, pPoly, rExp, f64Const(1.0));
      pPoly = rewriter.create<mlir::math::FmaOp>(exactLoc, pPoly, rExp, f64Const(1.0));
      const mlir::Value kiExp = rewriter.create<mlir::arith::FPToSIOp>(exactLoc, i32Ty, kExp);
      const mlir::Value hiWord = rewriter.create<mlir::arith::ShLIOp>(
          exactLoc,
          rewriter.create<mlir::arith::AddIOp>(
              exactLoc, kiExp, rewriter.create<mlir::arith::ConstantIntOp>(exactLoc, 1023, 32)),
          rewriter.create<mlir::arith::ConstantIntOp>(exactLoc, 20, 32));
      const mlir::Value zero32 = rewriter.create<mlir::arith::ConstantIntOp>(exactLoc, 0, 32);
      const mlir::Value scaleVec = rewriter.create<mlir::vector::BitCastOp>(
          exactLoc, mlir::VectorType::get({1}, f64Ty),
          rewriter.create<mlir::vector::FromElementsOp>(exactLoc, mlir::VectorType::get({2}, i32Ty),
                                                        mlir::ValueRange{zero32, hiWord}));
      const mlir::Value scale64 =
          rewriter.create<mlir::vector::ExtractOp>(exactLoc, scaleVec, llvm::ArrayRef<int64_t>{0});
      const mlir::Value pow32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty, rewriter.create<mlir::arith::MulFOp>(exactLoc, pPoly, scale64));
      const mlir::Value invFreq32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty,
          rewriter.create<mlir::arith::DivFOp>(
              exactLoc, f64Const(scaleD), rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, pow32)));
      const mlir::Value theta32 = rewriter.create<mlir::arith::TruncFOp>(
          exactLoc, f32Ty,
          rewriter.create<mlir::arith::MulFOp>(
              exactLoc, rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, posF32),
              rewriter.create<mlir::arith::ExtFOp>(exactLoc, f64Ty, invFreq32)));

      // Single hardware-f64 sincos(theta32) shared by BOTH elements of the pair!
      const auto sc = kernelspec::emitSinCosF32FastF64(rewriter, exactLoc, theta32);
      const mlir::Value sinV = sc.first;
      const mlir::Value cosV = sc.second;

      const mlir::Value d0 = c.interleaved ? mulIdx(tid, idxConst(2)) : tid;
      const mlir::Value d1 = c.interleaved ? addIdx(d0, idxConst(1)) : addIdx(tid, idxConst(plan.halfDims));
      const mlir::Value x0Raw = rewriter.create<mlir::memref::LoadOp>(loc, dataMem, mlir::ValueRange{dataElemAddr(d0)});
      const mlir::Value x1Raw = rewriter.create<mlir::memref::LoadOp>(loc, dataMem, mlir::ValueRange{dataElemAddr(d1)});
      const mlir::Value x0 = widen(x0Raw, dataElemTy);
      const mlir::Value x1 = widen(x1Raw, dataElemTy);

      mlir::Value pairSafe = rewriter.create<mlir::arith::AndIOp>(
          loc, emitIsSafeF32(rewriter, loc, cosV, 76u), emitIsSafeF32(rewriter, loc, sinV, 76u));
      if (dataElemTy == f32Ty) {
        pairSafe = rewriter.create<mlir::arith::AndIOp>(loc, pairSafe, emitIsSafeF32(rewriter, loc, x0, 76u));
        pairSafe = rewriter.create<mlir::arith::AndIOp>(loc, pairSafe, emitIsSafeF32(rewriter, loc, x1, 76u));
      }
      auto emitPair = [&](bool fast) -> std::pair<mlir::Value, mlir::Value> {
        const mlir::Value x0c = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, x0, cosV), fast);
        const mlir::Value x1s = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, x1, sinV), fast);
        const mlir::Value x1c = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, x1, cosV), fast);
        const mlir::Value x0s = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::MulFOp>(exactLoc, x0, sinV), fast);
        const mlir::Value y0 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::SubFOp>(exactLoc, x0c, x1s), fast);
        const mlir::Value y1 = tagSubnormalFree(rewriter, rewriter.create<mlir::arith::AddFOp>(exactLoc, x1c, x0s), fast);
        return {y0, y1};
      };
      auto ifPair = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{f32Ty, f32Ty}, pairSafe,
                                                     /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard pg(rewriter);
        rewriter.setInsertionPointToStart(ifPair.thenBlock());
        auto res = emitPair(/*fast=*/true);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res.first, res.second});
      }
      {
        mlir::OpBuilder::InsertionGuard pg(rewriter);
        rewriter.setInsertionPointToStart(ifPair.elseBlock());
        auto res = emitPair(/*fast=*/false);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{res.first, res.second});
      }
      // Stage through dataElemTy (T) then outputElemTy (Z) per RotationContract.h:147.
      // Round on the bits via roundToStoragePrecision when T is narrower than f32
      // so the SPIR-V->PTX driver cannot fold f32->f16->f32 OpFConvert pairs away.
      auto stageAndConvert = [&](mlir::Value v) -> mlir::Value {
        if (dataElemTy == f32Ty) {
          return outElemTy == f32Ty ? v : kernelspec::convertFloat(rewriter, loc, v, outElemTy);
        }
        mlir::Value rounded = kernelspec::roundToStoragePrecision(rewriter, loc, v, dataElemTy);
        if (outElemTy == dataElemTy) {
          return kernelspec::convertFloat(rewriter, loc, rounded, dataElemTy);
        }
        return outElemTy == f32Ty ? rounded : kernelspec::convertFloat(rewriter, loc, rounded, outElemTy);
      };
      mlir::Value y0Out = stageAndConvert(ifPair.getResult(0));
      mlir::Value y1Out = stageAndConvert(ifPair.getResult(1));
      rewriter.create<mlir::memref::StoreOp>(loc, y0Out, outMem, mlir::ValueRange{outElemAddr(d0)});
      rewriter.create<mlir::memref::StoreOp>(loc, y1Out, outMem, mlir::ValueRange{outElemAddr(d1)});
    }
    {
      mlir::OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifRot.elseBlock());
      const mlir::Value inTail =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tid, idxConst(plan.activeThreads));
      auto ifTail = rewriter.create<mlir::scf::IfOp>(loc, inTail, /*withElseRegion=*/false);
      rewriter.setInsertionPointToStart(ifTail.thenBlock());
      const mlir::Value dTail =
          addIdx(idxConst(plan.rotaryDims),
                 rewriter.create<mlir::arith::SubIOp>(loc, tid, idxConst(plan.halfDims)));
      const mlir::Value xRaw = rewriter.create<mlir::memref::LoadOp>(loc, dataMem, mlir::ValueRange{dataElemAddr(dTail)});
      const mlir::Value xOut = (outElemTy == dataElemTy)
                                   ? xRaw
                                   : kernelspec::convertFloat(rewriter, loc, xRaw, outElemTy);
      rewriter.create<mlir::memref::StoreOp>(loc, xOut, outMem, mlir::ValueRange{outElemAddr(dTail)});
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// An MLIR OperationPass<ModuleOp> that lowers the recorder's carrier with
/// partial conversion; every op it does not own stays for the downstream
/// passes.
struct VulkanOpLoweringPass
    : public mlir::PassWrapper<VulkanOpLoweringPass,
                               mlir::OperationPass<mlir::ModuleOp>> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanOpLoweringPass)

  llvm::StringRef getArgument() const override {
    return "vulkan-op-lowering";
  }
  llvm::StringRef getDescription() const override {
    return "Lower the recorder's RowDispatch carrier to GPU/SCF/Arith IR through "
           "Vulkan's primitive translation tables for subsequent SPIR-V conversion";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::scf::SCFDialect, mlir::arith::ArithDialect, mlir::memref::MemRefDialect,
                    mlir::func::FuncDialect, mlir::gpu::GPUDialect, mlir::math::MathDialect,
                    mlir::spirv::SPIRVDialect, mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    // Every oracle the rewrite patterns consult records on the tape of the lowering that created this pass, on
    // whichever thread the pass manager runs it (ADR-0192 section 4).
    kernelspec::EmissionOracleScope bindTape(oracleTape_);
    mlir::MLIRContext* ctx = &getContext();
    mlir::ModuleOp module = getOperation();

    mlir::ConversionTarget target(*ctx);
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addLegalDialect<mlir::arith::ArithDialect>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();
    target.addLegalDialect<mlir::func::FuncDialect>();
    target.addLegalDialect<mlir::gpu::GPUDialect>();
    target.addLegalDialect<mlir::math::MathDialect>();
    target.addLegalDialect<mlir::spirv::SPIRVDialect>();
    target.addLegalDialect<mlir::vector::VectorDialect>();
    // The recorder's carrier is the only op the pass rewrites; RowDispatch
    // decides what it lowers to.
    target.addDynamicallyLegalOp<mlir::scf::ExecuteRegionOp>(
        [](mlir::scf::ExecuteRegionOp op) -> bool {
          return !op->hasAttr(kVulkanRowDispatchAttr) && !op->hasAttr(kVulkanRowDispatchRangeAttr);
        });

    mlir::RewritePatternSet patterns(ctx);
    populateVulkanLoweringPatterns(patterns);
    if (mlir::failed(mlir::applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    legalizeNanPropagatingMinMax(module);
  }

  // The tape bound on the creating thread when the pass was built; null when the lowering records none.
  kernelspec::EmissionOracleTape* oracleTape_ = kernelspec::boundEmissionOracleTape();
};

/// 256-lane workgroup-cooperative Stage 1 greedy NMS (`CompactionPart::NMS`):
/// replaces the 1-thread `O(N * cap)` serial loop in `CompactionTemplates.h`
/// (which hits GPU TDR for N=20,000, cap=20,000) with a 256-thread cooperative
/// inner overlap check over `k = tid; k < numSel; k += blockSize` using a single
/// 4-byte workgroup suppression flag. Each thread `tid` owns slots
/// `{k : k % blockSize == tid}` in `scratch0[N + k]` and `out[k]`, so every
/// selected-box read is strictly intra-thread with zero storage-buffer hazards.
class VulkanNmsSelectToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanNmsSelectToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr) return mlir::failure();
    const int64_t stageIdx = stageAttr.getInt();
    if (stageIdx < 0) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    if (d.kind != kernelspec::RowProgramKind::COMPACTION ||
        d.compaction.kind != kernelspec::KernelSpec::CompactionKind::NON_MAX_SUPPRESSION) {
      return mlir::failure();
    }
    cached = cachedVulkanDecodeAndDispatch(encodedStr, true, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::KernelStages& stages = cached->stages;
    if (!stages.ok() || static_cast<size_t>(stageIdx) >= stages.stages.size()) return mlir::failure();
    const kernelspec::KernelStage& stage = stages.stages[static_cast<size_t>(stageIdx)];
    if (kernelspec::compactionPartOf(stage.part) != kernelspec::CompactionPart::NMS) return mlir::failure();
    if (stage.rows != 1 || stage.lanes != 0 || stage.scratch.size() != 2 || !stage.rowExtents.empty()) {
      return mlir::failure();
    }
    const auto& c = d.compaction;
    const LongType N = c.conditionLength;
    if (N <= 0 || d.slot.outputs.empty()) return mlir::failure();
    const LongType outputCapacity = d.slot.outputs[0].elements();
    if (outputCapacity <= 0) return mlir::failure();
    const LongType cap = std::min(outputCapacity, N);

    const VulkanRowSchedule sched = vulkanStageSchedule(stage.rows, stage.lanes, d.slot.device, false);
    if (sched.gridX != 1 || sched.blockSize < 32 || (sched.blockSize % 32) != 0 || sched.blockSize > 256) {
      return mlir::failure();
    }
    const int64_t blockSize = sched.blockSize;

    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    const size_t outArgBase = kernel.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (func.getNumArguments() != outArgBase + numOutputs + 3) return mlir::failure();
    if (d.slot.inputs.empty() || d.slot.inputs[0].strides.size() != 2 || d.slot.outputs[0].strides.size() != 1) {
      return mlir::failure();
    }
    if (c.nmsMaxOutFromInput && d.slot.inputs.size() <= 2) return mlir::failure();
    if (c.nmsOverlapFromInput && d.slot.inputs.size() <= 3) return mlir::failure();

    auto check1D = [](mlir::Value v) -> mlir::MemRefType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      return (mt && mt.getRank() == 1) ? mt : mlir::MemRefType{};
    };
    mlir::Value boxesMem = func.getArgument(0);
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(outArgBase));
    mlir::Value scratch0Mem = func.getArgument(static_cast<unsigned>(outArgBase + numOutputs));
    mlir::Value scratch1Mem = func.getArgument(static_cast<unsigned>(outArgBase + numOutputs + 1));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(outArgBase + numOutputs + 2));

    auto boxesTy = check1D(boxesMem);
    auto outTy = check1D(outMem);
    auto sc0Ty = check1D(scratch0Mem);
    auto sc1Ty = check1D(scratch1Mem);
    auto offTy = check1D(offsetsMem);
    if (!boxesTy || !outTy || !sc0Ty || !sc1Ty || !offTy) return mlir::failure();
    const mlir::Type boxElemTy = boxesTy.getElementType();
    const mlir::Type outElemTy = outTy.getElementType();
    const mlir::Type workTy = sc0Ty.getElementType();
    if (!(workTy.isF32() || workTy.isF64())) return mlir::failure();
    if (!(outElemTy.isInteger(32) || outElemTy.isInteger(64))) return mlir::failure();
    if (!sc1Ty.getElementType().isInteger(64)) return mlir::failure();
    const bool boxIsBf16 = d.slot.inputs[0].type == DataType::BFLOAT16 && boxElemTy.isInteger(16);
    if (!(boxElemTy.isF32() || boxElemTy.isF64() || boxElemTy.isF16() || boxIsBf16)) return mlir::failure();

    mlir::Value maxOutMem;
    mlir::Type maxOutElemTy;
    if (c.nmsMaxOutFromInput) {
      maxOutMem = func.getArgument(2);
      auto mt = check1D(maxOutMem);
      if (!mt) return mlir::failure();
      maxOutElemTy = mt.getElementType();
      if (!(maxOutElemTy.isInteger(32) || maxOutElemTy.isInteger(64) || maxOutElemTy.isF32() ||
            maxOutElemTy.isF64() || maxOutElemTy.isF16())) {
        return mlir::failure();
      }
    }
    mlir::Value overlapMem;
    mlir::Type overlapElemTy;
    bool overlapIsBf16 = false;
    if (c.nmsOverlapFromInput) {
      overlapMem = func.getArgument(3);
      auto mt = check1D(overlapMem);
      if (!mt) return mlir::failure();
      overlapElemTy = mt.getElementType();
      overlapIsBf16 = d.slot.inputs[3].type == DataType::BFLOAT16 && overlapElemTy.isInteger(16);
      if (!(overlapElemTy.isF32() || overlapElemTy.isF64() || overlapElemTy.isF16() || overlapIsBf16)) {
        return mlir::failure();
      }
    }

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Type i32Ty = rewriter.getI32Type();
    const mlir::Type i64Ty = rewriter.getI64Type();
    const mlir::Type idxTy = rewriter.getIndexType();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto i32Const = [&](int32_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(v));
    };
    auto i64Const = [&](int64_t v) -> mlir::Value {
      return rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(v));
    };
    auto workConst = [&](double v) -> mlir::Value {
      return workTy.isF64()
                 ? mlir::Value(rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getF64FloatAttr(v)))
                 : mlir::Value(
                       rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getF32FloatAttr(static_cast<float>(v))));
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };
    auto loadArgOffset = [&](int64_t ordinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(ordinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };
    auto toWork = [&](mlir::Value v, mlir::Type ty, bool isBf16) -> mlir::Value {
      if (ty == workTy) return v;
      if (isBf16) {
        mlir::Value u32 = rewriter.create<mlir::arith::ExtUIOp>(loc, i32Ty, v);
        mlir::Value sh = rewriter.create<mlir::arith::ShLIOp>(loc, u32, i32Const(16));
        mlir::Value f32 = rewriter.create<mlir::arith::BitcastOp>(loc, rewriter.getF32Type(), sh);
        return workTy.isF64() ? mlir::Value(rewriter.create<mlir::arith::ExtFOp>(loc, workTy, f32)) : f32;
      }
      if (ty.isF16()) return rewriter.create<mlir::arith::ExtFOp>(loc, workTy, v);
      if (ty.isF32() && workTy.isF64()) return rewriter.create<mlir::arith::ExtFOp>(loc, workTy, v);
      if (ty.isF64() && workTy.isF32()) return rewriter.create<mlir::arith::TruncFOp>(loc, workTy, v);
      return v;
    };
    auto minWork = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      mlir::Value lt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, a, b);
      return rewriter.create<mlir::arith::SelectOp>(loc, lt, a, b);
    };
    auto maxWork = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      mlir::Value gt = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, a, b);
      return rewriter.create<mlir::arith::SelectOp>(loc, gt, a, b);
    };

    const int64_t boxS0 = d.slot.inputs[0].strides[0];
    const int64_t boxS1 = d.slot.inputs[0].strides[1];
    const int64_t outS0 = d.slot.outputs[0].strides[0];
    const bool isV2 = (c.nmsVariant == 0);
    const bool isOverlaps = (c.nmsVariant == 2);

    auto launch = kernelspec::spirvCreateGpuLaunch(rewriter, loc, idxConst(1), blockSize);
    rewriter.setInsertionPointToStart(&launch.getBody().front());
    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value shFlag = kernelspec::spirvAddWorkgroupScratch(rewriter, loc, i32Ty, 1);

    const mlir::Value boxOff = loadArgOffset(0);
    const mlir::Value outOff = loadArgOffset(static_cast<int64_t>(outArgBase));
    const mlir::Value c0Idx = idxConst(0);
    const mlir::Value c1Idx = idxConst(1);
    const mlir::Value cNIdx = idxConst(N);
    const mlir::Value cBlockIdx = idxConst(blockSize);
    const mlir::Value zeroW = workConst(0.0);
    const mlir::Value oneW = workConst(1.0);
    const mlir::Value isTid0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tid, c0Idx);

    // Resolve effCap = clamp(maxOut, 0, cap) as index.
    mlir::Value effCapI64;
    if (c.nmsMaxOutFromInput) {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, maxOutMem, mlir::ValueRange{loadArgOffset(2)});
      if (maxOutElemTy.isInteger(64)) {
        effCapI64 = raw;
      } else if (maxOutElemTy.isInteger(32)) {
        effCapI64 = rewriter.create<mlir::arith::ExtSIOp>(loc, i64Ty, raw);
      } else {
        effCapI64 = rewriter.create<mlir::arith::FPToSIOp>(loc, i64Ty, raw);
      }
      mlir::Value lt0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, effCapI64, i64Const(0));
      effCapI64 = rewriter.create<mlir::arith::SelectOp>(loc, lt0, i64Const(0), effCapI64);
      mlir::Value gtCap =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, effCapI64, i64Const(cap));
      effCapI64 = rewriter.create<mlir::arith::SelectOp>(loc, gtCap, i64Const(cap), effCapI64);
    } else {
      effCapI64 = i64Const(std::clamp<int64_t>(c.nmsMaxOut, 0, cap));
    }
    const mlir::Value effCap = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, effCapI64);

    // Resolve overlapThr in workTy.
    mlir::Value overlapThr;
    if (c.nmsOverlapFromInput) {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, overlapMem, mlir::ValueRange{loadArgOffset(3)});
      overlapThr = toWork(raw, overlapElemTy, overlapIsBf16);
    } else {
      overlapThr = workConst(c.nmsOverlapThreshold);
    }

    auto loadBox = [&](mlir::Value rowIdx, mlir::Value colIdx) -> mlir::Value {
      mlir::Value addr = boxOff;
      if (boxS0 != 0) addr = addIdx(addr, boxS0 == 1 ? rowIdx : mulIdx(rowIdx, idxConst(boxS0)));
      if (boxS1 != 0) addr = addIdx(addr, boxS1 == 1 ? colIdx : mulIdx(colIdx, idxConst(boxS1)));
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, boxesMem, mlir::ValueRange{addr});
      return toWork(raw, boxElemTy, boxIsBf16);
    };
    auto outAddrOf = [&](mlir::Value kIdx) -> mlir::Value {
      if (outS0 == 0) return outOff;
      return addIdx(outOff, outS0 == 1 ? kIdx : mulIdx(kIdx, idxConst(outS0)));
    };

    // Outer greedy loop over visiting order r = 0..N-1.
    auto rLoop = rewriter.create<mlir::scf::ForOp>(loc, c0Idx, cNIdx, c1Idx, mlir::ValueRange{c0Idx});
    {
      mlir::OpBuilder::InsertionGuard gR(rewriter);
      rewriter.setInsertionPointToStart(rLoop.getBody());
      const mlir::Value r = rLoop.getInductionVar();
      const mlir::Value numSel = rLoop.getRegionIterArg(0);

      const mlir::Value candF = rewriter.create<mlir::memref::LoadOp>(loc, scratch0Mem, mlir::ValueRange{r});
      const mlir::Value nonNeg =
          rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGE, candF, zeroW);
      const mlir::Value underCap =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, numSel, effCap);
      // Uniform across all threads in the workgroup.
      const mlir::Value active = rewriter.create<mlir::arith::AndIOp>(loc, nonNeg, underCap);

      auto ifAct = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{idxTy}, active, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard gAct(rewriter);
        rewriter.setInsertionPointToStart(ifAct.thenBlock());

        const mlir::Value candI64 = rewriter.create<mlir::arith::FPToSIOp>(loc, i64Ty, candF);
        const mlir::Value candIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, candI64);

        mlir::Value aYMin, aYMax, aXMin, aXMax, areaA;
        if (!isOverlaps) {
          mlir::Value ay1 = loadBox(candIdx, c0Idx);
          mlir::Value ax1 = loadBox(candIdx, c1Idx);
          mlir::Value ay2 = loadBox(candIdx, idxConst(2));
          mlir::Value ax2 = loadBox(candIdx, idxConst(3));
          aYMin = minWork(ay1, ay2);
          aYMax = maxWork(ay1, ay2);
          aXMin = minWork(ax1, ax2);
          aXMax = maxWork(ax1, ax2);
          areaA = rewriter.create<mlir::arith::MulFOp>(
              loc, rewriter.create<mlir::arith::SubFOp>(loc, aYMax, aYMin),
              rewriter.create<mlir::arith::SubFOp>(loc, aXMax, aXMin));
        }

        // Thread 0 clears the workgroup suppression flag.
        auto ifReset = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
        {
          mlir::OpBuilder::InsertionGuard gRes(rewriter);
          rewriter.setInsertionPointToStart(ifReset.thenBlock());
          rewriter.create<mlir::memref::StoreOp>(loc, i32Const(0), shFlag, mlir::ValueRange{c0Idx});
        }
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        // Parallel cooperative overlap check across k = tid, tid + blockSize, ... < numSel.
        const mlir::Value falseI1 =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getBoolAttr(false));
        const mlir::Value trueI1 =
            rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
        auto kLoop =
            rewriter.create<mlir::scf::ForOp>(loc, tid, numSel, cBlockIdx, mlir::ValueRange{falseI1});
        {
          mlir::OpBuilder::InsertionGuard gK(rewriter);
          rewriter.setInsertionPointToStart(kLoop.getBody());
          const mlir::Value k = kLoop.getInductionVar();
          const mlir::Value mySup = kLoop.getRegionIterArg(0);
          const mlir::Value stillOpen = rewriter.create<mlir::arith::XOrIOp>(loc, mySup, trueI1);
          auto ifCheck =
              rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{rewriter.getI1Type()}, stillOpen, true);
          {
            mlir::OpBuilder::InsertionGuard gC(rewriter);
            rewriter.setInsertionPointToStart(ifCheck.thenBlock());
            mlir::Value chosenF =
                rewriter.create<mlir::memref::LoadOp>(loc, scratch0Mem, mlir::ValueRange{addIdx(cNIdx, k)});
            mlir::Value chosenIdx = rewriter.create<mlir::arith::IndexCastOp>(
                loc, idxTy, rewriter.create<mlir::arith::FPToSIOp>(loc, i64Ty, chosenF));
            mlir::Value sim;
            if (isOverlaps) {
              sim = loadBox(candIdx, chosenIdx);
            } else {
              mlir::Value by1 = loadBox(chosenIdx, c0Idx);
              mlir::Value bx1 = loadBox(chosenIdx, c1Idx);
              mlir::Value by2 = loadBox(chosenIdx, idxConst(2));
              mlir::Value bx2 = loadBox(chosenIdx, idxConst(3));
              mlir::Value bYMin = minWork(by1, by2);
              mlir::Value bYMax = maxWork(by1, by2);
              mlir::Value bXMin = minWork(bx1, bx2);
              mlir::Value bXMax = maxWork(bx1, bx2);
              mlir::Value areaB = rewriter.create<mlir::arith::MulFOp>(
                  loc, rewriter.create<mlir::arith::SubFOp>(loc, bYMax, bYMin),
                  rewriter.create<mlir::arith::SubFOp>(loc, bXMax, bXMin));
              mlir::Value iy = maxWork(
                  rewriter.create<mlir::arith::SubFOp>(loc, minWork(aYMax, bYMax), maxWork(aYMin, bYMin)), zeroW);
              mlir::Value ix = maxWork(
                  rewriter.create<mlir::arith::SubFOp>(loc, minWork(aXMax, bXMax), maxWork(aXMin, bXMin)), zeroW);
              mlir::Value inter = rewriter.create<mlir::arith::MulFOp>(loc, iy, ix);
              mlir::Value denom = rewriter.create<mlir::arith::SubFOp>(
                  loc, rewriter.create<mlir::arith::AddFOp>(loc, areaA, areaB), inter);
              mlir::Value leA =
                  rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLE, areaA, zeroW);
              mlir::Value leB =
                  rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLE, areaB, zeroW);
              mlir::Value leD =
                  rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLE, denom, zeroW);
              mlir::Value zeroArea = rewriter.create<mlir::arith::OrIOp>(
                  loc, rewriter.create<mlir::arith::OrIOp>(loc, leA, leB), leD);
              mlir::Value safeDenom = rewriter.create<mlir::arith::SelectOp>(loc, leD, oneW, denom);
              mlir::Value ratio = rewriter.create<mlir::arith::DivFOp>(loc, inter, safeDenom);
              sim = rewriter.create<mlir::arith::SelectOp>(loc, zeroArea, zeroW, ratio);
            }
            mlir::Value hit = rewriter.create<mlir::arith::CmpFOp>(
                loc, isV2 ? mlir::arith::CmpFPredicate::OGT : mlir::arith::CmpFPredicate::OGE, sim, overlapThr);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{hit});
            rewriter.setInsertionPointToStart(ifCheck.elseBlock());
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{trueI1});
          }
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{ifCheck.getResult(0)});
        }

        auto ifHit = rewriter.create<mlir::scf::IfOp>(loc, kLoop.getResult(0), /*withElseRegion=*/false);
        {
          mlir::OpBuilder::InsertionGuard gH(rewriter);
          rewriter.setInsertionPointToStart(ifHit.thenBlock());
          rewriter.create<mlir::memref::StoreOp>(loc, i32Const(1), shFlag, mlir::ValueRange{c0Idx});
        }
        rewriter.create<mlir::gpu::BarrierOp>(loc);

        const mlir::Value supFlag = rewriter.create<mlir::memref::LoadOp>(loc, shFlag, mlir::ValueRange{c0Idx});
        const mlir::Value keep =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, supFlag, i32Const(0));
        // Thread (numSel % blockSize) owns slot `numSel` in scratch0[N + numSel] and out[numSel].
        const mlir::Value ownerTid = rewriter.create<mlir::arith::RemUIOp>(loc, numSel, cBlockIdx);
        const mlir::Value isOwner =
            rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, ownerTid, tid);
        const mlir::Value doWrite = rewriter.create<mlir::arith::AndIOp>(loc, keep, isOwner);
        auto ifWr = rewriter.create<mlir::scf::IfOp>(loc, doWrite, /*withElseRegion=*/false);
        {
          mlir::OpBuilder::InsertionGuard gW(rewriter);
          rewriter.setInsertionPointToStart(ifWr.thenBlock());
          rewriter.create<mlir::memref::StoreOp>(loc, candF, scratch0Mem, mlir::ValueRange{addIdx(cNIdx, numSel)});
          mlir::Value outVal = outElemTy.isInteger(32)
                                   ? mlir::Value(rewriter.create<mlir::arith::TruncIOp>(loc, i32Ty, candI64))
                                   : candI64;
          rewriter.create<mlir::memref::StoreOp>(loc, outVal, outMem, mlir::ValueRange{outAddrOf(numSel)});
        }
        const mlir::Value nextSel =
            rewriter.create<mlir::arith::SelectOp>(loc, keep, addIdx(numSel, c1Idx), numSel);
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextSel});

        rewriter.setInsertionPointToStart(ifAct.elseBlock());
        rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{numSel});
      }
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{ifAct.getResult(0)});
    }
    const mlir::Value numSelected = rLoop.getResult(0);

    // Zero-pad output 0[numSelected..outputCapacity-1] in parallel.
    const mlir::Value outZero = outElemTy.isInteger(32) ? i32Const(0) : i64Const(0);
    auto padLoop = rewriter.create<mlir::scf::ForOp>(loc, tid, idxConst(outputCapacity), cBlockIdx);
    {
      mlir::OpBuilder::InsertionGuard gP(rewriter);
      rewriter.setInsertionPointToStart(padLoop.getBody());
      const mlir::Value k = padLoop.getInductionVar();
      const mlir::Value pastSel =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::uge, k, numSelected);
      auto ifPad = rewriter.create<mlir::scf::IfOp>(loc, pastSel, /*withElseRegion=*/false);
      {
        mlir::OpBuilder::InsertionGuard gP2(rewriter);
        rewriter.setInsertionPointToStart(ifPad.thenBlock());
        rewriter.create<mlir::memref::StoreOp>(loc, outZero, outMem, mlir::ValueRange{outAddrOf(k)});
      }
    }

    // Thread 0 stores INT64 selected count to scratch1[0].
    auto ifCount = rewriter.create<mlir::scf::IfOp>(loc, isTid0, /*withElseRegion=*/false);
    {
      mlir::OpBuilder::InsertionGuard gCnt(rewriter);
      rewriter.setInsertionPointToStart(ifCount.thenBlock());
      mlir::Value countI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, numSelected);
      rewriter.create<mlir::memref::StoreOp>(loc, countI64, scratch1Mem, mlir::ValueRange{c0Idx});
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

}  // namespace

class VulkanCachedRowDispatchPattern final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanCachedRowDispatchPattern(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stage = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stage) return mlir::failure();
    if (stage.getInt() < 0) {
      return op.emitOpError("Vulkan row-dispatch stage is negative");
    }
    auto function = op->getParentOfType<mlir::func::FuncOp>();
    if (!function) {
      return op.emitOpError("Vulkan row-dispatch carrier is not inside a function");
    }

    std::string why;
    CachedVulkanDecodedDispatch* cached =
        cachedVulkanDecodeAndDispatch(encoded.getValue().str(), /*needStages=*/true, why);
    if (cached == nullptr) {
      return op.emitOpError("Vulkan row-dispatch carrier: " + why);
    }
    const kernelspec::RowDispatch& dispatch = cached->dispatch;
    if (!dispatch.hasProgram()) {
      return op.emitOpError("op '") << dispatch.slot.opName
                                    << "' has no primitive program on Vulkan: "
                                    << dispatch.nativeReason;
    }

    const std::vector<mlir::Value> arguments(function.getArguments().begin(), function.getArguments().end());
    rewriter.setInsertionPoint(op);
    try {
      const auto& laneTables = vulkanKernelLane();
      kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER> lane(
          rewriter, op.getLoc(), arguments, dispatch.slot.device);
      if (!cached->admitChecked) {
        kernelspec::EmissionOracleTape admitTape;
        {
          kernelspec::EmissionOracleScope scope(&admitTape);
          cached->admitVerdict = kernelspec::admitDispatch(lane, laneTables, dispatch);
        }
        cached->admitOracles = admitTape.records();
        if (hasAnyDynamicOracle(cached->admitOracles)) cached->hasDynamicOracles = true;
        cached->admitChecked = true;
      }
      replayOracleRecords(cached->admitOracles);
      if (!cached->admitVerdict.empty()) {
        kernelspec::row_dispatch::throwUnadmitted(
            "dispatch", kernelspec::row_dispatch::memberName(dispatch), cached->admitVerdict);
      }
      kernelspec::emitAdmittedDispatchStage(
          lane, laneTables, dispatch, cached->stages, static_cast<size_t>(stage.getInt()));
    } catch (const std::exception& error) {
      return op.emitOpError("Vulkan emission of op '")
             << dispatch.slot.opName << "' stage " << stage.getInt() << ": "
             << error.what();
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// Wave 14: 1-dispatch dynamic-extent SPIR-V lowering for `stft` (`ROW_GRAPH`).
/// Replaces the unrolled ~375-dispatch frame-loop ROW_GRAPH with a single
/// workgroup-parallel compute kernel reading runtime extents/strides from a
/// 12-word `i32` parameter table so every signal length / frame count / frame
/// length shares one compiled SPIR-V pipeline with zero scratch buffers.
class VulkanFusedStftToSpirv final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  explicit VulkanFusedStftToSpirv(mlir::MLIRContext* context)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context, /*benefit=*/2) {}

  mlir::LogicalResult matchAndRewrite(mlir::scf::ExecuteRegionOp op,
                                      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kernelspec::kSpirvRowDispatchAttr);
    auto stageAttr = op->getAttrOfType<mlir::IntegerAttr>(kernelspec::kSpirvRowDispatchStageAttr);
    if (!encoded || !stageAttr || stageAttr.getInt() != 1000) return mlir::failure();
    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (!func) return mlir::failure();

    std::string why;
    const std::string encodedStr = encoded.getValue().str();
    const CachedVulkanDecodedDispatch* cached = cachedVulkanDecodeAndDispatch(encodedStr, false, why);
    if (cached == nullptr) return mlir::failure();
    const kernelspec::RowDispatch& d = cached->dispatch;
    if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::ROW_GRAPH ||
        d.row == nullptr || d.row->composite == nullptr || d.slot.opName != "stft") {
      return mlir::failure();
    }
    const size_t numInputs = d.slot.inputs.size();
    const size_t numOutputs = d.slot.outputs.size();
    if (numInputs < 2 || numInputs > 4 || numOutputs != 1) return mlir::failure();
    if (func.getNumArguments() != numInputs + numOutputs + 2) return mlir::failure();

    auto check1D = [](mlir::Value v) -> mlir::MemRefType {
      auto mt = llvm::dyn_cast<mlir::MemRefType>(v.getType());
      return (mt && mt.getRank() == 1) ? mt : mlir::MemRefType{};
    };
    mlir::Value sigMem = func.getArgument(0);
    mlir::Value stepMem = func.getArgument(1);
    const bool hasWindow = numInputs > 2;
    mlir::Value winMem = hasWindow ? func.getArgument(2) : mlir::Value();
    mlir::Value outMem = func.getArgument(static_cast<unsigned>(numInputs));
    mlir::Value paramsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs));
    mlir::Value offsetsMem = func.getArgument(static_cast<unsigned>(numInputs + numOutputs + 1));

    auto sigTy = check1D(sigMem);
    auto stepTy = check1D(stepMem);
    auto outTy = check1D(outMem);
    auto paramsTy = check1D(paramsMem);
    auto offsetsTy = check1D(offsetsMem);
    if (!sigTy || !stepTy || !outTy || !paramsTy || !offsetsTy) return mlir::failure();
    if (!paramsTy.getElementType().isInteger(32) || !offsetsTy.getElementType().isInteger(64)) {
      return mlir::failure();
    }
    if (!(stepTy.getElementType().isInteger(32) || stepTy.getElementType().isInteger(64))) {
      return mlir::failure();
    }
    auto workTy = llvm::dyn_cast<mlir::FloatType>(sigTy.getElementType());
    auto outElemTy = llvm::dyn_cast<mlir::FloatType>(outTy.getElementType());
    if (!workTy || !outElemTy) return mlir::failure();
    if (!(workTy.isF32() || (workTy.isF16() && d.slot.device.fp16) ||
          (workTy.isF64() && d.slot.device.fp64 && d.slot.device.int64))) {
      return mlir::failure();
    }
    if (!(outElemTy.isF32() || (outElemTy.isF16() && d.slot.device.fp16) ||
          (outElemTy.isF64() && d.slot.device.fp64 && d.slot.device.int64))) {
      return mlir::failure();
    }
    mlir::FloatType winElemTy;
    if (hasWindow) {
      auto winTy = check1D(winMem);
      if (!winTy) return mlir::failure();
      winElemTy = llvm::dyn_cast<mlir::FloatType>(winTy.getElementType());
      if (!winElemTy) return mlir::failure();
      if (!(winElemTy.isF32() || (winElemTy.isF16() && d.slot.device.fp16) ||
            (winElemTy.isF64() && d.slot.device.fp64 && d.slot.device.int64))) {
        return mlir::failure();
      }
    }

    const int64_t maxWg = d.slot.device.maxWorkgroupSize;
    if (maxWg > 0 && maxWg < 64) return mlir::failure();
    const int64_t blockSize = (maxWg > 0 && maxWg < 128) ? 64 : 128;

    rewriter.setInsertionPoint(op);
    const mlir::Location loc = op.getLoc();
    const mlir::Location exactLoc = kernelspec::spirvSeparatelyRoundedLoc(loc);
    const mlir::IndexType idxTy = rewriter.getIndexType();
    const mlir::IntegerType i32Ty = rewriter.getI32Type();
    const mlir::IntegerType i64Ty = rewriter.getI64Type();
    const mlir::FloatType f32Ty = rewriter.getF32Type();
    const mlir::FloatType f64Ty = rewriter.getF64Type();

    auto idxConst = [&](int64_t v) { return kernelspec::spirvIdxConst(rewriter, loc, v); };
    auto loadParam = [&](int64_t idx) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, paramsMem, mlir::ValueRange{idxConst(idx)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };
    auto loadArgOffset = [&](int64_t argOrdinal) -> mlir::Value {
      mlir::Value raw = rewriter.create<mlir::memref::LoadOp>(loc, offsetsMem, mlir::ValueRange{idxConst(argOrdinal)});
      return rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, raw);
    };
    auto castFloat = [&](mlir::Value v, mlir::FloatType dst) -> mlir::Value {
      return v.getType() == dst ? v : kernelspec::convertFloat(rewriter, exactLoc, v, dst);
    };
    auto addIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::AddIOp>(loc, a, b);
    };
    auto mulIdx = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::MulIOp>(loc, a, b);
    };

    // Feed a non-constant gridX into gpu.launch so FoldLaunchArguments never folds block_id.x / gridDim.x.
    const mlir::Value hostTotalBins = loadParam(11);
    const mlir::Value hostRowGroups = rewriter.create<mlir::arith::DivUIOp>(
        loc, addIdx(hostTotalBins, idxConst(blockSize - 1)), idxConst(blockSize));
    mlir::gpu::LaunchOp launch =
        kernelspec::spirvCreateGpuLaunch(rewriter, loc, hostRowGroups, blockSize);
    mlir::Block& body = launch.getBody().front();
    rewriter.setInsertionPointToStart(&body);

    const mlir::Value numFrames = loadParam(1);
    const mlir::Value numBins = loadParam(2);
    const mlir::Value frameLen = loadParam(3);
    const mlir::Value sigStrideBatch = loadParam(4);
    const mlir::Value sigStrideSample = loadParam(5);
    const mlir::Value winStride = loadParam(6);
    const mlir::Value outStrideB = loadParam(7);
    const mlir::Value outStrideF = loadParam(8);
    const mlir::Value outStrideK = loadParam(9);
    const mlir::Value outStrideC = loadParam(10);
    const mlir::Value totalBins = loadParam(11);

    const mlir::Value sigOff = loadArgOffset(0);
    const mlir::Value stepOff = loadArgOffset(1);
    const mlir::Value winOff = hasWindow ? loadArgOffset(2) : mlir::Value();
    const mlir::Value outOff = loadArgOffset(static_cast<int64_t>(numInputs));

    const mlir::Value stepRaw = rewriter.create<mlir::memref::LoadOp>(loc, stepMem, mlir::ValueRange{stepOff});
    const mlir::Value frameStep = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, stepRaw);

    const mlir::Value rowGroups = rewriter.create<mlir::arith::DivUIOp>(
        loc, addIdx(totalBins, idxConst(blockSize - 1)), idxConst(blockSize));
    const mlir::Value tid = launch.getThreadIds().x;
    const mlir::Value zeroT =
        rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(workTy, 0.0));
    const bool useF64Angle = d.slot.device.fp64 && d.slot.device.int64;
    constexpr double kNegTwoPi = -2.0 * 3.14159265358979323846;

    mlir::Value negTwoPiF64, lenF64;
    mlir::Value negTwoPiF32, lenF32;
    if (useF64Angle) {
      negTwoPiF64 = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(f64Ty, kNegTwoPi));
      const mlir::Value lenI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, frameLen);
      lenF64 = rewriter.create<mlir::arith::SIToFPOp>(loc, f64Ty, lenI64);
    } else {
      negTwoPiF32 = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getFloatAttr(f32Ty, static_cast<float>(kNegTwoPi)));
      const mlir::Value lenI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, frameLen);
      lenF32 = rewriter.create<mlir::arith::SIToFPOp>(loc, f32Ty, lenI32);
    }

    auto wgLoop = rewriter.create<mlir::scf::ForOp>(loc, launch.getBlockIds().x, rowGroups, launch.getGridSize().x);
    {
      mlir::OpBuilder::InsertionGuard gWg(rewriter);
      rewriter.setInsertionPointToStart(wgLoop.getBody());
      const mlir::Value idx = addIdx(mulIdx(wgLoop.getInductionVar(), idxConst(blockSize)), tid);
      const mlir::Value inBounds =
          rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, idx, totalBins);
      auto ifIn = rewriter.create<mlir::scf::IfOp>(loc, inBounds, /*withElseRegion=*/false);
      {
        mlir::OpBuilder::InsertionGuard gIn(rewriter);
        rewriter.setInsertionPointToStart(ifIn.thenBlock());

        const mlir::Value kIdx = rewriter.create<mlir::arith::RemUIOp>(loc, idx, numBins);
        const mlir::Value bfIdx = rewriter.create<mlir::arith::DivUIOp>(loc, idx, numBins);
        const mlir::Value fIdx = rewriter.create<mlir::arith::RemUIOp>(loc, bfIdx, numFrames);
        const mlir::Value bIdx = rewriter.create<mlir::arith::DivUIOp>(loc, bfIdx, numFrames);

        const mlir::Value frameStart = addIdx(
            addIdx(sigOff, mulIdx(bIdx, sigStrideBatch)),
            mulIdx(mulIdx(fIdx, frameStep), sigStrideSample));

        mlir::Value binFactorF64;
        if (useF64Angle) {
          const mlir::Value kI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, kIdx);
          const mlir::Value kF64 = rewriter.create<mlir::arith::SIToFPOp>(loc, f64Ty, kI64);
          binFactorF64 = rewriter.create<mlir::arith::MulFOp>(exactLoc, negTwoPiF64, kF64);
        }

        auto nLoop = rewriter.create<mlir::scf::ForOp>(
            loc, idxConst(0), frameLen, idxConst(1), mlir::ValueRange{zeroT, zeroT});
        {
          mlir::OpBuilder::InsertionGuard gN(rewriter);
          rewriter.setInsertionPointToStart(nLoop.getBody());
          const mlir::Value nIdx = nLoop.getInductionVar();
          const mlir::Value reAcc = nLoop.getRegionIterArg(0);
          const mlir::Value imAcc = nLoop.getRegionIterArg(1);

          const mlir::Value sigAddr = addIdx(frameStart, mulIdx(nIdx, sigStrideSample));
          mlir::Value sample = rewriter.create<mlir::memref::LoadOp>(loc, sigMem, mlir::ValueRange{sigAddr});
          if (hasWindow) {
            const mlir::Value winAddr = addIdx(winOff, mulIdx(nIdx, winStride));
            const mlir::Value winRaw = rewriter.create<mlir::memref::LoadOp>(loc, winMem, mlir::ValueRange{winAddr});
            const mlir::Value winVal = castFloat(winRaw, workTy);
            sample = rewriter.create<mlir::arith::MulFOp>(exactLoc, sample, winVal);
          }

          mlir::Value angleT;
          if (useF64Angle) {
            const mlir::Value nI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, i64Ty, nIdx);
            const mlir::Value nF64 = rewriter.create<mlir::arith::SIToFPOp>(loc, f64Ty, nI64);
            const mlir::Value turned = rewriter.create<mlir::arith::MulFOp>(exactLoc, binFactorF64, nF64);
            const mlir::Value angleF64 = rewriter.create<mlir::arith::DivFOp>(exactLoc, turned, lenF64);
            angleT = castFloat(angleF64, workTy);
          } else {
            const mlir::Value knIdx = mulIdx(kIdx, nIdx);
            const mlir::Value mIdx = rewriter.create<mlir::arith::RemUIOp>(loc, knIdx, frameLen);
            const mlir::Value mI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32Ty, mIdx);
            const mlir::Value mF32 = rewriter.create<mlir::arith::SIToFPOp>(loc, f32Ty, mI32);
            const mlir::Value turned = rewriter.create<mlir::arith::MulFOp>(exactLoc, negTwoPiF32, mF32);
            const mlir::Value angleF32 = rewriter.create<mlir::arith::DivFOp>(exactLoc, turned, lenF32);
            angleT = castFloat(angleF32, workTy);
          }

          const std::pair<mlir::Value, mlir::Value> sc =
              kernelspec::emitSinCos(rewriter, exactLoc, angleT, useF64Angle);
          const mlir::Value reTerm = rewriter.create<mlir::arith::MulFOp>(exactLoc, sample, sc.second);
          const mlir::Value imTerm = rewriter.create<mlir::arith::MulFOp>(exactLoc, sample, sc.first);
          const mlir::Value reNext = rewriter.create<mlir::arith::AddFOp>(exactLoc, reAcc, reTerm);
          const mlir::Value imNext = rewriter.create<mlir::arith::AddFOp>(exactLoc, imAcc, imTerm);
          rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{reNext, imNext});
        }

        const mlir::Value reOut = castFloat(nLoop.getResult(0), outElemTy);
        const mlir::Value imOut = castFloat(nLoop.getResult(1), outElemTy);
        const mlir::Value outBase = addIdx(
            addIdx(outOff, mulIdx(bIdx, outStrideB)),
            addIdx(mulIdx(fIdx, outStrideF), mulIdx(kIdx, outStrideK)));
        rewriter.create<mlir::memref::StoreOp>(loc, reOut, outMem, mlir::ValueRange{outBase});
        rewriter.create<mlir::memref::StoreOp>(loc, imOut, outMem, mlir::ValueRange{addIdx(outBase, outStrideC)});
      }
    }

    rewriter.create<mlir::gpu::TerminatorOp>(loc);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Public API
// ─────────────────────────────────────────────────────────────────────────────

void populateVulkanLoweringPatterns(mlir::RewritePatternSet& patterns) {
  patterns.add<VulkanCoalescedMatmulToSpirv>(patterns.getContext());
  patterns.add<VulkanTiledGemmToSpirv>(patterns.getContext());
  patterns.add<VulkanFusedDecodeAttentionToSpirv>(patterns.getContext());
  patterns.add<VulkanGatedDeltaRuleToSpirv>(patterns.getContext());
  patterns.add<VulkanFastRmsNormToSpirv>(patterns.getContext());
  patterns.add<VulkanCausalConv1dToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicConvToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicRandomGaussianToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicShapeOfToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicRangeToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicFillToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicCastToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicReduceToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicPadToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicBroadcastToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicGatherToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicNormToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicSplitToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicMatmulToSpirv>(patterns.getContext());
  patterns.add<VulkanDynamicLstmLayerToSpirv>(patterns.getContext());
  patterns.add<VulkanFusedRopeToSpirv>(patterns.getContext());
  patterns.add<VulkanNmsSelectToSpirv>(patterns.getContext());
  patterns.add<VulkanFusedStftToSpirv>(patterns.getContext());
  patterns.add<VulkanCachedRowDispatchPattern>(patterns.getContext());
  patterns.add<RowDispatchRangeToSpirv>(patterns.getContext());
}

std::unique_ptr<mlir::Pass> createVulkanOpLoweringPass() {
  return std::make_unique<VulkanOpLoweringPass>();
}

// ADR-0141 (EmissionProbe.h). A dedicated, process-wide scratch MLIR
// context: loaded once with exactly the dialects VulkanOpLoweringPass's own
// getDependentDialects() declares above (the same set the real conversion
// target legalizes) -- only the mlir::ModuleOp this function builds per
// stage is scratch and discarded; the context, like the real pass's, is
// not. Threading::DISABLED and one mutex guarding every use (not only
// construction): MLIR contexts are not safe for concurrent IR construction,
// and DSP plan compilation probes from more than one thread
// (DspConcurrentPlanSharingTest).
// VulkanSimtLane::probeEmission (the process-wide scratch MLIR context,
// recycled every kVulkanProbeRecycleInterval probes, plus the per-stage
// scratch-module emission walk) and SpirvMetadataLane<SHADER>::probeEmission
// (the delegation to the real emission lane) moved verbatim to
// graph/kernelspec/SpirvSimtLane.h / VulkanLaneMetadata.h (ADR-0141/0154/0160
// lane-sharing cleanup): neither read a Vulkan API, so Level Zero's own
// SpirvSimtLane<KERNEL>/SpirvMetadataLane<KERNEL> instantiate the identical
// code instead of a per-backend copy.

}  // namespace graph
}  // namespace sd

namespace sd {
namespace kernelspec {
// Vulkan's full specialization of SpirvSimtLane.h's declared-only
// spirvKernelLaneFor<Flavor>(): SpirvMetadataLane<SHADER>::probeEmission
// (VulkanLaneMetadata.h) routes through this to reach the real
// vulkanKernelLane() (above, sd::graph) rather than a hardcoded Vulkan call
// duplicated in the shared header. An explicit specialization must be
// declared in a namespace enclosing the primary template's own
// (kernelspec); sd::graph is a sibling, not an ancestor, so this
// specialization lives here, at file scope, fully qualifying the function it
// delegates to.
template <>
const KernelLane<SpirvSimtLane<SpirvFlavor::SHADER>>& spirvKernelLaneFor<SpirvFlavor::SHADER>() {
  return sd::graph::vulkanKernelLane();
}
}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_VULKAN && HAVE_MLIR

// The carrier contract below (through vulkanStorageElementType) is pure
// SlotDescriptor text serialization, no Vulkan API call anywhere in it
// (VulkanOpLowerings.h's own doc comment on the same declarations) -- the
// guard admits HAVE_LEVELZERO too, so ADR-0160's Level Zero producer calls
// these directly instead of a parallel copy. The admission-table block that
// follows it (kEngineVulkan registration) is Vulkan-specific and stays
// strictly HAVE_VULKAN-gated below.
#if (defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)

// ─────────────────────────────────────────────────────────────────────────────
//  The carrier contract (recorder <-> pass)
// ─────────────────────────────────────────────────────────────────────────────
//
// A SlotDescriptor travels in the carrier as one string attribute: the version
// token, then kernelspec/ValueText.h's text form of every descriptor field
// (space-separated tokens, integers in decimal, doubles as their 64-bit
// patterns in hex, strings as 's' + hex bytes). The pre-lowering MLIR is the
// pipeline / SPIR-V artifact key, so the encoding is part of the lowering ABI.

namespace sd {
namespace graph {
namespace {

// The carrier preserves operand identities, keyed-value proofs, exact view
// equivalence and every device capability used by admission and scheduling.
// Its version participates in shader identity. v8 adds SlotOperand::liveType
// (the storage-view operand's real array dtype) to every serialized operand;
// v9 the epilogue record's clampLowCompare / clampHighCompare;
// v11 high-occupancy sub-warp column-tiled coalesced matmul launch grid;
// v12 coalesced matmul for narrow N<32 projections and kVec=4 lm_head tiling;
// v13 fused single-pass coalesced warp attention + N-contiguous small-N GEMV;
// v14 direct math.exp + single-instruction mulf/addf in fused decode attention;
// v15 fix gguf status-record arg ordinal + allow cooperativeContractLanes in planVulkanCoalescedMatmul;
// v16 dynamic Split-K + Block-4 prefetched online softmax + 256-thread 4-accum N-contiguous GEMV;
// v19 shared-memory zero-spill GatedDeltaRule + single-barrier register-cached subgroup RMSNorm;
// v20 direct-L1 zero-shState single-step GatedDeltaRule with fused stateOut + commit stores;
// v21 multi-row B-reusing coalesced matmul (mTile<=8, e.g. MTP M=5) + fused [matmul, cast] epilogue;
// v25 Wave 27: RowProgramKind::CAST fusion in planDispatchRange + planVulkanCoalescedMatmulRange;
// v26 Wave 29: 2D (col, m) lane parallelism for multi-row M=2..8 shared-memory coalesced matmul;
// v27 Wave 30: 2x SM-occupancy split-R half-warp GatedDeltaRule (128 WGs, subgroup XOR);
// v28 Wave 31: compact scf.for split-R GatedDeltaRule (eliminates unrolled MLIR compile bloat).
// v30 Wave 36A: hardware-f64 exact expf + RoundEvenOp HW denorm exemption + 1-stage fused causal_conv1d_with_prefix.
// v35 Wave 37: S_126 subnormal-free fast path in FP32 N-contiguous matmul + small/med-N high-occupancy colsPerWg + M=1 LM head kVec=8.
// v36 Wave 38: fast skip_rms_norm (S_126 + single-barrier), causal_conv1d small-block full-SM occupancy, split M=1 vs M>=2 matmul occupancy + N<=1024 N-contig cols=4, 2-op emitIsSafeF32.
// v39 Wave 39B: revert f32-widened shmem (restores SM occupancy) + CUDA-matched mParallel M=2..8 geometry (blockSize=64 cols=12 on N=6144, cols=1/2/4 on N=1024/2048/3584).
// v40 Wave 39C: vector<4> shared tiles (LDS.64/STS.64) + load-first A/B/compute + divisible rowUnroll + rms_norm steps 4/5 S_126 + restore M=2..8 cols>=4 A-reuse.
// v41 Wave 39D: predicate-chained N-contig S_126 induction guard + SPIR-V DontInline on __sd_subnormal_* cold SoftFloat32 callees.
// v43 Wave 40B: keep Wave 40 wins (Split-K DV<=256, F16 tailLoop dot/reduce, GDR singleStep rSplits=4 + 107u/91u decay floor, M=1 K-contig candGridX<=384) while restoring 76u F32 attention guard and per-score ifSc.
// v45 Batch 4B Wave 2: whole-window cache refusal + curSeq==0 attention status/causal, 256-lane cooperative NMS, and lstmLayer activation cache refresh.
// v46 Batch 4B Wave 3A: curSeq==0 cache-window refusal stage, along-dim legacy scalar broadcast, lstmLayer float params, dynamic_stitch/dynamic_partition RowGraphs.
// v48 Batch 5C Wave 5-4: spirv.Dot subnormal guard in VulkanSubnormalArithmeticPass + kLoop S_126 induction carry.
// v49 Batch 5C Wave 5-5: gridPartialsOffset + NormContract staged float output.
// v50 Batch 5C Wave 5-6: GRU reset-gated scratch slot O(H^2) + DenseRecurrence unroll cap 512.
// v51 Batch 5C Wave 5-7: NORM stagedOutput storageRound in valueCompute + SCATTER device status record.
// v52 Batch 5C Wave 5-8: NORM FP8 WIDEN_COMPUTE storageRound in FLOAT32.
// v53 ADR-0194 Vulkan dynamic-extent MAP/range + dynamic-spatial CONVOLUTION (conv1d/conv2d/depthwise/deconv2d) via SHAPE_TABLE.
// v55 Wave 5: dynamic channel+kernel loop bounds in VulkanDynamicConvToSpirv + scrub flags.isCustomOp from carrier key.
// v56 Wave 5b: dynamic SHAPE_TABLE SPIR-V lowerings for Gaussian random_normal/randomnormal, shape_of, range, fill/create, and single-pair cast.
// v57 Wave 5b-fix: correctly-rounded IEEE-754 composeRoundedSqrt in VulkanDynamicRandomGaussianToSpirv for bit-exact parity.
// v59 Wave 6: 4-pixel spatial register-tiled conv1d, stride-aligned 4-pixel same-phase deconv2d (0 inner divs), and runtime SAME padding in VulkanDynamicConvToSpirv.
// v61 Wave 7: runtime SHAPE_TABLE forward pad/dilation & 1D-lifted deconv2d strideW/padW iArgs, dynamic bndLoop/zeroLoop bounds, and compact single-loop V3D (subgroupSize<=16) conv1d/deconv2d.
// v62 Wave 9: workgroup-parallel dynamic-extent VulkanDynamicLstmLayerToSpirv (128/256 threads + sharedH/C + parallel bidir).
// v63 Wave 10: 16x16x16 bank-conflict-free shared-memory tiled 1D forward conv in VulkanDynamicConvToSpirv.
// v66 Wave 11C: 3-micro-stage dynamic lstmLayer (16x16 tiled X@Wx GEMM + Wh row-major pack + coalesced recurrence).
// v70 Wave 15B: S_126 hardware-FP32 guarded 32x32x16+16x16x16 conv1d, deconv2d (desktop+V3D), generic conv (V3D), and lstmLayer (wx_proj+recur).
// v72 Wave 16B: Hoisted workgroup-uniform shWhSafe/shHSafe S_126 guard in 1024-thread lstmLayer recur (0 inner checks/branches) + Pi V3D non-precomp S_126 guards.
// v74 Wave 17B: S_126 HW-FP32 LSTM emitGateFinalize/SIGMOID/preGate (1.93x vs Wave 15B) + Wave 15B 32x32x16 conv1d restored.
// v75 Wave 19B: Adaptive 32x32x16+16x16x16 shared-memory tiled 1D-lifted deconv2d (S_126 HW-FP32 guarded, exact col2im order).
// v76 Wave 21: Pure hardware-FP32 3-term Cody-Waite + degree-9/10 minimax emitSinCosF32Fast (nd4j.subnormal_free, zero FP64 ops).
// v79 Wave 26A-3: Split 64x64x16 (8.5 KB smem) vs 32x32x16+16x16x16 (4.3 KB smem) conv1d into 2 SPIR-V binaries (zero VGPR contamination).
// v81 Wave 40: 256-thread 4-gate register-blocked lstmLayer recur + HW-FP32 tanh/sigmoid/gelu + general 2D tiled S_126 GEMM (matmul/xw_plus_b + fused epilogues, benefit=2) + dynamic matmul S_126.
// v82 Wave 41B: Exact tile gridX for dynamic conv1d/deconv2d, coalesced wFormat==0/NWC + branchless interior loads + low-VGPR base+imm indexing in conv1d.
// v89 Wave 45: 16x64x16 narrow-channel wide-spatial conv1d fast path (Kokoro/Piper conv_post).
// v90 Wave 46: ADR-0194 dynamic SHAPE_TABLE broadcast_to, axis gather, and register-cached subgroup-32 fused_layer_norm/rms_norm/skip_rms_norm.
constexpr const char* kVulkanSlotDescriptorVersion = "nd4j-slot-v93";

void clearCarriedOperandValues(kernelspec::SlotOperand& operand) {
  operand.values.clear();
  operand.valuesKnown = false;
  operand.valuesKeyed = false;
  operand.valuesPending = false;
  operand.keyedRangeKnown = false;
  operand.keyedMin = 0.0;
  operand.keyedMax = 0.0;
}

bool hasCarriedOperandValues(const kernelspec::SlotOperand& operand) {
  return !operand.values.empty() || operand.valuesKnown || operand.valuesKeyed ||
         operand.valuesPending || operand.keyedRangeKnown;
}

bool isAlwaysValueIndependentKind(kernelspec::RowProgramKind kind) {
  switch (kind) {
    case kernelspec::RowProgramKind::TOKEN_SAMPLER:
    case kernelspec::RowProgramKind::TOKEN_FILTER:
    case kernelspec::RowProgramKind::CAST:
    case kernelspec::RowProgramKind::MATMUL:
    case kernelspec::RowProgramKind::NORM:
    case kernelspec::RowProgramKind::LOSS_REDUCTION:
    case kernelspec::RowProgramKind::ATTENTION:
    case kernelspec::RowProgramKind::ATTENTION_BP:
    case kernelspec::RowProgramKind::RECURRENT_SCAN:
    case kernelspec::RowProgramKind::CONVOLUTION:
    case kernelspec::RowProgramKind::EINSUM:
    case kernelspec::RowProgramKind::TRIANGULAR_SOLVE:
    case kernelspec::RowProgramKind::COMPACTION:
    case kernelspec::RowProgramKind::OPTIMIZER_UPDATER:
    case kernelspec::RowProgramKind::LINALG:
    case kernelspec::RowProgramKind::CTC:
    case kernelspec::RowProgramKind::SPATIAL_TRANSFORM:
    case kernelspec::RowProgramKind::KV_CACHE_UPDATE:
    case kernelspec::RowProgramKind::KV_SCATTER:
    case kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC:
    case kernelspec::RowProgramKind::VISION_EMBEDDING_MERGE:
    case kernelspec::RowProgramKind::INDEPENDENT_COPY:
    case kernelspec::RowProgramKind::PAGED_KV_APPEND:
    case kernelspec::RowProgramKind::ROTATION:
    case kernelspec::RowProgramKind::POSITION_BIAS:
    case kernelspec::RowProgramKind::RANDOM_GENERATION:
    case kernelspec::RowProgramKind::SHAPE_METADATA:
    case kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE:
    case kernelspec::RowProgramKind::DTYPE_LIMIT:
    case kernelspec::RowProgramKind::FILL:
    case kernelspec::RowProgramKind::SCALAR_FILL:
      return true;
    default:
      return false;
  }
}

bool partReadsParentInput(const kernelspec::RowDispatch& part, size_t input) {
  if (!part.matmulParts.empty() || !part.matmulCombines.empty()) {
    for (const kernelspec::RowDispatch& nested : part.matmulParts) {
      if (partReadsParentInput(nested, input)) return true;
    }
    for (const kernelspec::MatmulScratchCombine& combine : part.matmulCombines) {
      if (combine.leftIsRealInput && combine.left == static_cast<int>(input)) return true;
    }
    return false;
  }
  const int role = static_cast<int>(input);
  const auto holds = [role](const std::vector<int>& roles) {
    return std::find(roles.begin(), roles.end(), role) != roles.end();
  };
  if (!part.partInputRoles.empty()) return holds(part.partInputRoles);
  if (part.kind == kernelspec::RowProgramKind::MATMUL) {
    const kernelspec::MatmulAddressing& a = part.matmulAddressing;
    return a.leftInput == role || holds(a.rightInputs) || holds(a.paramInputs);
  }
  for (const kernelspec::ReduceContract& r : part.reduceOutputs) {
    if (holds(r.dataSrcs)) return true;
  }
  return false;
}

bool sameCarriedOperandMeta(const kernelspec::SlotOperand& a, const kernelspec::SlotOperand& b) {
  return a.role == b.role && a.type == b.type && a.liveType == b.liveType &&
         a.shape == b.shape && a.strides == b.strides && a.order == b.order &&
         a.quantFormat == b.quantFormat && a.flaggedEmpty == b.flaggedEmpty;
}

bool mapInputIsRuntimeData(const kernelspec::RowDispatch& d, size_t idx) {
  if (!d.map.admitted()) return false;
  const int s = static_cast<int>(idx);
  if (d.row != nullptr) {
    if (std::find(d.row->scalarBoundInputs.begin(), d.row->scalarBoundInputs.end(), s) !=
        d.row->scalarBoundInputs.end()) {
      return false;
    }
    for (const auto& lit : d.row->literalIntInputs) {
      if (lit.operandIndex == s) return false;
    }
    // Host-resolved slice_bp / strided_slice_bp window controls are read by
    // resolveSliceWindowCall() when Vulkan re-dispatches the carrier text.
    if (d.row->sliceWindowScatter) {
      const bool masked = d.row->layoutSliceArgs == kernelspec::LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
      const int dataIdx = (!masked && d.slot.inputs.size() == 4) ? 3 : 1;
      if (s != 0 && s != dataIdx && idx < d.slot.inputs.size() && d.slot.inputs[idx].valuesKnown) {
        return false;
      }
    }
  }
  if (d.map.indexRead.present) {
    if (d.map.indexRead.idStream == s) return true;
    return std::find(d.map.indexRead.tableStreams.begin(), d.map.indexRead.tableStreams.end(), s) !=
           d.map.indexRead.tableStreams.end();
  }
  for (const kernelspec::KernelExprMapInput& in : d.map.inputs) {
    if (!in.bound && !in.valueBaked && in.stream == s) return true;
  }
  return false;
}

bool sameRowDispatchProgram(const kernelspec::RowDispatch& a, const kernelspec::RowDispatch& b) {
  if (!a.hasProgram() || !b.hasProgram()) return false;
  if (a.kind != b.kind || a.row != b.row || a.compute != b.compute || a.storage != b.storage ||
      a.partOutputScratch != b.partOutputScratch || a.partInputRoles != b.partInputRoles ||
      a.partArgumentBase != b.partArgumentBase || a.runtimeState.size() != b.runtimeState.size()) {
    return false;
  }
  if (a.slot.iArgs != b.slot.iArgs || a.slot.tArgs != b.slot.tArgs ||
      a.slot.bArgs != b.slot.bArgs || a.slot.dArgs != b.slot.dArgs ||
      a.slot.optionalOutputs != b.slot.optionalOutputs ||
      a.slot.inputs.size() != b.slot.inputs.size() ||
      a.slot.outputs.size() != b.slot.outputs.size()) {
    return false;
  }
  for (size_t i = 0; i < a.slot.inputs.size(); ++i) {
    if (!sameCarriedOperandMeta(a.slot.inputs[i], b.slot.inputs[i])) return false;
  }
  for (size_t o = 0; o < a.slot.outputs.size(); ++o) {
    if (!sameCarriedOperandMeta(a.slot.outputs[o], b.slot.outputs[o])) return false;
  }
  if (a.matmulParts.size() != b.matmulParts.size() ||
      a.matmulCombines.size() != b.matmulCombines.size() ||
      a.matmulLoops.size() != b.matmulLoops.size() ||
      a.matmulScratchElements != b.matmulScratchElements ||
      a.matmulScratchTypes != b.matmulScratchTypes ||
      a.matmulSequence != b.matmulSequence) {
    return false;
  }
  for (size_t l = 0; l < a.matmulLoops.size(); ++l) {
    if (a.matmulLoops[l].first != b.matmulLoops[l].first ||
        a.matmulLoops[l].count != b.matmulLoops[l].count ||
        a.matmulLoops[l].trips != b.matmulLoops[l].trips) {
      return false;
    }
  }
  for (size_t c = 0; c < a.matmulCombines.size(); ++c) {
    if (a.matmulCombines[c].op != b.matmulCombines[c].op ||
        a.matmulCombines[c].left != b.matmulCombines[c].left ||
        a.matmulCombines[c].right != b.matmulCombines[c].right ||
        a.matmulCombines[c].rightScale != b.matmulCombines[c].rightScale ||
        a.matmulCombines[c].output != b.matmulCombines[c].output ||
        a.matmulCombines[c].elements != b.matmulCombines[c].elements ||
        a.matmulCombines[c].leftIsRealInput != b.matmulCombines[c].leftIsRealInput) {
      return false;
    }
  }
  for (size_t p = 0; p < a.matmulParts.size(); ++p) {
    if (!sameRowDispatchProgram(a.matmulParts[p], b.matmulParts[p])) return false;
  }
  if (a.kind == kernelspec::RowProgramKind::DENSE_RECURRENCE &&
      a.denseRecurrence.seqLenIsConstantSource != b.denseRecurrence.seqLenIsConstantSource) {
    return false;
  }
  if (a.matmulParts.empty() && !isAlwaysValueIndependentKind(a.kind)) {
    auto inputNeedsIdenticalValues = [&](size_t idx) -> bool {
      switch (a.kind) {
        case kernelspec::RowProgramKind::REDUCE:
        case kernelspec::RowProgramKind::SCAN:
        case kernelspec::RowProgramKind::ORDER:
        case kernelspec::RowProgramKind::SCATTER_UPDATE:
        case kernelspec::RowProgramKind::SCATTER_INDEX:
          return idx > 0;
        case kernelspec::RowProgramKind::LAYOUT: {
          const int s = static_cast<int>(idx);
          return std::find(a.layout.dataSrcs.begin(), a.layout.dataSrcs.end(), s) == a.layout.dataSrcs.end();
        }
        case kernelspec::RowProgramKind::MAP:
          return !mapInputIsRuntimeData(a, idx);
        case kernelspec::RowProgramKind::DENSE_RECURRENCE:
          return a.denseRecurrence.seqLenIsConstantSource;
        case kernelspec::RowProgramKind::SCALAR_FILL:
          return static_cast<int>(idx) != a.scalarFill.tensorValueInput;
        default:
          return true;
      }
    };
    for (size_t i = 0; i < a.slot.inputs.size(); ++i) {
      if (!inputNeedsIdenticalValues(i)) continue;
      if (a.slot.inputs[i].valuesKnown != b.slot.inputs[i].valuesKnown ||
          a.slot.inputs[i].values != b.slot.inputs[i].values ||
          a.slot.inputs[i].keyedRangeKnown != b.slot.inputs[i].keyedRangeKnown ||
          (a.slot.inputs[i].keyedRangeKnown &&
           (a.slot.inputs[i].keyedMin != b.slot.inputs[i].keyedMin ||
            a.slot.inputs[i].keyedMax != b.slot.inputs[i].keyedMax))) {
        return false;
      }
    }
  }
  return true;
}

void stripUnneededCarriedInputValues(const kernelspec::RowDispatch& dispatched, kernelspec::SlotDescriptor& carried) {
  bool anyValues = false;
  for (const kernelspec::SlotOperand& operand : carried.inputs) {
    if (hasCarriedOperandValues(operand)) {
      anyValues = true;
      break;
    }
  }
  if (!anyValues || !dispatched.hasProgram()) return;

  if (isAlwaysValueIndependentKind(dispatched.kind)) {
    for (kernelspec::SlotOperand& operand : carried.inputs) clearCarriedOperandValues(operand);
    return;
  }

  switch (dispatched.kind) {
    case kernelspec::RowProgramKind::REDUCE:
    case kernelspec::RowProgramKind::SCAN:
    case kernelspec::RowProgramKind::ORDER:
    case kernelspec::RowProgramKind::SCATTER_UPDATE:
    case kernelspec::RowProgramKind::SCATTER_INDEX:
      if (!carried.inputs.empty()) clearCarriedOperandValues(carried.inputs[0]);
      return;
    case kernelspec::RowProgramKind::LAYOUT:
      if (dispatched.layout.supported()) {
        for (int src : dispatched.layout.dataSrcs) {
          if (src >= 0 && static_cast<size_t>(src) < carried.inputs.size()) {
            clearCarriedOperandValues(carried.inputs[static_cast<size_t>(src)]);
          }
        }
      }
      return;
    case kernelspec::RowProgramKind::MAP:
      for (size_t i = 0; i < carried.inputs.size(); ++i) {
        if (!hasCarriedOperandValues(carried.inputs[i])) continue;
        if (mapInputIsRuntimeData(dispatched, i)) clearCarriedOperandValues(carried.inputs[i]);
      }
      return;
    case kernelspec::RowProgramKind::DENSE_RECURRENCE:
      if (!dispatched.denseRecurrence.seqLenIsConstantSource) {
        for (kernelspec::SlotOperand& operand : carried.inputs) clearCarriedOperandValues(operand);
      }
      return;
    case kernelspec::RowProgramKind::SCALAR_FILL:
      if (dispatched.scalarFill.tensorValueInput >= 0 &&
          static_cast<size_t>(dispatched.scalarFill.tensorValueInput) < carried.inputs.size()) {
        clearCarriedOperandValues(carried.inputs[static_cast<size_t>(dispatched.scalarFill.tensorValueInput)]);
      }
      return;
    case kernelspec::RowProgramKind::ROW_GRAPH: {
      std::vector<size_t> candidates;
      candidates.reserve(carried.inputs.size());
      for (size_t i = 0; i < carried.inputs.size(); ++i) {
        if (!hasCarriedOperandValues(carried.inputs[i])) continue;
        // Keep unread compile-time control inputs (stagedOuterSkipsUnreadControlInput requires valuesKnown).
        if (!partReadsParentInput(dispatched, i)) continue;
        candidates.push_back(i);
      }
      if (candidates.empty()) return;
      kernelspec::SlotDescriptor allCleared = carried;
      for (size_t idx : candidates) clearCarriedOperandValues(allCleared.inputs[idx]);
      if (sameRowDispatchProgram(dispatched, kernelspec::dispatchSlot(allCleared))) {
        carried = std::move(allCleared);
        return;
      }
      if (candidates.size() == 1) return;
      kernelspec::SlotDescriptor subsetCleared = carried;
      bool clearedAny = false;
      for (size_t idx : candidates) {
        kernelspec::SlotDescriptor probe = subsetCleared;
        clearCarriedOperandValues(probe.inputs[idx]);
        if (sameRowDispatchProgram(dispatched, kernelspec::dispatchSlot(probe))) {
          subsetCleared = std::move(probe);
          clearedAny = true;
        }
      }
      if (clearedAny) carried = std::move(subsetCleared);
      return;
    }
    default:
      return;
  }
}

}  // namespace

SD_LIB_HIDDEN kernelspec::SlotDescriptor vulkanCarrierDescriptorFromDispatch(
    const kernelspec::SlotDescriptor& slot,
    const kernelspec::RowDispatch& dispatched) {
  kernelspec::SlotDescriptor carried = kernelspec::compilationSlotDescriptor(dispatched);
  // sliceWindowScatter ops validate dL/dz's shape against the window resolved from iArgs
  // when Vulkan re-dispatches the carrier text, so scrubbing window iArgs to 0 makes the
  // re-dispatch reject the call with a [0] window. Keep live iArgs on the carrier.
  if (dispatched.row != nullptr && dispatched.row->sliceWindowScatter) {
    carried.iArgs = slot.iArgs;
  }
  // Eager calls bind SOURCE_CONSTANT on every input so ops whose controls are not
  // declared InputRole::CONTROL still get their host values during dispatchSlot().
  // Strip value snapshots from every runtime DATA operand that does not affect the
  // compiled program so varying data values share one VulkanPipelineCache and
  // VulkanSpirvDiskCache entry instead of recompiling every call.
  stripUnneededCarriedInputValues(dispatched, carried);
  // Canonicalizing wiring must not erase semantic input aliasing.
  for (size_t i = 0; i < carried.inputs.size(); ++i) {
    if (carried.inputs[i].id == kernelspec::SlotOperand::kUnwiredOperand) continue;
    for (size_t j = i + 1; j < carried.inputs.size(); ++j) {
      if (carried.inputs[i].id != carried.inputs[j].id) continue;
      const std::pair<int, int> views{static_cast<int>(i), static_cast<int>(j)};
      if (std::find(carried.sameInputViews.begin(), carried.sameInputViews.end(), views) == carried.sameInputViews.end())
        carried.sameInputViews.push_back(views);
    }
  }
  for (auto* operands : {&carried.inputs, &carried.outputs})
    for (kernelspec::SlotOperand& operand : *operands) operand.id = kernelspec::SlotOperand::kUnwiredOperand;
  // The size-1-axis rule (kernelspec/VendorTensorLayout.h): an axis of extent 1
  // is only ever addressed at coordinate 0, so its stride reaches no address and
  // no instruction. Layouts that differ only there -- a fresh [1, V] array and a
  // reshaped [V] -> [1, V] view record different leading strides -- address the
  // same bytes and lower to the same words, so they must share one carrier
  // text. Each such stride takes the value the dense chain of the operand's
  // order implies at its position (normalizeSizeOneStrides' rule).
  for (auto* operands : {&carried.inputs, &carried.outputs})
    for (kernelspec::SlotOperand& operand : *operands) {
      const int rank = static_cast<int>(operand.shape.size());
      if (rank == 0 || operand.strides.size() != operand.shape.size()) continue;
      if (operand.order == 'f') {
        for (int i = 0; i < rank; ++i)
          if (operand.shape[i] == 1) operand.strides[i] = i == 0 ? 1 : operand.strides[i - 1] * operand.shape[i - 1];
      } else {
        for (int i = rank - 1; i >= 0; --i)
          if (operand.shape[i] == 1)
            operand.strides[i] = i == rank - 1 ? 1 : operand.strides[i + 1] * operand.shape[i + 1];
      }
    }
  // Placement is not capability (DeviceProfile::profileKey): two identical
  // devices share one compiled stage.
  carried.device.ordinal = -1;
  // Scrub plan-local slot indices and freeze/CUDA-only metadata that dispatchSlot()
  // and VulkanOpLowerings never read. ValueTextWriter serializes all of SlotFlags
  // and FusedChain into the MLIR carrier string, so leaving plan-local indices
  // (fusedChainSlots, fusedChainSecondaryInputSources, inPlaceFusedInputIdx,
  // ltEpilogue*SourceIdx, *PendingSlot) or pre/post-freeze flags (isDynamicShape,
  // inPlaceFused, needsIntLongSync) unnormalized fractured VulkanPipelineCache and
  // VulkanSpirvDiskCache across identical layers and forced eager vs precompile to
  // compile duplicate bit-identical SPIR-V binaries.
  {
    // Never carry flags.isCustomOp into the carrier key: EagerDispatch leaves it false
    // while NativePlanCompiler sets it true for every custom op, and no lowering reads it,
    // which otherwise compiles every custom op twice (eager vs captured segment) into
    // bit-identical SPIR-V.
    graph::SlotFlags cleanFlags{};
    cleanFlags.outputShapeDependsOnInputValues = carried.flags.outputShapeDependsOnInputValues;
    cleanFlags.priorOutputInputs = carried.flags.priorOutputInputs;
    cleanFlags.structuralIArgCount = carried.flags.structuralIArgCount;
    carried.flags = cleanFlags;

    // Normalize all-zero optionalOutputs ({0, ...} from plan slots vs {} from eager slots)
    // to empty: every reader treats out-of-range and 0 identically, so keeping trailing
    // zeros otherwise doubles pipeline compiles across eager warmup and segment capture.
    if (std::all_of(carried.optionalOutputs.begin(), carried.optionalOutputs.end(),
                    [](uint8_t elided) { return elided == 0; })) {
      carried.optionalOutputs.clear();
    }

    graph::FusedChain cleanChain{};
    if (carried.opName == "fused_elementwise_chain" && !carried.iArgs.empty()) {
      const size_t n = std::min(carried.iArgs.size(), static_cast<size_t>(graph::MAX_FUSED_CHAIN));
      for (size_t m = 0; m < n; ++m) {
        cleanChain.fusedChainSecondaryPolicy[m] = carried.fusedChain.fusedChainSecondaryPolicy[m];
        if (cleanChain.fusedChainSecondaryPolicy[m] == graph::FUSED_SECONDARY_CONSTANT) {
          cleanChain.fusedChainSecondaryConstant[m] = carried.fusedChain.fusedChainSecondaryConstant[m];
        }
      }
    }
    carried.fusedChain = cleanChain;
  }
  return carried;
}

kernelspec::SlotDescriptor vulkanCarrierDescriptor(const kernelspec::SlotDescriptor& slot) {
  return vulkanCarrierDescriptorFromDispatch(slot, kernelspec::dispatchSlot(slot));
}

void vulkanCarrierRange(const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>& segmentOutputs,
                        std::vector<kernelspec::SlotDescriptor>& carriedMembers, std::vector<LongType>& carriedOutputs) {
  // Each distinct plan id becomes its first-appearance ordinal across the
  // range (members in order; inputs, then outputs). planDispatchRange reads
  // ids only by equality, so the carried range plans exactly what the
  // recorder admitted, and a range that differs only in placement keeps one
  // carrier text (the pipeline / SPIR-V artifact key).
  std::vector<LongType> seen;
  const auto canonical = [&seen](LongType id) -> LongType {
    if (id == kernelspec::SlotOperand::kUnwiredOperand) return id;
    for (size_t i = 0; i < seen.size(); ++i)
      if (seen[i] == id) return static_cast<LongType>(i);
    seen.push_back(id);
    return static_cast<LongType>(seen.size() - 1);
  };
  carriedMembers.clear();
  carriedMembers.reserve(members.size());
  for (const kernelspec::RowDispatch& member : members) {
    kernelspec::SlotDescriptor carried = vulkanCarrierDescriptor(member.slot);
    if (carried.inputs.size() != member.slot.inputs.size() || carried.outputs.size() != member.slot.outputs.size())
      THROW_EXCEPTION("vulkanCarrierRange: the carrier descriptor changed a member's operand count");
    for (size_t i = 0; i < carried.inputs.size(); ++i) carried.inputs[i].id = canonical(member.slot.inputs[i].id);
    for (size_t k = 0; k < carried.outputs.size(); ++k) carried.outputs[k].id = canonical(member.slot.outputs[k].id);
    carriedMembers.push_back(std::move(carried));
  }
  // A published id no member names does not shape the range's plan.
  carriedOutputs.clear();
  for (LongType id : segmentOutputs)
    for (size_t i = 0; i < seen.size(); ++i)
      if (seen[i] == id) {
        carriedOutputs.push_back(static_cast<LongType>(i));
        break;
      }
}

std::string vulkanEncodeSlotDescriptor(const kernelspec::SlotDescriptor& slot) {
  kernelspec::ValueTextWriter out;
  out.slot(slot);
  return std::string(kVulkanSlotDescriptorVersion) + ' ' + out.str();
}

bool vulkanDecodeSlotDescriptor(const std::string& text, kernelspec::SlotDescriptor& slot, std::string& why) {
  kernelspec::ValueTextReader in(text);
  const std::string version = in.token();
  if (!in.failed() && version != kVulkanSlotDescriptorVersion) {
    why = "carrier descriptor version '" + version + "' is not " + kVulkanSlotDescriptorVersion;
    return false;
  }
  kernelspec::SlotDescriptor decoded = in.slot();
  if (in.failed()) {
    why = "carrier descriptor " + in.why();
    return false;
  }
  if (!in.atEnd()) {
    why = "carrier descriptor holds trailing tokens";
    return false;
  }
  slot = std::move(decoded);
  return true;
}

std::string vulkanRowDispatchCarrier(const std::vector<std::string>& argumentTypes,
                                     const kernelspec::SlotDescriptor& slot, size_t stage) {
  return kernelspec::spirvRowDispatchCarrier(
      argumentTypes, vulkanEncodeSlotDescriptor(slot), stage);
}

std::string vulkanRowDispatchRangeCarrier(const std::vector<std::string>& argumentTypes,
                                          const std::vector<kernelspec::SlotDescriptor>& members,
                                          const std::vector<LongType>& segmentOutputs, size_t stage) {
  if (members.empty()) return {};
  std::string module = "module {\n  func.func @main(";
  for (size_t i = 0; i < argumentTypes.size(); ++i) {
    if (argumentTypes[i].empty()) return {};
    module += (i > 0 ? ", %arg" : "%arg") + std::to_string(i) + ": memref<" + argumentTypes[i] + ">";
  }
  module += ") {\n    \"scf.execute_region\"() ({\n      \"scf.yield\"() : () -> ()\n    }) {";
  module += std::string(kVulkanRowDispatchRangeAttr) + " = [";
  for (size_t i = 0; i < members.size(); ++i) {
    if (i > 0) module += ", ";
    module += "\"" + vulkanEncodeSlotDescriptor(members[i]) + "\"";
  }
  module += "], ";
  module += std::string(kVulkanRowDispatchRangeOutputsAttr) + " = [";
  for (size_t i = 0; i < segmentOutputs.size(); ++i) {
    if (i > 0) module += ", ";
    module += std::to_string(static_cast<long long>(segmentOutputs[i])) + " : i64";
  }
  module += "], ";
  module += std::string(kVulkanRowDispatchStageAttr) + " = " + std::to_string(stage) + " : i64} : () -> ()\n";
  module += "    return\n  }\n}\n";
  return module;
}

// This string IS genuine MLIR element-type text, not a coincidentally equal
// separate dialect: vulkanRowDispatchCarrier (above) and
// VulkanSegmentRecorder.cpp's `elementOf` splice it straight into
// `memref<...x TYPE>` text that becomes the pre-lowering MLIR module MLIR's
// own parser reads (and the pipeline/SPIR-V disk-cache key, ADR-0115). Both
// consumers are reading/writing MLIR builtin-type syntax, so this is
// ElementTypeTable.h's own mlirElementSpelling(type, /*asStorage=*/true)
// (BOOL's i8 byte, not i1, exactly as Vulkan's MemRef ABI has always stored
// it) -- not a second Vulkan-only spelling table. Every MLIR-type-building
// consumer of the same fact calls ElementTypeMlir.h's kspecElementType(type,
// /*asStorage=*/true) directly, and SpirvLaneTypeState.h's bindTypes reads
// elementTypeInfo(types.storage).storageBits.
const char* vulkanStorageElementType(sd::DataType type) { return kernelspec::mlirElementSpelling(type, true); }

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN || HAVE_LEVELZERO

#if defined(HAVE_VULKAN) && HAVE_VULKAN

namespace sd {
namespace graph {

bool planVulkanCoalescedMatmul(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                               size_t stageIndex, const kernelspec::DeviceProfile& device,
                               VulkanCoalescedMatmulPlan& plan) {
  plan = VulkanCoalescedMatmulPlan{};
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::MATMUL ||
      d.slot.opName != "matmul" || !d.matmulParts.empty() || !d.runtimeState.empty()) {
    return false;
  }
  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported() || !d.matmulProgram.passes.empty() || d.matmulProgram.hasLeftPrologue() ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || a.outputScratch >= 0) {
    return false;
  }
  if (d.matmul.alpha != 1.0 || d.matmul.beta != 0.0 || d.matmulProgram.epilogue.nodes().size() > 1) {
    return false;
  }
  if (d.compute != DataType::FLOAT32) return false;
  if (a.batch < 1 || a.m < 1 || a.k < 32 || a.n < 1) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty()) return false;
  const kernelspec::KernelStage& stage = stages.stages[0];
  const bool cooperativeSmallGemv =
      stage.lanes > 0 && d.matmul.kind == kernelspec::MatmulProgramKind::TILED_DOT;
  if ((stage.lanes != 0 && !cooperativeSmallGemv) || !stage.rowExtents.empty() ||
      stage.rows != a.batch * a.m * a.n) {
    return false;
  }

  const size_t numInputs = d.slot.inputs.size();
  const size_t numOutputs = d.slot.outputs.size();
  if (numOutputs < 1 || a.leftInput < 0 || static_cast<size_t>(a.leftInput) >= numInputs ||
      a.rightInputs[0] < 0 || static_cast<size_t>(a.rightInputs[0]) >= numInputs) {
    return false;
  }

  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& outOp = d.slot.outputs[0];
  auto isSupportedFloatStorage = [](DataType dt) {
    return dt == DataType::HALF || dt == DataType::FLOAT32;
  };
  if (!isSupportedFloatStorage(leftOp.type) || !isSupportedFloatStorage(rightOp.type) ||
      !isSupportedFloatStorage(outOp.type)) {
    return false;
  }
  if (leftOp.strides.size() != a.left.size() || rightOp.strides.size() != a.rights[0].size() ||
      outOp.strides.size() != a.output.size()) {
    return false;
  }
  for (LongType s : leftOp.strides) if (s < 0) return false;
  for (LongType s : rightOp.strides) if (s < 0) return false;
  for (LongType s : outOp.strides) if (s < 0) return false;

  // Verify B is simple along K and N, either K-contiguous (stride(K)==1, stride(N)>1)
  // or N-contiguous (stride(N)==1, stride(K)>1).
  int bKCount = 0, bNCount = 0;
  LongType bStrideK = -1, bStrideN = -1;
  for (size_t i = 0; i < a.rights[0].size(); ++i) {
    const kernelspec::MatmulDim& dim = a.rights[0][i];
    if (dim.component == kernelspec::MatmulDim::M) return false;
    if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      bStrideK = rightOp.strides[i];
      ++bKCount;
    } else if (dim.component == kernelspec::MatmulDim::N) {
      if (dim.divisor != 1 || dim.extent != a.n) return false;
      bStrideN = rightOp.strides[i];
      ++bNCount;
    }
  }
  const bool bKContig = (bKCount == 1 && bNCount == 1 && bStrideK == 1 && bStrideN > 1);
  const bool bNContig = (bKCount == 1 && bNCount == 1 && bStrideN == 1 && bStrideK > 1);
  if (!bKContig && !bNContig) return false;

  // Verify A is simple along K (and inspect simple M axis for multi-row B-reuse).
  int aKCount = 0;
  LongType aStrideK = -1;
  int aMCount = 0;
  LongType aStrideM = 0;
  bool aSimpleM = true;
  for (size_t i = 0; i < a.left.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.left[i];
    if (dim.component == kernelspec::MatmulDim::N) return false;
    if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      aStrideK = leftOp.strides[i];
      ++aKCount;
    } else if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) {
        aSimpleM = false;
      } else {
        aStrideM = leftOp.strides[i];
        ++aMCount;
      }
    }
  }
  if (aKCount != 1 || aStrideK < 0) return false;

  // Verify C carries no K axis (and inspect simple M axis for multi-row B-reuse).
  int cMCount = 0;
  LongType cStrideM = 0;
  bool cSimpleM = true;
  for (size_t i = 0; i < a.output.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.output[i];
    if (dim.component == kernelspec::MatmulDim::K) return false;
    if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) {
        cSimpleM = false;
      } else {
        cStrideM = outOp.strides[i];
        ++cMCount;
      }
    }
  }

  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  const kernelspec::StageSchedule baseSched = kernelspec::spirvStageSchedule(stage.rows, 0, false, limits);
  if (baseSched.blockSize < 32 || (baseSched.blockSize % 32) != 0 || baseSched.gridStrides()) {
    return false;
  }

  const bool singleRow = (a.batch == 1 && a.m == 1);
  const int64_t elemBytesA = leftOp.type == DataType::HALF ? 2 : 4;
  const int64_t elemBytesB = rightOp.type == DataType::HALF ? 2 : 4;

  // High-occupancy N-contiguous ([K, N], bStrideN == 1) TILED_DOT GEMV:
  // - Large-N (baseSched.gridX >= 64, e.g. lm_head N=49280): 64 cols/WG, kLanes=1
  //   (6+ full waves, zero shared mem, zero barriers, 4-way load-first pipelining).
  // - Small-N (baseSched.gridX < 64, e.g. N=192/576/1536): 8 cols/WG x 16 kLanes
  //   (blockSize=128 -> 2x more active SMs, 4x kLanes=64 divides K=576/1536 cleanly,
  //   2 subgroup XOR shuffles + 3-add warp merge).
  if (bNContig) {
    if (d.matmul.kind != kernelspec::MatmulProgramKind::TILED_DOT) return false;
    if (!singleRow || a.k < 128) return false;
    int64_t colsPerWg = 8;
    int64_t blockSize = 128;
    int64_t kLanes = 16;
    if (baseSched.gridX >= 64) {
      colsPerWg = (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < 64) ? 32 : 64;
      blockSize = colsPerWg;
      kLanes = 1;
    } else {
      if (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < blockSize) {
        blockSize = device.maxWorkgroupSize >= 64 ? 64 : 32;
      }
      if (blockSize < colsPerWg || (blockSize % colsPerWg) != 0) return false;
      kLanes = blockSize / colsPerWg;
      if (kLanes < 2) return false;
    }
    const int64_t gridX = (a.n + colsPerWg - 1) / colsPerWg;
    if (gridX < 1 || gridX > limits.maxGroupCountX) return false;
    plan.gridX = gridX;
    plan.blockSize = blockSize;
    plan.colsPerWg = colsPerWg;
    plan.kLanes = kLanes;
    plan.bStrideN = 1;
    plan.bStrideK = bStrideK;
    plan.aStrideK = aStrideK;
    plan.kContiguous = false;
    plan.singleRow = true;
    plan.nExact = (a.n % colsPerWg) == 0;
    return true;
  }

  const bool narrowSubgroupGpu = device.subgroupSize > 0 && device.subgroupSize <= 16;
  int64_t blockSize = baseSched.blockSize;
  int64_t colsPerWg = baseSched.blockSize;
  int64_t gridX = baseSched.gridX;
  if (narrowSubgroupGpu && blockSize > 128 && (a.n % 128) == 0) {
    const int64_t candGridX = (a.batch * a.m) * (a.n / 128);
    if (candGridX >= 1 && candGridX <= limits.maxGroupCountX) {
      blockSize = 128;
      colsPerWg = 128;
      gridX = candGridX;
    }
  }
  // Multi-row B-reuse (e.g. MTP K=4 verifier M=5): one workgroup loads each B
  // K-slab ONCE into shared memory and accumulates all mTile == a.m rows in
  // registers, cutting DRAM bandwidth on lm_head & linear projections by up to Mx.
  // Cap mTile at 4 on narrow-subgroup GPUs (Broadcom V3D 4.2, 64 physical QPU
  // registers) to stay within the 4-thread/slice register budget without spills.
  const int64_t maxMultiRowM = narrowSubgroupGpu ? 4 : 8;
  const bool useMultiRowReuse =
      a.m >= 2 && a.m <= maxMultiRowM && a.k >= 128 && aSimpleM && cSimpleM && aMCount == 1 && cMCount == 1;
  const int64_t mTile = useMultiRowReuse ? a.m : 1;
  const int64_t rowGroupsFactor = useMultiRowReuse ? a.batch : (a.batch * a.m);

  // High-occupancy sub-warp column tiling for narrow/small-N GEMV and small-batch
  // projections (e.g. GDN a_proj/b_proj N=16, decode M=1, or MTP M=5 where
  // baseSched.gridX is 1..112, leaving most SMs idle on wide GPUs), plus
  // kVec=4 (LDG.E.64) blockSize=64 tiling for large-vocab lm_head projections,
  // all preserving strictly ascending SERIAL_FMA / TILED_DOT order.
  if (a.n < 32) {
    for (int64_t candidateCols : {int64_t{1}, int64_t{2}, int64_t{4}, int64_t{8}, int64_t{16}}) {
      if (!singleRow && !useMultiRowReuse && (a.n % candidateCols) != 0) continue;
      const int64_t groupsPerRow = (a.n + candidateCols - 1) / candidateCols;
      const int64_t candGridX = rowGroupsFactor * groupsPerRow;
      if (candGridX < 1 || candGridX > limits.maxGroupCountX) continue;
      if (candGridX <= 1024 || candidateCols == 16) {
        blockSize = 32;
        colsPerWg = candidateCols;
        gridX = candGridX;
        break;
      }
    }
  } else if (a.k >= 128 && a.n <= 16384 && useMultiRowReuse) {
    // High-reuse multi-row (M=2..8) geometry: amortize mTile A-row loads across
    // >= 4 columns of B while keeping mParallel active (colsPerWg * mTile <= blockSize):
    // N > 4096 -> blockSize=64, cols=12 (60/64 lanes active); N <= 4096 -> cols in {4, 8, 16, 32}.
    if (a.n > 4096 && (device.maxWorkgroupSize == 0 || device.maxWorkgroupSize >= 64)) {
      const int64_t rawCols = std::max<int64_t>(2, std::min<int64_t>(16, (64 / mTile) & ~int64_t{1}));
      const int64_t groupsPerRow = (a.n + rawCols - 1) / rawCols;
      const int64_t candGridX = rowGroupsFactor * groupsPerRow;
      if (candGridX >= 1 && candGridX <= limits.maxGroupCountX) {
        blockSize = 64;
        colsPerWg = rawCols;
        gridX = candGridX;
      }
    } else {
      static constexpr int64_t kMultiRowCandidates[] = {4, 8, 16, 32};
      for (int64_t candidateCols : kMultiRowCandidates) {
        const int64_t groupsPerRow = (a.n + candidateCols - 1) / candidateCols;
        const int64_t candGridX = rowGroupsFactor * groupsPerRow;
        if (candGridX < 1 || candGridX > limits.maxGroupCountX) continue;
        if (candGridX <= 1024 || candidateCols == 32) {
          blockSize = 32;
          colsPerWg = candidateCols;
          gridX = candGridX;
          break;
        }
      }
    }
  } else if (a.k >= 128 && a.n <= 16384 && baseSched.gridX < 256) {
    static constexpr int64_t kSingleRowCandidates[] = {1, 2, 4, 8, 16, 32};
    for (int64_t candidateCols : kSingleRowCandidates) {
      if (!singleRow && (a.n % candidateCols) != 0) continue;
      const int64_t groupsPerRow = (a.n + candidateCols - 1) / candidateCols;
      const int64_t candGridX = rowGroupsFactor * groupsPerRow;
      if (candGridX < 1 || candGridX > limits.maxGroupCountX) continue;
      if (candGridX <= 384 || candidateCols == 32) {
        blockSize = 32;
        colsPerWg = candidateCols;
        gridX = candGridX;
        break;
      }
    }
  } else if (a.k >= 128 && baseSched.blockSize == 256 &&
             (singleRow || useMultiRowReuse || (a.n % 64) == 0)) {
    // Large-N (e.g. LM head N=248320): 64 cols/WG x 64 threads gives 100% active lanes,
    // 60.6 warps/SM, and ~899 GB/s on both M=1 and M>=2 without kVec=8 register bloat.
    const int64_t groupsPerRow = (a.n + 63) / 64;
    const int64_t candGridX = rowGroupsFactor * groupsPerRow;
    if (candGridX >= 1 && candGridX <= limits.maxGroupCountX) {
      blockSize = 64;
      colsPerWg = 64;
      gridX = candGridX;
    }
  }

  const bool nExact = (a.n % colsPerWg) == 0;
  if (!singleRow && !useMultiRowReuse && !nExact) return false;

  constexpr int64_t kWarpLanes = 32;
  const int64_t shMemCap =
      device.sharedMemoryBytes > 16384
          ? std::min<int64_t>(device.sharedMemoryBytes - 1024, 32768)
          : 16000;
  const int64_t maxKVec = narrowSubgroupGpu
      ? (mTile > 1 ? 1 : 2)
      : (colsPerWg <= 8 ? 8 : (colsPerWg <= 64 ? 4 : (colsPerWg <= 128 ? 2 : 1)));
  int64_t kVec = 0;
  int64_t tileK = 0;
  int64_t bShStride = 0;
  for (int64_t candidate : {int64_t{8}, int64_t{4}, int64_t{2}, int64_t{1}}) {
    if (candidate > maxKVec) continue;
    const int64_t tk = kWarpLanes * candidate;
    if (candidate > 1 && tk > a.k) continue;
    // Pad by +4 when candidate >= 4 so vector<4> shared tiles stay 4-element aligned
    // with odd vector stride (0 bank conflicts on LDS.64/LDS.128), else +2 for f16 / +1 for f32.
    const int64_t stride = candidate >= 4 ? (tk + 4) : (tk + (elemBytesB == 2 ? 2 : 1));
    if (colsPerWg * stride * elemBytesB + mTile * tk * elemBytesA <= shMemCap) {
      kVec = candidate;
      tileK = tk;
      bShStride = stride;
      break;
    }
  }
  if (kVec == 0) return false;

  const int64_t rowsPerStep = blockSize / kWarpLanes;
  if (rowsPerStep < 1 || (blockSize % kWarpLanes) != 0 || (colsPerWg % rowsPerStep) != 0) {
    return false;
  }

  plan.gridX = gridX;
  plan.blockSize = blockSize;
  plan.colsPerWg = colsPerWg;
  plan.rowsPerStep = rowsPerStep;
  plan.rowSteps = colsPerWg / rowsPerStep;
  plan.kVec = kVec;
  plan.tileK = tileK;
  plan.bShStride = bShStride;
  plan.mTile = mTile;
  plan.bStrideN = bStrideN;
  plan.aStrideK = aStrideK;
  plan.aStrideM = useMultiRowReuse ? aStrideM : 0;
  plan.cStrideM = useMultiRowReuse ? cStrideM : 0;
  plan.singleRow = singleRow;
  plan.nExact = nExact;
  return true;
}

bool planVulkanCoalescedMatmulRange(const std::vector<kernelspec::RowDispatch>& members,
                                    const kernelspec::DispatchRangePlan& rangePlan,
                                    const kernelspec::KernelStages& matmulStages,
                                    const kernelspec::DeviceProfile& device,
                                    VulkanCoalescedMatmulPlan& plan) {
  plan = VulkanCoalescedMatmulPlan{};
  if (members.size() != 2 || !rangePlan.ok()) return false;
  const kernelspec::RowDispatch& mm = members[0];
  const kernelspec::RowDispatch& ep = members[1];
  if (mm.kind != kernelspec::RowProgramKind::MATMUL || mm.slot.opName != "matmul" ||
      ep.slot.opName != "cast" ||
      (ep.kind != kernelspec::RowProgramKind::CAST && ep.kind != kernelspec::RowProgramKind::MAP)) {
    return false;
  }
  if (ep.kind == kernelspec::RowProgramKind::CAST &&
      (ep.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
       ep.castPairs.size() != 1 || ep.castPairs[0].source != 0)) {
    return false;
  }
  if (mm.slot.outputs.size() != 1 || ep.slot.inputs.size() != 1 || ep.slot.outputs.size() != 1) {
    return false;
  }
  bool epOnlyShapeTable = true;
  for (size_t s = 0; s < ep.runtimeState.size(); ++s) {
    if (kernelspec::runtimeStateContent(ep, s) != kernelspec::RuntimeStateContent::SHAPE_TABLE) {
      epOnlyShapeTable = false;
      break;
    }
  }
  const size_t expectedRangeInputs =
      mm.slot.inputs.size() + (rangePlan.kernel.shapeTableInput >= 0 ? 1u : 0u);
  if (rangePlan.kernel.outputs.size() != 1 || rangePlan.kernel.inputs.size() != expectedRangeInputs ||
      !rangePlan.kernel.runtimeStateSources.empty() || !mm.runtimeState.empty() || !epOnlyShapeTable) {
    return false;
  }
  const kernelspec::SlotOperand& mmOut = mm.slot.outputs[0];
  const kernelspec::SlotOperand& epOut = ep.slot.outputs[0];
  if ((epOut.type != DataType::FLOAT32 && epOut.type != DataType::HALF) ||
      epOut.shape != mmOut.shape || epOut.strides.size() != mmOut.strides.size()) {
    return false;
  }
  for (LongType s : epOut.strides) {
    if (s < 0) return false;
  }
  if (!planVulkanCoalescedMatmul(mm, matmulStages, 0, device, plan)) return false;
  // Re-resolve cStrideM from the cast output operand's own strides in case its
  // row pitch differs from the intermediate matmul output buffer.
  if (plan.mTile > 1) {
    const kernelspec::MatmulAddressing& a = mm.matmulAddressing;
    int cMCount = 0;
    LongType epCStrideM = 0;
    for (size_t i = 0; i < a.output.size(); ++i) {
      if (a.output[i].component == kernelspec::MatmulDim::M) {
        if (a.output[i].divisor != 1 || a.output[i].extent != a.m) return false;
        epCStrideM = epOut.strides[i];
        ++cMCount;
      }
    }
    if (cMCount != 1) return false;
    plan.cStrideM = epCStrideM;
  }
  return true;
}

namespace {

// Resolves a single effective linear stride for all axes with `component == target`
// (ignoring size-1 axes and collapsing contiguous multi-axis M groupings such as
// 3D xw_plus_b `[1, T, K]` or `[B, T, K]` into one linear `m * stride`).
bool resolveLinearMatmulAxisStride(const std::vector<kernelspec::MatmulDim>& dims,
                                   const std::vector<LongType>& strides,
                                   kernelspec::MatmulDim::Component target,
                                   LongType expectedExtent,
                                   LongType& outStride) {
  outStride = 0;
  if (dims.size() != strides.size()) return false;
  bool foundAny = false;
  LongType baseStride = -1;
  LongType productExtent = 1;
  for (size_t i = 0; i < dims.size(); ++i) {
    const kernelspec::MatmulDim& dim = dims[i];
    if (dim.component != target) continue;
    if (strides[i] < 0) return false;
    if (dim.extent <= 1) continue;
    if (dim.divisor == 1) {
      if (baseStride >= 0) return false;
      baseStride = strides[i];
    }
    productExtent *= dim.extent;
    foundAny = true;
  }
  if (!foundAny) {
    if (expectedExtent == 1) {
      outStride = 0;
      return true;
    }
    return false;
  }
  if (baseStride < 0 || productExtent != expectedExtent) return false;
  for (size_t i = 0; i < dims.size(); ++i) {
    const kernelspec::MatmulDim& dim = dims[i];
    if (dim.component != target || dim.extent <= 1) continue;
    if (strides[i] != baseStride * dim.divisor) return false;
  }
  outStride = baseStride;
  return true;
}

}  // namespace

SD_LIB_HIDDEN bool buildVulkanTiledGemmPlan(const kernelspec::RowDispatch& d,
                                            const kernelspec::KernelStages& stages,
                                            size_t stageIndex,
                                            const kernelspec::DeviceProfile& device,
                                            VulkanTiledGemmPlan& plan) {
  plan = VulkanTiledGemmPlan{};
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::MATMUL ||
      !d.matmulParts.empty()) {
    return false;
  }
  const bool isMatmul = (d.slot.opName == "matmul");
  const bool isXwPlusB = (d.slot.opName == "xw_plus_b");
  if (!isMatmul && !isXwPlusB) return false;

  bool hasShapeTable = false;
  if (d.runtimeState.size() == 1 &&
      kernelspec::runtimeStateContent(d, 0) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
    hasShapeTable = true;
  } else if (!d.runtimeState.empty()) {
    return false;
  }
  if (hasShapeTable && !isXwPlusB) return false;

  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported() || !d.matmulProgram.passes.empty() || d.matmulProgram.hasLeftPrologue() ||
      a.rightInputs.size() != 1 || a.outputScratch >= 0) {
    return false;
  }
  if (d.matmul.alpha != 1.0 || d.matmul.beta != 0.0 || d.compute != DataType::FLOAT32) return false;
  const bool hasBias = isXwPlusB && a.paramInputs.size() == 1;
  if (isMatmul) {
    if (!a.paramInputs.empty() || d.matmulProgram.epilogue.nodes().size() > 1) return false;
  } else {
    if (a.paramInputs.size() > 1) return false;
    if (!hasBias && d.matmulProgram.epilogue.nodes().size() > 1) return false;
  }
  if (a.batch < 1 || a.m < 1 || a.n < 1 || a.k < (hasShapeTable ? 1 : 16)) return false;
  if (isXwPlusB && a.m < 8) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty()) return false;
  const kernelspec::KernelStage& stage = stages.stages[0];
  if (stage.lanes != 0) return false;
  if (hasShapeTable) {
    if (stage.rowExtents.empty()) return false;
  } else {
    if (!stage.rowExtents.empty() || stage.rows != a.batch * a.m * a.n) return false;
  }

  int shapeTableArgIdx = -1;
  if (hasShapeTable) {
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
        kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32 ||
        kernel.outputs.size() != 1) {
      return false;
    }
    shapeTableArgIdx = kernel.shapeTableInput;
  }

  const size_t numInputs = d.slot.inputs.size();
  const size_t numOutputs = d.slot.outputs.size();
  if (numOutputs != 1 || a.leftInput < 0 || static_cast<size_t>(a.leftInput) >= numInputs ||
      a.rightInputs[0] < 0 || static_cast<size_t>(a.rightInputs[0]) >= numInputs) {
    return false;
  }
  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& outOp = d.slot.outputs[0];
  if (hasShapeTable &&
      (a.batch != 1 || leftOp.shape.size() != 2 || rightOp.shape.size() != 2 || outOp.shape.size() != 2)) {
    return false;
  }
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  if (!isSupportedFloat(leftOp.type) || !isSupportedFloat(rightOp.type) || !isSupportedFloat(outOp.type)) {
    return false;
  }
  if (leftOp.strides.size() != a.left.size() || rightOp.strides.size() != a.rights[0].size() ||
      outOp.strides.size() != a.output.size()) {
    return false;
  }
  for (LongType s : leftOp.strides) if (s < 0) return false;
  for (LongType s : rightOp.strides) if (s < 0) return false;
  for (LongType s : outOp.strides) if (s < 0) return false;
  for (const auto& dim : a.left) if (dim.component == kernelspec::MatmulDim::N) return false;
  for (const auto& dim : a.rights[0]) if (dim.component == kernelspec::MatmulDim::M) return false;
  for (const auto& dim : a.output) if (dim.component == kernelspec::MatmulDim::K) return false;

  int aM = 0, aK = 1, bK = 0, bN = 1, cM = 0, cN = 1;
  if (hasShapeTable) {
    aM = aK = bK = bN = cM = cN = -1;
    for (int i = 0; i < 2; ++i) {
      if (a.left[i].component == kernelspec::MatmulDim::M && a.left[i].divisor == 1) aM = i;
      else if (a.left[i].component == kernelspec::MatmulDim::K && a.left[i].divisor == 1) aK = i;
      if (a.rights[0][i].component == kernelspec::MatmulDim::K && a.rights[0][i].divisor == 1) bK = i;
      else if (a.rights[0][i].component == kernelspec::MatmulDim::N && a.rights[0][i].divisor == 1) bN = i;
      if (a.output[i].component == kernelspec::MatmulDim::M && a.output[i].divisor == 1) cM = i;
      else if (a.output[i].component == kernelspec::MatmulDim::N && a.output[i].divisor == 1) cN = i;
    }
    if (aM < 0 || aK < 0 || bK < 0 || bN < 0 || cM < 0 || cN < 0) return false;
  }

  LongType aStrideM = 0, aStrideK = 0, bStrideK = 0, bStrideN = 0, cStrideM = 0, cStrideN = 0;
  if (!resolveLinearMatmulAxisStride(a.left, leftOp.strides, kernelspec::MatmulDim::M, a.m, aStrideM) ||
      !resolveLinearMatmulAxisStride(a.left, leftOp.strides, kernelspec::MatmulDim::K, a.k, aStrideK) ||
      !resolveLinearMatmulAxisStride(a.rights[0], rightOp.strides, kernelspec::MatmulDim::K, a.k, bStrideK) ||
      !resolveLinearMatmulAxisStride(a.rights[0], rightOp.strides, kernelspec::MatmulDim::N, a.n, bStrideN) ||
      !resolveLinearMatmulAxisStride(a.output, outOp.strides, kernelspec::MatmulDim::M, a.m, cStrideM) ||
      !resolveLinearMatmulAxisStride(a.output, outOp.strides, kernelspec::MatmulDim::N, a.n, cStrideN)) {
    return false;
  }

  LongType biasStrideN = 0;
  int biasInput = -1;
  if (hasBias) {
    biasInput = a.paramInputs[0];
    if (biasInput < 0 || static_cast<size_t>(biasInput) >= numInputs || a.params.empty()) return false;
    const kernelspec::SlotOperand& biasOp = d.slot.inputs[static_cast<size_t>(biasInput)];
    if (!isSupportedFloat(biasOp.type) || biasOp.strides.size() != a.params[0].size()) return false;
    if (hasShapeTable && biasOp.shape.size() != 1) return false;
    for (LongType s : biasOp.strides) if (s < 0) return false;
    for (const auto& dim : a.params[0]) {
      if (dim.component == kernelspec::MatmulDim::M || dim.component == kernelspec::MatmulDim::K ||
          dim.component == kernelspec::MatmulDim::BATCH ||
          (dim.component == kernelspec::MatmulDim::ZERO && dim.at != 0)) {
        return false;
      }
    }
    if (!resolveLinearMatmulAxisStride(a.params[0], biasOp.strides, kernelspec::MatmulDim::N, a.n, biasStrideN)) {
      return false;
    }
  }

  const bool narrowSubgroup = device.subgroupSize > 0 && device.subgroupSize <= 16;
  const bool wideOk = !narrowSubgroup && (device.maxWorkgroupSize == 0 || device.maxWorkgroupSize >= 256);
  int64_t blockSize = wideOk ? 256 : 64;
  int64_t threadM = wideOk ? 16 : 8;
  int64_t threadN = wideOk ? 16 : 8;
  int64_t tileK = wideOk ? 16 : 8;
  int64_t regM = 1;
  int64_t regN = 1;
  if (wideOk) {
    auto hasEnoughTiles = [&](int64_t tM, int64_t tN) -> bool {
      const int64_t mt = (a.m + tM - 1) / tM;
      const int64_t nt = (a.n + tN - 1) / tN;
      if (a.batch >= 32 || mt >= 32 || nt >= 32) return true;
      return a.batch * mt * nt >= 32;
    };
    if (a.m >= 32 && a.n >= 32 && hasEnoughTiles(32, 32)) {
      regM = 2;
      regN = 2;
    } else if (a.n >= 64 && hasEnoughTiles(16, 64)) {
      regM = 1;
      regN = 4;
    } else if (a.n >= 32 && hasEnoughTiles(16, 32)) {
      regM = 1;
      regN = 2;
    }
  } else {
    if (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < 64) return false;
    if ((a.m >= 16 && a.n >= 16) || hasShapeTable) {
      regM = 2;
      regN = 2;
    }
  }
  const int64_t tileM = regM * threadM;
  const int64_t tileN = regN * threadN;
  const int64_t mTiles = (a.m + tileM - 1) / tileM;
  const int64_t nTiles = (a.n + tileN - 1) / tileN;
  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  int64_t gridX = 0;
  if (hasShapeTable) {
    if (mTiles < 1 || nTiles < 1) return false;
    if (mTiles > limits.maxGroupCountX / nTiles) {
      gridX = limits.maxGroupCountX;
    } else {
      gridX = mTiles * nTiles;
    }
  } else {
    if (mTiles < 1 || nTiles < 1 || a.batch > limits.maxGroupCountX / mTiles) return false;
    const int64_t bmTiles = a.batch * mTiles;
    if (bmTiles > limits.maxGroupCountX / nTiles) return false;
    gridX = bmTiles * nTiles;
    if (gridX < 1 || gridX > limits.maxGroupCountX) return false;
  }

  plan.gridX = gridX;
  plan.blockSize = blockSize;
  plan.threadM = threadM;
  plan.threadN = threadN;
  plan.regM = regM;
  plan.regN = regN;
  plan.tileM = tileM;
  plan.tileN = tileN;
  plan.tileK = tileK;
  plan.aStrideM = aStrideM;
  plan.aStrideK = aStrideK;
  plan.bStrideK = bStrideK;
  plan.bStrideN = bStrideN;
  plan.cStrideM = cStrideM;
  plan.cStrideN = cStrideN;
  plan.hasBias = hasBias;
  plan.biasInput = biasInput;
  plan.biasStrideN = biasStrideN;
  plan.dynamicShapeTable = hasShapeTable;
  plan.shapeTableArgIdx = shapeTableArgIdx;
  plan.aM = aM;
  plan.aK = aK;
  plan.bK = bK;
  plan.bN = bN;
  plan.cM = cM;
  plan.cN = cN;
  return true;
}

SD_LIB_HIDDEN bool buildVulkanTiledGemmRangePlan(const std::vector<kernelspec::RowDispatch>& members,
                                                 const kernelspec::DispatchRangePlan& rangePlan,
                                                 const kernelspec::KernelStages& matmulStages,
                                                 const kernelspec::DeviceProfile& device,
                                                 VulkanTiledGemmPlan& plan) {
  plan = VulkanTiledGemmPlan{};
  if (members.size() != 2 || !rangePlan.ok()) return false;
  if (rangePlan.outputs.size() != 2 || rangePlan.outputs[0].size() != 1 || rangePlan.outputs[1].size() != 1) {
    return false;
  }
  // Require members[0]'s output to be an internal edge (not also externally published).
  if (rangePlan.outputs[0][0] != -1 || rangePlan.outputs[1][0] != 0) return false;
  const bool onlyRangeShapeTable =
      rangePlan.kernel.runtimeStateSources.size() == 1 &&
      rangePlan.kernel.runtimeStateSources[0].member ==
          kernelspec::DispatchKernel::RuntimeStateSource::kRangeShapeTable &&
      rangePlan.kernel.shapeTableInput >= 0 &&
      static_cast<size_t>(rangePlan.kernel.shapeTableInput) < rangePlan.kernel.inputs.size() &&
      rangePlan.kernel.inputs[static_cast<size_t>(rangePlan.kernel.shapeTableInput)].type == DataType::INT32;
  if (rangePlan.inputs.size() != 2 || rangePlan.kernel.outputs.size() != 1 ||
      (!rangePlan.kernel.runtimeStateSources.empty() && !onlyRangeShapeTable)) {
    return false;
  }
  const kernelspec::RowDispatch& mm = members[0];
  const kernelspec::RowDispatch& ep = members[1];
  if (!buildVulkanTiledGemmPlan(mm, matmulStages, 0, device, plan)) return false;
  if (plan.dynamicShapeTable) {
    if (!onlyRangeShapeTable) return false;
    plan.shapeTableArgIdx = rangePlan.kernel.shapeTableInput;
  }

  for (size_t s = 0; s < ep.runtimeState.size(); ++s) {
    if (kernelspec::runtimeStateContent(ep, s) != kernelspec::RuntimeStateContent::SHAPE_TABLE) {
      return false;
    }
  }
  if (ep.slot.outputs.size() != 1) return false;
  const kernelspec::SlotOperand& mmOut = mm.slot.outputs[0];
  const kernelspec::SlotOperand& epOut = ep.slot.outputs[0];
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  if (!isSupportedFloat(epOut.type) || epOut.shape != mmOut.shape ||
      epOut.strides.size() != mmOut.strides.size()) {
    return false;
  }
  for (LongType s : epOut.strides) if (s < 0) return false;

  // Re-resolve cStrideM / cStrideN against epOut's actual strides.
  const kernelspec::MatmulAddressing& a = mm.matmulAddressing;
  if (!resolveLinearMatmulAxisStride(a.output, epOut.strides, kernelspec::MatmulDim::M, a.m, plan.cStrideM) ||
      !resolveLinearMatmulAxisStride(a.output, epOut.strides, kernelspec::MatmulDim::N, a.n, plan.cStrideN)) {
    return false;
  }

  const size_t shapeTableCount = rangePlan.kernel.shapeTableInput >= 0 ? 1u : 0u;
  if (ep.slot.opName == "cast" &&
      (ep.kind == kernelspec::RowProgramKind::CAST || ep.kind == kernelspec::RowProgramKind::MAP)) {
    if (ep.kind == kernelspec::RowProgramKind::CAST &&
        (ep.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
         ep.castPairs.size() != 1 || ep.castPairs[0].source != 0)) {
      return false;
    }
    if (ep.slot.inputs.size() != 1 || rangePlan.inputs[1].size() != 1 ||
        !rangePlan.inputs[1][0].internal() || rangePlan.inputs[1][0].member != 0 ||
        rangePlan.inputs[1][0].output != 0 ||
        rangePlan.kernel.inputs.size() != mm.slot.inputs.size() + shapeTableCount) {
      return false;
    }
    plan.epilogueKind = VulkanTiledGemmEpilogueKind::CAST;
    return true;
  }

  if (ep.kind != kernelspec::RowProgramKind::MAP || ep.compute != DataType::FLOAT32) return false;
  const std::string& epName = ep.slot.opName;
  if (epName == "precise_gelu" || epName == "PreciseGELU" || epName == "sigmoid" || epName == "tanh") {
    if (mmOut.type != DataType::FLOAT32 || epOut.type != DataType::FLOAT32) return false;
    if (ep.slot.inputs.size() != 1 || rangePlan.inputs[1].size() < 1 ||
        !rangePlan.inputs[1][0].internal() || rangePlan.inputs[1][0].member != 0 ||
        rangePlan.inputs[1][0].output != 0 ||
        rangePlan.kernel.inputs.size() != mm.slot.inputs.size() + shapeTableCount) {
      return false;
    }
    if (epName == "sigmoid") plan.epilogueKind = VulkanTiledGemmEpilogueKind::SIGMOID;
    else if (epName == "tanh") plan.epilogueKind = VulkanTiledGemmEpilogueKind::TANH;
    else plan.epilogueKind = VulkanTiledGemmEpilogueKind::PRECISE_GELU;
    return true;
  }

  if (epName == "add") {
    if (ep.slot.inputs.size() != 2 || rangePlan.inputs[1].size() < 2) return false;
    int internalCount = 0;
    int extIdx = -1;
    for (int i = 0; i < 2; ++i) {
      const auto& rs = rangePlan.inputs[1][static_cast<size_t>(i)];
      if (rs.internal()) {
        if (rs.member != 0 || rs.output != 0) return false;
        ++internalCount;
      } else {
        if (rs.scratchBound() || rs.outputBound() || rs.argument < 0) return false;
        extIdx = i;
      }
    }
    if (internalCount != 1 || extIdx < 0) return false;
    const kernelspec::SlotOperand& extOp = ep.slot.inputs[static_cast<size_t>(extIdx)];
    if (!isSupportedFloat(extOp.type) || extOp.shape.size() > epOut.shape.size() ||
        extOp.strides.size() != extOp.shape.size()) {
      return false;
    }
    for (LongType s : extOp.strides) if (s < 0) return false;
    // Build aligned broadcast strides matching a.output's axes.
    const size_t outRank = a.output.size();
    const size_t extRank = extOp.shape.size();
    const size_t rankDiff = outRank - extRank;
    std::vector<LongType> alignedStrides(outRank, 0);
    for (size_t i = 0; i < outRank; ++i) {
      if (i < rankDiff) continue;
      const size_t ei = i - rankDiff;
      if (extOp.shape[ei] == 1) {
        alignedStrides[i] = 0;
      } else if (extOp.shape[ei] == epOut.shape[i]) {
        alignedStrides[i] = extOp.strides[ei];
      } else {
        return false;
      }
    }
    LongType extStrideM = 0, extStrideN = 0;
    // Check if M/N axes of extOp are all broadcast (stride 0) or linear matching a.m / a.n.
    auto resolveBroadcastableAxis = [&](kernelspec::MatmulDim::Component target, LongType ext, LongType& outStr) -> bool {
      bool allZero = true;
      for (size_t i = 0; i < outRank; ++i) {
        if (a.output[i].component == target && alignedStrides[i] != 0) {
          allZero = false;
          break;
        }
      }
      if (allZero) {
        outStr = 0;
        return true;
      }
      return resolveLinearMatmulAxisStride(a.output, alignedStrides, target, ext, outStr);
    };
    if (!resolveBroadcastableAxis(kernelspec::MatmulDim::M, a.m, extStrideM) ||
        !resolveBroadcastableAxis(kernelspec::MatmulDim::N, a.n, extStrideN)) {
      return false;
    }
    plan.epilogueKind = VulkanTiledGemmEpilogueKind::ADD;
    plan.epExtArgIdx = rangePlan.inputs[1][static_cast<size_t>(extIdx)].argument;
    plan.epExtInputIdx = extIdx;
    plan.epExtStrideM = extStrideM;
    plan.epExtStrideN = extStrideN;
    if (plan.dynamicShapeTable) {
      plan.epExtBroadcastM = (extRank < 2 || extOp.shape[static_cast<size_t>(plan.cM)] == 1);
      plan.epExtBroadcastN =
          (extRank == 0 || extOp.shape[extRank == 1 ? 0u : static_cast<size_t>(plan.cN)] == 1);
    }
    return true;
  }

  return false;
}

SD_LIB_HIDDEN bool planVulkanTiledGemm(const kernelspec::RowDispatch& d,
                                       const kernelspec::KernelStages& stages,
                                       size_t stageIndex,
                                       const kernelspec::DeviceProfile& device,
                                       int64_t& outGridX,
                                       int64_t& outBlockSize) {
  VulkanTiledGemmPlan plan;
  if (!buildVulkanTiledGemmPlan(d, stages, stageIndex, device, plan)) return false;
  outGridX = plan.gridX;
  outBlockSize = plan.blockSize;
  return true;
}

SD_LIB_HIDDEN bool planVulkanTiledGemmRange(const std::vector<kernelspec::RowDispatch>& members,
                                            const kernelspec::DispatchRangePlan& rangePlan,
                                            const kernelspec::KernelStages& matmulStages,
                                            const kernelspec::DeviceProfile& device,
                                            int64_t& outGridX,
                                            int64_t& outBlockSize) {
  VulkanTiledGemmPlan plan;
  if (!buildVulkanTiledGemmRangePlan(members, rangePlan, matmulStages, device, plan)) return false;
  outGridX = plan.gridX;
  outBlockSize = plan.blockSize;
  return true;
}

SD_LIB_HIDDEN bool planVulkanDynamicConvGrid(const kernelspec::RowDispatch& d,
                                             const kernelspec::KernelStages& stages,
                                             size_t stageIndex,
                                             const kernelspec::DeviceProfile& device,
                                             int64_t& outGridX,
                                             int64_t& outBlockSize) {
  outGridX = 0;
  outBlockSize = 0;
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::CONVOLUTION) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || stages.stages[0].rowExtents.empty() ||
      !stages.stages[0].scratch.empty()) {
    return false;
  }
  const kernelspec::ConvolutionContract& c = d.convolution;
  const kernelspec::ConvolutionBindings& b = c.bindings;
  if (!c.supported() || !b.supported() || c.temporalHistory || c.activation != 0 ||
      c.wFormat < 0 || c.wFormat > 2 || c.padMode == kernelspec::ConvPadMode::CAUSAL) {
    return false;
  }
  const bool isForward = c.expansion == kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM ||
                         c.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
  const bool isDepthwise = c.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
  const bool isDeconv = c.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
  if (!isForward && !isDeconv) return false;
  const int spatial = static_cast<int>(c.rank);
  if (spatial != 1 && spatial != 2) return false;

  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
      kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32 ||
      kernel.outputs.size() != 1) {
    return false;
  }
  const kernelspec::ConvolutionSchedule schedule = kernelspec::dispatchConvolutionSchedule(d, 0);
  if (!schedule.ok() || schedule.quantized) return false;

  auto isFloat16Or32 = [](DataType dt) { return dt == DataType::FLOAT32 || dt == DataType::HALF; };
  if (b.data < 0 || static_cast<size_t>(b.data) >= d.slot.inputs.size() ||
      b.weights < 0 || static_cast<size_t>(b.weights) >= d.slot.inputs.size() ||
      d.slot.outputs.size() != 1) {
    return false;
  }
  const auto& xOp = d.slot.inputs[static_cast<size_t>(b.data)];
  const auto& wOp = d.slot.inputs[static_cast<size_t>(b.weights)];
  const auto& yOp = d.slot.outputs[0];
  if (!isFloat16Or32(xOp.type) || !isFloat16Or32(wOp.type) || !isFloat16Or32(yOp.type)) return false;
  if (b.bias >= 0) {
    if (static_cast<size_t>(b.bias) >= d.slot.inputs.size() ||
        !isFloat16Or32(d.slot.inputs[static_cast<size_t>(b.bias)].type)) {
      return false;
    }
  }
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (xOp.shape.size() != rank || yOp.shape.size() != rank) return false;
  const size_t cAxis = c.isNCHW ? 1u : (rank - 1u);
  const size_t spAxis0 = c.isNCHW ? 2u : 1u;
  const int64_t B = yOp.shape[0];
  const int64_t iC = xOp.shape[cAxis];
  const int64_t oC = yOp.shape[cAxis];
  if (B <= 0 || iC <= 0 || oC <= 0) return false;

  const kernelspec::StageSchedule sched =
      kernelspec::spirvStageSchedule(stages.stages[0].rows, stages.stages[0].lanes, /*dynamicRows=*/true, device);
  const bool narrowSubgroupGpu = device.subgroupSize > 0 && device.subgroupSize <= 16;
  constexpr int64_t maxGrid = 65535;
  auto clampGrid = [&](int64_t tiles) -> int64_t {
    if (tiles < 1) tiles = 1;
    return tiles > maxGrid ? maxGrid : tiles;
  };

  if (!narrowSubgroupGpu && isForward && !isDepthwise && spatial == 1 && c.stride[0] == 1) {
    const int64_t oW = yOp.shape[spAxis0];
    if (oW <= 0) return false;
    if (sched.blockSize == 256) {
      const int64_t totalTiles64 = B * ((oC + 63) / 64) * ((oW + 63) / 64);
      if (oC >= 64 && oW >= 64 && totalTiles64 >= 48) {
        outGridX = clampGrid(totalTiles64);
        outBlockSize = 256;
        return true;
      }
      const int64_t totalTiles32 = B * ((oC + 31) / 32) * ((oW + 31) / 32);
      if (oC >= 32 && oW >= 32 && totalTiles32 >= 64) {
        outGridX = clampGrid(totalTiles32);
        outBlockSize = 256;
        return true;
      }
      const int64_t totalTiles16x64 = B * ((oC + 15) / 16) * ((oW + 63) / 64);
      if (oW >= 64 && totalTiles16x64 >= 32) {
        outGridX = clampGrid(totalTiles16x64);
        outBlockSize = 256;
        return true;
      }
      const int64_t totalTiles16 = B * ((oC + 15) / 16) * ((oW + 15) / 16);
      outGridX = clampGrid(totalTiles16);
      outBlockSize = 256;
      return true;
    }
    const int64_t totalWork = B * oC * ((oW + 3) / 4);
    const int64_t rpg = sched.rowsPerGroup > 0 ? sched.rowsPerGroup : sched.blockSize;
    outGridX = clampGrid((totalWork + rpg - 1) / rpg);
    outBlockSize = sched.blockSize;
    return true;
  }

  const bool hasDeconv1dRuntimeSP =
      isDeconv && spatial == 2 && d.shapeTableIArgs.size() == 2u && d.slot.iArgs.size() >= 9u;
  const bool is1DLiftedDeconv = isDeconv && spatial == 2 && c.padMode == kernelspec::ConvPadMode::VALID &&
                                c.kernel[0] == 1 && c.stride[0] == 1 && c.dilation[0] == 1 && c.padBefore[0] == 0 &&
                                c.dilation[1] == 1 && (hasDeconv1dRuntimeSP || c.stride[1] > 1) && c.padBefore[1] >= 0;
  if (!narrowSubgroupGpu && is1DLiftedDeconv && sched.blockSize == 256) {
    const int64_t oH = yOp.shape[spAxis0];
    const int64_t oW = yOp.shape[spAxis0 + 1];
    const int64_t sW = c.stride[1];
    if (oH <= 0 || oW <= 0 || sW <= 0) return false;
    const int64_t qCount = (oW + sW - 1) / sW;
    const int64_t totalTiles32 = B * oH * sW * ((oC + 31) / 32) * ((qCount + 31) / 32);
    if (oC >= 32 && qCount >= 32 && totalTiles32 >= 64) {
      outGridX = clampGrid(totalTiles32);
      outBlockSize = 256;
      return true;
    }
    const int64_t totalTiles16 = B * oH * sW * ((oC + 15) / 16) * ((qCount + 15) / 16);
    outGridX = clampGrid(totalTiles16);
    outBlockSize = 256;
    return true;
  }
  return false;
}

SD_LIB_HIDDEN bool planVulkanDynamicReduce(const kernelspec::RowDispatch& d,
                                           const kernelspec::KernelStages& stages,
                                           size_t stageIndex,
                                           const kernelspec::DeviceProfile& device,
                                           int64_t& outGridX,
                                           int64_t& outBlockSize) {
  outGridX = 0;
  outBlockSize = 0;
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::REDUCE) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.stages[0].scratch.empty()) return false;
  if (d.row == nullptr || d.reduceOutputs.size() != 1 || d.slot.outputs.size() != 1 || d.slot.inputs.empty()) {
    return false;
  }
  const kernelspec::ReduceContract& c = d.reduceOutputs[0];
  if (!c.supported() || c.identity || c.outputScratch >= 0 || c.inputViaOutput ||
      c.dataSrcs.size() != 1 || c.dataSrcs[0] != 0 || c.count <= 0 || c.axes.empty()) {
    return false;
  }
  const auto& xOp = d.slot.inputs[0];
  const auto& yOp = d.slot.outputs[0];
  if (xOp.empty() || xOp.shape.empty() || yOp.empty()) return false;
  const bool isBool =
      d.row->legacyFamily == graph::LEGACY_REDUCE_BOOL &&
      (d.row->legacyOpNum == static_cast<int>(reduce::Any) ||
       d.row->legacyOpNum == static_cast<int>(reduce::All)) &&
      yOp.type == DataType::BOOL;
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  const bool isFloat =
      !isBool && d.compute == DataType::FLOAT32 &&
      (d.row->name == "reduce_mean" || d.row->name == "reduce_sum" || d.row->name == "mean_square" ||
       (d.row->legacyFamily == graph::LEGACY_REDUCE_FLOAT &&
        d.row->legacyOpNum == static_cast<int>(reduce::Mean)) ||
       (d.row->legacyFamily == graph::LEGACY_REDUCE_SAME &&
        d.row->legacyOpNum == static_cast<int>(reduce::Sum))) &&
      isSupportedFloat(xOp.type) && isSupportedFloat(yOp.type);
  if (!isBool && !isFloat) return false;

  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
      kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32 ||
      kernel.outputs.size() != 1) {
    return false;
  }
  const int64_t outRows = yOp.elements();
  if (outRows <= 0) return false;
  constexpr int64_t maxGrid = 65535;
  outGridX = outRows > maxGrid ? maxGrid : outRows;
  const bool narrowSubgroupGpu = device.subgroupSize > 0 && device.subgroupSize <= 16;
  int64_t blockSize = narrowSubgroupGpu ? 64 : 256;
  if (device.maxWorkgroupSize > 0 && blockSize > device.maxWorkgroupSize) {
    int64_t pow2 = 1;
    while (pow2 * 2 <= device.maxWorkgroupSize) pow2 *= 2;
    blockSize = pow2;
  }
  outBlockSize = blockSize;
  return true;
}

SD_LIB_HIDDEN bool planVulkanDynamicNorm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize) {
  outGridX = 0;
  outBlockSize = 0;
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::NORM) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.stages[0].scratch.empty()) return false;
  if (d.row == nullptr || !d.norm.supported()) return false;
  const kernelspec::NormExpansion exp = d.row->normExpansion;
  const bool isLayerNorm = exp == kernelspec::NormExpansion::FUSED_LAYER_NORM;
  const bool isRms = exp == kernelspec::NormExpansion::RMS_NORM;
  const bool isSkip = exp == kernelspec::NormExpansion::SKIP_RMS_NORM;
  if (!isLayerNorm && !isRms && !isSkip) return false;
  const kernelspec::NormContract& c = d.norm;
  if (c.accumulatorType != DataType::FLOAT32 || c.axes.size() != 1 ||
      !c.paramOutSlots.empty() || c.scalars.empty()) {
    return false;
  }
  if (isLayerNorm && (c.params.empty() || c.params.size() > 2 || c.hiddenSlot >= 0)) return false;
  if (isRms && (c.params.size() > 1 || c.hiddenSlot >= 0)) return false;
  if (isSkip && (c.params.size() < 2 || c.params.size() > 3)) return false;
  const int xIdx = kernelspec::dispatchInputOf(d, c.dataSrc);
  const int outIdx = kernelspec::dispatchOutputOf(d, c.outSlot);
  if (xIdx < 0 || static_cast<size_t>(xIdx) >= d.slot.inputs.size() ||
      outIdx < 0 || static_cast<size_t>(outIdx) >= d.slot.outputs.size()) {
    return false;
  }
  const auto& xOp = d.slot.inputs[static_cast<size_t>(xIdx)];
  const auto& outOp = d.slot.outputs[static_cast<size_t>(outIdx)];
  const int rank = static_cast<int>(xOp.shape.size());
  if (rank < 1 || c.axes[0] != rank - 1 || xOp.empty() || outOp.empty() ||
      outOp.shape != xOp.shape || xOp.elements() <= 0 || xOp.shape.back() <= 0) {
    return false;
  }
  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  if (!isSupportedFloat(xOp.type) || !isSupportedFloat(outOp.type)) return false;
  const int64_t cols = xOp.shape.back();
  if (isSkip) {
    const int skipIdx = kernelspec::dispatchInputOf(d, c.params[0].src);
    if (skipIdx < 0 || static_cast<size_t>(skipIdx) >= d.slot.inputs.size()) return false;
    const auto& sOp = d.slot.inputs[static_cast<size_t>(skipIdx)];
    if (sOp.shape != xOp.shape || !isSupportedFloat(sOp.type)) return false;
  }
  if (isSkip && c.hiddenSlot >= 0) {
    const int hIdx = kernelspec::dispatchOutputOf(d, c.hiddenSlot);
    if (hIdx < 0 || static_cast<size_t>(hIdx) >= d.slot.outputs.size()) return false;
    const auto& hOp = d.slot.outputs[static_cast<size_t>(hIdx)];
    if (hOp.shape != xOp.shape || !isSupportedFloat(hOp.type)) return false;
  }
  const size_t firstVecParam = isSkip ? 1u : 0u;
  for (size_t p = firstVecParam; p < c.params.size(); ++p) {
    if (c.params[p].axis != rank - 1) return false;
    const int pIdx = kernelspec::dispatchInputOf(d, c.params[p].src);
    if (pIdx < 0 || static_cast<size_t>(pIdx) >= d.slot.inputs.size()) return false;
    const auto& pOp = d.slot.inputs[static_cast<size_t>(pIdx)];
    if (pOp.shape.empty() || pOp.shape.back() != cols || pOp.elements() != cols || !isSupportedFloat(pOp.type)) {
      return false;
    }
  }
  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
      kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
    return false;
  }
  const int64_t rows = xOp.elements() / cols;
  if (rows <= 0) return false;
  constexpr int64_t maxGrid = 65535;
  outGridX = rows > maxGrid ? maxGrid : rows;
  int64_t blockSize = 256;
  if (device.maxWorkgroupSize > 0 && blockSize > device.maxWorkgroupSize) {
    int64_t pow2 = 1;
    while (pow2 * 2 <= device.maxWorkgroupSize) pow2 *= 2;
    blockSize = pow2;
  }
  outBlockSize = blockSize;
  return true;
}

SD_LIB_HIDDEN bool buildVulkanDynamicReduceRangePlan(const std::vector<kernelspec::RowDispatch>& members,
                                                     const kernelspec::DispatchRangePlan& rangePlan,
                                                     const kernelspec::KernelStages& reduceStages,
                                                     const kernelspec::DeviceProfile& device,
                                                     VulkanDynamicReduceRangePlan& plan) {
  plan = VulkanDynamicReduceRangePlan{};
  if (members.size() < 2 || members.size() > 4 || !rangePlan.ok()) return false;
  if (rangePlan.outputs.size() != members.size() || rangePlan.inputs.size() != members.size()) return false;
  if (rangePlan.kernel.outputs.size() != 1) return false;
  for (size_t m = 0; m < members.size(); ++m) {
    if (rangePlan.outputs[m].size() != 1) return false;
    const int expectedOut = (m + 1 == members.size()) ? 0 : -1;
    if (rangePlan.outputs[m][0] != expectedOut) return false;
  }
  const bool onlyRangeShapeTable =
      rangePlan.kernel.runtimeStateSources.size() == 1 &&
      rangePlan.kernel.runtimeStateSources[0].member ==
          kernelspec::DispatchKernel::RuntimeStateSource::kRangeShapeTable &&
      rangePlan.kernel.shapeTableInput >= 0 &&
      static_cast<size_t>(rangePlan.kernel.shapeTableInput) < rangePlan.kernel.inputs.size() &&
      rangePlan.kernel.inputs[static_cast<size_t>(rangePlan.kernel.shapeTableInput)].type == DataType::INT32;
  if (!onlyRangeShapeTable) return false;

  int64_t gridX = 0, blockSize = 0;
  if (!planVulkanDynamicReduce(members[0], reduceStages, 0, device, gridX, blockSize)) return false;
  const kernelspec::RowDispatch& r0 = members[0];
  if (r0.row == nullptr || r0.row->legacyFamily == graph::LEGACY_REDUCE_BOOL) return false;
  VulkanDynamicReduceKind kind = VulkanDynamicReduceKind::NONE;
  if (r0.row->name == "reduce_mean" ||
      (r0.row->legacyFamily == graph::LEGACY_REDUCE_FLOAT &&
       r0.row->legacyOpNum == static_cast<int>(reduce::Mean))) {
    kind = VulkanDynamicReduceKind::FLOAT_MEAN;
  } else if (r0.row->name == "reduce_sum" ||
             (r0.row->legacyFamily == graph::LEGACY_REDUCE_SAME &&
              r0.row->legacyOpNum == static_cast<int>(reduce::Sum))) {
    kind = VulkanDynamicReduceKind::FLOAT_SUM;
  } else if (r0.row->name == "mean_square") {
    kind = VulkanDynamicReduceKind::FLOAT_MEAN_SQUARE;
  } else {
    return false;
  }
  if (rangePlan.inputs[0].empty() || rangePlan.inputs[0][0].argument < 0) return false;
  const int xArgIdx = rangePlan.inputs[0][0].argument;

  auto isSupportedFloat = [&](DataType dt) {
    return dt == DataType::FLOAT32 || (dt == DataType::HALF && device.fp16 && device.storage16);
  };
  const auto& yShape = r0.slot.outputs[0].shape;
  const size_t yRank = yShape.size();
  const kernelspec::ReduceContract& rc = r0.reduceOutputs[0];
  const size_t xRank = r0.slot.inputs[0].shape.size();
  const bool hasDirectOutCoords =
      yRank == 0 || (rc.keepDims && yRank == xRank) || (!rc.keepDims && yRank + rc.axes.size() == xRank);

  std::vector<VulkanDynamicReduceEpilogueStep> steps;
  steps.reserve(members.size() - 1);
  for (size_t m = 1; m < members.size(); ++m) {
    const kernelspec::RowDispatch& em = members[m];
    if (em.slot.outputs.size() != 1 || em.slot.outputs[0].shape != yShape ||
        !isSupportedFloat(em.slot.outputs[0].type)) {
      return false;
    }
    if (!em.slot.tArgs.empty()) return false;
    VulkanDynamicReduceEpilogueStep step;
    step.outType = em.slot.outputs[0].type;
    if (em.kind == kernelspec::RowProgramKind::CAST) {
      if (em.castPairs.size() != 1 || em.slot.inputs.size() != 1 || rangePlan.inputs[m].size() < 1) return false;
      if (rangePlan.inputs[m][0].member != static_cast<int>(m - 1) || rangePlan.inputs[m][0].output != 0) return false;
      step.op = VulkanReduceEpilogueOp::CAST;
      steps.push_back(std::move(step));
      continue;
    }
    if (em.kind != kernelspec::RowProgramKind::MAP || !em.mapReadsShapeTableExtents) return false;
    const std::string& opName = em.slot.opName;
    if (opName == "sqrt" || opName == "rsqrt") {
      if (em.slot.inputs.size() != 1 || rangePlan.inputs[m].size() < 1) return false;
      if (rangePlan.inputs[m][0].member != static_cast<int>(m - 1) || rangePlan.inputs[m][0].output != 0) return false;
      step.op = (opName == "sqrt") ? VulkanReduceEpilogueOp::SQRT : VulkanReduceEpilogueOp::RSQRT;
      steps.push_back(std::move(step));
      continue;
    }
    if (opName == "add" || opName == "multiply") {
      if (em.slot.inputs.size() != 2 || rangePlan.inputs[m].size() < 2) return false;
      const auto& s0 = rangePlan.inputs[m][0];
      const auto& s1 = rangePlan.inputs[m][1];
      int extIn = -1;
      if (s0.member == static_cast<int>(m - 1) && s0.output == 0 && s1.argument >= 0) {
        extIn = 1;
      } else if (s1.member == static_cast<int>(m - 1) && s1.output == 0 && s0.argument >= 0) {
        extIn = 0;
      } else {
        return false;
      }
      const int extArg = rangePlan.inputs[m][static_cast<size_t>(extIn)].argument;
      const kernelspec::SlotOperand& extOp = em.slot.inputs[static_cast<size_t>(extIn)];
      if (!isSupportedFloat(extOp.type) || extOp.empty()) return false;
      step.op = (opName == "add") ? VulkanReduceEpilogueOp::ADD_EXT : VulkanReduceEpilogueOp::MUL_EXT;
      step.extArgIdx = extArg;
      step.extType = extOp.type;
      if (extOp.elements() == 1) {
        step.extIsScalar = true;
      } else {
        if (!hasDirectOutCoords || extOp.shape.size() > yRank) return false;
        const size_t eRank = extOp.shape.size();
        const size_t lead = yRank - eRank;
        step.extBroadcastAxis.assign(yRank, 1);
        step.extAxisForOutAxis.assign(yRank, -1);
        for (size_t ea = 0; ea < eRank; ++ea) {
          const size_t oa = lead + ea;
          if (extOp.shape[ea] == 1) {
            step.extBroadcastAxis[oa] = 1;
          } else if (extOp.shape[ea] == yShape[oa]) {
            step.extBroadcastAxis[oa] = 0;
            step.extAxisForOutAxis[oa] = static_cast<int>(ea);
          } else {
            return false;
          }
        }
      }
      steps.push_back(std::move(step));
      continue;
    }
    return false;
  }

  plan.reduceKind = kind;
  plan.gridX = gridX;
  plan.blockSize = blockSize;
  plan.xArgIdx = xArgIdx;
  plan.shapeTableArgIdx = rangePlan.kernel.shapeTableInput;
  plan.epilogues = std::move(steps);
  return true;
}

SD_LIB_HIDDEN bool planVulkanDynamicReduceRange(const std::vector<kernelspec::RowDispatch>& members,
                                                const kernelspec::DispatchRangePlan& rangePlan,
                                                const kernelspec::KernelStages& reduceStages,
                                                const kernelspec::DeviceProfile& device,
                                                int64_t& outGridX,
                                                int64_t& outBlockSize) {
  VulkanDynamicReduceRangePlan plan;
  if (!buildVulkanDynamicReduceRangePlan(members, rangePlan, reduceStages, device, plan)) {
    outGridX = 0;
    outBlockSize = 0;
    return false;
  }
  outGridX = plan.gridX;
  outBlockSize = plan.blockSize;
  return true;
}

bool planVulkanGatedDeltaRule(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                              size_t stageIndex, const kernelspec::DeviceProfile& device,
                              VulkanGatedDeltaRulePlan& plan) {
  plan = VulkanGatedDeltaRulePlan{};
  if (stageIndex != 0 || d.row == nullptr ||
      (d.row->recurrentScanExpansion != kernelspec::RecurrentScanExpansion::GATED_DELTA_RULE &&
       d.row->recurrentScanExpansion != kernelspec::RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX)) {
    return false;
  }
  const kernelspec::RecurrentScanContract& c = d.recurrentScan;
  if (!c.supported()) return false;
  if (c.outputType != DataType::FLOAT32 && c.outputType != DataType::HALF) return false;
  if (c.seqLen <= 0 || c.seqLen > 8 || c.batch <= 0 || c.heads <= 0 || c.qkGroup <= 0) return false;
  const int64_t R = c.r;
  const int64_t C = c.c;
  if (R < 8 || R > 256 || (R & (R - 1)) != 0 || C <= 0) return false;

  if (!stages.ok() || stages.stages.size() != 1) return false;
  const kernelspec::KernelStage& stage = stages.stages[0];
  if (!stage.scratch.empty() || stage.lanes != 0 || !stage.rowExtents.empty()) return false;
  if (stage.rows != c.batch * c.heads * C) return false;

  const kernelspec::RecurrentScanOperands o = kernelspec::carried::recurrentScanOperands(d);
  if (o.outWeight < 0 || o.row < 0 || o.col < 0 || o.beta < 0 || o.decay < 0 ||
      o.output < 0 || o.stateOut < 0) {
    return false;
  }
  if (o.outWeightRank != 4 || o.rowRank != 4 || o.colRank != 4 || o.decayRank != 3 || o.outputRank != 4) {
    return false;
  }
  auto isFloat16Or32 = [](DataType dt) { return dt == DataType::FLOAT32 || dt == DataType::HALF; };
  const auto& inputs = d.slot.inputs;
  const auto& outputs = d.slot.outputs;
  if (static_cast<size_t>(o.outWeight) >= inputs.size() || static_cast<size_t>(o.row) >= inputs.size() ||
      static_cast<size_t>(o.col) >= inputs.size() || static_cast<size_t>(o.beta) >= inputs.size() ||
      static_cast<size_t>(o.decay) >= inputs.size() || static_cast<size_t>(o.output) >= outputs.size() ||
      static_cast<size_t>(o.stateOut) >= outputs.size()) {
    return false;
  }
  if (!isFloat16Or32(inputs[static_cast<size_t>(o.outWeight)].type) ||
      !isFloat16Or32(inputs[static_cast<size_t>(o.row)].type) ||
      !isFloat16Or32(inputs[static_cast<size_t>(o.col)].type) ||
      !isFloat16Or32(inputs[static_cast<size_t>(o.beta)].type) ||
      !isFloat16Or32(inputs[static_cast<size_t>(o.decay)].type) ||
      !isFloat16Or32(outputs[static_cast<size_t>(o.output)].type) ||
      !isFloat16Or32(outputs[static_cast<size_t>(o.stateOut)].type)) {
    return false;
  }
  if (inputs[static_cast<size_t>(o.outWeight)].strides.size() != 4 ||
      inputs[static_cast<size_t>(o.row)].strides.size() != 4 ||
      inputs[static_cast<size_t>(o.col)].strides.size() != 4 ||
      inputs[static_cast<size_t>(o.beta)].strides.size() != 3 ||
      inputs[static_cast<size_t>(o.decay)].strides.size() != 3 ||
      outputs[static_cast<size_t>(o.output)].strides.size() != 4 ||
      outputs[static_cast<size_t>(o.stateOut)].strides.size() != 4) {
    return false;
  }
  if (o.stateIn >= 0) {
    if (static_cast<size_t>(o.stateIn) >= inputs.size() ||
        !isFloat16Or32(inputs[static_cast<size_t>(o.stateIn)].type) ||
        inputs[static_cast<size_t>(o.stateIn)].strides.size() != 4) {
      return false;
    }
  }
  if (o.prefix >= 0) {
    if (static_cast<size_t>(o.prefix) >= outputs.size() ||
        !isFloat16Or32(outputs[static_cast<size_t>(o.prefix)].type) ||
        outputs[static_cast<size_t>(o.prefix)].strides.size() != 5) {
      return false;
    }
  }
  if (o.actualLen >= 0) {
    if (static_cast<size_t>(o.actualLen) >= inputs.size()) return false;
    const DataType lt = inputs[static_cast<size_t>(o.actualLen)].type;
    if (lt != DataType::INT32 && lt != DataType::INT64) return false;
  }
  if (o.commitFlag >= 0) {
    if (static_cast<size_t>(o.commitFlag) >= inputs.size() ||
        inputs[static_cast<size_t>(o.commitFlag)].type != DataType::INT32) {
      return false;
    }
  }

  const bool singleStep = (c.seqLen == 1);
  const int64_t limitSh = device.sharedMemoryBytes > 0 ? device.sharedMemoryBytes : 16384;

  // Prefer 4x SM-occupancy quarter-R split for both single-step (M=1) and multi-step
  // scans (MTP K=4): 8 columns x 4 quarters of R per 32-thread workgroup => 256 WGs
  // (2 warps/SM on RTX 4090), 4KB shState, 2 subgroup XOR shuffles (8, 16) matching exact
  // PAIRWISE_BINARY_COUNTER order.
  if (device.subgroups && device.subgroupSize == 32 && R >= 32 && (R % 32) == 0 && (C % 8) == 0) {
    const int64_t rPart = R / 4;
    const int64_t chunksPart = rPart / 8;
    const int64_t shBytes = (rPart * 32 + R + R + chunksPart * 32) * 4;
    const int64_t gridX = c.batch * c.heads * (C / 8);
    if (shBytes <= limitSh && gridX >= 1 && gridX <= static_cast<int64_t>(UINT32_MAX)) {
      plan.gridX = gridX;
      plan.blockSize = 32;
      plan.colTile = 8;
      plan.rHalf = rPart;
      plan.rSplits = 4;
      plan.splitR = true;
      return true;
    }
  }

  // Prefer 2x SM-occupancy split-R half-warp path when 32-lane subgroups are
  // available, R >= 16, and C is divisible by 16. Each 32-thread workgroup
  // handles 16 columns x 2 halves of R (8KB shState, 128 WGs).
  if (device.subgroups && device.subgroupSize == 32 && R >= 16 && (C % 16) == 0) {
    const int64_t rHalf = R / 2;
    const int64_t chunksHalf = rHalf / 8;
    const int64_t shBytes = (rHalf * 32 + R + R + chunksHalf * 32) * 4;
    const int64_t gridX = c.batch * c.heads * (C / 16);
    if (shBytes <= limitSh && gridX >= 1 && gridX <= static_cast<int64_t>(UINT32_MAX)) {
      plan.gridX = gridX;
      plan.blockSize = 32;
      plan.colTile = 16;
      plan.rHalf = rHalf;
      plan.rSplits = 2;
      plan.splitR = true;
      return true;
    }
  }

  // Fallback: 32 columns per 32-thread workgroup (original schedule).
  if ((C % 32) != 0) return false;
  const VulkanRowSchedule sched = vulkanStageSchedule(stage.rows, stage.lanes, device, false);
  if (sched.blockSize != 32 || sched.gridStrides() || sched.gridX * 32 != stage.rows) return false;
  const int64_t chunks = R / 8;
  const int64_t shBytes = (R * 32 + R + R + chunks * 32) * 4;
  if (shBytes > limitSh) return false;
  plan.gridX = sched.gridX;
  plan.blockSize = 32;
  plan.colTile = 32;
  plan.rHalf = R;
  plan.rSplits = 1;
  plan.splitR = false;
  return true;
}

bool planVulkanCausalConv1d(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                            const kernelspec::DeviceProfile& device, VulkanCausalConv1dPlan& plan) {
  plan = VulkanCausalConv1dPlan{};
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::CONVOLUTION || !d.convolution.temporalHistory ||
      !d.convolution.supported() || !d.convolution.bindings.supported() || !d.runtimeState.empty()) {
    return false;
  }
  if (!stages.ok() || stages.stages.empty() || !stages.scratch.empty() || !stages.loops.empty()) {
    return false;
  }
  const kernelspec::ConvolutionContract& c = d.convolution;
  const kernelspec::ConvolutionBindings& b = c.bindings;
  if (c.accumulatorType != DataType::FLOAT32 || (c.wFormat != 0 && c.wFormat != 1)) return false;
  if (c.dilation[0] != 1) return false;
  if (c.activation != 0 && c.activation != 1) return false;
  if (c.activation == 0 && !c.epilogue.nodes().empty()) return false;

  const auto& inputs = d.slot.inputs;
  const auto& outputs = d.slot.outputs;
  auto isFloat16Or32 = [](DataType dt) { return dt == DataType::FLOAT32 || dt == DataType::HALF; };
  auto stridesOk = [](const kernelspec::SlotOperand& op) {
    if (op.strides.size() != op.shape.size()) return false;
    for (LongType s : op.strides) {
      if (s < 0) return false;
    }
    return true;
  };
  if (b.data < 0 || static_cast<size_t>(b.data) >= inputs.size() || b.weights < 0 ||
      static_cast<size_t>(b.weights) >= inputs.size() || outputs.empty()) {
    return false;
  }
  const kernelspec::SlotOperand& xOp = inputs[static_cast<size_t>(b.data)];
  const kernelspec::SlotOperand& wOp = inputs[static_cast<size_t>(b.weights)];
  const kernelspec::SlotOperand& yOp = outputs[0];
  if (!isFloat16Or32(xOp.type) || !isFloat16Or32(wOp.type) || !isFloat16Or32(yOp.type)) return false;
  if (xOp.shape.size() != 3 || wOp.shape.size() != 2 || yOp.shape != xOp.shape) return false;
  if (!stridesOk(xOp) || !stridesOk(wOp) || !stridesOk(yOp)) return false;

  const int64_t B = xOp.shape[0];
  const int64_t L = xOp.shape[1];
  const int64_t D = xOp.shape[2];
  const int64_t K = c.kernel[0];
  if (B < 1 || L < 1 || L > 8 || D < 1 || K < 2 || K > 8) return false;
  if (c.wFormat == 0) {
    if (wOp.shape[0] != D || wOp.shape[1] != K) return false;
  } else {
    if (wOp.shape[0] != K || wOp.shape[1] != D) return false;
  }

  if (b.bias >= 0) {
    if (static_cast<size_t>(b.bias) >= inputs.size()) return false;
    const kernelspec::SlotOperand& biasOp = inputs[static_cast<size_t>(b.bias)];
    if (!isFloat16Or32(biasOp.type) || biasOp.shape.size() != 1 || biasOp.shape[0] != D || !stridesOk(biasOp)) {
      return false;
    }
  }
  const std::vector<LongType> stateShape{B, D, K - 1};
  if (b.history >= 0) {
    if (static_cast<size_t>(b.history) >= inputs.size()) return false;
    const kernelspec::SlotOperand& hOp = inputs[static_cast<size_t>(b.history)];
    if (!isFloat16Or32(hOp.type) || hOp.shape != stateShape || !stridesOk(hOp)) return false;
  }
  if (b.length >= 0) {
    if (static_cast<size_t>(b.length) >= inputs.size()) return false;
    const kernelspec::SlotOperand& lenOp = inputs[static_cast<size_t>(b.length)];
    if (!lenOp.shape.empty() || (lenOp.type != DataType::INT64 && lenOp.type != DataType::INT32)) return false;
  }
  if (b.historyOutput >= 0) {
    if (static_cast<size_t>(b.historyOutput) >= outputs.size()) return false;
    const kernelspec::SlotOperand& hOut = outputs[static_cast<size_t>(b.historyOutput)];
    if (!isFloat16Or32(hOut.type) || hOut.shape != stateShape || !stridesOk(hOut)) return false;
  }
  int64_t prefixSlots = 0;
  if (c.prefixCapture) {
    if (b.prefixOutput < 0 || static_cast<size_t>(b.prefixOutput) >= outputs.size()) return false;
    const kernelspec::SlotOperand& pOut = outputs[static_cast<size_t>(b.prefixOutput)];
    if (!isFloat16Or32(pOut.type) || pOut.shape.size() != 4 || pOut.shape[0] < L || pOut.shape[0] > 8 ||
        pOut.shape[1] != B || pOut.shape[2] != D || pOut.shape[3] != K - 1 || !stridesOk(pOut)) {
      return false;
    }
    prefixSlots = pOut.shape[0];
  }

  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  const int64_t totalChannels = B * D;
  // Choose smaller workgroups for medium channel counts (e.g. Qwen3.5 D=6144) so
  // all SMs stay active (192 WGs instead of 24 WGs leaving 81% of SMs idle).
  int64_t blockSize = totalChannels <= 8192 ? 32 : (totalChannels <= 32768 ? 64 : 256);
  if (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < blockSize) {
    blockSize = device.maxWorkgroupSize >= 64 ? 64 : 32;
  }
  const int64_t gridX = (totalChannels + blockSize - 1) / blockSize;
  if (gridX < 1 || gridX > limits.maxGroupCountX) return false;

  plan.gridX = gridX;
  plan.blockSize = blockSize;
  plan.batch = B;
  plan.steps = L;
  plan.channels = D;
  plan.kernel = K;
  plan.prefixSlots = prefixSlots;
  return true;
}

bool planVulkanFusedRope(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                         size_t stageIndex, const kernelspec::DeviceProfile& device,
                         VulkanFusedRopePlan& plan) {
  plan = VulkanFusedRopePlan{};
  if (stageIndex != 0 || !d.hasProgram() || d.kind != kernelspec::RowProgramKind::ROTATION ||
      !d.rotation.supported() || !d.runtimeState.empty() || d.row == nullptr) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() || !stages.loops.empty()) {
    return false;
  }
  if (!device.fp64 || !device.int64) return false;
  const kernelspec::RotationContract& c = d.rotation;
  if (c.cached || c.sectioned || d.row->rotaryArgs.backward || d.row->rotaryArgs.selectedFrequencies) {
    return false;
  }
  if (c.computationType != DataType::FLOAT32) return false;
  if (!(c.frequencyBase > 0.0 && std::isfinite(c.frequencyBase) && std::isfinite(c.frequencyScale))) {
    return false;
  }
  if (c.dataInput < 0 || static_cast<size_t>(c.dataInput) >= d.slot.inputs.size() || d.slot.outputs.size() != 1) {
    return false;
  }
  const kernelspec::SlotOperand& dataOp = d.slot.inputs[static_cast<size_t>(c.dataInput)];
  const kernelspec::SlotOperand& outOp = d.slot.outputs[0];
  auto isFloat16Or32 = [](DataType dt) { return dt == DataType::FLOAT32 || dt == DataType::HALF; };
  if (!isFloat16Or32(dataOp.type) || !isFloat16Or32(outOp.type)) return false;
  if (dataOp.shape.size() != 4 || outOp.shape != dataOp.shape) return false;
  if (dataOp.strides.size() != 4 || outOp.strides.size() != 4) return false;
  for (int i = 0; i < 4; ++i) {
    if (dataOp.strides[static_cast<size_t>(i)] < 0 || outOp.strides[static_cast<size_t>(i)] < 0) return false;
  }
  if (c.positionInput >= 0) {
    if (static_cast<size_t>(c.positionInput) >= d.slot.inputs.size()) return false;
    const kernelspec::SlotOperand& posOp = d.slot.inputs[static_cast<size_t>(c.positionInput)];
    if (!posOp.shape.empty()) return false;
    const DataType pt = posOp.type;
    if (pt != DataType::INT32 && pt != DataType::INT64 && pt != DataType::FLOAT32 && pt != DataType::HALF &&
        pt != DataType::DOUBLE) {
      return false;
    }
  }

  const int64_t B = dataOp.shape[0];
  const int64_t S = dataOp.shape[1];
  const int64_t H = dataOp.shape[2];
  const int64_t D = dataOp.shape[3];
  const int64_t rotDims = c.rotaryDims;
  const int64_t halfDims = c.halfDims;
  if (B < 1 || S < 1 || H < 1 || D < 2 || rotDims <= 0 || (rotDims % 2) != 0 || rotDims > D ||
      halfDims * 2 != rotDims) {
    return false;
  }
  const int64_t activeThreads = halfDims + (D - rotDims);
  const int64_t blockSize = ((activeThreads + 31) / 32) * 32;
  const int64_t maxWg = device.maxWorkgroupSize > 0 ? device.maxWorkgroupSize : 256;
  if (blockSize < 32 || blockSize > maxWg || blockSize > 512) return false;
  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  const int64_t gridX = B * S * H;
  if (gridX < 1 || gridX > limits.maxGroupCountX) return false;

  plan.gridX = gridX;
  plan.blockSize = blockSize;
  plan.batch = B;
  plan.seq = S;
  plan.heads = H;
  plan.headDim = D;
  plan.rotaryDims = rotDims;
  plan.halfDims = halfDims;
  plan.activeThreads = activeThreads;
  return true;
}

SD_LIB_HIDDEN bool planVulkanDynamicLstm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize,
                                         bool& outParallelDirs) {
  outGridX = 0;
  outBlockSize = 0;
  outParallelDirs = false;
  if (stageIndex != 0 || d.kind != kernelspec::RowProgramKind::DENSE_RECURRENCE) return false;
  if (device.hostMemory || !device.mapExtentsFromShapeTable) return false;
  if (!d.denseRecurrence.supported() || !d.denseRecurrence.program.ok()) return false;
  const kernelspec::DenseRecurrenceContract& c = d.denseRecurrence;
  const kernelspec::DenseRecurrenceProgram& prog = c.program;
  if (prog.kind != kernelspec::DenseRecurrenceOpKind::LSTM_LAYER || prog.numGates != 4) return false;
  if (prog.accumulatorType != DataType::FLOAT32) return false;
  if (prog.outputType != DataType::FLOAT32 && prog.outputType != DataType::HALF) return false;

  if (!stages.ok() || stages.stages.size() != 1) return false;
  const kernelspec::KernelStage& stage = stages.stages[0];
  if (stage.lanes != 0 || !stage.rowExtents.empty() || stage.scratch.size() > 1u) return false;
  if (stage.scratch.size() == 1u) {
    const int scIdx = stage.scratch[0];
    if (scIdx < 0 || static_cast<size_t>(scIdx) >= stages.scratch.size() ||
        stages.scratch[static_cast<size_t>(scIdx)].type != DataType::FLOAT32) {
      return false;
    }
  }

  const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(d);
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size() ||
      kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
    return false;
  }

  const kernelspec::DenseRecurrenceGeometry s = kernelspec::carried::denseRecurrenceGeometryOf(d);
  if (s.seqLen <= 0 || s.batch <= 0 || s.input <= 0 || s.hidden <= 0) return false;
  if (s.x < 0 || s.wx < 0 || s.wh < 0 || s.cSeq >= 0) return false;
  if (s.hSeq < 0 && s.hLast < 0 && s.cLast < 0) return false;
  if (stage.rows != s.batch) return false;
  if (stage.scratch.empty() && s.hidden > 1024) return false;

  auto isSupportedFloat = [&](const kernelspec::SlotOperand& op) {
    if (op.empty() || op.quantFormat != kernelspec::QuantFormat::NONE) return false;
    if (op.liveType != DataType::UNKNOWN && op.liveType != op.type) return false;
    return op.type == DataType::FLOAT32 || (op.type == DataType::HALF && device.fp16 && device.storage16);
  };
  const bool bidirectional = s.direction != kernelspec::DenseRecurrenceDirection::FORWARD &&
                             s.direction != kernelspec::DenseRecurrenceDirection::BACKWARD;
  const size_t dirRank = bidirectional ? 1u : 0u;
  const auto& inputs = d.slot.inputs;
  const auto& outputs = d.slot.outputs;
  if (static_cast<size_t>(s.x) >= inputs.size() || static_cast<size_t>(s.wx) >= inputs.size() ||
      static_cast<size_t>(s.wh) >= inputs.size()) {
    return false;
  }
  if (!isSupportedFloat(inputs[static_cast<size_t>(s.x)]) ||
      !isSupportedFloat(inputs[static_cast<size_t>(s.wx)]) ||
      !isSupportedFloat(inputs[static_cast<size_t>(s.wh)])) {
    return false;
  }
  if (inputs[static_cast<size_t>(s.x)].shape.size() != 3u ||
      inputs[static_cast<size_t>(s.wx)].shape.size() != (2u + dirRank) ||
      inputs[static_cast<size_t>(s.wh)].shape.size() != (2u + dirRank)) {
    return false;
  }
  if (s.bias >= 0 && (static_cast<size_t>(s.bias) >= inputs.size() ||
                      !isSupportedFloat(inputs[static_cast<size_t>(s.bias)]) ||
                      inputs[static_cast<size_t>(s.bias)].shape.size() != (1u + dirRank))) {
    return false;
  }
  if (prog.hasPeephole) {
    if (s.wp < 0 || static_cast<size_t>(s.wp) >= inputs.size() ||
        !isSupportedFloat(inputs[static_cast<size_t>(s.wp)]) ||
        inputs[static_cast<size_t>(s.wp)].shape.size() != (1u + dirRank)) {
      return false;
    }
  }
  if (s.hInit >= 0 && (static_cast<size_t>(s.hInit) >= inputs.size() ||
                       !isSupportedFloat(inputs[static_cast<size_t>(s.hInit)]) ||
                       inputs[static_cast<size_t>(s.hInit)].shape.size() != (2u + dirRank))) {
    return false;
  }
  if (s.cInit >= 0 && (static_cast<size_t>(s.cInit) >= inputs.size() ||
                       !isSupportedFloat(inputs[static_cast<size_t>(s.cInit)]) ||
                       inputs[static_cast<size_t>(s.cInit)].shape.size() != (2u + dirRank))) {
    return false;
  }
  if (s.seqLenMask >= 0) {
    if (static_cast<size_t>(s.seqLenMask) >= inputs.size()) return false;
    const auto& slOp = inputs[static_cast<size_t>(s.seqLenMask)];
    const bool slTypeOk = slOp.type == DataType::INT32 ||
                          (slOp.type == DataType::INT64 && device.int64) ||
                          slOp.type == DataType::FLOAT32 ||
                          (slOp.type == DataType::HALF && device.fp16 && device.storage16);
    if (slOp.empty() || slOp.quantFormat != kernelspec::QuantFormat::NONE || slOp.shape.size() != 1u || !slTypeOk) {
      return false;
    }
  }
  if (s.hSeq >= 0) {
    const size_t expRank = s.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM ? 4u : 3u;
    if (static_cast<size_t>(s.hSeq) >= outputs.size() ||
        !isSupportedFloat(outputs[static_cast<size_t>(s.hSeq)]) ||
        outputs[static_cast<size_t>(s.hSeq)].shape.size() != expRank) {
      return false;
    }
  }
  if (s.hLast >= 0 && (static_cast<size_t>(s.hLast) >= outputs.size() ||
                       !isSupportedFloat(outputs[static_cast<size_t>(s.hLast)]) ||
                       outputs[static_cast<size_t>(s.hLast)].shape.size() != (2u + dirRank))) {
    return false;
  }
  if (s.cLast >= 0 && (static_cast<size_t>(s.cLast) >= outputs.size() ||
                       !isSupportedFloat(outputs[static_cast<size_t>(s.cLast)]) ||
                       outputs[static_cast<size_t>(s.cLast)].shape.size() != (2u + dirRank))) {
    return false;
  }

  const bool narrowSubgroup = device.subgroupSize > 0 && device.subgroupSize <= 16;
  int64_t blockSize = narrowSubgroup ? 128 : 256;
  if (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < blockSize) {
    blockSize = device.maxWorkgroupSize >= 128 ? 128 : (device.maxWorkgroupSize >= 64 ? 64 : 32);
  }
  if (blockSize < 32) return false;
  const bool parallelDirs = bidirectional && s.direction != kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_SUM;
  const int64_t gridX = s.batch * (parallelDirs ? 2 : 1);
  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  if (gridX < 1 || gridX > limits.maxGroupCountX) return false;

  outGridX = gridX;
  outBlockSize = blockSize;
  outParallelDirs = parallelDirs;
  return true;
}

SD_LIB_HIDDEN bool planVulkanDynamicLstmPrecompute(const kernelspec::RowDispatch& d,
                                                   const kernelspec::KernelStages& stages,
                                                   size_t stageIndex,
                                                   const kernelspec::DeviceProfile& device,
                                                   int64_t& outWxProjElems,
                                                   int64_t& outWhTransElems,
                                                   int64_t& outWxGridX,
                                                   int64_t& outWhGridX,
                                                   int64_t& outRecurGridX,
                                                   int64_t& outRecurBlockSize) {
  outWxProjElems = 0;
  outWhTransElems = 0;
  outWxGridX = 0;
  outWhGridX = 0;
  outRecurGridX = 0;
  outRecurBlockSize = 0;
  bool parallelDirs = false;
  if (!planVulkanDynamicLstm(d, stages, stageIndex, device, outRecurGridX, outRecurBlockSize, parallelDirs)) {
    return false;
  }
  if (device.maxWorkgroupSize > 0 && device.maxWorkgroupSize < 256) return false;
  const kernelspec::DenseRecurrenceGeometry s = kernelspec::carried::denseRecurrenceGeometryOf(d);
  if (s.seqLen < 4 || s.hidden < 32 || s.input < 16) return false;
  const bool bidirectional = s.direction != kernelspec::DenseRecurrenceDirection::FORWARD &&
                             s.direction != kernelspec::DenseRecurrenceDirection::BACKWARD;
  const int64_t dirs = bidirectional ? 2 : 1;
  const int64_t fourH = 4 * s.hidden;
  // Cap each precompute scratch buffer at 16 MB (4M floats) so huge batches stay bounded.
  constexpr int64_t kMaxPrecomputeFloats = 4LL * 1024LL * 1024LL;
  if (s.seqLen > kMaxPrecomputeFloats / (dirs * s.batch * fourH)) return false;
  const int64_t wxElems = dirs * s.seqLen * s.batch * fourH;
  if (s.hidden > kMaxPrecomputeFloats / (dirs * fourH)) return false;
  const int64_t whElems = dirs * s.hidden * fourH;
  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  const int64_t tbTiles = (s.seqLen * s.batch + 15) / 16;
  const int64_t colTiles = (fourH + 15) / 16;
  const int64_t mTiles = (s.hidden + 15) / 16;
  const int64_t wxGrid = std::min<int64_t>(limits.maxGroupCountX, dirs * tbTiles * colTiles);
  const int64_t whGrid = std::min<int64_t>(limits.maxGroupCountX, dirs * mTiles * colTiles);
  if (wxGrid < 1 || whGrid < 1) return false;
  outWxProjElems = wxElems;
  outWhTransElems = whElems;
  outWxGridX = wxGrid;
  outWhGridX = whGrid;
  return true;
}

SD_LIB_HIDDEN bool planVulkanFusedStft(const kernelspec::RowDispatch& d,
                                       const kernelspec::DeviceProfile& device,
                                       int32_t outParams[12],
                                       int64_t& outGridX,
                                       int64_t& outBlockSize) {
  outGridX = 0;
  outBlockSize = 0;
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::ROW_GRAPH ||
      d.row == nullptr || d.row->composite == nullptr || d.slot.opName != "stft" ||
      !d.runtimeState.empty()) {
    return false;
  }
  const auto& inputs = d.slot.inputs;
  const auto& outputs = d.slot.outputs;
  const size_t numInputs = inputs.size();
  if (numInputs < 2 || numInputs > 4 || outputs.size() != 1) return false;

  auto floatSupported = [&](DataType dt) {
    return dt == DataType::FLOAT32 ||
           (dt == DataType::HALF && device.fp16) ||
           (dt == DataType::DOUBLE && device.fp64 && device.int64);
  };
  auto fitsI32 = [](int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  };

  const kernelspec::SlotOperand& sigOp = inputs[0];
  const kernelspec::SlotOperand& stepOp = inputs[1];
  const kernelspec::SlotOperand& outOp = outputs[0];
  if (!floatSupported(sigOp.type) || !floatSupported(outOp.type)) return false;
  if (stepOp.type != DataType::INT32 && stepOp.type != DataType::INT64) return false;
  if (stepOp.elements() != 1) return false;

  const size_t sigRank = sigOp.shape.size();
  if (sigRank < 1 || sigRank > 3 || sigOp.strides.size() != sigRank) return false;
  if (sigRank == 3 && sigOp.shape[2] != 1) return false;
  const int64_t sigStrideBatch = sigRank == 1 ? 0 : sigOp.strides[0];
  const int64_t sigStrideSample = sigRank == 1 ? sigOp.strides[0] : sigOp.strides[1];
  if (!fitsI32(sigStrideBatch) || !fitsI32(sigStrideSample)) return false;

  int64_t frameLen = 256;
  int64_t winStride = 0;
  if (numInputs > 2) {
    const kernelspec::SlotOperand& winOp = inputs[2];
    if (!floatSupported(winOp.type) || winOp.strides.size() != winOp.shape.size()) return false;
    frameLen = winOp.elements();
    if (winOp.shape.size() == 1) {
      winStride = winOp.strides[0];
    } else {
      int64_t expected = 1;
      for (size_t ax = winOp.shape.size(); ax-- > 0;) {
        if (winOp.shape[ax] > 1 && winOp.strides[ax] != expected) return false;
        expected *= winOp.shape[ax];
      }
      winStride = 1;
    }
    if (!fitsI32(winStride)) return false;
  }
  if (outOp.shape.size() != 4 || outOp.strides.size() != 4 || outOp.shape[3] != 2) return false;
  const int64_t batch = outOp.shape[0];
  const int64_t numFrames = outOp.shape[1];
  const int64_t numBins = outOp.shape[2];
  if (batch < 1 || numFrames < 1 || numBins < 1 || frameLen < 1) return false;
  if (!fitsI32(batch) || !fitsI32(numFrames) || !fitsI32(numBins) || !fitsI32(frameLen)) return false;
  if (!fitsI32(outOp.strides[0]) || !fitsI32(outOp.strides[1]) ||
      !fitsI32(outOp.strides[2]) || !fitsI32(outOp.strides[3])) {
    return false;
  }
  if (batch > std::numeric_limits<int32_t>::max() / numFrames) return false;
  const int64_t bf = batch * numFrames;
  if (bf > std::numeric_limits<int32_t>::max() / numBins) return false;
  const int64_t totalBins = bf * numBins;
  if (!fitsI32(totalBins)) return false;

  const int64_t maxWg = device.maxWorkgroupSize;
  if (maxWg > 0 && maxWg < 64) return false;
  const int64_t blockSize = (maxWg > 0 && maxWg < 128) ? 64 : 128;
  const kernelspec::ScheduleLimits limits = kernelspec::spirvDeviceScheduleLimits(device);
  const int64_t rowGroups = (totalBins + blockSize - 1) / blockSize;
  const int64_t gridX = std::min<int64_t>(limits.maxGroupCountX, rowGroups);
  if (gridX < 1) return false;

  outParams[0] = static_cast<int32_t>(batch);
  outParams[1] = static_cast<int32_t>(numFrames);
  outParams[2] = static_cast<int32_t>(numBins);
  outParams[3] = static_cast<int32_t>(frameLen);
  outParams[4] = static_cast<int32_t>(sigStrideBatch);
  outParams[5] = static_cast<int32_t>(sigStrideSample);
  outParams[6] = static_cast<int32_t>(winStride);
  outParams[7] = static_cast<int32_t>(outOp.strides[0]);
  outParams[8] = static_cast<int32_t>(outOp.strides[1]);
  outParams[9] = static_cast<int32_t>(outOp.strides[2]);
  outParams[10] = static_cast<int32_t>(outOp.strides[3]);
  outParams[11] = static_cast<int32_t>(totalBins);
  outGridX = gridX;
  outBlockSize = blockSize;
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  The admission tables: every Vulkan build, with or without MLIR
//
//  SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS over
//  VulkanMetadataLane: the same entries, admission predicates and device
//  requirements the MLIR tables bind, with statements that cannot emit. A
//  precompiled-only device admits through these and loads the artifact the
//  exporting build compiled from the same decision (VulkanPipelineCache).
// ─────────────────────────────────────────────────────────────────────────────

namespace {

VulkanMetadataLane::Value vulkanMetadataExprStatement(VulkanMetadataLane&,
                                                      const kernelspec::ExprStatementArgs<VulkanMetadataLane::Value>&) {
  THROW_EXCEPTION("Vulkan admission metadata cannot emit IR; the MLIR emission lane emits");
  return {};
}

VulkanMetadataLane::Value vulkanMetadataNodeStatement(
    VulkanMetadataLane&, const kernelspec::ExprStatementArgs<VulkanMetadataLane::Value>&,
    kernelspec::ExprLaneTable<VulkanMetadataLane>::Statement) {
  THROW_EXCEPTION("Vulkan admission metadata cannot emit a node policy; the MLIR emission lane emits");
  return {};
}

std::vector<VulkanMetadataLane::Value> vulkanMetadataTensorStatement(
    VulkanMetadataLane&, const kernelspec::TensorTokenArgs<VulkanMetadataLane::Value>&) {
  THROW_EXCEPTION("Vulkan admission metadata cannot emit a tensor primitive; the MLIR emission lane emits");
  return {};
}

const kernelspec::KernelLane<VulkanMetadataLane>& vulkanMetadataTables() {
  static const kernelspec::ExprLaneTable<VulkanMetadataLane> exprs = [] {
    using kernelspec::ExprOp;
    kernelspec::ExprLaneTable<VulkanMetadataLane> lane;
#define SD_VULKAN_NODE_POLICY(STATEMENT, ADMISSION) \
    lane.nodePolicy(vulkanMetadataNodeStatement, ADMISSION<VulkanMetadataLane>, true);
#define SD_VULKAN_MAP(OP, STATEMENT) lane.map(ExprOp::OP, vulkanMetadataExprStatement);
#define SD_VULKAN_ADMIT(OP, STATEMENT, ADMISSION) \
    lane.map(ExprOp::OP, vulkanMetadataExprStatement, ADMISSION<VulkanMetadataLane>);
#define SD_VULKAN_DIRECT(OP, STATEMENT) lane.map(ExprOp::OP, vulkanMetadataExprStatement);
#define SD_VULKAN_COMPOSE(OP) lane.compose(ExprOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) lane.require(ExprOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_EXPR_TRANSLATIONS(SD_VULKAN_NODE_POLICY, SD_VULKAN_MAP, SD_VULKAN_ADMIT, SD_VULKAN_DIRECT,
                                SD_VULKAN_COMPOSE, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_NODE_POLICY
#undef SD_VULKAN_MAP
#undef SD_VULKAN_ADMIT
#undef SD_VULKAN_DIRECT
#undef SD_VULKAN_COMPOSE
#undef SD_VULKAN_REQUIRE
    lane.seal(kernelspec::kEngineVulkan);
    return lane;
  }();
  static const kernelspec::TensorLaneTable<VulkanMetadataLane> tensors = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<VulkanMetadataLane> t;
#define SD_VULKAN_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, &vulkanMetadataTensorStatement);
#define SD_VULKAN_EXPAND(OP) t.expand(TensorOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) t.require(TensorOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_TENSOR_TRANSLATIONS(SD_VULKAN_EMIT, SD_VULKAN_EXPAND, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_EMIT
#undef SD_VULKAN_EXPAND
#undef SD_VULKAN_REQUIRE
    SD_VULKAN_TENSOR_POSITIONAL_REJECTIONS(t)
    vulkanTensorTypeCoverage(t);
    // The admission table declares what vulkanTensorTable() lowers (ADR-0194).
    t.runtimeLoopRounds();
    t.seal(kernelspec::kEngineVulkan);
    return t;
  }();
  static const kernelspec::KernelLane<VulkanMetadataLane> tables{exprs, tensors, vulkanLaneTableTraits()};
  return tables;
}

}  // namespace

void ensureVulkanKernelLaneMetadata() {
  static const bool registered = kernelspec::registerLaneTables(kernelspec::kEngineVulkan, &vulkanMetadataTables);
  (void)registered;
  // What the Vulkan lowering converts instead of declining (ADR-0184, DeviceProfile.h's TypeLegalization); each bit
  // is declared only where this lowering does the conversion, so admission and the build agree:
  //  - INT64_WORD_PAIR: a 64-bit integer on a device without shaderInt64 -- an INT64 / UINT64 tensor, a position
  //    register, the 13 POSITIONS rows' index carriers -- computes on its exact (low, high) 32-bit word pair.
  //    VulkanWideIntegerPass (VulkanSoftFloat64.cpp) does it, and vulkanLowerMlirToSpirv (VulkanSpirvLowering.cpp) adds it to
  //    the pipeline of every device without Int64.
  //  - STORAGE8_PACKED / STORAGE16_PACKED: a byte (BOOL, INT8, UINT8, FP8) or half-word (INT16, UINT16, BFLOAT16, and
  //    the UINT16 code a legalized HALF is held as) element is a field of a 32-bit word. The recorder binds every
  //    buffer as whole words (VulkanSegmentRecorder: descriptor range rounded up to 4 bytes over a 4-byte padded
  //    VkBuffer), SpirvTargetProfile never declares StorageBuffer8BitAccess and declares StorageBuffer16BitAccess only
  //    with usable 16-bit storage (vulkanUsable16BitStorage), and the SPIR-V conversion emulates sub-32-bit scalar
  //    storage (SPIRVConversionOptions::emulateLT32BitScalarTypes, on by default) as an extract from / an atomic insert
  //    into the word.
  //  - FP8_WIDEN_NARROW: FLOAT8 / FLOAT8_E5M2 are held as their UINT8 code, decoded and encoded by the central FP8
  //    compositions (SpirvSimtLane.h), the code riding the packed byte storage above.
  //  - FP16_WIDEN_NARROW: HALF on a device without native f16 storage (no shaderFloat16, or no usable
  //    storageBuffer16BitAccess) is held as its UINT16 code, widened and narrowed by the central HALF compositions
  //    (ConversionCompositions.h composeHalfBitsToFloat / composeFloatToHalfBits: native float16's subnormals,
  //    overflow and canonical NaN, bit for bit). The emitters keep the Triton contract for 16-bit floats (f16
  //    carriers, extf on load, truncf on store, FLOAT32 compute), and vulkanLowerMlirToSpirv (VulkanSpirvLowering.cpp) runs
  //    the shared f16 software lowering (mlir/passes/BFloat16Storage.h addHalfSoftwareLowering with
  //    kernelspec::populateHalfBitsConversionPatterns) on every module that carries f16 whenever the device's HALF is
  //    not native, so no f16 value or memref reaches SPIR-V; the code rides the i16 storage or the packed words above.
  //  - FP64_SOFT_EXACT: DOUBLE on a device without shaderFloat64 is held as its 64-bit IEEE pattern word and
  //    computed EXACTLY from integer operations by VulkanSoftFloat64Pass (ADR-0178 Phase 4a; the wide-integer
  //    emulation of the i64 words below it when the device also has no shaderInt64). A hardware-f64 device needs
  //    no legalization and lists DOUBLE natively (VulkanDeviceContext.cpp, profile.fp64 = caps.fp64), so the bit
  //    answers only where the soft pass runs, the same one policy every lane reads (ADR-0184).
  // No legalization here narrows a DOUBLE: it is held exactly -- in hardware, or computed from integer operations by
  // VulkanSoftFloat64Pass -- and never converted to a narrower float.
  static const bool legalizations = kernelspec::registerEngineTypeLegalizations(
      kernelspec::kEngineVulkan,
      kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::INT64_WORD_PAIR) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::STORAGE8_PACKED) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::STORAGE16_PACKED) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP8_WIDEN_NARROW) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP16_WIDEN_NARROW) |
          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT));
  (void)legalizations;
  // The display-name -> lane-engine pairing central coverage reporting uses
  // (KernelLaneCoverage.h) is recorded by VulkanGraphBackend's admission
  // (GraphBackend::laneSlotRejection), as for every GraphBackend-derived lane.
}

namespace {
// Registered at load, so every kEngineVulkan consumer (central coverage
// included) finds the tables; recorder and plan admission also call
// ensureVulkanKernelLaneMetadata themselves.
[[maybe_unused]] const bool kVulkanLaneMetadataRegistered = [] {
  ensureVulkanKernelLaneMetadata();
  return true;
}();
}  // namespace

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
