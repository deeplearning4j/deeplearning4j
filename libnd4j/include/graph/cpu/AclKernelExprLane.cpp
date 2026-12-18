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
// ACL lane of the KernelExpr meta emitter (ADR-0141): an admitted elementwise
// slot is generated from its KernelSpec body by kernelspec::emitKernelExprMap,
// and this file only supplies the arm_compute::IFunction for each ExprOp and
// tensor token, plus the small tensor/function bookkeeping every statement
// writes through (AclKernelExprContext).
//
// Unlike NNAPI's operand-index model, ACL has no shared graph object a
// statement adds nodes to: every statement here builds its own, self-
// contained arm_compute::Tensor and (when it is not a pure constant)
// arm_compute::IFunction, so this lane's Value (AclValue) carries the tensor
// itself, not a handle into something else.
//
// Every statement and token below was written against ACL primitives
// confirmed in the ACL v25.04 source tree itself (arm_compute/runtime/NEON/
// functions, src/core/NEON/NEMath.inl, src/cpu/kernels, tests/validation/
// NEON) and the acl.* primitives of ops/declarable/platform/armcompute/
// aclPrimitives.cpp -- not guessed. That evidence set draws these
// ACL-specific capability boundaries:
//   - map() is reserved for statements this lane proved bit-for-bit exact
//     against native, not merely "vendor-ulp accurate": ADD/SUB/MUL/DIV,
//     NEG, ABS, SQRT, NOT/AND/OR, the six comparisons, SELECT and the cast
//     family (see WIDEN/NARROW/STORAGE_ROUND below), plus two that needed
//     real evidence rather than a family assumption:
//       - FLOOR, through arm_compute::NEFloor (cpu::kernels::CpuFloorKernel):
//         its NEON path is vfloorq_f32 (ARM's vrndmq_f32, hardware
//         round-toward-negative-infinity) and its scalar remainder loop is a
//         literal `*pdst = std::floor(*psrc);`
//         (src/cpu/kernels/floor/neon/fp32.cpp) -- bit-exact, not an
//         approximation. NEFloor is part of ACL's public NEON function set.
//       - SELECT's own data lanes compose unconditionally (ADD/SUB/etc.
//         inherit their exactness; SELECT itself is a cmov, not an
//         approximation).
//   - EXP, LOG, SIN, TANH and POW are the one named special case of ADR-0184
//     (a non-correctly-rounded transcendental leaf): ACL has a direct NEON
//     primitive for every one of them (NEExpLayer/NELogLayer/NESinLayer/
//     NEActivationLayer<TANH>/NEElementwisePower), each a vendor minimax-
//     polynomial approximation (NEMath.inl's vexpq_f32/vlogq_f32/vsinq_f32
//     etc.), vendor-ulp accurate on the bulk of the domain but never checked
//     bit-for-bit against native's own sd_exp/sd_log/sd_sin/sd_tanh/sd_pow
//     (templatemath.h). They are always admitted: the vendor's accuracy is a
//     parity-test tolerance (NumericsPermission.h), never a decline, exactly as
//     ops/declarable/platform/armcompute/aclPrimitives.cpp runs these identical
//     vendor kernels.
//   - MIN/MAX compose (composeMinTernary/composeMaxTernary) into native's
//     own sd_min/sd_max ternaries over this lane's Less/Greater and select
//     statements, never arm_compute::NEElementwiseMin/Max: those propagate
//     NaN symmetrically (plain NEON vminq_f32/vmaxq_f32, not the
//     IEEE754-2008 vminnmq_f32/vmaxnmq_f32 variant -- see max.h's
//     VMAX_IMPL), but native's sd_min/sd_max (templatemath.h) are C-ternary
//     expressions with POSITION-ASYMMETRIC NaN handling: sd_max(NaN, 5) == 5
//     (NaN > 5 is false, so the ternary returns b), but sd_max(5, NaN) ==
//     NaN (5 > NaN is also false, so the ternary again returns b, this time
//     NaN). ACL's result does not depend on operand order; native's does.
//   - WIDEN/NARROW bind F32/S32 through NECast. BOOL is a logical type,
//     represented by ACL U8: compare/select binds its nonzero truth value
//     and canonicalizes true to 1, never numerically widening a 0xff mask.
//     STORAGE_ROUND narrows to storage and widens back to compute.
//   - S32 ADD/SUB/MUL use the vendor's WRAP policy. Integer division has no
//     ACL primitive (NEElementwiseDivision has F16/F32 tuples only); its
//     floating implementation is never used for indices.
//   - The ops the vendor does not implement are stated rejects in
//     AclLaneMetadata.h's SD_ACL_EXPR_TRANSLATIONS, each with its reason:
//     FMOD, the bitwise ops (NEBitwiseAnd/Or/Xor/Not take U8 tensors only,
//     and this lane computes INT32 and BOOL), the shifts, POSITION_WORD (the
//     Philox counter's full flat index, consumed by a mixing network the
//     vendor does not implement), BOUNDED_LOOP and BITCAST. OUTPUT_COORD and
//     REDUCE_POSITION are model constants like FILL: a coordinate is a function
//     of the extents alone, so kexprOutputCoord / kexprReduceOrdinal hand the
//     vendor an arm_compute::Tensor holding the exact S32 / F32 integer values
//     (a named operand, not a vendor function and not an op computed here).
//     None of arm_compute::ElementWiseUnary's seven members (RSQRT,
//     EXP, NEG, LOG, ABS, ROUND, SIN -- arm_compute/runtime/NEON/functions/
//     NEElementwiseUnaryLayer.h) covers FMOD or a bitwise op, and FMOD's only
//     candidate composition (x - y * TRUNC(x / y)) is numerically unsound for
//     |x| >> |y| (NnapiLaneMetadata.h has the full argument), not merely
//     unimplemented.
//   - ERF, ROUND, EXPM1, ERFC, ATAN2, ASIN, ACOS, ATAN, TRUNC, SINH, COSH
//     and EXP_SCALED are left unassigned and derive COMPOSE: their shared
//     compositions (KernelExprMath.cpp) reach only LOG/EXP/SIN (each
//     ADMIT()'d above), RINT/FLOOR and already-mapped arithmetic, no
//     ACL-specific wall at all. CEIL, LOG1P, RINT, COS and TAN are likewise
//     left unassigned (CEIL and TRUNC in particular have no ACL vendor
//     primitive, and ROUND's one ACL primitive, arm_compute::NERoundLayer,
//     was never cross-checked against this ExprOp's own rounding mode) --
//     composeCeil/composeRintHalfEven/composeCos/composeTan
//     (KernelExprMath.cpp) reach only FLOOR/SIN, every one already mapped or
//     ADMIT()'d, so seal() derives COMPOSE for those four. A reach into the
//     rejected FMOD would be a wall, which is why RINT reads its even tie
//     through FLOOR. LOG1P (composeLog1p) and ASINH, ACOSH and ATANH, which
//     reach it, derive COMPOSE too, and so do LGAMMA, DIGAMMA and POLYGAMMA:
//     composeLgammaCore, composeDigammaCore and composePolygamma reach only
//     FLOOR, RINT, SIN, COS, TAN, LOG, ABS and the mapped arithmetic,
//     comparisons and SELECT. REMAINDER, MUL_HI, IGAMMA and IGAMMAC are the
//     ops left that cannot derive a COMPOSE, each naming a genuine wall
//     (REMAINDER reaches FMOD; MUL_HI reaches the bitwise ops; IGAMMA and
//     IGAMMAC reach BOUNDED_LOOP, which ACL's fixed function sequence has no
//     primitive for): seal() derives a reject for each, stated in the vendor
//     op list.
//   - TensorOp::HALVES translates to arm_compute::NESplit (CPPSplit<NESlice>,
//     confirmed present via the existing NEFunctions.h umbrella include),
//     PAD to NEPadLayer, TAKE to NEGather, and READ is the central
//     structural expansion over PERMUTE / PREFIX / RESHAPE / BROADCAST.
//     TensorOp::IOTA is the model constant of exact integer positions
//     (tokenIota: NERange takes a configure-time float start/end/step with no
//     documented rounding rule for large spans, so it is not the route), and
//     OFFSET and BELOW are the central expansions over it, the vendor's own
//     elementwise functions doing their arithmetic. WHEN is a reject: an ACL
//     function sequence has no run-time branch. TensorOp::CHUNK, POSITIONS, LOOP and PRECEDES are a
//     presentation choice (TensorLaneTable::presentsWholeTensors()): this
//     lane's REDUCE presents a reduction's data whole rather than
//     position-by-position, so they are unreachable by construction.
//   - REDUCE translates to NEReductionOperation (and NEArgMinMaxLayer) for
//     the (monoid, accumulator) pairs the vendor folds exactly as native:
//     integer SUM/PROD/MAX/MIN. A floating SUM/PROD (the library's NEON
//     lane-and-tree order is not native's), a floating MAX/MIN (NaN rule
//     unproven), ARGMAX/ARGMIN (tie rule unproven), MOMENTS and
//     ONLINE_SOFTMAX decline at admission, as table data
//     (declareAclTensorFacts).
//   - CONTRACT translates to NEGEMM, including its batched physical layouts.
//     Central presentation owns batch/transpose/output semantics; ACL validates
//     the physical descriptors before configure. K-last operands use NEPermute.
//

#include <config.h>

#if HAVE_ARMCOMPUTE

#include <graph/cpu/AclGraphBackend.h>
#include <graph/cpu/AclKernelExprLane.h>
#include <graph/kernelspec/AclLaneMetadata.h>
#include <ops/declarable/platform/armcompute/armcomputeUtils.h>

#include <arm_compute/core/Types.h>
#include <arm_compute/core/utils/quantization/AsymmHelpers.h>
#include <arm_compute/runtime/NEON/NEFunctions.h>

#include <array/DataTypeUtils.h>
#include <graph/dispatch/CalibratedContractionSlot.h>
#include <graph/kernelspec/AclElements.h>
#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>
#include <system/common.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

using kernelspec::ExprNode;
using kernelspec::ExprOp;
using kernelspec::ReduceMonoid;

// ── ACL tensor-building primitives ──────────────────────────────────────────
//
// AclGraphBackend::mapDataType / getTensorInfo are private members this file
// cannot reach, so these free functions are this lane's own small shape/dtype
// (not NDArray) entry points -- but the reversed-axis convention itself
// (transpose.cpp / reduce_max.cpp / tile.cpp's "ARM Compute uses reversed
// axis ordering") is the one shared armReversedTensorShape
// (armcomputeUtils.h) every other ACL file already delegates to; toArmShape
// below is a thin raw-shape wrapper over it, not a fourth copy of the loop.

// Storage comes from ACL's one storage table (kernelspec/AclElements.h,
// shared with the eager armcompute helpers), which already maps HALF to
// arm_compute::DataType::F16 (AclElements.cpp) for every other ACL consumer.
// What THIS lane's expression kernels compute in is a narrower admission:
// F32, S32 and BOOL (held in U8). HALF is admitted here as a STORAGE width
// only, never as `compute`: nativeFloatCompute (KernelExprEmitter.cpp)
// resolves any float storage other than DOUBLE to FLOAT32 compute before any
// lane's bindTypes ever runs, so a HALF-storage dispatch still computes
// every mapped/admitted statement in F32 -- only WIDEN/NARROW/STORAGE_ROUND
// ever touch F16, through arm_compute::NECast (bidirectional F16<->F32,
// confirmed by NECast.h's own data-type table). BFLOAT16 is admitted the
// same way, as a STORAGE width only: NECast.h documents a F32 -> BFLOAT16
// row but NO BFLOAT16 -> F32 row (narrow-only), yet
// arm_compute/runtime/NEON/functions/NEDepthConvertLayer.h's OWN data-type
// table (a separate vendor function, "Basic function to run
// cpu::kernels::CpuCastKernel") documents BOTH directions: `|BFLOAT16 | F32|`
// and `|F32 | ... BFLOAT16|`. aclCastConvert (below) dispatches a BFLOAT16
// source through NEDepthConvertLayer instead of NECast for exactly this
// reason -- the widen leg NECast alone cannot express. Every other
// storage-mapped type is declined here, never re-mapped.
bool aclLaneComputes(DataType type) { return aclLaneStorageDomain(type); }

arm_compute::DataType dataTypeToArmCode(DataType type) {
  return aclLaneComputes(type) ? kernelspec::aclStorageElements()(type) : arm_compute::DataType::UNKNOWN;
}

// The type a carrier holds in this lane's own domain (aclLaneComputes): dataTypeToArmCode's reverse, derived from it
// over the central element kinds, so no second mapping exists. The domain is exactly {FLOAT32, INT32, BOOL, HALF,
// BFLOAT16} and U8 is BOOL's byte there (UINT8 is outside it, though aclStorageElements() maps both to U8), so one
// type answers each carrier. A carrier outside the domain holds UNKNOWN.
DataType aclCarrierHolds(arm_compute::DataType carrier) {
  if (carrier == arm_compute::DataType::UNKNOWN) return DataType::UNKNOWN;
  for (int kind = 1; kind < kernelspec::kElementKindCount; ++kind) {
    const DataType type = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(kind));
    if (aclLaneComputes(type) && dataTypeToArmCode(type) == carrier) return type;
  }
  return DataType::UNKNOWN;
}

// The one shared reversed-axis (ACL innermost-first) TensorShape builder
// (armcomputeUtils.h's armReversedTensorShape) -- the same loop
// AclGraphBackend::getTensorInfo and armcomputeUtils.cpp's armExprTensor use,
// instead of a third independent copy of the ACL-scalar and reversed-axis
// conventions documented above this file's own ACL tensor-building
// primitives comment.
arm_compute::TensorShape toArmShape(const std::vector<LongType>& shape) {
  return sd::ops::platforms::armReversedTensorShape(shape);
}

// A fresh, self-contained tensor: allocated immediately, never
// import_memory()'d. Every tensor this lane builds -- a constant, or an
// intermediate result between two chained statements -- is scratch the
// generated AclFunctionGroup owns for the lifetime of its compiled segment,
// not a framework NDArray's buffer; only the slot's own tensor-level
// inputs/outputs (resolved by AclGraphBackend::buildFunctions before this
// lane ever runs, via its existing getOrCreateTensor / getExternalTensor)
// are backed by NDArray memory and re-imported per execution.
// Hard vendor-library ABI ceiling: arm_compute::Dimensions::_id has fixed size
// arm_compute::MAX_DIMS (6). When an admitted row's intermediate stage (e.g.
// upsampling3d_bp's 8D reshape) exceeds MAX_DIMS, throw this typed limit so
// probeEmission answers with RouteVerdict::libraryLimit("ACL_MAX_DIMS", ...)
// instead of reclassifying a vendor ABI limit as an EMISSION_DEFECT (mirroring
// OneDnnGraphKernelExprLane's OneDnnNarrowFloatCopyLimit).
struct AclTensorRankLimit : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Hard vendor-library tuple limit: ACL v25.04's CpuCastKernel::validate rejects
// unsupported (src, dst) pairs (notably every BFLOAT16 cast: CpuCastKernel.cpp
// has no BFLOAT16 cases despite stale header doc comments), whereas configure()
// does not call validate() in Release builds. Answering with
// RouteVerdict::libraryLimit("ACL_CAST_TUPLE", ...) prevents admitting casts
// that throw in CpuCastKernel::run_op.
struct AclCastTupleLimit : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string aclFormatRankLimit(const char* where, const std::vector<LongType>& shape) {
  std::string msg = std::string(where) + ": tensor rank " + std::to_string(shape.size()) +
                    " exceeds arm_compute::MAX_DIMS (" + std::to_string(arm_compute::MAX_DIMS) + ") for shape [";
  for (size_t d = 0; d < shape.size(); ++d) {
    if (d > 0) msg += ", ";
    msg += std::to_string(shape[d]);
  }
  msg += "]";
  return msg;
}

std::shared_ptr<arm_compute::Tensor> aclFreshTensor(arm_compute::DataType type, const std::vector<LongType>& shape) {
  if (type == arm_compute::DataType::UNKNOWN) {
    THROW_EXCEPTION("aclFreshTensor: cannot allocate arm_compute::Tensor with UNKNOWN DataType");
  }
  if (shape.size() > arm_compute::MAX_DIMS) {
    throw AclTensorRankLimit(aclFormatRankLimit("aclFreshTensor", shape));
  }
  for (LongType extent : shape) {
    if (extent < 0) {
      THROW_EXCEPTION(("aclFreshTensor: negative tensor extent " + std::to_string(extent)).c_str());
    }
  }
  auto tensor = std::make_shared<arm_compute::Tensor>();
  arm_compute::TensorInfo info(toArmShape(shape), 1, type);
  tensor->allocator()->init(info);
  tensor->allocator()->allocate();
  return tensor;
}

// Appends one configured function (and the tensors it reads/writes, keeping
// them alive via shared_ptr) to the context's sink, the same way
// AclGraphBackend::buildFunctions appends each hand-written FunctionEntry to
// its own result->functions today.
bool appendFunction(const AclKernelExprContext& ctx, std::unique_ptr<arm_compute::IFunction> fn,
                     std::vector<std::shared_ptr<arm_compute::Tensor>> tensors) {
  if (!ctx.valid()) return false;
  AclKernelExprFunction entry;
  entry.function = std::move(fn);
  entry.tensors = std::move(tensors);
  ctx.sink->push_back(std::move(entry));
  return true;
}

// A runtime-state operand (a central indexed operand appended after the slot's tensor inputs) is plain host
// memory, never an operand of an ACL compute kernel, so it needs only ACL's STORAGE fact: the one shared storage
// table (kernelspec/AclElements.h), with none of this lane's compute admission applied.
arm_compute::DataType aclRuntimeOperandArmType(DataType type) { return kernelspec::aclStorageElements()(type); }

// ── the lane's value and model-building helpers (RESHAPE / PERMUTE) ────────

struct AclValue {
  std::shared_ptr<arm_compute::Tensor> tensor;
  // The carrier the tensor is typed with.
  arm_compute::DataType armType = arm_compute::DataType::UNKNOWN;
  // The type the value holds as the typed plan reads it (ADR-0161; AclExprLane::exprValueType answers it): the
  // type the carrier holds in this lane's domain (aclCarrierHolds), or the type a statement or a kernel
  // argument records over the carrier -- INT64 for a position, which the compute carrier holds exactly. It is
  // the logical type wherever that differs from the carrier's.
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
  bool valid = false;

  AclValue() = default;
  AclValue(std::shared_ptr<arm_compute::Tensor> t, arm_compute::DataType carrier, std::vector<LongType> s)
      : tensor(std::move(t)), armType(carrier), type(aclCarrierHolds(carrier)), shape(std::move(s)), valid(true) {}
  // A value whose logical type the caller knows independently of its carrier: a kernel argument (the type of
  // the operand it binds).
  AclValue(std::shared_ptr<arm_compute::Tensor> t, arm_compute::DataType carrier, std::vector<LongType> s,
           DataType held)
      : tensor(std::move(t)), armType(carrier), type(held), shape(std::move(s)), valid(true) {}
};

// A constant FILL: `shape`'s element count of `value`, host-filled once at
// build time. Adds no function to ctx.sink -- a pure constant is never
// re-imported per execution (it is not registered in AclFunctionGroup's
// slotToTensor / extToTensor), so it must stay correct forever from the one
// fill, the same way NNAPI's addConstantFill sets an operand's value once
// via ANeuralNetworksModel_setOperandValue.
bool aclConstantFill(const AclKernelExprContext& ctx, arm_compute::DataType type, const std::vector<LongType>& shape,
                     double value, AclValue* out) {
  if (!ctx.valid()) return false;
  if (type != arm_compute::DataType::F32 && type != arm_compute::DataType::S32 &&
      type != arm_compute::DataType::U8)
    return false;
  auto tensor = aclFreshTensor(type, shape);
  LongType count = 1;
  for (LongType d : shape) count *= d;
  // Rank zero has one element; a zero extent has none. It must not write
  // a synthetic scalar into an empty allocation.
  if (count == 0) {
    *out = AclValue(tensor, type, shape);
    return true;
  }
  if (type == arm_compute::DataType::F32) {
    float* buf = reinterpret_cast<float*>(tensor->buffer());
    std::fill(buf, buf + count, static_cast<float>(value));
  } else if (type == arm_compute::DataType::S32) {
    int32_t* buf = reinterpret_cast<int32_t*>(tensor->buffer());
    std::fill(buf, buf + count, static_cast<int32_t>(value));
  } else {
    // U8 is never a generic 8-bit integer in this lane (dataTypeToArmCode
    // only ever produces it for DataType::BOOL), so the fill is libnd4j's own
    // static_cast<bool>(value) -- needed only to rebuild a raw BOOL
    // predicate's truthy() constant in its own type (kexprTruthCompare); every
    // other caller of this helper passes F32/S32.
    uint8_t* buf = reinterpret_cast<uint8_t*>(tensor->buffer());
    std::fill(buf, buf + count, static_cast<uint8_t>(value != 0.0 ? 1 : 0));
  }
  *out = AclValue(tensor, type, shape);
  return true;
}

// A FLOAT32 constant FILL from its bit pattern (ConversionLane::bitsConstant of
// a float type, ConversionCompositions.h): the 32-bit words are stored as
// they are, never converted from a value, so a NaN keeps exactly the bits the
// caller pins (composeFloatWiden's canonical NaN, ADR-0154). aclConstantFill's
// float path goes through static_cast<float>(double) and promises no NaN bits.
bool aclFloat32BitsFill(const AclKernelExprContext& ctx, const std::vector<LongType>& shape, uint32_t word,
                        AclValue* out) {
  if (!ctx.valid()) return false;
  auto tensor = aclFreshTensor(arm_compute::DataType::F32, shape);
  LongType count = 1;
  for (LongType d : shape) count *= d;
  if (count > 0) {
    uint32_t* buf = reinterpret_cast<uint32_t*>(tensor->buffer());
    std::fill(buf, buf + count, word);
  }
  *out = AclValue(tensor, arm_compute::DataType::F32, shape);
  return true;
}

// A literal the walk or template resolved (ExprLiteral): already the
// central rule's bit pattern (literal.bits -- ReduceContract.h
// integralConstantBits; a reduction's -inf/+inf identity sentinel is the
// type's own min/max, so this never reaches aclConstantFill's own
// static_cast<int32_t>/<uint8_t> on an infinite double, undefined behavior).
// This lane's own carrier is always `lane.computeType` -- never a separate
// position-carrier register: a position (IOTA, OUTPUT_COORD, REDUCE_POSITION) rests on the compute
// carrier as an exact S32 / F32 integer value (tokenIota, kexprOutputCoord, kexprReduceOrdinal), and
// there is no 64-bit carrier ACL has no primitive for, so
// literal.type always agrees with it here. Round-tripping the already-resolved 8/32-bit integer value
// through double is exact (every value either width represents fits a
// double's mantissa exactly), so aclConstantFill's own cast of it back to
// int32_t/uint8_t reproduces the same bits unchanged. A float literal passes
// `literal.value` through unchanged, exactly as before.
bool aclLiteralFill(const AclKernelExprContext& ctx, arm_compute::DataType type, const std::vector<LongType>& shape,
                     const kernelspec::ExprLiteral& literal, AclValue* out) {
  if (!literal.integral) return aclConstantFill(ctx, type, shape, literal.value, out);
  if (type == arm_compute::DataType::U8) return aclConstantFill(ctx, type, shape, literal.bits != 0 ? 1.0 : 0.0, out);
  // A literal resolved at a 64-bit type (the position carrier's INT64, literal.type) is the exact integer of its bits.
  // It rests on the S32 / F32 carrier only where that carrier holds it exactly and is refused otherwise -- never cut to
  // its low word. A narrower literal.type's bits are that width's own pattern, which the S32 carrier holds exactly.
  double resolved = static_cast<double>(static_cast<int32_t>(literal.bits));
  if (kernelspec::elementTypeInfo(literal.type).valueBits == 64) {
    const int64_t value = static_cast<int64_t>(literal.bits);
    const bool s32 = type == arm_compute::DataType::S32;
    const int64_t greatest = s32 ? std::numeric_limits<int32_t>::max() : (int64_t{1} << 24);
    const int64_t least = s32 ? std::numeric_limits<int32_t>::min() : -(int64_t{1} << 24);
    if (value < least || value > greatest)
      THROW_EXCEPTION((std::string("AclExprLane: the 64-bit literal ") + std::to_string(value) +
                       " does not fit this lane's " + (s32 ? "S32" : "F32") + " carrier exactly")
                          .c_str());
    resolved = static_cast<double>(value);
  }
  return aclConstantFill(ctx, type, shape, resolved, out);
}

// U8 represents predicates, not numeric bytes. ACL25.04 comparisons produce
// 0xff for true (elementwise_binary/generic/neon/impl.h). Canonicalize that
// representation through SELECT before exposing BOOL storage or widening it.
// Numeric->BOOL uses the vendor's nonzero comparison, not a truncating cast.
bool aclCastConvert(const AclKernelExprContext& ctx, const AclValue& src, arm_compute::DataType targetArmType,
                    const std::vector<LongType>& shape, AclValue* out) {
  if (!ctx.valid() || !src.valid || !src.tensor) return false;
  if (src.armType == arm_compute::DataType::U8 || targetArmType == arm_compute::DataType::U8) {
    AclValue predicate = src;
    if (src.armType != arm_compute::DataType::U8) {
      // Narrow-float storage types (F16 / BFLOAT16) are widened to F32 first:
      // aclConstantFill only fills compute carriers (F32/S32/U8) and
      // NEElementwiseComparison has no BFLOAT16 kernel, whereas x != 0.0 is
      // bit-identical after exact widening to F32.
      AclValue numeric = src;
      if (src.armType == arm_compute::DataType::F16 || src.armType == arm_compute::DataType::BFLOAT16) {
        if (!aclCastConvert(ctx, src, arm_compute::DataType::F32, shape, &numeric)) return false;
      }
      AclValue zero;
      if (!aclConstantFill(ctx, numeric.armType, shape, 0.0, &zero)) return false;
      auto mask = aclFreshTensor(arm_compute::DataType::U8, shape);
      auto comparison = std::make_unique<arm_compute::NEElementwiseComparison>();
      comparison->configure(numeric.tensor.get(), zero.tensor.get(), mask.get(),
                            arm_compute::ComparisonOperation::NotEqual);
      if (!appendFunction(ctx, std::move(comparison), {numeric.tensor, zero.tensor, mask})) return false;
      predicate = AclValue(mask, arm_compute::DataType::U8, shape);
    }
    // Same for BOOL -> F16 / BFLOAT16 (e.g. to_float16 / to_bfloat16 at BOOL):
    // materialize {0.0f, 1.0f} in F32 through NESelect, then narrow F32 -> target
    // through NECast::validate (exact for 0.0 and 1.0, and throws AclCastTupleLimit
    // cleanly if ACL rejects a cast tuple such as F32 -> BFLOAT16).
    const bool narrowFloatTarget =
        targetArmType == arm_compute::DataType::F16 || targetArmType == arm_compute::DataType::BFLOAT16;
    const arm_compute::DataType selectType = narrowFloatTarget ? arm_compute::DataType::F32 : targetArmType;
    AclValue one, zero;
    if (!aclConstantFill(ctx, selectType, shape, 1.0, &one) ||
        !aclConstantFill(ctx, selectType, shape, 0.0, &zero)) return false;
    auto dst = aclFreshTensor(selectType, shape);
    auto selection = std::make_unique<arm_compute::NESelect>();
    selection->configure(predicate.tensor.get(), one.tensor.get(), zero.tensor.get(), dst.get());
    if (!appendFunction(ctx, std::move(selection), {predicate.tensor, one.tensor, zero.tensor, dst})) return false;
    AclValue selected(dst, selectType, shape);
    if (narrowFloatTarget) {
      return aclCastConvert(ctx, selected, targetArmType, shape, out);
    }
    *out = selected;
    return true;
  }
  if (targetArmType == src.armType) {
    *out = src;
    return true;
  }
  auto dst = aclFreshTensor(targetArmType, shape);
  // NECast.h's own data-type table has no row with BFLOAT16 as the SOURCE at
  // all (only `F32 -> BFLOAT16`, a narrow), so a BFLOAT16 widen must go
  // through arm_compute::NEDepthConvertLayer instead -- a distinct vendor
  // function ("Basic function to run cpu::kernels::CpuCastKernel",
  // NEDepthConvertLayer.h) whose own table documents `BFLOAT16 -> F32`
  // directly. The reverse leg (F32 -> BFLOAT16, a pure narrow) stays on
  // NECast, which already has that row; routing both legs through the same
  // function is not required, only that each leg's own vendor table actually
  // contains it. BFLOAT16 -> F32 is an exact bit-widen (bf16 is the top 16
  // bits of f32), so ConvertPolicy is inert here -- WRAP for parity with
  // every other aclCastConvert call.
  if (src.armType == arm_compute::DataType::BFLOAT16) {
    const auto status = arm_compute::NEDepthConvertLayer::validate(src.tensor->info(), dst->info(),
                                                                   arm_compute::ConvertPolicy::WRAP);
    if (!status) {
      throw AclCastTupleLimit("ACL25.04 NEDepthConvertLayer rejected cast tuple: " + status.error_description());
    }
    auto fn = std::make_unique<arm_compute::NEDepthConvertLayer>();
    fn->configure(src.tensor.get(), dst.get(), arm_compute::ConvertPolicy::WRAP);
    if (!appendFunction(ctx, std::move(fn), {src.tensor, dst})) return false;
    *out = AclValue(dst, targetArmType, shape);
    return true;
  }
  const auto status =
      arm_compute::NECast::validate(src.tensor->info(), dst->info(), arm_compute::ConvertPolicy::WRAP);
  if (!status) {
    throw AclCastTupleLimit("ACL25.04 NECast rejected cast tuple: " + status.error_description());
  }
  auto fn = std::make_unique<arm_compute::NECast>();
  fn->configure(src.tensor.get(), dst.get(), arm_compute::ConvertPolicy::WRAP);
  if (!appendFunction(ctx, std::move(fn), {src.tensor, dst})) return false;
  *out = AclValue(dst, targetArmType, shape);
  return true;
}

// ConversionCompositions.h's ConversionLane over this lane's own F32/S32
// primitives (ADR-0141 single-source audit): kexprStorageRound and
// tokenNarrow used to call aclCastConvert directly for a FLOAT32 -> INT32
// narrow too, which binds arm_compute::NECast's ConvertPolicy::WRAP --
// non-saturating, so an out-of-range or NaN source wraps its bit pattern
// instead of clamping the way types/saturating_cast.h (conversionRuleOf's
// SATURATING_FLOAT_TO_INT rule) requires. composeSaturatingFloatToInt never
// calls convert() on such a value: it clamps into [lower, clampHigh] in the
// float domain first, with this lane's own comparison/select statements
// (NEElementwiseComparison / NESelect, both already verified bit-for-bit
// exact for this lane above), so NECast only ever converts an
// already-in-range value -- exactly where WRAP and SATURATE agree, since the
// two policies differ only for an out-of-range magnitude. No bitcast is
// needed (composeSaturatingFloatToInt never calls it), so this adapter does
// not conflict with this lane's own BITCAST reject (AclLaneMetadata.h).
struct AclConversionLane {
  using Value = AclValue;
  const AclKernelExprContext& ctx;
  const std::vector<LongType>& shape;
  bool failed = false;

  Value constant(double value, DataType type) {
    AclValue out;
    if (!aclConstantFill(ctx, dataTypeToArmCode(type), shape, value, &out)) failed = true;
    return out;
  }
  // INT32: a 32-bit saturating target's exact max bit pattern
  // (composeSaturatingFloatToInt's patchMax step), a plain typed fill of the
  // raw (two's-complement) value. FLOAT32: composeFloatWiden's canonical NaN,
  // its 32 bits stored as they are (aclFloat32BitsFill).
  Value bitsConstant(uint64_t bits, DataType type) {
    const arm_compute::DataType armType = dataTypeToArmCode(type);
    if (armType == arm_compute::DataType::F32) {
      AclValue out;
      if (!aclFloat32BitsFill(ctx, shape, static_cast<uint32_t>(bits), &out)) failed = true;
      return out;
    }
    if (armType != arm_compute::DataType::S32)
      THROW_EXCEPTION("AclConversionLane: bitsConstant has no typed constant for this DataType");
    AclValue out;
    if (!aclConstantFill(ctx, arm_compute::DataType::S32, shape, static_cast<double>(static_cast<int32_t>(bits)),
                         &out))
      failed = true;
    return out;
  }
  Value convert(const Value& x, DataType, DataType to) {
    if (failed || !x.valid || !x.tensor) {
      failed = true;
      return {};
    }
    AclValue out;
    if (!aclCastConvert(ctx, x, dataTypeToArmCode(to), shape, &out)) failed = true;
    return out;
  }
  Value bitcast(const Value&, DataType, DataType) {
    THROW_EXCEPTION("AclConversionLane: bitcast is not needed by any composition this lane uses");
    return {};
  }
  Value unary(ExprOp, const Value&, DataType) {
    THROW_EXCEPTION("AclConversionLane: unary is not needed by any composition this lane uses");
    return {};
  }
  Value binary(ExprOp, const Value&, const Value&, DataType) {
    THROW_EXCEPTION("AclConversionLane: binary is not needed by any composition this lane uses");
    return {};
  }
  // Canonicalized to 0/1 bytes exactly as kexprCompare does below: NESelect's
  // predicate operand gets the same representation every other comparison in
  // this file already produces, not ACL's raw 0xff truth byte.
  Value compare(ExprOp op, const Value& a, const Value& b, DataType) {
    if (failed || !a.valid || !a.tensor || !b.valid || !b.tensor) {
      failed = true;
      return {};
    }
    arm_compute::ComparisonOperation armOp;
    switch (op) {
      case ExprOp::CMP_LT: armOp = arm_compute::ComparisonOperation::Less; break;
      case ExprOp::CMP_LE: armOp = arm_compute::ComparisonOperation::LessEqual; break;
      case ExprOp::CMP_GT: armOp = arm_compute::ComparisonOperation::Greater; break;
      case ExprOp::CMP_GE: armOp = arm_compute::ComparisonOperation::GreaterEqual; break;
      case ExprOp::CMP_EQ: armOp = arm_compute::ComparisonOperation::Equal; break;
      case ExprOp::CMP_NE: armOp = arm_compute::ComparisonOperation::NotEqual; break;
      default:
        THROW_EXCEPTION("AclConversionLane: compare op not needed by any composition this lane uses");
        return {};
    }
    auto dst = aclFreshTensor(arm_compute::DataType::U8, shape);
    auto fn = std::make_unique<arm_compute::NEElementwiseComparison>();
    fn->configure(a.tensor.get(), b.tensor.get(), dst.get(), armOp);
    if (!appendFunction(ctx, std::move(fn), {a.tensor, b.tensor, dst})) {
      failed = true;
      return {};
    }
    AclValue canonical;
    if (!aclCastConvert(ctx, AclValue(dst, arm_compute::DataType::U8, shape), arm_compute::DataType::U8, shape,
                        &canonical))
      failed = true;
    return canonical;
  }
  Value select(const Value& p, const Value& a, const Value& b, DataType) {
    if (failed || !p.valid || !p.tensor || !a.valid || !a.tensor || !b.valid || !b.tensor) {
      failed = true;
      return {};
    }
    auto dst = aclFreshTensor(a.armType, shape);
    auto fn = std::make_unique<arm_compute::NESelect>();
    fn->configure(p.tensor.get(), a.tensor.get(), b.tensor.get(), dst.get());
    if (!appendFunction(ctx, std::move(fn), {p.tensor, a.tensor, b.tensor, dst})) {
      failed = true;
      return {};
    }
    return AclValue(dst, a.armType, shape);
  }
  Value logical(ExprOp, const Value&, const Value&) {
    THROW_EXCEPTION("AclConversionLane: logical is not needed by any composition this lane uses");
    return {};
  }
};

// The saturating FLOAT32 -> INT32 rule (types/saturating_cast.h) is
// composeSaturatingFloatToInt (ConversionCompositions.h) over
// AclConversionLane above, replacing a direct aclCastConvert(..., S32, ...)
// call for this one (from, to) pair; every other NARROW/STORAGE_ROUND pair
// this lane reaches (identity, INT32 -> FLOAT32, the BOOL predicate
// canonicalization) stays on the plain aclCastConvert path, unaffected.
bool aclSaturatingFloatToInt(const AclKernelExprContext& ctx, const AclValue& src,
                             const std::vector<LongType>& shape, AclValue* out) {
  AclConversionLane lane{ctx, shape};
  *out = kernelspec::composeSaturatingFloatToInt(lane, src, DataType::FLOAT32, DataType::INT32);
  return !lane.failed;
}

// FLOAT_WIDEN (HALF / BFLOAT16 -> FLOAT32) is composeFloatWiden
// (ConversionCompositions.h) over AclConversionLane: NECast's own widening
// keeps a HALF NaN's payload, and every HALF NaN widens to the one canonical
// NaN (ADR-0154). BFLOAT16 widens exactly, its payload kept.
bool aclFloatWiden(const AclKernelExprContext& ctx, const AclValue& src, DataType from, DataType to,
                   const std::vector<LongType>& shape, AclValue* out) {
  AclConversionLane lane{ctx, shape};
  *out = kernelspec::composeFloatWiden(lane, src, from, to);
  return !lane.failed;
}

bool aclReshapeTo(const AclKernelExprContext& ctx, const AclValue& src, const std::vector<LongType>& newShape,
                  AclValue* out) {
  if (!src.valid || !src.tensor) return false;
  if (src.shape == newShape) {
    *out = src;
    return true;
  }
  auto dst = aclFreshTensor(src.armType, newShape);
  auto fn = std::make_unique<arm_compute::NEReshapeLayer>();
  fn->configure(src.tensor.get(), dst.get());
  if (!appendFunction(ctx, std::move(fn), {src.tensor, dst})) return false;
  *out = AclValue(dst, src.armType, newShape);
  return true;
}

bool aclBroadcastTo(const AclKernelExprContext& ctx, const AclValue& input, const std::vector<LongType>& target,
                    AclValue* out) {
  if (!input.valid || !input.tensor) return false;
  AclValue src = input;
  if (src.shape == target) {
    *out = src;
    return true;
  }
  if (src.shape.size() > target.size()) return false;
  if (src.shape.size() < target.size()) {
    std::vector<LongType> expanded(target.size() - src.shape.size(), 1);
    expanded.insert(expanded.end(), src.shape.begin(), src.shape.end());
    AclValue reshaped;
    if (!aclReshapeTo(ctx, src, expanded, &reshaped)) return false;
    src = std::move(reshaped);
  }
  std::vector<LongType> multiples(target.size());
  bool identity = true;
  for (size_t i = 0; i < target.size(); ++i) {
    if (src.shape[i] == target[i]) {
      multiples[i] = 1;
      continue;
    }
    if (src.shape[i] != 1) return false;
    multiples[i] = target[i];
    identity = false;
  }
  if (identity) {
    *out = src;
    return true;
  }
  std::vector<uint32_t> armMultiples;
  armMultiples.reserve(multiples.size());
  for (auto it = multiples.rbegin(); it != multiples.rend(); ++it) armMultiples.push_back(static_cast<uint32_t>(*it));
  auto dst = aclFreshTensor(src.armType, target);
  auto fn = std::make_unique<arm_compute::NETile>();
  fn->configure(src.tensor.get(), dst.get(), arm_compute::Multiples(armMultiples));
  if (!appendFunction(ctx, std::move(fn), {src.tensor, dst})) return false;
  *out = AclValue(dst, src.armType, target, src.type);
  return true;
}

bool aclPermute(const AclKernelExprContext& ctx, const AclValue& src, const arm_compute::PermutationVector& perm,
                const std::vector<LongType>& newShape, AclValue* out) {
  auto dst = aclFreshTensor(src.armType, newShape);
  auto fn = std::make_unique<arm_compute::NEPermute>();
  fn->configure(src.tensor.get(), dst.get(), perm);
  if (!appendFunction(ctx, std::move(fn), {src.tensor, dst})) return false;
  *out = AclValue(dst, src.armType, newShape);
  return true;
}

// Reverses every axis: PERMUTE's 'f' order (the expanded READ's column-major half),
// mirroring NnapiKernelExprLane's nnapiTransposeReverse. Reversing an ND4J
// shape and reversing its already-reversed ACL-space TensorShape commute, so
// the same reversal permutation (armPerm[i] = rank - 1 - i, derived from
// transpose.cpp's general formula for this specific case) is correct
// regardless of which space it is read in.
bool aclTransposeReverse(const AclKernelExprContext& ctx, const AclValue& src, AclValue* out) {
  if (!src.valid || !src.tensor) return false;
  const int rank = static_cast<int>(src.shape.size());
  if (rank > static_cast<int>(arm_compute::MAX_DIMS)) {
    throw AclTensorRankLimit(aclFormatRankLimit("aclTransposeReverse", src.shape));
  }
  arm_compute::PermutationVector perm;
  for (int i = 0; i < rank; ++i) perm.set(static_cast<size_t>(i), static_cast<unsigned int>(rank - 1 - i));
  const std::vector<LongType> newShape(src.shape.rbegin(), src.shape.rend());
  return aclPermute(ctx, src, perm, newShape, out);
}

// Swaps the last two ND4J axes: CONTRACT's transposeA / transposeB. Applying
// transpose.cpp's general reversed-axis formula to this specific permutation
// collapses to swapping ACL-space axis 0 and axis 1 and leaving every other
// axis as identity, regardless of rank -- so this needs no general reversal,
// only a 2-entry swap in ACL's own axis numbering.
bool aclSwapLastTwo(const AclKernelExprContext& ctx, const AclValue& src, AclValue* out) {
  if (!src.valid || !src.tensor) return false;
  const int rank = static_cast<int>(src.shape.size());
  if (rank < 2) return false;
  if (rank > static_cast<int>(arm_compute::MAX_DIMS)) {
    throw AclTensorRankLimit(aclFormatRankLimit("aclSwapLastTwo", src.shape));
  }
  arm_compute::PermutationVector perm;
  perm.set(0, 1);
  perm.set(1, 0);
  for (int i = 2; i < rank; ++i) perm.set(static_cast<size_t>(i), static_cast<unsigned int>(i));
  std::vector<LongType> newShape = src.shape;
  std::swap(newShape[static_cast<size_t>(rank - 2)], newShape[static_cast<size_t>(rank - 1)]);
  return aclPermute(ctx, src, perm, newShape, out);
}

// ── the lane (KernelExprEmitter.h / KernelTemplates.h's Lane contract) ──────

struct AclExprLane {
  static constexpr bool wholeSpace = true;
  using Value = AclValue;
  // Host schedule indices address whole-tensor scratch slots, never scalar
  // tensor values. Tensor reads/stores below accept only whole operands.
  using Index = LongType;

  AclKernelExprContext ctx;
  std::vector<LongType> shape;       // the active expression's whole-space shape
  std::vector<LongType> stageShape;  // the stage's own output shape (for INPUT_GATHER / OUTPUT_COORD / OUTPUT_EXTENT)
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): bound by KernelTemplates.h's
  // emittedPass for the duration of one REDUCE pass's own .map() call -- the pass's pre-reduction
  // shape and which of its axes are reduced (RowDispatch.cpp's admitGeometry already proves them
  // ascending and distinct). kexprReduceOrdinal below reads these three instead of `shape` above,
  // since a pass's own presented shape need not match the stage's final output shape.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // KernelTemplates.h's foldStep also instantiates over this lane (ConvolutionGemmTemplates.h's
  // GEMM-scheduled CONVOLUTION rows reduce their accumulation through emitStreamedContract, which
  // reaches foldStep the same way a per-element EXPAND lane does) even though this lane's own
  // REDUCE_POSITION rows never take that path (indexreduce's ReducePass always EMITs whole here,
  // never GEMM-schedules): needed only so foldStep<AclExprLane> type-checks, never populated.
  std::optional<Value> reduceFoldPosition;

  // kernelspec::TensorizedCarriedRegion<AclExprLane> provider primitives (TensorizedCarriedRegion.h):
  // the row-major offset fold ExprOp::INPUT_GATHER needs is KernelSpec's own linearOffsets, built once
  // centrally instead of copied into this lane. This lane supplies only the flatten+NEGather primitive
  // (tensorizedGather, including the ACL25.04 INT32-addressability validate() it already ran) and plain
  // S32 index arithmetic (NEArithmeticAddition/NEPixelWiseMultiplication) -- the runtime coordinate
  // domain this lane's own aclCastConvert already produced, never `computeType` (which may be F32).
  // Defined out-of-line below, after aclAddressableElements.
  void tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const;
  void tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const;
  std::vector<LongType> tensorizedIndexShape(const Value& index) const;
  Value tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value);
  Value tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape);
  Value tensorizedIndexAdd(const Value& left, const Value& right);
  Value tensorizedIndexScale(const Value& value, LongType scale);
  Value tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type);
  Value tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                         const Value& offsets, const std::vector<LongType>& iterationShape, LongType sourceElements,
                         LongType iterationElements);

  arm_compute::DataType computeType = arm_compute::DataType::F32;
  arm_compute::DataType storageType = arm_compute::DataType::F32;  // STORAGE_ROUND's target
  // The bound compute type as the central program names it (the type every mapped statement computes in,
  // reported to the central legality as accumulatorType()).
  DataType compute = DataType::FLOAT32;
  DataType accumulatorType() const { return compute; }
  bool integral = false;
  bool failed = false;  // a true ACL tensor/function build failed; see emit*'s callers

  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<Value> inputs;
  std::vector<Value> arguments;  // immutable kernel arguments; stream rebinding cannot overwrite them
  std::vector<Value> streams;  // the slot's raw tensor inputs, bound by READ's stream index
  // The body graph bound at emission. A raw predicate's AclValue already
  // keeps its own armType apart from a widened operand's (MapTemplates.h
  // skips WIDEN for it, KernelExprMapInput::rawTruthiness, so every other
  // operand -- including every CONST_F/SCALAR_PARAM/FILL -- always holds
  // `computeType`); kexprTruth below is that raw operand's one permitted
  // consumer (KernelSpec.cpp's validateSignature) and reads its armType
  // directly off the AclValue, so this field is no longer read for that
  // purpose. Kept for parity with NvrtcKernelExprLane.h's `graph` field.
  mutable const kernelspec::ExprGraph* graph = nullptr;
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* body) const {
    const auto* previous = graph;
    graph = body;
    return previous;
  }

  std::vector<Value> kernelOutputs;
  // The compute/storage admissibility decision itself (which dtypes ACL
  // computes or stores at all) is AclMetadataLane::bindTypes's (ADR-0141
  // addendum, kernelspec/AclLaneMetadata.h) -- the SDK-free, always-sealed
  // source of that fact -- not re-derived here. This lane delegates to it
  // first and then adds only what is genuinely its own: the SDK-typed
  // arm_compute::DataType codes, the same CpuExprLane::bindTypes ->
  // CpuLaneTypeMetadata::bindTypes split (CpuKernelExprLane.cpp) uses.
  // dataTypeToArmCode's UNKNOWN is still re-checked here (rather than
  // trusted blindly) as defense-in-depth against the metadata predicate and
  // the real kernelspec::aclStorageElements() vendor-code table drifting
  // apart in the future.
  std::string bindTypes(const kernelspec::LaneTypes& types) {
    AclMetadataLane metadata;
    const std::string reason = metadata.bindTypes(types);
    if (!reason.empty()) return reason;
    computeType = dataTypeToArmCode(types.compute);
    storageType = dataTypeToArmCode(types.storage);
    if (computeType == arm_compute::DataType::UNKNOWN || storageType == arm_compute::DataType::UNKNOWN)
      return "ACL has no exact compute/storage representation for this dispatch";
    integral = metadata.integral;
    compute = metadata.compute;
    scalars = metadata.scalars;
    return {};
  }
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>&) {
    if (!ctx.valid()) return "ACL function sink is not bound";
    // A staged program's scratch is the dispatch's own value table
    // (WholeSpaceScratchTable, RowDispatch.h): DispatchIO holds each ordinal
    // as a Value and this lane binds nothing for it, matching OpenVinoKernelExprLane.
    // A central multi-output program may emit one stage per output. Keep
    // earlier stages' results until the complete dispatch is published.
    if (kernel.outputs.size() > kernelOutputs.size()) kernelOutputs.resize(kernel.outputs.size());
    stageShape = kernelspec::stageOutputShape(kernel, stage);
    shape = stageShape;
    failed = false;
    return {};
  }
  void endKernel() {}
  void bindSlot(const kernelspec::DispatchKernel&) {}
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands);
  Value loadTensor(int input, const std::vector<Index>& coords) {
    if (!coords.empty()) THROW_EXCEPTION("ACL whole-tensor lane cannot load a scalar coordinate");
    return arguments.at(static_cast<size_t>(input));
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    if (!coords.empty()) THROW_EXCEPTION("ACL whole-tensor lane cannot store a scalar coordinate");
    if (failed || !value.valid) THROW_EXCEPTION("ACL dispatch produced an invalid tensor");
    kernelOutputs.at(static_cast<size_t>(output)) = value;
  }
  void bindStream(int stream, std::function<Value(Index, char)> load) {
    if (stream < 0) THROW_EXCEPTION("ACL stream binding has a negative ordinal");
    if (static_cast<size_t>(stream) >= streams.size()) streams.resize(static_cast<size_t>(stream) + 1);
    // A whole-space loader ignores the position; it reads the immutable argument.
    streams[static_cast<size_t>(stream)] = load(0, 'c');
  }

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  int integerWidth() const { return integral ? (computeType == arm_compute::DataType::U8 ? 8 : 32) : 0; }
  // The walk's lane contract (KernelExprEmitter.h): bindTypes above binds
  // `compute` to metadata.compute, itself types.compute verbatim, so
  // accumulatorType() above and boundCompute() here answer the same field.
  DataType boundCompute() const { return compute; }
  // The lane concept the walk's cross-check reads after every node (KernelExprEmitter.h, LaneHeldValueTypes):
  // the type `value` holds as the typed plan reads it. A value records it (AclValue::type), so the answer is the
  // logical type -- BOOL for a truth value held in U8's byte, INT64 for a position the compute carrier holds --
  // never the carrier's own; UNKNOWN for an empty value.
  DataType exprValueType(const Value& value) const { return value.valid ? value.type : DataType::UNKNOWN; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  void bind(const kernelspec::ExprGraph& body, std::vector<Value> values) {
    graph = &body;
    inputTotal = static_cast<int>(values.size());
    // Gather and output-coordinate expressions (e.g. shiftedMapReadGraph for
    // geglu/swiglu/reglu lastAxisHalves, or INPUT_GATHER over a wider source
    // table) iterate over the stage's output space (`stageShape`), while
    // `values` carry the raw gather sources whose shapes differ from
    // `stageShape` (e.g. [2, 4] source vs [2, 2] map space). Likewise, a shifted
    // MAP body (describeLastAxisHalves) passes the unreferenced raw input at
    // ordinal 0 alongside the two shifted halves at ordinals 1..2; only the
    // `values` actually referenced by ExprOp::INPUT nodes participate in the
    // expression's broadcast shape.
    bool usesOutputSpace = false;
    std::vector<bool> referenced(values.size(), false);
    bool anyReferenced = false;
    for (const auto& node : body.nodes()) {
      if (node.op == ExprOp::INPUT_GATHER || node.op == ExprOp::OUTPUT_COORD ||
          node.op == ExprOp::OUTPUT_EXTENT) {
        usesOutputSpace = true;
        break;
      }
      if (node.op == ExprOp::INPUT && node.index >= 0 && static_cast<size_t>(node.index) < values.size()) {
        referenced[static_cast<size_t>(node.index)] = true;
        anyReferenced = true;
      }
    }
    if (usesOutputSpace || !anyReferenced) {
      shape = stageShape;
    } else {
      size_t rank = 0;
      for (size_t i = 0; i < values.size(); ++i)
        if (referenced[i]) rank = std::max(rank, values[i].shape.size());
      shape.assign(rank, 1);
      for (size_t i = 0; i < values.size(); ++i) {
        if (!referenced[i]) continue;
        const auto& value = values[i];
        const size_t leading = rank - value.shape.size();
        for (size_t d = 0; d < value.shape.size(); ++d) {
          auto& extent = shape[leading + d];
          if (extent == 1) extent = value.shape[d];
          else if (value.shape[d] != 1 && value.shape[d] != extent)
            THROW_EXCEPTION("ACL expression operands have incompatible broadcast extents");
        }
      }
    }
    inputs = std::move(values);
  }

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatch -- the
  // SAME generic entry emitAclKernelExprSlot itself calls below, never a
  // parallel hand-written imitation of it -- for one already-admitted row,
  // against a throwaway AclKernelExprContext whose sink is a disposable
  // std::vector<AclKernelExprFunction> every statement below configures
  // into exactly as it would a real island's (appendFunction only calls
  // arm_compute::IFunction::configure, never run() -- see appendFunction's
  // own doc comment above), discarded without ever reaching a device. ACL
  // validates at configure() time (e.g. NEQuantizationLayer::validate), so a
  // rejection here is a rejection the real build would also hit. Defined out
  // of line, right after emitAclKernelExprSlot; this declaration is the only
  // probe-specific code in this struct.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<AclExprLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);
};

using AclExprArgs = kernelspec::ExprStatementArgs<AclExprLane::Value>;

// The typed-plan cross-check (KernelExprEmitter.h's requireHeldValueType) judges this lane's value of every node
// against the plan's held type, and a lane without exprValueType is neither checked nor asked: the cross-check
// being live for this lane is a build-time fact.
static_assert(kernelspec::detail::LaneHeldValueTypes<AclExprLane>::value,
              "AclExprLane must answer exprValueType: the typed-plan cross-check reads it after every node");

// admitAclFloat32<AclExprLane> / admitAclActivation<AclExprLane> /
// admitAclArithmetic<AclExprLane> (templates, AclLaneMetadata.h): each reads
// only `lane.compute` (sd::DataType), which bindTypes above sets from the
// same decline condition as `computeType` (arm_compute::DataType) -- the two
// fields never disagree on this lane, so the template answers exactly what
// this file's own, now-removed admitAclFloat32/admitAclActivation/
// admitAclArithmetic used to. AclLaneMetadata.h's AclMetadataLane
// instantiates the SAME templates, which is the point: one predicate body,
// not two that could silently drift apart.

// ── ExprOp statements ───────────────────────────────────────────────────────

AclValue kexprInput(AclExprLane& lane, const AclExprArgs& args) {
  return lane.inputs.at(static_cast<size_t>(args.node.index));
}

AclValue kexprConstant(AclExprLane& lane, const AclExprArgs& args) {
  AclValue out;
  if (!aclLiteralFill(lane.ctx, lane.computeType, lane.shape, args.resolvedLiteral(), &out)) {
    lane.failed = true;
    return {};
  }
  return out;
}

// Direct vendor translation of the scalar NEG primitive.
AclValue kexprNeg(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(lane.computeType, args.a->shape);
  auto fn = std::make_unique<arm_compute::NENegLayer>();
  fn->configure(args.a->tensor.get(), dst.get());
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, lane.computeType, args.a->shape);
}

AclValue kexprActivation(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  arm_compute::ActivationLayerInfo::ActivationFunction fn;
  switch (args.node.op) {
    case ExprOp::ABS:
      fn = arm_compute::ActivationLayerInfo::ActivationFunction::ABS;
      break;
    case ExprOp::SQRT:
      fn = arm_compute::ActivationLayerInfo::ActivationFunction::SQRT;
      break;
    case ExprOp::TANH:
      // Admitted only under the approximate-transcendental permission
      // (admitAclTranscendental<LANE>, AclLaneMetadata.h): a
      // vendor minimax approximation, not checked bit-for-bit against
      // native's sd_tanh. Declined by default: the slot runs on another lane.
      fn = arm_compute::ActivationLayerInfo::ActivationFunction::TANH;
      break;
    default:
      THROW_EXCEPTION("AclKernelExprLane: KernelExpr op has no direct ACL activation statement");
      return {};
  }
  auto dst = aclFreshTensor(lane.computeType, args.a->shape);
  // TANH: ActivationLayerInfo.h's own doc comment -- f(x) = a * tanh(b * x),
  // a/b defaulting to 0.0f -- plain tanh(x) needs a = b = 1.0f explicitly;
  // ABS/SQRT take neither parameter.
  const arm_compute::ActivationLayerInfo activation =
      fn == arm_compute::ActivationLayerInfo::ActivationFunction::TANH
          ? arm_compute::ActivationLayerInfo(fn, 1.0f, 1.0f)
          : arm_compute::ActivationLayerInfo(fn);
  const auto status = arm_compute::NEActivationLayer::validate(args.a->tensor->info(), dst->info(), activation);
  if (!status) {
    const std::string reason = "ACL25.04 NEActivationLayer tuple rejected before configure: " + status.error_description();
    THROW_EXCEPTION(reason.c_str());
  }
  auto op = std::make_unique<arm_compute::NEActivationLayer>();
  op->configure(args.a->tensor.get(), dst.get(), activation);
  if (!appendFunction(lane.ctx, std::move(op), {args.a->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, lane.computeType, args.a->shape);
}

// EXP/LOG/SIN: arm_compute::NEExpLayer/NELogLayer/NESinLayer, each a type
// alias of NEElementwiseUnaryLayer<T> (NEElementwiseUnaryLayer.h) with the
// same configure(const ITensor*, ITensor*)/validate(const ITensorInfo*,
// const ITensorInfo*) shape as NENegLayer (kexprNeg above). Admitted only
// under the approximate-transcendental permission
// (admitAclTranscendental<LANE>, AclLaneMetadata.h): each is a
// vendor minimax-polynomial approximation, never checked bit-for-bit against
// native's own sd_exp/sd_log/sd_sin (templatemath.h). Declined by default:
// the slot runs on another lane.
AclValue kexprTranscendental(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(lane.computeType, args.a->shape);
  std::unique_ptr<arm_compute::IFunction> fn;
  arm_compute::Status status;
  switch (args.node.op) {
    case ExprOp::EXP: {
      status = arm_compute::NEExpLayer::validate(args.a->tensor->info(), dst->info());
      auto layer = std::make_unique<arm_compute::NEExpLayer>();
      if (status) layer->configure(args.a->tensor.get(), dst.get());
      fn = std::move(layer);
      break;
    }
    case ExprOp::LOG: {
      status = arm_compute::NELogLayer::validate(args.a->tensor->info(), dst->info());
      auto layer = std::make_unique<arm_compute::NELogLayer>();
      if (status) layer->configure(args.a->tensor.get(), dst.get());
      fn = std::move(layer);
      break;
    }
    case ExprOp::SIN: {
      status = arm_compute::NESinLayer::validate(args.a->tensor->info(), dst->info());
      auto layer = std::make_unique<arm_compute::NESinLayer>();
      if (status) layer->configure(args.a->tensor.get(), dst.get());
      fn = std::move(layer);
      break;
    }
    default:
      THROW_EXCEPTION("AclKernelExprLane: KernelExpr op has no direct ACL transcendental statement");
      return {};
  }
  if (!status) {
    const std::string reason =
        "ACL25.04 NEElementwiseUnaryLayer tuple rejected before configure: " + status.error_description();
    THROW_EXCEPTION(reason.c_str());
  }
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, lane.computeType, args.a->shape);
}

AclValue kexprNot(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(arm_compute::DataType::U8, args.a->shape);
  auto fn = std::make_unique<arm_compute::NELogicalNot>();
  fn->configure(args.a->tensor.get(), dst.get());
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, arm_compute::DataType::U8, args.a->shape);
}

AclValue kexprArith(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor || !args.b || !args.b->valid || !args.b->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(lane.computeType, lane.shape);
  std::unique_ptr<arm_compute::IFunction> fn;
  switch (args.node.op) {
    case ExprOp::ADD: {
      auto f = std::make_unique<arm_compute::NEArithmeticAddition>();
      f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get(), arm_compute::ConvertPolicy::WRAP);
      fn = std::move(f);
      break;
    }
    case ExprOp::SUB: {
      auto f = std::make_unique<arm_compute::NEArithmeticSubtraction>();
      f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get(), arm_compute::ConvertPolicy::WRAP);
      fn = std::move(f);
      break;
    }
    case ExprOp::MUL: {
      auto f = std::make_unique<arm_compute::NEPixelWiseMultiplication>();
      f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get(), 1.0f, arm_compute::ConvertPolicy::WRAP,
                   arm_compute::RoundingPolicy::TO_ZERO);
      fn = std::move(f);
      break;
    }
    case ExprOp::DIV: {
      auto f = std::make_unique<arm_compute::NEElementwiseDivision>();
      f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get());
      fn = std::move(f);
      break;
    }
    case ExprOp::POW: {
      // Admitted only under the approximate-transcendental permission
      // (admitAclTranscendental<LANE>, AclLaneMetadata.h); see
      // ExprOp::TANH's comment above for the shared reasoning.
      auto f = std::make_unique<arm_compute::NEElementwisePower>();
      f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get());
      fn = std::move(f);
      break;
    }
    default:
      THROW_EXCEPTION("AclKernelExprLane: KernelExpr op has no direct ACL binary statement");
      return {};
  }
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, args.b->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, lane.computeType, lane.shape);
}

// Ordered comparisons (arm_compute::NEElementwiseComparison), canonicalized
// to 0/1 bytes by aclCastConvert's own-type U8->U8 select (not a type
// conversion: ACL's comparison output is not guaranteed canonical, so this
// rebuilds it against literal 1/0 in the predicate's own armType). A raw
// (unwidened) selection predicate only ever reaches ExprOp::TRUTH (kexprTruth
// below), never this statement -- KernelSpec.cpp's validateSignature now
// enforces that a predicateInputs operand is consumed by TRUTH and nothing
// else -- so both operands here always share lane.computeType.
AclValue kexprCompare(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor || !args.b || !args.b->valid || !args.b->tensor) {
    lane.failed = true;
    return {};
  }
  arm_compute::ComparisonOperation op;
  switch (args.node.op) {
    case ExprOp::CMP_LT:
      op = arm_compute::ComparisonOperation::Less;
      break;
    case ExprOp::CMP_LE:
      op = arm_compute::ComparisonOperation::LessEqual;
      break;
    case ExprOp::CMP_GT:
      op = arm_compute::ComparisonOperation::Greater;
      break;
    case ExprOp::CMP_GE:
      op = arm_compute::ComparisonOperation::GreaterEqual;
      break;
    case ExprOp::CMP_EQ:
      op = arm_compute::ComparisonOperation::Equal;
      break;
    case ExprOp::CMP_NE:
      op = arm_compute::ComparisonOperation::NotEqual;
      break;
    default:
      THROW_EXCEPTION("AclKernelExprLane: KernelExpr op has no direct ACL comparison statement");
      return {};
  }
  auto dst = aclFreshTensor(arm_compute::DataType::U8, lane.shape);
  auto fn = std::make_unique<arm_compute::NEElementwiseComparison>();
  fn->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get(), op);
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, args.b->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  AclValue canonical;
  if (!aclCastConvert(lane.ctx, AclValue(dst, arm_compute::DataType::U8, lane.shape),
                      arm_compute::DataType::U8, lane.shape, &canonical)) {
    lane.failed = true;
    return {};
  }
  return canonical;
}

// ExprOp::TRUTH (truthy(), KernelSpecOpTable.cpp): native truthiness of `a`,
// tested directly in `a`'s own armType -- a raw (unwidened) selection
// predicate's AclValue already keeps its native armType apart from a widened
// operand's (AclExprLane::graph's own comment above), and this is now the
// raw operand's one permitted consumer (KernelSpec.cpp's validateSignature).
// Mapped directly, never composed: composing would rebuild a CMP_NE(a, 0)
// node, which validateSignature now rejects for a raw operand. The zero is
// built exactly in `a`'s own armType (aclConstantFill: exact for every
// integer/BOOL armType this lane holds, S32 or U8, no rounding), and the
// NotEqual result is canonicalized to 0/1 bytes the same way kexprCompare's
// own comparisons are.
AclValue kexprTruth(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  AclValue zero;
  if (!aclConstantFill(lane.ctx, args.a->armType, args.a->shape, 0.0, &zero)) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(arm_compute::DataType::U8, lane.shape);
  auto fn = std::make_unique<arm_compute::NEElementwiseComparison>();
  fn->configure(args.a->tensor.get(), zero.tensor.get(), dst.get(), arm_compute::ComparisonOperation::NotEqual);
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, zero.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  AclValue canonical;
  if (!aclCastConvert(lane.ctx, AclValue(dst, arm_compute::DataType::U8, lane.shape),
                      arm_compute::DataType::U8, lane.shape, &canonical)) {
    lane.failed = true;
    return {};
  }
  return canonical;
}

AclValue kexprLogical(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor || !args.b || !args.b->valid || !args.b->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(arm_compute::DataType::U8, lane.shape);
  std::unique_ptr<arm_compute::IFunction> fn;
  if (args.node.op == ExprOp::AND) {
    auto f = std::make_unique<arm_compute::NELogicalAnd>();
    f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get());
    fn = std::move(f);
  } else {
    auto f = std::make_unique<arm_compute::NELogicalOr>();
    f->configure(args.a->tensor.get(), args.b->tensor.get(), dst.get());
    fn = std::move(f);
  }
  if (!appendFunction(lane.ctx, std::move(fn), {args.a->tensor, args.b->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, arm_compute::DataType::U8, lane.shape);
}

AclValue kexprSelect(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor || !args.b || !args.b->valid || !args.b->tensor ||
      !args.c || !args.c->valid || !args.c->tensor) {
    lane.failed = true;
    return {};
  }
  AclValue cond, ifTrue, ifFalse;
  if (!aclBroadcastTo(lane.ctx, *args.a, lane.shape, &cond) ||
      !aclBroadcastTo(lane.ctx, *args.b, lane.shape, &ifTrue) ||
      !aclBroadcastTo(lane.ctx, *args.c, lane.shape, &ifFalse)) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(ifTrue.armType, lane.shape);
  auto fn = std::make_unique<arm_compute::NESelect>();
  fn->configure(cond.tensor.get(), ifTrue.tensor.get(), ifFalse.tensor.get(), dst.get());
  if (!appendFunction(lane.ctx, std::move(fn), {cond.tensor, ifTrue.tensor, ifFalse.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, ifTrue.armType, lane.shape);
}

// FLOOR: arm_compute::NEFloor. Bit-exact (NEON vfloorq_f32 / scalar
// std::floor, cpu::kernels::CpuFloorKernel), not an approximation, so no
// correction pass is needed either.
AclValue kexprFloor(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(lane.computeType, args.a->shape);
  auto op = std::make_unique<arm_compute::NEFloor>();
  op->configure(args.a->tensor.get(), dst.get());
  if (!appendFunction(lane.ctx, std::move(op), {args.a->tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return AclValue(dst, lane.computeType, args.a->shape);
}

// A width/precision truncation barrier (KernelExpr.h), not rounding. Admitted
// either as an identity pass-through (storageType == computeType) or as a
// vendor conversion, including canonical BOOL representation binding. Either
// leg that is a FLOAT32 -> INT32 narrow goes through aclSaturatingFloatToInt
// (composeSaturatingFloatToInt), not a direct aclCastConvert, for the same
// WRAP-vs-SATURATE reason tokenNarrow below does.
AclValue kexprStorageRound(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  if (lane.storageType == lane.computeType) return *args.a;
  const bool narrowSaturates =
      lane.computeType == arm_compute::DataType::F32 && lane.storageType == arm_compute::DataType::S32;
  const bool widenSaturates =
      lane.storageType == arm_compute::DataType::F32 && lane.computeType == arm_compute::DataType::S32;
  AclValue stored, widened;
  const bool narrowed = narrowSaturates
                            ? aclSaturatingFloatToInt(lane.ctx, *args.a, args.a->shape, &stored)
                            : aclCastConvert(lane.ctx, *args.a, lane.storageType, args.a->shape, &stored);
  const bool rewidened =
      narrowed && (widenSaturates ? aclSaturatingFloatToInt(lane.ctx, stored, args.a->shape, &widened)
                                  : aclCastConvert(lane.ctx, stored, lane.computeType, args.a->shape, &widened));
  if (!rewidened) {
    lane.failed = true;
    return {};
  }
  return widened;
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): generalizes the single
// hardcoded FLOAT32 -> INT32 aclSaturatingFloatToInt call into the full
// conversionRuleOf dispatch -- every other reachable pair (within this
// lane's own {FLOAT32, INT32, BOOL, HALF, BFLOAT16} domain, aclLaneComputes)
// is the plain aclCastConvert tokenNarrow already uses at the storage
// boundary; only SATURATING_FLOAT_TO_INT needs the dedicated clamp.  A pair
// this lane genuinely cannot represent (any DataType outside aclLaneComputes)
// is named exactly and rejected -- never silently narrowed to a nearby type.
// Defined with the other statements, after AclExprLane and AclExprArgs.
// The conversion acts on the carrier's bits, so its rule is read from the type the carrier holds
// (aclCarrierHolds), not from what the operand records over it (a position's INT64). The result holds the
// CONVERT's target.
AclValue kexprConvert(AclExprLane& lane, const AclExprArgs& args) {
  if (lane.failed || !args.a || !args.a->valid || !args.a->tensor) {
    lane.failed = true;
    return {};
  }
  const AclValue& x = *args.a;
  const DataType from = aclCarrierHolds(x.armType);
  if (from == DataType::UNKNOWN) {
    THROW_EXCEPTION("AclKernelExprLane: no sd::DataType for this arm_compute::DataType");
    return {};
  }
  const DataType to = kernelspec::exprConvertTarget(args.node);
  AclValue out = x;
  if (from != to) {
    if (!aclLaneComputes(to)) {
      THROW_EXCEPTION(("AclExprLane: CONVERT has no primitive for this lane's target DataType " +
                        DataTypeUtils::asString(to)).c_str());
      return {};
    }
    const kernelspec::ConversionRule rule = kernelspec::conversionRuleOf(from, to);
    const bool ok = rule == kernelspec::ConversionRule::SATURATING_FLOAT_TO_INT
                        ? aclSaturatingFloatToInt(lane.ctx, x, x.shape, &out)
                    : rule == kernelspec::ConversionRule::FLOAT_WIDEN
                        ? aclFloatWiden(lane.ctx, x, from, to, x.shape, &out)
                        : aclCastConvert(lane.ctx, x, dataTypeToArmCode(to), x.shape, &out);
    if (!ok) {
      lane.failed = true;
      THROW_EXCEPTION("AclExprLane: CONVERT cast failed");
      return {};
    }
  }
  out.type = to;
  return out;
}

// ExprOp::INPUT_GATHER (defined below, after tokenTake). Forward-declared here only because
// aclExprTable()'s map() call below needs the declaration, not the body.
AclValue kexprGather(AclExprLane& lane, const AclExprArgs& args);

// ExprOp::OUTPUT_COORD (defined below, after tokenIota, because it reuses the same
// aclAddressableElements primitive AclExprLane::tensorizedGather does (TensorizedCarriedRegion.h's own
// INT32-addressable element count, for ExprOp::INPUT_GATHER), and mirrors tokenIota's own model-constant
// technique directly). Forward-declared here for the identical reason as kexprGather above.
AclValue kexprOutputCoord(AclExprLane& lane, const AclExprArgs& args);

// ExprOp::OUTPUT_EXTENT (defined below, right after kexprOutputCoord, the bound that coordinate stays
// below). Forward-declared here for the identical reason as kexprOutputCoord above.
AclValue kexprOutputExtent(AclExprLane& lane, const AclExprArgs& args);

// ExprOp::REDUCE_POSITION (defined below, right after kexprOutputCoord, because it generalizes the
// identical model-constant technique to the pass's own reduced axes). Forward-declared here for the
// identical reason as kexprOutputCoord above.
AclValue kexprReduceOrdinal(AclExprLane& lane, const AclExprArgs& args);

// A statement's result as the lane records it (AclValue::type). The statement returns the type its carrier holds.
// A position -- the plan's INT64 (ExprWalkPlan::positionValue: REDUCE_POSITION's value, a positionCarrierConst
// literal, and every numeric node or SELECT over one) -- rests on the compute carrier, which holds it exactly
// (the central span rule proves every position fits the compute type), so its result records INT64 and
// exprValueType answers the type the plan sees, not the carrier's. A CONVERT records its own target
// (kexprConvert): the plan holds it in that type whatever the position fact says (typeExprWalk's CONVERT case).
template <AclValue (*Statement)(AclExprLane&, const AclExprArgs&)>
AclValue aclRecordedStatement(AclExprLane& lane, const AclExprArgs& args) {
  AclValue value = Statement(lane, args);
  if (args.position && !args.booleanResult && value.valid && args.node.op != ExprOp::CONVERT)
    value.type = DataType::INT64;
  return value;
}

// Every ExprOp assignment this table makes is the SD_ACL_EXPR_TRANSLATIONS
// list (AclLaneMetadata.h): the arm_compute function each statement
// translates to, and a stated reject for each op the vendor does not
// implement -- see that macro's doc comment for the per-op evidence (why
// EXP/LOG/SIN/TANH/POW are ADMIT()'d behind the approximate-transcendental
// permission rather than mapped unconditionally, why MIN/MAX/FMA/COS/TAN stay
// central compositions the table leaves unassigned, why FMOD, the bitwise
// ops, POSITION_WORD, BOUNDED_LOOP and BITCAST are rejects, and why
// OUTPUT_COORD / REDUCE_POSITION are model constants).
// That evidence lives next to the one list both this table and
// AclLaneMetadata.cpp's aclMetadataExprTable() expand, so it cannot describe
// one table while the other silently drifts.
const kernelspec::ExprLaneTable<AclExprLane>& aclExprTable() {
  static const kernelspec::ExprLaneTable<AclExprLane> table = [] {
    kernelspec::ExprLaneTable<AclExprLane> lane;
    // ADR-0184: this table is the vendor op list of the ACL delegation lane. ACL's own statements
    // (kexprArith/kexprActivation/...) dispatch each ExprOp to a fixed, independent ARM Compute Library NEON
    // kernel (NEArithmeticAddition, NEArithmeticSubtraction, NEPixelWiseMultiplication, ...) with no intervening
    // compiler or cross-op fusion pass between dispatches -- there is no graph-level optimizer in this path at
    // all. A composite op whose own composition (ExprLaneTable::laneReachOf) reaches only ops this table maps is
    // therefore exactly as exact composed as it would be mapped, so seal()'s derivation answers COMPOSE for it,
    // and a derived reject when it reaches an op the vendor does not implement. The table hosts no native region
    // and supplies nothing: a slot reaching a rejected op is declined and runs on another lane.
    lane.delegatingVendorOps();
    // A position rests on the S32 / F32 compute carrier (aclRecordedStatement), never a 64-bit value: central
    // admission proves every position within it (ExprLaneTable::positionsOnNarrowCarrier) or the slot routes.
    lane.positionsOnNarrowCarrier();
    // Every statement registers through aclRecordedStatement (above), which records the plan's INT64 over a
    // position's result. VENDOR names the arm_compute function the statement translates to and REASON states what
    // the vendor lacks: both are table data the vendor op list report prints.
#define SD_ACL_MAP(OP, STATEMENT, VENDOR) lane.map(ExprOp::OP, aclRecordedStatement<STATEMENT>, nullptr, VENDOR);
#define SD_ACL_ADMIT(OP, STATEMENT, ADMISSION, VENDOR) \
  lane.map(ExprOp::OP, aclRecordedStatement<STATEMENT>, ADMISSION, VENDOR);
#define SD_ACL_REJECT(OP, REASON) lane.reject(ExprOp::OP, REASON);
    SD_ACL_EXPR_TRANSLATIONS(AclExprLane, SD_ACL_MAP, SD_ACL_ADMIT, SD_ACL_REJECT)
#undef SD_ACL_MAP
#undef SD_ACL_ADMIT
#undef SD_ACL_REJECT
    lane.seal(kernelspec::kEngineAcl);
    return lane;
  }();
  return table;
}

// ── tensor tokens (KernelTemplates.h) ───────────────────────────────────────

using AclTokenArgs = kernelspec::TensorTokenArgs<AclExprLane::Value>;

std::vector<AclValue> tokenValue(AclValue value) { return {std::move(value)}; }

LongType aclAddressableElements(const std::vector<LongType>& shape) {
  LongType count = 1;
  for (LongType extent : shape) {
    if (extent < 0 || (count != 0 && extent > std::numeric_limits<int32_t>::max() / count))
      THROW_EXCEPTION("ACL25.04 indexed primitive requires a nonnegative INT32-addressable shape");
    count *= extent;
  }
  return count;
}

// kernelspec::TensorizedCarriedRegion<AclExprLane> provider primitives (declared above). The runtime
// coordinate domain is plain S32 -- NEGather's own flat-index operand type -- never `computeType`.
void AclExprLane::tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
  if (!value.valid || value.shape != shape || value.armType != dataTypeToArmCode(type))
    THROW_EXCEPTION("ACL tensorized carried value differs from its shape/type contract");
}
void AclExprLane::tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
  if (!index.valid || index.shape != shape || index.armType != arm_compute::DataType::S32)
    THROW_EXCEPTION("ACL tensorized index differs from its shape/type contract");
}
std::vector<LongType> AclExprLane::tensorizedIndexShape(const Value& index) const { return index.shape; }
AclExprLane::Value AclExprLane::tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) {
  AclValue out;
  if (!aclConstantFill(ctx, arm_compute::DataType::S32, shape, static_cast<double>(value), &out)) {
    failed = true;
    return {};
  }
  return out;
}
// NEArithmeticAddition broadcasts its rank-0 operand over the zero-filled domain.
AclExprLane::Value AclExprLane::tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) {
  return tensorizedIndexAdd(tensorizedIndexConstant(shape, 0), scalar);
}
AclExprLane::Value AclExprLane::tensorizedIndexAdd(const Value& left, const Value& right) {
  auto sum = aclFreshTensor(arm_compute::DataType::S32, left.shape);
  auto add = std::make_unique<arm_compute::NEArithmeticAddition>();
  add->configure(left.tensor.get(), right.tensor.get(), sum.get(), arm_compute::ConvertPolicy::WRAP);
  if (!appendFunction(ctx, std::move(add), {left.tensor, right.tensor, sum})) {
    failed = true;
    return {};
  }
  return AclValue(sum, arm_compute::DataType::S32, left.shape);
}
AclExprLane::Value AclExprLane::tensorizedIndexScale(const Value& value, LongType scale) {
  AclValue strideConst;
  if (!aclConstantFill(ctx, arm_compute::DataType::S32, value.shape, static_cast<double>(scale), &strideConst)) {
    failed = true;
    return {};
  }
  auto product = aclFreshTensor(arm_compute::DataType::S32, value.shape);
  auto mul = std::make_unique<arm_compute::NEPixelWiseMultiplication>();
  mul->configure(value.tensor.get(), strideConst.tensor.get(), product.get(), 1.0f, arm_compute::ConvertPolicy::WRAP,
                 arm_compute::RoundingPolicy::TO_ZERO);
  if (!appendFunction(ctx, std::move(mul), {value.tensor, strideConst.tensor, product})) {
    failed = true;
    return {};
  }
  return AclValue(product, arm_compute::DataType::S32, value.shape);
}
AclExprLane::Value AclExprLane::tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) {
  const arm_compute::DataType code = dataTypeToArmCode(type);
  if (code == arm_compute::DataType::UNKNOWN) {
    failed = true;
    return {};
  }
  LongType count = 1;
  for (LongType d : shape) count *= d;
  if (count == 0) {
    return AclValue(aclFreshTensor(code, shape), code, shape, type);
  }
  AclValue out;
  if (!aclConstantFill(ctx, code, shape, 0.0, &out)) {
    failed = true;
    return {};
  }
  return out;
}
// The same flatten-then-NEGather idiom this lane's INPUT_GATHER always used, including the ACL25.04
// INT32-addressability validate() NEGather::configure needs. `offsets` already carries `iterationShape`
// (built entirely from tensorizedIndexConstant/Add/Scale above).
AclExprLane::Value AclExprLane::tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape,
                                                 DataType /*type*/, const Value& offsets,
                                                 const std::vector<LongType>& iterationShape,
                                                 LongType /*sourceElements*/, LongType /*iterationElements*/) {
  const LongType sourceCount = aclAddressableElements(sourceShape);
  const LongType indexCount = aclAddressableElements(iterationShape);
  AclValue flatSource, flatIndices;
  if (!aclReshapeTo(ctx, source, {sourceCount}, &flatSource) || !aclReshapeTo(ctx, offsets, {indexCount}, &flatIndices)) {
    failed = true;
    return {};
  }
  auto tensor = aclFreshTensor(source.armType, {indexCount});
  const auto validation = arm_compute::NEGather::validate(flatSource.tensor->info(), flatIndices.tensor->info(),
                                                          tensor->info(), 0);
  if (!validation) {
    const std::string reason =
        "ACL25.04 NEGather physical tuple rejected before configure: " + validation.error_description();
    THROW_EXCEPTION(reason.c_str());
  }
  auto gather = std::make_unique<arm_compute::NEGather>();
  gather->configure(flatSource.tensor.get(), flatIndices.tensor.get(), tensor.get(), 0);
  if (!appendFunction(ctx, std::move(gather), {flatSource.tensor, flatIndices.tensor, tensor})) {
    failed = true;
    return {};
  }
  AclValue result;
  if (!aclReshapeTo(ctx, AclValue(tensor, source.armType, {indexCount}), iterationShape, &result)) {
    failed = true;
    return {};
  }
  return result;
}

// IOTA: the positions 0 .. n - 1 along axes[0], every other extent 1 -- an
// immutable model constant in the compute type (an arm_compute::Tensor filled once
// when the function sequence is configured and retained with it, like FILL: it
// depends on the extents alone, so no function of the sequence computes it per
// call). OFFSET and BELOW are the central expansions over it (Emitter::offset /
// Emitter::below), so their affine sum and mask rule are never re-derived here; the
// central span rule (positionSpanRejection, against accumulatorType()) has already
// held n - 1 exact in that type.
std::vector<AclValue> tokenIota(AclExprLane& lane, const AclTokenArgs& args) {
  const auto axis = static_cast<size_t>(args.axes.at(0));
  if (axis >= args.shape.size()) THROW_EXCEPTION("ACL IOTA axis out of range");
  const LongType count = aclAddressableElements(args.shape);
  if (count != args.shape[axis]) THROW_EXCEPTION("ACL IOTA spans more than its own axis");
  auto tensor = aclFreshTensor(lane.computeType, args.shape);
  if (lane.computeType == arm_compute::DataType::S32) {
    auto* data = reinterpret_cast<int32_t*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<int32_t>(i);
  } else if (lane.computeType == arm_compute::DataType::F32) {
    auto* data = reinterpret_cast<float*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<float>(i);
  } else {
    THROW_EXCEPTION("ACL IOTA holds positions only in an INT32 or FLOAT32 compute type");
  }
  return tokenValue(AclValue(tensor, lane.computeType, args.shape));
}

// ExprOp::OUTPUT_COORD (ADR-0134): the destination element's own coordinate along output axis
// args.node.index, under lane.shape (the invocation's own whole-space output shape -- every other
// ExprGraph value this lane maps already spans it). The same model constant tokenIota above builds
// for its single-axis IOTA (the coordinate is a function of the output extents alone, so it is
// graph data the vendor functions consume, never a function this lane runs per call; ACL's NERange
// is a one-dimensional start/step sequence, so the identical S32/F32 compute-type branch and
// aclAddressableElements reuse apply), just over the full output volume instead of one axis alone:
// unlike an IOTA token (kept deliberately small for a later central OFFSET/BELOW combination), this
// leaf is consumed directly as an ordinary whole-tensor value -- e.g. INPUT_GATHER's own
// gatherCoords above wants one already-whole-shaped coordinate per axis, not a broadcastable
// stand-in. A negative index counts from the end (kernelspec::exprOutputCoordAxis against lane.shape),
// so outputCoord(-1) reads the last axis at any rank.
AclValue kexprOutputCoord(AclExprLane& lane, const AclExprArgs& args) {
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("ACL OUTPUT_COORD axis out of range");
  const auto axis = static_cast<size_t>(resolved);
  LongType stride = 1;
  for (size_t d = axis + 1; d < lane.shape.size(); ++d) stride *= lane.shape[d];
  const LongType extent = lane.shape[axis];
  const LongType count = aclAddressableElements(lane.shape);
  auto tensor = aclFreshTensor(lane.computeType, lane.shape);
  if (lane.computeType == arm_compute::DataType::S32) {
    auto* data = reinterpret_cast<int32_t*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<int32_t>((i / stride) % extent);
  } else if (lane.computeType == arm_compute::DataType::F32) {
    auto* data = reinterpret_cast<float*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<float>((i / stride) % extent);
  } else {
    THROW_EXCEPTION("ACL OUTPUT_COORD holds coordinates only in an INT32 or FLOAT32 compute type");
  }
  return AclValue(tensor, lane.computeType, lane.shape);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis args.node.index under lane.shape -- the bound the
// coordinate kexprOutputCoord just above builds stays below. The extent is a function of the output's
// extents alone, so like FILL (and like that coordinate) it is graph data the vendor functions consume:
// a whole-shape tensor of one value in the compute type, host-filled once at build time by the lane's
// own constant-fill primitive (aclConstantFill), never a function this lane runs per call. The axis is
// resolved by the one resolver OUTPUT_COORD uses (kernelspec::exprOutputCoordAxis against lane.shape), so
// a negative index counts from the end. Typed like OUTPUT_COORD: an exact S32 / F32 integer value, and
// no other compute type holds one here.
AclValue kexprOutputExtent(AclExprLane& lane, const AclExprArgs& args) {
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("ACL OUTPUT_EXTENT axis out of range");
  if (lane.computeType != arm_compute::DataType::S32 && lane.computeType != arm_compute::DataType::F32)
    THROW_EXCEPTION("ACL OUTPUT_EXTENT holds extents only in an INT32 or FLOAT32 compute type");
  AclValue out;
  if (!aclConstantFill(lane.ctx, lane.computeType, lane.shape,
                       static_cast<double>(lane.shape[static_cast<size_t>(resolved)]), &out)) {
    lane.failed = true;
    return {};
  }
  return out;
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): lane.reduceFoldShape/
// reduceFoldAxes are bound by KernelTemplates.h's emittedPass for the duration of this pass's own
// .map() call -- the pass's pre-reduction shape and which of its axes are reduced (RowDispatch.cpp's
// admitGeometry already proves them ascending and distinct). The same model constant
// kexprOutputCoord just above builds for one output axis's own coordinate, generalized to several
// reduced axes: each flat index decodes its own per-axis coordinate against the full
// reduceFoldShape (the same (i / stride) % extent kexprOutputCoord uses for its one axis), and just
// the reduced axes' coordinates fold into one position, weighted by that axis's own stride AMONG
// JUST THE REDUCED AXES -- a per-axis-stride fold over just the reduced axes of this pass's own
// presented shape, rather than every axis of one operand (ExprOp::INPUT_GATHER's own row-major
// offset, which routes through KernelSpec's TensorizedCarriedRegion::gather instead).
AclValue kexprReduceOrdinal(AclExprLane& lane, const AclExprArgs&) {
  if (!lane.reduceFoldBound)
    THROW_EXCEPTION("AclKernelExprLane: REDUCE_POSITION reached before emittedPass bound a reduce fold shape");
  const std::vector<LongType>& shape = lane.reduceFoldShape;
  const std::vector<int>& axes = lane.reduceFoldAxes;
  if (axes.empty()) THROW_EXCEPTION("AclKernelExprLane: REDUCE_POSITION reached with no reduced axes bound");
  std::vector<LongType> fullStride(shape.size(), 1);
  if (!shape.empty()) {
    for (size_t d = shape.size() - 1; d-- > 0;) fullStride[d] = fullStride[d + 1] * shape[d + 1];
  }
  std::vector<LongType> reducedStride(axes.size(), 1);
  for (size_t ri = 1; ri < axes.size(); ++ri) {
    const size_t i = axes.size() - 1 - ri;
    reducedStride[i] = reducedStride[i + 1] * shape[static_cast<size_t>(axes[i + 1])];
  }
  const LongType count = aclAddressableElements(shape);
  auto tensor = aclFreshTensor(lane.computeType, shape);
  auto positionAt = [&](LongType flat) {
    LongType position = 0;
    for (size_t k = 0; k < axes.size(); ++k) {
      const auto axis = static_cast<size_t>(axes[k]);
      const LongType coord = (flat / fullStride[axis]) % shape[axis];
      position += coord * reducedStride[k];
    }
    return position;
  };
  if (lane.computeType == arm_compute::DataType::S32) {
    auto* data = reinterpret_cast<int32_t*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<int32_t>(positionAt(i));
  } else if (lane.computeType == arm_compute::DataType::F32) {
    auto* data = reinterpret_cast<float*>(tensor->buffer());
    for (LongType i = 0; i < count; ++i) data[i] = static_cast<float>(positionAt(i));
  } else {
    THROW_EXCEPTION("ACL REDUCE_POSITION holds positions only in an INT32 or FLOAT32 compute type");
  }
  return AclValue(tensor, lane.computeType, shape);
}

// TAKE's central ABI is flat C-logical indexing. Flatten both vendor operands
// so NEGather's rank/axis restriction is physical plumbing, not a second
// indexing algorithm. All index clamping/negative-index policy stays central.
std::vector<AclValue> tokenTake(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& source = lane.streams.at(static_cast<size_t>(args.stream));
  const AclValue& positions = args.operands.at(0);
  if (positions.armType != arm_compute::DataType::S32)
    THROW_EXCEPTION("ACL25.04 NEGather requires exact INT32 indices");
  const LongType sourceCount = aclAddressableElements(source.shape);
  const LongType indexCount = aclAddressableElements(positions.shape);
  AclValue flatSource, flatIndices;
  if (!aclReshapeTo(lane.ctx, source, {sourceCount}, &flatSource) ||
      !aclReshapeTo(lane.ctx, positions, {indexCount}, &flatIndices)) {
    lane.failed = true;
    return {};
  }
  auto tensor = aclFreshTensor(source.armType, {indexCount});
  const auto validation = arm_compute::NEGather::validate(
      flatSource.tensor->info(), flatIndices.tensor->info(), tensor->info(), 0);
  if (!validation) {
    const std::string reason = "ACL25.04 NEGather physical tuple rejected before configure: " + validation.error_description();
    THROW_EXCEPTION(reason.c_str());
  }
  auto gather = std::make_unique<arm_compute::NEGather>();
  gather->configure(flatSource.tensor.get(), flatIndices.tensor.get(), tensor.get(), 0);
  if (!appendFunction(lane.ctx, std::move(gather), {flatSource.tensor, flatIndices.tensor, tensor})) {
    lane.failed = true;
    return {};
  }
  AclValue result;
  if (!aclReshapeTo(lane.ctx, AclValue(tensor, source.armType, {indexCount}), positions.shape, &result)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(result);
}

// ExprOp::INPUT_GATHER: args.gatherInput selects lane.arguments[gatherInput] (the gathered
// operand, the slot's own immutable tensor argument -- the same source every
// argument-sourced gathered read uses, never the per-position READ value the
// graph bind carries, which is element 0 on a broadcast read); args.gatherCoords holds one
// already-emitted whole-tensor coordinate value per axis of that operand, in
// its own real axis order (KernelExpr.h's ExprOp::INPUT_GATHER contract; emitExpr/KernelExprEmitter.h
// populates both fields before calling this statement). A coordinate may still hold the row's FLOAT32
// compute type (an integral-meaning value evaluated under a float row), so each is cast to S32 through
// aclCastConvert (identity when already S32) before KernelSpec's own TensorizedCarriedRegion::gather
// folds the coordinates row-major (this lane supplies only the S32 index arithmetic and the
// flatten-then-NEGather primitive, tensorizedGather above).
AclValue kexprGather(AclExprLane& lane, const AclExprArgs& args) {
  const AclValue& source = lane.arguments.at(static_cast<size_t>(args.gatherInput));
  const std::vector<AclValue>& coords = *args.gatherCoords;
  if (coords.size() != source.shape.size())
    THROW_EXCEPTION("ACL INPUT_GATHER coordinate count does not match the gathered input's rank");
  std::vector<AclValue> coordinates(coords.size());
  for (size_t axis = 0; axis < coords.size(); ++axis) {
    if (!aclCastConvert(lane.ctx, coords[axis], arm_compute::DataType::S32, coords[axis].shape, &coordinates[axis])) {
      lane.failed = true;
      return {};
    }
  }
  return kernelspec::TensorizedCarriedRegion<AclExprLane>(lane).gather(
      source, source.shape, kernelspec::aclStorageElements().dataTypeOf(source.armType), coordinates, lane.shape);
}

// WIDEN lifts a value up to the lane's uniform compute type (KernelTemplates.
// h); `args.type` names the value's own declared (pre-widen) dtype, so the
// real conversion target is always lane.computeType, not args.type itself.
// Goes through aclCastConvert now that arm_compute::NECast is confirmed
// present: identity for an already numeric compute value, otherwise a numeric
// conversion or canonical predicate binding through aclCastConvert.
std::vector<AclValue> tokenWiden(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& src = args.operands[0];
  const arm_compute::DataType srcType = dataTypeToArmCode(args.type);
  if (srcType == arm_compute::DataType::UNKNOWN) {
    lane.failed = true;
    return {};
  }
  AclValue out;
  // A float storage widening into the float compute type is FLOAT_WIDEN: a
  // HALF NaN widens to the one canonical NaN (aclFloatWiden, ADR-0154).
  const DataType compute = aclCarrierHolds(lane.computeType);
  const bool ok = kernelspec::conversionRuleOf(args.type, compute) == kernelspec::ConversionRule::FLOAT_WIDEN
                      ? aclFloatWiden(lane.ctx, src, args.type, compute, src.shape, &out)
                      : aclCastConvert(lane.ctx, src, lane.computeType, src.shape, &out);
  if (!ok) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

// NARROW brings a compute-type value down to `args.type`'s declared target
// dtype. Same aclCastConvert path as tokenWiden, mirrored: the target here is
// dataTypeToArmCode(args.type) rather than lane.computeType -- except a
// FLOAT32 -> INT32 narrow, which conversionRuleOf (ConversionCompositions.h)
// calls SATURATING_FLOAT_TO_INT: arm_compute::NECast's own ConvertPolicy::WRAP
// wraps an out-of-range or NaN value's bit pattern instead of clamping it, so
// that one pair goes through aclSaturatingFloatToInt (composeSaturatingFloatToInt
// over AclConversionLane, above) instead of a bare aclCastConvert.
std::vector<AclValue> tokenNarrow(AclExprLane& lane, const AclTokenArgs& args) {
  const arm_compute::DataType targetType = dataTypeToArmCode(args.type);
  if (targetType == arm_compute::DataType::UNKNOWN) {
    lane.failed = true;
    return {};
  }
  const AclValue& src = args.operands[0];
  // A NARROW from INT64 (args.from) is a position's store: the plan holds a position at INT64 (ExprWalkPlan::
  // positionValue) and aclRecordedStatement records INT64 on the S32 / F32 compute carrier that holds it. The
  // conversion below reads the carrier's own armType, so the result is native's static_cast of the INT64 value into
  // the storage exactly when the carrier holds that value -- and it does for every admitted walk: the lane declares
  // ExprLaneTable::positionsOnNarrowCarrier, so central admission (checkComposedExprLane) admits a walk only when
  // exprIntegerBounds proves every position node, derived ones included, within the carrier's exact integers, and the
  // slot routes otherwise. Every storage (INT32, F32, HALF, BFLOAT16, BOOL) then converts the same integer native
  // converts. Any other INT64 source has no carrier here (no ACL tensor holds INT64), so it is refused, never converted.
  if (args.from == DataType::INT64 &&
      (src.type != DataType::INT64 ||
       (src.armType != arm_compute::DataType::S32 && src.armType != arm_compute::DataType::F32)))
    THROW_EXCEPTION((std::string("AclExprLane: NARROW from INT64 into ") + DataTypeUtils::asString(args.type) +
                     " reached a value that is not a position on the S32/F32 carrier (recorded " +
                     DataTypeUtils::asString(src.type) + ")")
                        .c_str());
  AclValue out;
  const bool ok = (src.armType == arm_compute::DataType::F32 && targetType == arm_compute::DataType::S32)
                      ? aclSaturatingFloatToInt(lane.ctx, src, src.shape, &out)
                      : aclCastConvert(lane.ctx, src, targetType, src.shape, &out);
  if (!ok) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

std::vector<AclValue> tokenFill(AclExprLane& lane, const AclTokenArgs& args) {
  AclValue out;
  if (!aclLiteralFill(lane.ctx, lane.computeType, args.shape, args.resolvedLiteral(), &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

// READ is the central expansion (TensorLaneTable::expandRead) over these
// structural primitives; the lane never places a read itself.
// PERMUTE: operands[0], or the bound stream whole, with output ND4J axis d its
// axis axes[d] through NEPermute. ACL numbers axes reversed (ACL axis i is
// ND4J axis rank - 1 - i), so ACL output axis i takes ACL input axis
// rank - 1 - axes[rank - 1 - i]; with `axes` empty, 'f' reverses every axis
// (aclTransposeReverse) and 'c' is the value itself.
std::vector<AclValue> tokenPermute(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& input =
      args.operands.empty() ? lane.streams.at(static_cast<size_t>(args.stream)) : args.operands[0];
  const int rank = static_cast<int>(input.shape.size());
  AclValue out;
  if (args.axes.empty()) {
    if (args.order != 'f' || rank <= 1) return tokenValue(input);
    if (!aclTransposeReverse(lane.ctx, input, &out)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(out);
  }
  if (static_cast<int>(args.axes.size()) != rank) THROW_EXCEPTION("ACL PERMUTE axes differ from the operand rank");
  arm_compute::PermutationVector perm;
  std::vector<LongType> newShape;
  for (int i = 0; i < rank; ++i) {
    const auto from = static_cast<int>(args.axes[static_cast<size_t>(rank - 1 - i)]);
    perm.set(static_cast<size_t>(i), static_cast<unsigned int>(rank - 1 - from));
    newShape.push_back(input.shape.at(static_cast<size_t>(args.axes[static_cast<size_t>(i)])));
  }
  if (!aclPermute(lane.ctx, input, perm, newShape, &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

// PREFIX: a flatten (NEReshapeLayer), then -- for a strict prefix -- the
// first `bound` of the flattened elements via arm_compute::NESlice
// (arm_compute/runtime/NEON/functions/NESlice.h, pulled in transitively by
// this file's existing NEFunctions.h include, the same umbrella header
// HALVES's NESplit already resolves through). NESlice slices any data type,
// at any rank up to 4, given exact [start, end) Coordinates per axis; the
// flattened operand here is always rank 1, so Coordinates(0) /
// Coordinates(bound) address axis 0 unambiguously, with none of
// tokenPermute's reversed-axis bookkeeping needed. Mirrors
// NnapiKernelExprLane's own tokenPrefix (RESHAPE then SLICE).
std::vector<AclValue> tokenPrefix(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& input = args.operands.at(0);
  const LongType count = aclAddressableElements(input.shape);
  if (args.bound > count) THROW_EXCEPTION("ACL PREFIX takes more elements than its operand holds");
  AclValue flat;
  if (!aclReshapeTo(lane.ctx, input, {count}, &flat)) {
    lane.failed = true;
    return {};
  }
  if (args.bound < 0 || args.bound == count) return tokenValue(flat);
  if (count > std::numeric_limits<int>::max()) {
    lane.failed = true;
    return {};
  }
  auto dst = aclFreshTensor(flat.armType, {args.bound});
  auto fn = std::make_unique<arm_compute::NESlice>();
  fn->configure(flat.tensor.get(), dst.get(), arm_compute::Coordinates(0),
                arm_compute::Coordinates(static_cast<int>(args.bound)));
  if (!appendFunction(lane.ctx, std::move(fn), {flat.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return tokenValue(AclValue(dst, flat.armType, {args.bound}));
}

// Numpy-style broadcast to `args.shape`, with leading singleton axes: an
// identity size-1 axis is tiled by the target's extent via arm_compute::
// NETile, every other axis must already match.
std::vector<AclValue> tokenBroadcast(AclExprLane& lane, const AclTokenArgs& args) {
  AclValue out;
  if (!aclBroadcastTo(lane.ctx, args.operands[0], args.shape, &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(std::move(out));
}

std::vector<AclValue> tokenReshape(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& src = args.operands[0];
  AclValue out;
  if (!aclReshapeTo(lane.ctx, src, args.shape, &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

std::vector<AclValue> tokenSelect(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& cond = args.operands[0];
  const AclValue& ifTrue = args.operands[1];
  const AclValue& ifFalse = args.operands[2];
  auto dst = aclFreshTensor(ifTrue.armType, ifTrue.shape);
  auto fn = std::make_unique<arm_compute::NESelect>();
  fn->configure(cond.tensor.get(), ifTrue.tensor.get(), ifFalse.tensor.get(), dst.get());
  if (!appendFunction(lane.ctx, std::move(fn), {cond.tensor, ifTrue.tensor, ifFalse.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return tokenValue(AclValue(dst, ifTrue.armType, ifTrue.shape));
}

// Splits operands[0] along axes[0] into its lower and upper halves (two
// values, KernelTemplates.h's HALVES), through arm_compute::NESplit
// (CPPSplit<NESlice>, pulled in transitively by this file's existing
// <arm_compute/runtime/NEON/NEFunctions.h> include) -- the 2-way case of
// ACL's general N-way split primitive. Mirrors NnapiKernelExprLane's own
// tokenHalves (ANEURALNETWORKS_SPLIT) and OpenVinoKernelExprLane's
// (ov::op::v1::Split): an even split is trusted the same way tokenContract
// trusts rank==2, with NESplit::validate the final check (a non-ok Status
// fails the statement, not an assumption this token re-derives). Resolves
// the "no verified ACL tensor-split primitive" rejection aclTensorTable()
// used to carry.
std::vector<AclValue> tokenHalves(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& src = args.operands[0];
  const int rank = static_cast<int>(src.shape.size());
  // Normalize a negative axis the same way the adjacent tokenReduce does
  // (axes are central-normalized elsewhere, but this token must not assume
  // it never receives one): an un-normalized negative value cast to size_t
  // below would index far out of bounds.
  const int axis = args.axes[0] < 0 ? args.axes[0] + rank : args.axes[0];
  std::vector<LongType> halfShape = src.shape;
  halfShape[static_cast<size_t>(axis)] /= 2;
  auto lower = aclFreshTensor(src.armType, halfShape);
  auto upper = aclFreshTensor(src.armType, halfShape);
  const unsigned int armAxis = static_cast<unsigned int>(rank - 1 - axis);
  const std::vector<arm_compute::ITensorInfo*> outInfos{lower->info(), upper->info()};
  const arm_compute::Status validation = arm_compute::NESplit::validate(src.tensor->info(), outInfos, armAxis);
  if (!validation) {
    lane.failed = true;
    return {};
  }
  auto fn = std::make_unique<arm_compute::NESplit>();
  const std::vector<arm_compute::ITensor*> outs{lower.get(), upper.get()};
  fn->configure(src.tensor.get(), outs, armAxis);
  if (!appendFunction(lane.ctx, std::move(fn), {src.tensor, lower, upper})) {
    lane.failed = true;
    return {};
  }
  return {AclValue(lower, src.armType, halfShape), AclValue(upper, src.armType, halfShape)};
}

// The monoid over `axes` of `mapped`, those axes kept as size 1.
// arm_compute::NEReductionOperation (SUM/PROD/MAX/MIN) reduces one axis at a
// time (a documented ACL limitation, confirmed by reduce_max.cpp's own
// sequential per-axis chain through temporary tensors); a multi-axis
// reduction is chained the same way here, descending so an already-reduced
// kept size-1 axis never shifts the armAxis computed for the next axis still
// to be reduced in the chain. ARG_IDX_MAX / ARG_IDX_MIN go
// through arm_compute::NEArgMinMaxLayer instead, single axis only (its own
// documented restriction), the dropped axis reshaped back to size 1 to
// present the same kept shape every other token works with.
std::vector<AclValue> tokenReduce(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& src = args.operands[0];
  const int rank = static_cast<int>(src.shape.size());
  std::vector<int> axes;
  axes.reserve(args.axes.size());
  for (int axis : args.axes) axes.push_back(axis < 0 ? axis + rank : axis);

  if (kernelspec::reduceMonoidIsIndex(args.monoid)) {
    if (axes.size() != 1 || !kernelspec::indexPickIsFirstExtreme(args.monoid)) {
      lane.failed = true;
      return {};
    }
    const int axis = axes.front();
    const unsigned int armAxis = static_cast<unsigned int>(rank - 1 - axis);
    const arm_compute::ReductionOperation op = args.monoid == ReduceMonoid::ARGMAX
                                                   ? arm_compute::ReductionOperation::ARG_IDX_MAX
                                                   : arm_compute::ReductionOperation::ARG_IDX_MIN;
    std::vector<LongType> dropped = src.shape;
    dropped.erase(dropped.begin() + axis);
    auto reducedOut = aclFreshTensor(arm_compute::DataType::S32, dropped);
    auto fn = std::make_unique<arm_compute::NEArgMinMaxLayer>();
    fn->configure(src.tensor.get(), armAxis, reducedOut.get(), op);
    if (!appendFunction(lane.ctx, std::move(fn), {src.tensor, reducedOut})) {
      lane.failed = true;
      return {};
    }
    std::vector<LongType> kept = src.shape;
    kept[static_cast<size_t>(axis)] = 1;
    AclValue out;
    if (!aclReshapeTo(lane.ctx, AclValue(reducedOut, arm_compute::DataType::S32, dropped), kept, &out)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(out);
  }

  arm_compute::ReductionOperation op;
  switch (args.monoid) {
    case ReduceMonoid::SUM:
      op = arm_compute::ReductionOperation::SUM;
      break;
    case ReduceMonoid::PROD:
      op = arm_compute::ReductionOperation::PROD;
      break;
    case ReduceMonoid::MAX:
      op = arm_compute::ReductionOperation::MAX;
      break;
    case ReduceMonoid::MIN:
      op = arm_compute::ReductionOperation::MIN;
      break;
    default:
      THROW_EXCEPTION("AclKernelExprLane: unknown reduction monoid");
      return {};
  }
  std::sort(axes.begin(), axes.end(), std::greater<int>());
  AclValue current = src;
  std::vector<LongType> shape = src.shape;
  for (int axis : axes) {
    const unsigned int armAxis = static_cast<unsigned int>(rank - 1 - axis);
    shape[static_cast<size_t>(axis)] = 1;
    auto dst = aclFreshTensor(src.armType, shape);
    auto fn = std::make_unique<arm_compute::NEReductionOperation>();
    fn->configure(current.tensor.get(), dst.get(), armAxis, op, /*keep_dims=*/true);
    if (!appendFunction(lane.ctx, std::move(fn), {current.tensor, dst})) {
      lane.failed = true;
      return {};
    }
    current = AclValue(dst, src.armType, shape);
  }
  return tokenValue(current);
}

// ACL's own K-contraction over the two operands CONTRACT presents, through
// arm_compute::NEGEMM. axes = {left K, right K}, each counted from the
// operand's end. The left operand's K axis is always -1 ([..., M, K]); the
// right operand's K axis is -2 for the canonical [..., K, N] layout (passed
// through as-is) or -1 for a K-last [..., N, K] tile, physically transposed
// first through NEPermute -- NEGEMM has no adjoint flag the way
// ANEURALNETWORKS_BATCH_MATMUL does, so this statement cannot defer the swap
// to a configure()-time flag the way MlxKernelExprLane's / NnapiKernelExprLane's
// tokenContract can. NEGEMM also accepts batched matrices; singleton leading
// dimensions in the central [B,M,K]/[B,K,N] presentation are not a rank-2 limit.
std::vector<AclValue> tokenContract(AclExprLane& lane, const AclTokenArgs& args) {
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -2 && args.axes[1] != -1)) {
    THROW_EXCEPTION("AclKernelExprLane: CONTRACT presented an axis pair this lane does not express");
    return {};
  }
  const AclValue& left = args.operands[0];
  const AclValue& right = args.operands[1];
  if (left.shape.size() < 2 || right.shape.size() < 2) {
    lane.failed = true;
    return {};
  }
  AclValue rightCanonical = right;
  if (args.axes[1] == -1) {
    if (!aclSwapLastTwo(lane.ctx, right, &rightCanonical)) {
      lane.failed = true;
      return {};
    }
  }
  // A HALF-storage CONTRACT row (registered below in aclTensorTable() as a
  // narrowing=STORAGE_ROUND tuple: left=right=HALF, compute=accumulator=
  // FLOAT32, result=HALF) reaches this token with its operands still in
  // native F16 storage: dispatchContractSignature (RowDispatch.cpp) sets a
  // prologue-less row's requested signature.left/right to the row's storage
  // dtype, so emitContract's leftPresentedWide/rightPresentedWide
  // (KernelTemplates.h) -- the only mechanism that would widen an operand
  // ahead of this token -- never fire for a bare matmul. NEGEMM.h's own
  // data-type table ties every operand (src0/src1/src2/dst) to one shared
  // dtype even with GEMMInfo::use_fp32_acc(true)/fp_mixed_precision(true) set
  // (arm_compute/function_info/GEMMInfo.h:101,123,131; those flags widen
  // NEGEMM's *internal* f16 accumulator, never `dst`'s storage), so a native
  // F16 NEGEMM could never hand this function's caller the FLOAT32-typed
  // accumulator every statement downstream of a CONTRACT token (epilogue
  // bias/activation maps, the row's own trailing e.narrow) requires -- this
  // lane computes every mapped/admitted statement in F32 (aclLaneComputes's
  // doc comment above). Widen through the same aclCastConvert/NECast
  // primitive tokenWiden uses, run the existing FLOAT32 NEGEMM path
  // unchanged, and let the row's trailing e.narrow(outputType)
  // (KernelTemplates.h's emitContract/emitWholeContract) round the FLOAT32
  // result back to HALF: the WIDEN -> FLOAT32 CONTRACT -> NARROW pipeline,
  // built once here. It needs no FP16 matrix-unit hardware: the device lists
  // HALF and BFLOAT16 as matrix-unit operand types because this pipeline takes
  // them onto the FLOAT32 NEGEMM (applyAclNeonDeviceFacts, DeviceClassFacts.cpp),
  // which is what contractExpandsFor (RowDispatchTemplates.h) asks of a HALF or
  // BFLOAT16 operand this table covers, so it admits on a device without
  // native FP16 too.
  AclValue leftCompute = left;
  AclValue rightCompute = rightCanonical;
  // BFLOAT16 widens through the identical aclCastConvert primitive, routed
  // through NEDepthConvertLayer rather than NECast (aclCastConvert's own
  // dispatch, aclLaneComputes's doc comment above): same WIDEN -> FLOAT32
  // CONTRACT -> NARROW pipeline as HALF immediately above, sharing
  // aclHalfContractSignature's template (aclBf16ContractSignature below).
  if (left.armType == arm_compute::DataType::F16 || left.armType == arm_compute::DataType::BFLOAT16) {
    if (!aclCastConvert(lane.ctx, left, arm_compute::DataType::F32, left.shape, &leftCompute)) {
      lane.failed = true;
      return {};
    }
  }
  if (rightCanonical.armType == arm_compute::DataType::F16 ||
      rightCanonical.armType == arm_compute::DataType::BFLOAT16) {
    if (!aclCastConvert(lane.ctx, rightCanonical, arm_compute::DataType::F32, rightCanonical.shape, &rightCompute)) {
      lane.failed = true;
      return {};
    }
  }
  const std::vector<LongType>& outShape = args.shape;
  auto dst = aclFreshTensor(lane.computeType, outShape);
  // aclStrictGemmInfo (armcomputeUtils): fast_math=false stated, not defaulted
  // (ADR-0184 decision 5's numerics list), and the validate call checks the
  // same GEMMInfo the configure below runs.
  const auto strictGemmInfo = sd::ops::platforms::aclStrictGemmInfo();
  const auto status = arm_compute::NEGEMM::validate(
      leftCompute.tensor->info(), rightCompute.tensor->info(), nullptr, dst->info(), 1.0f, 0.0f, strictGemmInfo);
  if (!status) {
    const std::string reason = "ACL25.04 NEGEMM physical tuple rejected before configure: " + status.error_description();
    THROW_EXCEPTION(reason.c_str());
  }
  auto fn = std::make_unique<arm_compute::NEGEMM>();
  fn->configure(leftCompute.tensor.get(), rightCompute.tensor.get(), nullptr, dst.get(), 1.0f, 0.0f, strictGemmInfo);
  if (!appendFunction(lane.ctx, std::move(fn), {leftCompute.tensor, rightCompute.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return tokenValue(AclValue(dst, lane.computeType, outShape));
}

std::vector<AclValue> AclExprLane::emitMappedCall(
    const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands) {
  // One vendor ABI interpreter. Central metadata has already projected and
  // constrained this reusable primitive region; no source op is visible here.
  if (call.api != "acl.neon.negemm" || call.revision != 2504 || call.entry != "NEGEMM" ||
      operands.size() != 2 || call.results.size() != 1 ||
      call.results[0].type != DataType::FLOAT32 || operands[0].armType != arm_compute::DataType::F32 ||
      operands[1].armType != arm_compute::DataType::F32)
    THROW_EXCEPTION("ACL mapped call has no matching versioned vendor ABI tuple");
  AclTokenArgs args;
  args.operands = operands;
  args.shape = call.results[0].shape;
  args.axes = {-1, -2};  // NEGEMM's canonical ABI, guaranteed by mapping constraints
  args.type = DataType::FLOAT32;
  return tokenContract(*this, args);
}

// PAD (TensorOp::PAD): operands[0] extended along its last axis with the resolved literal up to the last extent
// of args.shape, through arm_compute::NEPadLayer (constant mode, the high side of the innermost ACL dimension
// only: the operand's positions keep their place). ACL numbers dimensions innermost-first, so ND4J's last axis is
// ACL dimension 0, the first entry of the PaddingList. The fold masks the added positions to the pass identity, so
// the constant is never observed; only an expanded REDUCE asks for this token (admitGeometry).
std::vector<AclValue> tokenPad(AclExprLane& lane, const AclTokenArgs& args) {
  const AclValue& src = args.operands.at(0);
  const size_t rank = src.shape.size();
  if (rank < 1 || args.shape.size() != rank)
    THROW_EXCEPTION("ACL PAD presented a shape of another rank than its operand");
  const LongType held = src.shape.back();
  const LongType extent = args.shape.back();
  if (extent < held) THROW_EXCEPTION("ACL PAD presented a width narrower than its operand");
  if (extent == held) return tokenValue(src);
  // The literal in the carrier's own type, resolved exactly as aclLiteralFill resolves a FILL: an integral literal
  // is its central bit pattern, a floating one its value.
  const kernelspec::ExprLiteral literal = args.resolvedLiteral();
  const double resolved = !literal.integral ? literal.value
                          : src.armType == arm_compute::DataType::U8 ? (literal.bits != 0 ? 1.0 : 0.0)
                                                                      : static_cast<double>(static_cast<int32_t>(literal.bits));
  arm_compute::PixelValue pad;
  if (src.armType == arm_compute::DataType::F32) {
    pad = arm_compute::PixelValue(static_cast<float>(resolved));
  } else if (src.armType == arm_compute::DataType::S32) {
    pad = arm_compute::PixelValue(static_cast<int32_t>(resolved));
  } else if (src.armType == arm_compute::DataType::U8) {
    pad = arm_compute::PixelValue(static_cast<uint8_t>(resolved != 0.0 ? 1 : 0));
  } else {
    lane.failed = true;
    return {};
  }
  arm_compute::PaddingList padding(rank, arm_compute::PaddingInfo(0, 0));
  padding[0] = arm_compute::PaddingInfo(0, static_cast<uint32_t>(extent - held));
  auto dst = aclFreshTensor(src.armType, args.shape);
  auto fn = std::make_unique<arm_compute::NEPadLayer>();
  fn->configure(src.tensor.get(), dst.get(), padding, pad, arm_compute::PaddingMode::CONSTANT);
  if (!appendFunction(lane.ctx, std::move(fn), {src.tensor, dst})) {
    lane.failed = true;
    return {};
  }
  return tokenValue(AclValue(dst, src.armType, args.shape));
}

// Every TensorOp assignment this table makes is the SD_ACL_TENSOR_TRANSLATIONS list (AclLaneMetadata.h): the
// arm_compute function each emitted token translates to, the central READ / OFFSET / BELOW expansions, and the one
// token the vendor does not implement (WHEN). The operand-type, contraction and reduction declarations are
// declareAclTensorFacts (AclLaneMetadata.h), one definition shared with the checkable projection
// (AclLaneMetadata.cpp), with the evidence for each: why HALF and BFLOAT16 CONTRACT widen onto the FLOAT32 NEGEMM,
// why the quantized INT8 CONTRACT is the central CALIBRATED_CONTRACT/1 region (aclCalibratedAdmission /
// aclCalibratedCall below) and never a covers()/contracts() entry, NECast's verified round-trip matrix, and the
// reductions the library folds exactly as native.
const kernelspec::TensorLaneTable<AclExprLane>& aclTensorTable() {
  static const kernelspec::TensorLaneTable<AclExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<AclExprLane> lane;
#define SD_ACL_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, STATEMENT, VENDOR);
#define SD_ACL_EXPAND(OP) lane.expand(TensorOp::OP);
#define SD_ACL_TOKEN_REJECT(OP, REASON) lane.reject(TensorOp::OP, REASON);
    SD_ACL_TENSOR_TRANSLATIONS(SD_ACL_EMIT, SD_ACL_EXPAND, SD_ACL_TOKEN_REJECT)
#undef SD_ACL_EMIT
#undef SD_ACL_EXPAND
#undef SD_ACL_TOKEN_REJECT
    declareAclTensorFacts(lane);
    lane.seal(kernelspec::kEngineAcl);
    return lane;
  }();
  return table;
}

const kernelspec::KernelLane<AclExprLane>& aclKernelLane() {
  static const kernelspec::KernelLane<AclExprLane> lane{
      aclExprTable(), aclTensorTable(),
      // The one trait set (AclLaneMetadata.h / AclLaneMetadata.cpp): the checkable registration
      // (aclMetadataKernelLane) passes the same value. A DELEGATION lane with no native-region mechanism.
      aclLaneTraits(),
      // The one mapping list (AclLaneMetadata.h / AclLaneMetadata.cpp): the
      // checkable registration (aclMetadataKernelLane) passes the same.
      aclPrimitiveMappings()};
  return lane;
}

// Admission reads HasMappedProgramCall (KernelTemplates.h) to decide whether a
// lane's registered mappings are consulted at all (RowDispatchTemplates.h's
// contractRegions, admitSlot and program fingerprint). The checkable
// registration (AclLaneMetadata.cpp, which registers the same
// aclPrimitiveMappings()) must answer it exactly as this lane does; keep
// AclMetadataLane::emitMappedCall (AclLaneMetadata.h) mirroring
// AclExprLane::emitMappedCall's signature.
static_assert(kernelspec::HasMappedProgramCall<AclMetadataLane>::value ==
                  kernelspec::HasMappedProgramCall<AclExprLane>::value,
              "AclMetadataLane and AclExprLane disagree on HasMappedProgramCall; keep "
              "AclMetadataLane::emitMappedCall (AclLaneMetadata.h) mirroring AclExprLane::emitMappedCall");

// A stage whose output has zero elements writes nothing: RowDispatchTemplates.h
// emitStage returns before its io.write. On this whole-space lane that output is
// therefore still invalid after emitDispatch, and this binds each such output to
// a zero-extent tensor of its declared storage type. It does not go through
// tensorizedEmptyValue, which fills through aclConstantFill and so holds only
// F32/S32/U8, while this lane also stores HALF and BFLOAT16. aclConstantFill's
// own zero-count branch wraps a zero-extent aclFreshTensor the same way. ADR-0141
// keeps empty outputs as device no-ops; this is how this lane holds one. Only
// outputs whose static extents are all known, with a zero among them, are bound.
// Any other invalid output still fails at its caller. Both the real emission and
// probeEmission call it after emitDispatch, so admission and build agree.
void bindEmptyOutputs(AclExprLane& lane, const kernelspec::RowDispatch& dispatch) {
  for (size_t k = 0; k < lane.kernelOutputs.size() && k < dispatch.slot.outputs.size(); ++k) {
    if (lane.kernelOutputs[k].valid) continue;
    const auto& output = dispatch.slot.outputs[k];
    bool known = true, empty = false;
    for (LongType extent : output.shape) {
      if (extent < 0) known = false;
      if (extent == 0) empty = true;
    }
    if (!known || !empty) continue;
    const arm_compute::DataType code = dataTypeToArmCode(output.type);
    if (code == arm_compute::DataType::UNKNOWN) continue;
    lane.kernelOutputs[k] = AclValue(aclFreshTensor(code, output.shape), code, output.shape, output.type);
  }
}

}  // namespace

std::vector<std::shared_ptr<arm_compute::Tensor>> emitAclKernelExprSlot(
    const kernelspec::RowDispatch& dispatch, const AclKernelExprContext& ctx,
    const std::vector<AclKernelExprValue>& inputs,
    const std::vector<AclKernelExprOutput>& outputs, std::string& reason) {
  reason.clear();
  auto reject = [&](std::string why) -> std::vector<std::shared_ptr<arm_compute::Tensor>> {
    reason = std::move(why);
    return {};
  };
  if (!ctx.valid()) return reject("the ACL function sink is incomplete");
  if (inputs.size() != dispatch.slot.inputs.size())
    return reject("the slot has " + std::to_string(dispatch.slot.inputs.size()) + " inputs, the graph holds " +
                  std::to_string(inputs.size()) + " values");
  if (outputs.size() != dispatch.slot.outputs.size())
    return reject("the slot has " + std::to_string(dispatch.slot.outputs.size()) + " outputs, the graph holds " +
                  std::to_string(outputs.size()));

  AclExprLane lane;
  lane.ctx = ctx;
  // The ACL lane is a vendor op list: a primitive the vendor does not implement is declined here, and the slot
  // runs on another lane. Nothing is supplied and no native region runs.
  const kernelspec::RouteVerdict illegal = kernelspec::admitDispatch(lane, aclKernelLane(), dispatch);
  if (!illegal.empty()) return reject(illegal.text());
  for (size_t position = 0; position < inputs.size(); ++position) {
    const AclKernelExprValue& input = inputs[position];
    // `input.type` is the dtype of the array bound to the tensor. The lane types
    // the argument by the kernel operand, which for an equal-width bitcast is the
    // signed integer view of that array (ADR-0141 "A storage-view operand"). The
    // caller hands this lane a tensor already typed as the operand:
    // AclGraphBackend::buildFunctions reads a value held at another type through
    // its typed alias (AclFunctionGroup::TypedAlias -- a second tensor over the
    // SAME buffer, the one bit-exact retype this lane has), so a view reader and a
    // plain reader of one value never meet a mismatched tensor here, and the
    // array's bytes bind to the argument as those bits: nothing is converted. A
    // tensor that still arrives typed otherwise breaks that contract; it is
    // refused, never reinterpreted or converted by this lane.
    const kernelspec::SlotOperand& operand = dispatch.slot.inputs[position];
    if (!kernelspec::operandBindsLive(operand, input.type))
      return reject("an input array's dtype does not bind the kernel operand dtype");
    const arm_compute::DataType type = dataTypeToArmCode(operand.type);
    if (type == arm_compute::DataType::UNKNOWN) return reject("an input holds a type ACL does not represent");
    if (input.tensor == nullptr || input.tensor->info()->data_type() != type)
      return reject("an input tensor reaches the ACL lane typed otherwise than its kernel operand reads it; the "
                    "caller supplies the operand-typed tensor (a typed alias of the value's tensor when the "
                    "value is held at another type), so this is a caller contract violation, not a type to convert");
    lane.arguments.push_back(AclValue(input.tensor, type, input.shape, operand.type));
  }
  if (ctx.runtimeOperands.size() != dispatch.runtimeState.size())
    return reject("ACL runtime operand count differs from the central indexed ABI");
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
    const auto& descriptor = dispatch.runtimeState[state];
    const auto type = aclRuntimeOperandArmType(descriptor.type);
    if (type == arm_compute::DataType::UNKNOWN || ctx.runtimeOperands[state] == nullptr)
      return reject("ACL runtime operand has no exact allocated storage");
    lane.arguments.emplace_back(ctx.runtimeOperands[state], type, descriptor.shape, descriptor.type);
  }
  try {
    kernelspec::emitDispatch(lane, aclKernelLane(), dispatch);
    bindEmptyOutputs(lane, dispatch);
  } catch (const AclTensorRankLimit& e) {
    return reject(e.what());
  } catch (const AclCastTupleLimit& e) {
    return reject(e.what());
  }
  std::vector<std::shared_ptr<arm_compute::Tensor>> results;
  for (size_t o = 0; o < outputs.size(); ++o) {
    const auto& value = lane.kernelOutputs.at(o);
    // An output the plan elided (ADR-0141) needs no value: no boundary exposes it, so the backend binds no
    // tensor for it (a null result).
    if (!value.valid && !lane.failed && kernelspec::slotOutputElided(dispatch.slot, o)) {
      results.push_back(nullptr);
      continue;
    }
    // The output tensor holds the kernel operand's storage type: for an
    // equal-width bitcast the signed integer view of the live array, whose bytes
    // it is bound to unconverted. `outputs[o].type` is the live array's dtype and
    // must bind that operand.
    const kernelspec::SlotOperand& operand = dispatch.slot.outputs[o];
    if (lane.failed || !value.valid || value.shape != outputs[o].shape ||
        !kernelspec::operandBindsLive(operand, outputs[o].type) ||
        value.armType != dataTypeToArmCode(operand.type))
      return reject("ACL dispatch output does not match its declared shape/storage");
    results.push_back(value.tensor);
  }
  return results;
}

kernelspec::ProbeResult AclExprLane::probeEmission(const kernelspec::KernelLane<AclExprLane>& tables,
                                                    const kernelspec::RowDispatch& dispatch) {
  kernelspec::ProbeResult result;
  result.available = true;
  try {
    kernelspec::RowDispatch probe = dispatch;
    // dispatchKernelOf, not a hand-copied slot.inputs loop: the same reason
    // OpenVinoExprLane::probeEmission and OneDnnExprLane::probeEmission use
    // it -- it is the one place that already knows kernel.inputs is
    // slot.inputs + runtimeState (RowDispatchStages.cpp's dispatchKernelOf),
    // exactly the order emitAclKernelExprSlot above builds `lane.arguments`
    // in (slot inputs, then ctx.runtimeOperands per runtimeState).
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(probe, tables);

    AclExprLane lane;
    std::vector<AclKernelExprFunction> disposableSink;
    lane.ctx.sink = &disposableSink;
    for (const auto& input : kernel.inputs) {
      const arm_compute::DataType type = dataTypeToArmCode(input.type);
      if (type == arm_compute::DataType::UNKNOWN) {
        result.rejection = "ACL probe: an input holds a type ACL does not represent";
        return result;
      }
      lane.arguments.push_back(AclValue(aclFreshTensor(type, input.shape), type, input.shape, input.type));
    }

    // The SAME generic entry emitAclKernelExprSlot calls above -- every
    // statement this row's admitted graph reaches configures exactly the
    // arm_compute::IFunction it would for a real island, into
    // `disposableSink`, never run() and never reaching a device.
    kernelspec::emitDispatch(lane, tables, probe);
    bindEmptyOutputs(lane, probe);

    if (lane.failed) {
      result.rejection = "ACL probe: a real tensor/function build failed";
      return result;
    }
    for (size_t o = 0; o < probe.slot.outputs.size(); ++o) {
      const AclValue& value = lane.kernelOutputs.at(o);
      if (!value.valid && kernelspec::slotOutputElided(probe.slot, o)) continue;  // ADR-0141: needs no value
      if (!value.valid || value.shape != probe.slot.outputs[o].shape ||
          value.armType != dataTypeToArmCode(probe.slot.outputs[o].type)) {
        result.rejection = "ACL probe: dispatch output does not match its declared shape/storage";
        return result;
      }
    }
  } catch (const AclTensorRankLimit& e) {
    // Hard vendor-library ABI limit (arm_compute::MAX_DIMS == 6), not a defect in the lane.
    result.verdict = kernelspec::RouteVerdict::libraryLimit("ACL_MAX_DIMS", e.what());
  } catch (const AclCastTupleLimit& e) {
    // Hard vendor-library cast tuple limit (ACL v25.04 CpuCastKernel::validate), not a defect in the lane.
    result.verdict = kernelspec::RouteVerdict::libraryLimit("ACL_CAST_TUPLE", e.what());
  } catch (const std::exception& e) {
    result.rejection = std::string("real emission threw: ") + e.what();
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  return result;
}

// The checkable twin (AclMetadataLane, registered through
// registerCheckableLaneTables in AclLaneMetadata.cpp) delegates its probe to
// the real lane's own probeEmission above, against the real tables
// (aclKernelLane()) -- never the metadata tables passed in here, which carry
// no arm_compute tensor or function to configure (NnapiMetadataLane's
// delegation to NnapiExprLane::probeEmission, and CpuMetadataLane's /
// VulkanMetadataLane's to their own emission lane, are the same shape). The
// planner-visible kEngineAcl registration registers the real lane
// (registerLaneTables(kEngineAcl, &aclKernelLane) in this file). The caller
// (probeRowEmission) already holds the per-thread ProbeDepthScope, so the
// re-admission emitDispatch performs inside cannot open a second probe.
kernelspec::ProbeResult AclMetadataLane::probeEmission(const kernelspec::KernelLane<AclMetadataLane>&,
                                                       const kernelspec::RowDispatch& dispatch) {
  AclExprLane real;
  return real.probeEmission(aclKernelLane(), dispatch);
}

// The checkable twin (registered through registerCheckableLaneTables,
// AclLaneMetadata.cpp) must answer HasProbeEmission exactly as this lane does,
// so the twin and the emitter agree; keep AclMetadataLane::probeEmission
// (AclLaneMetadata.h) mirroring AclExprLane::probeEmission's signature.
static_assert(kernelspec::HasProbeEmission<AclMetadataLane>::value ==
                  kernelspec::HasProbeEmission<AclExprLane>::value,
              "AclMetadataLane and AclExprLane disagree on HasProbeEmission; keep "
              "AclMetadataLane::probeEmission (AclLaneMetadata.h) mirroring AclExprLane::probeEmission");

// ─── calibrated INT8 delegation (central CALIBRATED_CONTRACT/1) ───────────
//
// The lane's NEGEMMLowpMatrixMultiplyCore vendor binding (aclPrimitiveMappings'
// "CALIBRATED_CONTRACT/1" mapping) is selected through the central
// calibrated-contraction projection, exactly as NnapiKernelExprLane.cpp's
// own CALIBRATED_CONTRACT/1 CONV_2D binding is (nnapiCalibratedAdmission/
// nnapiCalibratedCall) -- never by classifying an op name. Unlike NNAPI's
// CONV_2D, which accepts the row's dense FLOAT32/HALF activation directly
// (a documented NNAPI hybrid-quantization configuration), ACL's
// NEGEMMLowpMatrixMultiplyCore has no floating-point operand row at all
// (NEGEMMLowpMatrixMultiplyCore.h's own data-type table: every `a`/`b` entry
// is QASYMM8/QASYMM8_SIGNED/QSYMM8[_PER_CHANNEL]) -- so this binding
// quantizes the activation itself, with the row's own finalized
// calibration.activationScale (arm_compute::NEQuantizationLayer, F32/F16 ->
// QASYMM8_SIGNED; NEQuantizationLayer.h's table), runs the integer GEMM with
// a per-channel fixed-point output stage (AsymmHelpers.h's
// calculate_quantized_multipliers, fed the filter's own per-channel
// AffineQuantization), and dequantizes the QASYMM8_SIGNED result back to the
// row's declared storage with calibration.outputScale
// (arm_compute::NEDequantizationLayer, QASYMM8_SIGNED -> F32/F16;
// NEDequantizationLayer.h's table). Every one of those three vendor
// primitives is bit-for-bit exact for its documented conversion (a NEON
// quantize/dequantize is an affine transform, not an approximated
// transcendental), so this pipeline needs no NumericsPermission gate.
namespace {

// One resolution attempt of the central calibrated region against this
// lane's own registered mappings. Empty reason = resolved. The exact
// sequence aclCalibratedCall's emitter re-resolves, so admission and
// emission can never disagree about which row is calibrated.
std::string aclCalibratedRejection(const kernelspec::RowDispatch& dispatch, kernelspec::ResolvedProgramCall* out) {
  if (!dispatch.hasProgram())
    return dispatch.nativeReason.empty() ? std::string("the row has no primitive program") : dispatch.nativeReason;
  const kernelspec::CalibratedContractionContract contract = kernelspec::describeCalibratedContraction(dispatch);
  if (!contract.supported()) return contract.reason;
  const kernelspec::DispatchProgramMetadata region = kernelspec::calibratedContractionMetadata(dispatch);
  kernelspec::ResolvedProgramCall call;
  std::string rejection;
  const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
  const kernelspec::DeviceProfile& device = active != nullptr ? *active : dispatch.slot.device;
  kernelspec::resolveProgramRegionMapping(region, dispatch.compute, dispatch.storage, device, dispatch.slot.inputs,
                                          dispatch.slot.outputs, aclKernelLane().mappings, call, rejection);
  if (call.api.empty()) return rejection.empty() ? std::string("the calibrated mapping did not resolve") : rejection;
  if (out != nullptr) *out = call;
  return "";
}

}  // namespace

std::string aclCalibratedAdmission(const kernelspec::RowDispatch& dispatch) {
  return aclCalibratedRejection(dispatch, nullptr);
}

std::shared_ptr<arm_compute::Tensor> aclCalibratedCall(const kernelspec::RowDispatch& dispatch,
                                                       NDArray* packedWeights, const AclKernelExprValue& activation,
                                                       const AclKernelExprContext& ctx, std::string& reason) {
  reason.clear();
  if (!ctx.valid()) { reason = "the ACL function sink is incomplete"; return nullptr; }
  if (packedWeights == nullptr) { reason = "calibrated emission needs its immutable packed-weight operand"; return nullptr; }
  kernelspec::ResolvedProgramCall call;
  reason = aclCalibratedRejection(dispatch, &call);
  if (!reason.empty()) return nullptr;
  if (call.route != kernelspec::ProgramRoute::DELEGATE || call.api != "acl.neon.negemmlowp" ||
      call.results.size() != 1 || call.inputs.size() != 2) {
    reason = "the resolved calibrated call is not this lane's versioned NEGEMMLowpMatrixMultiplyCore ABI";
    return nullptr;
  }
  const kernelspec::CalibratedContractionContract contract = kernelspec::describeCalibratedContraction(dispatch);
  if (!contract.supported()) { reason = contract.reason; return nullptr; }
  const kernelspec::CalibratedWeights weights = kernelspec::convertCalibratedWeights(contract, packedWeights);
  if (!weights.supported()) { reason = weights.reason; return nullptr; }

  const arm_compute::DataType activationArmType = dataTypeToArmCode(activation.type);
  if (activationArmType != arm_compute::DataType::F32 && activationArmType != arm_compute::DataType::F16) {
    reason = "the calibrated activation operand holds a type ACL cannot quantize";
    return nullptr;
  }

  // 1. Quantize the dense activation: F32/F16 -> QASYMM8_SIGNED, target scale
  // is the row's own finalized calibration.activationScale (zero point 0,
  // symmetric -- CalibratedContractionContract::activation's own contract).
  arm_compute::TensorInfo activationQuantInfo(
      toArmShape(activation.shape), 1, arm_compute::DataType::QASYMM8_SIGNED,
      arm_compute::QuantizationInfo(contract.calibration.activationScale, 0));
  auto activationInt8 = std::make_shared<arm_compute::Tensor>();
  activationInt8->allocator()->init(activationQuantInfo);
  activationInt8->allocator()->allocate();
  {
    const auto status = arm_compute::NEQuantizationLayer::validate(activation.tensor->info(), activationInt8->info());
    if (!status) {
      reason = "ACL25.04 NEQuantizationLayer physical tuple rejected before configure: " + status.error_description();
      return nullptr;
    }
    auto fn = std::make_unique<arm_compute::NEQuantizationLayer>();
    fn->configure(activation.tensor.get(), activationInt8.get());
    if (!appendFunction(ctx, std::move(fn), {activation.tensor, activationInt8})) {
      reason = "ACL25.04 NEQuantizationLayer append failed";
      return nullptr;
    }
  }

  // 2. The per-output-channel filter, converted once
  // (kernelspec::convertCalibratedWeights) from the immutable packed GGML
  // bytes: its logical layout is [N, K] row-major (CalibratedWeights::filter's
  // own doc comment), transposed here -- a one-time host loop over a baked
  // constant, not a runtime primitive -- into the [K, N] physical layout this
  // GEMM's `b` operand needs, the same canonical K-last-on-the-left/
  // K-first-on-the-right convention tokenContract's aclSwapLastTwo
  // establishes for the dense path. QSYMM8_PER_CHANNEL's channel axis is
  // fixed to N (the vendor's own per-output-channel GEMMLowp convention; its
  // QuantizationInfo constructor takes no explicit axis).
  const LongType k = contract.k;
  const LongType n = contract.n;
  std::vector<int8_t> filterKN(static_cast<size_t>(k) * static_cast<size_t>(n));
  for (LongType nn = 0; nn < n; ++nn)
    for (LongType kk = 0; kk < k; ++kk)
      filterKN[static_cast<size_t>(kk) * static_cast<size_t>(n) + static_cast<size_t>(nn)] =
          weights.filter[static_cast<size_t>(nn) * static_cast<size_t>(k) + static_cast<size_t>(kk)];
  arm_compute::TensorInfo filterInfo(toArmShape({k, n}), 1, arm_compute::DataType::QSYMM8_PER_CHANNEL,
                                     arm_compute::QuantizationInfo(weights.filterQuant.scales));
  auto filterTensor = std::make_shared<arm_compute::Tensor>();
  filterTensor->allocator()->init(filterInfo);
  filterTensor->allocator()->allocate();
  std::memcpy(filterTensor->buffer(), filterKN.data(), filterKN.size() * sizeof(int8_t));

  // 3. The integer GEMM itself, with a per-channel fixed-point output stage
  // straight to QASYMM8_SIGNED (no separate NEGEMMLowpOutputStage pass): `c`
  // is nullptr -- the packed contraction carries no bias term
  // (CalibratedWeights::bias's own doc comment) -- never a zero bias tensor.
  arm_compute::QuantizationInfo activationQuant(contract.calibration.activationScale, 0);
  arm_compute::QuantizationInfo filterQuant(weights.filterQuant.scales);
  arm_compute::QuantizationInfo outputQuant(contract.calibration.outputScale, 0);
  arm_compute::GEMMLowpOutputStageInfo stage;
  stage.type = arm_compute::GEMMLowpOutputStageType::QUANTIZE_DOWN_FIXEDPOINT;
  stage.is_quantized_per_channel = true;
  stage.output_data_type = arm_compute::DataType::QASYMM8_SIGNED;
  stage.gemmlowp_offset = 0;
  stage.gemmlowp_min_bound = -kernelspec::kCalibratedResultInteriorMax;
  stage.gemmlowp_max_bound = kernelspec::kCalibratedResultInteriorMax;
  {
    const auto status =
        arm_compute::quantization::calculate_quantized_multipliers(activationQuant, filterQuant, outputQuant, stage);
    if (!status) {
      reason = "ACL25.04 calculate_quantized_multipliers rejected: " + status.error_description();
      return nullptr;
    }
  }
  arm_compute::GEMMInfo gemmInfo = sd::ops::platforms::aclStrictGemmInfo();
  gemmInfo.set_gemmlowp_output_stage(stage);
  arm_compute::TensorInfo resultQuantInfo(toArmShape(contract.resultShape), 1, arm_compute::DataType::QASYMM8_SIGNED,
                                          outputQuant);
  auto resultInt8 = std::make_shared<arm_compute::Tensor>();
  resultInt8->allocator()->init(resultQuantInfo);
  resultInt8->allocator()->allocate();
  {
    const auto status = arm_compute::NEGEMMLowpMatrixMultiplyCore::validate(
        activationInt8->info(), filterTensor->info(), nullptr, resultInt8->info(), gemmInfo);
    if (!status) {
      reason = "ACL25.04 NEGEMMLowpMatrixMultiplyCore physical tuple rejected before configure: " +
               status.error_description();
      return nullptr;
    }
    auto fn = std::make_unique<arm_compute::NEGEMMLowpMatrixMultiplyCore>();
    fn->configure(activationInt8.get(), filterTensor.get(), nullptr, resultInt8.get(), gemmInfo);
    if (!appendFunction(ctx, std::move(fn), {activationInt8, filterTensor, resultInt8})) {
      reason = "ACL25.04 NEGEMMLowpMatrixMultiplyCore append failed";
      return nullptr;
    }
  }

  // 4. Dequantize back to the row's own declared dense storage
  // (dispatch.storage), with the finalized calibration.outputScale --
  // the row-visible boundary stays dense float, exactly as the central
  // region's own computeTypes/storageTypes ({FLOAT32, HALF}) declare.
  const arm_compute::DataType resultArmType = dataTypeToArmCode(dispatch.storage);
  if (resultArmType != arm_compute::DataType::F32 && resultArmType != arm_compute::DataType::F16) {
    reason = "the calibrated row declares a dense result type ACL cannot dequantize to";
    return nullptr;
  }
  auto result = aclFreshTensor(resultArmType, contract.resultShape);
  const auto status = arm_compute::NEDequantizationLayer::validate(resultInt8->info(), result->info());
  if (!status) {
    reason = "ACL25.04 NEDequantizationLayer physical tuple rejected before configure: " + status.error_description();
    return nullptr;
  }
  auto fn = std::make_unique<arm_compute::NEDequantizationLayer>();
  fn->configure(resultInt8.get(), result.get());
  if (!appendFunction(ctx, std::move(fn), {resultInt8, result})) {
    reason = "ACL25.04 NEDequantizationLayer append failed";
    return nullptr;
  }
  return result;
}

namespace {
// ADR-0141/ADR-0141-addendum (RowDispatch.h): registers aclKernelLane()'s
// ExprLaneTable/TensorLaneTable with the registry the ONE central dispatcher
// reads (kernelspec::registerLaneTables -> erasedAdmit/erasedExprPrimitive/
// erasedTensorPrimitive/erasedSuppliesType/erasedTraits function pointers).
// Every caller that needs to know what this lane can translate -- admission,
// emission, or a cross-lane report -- goes through that one registry entry,
// never a per-lane reimplementation here.
const bool kAclLaneTablesRegistered =
    kernelspec::registerLaneTables(kernelspec::kEngineAcl, &aclKernelLane);
}  // namespace

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE
