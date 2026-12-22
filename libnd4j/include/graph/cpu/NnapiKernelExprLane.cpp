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
// NNAPI lane of the KernelExpr meta emitter (ADR-0141): an admitted
// elementwise slot is generated from its KernelSpec body by
// kernelspec::emitKernelExprMap, and this file only supplies the
// ANeuralNetworksOperationType for each ExprOp and tensor token, and the
// ANeuralNetworksModel plumbing (operand/operation creation) every statement
// writes through (NnapiKernelExprContext).
//
// Unlike MLX's mx::array, an NNAPI operand index does not self-describe its
// dtype or shape (the model-building API has no operand-type query), so this
// lane's Value (NnapiValue) carries both alongside the index, and every
// public entry point here takes the caller's dtype/shape (NnapiKernelExprValue)
// rather than reading them off an opaque handle.
//
// Parity is ADR-0184 decision 5's: an admitted cell is bit-exact against
// native, or held to the bound centrally declared for this engine and dtype
// (ContractionUlpBounds.h / TranscendentalUlpBounds.h); the NNAPI spec lets an
// accelerator differ from the CPU reference by more than a few ulps, which is
// why a cell this lane cannot hold to one of those declines instead, and why
// the translation never asks for fp16 relaxation. It is the vendor op list of a
// DELEGATION lane (ADR-0184, kernelspec/DelegationVendorOpList.h): the
// ANEURALNETWORKS_* operations NNAPI implements, each named in
// SD_NNAPI_EXPR_TRANSLATIONS / SD_NNAPI_TENSOR_TRANSLATIONS
// (NnapiLaneMetadata.h), a stated reason for each token NNAPI implements no
// operation for, and the central automatic translation onto them. It states no
// composition of its own: an unlisted composite whose one central composition
// (KernelExprMath.cpp) reaches only listed ops is derived by the table's seal()
// and reported as DELEGATION_COMPOSED. It supplies no native region
// (NNAPI's public API has no custom-operation or extension point to splice host
// code into a compiled ANeuralNetworksModel, and vendor extensions --
// ANeuralNetworksModel_getExtensionOperandType -- are driver-registered, not
// something this framework controls) and re-implements no op: a slot reaching a
// rejected op is declined and runs on another lane. The evidence for each
// assignment lives next to the one list both this file and
// NnapiLaneMetadata.cpp expand; in short:
//   - ADD/SUB/MUL/DIV, NEG/ABS/SQRT/FLOOR, the six comparisons, AND/OR/NOT,
//     SELECT and STORAGE_ROUND's castable cases map to the matching
//     ANEURALNETWORKS_* operation. A floating ADD/SUB is admitted under NNAPI's
//     VENDOR_DECIDES contraction policy (admitNnapiSum), and a DIV over
//     TENSOR_INT32 is declined (admitDivNotIntegral): the NDK documents it as
//     floor division where native's truncates toward zero, and the correction
//     needs INT32 overflow semantics NNAPI leaves unspecified.
//   - EXP, LOG, SIN, POW and TANH have a direct NNAPI operation code each
//     (ANEURALNETWORKS_EXP/LOG/SIN/POW/TANH), but every one of those runs on
//     whichever vendor driver Android selects for the model (Hexagon DSP /
//     Mali / Adreno GPU / a dedicated NPU / NNAPI's own CPU reference), with
//     no source available to inspect and no bit-for-bit check against
//     native's sd_exp/sd_log/sd_sin/sd_pow/sd_tanh -- a strictly weaker
//     verification position than ACL's single, inspectable NEON tree. They are
//     the one named special case of ADR-0184 (a non-correctly-rounded
//     transcendental leaf), ADMIT()'d (kexprNnapiTranscendental for
//     EXP/LOG/SIN/TANH, kexprArith's ExprOp::POW case) under
//     admitNnapiTranscendental<LANE> (NnapiLaneMetadata.h), which admits every
//     FLOAT32 compute: the vendor's accuracy is a parity-test tolerance
//     (NumericsPermission.h), never a decline. TANH is a vendor operation like the
//     other four and the vendor op list names it. COS and TAN have no operation
//     code, so composeCos/composeTan reach SIN and derive their outcome from it.
//   - MIN/MAX compose (KernelExprMath's composeMinTernary/composeMaxTernary)
//     into native's sd_min/sd_max ternaries over this lane's CMP and SELECT
//     statements: native's NaN rule is POSITION-ASYMMETRIC (sd_max(NaN,5)==5
//     but sd_max(5,NaN)==NaN -- see AclKernelExprLane.cpp's identical
//     finding), and ANEURALNETWORKS_MINIMUM/MAXIMUM's own reference does not
//     pin down a required NaN-propagation rule at all, so every vendor driver
//     is free to diverge from native (and from each other) on NaN inputs.
//   - FMOD and the six bitwise ops have no operation code (and ROTL/ROTR are
//     expanded centrally over the bitwise ops before any walk): FMOD's only
//     candidate form, x - y * TRUNC(x / y), computes the quotient in this
//     lane's own floating-point type first, which is numerically unsound once
//     |x| is several orders of magnitude above |y| (the rounded quotient then
//     differs from the true integer quotient by more than the remainder's
//     own magnitude, corrupting the result, not merely its last bit) --
//     libm's real fmod avoids this with bit-level exponent extraction this
//     ExprGraph has no primitive for. ANEURALNETWORKS_LOGICAL_AND/OR/NOT
//     take TENSOR_BOOL8 only, so they carry the boolean AND/OR/NOT and never
//     the integer BIT_AND/BIT_OR/BIT_NOT on this lane's INT32 carrier. FMOD
//     and every bitwise op is a stated reject.
//   - POSITION_WORD (the Philox counter's full flat index, consumed by a mixing
//     network the vendor does not implement), BOUNDED_LOOP and BITCAST are
//     stated rejects too: ANEURALNETWORKS_WHILE is a model-level construct over
//     subgraph models, and ANEURALNETWORKS_CAST converts values, never bits.
//     OUTPUT_COORD and REDUCE_POSITION are model constants like FILL: NNAPI has
//     no range, iota or coordinate operation, but a coordinate is a function of
//     the extents alone, so kexprOutputCoord / kexprReduceOrdinal write the exact
//     TENSOR_INT32 / TENSOR_FLOAT32 integer values into the model as an operand
//     value (ANeuralNetworksModel_setOperandValue), a named operand and not an
//     op computed here.
//   - CEIL (composeCeil: -FLOOR(-x)), RINT (composeRintHalfEven: FLOOR only,
//     the even tie read as floor(whole / 2) * 2 == whole -- a reach into the
//     rejected FMOD would be a wall), LOG1P (composeLog1p: the
//     Kahan-compensated x * LOG(1 + x) / ((1 + x) - 1), not the naive
//     LOG(1 + x), which would lose every bit of x to cancellation once
//     1 + x rounds to 1.0), COS/TAN (composeCos: SIN(x + pi/2);
//     composeTan: SIN / COS), ROUND/ERF/ERFC, TRUNC, EXPM1, ATAN/ASIN/ACOS/
//     ATAN2, SINH/COSH/EXP_SCALED and ASINH/ACOSH/ATANH are left unassigned:
//     each composition (KernelExprMath.cpp) reaches only ops this table maps
//     (FLOOR/LOG/SIN/EXP and the arithmetic, comparison and SELECT
//     statements), so seal() derives COMPOSE (checkExprLane walks the
//     fully-expanded composed body and calls legality() on every node).
//     LGAMMA, DIGAMMA and POLYGAMMA derive COMPOSE the same way: their
//     compositions reach only FLOOR, RINT, SIN, COS, TAN, LOG, ABS and the
//     mapped arithmetic, comparisons and SELECT. REMAINDER, MUL_HI, IGAMMA
//     and IGAMMAC reach a rejected op (FMOD / BIT_AND and SHR / BOUNDED_LOOP
//     depending on the op), so seal() derives a reject for each: a slot
//     reaching one runs on another lane.
//   - DIV declines (admitDivNotIntegral) an INTEGRAL invocation, independent of
//     the composition question above: ANEURALNETWORKS_DIV on TENSOR_INT32 is
//     documented floor division (NeuralNetworksTypes.h), KernelExpr's
//     two's-complement integral DIV truncates toward zero, and the floor-to-
//     truncation correction needs INT32 multiply and subtract overflow
//     semantics NNAPI leaves unspecified, so no bit-exact integral quotient is
//     delegated.
//   - READ is the central structural expansion (KernelTemplates.h expandRead)
//     over this lane's PERMUTE (TRANSPOSE), PREFIX (RESHAPE + SLICE), RESHAPE
//     and BROADCAST (TILE). IOTA is the model constant of exact integer
//     positions (tokenIota: NNAPI has no range, iota or arange operation), and
//     BELOW and OFFSET are the central expansions over it, the vendor's own
//     ADD / MUL / LESS operations doing their arithmetic.
//   - TAKE carries the index-read family (gather, gather_nd, embedding_lookup,
//     legacy_pull_rows), whose address program is
//     kernelspec::planKernelExprMap's, shared by every lane; TAKE is
//     ANEURALNETWORKS_EMBEDDING_LOOKUP over the
//     stream as [N, 1] rows, since Tensor G3 compiles ANEURALNETWORKS_GATHER
//     for no operand type. A stacked table's address needs the integral DIV
//     this lane declines (above), so a stacked index read declines.
//   - REDUCE translates to ANEURALNETWORKS_REDUCE_SUM / PROD / MAX / MIN and
//     ANEURALNETWORKS_ARGMAX / ARGMIN, but the NDK documents no fold order, no
//     NaN rule and no tie rule for any of them (and no TENSOR_INT32 tuple for the
//     first four), so each (monoid, type) pair whose native rule the vendor does
//     not provably reproduce declines at admission as table data
//     (declareNnapiTensorFacts), with the rule it breaks.
//   - Nothing here supplies a native kernel or runs a native region, and the
//     only compositions are the derived ones stated above (unlisted composites
//     whose central composition reaches only listed ops; reported as
//     DELEGATION_COMPOSED): NNAPI's public API (ANeuralNetworksModel_addOperation over the fixed
//     ANEURALNETWORKS_* enum) has no custom-op/extension point a framework can
//     use to splice host-side native code into a compiled model, so this lane's
//     LaneTableTraits::nativeRegions stays nullptr, and the segment split around
//     a slot this lane declines is the backend graph's own (the NNAPI-compiled
//     partitions on either side stay compiled; the slot runs on another lane).
//     Central admission requires every slot in a candidate range to resolve
//     (TRANSLATED or COMPOSED); a range reaching a rejected op is declined.
//     Gather-containing fused ranges retain the central split-before-seal rule.
//
// NNAPI's own ANEURALNETWORKS_SOFTMAX / ANEURALNETWORKS_LOCAL_RESPONSE_
// NORMALIZATION atomics are deliberately not used for normalization rows
// either -- the same architectural choice MlxKernelExprLane makes for
// mx::softmax -- so a normalization row's program lowers through this
// lane's REDUCE/MAP statements (prologue -> REDUCE passes -> epilogue), the
// same tables every other row uses, chosen only by the central dispatcher.
//

#include <config.h>

#if HAVE_NNAPI

#include <graph/cpu/NnapiKernelExprLane.h>
#include <graph/kernelspec/NnapiLaneMetadata.h>

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <graph/DspDiagnostics.h>
#include <graph/dispatch/CalibratedContractionSlot.h>
#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NnapiElements.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>
#include <system/common.h>
#include <types/bfloat16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

using kernelspec::ExprNode;
using kernelspec::ExprOp;
using kernelspec::ReduceMonoid;

// ── NNAPI model-building primitives ─────────────────────────────────────────
//
// NnapiGraphBackend::buildModel threads its own `nextOperand` counter and
// `vectorStorage`-style persistent pools the same way; these free functions
// are this lane's own small, self-contained equivalents (not a reach into
// buildModel's private, function-local lambdas), so this file adds no new
// coupling between the two translation units.

// NNAPI's own OperandCode (a plain int32_t, not an enum class) as the
// vendor-agnostic ElementKind -> vendor table (kernelspec/NnapiElements.h,
// VendorElementMap, ADR-0154), shared with NnapiGraphBackend.cpp's
// toNnapiOperandType instead of each TU keeping its own copy.
int32_t dataTypeToNnapiCode(DataType type) { return kernelspec::nnapiStorageElements()(type); }

// dataTypeToNnapiCode's reverse over the same table: the type an operand code holds, UNKNOWN for a code the table
// does not map. The table maps each of FLOAT32, HALF, INT32 and BOOL to a code of its own (BOOL is
// TENSOR_BOOL8), so the answer is exact.
DataType nnapiCodeHolds(int32_t code) { return kernelspec::nnapiStorageElements().dataTypeOf(code); }

bool addFreshOperand(const NnapiKernelExprContext& ctx, int32_t typeCode, const std::vector<uint32_t>& dims,
                      uint32_t* outIdx) {
  if (!ctx.valid()) return false;
  ANeuralNetworksOperandType type{};
  type.type = typeCode;
  type.dimensionCount = static_cast<uint32_t>(dims.size());
  type.dimensions = dims.empty() ? nullptr : dims.data();
  type.scale = 0.0f;
  type.zeroPoint = 0;
  if (ANeuralNetworksModel_addOperand(ctx.model, &type) != ANEURALNETWORKS_NO_ERROR) return false;
  *outIdx = (*ctx.nextOperand)++;
  return true;
}

bool addInt32Scalar(const NnapiKernelExprContext& ctx, int32_t value, uint32_t* outIdx) {
  if (!addFreshOperand(ctx, ANEURALNETWORKS_INT32, {}, outIdx)) return false;
  ctx.int32Pool->push_back({value});
  return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.int32Pool->back().data(), sizeof(int32_t)) ==
         ANEURALNETWORKS_NO_ERROR;
}

bool addBoolScalar(const NnapiKernelExprContext& ctx, bool value, uint32_t* outIdx) {
  if (!addFreshOperand(ctx, ANEURALNETWORKS_BOOL, {}, outIdx)) return false;
  ctx.boolPool->push_back({static_cast<uint8_t>(value ? 1 : 0)});
  return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.boolPool->back().data(), sizeof(uint8_t)) ==
         ANEURALNETWORKS_NO_ERROR;
}

// A TENSOR_INT32 constant of `dims` holding `values` in C order.
bool addInt32Constant(const NnapiKernelExprContext& ctx, const std::vector<uint32_t>& dims,
                      std::vector<int32_t> values, uint32_t* outIdx) {
  if (!addFreshOperand(ctx, ANEURALNETWORKS_TENSOR_INT32, dims, outIdx)) return false;
  ctx.int32Pool->push_back(std::move(values));
  return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.int32Pool->back().data(),
                                              ctx.int32Pool->back().size() * sizeof(int32_t)) ==
         ANEURALNETWORKS_NO_ERROR;
}

bool addInt32Vector(const NnapiKernelExprContext& ctx, const std::vector<int32_t>& values, uint32_t* outIdx) {
  return addInt32Constant(ctx, {static_cast<uint32_t>(values.size())}, values, outIdx);
}

// A FILL constant: `dims`'s element count of `value`, in `typeCode`.
// TENSOR_FLOAT32 / TENSOR_INT32 are this lane's two compute types
// (kexprConstant's lane.computeCode); TENSOR_BOOL8 is additionally needed by
// kexprCompare below to rebuild a truthy() literal in a raw BOOL predicate's
// own type (KernelExprMapInput::rawTruthiness bypasses WIDEN for it, so it
// never becomes lane.computeCode the way every other operand does) -- it
// reuses ctx.boolPool exactly as addBoolScalar does for a scalar BOOL.
bool addConstantFill(const NnapiKernelExprContext& ctx, int32_t typeCode, const std::vector<uint32_t>& dims,
                     double value, uint32_t* outIdx) {
  if (!addFreshOperand(ctx, typeCode, dims, outIdx)) return false;
  LongType count = 1;
  for (uint32_t d : dims) count *= static_cast<LongType>(d);
  if (count <= 0) count = 1;
  if (typeCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    ctx.floatPool->push_back(std::vector<float>(static_cast<size_t>(count), static_cast<float>(value)));
    return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.floatPool->back().data(),
                                                ctx.floatPool->back().size() * sizeof(float)) ==
           ANEURALNETWORKS_NO_ERROR;
  }
  if (typeCode == ANEURALNETWORKS_TENSOR_INT32) {
    ctx.int32Pool->push_back(std::vector<int32_t>(static_cast<size_t>(count), static_cast<int32_t>(value)));
    return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.int32Pool->back().data(),
                                                ctx.int32Pool->back().size() * sizeof(int32_t)) ==
           ANEURALNETWORKS_NO_ERROR;
  }
  if (typeCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    ctx.boolPool->push_back(std::vector<uint8_t>(static_cast<size_t>(count), static_cast<uint8_t>(value != 0.0 ? 1 : 0)));
    return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.boolPool->back().data(),
                                                ctx.boolPool->back().size() * sizeof(uint8_t)) ==
           ANEURALNETWORKS_NO_ERROR;
  }
  return false;
}

// A TENSOR_FLOAT32 constant FILL from its bit pattern (ConversionLane::
// bitsConstant of a float type, ConversionCompositions.h): every element's 32
// bits are copied in as they are (std::memcpy), never converted from a value,
// so a NaN keeps exactly the bits the caller pins (composeFloatWiden's
// canonical NaN, ADR-0154). addConstantFill goes through
// static_cast<float>(double) and promises no NaN bits.
bool addFloat32BitsFill(const NnapiKernelExprContext& ctx, const std::vector<uint32_t>& dims, uint32_t word,
                        uint32_t* outIdx) {
  if (!addFreshOperand(ctx, ANEURALNETWORKS_TENSOR_FLOAT32, dims, outIdx)) return false;
  LongType count = 1;
  for (uint32_t d : dims) count *= static_cast<LongType>(d);
  if (count <= 0) count = 1;
  std::vector<float> fill(static_cast<size_t>(count));
  for (float& element : fill) std::memcpy(&element, &word, sizeof(element));
  ctx.floatPool->push_back(std::move(fill));
  return ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.floatPool->back().data(),
                                              ctx.floatPool->back().size() * sizeof(float)) ==
         ANEURALNETWORKS_NO_ERROR;
}

// A literal the walk or template resolved (ExprLiteral): already the
// central rule's bit pattern (literal.bits -- ReduceContract.h
// integralConstantBits; a reduction's -inf/+inf identity sentinel is the
// type's own min/max, so this never reaches addConstantFill's own
// static_cast<int32_t>/<uint8_t> on an infinite double, undefined behavior).
// This lane's own carrier is always `lane.computeCode` -- never a separate
// 64-bit carrier: NNAPI has no 64-bit integer operand type and no per-element
// position leaf, so an integral literal's type always agrees with the row's own
// TENSOR_INT32/TENSOR_BOOL8 compute type here. Round-tripping the
// already-resolved 32-bit integer value through double is exact (every 32-bit
// integer fits a double's mantissa exactly), so addConstantFill's own cast of
// it back to int32_t/uint8_t reproduces the same bits unchanged. A float
// literal passes `literal.value` through unchanged, exactly as before.
// An integral literal's value in the operand code `typeCode`: BOOL8's truth, else the integer of its bits. A literal
// resolved at a 64-bit type (the position carrier's INT64, literal.type) is the exact integer of its bits and rests on
// TENSOR_INT32 / TENSOR_FLOAT32 only where that code holds it exactly; it is refused otherwise -- never cut to its low
// word. A narrower literal.type's bits are that width's own pattern, which TENSOR_INT32 holds exactly.
double nnapiLiteralValue(int32_t typeCode, const kernelspec::ExprLiteral& literal) {
  if (typeCode == ANEURALNETWORKS_TENSOR_BOOL8) return literal.bits != 0 ? 1.0 : 0.0;
  if (kernelspec::elementTypeInfo(literal.type).valueBits != 64)
    return static_cast<double>(static_cast<int32_t>(literal.bits));
  const int64_t value = static_cast<int64_t>(literal.bits);
  const bool int32Code = typeCode == ANEURALNETWORKS_TENSOR_INT32;
  const int64_t greatest = int32Code ? std::numeric_limits<int32_t>::max() : (int64_t{1} << 24);
  const int64_t least = int32Code ? std::numeric_limits<int32_t>::min() : -(int64_t{1} << 24);
  if (value < least || value > greatest)
    THROW_EXCEPTION((std::string("NnapiExprLane: the 64-bit literal ") + std::to_string(value) +
                     " does not fit this lane's " + (int32Code ? "TENSOR_INT32" : "TENSOR_FLOAT32") +
                     " carrier exactly")
                        .c_str());
  return static_cast<double>(value);
}

bool addLiteralFill(const NnapiKernelExprContext& ctx, int32_t typeCode, const std::vector<uint32_t>& dims,
                    const kernelspec::ExprLiteral& literal, uint32_t* outIdx) {
  if (!literal.integral) return addConstantFill(ctx, typeCode, dims, literal.value, outIdx);
  return addConstantFill(ctx, typeCode, dims, nnapiLiteralValue(typeCode, literal), outIdx);
}

// Hard NNAPI NDK ABI ceiling (NeuralNetworksTypes.h): rank-4 cap on FL1/FL2/reduce/pad/bmm ops
// and op-specific operand type exclusions (e.g. TRANSPOSE has no INT32/BOOL8 tuple; SLICE/SPLIT/
// TILE/EMBEDDING_LOOKUP/SELECT-values have no BOOL8 tuple). Throwing this typed limit lets
// probeEmission answer with RouteVerdict::libraryLimit(...) instead of misclassifying a documented
// NNAPI vendor ABI ceiling as an EMISSION_DEFECT (mirroring AclTensorRankLimit in AclKernelExprLane).
struct NnapiLibraryLimit : std::runtime_error {
  const char* constraint;
  NnapiLibraryLimit(const char* constraintName, const std::string& message)
      : std::runtime_error(message), constraint(constraintName) {}
};

void nnapiCheckOpAbi(ANeuralNetworksOperationType opCode, size_t rank, int32_t operandTypeCode) {
  auto failRank = [&](const char* opName, size_t minRank, size_t maxRank) {
    throw NnapiLibraryLimit(
        "NNAPI_MAX_RANK",
        std::string("NNAPI ") + opName + " supports tensor rank [" + std::to_string(minRank) + ", " +
            std::to_string(maxRank) + "], got rank " + std::to_string(rank));
  };
  auto failType = [&](const char* opName, const char* reason) {
    throw NnapiLibraryLimit("NNAPI_OP_TYPE", std::string("NNAPI ") + opName + ": " + reason);
  };
  switch (opCode) {
    case ANEURALNETWORKS_ADD:
    case ANEURALNETWORKS_SUB:
    case ANEURALNETWORKS_MUL:
    case ANEURALNETWORKS_DIV:
      if (rank < 1 || rank > 4) failRank("binary arithmetic", 1, 4);
      break;
    case ANEURALNETWORKS_FLOOR:
    case ANEURALNETWORKS_TANH:
      if (rank < 1 || rank > 4) failRank("FLOOR/TANH", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_INT32 || operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("FLOOR/TANH", "floating tensor operand required");
      break;
    case ANEURALNETWORKS_SQRT:
    case ANEURALNETWORKS_EXP:
    case ANEURALNETWORKS_LOG:
    case ANEURALNETWORKS_SIN:
    case ANEURALNETWORKS_POW:
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_INT32 || operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("floating unary/POW", "floating tensor operand required");
      break;
    case ANEURALNETWORKS_RESHAPE:
      if (rank < 1 || rank > 4) failRank("RESHAPE", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("RESHAPE", "TENSOR_BOOL8 is not a documented RESHAPE operand type");
      break;
    case ANEURALNETWORKS_TRANSPOSE:
      if (rank < 1 || rank > 4) failRank("TRANSPOSE", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_INT32 || operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("TRANSPOSE", "TENSOR_INT32 and TENSOR_BOOL8 are not documented TRANSPOSE operand types");
      break;
    case ANEURALNETWORKS_PAD_V2:
      if (rank < 1 || rank > 4) failRank("PAD_V2", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_INT32 || operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("PAD_V2", "TENSOR_INT32 and TENSOR_BOOL8 are not documented PAD_V2 operand types");
      break;
    case ANEURALNETWORKS_BATCH_MATMUL:
      if (rank < 2 || rank > 4) failRank("BATCH_MATMUL", 2, 4);
      break;
    case ANEURALNETWORKS_REDUCE_SUM:
    case ANEURALNETWORKS_REDUCE_PROD:
    case ANEURALNETWORKS_REDUCE_MAX:
    case ANEURALNETWORKS_REDUCE_MIN:
      if (rank < 1 || rank > 4) failRank("REDUCE_*", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_INT32 || operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("REDUCE_*", "TENSOR_INT32 and TENSOR_BOOL8 are not documented REDUCE_* operand types");
      break;
    case ANEURALNETWORKS_TILE:
      if (rank < 1) failRank("TILE", 1, 4);
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("TILE", "TENSOR_BOOL8 is not a documented TILE operand type");
      break;
    case ANEURALNETWORKS_SLICE:
    case ANEURALNETWORKS_SPLIT:
    case ANEURALNETWORKS_EMBEDDING_LOOKUP:
    case ANEURALNETWORKS_SELECT:
      if (operandTypeCode == ANEURALNETWORKS_TENSOR_BOOL8)
        failType("SLICE/SPLIT/EMBEDDING_LOOKUP/SELECT", "TENSOR_BOOL8 value operand is not supported");
      break;
    default:
      break;
  }
}

std::string nnapiFormatShape(const std::vector<uint32_t>& dims) {
  std::string out = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(dims[i]);
  }
  out += "]";
  return out;
}

void nnapiCheckNonZeroDims(const char* where, const std::vector<uint32_t>& dims) {
  for (uint32_t d : dims) {
    if (d == 0) {
      throw NnapiLibraryLimit(
          "NNAPI_ZERO_EXTENT",
          std::string(where) + ": NNAPI does not support zero-sized static tensor shape " + nnapiFormatShape(dims));
    }
  }
}

std::vector<uint32_t> nnapiBroadcastShape(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<uint32_t> out(rank, 1U);
  for (size_t i = 0; i < rank; ++i) {
    const uint32_t da = i < rank - a.size() ? 1U : a[i - (rank - a.size())];
    const uint32_t db = i < rank - b.size() ? 1U : b[i - (rank - b.size())];
    if (da != db && da != 1U && db != 1U) {
      const std::string msg = "NNAPI incompatible broadcast shapes " + nnapiFormatShape(a) + " and " +
                              nnapiFormatShape(b);
      THROW_EXCEPTION(msg.c_str());
    }
    out[i] = std::max(da, db);
  }
  if (out.empty()) out.push_back(1U);
  return out;
}

// Adds one NNAPI operation with a single, freshly-declared output operand of
// `outTypeCode`/`outDims`, and returns that output's index. Every elementwise
// and tensor-token statement below emits exactly one operation this way; a
// slot's generated body may chain several (STORAGE_ROUND's two CASTs, a
// broadcast's TILE after an identity check). Record each API operation so
// device-support output storage has exactly the size the driver writes.
bool addOperation(const NnapiKernelExprContext& ctx, ANeuralNetworksOperationType opCode,
                  const std::vector<uint32_t>& inputs, int32_t outTypeCode, const std::vector<uint32_t>& outDims,
                  uint32_t* outIdx) {
  nnapiCheckNonZeroDims("addOperation", outDims);
  nnapiCheckOpAbi(opCode, outDims.size(), outTypeCode);
  if (!addFreshOperand(ctx, outTypeCode, outDims, outIdx)) return false;
  return ctx.addOperation(opCode, inputs, {*outIdx}) == ANEURALNETWORKS_NO_ERROR;
}

// Bit-exact boolean select: (cond && ifTrue) || (!cond && ifFalse). ANEURALNETWORKS_SELECT
// supports TENSOR_BOOL8 only for the mask operand, not the selected values (NeuralNetworksTypes.h).
bool addBoolSelect(const NnapiKernelExprContext& ctx, uint32_t condOp, uint32_t ifTrueOp, uint32_t ifFalseOp,
                   const std::vector<uint32_t>& dims, uint32_t* outIdx) {
  uint32_t notCond = 0, trueBranch = 0, falseBranch = 0;
  return addOperation(ctx, ANEURALNETWORKS_LOGICAL_NOT, {condOp}, ANEURALNETWORKS_TENSOR_BOOL8, dims, &notCond) &&
         addOperation(ctx, ANEURALNETWORKS_LOGICAL_AND, {condOp, ifTrueOp}, ANEURALNETWORKS_TENSOR_BOOL8, dims,
                      &trueBranch) &&
         addOperation(ctx, ANEURALNETWORKS_LOGICAL_AND, {notCond, ifFalseOp}, ANEURALNETWORKS_TENSOR_BOOL8, dims,
                      &falseBranch) &&
         addOperation(ctx, ANEURALNETWORKS_LOGICAL_OR, {trueBranch, falseBranch}, ANEURALNETWORKS_TENSOR_BOOL8, dims,
                      outIdx);
}

// ── the lane's value and model-building helpers (RESHAPE / TRANSPOSE) ──────

struct NnapiValue {
  uint32_t operand = 0;
  // The operand code the tensor is typed with.
  int32_t typeCode = -1;
  // The type the value holds as the typed plan reads it (ADR-0161; NnapiExprLane::exprValueType answers it): the
  // type the operand code holds (nnapiCodeHolds), or the type a statement or a kernel argument records over the
  // code -- INT64 for a position, which the compute code holds exactly. It is the logical type wherever that
  // differs from the code's.
  DataType type = DataType::UNKNOWN;
  std::vector<uint32_t> shape;
  bool valid = false;

  NnapiValue() = default;
  NnapiValue(uint32_t op, int32_t code, std::vector<uint32_t> s)
      : operand(op), typeCode(code), type(nnapiCodeHolds(code)), shape(std::move(s)), valid(true) {}
  // A value whose logical type the caller knows independently of its operand code: a kernel argument (the type
  // of the operand it binds).
  NnapiValue(uint32_t op, int32_t code, std::vector<uint32_t> s, DataType held)
      : operand(op), typeCode(code), type(held), shape(std::move(s)), valid(true) {}
};

bool nnapiReshapeTo(const NnapiKernelExprContext& ctx, const NnapiValue& src, const std::vector<uint32_t>& newDims,
                    NnapiValue* out) {
  if (src.shape == newDims) {
    *out = src;
    return true;
  }
  if (src.shape.size() < 1 || src.shape.size() > 4 || newDims.size() < 1 || newDims.size() > 4) {
    throw NnapiLibraryLimit(
        "NNAPI_MAX_RANK",
        "NNAPI RESHAPE supports tensor rank [1, 4], got " + std::to_string(src.shape.size()) + " -> " +
            std::to_string(newDims.size()));
  }
  if (src.typeCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    // ANEURALNETWORKS_RESHAPE has no TENSOR_BOOL8 tuple (NeuralNetworksTypes.h): round-trip
    // through TENSOR_INT32 via exact SELECT(b, 1, 0) -> RESHAPE -> NOT_EQUAL(0).
    uint32_t oneIdx = 0, zeroSrcIdx = 0, intIdx = 0, zeroDstIdx = 0, boolIdx = 0;
    NnapiValue reshapedInt;
    if (!addConstantFill(ctx, ANEURALNETWORKS_TENSOR_INT32, src.shape, 1.0, &oneIdx) ||
        !addConstantFill(ctx, ANEURALNETWORKS_TENSOR_INT32, src.shape, 0.0, &zeroSrcIdx) ||
        !addOperation(ctx, ANEURALNETWORKS_SELECT, {src.operand, oneIdx, zeroSrcIdx}, ANEURALNETWORKS_TENSOR_INT32,
                      src.shape, &intIdx) ||
        !nnapiReshapeTo(ctx, NnapiValue(intIdx, ANEURALNETWORKS_TENSOR_INT32, src.shape), newDims, &reshapedInt) ||
        !addConstantFill(ctx, ANEURALNETWORKS_TENSOR_INT32, {1}, 0.0, &zeroDstIdx) ||
        !addOperation(ctx, ANEURALNETWORKS_NOT_EQUAL, {reshapedInt.operand, zeroDstIdx},
                      ANEURALNETWORKS_TENSOR_BOOL8, newDims, &boolIdx))
      return false;
    *out = NnapiValue(boolIdx, ANEURALNETWORKS_TENSOR_BOOL8, newDims);
    return true;
  }
  std::vector<int32_t> shapeVals;
  shapeVals.reserve(newDims.size());
  for (uint32_t d : newDims) shapeVals.push_back(static_cast<int32_t>(d));
  uint32_t shapeOperand = 0;
  if (!addInt32Vector(ctx, shapeVals, &shapeOperand)) return false;
  uint32_t outIdx = 0;
  if (!addOperation(ctx, ANEURALNETWORKS_RESHAPE, {src.operand, shapeOperand}, src.typeCode, newDims, &outIdx))
    return false;
  *out = NnapiValue(outIdx, src.typeCode, newDims, src.type);
  return true;
}

// Numpy-style broadcast of `input` to `target`: a lower-rank operand is right-aligned
// (leading size-1 axes, a metadata RESHAPE), then an identity size-1 axis TILEs by the
// target's extent, every other axis must already match. A single-element higher-rank
// tensor (all axes == 1) is squeezed to [1] before right-aligning. For TENSOR_BOOL8,
// neither RESHAPE nor TILE supports BOOL8 (NeuralNetworksTypes.h), so boolean broadcast
// emits ANEURALNETWORKS_LOGICAL_OR against an all-false target tensor (native broadcasting,
// rank >= 1, bit-exact).
bool nnapiBroadcastTo(const NnapiKernelExprContext& ctx, const NnapiValue& input,
                      const std::vector<uint32_t>& target, NnapiValue* out) {
  nnapiCheckNonZeroDims("nnapiBroadcastTo(src)", input.shape);
  nnapiCheckNonZeroDims("nnapiBroadcastTo(target)", target);
  if (!input.valid) {
    THROW_EXCEPTION(("NNAPI BROADCAST received invalid operand (target=" + nnapiFormatShape(target) + ")").c_str());
  }
  NnapiValue src = input;
  if (src.shape == target) {
    *out = src;
    return true;
  }
  if (src.shape.size() > target.size()) {
    bool allOnes = true;
    for (uint32_t d : src.shape) {
      if (d != 1U) {
        allOnes = false;
        break;
      }
    }
    if (allOnes) {
      NnapiValue squeezed;
      if (!nnapiReshapeTo(ctx, src, {1U}, &squeezed)) return false;
      src = squeezed;
    } else {
      const std::string msg = "NNAPI BROADCAST cannot shrink rank from " + nnapiFormatShape(src.shape) + " to " +
                              nnapiFormatShape(target) + " (typeCode=" + std::to_string(src.typeCode) + ")";
      THROW_EXCEPTION(msg.c_str());
    }
  }
  const size_t rankOffset = target.size() - src.shape.size();
  for (size_t i = 0; i < src.shape.size(); ++i) {
    if (src.shape[i] != target[rankOffset + i] && src.shape[i] != 1U) {
      const std::string msg = "NNAPI BROADCAST incompatible shapes " + nnapiFormatShape(src.shape) + " -> " +
                              nnapiFormatShape(target) + " (typeCode=" + std::to_string(src.typeCode) + ")";
      THROW_EXCEPTION(msg.c_str());
    }
  }
  if (src.shape == target) {
    *out = src;
    return true;
  }
  if (src.typeCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    uint32_t falseOperand = 0;
    if (!addConstantFill(ctx, ANEURALNETWORKS_TENSOR_BOOL8, target, 0.0, &falseOperand)) {
      THROW_EXCEPTION(("NNAPI BROADCAST BOOL8 false-fill failed: src=" + nnapiFormatShape(src.shape) +
                       " target=" + nnapiFormatShape(target))
                          .c_str());
    }
    uint32_t outIdx = 0;
    if (!addOperation(ctx, ANEURALNETWORKS_LOGICAL_OR, {src.operand, falseOperand}, ANEURALNETWORKS_TENSOR_BOOL8,
                      target, &outIdx)) {
      THROW_EXCEPTION(("NNAPI BROADCAST LOGICAL_OR failed: src=" + nnapiFormatShape(src.shape) +
                       " target=" + nnapiFormatShape(target))
                          .c_str());
    }
    *out = NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, target, src.type);
    return true;
  }
  if (src.shape.size() < target.size()) {
    std::vector<uint32_t> aligned(rankOffset, 1U);
    aligned.insert(aligned.end(), src.shape.begin(), src.shape.end());
    NnapiValue reshaped;
    if (!nnapiReshapeTo(ctx, src, aligned, &reshaped)) {
      THROW_EXCEPTION(("NNAPI BROADCAST RESHAPE failed: src=" + nnapiFormatShape(src.shape) +
                       " aligned=" + nnapiFormatShape(aligned) + " typeCode=" + std::to_string(src.typeCode))
                          .c_str());
    }
    src = reshaped;
  }
  std::vector<int32_t> multiples(target.size());
  bool identity = true;
  for (size_t i = 0; i < target.size(); ++i) {
    if (src.shape[i] == target[i]) {
      multiples[i] = 1;
      continue;
    }
    multiples[i] = static_cast<int32_t>(target[i]);
    identity = false;
  }
  if (identity) {
    *out = src;
    return true;
  }
  uint32_t multOperand = 0;
  if (!addInt32Vector(ctx, multiples, &multOperand)) {
    THROW_EXCEPTION(("NNAPI BROADCAST multiples constant failed: src=" + nnapiFormatShape(src.shape) +
                     " target=" + nnapiFormatShape(target))
                        .c_str());
  }
  uint32_t outIdx = 0;
  if (!addOperation(ctx, ANEURALNETWORKS_TILE, {src.operand, multOperand}, src.typeCode, target, &outIdx)) {
    THROW_EXCEPTION(("NNAPI BROADCAST TILE failed: src=" + nnapiFormatShape(src.shape) +
                     " target=" + nnapiFormatShape(target) + " typeCode=" + std::to_string(src.typeCode))
                        .c_str());
  }
  *out = NnapiValue(outIdx, src.typeCode, target, src.type);
  return true;
}

// Reverses every axis: PERMUTE's 'f' order (the expanded READ's column-major half).
bool nnapiTransposeReverse(const NnapiKernelExprContext& ctx, const NnapiValue& src, NnapiValue* out) {
  nnapiCheckOpAbi(ANEURALNETWORKS_TRANSPOSE, src.shape.size(), src.typeCode);
  const int rank = static_cast<int>(src.shape.size());
  std::vector<int32_t> perm(static_cast<size_t>(rank));
  for (int i = 0; i < rank; ++i) perm[static_cast<size_t>(i)] = rank - 1 - i;
  uint32_t permOperand = 0;
  if (!addInt32Vector(ctx, perm, &permOperand)) return false;
  const std::vector<uint32_t> newShape(src.shape.rbegin(), src.shape.rend());
  uint32_t outIdx = 0;
  if (!addOperation(ctx, ANEURALNETWORKS_TRANSPOSE, {src.operand, permOperand}, src.typeCode, newShape, &outIdx))
    return false;
  *out = NnapiValue(outIdx, src.typeCode, newShape);
  return true;
}

// Swaps the last two axes: CONTRACT's transposeA / transposeB.
bool nnapiSwapLastTwo(const NnapiKernelExprContext& ctx, const NnapiValue& src, NnapiValue* out) {
  nnapiCheckOpAbi(ANEURALNETWORKS_TRANSPOSE, src.shape.size(), src.typeCode);
  const int rank = static_cast<int>(src.shape.size());
  if (rank < 2) return false;
  std::vector<int32_t> perm(static_cast<size_t>(rank));
  for (int i = 0; i < rank; ++i) perm[static_cast<size_t>(i)] = i;
  std::swap(perm[static_cast<size_t>(rank - 2)], perm[static_cast<size_t>(rank - 1)]);
  uint32_t permOperand = 0;
  if (!addInt32Vector(ctx, perm, &permOperand)) return false;
  std::vector<uint32_t> newShape = src.shape;
  std::swap(newShape[static_cast<size_t>(rank - 2)], newShape[static_cast<size_t>(rank - 1)]);
  uint32_t outIdx = 0;
  if (!addOperation(ctx, ANEURALNETWORKS_TRANSPOSE, {src.operand, permOperand}, src.typeCode, newShape, &outIdx))
    return false;
  *out = NnapiValue(outIdx, src.typeCode, newShape);
  return true;
}

// kernelspec::TensorizedCarriedRegion<NnapiExprLane> shape conversions: the central contract's
// std::vector<LongType> against this lane's own NNAPI operand dims (std::vector<uint32_t>).
// NNAPI has no rank-0 tensors (dimensionCount==0 denotes unspecified rank), so rank-0 scalars
// are always represented as [1] (matching NnapiGraphBackend::addOperand and probeEmission).
std::vector<uint32_t> nnapiDims(const std::vector<LongType>& shape) {
  std::vector<uint32_t> dims;
  dims.reserve(shape.empty() ? 1 : shape.size());
  for (LongType d : shape) dims.push_back(static_cast<uint32_t>(d));
  if (dims.empty()) dims.push_back(1);
  return dims;
}
std::vector<LongType> nnapiLongShape(const std::vector<uint32_t>& shape) {
  return std::vector<LongType>(shape.begin(), shape.end());
}

// ── the lane (KernelExprEmitter.h / KernelTemplates.h's Lane contract) ──────

struct NnapiExprLane {
  using Value = NnapiValue;
  using Index = LongType;
  static constexpr bool wholeSpace = true;

  NnapiKernelExprContext ctx;
  std::vector<Value> arguments;
  std::vector<Value> results;

  std::string beginKernel(const kernelspec::DispatchKernel& kernel,
                          const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch) {
    if (!scratch.empty()) return "NNAPI whole-tensor models have no externally addressed scratch ABI";
    inputTotal = static_cast<int>(kernel.inputs.size());
    if (arguments.size() != kernel.inputs.size()) return "NNAPI kernel argument count changed after binding";
    if (!kernel.outputs.empty()) {
      stageShape.clear();
      for (LongType dimension : kernelspec::stageOutputShape(kernel, stage)) {
        // An NNAPI operand dimension is uint32_t (addOperation's shape type);
        // narrowing without a check would wrap a huge or negative extent.
        if (dimension < 0 || dimension > static_cast<LongType>(0xFFFFFFFFu))
          return "NNAPI operand dimensions are uint32_t; the stage output's "
                 + std::to_string(dimension) + " lies outside [0, UINT32_MAX]";
        stageShape.push_back(static_cast<uint32_t>(dimension));
      }
      if (stageShape.empty()) stageShape.push_back(1);  // NNAPI has no rank-0 tensors; scalars live at [1]
      shape = stageShape;
    }
    results.resize(kernel.outputs.size());
    return "";
  }
  void bindSlot(const kernelspec::DispatchKernel&) {}

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatch -- the
  // SAME generic entry emitNnapiKernelDispatch calls below, never a parallel
  // hand-written imitation of it -- for one already-admitted row, against a
  // disposable ANeuralNetworksModel built from fresh input operands (never
  // the real segment's bound operands). ANeuralNetworksModel_finish runs the
  // same topology validation NnapiGraphBackend::buildModel's own call does,
  // without ever reaching ANeuralNetworksCompilation_create -- no compile,
  // no execute, no device. Defined out of line, right after
  // emitNnapiKernelDispatch; this declaration is the only probe-specific
  // code in this struct.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<NnapiExprLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);

  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call,
                                     const std::vector<Value>& operands);
  void endKernel() {
    if (failed) THROW_EXCEPTION(("NNAPI primitive emission failed: " + failureReason).c_str());
  }
  Value loadTensor(int input, const std::vector<Index>&) { return arguments.at(static_cast<size_t>(input)); }
  void storeTensor(int output, const std::vector<Index>&, const Value& value) {
    if (!value.valid) THROW_EXCEPTION("NNAPI central dispatch produced no operand");
    results.at(static_cast<size_t>(output)) = value;
  }
  void bindStream(int stream, std::function<Value(Index, char)> load) {
    if (streams.size() <= static_cast<size_t>(stream)) streams.resize(static_cast<size_t>(stream) + 1);
    streams[static_cast<size_t>(stream)] = load(0, 'c');
  }

  std::vector<uint32_t> shape;       // the active expression's whole-space shape
  std::vector<uint32_t> stageShape;  // the stage's own output shape (for INPUT_GATHER / OUTPUT_COORD / OUTPUT_EXTENT)
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): bound by KernelTemplates.h's
  // emittedPass for the duration of one REDUCE pass's own .map() call -- the pass's pre-reduction
  // shape and which of its axes are reduced (RowDispatch.cpp's admitGeometry already proves them
  // ascending and distinct), both assigned straight from PassGeometry's own LongType/int vectors, so
  // these stay that type rather than `shape` above's NNAPI-operand uint32_t.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // KernelTemplates.h's foldStep also instantiates over this lane (ConvolutionGemmTemplates.h's
  // GEMM-scheduled CONVOLUTION rows reduce their accumulation through emitStreamedContract, which
  // reaches foldStep the same way a per-element EXPAND lane does) even though this lane's own
  // REDUCE_POSITION rows never take that path (indexreduce's ReducePass always EMITs whole here,
  // never GEMM-schedules): needed only so foldStep<NnapiExprLane> type-checks, never populated.
  std::optional<Value> reduceFoldPosition;

  // kernelspec::TensorizedCarriedRegion<NnapiExprLane> provider primitives (TensorizedCarriedRegion.h):
  // the row-major offset fold ExprOp::INPUT_GATHER needs is KernelSpec's own linearOffsets, built once
  // centrally instead of copied into this lane. This lane supplies only the reshape+EMBEDDING_LOOKUP
  // primitive (tensorizedGather, Tensor G3's own ANEURALNETWORKS_GATHER-free idiom) and plain
  // TENSOR_INT32 index arithmetic -- the runtime coordinate domain this lane's own ANEURALNETWORKS_CAST
  // already produced, never `computeCode` (which may be TENSOR_FLOAT32). A failed ANeuralNetworksModel_*
  // call sets `failed` and returns an invalid Value, exactly like every other builder primitive in this
  // file, rather than throwing; endKernel() checks `failed` once, after the whole fold.
  void tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
    if (!value.valid || value.shape != nnapiDims(shape) || value.typeCode != dataTypeToNnapiCode(type))
      THROW_EXCEPTION("NNAPI tensorized carried value differs from its shape/type contract");
  }
  void tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
    if (!index.valid || index.shape != nnapiDims(shape) || index.typeCode != ANEURALNETWORKS_TENSOR_INT32)
      THROW_EXCEPTION("NNAPI tensorized index differs from its shape/type contract");
  }
  std::vector<LongType> tensorizedIndexShape(const Value& index) const { return nnapiLongShape(index.shape); }
  // ADD broadcasts its rank-0 operand over the zero-filled domain.
  Value tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) {
    return tensorizedIndexAdd(tensorizedIndexConstant(shape, 0), scalar);
  }
  Value tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) {
    const std::vector<uint32_t> dims = nnapiDims(shape);
    uint32_t idx = 0;
    if (!addConstantFill(ctx, ANEURALNETWORKS_TENSOR_INT32, dims, static_cast<double>(value), &idx)) {
      failed = true;
      return {};
    }
    return NnapiValue(idx, ANEURALNETWORKS_TENSOR_INT32, dims);
  }
  Value tensorizedIndexAdd(const Value& left, const Value& right) {
    uint32_t fusedIdx = 0, sumIdx = 0;
    if (!addInt32Scalar(ctx, ANEURALNETWORKS_FUSED_NONE, &fusedIdx) ||
        !addOperation(ctx, ANEURALNETWORKS_ADD, {left.operand, right.operand, fusedIdx}, ANEURALNETWORKS_TENSOR_INT32,
                     left.shape, &sumIdx)) {
      failed = true;
      return {};
    }
    return NnapiValue(sumIdx, ANEURALNETWORKS_TENSOR_INT32, left.shape);
  }
  Value tensorizedIndexScale(const Value& value, LongType scale) {
    uint32_t strideIdx = 0, fusedIdx = 0, productIdx = 0;
    if (!addConstantFill(ctx, ANEURALNETWORKS_TENSOR_INT32, value.shape, static_cast<double>(scale), &strideIdx) ||
        !addInt32Scalar(ctx, ANEURALNETWORKS_FUSED_NONE, &fusedIdx) ||
        !addOperation(ctx, ANEURALNETWORKS_MUL, {value.operand, strideIdx, fusedIdx}, ANEURALNETWORKS_TENSOR_INT32,
                     value.shape, &productIdx)) {
      failed = true;
      return {};
    }
    return NnapiValue(productIdx, ANEURALNETWORKS_TENSOR_INT32, value.shape);
  }
  Value tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) {
    const std::vector<uint32_t> dims = nnapiDims(shape);
    const int32_t typeCode = dataTypeToNnapiCode(type);
    uint32_t idx = 0;
    if (!addConstantFill(ctx, typeCode, dims, 0.0, &idx)) {
      failed = true;
      return {};
    }
    return NnapiValue(idx, typeCode, dims);
  }
  // The same reshape-then-EMBEDDING_LOOKUP idiom this lane's INPUT_GATHER always used (Tensor G3 compiles
  // ANEURALNETWORKS_GATHER for no operand type). `offsets` already carries `iterationShape`.
  Value tensorizedGather(const Value& source, const std::vector<LongType>& /*sourceShape*/, DataType /*type*/,
                        const Value& offsets, const std::vector<LongType>& iterationShape, LongType sourceElements,
                        LongType iterationElements) {
    // The same narrowing checks tokenTake states below: the reshape dims are
    // uint32_t and the lookup operand is a TENSOR_INT32 vector.
    if (sourceElements > static_cast<LongType>(0xFFFFFFFFu)
        || iterationElements > static_cast<LongType>(0x7FFFFFFF)) {
      failureReason = "tensorized gather extents exceed the NNAPI operand bounds (source "
                      + std::to_string(sourceElements) + " elements, iteration " + std::to_string(iterationElements)
                      + ")";
      failed = true;
      return {};
    }
    auto reshaped = [&](const NnapiValue& value, const std::vector<uint32_t>& dims, NnapiValue* out) {
      if (value.shape == dims) {
        *out = value;
        return true;
      }
      return nnapiReshapeTo(ctx, value, dims, out);
    };
    const std::vector<uint32_t> taken{static_cast<uint32_t>(iterationElements), 1};
    NnapiValue rows, lookups, out;
    uint32_t takenIdx = 0;
    if (!reshaped(source, {static_cast<uint32_t>(sourceElements), 1}, &rows) ||
        !reshaped(offsets, {static_cast<uint32_t>(iterationElements)}, &lookups) ||
        !addOperation(ctx, ANEURALNETWORKS_EMBEDDING_LOOKUP, {lookups.operand, rows.operand}, source.typeCode, taken,
                     &takenIdx) ||
        !reshaped(NnapiValue(takenIdx, source.typeCode, taken), nnapiDims(iterationShape), &out)) {
      failed = true;
      return {};
    }
    return out;
  }

  int32_t computeCode = ANEURALNETWORKS_TENSOR_FLOAT32;
  // The framework type computeCode holds: the accumulator an emitted REDUCE
  // folds in (TensorLaneTable::coversMonoid reads it at admission).
  DataType compute = DataType::FLOAT32;
  int32_t storageCode = ANEURALNETWORKS_TENSOR_FLOAT32;  // STORAGE_ROUND's target
  // The framework type storageCode holds, so admission can read the table's
  // declared covers(WIDEN)/covers(NARROW) facts (nnapiTensorTable's CAST
  // matrix) instead of a local, hardcoded storage-code list.
  DataType storage = DataType::FLOAT32;
  bool integral = false;
  bool failed = false;  // a true ANeuralNetworksModel_* call failed; see emit*'s callers
  std::string failureReason;  // set alongside `failed` for a named bind-time decline

  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<Value> inputs;
  std::vector<Value> streams;  // the slot's raw tensor inputs, bound by READ's stream index
  // The body graph bound at emission. A raw predicate's NnapiValue already
  // keeps its own typeCode apart from a widened operand's (MapTemplates.h
  // skips WIDEN for it, KernelExprMapInput::rawTruthiness, so every other
  // operand -- including every CONST_F/SCALAR_PARAM/FILL -- always holds
  // computeCode); kexprTruth below is that raw operand's one permitted
  // consumer (KernelSpec.cpp's validateSignature) and reads its typeCode
  // directly off the NnapiValue, so this field is no longer read for that
  // purpose. Kept for parity with AclKernelExprLane.cpp's `graph` field.
  mutable const kernelspec::ExprGraph* graph = nullptr;

  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* body) const {
    const kernelspec::ExprGraph* previous = graph;
    graph = body;
    return previous;
  }

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // Admission accepts INTEGRAL compute only at exactly INT32
  // (computeCode = ANEURALNETWORKS_TENSOR_INT32); no other integral dtype
  // ever reaches this lane.
  int integerWidth() const { return integral ? 32 : 0; }
  DataType accumulatorType() const { return compute; }
  // The walk's lane contract (KernelExprEmitter.h): bindTypes above binds
  // `compute` to metadata.compute, itself types.compute verbatim, so
  // accumulatorType() above and boundCompute() here answer the same field.
  DataType boundCompute() const { return compute; }
  // The lane concept the walk's cross-check reads after every node (KernelExprEmitter.h, LaneHeldValueTypes):
  // the type `value` holds as the typed plan reads it. A value records it (NnapiValue::type), so the answer is
  // the logical type -- INT64 for a position the compute code holds -- never the operand code's own; UNKNOWN for
  // an empty value.
  DataType exprValueType(const Value& value) const { return value.valid ? value.type : DataType::UNKNOWN; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }

  // Admission and emission bind the same compute/storage contract without
  // creating NNAPI operands. Primitive statements retain their own dtype
  // requirements (for example, integral DIV is not a verified translation).
  //
  // The compute/storage admissibility decision itself (which dtypes NNAPI
  // computes or stores at all) is NnapiMetadataLane::bindTypes's (ADR-0141
  // addendum, kernelspec/NnapiLaneMetadata.h) -- the SDK-free, always-sealed
  // source of that fact -- not re-derived here. This lane delegates to it
  // first and then adds only what is genuinely its own: the SDK-typed
  // operand codes (computeCode/storageCode), the same CpuExprLane::bindTypes
  // -> CpuLaneTypeMetadata::bindTypes split (CpuKernelExprLane.cpp) uses.
  // dataTypeToNnapiCode is still re-checked for < 0 here (rather than
  // trusted blindly) as defense-in-depth against the metadata table and the
  // real kernelspec::nnapiStorageElements() vendor-code table drifting apart
  // in the future -- a drift would otherwise silently bind operand code -1.
  kernelspec::RouteVerdict bindTypes(const kernelspec::LaneTypes& types) {
    NnapiMetadataLane metadata;
    const kernelspec::RouteVerdict reason = metadata.bindTypes(types);
    if (!reason.empty()) return reason;
    const int32_t resolvedCompute = dataTypeToNnapiCode(types.compute);
    const int32_t resolvedStorage = dataTypeToNnapiCode(types.storage);
    if (resolvedCompute < 0 || resolvedStorage < 0)
      return kernelspec::RouteVerdict::libraryLimit(
          "NNAPI_STORAGE_TYPE",
          "NNAPI has no operand type for output storage " + DataTypeUtils::asString(types.storage));
    computeCode = resolvedCompute;
    storageCode = resolvedStorage;
    compute = metadata.compute;
    storage = metadata.storage;
    integral = metadata.integral;
    scalars = metadata.scalars;
    return "";
  }

  void bind(const kernelspec::ExprGraph& body, std::vector<Value> values) {
    graph = &body;
    inputTotal = static_cast<int>(values.size());
    // Mirror AclExprLane::bind: recompute the active expression's broadcast shape from the
    // ExprOp::INPUT values actually referenced by `body`, keeping `stageShape` for
    // INPUT_GATHER / OUTPUT_COORD / OUTPUT_EXTENT or constant-only bodies. Intermediate
    // Emitter::map() calls (e.g. SwiGLU/HALVES, RMSNorm/reduction epilogues, BELOW masks)
    // run over shapes smaller than `stageShape`; leaving `shape` pinned to `stageShape`
    // caused emission outputs to hold `stageShape` and fail the trailing broadcast.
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
      shape.assign(rank, 1U);
      for (size_t i = 0; i < values.size(); ++i) {
        if (!referenced[i]) continue;
        const auto& value = values[i];
        const size_t leading = rank - value.shape.size();
        for (size_t d = 0; d < value.shape.size(); ++d) {
          uint32_t& extent = shape[leading + d];
          if (extent == 1U) extent = value.shape[d];
          else if (value.shape[d] != 1U && value.shape[d] != extent)
            THROW_EXCEPTION("NNAPI expression operands have incompatible broadcast extents");
        }
      }
      if (shape.empty()) shape.push_back(1U);
    }
    inputs = std::move(values);
  }
};

using NnapiExprArgs = kernelspec::ExprStatementArgs<NnapiExprLane::Value>;

// The typed-plan cross-check (KernelExprEmitter.h's requireHeldValueType) judges this lane's value of every node
// against the plan's held type, and a lane without exprValueType is neither checked nor asked: the cross-check
// being live for this lane is a build-time fact.
static_assert(kernelspec::detail::LaneHeldValueTypes<NnapiExprLane>::value,
              "NnapiExprLane must answer exprValueType: the typed-plan cross-check reads it after every node");

// Forward declaration: admitStorageRoundCastable (below) reads this table's
// declared covers(WIDEN)/covers(NARROW) facts instead of its own hardcoded
// storage list; the table itself is defined further down this file.
const kernelspec::TensorLaneTable<NnapiExprLane>& nnapiTensorTable();

// ── ExprOp statements ───────────────────────────────────────────────────────

NnapiValue kexprInput(NnapiExprLane& lane, const NnapiExprArgs& args) {
  return lane.inputs.at(static_cast<size_t>(args.node.index));
}

NnapiValue kexprConstant(NnapiExprLane& lane, const NnapiExprArgs& args) {
  // Emit a 1-element [1] constant: every NNAPI binary/compare/logical op broadcasts [1]
  // natively, kexprSelect/kexprGather broadcast explicitly, and Emitter::map() broadcasts
  // constant-only graph outputs to its exact target shape. Avoids allocating full-tensor
  // constant buffers and prevents stale stageShape leakage into smaller intermediate maps.
  const std::vector<uint32_t> scalarShape{1U};
  uint32_t idx = 0;
  if (!addLiteralFill(lane.ctx, lane.computeCode, scalarShape, args.resolvedLiteral(), &idx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(idx, lane.computeCode, scalarShape);
}

NnapiValue kexprUnary(NnapiExprLane& lane, const NnapiExprArgs& args) {
  ANeuralNetworksOperationType op;
  switch (args.node.op) {
    case ExprOp::NEG: op = ANEURALNETWORKS_NEG; break;
    case ExprOp::ABS: op = ANEURALNETWORKS_ABS; break;
    case ExprOp::SQRT: op = ANEURALNETWORKS_SQRT; break;
    case ExprOp::FLOOR: op = ANEURALNETWORKS_FLOOR; break;
    default:
      THROW_EXCEPTION("NnapiKernelExprLane: KernelExpr op has no direct NNAPI unary statement");
      return {};
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, {args.a->operand}, lane.computeCode, args.a->shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, lane.computeCode, args.a->shape);
}

// EXP/LOG/SIN/TANH: ANEURALNETWORKS_EXP/LOG/SIN/TANH, each a real NNAPI
// operation code (this file's own header comment), admitted only under the
// approximate-transcendental permission (admitNnapiTranscendental,
// NnapiLaneMetadata.h): the vendor driver this lane cannot inspect is not
// checked bit-for-bit against native's own sd_exp/sd_log/sd_sin/sd_tanh, and
// the NNAPI contract allows an accelerator's result to differ from the CPU
// reference. Declined by default: the lane supplies no native kernel (it is a
// vendor op list), so the slot runs on another lane.
NnapiValue kexprNnapiTranscendental(NnapiExprLane& lane, const NnapiExprArgs& args) {
  ANeuralNetworksOperationType op;
  switch (args.node.op) {
    case ExprOp::EXP: op = ANEURALNETWORKS_EXP; break;
    case ExprOp::LOG: op = ANEURALNETWORKS_LOG; break;
    case ExprOp::SIN: op = ANEURALNETWORKS_SIN; break;
    case ExprOp::TANH: op = ANEURALNETWORKS_TANH; break;
    default:
      THROW_EXCEPTION("NnapiKernelExprLane: KernelExpr op has no direct NNAPI transcendental statement");
      return {};
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, {args.a->operand}, lane.computeCode, args.a->shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, lane.computeCode, args.a->shape);
}

NnapiValue kexprNot(NnapiExprLane& lane, const NnapiExprArgs& args) {
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_LOGICAL_NOT, {args.a->operand}, ANEURALNETWORKS_TENSOR_BOOL8,
                    args.a->shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, args.a->shape);
}

// admitDivNotIntegral<NnapiExprLane> (template, NnapiLaneMetadata.h): reads
// only `lane.integral`, which NnapiMetadataLane also carries -- one
// predicate body, not two that could silently drift apart.

NnapiValue kexprArith(NnapiExprLane& lane, const NnapiExprArgs& args) {
  ANeuralNetworksOperationType op;
  bool fused = false;
  switch (args.node.op) {
    case ExprOp::ADD: op = ANEURALNETWORKS_ADD; fused = true; break;
    case ExprOp::SUB: op = ANEURALNETWORKS_SUB; fused = true; break;
    case ExprOp::MUL: op = ANEURALNETWORKS_MUL; fused = true; break;
    case ExprOp::DIV: op = ANEURALNETWORKS_DIV; fused = true; break;
    // ANEURALNETWORKS_POW takes no FUSED_NONE scalar (unlike ADD/SUB/MUL/DIV):
    // fused stays false, so the switch below never appends one. Admitted only
    // under admitNnapiTranscendental<LANE> (NnapiLaneMetadata.h);
    // see kexprNnapiTranscendental above for the EXP/LOG/SIN/TANH siblings of
    // this same permission gate.
    case ExprOp::POW: op = ANEURALNETWORKS_POW; break;
    default:
      THROW_EXCEPTION("NnapiKernelExprLane: KernelExpr op has no direct NNAPI binary statement");
      return {};
  }
  const std::vector<uint32_t> outShape = nnapiBroadcastShape(args.a->shape, args.b->shape);
  std::vector<uint32_t> ins{args.a->operand, args.b->operand};
  if (fused) {
    // Always ANEURALNETWORKS_FUSED_NONE, by contract: this is one ExprOp
    // statement of the central KernelExpr walk, which emits every node -- an
    // activation included -- as its own statement. It is not an epilogue
    // consumer: the central epilogue descriptor (EpilogueDescriptor.h)
    // classifies contraction epilogues only, and the walk never offers one
    // here, so there is no fused activation to admit.
    uint32_t fusedIdx = 0;
    if (!addInt32Scalar(lane.ctx, ANEURALNETWORKS_FUSED_NONE, &fusedIdx)) {
      lane.failed = true;
      return {};
    }
    ins.push_back(fusedIdx);
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, ins, lane.computeCode, outShape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, lane.computeCode, outShape);
}

// A literal in exactly `targetCode`'s type. TENSOR_FLOAT32 / TENSOR_INT32 /
// TENSOR_BOOL8 are host-filled directly (addConstantFill); TENSOR_FLOAT16 has
// no host-side pool for a raw half-precision buffer (NnapiKernelExprContext
// carries none), so it is reached by ANEURALNETWORKS_CAST from a freshly
// host-filled FLOAT32 literal instead -- the same CAST op kexprStorageRound
// above already uses for a storage round trip, on-device rather than
// host-encoded. Used by kexprTruth below to build its own-type zero.
bool addLiteralInType(NnapiExprLane& lane, int32_t targetCode, const std::vector<uint32_t>& shape, double value,
                      NnapiValue* out) {
  if (targetCode == ANEURALNETWORKS_TENSOR_FLOAT32 || targetCode == ANEURALNETWORKS_TENSOR_INT32 ||
      targetCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    uint32_t idx = 0;
    if (!addConstantFill(lane.ctx, targetCode, shape, value, &idx)) return false;
    *out = NnapiValue(idx, targetCode, shape);
    return true;
  }
  if (targetCode == ANEURALNETWORKS_TENSOR_FLOAT16) {
    uint32_t floatIdx = 0;
    if (!addConstantFill(lane.ctx, ANEURALNETWORKS_TENSOR_FLOAT32, shape, value, &floatIdx)) return false;
    uint32_t halfIdx = 0;
    if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {floatIdx}, ANEURALNETWORKS_TENSOR_FLOAT16, shape, &halfIdx))
      return false;
    *out = NnapiValue(halfIdx, ANEURALNETWORKS_TENSOR_FLOAT16, shape);
    return true;
  }
  return false;
}

// Ordered comparisons. A raw (unwidened) selection predicate only ever
// reaches ExprOp::TRUTH (kexprTruth below), never this statement --
// KernelSpec.cpp's validateSignature now enforces that a predicateInputs
// operand is consumed by TRUTH and nothing else -- so both operands here
// always share lane.computeCode.
NnapiValue kexprCompare(NnapiExprLane& lane, const NnapiExprArgs& args) {
  ANeuralNetworksOperationType op;
  switch (args.node.op) {
    case ExprOp::CMP_LT: op = ANEURALNETWORKS_LESS; break;
    case ExprOp::CMP_LE: op = ANEURALNETWORKS_LESS_EQUAL; break;
    case ExprOp::CMP_GT: op = ANEURALNETWORKS_GREATER; break;
    case ExprOp::CMP_GE: op = ANEURALNETWORKS_GREATER_EQUAL; break;
    case ExprOp::CMP_EQ: op = ANEURALNETWORKS_EQUAL; break;
    case ExprOp::CMP_NE: op = ANEURALNETWORKS_NOT_EQUAL; break;
    default:
      THROW_EXCEPTION("NnapiKernelExprLane: KernelExpr op has no direct NNAPI comparison statement");
      return {};
  }
  const std::vector<uint32_t> outShape = nnapiBroadcastShape(args.a->shape, args.b->shape);
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, {args.a->operand, args.b->operand}, ANEURALNETWORKS_TENSOR_BOOL8, outShape,
                    &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, outShape);
}

// ExprOp::TRUTH (truthy(), KernelSpecOpTable.cpp): native truthiness of `a`,
// tested directly in `a`'s own type -- a raw (unwidened) selection
// predicate's NnapiValue already keeps its native typeCode apart from a
// widened operand's, and this is now the raw operand's one permitted
// consumer (KernelSpec.cpp's validateSignature). Mapped directly, never
// composed: composing would rebuild a CMP_NE(a, 0) node, which
// validateSignature now rejects for a raw operand. The zero is built
// exactly in `a`'s own type via addLiteralInType (exact for every type this
// lane holds).
NnapiValue kexprTruth(NnapiExprLane& lane, const NnapiExprArgs& args) {
  NnapiValue zero;
  if (!addLiteralInType(lane, args.a->typeCode, {1U}, 0.0, &zero)) {
    lane.failed = true;
    return {};
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_NOT_EQUAL, {args.a->operand, zero.operand},
                    ANEURALNETWORKS_TENSOR_BOOL8, args.a->shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, args.a->shape);
}

NnapiValue kexprLogical(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const ANeuralNetworksOperationType op =
      args.node.op == ExprOp::AND ? ANEURALNETWORKS_LOGICAL_AND : ANEURALNETWORKS_LOGICAL_OR;
  const std::vector<uint32_t> outShape = nnapiBroadcastShape(args.a->shape, args.b->shape);
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, {args.a->operand, args.b->operand}, ANEURALNETWORKS_TENSOR_BOOL8, outShape,
                    &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, outShape);
}

NnapiValue kexprSelect(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const std::vector<uint32_t> outShape =
      nnapiBroadcastShape(nnapiBroadcastShape(args.a->shape, args.b->shape), args.c->shape);
  NnapiValue cond, ifTrue, ifFalse;
  if (!nnapiBroadcastTo(lane.ctx, *args.a, outShape, &cond) ||
      !nnapiBroadcastTo(lane.ctx, *args.b, outShape, &ifTrue) ||
      !nnapiBroadcastTo(lane.ctx, *args.c, outShape, &ifFalse)) {
    lane.failed = true;
    return {};
  }
  uint32_t outIdx = 0;
  const bool ok =
      lane.computeCode == ANEURALNETWORKS_TENSOR_BOOL8
          ? addBoolSelect(lane.ctx, cond.operand, ifTrue.operand, ifFalse.operand, outShape, &outIdx)
          : addOperation(lane.ctx, ANEURALNETWORKS_SELECT, {cond.operand, ifTrue.operand, ifFalse.operand},
                         lane.computeCode, outShape, &outIdx);
  if (!ok) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, lane.computeCode, outShape);
}

// STORAGE_ROUND is a NARROW(compute -> storage) immediately re-WIDENed
// (storage -> compute) through the op's own declared storage dtype
// (KernelExpr.h). Both legs are ANEURALNETWORKS_CAST (kexprStorageRound
// below), so whether the round trip is exact is exactly the conversion pair
// nnapiTensorTable()'s covers(WIDEN)/covers(NARROW) declare (ADR-0141
// "Conversions, ordered picks, quotients and native regions are table
// facts") -- a table fact, not a hardcoded storage-code list here. The same
// type on both ends (lane.compute == lane.storage) is always admitted
// (conversionRejection's own from == to identity).
kernelspec::RouteVerdict admitStorageRoundCastable(const NnapiExprLane& lane, const ExprNode&) {
  kernelspec::RouteVerdict illegal = nnapiTensorTable().conversionRejection(kernelspec::TensorOp::NARROW, lane.compute, lane.storage);
  if (!illegal.empty()) return illegal;
  return nnapiTensorTable().conversionRejection(kernelspec::TensorOp::WIDEN, lane.storage, lane.compute);
}

// A width/precision truncation barrier (KernelExpr.h), not rounding: CAST
// down to the op's declared storage dtype, then back up to the compute type.
NnapiValue kexprStorageRound(NnapiExprLane& lane, const NnapiExprArgs& args) {
  if (lane.storageCode == lane.computeCode) return *args.a;
  uint32_t downIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {args.a->operand}, lane.storageCode, args.a->shape, &downIdx)) {
    lane.failed = true;
    return {};
  }
  uint32_t upIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {downIdx}, lane.computeCode, args.a->shape, &upIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(upIdx, lane.computeCode, args.a->shape);
}

// ExprOp::INPUT_GATHER: args.gatherInput selects lane.arguments[gatherInput] (the gathered
// operand, the slot's own immutable model operand -- the same source every
// argument-sourced gathered read uses, never the per-position READ value the
// graph bind carries, which is element 0 on a broadcast read);
// args.gatherCoords holds one already-emitted whole-tensor coordinate value per axis of that operand, in
// its own real axis order (KernelExpr.h's ExprOp::INPUT_GATHER contract; emitExpr/KernelExprEmitter.h
// populates both fields before calling this statement). A coordinate may still hold the row's
// TENSOR_FLOAT32 compute type (an integral-meaning value evaluated under a float row), so each is cast to
// TENSOR_INT32 through ANEURALNETWORKS_CAST (identity when already TENSOR_INT32 -- the same CAST op
// kexprStorageRound above already uses for a round trip) before KernelSpec's own TensorizedCarriedRegion::
// gather folds the coordinates row-major (this lane supplies only the index arithmetic and the
// reshape-then-EMBEDDING_LOOKUP primitive, tensorizedGather above).
NnapiValue kexprGather(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const NnapiValue& source = lane.arguments.at(static_cast<size_t>(args.gatherInput));
  const std::vector<NnapiValue>& coords = *args.gatherCoords;
  if (coords.size() != source.shape.size())
    THROW_EXCEPTION("NNAPI INPUT_GATHER coordinate count does not match the gathered input's rank");
  std::vector<NnapiValue> coordinates(coords.size());
  for (size_t axis = 0; axis < coords.size(); ++axis) {
    NnapiValue coord = coords[axis];
    if (coord.typeCode != ANEURALNETWORKS_TENSOR_INT32) {
      uint32_t castIdx = 0;
      if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {coord.operand}, ANEURALNETWORKS_TENSOR_INT32, coord.shape,
                        &castIdx)) {
        lane.failed = true;
        return {};
      }
      coord = NnapiValue(castIdx, ANEURALNETWORKS_TENSOR_INT32, coord.shape);
    }
    NnapiValue broadcastCoord;
    if (!nnapiBroadcastTo(lane.ctx, coord, lane.shape, &broadcastCoord)) {
      lane.failed = true;
      return {};
    }
    coordinates[axis] = broadcastCoord;
  }
  return kernelspec::TensorizedCarriedRegion<NnapiExprLane>(lane).gather(
      source, nnapiLongShape(source.shape), kernelspec::nnapiStorageElements().dataTypeOf(source.typeCode),
      coordinates, nnapiLongShape(lane.shape));
}

// ExprOp::OUTPUT_COORD (ADR-0134): the destination element's own coordinate along output axis
// args.node.index, under lane.shape (the invocation's own whole-space output shape -- every other
// ExprGraph value this lane maps already spans it). A coordinate is a function of the output extents
// alone, so it is a model constant (like tokenIota below and FILL): the exact TENSOR_INT32 or
// TENSOR_FLOAT32 integer values written into the model as an operand value
// (ANeuralNetworksModel_setOperandValue), a named operand and not an op this lane computes per call.
// NNAPI has no iota/arange operation either way, hence the same two compute-code branches and
// addInt32Constant/addFreshOperand reuse as tokenIota, just over the full output shape instead of one
// axis alone: unlike an IOTA token (kept deliberately small for a later central OFFSET/BELOW
// combination), this leaf is consumed directly as an ordinary whole-tensor value -- e.g.
// INPUT_GATHER's own gatherCoords above wants one already-whole-shaped coordinate per axis, not a
// broadcastable stand-in. A negative index counts from the end (kernelspec::exprOutputCoordAxis against
// lane.shape), so outputCoord(-1) reads the last axis at any rank.
NnapiValue kexprOutputCoord(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("NNAPI OUTPUT_COORD axis out of range");
  const auto axis = static_cast<size_t>(resolved);
  LongType stride = 1;
  for (size_t d = axis + 1; d < lane.shape.size(); ++d) stride *= static_cast<LongType>(lane.shape[d]);
  const LongType extent = static_cast<LongType>(lane.shape[axis]);
  LongType count = 1;
  for (uint32_t d : lane.shape) count *= static_cast<LongType>(d);
  uint32_t outIdx = 0;
  if (lane.computeCode == ANEURALNETWORKS_TENSOR_INT32) {
    std::vector<int32_t> positions(static_cast<size_t>(count));
    for (LongType i = 0; i < count; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>((i / stride) % extent);
    if (!addInt32Constant(lane.ctx, lane.shape, std::move(positions), &outIdx)) {
      lane.failed = true;
      return {};
    }
  } else if (lane.computeCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    if (!addFreshOperand(lane.ctx, ANEURALNETWORKS_TENSOR_FLOAT32, lane.shape, &outIdx)) {
      lane.failed = true;
      return {};
    }
    std::vector<float> positions(static_cast<size_t>(count));
    for (LongType i = 0; i < count; ++i) positions[static_cast<size_t>(i)] = static_cast<float>((i / stride) % extent);
    lane.ctx.floatPool->push_back(std::move(positions));
    if (ANeuralNetworksModel_setOperandValue(lane.ctx.model, outIdx, lane.ctx.floatPool->back().data(),
                                             lane.ctx.floatPool->back().size() * sizeof(float)) !=
        ANEURALNETWORKS_NO_ERROR) {
      lane.failed = true;
      return {};
    }
  } else {
    THROW_EXCEPTION("NNAPI OUTPUT_COORD holds coordinates only in a TENSOR_INT32 or TENSOR_FLOAT32 compute type");
  }
  return NnapiValue(outIdx, lane.computeCode, lane.shape);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis args.node.index under lane.shape -- the bound the
// coordinate kexprOutputCoord just above writes stays below. The extent is a function of the output's
// extents alone, so like FILL (and like that coordinate) it is a model constant: a whole-shape operand
// of one exact TENSOR_INT32 / TENSOR_FLOAT32 value written into the model once (the lane's own
// addConstantFill, ANeuralNetworksModel_setOperandValue), a named operand and not an op this lane
// computes per call. The axis is resolved by the one resolver OUTPUT_COORD uses
// (kernelspec::exprOutputCoordAxis against lane.shape), so a negative index counts from the end. Typed
// like OUTPUT_COORD: no other compute type holds one here.
NnapiValue kexprOutputExtent(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("NNAPI OUTPUT_EXTENT axis out of range");
  if (lane.computeCode != ANEURALNETWORKS_TENSOR_INT32 && lane.computeCode != ANEURALNETWORKS_TENSOR_FLOAT32)
    THROW_EXCEPTION("NNAPI OUTPUT_EXTENT holds extents only in a TENSOR_INT32 or TENSOR_FLOAT32 compute type");
  uint32_t outIdx = 0;
  if (!addConstantFill(lane.ctx, lane.computeCode, lane.shape,
                       static_cast<double>(lane.shape[static_cast<size_t>(resolved)]), &outIdx)) {
    lane.failed = true;
    return {};
  }
  return NnapiValue(outIdx, lane.computeCode, lane.shape);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): lane.reduceFoldShape/
// reduceFoldAxes are bound by KernelTemplates.h's emittedPass for the duration of this pass's own
// .map() call -- the pass's pre-reduction shape and which of its axes are reduced (RowDispatch.cpp's
// admitGeometry already proves them ascending and distinct). The same model constant
// kexprOutputCoord just above writes for one output axis's own coordinate (NNAPI has no iota/arange
// operation either way), generalized to several reduced axes: each flat index decodes its own
// per-axis coordinate against the full reduceFoldShape (the same (i / stride) % extent kexprOutputCoord
// uses for its one axis), and just the reduced axes' coordinates fold into one position, weighted by
// that axis's own stride AMONG JUST THE REDUCED AXES -- a per-axis-stride fold over just the reduced
// axes of this pass's own presented shape, rather than every axis of one operand (ExprOp::INPUT_GATHER's
// own row-major offset, which routes through KernelSpec's TensorizedCarriedRegion::gather instead).
NnapiValue kexprReduceOrdinal(NnapiExprLane& lane, const NnapiExprArgs&) {
  if (!lane.reduceFoldBound)
    THROW_EXCEPTION("NnapiKernelExprLane: REDUCE_POSITION reached before emittedPass bound a reduce fold shape");
  const std::vector<LongType>& shape = lane.reduceFoldShape;
  const std::vector<int>& axes = lane.reduceFoldAxes;
  if (axes.empty()) THROW_EXCEPTION("NnapiKernelExprLane: REDUCE_POSITION reached with no reduced axes bound");
  std::vector<LongType> fullStride(shape.size(), 1);
  for (size_t d = shape.size() - 1; d-- > 0;) fullStride[d] = fullStride[d + 1] * shape[d + 1];
  std::vector<LongType> reducedStride(axes.size(), 1);
  for (size_t ri = 1; ri < axes.size(); ++ri) {
    const size_t i = axes.size() - 1 - ri;
    reducedStride[i] = reducedStride[i + 1] * shape[static_cast<size_t>(axes[i + 1])];
  }
  LongType count = 1;
  for (LongType extent : shape) count *= extent;
  std::vector<uint32_t> dims(shape.size());
  for (size_t d = 0; d < shape.size(); ++d) dims[d] = static_cast<uint32_t>(shape[d]);
  auto positionAt = [&](LongType flat) {
    LongType position = 0;
    for (size_t k = 0; k < axes.size(); ++k) {
      const auto axis = static_cast<size_t>(axes[k]);
      const LongType coord = (flat / fullStride[axis]) % shape[axis];
      position += coord * reducedStride[k];
    }
    return position;
  };
  uint32_t outIdx = 0;
  if (lane.computeCode == ANEURALNETWORKS_TENSOR_INT32) {
    std::vector<int32_t> positions(static_cast<size_t>(count));
    for (LongType i = 0; i < count; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(positionAt(i));
    if (!addInt32Constant(lane.ctx, dims, std::move(positions), &outIdx)) {
      lane.failed = true;
      return {};
    }
  } else if (lane.computeCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    if (!addFreshOperand(lane.ctx, ANEURALNETWORKS_TENSOR_FLOAT32, dims, &outIdx)) {
      lane.failed = true;
      return {};
    }
    std::vector<float> positions(static_cast<size_t>(count));
    for (LongType i = 0; i < count; ++i) positions[static_cast<size_t>(i)] = static_cast<float>(positionAt(i));
    lane.ctx.floatPool->push_back(std::move(positions));
    if (ANeuralNetworksModel_setOperandValue(lane.ctx.model, outIdx, lane.ctx.floatPool->back().data(),
                                             lane.ctx.floatPool->back().size() * sizeof(float)) !=
        ANEURALNETWORKS_NO_ERROR) {
      lane.failed = true;
      return {};
    }
  } else {
    THROW_EXCEPTION("NNAPI REDUCE_POSITION holds positions only in a TENSOR_INT32 or TENSOR_FLOAT32 compute type");
  }
  return NnapiValue(outIdx, lane.computeCode, dims);
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): defined below, after
// nnapiSaturatingFloatToInt32/tokenNarrow -- the same already-proven
// primitives this lane's own storage-boundary NARROW dispatches on.
// Forward-declared here so SD_NNAPI_EXPR_TRANSLATIONS's MAP(CONVERT, ...)
// below can name it before its definition further down this file.
NnapiValue kexprConvert(NnapiExprLane& lane, const NnapiExprArgs& args);

// A statement's result as the lane records it (NnapiValue::type). The statement returns the type its operand code
// holds. A position -- the plan's INT64 (ExprWalkPlan::positionValue: REDUCE_POSITION's value, a
// positionCarrierConst literal, and every numeric node or SELECT over one) -- rests on the compute code, which
// holds it exactly (the central span rule proves every position fits the compute type), so its result records
// INT64 and exprValueType answers the type the plan sees, not the code's. A CONVERT records its own target
// (kexprConvert): the plan holds it in that type whatever the position fact says (typeExprWalk's CONVERT case).
template <NnapiValue (*Statement)(NnapiExprLane&, const NnapiExprArgs&)>
NnapiValue nnapiRecordedStatement(NnapiExprLane& lane, const NnapiExprArgs& args) {
  NnapiValue value = Statement(lane, args);
  if (args.position && !args.booleanResult && value.valid && args.node.op != ExprOp::CONVERT)
    value.type = DataType::INT64;
  return value;
}

// Every ExprOp assignment this table makes is the SD_NNAPI_EXPR_TRANSLATIONS
// list (NnapiLaneMetadata.h): the ANEURALNETWORKS_* operation each statement
// translates to, and a stated reject for each op NNAPI implements no
// operation for -- see that macro's doc comment and this file's own header
// comment above for the per-op evidence (why EXP/LOG/SIN/POW/TANH are
// ADMIT()'d under the approximate-transcendental permission rather than
// mapped unconditionally, why MIN/MAX/FMA/COS/TAN stay central compositions
// the table leaves unassigned, why DIV additionally declines an INTEGRAL
// invocation, why FMOD, the bitwise ops, POSITION_WORD, BOUNDED_LOOP and
// BITCAST are rejects, and why OUTPUT_COORD / REDUCE_POSITION are model
// constants). That evidence lives next to the one
// list both this table and NnapiLaneMetadata.cpp's nnapiMetadataExprTable()
// expand, so it cannot describe one table while the other silently drifts.
const kernelspec::ExprLaneTable<NnapiExprLane>& nnapiExprTable() {
  static const kernelspec::ExprLaneTable<NnapiExprLane> table = [] {
    kernelspec::ExprLaneTable<NnapiExprLane> lane;
    // ADR-0184: this table is the vendor op list of the NNAPI delegation lane. NNAPI's public API has no
    // custom-operation or extension point a framework can use to splice host code into a compiled
    // ANeuralNetworksModel, so the lane hosts no native region and supplies nothing: a composite op whose own
    // composition (ExprLaneTable::laneReachOf) reaches only ops this table maps is exactly as exact composed as it
    // would be mapped, so seal()'s derivation answers COMPOSE for it, and a derived reject when it reaches an op the
    // vendor does not implement. A slot reaching a rejected op is declined and runs on another lane.
    lane.delegatingVendorOps();
    // A position rests on the TENSOR_INT32 / TENSOR_FLOAT32 compute code (nnapiRecordedStatement), never a 64-bit
    // value: central admission proves every position within it (ExprLaneTable::positionsOnNarrowCarrier) or the slot
    // routes.
    lane.positionsOnNarrowCarrier();
    // Every statement registers through nnapiRecordedStatement (above), which records the plan's INT64 over a
    // position's result. VENDOR names the ANEURALNETWORKS_* operation the statement translates to and REASON states
    // what NNAPI lacks: both are table data the vendor op list report prints.
#define SD_NNAPI_MAP(OP, STATEMENT, VENDOR) lane.map(ExprOp::OP, nnapiRecordedStatement<STATEMENT>, nullptr, VENDOR);
#define SD_NNAPI_ADMIT(OP, STATEMENT, ADMISSION, VENDOR) \
  lane.map(ExprOp::OP, nnapiRecordedStatement<STATEMENT>, ADMISSION, VENDOR);
#define SD_NNAPI_REJECT(OP, REASON) lane.reject(ExprOp::OP, REASON);
    SD_NNAPI_EXPR_TRANSLATIONS(NnapiExprLane, SD_NNAPI_MAP, SD_NNAPI_ADMIT, SD_NNAPI_REJECT)
#undef SD_NNAPI_MAP
#undef SD_NNAPI_ADMIT
#undef SD_NNAPI_REJECT
    lane.seal(kernelspec::kEngineNnapi);
    return lane;
  }();
  return table;
}

// ── tensor tokens (KernelTemplates.h) ───────────────────────────────────────
//
// The REDUCE template and the normalization template are kernelspec's; the
// lane supplies the NNAPI op for each tensor token. NNAPI reduces with its
// own REDUCE_SUM / REDUCE_PROD / REDUCE_MAX / REDUCE_MIN / ARGMAX / ARGMIN,
// so the lane EMITs REDUCE rather than expanding it from WIDEN/BROADCAST/etc.

using NnapiTokenArgs = kernelspec::TensorTokenArgs<NnapiExprLane::Value>;

std::vector<NnapiValue> tokenValue(NnapiValue value) { return {std::move(value)}; }

// Defined after NnapiConversionLane (below): a HALF value widened to FLOAT32
// with its NaN pinned to the canonical bits (composeFloatWiden, ADR-0154).
bool nnapiHalfWiden(const NnapiKernelExprContext& ctx, const NnapiValue& src, NnapiValue* out);

std::vector<NnapiValue> tokenWiden(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& src = args.operands[0];
  // A BFLOAT16 input arrives as its exact FLOAT32 value (nnapiPresentBf16Arguments), so it widens on as that FLOAT32.
  const bool bf16 = args.type == DataType::BFLOAT16;
  if (bf16 && src.typeCode != ANEURALNETWORKS_TENSOR_FLOAT32) {
    lane.failureReason = "a BFLOAT16 WIDEN reached a value that is not its input's exact FLOAT32 presentation";
    lane.failed = true;
    return {};
  }
  const int32_t srcCode = bf16 ? ANEURALNETWORKS_TENSOR_FLOAT32 : dataTypeToNnapiCode(args.type);
  if (srcCode < 0) {
    lane.failed = true;
    return {};
  }
  if (srcCode == lane.computeCode) return tokenValue(src);
  if (srcCode == ANEURALNETWORKS_TENSOR_FLOAT16 && lane.computeCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    NnapiValue widened;
    if (!nnapiHalfWiden(lane.ctx, src, &widened)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(widened);
  }
  if (srcCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    // BOOL -> numeric has no verified ANEURALNETWORKS_CAST row (nnapiTensorTable()'s
    // own CAST round-trip comment below): canonicalize through SELECT(b, 1, 0)
    // instead, exactly the canonicalization aclCastConvert (AclKernelExprLane.cpp)
    // and this file's own NnapiConversionLane::select already use for the
    // identical boundary -- a vendor SELECT is unconditionally exact, never an
    // unverified CAST contract.
    NnapiValue one, zero;
    if (!addLiteralInType(lane, lane.computeCode, src.shape, 1.0, &one) ||
        !addLiteralInType(lane, lane.computeCode, src.shape, 0.0, &zero)) {
      lane.failed = true;
      return {};
    }
    uint32_t outIdx = 0;
    if (!addOperation(lane.ctx, ANEURALNETWORKS_SELECT, {src.operand, one.operand, zero.operand}, lane.computeCode,
                      src.shape, &outIdx)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(NnapiValue(outIdx, lane.computeCode, src.shape));
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {src.operand}, lane.computeCode, src.shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, lane.computeCode, src.shape));
}

// ConversionCompositions.h's ConversionLane over this lane's own verified
// NNAPI statements (ADR-0141 single-source audit): the former hand
// body below approximated the clamp ceiling as hi - hi * (FLT_EPSILON * 0.5f)
// instead of the exact SaturatingConversionPlan::clampHigh (the largest
// FLOAT32 value strictly below 2^31, computed once via std::frexp/std::ldexp
// on the real bound, not an epsilon fraction of it) -- the one real
// divergence from composeSaturatingFloatToInt a hand-transcription traced
// step for step otherwise matched exactly. convert() still pre-truncates
// toward zero (NEG/FLOOR/NEG, the same construction the former hand body
// used for its own `truncated`) before ANEURALNETWORKS_CAST: the NDK
// reference for ANEURALNETWORKS_CAST documents no rounding, saturation or
// NaN rule for a float -> integer conversion, so the value CAST ever sees
// must already be integral and in range, where every implementation agrees.
struct NnapiConversionLane {
  using Value = NnapiValue;
  const NnapiKernelExprContext& ctx;
  const std::vector<uint32_t>& dims;
  bool failed = false;

  bool op(ANeuralNetworksOperationType code, std::vector<uint32_t> ins, int32_t type, uint32_t* idx) {
    return addOperation(ctx, code, std::move(ins), type, dims, idx);
  }
  bool fill(int32_t type, double value, uint32_t* idx) { return addConstantFill(ctx, type, dims, value, idx); }

  Value constant(double value, DataType type) {
    uint32_t idx = 0;
    const int32_t code = dataTypeToNnapiCode(type);
    if (!fill(code, value, &idx)) failed = true;
    return NnapiValue(idx, code, dims);
  }
  // INT32: the exact max bit pattern of composeSaturatingFloatToInt's
  // patchMax step, a plain typed fill of the raw (two's-complement) value.
  // FLOAT32: composeFloatWiden's canonical NaN, its 32 bits copied in as
  // they are (addFloat32BitsFill).
  Value bitsConstant(uint64_t bits, DataType type) {
    if (dataTypeToNnapiCode(type) == ANEURALNETWORKS_TENSOR_FLOAT32) {
      uint32_t idx = 0;
      if (!addFloat32BitsFill(ctx, dims, static_cast<uint32_t>(bits), &idx)) failed = true;
      return NnapiValue(idx, ANEURALNETWORKS_TENSOR_FLOAT32, dims);
    }
    if (dataTypeToNnapiCode(type) != ANEURALNETWORKS_TENSOR_INT32)
      THROW_EXCEPTION("NnapiConversionLane: bitsConstant has no typed constant for this DataType");
    uint32_t idx = 0;
    if (!fill(ANEURALNETWORKS_TENSOR_INT32, static_cast<double>(static_cast<int32_t>(bits)), &idx)) failed = true;
    return NnapiValue(idx, ANEURALNETWORKS_TENSOR_INT32, dims);
  }
  // A plain widen (composeSaturatingFloatToInt's own pre-widen of a HALF
  // source into plan.floatType, FLOAT32) for any non-INT32 target; a float ->
  // INT32 target pre-truncates toward zero first, exactly as the former hand
  // body's `truncated` did, before the one CAST that narrows.
  Value convert(const Value& x, DataType, DataType to) {
    const int32_t targetCode = dataTypeToNnapiCode(to);
    if (targetCode != ANEURALNETWORKS_TENSOR_INT32) {
      uint32_t idx = 0;
      if (!op(ANEURALNETWORKS_CAST, {x.operand}, targetCode, &idx)) failed = true;
      return NnapiValue(idx, targetCode, dims);
    }
    uint32_t zero = 0, negative = 0, negated = 0, negatedFloor = 0, up = 0, down = 0, truncated = 0, narrowed = 0;
    if (!fill(x.typeCode, 0.0, &zero) ||
        !op(ANEURALNETWORKS_LESS, {x.operand, zero}, ANEURALNETWORKS_TENSOR_BOOL8, &negative) ||
        !op(ANEURALNETWORKS_NEG, {x.operand}, x.typeCode, &negated) ||
        !op(ANEURALNETWORKS_FLOOR, {negated}, x.typeCode, &negatedFloor) ||
        !op(ANEURALNETWORKS_NEG, {negatedFloor}, x.typeCode, &up) ||
        !op(ANEURALNETWORKS_FLOOR, {x.operand}, x.typeCode, &down) ||
        !op(ANEURALNETWORKS_SELECT, {negative, up, down}, x.typeCode, &truncated) ||
        !op(ANEURALNETWORKS_CAST, {truncated}, targetCode, &narrowed)) {
      failed = true;
      return {};
    }
    return NnapiValue(narrowed, targetCode, dims);
  }
  Value bitcast(const Value&, DataType, DataType) {
    THROW_EXCEPTION("NnapiConversionLane: bitcast is not needed by any composition this lane uses");
    return {};
  }
  Value unary(ExprOp, const Value&, DataType) {
    THROW_EXCEPTION("NnapiConversionLane: unary is not needed by any composition this lane uses");
    return {};
  }
  Value binary(ExprOp, const Value&, const Value&, DataType) {
    THROW_EXCEPTION("NnapiConversionLane: binary is not needed by any composition this lane uses");
    return {};
  }
  Value compare(ExprOp exprOp, const Value& a, const Value& b, DataType) {
    ANeuralNetworksOperationType code;
    switch (exprOp) {
      case ExprOp::CMP_NE: code = ANEURALNETWORKS_NOT_EQUAL; break;
      case ExprOp::CMP_LT: code = ANEURALNETWORKS_LESS; break;
      case ExprOp::CMP_GT: code = ANEURALNETWORKS_GREATER; break;
      case ExprOp::CMP_GE: code = ANEURALNETWORKS_GREATER_EQUAL; break;
      default:
        THROW_EXCEPTION("NnapiConversionLane: compare op not needed by any composition this lane uses");
        return {};
    }
    uint32_t idx = 0;
    if (!op(code, {a.operand, b.operand}, ANEURALNETWORKS_TENSOR_BOOL8, &idx)) failed = true;
    return NnapiValue(idx, ANEURALNETWORKS_TENSOR_BOOL8, dims);
  }
  Value select(const Value& p, const Value& a, const Value& b, DataType) {
    uint32_t idx = 0;
    if (!op(ANEURALNETWORKS_SELECT, {p.operand, a.operand, b.operand}, a.typeCode, &idx)) failed = true;
    return NnapiValue(idx, a.typeCode, dims);
  }
  Value logical(ExprOp, const Value&, const Value&) {
    THROW_EXCEPTION("NnapiConversionLane: logical is not needed by any composition this lane uses");
    return {};
  }
};

// Native's saturating float -> int32 (types/saturating_cast.h's
// saturatingFloatToInt<float, int32_t>: NaN -> 0, truncate toward zero, clamp
// to INT32's range) is composeSaturatingFloatToInt (ConversionCompositions.h)
// over NnapiConversionLane above. A float16 source widens to float32 first,
// exactly, as native widens it (composeSaturatingFloatToInt's own
// plan.floatType step, through NnapiConversionLane::convert's plain-widen
// branch).
bool nnapiSaturatingFloatToInt32(const NnapiKernelExprContext& ctx, const NnapiValue& src, NnapiValue* out) {
  NnapiConversionLane lane{ctx, src.shape};
  const DataType from = src.typeCode == ANEURALNETWORKS_TENSOR_FLOAT16 ? DataType::HALF : DataType::FLOAT32;
  *out = kernelspec::composeSaturatingFloatToInt(lane, src, from, DataType::INT32);
  return !lane.failed;
}

// FLOAT_WIDEN (TENSOR_FLOAT16 -> TENSOR_FLOAT32) is composeFloatWiden
// (ConversionCompositions.h) over NnapiConversionLane: ANEURALNETWORKS_CAST
// documents no NaN rule, and every HALF NaN widens to the one canonical NaN
// (ADR-0154). Declared above tokenWiden.
bool nnapiHalfWiden(const NnapiKernelExprContext& ctx, const NnapiValue& src, NnapiValue* out) {
  NnapiConversionLane lane{ctx, src.shape};
  *out = kernelspec::composeFloatWiden(lane, src, DataType::HALF, DataType::FLOAT32);
  return !lane.failed;
}

std::vector<NnapiValue> tokenNarrow(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const int32_t targetCode = dataTypeToNnapiCode(args.type);
  if (targetCode < 0) {
    lane.failed = true;
    return {};
  }
  const NnapiValue& src = args.operands[0];
  // A NARROW from INT64 (args.from) is a position's store: the plan holds a position at INT64 (ExprWalkPlan::
  // positionValue) and nnapiRecordedStatement records INT64 on the TENSOR_INT32 / TENSOR_FLOAT32 compute code that
  // holds it. Every leg below reads src.typeCode, the code's own type, so the result is native's static_cast of the
  // INT64 value into the storage exactly when the code holds that value -- and it does for every admitted walk: the
  // lane declares ExprLaneTable::positionsOnNarrowCarrier, so central admission (checkComposedExprLane) admits a walk
  // only when exprIntegerBounds proves every position node, derived ones included, within the code's exact integers,
  // and the slot routes otherwise. Every storage (INT32, F32, HALF, BOOL) then converts the same integer native
  // converts. Any other INT64 source has no code here (nnapiStorageElements has no INT64 entry), so it is refused.
  if (args.from == DataType::INT64 &&
      (src.type != DataType::INT64 ||
       (src.typeCode != ANEURALNETWORKS_TENSOR_INT32 && src.typeCode != ANEURALNETWORKS_TENSOR_FLOAT32)))
    THROW_EXCEPTION((std::string("NnapiExprLane: NARROW from INT64 into ") + DataTypeUtils::asString(args.type) +
                     " reached a value that is not a position on the INT32/FLOAT32 code (recorded " +
                     DataTypeUtils::asString(src.type) + ")")
                        .c_str());
  if (targetCode == src.typeCode) return tokenValue(src);
  if (targetCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    // NARROW's only reachable BOOL target used to be a selection's all-BOOL
    // value route (KernelExprEmitter.cpp's output.boolean comment: a value-
    // routing body binding its output's storage to BOOL "reaches the
    // ordinary NARROW path ... exactly like any other integral-compute
    // value output"), caught by the identity check above since that value
    // is already TENSOR_BOOL8. A genuine numeric -> BOOL narrow is x != 0
    // (NaN != 0 is also true, matching native truthiness): the same
    // ANEURALNETWORKS_NOT_EQUAL-against-zero composition kexprTruth above
    // already uses for a raw predicate, never ANEURALNETWORKS_CAST's own
    // unverified float/int -> TENSOR_BOOL8 contract. The zero literal is
    // built exactly in `src`'s own type via addLiteralInType, the same
    // helper kexprTruth uses.
    NnapiValue zero;
    if (!addLiteralInType(lane, src.typeCode, src.shape, 0.0, &zero)) {
      lane.failed = true;
      return {};
    }
    uint32_t outIdx = 0;
    if (!addOperation(lane.ctx, ANEURALNETWORKS_NOT_EQUAL, {src.operand, zero.operand}, ANEURALNETWORKS_TENSOR_BOOL8,
                      src.shape, &outIdx)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, src.shape));
  }
  if (targetCode == ANEURALNETWORKS_TENSOR_INT32 &&
      (src.typeCode == ANEURALNETWORKS_TENSOR_FLOAT32 || src.typeCode == ANEURALNETWORKS_TENSOR_FLOAT16)) {
    NnapiValue narrowed;
    if (!nnapiSaturatingFloatToInt32(lane.ctx, src, &narrowed)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(narrowed);
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {src.operand}, targetCode, src.shape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, targetCode, src.shape));
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): the explicit dtype
// transition node, over the identical dispatch tokenNarrow above already
// runs at the storage boundary -- identity, x != 0 for a BOOL target (the
// same ANEURALNETWORKS_NOT_EQUAL-against-zero composition kexprTruth uses),
// the dedicated saturating float->INT32 rule (nnapiSaturatingFloatToInt32),
// and the plain ANEURALNETWORKS_CAST otherwise -- never a second conversion
// path. `from` is read off the operand's own NNAPI tensor code (an
// NnapiValue always carries its real typeCode), never assumed.
NnapiValue kexprConvert(NnapiExprLane& lane, const NnapiExprArgs& args) {
  const NnapiValue& x = *args.a;
  const DataType to = kernelspec::exprConvertTarget(args.node);
  const int32_t targetCode = dataTypeToNnapiCode(to);
  if (targetCode < 0) {
    THROW_EXCEPTION(("NnapiExprLane: CONVERT has no primitive for this lane's target DataType " +
                      DataTypeUtils::asString(to)).c_str());
    return {};
  }
  if (targetCode == x.typeCode) {
    // The same code holds the target: the result holds the CONVERT's target, whatever the operand recorded
    // over the code (a position's INT64).
    NnapiValue same = x;
    same.type = to;
    return same;
  }
  if (targetCode == ANEURALNETWORKS_TENSOR_BOOL8) {
    NnapiValue zero;
    if (!addLiteralInType(lane, x.typeCode, x.shape, 0.0, &zero)) {
      lane.failed = true;
      THROW_EXCEPTION("NnapiExprLane: CONVERT to BOOL failed to build its zero literal");
      return {};
    }
    uint32_t outIdx = 0;
    if (!addOperation(lane.ctx, ANEURALNETWORKS_NOT_EQUAL, {x.operand, zero.operand}, ANEURALNETWORKS_TENSOR_BOOL8,
                      x.shape, &outIdx)) {
      lane.failed = true;
      THROW_EXCEPTION("NnapiExprLane: CONVERT to BOOL failed");
      return {};
    }
    return NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_BOOL8, x.shape);
  }
  if (targetCode == ANEURALNETWORKS_TENSOR_INT32 &&
      (x.typeCode == ANEURALNETWORKS_TENSOR_FLOAT32 || x.typeCode == ANEURALNETWORKS_TENSOR_FLOAT16)) {
    NnapiValue narrowed;
    if (!nnapiSaturatingFloatToInt32(lane.ctx, x, &narrowed)) {
      lane.failed = true;
      THROW_EXCEPTION("NnapiExprLane: CONVERT saturating cast failed");
      return {};
    }
    return narrowed;
  }
  if (x.typeCode == ANEURALNETWORKS_TENSOR_FLOAT16 && targetCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    NnapiValue widened;
    if (!nnapiHalfWiden(lane.ctx, x, &widened)) {
      lane.failed = true;
      THROW_EXCEPTION("NnapiExprLane: CONVERT HALF -> FLOAT32 widening failed");
      return {};
    }
    return widened;
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_CAST, {x.operand}, targetCode, x.shape, &outIdx)) {
    lane.failed = true;
    THROW_EXCEPTION("NnapiExprLane: CONVERT cast failed");
    return {};
  }
  return NnapiValue(outIdx, targetCode, x.shape);
}

std::vector<NnapiValue> tokenFill(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const std::vector<uint32_t> dims = nnapiDims(args.shape);
  uint32_t outIdx = 0;
  if (!addLiteralFill(lane.ctx, lane.computeCode, dims, args.resolvedLiteral(), &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, lane.computeCode, dims));
}

// READ is the central expansion (TensorLaneTable::expandRead) over these
// structural primitives; the lane never places a read itself.
// PERMUTE: operands[0], or the bound stream whole, through TRANSPOSE with
// output axis d its axis axes[d]; with `axes` empty, 'f' reverses every axis
// and 'c' is the value itself.
std::vector<NnapiValue> tokenPermute(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& input =
      args.operands.empty() ? lane.streams.at(static_cast<size_t>(args.stream)) : args.operands[0];
  const int rank = static_cast<int>(input.shape.size());
  NnapiValue out;
  if (args.axes.empty()) {
    if (args.order != 'f' || rank <= 1) return tokenValue(input);
    if (!nnapiTransposeReverse(lane.ctx, input, &out)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(out);
  }
  if (static_cast<int>(args.axes.size()) != rank) THROW_EXCEPTION("NNAPI PERMUTE axes differ from the operand rank");
  std::vector<int32_t> perm;
  std::vector<uint32_t> newShape;
  for (int i = 0; i < rank; ++i) {
    const auto from = static_cast<size_t>(args.axes[static_cast<size_t>(i)]);
    perm.push_back(static_cast<int32_t>(from));
    newShape.push_back(input.shape.at(from));
  }
  uint32_t permOperand = 0, outIdx = 0;
  if (!addInt32Vector(lane.ctx, perm, &permOperand) ||
      !addOperation(lane.ctx, ANEURALNETWORKS_TRANSPOSE, {input.operand, permOperand}, input.typeCode, newShape,
                    &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, input.typeCode, newShape));
}

// PREFIX: the operand flattened in C order (RESHAPE), then its first `bound`
// elements (SLICE) when that is a strict prefix. SLICE's begin/size are
// TENSOR_INT32, so a strict prefix needs an INT32-addressable operand.
std::vector<NnapiValue> tokenPrefix(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& input = args.operands.at(0);
  LongType count = 1;
  for (uint32_t d : input.shape) {
    if (d == 0 || count > std::numeric_limits<LongType>::max() / d) {
      lane.failed = true;
      lane.failureReason = "PREFIX operand has invalid or overflowing dimensions";
      return {};
    }
    count *= d;
  }
  if (args.bound > count) THROW_EXCEPTION("NNAPI PREFIX takes more elements than its operand holds");
  if (count > std::numeric_limits<uint32_t>::max()) {
    lane.failed = true;
    lane.failureReason = "PREFIX operand exceeds NNAPI tensor dimensions";
    return {};
  }
  NnapiValue flat;
  if (!nnapiReshapeTo(lane.ctx, input, {static_cast<uint32_t>(count)}, &flat)) {
    lane.failed = true;
    return {};
  }
  if (args.bound < 0 || args.bound == count) return tokenValue(flat);
  if (count > std::numeric_limits<int32_t>::max()) {
    lane.failed = true;
    lane.failureReason = "PREFIX exceeds NNAPI SLICE dimension/index width";
    return {};
  }
  uint32_t begin = 0, size = 0, prefix = 0;
  if (!addInt32Vector(lane.ctx, {0}, &begin) ||
      !addInt32Vector(lane.ctx, {static_cast<int32_t>(args.bound)}, &size) ||
      !addOperation(lane.ctx, ANEURALNETWORKS_SLICE, {flat.operand, begin, size}, input.typeCode,
                    {static_cast<uint32_t>(args.bound)}, &prefix)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(prefix, input.typeCode, {static_cast<uint32_t>(args.bound)}));
}

// Numpy-style broadcast to `args.shape`: a lower-rank operand is right-aligned
// (leading size-1 axes, a metadata RESHAPE), then an identity size-1 axis TILEs
// by the target's extent, every other axis must already match. For TENSOR_BOOL8,
// neither ANEURALNETWORKS_RESHAPE nor ANEURALNETWORKS_TILE supports BOOL8
// (NeuralNetworksTypes.h), so boolean broadcast emits ANEURALNETWORKS_LOGICAL_OR
// against an all-false target tensor (native broadcasting, rank >= 1, bit-exact).
std::vector<NnapiValue> tokenBroadcast(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  NnapiValue out;
  if (!nnapiBroadcastTo(lane.ctx, args.operands[0], nnapiDims(args.shape), &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(std::move(out));
}

std::vector<NnapiValue> tokenReshape(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& src = args.operands[0];
  const std::vector<uint32_t> target = nnapiDims(args.shape);
  if (src.shape == target) return tokenValue(src);
  NnapiValue out;
  if (!nnapiReshapeTo(lane.ctx, src, target, &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

std::vector<NnapiValue> tokenHalves(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& src = args.operands[0];
  const int rank = static_cast<int>(src.shape.size());
  int axis = args.axes.at(0);
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank || (src.shape[static_cast<size_t>(axis)] % 2) != 0) {
    lane.failed = true;
    return {};
  }
  uint32_t axisOperand = 0, countOperand = 0;
  if (!addInt32Scalar(lane.ctx, axis, &axisOperand) || !addInt32Scalar(lane.ctx, 2, &countOperand)) {
    lane.failed = true;
    return {};
  }
  std::vector<uint32_t> halfShape = src.shape;
  halfShape[static_cast<size_t>(axis)] /= 2;
  uint32_t out0 = 0, out1 = 0;
  if (!addFreshOperand(lane.ctx, src.typeCode, halfShape, &out0) ||
      !addFreshOperand(lane.ctx, src.typeCode, halfShape, &out1)) {
    lane.failed = true;
    return {};
  }
  const std::vector<uint32_t> ins{src.operand, axisOperand, countOperand};
  nnapiCheckOpAbi(ANEURALNETWORKS_SPLIT, src.shape.size(), src.typeCode);
  if (lane.ctx.addOperation(ANEURALNETWORKS_SPLIT, ins, {out0, out1}) != ANEURALNETWORKS_NO_ERROR) {
    lane.failed = true;
    return {};
  }
  return {NnapiValue(out0, src.typeCode, halfShape), NnapiValue(out1, src.typeCode, halfShape)};
}

// PAD (TensorOp::PAD): operands[0] extended along its last axis with the resolved literal up to the last extent of
// args.shape, through ANEURALNETWORKS_PAD_V2 (the high side of the last dimension only: the operand's positions keep
// their place). The paddings are a TENSOR_INT32 [rank, 2] constant (front, back per dimension) and the pad value an
// ANEURALNETWORKS_FLOAT32 scalar for a TENSOR_FLOAT32 operand (NeuralNetworksTypes.h; no TENSOR_INT32 tuple, which the
// table's covers(PAD) mirrors). The fold masks the added positions to the pass identity, so the constant is never
// observed; only an expanded REDUCE asks for this token (admitGeometry).
std::vector<NnapiValue> tokenPad(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& src = args.operands.at(0);
  const size_t rank = src.shape.size();
  if (rank < 1 || args.shape.size() != rank)
    THROW_EXCEPTION("NNAPI PAD presented a shape of another rank than its operand");
  const LongType held = static_cast<LongType>(src.shape.back());
  const LongType extent = args.shape.back();
  if (extent < held) THROW_EXCEPTION("NNAPI PAD presented a width narrower than its operand");
  if (extent == held) return tokenValue(src);
  nnapiCheckOpAbi(ANEURALNETWORKS_PAD_V2, rank, src.typeCode);
  if (src.typeCode != ANEURALNETWORKS_TENSOR_FLOAT32) {
    lane.failed = true;
    lane.failureReason = "ANEURALNETWORKS_PAD_V2 pads TENSOR_FLOAT16, TENSOR_FLOAT32 and quantized tensors only";
    return {};
  }
  // The literal in the operand's own type, resolved exactly as addLiteralFill resolves a FILL: an integral literal is
  // its central bit pattern, a floating one its value.
  const kernelspec::ExprLiteral literal = args.resolvedLiteral();
  const float padValue = literal.integral ? static_cast<float>(nnapiLiteralValue(ANEURALNETWORKS_TENSOR_FLOAT32, literal))
                                          : static_cast<float>(literal.value);
  std::vector<int32_t> paddings(rank * 2, 0);
  paddings[rank * 2 - 1] = static_cast<int32_t>(extent - held);
  uint32_t paddingsOperand = 0, padValueOperand = 0;
  if (!addInt32Constant(lane.ctx, {static_cast<uint32_t>(rank), 2U}, std::move(paddings), &paddingsOperand) ||
      !addFreshOperand(lane.ctx, ANEURALNETWORKS_FLOAT32, {}, &padValueOperand)) {
    lane.failed = true;
    return {};
  }
  lane.ctx.floatPool->push_back(std::vector<float>{padValue});
  if (ANeuralNetworksModel_setOperandValue(lane.ctx.model, padValueOperand, lane.ctx.floatPool->back().data(),
                                           sizeof(float)) != ANEURALNETWORKS_NO_ERROR) {
    lane.failed = true;
    return {};
  }
  std::vector<uint32_t> target;
  target.reserve(args.shape.size());
  for (LongType d : args.shape) target.push_back(static_cast<uint32_t>(d));
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_PAD_V2, {src.operand, paddingsOperand, padValueOperand}, src.typeCode,
                    target, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, src.typeCode, target));
}

// IOTA: the positions 0 .. n - 1 along axes[0], every other extent 1 -- an
// immutable model constant in the compute type (NNAPI has no iota/arange
// operation): the exact TENSOR_INT32 / TENSOR_FLOAT32 integer values written
// into the model as an operand value, a function of the extents alone like FILL.
// OFFSET and BELOW are the central expansions over it
// (Emitter::offset / Emitter::below), so their affine sum and mask rule are
// never re-derived here; the central span rule (positionSpanRejection, against
// accumulatorType()) has already held n - 1 exact in that type. Both
// expansions broadcast their result to the whole shape, which SELECT (no
// broadcasting in NNAPI) requires.
std::vector<NnapiValue> tokenIota(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const auto axis = static_cast<size_t>(args.axes.at(0));
  if (axis >= args.shape.size()) THROW_EXCEPTION("NNAPI IOTA axis out of range");
  const LongType extent = args.shape[axis];
  if (extent <= 0 || extent > std::numeric_limits<int32_t>::max()) {
    lane.failed = true;
    lane.failureReason = "IOTA extent exceeds NNAPI tensor dimensions";
    return {};
  }
  std::vector<uint32_t> dims;
  for (LongType d : args.shape) dims.push_back(static_cast<uint32_t>(d));
  uint32_t outIdx = 0;
  if (lane.computeCode == ANEURALNETWORKS_TENSOR_INT32) {
    std::vector<int32_t> positions(static_cast<size_t>(extent));
    for (LongType i = 0; i < extent; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    if (!addInt32Constant(lane.ctx, dims, std::move(positions), &outIdx)) {
      lane.failed = true;
      return {};
    }
  } else if (lane.computeCode == ANEURALNETWORKS_TENSOR_FLOAT32) {
    if (!addFreshOperand(lane.ctx, ANEURALNETWORKS_TENSOR_FLOAT32, dims, &outIdx)) {
      lane.failed = true;
      return {};
    }
    std::vector<float> positions(static_cast<size_t>(extent));
    for (LongType i = 0; i < extent; ++i) positions[static_cast<size_t>(i)] = static_cast<float>(i);
    lane.ctx.floatPool->push_back(std::move(positions));
    if (ANeuralNetworksModel_setOperandValue(lane.ctx.model, outIdx, lane.ctx.floatPool->back().data(),
                                             lane.ctx.floatPool->back().size() * sizeof(float)) !=
        ANEURALNETWORKS_NO_ERROR) {
      lane.failed = true;
      return {};
    }
  } else {
    THROW_EXCEPTION("NNAPI IOTA holds positions only in a TENSOR_INT32 or TENSOR_FLOAT32 compute type");
  }
  return tokenValue(NnapiValue(outIdx, lane.computeCode, dims));
}

std::vector<NnapiValue> tokenSelect(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const std::vector<uint32_t> outShape =
      nnapiBroadcastShape(nnapiBroadcastShape(args.operands[0].shape, args.operands[1].shape), args.operands[2].shape);
  NnapiValue cond, ifTrue, ifFalse;
  if (!nnapiBroadcastTo(lane.ctx, args.operands[0], outShape, &cond) ||
      !nnapiBroadcastTo(lane.ctx, args.operands[1], outShape, &ifTrue) ||
      !nnapiBroadcastTo(lane.ctx, args.operands[2], outShape, &ifFalse)) {
    lane.failed = true;
    return {};
  }
  uint32_t outIdx = 0;
  const bool ok =
      ifTrue.typeCode == ANEURALNETWORKS_TENSOR_BOOL8
          ? addBoolSelect(lane.ctx, cond.operand, ifTrue.operand, ifFalse.operand, outShape, &outIdx)
          : addOperation(lane.ctx, ANEURALNETWORKS_SELECT, {cond.operand, ifTrue.operand, ifFalse.operand},
                         ifTrue.typeCode, outShape, &outIdx);
  if (!ok) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, ifTrue.typeCode, outShape, ifTrue.type));
}

// TAKE: the stream's element at each position, its elements taken in C order,
// in its storage. Tensor G3 compiles ANEURALNETWORKS_GATHER for no operand
// type, so the read is EMBEDDING_LOOKUP: the stream as [N, 1] rows, the
// positions as its 1-D TENSOR_INT32 lookups, the [count, 1] result reshaped
// back to the positions' shape. The positions are in range (the address
// graph clamps them), and the lane admits an index read only over a table
// EMBEDDING_LOOKUP holds (declared by declareNnapiTensorFacts). The extents
// below are the lane's own narrowing checks, not that admission's: the
// reshape dims are uint32_t and the lookup operand is a TENSOR_INT32 vector,
// so a count above INT32_MAX is declined rather than truncated.
std::vector<NnapiValue> tokenTake(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& input = lane.streams.at(static_cast<size_t>(args.stream));
  const NnapiValue& positions = args.operands[0];
  if (!input.valid || positions.typeCode != ANEURALNETWORKS_TENSOR_INT32) {
    lane.failed = true;
    return {};
  }
  LongType elements = 1, count = 1;
  for (uint32_t d : input.shape) elements *= static_cast<LongType>(d);
  for (uint32_t d : positions.shape) count *= static_cast<LongType>(d);
  if (elements > static_cast<LongType>(0xFFFFFFFFu)) {
    lane.failureReason = "the TAKE stream's element count " + std::to_string(elements)
                         + " exceeds UINT32_MAX, the reshape dims' bound";
    lane.failed = true;
    return {};
  }
  if (count > static_cast<LongType>(0x7FFFFFFF)) {
    lane.failureReason = "the TAKE position count " + std::to_string(count)
                         + " exceeds INT32_MAX, the TENSOR_INT32 lookup operand's element bound";
    lane.failed = true;
    return {};
  }
  auto reshaped = [&](const NnapiValue& value, const std::vector<uint32_t>& dims, NnapiValue* out) {
    if (value.shape == dims) {
      *out = value;
      return true;
    }
    return nnapiReshapeTo(lane.ctx, value, dims, out);
  };
  const std::vector<uint32_t> taken{static_cast<uint32_t>(count), 1};
  NnapiValue rows, lookups, out;
  uint32_t takenIdx = 0;
  if (!reshaped(input, {static_cast<uint32_t>(elements), 1}, &rows) ||
      !reshaped(positions, {static_cast<uint32_t>(count)}, &lookups) ||
      !addOperation(lane.ctx, ANEURALNETWORKS_EMBEDDING_LOOKUP, {lookups.operand, rows.operand}, input.typeCode,
                    taken, &takenIdx) ||
      !reshaped(NnapiValue(takenIdx, input.typeCode, taken), positions.shape, &out)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(out);
}

// The monoid over `axes` of `mapped`, those axes kept as size 1.
// REDUCE_SUM/PROD/MAX/MIN take a 1-D axis vector and a BOOL keep_dims scalar
// (only MEAN's is INT32), always true here: the template keeps every reduced
// axis as size 1 itself.
// ARGMAX/ARGMIN take a single INT32 axis scalar and drop it; the dropped
// axis is RESHAPEd back to size 1 to present the same kept shape every other
// token works with.
// Which (monoid, type) pairs reach this statement is admission data
// (declareNnapiTensorFacts: coversMonoid and monoidSemantics, NnapiLaneMetadata.h):
// the central legality declines MOMENTS / ONLINE_SOFTMAX and every pair whose
// native rule the vendor does not provably reproduce (a floating fold order, the
// NaN rule of a MAX / MIN / ARGMAX / ARGMIN, the tie rule of an ARGMAX /
// ARGMIN -- NNAPI documents none of them) before a row is committed to this
// lane, so this statement holds only the structural constraints of the
// operation codes themselves.
std::vector<NnapiValue> tokenReduce(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  const NnapiValue& src = args.operands[0];
  std::vector<uint32_t> kept = src.shape;
  for (int axis : args.axes) kept[static_cast<size_t>(axis < 0 ? axis + static_cast<int>(kept.size()) : axis)] = 1;
  if (kernelspec::reduceMonoidIsIndex(args.monoid)) {
    // NNAPI reduces TENSOR_FLOAT32 or TENSOR_INT32 only.
    if (src.typeCode != ANEURALNETWORKS_TENSOR_FLOAT32 && src.typeCode != ANEURALNETWORKS_TENSOR_INT32) {
      lane.failed = true;
      lane.failureReason = "NNAPI reduces TENSOR_FLOAT32 or TENSOR_INT32 only";
      return {};
    }
    if (args.axes.size() != 1 || !kernelspec::indexPickIsFirstExtreme(args.monoid)) {
      lane.failed = true;
      return {};
    }
    int axis = args.axes.front();
    if (axis < 0) axis += static_cast<int>(src.shape.size());
    uint32_t axisOperand = 0;
    if (!addInt32Scalar(lane.ctx, axis, &axisOperand)) {
      lane.failed = true;
      return {};
    }
    const ANeuralNetworksOperationType op =
        args.monoid == ReduceMonoid::ARGMAX ? ANEURALNETWORKS_ARGMAX : ANEURALNETWORKS_ARGMIN;
    std::vector<uint32_t> reduced = src.shape;
    reduced.erase(reduced.begin() + axis);
    if (reduced.empty()) reduced.push_back(1);  // NNAPI 1-D ARGMAX/ARGMIN outputs shape [1]
    uint32_t outIdx = 0;
    if (!addOperation(lane.ctx, op, {src.operand, axisOperand}, ANEURALNETWORKS_TENSOR_INT32, reduced, &outIdx)) {
      lane.failed = true;
      return {};
    }
    NnapiValue out;
    if (!nnapiReshapeTo(lane.ctx, NnapiValue(outIdx, ANEURALNETWORKS_TENSOR_INT32, reduced), kept, &out)) {
      lane.failed = true;
      return {};
    }
    return tokenValue(out);
  }
  // REDUCE_SUM / PROD / MAX / MIN: the NDK documents TENSOR_FLOAT16 and TENSOR_FLOAT32 only (MAX / MIN also quantized),
  // never TENSOR_INT32 or TENSOR_BOOL8.
  if (src.typeCode != ANEURALNETWORKS_TENSOR_FLOAT32) {
    lane.failed = true;
    lane.failureReason = "NNAPI's REDUCE_SUM / PROD / MAX / MIN take TENSOR_FLOAT16 or TENSOR_FLOAT32 only";
    return {};
  }
  ANeuralNetworksOperationType op;
  switch (args.monoid) {
    case ReduceMonoid::SUM: op = ANEURALNETWORKS_REDUCE_SUM; break;
    case ReduceMonoid::PROD: op = ANEURALNETWORKS_REDUCE_PROD; break;
    case ReduceMonoid::MAX: op = ANEURALNETWORKS_REDUCE_MAX; break;
    case ReduceMonoid::MIN: op = ANEURALNETWORKS_REDUCE_MIN; break;
    default:
      THROW_EXCEPTION("NnapiKernelExprLane: unknown reduction monoid");
      return {};
  }
  std::vector<int32_t> axes32;
  axes32.reserve(args.axes.size());
  for (int axis : args.axes) axes32.push_back(axis < 0 ? axis + static_cast<int32_t>(src.shape.size()) : axis);
  uint32_t axesOperand = 0, keepDimsOperand = 0;
  if (!addInt32Vector(lane.ctx, axes32, &axesOperand) || !addBoolScalar(lane.ctx, true, &keepDimsOperand)) {
    lane.failed = true;
    return {};
  }
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, op, {src.operand, axesOperand, keepDimsOperand}, src.typeCode, kept, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, src.typeCode, kept));
}

// NNAPI's own K-contraction over the two operands CONTRACT presents. axes =
// {left K, right K}, each counted from the operand's end. The left operand's
// K axis is always -1 ([..., M, K]); the right operand's K axis is -2 for the
// canonical [..., K, N] layout (adj_y = false) or -1 for a K-last [..., N, K]
// tile (a streamed round's; adj_y = true) -- ANEURALNETWORKS_BATCH_MATMUL
// takes this as its own adj_x / adj_y booleans, so this statement never needs
// an explicit swapaxes the way MlxKernelExprLane's tokenContract does.
std::vector<NnapiValue> tokenContract(NnapiExprLane& lane, const NnapiTokenArgs& args) {
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -2 && args.axes[1] != -1)) {
    THROW_EXCEPTION("NnapiKernelExprLane: CONTRACT presented an axis pair this lane does not express");
    return {};
  }
  const NnapiValue& left = args.operands[0];
  const NnapiValue& right = args.operands[1];
  const bool adjY = args.axes[1] == -1;
  uint32_t adjXOperand = 0, adjYOperand = 0;
  if (!addBoolScalar(lane.ctx, false, &adjXOperand) || !addBoolScalar(lane.ctx, adjY, &adjYOperand)) {
    lane.failed = true;
    return {};
  }
  // kernelspec::contract() (KernelTemplates.h) already derives CONTRACT's
  // output shape centrally and carries it as args.shape -- the same value
  // AclKernelExprLane's tokenContract consumes directly (`args.shape`,
  // AclKernelExprLane.cpp). Recomputing the trailing dimension here from
  // left.shape/right.shape/adjY duplicated that derivation locally and could
  // disagree with it for a batched/broadcast contraction.
  std::vector<uint32_t> outShape;
  outShape.reserve(args.shape.size());
  for (LongType dim : args.shape) outShape.push_back(static_cast<uint32_t>(dim));
  nnapiCheckOpAbi(ANEURALNETWORKS_BATCH_MATMUL, left.shape.size(), lane.computeCode);
  nnapiCheckOpAbi(ANEURALNETWORKS_BATCH_MATMUL, right.shape.size(), lane.computeCode);
  nnapiCheckOpAbi(ANEURALNETWORKS_BATCH_MATMUL, outShape.size(), lane.computeCode);
  uint32_t outIdx = 0;
  if (!addOperation(lane.ctx, ANEURALNETWORKS_BATCH_MATMUL, {left.operand, right.operand, adjXOperand, adjYOperand},
                    lane.computeCode, outShape, &outIdx)) {
    lane.failed = true;
    return {};
  }
  return tokenValue(NnapiValue(outIdx, lane.computeCode, outShape));
}

// Every TensorOp assignment this table makes is the SD_NNAPI_TENSOR_TRANSLATIONS list (NnapiLaneMetadata.h): the
// ANEURALNETWORKS_* operation each emitted token translates to, the central READ / OFFSET / BELOW expansions, and the
// one token NNAPI implements no operation for (WHEN). The operand-type, contraction and reduction declarations are
// declareNnapiTensorFacts (NnapiLaneMetadata.h), one definition shared with the checkable projection
// (NnapiLaneMetadata.cpp), with the evidence for each: the NDK's documented operand types per operation, why the
// reductions decline at admission (fold order, NaN and tie rules the vendor leaves unspecified), ANEURALNETWORKS_CAST's
// verified round-trip matrix, and why the quantized INT8 CONTRACT is the central CALIBRATED_CONTRACT/1 region
// (nnapiCalibratedAdmission / nnapiCalibratedCall below) and never a covers()/contracts() entry.
const kernelspec::TensorLaneTable<NnapiExprLane>& nnapiTensorTable() {
  static const kernelspec::TensorLaneTable<NnapiExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<NnapiExprLane> lane;
#define SD_NNAPI_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, STATEMENT, VENDOR);
#define SD_NNAPI_EXPAND(OP) lane.expand(TensorOp::OP);
#define SD_NNAPI_TOKEN_REJECT(OP, REASON) lane.reject(TensorOp::OP, REASON);
    SD_NNAPI_TENSOR_TRANSLATIONS(SD_NNAPI_EMIT, SD_NNAPI_EXPAND, SD_NNAPI_TOKEN_REJECT)
#undef SD_NNAPI_EMIT
#undef SD_NNAPI_EXPAND
#undef SD_NNAPI_TOKEN_REJECT
    declareNnapiTensorFacts(lane);
    lane.seal(kernelspec::kEngineNnapi);
    return lane;
  }();
  return table;
}

// A reusable API signature table. Keys are NNAPI entry points, never native
// operations or central families. All math/region selection precedes this ABI.
struct NnapiApiSignature {
  const char* entry;
  ANeuralNetworksOperationType operation;
  size_t operands;
  std::vector<const char*> booleanAttributes;
};

std::vector<NnapiExprLane::Value> NnapiExprLane::emitMappedCall(
    const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands) {
  static const NnapiApiSignature signatures[] = {
      {kNnapiBatchMatmulEntry, ANEURALNETWORKS_BATCH_MATMUL, 2,
       {kNnapiBatchMatmulAdjointLeft, kNnapiBatchMatmulAdjointRight}}};
  if (call.route != kernelspec::ProgramRoute::DELEGATE || call.api != "android.nnapi" ||
      call.revision != 6 || call.operands.size() != operands.size() || call.results.size() != 1)
    THROW_EXCEPTION("NNAPI delegated call has an invalid versioned ABI signature");
  const NnapiApiSignature* signature = nullptr;
  for (const auto& candidate : signatures)
    if (call.entry == candidate.entry) signature = &candidate;
  if (signature == nullptr || signature->operands != operands.size() ||
      call.attributes.size() != signature->booleanAttributes.size())
    THROW_EXCEPTION("NNAPI delegated entry has no matching operand/attribute signature");
  std::vector<uint32_t> inputs;
  for (size_t input = 0; input < operands.size(); ++input) {
    const auto& descriptor = call.operands[input];
    std::vector<uint32_t> expected;
    for (LongType dimension : descriptor.shape) {
      if (dimension <= 0 || dimension > std::numeric_limits<uint32_t>::max())
        THROW_EXCEPTION("NNAPI delegated operand extent is outside its tensor ABI");
      expected.push_back(static_cast<uint32_t>(dimension));
    }
    if (!operands[input].valid || descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        operands[input].typeCode != dataTypeToNnapiCode(descriptor.type) || operands[input].shape != expected)
      THROW_EXCEPTION("NNAPI delegated operand differs from its central descriptor");
    inputs.push_back(operands[input].operand);
  }
  for (const char* name : signature->booleanAttributes) {
    const kernelspec::ProgramAttribute* attribute = nullptr;
    for (const auto& candidate : call.attributes)
      if (candidate.name == name) attribute = &candidate;
    if (attribute == nullptr || attribute->kind != kernelspec::ProgramAttribute::Kind::INTEGERS ||
        attribute->integers.size() != 1 ||
        (attribute->integers[0] != 0 && attribute->integers[0] != 1))
      THROW_EXCEPTION("NNAPI delegated boolean attribute has an invalid scalar ABI");
    uint32_t scalar = 0;
    if (!addBoolScalar(ctx, attribute->integers[0] != 0, &scalar))
      THROW_EXCEPTION("NNAPI delegated boolean operand creation failed");
    inputs.push_back(scalar);
  }
  const auto& descriptor = call.results.front();
  std::vector<uint32_t> resultShape;
  for (LongType dimension : descriptor.shape) {
    if (dimension <= 0 || dimension > std::numeric_limits<uint32_t>::max())
      THROW_EXCEPTION("NNAPI delegated result extent is outside its tensor ABI");
    resultShape.push_back(static_cast<uint32_t>(dimension));
  }
  const int32_t type = dataTypeToNnapiCode(descriptor.type);
  if (type < 0 || descriptor.quantFormat != kernelspec::QuantFormat::NONE)
    THROW_EXCEPTION("NNAPI delegated result has no exact storage representation");
  uint32_t output = 0;
  if (!addOperation(ctx, signature->operation, inputs, type, resultShape, &output))
    THROW_EXCEPTION("NNAPI delegated API operation creation failed");
  return {Value(output, type, std::move(resultShape))};
}

const kernelspec::KernelLane<NnapiExprLane>& nnapiKernelLane() {
  // NNAPI operands represent whole tensors, not one position per invocation.
  // NNAPI hands centrally translated regions to the vendor NNAPI runtime
  // (ANeuralNetworksModel/Compilation/Execution) rather than compiling a
  // central program itself, so it declares LaneKind::DELEGATION (LaneKind.h);
  // leaving this undeclared makes the coverage census report
  // COVERAGE_LANE_KIND_AUDIT nnapi ... UNDECLARED. Both tables are sealed as the
  // vendor op list of the lane (delegatingVendorOps), so the trait set is the one
  // value (nnapiLaneTraits, NnapiLaneMetadata.h / NnapiLaneMetadata.cpp) the
  // checkable registration (nnapiMetadataKernelLane) passes as well: a DELEGATION
  // lane with NNAPI's native FMA policy (kNnapiNativeFmaPolicy, the declaration
  // the ADD/SUB admission, admitNnapiSum, reads too) and no native-region
  // mechanism.
  static const kernelspec::KernelLane<NnapiExprLane> lane{
      nnapiExprTable(), nnapiTensorTable(), nnapiLaneTraits(),
      // The one mapping list (NnapiLaneMetadata.h / NnapiLaneMetadata.cpp):
      // the checkable registration (nnapiMetadataKernelLane) passes the same.
      nnapiApiMappings()};
  return lane;
}

namespace {
const bool kNnapiLaneTablesRegistered =
    kernelspec::registerLaneTables<NnapiExprLane>(kernelspec::kEngineNnapi, &nnapiKernelLane);
}  // namespace

std::vector<uint32_t> toUint32Shape(const std::vector<LongType>& shape) {
  std::vector<uint32_t> out;
  out.reserve(shape.size());
  for (LongType d : shape) out.push_back(static_cast<uint32_t>(d));
  return out;
}

}  // namespace

// nnapiSuppliedOp / nnapiKernelExprLowers / emitNnapiKernelExprSlot (the
// slot-based ADR-0141 entry point, and nnapiLowerableSpec which only they
// called) are gone: zero call sites remained anywhere in the codebase.
// emitNnapiKernelDispatch below is the production entry -- admission and
// emission over the same central RowDispatch, through nnapiExprTable's and
// nnapiTensorTable's own covers()/require()/reject() declarations -- and has
// been since before this file's current admitDispatch/emitDispatch design;
// the slot-based pair never gained a caller after that.
// The model's [65536, 1] FLOAT32 table: row i is native's float (types/bfloat16.h operator float, the word in the high
// half, payload kept as ConversionCompositions.h's FLOAT_WIDEN keeps it) of the bf16 word whose two bytes are i's with
// each top bit flipped, the index nnapiBf16Widen builds from the dequantized bytes. Declared once per model through
// ctx.bf16WidenTable; ctx.floatPool owns the rows past the model's compilation, as every lane constant.
static bool nnapiBf16WidenTable(const NnapiKernelExprContext& ctx, uint32_t* outIdx) {
  constexpr uint32_t kUndeclared = std::numeric_limits<uint32_t>::max();
  if (ctx.bf16WidenTable != nullptr && *ctx.bf16WidenTable != kUndeclared) {
    *outIdx = *ctx.bf16WidenTable;
    return true;
  }
  constexpr uint32_t kRows = 65536;
  std::vector<float> rows(kRows);
  for (uint32_t index = 0; index < kRows; ++index) {
    const uint32_t low = (index & 0xFFu) ^ 0x80u;
    const uint32_t high = ((index >> 8) & 0xFFu) ^ 0x80u;
    rows[index] = static_cast<float>(bfloat16::fromBits(static_cast<uint16_t>(low | (high << 8))));
  }
  if (!addFreshOperand(ctx, ANEURALNETWORKS_TENSOR_FLOAT32, {kRows, 1}, outIdx)) return false;
  ctx.floatPool->push_back(std::move(rows));
  if (ANeuralNetworksModel_setOperandValue(ctx.model, *outIdx, ctx.floatPool->back().data(),
                                           ctx.floatPool->back().size() * sizeof(float)) != ANEURALNETWORKS_NO_ERROR)
    return false;
  if (ctx.bf16WidenTable != nullptr) *ctx.bf16WidenTable = *outIdx;
  return true;
}

// The exact FLOAT32 value of a BFLOAT16 input bound as its bytes (kNnapiBf16Bytes*, NnapiKernelExprLane.h):
//   * DEQUANTIZE reads each byte b as its signed s and gives (s - (-128)) * 1 = b ^ 0x80, an integer in [0, 255];
//   * CAST to TENSOR_INT32 of that integer (exact; the float -> integer CAST sees integral, in-range values only);
//   * SPLIT along the byte axis, and low + 256 * high (TENSOR_INT32 MUL / ADD): the bf16 word with each byte's top
//     bit flipped, in [0, 65535], so every lookup is in bounds;
//   * EMBEDDING_LOOKUP of that index in the model's table (nnapiBf16WidenTable), reshaped to the value's shape.
// The lookup copies a table row, so every pattern (a signed zero, a subnormal, a NaN payload) arrives exactly as
// native widens it, and no floating arithmetic touches it.
static bool nnapiBf16Widen(const NnapiKernelExprContext& ctx, uint32_t bytesOperand, const std::vector<uint32_t>& shape,
                           NnapiValue* out) {
  uint64_t count = 1;
  for (uint32_t extent : shape) count *= extent;
  if (count == 0 || count > static_cast<uint64_t>(0x7FFFFFFF)) return false;
  const uint32_t elements = static_cast<uint32_t>(count);
  uint32_t bytes = 0, integral = 0;
  if (!addOperation(ctx, ANEURALNETWORKS_DEQUANTIZE, {bytesOperand}, ANEURALNETWORKS_TENSOR_FLOAT32, {elements, 2},
                    &bytes) ||
      !addOperation(ctx, ANEURALNETWORKS_CAST, {bytes}, ANEURALNETWORKS_TENSOR_INT32, {elements, 2}, &integral))
    return false;
  uint32_t axis = 0, parts = 0, low = 0, high = 0;
  if (!addInt32Scalar(ctx, 1, &axis) || !addInt32Scalar(ctx, 2, &parts) ||
      !addFreshOperand(ctx, ANEURALNETWORKS_TENSOR_INT32, {elements, 1}, &low) ||
      !addFreshOperand(ctx, ANEURALNETWORKS_TENSOR_INT32, {elements, 1}, &high) ||
      ctx.addOperation(ANEURALNETWORKS_SPLIT, {integral, axis, parts}, {low, high}) != ANEURALNETWORKS_NO_ERROR)
    return false;
  uint32_t weight = 0, fusedMul = 0, scaledHigh = 0, fusedAdd = 0, index = 0;
  if (!addInt32Constant(ctx, {1}, {256}, &weight) || !addInt32Scalar(ctx, ANEURALNETWORKS_FUSED_NONE, &fusedMul) ||
      !addOperation(ctx, ANEURALNETWORKS_MUL, {high, weight, fusedMul}, ANEURALNETWORKS_TENSOR_INT32, {elements, 1},
                    &scaledHigh) ||
      !addInt32Scalar(ctx, ANEURALNETWORKS_FUSED_NONE, &fusedAdd) ||
      !addOperation(ctx, ANEURALNETWORKS_ADD, {low, scaledHigh, fusedAdd}, ANEURALNETWORKS_TENSOR_INT32,
                    {elements, 1}, &index))
    return false;
  NnapiValue lookups;
  if (!nnapiReshapeTo(ctx, NnapiValue(index, ANEURALNETWORKS_TENSOR_INT32, {elements, 1}), {elements}, &lookups))
    return false;
  uint32_t table = 0, looked = 0;
  if (!nnapiBf16WidenTable(ctx, &table) ||
      !addOperation(ctx, ANEURALNETWORKS_EMBEDDING_LOOKUP, {lookups.operand, table}, ANEURALNETWORKS_TENSOR_FLOAT32,
                    {elements, 1}, &looked))
    return false;
  const std::vector<uint32_t> valueShape = shape.empty() ? std::vector<uint32_t>{1} : shape;
  return nnapiReshapeTo(ctx, NnapiValue(looked, ANEURALNETWORKS_TENSOR_FLOAT32, {elements, 1}), valueShape, out);
}

// Replaces every bound BFLOAT16 argument (its bytes operand, kNnapiBf16BytesCode) with its exact FLOAT32 value,
// still recorded as BFLOAT16 (NnapiValue::type: the type the plan reads, held exactly by the FLOAT32 code). Run once
// admission has accepted the dispatch and before emission, so a declined slot adds no operation to the model.
static bool nnapiPresentBf16Arguments(NnapiExprLane& lane) {
  for (NnapiValue& argument : lane.arguments) {
    if (!argument.valid || argument.type != DataType::BFLOAT16 || argument.typeCode != kNnapiBf16BytesCode) continue;
    NnapiValue widened;
    if (!nnapiBf16Widen(lane.ctx, argument.operand, argument.shape, &widened)) return false;
    argument = NnapiValue(widened.operand, ANEURALNETWORKS_TENSOR_FLOAT32, argument.shape, DataType::BFLOAT16);
  }
  return true;
}

namespace {

struct NnapiSelectedDeviceState {
  std::mutex mutex;
  const ANeuralNetworksDevice* device = nullptr;
  std::string name;
};

NnapiSelectedDeviceState& selectedDeviceState() {
  static NnapiSelectedDeviceState state;
  return state;
}

}  // namespace

void setNnapiSelectedAcceleratorDevice(const ANeuralNetworksDevice* device,
                                       const std::string& deviceName) {
  auto& state = selectedDeviceState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.device = device;
  state.name = deviceName;
}

const ANeuralNetworksDevice* nnapiSelectedAcceleratorDevice(std::string* outDeviceName) {
  auto& state = selectedDeviceState();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (outDeviceName != nullptr) *outDeviceName = state.name;
  return state.device;
}

std::vector<uint32_t> emitNnapiKernelDispatch(const kernelspec::RowDispatch& dispatch,
                                             const NnapiKernelExprContext& ctx,
                                             const std::vector<NnapiKernelExprValue>& inputs,
                                             std::string& reason,
                                             std::string* programFingerprint) {
  reason.clear();
  if (!ctx.valid()) { reason = "NNAPI model-building context is incomplete"; return {}; }
  NnapiExprLane lane;
  lane.ctx = ctx;
  for (size_t position = 0; position < inputs.size(); ++position) {
    const auto& input = inputs[position];
    // `input.type` is the dtype of the array the caller bound. A slot input is
    // typed by its kernel operand, which for an equal-width bitcast is the
    // signed integer view of that array (ADR-0141 "A storage-view operand"):
    // the operand the caller declared carries the view's bits, and nothing is
    // converted. Runtime-state operands follow the slot inputs and have no view.
    DataType argumentType = input.type;
    if (position < dispatch.slot.inputs.size()) {
      const kernelspec::SlotOperand& operand = dispatch.slot.inputs[position];
      if (!kernelspec::operandBindsLive(operand, input.type)) {
        reason = "NNAPI input " + std::to_string(position) + " holds dtype " +
                 std::to_string(static_cast<int>(input.type)) + ", which does not bind the kernel operand dtype " +
                 std::to_string(static_cast<int>(operand.type));
        return {};
      }
      argumentType = operand.type;
    }
    // A BFLOAT16 input's operand is its bytes (kNnapiBf16BytesCode), presented below once admission accepts.
    const int32_t argumentCode =
        argumentType == DataType::BFLOAT16 ? kNnapiBf16BytesCode : dataTypeToNnapiCode(argumentType);
    lane.arguments.emplace_back(input.operand, argumentCode, nnapiDims(input.shape), argumentType);
    lane.arguments.back().valid = input.bound;
  }
  const auto& tables = nnapiKernelLane();
  reason = kernelspec::admitDispatch(lane, tables, dispatch).text();
  if (!reason.empty()) return {};
  if (!nnapiPresentBf16Arguments(lane)) {
    reason = "NNAPI could not add the exact FLOAT32 widen of a BFLOAT16 input";
    return {};
  }
  if (programFingerprint != nullptr)
    *programFingerprint = kernelspec::dispatchKernelOf(dispatch, tables).programFingerprint;
  kernelspec::emitDispatch(lane, tables, dispatch);
  std::vector<uint32_t> operands;
  for (size_t o = 0; o < lane.results.size(); ++o) {
    const auto& result = lane.results[o];
    // An output the plan elided (ADR-0141) needs no value: no boundary exposes it, and the caller binds no
    // operand for the UINT32_MAX it is handed back as.
    if (!result.valid && kernelspec::slotOutputElided(dispatch.slot, o)) {
      operands.push_back(std::numeric_limits<uint32_t>::max());
      continue;
    }
    if (!result.valid) { reason = "NNAPI central dispatch left an output unbound"; return {}; }
    operands.push_back(result.operand);
  }
  return operands;
}

kernelspec::ProbeResult NnapiExprLane::probeEmission(const kernelspec::KernelLane<NnapiExprLane>& tables,
                                                     const kernelspec::RowDispatch& dispatch) {
  kernelspec::ProbeResult result;
  result.available = true;
  ANeuralNetworksModel* model = nullptr;
  try {
    kernelspec::RowDispatch probe = dispatch;
    // dispatchKernelOf, not a hand-copied slot.inputs loop: the same source
    // emitNnapiKernelDispatch's caller (buildModel) already resolves its
    // laneInputs from.
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(probe, tables);

    if (ANeuralNetworksModel_create(&model) != ANEURALNETWORKS_NO_ERROR || model == nullptr)
      THROW_EXCEPTION("NNAPI probe: could not create a disposable model");

    uint32_t nextOperand = 0;
    std::vector<std::vector<int32_t>> int32Pool;
    std::vector<std::vector<float>> floatPool;
    std::vector<std::vector<uint8_t>> boolPool;
    // buildModel's Phase 3 / identifyInputsAndOutputs twins: the operands an API operation writes, and the
    // disposable model's declared inputs. Without identified inputs every declared input is an unwritten
    // TEMPORARY_VARIABLE and ANeuralNetworksModel_finish rejects the model with BAD_DATA.
    std::vector<int> operationSourceSlots;
    std::vector<ANeuralNetworksOperationType> operationTypes;
    std::unordered_set<uint32_t> operationOutputs;
    std::vector<uint32_t> probeInputs;
    NnapiKernelExprContext ctx;
    ctx.model = model;
    ctx.nextOperand = &nextOperand;
    ctx.int32Pool = &int32Pool;
    ctx.floatPool = &floatPool;
    ctx.boolPool = &boolPool;
    ctx.operationSourceSlots = &operationSourceSlots;
    ctx.operationTypes = &operationTypes;
    ctx.operationOutputOperands = &operationOutputs;
    ctx.sourceSlot = -1;

    NnapiExprLane lane;
    lane.ctx = ctx;
    uint32_t bf16WidenTable = std::numeric_limits<uint32_t>::max();
    lane.ctx.bf16WidenTable = &bf16WidenTable;
    for (const auto& input : kernel.inputs) {
      std::vector<uint32_t> dims = toUint32Shape(input.shape);
      if (dims.empty()) dims.push_back(1);  // a rank-0 operand is declared as [1], as buildModel's own inputs are
      nnapiCheckNonZeroDims("probeEmission(input)", dims);
      uint32_t opIdx = 0;
      if (input.type == DataType::BFLOAT16) {
        // buildModel's Phase 1 binding of a BFLOAT16 input: its bytes, [elements, 2] (kNnapiBf16Bytes*).
        uint64_t elements = 1;
        for (uint32_t extent : dims) elements *= extent;
        const uint32_t byteDims[2] = {static_cast<uint32_t>(elements), 2};
        ANeuralNetworksOperandType bytesType{};
        bytesType.type = kNnapiBf16BytesCode;
        bytesType.dimensionCount = 2;
        bytesType.dimensions = byteDims;
        bytesType.scale = kNnapiBf16BytesScale;
        bytesType.zeroPoint = kNnapiBf16BytesZeroPoint;
        if (elements == 0 || elements > static_cast<uint64_t>(0x7FFFFFFF) ||
            ANeuralNetworksModel_addOperand(ctx.model, &bytesType) != ANEURALNETWORKS_NO_ERROR)
          THROW_EXCEPTION("NNAPI probe: could not declare a disposable BFLOAT16 bytes input operand");
        opIdx = (*ctx.nextOperand)++;
        probeInputs.push_back(opIdx);
        lane.arguments.emplace_back(opIdx, kNnapiBf16BytesCode, dims, input.type);
        continue;
      }
      if (!addFreshOperand(ctx, dataTypeToNnapiCode(input.type), dims, &opIdx))
        THROW_EXCEPTION("NNAPI probe: could not declare a disposable input operand");
      probeInputs.push_back(opIdx);
      lane.arguments.emplace_back(opIdx, dataTypeToNnapiCode(input.type), dims, input.type);
    }
    if (!nnapiPresentBf16Arguments(lane))
      THROW_EXCEPTION("NNAPI probe: could not add the exact FLOAT32 widen of a BFLOAT16 input");

    // The SAME generic entry emitNnapiKernelDispatch calls above -- every
    // statement this row's admitted graph reaches runs exactly as it would
    // for a real compiled segment.
    kernelspec::emitDispatch(lane, tables, probe);

    for (size_t o = 0; o < lane.results.size(); ++o)
      if (!lane.results[o].valid && !kernelspec::slotOutputElided(probe.slot, o))  // ADR-0141: needs no value
        THROW_EXCEPTION("NNAPI probe: central dispatch left an output unbound");

    // buildModel's Phase 3: a model output must be a distinct operand an API operation writes. A program that
    // forwards an input or constant, or returns one value twice, gets an identity publication -- RESHAPE, or
    // LOGICAL_AND(x, x) for TENSOR_BOOL8, which RESHAPE does not accept.
    std::vector<uint32_t> probeOutputs;
    std::unordered_set<uint32_t> publishedOutputs;
    for (size_t o = 0; o < lane.results.size(); ++o) {
      const auto& value = lane.results[o];
      if (!value.valid) continue;  // elided (ADR-0141): no boundary exposes it
      uint32_t outputOperand = value.operand;
      if (operationOutputs.count(outputOperand) == 0 || publishedOutputs.count(outputOperand) != 0) {
        std::vector<uint32_t> dims = value.shape;
        if (dims.empty()) dims.push_back(1);
        bool published = false;
        if (value.typeCode == ANEURALNETWORKS_TENSOR_BOOL8) {
          published = addOperation(ctx, ANEURALNETWORKS_LOGICAL_AND, {value.operand, value.operand},
                                   value.typeCode, dims, &outputOperand);
        } else {
          std::vector<int32_t> shapeValues(dims.begin(), dims.end());
          uint32_t shapeOperand = 0;
          published = addInt32Vector(ctx, shapeValues, &shapeOperand) &&
                      addOperation(ctx, ANEURALNETWORKS_RESHAPE, {value.operand, shapeOperand}, value.typeCode,
                                   dims, &outputOperand);
        }
        if (!published) {
          const std::string msg = "NNAPI probe: could not publish output " + std::to_string(o) +
                                  " (typeCode=" + std::to_string(value.typeCode) + ", shape=" +
                                  nnapiFormatShape(dims) + ") as a distinct model output";
          THROW_EXCEPTION(msg.c_str());
        }
      }
      publishedOutputs.insert(outputOperand);
      probeOutputs.push_back(outputOperand);
    }

    // A row whose every output is elided exposes nothing for model-level validation to check; its emission
    // above already ran every statement.
    if (!probeOutputs.empty()) {
      int status = ANeuralNetworksModel_identifyInputsAndOutputs(
          model, static_cast<uint32_t>(probeInputs.size()), probeInputs.data(),
          static_cast<uint32_t>(probeOutputs.size()), probeOutputs.data());
      if (status != ANEURALNETWORKS_NO_ERROR) {
        const std::string msg = "NNAPI probe: identifyInputsAndOutputs failed (status=" + std::to_string(status) +
                                ", inputs=" + std::to_string(probeInputs.size()) +
                                ", outputs=" + std::to_string(probeOutputs.size()) + ")";
        THROW_EXCEPTION(msg.c_str());
      }
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 28
      // buildModel states FLOAT32 computation precision explicitly; the probe validates the same model.
      status = ANeuralNetworksModel_relaxComputationFloat32toFloat16(model, false);
      if (status != ANEURALNETWORKS_NO_ERROR) {
        const std::string msg =
            "NNAPI probe: relaxComputationFloat32toFloat16(false) failed (status=" + std::to_string(status) + ")";
        THROW_EXCEPTION(msg.c_str());
      }
#endif
      // Model-level topology validation only, mirroring NnapiGraphBackend::
      // buildModel's own ANeuralNetworksModel_finish call -- no
      // ANeuralNetworksCompilation_* call follows, so this probe never
      // compiles or executes the model.
      status = ANeuralNetworksModel_finish(model);
      if (status != ANEURALNETWORKS_NO_ERROR) {
        const std::string msg = "NNAPI probe: disposable model failed to finish/validate (status=" +
                                std::to_string(status) + ", operands=" + std::to_string(nextOperand) +
                                ", inputs=" + std::to_string(probeInputs.size()) +
                                ", outputs=" + std::to_string(probeOutputs.size()) + ")";
        THROW_EXCEPTION(msg.c_str());
      }
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
      // Mirror compileSegmentImpl's device-support classification against the
      // pinned NNAPI accelerator device (e.g. google-edgetpu) without invoking
      // compilation. An op rejected by the selected device's NNAPI HAL driver
      // is a hardware/driver capability limit, so probeEmission returns
      // RouteVerdict::libraryLimit instead of admitting a segment that
      // compileSegmentImpl would inevitably reject on getSupportedOperationsForDevices.
      std::string selectedDeviceName;
      const ANeuralNetworksDevice* selectedDevice = nnapiSelectedAcceleratorDevice(&selectedDeviceName);
      if (selectedDevice != nullptr && !operationSourceSlots.empty()) {
        const size_t opCount = operationSourceSlots.size();
        std::unique_ptr<bool[]> supported(new bool[opCount]());
        const ANeuralNetworksDevice* devices[] = {selectedDevice};
        const int supportStatus = ANeuralNetworksModel_getSupportedOperationsForDevices(
            model, devices, 1, supported.get());
        if (supportStatus != ANEURALNETWORKS_NO_ERROR) {
          throw NnapiLibraryLimit(
              "NNAPI_DEVICE_CLASSIFICATION",
              "NNAPI probe: getSupportedOperationsForDevices failed on device '" +
                  (selectedDeviceName.empty() ? std::string("nnapi-selected") : selectedDeviceName) +
                  "' (status=" + std::to_string(supportStatus) + ", ops=" + std::to_string(opCount) + ")");
        }
        size_t unsupportedCount = 0;
        std::vector<int32_t> rejectedOpcodes;
        for (size_t opIdx = 0; opIdx < opCount; ++opIdx) {
          if (supported[opIdx]) continue;
          ++unsupportedCount;
          if (opIdx < operationTypes.size()) {
            const int32_t code = static_cast<int32_t>(operationTypes[opIdx]);
            if (std::find(rejectedOpcodes.begin(), rejectedOpcodes.end(), code) == rejectedOpcodes.end()) {
              rejectedOpcodes.push_back(code);
            }
          }
        }
        if (unsupportedCount > 0) {
          std::string opcodes;
          for (size_t k = 0; k < rejectedOpcodes.size(); ++k) {
            if (k != 0) opcodes += ',';
            opcodes += std::to_string(rejectedOpcodes[k]);
          }
          throw NnapiLibraryLimit(
              "NNAPI_DEVICE_UNSUPPORTED_OP",
              "NNAPI device '" +
                  (selectedDeviceName.empty() ? std::string("nnapi-selected") : selectedDeviceName) +
                  "' rejected " + std::to_string(unsupportedCount) + "/" + std::to_string(opCount) +
                  " emitted op(s) [opcodes=" + opcodes + "]");
        }
      }
#endif
    }
  } catch (const NnapiLibraryLimit& e) {
    // Hard NNAPI NDK ABI ceiling (rank-4 limit or unsupported op/dtype tuple), not a lane defect.
    result.verdict = kernelspec::RouteVerdict::libraryLimit(e.constraint, e.what());
  } catch (const std::exception& e) {
    result.rejection = std::string("real emission threw: ") + e.what();
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  if (model != nullptr) ANeuralNetworksModel_free(model);
  return result;
}

// The checkable twin (NnapiMetadataLane, registered through
// registerCheckableLaneTables in NnapiLaneMetadata.cpp) delegates its probe to
// the real lane's own probeEmission above, against the real tables
// (nnapiKernelLane()) -- never the metadata tables passed in here, which
// carry no ANeuralNetworksModel to emit into (CpuMetadataLane's /
// VulkanMetadataLane's delegation to their own compiler/emission lane is the
// same shape). The planner-visible kEngineNnapi registration registers the
// real lane (registerLaneTables<NnapiExprLane>(kEngineNnapi, ...) in this
// file). The caller (probeRowEmission) already holds the per-thread
// ProbeDepthScope, so the re-admission emitDispatch performs inside cannot
// open a second probe.
kernelspec::ProbeResult NnapiMetadataLane::probeEmission(const kernelspec::KernelLane<NnapiMetadataLane>&,
                                                         const kernelspec::RowDispatch& dispatch) {
  NnapiExprLane real;
  return real.probeEmission(nnapiKernelLane(), dispatch);
}

// Admission reads HasMappedProgramCall (KernelTemplates.h) to decide whether a
// lane's registered mappings are consulted at all (RowDispatchTemplates.h's
// contractRegions, admitSlot and program fingerprint). The checkable
// registration (NnapiLaneMetadata.cpp, which registers the same
// nnapiApiMappings()) must answer it exactly as this lane does; keep
// NnapiMetadataLane::emitMappedCall (NnapiLaneMetadata.h) mirroring
// NnapiExprLane::emitMappedCall's signature.
static_assert(kernelspec::HasMappedProgramCall<NnapiMetadataLane>::value ==
                  kernelspec::HasMappedProgramCall<NnapiExprLane>::value,
              "NnapiMetadataLane and NnapiExprLane disagree on HasMappedProgramCall; keep "
              "NnapiMetadataLane::emitMappedCall (NnapiLaneMetadata.h) mirroring NnapiExprLane::emitMappedCall");

// The checkable twin (registered through registerCheckableLaneTables,
// NnapiLaneMetadata.cpp) must answer HasProbeEmission exactly as this lane
// does, so the twin and the emitter agree; keep
// NnapiMetadataLane::probeEmission (NnapiLaneMetadata.h) mirroring
// NnapiExprLane::probeEmission's signature.
static_assert(kernelspec::HasProbeEmission<NnapiMetadataLane>::value ==
                  kernelspec::HasProbeEmission<NnapiExprLane>::value,
              "NnapiMetadataLane and NnapiExprLane disagree on HasProbeEmission; keep "
              "NnapiMetadataLane::probeEmission (NnapiLaneMetadata.h) mirroring NnapiExprLane::probeEmission");

// ─── calibrated Q4_K delegation (central CALIBRATED_CONTRACT/1) ─────────────
//
// The lane's CONV_2D vendor binding (nnapiApiMappings' "CALIBRATED_CONTRACT/1"
// mapping) is selected through the central calibrated-contraction projection,
// never by classifying an op name or a residual expression shape. Three
// kernelspec facts make this one function the row's whole selection:
//
//   1. kernelspec::describeCalibratedContraction(dispatch) recognizes the row
//      (MATMUL category, declared packed-weight format, exact packed geometry,
//      finalized sdx.nnapi.q4.calibration.v1 calibration) or names exactly why
//      it is not one;
//   2. kernelspec::calibratedContractionMetadata publishes that same contract
//      as the central semantic region "CALIBRATED_CONTRACT/1";
//   3. kernelspec::resolveProgramRegionMapping resolves a region against this
//      lane's registered mappings: capabilities (MATRIX_UNIT | INT8), the
//      device's enumerated android.nnapi revision 6, the INT32-compute /
//      FLOAT32-or-HALF-storage cover, the projected quantized contract tuple
//      and every one of the region's 21 attributes. A failure is a rejection
//      with a reason, never a guessed ABI.
//
// The ordinary generic path (dispatchProgramMetadata's CONTRACT/1) cannot
// express this row: a calibrated activation/result are dense f32/f16 while
// their left/right quant tuple is AFFINE_SYMM_I8, so the central CONTRACT/1
// projection's boundary descriptors and its f32-only mappings never match.
// Selection therefore asks the calibrated region first and reserves the
// generic path for every other row.

namespace {

// Builds the per-output-channel-quantized ANEURALNETWORKS_CONV_2D that stands
// in for a calibrated Q4_K CONTRACT: `contract` is the central description of
// the row, `record` the artifact-owned converted constants already appended to
// ctx.q4kConstants. Every constant byte is bound FROM THE RECORD (not from a
// caller's temporary): ANeuralNetworksModel_setOperandValue retains the
// pointer until the model is compiled, so a stack vector would dangle. The
// filter, bias and output operands are declared here (the lane owns its CONV_2D
// ABI mapping, entry "CONV_2D" in nnapiApiMappings), while the operation itself
// goes through the one shared support ledger (ctx.addOperation), exactly like
// every other statement this lane emits.
bool buildQ4KConvOperation(const NnapiKernelExprContext& ctx,
                           uint32_t activationOperand,
                           const kernelspec::CalibratedContractionContract& contract,
                           const QuantizedQ4KConstant& record,
                           const std::vector<LongType>& nnapiOutputDimensions,
                           uint32_t& outputOperand, std::string& reason) {
  if (!ctx.valid() || !contract.supported()) {
    reason = "Q4_K model-building context or contract is invalid";
    return false;
  }
  const LongType outputChannels = contract.n;
  const LongType inputChannels = contract.k;
  const float outputScale = contract.calibration.outputScale;
  ANeuralNetworksModel* model = ctx.model;
  uint32_t& nextOperand = *ctx.nextOperand;
  auto addRawOperand = [&](int32_t nnapiType, const std::vector<LongType>& dimensions,
                           float scale, int32_t zeroPoint, uint32_t* outIdx) -> bool {
    std::vector<uint32_t> nnapiDimensions(dimensions.size());
    for (size_t dimension = 0; dimension < dimensions.size(); ++dimension) {
      nnapiDimensions[dimension] = static_cast<uint32_t>(dimensions[dimension]);
    }
    ANeuralNetworksOperandType operandType;
    operandType.type = nnapiType;
    operandType.dimensionCount = static_cast<uint32_t>(nnapiDimensions.size());
    operandType.dimensions = nnapiDimensions.data();
    operandType.scale = scale;
    operandType.zeroPoint = zeroPoint;
    const uint32_t operand = nextOperand++;
    if (ANeuralNetworksModel_addOperand(model, &operandType) != ANEURALNETWORKS_NO_ERROR) return false;
    *outIdx = operand;
    return true;
  };
  auto addInt32Scalar = [&](int32_t value, uint32_t* outIdx) -> bool {
    ANeuralNetworksOperandType scalarType;
    scalarType.type = ANEURALNETWORKS_INT32;
    scalarType.dimensionCount = 0;
    scalarType.dimensions = nullptr;
    scalarType.scale = 0.0f;
    scalarType.zeroPoint = 0;
    const uint32_t operand = nextOperand++;
    if (ANeuralNetworksModel_addOperand(model, &scalarType) != ANEURALNETWORKS_NO_ERROR) return false;
    if (ANeuralNetworksModel_setOperandValue(model, operand, &value, sizeof(value)) !=
        ANEURALNETWORKS_NO_ERROR)
      return false;
    *outIdx = operand;
    return true;
  };

  uint32_t filterOperand = 0;
  const std::vector<LongType> filterDimensions = {outputChannels, 1, 1, inputChannels};
  if (!addRawOperand(ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL, filterDimensions, 0.0f, 0,
                     &filterOperand)) {
    reason = "Q4_K filter operand declaration failed";
    return false;
  }
  ANeuralNetworksSymmPerChannelQuantParams channelParameters;
  channelParameters.channelDim = 0;
  channelParameters.scaleCount = static_cast<uint32_t>(record.perChannelScales.size());
  channelParameters.scales = record.perChannelScales.data();
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(model, filterOperand,
                                                               &channelParameters) !=
      ANEURALNETWORKS_NO_ERROR) {
    reason = "Q4_K filter per-channel quant params failed";
    return false;
  }
#else
  reason = "Q4_K per-channel quantization requires API 29+";
  return false;
#endif
  // Bound from the artifact-owned record: this pointer is retained.
  if (ANeuralNetworksModel_setOperandValue(model, filterOperand, record.filter.data(),
                                           record.filter.size() * sizeof(int8_t)) !=
      ANEURALNETWORKS_NO_ERROR) {
    reason = "Q4_K filter constant failed";
    return false;
  }

  uint32_t biasOperand = 0;
  const std::vector<LongType> biasDimensions = {outputChannels};
  if (!addRawOperand(ANEURALNETWORKS_TENSOR_INT32, biasDimensions, 0.0f, 0, &biasOperand)) {
    reason = "Q4_K bias operand declaration failed";
    return false;
  }
  // A per-channel filter requires a TENSOR_INT32 bias descriptor with
  // scale 0.0; its effective channel scales are implicitly
  // activationScale * filterScale[channel], applied here as zero bias values
  // (no bias term in the original matmul) at that implicit scale.
  if (ANeuralNetworksModel_setOperandValue(model, biasOperand, record.zeroBias.data(),
                                           record.zeroBias.size() * sizeof(int32_t)) !=
      ANEURALNETWORKS_NO_ERROR) {
    reason = "Q4_K bias constant failed";
    return false;
  }

  if (!addRawOperand(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED, nnapiOutputDimensions, outputScale,
                     0, &outputOperand)) {
    reason = "Q4_K output operand declaration failed";
    return false;
  }

  // Always ANEURALNETWORKS_FUSED_NONE, by contract: the central region this
  // CONV_2D realizes ("CALIBRATED_CONTRACT/1", nnapiApiMappings) is the bare
  // contraction; its epilogue, when the program has one, is emitted by the
  // central template through this lane's own statements after the region.
  // The region offers no EpilogueDescriptor, so there is nothing for
  // kernelspec::admitEpilogue to admit. Fusing an activation here requires a
  // region key that carries the epilogue member plus a declared NNAPI
  // EpilogueConsumerProfile admitted through admitEpilogue -- never a local
  // activation model.
  uint32_t padSame = 0, strideOne = 0, fusedNone = 0;
  if (!addInt32Scalar(0, &padSame) || !addInt32Scalar(1, &strideOne) ||
      !addInt32Scalar(ANEURALNETWORKS_FUSED_NONE, &fusedNone)) {
    reason = "Q4_K implicit CONV_2D scalar operands failed";
    return false;
  }
  uint32_t padSame2 = 0, padSame3 = 0, padSame4 = 0, strideOne2 = 0;
  if (!addInt32Scalar(0, &padSame2) || !addInt32Scalar(0, &padSame3) ||
      !addInt32Scalar(0, &padSame4) || !addInt32Scalar(1, &strideOne2)) {
    reason = "Q4_K implicit CONV_2D scalar operands failed";
    return false;
  }
  const std::vector<uint32_t> convolutionInputs = {
      activationOperand, filterOperand, biasOperand, padSame, padSame2, padSame3,
      padSame4,          strideOne,     strideOne2,  fusedNone};
  if (ctx.addOperation(ANEURALNETWORKS_CONV_2D, convolutionInputs, {outputOperand}) !=
      ANEURALNETWORKS_NO_ERROR) {
    reason = "Q4_K CONV_2D operation failed";
    return false;
  }
  return true;
}

// One resolution attempt of the central calibrated region against the lane's
// own mapping table. Empty reason = resolved and committed. This is the exact
// production call sequence nnapiCalibratedCall's emitter also re-resolves, so
// admission and emission can never disagree about which row is calibrated.
std::string nnapiCalibratedRejection(const kernelspec::RowDispatch& dispatch) {
  if (!dispatch.hasProgram()) return dispatch.nativeReason.empty() ? std::string("the row has no primitive program")
                                                                  : dispatch.nativeReason;
  // The central describer owns recognition; its reason is the answer.
  const kernelspec::CalibratedContractionContract contract =
      kernelspec::describeCalibratedContraction(dispatch);
  if (!contract.supported()) return contract.reason;
  // Project the same contract as the central semantic region and resolve it
  // against this lane's registered mappings on the row's own device.
  const kernelspec::DispatchProgramMetadata region = kernelspec::calibratedContractionMetadata(dispatch);
  kernelspec::ResolvedProgramCall call;
  std::string rejection;
  const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
  const kernelspec::DeviceProfile& device = active != nullptr ? *active : dispatch.slot.device;
  kernelspec::resolveProgramRegionMapping(region, dispatch.compute, dispatch.storage, device,
                                          dispatch.slot.inputs, dispatch.slot.outputs,
                                          nnapiKernelLane().mappings, call, rejection);
  if (call.api.empty()) return rejection.empty() ? std::string("the calibrated mapping did not resolve") : rejection;
  return "";
}

}  // namespace

std::string nnapiCalibratedAdmission(const kernelspec::RowDispatch& dispatch) {
  return nnapiCalibratedRejection(dispatch);
}

bool nnapiCalibratedCall(const kernelspec::RowDispatch& dispatch, NDArray* packedWeights,
                         uint32_t activationOperand, const NnapiKernelExprContext& ctx,
                         std::string& reason, std::vector<uint32_t>& outputs) {
  reason.clear();
  outputs.clear();
  if (!ctx.valid() || ctx.q4kConstants == nullptr) {
    reason = "Q4_K emission needs a model-building context with artifact-owned constant storage";
    return false;
  }
  if (packedWeights == nullptr) {
    reason = "Q4_K emission needs its immutable packed-weight operand";
    return false;
  }
  // Same central selection as admission: describe, project, resolve. The
  // resolved call is checked (route DELEGATE, one result, api/entry ABI) and
  // then drives only shape bookkeeping below -- the CONV_2D operand ABI is
  // the mapping's own declared entry.
  const kernelspec::CalibratedContractionContract contract =
      kernelspec::describeCalibratedContraction(dispatch);
  if (!contract.supported()) {
    reason = contract.reason;
    return false;
  }
  const kernelspec::DispatchProgramMetadata region = kernelspec::calibratedContractionMetadata(dispatch);
  kernelspec::ResolvedProgramCall call;
  std::string rejection;
  const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
  const kernelspec::DeviceProfile& device = active != nullptr ? *active : dispatch.slot.device;
  kernelspec::resolveProgramRegionMapping(region, dispatch.compute, dispatch.storage, device,
                                          dispatch.slot.inputs, dispatch.slot.outputs,
                                          nnapiKernelLane().mappings, call, rejection);
  if (call.api.empty()) {
    reason = rejection.empty() ? std::string("the calibrated mapping did not resolve") : rejection;
    return false;
  }
  if (call.route != kernelspec::ProgramRoute::DELEGATE || call.api != "android.nnapi" ||
      call.results.size() != 1 || call.inputs.size() != 2) {
    reason = "the resolved calibrated call is not this lane's versioned NNAPI CONV_2D ABI";
    return false;
  }

  const kernelspec::CalibratedWeights weights = kernelspec::convertCalibratedWeights(contract, packedWeights);
  if (!weights.supported()) {
    reason = weights.reason;
    return false;
  }
  // One artifact-owned record per emitted row, appended BEFORE any constant
  // is bound: ANeuralNetworksModel_setOperandValue retains the pointer. The
  // owner reserved this vector to the segment's slot count, so the append can
  // never reallocate (and move an earlier record's retained bytes).
  ctx.q4kConstants->emplace_back();
  QuantizedQ4KConstant& record = ctx.q4kConstants->back();
  record.slotIndex = ctx.sourceSlot;
  record.outputChannels = contract.n;
  record.inputChannels = contract.k;
  record.activationScale = contract.calibration.activationScale;
  record.outputScale = contract.calibration.outputScale;
  record.filter = weights.filter;
  record.perChannelScales = weights.filterQuant.scales;
  record.perChannelBiasScales = weights.biasQuant.scales;
  record.zeroBias = weights.bias;
  record.packedWeightDigest = weights.sourceDigest;
  record.loweringDigest = weights.identity;

  auto fail = [&](const std::string& why) {
    ctx.q4kConstants->pop_back();
    reason = why;
    return false;
  };

  // ABI bookkeeping: convert the row's logical presentation into the CONV_2D
  // operand shapes. The result descriptor names the row's own storage; the
  // declared CONV_2D output is its INT8 boundary view at outputScale.
  std::vector<uint32_t> nnapiActivationShape, nnapiResultShape;
  for (LongType extent : contract.activationShape)
    nnapiActivationShape.push_back(static_cast<uint32_t>(extent));
  for (LongType extent : contract.resultShape)
    nnapiResultShape.push_back(static_cast<uint32_t>(extent));
  const int32_t resultTypeCode = dataTypeToNnapiCode(contract.resultType);
  if (resultTypeCode < 0) return fail("the calibrated result storage has no NNAPI operand type");
  if (contract.activationType != DataType::FLOAT32 && contract.activationType != DataType::HALF &&
      contract.activationType != DataType::BFLOAT16)
    return fail("the calibrated activation storage has no float NNAPI operand type");
  // A BFLOAT16 activation is bound as its bytes (kNnapiBf16BytesCode: buildModel's Phase 1 binds every BFLOAT16 input
  // so, and no lane output is BFLOAT16), and QUANTIZE takes FLOAT32/FLOAT16 only: it is quantized from its exact
  // FLOAT32 value (nnapiBf16Widen), the value native quantizes.
  if (contract.activationType == DataType::BFLOAT16) {
    NnapiValue widened;
    if (!nnapiBf16Widen(ctx, activationOperand, nnapiActivationShape, &widened))
      return fail("the calibrated BFLOAT16 activation's exact FLOAT32 widen could not be added");
    activationOperand = widened.operand;
  }

  // 1. Quantize the presented activation into the contract's INT8 boundary:
  //    symmetric, scale activationScale, zp 0, values in [-127, 127]. The
  //    output operand's declared scale IS the finalized calibration: a
  //    quantized operand's type is part of the model ABI, so it is declared
  //    here (with the scale) rather than through the generic addOperation
  //    helper, which can only declare scale-0 operands.
  uint32_t quantizedActivation = 0;
  {
    ANeuralNetworksOperandType quantizedType{};
    quantizedType.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
    quantizedType.dimensionCount = static_cast<uint32_t>(nnapiActivationShape.size());
    quantizedType.dimensions = nnapiActivationShape.data();
    quantizedType.scale = contract.calibration.activationScale;
    quantizedType.zeroPoint = 0;
    quantizedActivation = (*ctx.nextOperand)++;
    if (ANeuralNetworksModel_addOperand(ctx.model, &quantizedType) != ANEURALNETWORKS_NO_ERROR ||
        ctx.addOperation(ANEURALNETWORKS_QUANTIZE, {activationOperand}, {quantizedActivation}) !=
            ANEURALNETWORKS_NO_ERROR)
      return fail("the calibrated activation's QUANTIZE operation failed");
  }

  auto addQuantizedReshape = [&](uint32_t sourceOperand, const std::vector<uint32_t>& sourceDims,
                                 const std::vector<uint32_t>& targetDims, float scale,
                                 uint32_t* outOperand, const char* what) -> bool {
    std::vector<int32_t> shapeValues(targetDims.begin(), targetDims.end());
    uint32_t shapeOperand = 0;
    if (!addInt32Vector(ctx, shapeValues, &shapeOperand)) {
      reason = std::string(what) + " shape constant failed";
      return false;
    }
    ANeuralNetworksOperandType targetType{};
    targetType.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
    targetType.dimensionCount = static_cast<uint32_t>(targetDims.size());
    targetType.dimensions = targetDims.data();
    targetType.scale = scale;
    targetType.zeroPoint = 0;
    *outOperand = (*ctx.nextOperand)++;
    if (ANeuralNetworksModel_addOperand(ctx.model, &targetType) != ANEURALNETWORKS_NO_ERROR ||
        ctx.addOperation(ANEURALNETWORKS_RESHAPE, {sourceOperand, shapeOperand}, {*outOperand}) !=
            ANEURALNETWORKS_NO_ERROR) {
      reason = std::string(what) + " failed";
      return false;
    }
    (void)sourceDims;
    return true;
  };

  // 2. Present the 1x1 CONV_2D's 4-D NHWC activation view: rank 2 [m, k]
  //    becomes [1, m, 1, k] and rank 3 [b, m, k] becomes [b, m, 1, k]. The
  //    presentation is metadata-only (shape_adaptation), so the emitted
  //    RESHAPE changes no value and the CONV_2D's implicit 1x1 window consumes
  //    the logical m axis exactly as the central contract's presentation states.
  uint32_t nhwcActivation = 0;
  {
    std::vector<uint32_t> nhwcDims = nnapiActivationShape;
    nhwcDims.insert(nhwcDims.end() - 1, 1U);
    if (nhwcDims.size() == 3) nhwcDims.insert(nhwcDims.begin(), 1U);  // [1, m, 1, k]
    if (!addQuantizedReshape(quantizedActivation, nnapiActivationShape, nhwcDims,
                             contract.calibration.activationScale, &nhwcActivation,
                             "the calibrated CONV_2D presentation reshape"))
      return false;
  }

  // 3. The vendor primitive: one per-output-channel INT8 1x1 CONV_2D over the
  //    converted constants (buildQ4KConvOperation's retained binding). Its
  //    output is the INT8 result boundary at outputScale.
  uint32_t convOutput = 0;
  std::vector<uint32_t> nhwcResultDims = nnapiResultShape;
  nhwcResultDims.insert(nhwcResultDims.end() - 1, 1U);
  if (nhwcResultDims.size() == 3) nhwcResultDims.insert(nhwcResultDims.begin(), 1U);  // [1, m, 1, n]
  const std::vector<LongType> convOutputDimensions(nhwcResultDims.begin(), nhwcResultDims.end());
  NnapiKernelExprContext convCtx = ctx;
  if (!buildQ4KConvOperation(convCtx, nhwcActivation, contract, record, convOutputDimensions,
                             convOutput, reason))
    return false;

  // 4. Reshape the NHWC result back to the row's logical result presentation
  //    (metadata-only), still INT8 at outputScale.
  uint32_t flatResult = 0;
  if (!addQuantizedReshape(convOutput, nhwcResultDims, nnapiResultShape,
                           contract.calibration.outputScale, &flatResult,
                           "the calibrated result presentation reshape"))
    return false;

  // 5. Dequantize back to the row's own storage: symmetric, scale
  //    outputScale, zp 0, interior codes in [-126, 126] enforced by the
  //    execution-time saturation check (NNAPI_Q4K_OUTPUT_RANGE_REJECTED).
  uint32_t dequantized = 0;
  {
    ANeuralNetworksOperandType resultType{};
    resultType.type = resultTypeCode;
    resultType.dimensionCount = static_cast<uint32_t>(nnapiResultShape.size());
    resultType.dimensions = nnapiResultShape.data();
    resultType.scale = 0.0f;
    resultType.zeroPoint = 0;
    dequantized = (*ctx.nextOperand)++;
    if (ANeuralNetworksModel_addOperand(ctx.model, &resultType) != ANEURALNETWORKS_NO_ERROR ||
        ctx.addOperation(ANEURALNETWORKS_DEQUANTIZE, {flatResult}, {dequantized}) !=
            ANEURALNETWORKS_NO_ERROR)
      return fail("the calibrated result's DEQUANTIZE operation failed");
  }
  if (contract.resultType == DataType::HALF) {
    // DEQUANTIZE materializes FLOAT32; the row's declared HALF result needs
    // the narrowing CAST back to its own storage.
    uint32_t narrowed = 0;
    if (!addOperation(ctx, ANEURALNETWORKS_CAST, {dequantized}, resultTypeCode, nnapiResultShape, &narrowed))
      return fail("the calibrated HALF result's CAST operation failed");
    dequantized = narrowed;
  }

  outputs.push_back(dequantized);
  return true;
}

// REDUCE legality (MOMENTS' DOUBLE accumulator, MAX/MIN's unproven vendor
// NaN rule, a floating or BOOL SUM/PROD's unproven association order) is
// enforced inside tokenReduce itself (NnapiExprLane::failureReason), as a
// bind-time decline with a named reason, not a separate admission-time
// census function. REDUCE is chosen only by RowDispatch's admitDispatch/
// emitDispatch over nnapiTensorTable()'s covers()/require() declarations;
// NNAPI carries no per-category REDUCTION driver of its own.
// NORMALIZATION and MATMUL-CONTRACT lowering are chosen only by RowDispatch's
// admitDispatch/emitDispatch over nnapiTensorTable()'s declarations
// (REDUCE/CONTRACT covers()/require()) and tokenContract's own
// ANEURALNETWORKS_BATCH_MATMUL EMIT statement above; NNAPI carries no
// per-category NORMALIZATION or MATMUL driver of its own.

// Coverage is computed centrally from the registered KernelLane tables
// (kernelspec::registerLaneTables below); this lane reports no coverage
// verdict, typed probe or emit probe of its own.

}  // namespace graph
}  // namespace sd

#endif  // HAVE_NNAPI
