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

#ifndef LIBND4J_KERNELSPEC_TRANSIENTELEMENTWISEROW_H
#define LIBND4J_KERNELSPEC_TRANSIENTELEMENTWISEROW_H

// Dispatch-by-row-pointer (ADR-0137/ADR-0139 addendum): a caller that already
// holds a KernelSpec* may carry it directly in SlotDescriptor::resolvedRow /
// EagerIdentity::resolvedRow, bypassing metaOpRow's (opHash, legacyFamily,
// legacyOpNum) KernelSpecRegistry lookup entirely (RowDispatch.h's
// dispatchSlot, EagerDispatch.h's eagerRow/describeEager,
// VulkanSegmentRecorder::recordOp all honor it when set). This file is the
// one shared helper that builds the simplest such row: a transient,
// UNREGISTERED elementwise KernelSpec whose entire body is exactly one raw
// ExprOp primitive -- unary y = op(x), binary z = op(a, b)) -- with none of
// the extra composition (clamp, pole substitution, ...) a registry row
// reaching that same ExprOp may carry.
//
// Never registered: KernelSpecRegistry::add() requires a real
// ops::DeclarableOp for a CANONICAL-identity row (KernelSpec.cpp's add()),
// which a bare-primitive row has none of. This row is never passed to add()
// or registerSpec() at all, so that requirement never applies; it exists
// only as a KernelSpec value a caller dispatches by pointer. Because it is
// never registered, it is also invisible to KernelSpecRegistry::all() and
// every consistency/coverage audit that walks the registry -- by
// construction, not by exemption.
//
// Downstream identity fields default to CANONICAL/opHash==0, which every
// lookup already reachable from a resolved-row dispatch degrades safely for
// (effectiveKernelSpecDtypes/kernelCoverageNativeDtypeMask fall back to the
// row's own declared `dtypes` mask when descriptorHash resolves no real op;
// NativeSlot-level metaOpRow() lookups -- matmulReadsPriorOutput,
// resolveArgumentGatedRandomState -- see no row at all and take their
// no-row/non-stateful default, which is correct for a plain elementwise row).
#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>

#include <string>

namespace sd {
namespace kernelspec {

struct KernelSpec;
// Forward declaration only (matches KernelPrimitiveConformance.h's own
// ExprOp redeclaration convention): TensorOp is defined in KernelTemplates.h,
// not included here to avoid pulling that header's hundreds-of-TUs-wide
// transitive include weight into every TU that only wants the ExprOp half of
// this factory.
enum class TensorOp : uint8_t;

// The transient row for (op, arity, storage): `arity` must be 1 (unary) or 2
// (binary). Declared over KDT_FLOAT_TYPES, so it dispatches at any float
// storage a caller's slot actually carries; `storage` only selects this
// instance's distinct, stable identity (name, cache key) -- it does not
// narrow `dtypes`. Owned by a function-local static cache keyed by
// (op, arity, storage): the returned pointer is stable for the process
// lifetime, so a caller may dispatch it repeatedly (including across every
// lane-internal pointer-keyed cache, e.g. RowDispatch.h's
// internProgramSpec) without rebuilding it, and the Vulkan pipeline/SPIR-V
// disk cache -- keyed off the full emitted module text plus this row's own
// unique `name`, never off descriptorHash/opHash -- never collides two
// distinct (op, storage) rows together.
const KernelSpec* transientElementwiseRow(ExprOp op, int arity, DataType storage);

// The row a text carrier names for SlotDescriptor::resolvedRow (e.g. Vulkan's
// vulkanEncodeSlotDescriptor, which crosses an MLIR attribute and so cannot
// carry the pointer itself): a transient row this file has built, otherwise
// the registered row of that name. nullptr when neither exists.
const KernelSpec* resolvedRowByName(const std::string& name);

// The transient row previously assigned synthetic descriptor hash `hash`
// (assignSyntheticDescriptorHash below), or nullptr. resolveKernelSpec
// (impl/KernelExprEmitter.cpp) calls this as its fallback when
// KernelSpecRegistry::find(descriptorHash) finds nothing, so a transient row
// stamped onto a plain graph::NativeSlot (slot.ident.opHash = row's own
// descriptorHash, no resolvedRow field required at all) resolves through the
// SAME opHash-keyed path a registered canonical op uses -- compileSegment,
// EagerInvocation/TpuEagerExecutor-style descriptorHash lookups, and every
// other metaOpRow() caller all see it without a second resolution mechanism.
const KernelSpec* resolvedRowByHash(int64_t hash);

// Adopts a caller-built composite row (a RowGraph program: no body, no reduction triple) as a transient row
// (process lifetime, never registered): checks it with KernelSpec::validate() (KernelSpecRegistry::add, which
// validates every registered row, never sees a transient one), stamps its synthetic descriptorHash
// (assignSyntheticDescriptorHash) and indexes it by name and by hash, so resolvedRowByName, resolvedRowByHash and
// resolveKernelSpec find it exactly as they find every row this file builds. A row of the same name adopted earlier
// is returned instead (`row` is then dropped) when its content is the same -- placement, program and sample, field
// by field -- so a caller may build and adopt the same row repeatedly; a different content under that name THROWs,
// naming the first field that differs. THROWs too when `row.name` is empty or names a registered KernelSpecRegistry
// row, when the row states no composite, a body or a reduction triple, and when validate() reports a defect. The one
// user today is KernelPrimitiveLaneProbe.cpp's ROWGRAPH family (one composite row per RowGraph composition probe).
const KernelSpec* adoptTransientRow(KernelSpec row);

// Transient-primitive row factory (PRIMITIVE conformance addendum): one
// isolating row per (op, storage[, target]) for every ExprOp, not just the
// unary/binary elementwise shape transientElementwiseRow above covers.
// `storage` is the row's single declared dtype identity, exactly like
// transientElementwiseRow's own `storage` parameter. `target` is read only
// for CONVERT/BITCAST (the destination dtype the op's own ExprNode::index
// bakes in -- see ExprOp::CONVERT's doc comment); every other op ignores it
// (callers pass DataType::UNKNOWN).
//
// Arity, KernelCategory and the exact ExprGraph body are derived from the op
// itself (exprOpIsIntegralOnly/exprOpHasIntegralMeaning, KernelExpr.h) rather
// than hand-picked per op, so the row's own declared signature never narrows
// below what the primitive can legally carry; a caller sweeping the actual
// (lane, dtype) domain still does so through
// RegisteredLaneTables::exprDtypeDomain (RowDispatch.h), never through this
// row's own mask.
//
// Every returned row's descriptorHash is set exactly once, through
// assignSyntheticDescriptorHash below, so it is resolvable by
// resolvedRowByHash / resolveKernelSpec from that point on. Owned by a
// function-local static cache keyed by (op, storage, target): stable for the
// process lifetime, like transientElementwiseRow's own cache.
//
// Throws (THROW_EXCEPTION) for an op this factory does not yet isolate
// (today: none -- every ExprOp ordinal is isolated, including
// ExprOp::REDUCE_POSITION via buildReducePositionRow's FIRST_MATCH REDUCTION
// row and BOUNDED_LOOP/LOOP_CARRIED/LOOP_RESULT through one shared row; see
// KernelPrimitiveLaneProbe.cpp's own doc comment for the up-to-date state).
// A caller must still check transientPrimitiveRowSupported(op) first when
// sweeping every ExprOp ordinal rather than one it already knows this factory
// isolates, so a future ExprOp appended without a planPrimitiveShape case
// stays a named gap instead of an exception mid-sweep.
const KernelSpec* transientPrimitiveRow(ExprOp op, DataType storage, DataType target = DataType::UNKNOWN);

// Whether transientPrimitiveRow(op, ...) isolates `op` at all (see its own
// doc comment for the current exclusion list). Never throws.
bool transientPrimitiveRowSupported(ExprOp op);

// Whether transientPrimitiveRow(op, storage, target) builds a row for this
// exact (storage, target). False for an op the factory does not isolate, and
// for a BITCAST pair the op has no meaning for: a storage type with no
// same-width opposite representation (BOOL, an 8-bit integer), or a `target`
// the op's result does not store into (integer <-> integer and
// float <-> float pairs, which the registered bitcast row runs as the input
// itself or as a LAYOUT program, never as ExprOp::BITCAST). Never throws.
bool transientPrimitiveRowSupported(ExprOp op, DataType storage, DataType target);

// Transient TensorOp-isolating row factory (PRIMITIVE conformance addendum,
// TensorOp half): a TensorOp names no ExprGraph body of its own -- it is a
// structural, body-less admission token a category's own admission function
// (admitMap/admitPasses/admitContract/the *StageHooks.h families) asks a
// lane's TensorLaneTable for via requireTokens(tables.tensors, {...}). This
// factory returns, per TensorOp this round isolates (see
// transientPrimitiveTensorRowSupported's own exclusion list), the smallest
// KernelSpec row whose real dispatch reaches a requireTokens() call naming
// that token -- never a row chosen because it merely happens to also use the
// token incidentally among many others, though several of the tokens below
// are genuinely only ever requested in combination (REDUCE's own streamed/
// EXPAND admission names CHUNK/LOOP/WIDEN/NARROW/FILL/BROADCAST/RESHAPE/
// HALVES/SELECT/BELOW together, never singly -- there is no narrower row).
// Unlike transientPrimitiveRow, the returned row's identity is keyed by
// (TensorOp, DataType) alone: no row here ever needs a `target` dtype.
//
// `storage` selects this instance's distinct, stable identity exactly like
// transientElementwiseRow/transientPrimitiveRow's own `storage` parameter;
// owned by a function-local static cache keyed by (op, storage), stable for
// the process lifetime.
//
// Throws (THROW_EXCEPTION) for a TensorOp this factory does not yet isolate
// (today: none -- all 21 ordinals are isolated, through seven row groups:
// PLAIN_MAP, GATHER, SUM_REDUCE, ARGMAX_REDUCE, CONTRACT_MATMUL, SCAN_WHEN
// and the structural-EXPAND composition PERMUTE/PREFIX/IOTA ride inside; see
// transientPrimitiveTensorRowSupported's own doc comment and
// KernelPrimitiveLaneProbe.cpp's closure-probe doc comment for the exact
// mechanism). A caller must still check
// transientPrimitiveTensorRowSupported(op) first when sweeping every
// TensorOp ordinal rather than one it already knows this factory isolates,
// so a future TensorOp appended without a tensorRowGroupOf case stays a
// named gap instead of an exception mid-sweep.
const KernelSpec* transientPrimitiveTensorRow(TensorOp op, DataType storage);

// Whether transientPrimitiveTensorRow(op, ...) isolates `op` at all (see its
// own doc comment for the current exclusion list). Never throws.
bool transientPrimitiveTensorRowSupported(TensorOp op);

// Narrow-integral coordinate-width rows: an INTEGRAL row over a rank-1 sample whose extent exceeds the value range
// of its 8- or 16-bit storage, reading OUTPUT_COORD / OUTPUT_EXTENT where the width decides the answer -- beside a
// comparison -- so a lane, or the reference oracle, that holds a coordinate or an extent in the row's narrow
// compute type instead of INT64 (the type native coordinate arithmetic runs in) answers differently from the value
// the case's closed form gives. A store alone cannot tell the two apart: truncation commutes with it.
//   SELECT_LT_COORD  select(outputCoord(0) < K, x, 0)
//   ADD_COORD_LT     select(outputCoord(0) + x < K, 1, 0)   (the sum, not the coordinate, meets the comparison)
//   EXTENT_GT        select(outputExtent(0) > K, x, 0)
// K is coordinateWidthThreshold(storage), the extent coordinateWidthExtent(storage): both representable where they
// must be (K in the storage type, the extent only in INT64), so the narrow coordinate wraps below K.
enum class CoordinateWidthCase : uint8_t { SELECT_LT_COORD = 0, ADD_COORD_LT, EXTENT_GT };

// The case's name as the WIDTH probe family spells it ("select_lt_coord", "add_coord_lt", "extent_gt").
const char* coordinateWidthCaseName(CoordinateWidthCase c);

// The case `name` spells; false for any other text. Never throws.
bool coordinateWidthCaseOf(const std::string& name, CoordinateWidthCase& out);

// Whether `storage` carries the coordinate-width rows: INT8, UINT8, INT16, UINT16, INT32 or UINT32. Never throws.
bool coordinateWidthStorage(DataType storage);

// Whether a probe-sized sample of `storage` exceeds its value range, so a narrow coordinate changes the row's VALUES:
// the 8- and 16-bit storages. A 32-bit coordinate wraps only past 2^31 / 2^32 elements, which no test allocates; its
// rows run at a small extent and are decided by the typed plan (the plan holds every coordinate and extent at INT64)
// and by the walk's held-type cross-check of each lane's emitted value, neither of which depends on the extent.
bool coordinateWidthWraps(DataType storage);

// (sample extent, K): INT8 and UINT8 (300, 100), INT16 (40000, 1000), UINT16 (70000, 5000) -- the extent exceeds the
// storage's largest value and its own wrapped value is not above K, so every case differs -- and INT32 / UINT32
// (300, 100), which do not wrap (coordinateWidthWraps). 0 for a storage coordinateWidthStorage rejects.
int64_t coordinateWidthThreshold(DataType storage);
int64_t coordinateWidthExtent(DataType storage);

// The row for (c, storage), built once and cached for the process lifetime with a synthetic descriptorHash, like
// transientPrimitiveRow. Throws (THROW_EXCEPTION) for a storage coordinateWidthStorage rejects.
const KernelSpec* transientCoordinateWidthRow(CoordinateWidthCase c, DataType storage);

// Derived-position rows, the witnesses of the central derived-position bound (KernelExprEmitter.h's
// ExprLaneTable::positionsOnNarrowCarrier): ONE INTEGRAL INT32 program,
//   select(outputCoord(0) + C >= C + 25, x, 0)      C = kDerivedPositionOffset = 2^31 - 100
// at two sample extents. Native holds the sum at INT64, so the closed form is x where coord >= 25, else 0.
//   FITS     extent 50: the largest sum, 2^31 - 51, fits a 32-bit carrier -- every lane admits and answers it.
//   EXCEEDS  extent 200: sums reach 2^31 + 99, which a 32-bit carrier wraps negative. A lane on a narrow position
//            carrier declines at admission (the slot routes, and no artifact of it is built); every other lane
//            answers the closed form.
// The program is the same at both extents: the bound is an admission bound of each plan's own shapes (ADR-0194
// section 4), never part of the program's text or identity.
enum class DerivedPositionCase : uint8_t { FITS = 0, EXCEEDS };
inline constexpr int64_t kDerivedPositionOffset = 2147483548;  // 2^31 - 100
inline constexpr int64_t kDerivedPositionThreshold = kDerivedPositionOffset + 25;

// The case's name as the DERIVED probe family spells it ("fits", "exceeds").
const char* derivedPositionCaseName(DerivedPositionCase c);

// The case `name` spells; false for any other text. Never throws.
bool derivedPositionCaseOf(const std::string& name, DerivedPositionCase& out);

// The case's rank-1 sample extent: 50 (FITS) or 200 (EXCEEDS).
int64_t derivedPositionExtent(DerivedPositionCase c);

// The row for `c`, built once and cached for the process lifetime with a synthetic descriptorHash, like
// transientCoordinateWidthRow.
const KernelSpec* transientDerivedPositionRow(DerivedPositionCase c);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TRANSIENTELEMENTWISEROW_H
