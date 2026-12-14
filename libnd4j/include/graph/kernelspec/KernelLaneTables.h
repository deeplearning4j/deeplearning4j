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

#ifndef LIBND4J_KERNELSPEC_KERNEL_LANE_TABLES_H
#define LIBND4J_KERNELSPEC_KERNEL_LANE_TABLES_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LaneKind.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/TranscendentalUlpBounds.h>
#include <graph/kernelspec/VendorEdgeFacts.h>
#include <execution/ThreadsHelper.h>
#include <system/common.h>
#include <system/env_functions.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// The lane-table vocabulary of the central kernel templates (KernelTemplates.h): the tensor tokens
// (TensorOp), a lane's TensorLaneTable and LaneTableTraits, KernelLane, the staged program's
// KernelStage / KernelStages and the stage planners (reduceStagesOf, normStagesOf, ...), the native
// fold orders, and the program presentation they read. Planners, registries and reports read this
// header; only a TU or header that instantiates the admission / emission templates includes
// KernelTemplates.h, so an edit to a template body recompiles the lanes alone.

namespace sd {
namespace kernelspec {

// Whether a REDUCE MAX/MIN/ARGMAX/ARGMIN monoid's NaN-to-identity masking idiom
// applies to a reduction over a dtype that reports IEEE-754 real (`isRealDtype`:
// HALF/BFLOAT16/FLOAT32/DOUBLE, or a lane's own equivalent check). NaN exists
// only for a real dtype; every integer or BOOL dtype has none to mask, and
// masking anyway -- building a float +-infinity identity and Select/where-ing
// it against an integer or BOOL array -- silently promotes the whole reduction
// to a floating type under a lane's own type-promotion rule: an otherwise-exact
// integer MAX/MIN/ARGMAX/ARGMIN becomes a lossy float one, wrong for any integer
// value the float identity's mantissa cannot represent exactly (e.g. an int64
// argmax over values above 2^24 -- float32's exact-integer boundary). Every
// lane computing REDUCE's MAX/MIN/ARGMAX/ARGMIN monoid must call this once, per
// reduction, and skip its own NaN-mask/identity/first-non-NaN-fallback
// construction entirely when it returns false -- never re-derive "does this
// dtype have NaN" locally per branch. That per-branch re-derivation is exactly
// how this was found broken in MlxKernelExprLane.cpp: the lane's MAX/MIN branch already had this guard
// (`isFloatingCompute`), correctly skipping the mask for an integer/BOOL
// `mapped`, but its ARGMAX/ARGMIN branch was a second, independently written
// construction that masked unconditionally, with no such guard -- the same
// reduceKept function, two inconsistent answers to the identical question.
// OpenVinoKernelExprLane.cpp's own ARGMAX/ARGMIN branch already asked the
// right question (`flat.get_element_type().is_real()`) independently; this
// function is the one place that answer now lives, so a future lane (or a
// future branch of an existing one) has one call to make, not a per-branch
// dtype check to remember and get right every time.
inline bool reduceMonoidNanMaskApplies(bool isRealDtype) { return isRealDtype; }

// The tensor tokens. Values are tensors in a lane's compute type unless a token
// says otherwise; shapes are C-order.
//   WIDEN     operands[0] in storage `type` -> the compute type.
//   NARROW    operands[0] in the compute type (or a position) -> storage
//             `type`, rounded once. With `from` set, operands[0] is a READ
//             value in storage `from`, converted as static_cast<type> does:
//             also rounded once (the OUTPUT compute rule's input conversion).
//             The result holds `type` itself on every lane: a 16-bit float is
//             an f16 / bf16 value, never its promotion into the compute type;
//             WIDEN is the one conversion back.
//   FILL      `constant` in the compute type, of `shape`.
//   BROADCAST operands[0] numpy-broadcast to `shape` (the identity when it has
//             that shape).
//   RESHAPE   operands[0]'s elements in C order, laid out in `shape`.
//   HALVES    operands[0], of `shape`, split along axes[0] into its lower and
//             upper halves: two values.
//   BELOW     a boolean of `shape`: the position along the last axis < the
//             point a (below), which may be negative or past the axis.
//   SELECT    operands[0] (boolean) ? operands[1] : operands[2]. Both hold one
//             form, which the result keeps: `type` where the caller states it
//             (Emitter::select's `held`: a narrowed 16-bit float, an index
//             read's TAKE values in their storage), else the form they share
//             (the compute type). The program builds its arms in that form;
//             an arm in another is a defect of the program that built it, not
//             something the lane's SELECT converts.
//   REDUCE    operands[0] reduced by `monoid` over `axes`, those axes kept as
//             size 1 (ReduceMonoid: a nanFirst MAX / MIN pass keeps the FIRST NaN
//             with its exact bits, ADR-0182, any other MAX / MIN pass skips NaN,
//             an index monoid gives the first extreme position, the first NaN's
//             when there is one).
// A lane that reads a reduction's data operand chunk by chunk instead of
// presenting it whole (a reduced axis longer than a tensor it holds) streams
// it. W is the last extent of `shape`; the point a is
// bound + Σ scales[i] · operands[i], the operands LOOP rounds (none: a = bound).
//   CHUNK     the data operand's storage elements at positions a .. a + W - 1
//             of the reduced axis, of `shape` (the leading axes are the lane's
//             slices); a position past the axis holds any value. With `read`
//             set (ChunkRead) the stream is a MAP input, not a reduction's own
//             operand: position p of slice r is the element a READ over
//             read.space at read.scales, in read.order, takes at C-order index
//             r · read.slice + p.
//   POSITIONS the positions a + j along the last axis of `shape`, in the
//             lane's position type.
//   LOOP      `bound` rounds of `body` over the carried `operands`, round i
//             given i: the values carried out of the last round. A body may
//             loop again, its rounds next to the enclosing ones.
//   PRECEDES  a boolean of the operands' shape: operands[0] < operands[1],
//             both positions, compared signed in the lane's position type.
//             An index fold's tie-break; which pair it keeps is ReduceContract.h's
//             composition (indexBeatsOf / indexTiesOf / indexPickOf), not the lane's.
//   CONTRACT  operands[0] (the left operand, already through a MatmulProgram's
//             leftPrologue when it has one) contracted against operands[1]
//             (a right/weight operand) over their shared K axis, in the
//             lane's compute type: a plain GEMM accumulator, presented in
//             `shape`. axes = {left K, right K}, each counted from the
//             operand's end: the left's is always -1 ([..., M, K]); the
//             right's is -2 for the canonical [..., K, N] or -1 for a K-last
//             [..., N, K] tile (a streamed round's). `type` is the right
//             operand's storage type, UNKNOWN when it has none: a lane whose
//             contraction primitive forms its products in a narrower format
//             than the compute type (Triton's tt.dot over 16-bit operands, f32
//             accumulator) forms them in that storage, which holds the right
//             operand exactly. A lane that contracts with its own primitive
//             EMITs this token; one that must build the association from
//             LOOP/CHUNK (a SIMT lane with no tensor-core primitive) EXPANDs it
//             in the SERIAL_FMA order a ContractOrder gives, the same way an
//             expanded REDUCE takes its ReduceOrder.
//   READ      bound input `stream` over `shape`, in its storage `type`: the
//             element at coordinate c is the input's element at position
//             Σ_d c_d · scales[d] of its elements taken in `order` ('c' row-
//             major, 'f' column-major, over its logical shape). A zero scale
//             broadcasts its axis; the other scales are the dense strides, in
//             `order`, of kept -- `shape` with every zero-scale axis 1 -- so
//             the positions read are the input's first Π kept, laid out in
//             kept (readKept). A lane holding whole values reads them reshaped
//             in `order` to kept; one presenting positions (a tile, an
//             invocation, a loop index) loads each position's element through
//             the input's own layout.
// An index read (ADR-0128, MapTemplates.h) addresses its inputs through
// positions it computes, in the lane's compute type, which is then integral:
//   OFFSET    the position bound + Σ_d c_d · scales[d] at each coordinate c of
//             `shape`. A lane presenting positions computes it as it computes
//             READ's position; one holding whole values builds it from its own
//             iota.
//   TAKE      bound input `stream`'s element at the position operands[0] of
//             its elements taken in C order over its logical shape, in its
//             storage `type`, over `shape`. The position is always in range
//             (the program computing it clamps it first). A lane presenting
//             positions loads that element through the input's own layout; one
//             holding whole values gathers from the input flattened in C order.
// A lane whose elementwise statements broadcast numpy-style may present a READ,
// FILL or OFFSET value unbroadcast (in readKept(shape, scales), or as one
// element): a map broadcasts its root to its shape.
// A program whose structure is decided at run time (a row parameter gating a
// stage, TokenPrograms.h) branches:
//   WHEN      `body` over the carried operands[1 ..] where operands[0] -- a
//             boolean of shape [1], the same in every lane of the program --
//             holds; otherwise the carried values unchanged. The values
//             carried out keep the carried ones' count and types. The body
//             may run every other token, folds included.
// The structural primitives a lane holding whole values builds READ, OFFSET
// and BELOW from when it EXPANDs them (the template's expandRead /
// Emitter::offset / Emitter::below), exactly as an expanded REDUCE is built
// from HALVES / SELECT / BELOW. A lane presenting positions rejects them.
//   PERMUTE   operands[0] -- or, with no operands, bound input `stream` whole,
//             in its logical shape and storage `type` -- with output axis d its
//             axis axes[d]; with `axes` empty, its axes reversed when `order` is
//             'f' and unchanged when 'c' (the identity: the value itself).
//   PREFIX    operands[0]'s elements in C order, the first `bound` of them, of
//             shape [bound]; every one of them (a flatten) when `bound` < 0.
//             A lane whose PREFIX reads a strict prefix only as a box of its
//             operand (prefixBoxAxis: the first slabs of one axis, every later
//             axis whole) declares boxPrefixOnly(), and admission declines a
//             READ of any other strict prefix on it.
//   IOTA      the positions 0 .. n - 1, n = shape[axes[0]], along axis axes[0]
//             of `shape` (every other extent of `shape` 1), in the lane's
//             compute type. Exact only while the compute type holds n - 1
//             exactly (positionSpanRejection).
// The one primitive a lane holding whole values needs to present a reduced axis
// at the width an expanded REDUCE folds (kernel_templates::admitGeometry):
//   PAD       operands[0] extended along its last axis with `constant` (in the
//             compute type) up to the last extent of `shape`, every other
//             extent equal: positions of the operand keep their place, the rest
//             hold the constant. The positions it adds are masked to the pass
//             identity by the fold (SELECT / BELOW), so the constant is never
//             observed. Optional: a lane that assigns no PAD statement is sealed
//             with PAD rejected (TensorLaneTable::seal), and an expanded REDUCE
//             over an extent that is not a power of two declines on it.
// The halving tree HALVES builds level by level, as one loop over its levels:
//   HALVING_LOOP  the k `operands`, each of `shape` (last extent n, a power of
//             two >= 2), folded along the last axis by the binary tree HALVES
//             states: at each of the log2(n) levels, of span m, `body` takes
//             the lower half's positions [0, m/2) of every operand followed by
//             the upper half's [m/2, m) of every operand (2k values) and
//             returns the next level's k values. The body is stated over
//             `shape` itself: positions at or past m/2 hold values no later
//             level reads, so every level runs at the one fixed shape a loop
//             carries. The result is the k values kept over the last axis as
//             size 1 at position 0, exactly the values the unrolled HALVES
//             levels give, in the same association. Optional: a lane that
//             assigns no statement is sealed with it rejected
//             (TensorLaneTable::seal), and the template unrolls the levels
//             through HALVES (kernel_templates::foldTrees).
enum class TensorOp : uint8_t {
  WIDEN = 0,
  NARROW,
  FILL,
  BROADCAST,
  RESHAPE,
  HALVES,
  BELOW,
  SELECT,
  REDUCE,
  CHUNK,
  POSITIONS,
  LOOP,
  PRECEDES,
  CONTRACT,
  READ,
  OFFSET,
  TAKE,
  // Appended: the published ordinals above stay stable.
  WHEN,
  PERMUTE,
  PREFIX,
  IOTA,
  PAD,
  // U26 unit 2 (ADR-0184's addendum): the four whole-space norm
  // primitives. Optional tokens (TensorLaneTable::seal auto-rejects an
  // UNASSIGNED one): until a whole-space lane states one, its coverage cell
  // for the norm families' rows is the typed decline, never a silent native
  // supply.
  WINDOW,         // a clipped, zero-filled shift/window of a presented value along the normalized axis (INPUT_SHIFTED wraps modulo the extent)
  TREE_FOLD,      // a fold of a presented value through a declared {lanes, group} tree (the row-statistics NORM's per-row fold)
  GATHER_ROW,     // a gather of a presented value at a per-row data-dependent position (the hard-label term's gathered row term)
  CLASS_POSITION, // the class position of a presented element as a value (the gradient's hard-label target)
  // Optional (TensorLaneTable::seal auto-rejects an UNASSIGNED one): a fold's
  // halving-tree levels as one loop at a fixed width, so the merge is emitted
  // once instead of once per level.
  HALVING_LOOP
};

inline constexpr int kTensorOpCount = static_cast<int>(TensorOp::HALVING_LOOP) + 1;

// Whether a token, presented whole, may be EXPANDed from the structural
// primitives above (TensorLaneTable::expand): READ / OFFSET / BELOW, and the
// three whole-space row-statistics norm tokens TREE_FOLD / GATHER_ROW /
// CLASS_POSITION (U26 unit 2), whose central compositions
// (kernel_templates::treeFoldOf / gatherRowOf / classPositionOf) a lane with
// no statement of its own runs over the tokens it emits.
inline constexpr bool tensorOpExpandsStructurally(TensorOp op) {
  return op == TensorOp::READ || op == TensorOp::OFFSET || op == TensorOp::BELOW || op == TensorOp::TREE_FOLD ||
         op == TensorOp::GATHER_ROW || op == TensorOp::CLASS_POSITION;
}

// Empty when every integer in [low, high] is held exactly by `type` (a
// position, an offset or an iota computed in it), otherwise why not. The one
// "position type fits the span" rule every lane's position-building
// expansion admits through; no lane carries its own span check.
inline std::string positionSpanRejection(DataType type, LongType low, LongType high) {
  LongType lowest = 0, highest = 0;
  switch (type) {
    case DataType::INT8: lowest = -128; highest = 127; break;
    case DataType::UINT8: lowest = 0; highest = 255; break;
    case DataType::INT16: lowest = -32768; highest = 32767; break;
    case DataType::UINT16: lowest = 0; highest = 65535; break;
    case DataType::INT32: lowest = -2147483648LL; highest = 2147483647LL; break;
    case DataType::UINT32: lowest = 0; highest = 4294967295LL; break;
    case DataType::INT64:
    case DataType::UINT64:
      lowest = std::numeric_limits<LongType>::min(); highest = std::numeric_limits<LongType>::max(); break;
    // A float holds every integer up to 2^(mantissa bits + 1) exactly.
    case DataType::HALF: lowest = -2048; highest = 2048; break;
    case DataType::BFLOAT16: lowest = -256; highest = 256; break;
    case DataType::FLOAT32: lowest = -16777216LL; highest = 16777216LL; break;
    case DataType::DOUBLE: lowest = -9007199254740992LL; highest = 9007199254740992LL; break;
    default:
      return std::string("no position is computed in ") + elementTypeInfo(type).name;
  }
  if (type == DataType::UINT64 && low < 0)
    return "the positions [" + std::to_string(low) + ", " + std::to_string(high) + "] do not fit in UINT64";
  if (low < lowest || high > highest)
    return "the positions [" + std::to_string(low) + ", " + std::to_string(high) + "] do not fit exactly in " +
           elementTypeInfo(type).name;
  return "";
}

// One inclusive range of integers a position-building expansion holds.
using PositionSpan = std::pair<LongType, LongType>;

// The scales of an OFFSET that enumerates `shape` in C order (its flat
// position): every producer that addresses a whole space by its own linear
// position takes them from here, so admission and emission scale alike.
inline std::vector<LongType> denseOffsetScales(const std::vector<LongType>& shape) {
  std::vector<LongType> scales(shape.size(), 1);
  for (int a = static_cast<int>(scales.size()) - 2; a >= 0; --a)
    scales[static_cast<size_t>(a)] =
        scales[static_cast<size_t>(a + 1)] * std::max<LongType>(1, shape[static_cast<size_t>(a + 1)]);
  return scales;
}

// Every value an expanded OFFSET computes in its position type, in the order
// Emitter::offset / affineOffsetGraph build it: each varying axis's IOTA
// [0, reach], its scale constant and scaled term, each running sum, the bound
// constant and the position itself (a FILL of the bound when no axis varies).
// An exact final position does not make a running sum exact, so each one is
// a span of its own. False on INT64 overflow.
inline bool offsetComputedSpans(const std::vector<LongType>& shape, const std::vector<LongType>& scales,
                                LongType bound, std::vector<PositionSpan>& spans) {
  spans.clear();
  constexpr LongType kMin = std::numeric_limits<LongType>::min();
  constexpr LongType kMax = std::numeric_limits<LongType>::max();
  const auto add = [&](LongType& low, LongType& high, LongType delta) {
    if (delta < 0 ? low < kMin - delta : high > kMax - delta) return false;
    (delta < 0 ? low : high) += delta;
    return true;
  };
  bool any = false;
  LongType low = 0, high = 0;
  for (size_t d = 0; d < shape.size() && d < scales.size(); ++d) {
    if (shape[d] <= 1 || scales[d] == 0) continue;
    const LongType reach = shape[d] - 1;
    if (scales[d] == kMin || std::abs(scales[d]) > kMax / reach) return false;
    const LongType delta = reach * scales[d];
    spans.push_back({0, reach});
    if (scales[d] != 1) {
      spans.push_back({scales[d], scales[d]});
      spans.push_back({std::min<LongType>(0, delta), std::max<LongType>(0, delta)});
    }
    if (!any) {
      low = std::min<LongType>(0, delta);
      high = std::max<LongType>(0, delta);
      any = true;
      continue;
    }
    if (!add(low, high, delta)) return false;
    spans.push_back({low, high});
  }
  spans.push_back({bound, bound});
  if (!any || bound == 0) return true;
  // The bound shifts the whole running span.
  if (bound < 0 ? low < kMin - bound : high > kMax - bound) return false;
  low += bound;
  high += bound;
  spans.push_back({low, high});
  return true;
}

// Every value an expanded BELOW over `shape` computes in its position type
// (Emitter::below): the last axis' IOTA [0, width - 1] and the clamped point
// [0, width] it is compared against.
inline std::vector<PositionSpan> belowComputedSpans(const std::vector<LongType>& shape) {
  const LongType width = shape.empty() ? 1 : shape.back();
  return {{0, std::max<LongType>(0, width - 1)}, {0, std::max<LongType>(0, width)}};
}

// How a CHUNK reads a stream that is a MAP input rather than a reduction's
// own operand (MapTemplates.h's folds): over `space`, the fold's index space
// with the axes it keeps first and the axes it sums last, so slice r's `slice`
// positions are the C-order indices r · slice .. (r + 1) · slice - 1 of it;
// `scales` and `order` are the input's READ over that space. An empty space
// reads the stream through its own reduction addressing.
struct ChunkRead {
  std::vector<LongType> space;
  std::vector<LongType> scales;
  char order = 'c';
  LongType slice = 0;
  bool present() const { return !space.empty(); }
};

inline const char* tensorOpName(TensorOp op) {
  switch (op) {
    case TensorOp::WIDEN: return "WIDEN";
    case TensorOp::NARROW: return "NARROW";
    case TensorOp::FILL: return "FILL";
    case TensorOp::BROADCAST: return "BROADCAST";
    case TensorOp::RESHAPE: return "RESHAPE";
    case TensorOp::HALVES: return "HALVES";
    case TensorOp::BELOW: return "BELOW";
    case TensorOp::SELECT: return "SELECT";
    case TensorOp::REDUCE: return "REDUCE";
    case TensorOp::CHUNK: return "CHUNK";
    case TensorOp::POSITIONS: return "POSITIONS";
    case TensorOp::LOOP: return "LOOP";
    case TensorOp::PRECEDES: return "PRECEDES";
    case TensorOp::CONTRACT: return "CONTRACT";
    case TensorOp::READ: return "READ";
    case TensorOp::OFFSET: return "OFFSET";
    case TensorOp::TAKE: return "TAKE";
    case TensorOp::WHEN: return "WHEN";
    case TensorOp::PERMUTE: return "PERMUTE";
    case TensorOp::PREFIX: return "PREFIX";
    case TensorOp::IOTA: return "IOTA";
    case TensorOp::PAD: return "PAD";
    case TensorOp::WINDOW: return "WINDOW";
    case TensorOp::TREE_FOLD: return "TREE_FOLD";
    case TensorOp::GATHER_ROW: return "GATHER_ROW";
    case TensorOp::CLASS_POSITION: return "CLASS_POSITION";
    case TensorOp::HALVING_LOOP: return "HALVING_LOOP";
  }
  return "UNKNOWN";
}

// The one TensorOp a body-less CAST row's lowering applies to go from
// `srcType` to `dstType`: IDENTITY when they are the same storage type,
// otherwise NARROW. WIDEN never qualifies here -- every lane's WIDEN
// promotes an elementwise expression's own operand up to the lane's shared
// *compute* type, not to an arbitrary cast destination (see
// CpuKernelExprLane::kexprWiden, OpenVinoKernelExprLane::tokenWiden); NARROW
// is the general one, already converting its operand (TensorTokenArgs::from)
// to an arbitrary target (TensorTokenArgs::type) in either direction, which
// is the entire "program" a pure storage cast needs. A CAST row's category
// is deliberately body-less (KernelSpec.cpp): it has no ExprGraph scalar
// math to express, only this one tensor-level token. ADR-0141: the
// single place every lane derives a cast from, instead of a per-backend
// opName-gated hand arm. Defined in kernelspec/impl/KernelSpec.cpp.
enum class CastStep : uint8_t { IDENTITY, NARROW };
struct CastProgram {
  CastStep step = CastStep::IDENTITY;
  DataType from = DataType::UNKNOWN;
  DataType to = DataType::UNKNOWN;
};
CastProgram castProgram(DataType srcType, DataType dstType);

// A CONTRACT boundary is a tuple, not the Cartesian product of a dtype list.
// These are properties of the primitive only; the separately rounded outer
// program prologue/epilogue must never be fused into a vendor contraction.
enum class ContractRounding : uint8_t { COMPUTE_EACH_STEP = 0, NATIVE_DOT, SEPARATE_MUL_ADD };
enum class ContractNarrowing : uint8_t { NONE = 0, STORAGE_ROUND };
// How the primitive reads its operands before the dot, ordered from exact to
// coarsest. EXACT: each operand at its own storage precision (a 16-bit
// storage held widened is read exactly). TF32: an F32 operand is read rounded
// to TF32 by the matrix unit (HALF/BF16 operands are exact in TF32).
// RIGHT_STORAGE: the left operand is rounded to the right operand's 16-bit
// storage so one native 16-bit dot takes both tiles (the matrix unit's
// 16-bit-weight GEMM). A rounded reading is a distinct tuple, never a silent
// one: a lane registers it only for tuples whose statement rounds that way,
// and a request carries it only where its row permits that rounding
// (dispatchContractSignature). A more exact tuple always satisfies a request
// that permits a coarser reading (contractSatisfies), never the reverse.
enum class ContractInputPrecision : uint8_t { EXACT = 0, TF32, RIGHT_STORAGE };
// ROW_UNIFORM may contain row collectives. PER_LANE is a masked side-effect
// region, never a scalar broadcast or leader-only region. A lane must declare
// and implement the scope explicitly, including tail masks.
enum class PredicateScope : uint8_t { ROW_UNIFORM = 0, PER_LANE };
// The operand geometry a lane's CONTRACT EMIT statement takes. TILES: rank-2
// [M,K]x[K,N] tiles composing an [M,N] result (Triton's tt.dot, every
// whole-space lane's GEMM). POSITION_VECTORS: one output position's own two
// K-vectors, an inner product per invocation (Vulkan's spirv.Dot). A program
// that contracts per output position (a per-element MATMUL, a carried einsum
// part, an attention-backward step) streams POSITION_VECTORS operands, so a
// TILES lane EXPANDs it (contractTile 1) instead of emitting a tile product
// over a position block it cannot shape as a matrix. ROW_LANES: one output
// position's K-vectors spread over a ROW stage's cooperating invocations (one
// element each, a stage with side folds such as rms_norm_linear's sum of
// squares). No lane's CONTRACT statement takes that geometry, so every lane
// EXPANDs it; a POSITION_VECTORS statement would dot each invocation's lone
// element and drop the rest of K.
enum class ContractGeometry : uint8_t { TILES = 0, POSITION_VECTORS, ROW_LANES };
struct ContractSignature {
  DataType left = DataType::UNKNOWN, right = DataType::UNKNOWN;
  QuantFormat leftQuant = QuantFormat::NONE, rightQuant = QuantFormat::NONE;
  DataType compute = DataType::UNKNOWN, accumulator = DataType::UNKNOWN, result = DataType::UNKNOWN;
  QuantFormat resultQuant = QuantFormat::NONE;
  MatmulProgramKind association = MatmulProgramKind::TILED_DOT;
  ContractRounding rounding = ContractRounding::NATIVE_DOT;
  ContractNarrowing narrowing = ContractNarrowing::NONE;
  ContractInputPrecision inputPrecision = ContractInputPrecision::EXACT;
  bool fusedMultiplyAdd = true;
  bool operator==(const ContractSignature& b) const {
    return left == b.left && right == b.right && leftQuant == b.leftQuant && rightQuant == b.rightQuant &&
        compute == b.compute && accumulator == b.accumulator && result == b.result && resultQuant == b.resultQuant &&
        association == b.association && rounding == b.rounding && narrowing == b.narrowing &&
        inputPrecision == b.inputPrecision && fusedMultiplyAdd == b.fusedMultiplyAdd;
  }
};

// Whether a lane's (or API mapping's) registered tuple `offered` implements a
// request: the same tuple, or the same tuple read more exactly than the
// request permits (ContractInputPrecision's order). A coarser reading than
// the request permits never matches.
inline bool contractSatisfies(const ContractSignature& offered, const ContractSignature& requested) {
  if (static_cast<int>(offered.inputPrecision) > static_cast<int>(requested.inputPrecision)) return false;
  ContractSignature same = offered;
  same.inputPrecision = requested.inputPrecision;
  return same == requested;
}

// ADR-0159 §3w: whether `offered` serves `requested` through the exact-widening boundary adapter -- a
// matching rule beside contractSatisfies, never a relaxation of it. The request's operands convert exactly
// (conversionIsExact) into the offered operands, at least one of them actually widening; nothing is
// quantized; compute, accumulator, association, rounding and fused multiply-add are the request's own, so
// the K-contraction is the one the request states (the shared vendor-vs-own contraction classification and
// MatmulContractionBound apply unchanged); the vendor stores its accumulator unrounded (offered result ==
// accumulator, no narrowing) and the adapter narrows ONCE into the requested result -- STORAGE_ROUND when
// that result is narrower than the accumulator. Keyed only on the tuples a vendor offers, never on an ISA.
inline bool contractServedByExactWidening(const ContractSignature& offered, const ContractSignature& requested) {
  if (offered.leftQuant != QuantFormat::NONE || offered.rightQuant != QuantFormat::NONE ||
      offered.resultQuant != QuantFormat::NONE || requested.leftQuant != QuantFormat::NONE ||
      requested.rightQuant != QuantFormat::NONE || requested.resultQuant != QuantFormat::NONE)
    return false;
  if (requested.left == offered.left && requested.right == offered.right) return false;
  // An operand converts exactly, or it is an integer/BOOL operand native itself reads as static_cast<compute>
  // and the offered operand is that compute type: every native contraction load is that cast (MmulHelper's
  // static_cast<AccT> with AccT the tuple's compute, xw_plus_b's NDArray::cast, CUDA's castForMixedGemm --
  // all sd_cast), and the central staging is the same sd_cast, so the vendor reads native's own values.
  const auto served = [&](DataType from, DataType to) {
    if (from == to || conversionIsExact(from, to)) return true;
    const ElementTypeInfo& source = elementTypeInfo(from);
    return (source.isInteger() || source.isBool()) && elementTypeInfo(requested.compute).isFloat() &&
           to == requested.compute;
  };
  if (!served(requested.left, offered.left) || !served(requested.right, offered.right)) return false;
  if (offered.compute != requested.compute || offered.accumulator != requested.accumulator ||
      offered.association != requested.association || offered.rounding != requested.rounding ||
      offered.fusedMultiplyAdd != requested.fusedMultiplyAdd)
    return false;
  if (offered.result != offered.accumulator || offered.narrowing != ContractNarrowing::NONE) return false;
  if (requested.result != requested.accumulator && requested.narrowing != ContractNarrowing::STORAGE_ROUND)
    return false;
  return static_cast<int>(offered.inputPrecision) <= static_cast<int>(requested.inputPrecision);
}

inline std::string contractSignatureDefect(const ContractSignature& signature) {
  if (signature.left == DataType::UNKNOWN || signature.right == DataType::UNKNOWN ||
      signature.compute == DataType::UNKNOWN || signature.accumulator == DataType::UNKNOWN || signature.result == DataType::UNKNOWN)
    return "CONTRACT tuple must state every boundary and arithmetic dtype";
  if (signature.narrowing == ContractNarrowing::NONE && signature.result != signature.accumulator)
    return "CONTRACT tuple changes accumulator storage without an explicit narrowing contract";
  if (signature.rounding == ContractRounding::SEPARATE_MUL_ADD && signature.fusedMultiplyAdd)
    return "CONTRACT tuple requests both separate multiply/add rounding and fused multiply-add";
  if (signature.association == MatmulProgramKind::SERIAL_FMA &&
      (!signature.fusedMultiplyAdd || signature.rounding != ContractRounding::COMPUTE_EACH_STEP))
    return "SERIAL_FMA tuple requires an explicitly fused K recurrence rounded in compute at each step";
  if (signature.inputPrecision != ContractInputPrecision::EXACT &&
      (signature.leftQuant != QuantFormat::NONE || signature.rightQuant != QuantFormat::NONE))
    return "CONTRACT tuple rounds a quantized operand's reading";
  if (signature.inputPrecision == ContractInputPrecision::TF32 &&
      signature.left != DataType::FLOAT32 && signature.right != DataType::FLOAT32)
    return "CONTRACT tuple declares a TF32 reading of operands that hold no FLOAT32";
  if (signature.inputPrecision == ContractInputPrecision::RIGHT_STORAGE &&
      ((signature.right != DataType::HALF && signature.right != DataType::BFLOAT16) || signature.left == signature.right))
    return "CONTRACT tuple rounds the left operand to a right storage that is not a different 16-bit float";
  return "";
}

// The one dense contraction tuple every registered CONTRACT translator
// implements: unquantized `left`/`right` storages multiplied and summed in
// TILED_DOT association with the primitive's own (NATIVE_DOT, fused) dot
// rounding into `accumulator`, which is also the compute type and the
// returned result -- no narrowing inside the primitive. Vendor GEMM APIs
// (oneDNN matmul, OpenVINO MatMul, ACL NEGEMM, NNAPI BATCH_MATMUL, MLX
// matmul) and the generic compiled CONTRACT tokens (Triton tt.dot,
// Vulkan/CPU-MLIR tile dots, StableHLO dot_general over the operands the
// shared template widened) register their tuples through this one builder
// instead of re-spelling the tuple per backend. It is table data, never a
// wildcard: admission still matches each actual tuple exactly.
inline ContractSignature denseContractSignature(DataType left, DataType right, DataType accumulator) {
  ContractSignature signature;
  signature.left = left;
  signature.right = right;
  signature.compute = signature.accumulator = signature.result = accumulator;
  return signature;
}

// Every denseContractSignature over `lefts` x `rights` x `accumulators`: the
// exact tuple set of a translator whose dot reads each operand in any of the
// listed storages and accumulates in any listed accumulator. A lane lists
// only combinations its statement actually implements.
inline std::vector<ContractSignature> denseContractSignatures(std::initializer_list<DataType> lefts,
                                                              std::initializer_list<DataType> rights,
                                                              std::initializer_list<DataType> accumulators) {
  std::vector<ContractSignature> signatures;
  signatures.reserve(lefts.size() * rights.size() * accumulators.size());
  for (DataType accumulator : accumulators)
    for (DataType left : lefts)
      for (DataType right : rights) signatures.push_back(denseContractSignature(left, right, accumulator));
  return signatures;
}

// The rounded readings (ContractInputPrecision) a dot statement takes over
// these storages, each a separate tuple beside the lane's exact ones: only
// the combinations a reading is defined for (TF32 where a FLOAT32 operand is
// held, RIGHT_STORAGE where the left differs from a 16-bit right storage).
// A lane lists only the readings its statement actually performs.
inline std::vector<ContractSignature> roundedContractSignatures(std::initializer_list<DataType> lefts,
                                                               std::initializer_list<DataType> rights,
                                                               std::initializer_list<DataType> accumulators,
                                                               std::initializer_list<ContractInputPrecision> readings) {
  std::vector<ContractSignature> signatures;
  for (DataType accumulator : accumulators)
    for (DataType left : lefts)
      for (DataType right : rights)
        for (ContractInputPrecision reading : readings) {
          if (reading == ContractInputPrecision::EXACT) continue;
          ContractSignature signature = denseContractSignature(left, right, accumulator);
          signature.inputPrecision = reading;
          if (contractSignatureDefect(signature).empty()) signatures.push_back(signature);
        }
  return signatures;
}

// The association an expanded REDUCE reproduces, as data. `lanes` partials
// each fold every lanes-th element of the reduced axis in index order from the
// pass's start (the partials past the axis keep the start); each run of
// `group` partials merges by a binary tree, every lower partial with its upper
// one; then one such tree merges the group results. Both are powers of two.
// A native CUDA block reduction is (blockDim.x, warp width 32): thread-local
// folds, the shuffle-down tree within each warp, then warp 0's tree over the
// warp totals.
//
// `blocks` > 1 spreads the slice across that many such blocks, S = blocks ·
// lanes partials (ReduceBlock.h): partial t of block b folds positions
// bB + t, bB + t + S, ..., each block merges its own partials as above, and the
// block results merge as one block's partials do (lanes-th results in order,
// then the tree) — the native reduction over every axis.
// `chunks` > 1 is a second, CPU-only grid shape, additive to `blocks` above and
// never combined with it (an order states one or the other): partial t of
// `chunks` folds the CONTIGUOUS range [from_t, to_t) of the slice that
// samediff::ThreadsHelper::threadRange(0, count, 1, t, chunks, from, to) gives
// -- the same uneven split (every partial but the last takes exactly
// count / chunks elements; the last absorbs the remainder) native CPU's
// threaded reduce_float/_same/_bool/_long.hpp ReduceFloatFunction-family
// execScalar uses, over samediff::Threads::parallel_for's actual resolved
// thread count. The partials merge in order, t = 0 .. chunks - 1, each lower
// result with the next upper one (LINEAR, not `group`'s binary tree): bit-exact
// against that native kernel's `for (e = 1; e < maxThreads; e++) intermediate[0]
// = merge(intermediate[0], intermediate[e])`. `lanes` is 1 wherever `chunks` is
// set (CPU's scalar lane folds one element per step within a chunk); `blocks`'
// strided grid and `chunks`' contiguous one answer different native kernels and
// must not be set together. The one lane (MLX) that cannot otherwise reproduce
// a non-sequential association declares kExpandsOrderedReduce and runs this
// file's own expandedPass/presentedChunkedPass instead of reading this order
// in its EMIT token.
struct ReduceOrder {
  int lanes = 0;
  int group = 0;
  int blocks = 1;
  LongType chunks = 0;
};

// ADR 0162: what one program holds while a stage's tokens are emitted. The
// dispatcher states it once per member stage (row_dispatch::emitMemberStage,
// programPresentation) and DispatchIO refines it for a positions sweep or a
// leader region; Emitter::apply resolves every token's TensorTokenArgs::
// perPosition from it. No lane decides how a declared shape maps onto what
// its program holds: a lane only materializes the answer.
//   WHOLE      each value is the whole declared tensor (graph lanes).
//   POSITIONS  the program presents `positions` positions, one value each.
//   ROW        the program folds one row across `lanes` cooperating
//              invocations; its values are the row's tiles.
//   TILE       the program presents a `tile` = [outer, inner] block of the
//              stage's `tiledSpace` (StageGeometry::tiled()), one value per
//              position like POSITIONS; a contraction over the tile's two
//              axes reads it as matrix tiles (contractGeometryOf).
// NONE is outside any stage (admission), where no token is emitted.
enum class ProgramHolds : uint8_t { NONE = 0, WHOLE, POSITIONS, ROW, TILE };
struct ProgramPresentation {
  ProgramHolds holds = ProgramHolds::NONE;
  // A POSITIONS or TILE program's stage position count (KernelStage::rows, or
  // a ROW stage's positions sweep extent).
  LongType positions = 0;
  // A ROW program's cooperating invocations (KernelStage::lanes).
  LongType lanes = 0;
  // Inside DispatchIO::leader: the region holds the row's one position.
  bool leaderRegion = false;
  // A TILE program's [outer, inner] tile and the space it tiles.
  std::vector<LongType> tile;
  std::vector<LongType> tiledSpace;
};

inline LongType presentedElementsOf(const std::vector<LongType>& shape) {
  LongType elements = 1;
  for (LongType extent : shape) elements *= extent;
  return elements;
}

// Whether a token of declared `shape` is held as one value per position the
// program presents, rather than as a tile of `shape`: a one-element token, a
// token with one element per presented position (the presented space, in any
// shape the template states it), and every token of a leader region.
inline bool heldPerPosition(const ProgramPresentation& presentation, const std::vector<LongType>& shape) {
  if (presentation.holds == ProgramHolds::NONE || presentation.holds == ProgramHolds::WHOLE) return false;
  if (presentation.leaderRegion) return true;
  const LongType elements = presentedElementsOf(shape);
  if (elements <= 1) return true;
  return (presentation.holds == ProgramHolds::POSITIONS || presentation.holds == ProgramHolds::TILE) &&
         elements == presentation.positions;
}

// Whether the program's presented-lane mask (the positions a POSITIONS, ROW or
// TILE program holds, past whose extent a lane holds none) bounds the accesses
// emitted under `presentation`. Where values are literal tensors (WHOLE: a
// graph lane, or a TILE program's contraction body) an access spans its own
// declared shape, never the presented lanes -- an [M, K] operand tile can share
// the [M, N] output tile's shape without being it -- so no access pairs with
// that mask; a lane's own predicate region is unaffected.
inline bool presentedLanesMaskAccesses(const ProgramPresentation& presentation) {
  return presentation.holds != ProgramHolds::WHOLE;
}

// What a TILE program holds inside its tile contraction: the matrix tiles it
// builds are literal tensors of their declared shapes, exactly what a WHOLE
// program holds. Any other presentation is unchanged.
inline ProgramPresentation tileBodyPresentation(const ProgramPresentation& enclosing) {
  if (enclosing.holds != ProgramHolds::TILE) return enclosing;
  ProgramPresentation body;
  body.holds = ProgramHolds::WHOLE;
  return body;
}

// Whether a BROADCAST to `shape` publishes the row's one value to each of a
// ROW program's cooperating invocations (a fold result every invocation reads
// before a divergent positions sweep). A lane whose program shares one value
// across the row needs no data movement for it; a lane of separate
// invocations exchanges it.
inline bool publishesRowValue(const ProgramPresentation& presentation, const std::vector<LongType>& shape) {
  return presentation.holds == ProgramHolds::ROW && !presentation.leaderRegion && presentation.lanes > 1 &&
         presentedElementsOf(shape) == presentation.lanes;
}

// The samples of `sample` (a sub-space of `space`: every axis its extent or
// 1) one program holds, and the space OFFSET decodes them over. A WHOLE
// program enumerates every element of `sample`; a TILE program holds its
// tile's coordinates along `tileAxis`, the tiled axis `sample` spans (read
// through the lane's LaneTileOffsets); a program presenting positions holds
// its own position's one sample, decoded over `space`.
struct PresentedSamples {
  std::vector<LongType> decodeSpace;
  LongType count = 1;
  // >= 0: the samples are the tile's coordinates along this tiled axis.
  int tileAxis = -1;
};
inline PresentedSamples presentedSamples(const ProgramPresentation& presentation, const std::vector<LongType>& space,
                                         const std::vector<LongType>& sample, int tileAxis) {
  PresentedSamples samples;
  if (presentation.holds == ProgramHolds::WHOLE) {
    samples.decodeSpace = sample;
    for (LongType extent : sample) samples.count *= extent;
  } else if (presentation.holds == ProgramHolds::TILE) {
    samples.tileAxis = tileAxis;
    samples.count = presentation.tile.at(static_cast<size_t>(tileAxis));
  } else {
    samples.decodeSpace = space;
  }
  return samples;
}

// The presentation the current thread's emission runs under (NONE outside
// any ProgramPresentationScope).
inline const ProgramPresentation*& activeProgramPresentationSlot() {
  static thread_local const ProgramPresentation* slot = nullptr;
  return slot;
}
inline const ProgramPresentation& activeProgramPresentation() {
  static const ProgramPresentation none;
  const ProgramPresentation* active = activeProgramPresentationSlot();
  return active != nullptr ? *active : none;
}

// Binds `presentation` for the scope's lifetime, restoring the previous one
// after (the AdmissionDeviceScope pattern).
class ProgramPresentationScope {
 public:
  explicit ProgramPresentationScope(ProgramPresentation presentation)
      : presentation_(std::move(presentation)), previous_(activeProgramPresentationSlot()) {
    activeProgramPresentationSlot() = &presentation_;
  }
  ~ProgramPresentationScope() { activeProgramPresentationSlot() = previous_; }
  ProgramPresentationScope(const ProgramPresentationScope&) = delete;
  ProgramPresentationScope& operator=(const ProgramPresentationScope&) = delete;

 private:
  ProgramPresentation presentation_;
  const ProgramPresentation* previous_;
};

template <typename Value>
struct TensorTokenArgs {
  // A LOOP round: the carried values and the round's chunk number, to the
  // values carried into the next round. A WHEN body: the carried values and
  // the condition, to the values carried out.
  using Body = std::function<std::vector<Value>(const std::vector<Value>&, const Value&)>;

  TensorOp op = TensorOp::WIDEN;
  std::vector<Value> operands;
  std::vector<LongType> shape;
  // `shape` is held one value per presented position (heldPerPosition under
  // the active ProgramPresentation, resolved by Emitter::apply), not as a
  // tile of `shape`. A lane materializes it; it never re-derives it.
  bool perPosition = false;
  // BROADCAST: publishes the row's one value to every cooperating invocation
  // of a ROW program (publishesRowValue, resolved by Emitter::apply).
  bool publish = false;
  std::vector<int> axes;
  double constant = 0.0;
  bool hasIntegerConstant = false;
  LongType integerConstant = 0;
  // FILL: `constant` resolved against the bound compute type (Emitter::apply,
  // resolveExprLiteral), the one form a lane materializes.
  ExprLiteral literal;
  const ExprLiteral& resolvedLiteral() const {
    if (!literal.present) THROW_EXCEPTION("kernelspec: FILL ran with no constant the template resolved");
    return literal;
  }
  // CHUNK and POSITIONS start at, and BELOW keeps the positions below,
  // bound + Σ scales[i] · operands[i], the operands LOOP rounds. LOOP runs
  // `bound` rounds. OFFSET's position is bound + Σ_d c_d · scales[d].
  // WINDOW reads bound = the window's elements before the position and
  // scales[0] = the elements after (the window [p - before, p + after]
  // clipped to the axis, zero-filled outside). TREE_FOLD reads scales =
  // {the tree's lanes, its group}. GATHER_ROW reads operands[1] as the
  // per-row data-dependent position and axes[0] as the indexed axis.
  // CLASS_POSITION reads axes[0] as the axis the element's class position is
  // presented along.
  LongType bound = 0;
  // LOOP only (ADR-0194): the run-time trip count, one Value of shape [1]
  // holding an integral count -- a word of the runtime shape table, or index
  // arithmetic over such words -- which the loop runs instead of `bound`.
  // Empty: the loop runs `bound` rounds. Kept apart from `bound`, which
  // CHUNK / BELOW / OFFSET position arithmetic also reads. Only a lane whose
  // table declares runtimeLoopRounds() lowers it; apply() refuses it on any
  // other lane, so no lane ever runs `bound` rounds in its place.
  std::vector<Value> rounds;
  std::vector<LongType> scales;
  DataType type = DataType::UNKNOWN;
  ReduceMonoid monoid = ReduceMonoid::SUM;
  // An EMIT-mode REDUCE's own dispatcher-resolved association (Emitter::reduce
  // below), additive and default-identity {1,1,1,0} for every other token: an
  // EMIT lane that folds a reduction itself (RefWholeLane's tokenReduceWhole)
  // can honor the SAME native fold order an EXPANDed REDUCE already replicates
  // (contiguousChunkedPass/expandedPass), instead of silently folding in its
  // own flat order. Every other EMIT lane's REDUCE token ignores this field
  // exactly as before (ADR-0141 Cluster E).
  ReduceOrder reduceOrder;
  // An EMIT-mode REDUCE's operand extents (Emitter::reduce's `shape`), which
  // reduceOrder's chunk partition is taken over: a lane whose graph holds an
  // axis dynamically still partitions the call's own count. Empty for every
  // other token.
  std::vector<LongType> reduceShape;
  Body body;
  // Which bound data source a CHUNK (or POSITIONS) statement reads, when a
  // lane's own driver binds more than one (ADR-0141 M4: a streamed CONTRACT's
  // left operand is stream 0, each right/weight operand is stream 1 + j).
  // Every existing token keeps the default: REDUCE/NORM bind exactly one
  // source and never set this. READ reads it too: a MAP binds spec input i's
  // tensor at stream i. TAKE reads it the same way.
  int stream = 0;
  // The order READ takes the input's elements in (and PERMUTE's reversal).
  char order = 'c';
  // READ only: the bound input's logical shape, when `hasSource` says the
  // template knows it. An expanded READ reads it to present a whole-tensor
  // read as the input itself and a full read as a flatten; never a lane rule.
  std::vector<LongType> source;
  bool hasSource = false;
  // The storage a NARROW converts from; UNKNOWN for the compute type.
  DataType from = DataType::UNKNOWN;
  // A CHUNK of a MAP input (ChunkRead).
  ChunkRead read;
  // LOOP only (every other token leaves this at its default, 0, meaning "no
  // request"): a hint that this round's loads may run `pipelineStages - 1`
  // rounds ahead of their compute, the way ADR 0122's SERIAL_FMA K-loop
  // measured (TritonIRBuilder_kernels.cpp's emitNativeOrderedPv sets the
  // identical `tt.num_stages` attribute on its own native-ordered P*V loop,
  // for the identical reason). A lane with no asynchronous load mechanism
  // (CPU's positional per-element loop, Vulkan's SIMT lane) simply never
  // reads it -- it changes scheduling, never values, so it is always safe to
  // ignore.
  int pipelineStages = 0;
  // CONTRACT / CHUNK only: the block- or affine-quantized storage the operand
  // stream holds (SlotOperand::quantFormat; `type` is then its container
  // type). NONE for every ordinary operand. Set only when the lane table
  // covers (type, format) for the token (TensorLaneTable::coversType).
  QuantFormat quantFormat = QuantFormat::NONE;
  // TAKE only (Emitter::takeBits): the integer type, of `type`'s width, the element's storage bits are taken as. Set only
  // on a lane whose table takes storage bits itself (TensorLaneTable::storageBitsTake); every other lane TAKEs the
  // storage and reinterprets it through its retypeScratch. UNKNOWN for every ordinary TAKE.
  DataType bitsOf = DataType::UNKNOWN;
  ContractSignature contract;
  // CONTRACT only: the interleaved partial sums native's own K fold keeps for this contraction
  // (Emitter::contract's `partialLanes`; attentionDotLanes() for the host attention row kernel's
  // q . k): partial l folds the terms k = l (mod contractLanes) in ascending k, each from zero, and
  // the partials join in the one fixed tree attentionHostDotJoin states. 1, the default, is the
  // plain ascending-K chain every other contraction states. A TILED_DOT contraction's K order is
  // the lane's own (a vendor dot is free to choose it), so a lane whose CONTRACT is such a
  // primitive ignores this field exactly as an EMIT lane's REDUCE ignores reduceOrder; a lane that
  // folds the contraction itself (RefWholeLane's tokenContractWhole) honors it, so what it computes
  // is native's own association.
  int contractLanes = 1;
  // CONTRACT only: the join tree the partials fold through, when native's own fold is a warp or
  // block reduction tree rather than the one fixed attention tree (contractLanes > 1 with
  // associationTree == FIXED_ATTN). NONE (the default) keeps the attention join.
  //
  //   WARP_BUTTERFLY  one 32-lane descending-offset butterfly (warpReduceSum,
  //                   device_primitives.cuh:50-54): at offsets 16, 8, 4, 2, 1 lane i adds the
  //                   value pulled from lane i + offset; the result is lane 0's. The chain
  //                   mapping is the pure k % contractLanes one (contractLanes == 32; the CUDA
  //                   ggml_qmatmul Q8_0 kernel). Exact for every IEEE float value except that
  //                   adding an exact +0.0 partial turns a -0.0 partial into +0.0 (the pulled
  //                   addends are real chain values, so this can only arise at a genuine -0.0
  //                   chain total), and a NaN in any participating lane propagates.
  //   BLOCK_TREE      blockReduceSum's two-level tree (:75-88): each block of 32 chains folds
  //                   through one butterfly into a warp total, then warp 0's butterfly folds the
  //                   first numWarps = ceil(contractLanes / 32) warp totals (threads >= numWarps
  //                   contribute an exact +0.0 -- identity except a -0.0 warp total, which the
  //                   zero-fill turns into +0.0; state that when reproducing). The chain
  //                   mapping is BLOCKED-MOD when associationElementsPerBlock is 256 (the CUDA
  //                   ggml_qmatmul Q4_K / Q6_K kernels): within each group of that many
  //                   elements, chain t takes the elements e with e ≡ t (mod blockDim) in
  //                   ascending order, groups ascending -- NOT a global k % lanes. blockDim is
  //                   associationBlockDim when fixed (> 0), else read at plan time from the
  //                   LaunchDims key associationKey names -- the SAME key the native kernel
  //                   itself reads (one source; the ggml_qmatmul key is validated % 32 == 0).
  //
  // A lane that folds the contraction itself and cannot realize the stated tree is the gap
  // ADR-0184 decision 4 names: implement it or decline with the tree named, never substitute
  // another association.
  enum class AssociationTree { NONE = 0, WARP_BUTTERFLY, BLOCK_TREE };
  AssociationTree associationTree = AssociationTree::NONE;
  // The LaunchDims key the native kernel's block dim comes from (BLOCK_TREE only; empty when the
  // block dim is fixed -- then associationBlockDim states it). Read at plan time from the SAME
  // key the kernel reads, so the reproduction never disagrees with the launch geometry.
  const char* associationKey = nullptr;
  int associationBlockDim = 0;
  int associationElementsPerBlock = 0;
  PredicateScope predicateScope = PredicateScope::ROW_UNIFORM;
};

// READ's kept shape: `shape` with every zero-scale axis 1.
inline std::vector<LongType> readKept(const std::vector<LongType>& shape, const std::vector<LongType>& scales) {
  std::vector<LongType> kept = shape;
  for (size_t d = 0; d < kept.size(); ++d)
    if (d >= scales.size() || scales[d] == 0) kept[d] = 1;
  return kept;
}

// The axis a C-order prefix of `count` of the elements of `dims` is a box over: the prefix is the first
// count / prod(dims[axis + 1 ..]) indices of that axis with every later axis whole and every earlier axis at index 0,
// the elements of one strided box anchored at element 0 (a lane reads it as a view of its operand's own storage,
// TensorLaneTable::boxPrefixOnly). The innermost such axis; -1 when there is none: the prefix ends inside a slab, or
// `count` is not in [1, prod(dims)].
inline int prefixBoxAxis(const std::vector<LongType>& dims, LongType count) {
  if (count < 1) return -1;
  LongType inner = 1;
  for (size_t a = dims.size(); a-- > 0;) {
    if (dims[a] < 1 || count % inner != 0) return -1;
    if (count / inner <= dims[a]) return static_cast<int>(a);
    inner *= dims[a];
  }
  return -1;
}

// The open PER_LANE regions of one kernel emission (PredicateScope). A lane
// that registers PER_LANE owns one and consults it in every primitive that
// needs the whole row: a barrier, a leader-only region, a cross-lane exchange
// or fold, a positions sweep that spreads work over the row's lanes. Inside a
// PER_LANE region the lanes whose predicate is false never reach such a
// primitive, so emitting one there is a contract violation that throws,
// never a silent hang, race or lost share of the work.
class PredicateRegions {
 public:
  bool open() const { return depth_ > 0; }
  void requireRowUniform(const char* lane, const char* primitive) const {
    if (depth_ == 0) return;
    const std::string message = std::string(lane) + ": " + primitive +
                                " needs every lane of the row; it cannot run inside a PER_LANE WHEN region";
    THROW_EXCEPTION(message.c_str());
  }
  template <typename Body>
  auto enter(Body&& body) -> decltype(body()) {
    struct Scope {
      int& depth;
      explicit Scope(int& d) : depth(d) { ++depth; }
      ~Scope() { --depth; }
    } scope(depth_);
    return body();
  }
  void reset() { depth_ = 0; }

 private:
  int depth_ = 0;
};

// The backend primitives WHEN lowers through (lowerWhen). `rowUniform` makes
// the condition one value every lane of the row shares (e.g. publishing a
// folded scalar). `perLane` gives each lane its own condition: it validates
// the condition's lane layout and never replaces it by one lane's value or by
// "any lane holds". `branch` runs `body` where `condition` holds and returns,
// lane by lane, the body's values there and the carried values elsewhere --
// a per-invocation structured branch (SPIR-V OpSelectionMerge/
// OpBranchConditional, CUDA C `if`, PTX `@p bra`) or a masked straight-line
// region whose loads/stores carry the predicate and whose carried values are
// selected (Triton's masked tl.load/tl.store + tl.where).
template <typename Value>
struct WhenPrimitives {
  using Body = typename TensorTokenArgs<Value>::Body;
  std::function<Value(const Value&)> rowUniform;
  std::function<Value(const Value&)> perLane;
  std::function<std::vector<Value>(const Value& condition, const std::vector<Value>& carried, const Body& body,
                                   PredicateScope scope)> branch;
};

// WHEN (TensorOp::WHEN) through a lane's WhenPrimitives. ROW_UNIFORM branches
// the whole row on one row-uniform condition, so its body may hold row
// collectives. PER_LANE forms each lane's condition outside the region
// (forming it may itself publish a row scalar, a barrier every lane must
// reach) and runs the body inside an open PredicateRegions scope, so no
// collective can be emitted for a subset of the row's lanes.
template <typename Value>
std::vector<Value> lowerWhen(const TensorTokenArgs<Value>& args, PredicateRegions& regions,
                             const WhenPrimitives<Value>& p) {
  if (args.op != TensorOp::WHEN || args.operands.empty() || !args.body)
    THROW_EXCEPTION("WHEN lowering needs a condition operand and a body");
  const std::vector<Value> carried(args.operands.begin() + 1, args.operands.end());
  if (args.predicateScope == PredicateScope::ROW_UNIFORM)
    return p.branch(p.rowUniform(args.operands.front()), carried, args.body, PredicateScope::ROW_UNIFORM);
  const Value condition = p.perLane(args.operands.front());
  return regions.enter([&] { return p.branch(condition, carried, args.body, PredicateScope::PER_LANE); });
}

// How a lane takes a token: its own statement, the template's expansion from
// the lane's other tokens (REDUCE / CONTRACT only), the native kernel
// (SUPPLY: a slot whose admission reaches the token is a native slot region
// inside the segment, ADR-0141 §7.3), or not at all.
enum class TensorTokenMode : uint8_t { UNASSIGNED = 0, EMIT, EXPAND, REJECT, SUPPLY };

// Every ReduceMonoid, through the enum's LAST enumerator (ReduceContract.h): the per-monoid
// tables below are indexed by any monoid a pass carries, ONLINE_SOFTMAX included.
inline constexpr int kReduceMonoidCount = static_cast<int>(ReduceMonoid::ONLINE_SOFTMAX) + 1;

// The accumulator type a bound lane folds an emitted REDUCE in: the lane's
// `DataType accumulatorType() const` (its bound compute type), for a lane
// whose table declares per-monoid coverage (TensorLaneTable::coversMonoid /
// monoidSemantics, ADR-0154). A lane without the member reports UNKNOWN, and
// cannot declare either.
template <typename Lane, typename = void>
struct LaneAccumulator {
  static constexpr bool reported = false;
  static DataType of(const Lane&) { return DataType::UNKNOWN; }
};
template <typename Lane>
struct LaneAccumulator<Lane, std::void_t<decltype(std::declval<const Lane&>().accumulatorType())>> {
  static constexpr bool reported = true;
  static DataType of(const Lane& lane) { return lane.accumulatorType(); }
};

// Marks TensorLaneTable::conversionRejection's two declines below (one
// shared function every lane's WIDEN/NARROW admission reaches, never a
// per-lane or per-op rejection) so classifyLaneCoverageCause
// (KernelLaneCoverage.cpp) classifies them LANE_TABLE:WIDEN / LANE_TABLE:
// NARROW by this one structural prefix pair, never by re-matching each
// lane's own storage-type wording. The mechanism is the lane's declared
// covers(WIDEN, ...) / covers(NARROW, ...) coverage table, never the row or
// dtype that happened to probe it.
inline const char* kLaneTableWidenPrefix = "LANE_TABLE:WIDEN: ";
inline const char* kLaneTableNarrowPrefix = "LANE_TABLE:NARROW: ";

template <typename Lane>
class TensorLaneTable {
 public:
  using Value = typename Lane::Value;
  using Statement = std::vector<Value> (*)(Lane&, const TensorTokenArgs<Value>&);
  // Reads one carried LOOP/WHEN operand's (or round/branch result's) DataType,
  // lane-generically: each Lane's own Value representation differs (NVRTC/PTX
  // a register name keyed into the lane's storageTypes map, Vulkan/SPIR-V an
  // mlir::Type, Triton/StableHLO an mlir::Value, ...), so apply()'s carry-type
  // rule (carryTypedBody) reads it through this one registered statement
  // instead of a lane-name switch.
  using ValueTypeStatement = DataType (*)(const Lane&, const Value&);

  // The lane's own statement for `op`. `vendorOp` optionally names the vendor op the statement translates to
  // ("ov::op::v1::Add", "dnnl::graph::op::kind::MatMul", "ANEURALNETWORKS_FULLY_CONNECTED",
  // "arm_compute::NEGEMM"): table data the vendor op list reports (vendorOp(op),
  // formatDelegationVendorOpListReport, DelegationVendorOpList.h). The table keeps its own copy; null or empty
  // names none.
  TensorLaneTable& emit(TensorOp op, Statement statement, const char* vendorOp = nullptr) {
    if (statement == nullptr) THROW_EXCEPTION("tensor lane emits a token through a null statement");
    Entry& entry = assign(op, TensorTokenMode::EMIT);
    entry.statement = statement;
    if (vendorOp != nullptr) entry.vendorOp = vendorOp;
    return *this;
  }

  // The terminal answer of a vendor op list (delegatingVendorOps() below): the vendor implements no primitive
  // for token `op`, and `reason` says what it lacks. A slot whose admission reaches the token declines on this lane
  // (legality(): PRIMITIVE_REJECTED) and runs wherever else it is admitted; nothing is supplied. On any other
  // table seal() refuses it, because a lane that is not a vendor op list implements every TensorOp. `reason` must
  // outlive the table.
  TensorLaneTable& reject(TensorOp op, const char* reason) {
    if (reason == nullptr || reason[0] == '\0') THROW_EXCEPTION("tensor lane rejects a token without a reason");
    assign(op, TensorTokenMode::REJECT).rejection = reason;
    return *this;
  }

  // Seals this table as the vendor op list of a DELEGATION lane (LaneKind.h): the tokens a vendor implements and,
  // for every other token, a stated rejection. Every token is still assigned exactly once (an unassigned token
  // throws at seal()), but reject(op, reason) -- "the vendor does not implement this" -- is a legal terminal answer,
  // and seal() no longer takes a rejection for an incomplete lane. Default off: every other table seals exactly as
  // before. KernelLane refuses the flag on a lane that is not DELEGATION, and on a lane whose two tables disagree
  // about it. Before seal().
  TensorLaneTable& delegatingVendorOps() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    delegatingVendorOps_ = true;
    return *this;
  }
  // True when delegatingVendorOps() was declared.
  bool isVendorOpList() const { return delegatingVendorOps_; }

  // U26 unit 2: the lane's whole-space NORM lowerings (the windowed families'
  // window-fold path and the row-statistics families' tree/gather path) are
  // IMPLEMENTED, so admitNorm's two declines may lift for a lane whose token
  // table maps the four whole-space norm tokens. Default false everywhere:
  // the declines stand exactly as before, and the flag is set only when the
  // lowerings exist -- the tokens being mapped alone never lifts them.
  TensorLaneTable& wholeSpaceNormReady() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    wholeSpaceNormReady_ = true;
    return *this;
  }
  bool isWholeSpaceNormReady() const { return wholeSpaceNormReady_; }

  // ADR-0194: the lane's LOOP statement lowers a run-time trip count
  // (TensorTokenArgs::rounds) with the loop construct it already emits. Default
  // false: apply() refuses a LOOP carrying `rounds` on such a lane, and
  // requireRuntimeLoop (KernelTemplates.h) declines it at admission. Before
  // seal().
  TensorLaneTable& runtimeLoopRounds() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    runtimeLoopRounds_ = true;
    return *this;
  }
  bool lowersRuntimeLoopRounds() const { return runtimeLoopRounds_; }

  // The lane's TAKE statement reads an element's storage bits itself when TensorTokenArgs::bitsOf names an integer
  // type (Emitter::takeBits), for a lane with no retypeScratch to reinterpret a taken value (OpenVINO: a DOUBLE as its
  // i64 bits through StorageBitcastOp before the Gather). Default false: takeBits composes TAKE with the lane's
  // ADR-0141 retypeScratch. Before seal().
  TensorLaneTable& storageBitsTake() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    storageBitsTake_ = true;
    return *this;
  }
  bool takesStorageBits() const { return storageBitsTake_; }

  // Registers the lane's Value -> DataType accessor the LOOP/WHEN carry-type
  // rule reads every carried slot's declared and produced type through
  // (apply()'s carryTypedBody). Required before seal() by any lane that emits
  // LOOP or WHEN (seal() enforces it). Before seal().
  TensorLaneTable& declareValueType(ValueTypeStatement statement) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (statement == nullptr) THROW_EXCEPTION("tensor lane declares a null value-type accessor");
    valueTypeStatement_ = statement;
    return *this;
  }

  // A lane whose values hold a presentation besides their element type (a
  // Triton value is a scalar, a one-element tensor or a tensor over the
  // position block; an scf.for / scf.if result must match its slot's mlir
  // type exactly) registers how a LOOP / WHEN round's result is put at the
  // presentation of the slot it returns into: `result` as `slot` presents it,
  // or a throw when it cannot be. The carry-type rule (carryTypedBody) applies
  // it to every round result once it has required the slot's element type, so
  // the rule and the presentation are one central step for every region form
  // -- no template converts for one lane, and no lane's LOOP / WHEN statement
  // decides it. A lane with one presentation per element type registers none.
  // Before seal().
  using CarryPresentationStatement = Value (*)(Lane&, const Value& result, const Value& slot);
  TensorLaneTable& declareCarryPresentation(CarryPresentationStatement statement) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (statement == nullptr) THROW_EXCEPTION("tensor lane declares a null carry-presentation statement");
    carryPresentationStatement_ = statement;
    return *this;
  }

  // The template builds the token from the lane's other tokens in the order an
  // invocation gives (ReduceOrder for REDUCE, ContractOrder for CONTRACT), or
  // -- READ, OFFSET, BELOW, TREE_FOLD, GATHER_ROW, CLASS_POSITION on a lane
  // holding whole values -- from the structural primitives structuralPrimitives
  // names (tensorOpExpandsStructurally). No other token has an expansion.
  TensorLaneTable& expand(TensorOp op) {
    if (op != TensorOp::REDUCE && op != TensorOp::CONTRACT && !tensorOpExpandsStructurally(op)) {
      const std::string message = std::string("tensor token ") + tensorOpName(op) + " has no expansion";
      THROW_EXCEPTION(message.c_str());
    }
    assign(op, TensorTokenMode::EXPAND);
    return *this;
  }

  // The lane's PREFIX statement reads a strict prefix only as a box of its
  // operand (prefixBoxAxis), a view of the operand's own storage anchored at
  // its first element (`reason`: the missing windowed-read primitive).
  // Admission (prefixRejection) then declines an expanded READ of any other
  // strict prefix instead of the statement failing at emission. Before seal().
  TensorLaneTable& boxPrefixOnly(const char* reason) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (reason == nullptr || reason[0] == '\0') THROW_EXCEPTION("tensor lane limits PREFIX without a reason");
    boxPrefixOnly_ = reason;
    return *this;
  }

  // The lane's elementwise statements take operands of one shape only (no
  // numpy broadcasting), so a READ the template expands is broadcast to the
  // token's `shape` instead of presented in readKept. Before seal().
  TensorLaneTable& presentsBroadcast() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    presentsBroadcast_ = true;
    return *this;
  }
  bool presentsBroadcastValues() const { return presentsBroadcast_; }

  // Empty when an expanded READ of the first `count` elements of an input of
  // shape `source`, taken in `order` (its axes reversed for 'f', then C
  // order), is admitted, otherwise why not. `known` false: the input's shape
  // is unknown here.
  std::string prefixRejection(LongType count, const std::vector<LongType>& source, char order, bool known) const {
    if (mode(TensorOp::READ) != TensorTokenMode::EXPAND || !known) return "";
    LongType elements = 1;
    for (LongType extent : source) elements *= extent;
    if (count > elements)
      return std::string(laneName_) + " READ reaches " + std::to_string(count) + " positions of an input of " +
             std::to_string(elements) + " elements";
    if (count == elements || boxPrefixOnly_ == nullptr) return "";
    std::vector<LongType> traversal = source;
    if (order == 'f') std::reverse(traversal.begin(), traversal.end());
    if (prefixBoxAxis(traversal, count) >= 0) return "";
    std::string shape;
    for (LongType extent : traversal) shape += (shape.empty() ? "" : ",") + std::to_string(extent);
    return std::string(laneName_) + " reads a strict prefix only as a box of its input (the first slabs of one axis, " +
           "every later axis whole), and this READ takes " + std::to_string(count) + " of the " +
           std::to_string(elements) + " elements of [" + shape + "] (in its '" + std::string(1, order) +
           "' traversal), which ends inside a slab: " + boxPrefixOnly_;
  }

  // The tokens a lane's presentation realizes through other tokens, never a
  // missing implementation. A whole-tensor lane folds through REDUCE, so the
  // streamed-fold tokens CHUNK / POSITIONS / LOOP / PRECEDES are not its
  // route (and a BELOW it expands from a constant IOTA cannot follow a fold
  // bound that moves per LOOP round, seal() below). A per-position lane EMITs
  // READ / OFFSET / BELOW itself, so the whole-tensor builders PERMUTE /
  // PREFIX / IOTA are not its route. Each call classifies the listed tokens
  // the lane has not already assigned. Before seal().
  TensorLaneTable& presentsWholeTensors() {
    return classifyPresentation({TensorOp::CHUNK, TensorOp::POSITIONS, TensorOp::LOOP, TensorOp::PRECEDES},
                                "the lane presents whole tensors: its folds run through REDUCE");
  }
  TensorLaneTable& presentsPositions() {
    return classifyPresentation({TensorOp::PERMUTE, TensorOp::PREFIX, TensorOp::IOTA},
                                "the lane presents positions: it emits READ, OFFSET and BELOW directly");
  }
  bool presentationBound(TensorOp op) const { return entries_[static_cast<int>(op)].presentation; }

  // Removes `op` from a closure-ablation probe table (KernelPrimitiveLaneProbe's
  // tensor-closure probe), proving which programs reach it. seal() refuses a
  // removed token in every other table: every lane implements every TensorOp.
  TensorLaneTable& ablate(TensorOp op, const char* reason) {
    assign(op, TensorTokenMode::REJECT).rejection = reason != nullptr ? reason : "ablated";
    ablated_ = true;
    return *this;
  }

  // Supplier (c), the tensor-token form of ExprLaneTable::supply: the lane
  // never emits `op`; a slot whose admission reaches it runs its own native op
  // as one region of the backend graph, so the segment does not split.
  // `reason` says why the lane has no exact statement. suppliedTokenOf
  // (RowDispatchTemplates.h) recognizes the resulting admission answer.
  TensorLaneTable& supply(TensorOp op, const char* reason) {
    if (reason == nullptr || reason[0] == '\0') THROW_EXCEPTION("tensor lane supplies a token without a reason");
    assign(op, TensorTokenMode::SUPPLY).rejection = reason;
    return *this;
  }

  // REDUCE by `monoid` alone is supplied: the lane still emits or expands
  // REDUCE for every other monoid (e.g. emits MAX/MIN, supplies SUM whose
  // library association differs from native). Before seal().
  TensorLaneTable& supplyMonoid(ReduceMonoid monoid, const char* reason) {
    const int ordinal = static_cast<int>(monoid);
    if (ordinal < 0 || ordinal >= kReduceMonoidCount) THROW_EXCEPTION("tensor lane supplies an unknown monoid");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (reason == nullptr || reason[0] == '\0') THROW_EXCEPTION("tensor lane supplies a monoid without a reason");
    if (monoidSupply_[ordinal] != nullptr) {
      const std::string message = std::string("tensor lane supplies REDUCE ") + reduceMonoidName(monoid) + " twice";
      THROW_EXCEPTION(message.c_str());
    }
    monoidSupply_[ordinal] = reason;
    return *this;
  }

  // Per-monoid accumulator coverage, as table data (ADR-0154): the lane's
  // emitted REDUCE by `monoid` folds only an accumulator among `types` (e.g.
  // a vendor REDUCE_MAX proven only over INT32, an ARGMAX over FLOAT32 /
  // INT32). A monoid never declared keeps covers(REDUCE, ...)'s answer.
  // legality(REDUCE, monoid, accumulator) reads it at admission, so the lane
  // declines the combination instead of failing inside its statement. Only a
  // lane reporting accumulatorType() (LaneAccumulator) can declare it. Any
  // number of calls per monoid, before seal().
  TensorLaneTable& coversMonoid(ReduceMonoid monoid, std::initializer_list<DataType> types) {
    static_assert(LaneAccumulator<Lane>::reported,
                  "a lane declaring per-monoid REDUCE coverage must report DataType accumulatorType() const");
    const int ordinal = static_cast<int>(monoid);
    if (ordinal < 0 || ordinal >= kReduceMonoidCount) THROW_EXCEPTION("tensor lane covers an unknown monoid");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (types.size() == 0) THROW_EXCEPTION("tensor lane covers a monoid with no type");
    monoidTypes_[ordinal].insert(monoidTypes_[ordinal].end(), types.begin(), types.end());
    return *this;
  }

  // The NaN, tie, fold-order and overflow rules of the library primitive the
  // lane's emitted REDUCE calls (ReduceContract.h LibraryReduceSemantics).
  // Declared, every emitted (monoid, accumulator) pair must meet native's
  // rule for it (reduceMonoidLegality) or admission declines it. Undeclared,
  // the lane's statements are its own native-exact folds. Before seal().
  TensorLaneTable& monoidSemantics(const LibraryReduceSemantics& semantics) {
    static_assert(LaneAccumulator<Lane>::reported,
                  "a lane declaring library REDUCE semantics must report DataType accumulatorType() const");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    semantics_ = semantics;
    librarySemantics_ = true;
    return *this;
  }

  // Whether the library primitive the lane's emitted REDUCE calls folds in an order of its own
  // (declared library semantics with nativeFoldOrder false): the fold order the census reads
  // (FoldUlpBounds.h laneFoldOrder). A floating fold reaches it only under ADR-0180's
  // permission; every other emitted fold is native-exact.
  bool foldsInLibraryOrder() const { return librarySemantics_ && !semantics_.nativeFoldOrder; }

  // The lane's emitted REDUCE folds every operand through the float type
  // `carrier` (a vendor kernel that converts integers to f32 before folding).
  // Declared, an emitted fold over an integer accumulator is exact only while
  // every value it holds and every partial it forms is an integer `carrier`
  // represents exactly (foldCarrierRejection). Before seal().
  TensorLaneTable& foldsThrough(DataType carrier) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (!elementTypeInfo(carrier).isFloat()) THROW_EXCEPTION("tensor lane folds through a non-float carrier");
    foldCarrier_ = carrier;
    return *this;
  }

  // The lane's emitted REDUCE by `monoid` folds an integer accumulator in the
  // accumulator's own type, never through the declared fold carrier: its
  // lowering prepares the operand for a vendor primitive that adds in the
  // element's own type (OpenVINO: CumSum, whose CPU node adds i8..i64 / u64
  // natively, where its Reduce converts every operand to f32).
  // foldCarrierInexactness then states no carrier bound for `monoid`; every
  // other monoid keeps it. Only after foldsThrough, before seal().
  TensorLaneTable& foldsInAccumulator(ReduceMonoid monoid) {
    const int ordinal = static_cast<int>(monoid);
    if (ordinal < 0 || ordinal >= kReduceMonoidCount)
      THROW_EXCEPTION("tensor lane folds an unknown monoid in its accumulator");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    if (foldCarrier_ == DataType::UNKNOWN)
      THROW_EXCEPTION("tensor lane folds a monoid in its accumulator without declaring a fold carrier");
    foldsInAccumulator_[ordinal] = true;
    return *this;
  }

  // The lane's emitted MAX / MIN / ARGMAX / ARGMIN over a float decides its comparisons on the operands' bit patterns
  // -- the monotone integer key composeIeeeCompareBits orders by (an integer compare, which no float environment
  // flushes) -- whenever the active device's float comparisons are not IEEE-exact, never in the library's own float
  // compare. legality(REDUCE, monoid, accumulator) then does not decline such a fold for the device's comparison
  // flush (ADR-0182's NaN-first rule and the lowest-position tie are the lane's integer statements). Before seal().
  TensorLaneTable& comparesFloatFoldsOnBits() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    foldComparesOnBits_ = true;
    return *this;
  }

  // Empty when an emitted REDUCE by `monoid` over `accumulator`, folding
  // `count` elements per result (< 0: unknown), is exact through the declared
  // fold carrier; otherwise why not. A held value is within the accumulator's
  // own range (the pass map wraps into it), so MAX / MIN and the index monoids
  // need that range exact, a SUM count times it, a PROD its count-th power.
  // A fold its carrier cannot hold exactly is declined.
  //
  // `element`: the type every folded element lies in when the pass folds its
  // operand unmapped -- the operand's storage type, whose widening into the
  // accumulator (AggregateType: INT32 / UINT32 for every narrower integer)
  // keeps its range. UNKNOWN: a mapped element, anywhere in the accumulator's.
  RouteVerdict foldCarrierRejection(ReduceMonoid monoid, DataType accumulator, LongType count,
                                    DataType element = DataType::UNKNOWN) const {
    return foldCarrierInexactness(monoid, accumulator, count, element);
  }
  // Why the declared fold carrier does not hold the fold exactly; empty when
  // it does, or when the lane declares no carrier or does not emit REDUCE.
  std::string foldCarrierInexactness(ReduceMonoid monoid, DataType accumulator, LongType count,
                                     DataType element = DataType::UNKNOWN) const {
    if (foldCarrier_ == DataType::UNKNOWN || mode(TensorOp::REDUCE) != TensorTokenMode::EMIT) return "";
    if (foldsInAccumulator_[static_cast<int>(monoid)]) return "";
    const ElementTypeInfo& info = elementTypeInfo(accumulator);
    if (!info.isInteger()) return "";
    // A narrower integer of the accumulator's own signedness widens into it
    // value for value, so its range is the elements'; anything else is taken
    // to span the accumulator.
    const ElementTypeInfo& held = element == DataType::UNKNOWN ? info : elementTypeInfo(element);
    const ElementTypeInfo& range =
        held.isInteger() && held.elementClass == info.elementClass && held.valueBits <= info.valueBits ? held : info;
    const ElementTypeInfo& carrier = elementTypeInfo(foldCarrier_);
    const int exactBits = carrier.mantissaBits + 1;
    const long double exact = std::ldexp(1.0L, exactBits);
    const long double magnitude = range.elementClass == ElementClass::SIGNED_INTEGER
                                      ? std::ldexp(1.0L, range.valueBits - 1)
                                      : std::ldexp(1.0L, range.valueBits) - 1.0L;
    const bool accumulates = monoid == ReduceMonoid::SUM || monoid == ReduceMonoid::PROD;
    const std::string bound = "2^" + std::to_string(exactBits);
    const std::string which = std::string(laneName_) + " REDUCE " + reduceMonoidName(monoid) + " folds " + info.name +
                              " in " + carrier.name + " internally, exact only to " + bound;
    if (accumulates && count < 0) return which + ", and the fold's element count is unknown";
    long double reach = magnitude;
    if (monoid == ReduceMonoid::SUM) {
      reach = magnitude * static_cast<long double>(count);
    } else if (monoid == ReduceMonoid::PROD) {
      reach = 1.0L;
      for (LongType i = 0; i < count && reach <= exact; ++i) reach *= magnitude;
    }
    if (reach <= exact) return "";
    return accumulates ? which + ": " + std::to_string(count) + " elements can exceed " + bound
                       : which + ": a single " + range.name + " value can exceed " + bound;
  }

  // Empty when the lane's emitted REDUCE folds `monoid` over `accumulator`
  // (per-monoid coverage, then the declared library semantics); otherwise why
  // not. An EXPANDed REDUCE is the template's own native fold: no answer here.
  // `nanFirst`: the pass mirrors a NaN-first native MAX / MIN (ReducePass::nanFirst, ADR-0182); only the library
  // semantics check reads it (reduceMonoidLegality), as it reads `mapDropsNaN` (reduceMapDropsNaN of the pass's map).
  std::string monoidTypeRejection(ReduceMonoid monoid, DataType accumulator, bool nanFirst = false,
                                  bool mapDropsNaN = false) const {
    if (mode(TensorOp::REDUCE) != TensorTokenMode::EMIT) return "";
    const std::vector<DataType>& types = monoidTypes_[static_cast<int>(monoid)];
    const std::string which = std::string(laneName_) + " REDUCE " + reduceMonoidName(monoid);
    if (!types.empty() || librarySemantics_) {
      if (accumulator == DataType::UNKNOWN) return which + ": the lane bound no accumulator type";
    }
    // A coupled monoid's emitted REDUCE returns its whole FoldState (MOMENTS's
    // (n, mean, M2), Emitter::reduceMoments), never one accumulator: only a
    // lane whose REDUCE declares that coverage implements it.
    if (types.empty() && (monoid == ReduceMonoid::MOMENTS || monoid == ReduceMonoid::ONLINE_SOFTMAX))
      return which + " folds a coupled multi-value state, and the lane declares no coverage for it";
    if (!types.empty() && std::find(types.begin(), types.end(), accumulator) == types.end())
      return which + " does not fold a " + elementTypeInfo(accumulator).name + " accumulator";
    if (librarySemantics_) {
      const std::string why = reduceMonoidLegality(monoid, accumulator, semantics_, nanFirst, mapDropsNaN);
      if (!why.empty()) return std::string(laneName_) + ": " + why;
    }
    return "";
  }

  bool supplied(TensorOp op) const { return mode(op) == TensorTokenMode::SUPPLY; }
  bool suppliesMonoid(ReduceMonoid monoid) const { return monoidSupply_[static_cast<int>(monoid)] != nullptr; }

  // The admission answer of a supplied token / monoid: a SUPPLY verdict that
  // names the primitive (ADR-0168). suppliedTokenOf reads the verdict.
  RouteVerdict supplyReason(TensorOp op) const {
    const Entry& entry = entries_[static_cast<int>(op)];
    return RouteVerdict::supply(RouteCause::SUPPLY_PRIMITIVE, routeTensorPrimitive(op),
                                std::string(laneName_) + " supplies " + tensorOpName(op) + " natively: " +
                                    entry.rejection);
  }
  RouteVerdict supplyReason(ReduceMonoid monoid) const {
    const char* why = monoidSupply_[static_cast<int>(monoid)];
    return RouteVerdict::supply(RouteCause::SUPPLY_PRIMITIVE, routeMonoidPrimitive(monoid),
                                std::string(laneName_) + " supplies REDUCE " + reduceMonoidName(monoid) +
                                    " natively: " + (why != nullptr ? why : ""));
  }

  // Every token must be emitted, expanded or rejected exactly once.
  TensorLaneTable& seal(const char* laneName) {
    // PAD is the one original optional token: a lane with no padding statement
    // declares that, with the reason admission reports, instead of every table
    // carrying a statement it cannot express. Only a lane EXPANDing REDUCE
    // ever asks for it (admitGeometry), and only over an extent that is not a
    // power of two.
    Entry& pad = entries_[static_cast<int>(TensorOp::PAD)];
    if (pad.mode == TensorTokenMode::UNASSIGNED) {
      pad.mode = TensorTokenMode::REJECT;
      pad.optional = true;
      pad.rejection =
          "the lane has no padding statement, so a reduced axis that is not a power of two cannot be presented at the "
          "width an expanded REDUCE folds";
    }
    // The four whole-space norm tokens (U26 unit 2, ADR-0184's addendum):
    // optional the same way. Only the norm families' whole-space rows ever ask
    // for them (admitNorm's gated declines, once the whole-space lowerings
    // exist); every other row reaches neither, so an auto-rejection with its
    // stated missing primitive keeps every current lane's behavior and its
    // census cells byte-identical.
    auto autoReject = [&](TensorOp op, const char* reason) {
      Entry& entry = entries_[static_cast<int>(op)];
      if (entry.mode != TensorTokenMode::UNASSIGNED) return;
      entry.mode = TensorTokenMode::REJECT;
      entry.optional = true;
      entry.rejection = reason;
    };
    autoReject(TensorOp::WINDOW,
               "the lane has no clipped, zero-filled window statement, so a windowed normalization cannot fold each "
               "position's own window at the presented extent (ExprOp::INPUT_SHIFTED wraps modulo the extent)");
    autoReject(TensorOp::TREE_FOLD,
               "the lane has no declared-tree fold statement, so a row's statistics cannot fold through the "
               "{lanes, group} tree the row declares");
    autoReject(TensorOp::GATHER_ROW,
               "the lane has no per-row data-dependent gather statement, so the hard-label term cannot read one "
               "data-chosen class per row");
    autoReject(TensorOp::CLASS_POSITION,
               "the lane has no class-position statement, so a gradient cannot name the element's own class along "
               "the normalized axis as a value");
    // A lane without a fixed-width level loop folds its trees through HALVES,
    // one emitted merge per level (kernel_templates::foldTrees).
    autoReject(TensorOp::HALVING_LOOP,
               "the lane has no fixed-width halving-tree loop statement, so a fold's tree levels unroll through "
               "HALVES");
    std::string missing;
    for (int op = 0; op < kTensorOpCount; ++op) {
      if (entries_[op].mode != TensorTokenMode::UNASSIGNED) continue;
      if (!missing.empty()) missing += ", ";
      missing += tensorOpName(static_cast<TensorOp>(op));
    }
    if (!missing.empty()) {
      const std::string message = std::string("tensor lane ") + laneName + " leaves tokens unassigned: " + missing;
      THROW_EXCEPTION(message.c_str());
    }
    // Every lane implements every TensorOp (EMIT, EXPAND or SUPPLY); only its
    // presentation's other-route tokens, a closure-ablation probe's removed
    // token and, on a vendor op list (delegatingVendorOps()), the tokens the
    // vendor does not implement are not.
    std::string rejected;
    for (int op = 0; op < kTensorOpCount; ++op) {
      if (ablated_ || delegatingVendorOps_ || entries_[op].mode != TensorTokenMode::REJECT ||
          entries_[op].presentation || entries_[op].optional)
        continue;
      if (!rejected.empty()) rejected += ", ";
      rejected += tensorOpName(static_cast<TensorOp>(op));
    }
    if (!rejected.empty()) {
      const std::string message = std::string("tensor lane ") + laneName + " does not implement: " + rejected;
      THROW_EXCEPTION(message.c_str());
    }
    // A structurally expanded token is built from primitives the lane must
    // emit (admission and emission read the same list), and a BELOW built from
    // a constant IOTA cannot follow a bound that moves with LOOP rounds: only
    // a streamed fold moves one, and every streamed fold reads through CHUNK.
    for (int op = 0; op < kTensorOpCount; ++op) {
      const TensorOp token = static_cast<TensorOp>(op);
      if (!tensorOpExpandsStructurally(token) || entries_[op].mode != TensorTokenMode::EXPAND) continue;
      for (TensorOp primitive : structuralPrimitives(token)) {
        if (entries_[static_cast<int>(primitive)].mode == TensorTokenMode::EMIT) continue;
        const std::string message = std::string("tensor lane ") + laneName + " expands " + tensorOpName(token) +
                                    " without emitting " + tensorOpName(primitive);
        THROW_EXCEPTION(message.c_str());
      }
      if (token == TensorOp::BELOW && entries_[static_cast<int>(TensorOp::CHUNK)].mode != TensorTokenMode::REJECT) {
        const std::string message = std::string("tensor lane ") + laneName +
                                    " expands BELOW from a constant IOTA, so it must reject CHUNK (a streamed fold)";
        THROW_EXCEPTION(message.c_str());
      }
    }
    // The span rule (expandedPositionRejection) holds an emitted IOTA's
    // positions exact in the type the lane reports (LaneAccumulator) or, for a
    // lane reporting none, in every type its IOTA covers. A lane with neither
    // would leave admission and emission nothing to check against.
    if (entries_[static_cast<int>(TensorOp::IOTA)].mode == TensorTokenMode::EMIT && !LaneAccumulator<Lane>::reported &&
        entries_[static_cast<int>(TensorOp::IOTA)].covered.empty()) {
      const std::string message = std::string("tensor lane ") + laneName +
                                  " emits IOTA but reports no position type (accumulatorType()) and covers none";
      THROW_EXCEPTION(message.c_str());
    }
    laneName_ = laneName;
    sealed_ = true;
    return *this;
  }

  // The primitives a structural expansion (READ / OFFSET / BELOW) builds from.
  static std::vector<TensorOp> structuralPrimitives(TensorOp op) {
    switch (op) {
      case TensorOp::READ: return {TensorOp::PERMUTE, TensorOp::PREFIX, TensorOp::RESHAPE, TensorOp::BROADCAST};
      case TensorOp::OFFSET: return {TensorOp::IOTA, TensorOp::BROADCAST, TensorOp::FILL};
      case TensorOp::BELOW: return {TensorOp::IOTA, TensorOp::BROADCAST};
      // The whole-space row-statistics norm tokens' compositions (KernelTemplates.h treeFoldOf / gatherRowOf /
      // classPositionOf). TREE_FOLD pads the folded axis to the width the halving walk folds at with the
      // monoid's identity, reshapes it to chunks of the declared lanes, halves it down to single chunks and
      // merges the partials by halves (expandedPass, foldTrees), every partial from a FILLed identity and every
      // map BROADCAST to its shape. GATHER_ROW pads the row, names every slot by an IOTA and picks the slot the
      // per-row position names down a halving tree of SELECTs. CLASS_POSITION is the IOTA along the axis,
      // BROADCAST to the shape. None asks BELOW: every chunk TREE_FOLD folds is whole.
      case TensorOp::TREE_FOLD:
        return {TensorOp::PAD, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::FILL, TensorOp::BROADCAST};
      case TensorOp::GATHER_ROW:
        return {TensorOp::PAD, TensorOp::IOTA, TensorOp::BROADCAST, TensorOp::HALVES, TensorOp::SELECT};
      case TensorOp::CLASS_POSITION: return {TensorOp::IOTA, TensorOp::BROADCAST};
      default: return {};
    }
  }

  bool sealed() const { return sealed_; }
  const char* laneName() const { return laneName_; }
  TensorTokenMode mode(TensorOp op) const { return entries_[static_cast<int>(op)].mode; }

  // The vendor op emit(op, ..., vendorOp) named; empty when none was (a token that is not emitted names none).
  // Readable after seal().
  const std::string& vendorOp(TensorOp op) const { return entries_[static_cast<int>(op)].vendorOp; }

  // Why `op` is rejected or supplied (reject(), supply(), a presentation classification, PAD's default); null for a
  // token that is emitted or expanded.
  const char* modeReason(TensorOp op) const { return entries_[static_cast<int>(op)].rejection; }

  // Declares, as table data, a device capability `op`'s statement needs
  // (e.g. CONTRACT on a matrix unit, REDUCE over subgroup collectives).
  // Admission declines the token on a device without it; no lane reads a
  // device inside admission. Any number of calls, before seal().
  TensorLaneTable& require(TensorOp op, DeviceCapability capability) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane requires a capability for an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    entries_[ordinal].requirements |= deviceCapabilityBit(capability);
    return *this;
  }

  DeviceCapabilityMask requirements(TensorOp op) const { return entries_[static_cast<int>(op)].requirements; }

  // Declares, as table data, the operand / accumulator types `op`'s EMIT
  // statement covers (e.g. the types a CONTRACT tile product takes). Empty
  // (never declared) means every type. The dispatcher reads it, never a lane
  // rule: a CONTRACT whose types an EMIT statement does not cover is EXPANDed
  // (ContractOrder::expand). Before seal().
  TensorLaneTable& covers(TensorOp op, std::initializer_list<DataType> types) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane covers types for an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    for (DataType type : types)
      for (const auto& uncoveredType : entries_[ordinal].uncoveredReasons)
        if (uncoveredType.first == type)
          THROW_EXCEPTION("tensor lane covers a type it declared an uncovered reason for");
    entries_[ordinal].covered.insert(entries_[ordinal].covered.end(), types.begin(), types.end());
    return *this;
  }

  // Declares, as table data, why `op` does NOT cover `type`: the measured limit (a vendor library's missing exact
  // form) that every uncovered-type verdict reports (uncoveredConversion) in place of the bare "converts no X value".
  // It never covers the type -- coversType is unchanged, so every boolean reader declines exactly as before and only
  // the reported reason widens. `op`'s covers list must already be declared (an undeclared list covers every type)
  // and must not list `type`. Before seal().
  TensorLaneTable& uncovered(TensorOp op, DataType type, const std::string& reason) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane uncovered reason for an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    Entry& entry = entries_[ordinal];
    if (entry.covered.empty())
      THROW_EXCEPTION("tensor lane declares an uncovered reason for a token whose covers list is undeclared "
                      "(every type covered)");
    if (std::find(entry.covered.begin(), entry.covered.end(), type) != entry.covered.end())
      THROW_EXCEPTION("tensor lane declares an uncovered reason for a type it covers");
    if (reason.empty()) THROW_EXCEPTION("tensor lane declares an empty uncovered reason");
    entry.uncoveredReasons.emplace_back(type, reason);
    return *this;
  }
  // The reason uncovered(op, type, ...) declared, or "" (none declared).
  std::string uncoveredReason(TensorOp op, DataType type) const {
    for (const auto& uncoveredType : entries_[static_cast<int>(op)].uncoveredReasons)
      if (uncoveredType.first == type) return uncoveredType.second;
    return std::string();
  }
  // The typed verdict for a conversion whose `type` -- a WIDEN source (`which` WIDEN) or a NARROW target (`which`
  // NARROW) -- coversType does not cover: the lane's declared uncovered reason, else the bare statement. The one text
  // conversionRejection and every direct coversType(WIDEN/NARROW) reader report.
  RouteVerdict uncoveredConversion(TensorOp which, DataType type) const {
    const bool narrow = which == TensorOp::NARROW;
    const std::string prefix = std::string(narrow ? kLaneTableNarrowPrefix : kLaneTableWidenPrefix) + laneName_;
    const std::string reason = uncoveredReason(narrow ? TensorOp::NARROW : TensorOp::WIDEN, type);
    if (!reason.empty()) return conversionVerdict(narrow ? TensorOp::NARROW : TensorOp::WIDEN, prefix + ": " + reason);
    return conversionVerdict(narrow ? TensorOp::NARROW : TensorOp::WIDEN,
                             narrow ? prefix + " does not NARROW to " + elementTypeInfo(type).name
                                    : prefix + " converts no " + elementTypeInfo(type).name + " value");
  }

  bool coversType(TensorOp op, DataType type) const {
    const Entry& entry = entries_[static_cast<int>(op)];
    return entry.covered.empty() || std::find(entry.covered.begin(), entry.covered.end(), type) != entry.covered.end();
  }
  // The types covers(op, ...) declared; empty: never declared (every type).
  const std::vector<DataType>& coveredTypes(TensorOp op) const { return entries_[static_cast<int>(op)].covered; }

  // Declares, as table data, this token's capability over one DtypeClass
  // (primitive-dtype-domains.md step 1), the TensorOp counterpart of
  // ExprLaneTable::dtypeDomain. Data + lookup only in this step: no central
  // admission path reads dtypeDomainOf for a TensorOp yet (unlike
  // ExprLaneTable's, which checkComposedExprLane already enforces), so
  // declaring one here does not yet change TensorLaneTable admission.
  TensorLaneTable& dtypeDomain(TensorOp op, DtypeClass cls, DtypeDomainEntry entry) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane declares a dtype domain for an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    const int classOrdinal = static_cast<int>(cls);
    if (classOrdinal < 0 || classOrdinal >= kDtypeClassCount)
      THROW_EXCEPTION("tensor lane declares a dtype domain for an unknown dtype class");
    if (entry.mode == DtypeDomainMode::UNDECLARED)
      THROW_EXCEPTION("tensor lane declares an UNDECLARED dtype domain entry; omit the call instead");
    if (entry.mode == DtypeDomainMode::PROMOTE && entry.promoteTo == DataType::UNKNOWN)
      THROW_EXCEPTION("tensor lane declares a PROMOTE dtype domain with no promoteTo");
    if ((entry.mode == DtypeDomainMode::REJECT || entry.mode == DtypeDomainMode::STORAGE_ONLY) &&
        entry.reason == nullptr)
      THROW_EXCEPTION("tensor lane declares a REJECT/STORAGE_ONLY dtype domain with no reason");
    if (entries_[ordinal].domains[classOrdinal].mode != DtypeDomainMode::UNDECLARED)
      THROW_EXCEPTION("tensor lane declares the same token's dtype domain twice for one class");
    entries_[ordinal].domains[classOrdinal] = entry;
    return *this;
  }

  // `op`'s declared domain for the DtypeClass `type` belongs to, or a
  // default-constructed (UNDECLARED) entry when `type` has no class or the
  // lane never declared one.
  DtypeDomainEntry dtypeDomainOf(TensorOp op, DataType type) const {
    const DtypeClass cls = dtypeClassOf(type);
    const int classOrdinal = static_cast<int>(cls);
    if (classOrdinal < 0 || classOrdinal >= kDtypeClassCount) return DtypeDomainEntry{};
    return entries_[static_cast<int>(op)].domains[classOrdinal];
  }

  // Why the lane cannot convert a value held in `from` into `to` through `op`
  // (WIDEN or NARROW), or "". A conversion is a pair: covers(WIDEN, ...)
  // declares the storages the lane converts from -- a NARROW's source too,
  // the same conversion primitive -- and covers(NARROW, ...) the storages it
  // narrows to. The same type, or an unreported source, converts nothing.
  //
  // The verdict is typed (ADR-0168): on a lane that declared
  // supplyUncomputableConversion() it is a SUPPLY of the conversion, so the
  // slot runs as a native region; on every other lane it is a LANE_TABLE_WIDEN
  // / LANE_TABLE_NARROW decline. Either way it names WIDEN or NARROW.
  RouteVerdict conversionRejection(TensorOp op, DataType from, DataType to) const {
    if (from == to || from == DataType::UNKNOWN) return RouteVerdict::admit();
    if (!coversType(TensorOp::WIDEN, from)) return uncoveredConversion(TensorOp::WIDEN, from);
    if (op == TensorOp::NARROW && !coversType(TensorOp::NARROW, to)) return uncoveredConversion(TensorOp::NARROW, to);
    if (uncomputableConversion_ != nullptr) {
      const TensorOp which = op == TensorOp::NARROW ? TensorOp::NARROW : TensorOp::WIDEN;
      const std::string why = uncomputableConversion_(which, from, to);
      if (!why.empty())
        return conversionVerdict(which, std::string(which == TensorOp::NARROW ? kLaneTableNarrowPrefix
                                                                               : kLaneTableWidenPrefix) +
                                            laneName_ + ": " + why);
    }
    return RouteVerdict::admit();
  }
  // Declares the conversions this lane's WIDEN / NARROW emission has no exact
  // statement for although it converts both types on their own: covers(WIDEN,
  // ...) and covers(NARROW, ...) list sources and targets, and some limits are
  // a pair (a lane that holds INT64 and converts FLOAT32, but cannot saturate
  // a FLOAT32 into INT64). `uncomputable(op, from, to)` says why, or "".
  // conversionRejection asks it after the per-type lists and answers through
  // conversionVerdict, so the outcome is the one those lists give: a SUPPLY of
  // the conversion on a lane that declared supplyUncomputableConversion(), a
  // LANE_TABLE_WIDEN / LANE_TABLE_NARROW decline otherwise.
  TensorLaneTable& conversionPairs(std::string (*uncomputable)(TensorOp op, DataType from, DataType to)) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    uncomputableConversion_ = uncomputable;
    return *this;
  }
  // conversionRejection's verdict for the conversion `which` the lane's
  // coverage does not admit.
  RouteVerdict conversionVerdict(TensorOp which, std::string text) const {
    if (suppliesUncomputableConversion_)
      return RouteVerdict::supply(RouteCause::SUPPLY_CONVERSION, routeTensorPrimitive(which), std::move(text));
    return RouteVerdict::decline(
        which == TensorOp::WIDEN ? RouteCause::LANE_TABLE_WIDEN : RouteCause::LANE_TABLE_NARROW,
        routeTensorPrimitive(which), std::move(text));
  }

  // Declares that this lane's covers(WIDEN, ...)/covers(NARROW, ...) tables
  // are a conversion-EXACTNESS statement, never a structural/device
  // limitation: a from/to pair conversionRejection() declines through them
  // (tagged by the shared kLaneTableWidenPrefix/kLaneTableNarrowPrefix
  // structural markers above -- never a per-lane or per-op rejection) makes
  // the WHOLE SLOT a native region instead of an outright decline, the exact
  // ExprLaneTable::supplyUncomputablePrecision() analog (KernelExprEmitter.h)
  // for tensor-token conversions instead of KernelExpr compute precision.
  // RowDispatchTemplates.h's suppliedTokenOf is the ONE place that reads this
  // flag, so every TensorLaneTable::conversionRejection() call site (there are
  // many: RowDispatchTemplates.h, MapTemplates.h, LossStageHooks.h,
  // IndexedWriteStageHooks.h, VisionEmbeddingMergeStageHooks.h,
  // SpatialTransformStageHooks.h, ...) gets the same outcome automatically,
  // with no per-call-site or per-op change. Declare only on a lane that
  // actually hosts native regions (LaneTableTraits::nativeRegions !=
  // nullptr / hostsNativeRegions(true)): a lane with no native-region
  // fallback at all has nowhere for such a slot to go, and must keep a plain
  // rejection -- exactly the same caveat supplyUncomputablePrecision()'s own
  // doc comment states. A lane that has not declared this capability keeps
  // returning a plain LANE_TABLE:WIDEN/LANE_TABLE:NARROW rejection, exactly
  // as before this capability existed.
  TensorLaneTable& supplyUncomputableConversion() {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    suppliesUncomputableConversion_ = true;
    return *this;
  }
  bool suppliesUncomputableConversion() const { return suppliesUncomputableConversion_; }

  TensorLaneTable& contracts(std::initializer_list<ContractSignature> signatures) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    for (const auto& signature : signatures) {
      const auto why = contractSignatureDefect(signature);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
    contracts_.insert(contracts_.end(), signatures.begin(), signatures.end());
    return *this;
  }
  // The same registration for a built tuple set (denseContractSignatures).
  TensorLaneTable& contracts(const std::vector<ContractSignature>& signatures) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    for (const auto& signature : signatures) {
      const auto why = contractSignatureDefect(signature);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
      if (std::find(contracts_.begin(), contracts_.end(), signature) == contracts_.end()) contracts_.push_back(signature);
    }
    return *this;
  }
  std::string contractRejection(const ContractSignature& signature) const {
    const auto why = contractSignatureDefect(signature);
    if (!why.empty()) return why;
    if (std::any_of(contracts_.begin(), contracts_.end(),
                    [&](const ContractSignature& offered) { return contractSatisfies(offered, signature); }))
      return "";
    return std::string(laneName_) + " CONTRACT has no exact storage/quantization/compute/accumulator/result/rounding tuple";
  }
  // Whether the lane registered exactly `signature`, its reading included: an
  // admitted request the lane offers verbatim is read the way it permits;
  // otherwise a more exact registered tuple satisfied it.
  bool offersContract(const ContractSignature& signature) const {
    return std::find(contracts_.begin(), contracts_.end(), signature) != contracts_.end();
  }
  // Declares, as table data, the operand geometry CONTRACT's EMIT statement
  // takes (ContractGeometry). Undeclared: TILES. Before seal().
  TensorLaneTable& contractGeometry(ContractGeometry geometry) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    contractGeometry_ = geometry;
    return *this;
  }
  ContractGeometry contractGeometry() const { return contractGeometry_; }
  // Whether a contraction of `geometry` operands reaches this lane's
  // CONTRACT EMIT statement: only where that statement takes exactly that
  // geometry. Every other lane EXPANDs it.
  bool emitsContract(ContractGeometry geometry) const {
    return mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT && contractGeometry_ == geometry;
  }

  TensorLaneTable& predicates(std::initializer_list<PredicateScope> scopes) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    predicateScopes_.insert(predicateScopes_.end(), scopes.begin(), scopes.end());
    return *this;
  }
  std::string predicateRejection(PredicateScope scope) const {
    if (scope == PredicateScope::ROW_UNIFORM ||
        std::find(predicateScopes_.begin(), predicateScopes_.end(), scope) != predicateScopes_.end()) return "";
    return std::string(laneName_) + " WHEN has no declared per-lane predicate region";
  }

  // Declares, as table data, the block- or affine-quantized storages `op`'s
  // EMIT statement reads directly: (container type, QuantFormat) pairs, e.g.
  // a CONTRACT that decodes INT8-held GGML_Q4_0 blocks itself
  // (TensorTokenArgs::quantFormat names the operand's format). Unlike
  // covers(op, types), an undeclared format is NOT covered: a lane reads a
  // quantized storage only where its table says so. Before seal().
  TensorLaneTable& covers(TensorOp op, std::initializer_list<std::pair<DataType, QuantFormat>> storages) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane covers storages for an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    entries_[ordinal].coveredQuant.insert(entries_[ordinal].coveredQuant.end(), storages.begin(), storages.end());
    return *this;
  }

  // `type` holding `format`: coversType(op, type) for QuantFormat::NONE, else
  // whether the table declared the (type, format) storage for `op`.
  bool coversType(TensorOp op, DataType type, QuantFormat format) const {
    if (format == QuantFormat::NONE) return coversType(op, type);
    const Entry& entry = entries_[static_cast<int>(op)];
    return std::find(entry.coveredQuant.begin(), entry.coveredQuant.end(), std::make_pair(type, format)) !=
           entry.coveredQuant.end();
  }

  // Declares, as table data, the operand storages the lane's graph holds
  // exactly (ADR-0141, operand storage): holdsInputs the storages
  // a dispatch's inputs may arrive in, holdsOutputs the storages a value the
  // lane computes may be stored as. Unlike covers(), this is about every
  // operand of the dispatch -- axes and shape operands included, for a lane
  // whose graph takes them as tensors -- not about one token's statement.
  // Empty (never declared) means every type. operandStorageRejection
  // (RowDispatchTemplates.h) reads it. Before seal().
  TensorLaneTable& holdsInputs(std::initializer_list<DataType> types) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    heldInputs_.insert(heldInputs_.end(), types.begin(), types.end());
    return *this;
  }
  TensorLaneTable& holdsOutputs(std::initializer_list<DataType> types) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    heldOutputs_.insert(heldOutputs_.end(), types.begin(), types.end());
    return *this;
  }

  bool holdsInput(DataType type) const {
    return heldInputs_.empty() || std::find(heldInputs_.begin(), heldInputs_.end(), type) != heldInputs_.end();
  }
  bool holdsOutput(DataType type) const {
    return heldOutputs_.empty() || std::find(heldOutputs_.begin(), heldOutputs_.end(), type) != heldOutputs_.end();
  }
  // Declares that a narrow floating output of storage `type`, which the
  // lane's graph does not round (holdsOutput false), is held by computing it
  // in the floating `wide` and rounding it once into storage at the island
  // boundary with the eager conversion -- when central admission proves the
  // dispatch's eager result reaches that storage through exactly that one
  // rounding (roundedOutputRejection, RowDispatch.h). The emitted value is
  // the `wide` one (laneOutputStorage); the backend makes the output the last
  // value of its island, so nothing inside the island reads it unrounded, and
  // rounds it on the way out. Whole-space lanes only. This holds a
  // contraction's output, the one emission that stores laneOutputStorage;
  // every other program kind narrows to `type` inside the island through the
  // lane's NARROW token and is not subject to it. Before seal().
  TensorLaneTable& holdsRoundedOutput(DataType type, DataType wide) {
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    roundedOutputs_.emplace_back(type, wide);
    return *this;
  }
  // The `wide` holdsRoundedOutput declared for `type`, or UNKNOWN.
  DataType roundedOutputCarrier(DataType type) const {
    for (const auto& rounded : roundedOutputs_)
      if (rounded.first == type) return rounded.second;
    return DataType::UNKNOWN;
  }
  // The type the lane's graph stores an output of storage `type` as: `type`
  // itself when held, else its holdsRoundedOutput carrier, else `type`.
  DataType laneOutputStorage(DataType type) const {
    if (holdsOutput(type)) return type;
    const DataType wide = roundedOutputCarrier(type);
    return wide == DataType::UNKNOWN ? type : wide;
  }

  // Empty when the lane provides `op`, emitted or expanded, on the active
  // admission device; otherwise why not.
  RouteVerdict legality(TensorOp op) const {
    const Entry& entry = entries_[static_cast<int>(op)];
    const RoutePrimitive primitive = routeTensorPrimitive(op);
    if (entry.mode == TensorTokenMode::SUPPLY) return supplyReason(op);
    if (entry.mode == TensorTokenMode::REJECT)
      return RouteVerdict::decline(RouteCause::PRIMITIVE_REJECTED, primitive,
                                   std::string(laneName_) + " rejects " + tensorOpName(op) + ": " + entry.rejection);
    if (entry.mode == TensorTokenMode::UNASSIGNED)
      return RouteVerdict::decline(RouteCause::PRIMITIVE_NOT_WALKED, primitive,
                                   std::string(laneName_) + " does not assign " + tensorOpName(op));
    if (entry.requirements != 0) {
      const std::string lacking = admissionDeviceLacks(entry.requirements);
      if (!lacking.empty()) {
        RouteVerdict verdict = RouteVerdict::decline(
            RouteCause::PRIMITIVE_DEVICE, primitive,
            std::string(laneName_) + " cannot emit " + tensorOpName(op) + ": " + lacking);
        const int capability = admissionDeviceLacksCapability(entry.requirements);
        if (capability >= 0) verdict.withCapability(capability);
        return verdict;
      }
    }
    if (entry.mode == TensorTokenMode::EXPAND && tensorOpExpandsStructurally(op)) {
      // The reached primitive's own verdict (a supply stays a supply, a
      // rejection names the primitive that was rejected).
      for (TensorOp reached : structuralPrimitives(op)) {
        const RouteVerdict illegal = legality(reached);
        if (!illegal.empty()) return illegal.within(std::string(laneName_) + " expands " + tensorOpName(op) + ": ");
      }
    }
    return RouteVerdict::admit();
  }

  // legality(REDUCE), then whether the lane supplies REDUCE by `monoid`.
  RouteVerdict legality(TensorOp op, ReduceMonoid monoid) const {
    RouteVerdict illegal = legality(op);
    if (illegal.empty() && op == TensorOp::REDUCE && suppliesMonoid(monoid)) illegal = supplyReason(monoid);
    return illegal;
  }

  // legality(REDUCE, monoid), then whether the lane's emitted REDUCE folds
  // `monoid` over the bound `accumulator` (monoidTypeRejection).
  //
  // On an active device whose float comparisons are not IEEE-exact
  // (DeviceProfile.h's FloatEnvironment; activeDeviceComparisonsFlush), an
  // emitted MAX / MIN / ARGMAX / ARGMIN fold that may compare float operands
  // compares in the lane's library primitive, which the central bit-pattern
  // comparisons never reach: it declines -- unless the lane declares that its
  // fold decides those comparisons on bit patterns itself
  // (comparesFloatFoldsOnBits). The operands such a fold compares
  // are the pass map's values, held in the bound compute type the lane
  // reports as `accumulator` -- for an index monoid too: ReduceContract binds
  // an index reduction's accumulator to its input's (aggregated) type, and a
  // map onto an integer compute converts before the fold, so an integer
  // `accumulator` folds integers, exactly. A lane that reports no accumulator
  // (UNKNOWN) cannot show its fold compares integers, so it declines with the
  // float case. An EXPANDed REDUCE folds through the walk's own combine and
  // pick graphs, whose comparisons are decided on bit patterns.
  // `nanFirst` (ReducePass::nanFirst) is the NaN rule of the pass being admitted: a NaN-first MAX / MIN needs a library
  // fold that keeps the first NaN (LibraryNanRule::FIRST_NAN_EXACT); every other pass is unchanged. `mapDropsNaN`:
  // the pass's map replaces every NaN (reduceMapDropsNaN), so its fold meets none.
  RouteVerdict legality(TensorOp op, ReduceMonoid monoid, DataType accumulator, bool nanFirst = false,
                        bool mapDropsNaN = false) const {
    RouteVerdict illegal = legality(op, monoid);
    if (illegal.empty() && op == TensorOp::REDUCE)
      illegal = monoidTypeRejection(monoid, accumulator, nanFirst, mapDropsNaN);
    const bool comparesFloats = accumulator == DataType::UNKNOWN || elementTypeInfo(accumulator).isFloat();
    if (illegal.empty() && op == TensorOp::REDUCE && mode(TensorOp::REDUCE) == TensorTokenMode::EMIT &&
        (monoid == ReduceMonoid::MAX || monoid == ReduceMonoid::MIN || monoid == ReduceMonoid::ARGMAX ||
         monoid == ReduceMonoid::ARGMIN) &&
        comparesFloats && !foldComparesOnBits_ && activeDeviceComparisonsFlush())
      illegal = std::string(laneName_) + " REDUCE " + reduceMonoidName(monoid) +
                " compares " + (accumulator == DataType::UNKNOWN ? std::string("operands of unreported type")
                                                                 : std::string(elementTypeInfo(accumulator).name)) +
                " in its library fold, and the device's float comparisons are not IEEE-exact";
    // ADR-0180: an admitted emitted fold the library computes in its own order (declared library semantics
    // with nativeFoldOrder false over a floating SUM / PROD) passed reduceMonoidLegality only under the
    // reassociated-folds permission, so it is admitted with the REASSOCIATED property, never as exact.
    if (illegal.empty() && op == TensorOp::REDUCE && mode(TensorOp::REDUCE) == TensorTokenMode::EMIT &&
        librarySemantics_ && !semantics_.nativeFoldOrder && reduceMonoidAssociationSensitive(monoid, accumulator))
      return RouteVerdict::admitReassociated();
    return illegal;
  }

  // The admission answer of one fold of a REDUCE call by `monoid` over `accumulator`. `expanded`: the
  // call's own REDUCE folds through the central combine / pick graphs (reduceExpands) and never reaches
  // the lane's library REDUCE, so only legality(REDUCE, monoid) -- the token's mode and a native supply of
  // the monoid -- decides it. An emitted call also meets everything the lane's library fold decides: the
  // association supply, per-monoid coverage and library semantics, and the device's float comparisons
  // (the 3-argument legality).
  RouteVerdict foldLegality(ReduceMonoid monoid, DataType accumulator, bool expanded, bool nanFirst = false,
                            bool mapDropsNaN = false) const {
    return expanded ? legality(TensorOp::REDUCE, monoid)
                    : legality(TensorOp::REDUCE, monoid, accumulator, nanFirst, mapDropsNaN);
  }

  // The DataType of one carried LOOP/WHEN operand or round/branch result,
  // through the lane's declareValueType registration: the single accessor
  // apply()'s carry-type rule (carryTypedBody) reads every carried slot's
  // declared and produced type through, lane-generically (no lane-name
  // switch).
  DataType valueType(const Lane& lane, const Value& value) const {
    if (valueTypeStatement_ == nullptr) {
      const std::string message =
          std::string(laneName_) + " emits LOOP/WHEN with no declareValueType accessor registered";
      THROW_EXCEPTION(message.c_str());
    }
    return valueTypeStatement_(lane, value);
  }

  // Wraps a LOOP/WHEN token's body (ADR-0141 carry-type rule): every carried
  // slot's declared type is its own operand's type at entry -- LOOP carries
  // args.operands (Emitter::loop, KernelTemplates.h); WHEN carries
  // args.operands[1 ..], since operand 0 is the condition (Emitter::when,
  // which pushes `condition` before the carried values). A round/branch
  // result whose type differs from its slot's declared type always throws,
  // naming the lane, the slot index and both types -- before the lane's own
  // LOOP/WHEN statement (NVRTC/PTX JIT SIMT repeat()/conditional(), Vulkan's
  // vulkanTensorLoop/vulkanBranch, Triton's tokenLoop/tokenWhen, StableHLO's
  // stableHloLoop/stableHloWhen, ...) ever sees the carry, so every lane's own
  // "a carried type changed" check can only fire on a genuine template bug.
  // This never attempts a WIDEN-and-retry: WIDEN (KernelTemplates.h:102)
  // always produces the lane's bound compute type, never a type the caller
  // can dictate, so a WIDEN could only ever "fix" a mismatch by coincidence
  // (when the declared slot type happens to already be the bound compute
  // type) and would otherwise still need this same throw. No template in the
  // catalog relies on that coincidence today (carryTypeWideningProbeGroup2Cases,
  // the admitted-row trace covering PoolingTemplates.h's scan()/
  // emitPoolingStage, ScanTemplates.h's emitRecurrentScanProgram and
  // RandomStageHooks.h's repeat(), never reaches a declared/produced
  // mismatch here: every one of those bodies already converts its carried
  // result to its own slot's declared type before returning), so a mismatch
  // reaching this point is unconditionally a template bug to fix at the
  // source, never a legitimate widen to authorize.
  typename TensorTokenArgs<Value>::Body carryTypedBody(Lane& lane, const TensorTokenArgs<Value>& args) const {
    const size_t skip = args.op == TensorOp::WHEN ? 1u : 0u;
    std::vector<DataType> declared;
    declared.reserve(args.operands.size() - skip);
    for (size_t i = skip; i < args.operands.size(); ++i) declared.push_back(valueType(lane, args.operands[i]));
    const typename TensorTokenArgs<Value>::Body body = args.body;
    const TensorOp op = args.op;
    const char* laneName = laneName_;
    return [this, &lane, body, declared, op, laneName](const std::vector<Value>& carried,
                                                        const Value& round) -> std::vector<Value> {
      std::vector<Value> result = body(carried, round);
      // A carried-arity mismatch is reported by loop()/when()'s own count
      // check right after apply() returns; nothing to convert here.
      if (result.size() != declared.size()) return result;
      for (size_t i = 0; i < result.size(); ++i) {
        const DataType from = valueType(lane, result[i]);
        if (from != declared[i]) {
          const std::string message = std::string(laneName) + " " + tensorOpName(op) + " carried slot " +
                                      std::to_string(i) + " out as " + elementTypeInfo(from).name +
                                      ", declared " + elementTypeInfo(declared[i]).name;
          THROW_EXCEPTION(message.c_str());
        }
        // The slot's element type holds; the lane's presentation of it
        // (declareCarryPresentation), against the slot the round received.
        if (carryPresentationStatement_ != nullptr && i < carried.size())
          result[i] = carryPresentationStatement_(lane, result[i], carried[i]);
      }
      return result;
    };
  }

  std::vector<Value> apply(Lane& lane, const TensorTokenArgs<Value>& args) const {
    if (args.op == TensorOp::CONTRACT) {
      const auto why = contractRejection(args.contract);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
    if (args.op == TensorOp::WHEN) {
      const auto why = predicateRejection(args.predicateScope);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
    if (!args.rounds.empty() && (args.op != TensorOp::LOOP || args.rounds.size() != 1 || !runtimeLoopRounds_)) {
      const std::string message = std::string(laneName_) + " " + tensorOpName(args.op) +
                                  " carries a run-time trip count the lane does not lower (ADR-0194)";
      THROW_EXCEPTION(message.c_str());
    }
    const Entry& entry = entries_[static_cast<int>(args.op)];
    noteEmittedTensorOp(tensorOpName(args.op), entry.mode != TensorTokenMode::EMIT);
    if (args.op == TensorOp::READ && entry.mode == TensorTokenMode::EXPAND) return {expandRead(lane, args)};
    if (entry.mode != TensorTokenMode::EMIT) {
      const std::string message = std::string(laneName_) + " has no statement for " + tensorOpName(args.op);
      THROW_EXCEPTION(message.c_str());
    }
    // HALVING_LOOP carries its operands through its levels exactly as LOOP
    // does: its body takes the lower then the upper halves (2k values), and
    // result i returns into slot i, whose round value is lower half i.
    if ((args.op == TensorOp::LOOP || args.op == TensorOp::WHEN || args.op == TensorOp::HALVING_LOOP) && args.body) {
      TensorTokenArgs<Value> typed = args;
      typed.body = carryTypedBody(lane, args);
      return entry.statement(lane, typed);
    }
    return entry.statement(lane, args);
  }

  // READ from the lane's PERMUTE / PREFIX / RESHAPE (READ's contract above):
  // the input's elements taken in `order` -- its axes reversed for 'f', then
  // flattened in C order -- the first Π kept of them, laid out in kept in
  // `order` (a reshape to the reversed kept, its axes reversed back, for 'f').
  // A whole-tensor read of an input already of shape kept is the input itself
  // in either order; a read of every element flattens without a prefix.
  Value expandRead(Lane& lane, const TensorTokenArgs<Value>& args) const {
    const std::vector<LongType> kept = readKept(args.shape, args.scales);
    LongType count = 1;
    for (LongType extent : kept) count *= extent;
    LongType elements = -1;
    if (args.hasSource) {
      elements = 1;
      for (LongType extent : args.source) elements *= extent;
    }
    const std::string why = prefixRejection(count, args.source, args.order, args.hasSource);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    const auto token = [&](TensorTokenArgs<Value> primitive) {
      std::vector<Value> values = entries_[static_cast<int>(primitive.op)].statement(lane, primitive);
      if (values.size() != 1) {
        const std::string message = std::string(laneName_) + " " + tensorOpName(primitive.op) + " returned " +
                                    std::to_string(values.size()) + " values";
        THROW_EXCEPTION(message.c_str());
      }
      return values[0];
    };
    const auto permute = [&](std::vector<Value> operands, char order) {
      TensorTokenArgs<Value> primitive;
      primitive.op = TensorOp::PERMUTE;
      primitive.operands = std::move(operands);
      primitive.stream = args.stream;
      primitive.type = args.type;
      primitive.order = order;
      return token(std::move(primitive));
    };
    const auto reshape = [&](const Value& value, std::vector<LongType> shape) {
      TensorTokenArgs<Value> primitive;
      primitive.op = TensorOp::RESHAPE;
      primitive.operands = {value};
      primitive.shape = std::move(shape);
      return token(std::move(primitive));
    };
    // A lane whose statements broadcast numpy-style right-aligns ranks, so an
    // input that is `kept` without its leading size-1 axes already is the
    // read: a rank-only RESHAPE would cut it off from its consumer (oneDNN
    // Graph partitions a StaticReshape bias apart from its MatMul's Add).
    bool rightAligned = false;
    if (!presentsBroadcast_ && args.hasSource && args.source.size() < kept.size()) {
      const size_t lead = kept.size() - args.source.size();
      rightAligned = std::equal(args.source.begin(), args.source.end(), kept.begin() + static_cast<std::ptrdiff_t>(lead)) &&
                     std::all_of(kept.begin(), kept.begin() + static_cast<std::ptrdiff_t>(lead),
                                 [](LongType extent) { return extent == 1; });
    }
    Value value;
    if (args.hasSource && (args.source == kept || rightAligned)) {
      value = permute({}, 'c');
    } else {
      TensorTokenArgs<Value> prefix;
      prefix.op = TensorOp::PREFIX;
      prefix.operands = {permute({}, args.order)};
      prefix.bound = elements == count ? -1 : count;
      value = token(std::move(prefix));
      if (args.order == 'f') {
        value = permute({reshape(value, std::vector<LongType>(kept.rbegin(), kept.rend()))}, 'f');
      } else {
        value = reshape(value, kept);
      }
    }
    if (presentsBroadcast_ && kept != args.shape) {
      TensorTokenArgs<Value> broadcast;
      broadcast.op = TensorOp::BROADCAST;
      broadcast.operands = {value};
      broadcast.shape = args.shape;
      value = token(std::move(broadcast));
    }
    return value;
  }

 private:
  const char* boxPrefixOnly_ = nullptr;
  bool presentsBroadcast_ = false;
  bool suppliesUncomputableConversion_ = false;  // supplyUncomputableConversion() declaration
  std::string (*uncomputableConversion_)(TensorOp, DataType, DataType) = nullptr;  // conversionPairs() declaration
  ContractGeometry contractGeometry_ = ContractGeometry::TILES;
  std::vector<ContractSignature> contracts_;
  std::vector<PredicateScope> predicateScopes_;
  struct Entry {
    TensorTokenMode mode = TensorTokenMode::UNASSIGNED;
    Statement statement = nullptr;
    const char* rejection = nullptr;
    // The vendor op emit() named for `statement`; the table's own copy, so the name lives as long as the table.
    std::string vendorOp;
    DeviceCapabilityMask requirements = 0;
    std::vector<DataType> covered;
    // uncovered(): types `covered` leaves out, each with the reason uncoveredConversion reports.
    std::vector<std::pair<DataType, std::string>> uncoveredReasons;
    std::vector<std::pair<DataType, QuantFormat>> coveredQuant;
    // Per-DtypeClass capability (dtypeDomain()/dtypeDomainOf() above); every
    // entry defaults to DtypeDomainMode::UNDECLARED.
    DtypeDomainEntry domains[kDtypeClassCount]{};
    // Classified by presentsWholeTensors()/presentsPositions().
    bool presentation = false;
    // An optional token (PAD) the lane declared absent at seal().
    bool optional = false;
  };

  TensorLaneTable& classifyPresentation(std::initializer_list<TensorOp> tokens, const char* reason) {
    for (TensorOp op : tokens) {
      if (entries_[static_cast<int>(op)].mode != TensorTokenMode::UNASSIGNED) continue;
      Entry& entry = assign(op, TensorTokenMode::REJECT);
      entry.rejection = reason;
      entry.presentation = true;
    }
    return *this;
  }

  Entry& assign(TensorOp op, TensorTokenMode mode) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kTensorOpCount) THROW_EXCEPTION("tensor lane assigns an unknown token");
    if (sealed_) THROW_EXCEPTION("tensor lane table is already sealed");
    Entry& entry = entries_[ordinal];
    if (entry.mode != TensorTokenMode::UNASSIGNED) {
      const std::string message = std::string("tensor lane assigns ") + tensorOpName(op) + " twice";
      THROW_EXCEPTION(message.c_str());
    }
    entry.mode = mode;
    return entry;
  }

  ValueTypeStatement valueTypeStatement_ = nullptr;
  CarryPresentationStatement carryPresentationStatement_ = nullptr;
  std::array<Entry, kTensorOpCount> entries_{};
  std::array<const char*, kReduceMonoidCount> monoidSupply_{};
  std::array<std::vector<DataType>, kReduceMonoidCount> monoidTypes_{};
  std::vector<DataType> heldInputs_;
  std::vector<DataType> heldOutputs_;
  std::vector<std::pair<DataType, DataType>> roundedOutputs_;
  LibraryReduceSemantics semantics_{};
  bool librarySemantics_ = false;
  DataType foldCarrier_ = DataType::UNKNOWN;
  std::array<bool, kReduceMonoidCount> foldsInAccumulator_{};
  bool foldComparesOnBits_ = false;  // comparesFloatFoldsOnBits() declaration
  const char* laneName_ = "";
  bool sealed_ = false;
  bool ablated_ = false;
  bool delegatingVendorOps_ = false;  // delegatingVendorOps() declaration
  bool wholeSpaceNormReady_ = false;  // wholeSpaceNormReady() declaration
  bool runtimeLoopRounds_ = false;    // runtimeLoopRounds() declaration
  bool storageBitsTake_ = false;      // storageBitsTake() declaration
};

// A per-position lane's presentation classification (TensorLaneTable::
// presentsPositions): READ is its own strided load and OFFSET/BELOW its own
// index arithmetic, so it never builds them from PERMUTE / PREFIX / IOTA.
// Shared by every per-position lane (NVRTC/PTX JitSimtLane, Vulkan, Triton).
// Before seal().
template <typename Lane>
TensorLaneTable<Lane>& rejectWholeTensorPositionalOps(TensorLaneTable<Lane>& table, const char*, const char*) {
  return table.presentsPositions();
}

// The association an expanded CONTRACT reproduces, as data (ADR-0141 M4).
// Unlike ReduceOrder, SERIAL_FMA has no tree-merge choice: a GEMM K-loop
// keeps exactly one running accumulator, folding the K axis in strictly
// increasing order, so the only datum an invocation gives is how many K
// elements one LOOP round folds. `tile` of 1 is a scalar FMA round; a wider
// `tile` lets a round fold more than one K element (e.g. a vectorized
// multiply-add-reduce) before the LOOP carries the accumulator to the next
// round. There is no `blocks`: a SERIAL_FMA K-loop runs on one thread/lane's
// own accumulator, never split across a grid the way a REDUCE's tree is.
struct ContractOrder {
  LongType tile = 1;
  // The K-loop EXPANDs the contraction (SERIAL_FMA) even on a lane whose
  // table EMITs CONTRACT. Set only by the dispatcher (RowDispatch.h's
  // dispatchExpandsContract): native's strict ascending-K order is required
  // (MatmulContract::kind == SERIAL_FMA), or the lane's CONTRACT statement
  // does not cover the operand / accumulator types on the target device
  // (TensorLaneTable::covers, intersected with DeviceProfile::matrixUnitTypes
  // unless the lane declares LaneTableTraits::contractEmitsOutsideMatrixUnit).
  bool expand = false;
  // When true on an expanded ROW_LANES contraction (tile == stage.lanes > 1),
  // each cooperating invocation accumulates its own strided K slice in registers
  // across all rounds and emits a single REDUCE_SUM after the K-loop instead of
  // reducing every round. Only set for unconstrained TILED_DOT contractions.
  bool laneAccumulated = false;
  std::vector<ContractSignature> signatures;
};

namespace kernel_templates {

inline std::string nativeOrderOf(const KernelSpec& row, LongType count, ReduceLaunch launch, const char* slice,
                                 ReduceOrder& order) {
  if (row.reduceBlock.tiers.empty()) return row.name + " states no reduction block to fold in";
  const ReduceBlock block = resolveReduceBlock(row.reduceBlock, count, launch);
  if (block.lanes == 0)
    return row.name + " folds in a block of " + std::to_string(block.threads) +
           " threads, which is not a power of two and does not cover the " + std::to_string(count) + "-element " +
           slice;
  order = ReduceOrder{block.lanes, block.group, block.blocks};
  return "";
}

}  // namespace kernel_templates

// The order every lane that reproduces the native association folds the
// contract's slices in (fills `order`; otherwise why none does): the row's
// block (ReduceBlock.h), across its grid when the reduction covers every axis,
// where NDArray::reduceAlongDimension takes the scalar kernel (getReduceDims).
inline std::string nativeReduceOrder(const ReduceContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  bool grid = contract.axes.size() == contract.inputShapes.at(0).size();
  if (contract.row->reduceBlock.gridWhenSingleOutput) {
    LongType outputs = 1;
    for (LongType dim : contract.outputShape) outputs *= dim;
    grid = outputs == 1;
  }
  return kernel_templates::nativeOrderOf(*contract.row, contract.count,
                                        grid ? ReduceLaunch::GRID : ReduceLaunch::BLOCK, "slice", order);
}

// The order of a normalization's row kernel: one block per row. A WINDOWED
// normalization (NormProgram::windowed: lrn, lrn_bp) folds each position's own
// window by ONE thread, sequentially and in ascending position order on both
// natives (helpers/cpu/lrn.cpp, helpers/cuda/lrn.cu's lrnKernel / lrnBPKernel):
// there is no block tree to resolve, only the serial chain {1, 1, 1}, the same
// on every lane and for every window.
inline std::string nativeNormOrder(const NormContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (program.windowed) {
    order = ReduceOrder{1, 1, 1, 0};
    return "";
  }
  return kernel_templates::nativeOrderOf(*contract.row, contract.count, ReduceLaunch::BLOCK, "row", order);
}

// The order a ROW-STATISTICS LOSS (NormProgram::rowFolds: distillation_kl_loss) folds its
// ROWS in: one block (kdLossKernel, helpers/cuda/distillation_kl_loss.cu) whose threads
// stride over the rows and merge by the warp trees, distillationLossBlock's width for the row
// count -- the association native CPU folds through too (helpers/cpu/distillation_kl_loss.cpp via
// RowBlockFold.h), so a streaming lane agrees with both natives bit-for-bit. Its gradient folds no rows.
inline std::string nativeNormRowsOrder(const NormContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (!program.hasRowFolds()) return contract.row->name + " states no fold of its rows";
  LongType elements = 1;
  for (const LongType d : contract.inputShape) elements *= d;
  const LongType rows = contract.count > 0 ? elements / contract.count : 0;
  const ReduceBlock block = resolveReduceBlock(distillationLossBlock(), rows, ReduceLaunch::BLOCK);
  if (block.lanes == 0)
    return contract.row->name + " folds its rows in a block of " + std::to_string(block.threads) +
           " threads, which is not a power of two and does not cover the " + std::to_string(rows) + " rows";
  order = ReduceOrder{block.lanes, block.group, block.blocks};
  return "";
}

// The order a loss-reduction row folds its streamed passes in: the SAME GRID
// resolution nativeReduceOrder declares for a whole-array REDUCE, and the
// SAME one native CUDA's own getReduceDims (execution/cuda/LaunchDims.cu)
// actually launches with once contract.count crosses reduceKernelBlock()'s
// grid threshold -- kernelspec::resolveReduceBlock(reduceKernelBlock(),
// count, GRID), via this function's own nativeOrderOf call below, never a
// loss-local re-derivation of that association. A loss row's per-pass fold
// (admitStreamedLossReduction/emitStreamedLossReductionPasses) folds
// program.passes through the SAME shared gridPass/fold templates
// (KernelTemplates.h's gridPass, runStreamedPasses) a plain REDUCE row's GRID
// fold already uses, with the SAME fixed ascending cross-block ticket merge
// (ADR-0146) a REDUCE row's own GRID fold already relies on.
//
// LOSS_REDUCTION's own stage planner (LossStageHooks.h's familyStages) now
// splits that per-pass fold into appendFoldStages' same GRID publish/merge
// KernelStages reduceStagesOf gives a plain REDUCE row (one KernelStage per
// pass, rows == order.blocks, plus a rows == 1 merge stage), so this
// function's real declared GRID order reaches every lane, never a lesser,
// re-derived BLOCK order -- admitStreamedLossReduction below no longer
// declines order.blocks > 1. emitFamilyStage's stage.part == 0 branch runs
// kernel_templates::runStreamedPasses (hence gridPass) in full on every one
// of those KernelStages, publish or merge alike -- exactly the call
// RowDispatchTemplates.h's own REDUCE case makes once per KernelStage before
// its `if (stage.publishes()) return;` -- so a lane with a gridPrograms hook
// (JitSimtLane's Ptx/Nvrtc realizations, VulkanOpLowerings) and a lane
// without one (gridPass's sequential e.loop fallback) both reach the SAME
// already-proven-correct fold on every dispatched KernelStage; only the
// merge stage's own call result is kept (stored into the family's finished-
// pass scratch buffer), a publish stage's identical result is discarded. A
// row's reduceBlock spec still selects the fold's lane/group width (how many
// elements one internal loop iteration folds at once); the block-count half
// of the launch is the one native CUDA's real grid uses.
inline std::string nativeLossOrder(const LossReductionContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  return kernel_templates::nativeOrderOf(*contract.row, contract.count, ReduceLaunch::GRID, "slice", order);
}

// The thread cap native CPU's threaded whole-array reduction partitions under:
// loops/cpu/reduce/reduce_same.hpp:68 (and its reduce_float/_bool/_long
// siblings) clamp `maxThreads = sd_min<int>(64, env_maxThreads())` before
// samediff::Threads::parallel_for resolves
// ThreadsHelper::numberOfThreads(maxThreads, count) (Threads.cpp:449). Every
// host chunk-partition rule (nativeCpuReduceOrder, nativeCpuLossOrder,
// nativeCpuNormOrder, hostMapOrder, einsumFoldChunks) and every compiled-kernel
// cache key that bakes the resulting `chunks` reads THIS function, so the
// partition and the key can never disagree.
inline int nativeCpuReduceThreadCap() { return std::min<int>(64, sd::env_maxThreads()); }

// The order native CPU's threaded whole-array reduction (loops/cpu/reduce/
// reduce_float.hpp's ReduceFloatFunction-family execScalar 5-arg overload --
// same shape in reduce_same.hpp/_bool.hpp/_long.hpp) folds a CPU-MLIR lane's
// row in: `chunks` CONTIGUOUS partials, the exact count
// samediff::ThreadsHelper::numberOfThreads(min(64, env_maxThreads()), count)
// resolves to, merged left to right (LINEAR, not a tree). This is the path
// only when every axis of the data operand is reduced (GRID, the same test
// nativeReduceOrder above uses): NDArray::reduceAlongDimension and
// reduceNumber special-case that to samediff::Threads::parallel_for directly,
// skipping exec()'s TAD machinery entirely. A partial-axis (BLOCK) reduction
// instead folds each output's own slice with one sequential accumulator,
// threaded only across outputs (helpers/Loops.h's reduceExec*/reduceDefault)
// -- already bit-exact against {lanes:1, group:1, blocks:1, chunks:0} (every
// lane's existing sequential fold), so this never sets `chunks` there, and a
// caller may always use the returned order once this returns "".
//
// env_maxThreads() is a runtime knob, not a shape: a caller that bakes
// `chunks` into a compiled kernel (CPU-MLIR's unrolled per-chunk folds) must
// fold its resolved value into that kernel's cache key the same way a shape
// change already is, or a later run under a different cap replays a stale
// partition.
inline std::string nativeCpuReduceOrder(const ReduceContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  order = ReduceOrder{1, 1, 1, 0};
  // SummaryStatsReduce::execScalar (summarystatsreduce.cpp) is an ordered
  // serial Welford fold, not ReduceFloatFunction's threaded scalar sum.
  const ReduceProgram program = reduceProgramOf(contract);
  if (!program.ok()) return program.error;
  for (const ReducePass& pass : program.passes)
    if (pass.monoid == ReduceMonoid::MOMENTS) return "";
  if (contract.inputShapes.empty()) return "";
  const bool wholeArray = contract.axes.size() == contract.inputShapes.at(0).size();
  if (!wholeArray) return "";
  const int resolved =
      samediff::ThreadsHelper::numberOfThreads(nativeCpuReduceThreadCap(), static_cast<uint64_t>(contract.count));
  if (resolved > 1) order.chunks = resolved;
  return "";
}

// The native-CPU counterpart of nativeCpuReduceOrder, for a LOSS_REDUCTION
// row. "Declares a reduceBlock" does NOT discriminate here the way it does
// for NORM: every one of the 10 current loss rows (mean_sqerr/absolute_
// difference/hinge/huber/log loss and their _grad) declares the same
// GENERIC .reduceBlock(reduceKernelBlock()) -- there is no loss-side
// counterpart of NormAuthoredSpec/a fused native row kernel to distinguish
// against. Their one shared native implementation (generic/loss/*.cpp) folds
// ONLY through NDArray::reduceNumber(reduce::Sum/CountNonZero) over the
// whole predictions tensor and reduceAlongDimension(reduce::Sum) for the
// weights-broadcast axes -- the SAME generic per-TAD engine
// nativeCpuReduceOrder above describes for a plain REDUCE row, never a
// dedicated per-row kernel that resolves this row's declared block. So this
// reuses nativeCpuReduceOrder's own whole-array formula directly instead of
// nativeOrderOf's tree: contract.count is always the whole-tensor Sum/
// CountNonZero's element count (LossReductionContract.h's own doc: "Elements
// folded by each whole-tensor pass"), so native CPU always takes the
// `chunks` branch (never the partial-axis sequential one), the identical
// samediff::ThreadsHelper::numberOfThreads(min(64, env_maxThreads()), count)
// CONTIGUOUS-partials-merged-LINEARLY association every lane must reproduce.
// (Eager CUDA's own reduceNumber uses GRID, LaunchDims.cu:677-678 -- the same
// resolveReduceBlock(..., GRID) nativeLossOrder above now declares for every
// device-block lane (ADR-0141/ADR-0146), so that pairing is unified. This
// function governs native CPU and its own compiled lanes only, which never
// run a CUDA-style block/grid at all; it keeps its own CONTIGUOUS-chunks-
// merged-LINEARLY formula regardless, so there is no CPU-side GRID to match
// and no divergence left open here.)
inline std::string nativeCpuLossOrder(const LossReductionContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  order = ReduceOrder{1, 1, 1, 0};
  if (contract.count <= 0) return "";
  const int resolved =
      samediff::ThreadsHelper::numberOfThreads(nativeCpuReduceThreadCap(), static_cast<uint64_t>(contract.count));
  if (resolved > 1) order.chunks = resolved;
  return "";
}

// nativeCpuLossOrder's counterpart for a NORM row, with one necessary gate
// nativeCpuLossOrder does not need: a row-authored NORM program
// (NormAuthoredSpec::present(), NormContract.h) composes its row reduction
// from the SAME generic NDArray::reduceAlongDimension engine a plain REDUCE
// row uses (nativeCpuReduceOrder above), through NDArray-level arithmetic,
// never a dedicated per-row kernel that itself resolves this row's declared
// block -- UNLESS the row's own NormAuthoredSpec::nativeRowKernel says
// otherwise (KernelSpec.h). rms_norm_bp, softmax_bp and log_softmax_bp were
// exactly this composite case (helpers/impl/rms_norm_backward.cpp's
// meanSquared/dot, softmax_bp's/log_softmax_bp's sum_axis); their native CPU
// helpers are now migrated onto dedicated per-row kernels
// (helpers/cpu/rms_norm_backward.cpp, helpers/cpu/softmax_bp.cpp,
// helpers/cpu/log_softmax_bp.cpp) that fold through
// kernelspec::resolveReduceBlock(this row's declared reduceBlock()) via
// RowBlockFold.h, so their rows set nativeRowKernel = true and fall through
// to the same tree resolution every CLOSED NormExpansion row's native CPU
// helper (rms_norm.cpp, layer_norm.cpp, and softmax/log_softmax's
// SoftmaxNumerics.h) already uses below. A normAuthored row that has NOT
// been migrated (nativeRowKernel still false) keeps returning the default,
// untreed order: migrating one onto the tree means replacing that composite
// implementation with a hand-fused row kernel first, not merely flipping
// this flag.
// Whether a NORM row's native CPU helper folds its rows through a dedicated
// per-row kernel (the tree nativeOrderOf resolves from the row's reduceBlock)
// rather than composing them from the generic NDArray::reduceAlongDimension
// engine. Closed expansions are dedicated kernels except those whose native op
// is that composite: l2_normalize (llm_norm_moe_ops.cpp, reduce::Sum of x*x),
// adjust_contrast/adjust_contrast_v2 (adjust_contrast.cpp, reduce::Mean) and
// layer_norm_bp (generic/nn/layer_norm.cpp, reduce::Mean and
// varianceAlongDimension; fused_layer_norm_bp is the row kernel).
inline bool normRowHasNativeRowKernel(const KernelSpec& row) {
  if (row.normAuthored.present()) return row.normAuthored.nativeRowKernel;
  switch (row.normExpansion) {
    case NormExpansion::LAYER_NORM_BP:
    case NormExpansion::L2_NORMALIZE:
    case NormExpansion::ADJUST_CONTRAST:
    case NormExpansion::ADJUST_CONTRAST_V2: return false;
    default: return true;
  }
}

inline std::string nativeCpuNormOrder(const NormContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  order = ReduceOrder{1, 1, 1, 0};
  if (contract.row == nullptr) return "";
  // A windowed normalization's per-position window is folded serially by one
  // thread on the host as on the device (nativeNormOrder).
  if (normProgramOf(*contract.row, static_cast<int>(contract.params.size())).windowed) return "";
  if (!normRowHasNativeRowKernel(*contract.row)) {
    // The generic engine nativeCpuReduceOrder describes: one sequential
    // accumulator per slice, or threaded contiguous chunks merged linearly when
    // every axis is reduced.
    if (contract.axes.size() != contract.inputShape.size() || contract.count <= 0) return "";
    const int resolved =
        samediff::ThreadsHelper::numberOfThreads(nativeCpuReduceThreadCap(), static_cast<uint64_t>(contract.count));
    if (resolved > 1) order.chunks = resolved;
    return "";
  }
  if (contract.row->reduceBlock.tiers.empty()) return "";
  return kernel_templates::nativeOrderOf(*contract.row, contract.count, ReduceLaunch::BLOCK, "row", order);
}

// Which native association a lane's EXPANDed REDUCE reproduces: the device
// block tree (CUDA's ReduceBlock, nativeReduceOrder and its siblings) or the
// host thread-range chain (nativeCpuReduceOrder). A lane that EMITs REDUCE
// with its own primitive never reads it.
enum class LaneFoldOrder : uint8_t { DEVICE_BLOCK = 0, HOST_CHUNKS = 1 };

// The association this artifact's own native ops fold in, for a lane whose
// execution target is the artifact's (the reference lanes, Triton):
//   - The CUDA artifact's native ops run CUDA's block tree.
//   - The descriptor artifacts' native ops run the block tree too. DeclarableOp::execute routes
//     them to executeOnDescriptorArtifact (DeclarableOp.cpp), under the same
//     (SD_VULKAN && HAVE_VULKAN) || SD_TPU test used here; keep the two in step.
//       - Vulkan: VulkanEagerExecutor runs the Vulkan lane (spirvLaneTableTraits: DEVICE_BLOCK).
//       - TPU: TpuEagerExecutor lowers through StableHloGraphLowering. The StableHLO lane
//         EXPANDs REDUCE with the default DEVICE_BLOCK order.
//   - Every other artifact's native ops run native CPU's thread-range chain.
// A lane that folds with its own primitive, or always runs one fixed device,
// declares its order itself. Decided at compile time: lanes register during
// static initialization, where no device driver probe may run.
constexpr LaneFoldOrder nativeArtifactFoldOrder() {
#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
  return LaneFoldOrder::DEVICE_BLOCK;
#else
  return LaneFoldOrder::HOST_CHUNKS;
#endif
}

// The order a streaming lane folds parameter gradient k's slices in (the
// positions one gradient element sums, normParamOutputSumCount of them), on
// the device block tree (DEVICE_BLOCK) or the host thread-range chain
// (HOST_CHUNKS), as the row's native op sums it:
//   - A row with a native row kernel (fused_layer_norm_bp: helpers::
//     layerNormBackward) sums the gradient in its own parameter kernel on both
//     natives: kernelspec::layerNormParamChunks' declared chunk count over the
//     summed positions, `chunks` CONTIGUOUS ranges summed independently and
//     merged LINEARLY in ascending chunk order (ReduceBlock.h) --
//     helpers/cuda/layer_norm.cu's layerNormParamPartialKernel /
//     layerNormParamFinalKernel and helpers/cpu/layer_norm.cpp's columnFunc.
//     A small count (chunks <= 1) is the unchunked single fold (chunks 0).
//   - A composite row (normRowHasNativeRowKernel false: layer_norm_bp, whose
//     generic/nn/layer_norm.cpp sums dLdg and dLdb with NDArray::
//     reduceAlongDimension(reduce::Sum) over every axis but the channel)
//     takes the generic reduce engine's order for that partial-axis
//     reduction, as nativeReduceOrder / nativeCpuReduceOrder state it: on the
//     device the row's block (ReduceBlock.h) over each gradient element's
//     slice, one BLOCK per slice (the channel axis is never summed, so the
//     scalar GRID kernel never runs); on the host one sequential accumulator
//     per slice.
inline std::string nativeNormParamOrder(const NormContract& contract, int k, LaneFoldOrder fold,
                                        ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (!program.ok()) return program.error;
  if (k < 0 || k >= static_cast<int>(program.paramOutputs.size()))
    return contract.row->name + " has no parameter gradient " + std::to_string(k);
  const LongType count = normParamOutputSumCount(contract, program.paramOutputs[k]);
  order = ReduceOrder{1, 1, 1, 0};
  if (!normRowHasNativeRowKernel(*contract.row)) {
    if (fold == LaneFoldOrder::HOST_CHUNKS) return "";
    return kernel_templates::nativeOrderOf(*contract.row, count, ReduceLaunch::BLOCK, "parameter-gradient slice",
                                           order);
  }
  const LongType chunks = kernelspec::layerNormParamChunks(count);
  if (chunks > 1) order.chunks = chunks;
  return "";
}

// Whether parameter gradient k's order (nativeNormParamOrder) folds more than
// one chunk: only a row with a native row kernel chunks its gradients, by the
// count alone, on either fold order.
inline bool normParamOrderCanChunk(const KernelSpec& row, LongType count) {
  return normRowHasNativeRowKernel(row) && kernelspec::layerNormParamChunks(count) > 1;
}

// Lane-wide table data, declared once beside the two tables (RowDispatch.h
// reads it; no lane passes it per call). `wholeSpace`: each lane value holds
// a whole tensor (a graph-builder lane, a tile covering the space) rather
// than one position / row per invocation; it selects the presented templates
// (emitReduce / emitNorm / emitContract / emitKernelExprMap) over the
// streamed ones (emitStreamedReduce / emitNormStage / emitStreamedContract /
// the staged MAP driver).
// Value space is also a C++ concept: a whole-tensor lane must never be
// required to implement per-invocation row, leader or scratch IO just because
// a runtime branch is compiled. Streamed lanes keep the default; graph lanes
// declare `static constexpr bool wholeSpace = true` on their Lane type.
// RowDispatch checks the erased table metadata against this compile-time fact.
template <typename Lane, typename = void>
struct LaneWholeSpace : std::false_type {};
template <typename Lane>
struct LaneWholeSpace<Lane, std::void_t<decltype(Lane::wholeSpace)>>
    : std::bool_constant<Lane::wholeSpace> {};

// Whether `Lane` implements per-element read-back of an already-written real
// output (RowDispatch.h's DispatchIO::readRealOutputOperand, reached when a
// staged RowGraph part's operand names an earlier node's real output
// directly instead of a scratch mirror -- ADR-0156 v3,
// matmulOperandIsRealOutput). Detected the same SFINAE way LaneWholeSpace
// detects `wholeSpace`: a lane either defines
// `loadOutputTensor(int, const std::vector<Index>&)` or it does not, so
// there is nothing for a registration to declare by hand -- KernelLane's
// constructor below derives LaneTableTraits::outputReadBack from this trait
// itself rather than trusting a per-lane literal that could drift from the
// Lane type's own actual capability.
template <typename Lane, typename = void>
struct HasOutputRead : std::false_type {};
template <typename Lane>
struct HasOutputRead<Lane, std::void_t<decltype(std::declval<Lane&>().loadOutputTensor(
    0, std::declval<const std::vector<typename Lane::Index>&>()))>> : std::true_type {};

// Whether `Lane` reinterprets a value crossing a staged program's scratch edge, bit for bit, at another type of the
// same width (ADR-0141 storage views across scratch, RangeSource::scratchRetype): `retypeScratch(value, to)`, applied
// by DispatchIO after a scratch read and before a scratch write. Detected like HasOutputRead, and
// LaneTableTraits::retypesScratchStorage is derived from it (KernelLane::derivedTraits), so the trait never disagrees
// with the member.
template <typename Lane, typename = void>
struct HasScratchRetype : std::false_type {};
template <typename Lane>
struct HasScratchRetype<Lane, std::void_t<decltype(std::declval<Lane&>().retypeScratch(
    std::declval<const typename Lane::Value&>(), std::declval<DataType>()))>> : std::true_type {};

// Whether `Lane` claims the device's kernel status record from its kernel
// (execution/KernelStatusRecord.h): `recordKernelStatus(refuse, code,
// position, limit)` records `code` with that position and limit at every
// presented element whose `refuse` holds, through the record's first-claim
// protocol, into the kernel input DispatchKernel::statusRecordInput names.
// `refuse` is a raw boolean, `position` and `limit` integral values of the
// bound compute type. An IR-free admission twin declares the compiler's
// capability as `static constexpr bool recordsKernelStatus`, as
// MutableArgumentMetadata does for input writes. Every DEVICE-memory engine
// (LaneKind.h engineMemoryDomain) must have it: the catalog gate reports a
// registered DEVICE lane without it (KERNEL_STATUS_GAP), so no admitted cell
// ever declines for it.
template <typename Lane, typename = void>
struct HasKernelStatusRecord : std::false_type {};
template <typename Lane>
struct HasKernelStatusRecord<Lane, std::void_t<decltype(std::declval<Lane&>().recordKernelStatus(
    std::declval<const typename Lane::Value&>(), std::declval<int32_t>(),
    std::declval<const typename Lane::Value&>(), std::declval<const typename Lane::Value&>()))>>
    : std::true_type {};
template <typename Lane, typename = void>
struct KernelStatusMetadata : std::false_type {};
template <typename Lane>
struct KernelStatusMetadata<Lane, std::void_t<decltype(Lane::recordsKernelStatus)>>
    : std::bool_constant<Lane::recordsKernelStatus> {};
template <typename Lane>
struct LaneKernelStatus {
  static constexpr bool available = KernelStatusMetadata<Lane>::value || HasKernelStatusRecord<Lane>::value;
};

// The lane-type facts admission reads (ProgramAdmission.h's programLaneTypeFactsOf, and the
// metadata-lane static_asserts that keep a registered table's lane equal to its emitting lane).
// They are vocabulary like LaneWholeSpace and HasOutputRead above: admission asks them without
// instantiating a template body, so they live here and not in KernelTemplates.h, whose folds
// (expandedPass, contiguousChunkedPass, chunkedFold) are their only emission-side readers.
namespace kernel_templates {

// A lane-declared FACT: `Lane::kExpandsOrderedReduce == true` means an EMIT-mode REDUCE lane runs
// the central expanded fold (expandedPass / the chunked pass) whenever the resolved ReduceOrder is
// not the trivial sequential {1,1,1,0}, and its own EMIT primitive only for the trivial order.
// Default false: every lane without it is unchanged (reduceExpands in KernelTemplates.h reduces to
// the plain mode == EXPAND test for it, exactly as every admission/emission site already read).
template <typename Lane, typename = void>
struct LaneExpandsOrderedReduceImpl : std::false_type {};
template <typename Lane>
struct LaneExpandsOrderedReduceImpl<Lane, std::void_t<decltype(Lane::kExpandsOrderedReduce)>>
    : std::bool_constant<Lane::kExpandsOrderedReduce> {};
template <typename Lane>
struct LaneExpandsOrderedReduce : LaneExpandsOrderedReduceImpl<Lane> {};

// A lane-declared FACT (default false): `Lane::kFoldsOrderedWhole == true` states that the lane's Value holds the whole
// presented tensor (wholeSpace) and that it folds a value pass's slots in a resolved non-trivial ReduceOrder in a number
// of nodes independent of the extent. The lane implements
//   bool canFoldOrderedWhole(const ReducePass& pass, const ReduceOrder& order) const
// true only for the passes and orders whose exact association it reproduces, and
//   std::vector<Value> foldOrderedWhole(ReduceMonoid monoid, bool nanFirst, const Value* start, const Value& mapped,
//                                       const std::vector<LongType>& shape, LongType count, const ReduceOrder& order) const
// over one slot's map of the whole presented tensor (`shape`, its last axis reduced, positions [0, count) real, count
// at least 1) from that slot's start kept over the last axis (none for a MOMENTS pass). It returns
//   - order.chunks > 1: the slot's state after chunkedFold's per-chunk folds from the start and their LINEAR merge, kept;
//   - order.lanes > 1: the slot's W = min(order.lanes, extent) per-lane partials, lead + [W] -- lane j folded positions
//     j, j + W, ... below the count in order from the start, exactly expandedPass's lanes -- for foldTrees to merge; a
//     MOMENTS pass returns its coupled (n, mean, M2) partials, from the zero state.
// KernelTemplates.h's runPass takes this fold instead of presentedChunkedPass / expandedPass, whose leaf-per-element
// frontier is the O(extent) form (INC-831c); such a value pass is admitted as the expanded fold it replaces.
// The same fact makes the lane take a program of first-extreme index passes (ARGMAX / ARGMIN and their magnitude
// forms) in the TRIVIAL order: ADR-0182's pick is a total order, the same in every fold order, so the whole slice's
// first-extreme pick -- the lane's own emitted REDUCE -- is native's chunked, tree or grid result. KernelLane::derivedTraits
// states it as LaneTableTraits::foldsOrderFreeIndexWhole, which dispatchFoldOrder reads, so admission, emission and the
// census all see the one trivial order. A lane without the member is unchanged.
template <typename Lane, typename = void>
struct LaneFoldsOrderedWhole : std::false_type {};
template <typename Lane>
struct LaneFoldsOrderedWhole<Lane, std::void_t<decltype(Lane::kFoldsOrderedWhole)>>
    : std::bool_constant<Lane::kFoldsOrderedWhole> {};

// Detects whether `Lane` provides contiguousChunkedPass's parallelChunks hook,
// SFINAE-style. emitStreamedReduce / emitStreamedNormPasses / emitStreamedContract are shared by
// every backend's Lane (CPU-MLIR, Triton, Vulkan, ...) through runStreamedPasses (KernelTemplates.h),
// and a ternary's two branches are both instantiated regardless of which one a given Lane's own
// ReduceOrder ever takes at runtime -- so contiguousChunkedPass<Lane> is compiled for every Lane
// reaching runStreamedPasses, not only the one (CPU-MLIR's CpuExprLane, via
// kernelspec::nativeCpuReduceOrder, the only caller in the tree) that ever actually sets
// order.chunks > 1 today. A Lane without the hook still compiles -- chunkedFold's `if constexpr`
// discards the call to it, never instantiating `.parallelChunks(...)` against that Lane's type --
// but if such a Lane's own order computation ever DID start setting chunks > 1, chunkedFold's `else`
// is a hard runtime throw, not a silent sequential fallback: it fails loudly instead of quietly
// running bit-different (or merely unparallelized) code.
template <typename Lane, typename = void>
struct LaneHasParallelChunks : std::false_type {};
template <typename Lane>
struct LaneHasParallelChunks<
    Lane, std::void_t<decltype(std::declval<Lane&>().parallelChunks(
              std::declval<LongType>(), std::declval<int>(),
              std::declval<const std::function<std::vector<typename Lane::Value>(LongType)>&>()))>>
    : std::true_type {};

// A lane-declared FACT, not a method: `Lane::kFoldsChunksInProgram == true`
// states that this lane already realizes the UNCHUNKED streamedPass fold
// entirely inside its own emission context (one program/invocation), so
// foldBody(t) can be called sequentially, in that same context, for each of
// `chunks` -- no new lane-specific dispatch required. Two different shapes
// of "context" satisfy this:
//   - a per-row SIMT program: order.lanes is forced to 1 everywhere
//     order.chunks > 1 is set (nativeNormParamOrder's only use of chunks
//     today), and a lane whose stage already runs one program per lead/
//     output position (Triton/Vulkan/CUDA block, confirmed per-lane) gets
//     every bit of its own cross-output parallelism from the grid over
//     `lead`, independent of how many chunks the one position's own
//     reduction is split into;
//   - a whole-space tensor invocation: a lane whose single invocation
//     already carries the lead/parameter axes as tensor dimensions on every
//     op (StableHLO) keeps that same vectorization across `chunks`
//     sequential folds plus the LINEAR merge, exactly as its own unchunked
//     fold already does.
// Either way, chunkedFold's sequential foldBody calls use only the shared e.*
// Emitter primitives every EXPAND(REDUCE) lane already needs for the plain
// unchunked streamedPass case. Detected the same std::void_t way as
// LaneHasParallelChunks above; a lane without the member defaults to false,
// not a compile error.
template <typename Lane, typename = void>
struct LaneFoldsChunksInProgramImpl : std::false_type {};
template <typename Lane>
struct LaneFoldsChunksInProgramImpl<Lane, std::void_t<decltype(Lane::kFoldsChunksInProgram)>>
    : std::bool_constant<Lane::kFoldsChunksInProgram> {};
template <typename Lane>
struct LaneFoldsChunksInProgram : LaneFoldsChunksInProgramImpl<Lane> {};

// The ADMISSION question "can this lane's emission fold a chunked order
// (ReduceOrder::chunks > 1)": true when the lane has a parallelChunks hook
// (LaneHasParallelChunks) or declares kFoldsChunksInProgram
// (LaneFoldsChunksInProgram) -- exactly the two realizations chunkedFold
// (KernelTemplates.h) dispatches between, which THROWs for a lane with neither. Every
// streamed admission that can be handed a chunked order asks THIS predicate
// (admitStreamedReduce, admitStreamedLossReduction, admitKernelExprMapFold,
// admitStreamedNormPasses, admitStreamedNormParamOutput), on the lane type
// admission runs on (the registered table's lane, which for some engines is a
// metadata lane and not the emitting lane -- that type must mirror the
// emitting lane's capability so admission == build). chunkedFold keeps its own
// two-branch dispatch; this predicate is only the shared admission answer, and
// is the definition of the LANE_CHUNKED_FOLD condition (ProgramPrimitives.h).
template <typename Lane>
struct LaneChunkedFold
    : std::bool_constant<LaneHasParallelChunks<Lane>::value || LaneFoldsChunksInProgram<Lane>::value> {};

}  // namespace kernel_templates

// A lane's declared "should this row compile here" policy (ADR-0136 C.7): the reason `row` is left to the native
// op on this lane's default compile scope, or the empty string when the lane compiles it. It is a DECLARED
// POLICY -- separate from "can this lane compile it", which the lane's tables and admission already answer --
// read from the registered traits (LaneTableTraits::defaultCompileScope) by every consumer that reports or
// enforces a lane's scope, never from a lane identity.
using DefaultCompileScope = std::string (*)(const KernelSpec* row);

struct LaneTableTraits {
  bool wholeSpace = false;
  LaneFoldOrder foldOrder = LaneFoldOrder::DEVICE_BLOCK;
  // The lane's native-region mechanism (the backend graph node that runs a
  // slot's own native op, NativeSlotRegion.h), named by the lane's own
  // registration; null when the lane has none. A slot whose admission is a
  // native supply (kernelspec::nativeRegionAdmission) runs through it inside
  // the segment on such a lane, and declines on any other.
  const char* nativeRegions = nullptr;
  // The K-tile the lane's own contraction streams per LOOP round, and the
  // largest K it is willing to tile that way. Dispatch (RowDispatchStages.cpp
  // dispatchContractOrder) starts from the largest power of two <=
  // min(min(K, kMaxContractTile), contractTile) and never exceeds either
  // bound: the row's own K caps it (a tail round is always legal, so
  // contractTile > kMaxContractTile is only a preference, not a lie), and
  // contractTile caps it because the lane's primitive is built to fold exactly
  // that many K positions per round (a tt.dot block, a vectorized
  // multiply-add-reduce, a SPIR-V subgroup product). 0 keeps the central
  // default: stream up to kMaxContractTile, tail rounds covering the rest --
  // the shape every table that says nothing about tiling already got.
  // SERIAL_FMA ignores both (its round is exactly one K position).
  LongType contractTile = 0;
  static constexpr LongType kMaxContractTile = 32;
  // Cooperative K-lane width for low-row contractions (GEMV / small-batch linear
  // projections) on a non-tiling DEVICE_BLOCK lane: when > 1, a plain MATMUL
  // stage with at most kCooperativeContractMaxRows output elements and
  // K >= 4 * cooperativeContractLanes runs as a ROW_LANES fold stage of this
  // many cooperating invocations instead of an under-subscribed POSITIONS stage.
  int cooperativeContractLanes = 0;
  static constexpr LongType kCooperativeContractMaxRows = 4096;
  // The smallest K-tile the lane's EMITted CONTRACT primitive folds correctly
  // (a tt.dot block axis: a narrower K is filled by replicating the operands
  // into the matrix instruction's K, counting every product more than once).
  // Dispatch raises a smaller resolved tile to it; the tail round's positions
  // past K are zero in both tiles (emitStreamedContract's keepValid), so a
  // tile wider than K stays exact. 0: no minimum.
  LongType minContractTile = 0;
  // The K bytes one EMITted CONTRACT instruction folds (an MMA's K x operand
  // width: 256 bits on NVIDIA, so k16 for 16-bit and k32 for 8-bit operands).
  // Dispatch raises the K tile to minContractTileBytes / the narrowest
  // requested operand's width, on top of minContractTile, for the same reason
  // (a narrower K tile is replicated into the instruction's K). 0: none.
  LongType minContractTileBytes = 0;
  // Whether the lane's EMITted CONTRACT primitive is exact for a covered
  // operand type the device's matrix unit does not take (the dispatcher's
  // contractExpandsFor). False (the default): the primitive is the matrix
  // unit itself (Vulkan's cooperative matrix), so a type outside
  // DeviceProfile::matrixUnitTypes EXPANDs. True: the lane's compiler lowers
  // such a type's product off the matrix unit at the precision the admitted
  // reading declares (Triton's IEEE f32 tt.dot -> FMA dot), so TensorLaneTable
  // ::covers alone decides it. The device's MATRIX_UNIT requirement
  // (TensorLaneTable::require) is unaffected.
  bool contractEmitsOutsideMatrixUnit = false;
  // What the lane IS (LaneKind.h): LOWERING compiles central programs itself;
  // DELEGATION hands centrally translated regions to a vendor library. Every
  // registration declares it (`LaneTableTraits{...}.declared(LaneKind::X)`);
  // UNDECLARED is reported by the census as a lane-kind failure, and a
  // LOWERING lane cannot register a DELEGATE mapping (KernelLane below).
  LaneKind kind = LaneKind::UNDECLARED;
  // Whether the lane's backend sizes a data-dependent result extent at run time
  // (ADR-0144: where_np / unique / listdiff, OP_TRAIT_DYNAMIC_OUTPUT_SIZE): it
  // grows, launches and shrinks the output itself. The same fact as the
  // backend's GraphBackendPlanningPolicy::supportsDataDependentExtents, stated
  // here so central admission (admitDispatch) declines such a slot on every
  // other lane instead of admitting a program no plan can place.
  bool dataDependentExtents = false;
  // Whether the lane threads a live, freshly-resolved RandomGenerator* into
  // NativeSlotRegion::execute() (NativeSlotRegion.h) at the lane's OWN actual
  // execution point -- never captured once at island/segment-compile time --
  // for every OP_TRAIT_STATEFUL slot it hosts as a native region. Declared by
  // the lane itself, next to the code that performs the bind: MLX
  // (MlxKernelExprLane.cpp's stable NativeSlot* captured at build time,
  // dereferenced fresh inside the deferred encoder.dispatch() callback), ACL
  // (AclKernelExprLane.cpp, the same pattern, dereferenced fresh inside
  // IFunction::run()), oneDNN Graph (OneDnnGraphBackend.cpp, a direct live-slot
  // read inside executeSegment()), and OpenVINO (OpenVinoGraphBackend.cpp
  // staging the live generator into the island's generator-state input every
  // call and committing the state output after it -- the plugin evaluates its
  // own clones of the region nodes, so the state travels as data). nativeSlotRegionRejection
  // (NativeSlotRegion.h) reads this capability through the lane's own
  // registered traits (graph::admitSlotMemberOnLane,
  // LaneSegmentAdmission.h), never a separate engine-name
  // allowlist that could drift from the lane's actual execute path. A lane
  // that declares this without actually binding the generator leaves its own
  // random draws silently wrong against the seeded native oracle -- the
  // declaration IS the contract, not a hint.
  bool bindsNativeRegionRandomGenerator = false;
  // The lane's declared FMA/fold arithmetic policy (FmaSumContraction.h's
  // NativeFmaPolicy): SEPARATE for a lane whose emitted sum and native
  // reference round independently (every term converted and added/
  // subtracted on its own, as the CPU-MLIR lane's cpuSumRejection declares);
  // CONTRACT_ONE_PRODUCT for a lane that honors a single-product sum/
  // difference contraction the way native's own materializedSum boundary
  // does (Vulkan's vulkanAdmitSumFma). It is declared once, on the trait
  // struct every lane registers, and each lane's ADD/SUB admission reads its
  // FmaSumWalkPolicy::nativeArithmetic from it, so a census reads the policy
  // without re-deriving it per lane. UNSPECIFIED is the value of a lane that
  // declares none.
  NativeFmaPolicy fmaPolicy = NativeFmaPolicy::UNSPECIFIED;
  // Whether this lane's KernelExpr compute arithmetic runs only in FLOAT32
  // (oneDNN Graph: OneDnnGraphKernelExprLane.cpp's bindTypes rejects any
  // types.compute other than FLOAT32 outright -- "FLOAT32 is the only
  // compute type ... this lane ever holds"). RowDispatchTemplates.h's
  // positionIndexType reads this declared trait -- never a position
  // program's RowProgramKind -- to decide whether a position program's flat/
  // control index arithmetic may bind as FLOAT32 (and only when the exact
  // flat extent fits losslessly in FLOAT32, <= 2^24) instead of the
  // INT32/INT64 every other (integer-capable) lane requires. A lane that does
  // not declare this is assumed to compute integer index arithmetic natively,
  // the same as before this trait existed.
  bool floatOnlyIndexArithmetic = false;
  // Whether this lane's own segment compiler builds its emission entirely
  // outside the shared streamed-dispatch-kernel machinery (planDispatchRange /
  // DispatchRangePlan / emitDispatchRange / emitDispatchRangeStage,
  // RowDispatchTemplates.h) -- a lazy whole-graph builder that walks every
  // member independently and never asks planDispatchRange to find a single
  // producer + MAP-epilogue shape for a multi-member range (MLX:
  // MlxGraphBackend::compileSegment / MlxIRBuilder::buildGraph never
  // reference planDispatchRange/DispatchRangePlan/DispatchKernel at all).
  // Declared false by default: a lane that leaves this false and calls
  // admitDispatchRange immediately followed by emitDispatchRange on the same
  // members (StableHloKernelExprEmitter.cpp, for one) still needs
  // admitDispatchRange's planDispatchRange legality check to gate what that
  // very emitDispatchRange call can actually build, so it must not set this.
  // Only a lane whose real compile step bypasses
  // emitDispatchRange/emitDispatchRangeStage entirely may set it, so
  // admitDispatchRange's single-producer+MAP-epilogue legality requirement --
  // which this lane's actual emission never needs -- does not reject a shape
  // (e.g. two independent REDUCE producers in one segment) its own
  // whole-graph builder emits trivially.
  bool rangeCompiledOutsideDispatchKernel = false;
  // Whether the lane is handed every GUARD-NORMALIZED position control as an
  // INT32 operand. A control is guard-normalized when the row's contract
  // declares a runtime guard over it (LayoutRuntimeGuard: "negative, or below
  // limit") and the plan checks that guard on the host before every execution
  // of the lane's program; PositionProgram::controlGuardLimits carries the
  // limit. The guarded domain is then exact in INT32: every negative value is
  // one "keep that side" and collapses to -1, every other value is below the
  // limit. A lane that declares this reads such a control from an INT32
  // operand the backend fills with that host-normalized value, whatever the
  // control's own storage type, so its index arithmetic stays INT32 where the
  // storage's 8-byte width would otherwise make it INT64. The declaration is
  // the contract: the backend must feed exactly the normalized value
  // (negative -> -1, otherwise the value itself) on every call. A lane that
  // does not declare it reads every control in its own storage type.
  bool guardNormalizedInt32Controls = false;
  // Whether one compiled range of this lane may hold a value at one storage
  // type and read or write it at the other (ADR-0141 "A storage-view operand":
  // an equal-width bitcast's operand is the signed integer of its array's
  // width, liveType the array dtype). Such an edge is a bit reinterpretation.
  // A lane that declares this has a bit-exact primitive for it inside one
  // range: an identity view node (MLX mx::view), a storage bitcast node
  // (OpenVINO StorageBitcastOp), or a second tensor typed over the same memory
  // (ACL). A lane that does not declare it cannot express the edge in one
  // compiled unit (NNAPI: a model operand carries one type, and
  // ANEURALNETWORKS_CAST converts numerically). admitDispatchRange then refuses
  // the range (storageRetypeEdgeRejection, RowDispatch.h), so the segment
  // builder ends the segment before the reader and the value crosses the cut
  // through memory, which each side binds at its own type. A lane that compiles
  // a range as one dispatch kernel needs no declaration: planDispatchRange
  // already refuses an edge whose operands differ (sameOperand), with the same
  // effect.
  bool retypesStorageViewsInRange = false;
  // The staged-program counterpart: whether the lane reinterprets a value crossing a scratch edge between an ordinal
  // and a storage view of it at another type (RangeSource::scratchRetype), bit for bit, through its retypeScratch.
  // dispatchStages declines such an edge without it (stagedScratchRetypeRejection, RowDispatch.h). Never a per-lane
  // literal: KernelLane::derivedTraits sets it from HasScratchRetype<Lane>.
  bool retypesScratchStorage = false;
  // The integer types (INT32, INT64) of the position region an expanded OFFSET / BELOW enters on this lane
  // (kernel_templates::choosePositionType step 2: indexRegionTypes(ambient, T) bound through the lane's own
  // bindTypes) that the lane binds from EVERY ambient binding it accepts. A declared fact: coverage reads it
  // (LANE_INDEX_REGION_INT32 / LANE_INDEX_REGION_INT64, ProgramPrimitives.h) in place of each lane's bespoke
  // bindTypes code, and the catalog gate proves it equal to that code (KernelSpecConsistency.cpp,
  // LANE_INDEX_REGION_DECLARATION; RowDispatchTemplates.h erasedIndexRegionMismatch). Admission never reads it:
  // choosePositionType asks the lane's binding itself. Empty, the default, claims no region; a lane that expands
  // neither OFFSET nor BELOW never enters the region and declares none.
  std::vector<DataType> indexRegionTypes;
  // HasOutputRead<Lane>::value, mirrored here so type-erased admission code
  // (RowDispatchStages.cpp's dispatchStages(const RowDispatch&, const
  // LaneTableTraits&) overload, which no longer has the Lane type) can
  // decline a staged RowGraph part that reads a sibling node's real output
  // directly (RangeSource::outputBound) on a lane that cannot: the same
  // "declared fact, read centrally" shape `wholeSpace` uses. KernelLane's
  // constructor derives this from HasOutputRead<Lane> itself; no registration
  // sets it by hand, so it stays last, outside every positional initializer.
  bool outputReadBack = false;
  // tensorTable.legality(TensorOp::RESHAPE).empty(), mirrored here the same
  // way outputReadBack mirrors HasOutputRead<Lane>: dispatchStages
  // (RowDispatchStages.cpp) is type-erased (LaneTableTraits only, no Lane
  // type, no TensorLaneTable) and needs this fact to decide whether a staged
  // MATMUL program's whole-space scratch combine -- whose central
  // DispatchIO::readScratchOperand table (RowDispatch.h) always reshapes a
  // scratch read back to its producer's declared shape before any
  // downstream part/combine/ALIAS_RESHAPE node reads it -- can even be
  // admitted on this lane, before a single stage is built. Unlike
  // outputReadBack this is NOT a compile-time SFINAE fact about the Lane
  // type (RESHAPE registration is runtime per-lane DATA, TensorLaneTable's
  // own token table), so there is no second Has*<Lane> trait to add; it is
  // computed directly in derivedTraits below, the one place `tensorTable`
  // and `base` are already both in scope.
  bool wholeSpaceReshapeLegal = false;
  // U26 unit 2: the lane's whole-space NORM lowerings (emitNorm's flag-admitted windowed and row-statistics
  // branches) are implemented, so admitNorm's two declines lift for it when its token table also maps the four
  // whole-space norm tokens. Derived from the tensor table's wholeSpaceNormReady() declaration in
  // KernelLane::derivedTraits, the one place the tensor table and the traits are both in scope.
  bool wholeSpaceNormReady = false;
  // Whether the lane folds a whole presented slice in any resolved order (kernel_templates::LaneFoldsOrderedWhole,
  // MLX), so that a program of first-extreme index passes (ARGMAX / ARGMIN, indexPickIsFirstExtreme) folds in the
  // TRIVIAL order: ADR-0182's pick is a total order, the same in every fold order, so the whole slice's first-extreme
  // pick is native's chunked, tree or grid result. dispatchFoldOrder (RowDispatchStages.cpp) reads it and returns the
  // trivial order for such a program, and every admission, emission and census reader takes the order from there.
  // Derived from the Lane type in KernelLane::derivedTraits, never a registration literal; the census planner states it
  // from LANE_FOLDS_ORDER_FREE_INDEX_WHOLE (plannerTraitsOf).
  bool foldsOrderFreeIndexWhole = false;
  // ADR-0194: the lane's LOOP statement lowers a run-time trip count (TensorLaneTable::runtimeLoopRounds()), so
  // requireRuntimeLoop admits a program whose LOOPs run a count read at run time. Derived from the tensor table's
  // declaration in KernelLane::derivedTraits, as wholeSpaceNormReady is; programLaneTypeFactsOf states it as
  // LANE_RUNTIME_LOOP_ROUNDS.
  bool runtimeLoopRounds = false;
  // Whether the lane rests a position on its narrow carrier (ExprLaneTable::positionsOnNarrowCarrier,
  // KernelExprEmitter.h) instead of a 64-bit value. Derived from the expression table's declaration in
  // KernelLane::derivedTraits, OR-ed with the registration's own value; programLaneTypeFactsOf states it as
  // LANE_POSITIONS_ON_NARROW_CARRIER. The whole-space token programs read it: on such a lane they hold their INDEX
  // domain on that carrier where token_stage::tokenIndexCarrierProof holds (TokenStageHooks.h wholeSpaceIndexType).
  bool positionsOnNarrowCarrier = false;
  // Whether a range of ONE member on this lane is profitable against that
  // member's own native op. ADR-0142's floor (dispatchProfitabilityRejection,
  // RowDispatchStages.cpp) declines a lone member on a HOST_CHUNKS lane,
  // because such a lane runs native's arithmetic on the same cores. A lane
  // whose backend runs its own vendor kernels (OpenVINO's CPU plugin, measured
  // per op by DspOpenVinoSingleOpPerfGateTest) is not that lane, whatever fold
  // order it reproduces. The fold order says HOW the lane folds; this says
  // WHETHER one op is worth placing on it. Appended last, so every positional
  // initializer stays valid.
  bool loneRangesProfitable = false;
  // Who evaluates the transcendental primitives this lane maps straight to its target's own library
  // (TranscendentalUlpBounds.h). EXACT, the default, claims no allowance: the lane's transcendental results are
  // bit-exact against native's, whether it calls the same libm leaf or composes a body that replays it. A lane
  // whose target evaluates them with its own library declares that evaluator once, here, next to the table that
  // maps the ops; the per-(op, dtype) ULP the evaluator may differ from native by is declared centrally, never
  // in the lane or in a parity test. The row-level consumers (ApproximateLeaves.cpp's declaredVendorLeaves,
  // the catalog report's ENGINE_TRANSCENDENTAL_EVALUATOR line) read it from the registered traits, so a lane's
  // identity never selects a bound. Appended last, so every positional initializer stays valid.
  TranscendentalEvaluator transcendentalEvaluator = TranscendentalEvaluator::EXACT;
  // The lane's declared compile-scope policy (DefaultCompileScope above): null when the lane compiles every row
  // it can build, a function naming the row category the lane leaves to the native op by default (Triton's
  // TritonCompileScope.cpp). The census (KernelLaneCoverage.cpp) annotates an admitted cell the policy leaves
  // to the native op with SCOPE_EXCLUDED, reading this declaration instead of asking which engine the lane is.
  // Appended last, so every positional initializer stays valid.
  DefaultCompileScope defaultCompileScope = nullptr;
  // Whether the lane's executor runs KernelStages::loops: it launches its stages in stageLaunchOrder
  // (RowDispatch.h), repeating each loop's range, or -- a lane declaring LaneStageLoopRegion (RowDispatch.h) --
  // emits each loop once as a region of its own module (stageLoopRegions). dispatchStages declines a program
  // with a loop on every other lane, so a lane never runs a loop body once. Appended last, so every positional
  // initializer stays valid.
  bool stageLoops = false;
  // ADR-0194 section 5: whether the lane bounds a stage's rows by
  // KernelStage::rowExtents, read from the kernel's SHAPE_TABLE, instead of the
  // plan-time `rows` its text would otherwise hold. dispatchStages declines a
  // stage that names row extents on every other lane. Appended last, so every
  // positional initializer stays valid.
  bool stageRowsFromShapeTable = false;
  // The transcendental ops this lane takes from its target's own library under transcendentalEvaluator, as bits over
  // transcendentalOps() (TranscendentalUlpBounds.h; bit i is transcendentalOps()[i]). All set, the default: every op
  // the evaluator evaluates. A lane narrows it (withTranscendentalEvaluator(evaluator, ops)) to the functions whose
  // vendor primitive it maps and whose figure was measured for it. An op outside the subset carries no vendor
  // allowance on this lane (ApproximateLeaves.cpp's declaredVendorLeaves), so a function the lane composes as an exact
  // leaf, or maps with no measurement behind it, is never placed under another function's bound. Appended last, so
  // every positional initializer stays valid.
  uint32_t transcendentalEvaluatedMask = ~0u;
  // ADR-0194 R1: whether the lane's binder stages a range's one SHAPE_TABLE (appendRangeShapeTable, a
  // DispatchKernel::RuntimeStateSource named kRangeShapeTable, its bytes from rangeShapeTableBytes) and its
  // emission reads each member's own argument words (activeRangeMember). admitDispatchRange declines a range of
  // several members holding a table on every other lane, which then runs each such member as its own dispatch.
  // Appended last, so every positional initializer stays valid.
  bool bindsRangeShapeTable = false;
  // ADR-0202 CWU-4.1 / ADR-0201 D2: the lane's admission is compositional and its emission probe is retired. It
  // reached EMISSION_DEFECT == 0, deleted probeEmission, and an emission throw on it is a production THROW
  // (productionEmissionVerdict) instead of a predicted decline. The catalog gate (crossCheckProbeCoverage) then
  // reports no PROBE_COVERAGE_GAP for the lane, and reports a PROBE_RETIREMENT_CONFLICT if the lane still
  // implements probeEmission. Appended last, so every positional initializer stays valid.
  bool emissionProbeRetired = false;
  // ADR-0141 "Written inputs land before outputs": the lane's executor lands every input a segment wrote in place
  // (LaneInputWrite) in its caller array before any output (kernelspec::wholeSpacePublishOrder,
  // WrittenInputPublishOrder.h: the one order MlxGraphBackend::executeSegment and StableHloGraphLowering's module results
  // follow). An output that is the same view as a written input -- gated_delta_rule's stateOut on its stateIn -- is then
  // the last writer, as native leaves it, so the whole-space in-place commit form (stateIn <- select(flag, F, L),
  // ScanTemplates.h) is admitted on it (LANE_WRITTEN_INPUTS_FIRST lifts the WHOLE RECURRENT_SCAN_COMMIT decline);
  // every other whole-space lane declines that form. Appended last, so every positional initializer stays valid.
  bool writtenInputsBeforeOutputs = false;
  // Whether this lane takes `op` from its target's own library: its evaluator evaluates `op` and the lane's declared
  // subset includes it.
  bool evaluatesTranscendental(ExprOp op) const {
    if (!transcendentalEvaluates(transcendentalEvaluator, op)) return false;
    const std::vector<ExprOp>& all = transcendentalOps();
    const auto at = std::find(all.begin(), all.end(), op);
    return at != all.end() && ((transcendentalEvaluatedMask >> static_cast<unsigned>(at - all.begin())) & 1u) != 0;
  }
  // This value with `laneKind` declared, for positional registrations.
  LaneTableTraits declared(LaneKind laneKind) const {
    LaneTableTraits result = *this;
    result.kind = laneKind;
    return result;
  }
  // This value with stageLoops set.
  LaneTableTraits runningStageLoops() const {
    LaneTableTraits result = *this;
    result.stageLoops = true;
    return result;
  }
  // This value with stageRowsFromShapeTable set.
  LaneTableTraits readingStageRowsFromShapeTable() const {
    LaneTableTraits result = *this;
    result.stageRowsFromShapeTable = true;
    return result;
  }
  // This value with bindsRangeShapeTable set.
  LaneTableTraits bindingRangeShapeTable() const {
    LaneTableTraits result = *this;
    result.bindsRangeShapeTable = true;
    return result;
  }
  // This value with emissionProbeRetired set (ADR-0202 CWU-4.2: set in the same unit that deletes the lane's
  // probeEmission).
  LaneTableTraits retiringEmissionProbe() const {
    LaneTableTraits result = *this;
    result.emissionProbeRetired = true;
    return result;
  }
  // This value with writtenInputsBeforeOutputs set (declared by a lane whose executor takes its landing order from
  // kernelspec::wholeSpacePublishOrder).
  LaneTableTraits publishingWrittenInputsBeforeOutputs() const {
    LaneTableTraits result = *this;
    result.writtenInputsBeforeOutputs = true;
    return result;
  }
  // This value with dataDependentExtents set.
  LaneTableTraits sizingDataDependentExtents() const {
    LaneTableTraits result = *this;
    result.dataDependentExtents = true;
    return result;
  }
  // This value with bindsNativeRegionRandomGenerator set.
  LaneTableTraits bindingNativeRegionRandomGenerator() const {
    LaneTableTraits result = *this;
    result.bindsNativeRegionRandomGenerator = true;
    return result;
  }
  // This value with `policy` declared as the lane's FMA/fold arithmetic
  // policy.
  LaneTableTraits withFoldOrder(LaneFoldOrder order) const {
    LaneTableTraits result = *this;
    result.foldOrder = order;
    return result;
  }
  LaneTableTraits withFmaPolicy(NativeFmaPolicy policy) const {
    LaneTableTraits result = *this;
    result.fmaPolicy = policy;
    return result;
  }
  // This value with `tile` declared as minContractTile.
  LaneTableTraits withMinContractTile(LongType tile) const {
    LaneTableTraits result = *this;
    result.minContractTile = tile;
    return result;
  }
  // This value with `bytes` declared as minContractTileBytes.
  LaneTableTraits withMinContractTileBytes(LongType bytes) const {
    LaneTableTraits result = *this;
    result.minContractTileBytes = bytes;
    return result;
  }
  // This value with contractEmitsOutsideMatrixUnit set.
  LaneTableTraits contractingOutsideMatrixUnit() const {
    LaneTableTraits result = *this;
    result.contractEmitsOutsideMatrixUnit = true;
    return result;
  }
  // This value with floatOnlyIndexArithmetic set.
  LaneTableTraits withFloatOnlyIndexArithmetic() const {
    LaneTableTraits result = *this;
    result.floatOnlyIndexArithmetic = true;
    return result;
  }
  // This value with guardNormalizedInt32Controls set.
  LaneTableTraits takingGuardNormalizedInt32Controls() const {
    LaneTableTraits result = *this;
    result.guardNormalizedInt32Controls = true;
    return result;
  }
  // This value with rangeCompiledOutsideDispatchKernel set.
  LaneTableTraits compilingRangesOutsideDispatchKernel() const {
    LaneTableTraits result = *this;
    result.rangeCompiledOutsideDispatchKernel = true;
    return result;
  }
  // This value with retypesStorageViewsInRange set.
  LaneTableTraits retypingStorageViewsInRange() const {
    LaneTableTraits result = *this;
    result.retypesStorageViewsInRange = true;
    return result;
  }
  // This value with loneRangesProfitable set.
  LaneTableTraits profitableOnLoneRanges() const {
    LaneTableTraits result = *this;
    result.loneRangesProfitable = true;
    return result;
  }
  // This value with `evaluator` declared as the lane's transcendental evaluator.
  LaneTableTraits withTranscendentalEvaluator(TranscendentalEvaluator evaluator) const {
    LaneTableTraits result = *this;
    result.transcendentalEvaluator = evaluator;
    return result;
  }
  // This value with `evaluator` declared for `ops` only: the per-function subset transcendentalEvaluatedMask states.
  // Each op must be one `evaluator` evaluates with its own primitive (transcendentalEvaluates).
  LaneTableTraits withTranscendentalEvaluator(TranscendentalEvaluator evaluator,
                                              std::initializer_list<ExprOp> ops) const {
    const std::vector<ExprOp>& all = transcendentalOps();
    if (all.size() > 32) THROW_EXCEPTION("transcendentalOps() outgrew LaneTableTraits::transcendentalEvaluatedMask");
    LaneTableTraits result = *this;
    result.transcendentalEvaluator = evaluator;
    result.transcendentalEvaluatedMask = 0u;
    for (const ExprOp op : ops) {
      const auto at = std::find(all.begin(), all.end(), op);
      if (at == all.end() || !transcendentalEvaluates(evaluator, op))
        THROW_EXCEPTION("a lane's transcendental subset names an op its evaluator does not evaluate");
      result.transcendentalEvaluatedMask |= 1u << static_cast<unsigned>(at - all.begin());
    }
    return result;
  }
  // This value with `scope` declared as the lane's compile-scope policy.
  LaneTableTraits withDefaultCompileScope(DefaultCompileScope scope) const {
    LaneTableTraits result = *this;
    result.defaultCompileScope = scope;
    return result;
  }
  // This value with `types` declared as indexRegionTypes.
  LaneTableTraits withIndexRegionTypes(std::vector<DataType> types) const {
    LaneTableTraits result = *this;
    result.indexRegionTypes = std::move(types);
    return result;
  }
  // Whether `type` is one of the declared indexRegionTypes.
  bool holdsIndexRegion(DataType type) const {
    for (DataType declared : indexRegionTypes)
      if (declared == type) return true;
    return false;
  }
};

// API mappings are data in the SAME lane registration, not callbacks keyed by
// rows. A semantic key identifies an entire central program region, never an op
// name/hash. All semantic attributes must be projected or constrained; omission
// is a rejection, not an API default. TRANSLATE builds target IR; DELEGATE calls
// a vendor ABI. Neither means native-slot supply or proves actual emission.
enum class ProgramRoute : uint8_t { TRANSLATE = 0, DELEGATE = 1 };

struct ProgramAttribute {
  enum class Kind : uint8_t { INTEGERS = 0, REALS, TEXT };
  std::string name;
  Kind kind = Kind::INTEGERS;
  std::vector<LongType> integers;
  std::vector<double> reals;
  std::string text;
};

struct ProgramAttributeMap {
  std::string target;  // API attribute name
  std::string source;  // central attribute name (nonempty), OR a literal
  ProgramAttribute literal;
};

struct ProgramApiMapping {
  std::string semantic;  // exact central region key, including mathematical program
  ProgramRoute route = ProgramRoute::TRANSLATE;
  std::string api;       // ABI namespace enumerated in DeviceProfile::apis
  std::string entry;     // declarative API entry point, not an op identity
  int revision = 0;      // positive ABI revision
  // API operand/result order -> central region operand/result ordinal.
  std::vector<int> operands;
  std::vector<int> results;
  std::vector<ProgramAttributeMap> attributes;
  // Equality constraints in the central vocabulary, not backend predicates.
  std::vector<ProgramAttribute> constraints;
  DeviceCapabilityMask capabilities = 0;
  std::vector<DataType> computeTypes;
  std::vector<DataType> storageTypes;
  // Required for a CONTRACT primitive-region mapping. Each entry is one
  // complete legal boundary tuple; UNKNOWN never means wildcard.
  std::vector<ContractSignature> contracts;
  // True when `operands` (resp. `results`)
  // is NOT a literal permutation, because the region's actual operand/result
  // count varies per call (CONCAT's N data inputs, SPLIT/SPLIT_V/UNSTACK's N
  // outputs) and so cannot be fixed at registration time the way every other
  // region's exact-arity literal is. `operands`/`results` are ignored by
  // resolution when the matching flag is set -- every actual central
  // operand/result for THIS call is bound once, in order, instead of through
  // a registered ordinal list. Default false preserves the existing
  // exact-size permutation binding for every other row unchanged.
  bool variadicOperands = false;
  bool variadicResults = false;
  // The vendor primitive this entry names (`entry`) evaluates a transcendental
  // a few ulp from native's libm instead of reproducing it bit-exactly
  // (graph/kernelspec/NumericsPermission.h, ADR-0155 Section 9 item 5: oneDNN's
  // eltwise_exp / eltwise_logistic / eltwise_tanh and the algorithms built on
  // them). A report fact, never an admission input: mapping resolution copies it
  // onto the resolved call (ResolvedProgramCall::approximateTranscendental) so
  // parity tests compare under the vendor's tolerance instead of bit-exactly.
  bool approximateTranscendental = false;
  // Who evaluates this vendor call's transcendental leaves when approximateTranscendental is set
  // (TranscendentalUlpBounds.h). Its declared per-leaf bounds become the row's COVERAGE_DELEGATION_ULP
  // (KernelSpecConsistency.cpp's delegationVendorUlpBound): the vendor runs none of the shared
  // compositions, so their exprCompositionApproximateUlpBound figures do not describe it. EXACT keeps
  // those composition bounds. A report fact like approximateTranscendental, never an admission input.
  TranscendentalEvaluator transcendentalEvaluator = TranscendentalEvaluator::EXACT;
  // This mapping's own declared native arithmetic policy for a product-fed sum
  // (FmaSumContraction.h's NativeFmaPolicy) -- the eager-delegation counterpart
  // of LaneTableTraits::fmaPolicy for a compiled lane. SEPARATE (the strict
  // default): the vendor rounds every product and sum independently, exactly
  // like native -- never assume a vendor contracts without a cited vendor
  // doc/invocation flag proving it. VENDOR_DECIDES: the vendor primitive
  // itself may fuse a product into an adjacent sum (its own BLAS/JIT epilogue,
  // not anything this mapping's `attributes`/`constraints` control), so a
  // product-fed row is only bounded-deviation admitted, under
  // NumericsPermission.h's kNotSignificantUlpWide/Narrow, the same as a
  // VENDOR_DECIDES lane (KernelCatalogComparison.isVendorDecidesFmaLane).
  // Populated at registration from the vendor's real behavior, cited in a
  // comment at the call site; never guessed loose.
  NativeFmaPolicy fmaPolicy = NativeFmaPolicy::SEPARATE;
  // This mapping's own declared subnormal-arithmetic fact -- the eager-
  // delegation counterpart of DeviceProfile.h's FloatEnvironment
  // ::arithmeticPreservesSubnormals for a compiled lane. true (the strict
  // default): the vendor primitive preserves a subnormal operand/result the
  // same way native does. false: the vendor primitive is known (cited vendor
  // doc/invocation flag, e.g. an FTZ/DAZ JIT default) to flush a subnormal to
  // zero where native would not -- KernelCatalogComparison's subnormal rule
  // treats that as SIGNIFICANT, never a bounded rounding difference, exactly
  // as it already does for a lane whose own arithmeticPreservesSubnormals is
  // false. Never set false without a cited proof; "unknown" stays true.
  bool preservesSubnormals = true;
  // What the vendor primitive computes differently from native, per band of its leading operand
  // (VendorEdgeFacts.h; the vendor-op ruling of 2026-11-28): the declaration that replaces a
  // run-then-overwrite fix-up. Each fact carries its own source. Mapping resolution copies the facts onto
  // the resolved call, and the catalog prints them (COVERAGE_DELEGATION_EDGE). A report fact like
  // approximateTranscendental, never an admission input. Empty: the vendor owes native's value classes.
  std::vector<VendorEdgeFact> vendorEdges;
};

// Logical primitive-region boundary types, resolved centrally before a vendor
// ABI is selected. An API never has to reverse-engineer result metadata from
// an opaque mathematical attribute or an op name. Strides/order describe the
// source boundary; a graph Value may of course own its own physical layout.
struct ProgramTensorDescriptor {
  std::vector<LongType> shape;
  std::vector<LongType> strides;
  DataType type = DataType::UNKNOWN;
  QuantFormat quantFormat = QuantFormat::NONE;
  char order = 'c';
};

// A resolved call has no row/slot/op identity and no semantic callback. The
// lane's ONE emitMappedCall(call, operands) hook translates its API ABI only.
struct ResolvedProgramCall {
  ProgramRoute route = ProgramRoute::TRANSLATE;
  std::string api;
  std::string entry;
  int revision = 0;
  std::vector<int> inputs;   // member-local tensor inputs, in API order
  std::vector<int> outputs;  // member-local outputs, in API result order
  std::vector<ProgramTensorDescriptor> operands;  // API order
  std::vector<ProgramTensorDescriptor> results;   // API order, including dtype
  std::vector<ProgramAttribute> attributes;
  std::string fingerprint;  // complete mapping + values + device capabilities
  // The resolved mapping's accuracy fact (ProgramApiMapping::approximateTranscendental): a parity
  // test's tolerance for this call, never an admission input.
  bool approximateTranscendental = false;
  // The resolved mapping's declared vendor edges (ProgramApiMapping::vendorEdges), never an admission input.
  std::vector<VendorEdgeFact> vendorEdges;
  std::vector<ContractSignature> contracts;
  // Every constraint the mapping matched, carrying the region's own value
  // (resolveProgramMapping). Kept apart from `attributes`, which stays the
  // exact projected vendor ABI list a mapped-translate lane enumerates
  // (NNAPI/oneDNN Graph/OpenVINO check its size or map every name); an eager
  // vendor primitive reads both through callAttribute/callInts/callReals/
  // callText (DelegationBackend.h), so a constrained name never also needs a
  // projection to be readable (ADR-0159).
  std::vector<ProgramAttribute> constraints;
  // ADR-0159 §3w: the exact-widening boundary adapter, when this call was resolved through
  // contractServedByExactWidening. `operands`/`results` then describe the VENDOR's (widened, dense)
  // arrays; the central eager path (DerivedDelegationHelper.cpp) stages them at admission and narrows the
  // result once into the real output after the vendor ran. A lane that does not stage the adapter (a
  // mapped-translate lane) rejects such a call; it never runs it on the narrow arrays.
  struct WideningAdapter {
    bool active = false;
    // "HALF via FLOAT32 exact widening": printed by admission, the census and the coverage ledger.
    std::string servedBoundary;
    // Per API input (`inputs` order) / API output (`outputs` order): the type the vendor reads or writes it
    // in; UNKNOWN = passed as is. A widened output is a scratch the vendor writes, narrowed once into the
    // real output (its own type and layout) after the vendor ran.
    std::vector<DataType> inputTypes;
    std::vector<DataType> outputTypes;
    // The storage-precision epilogue split: the region's own epilogue (its epilogue_* attributes, decoded
    // by decodeContractEpilogue) applied after the narrow, reading these member-local inputs (the bias) the
    // vendor never binds. Empty attributes = a bare contraction.
    std::vector<ProgramAttribute> storageEpilogue;
    std::vector<int> epilogueInputs;
    // A widened select region (regionExactUnderWidening's nanPassthroughInput): the API input position whose
    // element native returns unchanged where the result is NaN; the narrowed result takes that element's own
    // bits there (a widening conversion canonicalizes a 16-bit NaN payload). -1: none.
    int nanPassthroughInput = -1;
    // The compute type the vendor's view runs at (the view's compute_type). A compiled lane binds it around the
    // call (row_dispatch::mappedCallLaneTypes), so its WIDEN tokens convert each widened operand into exactly the
    // type the vendor reads.
    DataType compute = DataType::UNKNOWN;
  } widening;
};

template <typename Lane, typename = void>
struct HasMappedProgramCall : std::false_type {};
template <typename Lane>
struct HasMappedProgramCall<Lane, std::void_t<decltype(std::declval<Lane&>().emitMappedCall(
    std::declval<const ResolvedProgramCall&>(),
    std::declval<const std::vector<typename Lane::Value>&>()))>> : std::is_same<
    decltype(std::declval<Lane&>().emitMappedCall(std::declval<const ResolvedProgramCall&>(),
        std::declval<const std::vector<typename Lane::Value>&>())), std::vector<typename Lane::Value>> {};

// Empty when a lane of `kind` may register tables sealed as a vendor op list (ExprLaneTable /
// TensorLaneTable::delegatingVendorOps): both of its tables, or neither, and only on a DELEGATION lane; otherwise
// the rejection. `exprListed` / `tensorListed`: the lane's expression / tensor table is such a list. Every other
// lane implements every primitive itself, so a vendor op list on it is a registration error.
inline std::string laneVendorOpListRejection(LaneKind kind, bool exprListed, bool tensorListed) {
  if (!exprListed && !tensorListed) return std::string();
  if (exprListed != tensorListed)
    return std::string("only its ") + (exprListed ? "expression" : "tensor") +
           " table is sealed as a vendor op list (delegatingVendorOps); a delegation lane states the vendor ops of "
           "both tables";
  if (kind == LaneKind::LOWERING)
    return "a LOWERING lane compiles central programs itself and implements every primitive, so its tables cannot "
           "be a vendor op list (delegatingVendorOps)";
  if (kind == LaneKind::UNDECLARED)
    return "its tables are sealed as a vendor op list (delegatingVendorOps), which belongs to a DELEGATION lane, "
           "but the registration declares no LaneKind";
  return std::string();
}

// The two lane tables a template runs on, plus the lane-wide traits. It binds
// tables that outlive it (each lane's own static table accessors); a
// temporary table would leave the references dangling, so rvalue tables do
// not bind.
template <typename Lane>
struct KernelLane {
  // outputReadBack is never a per-lane literal (there is nothing for a
  // registration to get wrong): overwrite whatever `base` carried with the
  // Lane type's own compile-time HasOutputRead fact before it becomes the
  // immutable `traits` member below.
  static LaneTableTraits derivedTraits(LaneTableTraits base, const ExprLaneTable<Lane>& exprTable,
                                       const TensorLaneTable<Lane>& tensorTable) {
    base.outputReadBack = HasOutputRead<Lane>::value;
    base.retypesScratchStorage = HasScratchRetype<Lane>::value;
    base.wholeSpaceReshapeLegal = tensorTable.legality(TensorOp::RESHAPE).empty();
    base.wholeSpaceNormReady = tensorTable.isWholeSpaceNormReady();
    base.foldsOrderFreeIndexWhole = kernel_templates::LaneFoldsOrderedWhole<Lane>::value;
    base.runtimeLoopRounds = tensorTable.lowersRuntimeLoopRounds();
    // OR-ed: a KernelLane built over a recording expression table (KernelPrimitiveConformance.cpp) keeps the real
    // lane's fact through the registered traits it is handed.
    base.positionsOnNarrowCarrier = base.positionsOnNarrowCarrier || exprTable.holdsPositionsOnNarrowCarrier();
    return base;
  }
  KernelLane(const ExprLaneTable<Lane>& exprTable, const TensorLaneTable<Lane>& tensorTable,
             LaneTableTraits laneTraits = {}, std::vector<ProgramApiMapping> apiMappings = {})
      : exprs(exprTable), tensors(tensorTable), traits(derivedTraits(laneTraits, exprTable, tensorTable)),
        mappings(std::move(apiMappings)) {
    // The registered value space must be the Lane type's own (LaneWholeSpace):
    // admitSlot refuses every slot of a lane whose two disagree, so a
    // registration that contradicts itself fails here instead.
    if (traits.wholeSpace != LaneWholeSpace<Lane>::value) {
      const std::string message = std::string("KernelLane ") + tensorTable.laneName() + " registers wholeSpace=" +
                                  (traits.wholeSpace ? "true" : "false") + " but its Lane type declares " +
                                  (LaneWholeSpace<Lane>::value ? "true" : "false");
      THROW_EXCEPTION(message.c_str());
    }
    // The lane kind decides which routes a registration may carry: a
    // LOWERING lane compiles its regions and never delegates one to a vendor
    // ABI. Rejected here, at registration, so no admission ever sees it.
    for (const ProgramApiMapping& mapping : mappings) {
      const std::string why = laneRouteRejection(traits.kind, mapping.route == ProgramRoute::DELEGATE);
      if (!why.empty()) {
        const std::string message = "KernelLane mapping " + mapping.semantic + " -> " + mapping.api + "/" +
                                    mapping.entry + ": " + why;
        THROW_EXCEPTION(message.c_str());
      }
    }
    // A lane that declares API mappings serves every resolving one through its
    // ONE generic emitMappedCall(call, operands) hook (HasMappedProgramCall):
    // admission routes a resolved call to the mapped region and emission emits
    // it there. Mappings on a Lane type without the hook are a lane-definition
    // defect, rejected here, at registration, so no admission ever declines a
    // row over it (ADR-0201).
    if constexpr (!HasMappedProgramCall<Lane>::value) {
      if (!mappings.empty()) {
        const ProgramApiMapping& first = mappings.front();
        const std::string message = std::string("KernelLane ") + tensorTable.laneName() + " declares " +
                                    std::to_string(mappings.size()) + " API mapping(s) (first " + first.semantic +
                                    " -> " + first.api + "/" + first.entry +
                                    ") but its Lane type has no emitMappedCall(call, operands) hook";
        THROW_EXCEPTION(message.c_str());
      }
    }
    // A table sealed as a vendor op list belongs to a DELEGATION lane, and
    // the lane's two tables state the vendor's ops together. Rejected here,
    // at registration, for the same reason.
    const std::string listRejection =
        laneVendorOpListRejection(traits.kind, exprTable.isVendorOpList(), tensorTable.isVendorOpList());
    if (!listRejection.empty()) {
      const std::string message = std::string("KernelLane ") + tensorTable.laneName() + ": " + listRejection;
      THROW_EXCEPTION(message.c_str());
    }
    // An expanded OFFSET is bound + Σ IOTA · scale, an expanded BELOW is
    // IOTA < bound, both walked through this lane's own ExprOps
    // (Emitter::offset / Emitter::below): the lane must map or compose them.
    // Rejected here, at registration, so admission never meets a half lane.
    const auto walks = [&](ExprOp op) { return exprTable.statement(op) != nullptr || exprTable.composed(op); };
    const auto requireWalk = [&](TensorOp token, ExprOp op) {
      if (tensorTable.mode(token) != TensorTokenMode::EXPAND || walks(op)) return;
      const std::string message = std::string("KernelLane ") + tensorTable.laneName() + " expands " +
                                  tensorOpName(token) + " without walking " + exprOpName(op);
      THROW_EXCEPTION(message.c_str());
    };
    requireWalk(TensorOp::OFFSET, ExprOp::ADD);
    requireWalk(TensorOp::OFFSET, ExprOp::MUL);
    requireWalk(TensorOp::BELOW, ExprOp::CMP_LT);
    // An expanded GATHER_ROW picks the slot whose class position equals the row's position
    // (kernel_templates::gatherRowHoldsGraph): the lane must map or compose the equality.
    requireWalk(TensorOp::GATHER_ROW, ExprOp::CMP_EQ);
  }
  KernelLane(const ExprLaneTable<Lane>&&, const TensorLaneTable<Lane>&, LaneTableTraits = {},
             std::vector<ProgramApiMapping> = {}) = delete;
  KernelLane(const ExprLaneTable<Lane>&, const TensorLaneTable<Lane>&&, LaneTableTraits = {},
             std::vector<ProgramApiMapping> = {}) = delete;
  KernelLane(const ExprLaneTable<Lane>&&, const TensorLaneTable<Lane>&&, LaneTableTraits = {},
             std::vector<ProgramApiMapping> = {}) = delete;
  const ExprLaneTable<Lane>& exprs;
  const TensorLaneTable<Lane>& tensors;
  const LaneTableTraits traits;
  const std::vector<ProgramApiMapping> mappings;
};

namespace kernel_templates {

inline bool powerOfTwo(LongType v) { return v > 0 && (v & (v - 1)) == 0; }

// THE width an expanded REDUCE folds a presented last axis of `extent` positions
// at: the next power of two (extent itself when it is one). Admission
// (admitGeometry, admitPresentedFold) and emission (runPasses' PAD) both read
// it, so they cannot disagree. A short axis equals a halving tree over
// identity-padded slots (native starts every partial at the identity), which is
// what the padded positions hold under the fold's mask. Less than 1: no width.
inline LongType expandedPresentedExtent(LongType extent) {
  if (extent < 1) return extent;
  LongType width = 1;
  while (width < extent) width <<= 1;
  return width;
}

inline LongType elementsOf(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}

inline std::string shapeText(const std::vector<LongType>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

}  // namespace kernel_templates

// ── Staged programs ─────────────────────────────────────────────────────────
// A program whose parts read what its other parts wrote runs, on a device with
// no grid-wide barrier (ADR-0146's portable GPUs), as several dispatches in
// launch order, each reading only what earlier ones wrote: a GRID fold's
// blocks before the merge that reads their partials, a MAP's folds beside its
// positions program, a normalization's rows before the parameter gradients
// that fold their statistics. The stages, their work and the scratch between
// them are the program's, stated here once; a lane only schedules each
// stage's work on its device and lowers the part the stage names.

// Scratch the stages exchange through: `elements` of `type`.
struct KernelScratch {
  LongType elements = 0;
  DataType type = DataType::UNKNOWN;
};

// ADR-0194 section 5 "Stage row counts": one extent a stage's row count
// multiplies in, named as section 5a names a SHAPE_TABLE record: `argument` is
// the flat kernel argument (kernel.inputs then kernel.outputs), `axis` its axis.
struct KernelStageExtent {
  int argument = -1;
  int axis = -1;
};

struct KernelStage {
  // The part of the program the stage runs: -1 the whole program (a MAP's
  // positions program, an unstaged normalization); a MAP fold's or a
  // reduction's output; a normalization's 0 (its rows) or 1 + j (parameter
  // gradient j).
  int part = -1;
  // -1, or the GRID pass whose blocks' partials the stage publishes; the
  // part's pass count names the merge that reads them.
  int gridPass = -1;
  // Its work: `rows` slices, each folded by one ordered row of `lanes`
  // invocations, or (lanes 0) `rows` positions.
  LongType rows = 0;
  int lanes = 0;
  // The scratch it binds after its operands, as indices into
  // KernelStages::scratch.
  std::vector<int> scratch;
  // Explicit logical positions when the stage writes a mutable input rather
  // than a declared output, or a composed part's own result (RowDispatchStages.cpp's
  // appendPartStages). Unless spaceStated, empty selects the stage's declared
  // output shape (spaceIsStated, stageOutputShape).
  std::vector<LongType> space;
  // The [outer, inner] space the stage's `rows` positions form when its
  // template contracts over them as a matrix (a groups==1 convolution GEMM's
  // [M, N] or [N, M], ConvolutionGemmTemplates.h's convolutionGemmTiledSpace):
  // a position's flat index is outer * inner extent + inner. The template-
  // declared half of ADR-0162's StageGeometry contract (StageSchedule.h's
  // stageGeometry()); the lane's ScheduleLimits decide whether a program
  // presents a tile of it (ProgramHolds::TILE). Empty (the default) means a
  // plain positional/ordered-row stage. Appended after `space`, not inserted
  // earlier: several call sites (KvCacheStageHooks.h, PagedKvAppendStageHooks.h,
  // TadSlotMoveStageHooks.h) already construct KernelStage with 6 positional
  // initializers ending at `space`; a field inserted before it would silently
  // shift those values onto the wrong member.
  std::vector<LongType> tiledSpace;
  // -1, or which of a composed part's own stages this flattened stage is
  // (a separable convolution's part that is itself a staged GEMM: 0 its
  // CONTRACT, 1 its epilogue; RowDispatchStages.cpp). Kept apart from
  // gridPass: publishes() and every lane's grid scheduling read gridPass.
  // Appended last for the same positional-initializer reason as tiledSpace.
  int composedStage = -1;
  // How many of `scratch`'s leading entries are a GRID fold's per-pass
  // partial buffers (appendFoldStages): 0 outside a GRID fold. A family may
  // bind further scratch after them (LossStageHooks.h's `finished`), so the
  // scratch count never says which stage publishes and which merges.
  // Appended last for the same positional-initializer reason as tiledSpace.
  int gridPartials = 0;
  // ADR-0194 section 5: empty, the stage's row count is the plan-time `rows`;
  // otherwise it is the product of these extents, read from the kernel's
  // SHAPE_TABLE (stageRowCount, RowDispatchTemplates.h), so the count is a value
  // of the call, not a constant of the kernel text. The converting family fills
  // it; dispatchStages admits it only on a lane that reads it
  // (LaneTableTraits::stageRowsFromShapeTable) and only when the live product is
  // `rows`, which the host still sizes the launch from. Appended last for the
  // same positional-initializer reason as tiledSpace.
  std::vector<KernelStageExtent> rowExtents;
  // `space` is the stage's index space even when it is empty: a rank-0 space
  // stated on purpose (a composed part whose own result is a scalar,
  // appendPartStages), never the "select the declared output" default.
  // Appended last for the same positional-initializer reason as tiledSpace.
  bool spaceStated = false;
  // Starting index of the `gridPartials` GRID partial buffers inside `scratch`:
  // 0 for uncomposed stages (where appendFoldStages places them first and a
  // family like LossStageHooks may append trailing `finished` scratch), or the
  // prepended `touched` count when appendPartStages flattens a composed part.
  // Appended last for the same positional-initializer reason as tiledSpace.
  int gridPartialsOffset = 0;
  // A GRID pass's stage, which only publishes its blocks' partials (one
  // scratch per pass): the part's value is its merge stage's (gridPass ==
  // gridPartials).
  bool publishes() const { return gridPass >= 0 && gridPass < gridPartials; }
  // Whether `space` names the stage's index space (stated, or any non-empty
  // space a family wrote) rather than deferring to its declared output.
  bool spaceIsStated() const { return spaceStated || !space.empty(); }
};

// A stage range the program runs `trips` times in order (ADR-0184 decision 3, U7 rowgraph-loop: a RowGraph
// LOOP node's body). The body's stages appear ONCE in KernelStages::stages, so every module is built once,
// whatever the trip count; the executor repeats the range (stageLaunchOrder, RowDispatch.h). Every round binds
// the same arguments -- the carried state lives in plan-owned scratch that the body's last stages copy back --
// so a round needs no host write and a captured graph replays it unchanged. Ranges nest properly: two loops
// are disjoint, or one holds the other.
struct KernelStageLoop {
  size_t first = 0;
  size_t count = 0;
  LongType trips = 0;
};

struct KernelStages {
  std::vector<KernelStage> stages;
  std::vector<KernelScratch> scratch;
  // The stages are not the program's one whole dispatch.
  bool staged = false;
  std::string rejection;
  bool ok() const { return rejection.empty(); }
  // The stage ranges the program repeats; empty for a straight-line program. Appended last, so every
  // positional initializer stays valid.
  std::vector<KernelStageLoop> loops;
};

// An optimizer update is one positions stage. Its complete state transition
// (including read-before-write ordering and storage conversions) is
// emitOptimizerUpdaterProgram in OptimizerUpdaterContract.h. A lane schedules
// these positions; it never chooses separate passes for gradient/state roles.
inline KernelStages optimizerUpdaterStagesOf(LongType elements) {
  KernelStages plan;
  plan.staged = true;
  if (elements < 0) {
    plan.rejection = "optimizer updater stage has a negative element count";
    return plan;
  }
  plan.stages.push_back(KernelStage{-1, -1, elements, 0, {}});
  return plan;
}

// Independent CONTRACT results are separate stages of the same program.
// Each part writes its complete logical output; launch tiling is supplied by
// the lane's contraction primitive, never encoded in the program's work.
inline KernelStages contractionStagesOf(const std::vector<LongType>& outputElements) {
  KernelStages plan;
  plan.staged = outputElements.size() > 1;
  for (size_t part = 0; part < outputElements.size(); ++part) {
    if (outputElements[part] < 0) {
      plan.rejection = "CONTRACT stage has a negative output extent";
      return plan;
    }
    plan.stages.push_back(KernelStage{static_cast<int>(part), -1, outputElements[part], 0, {}});
  }
  return plan;
}

namespace kernel_templates {

// Part `part`'s stages: `passes` folding `rows` slices in `order`, one stage
// unless the order spreads a value pass over a grid of blocks (gridPass, one
// slice), which then publishes each pass's block partials into scratch of its
// own before the merge stage reads them.
inline void appendFoldStages(KernelStages& plan, int part, LongType rows, const ReduceOrder& order,
                             const std::vector<ReducePass>& passes, DataType accumulator) {
  const bool grid = order.blocks > 1 && !passes.empty() && !reduceMonoidIsIndex(passes.back().monoid);
  if (!grid) {
    plan.stages.push_back(KernelStage{part, -1, rows, order.lanes, {}});
    return;
  }
  plan.staged = true;
  std::vector<int> scratch;
  for (const ReducePass& pass : passes) {
    scratch.push_back(static_cast<int>(plan.scratch.size()));
    const DataType scratchType =
        pass.needsReducePosition ? DataType::INT64
                                 : (pass.accumulator != DataType::UNKNOWN ? pass.accumulator : accumulator);
    plan.scratch.push_back(KernelScratch{
        static_cast<LongType>(order.blocks) * static_cast<LongType>(1 + pass.extras.size()), scratchType});
  }
  for (size_t p = 0; p <= passes.size(); ++p) {
    plan.stages.push_back(
        KernelStage{part, static_cast<int>(p), p < passes.size() ? order.blocks : 1, order.lanes, scratch});
    plan.stages.back().gridPartials = static_cast<int>(passes.size());
  }
}

}  // namespace kernel_templates

// A reduction's stages, one contract per output (each member of a multi-output
// row folds its own): each output's fold over its elements in its native
// order, an identity output's copy over its positions. Staged when there is
// more than one output, or a fold spreads over a grid.
inline KernelStages reduceStagesOf(const std::vector<ReduceContract>& outputs) {
  KernelStages plan;
  plan.staged = outputs.size() > 1;
  for (size_t o = 0; o < outputs.size(); ++o) {
    const ReduceContract& contract = outputs[o];
    if (!contract.supported()) {
      plan.rejection = contract.reason;
      return plan;
    }
    const LongType rows = kernel_templates::elementsOf(contract.outputShape);
    if (contract.identity) {
      plan.stages.push_back(KernelStage{static_cast<int>(o), -1, rows, 0, {}});
      continue;
    }
    ReduceOrder order;
    plan.rejection = nativeReduceOrder(contract, order);
    if (!plan.ok()) return plan;
    const ReduceProgram program = reduceProgramOf(contract);
    if (!program.ok()) {
      plan.rejection = program.error;
      return plan;
    }
    kernel_templates::appendFoldStages(plan, static_cast<int>(o), rows, order, program.passes,
                                       contract.accumulatorType);
  }
  return plan;
}

// The rows a normalization's row kernel covers: the input's elements over
// the elements one row normalizes.
inline LongType normRowCount(const NormContract& contract) {
  return contract.count > 0 ? kernel_templates::elementsOf(contract.inputShape) / contract.count : 0;
}

// Whether parameter gradient k sums ONE term per element (normParamSumCount
// == 1: the gradient has as many elements as the input, so each element's
// sum covers exactly the one position the row stage already visits). Such a
// gradient is the sum's one-term value, start + term (oneTermSumGraph,
// KernelTemplates.h), written by the row stage at that position: no scratch,
// no stage of its own. Every stage planner and its admission mirror
// (ProgramPrimitives.cpp foldsOfNorm/exprSourcesOfNorm) reads this one rule.
inline bool normParamWrittenByRowStage(const NormContract& contract, const NormProgram& program, size_t k) {
  return normParamSumCount(contract, program.paramOutputs.at(k).like) == 1;
}

// What a windowed program's first stage keeps per position for its second: each
// pass before the staged pass (the staged term and the epilogue read them) and
// the staged term itself -- or, with no staged term, each pass. Entry e of the
// position p (the row * count + position of its element) is scratch[p * entries
// + e]: the passes in order, then the staged term.
inline LongType normWindowEntries(const NormProgram& program) {
  return program.hasStagedTerm() ? static_cast<LongType>(program.stagedPass) + 1
                                 : static_cast<LongType>(program.passes.size());
}

// A normalization's stages: its rows, one ordered row each. With parameter
// gradients that sum more than one term the rows also store each row's pass
// values into scratch, and gradient j then folds each of its elements over
// them in its own order (nativeNormParamOrder), as part 1 + j. A gradient
// summing one term is written by the rows themselves
// (normParamWrittenByRowStage); a row with only such gradients is one
// unstaged row kernel.
// A WINDOWED program (NormProgram::windowed) is always two stages over one
// scratch, each row one invocation sweeping its positions: part 0 folds every own
// window (and the staged term) and keeps them per position
// (normWindowEntries); part 1 folds the staged pass over its mirrored window and
// writes the output. No position's output is written before every position's
// window of the input has been read, so the output may be exactly the input view
// (lrn and lrn_bp are inplaceable, helpers/cpu/lrn.cpp).
inline KernelStages normStagesOf(const NormContract& contract) {
  KernelStages plan;
  if (!contract.supported() || !contract.row) {
    plan.rejection = contract.supported() ? "normalization has no KernelSpec row" : contract.reason;
    return plan;
  }
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (!program.ok()) {
    plan.rejection = program.error;
    return plan;
  }
  if (program.paramOutputs.size() != contract.paramOutputTypes.size() ||
      program.paramOutputs.size() != contract.paramOutputShapes.size()) {
    plan.rejection = "normalization parameter-gradient outputs differ from the row program";
    return plan;
  }
  if (program.windowed) {
    if (!program.paramOutputs.empty() || contract.hiddenSlot >= 0 || program.hasPrologue()) {
      plan.rejection = contract.row->name + " windows its passes, and a windowed program stores no hidden output, "
                                            "prologue or parameter gradient";
      return plan;
    }
    const LongType rows = normRowCount(contract);
    plan.staged = true;
    plan.scratch.push_back(KernelScratch{
        std::max<LongType>(1, kernel_templates::elementsOf(contract.inputShape) * normWindowEntries(program)),
        contract.accumulatorType});
    plan.stages.push_back(KernelStage{0, -1, rows, 1, {0}});
    plan.stages.push_back(KernelStage{1, -1, rows, 1, {0}});
    return plan;
  }
  // A direct gradient (NormParamOutput::direct) is stored by the row stage, so it sums one position.
  for (size_t j = 0; j < program.paramOutputs.size(); ++j)
    if (program.paramOutputs[j].direct && !normParamWrittenByRowStage(contract, program, j)) {
      plan.rejection = contract.row->name + " stores parameter gradient " + std::to_string(j) +
                       " as one term per element, and it sums more than one position";
      return plan;
    }
  ReduceOrder order;
  plan.rejection = nativeNormOrder(contract, order);
  if (!plan.ok()) return plan;
  // A ROW-STATISTICS program (NormProgram::rowFolds) is always two stages over one scratch: part 0
  // folds each row's statistics (one ordered row each, order.lanes cooperating invocations) and
  // keeps them, rowStats() per row; part 1 is ONE row folding the kept statistics across the
  // rows in nativeNormRowsOrder and storing the scalar the rows epilogue yields.
  if (program.hasRowFolds()) {
    if (contract.hiddenSlot >= 0 || program.hasPrologue() || !program.paramOutputs.empty() || program.windowed) {
      plan.rejection = contract.row->name +
                       " folds its rows, and a row-statistics program stores no hidden output, prologue, "
                       "parameter gradient or window";
      return plan;
    }
    ReduceOrder rowsOrder;
    plan.rejection = nativeNormRowsOrder(contract, rowsOrder);
    if (!plan.ok()) return plan;
    plan.staged = true;
    plan.scratch.push_back(KernelScratch{
        std::max<LongType>(1, normRowCount(contract) * static_cast<LongType>(program.rowStats())),
        contract.accumulatorType});
    plan.stages.push_back(KernelStage{0, -1, normRowCount(contract), order.lanes, {0}});
    plan.stages.push_back(KernelStage{1, -1, 1, rowsOrder.lanes, {0}});
    return plan;
  }
  const LongType rows = normRowCount(contract);
  std::vector<size_t> summed;
  for (size_t j = 0; j < contract.paramOutputTypes.size(); ++j)
    if (!normParamWrittenByRowStage(contract, program, j)) summed.push_back(j);
  if (summed.empty()) {
    plan.stages.push_back(KernelStage{-1, -1, rows, order.lanes, {}});
    return plan;
  }
  plan.staged = true;
  plan.scratch.push_back(KernelScratch{std::max<LongType>(1, rows * static_cast<LongType>(program.passes.size())),
                                       contract.accumulatorType});
  plan.stages.push_back(KernelStage{0, -1, rows, order.lanes, {0}});
  for (const size_t j : summed) {
    ReduceOrder gradient;
    plan.rejection = nativeNormParamOrder(contract, static_cast<int>(j), LaneFoldOrder::DEVICE_BLOCK, gradient);
    if (!plan.ok()) return plan;
    plan.stages.push_back(KernelStage{1 + static_cast<int>(j), -1,
                                      kernel_templates::elementsOf(contract.paramOutputShapes.at(j)), gradient.lanes,
                                      {0}});
  }
  return plan;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNEL_LANE_TABLES_H
