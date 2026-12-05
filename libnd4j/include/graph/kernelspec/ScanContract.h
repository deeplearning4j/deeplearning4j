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

#ifndef LIBND4J_KERNELSPEC_SCANCONTRACT_H
#define LIBND4J_KERNELSPEC_SCANCONTRACT_H

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// The SCAN token (ADR-0141 M5 INDEX, SCAN and ORDER), decoded once for every
// lane, mirroring ReduceContract.h's split of "what a slot folds" from "the
// value it computes":
//  - ScanContract: what a scan slot folds (its data operand, the dims it
//    scans along or `wholeArray`, `exclusive`/`reverse` as effective values
//    -- already resolved the way the native op resolves them, including
//    cumsum_bp's reverse negation, so a lane never re-derives that quirk),
//    decoded from the op's inputs and args the way the native op reads them
//    (ops/declarable/generic/transforms/cumsum.cpp).
//  - ScanProgram: the value it computes, as the one-step fold a lane runs
//    along the resolved dims: acc = combine(acc, map(element)), seeded at
//    the monoid's identity (or `start` when the row overrides it), in the
//    association ScanBlock.h states for the row's backend.
// A kernel lane runs the SCAN template with this fold; a graph lane emits the
// map/combine KernelExpr statements inside the template's loop. A non-empty
// `reason`/`error` puts the slot outside the token, and it runs natively.
namespace sd {
namespace kernelspec {

// cumsum: ADD. cumprod: MUL. Both propagate NaN exactly as reduceMonoidOf's
// SUM/PROD do (the native prefix() helper's combine has no NaN special
// case), so a NaN anywhere at or before a position (in scan order) poisons
// every later position along that line. ReduceMonoid::MAX/MIN no longer skip
// NaN either (ADR-0182: the first NaN wins and keeps its bits), but that is a
// selection rule, not a propagated sum; SCAN has no MAX/MIN monoid.
// AFFINE is the general affine-composition monoid every linear-recurrence
// scan reduces to: state (a, b) represents the affine map S -> a*S + b;
// two states compose as (a2*a1, a2*b1 + b2) (apply state 1, then state 2,
// to S), which is associative with identity (1, 0) -- a genuine monoid, so
// the same SERIAL/KOGGE_STONE_TILED association machinery ADD/MUL already
// run (ScanBlock.h) applies to it unchanged. cumprod_bp is its first
// consumer (scanProgramOfAffine below): its backward recurrence
// S[k] = g'[k] + x[next]*S[next] is exactly the affine fold of per-element
// state (a_k, b_k) = (x[next], g'[k]) in scan order, b-component only (see
// ScanStageHooks.h's scan_stage::AFFINE_FOLD, the row-dispatch lane this
// is wired through). Any future linear-recurrence scan (SSM/linear-
// attention-style) reuses this same monoid rather than growing its own.
enum class ScanMonoid : uint8_t { ADD = 0, MUL, AFFINE };

const char* scanMonoidName(ScanMonoid m);
// The monoid's identity: 0 for ADD, 1 for MUL (prefixIdentity<AccT, Product>
// in helpers/cuda/prefix.cu; the CPU fold in helpers/cpu/prefix.cpp seeds
// the same way), 1 for AFFINE's "a" component (scanMonoidIdentityB below
// is AFFINE's "b" component; ADD/MUL never read it).
double scanMonoidIdentity(ScanMonoid m);
// AFFINE's "b"-component identity (always 0). ADD/MUL have no b-component
// and never call this; it exists so AFFINE's two-sided identity (1, 0) is
// as centrally defined as its "a" side, instead of a bare literal at every
// call site.
double scanMonoidIdentityB(ScanMonoid m);

// The one-step fold of a scan program: acc = combine(acc, map(element)).
//   map:     INPUT(0) = element
//   combine: INPUT(0) = accumulator, INPUT(1) = map(element)
// ADD/MUL combine as acc + m / acc * m -- the same expression every lane
// (native CPU serial fold, native CUDA Kogge-Stone tile, and every
// non-native lane) runs; only the association folding them (ScanBlock.h)
// differs per backend, never the expression.
//
// AFFINE uses the same struct but a wider step: map/mapB each read the
// SAME per-element inputs (INPUT(i) = i-th stage input, e.g. x and gradOut)
// and produce the element's own (a, b); combine/combineB each read all
// four state components (INPUT(0)=accA, INPUT(1)=accB, INPUT(2)=a,
// INPUT(3)=b) and produce the composed (a2*a1, a2*b1+b2) above, one
// component per graph since every ExprGraph here has exactly one root.
// ADD/MUL never populate startB/mapB/combineB (left at their defaults).
struct ScanProgram {
  std::string error;
  ScanMonoid monoid = ScanMonoid::ADD;
  double start = 0.0;
  ExprGraph map;
  ExprGraph combine;
  // AFFINE only (see struct doc above); ADD/MUL leave these at their
  // defaults and no lane reads them for those monoids.
  double startB = 0.0;
  ExprGraph mapB;
  ExprGraph combineB;
  // combineB for a fold whose first state has no predecessor: INPUT(0..3) as combineB, INPUT(4)
  // nonzero where the predecessor exists. Where it does not the result is INPUT(3) itself --
  // cumprodBpScan's `sHere = gPrime` -- so the stand-in identity is never multiplied or added: a
  // non-finite a2 cannot turn it into NaN and a -0 b2 keeps its sign.
  ExprGraph combineBWhere;
  bool ok() const { return error.empty(); }
};

ScanProgram scanProgramOf(ScanMonoid monoid, double start, ExprGraph map, ExprGraph combine);
// The ADD/MUL program for a row with no map (the plain cumsum/cumprod
// fold): map is the identity expression, combine is the monoid's own.
ScanProgram scanProgramOfMonoid(ScanMonoid monoid);
// The one, centrally-defined AFFINE program: map/mapB are the identity
// reads of a 2-input element (INPUT(0) -> a, INPUT(1) -> b); combine/
// combineB implement (a2*a1, a2*b1+b2); start/startB are the (1, 0)
// identity. Every AFFINE consumer (ScanStageHooks.h's scan_stage::AFFINE_FOLD,
// which serves the CUMPROD_BP expansion) shares this one definition rather
// than re-deriving it.
ScanProgram scanProgramOfAffine();

// SCAN rows whose math is not a single acc = combine(acc, map(element)) fold
// (ADR-0141 M5). NONE for cumsum/cumprod/cumsum_bp -- scanProgramOfMonoid
// states their math completely; a lane runs exactly one ScanBlock-associated
// fold for those rows.
enum class ScanExpansion : uint8_t {
  NONE = 0,
  // cumprod_bp (ops/declarable/generic/transforms/cumprod.cpp), exact at
  // zero inputs because no step divides by x. gradOut is broadcast when it
  // is a single-element array (cumprod.cpp's
  // `gradOut->lengthOf() == 1 && output->lengthOf() > 1` branch). A lane
  // runs: (1) an ordinary
  // exclusive MUL scan of x, same direction as the row's own `reverse`,
  // producing P_k = the exclusive prefix product; (2) scan_stage::
  // AFFINE_FOLD (ScanStageHooks.h), the scanProgramOfAffine() fold of
  // (x, gradOut) in the OPPOSITE accumulation direction (S depends on the
  // NEXT state in scan order, so it folds scan-order-last-to-first while
  // stage 1 folds first-to-last), storing P_k * S_k -- never a division.
  // See helpers/prefix.{h,cpp,cu}'s cumprodBpScan for the native form of
  // the exact same recurrence.
  CUMPROD_BP,
  // cumprod_bp_scan (same file): the raw S term of CUMPROD_BP's own P*S
  // factoring WITHOUT the final multiply by P -- exactly helpers/prefix.h's
  // cumprodBpScan and no other computation. gradOut broadcasts exactly like
  // CUMPROD_BP's. A lane runs scan_stage::AFFINE_FOLD ALONE, in the same
  // opposite accumulation direction and with the same exclusive store
  // semantics, storing S_k itself: no prefix-product stage, no P scratch,
  // no scale. (CumProdBp.doDiff's second order calls this op twice, with
  // the same x but a different second input -- cumprod.cpp's own doc.)
  CUMPROD_BP_SCAN,
};

struct ScanContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // Plan source (< 0: external input -(src + 1)) of the data operand (input
  // 0 for cumsum/cumprod and the CUMPROD_BP/CUMPROD_BP_SCAN forward rescan;
  // gradOut for cumsum_bp -- whichever operand the native op actually folds)
  // and the slot's output slot.
  int dataSrc = 0, outSlot = 0;
  // An expansion's gradOut operand (CUMPROD_BP / CUMPROD_BP_SCAN; NONE for
  // every other row).
  ScanExpansion expansion = ScanExpansion::NONE;
  // An expansion's plan source (same < 0 convention as dataSrc) of gradOut,
  // the second operand the expansion folds: cumprod_bp's upstream gradient
  // or cumprod_bp_scan's recurrence term. 0 (meaningless) when expansion ==
  // NONE.
  int gradSrc = 0;
  // An expansion only: true when gradOut is a single-element array
  // broadcast against every output position (the cumprod.cpp broadcast
  // both expansion ops apply through applyTrueBroadcast before their scan).
  bool gradIsScalarBroadcast = false;
  // True when a second (axis-gradient) output is wired -- the axis was
  // given as input 1 rather than iArgs, so cumsum_bp/cumprod_bp's own
  // `OUTPUT_VARIABLE(1)->nullify()` runs: a lane must fill that output
  // with zero rather than compute anything for it (the axis is a discrete
  // argument; its gradient is always zero). Only ever true for the two
  // backward rows, and only when axesFromInput is also true.
  bool hasAxisGradientOutput = false;
  int axisGradientOutSlot = -1;
  // True when `dims` comes from input 1's values rather than trailing
  // iArgs (cumsum.cpp's `block.width() == 2` wired-axis case, the same
  // "must be stable across runs" rule as ReduceContract::axesFromInput):
  // a constant external input or a frozen-constant slot's output, or the
  // slot is outside the token.
  bool axesFromInput = false;
  int axesSrc = 0;
  std::vector<LongType> inputShape;
  // Scanned axes, ascending and distinct. Empty AND wholeArray both true
  // means the "all at once" case (cumsum.cpp: exactly 2 iArgs and no wired
  // axis input) -- the whole flattened array is one scan line.
  std::vector<int> dims;
  bool wholeArray = false;
  // Effective values already resolved the way the native op resolves them:
  // cumsum/cumprod pass through the op's own exclusive/reverse iArgs;
  // cumsum_bp passes exclusive through unchanged and negates reverse
  // (dL/dx_k sums g_i over every i the forward scan reaches from k: the
  // same scan run in the opposite direction with the same exclusivity).
  bool exclusive = false;
  bool reverse = false;
  // Scan is shape-preserving: outputShape == inputShape always.
  std::vector<LongType> outputShape;
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  // The dtype native holds every scan operand and intermediate in. A forward scan holds each element in
  // AggregateType<output> (helpers prefix_<X, Z>: sd_cast<X, AggT>, one cast at the store); cumsum_bp holds
  // resultType(output, gradOut), the array cumsum.cpp casts gradOut to and scans into itself. An expansion
  // (cumprod.cpp) casts x to gradOut's dtype, runs P, S and P*S in it, and reaches the output's dtype only at
  // its final assign.
  DataType heldType = DataType::UNKNOWN;
  bool supported() const { return reason.empty(); }
};

// The contract of the described scan slot, identified by its op-table row.
// Dims given as input 1 are its fixed values (SlotOperand::valuesKnown: a
// constant source or a keyed shape control); any other dims source puts the
// slot outside the token. Sources are dispatch-local (input i is i, output k is numInputs + k).
ScanContract describeScanContract(const SlotDescriptor& slot);

// Triton-dialect register/compile-time-tensor-size ceiling for
// ONE scan tile. ScanBlock.h's resolveScanBlock already bounds a tile by
// native CUDA's own SHARED_MEM_SIZE_PREFIX_SCAN budget; this is a
// SEPARATE, tighter ceiling on Triton's own compile-time tensor width
// (tt.make_range and everything derived from it is a fixed-size register
// tensor) -- a Triton SIMT/tensor lane still loops across multiple tiles
// for a line longer than one tile (ScanTemplates.h's emitTiledScanLine),
// so this bounds ONE TILE, never the line. The ceiling lives on the
// device's DeviceProfile (DeviceProfile::maxScanTileWidth, set once by the
// Triton profile builder in graph/gpu/TritonGraphBackend.cpp), not as a
// kernelspec-wide constant: admission (tritonScanAdmission) and emission
// (buildTritonScanModule) read the same profile field so they can never
// diverge on what "too wide for one Triton tile" means, and a future
// Triton target with a different register-tensor ceiling sets its own
// value without touching this header. A profile with no ceiling
// (maxScanTileWidth == 0, every non-Triton engine) never rejects a tile.
inline bool scanTileWidthExceedsTritonLimit(int64_t tileWidth, const DeviceProfile& profile) {
  return profile.maxScanTileWidth > 0 && tileWidth > profile.maxScanTileWidth;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCANCONTRACT_H
