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

#ifndef LIBND4J_KERNELSPEC_ORDERCONTRACT_H
#define LIBND4J_KERNELSPEC_ORDERCONTRACT_H

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// The ORDER token (ADR-0141 M5 INDEX, SCAN and ORDER composite, no prior
// token), decoded once for every lane, covering
// ops/declarable/generic/transforms/legacy_sort.cpp's family
// (legacy_sort[_tad], legacy_sort_by_key/by_value[_tad]) and
// ops/declarable/generic/parity_ops/top_k.cpp + in_top_k.cpp.
//
// Deliberately NOT covered here, each for a concrete, stated reason -- not
// silently dropped:
//  - the token-sampler filters (sampling_penalties, typical_p_filter,
//    xtc_filter, token_sample): NOT an ORDER row at all -- each is a
//    row program over the last sequence position (history counts, row
//    max/entropy, a gate draw), fully modeled by its own dedicated
//    contract (TokenFilterContract.h for the first three,
//    TokenSamplerContract.h for token_sample) and emitted by
//    emitTokenFilterProgram/TokenStageHooks.h. Confirmed admitting
//    correctly via describeTokenFilterContractFromShapes /
//    describeTokenSamplerContractFromShapes (both explicitly tolerate
//    omitted TArgs/IArgs -- "generic/nn/token_sample.cpp explicitly
//    permits omitted arguments," TokenSamplerContract.cpp:111). This was
//    previously (mis)listed here as a pending OrderContract extension;
//    it never was one.
//
// Unlike REDUCE/SCAN, ORDER is not a fold to a value or a running
// accumulator -- it is a permutation-producer (a full sort, a sort along
// some axes, a sort of one operand that carries a second operand along for
// the ride, or a top-k selection). There is therefore no ORDER "program" of
// map/combine expressions the way ReduceProgram/ScanProgram have one: the
// comparator IS the whole op (ascending/descending key comparison), and
// what a lane must reproduce is the native COMPARE-EXCHANGE SCHEDULE
// (BitonicNetwork.h / OrderAssociation), not an expression graph.
//
// CROSS-BACKEND CAVEAT (pre-existing, not introduced here, also stated in
// BitonicNetwork.h): CPU's native sort is unstable; CUDA/Vulkan's bitonic
// network is a different, deterministic association. An EMIT lane (one with
// its own native sort primitive) reproduces its OWN backend's native
// tie-breaking, so tied keys are NOT guaranteed to land in the same
// relative order across two EMIT lanes; cross-backend ORDER parity across
// EMIT lanes can only be promised for inputs without duplicate keys along
// the sorted axis. An EXPAND lane (no native primitive, folding the
// bitonic network itself) instead compares on the composite
// (key, originalIndex) key BitonicNetwork.h states, which is always
// stable and deterministic -- that rule is what lets EXPAND lanes satisfy
// ADR-0128's scatter-grouping order, top_k's tie order and legacy_sort's
// documented order, independent of the separate CPU-vs-CUDA EMIT gap above.
namespace sd {
namespace kernelspec {

// The structural shape of an ORDER row's arguments and outputs -- a
// taxonomy of argument/output SHAPES (mirroring ReduceAxesArg's
// INPUT_THEN_IARGS/IARGS_THEN_INPUT/LAST_AXIS taxonomy), never a per-op-name
// tag.
enum class OrderKind : uint8_t {
  // legacy_sort: one operand, the whole flattened array is the sort line.
  FULL_SORT = 0,
  // legacy_sort_tad: one operand, sorted along the dims in iArgs.
  TAD_SORT,
  // legacy_sort_by_key / legacy_sort_by_value: two operands (the sort key
  // and the value permuted alongside it), whole flattened array.
  PAIR_SORT,
  // legacy_sort_by_key_tad / legacy_sort_by_value_tad: PAIR_SORT along the
  // dims in iArgs.
  PAIR_TAD_SORT,
  // top_k: one operand, always sorted along its last axis; k from input 1
  // or iArg 0 (default 1); two outputs (values, INT64 indices).
  TOP_K,
  // in_top_k: predictions/target membership test against k from iArg 0;
  // one BOOL output, not a permutation of its input.
  IN_TOP_K,
};

// The ADR-0141 ORDER comparator, for an EXPAND lane with no native sort
// primitive to call ops/declarable/helpers/top_k.h's legacySortComesBefore /
// legacySortExchangeGreater from (BitonicNetwork.h's CROSS-BACKEND CAVEAT
// states which lanes those are). Stated once here as kexpr data (ExprOp
// nodes, KernelExpr.h) so a lane's own translator lowers it instead of a
// lane hand-rolling its own comparator -- the violation this contract
// closes (see ADR-0141).
//
// NOT one ExprGraph. KernelExpr.h: "compute type is per expression [per
// ExprGraph], not per node" -- a single graph cannot mix a float key compute
// type with integer index compute, and original indices must NEVER compare
// in float (fp32 stops being exact past 2^24; a composite-key stability
// fix that silently reintroduced that bug while "fixing" ties would be
// worse than the bug it fixes). So the comparator is two small graphs plus
// one structural combination rule a lane wires itself, never a third node
// mixing the two compute types:
//
//   keyBefore   (OrderComparator::keyCompute -- NATIVE_FLOAT/DOUBLE for a
//                float key, INTEGRAL for an integer key, chosen the same
//                way any other KernelTypeSignature::compute is chosen for
//                the row's actual key dtype). INPUT(0) = key a, INPUT(1) =
//                key b. Two outputs:
//                  output 0 (keyDecides): true when the key comparison
//                    alone fixes the order -- exactly one of a, b is NaN
//                    (meaningless, and always false, under an INTEGRAL key:
//                    CMP_NE(a, a) never holds for exact arithmetic, so the
//                    whole NaN branch below degenerates harmlessly, the
//                    same way legacySortComesBefore<T> degenerates for an
//                    integer T), or both are non-NaN and unequal.
//                  output 1 (keyBefore): "a before b" when keyDecides is
//                    true -- NaN ranks greatest magnitude-wise in both
//                    directions (ascending: NaN last; descending: NaN
//                    first), exactly as an ordinary large value would.
//   indexBefore (always INTEGRAL -- not a caller choice, a fixed fact of
//                this comparator). INPUT(0) = original index ia, INPUT(1) =
//                original index ib. One output: ia < ib, always -- the
//                tie-break is ascending in BOTH directions, never
//                counter-rotated by `descending` here. (That
//                counter-rotation is a detail of one *specific*
//                exchange-style network wiring this direction-independent
//                result into its own ambient flip --
//                legacySortExchangeGreater derives it mechanically from
//                legacySortComesBefore's direction-independent tie rule in
//                native code; a lane building its own exchange-style
//                network over indexBefore derives it the same way, which is
//                lane wiring, not comparator data.)
//
// The comparator's value is "keyDecides ? keyBefore : indexBefore" -- a
// STRUCTURAL combination rule documented here, which a lane wires as its
// own select of two already-lowered booleans, never a third ExprGraph node
// that would have to mix keyCompute with INTEGRAL.
//
// Provably the same policy as the native reference, not merely documented
// as equivalent: orderComesBeforeExpr's body below is built from the
// identical case split (NaN-vs-NaN, NaN-vs-non-NaN, unequal non-NaN, tie)
// legacySortComesBefore's body states, so a reviewer diffs the two
// side by side.
struct OrderComparator {
  // NATIVE_FLOAT, DOUBLE or INTEGRAL -- matches the sorted key's own
  // storage type, the same way a KernelTypeSignature's own `compute` field
  // matches its row's storage type (KernelSpec.h).
  KernelComputeType keyCompute = KernelComputeType::NATIVE_FLOAT;
  ExprGraph keyBefore;    // outputs: [0] = keyDecides, [1] = keyBefore
  ExprGraph indexBefore;  // output: [0] = ia < ib
};

// `descending` is resolved here, at contract-build time, like every other
// OrderContract field -- kexpr has no runtime boolean scalar param, and
// legacy_sort's `descending` is already a per-plan compile-time constant
// (DynamicShapePlanCompiler compiles one plan per resolved bArg), so this
// bakes one of two fixed variants rather than building one graph with a
// runtime branch node. `keyCompute` is stamped onto the result unchanged
// (the key graph's own nodes are compute-type-agnostic by construction --
// CMP_NE/CMP_LT/CMP_GT/SELECT all degenerate correctly under INTEGRAL, see
// the OrderComparator doc comment above -- so one graph shape serves every
// key dtype; the caller only needs to tell the interpreter which compute
// type to run it under).
OrderComparator orderComesBeforeExpr(bool descending, KernelComputeType keyCompute = KernelComputeType::NATIVE_FLOAT);

struct OrderContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  OrderKind kind = OrderKind::FULL_SORT;
  // Dispatch-local source (input i is i, output k is numInputs + k) of the
  // primary sorted operand (the sort key for PAIR_SORT/PAIR_TAD_SORT; the sole operand
  // otherwise) and, for PAIR_SORT/PAIR_TAD_SORT only, the operand permuted
  // alongside it (-1 when `kind` has no second operand).
  int dataSrc = 0;
  int pairSrc = -1;
  // top_k/in_top_k's target/predictions operand; -1 for every sort kind.
  int targetSrc = -1;
  std::vector<int> outSlots;
  std::vector<LongType> inputShape;
  // Sorted dims, ascending and distinct (TAD_SORT/PAIR_TAD_SORT only; empty
  // for FULL_SORT/PAIR_SORT, which sort the whole flattened line, and for
  // TOP_K/IN_TOP_K, which always resolve to {rank - 1} -- never a reading
  // convention for those two, a fixed structural fact).
  std::vector<int> dims;
  // legacy_sort family: bArg 0, default false (ascending).
  bool descending = false;
  // TOP_K only: bArg 0, default true (top_k.cpp's `needSort`).
  bool sorted = true;
  // TOP_K/IN_TOP_K only: input 1's scalar value when wired (top_k width 2),
  // else iArg 0, else the op's own default (1 for TOP_K; in_top_k requires
  // iArg 0).
  int k = 1;
  DataType inputType = DataType::UNKNOWN;
  DataType pairType = DataType::UNKNOWN;
  std::vector<LongType> outputShape;
  bool supported() const { return reason.empty(); }
};

// The contract of the described ORDER slot, identified by its op-table row.
// `dims` (TAD_SORT/PAIR_TAD_SORT) is read from iArgs the way legacy_sort_tad
// reads them -- no wired-axis-input form exists for ORDER, unlike
// REDUCE/SCAN. top_k's wired k input supplies its fixed values when the
// descriptor holds them; otherwise the recorded output shape's last extent is
// k (top_k's own shape function wrote it from that value).
OrderContract describeOrderContract(const SlotDescriptor& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ORDERCONTRACT_H
