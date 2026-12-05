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

#ifndef LIBND4J_KERNELSPEC_ORDERREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_ORDERREGIONMAPPING_H

#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

// ADR-0159 gap G8: the ORDER/1 delegation region, projected from the one shared OrderContract
// (RowDispatch::order, filled by describeOrderContract -- the same decode
// ops/declarable/platform/accelerate/utilities.cpp's legacy_sort PLATFORM_IMPL already reads
// through describeEagerOrderContract). Before this file existed, dispatchProgramMetadata had no
// `case RowProgramKind::ORDER` at all (confirmed by rowProgramKindName's switch being the ONLY
// place the ORDER kind appeared in RowDispatch.cpp): a sort/top_k/in_top_k row fell straight into
// the `default:` decline and stayed NATIVE regardless of what any vendor registered.
//
// Unlike REDUCE/NORM, ORDER has no map/combine ExprGraph program (OrderContract.h's own doc: "the
// comparator IS the whole op ... what a lane must reproduce is the native COMPARE-EXCHANGE
// SCHEDULE, not an expression graph"), so this region's vocabulary is purely structural: which
// OrderKind, which axes, ascending/descending, top_k's sorted/k. A LOWERING lane that expands the
// bitonic network itself (IndexedWriteStageHooks.cpp's ORDER family stage) reads `d.order` directly
// and is unaffected by this file.
//
// This region serves BOTH ProgramRoute values (Track B, "whole-lane per-position design" §3.2):
// DELEGATE for a vendor sort/top_k ABI (OpenVINO/oneDNN Graph/ACL/NNAPI), and TRANSLATE for a
// LOWERING whole lane that builds its own native sort IR node (MLX's mx::sort/mx::argsort,
// StableHLO's stablehlo.sort) instead of a vendor call. Every builder below takes an explicit
// `route`; `KernelLane`'s constructor (KernelTemplates.h) rejects a DELEGATE mapping registered on
// a LOWERING lane, so passing the wrong route for a lane's kind fails at registration, not silently.
//
// The projected attribute vocabulary ("constraint" names are matched at resolution and carried on
// the call's constraints; the rest pass through):
//   compute_type   {storage}                                                      (constraint)
//   storage_type    {storage}                                                      (constraint)
//   order_kind      {OrderKind}                                                    (constraint)
//   axes            sorted dims: empty for FULL_SORT/PAIR_SORT (whole flattened line), TAD_SORT/
//                   PAIR_TAD_SORT's own dims, or {rank - 1} for TOP_K/IN_TOP_K
//   order           {descending, sorted, k}   sorted/k meaningful for TOP_K only
//   order_pair_storage {pairType}   PAIR_SORT/PAIR_TAD_SORT only
// One result for FULL_SORT/TAD_SORT; two for PAIR_SORT/PAIR_TAD_SORT (the sort key, then the
// companion permuted alongside it) and for TOP_K (values, then INT32/INT64 indices); one BOOL
// result for IN_TOP_K. Every slot input/output binds in order (variadic): region input 0 is always
// the primary sorted/compared operand; input 1 is the paired companion (PAIR_SORT/PAIR_TAD_SORT) or
// the membership target (IN_TOP_K) when `order_kind` calls for one. top_k's own optional scalar k
// input (when wired as input 1 rather than an iArg) is NOT a region operand: its value is already
// resolved into the `order` attribute's own k, the same value-baked-into-the-contract convention
// REDUCE's wired axes input resolves into `axes` rather than staying a tensor operand.
//
// CROSS-BACKEND CAVEAT (OrderContract.h, not introduced here): an EMIT (DELEGATE) lane reproduces
// its OWN backend's native tie-breaking for duplicate keys, never guaranteed to match another EMIT
// lane's -- ORDER/1 parity across two DELEGATE vendors is only promised for inputs without
// duplicate keys along the sorted axis.
namespace sd {
namespace kernelspec {

// dispatchProgramMetadata's ORDER case: fills `result` with the vocabulary above and returns true,
// or sets result.reason and returns false.
bool projectOrderRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// The ORDER/1 mapping a vendor single/paired sort primitive registers: `paired` selects PAIR_SORT/
// PAIR_TAD_SORT over FULL_SORT/TAD_SORT; `tad` selects the along-dims form over the whole-flattened-
// line form. `storage` is both the compute and storage type (a comparator has no accumulator).
ProgramApiMapping sortRegionMapping(const char* api, const char* entry, int revision, DataType storage, bool paired,
                                    bool tad, ProgramRoute route = ProgramRoute::DELEGATE);

// The ORDER/1 mapping a vendor top_k primitive registers. `indexType` (INT64 by default, matching
// top_k.cpp's own DECLARE_SHAPE_FN default) is output 1's dtype, pinned to `output_storage_1`
// independently of `storage` -- the same structural shape indexReduceRegionMapping's own
// `indexType` parameter states for REDUCE/1.
ProgramApiMapping topkRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                    DataType indexType = DataType::INT64, ProgramRoute route = ProgramRoute::DELEGATE);

// The ORDER/1 mapping a vendor in_top_k (membership test) primitive registers. Output 0 is always
// BOOL (`output_storage_0` pinned to it), independent of `storage` (the predictions' own dtype).
ProgramApiMapping inTopKRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      ProgramRoute route = ProgramRoute::DELEGATE);

// The one shared decode every ORDER/1 VendorPrimitive calls instead of parsing call attributes
// itself. `reason` non-empty means the call's attributes do not state a complete region (never
// expected for a call projectOrderRegion produced).
struct OrderRegion {
  std::string reason;
  bool ok() const { return reason.empty(); }

  OrderKind kind = OrderKind::FULL_SORT;
  std::vector<int> axes;
  bool descending = false;
  bool sorted = true;  // TOP_K only; true (native's default) otherwise
  int k = 1;            // TOP_K/IN_TOP_K only

  // Positions in the call's inputs/outputs (every slot input/output, in the native op's order).
  int dataInput = 0;
  int pairInput = -1;    // PAIR_SORT/PAIR_TAD_SORT only
  int targetInput = -1;  // IN_TOP_K only
  int valuesOutput = 0;
  // PAIR_SORT/PAIR_TAD_SORT's permuted companion output, or TOP_K's index output; -1 otherwise.
  int secondOutput = -1;
  DataType pairStorage = DataType::UNKNOWN;  // PAIR_SORT/PAIR_TAD_SORT only
};

OrderRegion decodeOrderRegion(const ResolvedProgramCall& call);

// The pass-through attributes decodeOrderRegion reads with the throwing accessors (callInts).
// Every ORDER/1 VendorPrimitive returns this from attributeReads(), so the registration audit
// checks the one list both sides share. order_kind is read through callAttribute (it is a
// constraint on every builder above, never a plain projection) and is not listed; order_pair_storage
// is likewise optional/conditional (PAIR_SORT/PAIR_TAD_SORT only) and read through callAttribute.
const std::vector<const char*>& orderAttributeReads();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ORDERREGIONMAPPING_H
