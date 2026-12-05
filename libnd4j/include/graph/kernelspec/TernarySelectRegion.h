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

#ifndef LIBND4J_KERNELSPEC_TERNARYSELECTREGION_H
#define LIBND4J_KERNELSPEC_TERNARYSELECTREGION_H

#include <graph/kernelspec/ElementwiseBinaryRegion.h>

#include <cstdint>
#include <string>
#include <vector>

// TERNARY_SELECT/1 (ADR-0159 G18): the central three-tensor-stream
// per-element region z = truth(c) ? x : y that a vendor select primitive
// (ACL NESelect, oneDNN binary_select, vDSP/BNNS where, ...) delegates to.
// It is the three-stream sibling of ELEMENTWISE_BINARY/1 and lives on the
// same RowProgramKind::MAP case, split purely on tensor-stream count
// (RowDispatch.cpp's dispatchProgramMetadata) -- never on op name. Every row
// whose body is SELECT(TRUTH(INPUT c) | INPUT c, INPUT x, INPUT y) over three
// distinct stream inputs projects here: today `select` and the three-input
// `Where` (KernelSpecOpTable.cpp), whose alignments differ (the condition is
// LEADING for select, TRAILING_ELSE_LEADING for Where) and are carried as
// placements, never as op identity.
//
// Numerics: the condition is read by native truthiness (nonzero, any NaN
// true, any subnormal true -- kElementwiseTruthPolicy) in its own raw storage
// (KernelExprMapInput::rawTruthiness), and the picked value is copied
// unchanged: no arithmetic, so a vendor that copies bits is exact.

namespace sd {
namespace kernelspec {

inline constexpr const char* kTernarySelectPolicy = "truth_nonzero_nan_true_subnormal_true_then_exact_copy/1";

// Each stream's placement, in (condition, x, y) order.
struct TernarySelectPlacements {
  ElementwisePlacement condition = ElementwisePlacement::FULL;
  ElementwisePlacement x = ElementwisePlacement::FULL;
  ElementwisePlacement y = ElementwisePlacement::FULL;
};

// classifyTernarySelectBody's result: the INPUT ordinals of the condition and
// of the values picked on true / false, in the body's own order.
struct TernarySelectDescriptor {
  std::string reason;
  int32_t condition = -1;
  int32_t x = -1;
  int32_t y = -1;
  bool ok() const { return reason.empty(); }
};

// Structural: the root is SELECT whose condition child is an INPUT leaf or
// TRUTH(INPUT leaf) and whose two value children are INPUT leaves, all three
// distinct. Anything else (a compare-idiom MIN/MAX, a computed branch) declines.
TernarySelectDescriptor classifyTernarySelectBody(const ExprGraph& graph);

// dispatchProgramMetadata's three-stream MAP case. Projects
//   select_policy, broadcast {c, x, y}, operand_reading {c, x, y},
//   condition_storage, input_aligned_shape_<k> / input_aligned_strides_<k>
// with result.inputs = {condition, x, y} and result.outputs = {0}.
bool projectTernarySelectRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// The same region for a row whose program kind is COMPACTION (Where: its row
// carries a coordinate-compaction program for the one-input form, so every
// arity dispatches as COMPACTION and never builds a MAP plan). Only the
// three-input element selection with condition, x, y and z all one shape
// projects (FULL placements); the coordinate, count and where_np
// replacement/row-selection forms, and a broadcast selection, decline.
bool projectCompactionSelectRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// A vendor entry: which (value storage, condition storage, placements) tuple
// its select primitive implements.
ProgramApiMapping ternarySelectMapping(const char* api, const char* entry, int revision, DataType valueStorage,
                                       DataType conditionStorage, TernarySelectPlacements placements);

// Every non-BOOL condition storage the region's truth policy reads. A vendor
// whose select primitive binds only a BOOL condition serves each of them with
// a mapping of that condition storage whose condition slot binds
// denseAs(DataType::BOOL): NDArray::assign into BOOL is native's own truth
// conversion (nonzero, any NaN and any subnormal true, -0 false), so the
// primitive always receives the BOOL condition it binds.
const std::vector<DataType>& ternarySelectTruthConditionStorages();

struct TernarySelectRegion {
  std::string reason;
  TernarySelectPlacements placements;
  DataType conditionStorage = DataType::UNKNOWN;
  // Indexed 0 = condition, 1 = x, 2 = y.
  std::vector<LongType> alignedShape[3];
  std::vector<LongType> alignedStrides[3];
  bool ok() const { return reason.empty(); }
};

TernarySelectRegion decodeTernarySelectRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TERNARYSELECTREGION_H
