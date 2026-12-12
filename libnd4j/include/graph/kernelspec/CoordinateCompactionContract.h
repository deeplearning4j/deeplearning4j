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

#ifndef LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACT_H
#define LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <limits>
#include <string>
#include <vector>

// The shared contract for a data-dependent-extent coordinate op (ADR-0144):
// where_np's single-input form. Native (generic/boolean/where_np.cpp and
// helpers/{cpu,cuda}/where's _whereNpCoordinates) reads a BOOL condition and
// writes, for every true element in C order, its coordinate along each axis
// into one 1-D INT64 output per axis. Every output's length is the true count,
// known only after the condition's values are read; with no true element the
// shape function returns a single empty INT64 output.
//
// What the op computes is resolved here once, from the condition's shape
// alone, so every compiled lane (OpenVINO's NonZero + Gather today; the
// CUDA/Vulkan/Triton/CPU-MLIR compaction lowerings as they move onto it)
// reads the same facts instead of re-deriving them. The coordinates are
// positions, never arithmetic results: each value v of output `axis` satisfies
// 0 <= v < conditionShape[axis], and the all-true case holds
// rank * conditionLength coordinates. A lane whose index carrier is 32 bits
// holds every coordinate, and the whole coordinate matrix, exactly iff
// fitsInt32Carrier.
namespace sd {
namespace kernelspec {

struct CoordinateCompactionContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  int rank = 0;                          // condition rank == number of coordinate outputs
  std::vector<LongType> conditionShape;  // static extents, outermost first
  LongType conditionLength = 0;
  LongType coordinateBound = 0;          // largest extent: every coordinate value is below it
  LongType coordinateMatrixLength = 0;   // rank * conditionLength, saturating instead of overflowing
  bool fitsInt32Carrier = false;         // coordinateMatrixLength <= INT32_MAX
  DataType coordinateType = DataType::INT64;  // native REQUIRE_TRUE on every coordinate output

  // All stable-compaction programs share this contract, not only where_np's
  // coordinate form. Existing coordinate-only consumers keep the fields above.
  KernelSpec::CompactionKind kind = KernelSpec::CompactionKind::NONE;
  const KernelSpec* row = nullptr;
  std::vector<std::vector<LongType>> inputShapes, outputShapes;
  std::vector<LongType> inputLengths, outputLengths;
  std::vector<DataType> inputTypes, outputTypes;
  bool replacement = false;  // where_np cond-shaped x: true takes y[prefix]
  bool rowSelection = false; // where_np row mask: true takes x, false takes y
  bool broadcastSelection = false; // Where's right-aligned broadcast (or dim0 mask)
  bool scalarReplacement = false;
  bool countOnly = false;
  LongType k = 1;

  // Non-max suppression (V2 / V3 / OVERLAPS, image_suppression.h):
  // variant 0 = V2, 1 = V3, 2 = OVERLAPS.
  int nmsVariant = 0;
  LongType nmsMaxOut = 0;
  double nmsOverlapThreshold = 0.5;
  double nmsScoreThreshold = -std::numeric_limits<double>::infinity();
  bool nmsMaxOutFromInput = false;
  bool nmsOverlapFromInput = false;
  bool nmsScoreFromInput = false;

  // ADR-0144: parallel to outputShapes/outputLengths. True at index `o` when
  // output `o`'s true length is known only after the kernel runs (where/
  // where_np's 1-input coordinate forms; unique's values; unique_with_counts'
  // values and counts; listdiff's values and indices). Populated only by
  // widenCompactionContractToUpperBound; describeCompactionContract leaves it
  // empty since compile-time callers describe a concrete, already-produced
  // shape (either the warmup-observed count or a probe fixture), not a bound.
  std::vector<bool> outputIsDataDependentLength;
};

// The full row-derived program contract. Operand shapes are compile-time
// metadata only; data-dependent extents are supplied by native shape inference.
// No condition, key or target value is ever read on the compilation host.
struct CompactionOperand {
  std::vector<LongType> shape;
  LongType length = 0;
  DataType type = DataType::UNKNOWN;
};
// Admission: the slot's own operands (an empty operand has length 0).
CoordinateCompactionContract describeCompactionContract(const SlotDescriptor& slot);
// The one compaction describer every form forwards to: the row, the call's
// integer arguments, and each operand's shape, length and type. The
// live-plan-slot form (the runtime data-dependent extent path) is in
// graph/dispatch/CoordinateCompactionContractSlot.h.
CoordinateCompactionContract describeCompactionContractFor(const KernelSpec* row, const LongType* iArgs, int numIArgs,
                                                           const std::vector<CompactionOperand>& inputs,
                                                           const std::vector<CompactionOperand>& outputs,
                                                           const double* tArgs = nullptr, int numTArgs = 0);
bool hasCompactionProgram(const SlotDescriptor& slot);
// ADR-0144: widens every data-dependent output of an already-`ok()` contract
// (produced by describeCompactionContract) from its concrete current shape to
// the static upper bound derivable from the INPUT shapes alone -- the bound a
// compiled kernel's addressing/strides/write bounds must use so it never
// depends on the true count (where/where_np 1-input coordinate forms:
// [conditionLength, rank] or [conditionLength]; unique's values and
// unique_with_counts' values/counts: [inputLengths[0]]; listdiff's values and
// indices: [inputLengths[0]]). Sets outputIsDataDependentLength accordingly.
// No-op (leaves the mask all-false) when `!c.ok()`, when countOnly (the
// scalar count output is never data-dependent in length), or for forms whose
// output is already shape-fixed by broadcasting (IN_TOP_K; the 3-input
// Where/where_np replacement/row-selection/broadcast-selection forms).
void widenCompactionContractToUpperBound(CoordinateCompactionContract& c);
// Bounded shape-only production-module fixture for lane coverage. Never reads
// tensor data or invents a backend-local op program.
CoordinateCompactionContract compactionProbeContract(const KernelSpec& row, DataType type);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACT_H
