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

#ifndef LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACT_H
#define LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>

// The ONE shared contract for the KernelSpec row whose category is
// CONSTANT_GENERATION, whose constantGenExpansion is IOTA, and whose
// constantGenIotaKind is ARITHMETIC_SEQUENCE ("range" today; this never
// branches on the op name, only on that triple, matching every other
// contract in this directory) -- decoded once per slot from whichever of
// native range's argument forms (ops/declarable/generic/tensor/range.cpp's
// DECLARE_SHAPE_FN: up to 3 tensor inputs, iArgs, or tArgs) is wired, so
// every compiled lane (Triton, Vulkan, OpenVINO, MLX, the legacy MLIREngine,
// and eventually CPU-MLIR) reads the identical resolved
// start/delta/length/output dtype instead of re-deriving its own copy -- and
// so a lane that cannot resolve one of these exactly (an unsupported source
// dtype, a start/delta that is not a plan constant) declines instead of
// guessing.
//
// This mirrors ReduceContract.h's split of "what a slot reads" from "the
// value it computes". Range's per-element value (start + i*delta) is simple
// enough that every lane in scope for this fix computes it directly from the
// resolved operands below, via its own emission (matching what
// ops/declarable/helpers/range.h's rangeElementValue<T> already does for
// CPU/CUDA) rather than needing a shared ExprGraph body -- see
// ArithmeticSequenceMap's comment for the one consumer (CPU-MLIR) that will
// eventually need one, and why it cannot yet.
namespace sd {
namespace kernelspec {

// constantSourceAdmissionReason, the check over a plan's NativeSlot wiring,
// is in ArithmeticSequenceContractSlot.h.

struct ArithmeticSequenceContract {
  std::string reason;
  bool ok() const { return reason.empty(); }

  // True when the resolved OUTPUT dtype (outputType below) is an integer
  // type -- DataTypeUtils::isZ(outputType) -- never the dtype/form of
  // whichever start/limit/delta source happened to be wired. range.cpp's
  // DECLARE_SHAPE_FN lets D_ARG(0) pick the output dtype independently of
  // the iArgs/tArgs/tensor-input form that supplied start/limit/delta, and
  // helpers/range.h's rangeElementValue<T> always computes in T == the
  // output storage type, so this must track outputType exactly.
  bool integerValued = false;

  // Resolved start/delta as double -- exact for every float form, and for
  // every integer magnitude a double can represent exactly. A lane computing
  // an INT64 (or UINT64) range must use integerStart/integerDelta below
  // instead, to avoid a double round-trip losing precision above 2^53.
  double start = 0.0;
  double delta = 1.0;

  // Exact integer start/delta, valid only when integerValued is true.
  LongType integerStart = 0;
  LongType integerDelta = 1;

  // The output's own already-resolved dtype and element count
  // (ArrayOptions::dataType / shape::length of the slot's output shape
  // info) -- never recomputed differently here. range.cpp's own
  // DECLARE_SHAPE_FN (via ops/declarable/helpers/range.h's
  // rangeLengthFloat/rangeLengthInteger) is the only place that formula
  // lives; this exposes its result, not a second copy of it.
  DataType outputType = DataType::UNKNOWN;
  LongType outputLength = 0;

  // A tensor-sourced start (input 0) / delta (input 2): the program reads it
  // at element 0 on every execution as the output type T, exactly as range's
  // helper reads start.e<T>(0) / delta.e<T>(0) -- never baked. start/delta
  // and integerStart/integerDelta above are then unused for that value.
  bool startFromTensorInput = false;
  bool deltaFromTensorInput = false;
};

// Resolves slot into its contract. A tensor-sourced start/delta may
// come from any source -- constant, placeholder or in-plan producer -- since
// the program reads it live (startFromTensorInput / deltaFromTensorInput);
// limit only sizes the output, whose resolved shape already carries it.
ArithmeticSequenceContract describeArithmeticSequenceContract(const SlotDescriptor& slot);

// Empty when slots[slotIdx] names the ARITHMETIC_SEQUENCE row and is wired in
// a form this contract can ever admit, independent of whether start/delta
// happen to be resolvable right now -- the row/wiring-only test a lane can
// run before any array is bound, mirroring reduceAxesAdmissionReason's role
// for ReduceContract.
std::string arithmeticSequenceRowAdmissionReason(const SlotDescriptor& slot);

// The per-element ExprGraph body a lane with its own ExprLaneTable (Triton's,
// and eventually CPU-MLIR's CpuKernelExprLane) would interpret to compute
// start + i*delta at compute precision, i the destination's linear
// coordinate. Not yet buildable: CpuKernelExprLane.cpp's ExprOp table hard-
// wires POSITION_WORD to the Philox 2-word split (it is not a general
// index-as-value leaf) and has no int-to-float cast primitive, so there is no
// way to express "the destination coordinate, as a float" through the shared
// ExprOp set yet. Every lane in scope for this fix (Triton, Vulkan, OpenVINO,
// MLX, the legacy MLIREngine) reads the resolved ArithmeticSequenceContract
// operands above directly and computes start + i*delta in its own native
// emission instead of going through ExprGraph. This function exists so
// CPU-MLIR's eventual ExprGraph wiring (CpuKernelExprLane.cpp /
// CpuIRBuilder.cpp -- out of this fix's scope; owned separately) has a
// single, named place to call once those primitives exist, instead of a
// one-off: it always declines today, with the reason naming exactly what is
// missing.
struct ArithmeticSequenceMap {
  std::string error;
  bool ok() const { return error.empty(); }
};

ArithmeticSequenceMap arithmeticSequenceMapOf(bool integerValued);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACT_H
