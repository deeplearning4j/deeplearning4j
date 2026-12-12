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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ArithmeticSequenceContract.h>
#include <graph/kernelspec/AttentionContract.h>

#include <string>

namespace sd {
namespace kernelspec {

// True exactly for the one (category, expansion, iotaKind) triple this
// contract names -- never the op name, matching every other contract in this
// directory (see RecurrentScanContract.h's own note on this).
static bool isArithmeticSequenceRow(const KernelSpec* row) {
  return row != nullptr && row->category == KernelCategory::CONSTANT_GENERATION &&
         row->constantGenExpansion == ConstantGenExpansion::IOTA &&
         row->constantGenIotaKind == ConstantGenIotaKind::ARITHMETIC_SEQUENCE;
}

std::string arithmeticSequenceRowAdmissionReason(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!isArithmeticSequenceRow(row)) return "the op has no ARITHMETIC_SEQUENCE row";
  if (slot.outputs.size() != 1) return "an arithmetic sequence has exactly one output";
  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  const int numTArgs = static_cast<int>(slot.tArgs.size());
  if (n == 0 && numIArgs == 0 && numTArgs == 0)
    return "the op has no inputs, iArgs or tArgs to read start/limit/delta from";
  if (n > 3) return "an arithmetic sequence reads at most 3 tensor inputs (start, limit, delta)";
  // No tensor input needs a constant source: the program reads start
  // (input 0, n > 1) and delta (input 2, n == 3) at execution, as range.cpp's
  // helper reads e<T>(0) (ArithmeticSequenceContract::startFromTensorInput /
  // deltaFromTensorInput), and limit only sizes the output, whose resolved
  // shape already carries it.
  return "";
}

ArithmeticSequenceContract describeArithmeticSequenceContract(const SlotDescriptor& slot) {
  ArithmeticSequenceContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const std::string rowReason = arithmeticSequenceRowAdmissionReason(slot);
  if (!rowReason.empty()) return reject(rowReason);

  const int n = static_cast<int>(slot.inputs.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  const int numTArgs = static_cast<int>(slot.tArgs.size());

  // The output's own already-resolved dtype/length -- see DataType/
  // outputLength's comment in ArithmeticSequenceContract.h: never a second
  // copy of range.cpp's DECLARE_SHAPE_FN formula, just its result.
  const SlotOperand& out = slot.outputs[0];
  c.outputType = operandLiveType(out);
  c.outputLength = out.elements();

  // start defaults to 0, delta to 1, exactly as every one of range.cpp's
  // four DECLARE_SHAPE_FN branches initializes them before overriding with
  // whichever of 1, 2 or 3 operands are actually present.
  double start = 0.0, delta = 1.0;
  LongType integerStart = 0, integerDelta = 1;

  if (n > 0) {
    // Matches range.cpp exactly: 1 input is limit (start=0,delta=1); 2 are
    // start,limit (delta=1); 3 are start,limit,delta. Limit only sizes the
    // output, whose resolved shape already carries it. start and delta are
    // read by the program itself on every execution, as range's helper reads
    // start.e<T>(0) / delta.e<T>(0) (startFromTensorInput /
    // deltaFromTensorInput): never baked, so a placeholder, an in-plan
    // producer or a device-newest constant is read exactly as native reads it.
    auto scalarOperand = [&](int inputIdx) -> std::string {
      const SlotOperand& op = slot.inputs[static_cast<size_t>(inputIdx)];
      if (op.empty() || op.elements() < 1)
        return "input " + std::to_string(inputIdx) + " has no element 0 to read";
      const DataType type = operandLiveType(op);
      if (!DataTypeUtils::isR(type) && !DataTypeUtils::isZ(type) && type != DataType::BOOL)
        return "input " + std::to_string(inputIdx) + " is not a numeric type";
      return "";
    };
    // With a single input, input 0 is limit: its value is never read, and its
    // shape is carried by the descriptor.
    if (n > 1) {
      const std::string why0 = scalarOperand(0);
      if (!why0.empty()) return reject(why0);
      c.startFromTensorInput = true;
      if (n == 3) {
        const std::string why2 = scalarOperand(2);
        if (!why2.empty()) return reject(why2);
        c.deltaFromTensorInput = true;
      }
    }
  } else if (numIArgs > 0) {
    if (numIArgs == 1) {
      integerDelta = 1;
    } else if (numIArgs == 2) {
      integerStart = slot.iArgs[0];
    } else {
      integerStart = slot.iArgs[0];
      integerDelta = slot.iArgs[2];
    }
    start = static_cast<double>(integerStart);
    delta = static_cast<double>(integerDelta);
  } else if (numTArgs > 0) {
    if (numTArgs == 1) {
      delta = 1.0;
    } else if (numTArgs == 2) {
      start = slot.tArgs[0];
    } else {
      start = slot.tArgs[0];
      delta = slot.tArgs[2];
    }
    // An integer output reads these as range.cpp's helper reads its double scalars, start.e<T>(0) and
    // delta.e<T>(0): each converted to the integer type. Left at their defaults, a floating start was dropped and
    // range(1.0, 3.0, 1.0) of an integer type came out as [0, 1].
    integerStart = static_cast<LongType>(start);
    integerDelta = static_cast<LongType>(delta);
  } else {
    return reject("the op has no inputs, iArgs or tArgs to read start/limit/delta from");
  }

  // A live delta is read at execution; a zero one sizes an empty output.
  if (!c.deltaFromTensorInput && delta == 0.0) return reject("delta is zero");

  // integerValued must track the RESOLVED OUTPUT dtype, never the wiring form
  // that supplied start/limit/delta: range.cpp's DECLARE_SHAPE_FN lets D_ARG(0)
  // pick any output dtype independent of whether start/limit/delta arrived as
  // iArgs, tArgs, or tensor inputs (e.g. an iArgs-sourced call with D_ARG(0) ==
  // FLOAT32), and helpers/range.h's rangeElementValue<T> always computes
  // start + i*delta in T == the output storage type, never in the source
  // argument's type. Deriving this from the argument form instead of
  // c.outputType desyncs integerValued
  // from outputType whenever D_ARG disagrees with the wiring form, which is
  // exactly what drove every compiled lane's body program into mixed int/float
  // arithmetic for the SAME row.
  c.integerValued = DataTypeUtils::isZ(c.outputType);
  c.start = start;
  c.delta = delta;
  c.integerStart = integerStart;
  c.integerDelta = integerDelta;
  return c;
}

ArithmeticSequenceMap arithmeticSequenceMapOf(bool integerValued) {
  ArithmeticSequenceMap m;
  m.error =
      "CPU-MLIR has no ExprGraph primitive for an index-as-value leaf or an int-to-float cast yet "
      "(CpuKernelExprLane.cpp's ExprOp table hardwires POSITION_WORD to the Philox 2-word split); "
      "every other lane computes start + i*delta directly from ArithmeticSequenceContract instead of "
      "through ExprGraph";
  (void)integerValued;
  return m;
}

}  // namespace kernelspec
}  // namespace sd
