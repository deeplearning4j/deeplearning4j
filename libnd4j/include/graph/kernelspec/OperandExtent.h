/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_OPERAND_EXTENT_H
#define LIBND4J_KERNELSPEC_OPERAND_EXTENT_H

// A row's declared operand extent (ADR-0184 block-decode rows).
//
// A placement rule (KernelOperandAlignment) says how an operand's elements line up with the output; the positional
// ones are checked against a shape, so an operand that fails them never reaches a lane. A GATHERED operand has no such
// check: its body reads it through INPUT_GATHER at coordinates the body computes, so the operand may hold any number of
// elements and a lane reads wherever the body points. Native states the length it needs in its own REQUIREs --
// ggml_dequantize THROWs a packed buffer shorter than its output's blocks, the quantizers REQUIRE a multiple of 32
// elements, ggml_qmatmul a packed length of exactly N * (K / elementsPerBlock) * bytesPerBlock of a supported format --
// and a lane that does not state them computes where native raises.
//
// The row states them once, as one function of the call: "" when the operands satisfy them, otherwise the reason they
// do not. The central dispatcher consults it before any placement (alignKernelExprOperands for a MAP row,
// describeRowGraphNodes for a composite RowGraph); a reason declines the call, so native runs it and raises its own
// error. A rule mirrors what native REQUIREs or reads and never more: a call native accepts is not declined by it.
//
// Native also REQUIREs dtypes of its operands (ggml_qmatmul: the output is the type its outputDtype code names;
// ggml_qmatmul_bp: the gradient is the accumulator type of the activations and gradOut). A rule that mirrors one reads
// the call's dtypes below, and declines a call that supplies none (UNKNOWN) rather than judge it blind.

#include <array/DataType.h>
#include <system/common.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// What one extent rule reads of a call. Views over the caller's storage, valid for that one call.
struct OperandExtentCall {
  // The real inputs' shapes, in operand order.
  const std::vector<std::vector<LongType>>& inputShapes;
  // The output's shape: a MAP row's index space, a RowGraph's real output 0.
  const std::vector<LongType>& outputShape;
  // The call's integer arguments.
  const LongType* iArgs;
  int numIArgs;
  // The real inputs' dtypes, one per entry of `inputShapes`; null when the caller wires none.
  const std::vector<DataType>* inputTypes = nullptr;
  // The real outputs' dtypes, one per output the call wires; null when the caller holds none -- a MAP row's index space
  // is a shape alone, so only a RowGraph's call carries them.
  const std::vector<DataType>* outputTypes = nullptr;
  // Output 0's element strides when the caller holds a SlotDescriptor; null when only shapes are known.
  const std::vector<LongType>* outputStrides = nullptr;
  // Per-output optional/elided mask from SlotDescriptor::optionalOutputs; null when none is carried.
  const std::vector<uint8_t>* optionalOutputs = nullptr;
  // The real inputs' memory orders (SlotOperand::order, 'c' or 'f'), one per entry of `inputShapes`; null when the
  // caller wires none. A rule that mirrors a native reshape in the operand's own ordering reads them
  // (reduce_prod_bp's squeezed gradO: gradO->reshape(gradO->ordering(), ...)).
  const std::vector<char>* inputOrders = nullptr;
  // The call's floating-point and boolean arguments (SlotDescriptor::tArgs/bArgs); null when the caller carries none.
  // A rule that mirrors a flag native reads from either (keepDims: B_ARG(0), else T_ARG(0)) reads them.
  const double* tArgs = nullptr;
  int numTArgs = 0;
  const uint8_t* bArgs = nullptr;
  int numBArgs = 0;

  // Memory order of real input `ordinal`; '\0' when the call carries none for it.
  char inputOrder(size_t ordinal) const {
    return inputOrders != nullptr && ordinal < inputOrders->size() ? (*inputOrders)[ordinal] : '\0';
  }
  // Whether the call passes floating-point / boolean argument `ordinal`.
  bool hasTArg(int ordinal) const { return tArgs != nullptr && ordinal >= 0 && ordinal < numTArgs; }
  bool hasBArg(int ordinal) const { return bArgs != nullptr && ordinal >= 0 && ordinal < numBArgs; }
  // Floating-point argument `ordinal`, `absent` when the call passes fewer.
  double tArg(int ordinal, double absent) const { return hasTArg(ordinal) ? tArgs[ordinal] : absent; }
  // Boolean argument `ordinal`, `absent` when the call passes fewer.
  bool bArg(int ordinal, bool absent) const { return hasBArg(ordinal) ? bArgs[ordinal] != 0 : absent; }

  // Dtype of real input `ordinal`; UNKNOWN when the call carries none for it.
  DataType inputType(size_t ordinal) const {
    return inputTypes != nullptr && ordinal < inputTypes->size() ? (*inputTypes)[ordinal] : DataType::UNKNOWN;
  }
  // Dtype of real output `ordinal`; UNKNOWN when the call carries none for it.
  DataType outputType(size_t ordinal) const {
    return outputTypes != nullptr && ordinal < outputTypes->size() ? (*outputTypes)[ordinal] : DataType::UNKNOWN;
  }
  // Element count of a shape (1 for rank 0, as native's lengthOf()).
  static LongType shapeLength(const std::vector<LongType>& shape) {
    LongType length = 1;
    for (LongType extent : shape) length *= extent;
    return length;
  }
  // Element count of real input `ordinal`.
  LongType inputLength(size_t ordinal) const { return shapeLength(inputShapes.at(ordinal)); }
  // Element count of the output.
  LongType outputLength() const { return shapeLength(outputShape); }
  // Integer argument `ordinal`, `absent` when the call passes fewer.
  LongType iArg(int ordinal, LongType absent) const {
    return iArgs != nullptr && ordinal >= 0 && ordinal < numIArgs ? iArgs[ordinal] : absent;
  }
};

// "" when the call's operands hold every element the op reads and keep the size relations its native op REQUIREs of
// them, otherwise the reason they do not.
using OperandExtentCheck = std::string (*)(const OperandExtentCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_OPERAND_EXTENT_H
