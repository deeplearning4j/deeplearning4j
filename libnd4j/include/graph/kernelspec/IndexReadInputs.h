/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
// The tensor inputs an index-read call names its axis and ids by, read from a
// row or a SlotDescriptor value. The live-plan-slot forms over a plan's
// NativeSlot are in graph/dispatch/IndexReadSlot.h (ADR-0192).
#ifndef LIBND4J_KERNELSPEC_INDEXREADINPUTS_H
#define LIBND4J_KERNELSPEC_INDEXREADINPUTS_H
#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <optional>

namespace sd {
namespace kernelspec {
// The tensor input an index-read call of `row` with `numInputs` inputs names
// its axis by (gather's input 2): a host control the program decodes
// (indexReadShapeAxis), never a stream it reads. -1 for a call without one,
// and for a row that is not an index read.
inline int indexReadAxisInput(const KernelSpec* row, int numInputs) {
  return kernelExprReadsByIndex(row) && indexReadHasAxisTensor(row, numInputs) ? 2 : -1;
}
inline int indexReadAxisInput(const SlotDescriptor& slot) {
  return indexReadAxisInput(slotRow(slot), static_cast<int>(slot.inputs.size()));
}

// The tensor input holding an index-read call's ids (bindIndexMovement's
// index operand), or -1 for literal ids, a call that binds none, and a row
// that is not an index read.
inline int indexReadIdInput(const KernelSpec* row, int numInputs) {
  if (!kernelExprReadsByIndex(row)) return -1;
  const IndexMovementBinding binding = bindIndexMovement(row->indexMovement, numInputs);
  const int input = binding.movement.indexOperand;
  return binding.supported() && input >= 0 && input < numInputs ? input : -1;
}

// The value of an index-read call's axis tensor (indexReadAxisInput), which
// planKernelExprMap takes as its shapeAxis: element 0 of the operand when the
// op declares it a shape-value input of this call and the descriptor holds its
// values (a constant or a keyed shape control); nullopt otherwise, and for a
// call without an axis tensor.
inline std::optional<LongType> indexReadShapeAxis(const SlotDescriptor& slot) {
  const int axisInput = indexReadAxisInput(slot);
  if (axisInput < 0) return std::nullopt;
  const bool legacy = slot.legacyFamily != graph::LEGACY_NOT_SET && slot.legacyOpNum >= 0;
  if (legacy || !slotHasValueDependentShape(slot)) return std::nullopt;
  // The op's declaration, read through the runtime oracles (RuntimeOracles.h): false for an unregistered op and for
  // an op that declares no shape-value input.
  if (!opUsesInputValuesForShape(slot.opHash, axisInput, static_cast<int>(slot.inputs.size()),
                                 static_cast<int>(slot.iArgs.size()), slot.bArgs))
    return std::nullopt;
  const SlotOperand& axis = slot.inputs[static_cast<size_t>(axisInput)];
  if (!axis.holdsValues() || axis.values.empty()) return std::nullopt;
  return static_cast<LongType>(axis.values[0]);
}
}  // namespace kernelspec
}  // namespace sd
#endif
