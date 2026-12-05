/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
// The live-plan-slot side of IndexReadInputs.h: the index-read input lookups
// over a plan's NativeSlot. The row and SlotDescriptor forms are in
// graph/kernelspec/IndexReadInputs.h; this file reads plan state, so it is a
// runtime binding, not part of the emitter (ADR-0192).
#ifndef LIBND4J_DISPATCH_INDEXREADSLOT_H
#define LIBND4J_DISPATCH_INDEXREADSLOT_H
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/IndexReadInputs.h>
#include <graph/kernelspec/MetaOpTable.h>

namespace sd {
namespace kernelspec {
inline int indexReadAxisInput(const graph::NativeSlot& slot) {
  return indexReadAxisInput(metaOpRow(slot), slot.wiring.numInputs);
}
inline int indexReadIdInput(const graph::NativeSlot& slot) {
  return indexReadIdInput(metaOpRow(slot), slot.wiring.numInputs);
}
}  // namespace kernelspec
}  // namespace sd
#endif
