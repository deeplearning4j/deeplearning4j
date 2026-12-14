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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_SPIRVLANETYPESTATE_H
#define LIBND4J_KERNELSPEC_SPIRVLANETYPESTATE_H

// The type state every SPIR-V SIMT lane's admission predicates read, shared
// by BOTH the admission lane (Vulkan today: VulkanMetadataLane, no IR) and
// the emission lane (Vulkan today: kernelspec::SpirvExprLane, which derives
// its mlir types from this state via syncTypes). Moved out of
// graph/vulkan/VulkanLaneMetadata.h (ADR-0141/0154 lane-sharing cleanup):
// nothing in it calls a Vulkan API or constructs an MLIR type, so a Level
// Zero admission lane and a Level Zero emission lane bind the exact same
// state through this one pure-C++ definition instead of a hand-copied
// sibling. Pure C++: no MLIR or Vulkan API dependency -- same contract as
// SpirvFlavor.h, which this header sits next to.
//
//   integral          INTEGRAL compute: the shared integer compute/storage type
//   computeIntBits    that integer's width (BOOL computes as unsigned i8)
//   computeFloatBits  32 or 64 for a float compute type, 0 for none (DOUBLE
//                     binds 64 on every device: hardware binary64, or the
//                     exact soft binary64 the lowering's MLIR pipeline inserts
//                     where the engine legalizes FP64_SOFT_EXACT -- never 32)
//   storageElement    the float format an output rounds to ("f16", "bf16",
//                     "f32", "f64"), empty for a non-float storage (a DOUBLE
//                     storage stays "f64": the soft binary64 pass carries it
//                     as its 64-bit pattern word)

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

struct SpirvLaneTypeState {
  bool integral = false;
  int computeIntBits = 0;
  bool computeSigned = true;
  int computeFloatBits = 0;
  std::string storageElement;
  int storageFloatBits = 0;
  int inputTotal = 0;
  std::vector<double> scalars;
  kernelspec::DeviceProfile device;
  // The graph the walk is visiting, set ONLY through bindExprGraph (the walk's
  // detail::ExprGraphScope): the fma pairing reads sibling nodes from it.
  mutable const kernelspec::ExprGraph* graph = nullptr;

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  int integerWidth() const { return integral ? computeIntBits : 0; }
  int computeWidth() const { return integral ? integerWidth() : computeFloatBits == 64 ? 64 : 32; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, and a SCALAR_PARAM's bound value.
  sd::DataType boundType = sd::DataType::UNKNOWN;
  sd::DataType boundStorage = sd::DataType::UNKNOWN;
  sd::DataType boundCompute() const { return boundType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* active) const {
    const auto* previous = graph;
    graph = active;
    return previous;
  }

  // (d) The one type binding. Compute: an integral type is its own integer;
  // BOOL computes as unsigned i8; DOUBLE computes in f64 on EVERY device:
  // hardware binary64 where the device has it, otherwise the exact soft
  // binary64 the lowering's MLIR pipeline lowers f64 to (DeviceProfile.h's
  // TypeLegalization::FP64_SOFT_EXACT, or the profile's fp64 where the lane
  // states the emulation as its own capability, Vulkan) -- a DOUBLE is never
  // bound to f32; every other real type computes in f32 (a 16-bit format
  // rounds through its STORAGE_ROUND statements). Storage: the float format
  // an output rounds to, none for a non-float storage.
  std::string bindTypes(const kernelspec::LaneTypes& types) {
    device = types.device;
    scalars = types.scalars;
    boundType = types.compute;
    boundStorage = types.storage;
    integral = false;
    computeIntBits = 0;
    computeSigned = true;
    computeFloatBits = 0;
    storageElement.clear();
    storageFloatBits = 0;
    // mlirElementSpelling (ElementTypeTable.h) is the one shared
    // DataType -> element-kind spelling: called directly here rather than
    // through Vulkan's vulkanStorageElementType() wrapper, which this
    // pure-C++, cross-flavor header must never depend on.
    const char* stored = kernelspec::mlirElementSpelling(types.storage, /*asStorage=*/true);
    if (types.storage != sd::DataType::UNKNOWN && *stored == '\0')
      return "the SPIR-V lane stores no " + DataTypeUtils::asString(types.storage);
    // The float format an output rounds to is the table's own width; an FP8
    // storage is its byte code (kspecElementType's i8), never a float format
    // this lane rounds through.
    const kernelspec::ElementTypeInfo storedInfo = kernelspec::elementTypeInfo(types.storage);
    if (storedInfo.isFloat() && storedInfo.storageBits >= 16) {
      storageFloatBits = storedInfo.storageBits;
      storageElement = stored;
    }
    // The device's FP64 / INT64 compute capabilities, its STORAGE8 / STORAGE16 widths and its float
    // environment were already asked by the central binding every lane passes (RowDispatch.h's
    // bindLaneTypes -> laneTypesRejection), and a 64-bit or HALF storage type it cannot hold is its
    // storageTypes list's (spirvStorageTypesOf), so this lane binds only its own representation.
    // (d-integral) LaneTypes::integralHolding(oneBitTruth=false): every
    // SPIR-V flavor holds every INTEGRAL compute type -- INT8/16/32/64,
    // UINT8/16/32/64, BOOL alike -- in an integer register, never a 1-bit
    // one, so the holding's own width/signedness (integralHoldingOf,
    // ElementTypeTable.h) replaces a per-DataType switch.
    const kernelspec::IntegralHolding holding = types.integralHolding(/*oneBitTruth=*/false);
    if (holding.valid()) return bindInteger(holding.bits, holding.isSigned);
    switch (types.compute) {
      case sd::DataType::UNKNOWN: return "";
      case sd::DataType::DOUBLE:
        computeFloatBits = 64;
        return "";
      default:
        if (DataTypeUtils::isR(types.compute)) {
          computeFloatBits = 32;
          return "";
        }
        return "the SPIR-V lane holds no compute type for " + DataTypeUtils::asString(types.compute);
    }
  }

 private:
  std::string bindInteger(int bits, bool isSigned) {
    integral = true;
    computeIntBits = bits;
    computeSigned = isSigned;
    return "";
  }
};

// A node's annotated precision applies to its operands AND result: a node
// with a computeType computes in that type -- a float type in the lane's held
// float width (the NATIVE_FLOAT held-as type: f64 for DOUBLE, else f32, as
// bindTypes), an integer type in its own integer register (integralHoldingOf). The one
// rule both the admission lane and the emission lane scope a node by
// (Vulkan today; Level Zero's own SpirvSimtLane<KERNEL>, ADR-0160, shares
// this instead of a hand-copied sibling). Moved here from
// graph/vulkan/VulkanLaneMetadata.h (ADR-0141/0154/0160 lane-sharing
// cleanup): pure C++ over SpirvLaneTypeState, no Vulkan/MLIR dependency, so
// graph/kernelspec/SpirvSimtLane.h's (non-template) node-scoping class can
// see it without reaching into graph/vulkan. VulkanLaneMetadata.h keeps its
// own Vulkan-named aliases over these rather than a second definition.
struct SpirvNodeTypes {
  bool integral = false;
  int computeFloatBits = 0;
  int computeIntBits = 0;
  bool computeSigned = true;
};
inline SpirvNodeTypes spirvNodeTypesOf(const SpirvLaneTypeState& state) {
  return SpirvNodeTypes{state.integral, state.computeFloatBits, state.computeIntBits, state.computeSigned};
}
inline void spirvApplyNodeTypes(SpirvLaneTypeState& state, const SpirvNodeTypes& types) {
  state.integral = types.integral;
  state.computeFloatBits = types.computeFloatBits;
  state.computeIntBits = types.computeIntBits;
  state.computeSigned = types.computeSigned;
}
inline SpirvNodeTypes spirvScopedNodeTypes(const SpirvLaneTypeState& state, const ExprNode& node) {
  if (node.computeType == DataType::UNKNOWN) return spirvNodeTypesOf(state);
  const IntegralHolding holding = integralHoldingOf(node.computeType, /*oneBitTruth=*/false);
  if (holding.valid()) return SpirvNodeTypes{true, 0, holding.bits, holding.isSigned};
  const int floatBits = elementTypeInfo(elementTypeInfo(node.computeType).heldAs).valueBits;
  return SpirvNodeTypes{false, floatBits, state.computeIntBits, state.computeSigned};
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVLANETYPESTATE_H
