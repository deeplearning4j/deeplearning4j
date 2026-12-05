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

#ifndef LIBND4J_KERNELSPEC_FMASUMCONTRACTION_H
#define LIBND4J_KERNELSPEC_FMASUMCONTRACTION_H

#include <graph/kernelspec/KernelExpr.h>

#include <cstdint>
#include <functional>
#include <string>

// Shared mechanism, not a universal native FMA rule. The lane declares its
// arithmetic policy and width/storage boundaries. Native explicitly rounded
// sums (math/MaterializedArithmetic.h) are authored with materializedSum below;
// that source-level boundary, not a guessed compiler DAG use count, is the
// authority when both operands are products. Admission and emission consult
// the same complete decision; emission cannot silently prefer the left side.

namespace sd {
namespace kernelspec {

// The outcome of walking one ADD/SUB operand's own def chain toward a
// product it might contract with the sum. `mul` is the MUL node's own index
// in the walk's ExprGraph, or -1 when the operand does not (under the
// caller's own FmaSumWalkPolicy) bottom out at a product. `negated` is true
// when an odd number of NEG nodes sit between the sum and the product.
struct FmaSumWalk {
  int32_t mul = -1;
  bool negated = false;
};

enum class NativeFmaPolicy : uint8_t {
  UNSPECIFIED,
  SEPARATE,              // Native and emitted primitives round independently.
  CONTRACT_ONE_PRODUCT,  // Native single-product contraction; honor materialization.
  // The target's own code generator decides contraction (XLA fusion, an
  // opaque NNAPI driver): the lane emits plain primitives and cannot state
  // which product, if any, the target fuses into a sum. Any product-fed sum
  // (a single a*b+c as much as a two-product sum) is admitted only under the
  // approximate-numerics permission (NumericsPermission.h), since its rounding
  // is the target's; a noContraction sum stays admitted. The lane never pairs
  // an fma itself.
  VENDOR_DECIDES
};

// A lane's own per-node admissibility, supplied as callbacks so one walk
// serves every lane without this file depending on any lane's own Value or
// builder type.
struct FmaSumWalkPolicy {
  // Required admission declaration, owned by each lane, never inferred here.
  NativeFmaPolicy nativeArithmetic = NativeFmaPolicy::UNSPECIFIED;
  // True when the node at `index` (also supplied as `node` so a lane whose
  // own check is node-based, not index-based, need not re-fetch it) is
  // within the walk's current contraction scope: no explicit noContraction
  // tag, and its own compute-type override (ExprNode::computeType), if any,
  // agrees with the walk's target type. Called for every node the walk
  // visits, including a terminal MUL.
  std::function<bool(int32_t index, const ExprNode& node)> inScope;
  // True when a STORAGE_ROUND node astride the walk does not itself round
  // (so the walk may step through to its operand) at the lane's current
  // storage/compute combination.
  std::function<bool()> storageRoundTransparent;
  // Optional extra admissibility check applied to a MUL node's own two
  // operands (by index) once the walk stops there. NVRTC/PTX (and Vulkan,
  // new here) additionally require both of the product's own grandchildren
  // still be in scope at the walk's target width before accepting the MUL as
  // the fma's product, so their emitted values need no further width
  // conversion; a lane that leaves this unset (Triton, which separately
  // casts the product's operands to its own compute type before emitting
  // the fma) accepts the MUL unconditionally once reached.
  std::function<bool(int32_t leftOperand, int32_t rightOperand)> mulOperandsInScope;
};

// Walks node `index`'s own def chain in `graph` through NEG and any
// `policy`-admissible STORAGE_ROUND, stopping at the first MUL (success,
// subject to `policy.mulOperandsInScope`) or the first node `policy`
// declines (failure, `mul` stays -1). `index < 0` (no operand) returns the
// failure case directly.
FmaSumWalk walkFmaSumProduct(const ExprGraph& graph, int32_t index, const FmaSumWalkPolicy& policy);

// Native sd_add_materialized's graph counterpart. Both operands are evaluated
// first and the ADD is a real rounding/materialization boundary on every lane.
// This is not a storage-width hint: even F32/F64 may not contract across it.
Expr materializedSum(Expr left, Expr right);

// Empty only when this exact lane policy can emit this sum. An unannotated
// two-product sum in a contracting lane requires native arithmetic authority;
// a separately rounded lane does not inherit another artifact's restriction.
std::string admitFmaSum(const ExprGraph& graph, const ExprNode& node, const FmaSumWalkPolicy& policy);
// Separately rounded admission needs no graph; a contracting policy requires
// a bound graph and complete width/storage callbacks, or declines explicitly.
std::string admitFmaSum(const ExprGraph* graph, const ExprNode& node, const FmaSumWalkPolicy& policy);

// Recomputes the same decision used by admission, including both operands.
// A post-admission policy mismatch throws rather than guessing a pairing.
struct FmaPairing {
  bool fma = false;            // false: emit the plain add/sub path unchanged
  bool productIsLeft = false;  // which operand is the product; valid only when fma
  int32_t mulIndex = -1;       // the product's own MUL node index; valid only when fma
  // The product's two operand node indices (the MUL's a and b), resolved here
  // so a lane reads their emitted values (ExprStatementArgs::values) without
  // inspecting the MUL node itself; valid only when fma.
  int32_t multiplicand = -1;
  int32_t multiplier = -1;
  // Whether to negate the product's own first operand's emitted value
  // (mul.a, the fma's `x`), and the non-product addend's emitted value,
  // before building fma(x, mul.b, addend). Folds the walk's own accumulated
  // NEG sign together with SUB's "negate the right-hand operand" rule
  // (x - y == x + -y, signed zeros included).
  bool negateMultiplicand = false;
  bool negateAddend = false;
};
FmaPairing decideFmaPairing(const ExprGraph& graph, const ExprNode& node, const FmaSumWalkPolicy& policy);

// Whether STORAGE_ROUND is the identity at float compute width `computeWidth`
// (elementTypeInfo(computeType).valueBits) over float storage width
// `storageBits` (composeStorageRound's rule): the compute is no wider than the
// storage. A storage width of 0 is no float storage, so nothing rounds.
bool storageRoundIsIdentity(int computeWidth, int storageBits);

// The one walk policy every contracting lane states: `native` its declared
// arithmetic; a node is in scope when it carries no noContraction tag and its
// compute type -- its own computeType, else `scopeType()`, the type the lane
// is walking in -- is `computeType`; STORAGE_ROUND is seen through when
// `storageRoundIdentity()`. A non-null `operandGraph` additionally requires
// both of the product's own operands (nodes of that graph) at `computeType`,
// so their emitted values need no conversion; a lane that casts the
// product's operands to its compute type before emitting the fma passes null.
// The callbacks may capture lane state by reference; the policy must not
// outlive it.
FmaSumWalkPolicy contractionWalkPolicy(NativeFmaPolicy native, DataType computeType,
                                       std::function<DataType()> scopeType,
                                       std::function<bool()> storageRoundIdentity, const ExprGraph* operandGraph);

// The FMA/fold arithmetic policy every SPIR-V SIMT lane declares (Vulkan
// today; Level Zero once its own KERNEL-flavor table registers): separately
// rounded products and sums, matching every artifact's native arithmetic
// (-ffp-contract=off host code, nvcc --fmad=false kernels;
// LaneTableTraits::fmaPolicy's doc, KernelTemplates.h).
// spirvLaneTableTraits() (SpirvFlavor.h) sets NativeFmaPolicy::SEPARATE
// identically for every SpirvFlavor -- "(void) flavor; both flavors fold
// DEVICE_BLOCK today" -- so this reads that same backend-neutral constant
// directly. Pure C++, no MLIR/Vulkan dependency:
// shared verbatim by graph/kernelspec/SpirvExprLane.h's kexprSum (the MLIR
// emission path) and graph/vulkan/VulkanLaneMetadata.h's vulkanFmaPolicy
// (the no-MLIR admission path, which delegates to this rather than
// re-deriving it), so neither needs the other's namespace in scope. Takes
// the lane's own computeFloatBits/storageFloatBits/graph as plain parameters
// rather than a kernelspec::SpirvLaneTypeState&: that type is declared in
// SpirvLaneTypeState.h, which itself reaches KernelTemplates.h's LaneTypes
// through a chain this header sits upstream of (KernelTemplates.h includes
// this file near its own top, before LaneTypes is defined) -- including it
// here would be circular. The lane takes these three facts as parameters
// instead, exactly its own already-bound SpirvLaneTypeState fields.
inline FmaSumWalkPolicy spirvFmaPolicy(int computeFloatBits, int storageFloatBits, const ExprGraph* graph) {
  const DataType computeType = computeFloatBits == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  return contractionWalkPolicy(
      NativeFmaPolicy::SEPARATE, computeType, [computeType]() { return computeType; },
      [computeFloatBits, storageFloatBits]() { return storageRoundIsIdentity(computeFloatBits, storageFloatBits); },
      graph);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_FMASUMCONTRACTION_H
