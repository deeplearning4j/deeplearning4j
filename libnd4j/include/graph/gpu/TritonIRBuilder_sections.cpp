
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

//
// TritonIRBuilder — Section identification & emission:
//   identifySections, computeSectionGrid, emitGridSync,
//   emitThreadfenceBarrier, emitGatherSection, emitConcatSection,
//   emitSliceSection, emitTileSection, emitShapeManipulationSection,
//   emitPerElementMatmul, emitMatmulSection, emitAttentionSection,
//   emitSplitSection, emitScatterNdSection, emitConvolutionSection,
//   emitIm2colSection, emitCol2imSection,
//   dumpSectionBreakdown, dumpArgMapping
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonIRBuilder_internal.h>
#include <graph/gpu/TritonMatmulContract.h>
#include <graph/gpu/SectionTypeConfig.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/Environment.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

// MLIR core
#include <llvm/ADT/SmallVector.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>

// Triton MLIR dialect
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/IR/Types.h>

// Standard MLIR dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>

namespace sd {
namespace graph {

using namespace ir_builder_internal;

// ─── Section identification ─────────────────────────────────────────────────
// Walk ops in the segment and group into sections. A new section starts when:
// - Op type changes from element-wise to non-element-wise or vice versa
// - A non-element-wise op appears (matmul, attention each get their own section)
// - Contiguous element-wise ops fuse into one section

std::vector<KernelSection> TritonIRBuilder::identifySections(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalInputs, int numExternalInputs,
    int totalSlots, const int* requestedOutputSlotIndices, int numRequestedOutputs) {

  std::vector<KernelSection> sections;
  int segSize = endSlot - startSlot + 1;
  if (segSize == 0) return sections;

  // Helper: resolve source index to an initialized NDArray. Output-slot tables
  // legitimately contain allocated placeholders before every producer has run;
  // a non-null pointer therefore does not imply that shapeInfo() is usable. Keep
  // those placeholders on the shape-cache path below instead of dereferencing
  // them during parallel precompilation.
  auto resolveArray = [&](int srcIdx) -> NDArray* {
    NDArray* resolved = nullptr;
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs) resolved = externalInputs[extIdx];
    } else if (srcIdx < totalOutputSlots && outputSlots) {
      resolved = outputSlots[srcIdx];
    }

    if (resolved != nullptr && !resolved->hasValidShapeInfo()) {
      DSP_DIAG(COMPILE,
               "identifySections: srcIdx=%d resolved to an uninitialized NDArray placeholder; "
               "using cached shape metadata",
               srcIdx);
      return nullptr;
    }
    return resolved;
  };

  auto resolveSlotTraits = [](const NativeSlot& slot) -> uint64_t {
    const uint64_t traits = slot.opTraits();
    DSP_DIAG(COMPILE, "resolveSlotTraits: op='%s' descriptor traits=0x%llx",
             slot.ident.opName.c_str(),
             static_cast<unsigned long long>(traits));
    return traits;
  };

  auto slotHasTrait = [&](const NativeSlot& slot, uint64_t traits) -> bool {
    return (resolveSlotTraits(slot) & traits) != 0;
  };

  // Each data-movement section emitter implements exactly one native op, so the
  // section is chosen by op name. Traits are shared by ops with other contracts
  // (embedding_lookup carries GATHER, unstack and dynamic_partition SPLIT,
  // scatter_nd_add SCATTER_ND, parallel_stack STACK), and the DATA_MOVEMENT
  // category also holds ops no section emitter implements (pad, reverse,
  // resize_*, top_k, unique, repeat, kv_cache_update, token_sample, ...).
  // Those stay native ordered ranges instead of being compiled as a gather.
  auto sliceSectionType = [&](const NativeSlot& slot) -> KernelSectionType {
    // emitSliceSection() bakes the normalized slice geometry into IR. Dynamic
    // tensor parameters therefore remain native ordered ranges. Static slices
    // are compiled only when their mask/stride contract is representable by the
    // rank-preserving positive-stride emitter.
    if (slot.wiring.numInputs != 1 || slot.flags.outputShapeDependsOnInputValues) {
      return KernelSectionType::SHAPE_MANIPULATION;
    }

    if (isTritonStridedSliceOp(slot)) {
      if (!isTritonStaticStridedSliceSupported(slot)) {
        return KernelSectionType::SHAPE_MANIPULATION;
      }
      const int specRank = (slot.args.numIArgs - 5) / 3;
      NDArray* input = slot.wiring.inputSourceIndices != nullptr
                           ? resolveArray(slot.wiring.inputSourceIndices[0])
                           : nullptr;
      if (input == nullptr || specRank > input->rankOf()) {
        return KernelSectionType::SHAPE_MANIPULATION;
      }
    }
    return KernelSectionType::STRIDED_SLICE;
  };

  // emitScatterNdSection gives every output lane a scan over all U index rows
  // (outLen * U tuple tests). The native helper (helpers/cuda/scatter.cu) groups
  // the rows by target instead: seed outLen, keys U * D, bitonic sort
  // ~U * ceil(log2 U)^2 compare-exchanges, ordered fold U * S. Both produce the
  // same bits (row-order fold in the AccT carry, one rounding). The fused
  // section is kept only while its scan costs no more than the grouped path;
  // shapes that cannot be resolved yet go native, whose cost is bounded.
  auto scatterSectionScanAffordable = [&](const NativeSlot& slot) -> bool {
    ScatterNdOperands operands;
    if (!scatterNdOperandsForSlot(slot, operands) || slot.wiring.inputSourceIndices == nullptr ||
        slot.wiring.outputSlotIndices == nullptr) {
      return false;
    }
    NDArray* indices = resolveArray(slot.wiring.inputSourceIndices[operands.indicesInput]);
    NDArray* output = resolveArray(slot.wiring.outputSlotIndices[0]);
    if (indices == nullptr || output == nullptr || indices->rankOf() < 1) return false;
    const LongType depth = indices->sizeAt(-1);
    if (depth < 1 || depth > output->rankOf()) return false;
    const LongType rows = indices->lengthOf() / depth;
    const LongType outLen = output->lengthOf();
    if (rows <= 1) return true;
    LongType slice = 1;
    for (int d = static_cast<int>(depth); d < output->rankOf(); ++d) slice *= output->sizeAt(d);
    LongType log2Rows = 0;
    while ((LongType{1} << log2Rows) < rows) ++log2Rows;
    const double scan = static_cast<double>(outLen) * static_cast<double>(rows);
    const double grouped = static_cast<double>(outLen) +
                           static_cast<double>(rows) *
                               static_cast<double>(slice + depth + log2Rows * log2Rows);
    return scan <= grouped;
  };

  auto dataMovementSectionType = [&](const NativeSlot& slot) -> KernelSectionType {
    const std::string op = tritonOpKey(slot);
    KernelSectionType type = KernelSectionType::SHAPE_MANIPULATION;
    if (op == "gather_nd") {
      type = KernelSectionType::GATHER_ND;
    } else if (op == "gather") {
      type = KernelSectionType::GATHER;
    } else if (op == "concat") {
      type = KernelSectionType::CONCAT;
    } else if (op == "split_v") {
      type = KernelSectionType::SPLIT_V;
    } else if (op == "split") {
      type = KernelSectionType::SPLIT;
    } else if (op == "stack") {
      type = KernelSectionType::STACK;
    } else if (op == "tile") {
      type = KernelSectionType::TILE;
    } else if (op == "scatter_nd_update") {
      if (scatterSectionScanAffordable(slot)) type = KernelSectionType::SCATTER_ND_UPDATE;
    } else if (op == "scatter_nd") {
      if (scatterSectionScanAffordable(slot)) type = KernelSectionType::SCATTER_ND;
    } else if (op == "slice" || op == "strided_slice") {
      type = sliceSectionType(slot);
    }
    // broadcast_to is handled via the op table as IDENTITY category, which maps to
    // ELEMENTWISE section type via categoryToSectionType(). The elementwise preloader
    // uses per-dimension broadcast indexing (unravel→mod→ravel) for correct N-D broadcasting.
    DSP_DIAG(COMPILE, "dataMovementSectionType: op='%s' -> %s",
             slot.ident.opName.c_str(), sectionTypeName(type));
    return type;
  };

  auto isGatherLikeSectionType = [](KernelSectionType type) -> bool {
    return type == KernelSectionType::GATHER || type == KernelSectionType::GATHER_ND;
  };

  auto isConcatLikeSectionType = [](KernelSectionType type) -> bool {
    return type == KernelSectionType::CONCAT || type == KernelSectionType::STACK;
  };

  // Helper: classify a category into a section type
  auto categoryToSectionType = [&](TritonOpCategory cat, const NativeSlot& slot) -> KernelSectionType {
    switch (cat) {
      case TritonOpCategory::BINARY_ELEMENTWISE:
      case TritonOpCategory::UNARY_ELEMENTWISE:
      case TritonOpCategory::COMPARISON:
      case TritonOpCategory::LOGICAL:
      case TritonOpCategory::TERNARY:
      case TritonOpCategory::CAST:
        return KernelSectionType::ELEMENTWISE;
      case TritonOpCategory::IDENTITY:
        return KernelSectionType::IDENTITY;
      case TritonOpCategory::MATMUL:
        return KernelSectionType::MATMUL;
      case TritonOpCategory::FUSED_ATTENTION:
        return KernelSectionType::FUSED_ATTENTION;
      case TritonOpCategory::REDUCTION:
        return KernelSectionType::REDUCTION;
      case TritonOpCategory::NORMALIZATION:
        return KernelSectionType::NORMALIZATION;
      case TritonOpCategory::ROPE:
        // ROPE is paired elementwise (no reductions, no cross-block communication).
        // Paired access (i, i+halfDim) is always within a single head (halfDim ≤ 32)
        // which fits inside any block (blockSize ≥ 256). Classifying as ELEMENTWISE
        // lets ROPE merge into mega-kernels with no barriers.
        return KernelSectionType::ELEMENTWISE;
      case TritonOpCategory::SHAPE_MANIPULATION:
        return KernelSectionType::SHAPE_MANIPULATION;
      case TritonOpCategory::CONSTANT_GENERATION:
        return KernelSectionType::CONSTANT_GENERATION;
      case TritonOpCategory::CONVOLUTION:
        return KernelSectionType::CONVOLUTION;
      case TritonOpCategory::DATA_MOVEMENT:
        return dataMovementSectionType(slot);
      case TritonOpCategory::UNSUPPORTED:
      case TritonOpCategory::FUSED_LLM:
        // Non-compilable ops stay in native ordered ranges rather than Triton kernels.
        return KernelSectionType::SHAPE_MANIPULATION;
      default:
        return KernelSectionType::ELEMENTWISE;
    }
  };

  // Helper: check if a section type can be merged with element-wise.
  // SHAPE_MANIPULATION (reshape, squeeze, expand_dims, permute) is merged into
  // element-wise sections and SSA-forwarded. For autoregressive decode (seq=1),
  // permute [0,2,1,3] on [1,1,H,D] is identity; for general seq>1, permute
  // would need actual reordering via a transposed store at the section boundary.
  //
  // CONSTANT_GENERATION (shape_of, create, set_scalar, ones_like, zeros_like) is
  // NOT merged because these ops produce outputs with different element counts than
  // data ops (e.g., shape_of produces [rank] while data ops produce [batch,seq,dim]).
  // A single n_elements kernel parameter can't cover both sizes — the smaller one
  // wins and larger outputs get partially written, causing accuracy bugs.
  // REDUCTION and NORMALIZATION are NOT merged into ELEMENTWISE sections.
  // They are multi-pass patterns with section-local synchronization/ordering
  // requirements and should be emitted via dedicated section handlers.
  //
  // SHAPE_MANIPULATION ops (reshape, squeeze, expand_dims, permute, transpose)
  // are NOT merged into ELEMENTWISE sections. They stay in native ordered
  // execution (often as zero-copy view installation), which is both correct and
  // free. Merging them
  // caused Bug 2: the Triton kernel SSA-forwarded reshape values and stored
  // to the reshape output buffer, but the stored data was zeros — likely
  // due to buffer pointer resolution issues between the Triton kernel and
  // ND4J's view-based DataBuffer sharing.
  auto canMergeWithElementwise = [](KernelSectionType type) -> bool {
    switch (type) {
      case KernelSectionType::ELEMENTWISE:
      case KernelSectionType::IDENTITY:
        return true;
      default:
        return false;
    }
  };

  // Helper: compute total output elements for an op's first output
  auto getOutputElements = [&](int slotIdx) -> LongType {
    if (slotIdx < 0 || slotIdx > endSlot) return 0;
    auto& slot = slots[slotIdx];
    if (slot.wiring.numOutputs <= 0) return 0;
    int outIdx = slot.wiring.outputSlotIndices[0];
    NDArray* outArr = resolveArray(outIdx);
    if (outArr) return outArr->lengthOf();
    return 0;
  };

  KernelSection currentSection;
  currentSection.startSlot = startSlot;
  currentSection.endSlot = startSlot;
  currentSection.numOps = 0;

  auto isPlanOwnedOnnxMha = [](const NativeSlot& slot) {
    return slot.wiring.numInputs > 6
        && tritonOpKey(slot) == "onnx_multi_head_attention";
  };

  // The category a slot is sectioned by. buildModule lowers a slot only through
  // a mapping isTritonMappable admits; an op that OpCategoryTable.h merely
  // categorizes (size_at, rank, ...) would otherwise land in a section its type
  // admits for compilation and fail the module build. Frozen constant slots are
  // loaded from their buffers, not lowered, so they keep their category.
  auto sectionCategory = [&](const NativeSlot& slot) -> TritonOpCategory {
    if (!slot.frozenConstantSlot() && !isTritonMappable(slot.ident.opName)) {
      return TritonOpCategory::UNSUPPORTED;
    }
    if (isPlanOwnedOnnxMha(slot)) return TritonOpCategory::UNSUPPORTED;
    const auto cat = getOpCategory(slot.ident.opName);
    // TERNARY ops with < 3 inputs (e.g., 1-input Where = coordinate extraction,
    // not element-wise select) are data-dependent and cannot be compiled by
    // Triton — they must stay in native ordered execution.
    if (cat == TritonOpCategory::TERNARY && slot.wiring.numInputs < 3) return TritonOpCategory::UNSUPPORTED;
    return cat;
  };

  currentSection.type = categoryToSectionType(sectionCategory(slots[startSlot]), slots[startSlot]);

  // Track the element count for the current element-wise section.
  // All ops in the same section must have compatible element counts for
  // the 1D grid kernel to work correctly. When element count changes,
  // we must start a new section.
  LongType currentSectionElements = getOutputElements(startSlot);
  std::unordered_set<int> currentSectionOutputSlots;

  // Track whether the current section contains a shape manipulation op
  // (permute, transpose, reshape, squeeze, expand_dims).  When true,
  // the NEXT op must start a new section so each shape op runs via
  // native ordered execution (zero-copy view or permute reindexing).
  bool currentSectionHasShapeOp = false;

  // Helper: detect whether an op is any shape manipulation op.
  // ALL shape manipulation ops are isolated into their own sections and
  // stay in native ordered execution. This prevents:
  //  - Permute/transpose: incorrect SSA-forwarding in 1D skeleton
  //  - Reshape/squeeze/expand_dims: zero-output bug from buffer pointer
  //    resolution issues between Triton kernels and ND4J view-based DataBuffers
  auto isShapeManipOp = [&](const NativeSlot& slot) -> bool {
    return slotHasTrait(slot, sd::ops::OP_TRAIT_VIEW_PRODUCING) ||
           getOpCategory(slot.ident.opName) == TritonOpCategory::SHAPE_MANIPULATION;
  };

  auto shapeInfoToVector = [](const LongType* shapeInfo) -> std::vector<LongType> {
    std::vector<LongType> shapeVec;
    if (shapeInfo == nullptr) return shapeVec;
    int rank = shape::rank(shapeInfo);
    shapeVec.reserve(rank);
    const LongType* dims = shape::shapeOf(shapeInfo);
    for (int d = 0; d < rank; d++) {
      shapeVec.push_back(dims[d]);
    }
    return shapeVec;
  };

  auto resolveShapeVector = [&](int srcIdx) -> std::vector<LongType> {
    NDArray* arr = resolveArray(srcIdx);
    if (arr != nullptr) {
      std::vector<LongType> shapeVec;
      shapeVec.reserve(arr->rankOf());
      for (int d = 0; d < arr->rankOf(); d++) {
        shapeVec.push_back(arr->sizeAt(d));
      }
      return shapeVec;
    }

    if (srcIdx >= 0) {
      for (int s = startSlot; s <= endSlot; s++) {
        auto& producerSlot = slots[s];
        if (!producerSlot.shapeCacheValid() || producerSlot.shapeCache.cachedOutputShapes.empty()) continue;
        for (int o = 0; o < producerSlot.wiring.numOutputs; o++) {
          if (o >= static_cast<int>(producerSlot.shapeCache.cachedOutputShapes.size())) break;
          if (producerSlot.wiring.outputSlotIndices[o] == srcIdx) {
            return shapeInfoToVector(producerSlot.shapeCache.cachedOutputShapes[o]);
          }
        }
      }
    }

    return {};
  };

  auto normalizedAxisForSectionType = [&](KernelSectionType type,
                                          const NativeSlot& slot) -> int {
    if (slot.args.numIArgs <= 0 || slot.args.iArgs == nullptr) {
      return 0;
    }

    int axis = static_cast<int>(slot.args.iArgs[0]);
    std::vector<LongType> shapeVec;
    if (type == KernelSectionType::CONCAT) {
      if (slot.wiring.numOutputs > 0) {
        shapeVec = resolveShapeVector(slot.wiring.outputSlotIndices[0]);
      }
      if (shapeVec.empty() && slot.wiring.numInputs > 0) {
        shapeVec = resolveShapeVector(slot.wiring.inputSourceIndices[0]);
      }
    } else if (type == KernelSectionType::GATHER || type == KernelSectionType::GATHER_ND) {
      if (slot.wiring.numInputs > 0) {
        shapeVec = resolveShapeVector(slot.wiring.inputSourceIndices[0]);
      }
    }

    int rank = static_cast<int>(shapeVec.size());
    if (rank > 0 && axis < 0) {
      axis += rank;
    }
    if (rank > 0 && (axis < 0 || axis >= rank)) {
      axis = 0;
    }
    return axis;
  };

  auto canAppendNonElementwiseSlot = [&](const KernelSection& current,
                                         KernelSectionType nextType,
                                         const NativeSlot& nextSlot) -> bool {
    if (current.type != nextType) {
      return false;
    }
    // Section emitters read their inputs from global memory, and nothing
    // orders the lanes of one section: a slot reading another slot's output
    // in the same section would race with that slot's stores. It starts a
    // new section, which gets the grid barrier its type requires.
    for (int input = 0; input < nextSlot.wiring.numInputs; input++) {
      if (currentSectionOutputSlots.count(nextSlot.wiring.inputSourceIndices[input]) > 0) {
        return false;
      }
    }
    if (nextType == KernelSectionType::CONCAT) {
      return current.concatAxis == normalizedAxisForSectionType(nextType, nextSlot);
    }
    if (nextType == KernelSectionType::GATHER || nextType == KernelSectionType::GATHER_ND) {
      return current.gatherAxis == normalizedAxisForSectionType(nextType, nextSlot);
    }
    return true;
  };

  auto getPermutationForSlot = [](const NativeSlot& slot, const std::string& opKey,
                                  int rank) -> std::vector<int> {
    std::vector<int> permutation;
    if (slot.args.numIArgs > 0 && slot.args.iArgs != nullptr) {
      permutation.reserve(slot.args.numIArgs);
      for (int d = 0; d < slot.args.numIArgs; d++) {
        permutation.push_back(static_cast<int>(slot.args.iArgs[d]));
      }
    }
    if (permutation.empty() && opKey == "transpose") {
      permutation.reserve(rank);
      for (int d = rank - 1; d >= 0; d--) {
        permutation.push_back(d);
      }
    }
    return permutation;
  };

  auto isLayoutIdentityPermute = [](const std::vector<LongType>& inputShape,
                                    const std::vector<int>& permutation) -> bool {
    if (inputShape.empty() || inputShape.size() != permutation.size()) return false;

    int nextPermIdx = 0;
    for (int inputDim = 0; inputDim < static_cast<int>(inputShape.size()); inputDim++) {
      if (inputShape[inputDim] == 1) continue;
      while (nextPermIdx < static_cast<int>(permutation.size()) &&
             inputShape[permutation[nextPermIdx]] == 1) {
        nextPermIdx++;
      }
      if (nextPermIdx >= static_cast<int>(permutation.size()) ||
          permutation[nextPermIdx] != inputDim) {
        return false;
      }
      nextPermIdx++;
    }
    return true;
  };

  // Helper: detect whether a shape manipulation op is an IDENTITY (true no-op).
  // reshape/squeeze/expand_dims are identity only when their logical shape is unchanged.
  // permute/transpose are identity only when they move singleton dimensions and preserve
  // the relative order of all non-singleton axes (the seq=1 decode fast path).
  // Identity shape ops are UNCONDITIONALLY SSA-forwarded. These are true no-ops
  // (same physical layout) and fusing them into elementwise sections is always safe.
  // Previously gated behind tritonFuseIdentityShapes() — now always on because:
  // 1. Element count is unchanged by definition
  // 2. No data movement — same buffer, just different view metadata
  // 3. Reduces section breaks and kernel launches for no cost
  auto isIdentityShapeOp = [&](const NativeSlot& slot) -> bool {
    auto cat = getOpCategory(slot.ident.opName);
    if (cat != TritonOpCategory::SHAPE_MANIPULATION) return false;

    if (slot.wiring.numInputs <= 0 || slot.wiring.numOutputs <= 0) return false;
    int inputSrcIdx = slot.wiring.inputSourceIndices[0];
    std::vector<LongType> inputShape = resolveShapeVector(inputSrcIdx);
    std::vector<LongType> outputShape = resolveShapeVector(slot.wiring.outputSlotIndices[0]);
    if (outputShape.empty() && slot.shapeCacheValid() && !slot.shapeCache.cachedOutputShapes.empty()) {
      outputShape = shapeInfoToVector(slot.shapeCache.cachedOutputShapes[0]);
    }
    if (inputShape.empty() || outputShape.empty() || inputShape.size() != outputShape.size()) {
      return false;
    }

    const std::string opKey = tritonOpKey(slot);
    bool isPermuteLike = (opKey == "permute" || opKey == "transpose");

    if (!isPermuteLike) {
      return inputShape == outputShape;
    }

    std::vector<int> permutation = getPermutationForSlot(slot, opKey,
                                                         static_cast<int>(inputShape.size()));
    if (permutation.size() != inputShape.size()) return false;

    bool exactIdentity = true;
    for (int d = 0; d < static_cast<int>(permutation.size()); d++) {
      if (permutation[d] != d) {
        exactIdentity = false;
        break;
      }
    }
    if (exactIdentity) return true;

    if (!sd::Environment::getInstance().tritonSpecializePermuteSeq1()) {
      return false;
    }

    return isLayoutIdentityPermute(inputShape, permutation);
  };

  // Check if the very first op is a shape manipulation op
  if (isShapeManipOp(slots[startSlot])) {
    currentSectionHasShapeOp = true;
  }

  for (int i = startSlot; i <= endSlot; i++) {
    auto sectionType = categoryToSectionType(sectionCategory(slots[i]), slots[i]);

    // Check if this is a shape manipulation op
    bool isShapeOp = (sectionType == KernelSectionType::SHAPE_MANIPULATION);
    
    // Check if it's an IDENTITY shape op (true no-op, SSA forward only)
    bool isIdentityShape = isIdentityShapeOp(slots[i]);
    
    // Identity shape ops are treated as element-wise for section merging purposes
    if (isIdentityShape) {
      sectionType = KernelSectionType::ELEMENTWISE;
      isShapeOp = false;
    }

    // A value-dependent producer must execute live so it can refresh both data and
    // shape metadata on every invocation. Isolate only that producer as a native
    // ordered section. Consumers start a fresh section and may remain compiled when
    // getGapSlots verifies that their recorded argument metadata exactly matches the
    // producer's current output. This preserves the dynamic-shape safety boundary
    // without de-optimizing the producer's entire fused neighborhood.
    if (slots[i].hasValueDependentShape()) {
      sectionType = KernelSectionType::SHAPE_MANIPULATION;
      isShapeOp = true;
      isIdentityShape = false;
    }

    bool startNewSection = false;
    bool currentIsElementwiseLike = canMergeWithElementwise(currentSection.type);
    bool sectionIsElementwiseLike = canMergeWithElementwise(sectionType);

    if (i == startSlot) {
      // First op — always part of current section. Reassign the section type after
      // identity-shape detection so the seed type cannot remain SHAPE_MANIPULATION.
      currentSection.type = sectionType;
      currentSectionElements = getOutputElements(i);
      currentSectionHasShapeOp = isShapeOp;
      startNewSection = false;
    } else if (isShapeOp && !isIdentityShape) {
      // Non-identity shape manipulation ops always get their own isolated section.
      // Both starting a shape op AND the op after a shape op section must break.
      // Permute/transpose require non-linear index reindexing; reshape/squeeze/
      // expand_dims cause zero-output bugs when SSA-forwarded in Triton kernels
      // due to buffer pointer resolution issues with ND4J view-based DataBuffers.
      // All shape ops stay in native ordered execution (alwaysNativeOrdered=true).
      startNewSection = true;
      currentSectionHasShapeOp = true;
    } else if (isIdentityShape) {
      // Identity shape ops (reshape where input shape == output shape) are no-ops.
      // They can be fused into element-wise sections WITHOUT data movement.
      // The Triton kernel just forwards the SSA value, no actual reshape happens.
      // This is safe because:
      // 1. Element count doesn't change (identity by definition)
      // 2. No data movement needed (same buffer, just different view metadata)
      // 3. SSA forwarding handles it correctly (no buffer pointer issues)
      // Continue with current section, don't start new one
      startNewSection = false;
    } else {
      // Check for cast chain: consecutive cast ops can fuse into single kernel
      // Controlled by tritonFuseCastChains flag (default: true).
      bool isCastChain = false;
      if (sd::Environment::getInstance().tritonFuseCastChains()) {
        auto currentCat = getOpCategory(slots[i].ident.opName);
        bool currentIsCast = (currentCat == TritonOpCategory::CAST);
        bool sectionIsCast = (currentIsElementwiseLike && currentSection.numOps > 0);
        // Check if previous op in section was also a cast
        if (currentIsCast && sectionIsCast && currentSection.numOps > 0) {
          int prevSlot = i - 1;
          if (prevSlot >= startSlot) {
            auto prevCat = getOpCategory(slots[prevSlot].ident.opName);
            if (prevCat == TritonOpCategory::CAST) {
              isCastChain = true;
            }
          }
        }
      }
      
      if (isCastChain) {
        // Cast chain continuation: consecutive cast ops fuse into single kernel.
        // This is safe because cast doesn't change element count.
        // The fused cast kernel does direct dtype conversion (A→C) instead of
        // intermediate (A→B→C), saving kernel launch overhead.
        startNewSection = false;
      } else if (sectionType == KernelSectionType::MATMUL ||
                 sectionType == KernelSectionType::FUSED_ATTENTION ||
                 sectionType == KernelSectionType::CONVOLUTION) {
        // Non-element-wise ops always get their own section
        startNewSection = true;
      } else if (currentSection.type == KernelSectionType::MATMUL ||
                 currentSection.type == KernelSectionType::FUSED_ATTENTION ||
                 currentSection.type == KernelSectionType::CONVOLUTION) {
        // After a non-element-wise section, start a new one
        startNewSection = true;
      } else if (!currentIsElementwiseLike) {
        // Non-mergeable section types can still absorb consecutive ops of the SAME type.
        // Keep section-level metadata stable for data-movement ops that later
        // consult section fields such as concatAxis.
        startNewSection = !canAppendNonElementwiseSlot(currentSection, sectionType, slots[i]);
      } else if (!sectionIsElementwiseLike && currentSection.type != sectionType) {
        // Non-elementwise sections must stay homogeneous. Attention-neighborhood
        // preferences are handled later by fusion scoring, not by creating mixed
        // section types that the emitters cannot execute safely.
        startNewSection = true;
      } else if (currentIsElementwiseLike && sectionIsElementwiseLike) {
        // Both share the 1D elementwise skeleton — check element count compatibility.
        // The 1D kernel uses a single n_elements for the grid and mask.
        // Ops with different output element counts cannot share the same grid:
        // - If n_elements is too small, larger outputs get partially written (stale data)
        // - If n_elements is too large, smaller outputs get buffer overflows
        // Identity ops don't change element count, so they're always safe to merge.
        // Shape manipulation ops (reshape, squeeze, expand_dims, permute) are now
        // excluded from ELEMENTWISE sections entirely — they stay in native ordered execution.
        LongType opElements = getOutputElements(i);
        if (opElements > 0 && currentSectionElements > 0 && opElements != currentSectionElements) {
          // Element count changed — check if broadcast-compatible.
          // The 1D kernel uses a single n_elements (the larger of the two).
          // Divisibility alone is insufficient: adjacent independent branches
          // can have divisible extents but do not form a broadcast chain. The
          // new op must consume an output already produced by this section.
          bool consumesCurrentSectionOutput = false;
          for (int input = 0; input < slots[i].wiring.numInputs; input++) {
            if (currentSectionOutputSlots.count(slots[i].wiring.inputSourceIndices[input]) > 0) {
              consumesCurrentSectionOutput = true;
              break;
            }
          }
          // Connected broadcast-compatible cases:
          //   1. Scalar (1 element) can broadcast into its consuming chain
          //   2. One count evenly divides the other (e.g., [N] op on [B,N] data
          //      where output is [B,N]) — the larger count is used for the grid
          //      and the smaller operand is broadcast via modular indexing.
          bool broadcastCompatible = false;
          if (consumesCurrentSectionOutput &&
              (opElements == 1 || currentSectionElements == 1)) {
            broadcastCompatible = true;
          } else if (consumesCurrentSectionOutput) {
            // Check if one divides the other (broadcast along batch dimensions)
            LongType larger = std::max(opElements, currentSectionElements);
            LongType smaller = std::min(opElements, currentSectionElements);
            if (smaller > 0 && larger % smaller == 0) {
              broadcastCompatible = true;
            }
          }
          if (!broadcastCompatible) {
            startNewSection = true;
          }
        }
      }
    }

    // ── Phase 2: Explicit gather+concat ladder coalescing ────────────────
    // Adjacent GATHER and CONCAT sections that form a ladder pattern can be
    // merged into a single section when they share compatible element counts
    // and the concat consumes gather output as its primary input.
    //
    // This is an explicit lowering rule, not a generic "merge nearby" heuristic.
    // Only merges when the resulting section is phase-closed (no cross-phase deps).
    if (!startNewSection && currentSection.numOps > 0) {
      // Check if this is a gather/concat ladder pattern
      bool isGatherConcatLadder = false;
      const auto prevType = categoryToSectionType(sectionCategory(slots[i - 1]), slots[i - 1]);
      const auto curType = sectionType;

      if ((isGatherLikeSectionType(prevType) && isConcatLikeSectionType(curType)) ||
          (isConcatLikeSectionType(prevType) && isGatherLikeSectionType(curType))) {
        // Verify element counts are compatible (same output size)
        LongType prevElements = getOutputElements(i - 1);
        LongType curElements = getOutputElements(i);
        if (prevElements > 0 && curElements > 0 &&
            (prevElements == curElements || prevElements % curElements == 0 || curElements % prevElements == 0)) {
          isGatherConcatLadder = true;
          startNewSection = false;  // Override: merge into single section
        }
      }

      if (isGatherConcatLadder) {
        // Mark section for fused gather-concat lowering
        currentSection.type = sectionType;  // Keep the dominant section type
      }
    }

    if (startNewSection && currentSection.numOps > 0) {
      // Finalize current section and start new one
      sections.push_back(currentSection);
      currentSection = KernelSection();
      currentSection.startSlot = i;
      currentSection.type = sectionType;
      // Reset element count for the new section
      currentSectionElements = getOutputElements(i);
      currentSectionOutputSlots.clear();
      // Reset shape op tracking for the new section
      currentSectionHasShapeOp = isShapeOp;
    }

    // Track shape ops in current section (handles case when first op IS a shape op
    // and no new section was started because it was the first op overall)
    if (isShapeOp) {
      currentSectionHasShapeOp = true;
    }

    currentSection.endSlot = i;
    currentSection.numOps++;
    for (int output = 0; output < slots[i].wiring.numOutputs; output++) {
      int outputSlot = slots[i].wiring.outputSlotIndices[output];
      if (outputSlot >= 0) currentSectionOutputSlots.insert(outputSlot);
    }

    // Update section element count — use the largest non-scalar output
    // to handle cases where the first op in a section is a scalar
    if (canMergeWithElementwise(currentSection.type)) {
      LongType opElements = getOutputElements(i);
      if (opElements > currentSectionElements) {
        currentSectionElements = opElements;
      }
    }

    // Extract matmul dimensions
    if (sectionType == KernelSectionType::MATMUL) {
      currentSection.type = KernelSectionType::MATMUL;
      if (slots[i].wiring.numInputs >= 2) {
        NDArray* aArr = resolveArray(slots[i].wiring.inputSourceIndices[0]);
        NDArray* bArr = resolveArray(slots[i].wiring.inputSourceIndices[1]);
        if (aArr && aArr->rankOf() >= 2) {
          currentSection.matmulM = static_cast<int>(aArr->sizeAt(aArr->rankOf() - 2));
          currentSection.matmulK = static_cast<int>(aArr->sizeAt(aArr->rankOf() - 1));
        }
        if (bArr && bArr->rankOf() >= 2) {
          currentSection.matmulN = static_cast<int>(bArr->sizeAt(bArr->rankOf() - 1));
          if (currentSection.matmulK == 0)
            currentSection.matmulK = static_cast<int>(bArr->sizeAt(bArr->rankOf() - 2));
        }
        // Secondary path: resolve M from input A's producing slot's cached output shape
        if (currentSection.matmulM == 0) {
          int aSrc = slots[i].wiring.inputSourceIndices[0];
          if (aSrc >= 0 && aSrc < totalOutputSlots) {
            for (int s = startSlot; s <= endSlot; s++) {
              for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
                if (slots[s].wiring.outputSlotIndices[o] == aSrc &&
                    slots[s].shapeCacheValid() && !slots[s].shapeCache.cachedOutputShapes.empty() &&
                    o < static_cast<int>(slots[s].shapeCache.cachedOutputShapes.size())) {
                  const LongType* si = slots[s].shapeCache.cachedOutputShapes[o];
                  if (si && shape::rank(si) >= 2) {
                    currentSection.matmulM = static_cast<int>(shape::shapeOf(si)[shape::rank(si) - 2]);
                    break;
                  }
                }
              }
              if (currentSection.matmulM > 0) break;
            }
          }
        }
        // Secondary path: resolve M from output shape (output of matmul is [..., M, N])
        if (currentSection.matmulM == 0 && slots[i].wiring.numOutputs > 0) {
          int outIdx = slots[i].wiring.outputSlotIndices[0];
          NDArray* outArr = resolveArray(outIdx);
          if (outArr && outArr->rankOf() >= 2) {
            currentSection.matmulM = static_cast<int>(outArr->sizeAt(outArr->rankOf() - 2));
            if (currentSection.matmulN == 0)
              currentSection.matmulN = static_cast<int>(outArr->sizeAt(outArr->rankOf() - 1));
          } else if (outIdx >= 0 && outIdx < totalOutputSlots) {
            // Try the producing slot's cached output shape for outIdx
            for (int s = startSlot; s <= endSlot; s++) {
              for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
                if (slots[s].wiring.outputSlotIndices[o] == outIdx &&
                    slots[s].shapeCacheValid() && !slots[s].shapeCache.cachedOutputShapes.empty() &&
                    o < static_cast<int>(slots[s].shapeCache.cachedOutputShapes.size())) {
                  const LongType* si = slots[s].shapeCache.cachedOutputShapes[o];
                  if (si && shape::rank(si) >= 2) {
                    currentSection.matmulM = static_cast<int>(shape::shapeOf(si)[shape::rank(si) - 2]);
                    if (currentSection.matmulN == 0)
                      currentSection.matmulN = static_cast<int>(shape::shapeOf(si)[shape::rank(si) - 1]);
                  }
                }
              }
              if (currentSection.matmulM > 0) break;
            }
          }
        }
        // Secondary path: resolve K from input A's producing slot's cached output shape
        if (currentSection.matmulK == 0) {
          int aSrc = slots[i].wiring.inputSourceIndices[0];
          if (aSrc >= 0 && aSrc < totalOutputSlots) {
            for (int s = startSlot; s <= endSlot; s++) {
              for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
                if (slots[s].wiring.outputSlotIndices[o] == aSrc &&
                    slots[s].shapeCacheValid() && !slots[s].shapeCache.cachedOutputShapes.empty() &&
                    o < static_cast<int>(slots[s].shapeCache.cachedOutputShapes.size())) {
                  const LongType* si = slots[s].shapeCache.cachedOutputShapes[o];
                  if (si && shape::rank(si) >= 2) {
                    currentSection.matmulK = static_cast<int>(shape::shapeOf(si)[shape::rank(si) - 1]);
                  }
                }
              }
              if (currentSection.matmulK > 0) break;
            }
          }
        }
      }
    }

    // Attention dimensions are the emitters' contract, so the planner's grid and
    // standalone decision see the kernel buildSectionedModule emits. An op outside
    // the contract leaves them zero; its range is rejected at emit and the op runs
    // natively.
    if (sectionType == KernelSectionType::FUSED_ATTENTION) {
      currentSection.type = KernelSectionType::FUSED_ATTENTION;
      if (currentSection.batchSize == 0) {
        const AttentionContract attn = describeAttentionContract(
            slots, i, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs,
            requestedOutputSlotIndices, numRequestedOutputs);
        if (attn.supported()) {
          currentSection.batchSize = attn.batch;
          currentSection.numHeads = attn.qHeads;
          currentSection.numKvHeads = attn.kvHeads;
          currentSection.seqQ = attn.seqQ;
          currentSection.seqK = attn.seqK;
          currentSection.headDim = attn.headDim;
          currentSection.attentionScale = attn.scale;
          currentSection.attnQIsBSHD = attn.qIsBSHD;
          currentSection.attnKIsBSHD = attn.kIsBSHD;
          currentSection.attnIsCausal = attn.causal;
        } else {
          DSP_DIAG(COMPILE, "identifySections: attention slot %d op='%s' is outside the emitter contract: %s",
                   i, slots[i].ident.opName.c_str(), attn.reason.c_str());
        }
      }
    }

    // Extract gather axis from iArgs
    if (sectionType == KernelSectionType::GATHER || sectionType == KernelSectionType::GATHER_ND) {
      currentSection.gatherAxis = normalizedAxisForSectionType(sectionType, slots[i]);
    }

    // Extract concat axis
    if (sectionType == KernelSectionType::CONCAT) {
      currentSection.concatAxis = normalizedAxisForSectionType(sectionType, slots[i]);
    }
  }

  // Don't forget the last section
  if (currentSection.numOps > 0) {
    sections.push_back(currentSection);
  }

  // Post-processing: merge consecutive sections of the same type.
  // Only 1D elementwise-like sections are post-merged here. Other section types
  // carry section-specific metadata and grid semantics that must stay isolated
  // unless they are re-analyzed explicitly.
  if (sd::Environment::getInstance().tritonSectionFusion() && sections.size() > 1) {
    auto sectionMergeElements = [&](const KernelSection& sec) -> LongType {
      LongType maxElements = 0;
      for (int si = sec.startSlot; si <= sec.endSlot; si++) {
        LongType opElements = getOutputElements(si);
        if (opElements > maxElements) {
          maxElements = opElements;
        }
      }
      return maxElements;
    };

    auto canPostMergeSections = [&](const KernelSection& a, const KernelSection& b) -> bool {
      if (a.type != b.type || !canMergeWithElementwise(a.type)) {
        return false;
      }

      LongType aElements = sectionMergeElements(a);
      LongType bElements = sectionMergeElements(b);
      if (aElements <= 0 || bElements <= 0) {
        return true;
      }
      if (aElements == bElements) {
        return true;
      }
      return aElements == 1 || bElements == 1;
    };

    std::vector<KernelSection> merged;
    merged.reserve(sections.size());
    
    KernelSection* current = nullptr;
    for (auto& sec : sections) {
      if (current == nullptr) {
        merged.push_back(sec);
        current = &merged.back();
      } else if (canPostMergeSections(*current, sec)) {
        // Same 1D elementwise skeleton and compatible element counts.
        current->endSlot = sec.endSlot;
        current->numOps += sec.numOps;
        // Grid requirement will be recomputed below
      } else {
        merged.push_back(sec);
        current = &merged.back();
      }
    }
    
    if (merged.size() < sections.size()) {
      DSP_DIAG(COMPILE, "TritonIRBuilder::identifySections: post-merge reduced %zu sections to %zu",
               sections.size(), merged.size());
      sections = std::move(merged);
    }
  }

  // ── Matmul/Normalization epilogue absorption ──
  // When a MATMUL or NORMALIZATION section is immediately followed by an
  // ELEMENTWISE section whose ops ONLY consume the prior section's output,
  // absorb those elementwise ops as an epilogue. This eliminates the global
  // memory round-trip: the Triton emitter can fuse bias-add/activation/cast
  // into the matmul tile loop or normalization epilogue.
  //
  // Conditions for absorption:
  //   1. Next section is ELEMENTWISE
  //   2. ALL inputs of each epilogue op either come from the prior section's
  //      output slots OR from external inputs (constants/weights)
  //   3. The prior section's output is consumed ONLY by the epilogue ops
  //      (no other sections or ops outside this range consume it)
  //   4. Epilogue chain is short (≤ 8 ops) to avoid register pressure
  if (sections.size() > 1) {
    // Build a set of all output slot indices produced by each section
    auto sectionOutputSlots = [&](const KernelSection& sec) -> std::unordered_set<int> {
      std::unordered_set<int> outputs;
      for (int s = sec.startSlot; s <= sec.endSlot; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
          outputs.insert(slots[s].wiring.outputSlotIndices[o]);
        }
      }
      return outputs;
    };

    // Check if all inputs of an elementwise section come from the producer
    // section's outputs or from external inputs (negative source indices)
    auto allInputsFromProducerOrExternal = [&](const KernelSection& ewSec,
                                                const std::unordered_set<int>& producerOutputs) -> bool {
      for (int s = ewSec.startSlot; s <= ewSec.endSlot; s++) {
        for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
          int srcIdx = slots[s].wiring.inputSourceIndices[inp];
          if (srcIdx < 0) continue;  // External input (constant/weight) — always OK
          if (producerOutputs.count(srcIdx) == 0) {
            // This input comes from a slot output NOT produced by the producer section.
            // Check if it's produced within the epilogue section itself (chain dependency).
            bool producedWithinEpilogue = false;
            for (int es = ewSec.startSlot; es < s; es++) {
              for (int eo = 0; eo < slots[es].wiring.numOutputs; eo++) {
                if (slots[es].wiring.outputSlotIndices[eo] == srcIdx) {
                  producedWithinEpilogue = true;
                  break;
                }
              }
              if (producedWithinEpilogue) break;
            }
            if (!producedWithinEpilogue) return false;
          }
        }
      }
      return true;
    };

    // Check that the producer section's outputs are not consumed by any section
    // other than the epilogue candidate
    auto outputsOnlyConsumedByNext = [&](const KernelSection& producerSec,
                                          const KernelSection& nextSec,
                                          const std::unordered_set<int>& producerOutputs) -> bool {
      for (int outSlot : producerOutputs) {
        // Check all slots outside [producerSec.start, nextSec.end]
        for (int s = startSlot; s <= endSlot; s++) {
          if (s >= producerSec.startSlot && s <= nextSec.endSlot) continue;
          for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
            if (slots[s].wiring.inputSourceIndices[inp] == outSlot) {
              return false;  // Consumed outside the fused range
            }
          }
        }
      }
      return true;
    };

    // An absorbed epilogue runs in its producer output's lane space
    // (buildSectionedModule): every epilogue output spans it and every operand
    // broadcasts to it, or the module build fails. An epilogue that provably
    // does not fit stays its own ELEMENTWISE section over its own output domain.
    auto epilogueFitsProducer = [&](const KernelSection& producerSec, const KernelSection& ewSec) -> bool {
      auto shapeOf = [](NDArray* array) {
        std::vector<LongType> shape(array->rankOf());
        for (int d = 0; d < array->rankOf(); d++) shape[d] = array->sizeAt(d);
        return shape;
      };
      const auto& producer = slots[producerSec.endSlot];
      NDArray* lanes = producer.wiring.numOutputs > 0 ? resolveArray(producer.wiring.outputSlotIndices[0]) : nullptr;
      if (lanes == nullptr) return true;
      const auto laneShape = shapeOf(lanes);
      for (int s = ewSec.startSlot; s <= ewSec.endSlot; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
          NDArray* out = resolveArray(slots[s].wiring.outputSlotIndices[o]);
          if (out != nullptr && out->lengthOf() != lanes->lengthOf()) return false;
        }
        for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
          if (inp == 1 && slots[s].ident.opName == "broadcast_to") continue;  // shape tensor
          NDArray* in = resolveArray(slots[s].wiring.inputSourceIndices[inp]);
          if (in != nullptr && !broadcastsTo(shapeOf(in), laneShape)) return false;
        }
      }
      return true;
    };

    static constexpr int MAX_EPILOGUE_OPS = 8;

    std::vector<KernelSection> absorbed;
    absorbed.reserve(sections.size());
    std::unordered_set<int> skipIndices;

    for (size_t si = 0; si < sections.size(); si++) {
      if (skipIndices.count(static_cast<int>(si))) continue;

      auto& sec = sections[si];
      bool isMatmul = (sec.type == KernelSectionType::MATMUL);
      bool isNorm = (sec.type == KernelSectionType::NORMALIZATION);

      // SERIAL_FMA's storage rounding is an op boundary, not an accumulator
      // epilogue. Keep subsequent operations in their own sections.
      const bool serialMatmul = isMatmul &&
          dsp::hasNonLegacyMatmulArithmetic(slots, sec.startSlot, sec.endSlot);
      // A tiled GEMM's lanes do not own its output elements, so an absorbed
      // epilogue would read tiles other programs have not stored yet.
      const bool tiledMatmul = isMatmul && rangeHasTiledGemmOp(slots, sec.startSlot, sec.endSlot);
      if ((isMatmul || isNorm) && !serialMatmul && !tiledMatmul && si + 1 < sections.size()) {
        auto& nextSec = sections[si + 1];
        if (nextSec.type == KernelSectionType::ELEMENTWISE &&
            nextSec.numOps <= MAX_EPILOGUE_OPS) {
          auto prodOutputs = sectionOutputSlots(sec);
          if (allInputsFromProducerOrExternal(nextSec, prodOutputs) &&
              outputsOnlyConsumedByNext(sec, nextSec, prodOutputs) &&
              epilogueFitsProducer(sec, nextSec)) {
            // Absorb: extend the section to cover the epilogue ops
            KernelSection fused = sec;
            if (isMatmul) {
              fused.matmulEpilogueStartSlot = nextSec.startSlot;
              fused.matmulEpilogueEndSlot = nextSec.endSlot;
              fused.matmulEpilogueCount = nextSec.numOps;
              DSP_DIAG(COMPILE, "identifySections: absorbed %d ELEMENTWISE epilogue ops into MATMUL section [%d-%d] -> [%d-%d]",
                       nextSec.numOps, sec.startSlot, sec.endSlot, sec.startSlot, nextSec.endSlot);
            } else {
              fused.normEpilogueStartSlot = nextSec.startSlot;
              fused.normEpilogueEndSlot = nextSec.endSlot;
              fused.normEpilogueCount = nextSec.numOps;
              DSP_DIAG(COMPILE, "identifySections: absorbed %d ELEMENTWISE epilogue ops into NORMALIZATION section [%d-%d] -> [%d-%d]",
                       nextSec.numOps, sec.startSlot, sec.endSlot, sec.startSlot, nextSec.endSlot);
            }
            fused.endSlot = nextSec.endSlot;
            fused.numOps += nextSec.numOps;
            absorbed.push_back(fused);
            skipIndices.insert(static_cast<int>(si + 1));
            continue;
          }
        }
      }

      absorbed.push_back(sec);
    }

    if (absorbed.size() < sections.size()) {
      DSP_DIAG(COMPILE, "identifySections: epilogue absorption reduced %zu sections to %zu",
               sections.size(), absorbed.size());
      sections = std::move(absorbed);
    }
  }

  // Compute grid requirement for each section
  int defaultBlockSize = 1024;
  for (auto& sec : sections) {
    sec.gridRequirement = computeSectionGrid(sec, defaultBlockSize);
  }

  return sections;
}

// ─── Section grid computation ───────────────────────────────────────────────

int TritonIRBuilder::computeSectionGrid(const KernelSection& section, int blockSize) {
  switch (section.type) {
    case KernelSectionType::MATMUL: {
      int gridM = (section.matmulM + section.blockM - 1) / section.blockM;
      int gridN = (section.matmulN + section.blockN - 1) / section.blockN;
      return gridM * gridN;
    }
    case KernelSectionType::FUSED_ATTENTION: {
      int batchSize = std::max(1, section.batchSize);
      int numHeads = std::max(1, section.numHeads);
      int seqQ = std::max(1, section.seqQ);
      int seqK = std::max(1, section.seqK);
      int headDim = std::max(1, section.headDim);
      auto attnTile = chooseFusedAttentionTileConfig(
          batchSize, numHeads, seqQ, seqK, headDim);
      int batchHeads = batchSize * numHeads;
      int blockM = std::max(1, attnTile.blockM);
      int gridQ = (seqQ + blockM - 1) / blockM;
      return batchHeads * gridQ;
    }
    case KernelSectionType::ELEMENTWISE:
    case KernelSectionType::IDENTITY:
    case KernelSectionType::CONSTANT_GENERATION:
    case KernelSectionType::SHAPE_MANIPULATION:
    case KernelSectionType::REDUCTION:
    case KernelSectionType::NORMALIZATION:
    case KernelSectionType::GATHER:
    case KernelSectionType::GATHER_ND:
    case KernelSectionType::CONCAT:
    case KernelSectionType::SPLIT:
    case KernelSectionType::SPLIT_V:
    case KernelSectionType::STACK:
    case KernelSectionType::STRIDED_SLICE:
    case KernelSectionType::TILE:
    case KernelSectionType::SCATTER_ND:
    case KernelSectionType::SCATTER_ND_UPDATE:
    case KernelSectionType::CONVOLUTION:
    default:
      // Placeholder. buildSectionedModule() recomputes launch grid from resolved
      // section shapes after tile selection.
      return 1;
  }
}

// ─── Grid sync emission ─────────────────────────────────────────────────────
// Emit a cooperative grid-wide synchronization barrier using inline PTX.
// Uses a global atomic counter + spin loop: each block atomically increments
// the counter, then spins until the counter reaches numBlocks.

static std::atomic<int> gridSyncCounter_{0};

void TritonIRBuilder::emitGridSync(mlir::OpBuilder& builder, mlir::Location loc,
                                    mlir::Value syncCounterPtr, mlir::Value numBlocksVal) {
  // Cooperative grid sync using atomic counter + spin barrier in inline PTX.
  // Each block's thread 0 atomically increments a global counter, then spins
  // until all blocks have arrived. Requires cuLaunchCooperativeKernel for
  // co-residency guarantee.
  //
  // Protocol:
  //   membar.gl;                            // Flush pending global stores
  //   bar.sync 0;                           // CTA barrier (all threads done)
  //   if (threadIdx.x == 0):
  //     atom.global.add counter, 1          // Arrive
  //     while (load(counter) < numBlocks);  // Spin wait
  //   bar.sync 0;                           // Propagate to all threads

  // Emit inline PTX for the full grid sync protocol.
  // syncCounterPtr is a pointer to a global u32 counter (passed as kernel arg).
  // numBlocksVal is the total number of blocks in the cooperative grid.
  int syncId = gridSyncCounter_++;
  std::string labelName = "GRID_SYNC_SPIN_" + std::to_string(syncId);
  // Operand numbering: $0 = dummy output (=r), $1 = syncCounterPtr (l), $2 = numBlocks (r)
  std::string asmStr =
      "{\n"
      "  .reg .pred %p_t0, %p_loop;\n"
      "  .reg .b32 %r_tid, %r_cnt;\n"
      "  membar.gl;\n"
      "  bar.sync 0;\n"
      "  mov.u32 %r_tid, %tid.x;\n"
      "  setp.eq.u32 %p_t0, %r_tid, 0;\n"
      //  Initialize %p_loop to false for ALL threads.
      // PTX registers are NOT zero-initialized (per PTX ISA spec).
      // Without this, non-thread-0 threads have undefined %p_loop,
      // and if it's stale-true they enter an infinite spin loop
      // (the setp inside is predicated on %p_t0 so never updates %p_loop
      // for non-thread-0 threads) → bar.sync 0 deadlocks.
      "  setp.eq.u32 %p_loop, 0, 1;\n"  // 0 == 1 is false → %p_loop = false
      "  @%p_t0 atom.global.add.u32 %r_cnt, [$1], 1;\n"
      "  @%p_t0 add.u32 %r_cnt, %r_cnt, 1;\n"  // atom returns old value, add 1
      + labelName + ":\n"
      "  @%p_t0 ld.global.acquire.gpu.u32 %r_cnt, [$1];\n"
      "  @%p_t0 setp.lt.u32 %p_loop, %r_cnt, $2;\n"
      "  @%p_loop bra " + labelName + ";\n"
      "  bar.sync 0;\n"
      "}\n";

  // Use tt.elementwise_inline_asm with the counter pointer and numBlocks as operands.
  // ElementwiseInlineAsmOp requires at least 1 result, so we provide a dummy scalar i32 output.
  // Constraints: "=r" for dummy output, "l" for 64-bit pointer, "r" for 32-bit integer
  auto i32Type = builder.getI32Type();
  builder.create<mlir::triton::ElementwiseInlineAsmOp>(
      loc, /*resultTypes=*/mlir::TypeRange{i32Type},
      asmStr,
      /*constraints=*/"=r,l,r",
      /*isPure=*/false, /*pack=*/1,
      mlir::ValueRange{syncCounterPtr, numBlocksVal});
}


void TritonIRBuilder::emitThreadfenceBarrier(mlir::OpBuilder& builder, mlir::Location loc) {
  // Lightweight inter-section barrier using membar.gl + bar.sync.
  // membar.gl flushes all pending global memory stores, making them visible
  // to all other blocks on the GPU. bar.sync 0 synchronizes threads within
  // the CTA so all threads in this block see the flushed state.
  //
  // Unlike emitGridSync(), this does NOT wait for other blocks to arrive.
  // The GPU scheduler will eventually run all blocks. Later sections that
  // read cross-block data will see committed writes because membar.gl
  // guarantees global visibility ordering.
  //
  // This allows arbitrary grid sizes without the cooperative launch
  // co-residency requirement (no cuLaunchCooperativeKernel needed).
  std::string asmStr =
      "{\n"
      "  membar.gl;\n"
      "  bar.sync 0;\n"
      "}\n";

  auto i32Type = builder.getI32Type();
  builder.create<mlir::triton::ElementwiseInlineAsmOp>(
      loc, /*resultTypes=*/mlir::TypeRange{i32Type},
      asmStr,
      /*constraints=*/"=r",
      /*isPure=*/false, /*pack=*/1,
      mlir::ValueRange{});
}


// ─── Gather section emitter ─────────────────────────────────────────────────
//
// Multi-dimensional gather on axis k:
//   data shape:    [D0, ..., D_{k-1}, D_k, D_{k+1}, ..., D_n]
//   indices shape: [I0, I1, ..., I_m]
//   output shape:  [D0, ..., D_{k-1}, I0, ..., I_m, D_{k+1}, ..., D_n]
//
// For each flat output element i:
//   innerDim = D_{k+1} * ... * D_n
//   numIndices = I0 * I1 * ... * I_m  (total number of index values)
//   indexSliceSize = numIndices * innerDim  (one "outer" slice of the output)
//
//   For axis=0: outerIdx=0, idxPos = i / innerDim, innerIdx = i % innerDim
//   General:    outerIdx = i / indexSliceSize
//               remaining = i % indexSliceSize
//               idxPos = remaining / innerDim
//               innerIdx = remaining % innerDim
//
//   dataOffset = outerIdx * (D_k * innerDim) + clamp(indices[idxPos], 0, D_k - 1) * innerDim + innerIdx
//
// gather_nd clamps each index-tuple coordinate d to [0, D_d - 1] the same way.

void TritonIRBuilder::emitGatherSection(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value pid, int blockSize,
                                         mlir::Value dataPtr, mlir::Value indicesPtr,
                                         mlir::Value outputPtr, int axis,
                                         const std::vector<LongType>& dataShape,
                                         const std::vector<LongType>& dataStrides,
                                         const std::vector<LongType>& indicesShape,
                                         const std::vector<LongType>& indicesStrides,
                                         const std::vector<LongType>& outputShape,
                                         const std::vector<LongType>& outputStrides,
                                         int nElements, bool gatherNd) {
  DSP_DIAG(JIT, "emitGatherSection: axis=%d nElements=%d gatherNd=%d dataRank=%d idxRank=%d blockSize=%d",
           axis, nElements, gatherNd ? 1 : 0, (int)dataShape.size(), (int)indicesShape.size(), blockSize);
  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  // Derive element types from actual pointer arguments
  auto idxPtrType = mlir::cast<mlir::triton::PointerType>(indicesPtr.getType());
  auto dataPtrType = mlir::cast<mlir::triton::PointerType>(dataPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto outElemType = outPtrType.getPointeeType();

  auto clampI32 = [](LongType v) -> int {
    if (v < static_cast<LongType>(std::numeric_limits<int>::min())) return std::numeric_limits<int>::min();
    if (v > static_cast<LongType>(std::numeric_limits<int>::max())) return std::numeric_limits<int>::max();
    return static_cast<int>(v);
  };

  // Compute flat output element offsets for this block
  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);
  auto zeroI32 = splatConstantI32(builder, loc, i32TensorType, 0);

  auto fail = [&](const std::string& why) {
    std::string msg = "emitGatherSection: " + why;
    THROW_EXCEPTION(msg.c_str());
  };

  // Index contract of the native kernels this section replaces
  // (helpers/cuda/gather.cu gatherCuda, helpers/cuda/gather_nd.cu gatherNDCuda,
  // helpers/cpu/gatherTransforms.cpp): each index is clamped to [0, dim - 1] of
  // the dimension it addresses, c = v < 0 ? 0 : (v >= dim ? dim - 1 : v).
  // Negative indices are not wrapped and nothing is zero-filled, so every data
  // load stays in bounds. The clamp runs before narrowing to the i32 offsets:
  // indices wider than 32 bits clamp in i64 (truncating first would alias a
  // large index onto an arbitrary in-range one), and float indices (which the
  // native kernels never instantiate: SD_INDEXING_TYPES is INT32/INT64) truncate
  // toward zero into i64. Narrower indices sign-extend and clamp in i32; the
  // section admission rejects unsigned index dtypes, so sign extension is exact.
  auto clampIndexToDim = [&](mlir::Value rawIndex, LongType dim) -> mlir::Value {
    mlir::Type rawElem = mlir::cast<mlir::RankedTensorType>(rawIndex.getType()).getElementType();
    const bool wide = mlir::isa<mlir::FloatType>(rawElem) || rawElem.getIntOrFloatBitWidth() > 32;
    const unsigned width = wide ? 64 : 32;
    mlir::Type clampElem = builder.getIntegerType(width);
    auto clampTensorType = mlir::RankedTensorType::get({blockSize}, clampElem);
    const LongType maxIndex = std::max<LongType>(0, dim - 1);
    auto loScalar = builder.create<mlir::arith::ConstantIntOp>(loc, 0, width);
    auto hiScalar = builder.create<mlir::arith::ConstantIntOp>(
        loc, wide ? static_cast<int64_t>(maxIndex) : static_cast<int64_t>(clampI32(maxIndex)), width);
    auto lo = builder.create<mlir::triton::SplatOp>(loc, clampTensorType, loScalar);
    auto hi = builder.create<mlir::triton::SplatOp>(loc, clampTensorType, hiScalar);
    mlir::Value index = castTo(builder, loc, rawIndex, clampElem);
    index = builder.create<mlir::arith::MaxSIOp>(loc, index, lo);
    index = builder.create<mlir::arith::MinSIOp>(loc, index, hi);
    return castTo(builder, loc, index, i32Type);
  };

  if (dataShape.empty()) fail("data must have rank >= 1");
  // Output layout, per generic/transforms/gather{,Nd}.cpp:
  //   gather:    data[:axis] ++ indices ++ data[axis+1:]
  //   gather_nd: indices[:-1] ++ data[indexDepth:]
  LongType expectedElements = 1;

  if (gatherNd) {
    // gather_nd semantics:
    // output = data[indices[..., 0:indexDepth], ...]
    if (indicesShape.empty()) fail("gather_nd indices must have rank >= 1");
    int dataRank = static_cast<int>(dataShape.size());
    if (indicesShape.back() < 1 || indicesShape.back() > dataRank)
      fail("gather_nd index depth " + std::to_string(indicesShape.back()) + " outside [1, " +
           std::to_string(dataRank) + "]");
    int indexDepth = static_cast<int>(indicesShape.back());
    for (size_t d = 0; d + 1 < indicesShape.size(); d++) expectedElements *= indicesShape[d];
    for (int d = indexDepth; d < dataRank; d++) expectedElements *= dataShape[d];
    if (expectedElements != nElements || shapeElements(outputShape) != nElements)
      fail("gather_nd output has " + std::to_string(shapeElements(outputShape)) + " elements, expected " +
           std::to_string(expectedElements));

    LongType tupleCount64 = 1;
    for (size_t d = 0; d + 1 < indicesShape.size(); d++) {
      tupleCount64 *= std::max<LongType>(1, indicesShape[d]);
    }
    if (tupleCount64 <= 0) tupleCount64 = 1;
    int tupleCount = clampI32(tupleCount64);

    LongType sliceSize64 = 1;
    for (int d = indexDepth; d < dataRank; d++) {
      sliceSize64 *= std::max<LongType>(1, dataShape[d]);
    }
    if (sliceSize64 <= 0) sliceSize64 = 1;
    int sliceSize = clampI32(sliceSize64);

    // Indexed dimensions address the data through its own strides; the
    // trailing slice is re-linearized below the same way.
    auto dataAddress = operandAddressStrides(dataShape, dataStrides);
    std::vector<LongType> sliceShape(dataShape.begin() + indexDepth, dataShape.end());
    std::vector<LongType> sliceStrides;
    if (!dataStrides.empty()) sliceStrides.assign(dataStrides.begin() + indexDepth, dataStrides.end());

    auto tupleCountSplat = splatConstantI32(builder, loc, i32TensorType, tupleCount);
    auto sliceSizeSplat = splatConstantI32(builder, loc, i32TensorType, sliceSize);
    auto indexDepthSplat = splatConstantI32(builder, loc, i32TensorType, indexDepth);

    auto tupleIdx = builder.create<mlir::arith::DivSIOp>(loc, offsets, sliceSizeSplat);
    auto slicePos = builder.create<mlir::arith::RemSIOp>(loc, offsets, sliceSizeSplat);

    auto tupleGe0 = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::sge, tupleIdx, zeroI32);
    auto tupleLtCount = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, tupleIdx, tupleCountSplat);
    // Lane bounds only: tupleMask/inBounds guard the tail lanes past nElements.
    // Index values never mask a lane; they are clamped below.
    auto tupleMask = builder.create<mlir::arith::AndIOp>(loc, tupleGe0, tupleLtCount);
    auto inBounds = builder.create<mlir::arith::AndIOp>(loc, mask, tupleMask);
    auto safeTupleIdx = builder.create<mlir::arith::SelectOp>(loc, tupleMask, tupleIdx, zeroI32);

    mlir::Value baseOffset = zeroI32;
    for (int d = 0; d < indexDepth; d++) {
      auto dSplat = splatConstantI32(builder, loc, i32TensorType, d);
      auto flatIdxMul = builder.create<mlir::arith::MulIOp>(loc, safeTupleIdx, indexDepthSplat);
      auto flatIdx = builder.create<mlir::arith::AddIOp>(loc, flatIdxMul, dSplat);

      auto idxPtrTensorType = mlir::RankedTensorType::get({blockSize}, idxPtrType);
      auto splatIdxPtr = builder.create<mlir::triton::SplatOp>(loc, idxPtrTensorType, indicesPtr);
      auto idxAddr = emitOperandOffset(builder, loc, flatIdx, indicesShape, indicesStrides);
      auto idxPtrs = builder.create<mlir::triton::AddPtrOp>(loc, idxPtrTensorType, splatIdxPtr, idxAddr);
      auto rawCoord = builder.create<mlir::triton::LoadOp>(loc,
          idxPtrs.getResult(), mask.getResult(), mlir::Value(),
          mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
      // Per coordinate, as gatherNDCuda: clamp to [0, dataShape[d] - 1].
      auto coord = clampIndexToDim(rawCoord, dataShape[d]);
      auto strideSplat = splatConstantI32(builder, loc, i32TensorType, clampI32(dataAddress[d]));
      auto coordContrib = builder.create<mlir::arith::MulIOp>(loc, coord, strideSplat);
      baseOffset = builder.create<mlir::arith::AddIOp>(loc, baseOffset, coordContrib);
    }
    auto sliceOffset = emitOperandOffset(builder, loc, slicePos, sliceShape, sliceStrides);
    auto dataOffset = builder.create<mlir::arith::AddIOp>(loc, baseOffset, sliceOffset);
    auto safeDataOffset = builder.create<mlir::arith::SelectOp>(loc, inBounds, dataOffset, zeroI32);

    auto dataPtrTensorType = mlir::RankedTensorType::get({blockSize}, dataPtrType);
    auto splatDataPtr = builder.create<mlir::triton::SplatOp>(loc, dataPtrTensorType, dataPtr);
    auto dataPtrs = builder.create<mlir::triton::AddPtrOp>(loc, dataPtrTensorType, splatDataPtr, safeDataOffset);
    auto gathered = builder.create<mlir::triton::LoadOp>(loc,
        dataPtrs.getResult(), mask.getResult(), mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

    auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
    auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
    auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
    auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
    mlir::Value storeVal = castTo(builder, loc, gathered, outElemType);
    builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                          mlir::triton::CacheModifier::NONE,
                                          mlir::triton::EvictionPolicy::NORMAL);
    return;
  }

  int dataRank = static_cast<int>(dataShape.size());
  int axisNorm = axis;
  if (axisNorm < 0) axisNorm += dataRank;
  if (axisNorm < 0 || axisNorm >= dataRank)
    fail("axis " + std::to_string(axis) + " outside data rank " + std::to_string(dataRank));

  // Rank-0 indices select one slice and drop the axis; the element count is
  // the same either way.
  for (int d = 0; d < dataRank; d++) {
    if (d != axisNorm) expectedElements *= dataShape[d];
  }
  for (auto s : indicesShape) expectedElements *= s;
  if (expectedElements != nElements || shapeElements(outputShape) != nElements)
    fail("gather output has " + std::to_string(shapeElements(outputShape)) + " elements, expected " +
         std::to_string(expectedElements));

  LongType innerDim64 = 1;
  for (int d = axisNorm + 1; d < dataRank; d++) {
    innerDim64 *= std::max<LongType>(1, dataShape[d]);
  }
  if (innerDim64 <= 0) innerDim64 = 1;
  int innerDim = clampI32(innerDim64);

  LongType numIndices64 = 1;
  for (auto s : indicesShape) numIndices64 *= std::max<LongType>(1, s);
  int numIndices = clampI32(numIndices64);

  LongType axisDim64 = (axisNorm < dataRank) ? std::max<LongType>(1, dataShape[axisNorm]) : 1;

  LongType indexSliceSize64 = std::max<LongType>(1, numIndices64 * std::max<LongType>(1, innerDim64));
  int indexSliceSize = clampI32(indexSliceSize64);
  int axisStride = clampI32(std::max<LongType>(1, axisDim64 * std::max<LongType>(1, innerDim64)));

  auto innerDimSplat = splatConstantI32(builder, loc, i32TensorType, innerDim);
  auto numIndicesSplat = splatConstantI32(builder, loc, i32TensorType, numIndices);
  auto indexSliceSizeSplat = splatConstantI32(builder, loc, i32TensorType, indexSliceSize);
  auto axisStrideSplat = splatConstantI32(builder, loc, i32TensorType, axisStride);

  auto outerIdx = builder.create<mlir::arith::DivSIOp>(loc, offsets, indexSliceSizeSplat);
  auto remaining = builder.create<mlir::arith::RemSIOp>(loc, offsets, indexSliceSizeSplat);
  auto idxPos = builder.create<mlir::arith::DivSIOp>(loc, remaining, innerDimSplat);
  auto innerIdx = builder.create<mlir::arith::RemSIOp>(loc, remaining, innerDimSplat);
  auto outerContrib = builder.create<mlir::arith::MulIOp>(loc, outerIdx, axisStrideSplat);

  auto idxGe0 = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::sge, idxPos, zeroI32);
  auto idxLtN = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, idxPos, numIndicesSplat);
  // Lane bounds only: idxInRange/inBounds guard the tail lanes past nElements.
  // Index values never mask a lane; they are clamped below.
  auto idxInRange = builder.create<mlir::arith::AndIOp>(loc, idxGe0, idxLtN);
  auto inBounds = builder.create<mlir::arith::AndIOp>(loc, mask, idxInRange);
  auto safeIdxPos = builder.create<mlir::arith::SelectOp>(loc, idxInRange, idxPos, zeroI32);

  auto idxPtrTensorType = mlir::RankedTensorType::get({blockSize}, idxPtrType);
  auto splatIdxPtr = builder.create<mlir::triton::SplatOp>(loc, idxPtrTensorType, indicesPtr);
  auto idxAddr = emitOperandOffset(builder, loc, safeIdxPos, indicesShape, indicesStrides);
  auto idxPtrs = builder.create<mlir::triton::AddPtrOp>(loc, idxPtrTensorType, splatIdxPtr, idxAddr);
  auto rawIndices = builder.create<mlir::triton::LoadOp>(loc,
      idxPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
  // Per axis, as gatherCuda: clamp to [0, dataShape[axis] - 1].
  auto safeAxisIdx = clampIndexToDim(rawIndices, axisDim64);

  auto scaledIdx = builder.create<mlir::arith::MulIOp>(loc, safeAxisIdx, innerDimSplat);
  auto partialOffset = builder.create<mlir::arith::AddIOp>(loc, outerContrib, scaledIdx);
  auto logicalDataOffset = builder.create<mlir::arith::AddIOp>(loc, partialOffset, innerIdx);
  auto dataOffset = emitOperandOffset(builder, loc, logicalDataOffset, dataShape, dataStrides);
  auto safeDataOffset = builder.create<mlir::arith::SelectOp>(loc, inBounds, dataOffset, zeroI32);

  auto dataPtrTensorType = mlir::RankedTensorType::get({blockSize}, dataPtrType);
  auto splatDataPtr = builder.create<mlir::triton::SplatOp>(loc, dataPtrTensorType, dataPtr);
  auto dataPtrs = builder.create<mlir::triton::AddPtrOp>(loc, dataPtrTensorType, splatDataPtr, safeDataOffset);
  auto gathered = builder.create<mlir::triton::LoadOp>(loc,
      dataPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
  mlir::Value storeVal = castTo(builder, loc, gathered, outElemType);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                        mlir::triton::CacheModifier::NONE,
                                        mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Concat section emitter ─────────────────────────────────────────────────
//
// Concatenates inputs along `axis` into output.  Supports N-D arrays.
//
// Strategy: For each output element at linear index `out_off`:
//   1. Unravel out_off into N-D coordinates using the output shape.
//   2. Determine which input owns this element by inspecting the concat axis coordinate.
//   3. Compute the corresponding input linear index and load from that input.
//
// This is fully unrolled across inputs (no ForOp) to avoid Triton compiler bugs.

void TritonIRBuilder::emitConcatSection(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value pid, int blockSize,
                                         const std::vector<mlir::Value>& inputPtrs,
                                         mlir::Value outputPtr, int axis,
                                         const std::vector<std::vector<LongType>>& inputShapes,
                                         const std::vector<std::vector<LongType>>& inputStrides,
                                         const std::vector<LongType>& outputShape,
                                         const std::vector<LongType>& outputStrides,
                                         int nElements) {
  DSP_DIAG(JIT, "emitConcatSection: axis=%d nElements=%d numInputs=%d blockSize=%d",
           axis, nElements, (int)inputPtrs.size(), blockSize);

  auto fail = [&](const std::string& why) {
    std::string msg = "emitConcatSection: " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  if (inputPtrs.size() != inputShapes.size() || inputStrides.size() != inputShapes.size())
    fail("operand pointer/shape/stride counts differ");

  // Match the declarable concat contract: empty inputs do not participate in
  // either the output extent or the copy. In particular, decoder prefill uses
  // concat(emptyPastKv, currentKv). Emitting a masked load for the empty operand
  // keeps a semantically absent dummy pointer in the compiled kernel argument
  // table and can expose stale/different dummy storage on later executions.
  // Native concat filters these arrays before dispatch, so filter them here too.
  // It also concatenates a rank-0 input as a length-1 vector.
  std::vector<size_t> nonEmptyInputs;
  std::vector<std::vector<LongType>> shapes(inputShapes.size());
  std::vector<std::vector<LongType>> strides(inputShapes.size());
  nonEmptyInputs.reserve(inputShapes.size());
  for (size_t inp = 0; inp < inputShapes.size(); inp++) {
    shapes[inp] = inputShapes[inp];
    strides[inp] = inputStrides[inp];
    if (shapes[inp].empty()) {
      shapes[inp] = {1};
      strides[inp] = {1};
    }
    if (shapeElements(shapes[inp]) != 0) nonEmptyInputs.push_back(inp);
  }
  if (nonEmptyInputs.empty()) {
    if (nElements != 0) fail("every input is empty but the output is not");
    return;
  }

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  // Derive element type from the output pointer
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto elemType = outPtrType.getPointeeType();
  auto elemTensorType = mlir::RankedTensorType::get({blockSize}, elemType);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // Compute output shape from input shapes
  const auto& firstShape = shapes[nonEmptyInputs[0]];
  int ndim = static_cast<int>(firstShape.size());
  // Normalize axis to positive, by the first non-empty input's rank like native
  int normAxis = (axis < 0) ? (ndim + axis) : axis;
  if (normAxis < 0 || normAxis >= ndim)
    fail("axis " + std::to_string(axis) + " outside rank " + std::to_string(ndim));

  // Compute output shape
  std::vector<LongType> outShape64(firstShape);
  for (size_t active = 1; active < nonEmptyInputs.size(); active++) {
    const auto& shape = shapes[nonEmptyInputs[active]];
    if (static_cast<int>(shape.size()) != ndim) fail("inputs differ in rank");
    for (int d = 0; d < ndim; d++) {
      if (d != normAxis && shape[d] != firstShape[d]) fail("inputs differ outside the concat axis");
    }
    outShape64[normAxis] += shape[normAxis];
  }
  if (outputShape != outShape64 || shapeElements(outShape64) != nElements)
    fail("output shape does not match the concatenated inputs (" + std::to_string(shapeElements(outputShape)) +
         " vs " + std::to_string(shapeElements(outShape64)) + " elements)");
  std::vector<int> outShape(outShape64.begin(), outShape64.end());

  // Compute output strides (C-order: stride[d] = product(outShape[d+1..ndim-1]))
  std::vector<int> outStrides(ndim, 1);
  for (int d = ndim - 2; d >= 0; d--) outStrides[d] = outStrides[d + 1] * outShape[d + 1];

  // Unravel out linear index to N-D coordinates
  // coord[d] = (offsets / outStrides[d]) % outShape[d]
  std::vector<mlir::Value> coords(ndim);
  mlir::Value rem = offsets;
  for (int d = 0; d < ndim; d++) {
    if (outStrides[d] > 1) {
      auto strideConst = builder.create<mlir::arith::ConstantIntOp>(loc, outStrides[d], 32);
      auto strideSplat = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, strideConst);
      coords[d] = builder.create<mlir::arith::DivSIOp>(loc, rem, strideSplat);
      rem = builder.create<mlir::arith::RemSIOp>(loc, rem, strideSplat);
    } else {
      // Last dimension: coord = rem
      coords[d] = rem;
    }
    if (d < ndim - 1 && outShape[d] > 0) {
      // Clamp/mod to outShape[d] (for safety, in case blockSize padding elements are out of range)
      auto shapeConst = builder.create<mlir::arith::ConstantIntOp>(loc, outShape[d], 32);
      auto shapeSplat = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, shapeConst);
      coords[d] = builder.create<mlir::arith::RemSIOp>(loc, coords[d], shapeSplat);
    }
  }

  // For each input, compute: is this output element from this input?
  // The concat axis coordinate tells us: cumAxisStart[i] <= coord[normAxis] < cumAxisEnd[i]
  // If yes, compute the input linear index and load from input[i].
  mlir::Value result = splatConstantF32(builder, loc, elemTensorType, 0.0f);

  int cumAxisOffset = 0;
  for (size_t active = 0; active < nonEmptyInputs.size(); active++) {
    const size_t inp = nonEmptyInputs[active];
    const auto& inShape = shapes[inp];
    int inAxisSize = static_cast<int>(inShape[normAxis]);

    // Concat commonly consumes permute/transpose views (for example
    // [B,S,H,D] -> [B,H,S,D] current KV); treating those buffers as
    // contiguous reads the wrong heads.
    auto address = operandAddressStrides(inShape, strides[inp]);
    std::vector<int> inStrides(address.begin(), address.end());

    // Determine if this element belongs to input[inp]:
    // cumAxisOffset <= coord[normAxis] < cumAxisOffset + inAxisSize
    auto startConst = builder.create<mlir::arith::ConstantIntOp>(loc, cumAxisOffset, 32);
    auto endConst = builder.create<mlir::arith::ConstantIntOp>(loc, cumAxisOffset + inAxisSize, 32);
    auto splatStart = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, startConst);
    auto splatEnd = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, endConst);
    auto geStart = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::sge, coords[normAxis], splatStart);
    auto ltEnd = builder.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, coords[normAxis], splatEnd);
    auto inRange = builder.create<mlir::arith::AndIOp>(loc, geStart, ltEnd);
    auto loadMask = builder.create<mlir::arith::AndIOp>(loc, mask, inRange);

    // Compute the local axis coordinate within input[inp]
    // localAxisCoord = coord[normAxis] - cumAxisOffset
    mlir::Value localAxisCoord;
    if (cumAxisOffset == 0) {
      localAxisCoord = coords[normAxis];
    } else {
      auto startSplat = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, startConst);
      localAxisCoord = builder.create<mlir::arith::SubIOp>(loc, coords[normAxis], startSplat);
    }

    // Compute input linear offset: sum over dims of coord[d] * inStrides[d]
    // Use localAxisCoord for normAxis dimension
    mlir::Value inOffset = nullptr;
    for (int d = 0; d < ndim; d++) {
      mlir::Value coordD = (d == normAxis) ? localAxisCoord : coords[d];
      if (inStrides[d] == 0) continue;
      mlir::Value contribution;
      if (inStrides[d] == 1) {
        contribution = coordD;
      } else {
        auto strideConst = builder.create<mlir::arith::ConstantIntOp>(loc, inStrides[d], 32);
        auto strideSplat = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, strideConst);
        contribution = builder.create<mlir::arith::MulIOp>(loc, coordD, strideSplat);
      }
      if (!inOffset) {
        inOffset = contribution;
      } else {
        inOffset = builder.create<mlir::arith::AddIOp>(loc, inOffset, contribution);
      }
    }
    if (!inOffset) {
      auto zero = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
      inOffset = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, zero);
    }

    // Load from input[inp] at inOffset (using loadMask so out-of-range elements load zeros)
    auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtrs[inp].getType());
    auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
    auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtrs[inp]);
    auto inPtrsOp = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, inOffset);
    auto loaded = builder.create<mlir::triton::LoadOp>(loc,
        inPtrsOp.getResult(), loadMask.getResult(), mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

    // Cast to output element type
    mlir::Value castLoaded = castTo(builder, loc, loaded, elemType);

    // Select: if this element belongs to input[inp], use loaded; otherwise keep current result
    result = builder.create<mlir::arith::SelectOp>(loc, inRange, castLoaded, result);

    cumAxisOffset += inAxisSize;
  }

  // Store result through the output's own strides
  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, result, mask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Slice section emitter ──────────────────────────────────────────────────

void TritonIRBuilder::emitSliceSection(mlir::OpBuilder& builder, mlir::Location loc,
                                        mlir::Value pid, int blockSize,
                                        mlir::Value inputPtr, mlir::Value outputPtr,
                                        const std::vector<int>& begins,
                                        const std::vector<int>& ends,
                                        const std::vector<int>& strides,
                                        const std::vector<LongType>& inputShape,
                                        const std::vector<LongType>& inputStrides,
                                        const std::vector<LongType>& outputShape,
                                        const std::vector<LongType>& outputStrides,
                                        int nElements) {
  auto fail = [&](const std::string& why) {
    std::string msg = "emitSliceSection: " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  // ND strided slice: for each output flat index, unravel to output ND coords,
  // compute input ND coords as: in_coord[d] = begin[d] + out_coord[d] * stride[d],
  // then ravel to input flat offset.
  int rank = static_cast<int>(inputShape.size());
  if (static_cast<int>(begins.size()) != rank || static_cast<int>(ends.size()) != rank ||
      static_cast<int>(strides.size()) != rank)
    fail("begin/end/stride ranks differ from input rank " + std::to_string(rank));

  // Output extent per dimension: ceil((end - begin) / stride) for either stride
  // sign; every coordinate the slice reads must lie inside the input.
  std::vector<int> outShape(rank);
  std::vector<LongType> outShape64(rank);
  for (int d = 0; d < rank; d++) {
    const LongType b = begins[d], e = ends[d], s = strides[d];
    if (s == 0) fail("stride of axis " + std::to_string(d) + " is zero");
    const LongType span = e - b;
    const LongType extent = (s > 0) ? (span > 0 ? (span + s - 1) / s : 0) : (span < 0 ? (span + s + 1) / s : 0);
    if (extent > 0) {
      const LongType last = b + (extent - 1) * s;
      if (b < 0 || b >= inputShape[d] || last < 0 || last >= inputShape[d])
        fail("axis " + std::to_string(d) + " reads [" + std::to_string(b) + ", " + std::to_string(last) +
             "] outside extent " + std::to_string(inputShape[d]));
    }
    outShape64[d] = extent;
    outShape[d] = static_cast<int>(extent);
  }
  // strided_slice may add or drop size-1 axes; row-major order is invariant
  // under those, so the output must hold the same extents in the same order.
  std::vector<LongType> sliceExtents, outputExtents;
  for (auto v : outShape64) if (v != 1) sliceExtents.push_back(v);
  for (auto v : outputShape) if (v != 1) outputExtents.push_back(v);
  if (shapeElements(outShape64) != nElements || sliceExtents != outputExtents)
    fail("output shape does not match the slice geometry (" + std::to_string(shapeElements(outShape64)) +
         " vs " + std::to_string(shapeElements(outputShape)) + " elements)");
  if (nElements == 0) return;

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // Compute output strides (row-major)
  std::vector<int> outStrides(rank, 1);
  for (int d = rank - 2; d >= 0; d--)
    outStrides[d] = outStrides[d + 1] * outShape[d + 1];

  // The input's own element strides: a split of a permuted activation reads
  // the parent buffer of the permute view, not a dense copy of it.
  auto inStrides = operandAddressStrides(inputShape, inputStrides);

  // Unravel output flat offset to ND coords, apply begin+stride, ravel to input offset
  mlir::Value srcOffsets = splatConstantI32(builder, loc, i32TensorType, 0);
  mlir::Value remaining = offsets;
  for (int d = 0; d < rank; d++) {
    auto oStrideConst = splatConstantI32(builder, loc, i32TensorType, outStrides[d]);
    auto coord = builder.create<mlir::arith::DivSIOp>(loc, remaining, oStrideConst);
    if (d < rank - 1)
      remaining = builder.create<mlir::arith::RemSIOp>(loc, remaining, oStrideConst);
    // input_coord = begin[d] + coord * stride[d]
    int b = begins[d];
    int s = strides[d];
    mlir::Value inCoord;
    if (s == 1) {
      auto beginSplat = splatConstantI32(builder, loc, i32TensorType, b);
      inCoord = builder.create<mlir::arith::AddIOp>(loc, coord, beginSplat);
    } else {
      auto strideSplat = splatConstantI32(builder, loc, i32TensorType, s);
      auto scaled = builder.create<mlir::arith::MulIOp>(loc, coord, strideSplat);
      auto beginSplat = splatConstantI32(builder, loc, i32TensorType, b);
      inCoord = builder.create<mlir::arith::AddIOp>(loc, scaled, beginSplat);
    }
    auto inStrideSplat = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(inStrides[d]));
    auto contrib = builder.create<mlir::arith::MulIOp>(loc, inCoord, inStrideSplat);
    srcOffsets = builder.create<mlir::arith::AddIOp>(loc, srcOffsets, contrib);
  }

  // Derive pointer types from actual arguments (NOT hardcoded f32)
  auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);

  auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr);
  auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, srcOffsets);
  auto loaded = builder.create<mlir::triton::LoadOp>(loc,
      inPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  // Cast loaded data to output element type if needed. The output index space
  // is row-major, which is invariant under the size-1 axes strided_slice masks
  // add or remove, so the caller's output shape addresses the same elements.
  mlir::Value storeVal = castTo(builder, loc, loaded, outPtrType.getPointeeType());
  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Tile section emitter ───────────────────────────────────────────────────

void TritonIRBuilder::emitTileSection(mlir::OpBuilder& builder, mlir::Location loc,
                                       mlir::Value pid, int blockSize,
                                       mlir::Value inputPtr, mlir::Value outputPtr,
                                       const std::vector<LongType>& inputShape,
                                       const std::vector<LongType>& inputStrides,
                                       const std::vector<int>& repeats,
                                       const std::vector<LongType>& outputShape,
                                       const std::vector<LongType>& outputStrides,
                                       int nElements) {
  // Tile: for each output flat index, unravel to ND output coords,
  // apply modulo per-dimension (coord_d % inputShape[d]) to get input coords,
  // then ravel to input flat offset.
  // outputShape[d] = inputShape[d] * repeats[d]
  int rank = static_cast<int>(inputShape.size());
  bool shapesAgree = static_cast<int>(repeats.size()) == rank && static_cast<int>(outputShape.size()) == rank;
  for (int d = 0; shapesAgree && d < rank; d++)
    shapesAgree = repeats[d] >= 0 && outputShape[d] == inputShape[d] * repeats[d];
  if (!shapesAgree || shapeElements(outputShape) != nElements) {
    std::string msg = "emitTileSection: output shape is not the input shape times the repeats";
    THROW_EXCEPTION(msg.c_str());
  }
  if (nElements == 0) return;

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // Derive pointer types from actual arguments (NOT hardcoded f32)
  auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);

  std::vector<int> outShape(outputShape.begin(), outputShape.end());

  // Compute output strides (row-major)
  std::vector<int> outStrides(rank, 1);
  for (int d = rank - 2; d >= 0; d--)
    outStrides[d] = outStrides[d + 1] * outShape[d + 1];

  // The input's own element strides (a broadcast source is often a view).
  auto inStrides = operandAddressStrides(inputShape, inputStrides);

  // Unravel output flat offset, mod each coord by inputShape[d], ravel to input offset
  mlir::Value srcOffsets = splatConstantI32(builder, loc, i32TensorType, 0);
  mlir::Value remaining = offsets;
  for (int d = 0; d < rank; d++) {
    auto strideConst = splatConstantI32(builder, loc, i32TensorType, outStrides[d]);
    auto coord = builder.create<mlir::arith::DivSIOp>(loc, remaining, strideConst);
    if (d < rank - 1)
      remaining = builder.create<mlir::arith::RemSIOp>(loc, remaining, strideConst);
    // Wrap to input dimension
    auto inDimConst = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(inputShape[d]));
    auto wrappedCoord = builder.create<mlir::arith::RemSIOp>(loc, coord, inDimConst);
    auto inStrideConst = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(inStrides[d]));
    auto contrib = builder.create<mlir::arith::MulIOp>(loc, wrappedCoord, inStrideConst);
    srcOffsets = builder.create<mlir::arith::AddIOp>(loc, srcOffsets, contrib);
  }

  auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr);
  auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, srcOffsets);
  auto loaded = builder.create<mlir::triton::LoadOp>(loc,
      inPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  mlir::Value storeVal = castTo(builder, loc, loaded, outPtrType.getPointeeType());
  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Shape manipulation section emitter ─────────────────────────────────────
// reshape/flatten/expand_dims/squeeze preserve row-major element order, so they
// copy logical index i of the input to logical index i of the output.
// Permute/transpose requires stride recomputation. Both sides are addressed
// through their own strides, so either may be a view.

void TritonIRBuilder::emitShapeManipulationSection(mlir::OpBuilder& builder, mlir::Location loc,
                                                    mlir::Value pid, int blockSize,
                                                    mlir::Value inputPtr, mlir::Value outputPtr,
                                                    const std::string& opName,
                                                    const std::vector<LongType>& inputShape,
                                                    const std::vector<LongType>& inputStrides,
                                                    const std::vector<LongType>& outputShape,
                                                    const std::vector<LongType>& outputStrides,
                                                    const std::vector<int>& permutation,
                                                    int nElements) {
  // Both paths move every input element to exactly one output element.
  if (shapeElements(inputShape) != nElements || shapeElements(outputShape) != nElements) {
    std::string msg = "TritonIRBuilder: " + opName + " moves " + std::to_string(shapeElements(inputShape)) +
                      " elements into " + std::to_string(shapeElements(outputShape)) + ", section has " +
                      std::to_string(nElements);
    THROW_EXCEPTION(msg.c_str());
  }
  if (nElements == 0) return;

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, nElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // Derive pointer types from actual arguments
  auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);

  const std::string opKey = tritonOpKey(opName);

  bool isPermute = (opKey == "permute" || opKey == "transpose");

  if (isPermute && inputShape.size() >= 2) {
    // General ND permute: for each output flat offset, unravel to output coords,
    // apply inverse permutation to get input coords, ravel to input flat offset.
    // output[d0,d1,...] = input[d_perm[0], d_perm[1], ...]
    // For output flat index: unravel with outputShape strides, then
    // srcOffset = sum(coord[perm[i]] * inputStride[i])
    int rank = static_cast<int>(inputShape.size());
    if (static_cast<int>(permutation.size()) != rank || static_cast<int>(outputShape.size()) != rank) {
      std::string msg = "TritonIRBuilder: " + opName + " permutation rank " +
                        std::to_string(permutation.size()) + " / output rank " +
                        std::to_string(outputShape.size()) + " does not match input rank " +
                        std::to_string(rank);
      THROW_EXCEPTION(msg.c_str());
    }
    for (int d = 0; d < rank; d++) {
      const int axis = permutation[d];
      if (axis < 0 || axis >= rank) {
        std::string msg = "TritonIRBuilder: " + opName + " permutation axis " + std::to_string(axis) +
                          " is outside input rank " + std::to_string(rank);
        THROW_EXCEPTION(msg.c_str());
      }
      if (outputShape[d] != inputShape[axis]) {
        std::string msg = "TritonIRBuilder: " + opName + " output axis " + std::to_string(d) + " has extent " +
                          std::to_string(outputShape[d]) + ", permuted input has " +
                          std::to_string(inputShape[axis]);
        THROW_EXCEPTION(msg.c_str());
      }
    }

    // Compute output strides (row-major): stride[i] = product of outputShape[i+1..rank-1]
    std::vector<int> outStrides(rank, 1);
    for (int d = rank - 2; d >= 0; d--)
      outStrides[d] = outStrides[d + 1] * static_cast<int>(outputShape[d + 1]);

    // The input's own element strides: the permute source is often itself a view.
    auto inStrides = operandAddressStrides(inputShape, inputStrides);

    // Unravel output flat offset into ND coords, then compute input flat offset
    // srcOffset = 0
    // for each output dim d: coord_d = (flat / outStride[d]) % outShape[d]
    //   srcOffset += coord_d * inStride[perm[d]]
    mlir::Value srcOffsets = splatConstantI32(builder, loc, i32TensorType, 0);
    mlir::Value remaining = offsets;
    for (int d = 0; d < rank; d++) {
      // coord_d = remaining / outStride[d]
      auto strideConst = splatConstantI32(builder, loc, i32TensorType, outStrides[d]);
      auto coord = builder.create<mlir::arith::DivSIOp>(loc, remaining, strideConst);
      if (d < rank - 1) {
        // remaining = remaining % outStride[d]  (for next dimension)
        remaining = builder.create<mlir::arith::RemSIOp>(loc, remaining, strideConst);
      }
      // coord_d in output corresponds to perm[d] in input
      int inputDim = permutation[d];
      auto inStrideConst = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(inStrides[inputDim]));
      auto contrib = builder.create<mlir::arith::MulIOp>(loc, coord, inStrideConst);
      srcOffsets = builder.create<mlir::arith::AddIOp>(loc, srcOffsets, contrib);
    }

    auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr);
    auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, srcOffsets);
    auto loaded = builder.create<mlir::triton::LoadOp>(loc,
        inPtrs.getResult(), mask.getResult(), mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

    // A permute output that aliases its input as a view carries the permuted
    // strides, so the strided store writes every element back onto itself.
    mlir::Value storeVal = castTo(builder, loc, loaded, outPtrType.getPointeeType());
    auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
    auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
    auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
    builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                           mlir::triton::CacheModifier::NONE,
                                           mlir::triton::EvictionPolicy::NORMAL);
    return;
  }

  // Default: row-major order preserving copy (reshape, flatten, expand_dims,
  // squeeze, and permutes of rank < 2).
  auto inAddr = emitOperandOffset(builder, loc, offsets, inputShape, inputStrides);
  auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr);
  auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, inAddr);
  auto loaded = builder.create<mlir::triton::LoadOp>(loc,
      inPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  mlir::Value storeVal = castTo(builder, loc, loaded, outPtrType.getPointeeType());
  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto splatOutPtr = builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType, splatOutPtr, outAddr);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, storeVal, mask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Per-element matmul compatibility path ──────────────────────────────────
// When cooperative launch is infeasible, compute matmul per-element without tt.dot.

void TritonIRBuilder::emitPerElementMatmul(mlir::OpBuilder& builder, mlir::Location loc,
                                            mlir::Value pid, int blockSize,
                                            mlir::Value aPtr, mlir::Value bPtr, mlir::Value cPtr,
                                            int M, int N, int K,
                                            const NativeSlot* serialSlot,
                                            NDArray* aArray, NDArray* bArray, NDArray* cArray) {
  const bool serial = serialSlot != nullptr && dsp::hasNonLegacyMatmulArithmetic(*serialSlot);
  const bool hasLayout = serialSlot != nullptr && aArray != nullptr && bArray != nullptr && cArray != nullptr;
  bool tx = false, ty = false;
  if (serial) {
    if (!triton_matmul::supports(*serialSlot, aArray, bArray, cArray))
      THROW_EXCEPTION("Triton SERIAL_FMA: unsupported concrete matmul contract");
    // Triton's FuncOp conversion preserves passthrough attributes on kernel
    // entries. Pin IEEE denormal handling for LLVM/NVPTX instead of relying on
    // ambient defaults; math.fma itself carries no reassociation/fastmath flags.
    mlir::Operation* function = builder.getInsertionBlock()->getParentOp();
    while (function && !mlir::isa<mlir::triton::FuncOp>(function)) function = function->getParentOp();
    if (!function) THROW_EXCEPTION("Triton SERIAL_FMA requires a kernel function");
    llvm::SmallVector<mlir::Attribute> attributes;
    if (auto existing = function->getAttrOfType<mlir::ArrayAttr>("passthrough")) {
      for (auto attribute : existing) {
        auto pair = mlir::dyn_cast<mlir::ArrayAttr>(attribute);
        if (pair && !pair.empty()) {
          auto key = mlir::dyn_cast<mlir::StringAttr>(pair[0]);
          if (key && (key.getValue() == "denormal-fp-math" || key.getValue() == "denormal-fp-math-f32")) continue;
        }
        attributes.push_back(attribute);
      }
    }
    for (const char* key : {"denormal-fp-math", "denormal-fp-math-f32"})
      attributes.push_back(builder.getArrayAttr({builder.getStringAttr(key), builder.getStringAttr("ieee,ieee")}));
    function->setAttr("passthrough", builder.getArrayAttr(attributes));
  }
  // Layout belongs to every arithmetic mode, not just SERIAL_FMA. In
  // particular cast outputs may retain F-order from transposed weights.
  if (!serial && hasLayout && !triton_matmul::supportsLayout(*serialSlot, aArray, bArray, cArray))
    THROW_EXCEPTION("Triton matmul: unsupported concrete matmul layout");
  if (!hasLayout) {
    // Without every operand's metadata the K-loop reads dense C-order
    // [M, K] @ [K, N] into [M, N]: nothing it cannot index that way may enter.
    const bool transposed = serialSlot != nullptr &&
        ((serialSlot->args.numIArgs > 0 && serialSlot->args.iArgs[0] != 0) ||
         (serialSlot->args.numIArgs > 1 && serialSlot->args.iArgs[1] != 0) ||
         (serialSlot->args.numIArgs > 2 && serialSlot->args.iArgs[2] != 0));
    if (transposed) THROW_EXCEPTION("Triton matmul: transposed operands need resolved operand layouts");
    const LongType indexLimit = std::numeric_limits<int>::max();
    if (static_cast<LongType>(M) * K > indexLimit || static_cast<LongType>(K) * N > indexLimit ||
        static_cast<LongType>(M) * N > indexLimit)
      THROW_EXCEPTION("Triton matmul: dense operands exceed the int32 index range");
    // Callers verify the operands they could not resolve from cached shape metadata.
    auto denseMatrix = [](NDArray* array, LongType rows, LongType cols) {
      return array == nullptr ||
          (array->rankOf() == 2 && array->sizeAt(0) == rows && array->sizeAt(1) == cols &&
           (rows == 1 || array->stridesOf()[0] == cols) && (cols == 1 || array->stridesOf()[1] == 1));
    };
    if (!denseMatrix(aArray, M, K) || !denseMatrix(bArray, K, N) || !denseMatrix(cArray, M, N))
      THROW_EXCEPTION("Triton matmul: without resolved layouts every operand must be a dense C-order matrix");
    auto shareBuffer = [](NDArray* x, NDArray* y) {
      return x != nullptr && y != nullptr && x->getDataBuffer() == y->getDataBuffer();
    };
    if (shareBuffer(aArray, cArray) || shareBuffer(bArray, cArray))
      THROW_EXCEPTION("Triton matmul: the output shares a buffer with an input");
  }
  if (hasLayout) {
    tx = serialSlot->args.numIArgs > 0 && serialSlot->args.iArgs[0] != 0;
    ty = serialSlot->args.numIArgs > 1 && serialSlot->args.iArgs[1] != 0;
    if (serialSlot->args.numIArgs > 2 && serialSlot->args.iArgs[2]) {
      std::swap(aArray, bArray);
      std::swap(aPtr, bPtr);
      const bool oldTx = tx;
      tx = !ty;
      ty = !oldTx;
    }
    M = static_cast<int>(cArray->sizeAt(-2));
    N = static_cast<int>(cArray->sizeAt(-1));
    K = static_cast<int>(aArray->sizeAt(aArray->rankOf() - (tx ? 2 : 1)));
  }
  auto i32Type = builder.getI32Type();
  // FLOAT accumulation, DOUBLE when an input is DOUBLE as native matmul's dgemm.
  // Integer storage has no exact float accumulator; it stays with native.
  auto pointeeOf = [](mlir::Value ptr) {
    return mlir::cast<mlir::triton::PointerType>(ptr.getType()).getPointeeType();
  };
  if (!mlir::isa<mlir::FloatType>(pointeeOf(aPtr)) || !mlir::isa<mlir::FloatType>(pointeeOf(bPtr)) ||
      !mlir::isa<mlir::FloatType>(pointeeOf(cPtr)))
    THROW_EXCEPTION("Triton matmul: only floating-point storage lowers");
  const bool doubleInput = pointeeOf(aPtr).isF64() || pointeeOf(bPtr).isF64();
  mlir::Type f32Type = doubleInput ? mlir::Type(builder.getF64Type()) : mlir::Type(builder.getF32Type());
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto f32TensorType = mlir::RankedTensorType::get({blockSize}, f32Type);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  auto offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);

  int totalElements = hasLayout ? static_cast<int>(cArray->lengthOf()) : M * N;
  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, totalElements, 32);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nElemConst);
  auto mask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatN);

  // Each element of C[i,j] = sum_k A[i,k] * B[k,j]
  // Decompose offsets into row and column
  auto nConst = builder.create<mlir::arith::ConstantIntOp>(loc, N, 32);
  auto splatNConst = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, nConst);
  auto rowIndices = builder.create<mlir::arith::DivSIOp>(loc, offsets, splatNConst);
  auto colIndices = builder.create<mlir::arith::RemSIOp>(loc, offsets, splatNConst);

  // K-loop: accumulate A[row, k] * B[k, col] for k in [0, K)
  // Match cuBLAS precision: when TF32 is enabled, truncate FP32 inputs to TF32
  // (10-bit mantissa) before multiplication, matching CUBLAS_TF32_TENSOR_OP_MATH.
  // Use simple acc += a*b so NVCC can fuse to FMA, matching cuBLAS reduction.
  bool useTf32 = !serial && !doubleInput && sd::Environment::getInstance().tritonTf32Enabled();
  auto floatConstant = [&](double value) -> mlir::Value {
    auto scalar = builder.create<mlir::arith::ConstantOp>(loc, f32Type, builder.getFloatAttr(f32Type, value));
    return builder.create<mlir::triton::SplatOp>(loc, f32TensorType, scalar);
  };
  auto accInit = floatConstant(0.0);
  auto kStart = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
  auto kEnd = builder.create<mlir::arith::ConstantIntOp>(loc, K, 32);
  auto kStep = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 32);

  auto forOp = builder.create<mlir::scf::ForOp>(
      loc, kStart, kEnd, kStep, mlir::ValueRange{accInit});

  builder.setInsertionPointToStart(forOp.getBody());
  auto kIdx = forOp.getInductionVar();
  auto accIter = forOp.getBody()->getArgument(1);

  // A offset: row * K + k
  auto kConst = builder.create<mlir::arith::ConstantIntOp>(loc, K, 32);
  auto splatKConst = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, kConst);
  auto splatK = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, kIdx);
  mlir::Value aOffset = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::MulIOp>(loc, rowIndices, splatKConst), splatK);

  // B offset: k * N + col
  mlir::Value bOffset = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::MulIOp>(loc, splatK, splatNConst), colIndices);

  if (hasLayout) {
    // Project output coordinates through each input's own strides. Batch axes
    // are not flattened into M; 2D operands are reused across every batch.
    auto intConstant = [&](LongType value) -> mlir::Value {
      return splatConstantI32(builder, loc, i32TensorType, static_cast<int>(value));
    };
    std::vector<mlir::Value> coords(cArray->rankOf());
    mlir::Value remaining = offsets;
    for (int d = cArray->rankOf() - 1; d >= 0; --d) {
      auto size = intConstant(cArray->sizeAt(d));
      coords[d] = builder.create<mlir::arith::RemSIOp>(loc, remaining, size);
      remaining = builder.create<mlir::arith::DivSIOp>(loc, remaining, size);
    }
    auto inputOffset = [&](NDArray* array, bool transpose, bool left) -> mlir::Value {
      const int rank = array->rankOf();
      const int kAxis = rank - (left ? (transpose ? 2 : 1) : (transpose ? 1 : 2));
      const int outAxis = rank - (left ? (transpose ? 1 : 2) : (transpose ? 2 : 1));
      mlir::Value offset = builder.create<mlir::arith::MulIOp>(loc, splatK,
          intConstant(array->stridesOf()[kAxis]));
      auto addAxis = [&](mlir::Value coord, int axis) {
        auto term = builder.create<mlir::arith::MulIOp>(loc, coord, intConstant(array->stridesOf()[axis]));
        offset = builder.create<mlir::arith::AddIOp>(loc, offset, term);
      };
      addAxis(coords[cArray->rankOf() - (left ? 2 : 1)], outAxis);
      const int batchShift = cArray->rankOf() - rank;
      for (int d = 0; d < rank - 2; ++d) {
        if (array->sizeAt(d) != 1) addAxis(coords[d + batchShift], d);
      }
      return offset;
    };
    aOffset = inputOffset(aArray, tx, true);
    bOffset = inputOffset(bArray, ty, false);
  }

  // Derive pointer types from actual arguments (NOT hardcoded f32)
  auto aPtrType = mlir::cast<mlir::triton::PointerType>(aPtr.getType());
  auto bPtrType = mlir::cast<mlir::triton::PointerType>(bPtr.getType());
  auto cPtrType = mlir::cast<mlir::triton::PointerType>(cPtr.getType());
  auto aPtrTensorType = mlir::RankedTensorType::get({blockSize}, aPtrType);
  auto bPtrTensorType = mlir::RankedTensorType::get({blockSize}, bPtrType);
  auto cPtrTensorType = mlir::RankedTensorType::get({blockSize}, cPtrType);

  auto splatAPtr = builder.create<mlir::triton::SplatOp>(loc, aPtrTensorType, aPtr);
  auto aPtrs = builder.create<mlir::triton::AddPtrOp>(loc, aPtrTensorType, splatAPtr, aOffset);
  auto aLoaded = builder.create<mlir::triton::LoadOp>(loc,
      aPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  auto splatBPtr = builder.create<mlir::triton::SplatOp>(loc, bPtrTensorType, bPtr);
  auto bPtrs = builder.create<mlir::triton::AddPtrOp>(loc, bPtrTensorType, splatBPtr, bOffset);
  auto bLoaded = builder.create<mlir::triton::LoadOp>(loc,
      bPtrs.getResult(), mask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  // Promote storage to the selected accumulator (FLOAT, or serial DOUBLE).
  auto aVal = castTo(builder, loc, aLoaded, f32Type);
  auto bVal = castTo(builder, loc, bLoaded, f32Type);

  // When TF32 enabled, truncate mantissa to 10 bits to match cuBLAS TF32 tensor ops.
  // TF32: zero the low 13 mantissa bits of FP32 (AND with 0xFFFFE000).
  // Tensor bitcasts must use the Triton dialect: the TTIR-to-TTGIR and
  // GPU-to-LLVM pipelines legalize tt.bitcast, not tensor arith.bitcast.
  if (useTf32) {
    auto i32TensorTypeLocal = mlir::RankedTensorType::get({blockSize}, i32Type);
    auto tf32Mask = splatConstantI32(builder, loc, i32TensorTypeLocal, static_cast<int>(0xFFFFE000u));
    auto aBits = builder.create<mlir::triton::BitcastOp>(loc, i32TensorTypeLocal, aVal);
    auto aTrunc = builder.create<mlir::arith::AndIOp>(loc, aBits, tf32Mask);
    aVal = builder.create<mlir::triton::BitcastOp>(loc, f32TensorType, aTrunc);
    auto bBits = builder.create<mlir::triton::BitcastOp>(loc, i32TensorTypeLocal, bVal);
    auto bTrunc = builder.create<mlir::arith::AndIOp>(loc, bBits, tf32Mask);
    bVal = builder.create<mlir::triton::BitcastOp>(loc, f32TensorType, bTrunc);
  }

  mlir::Value newAcc;
  if (serial) {
    // No fastmath/reassociation flags: one LLVM FMA per ascending K, including
    // k=0 with +0. NVIDIA lowering uses RN without FTZ (pinned IEEE denormals).
    newAcc = builder.create<mlir::math::FmaOp>(loc, aVal, bVal, accIter);
  } else {
    auto prod = builder.create<mlir::arith::MulFOp>(loc, aVal, bVal);
    newAcc = builder.create<mlir::arith::AddFOp>(loc, accIter, prod);
  }

  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{newAcc});

  // After K-loop: store result (cast f32 accumulator to output type)
  builder.setInsertionPointAfter(forOp);
  mlir::Value finalAcc = forOp.getResult(0);
  auto splatCPtr = builder.create<mlir::triton::SplatOp>(loc, cPtrTensorType, cPtr);
  mlir::Value cOffsets = offsets;
  if (hasLayout) {
    cOffsets = splatConstantI32(builder, loc, i32TensorType, 0);
    mlir::Value remaining = offsets;
    for (int d = cArray->rankOf() - 1; d >= 0; --d) {
      auto size = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(cArray->sizeAt(d)));
      auto coord = builder.create<mlir::arith::RemSIOp>(loc, remaining, size);
      remaining = builder.create<mlir::arith::DivSIOp>(loc, remaining, size);
      auto stride = splatConstantI32(builder, loc, i32TensorType, static_cast<int>(cArray->stridesOf()[d]));
      cOffsets = builder.create<mlir::arith::AddIOp>(loc, cOffsets,
          builder.create<mlir::arith::MulIOp>(loc, coord, stride));
    }
  }
  auto cPtrs = builder.create<mlir::triton::AddPtrOp>(loc, cPtrTensorType, splatCPtr, cOffsets);
  if (!serial && serialSlot != nullptr && serialSlot->args.tArgs != nullptr) {
    // alpha * op(A) op(B) + beta * C as native matmul hands to GEMM: as in
    // reference BLAS the product is not formed when alpha == 0 and C is not
    // read when beta == 0.
    const double alpha = serialSlot->args.numTArgs > 0 ? serialSlot->args.tArgs[0] : 1.0;
    const double beta = serialSlot->args.numTArgs > 1 ? serialSlot->args.tArgs[1] : 0.0;
    if (alpha == 0.0) {
      finalAcc = floatConstant(0.0);
    } else if (alpha != 1.0) {
      finalAcc = builder.create<mlir::arith::MulFOp>(loc, floatConstant(alpha), finalAcc);
    }
    if (beta != 0.0) {
      auto oldC = builder.create<mlir::triton::LoadOp>(loc, cPtrs.getResult(), mask.getResult(),
          mlir::Value(), mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
      auto scaledC = builder.create<mlir::arith::MulFOp>(loc, floatConstant(beta),
          castTo(builder, loc, oldC, f32Type));
      finalAcc = builder.create<mlir::arith::AddFOp>(loc, finalAcc, scaledC);
    }
  }
  if (serial) {
    const double alpha = serialSlot->args.numTArgs > 0 ? serialSlot->args.tArgs[0] : 1.0;
    const double beta = serialSlot->args.numTArgs > 1 ? serialSlot->args.tArgs[1] : 0.0;
    // FMA with -0 expresses the separately rounded product, including signed
    // zero and gradual underflow, just like native matmulMultiply. An explicit
    // following FMA cannot contract this rounding point into its multiplication.
    finalAcc = builder.create<mlir::math::FmaOp>(loc, floatConstant(alpha), finalAcc, floatConstant(-0.0));
    if (beta != 0.0) {
      auto oldC = builder.create<mlir::triton::LoadOp>(loc, cPtrs.getResult(), mask.getResult(),
          mlir::Value(), mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
      finalAcc = builder.create<mlir::math::FmaOp>(loc, floatConstant(beta),
          castTo(builder, loc, oldC, f32Type), finalAcc);
    }
  }
  mlir::Value storeVal = castTo(builder, loc, finalAcc, cPtrType.getPointeeType());
  builder.create<mlir::triton::StoreOp>(loc, cPtrs, storeVal, mask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Matmul section emitter (inline in mega-kernel) ─────────────────────────
// Adapted emitMatmulKernel for use within a sectioned kernel. Uses pid to
// derive 2D tile coordinates instead of GetProgramIdOp.

void TritonIRBuilder::emitMatmulSection(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value pid, const KernelSection& section,
                                         mlir::Value aPtr, mlir::Value bPtr, mlir::Value cPtr) {
  int M = section.matmulM, N = section.matmulN, K = section.matmulK;
  int blockM = section.blockM, blockN = section.blockN, blockK = section.blockK;

  DSP_DIAG(JIT, "emitMatmulSection: M=%d N=%d K=%d block=(%d,%d,%d) epilogues=%d",
           M, N, K, blockM, blockN, blockK, section.matmulEpilogueCount);

  if (M == 0 || N == 0 || K == 0) {
    DSP_DIAG(COMPILE, "TritonIRBuilder::emitMatmulSection: invalid dimensions M=%d N=%d K=%d", M, N, K);
    return;
  }

  // Derive 2D tile indices from 1D pid
  // gridN = ceil(N / blockN)
  auto i32Type = builder.getI32Type();
  int gridN = (N + blockN - 1) / blockN;
  int gridM = (M + blockM - 1) / blockM;

  auto gridNConst = builder.create<mlir::arith::ConstantIntOp>(loc, gridN, 32);
  auto pidM = builder.create<mlir::arith::DivSIOp>(loc, pid, gridNConst);
  auto pidN = builder.create<mlir::arith::RemSIOp>(loc, pid, gridNConst);

  // Guard: only execute if pidM < gridM && pidN < gridN
  auto gridMConst = builder.create<mlir::arith::ConstantIntOp>(loc, gridM, 32);
  auto validM = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, pidM, gridMConst);
  auto validN = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, pidN, gridNConst);
  auto valid = builder.create<mlir::arith::AndIOp>(loc, validM, validN);

  auto ifOp = builder.create<mlir::scf::IfOp>(loc, valid, /*withElse=*/false);
  builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

  // Now emit the matmul body using pidM/pidN as tile coordinates.
  // This is the same logic as emitMatmulKernel but without GetProgramIdOp.
  auto f32Type = builder.getF32Type();
  auto i1Type = builder.getI1Type();

  auto aPtrType = mlir::cast<mlir::triton::PointerType>(aPtr.getType());
  auto bPtrType = mlir::cast<mlir::triton::PointerType>(bPtr.getType());
  auto cPtrType = mlir::cast<mlir::triton::PointerType>(cPtr.getType());
  auto aElemType = aPtrType.getPointeeType();
  auto bElemType = bPtrType.getPointeeType();
  auto cElemType = cPtrType.getPointeeType();

  auto dotPrecision = (mlir::isa<mlir::Float32Type>(aElemType) &&
                       sd::Environment::getInstance().tritonTf32Enabled())
      ? mlir::triton::InputPrecision::TF32
      : mlir::triton::InputPrecision::IEEE;

  auto blockMConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockM, 32);
  auto blockNConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockN, 32);
  auto mOffset = builder.create<mlir::arith::MulIOp>(loc, pidM, blockMConst);
  auto nOffset = builder.create<mlir::arith::MulIOp>(loc, pidN, blockNConst);

  auto i32BmType = mlir::RankedTensorType::get({blockM}, i32Type);
  auto i32BnType = mlir::RankedTensorType::get({blockN}, i32Type);
  auto i32BkType = mlir::RankedTensorType::get({blockK}, i32Type);

  auto rangeM = builder.create<mlir::triton::MakeRangeOp>(loc, i32BmType, 0, blockM);
  auto rangeN = builder.create<mlir::triton::MakeRangeOp>(loc, i32BnType, 0, blockN);
  auto rangeK = builder.create<mlir::triton::MakeRangeOp>(loc, i32BkType, 0, blockK);

  auto splatMOffset = builder.create<mlir::triton::SplatOp>(loc, i32BmType, mOffset);
  auto mIndices = builder.create<mlir::arith::AddIOp>(loc, splatMOffset, rangeM);
  auto splatNOffset = builder.create<mlir::triton::SplatOp>(loc, i32BnType, nOffset);
  auto nIndices = builder.create<mlir::arith::AddIOp>(loc, splatNOffset, rangeN);

  auto accType = mlir::RankedTensorType::get({blockM, blockN}, f32Type);
  auto zeroAttr = builder.getFloatAttr(f32Type, 0.0);
  auto zeroScalar = builder.create<mlir::arith::ConstantOp>(loc, f32Type, zeroAttr);
  auto accInit = builder.create<mlir::triton::SplatOp>(loc, accType, zeroScalar);

  auto kStart = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
  auto kEnd = builder.create<mlir::arith::ConstantIntOp>(loc, K, 32);
  auto kStep = builder.create<mlir::arith::ConstantIntOp>(loc, blockK, 32);

  auto forOp = builder.create<mlir::scf::ForOp>(
      loc, kStart, kEnd, kStep, mlir::ValueRange{accInit});

  builder.setInsertionPointToStart(forOp.getBody());
  auto kIdxI32 = forOp.getInductionVar();
  auto accIter = forOp.getBody()->getArgument(1);

  auto splatKOffset = builder.create<mlir::triton::SplatOp>(loc, i32BkType, kIdxI32);
  auto kIndices = builder.create<mlir::arith::AddIOp>(loc, splatKOffset, rangeK);

  // Load A tile [BM, BK]
  auto kConst = builder.create<mlir::arith::ConstantIntOp>(loc, K, 32);
  auto mExpanded = builder.create<mlir::triton::ExpandDimsOp>(loc, mIndices, 1);
  auto kExpanded = builder.create<mlir::triton::ExpandDimsOp>(loc, kIndices, 0);

  auto i32BmBkType = mlir::RankedTensorType::get({blockM, blockK}, i32Type);
  auto kSplat = builder.create<mlir::triton::SplatOp>(loc, mlir::RankedTensorType::get({blockM, 1}, i32Type), kConst);
  auto mTimesK = builder.create<mlir::arith::MulIOp>(loc, mExpanded, kSplat);
  auto mTimesKBroadcast = builder.create<mlir::triton::BroadcastOp>(loc, i32BmBkType, mTimesK);
  auto kBroadcast = builder.create<mlir::triton::BroadcastOp>(loc, i32BmBkType, kExpanded);
  auto aOffsets = builder.create<mlir::arith::AddIOp>(loc, mTimesKBroadcast, kBroadcast);

  auto aPtrTensorType = mlir::RankedTensorType::get({blockM, blockK},
      mlir::triton::PointerType::get(aElemType, 1));
  auto aSplat = builder.create<mlir::triton::SplatOp>(loc, aPtrTensorType, aPtr);
  auto aPtrs = builder.create<mlir::triton::AddPtrOp>(loc, aPtrTensorType, aSplat, aOffsets);

  auto mConst = builder.create<mlir::arith::ConstantIntOp>(loc, M, 32);
  auto kConst2 = builder.create<mlir::arith::ConstantIntOp>(loc, K, 32);
  auto mConstSplat = builder.create<mlir::triton::SplatOp>(loc, i32BmType, mConst);
  auto kConstSplat = builder.create<mlir::triton::SplatOp>(loc, i32BkType, kConst2);
  auto mMask1D = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt,
      builder.create<mlir::arith::AddIOp>(loc, splatMOffset, rangeM), mConstSplat);
  auto kMask1D = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt,
      kIndices, kConstSplat);
  auto i1BmBkType = mlir::RankedTensorType::get({blockM, blockK}, i1Type);
  auto mMaskExp = builder.create<mlir::triton::ExpandDimsOp>(loc, mMask1D, 1);
  auto kMaskExp = builder.create<mlir::triton::ExpandDimsOp>(loc, kMask1D, 0);
  auto mMask2D = builder.create<mlir::triton::BroadcastOp>(loc, i1BmBkType, mMaskExp);
  auto kMask2D = builder.create<mlir::triton::BroadcastOp>(loc, i1BmBkType, kMaskExp);
  auto aMask = builder.create<mlir::arith::AndIOp>(loc, mMask2D, kMask2D);

  auto aLoaded = builder.create<mlir::triton::LoadOp>(loc,
      aPtrs.getResult(), aMask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  // Load B tile [BK, BN]
  auto nConst = builder.create<mlir::arith::ConstantIntOp>(loc, N, 32);
  auto kExpandedB = builder.create<mlir::triton::ExpandDimsOp>(loc, kIndices, 1);
  auto nExpandedB = builder.create<mlir::triton::ExpandDimsOp>(loc, nIndices, 0);
  auto i32BkBnType = mlir::RankedTensorType::get({blockK, blockN}, i32Type);
  auto nSplat = builder.create<mlir::triton::SplatOp>(loc, mlir::RankedTensorType::get({blockK, 1}, i32Type), nConst);
  auto kTimesN = builder.create<mlir::arith::MulIOp>(loc, kExpandedB, nSplat);
  auto kTimesNBroadcast = builder.create<mlir::triton::BroadcastOp>(loc, i32BkBnType, kTimesN);
  auto nBroadcastB = builder.create<mlir::triton::BroadcastOp>(loc, i32BkBnType, nExpandedB);
  auto bOffsets = builder.create<mlir::arith::AddIOp>(loc, kTimesNBroadcast, nBroadcastB);

  auto bPtrTensorType = mlir::RankedTensorType::get({blockK, blockN},
      mlir::triton::PointerType::get(bElemType, 1));
  auto bSplat = builder.create<mlir::triton::SplatOp>(loc, bPtrTensorType, bPtr);
  auto bPtrs = builder.create<mlir::triton::AddPtrOp>(loc, bPtrTensorType, bSplat, bOffsets);

  auto nConstSplat = builder.create<mlir::triton::SplatOp>(loc, i32BnType, nConst);
  auto nMask1D = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt,
      builder.create<mlir::arith::AddIOp>(loc, splatNOffset, rangeN), nConstSplat);
  auto i1BkBnType = mlir::RankedTensorType::get({blockK, blockN}, i1Type);
  auto kMaskExpB = builder.create<mlir::triton::ExpandDimsOp>(loc, kMask1D, 1);
  auto nMaskExpB = builder.create<mlir::triton::ExpandDimsOp>(loc, nMask1D, 0);
  auto kMask2DB = builder.create<mlir::triton::BroadcastOp>(loc, i1BkBnType, kMaskExpB);
  auto nMask2DB = builder.create<mlir::triton::BroadcastOp>(loc, i1BkBnType, nMaskExpB);
  auto bMask = builder.create<mlir::arith::AndIOp>(loc, kMask2DB, nMask2DB);

  auto bLoaded = builder.create<mlir::triton::LoadOp>(loc,
      bPtrs.getResult(), bMask.getResult(), mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  auto dotResult = builder.create<mlir::triton::DotOp>(
      loc, accType, aLoaded, bLoaded, accIter,
      dotPrecision, 0);

  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{dotResult});

  builder.setInsertionPointAfter(forOp);
  auto finalAcc = forOp.getResult(0);

  // Cast and store C
  mlir::Value storeVal = finalAcc;
  if (cElemType != f32Type) {
    auto cTileType = mlir::RankedTensorType::get({blockM, blockN}, cElemType);
    if (mlir::isa<mlir::FloatType>(cElemType)) {
      storeVal = builder.create<mlir::arith::TruncFOp>(loc, cTileType, finalAcc);
    }
  }

  auto i32BmBnType = mlir::RankedTensorType::get({blockM, blockN}, i32Type);
  auto mExpandedC = builder.create<mlir::triton::ExpandDimsOp>(loc, mIndices, 1);
  auto nExpandedC = builder.create<mlir::triton::ExpandDimsOp>(loc, nIndices, 0);
  auto nSplatC = builder.create<mlir::triton::SplatOp>(loc, mlir::RankedTensorType::get({blockM, 1}, i32Type), nConst);
  auto mTimesNC = builder.create<mlir::arith::MulIOp>(loc, mExpandedC, nSplatC);
  auto mTimesNCBroadcast = builder.create<mlir::triton::BroadcastOp>(loc, i32BmBnType, mTimesNC);
  auto nBroadcastC = builder.create<mlir::triton::BroadcastOp>(loc, i32BmBnType, nExpandedC);
  auto cOffsets = builder.create<mlir::arith::AddIOp>(loc, mTimesNCBroadcast, nBroadcastC);

  auto cPtrTensorType = mlir::RankedTensorType::get({blockM, blockN},
      mlir::triton::PointerType::get(cElemType, 1));
  auto cSplat = builder.create<mlir::triton::SplatOp>(loc, cPtrTensorType, cPtr);
  auto cPtrs = builder.create<mlir::triton::AddPtrOp>(loc, cPtrTensorType, cSplat, cOffsets);

  auto mConstC = builder.create<mlir::arith::ConstantIntOp>(loc, M, 32);
  auto nConstC = builder.create<mlir::arith::ConstantIntOp>(loc, N, 32);
  auto mConstSplatC = builder.create<mlir::triton::SplatOp>(loc, i32BmType, mConstC);
  auto nConstSplatC = builder.create<mlir::triton::SplatOp>(loc, i32BnType, nConstC);
  auto mMask1DC = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, mIndices, mConstSplatC);
  auto nMask1DC = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, nIndices, nConstSplatC);
  auto i1BmBnType = mlir::RankedTensorType::get({blockM, blockN}, i1Type);
  auto mMaskExpC = builder.create<mlir::triton::ExpandDimsOp>(loc, mMask1DC, 1);
  auto nMaskExpC = builder.create<mlir::triton::ExpandDimsOp>(loc, nMask1DC, 0);
  auto mMask2DC = builder.create<mlir::triton::BroadcastOp>(loc, i1BmBnType, mMaskExpC);
  auto nMask2DC = builder.create<mlir::triton::BroadcastOp>(loc, i1BmBnType, nMaskExpC);
  auto cMask = builder.create<mlir::arith::AndIOp>(loc, mMask2DC, nMask2DC);

  builder.create<mlir::triton::StoreOp>(loc, cPtrs, storeVal, cMask,
                                         mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);

  // Move insertion point after the if block
  builder.setInsertionPointAfter(ifOp);
}

// ─── Diagnostics: section breakdown dump ────────────────────────────────────

void TritonIRBuilder::dumpSectionBreakdown(const std::vector<KernelSection>& sections,
                                            int startSlot, int endSlot,
                                            int maxSectionGrid, bool cooperativeLaunch) {
  auto& env = Environment::getInstance();
  const bool dumpEnabled = env.tritonDumpSections() || env.tritonVerbose();
  if (!dumpEnabled) return;

  DSP_DIAG(SEGMENT, "=== Triton Kernel: seg[%d-%d] ===", startSlot, endSlot);
  for (size_t i = 0; i < sections.size(); i++) {
    auto& sec = sections[i];
    const char* typeName = "UNKNOWN";
    switch (sec.type) {
      case KernelSectionType::ELEMENTWISE:        typeName = "ELEMENTWISE"; break;
      case KernelSectionType::MATMUL:             typeName = "MATMUL"; break;
      case KernelSectionType::FUSED_ATTENTION:    typeName = "ATTENTION"; break;
      case KernelSectionType::REDUCTION:          typeName = "REDUCTION"; break;
      case KernelSectionType::NORMALIZATION:      typeName = "NORMALIZATION"; break;
      case KernelSectionType::GATHER:             typeName = "GATHER"; break;
      case KernelSectionType::GATHER_ND:          typeName = "GATHER_ND"; break;
      case KernelSectionType::CONCAT:             typeName = "CONCAT"; break;
      case KernelSectionType::SPLIT:              typeName = "SPLIT"; break;
      case KernelSectionType::SPLIT_V:            typeName = "SPLIT_V"; break;
      case KernelSectionType::STACK:              typeName = "STACK"; break;
      case KernelSectionType::STRIDED_SLICE:      typeName = "STRIDED_SLICE"; break;
      case KernelSectionType::TILE:               typeName = "TILE"; break;
      case KernelSectionType::SCATTER_ND:         typeName = "SCATTER_ND"; break;
      case KernelSectionType::SCATTER_ND_UPDATE:  typeName = "SCATTER_ND_UPDATE"; break;
      case KernelSectionType::SHAPE_MANIPULATION: typeName = "SHAPE_MANIP"; break;
      case KernelSectionType::CONSTANT_GENERATION:typeName = "CONST_GEN"; break;
      case KernelSectionType::CONVOLUTION:        typeName = "CONVOLUTION"; break;
      case KernelSectionType::IDENTITY:           typeName = "IDENTITY"; break;
    }
    if (sec.type == KernelSectionType::MATMUL) {
      DSP_DIAG(SEGMENT, "Section %d: %-15s slots[%d-%d]  %d ops, grid=%d, M=%d N=%d K=%d",
               (int)i, typeName, sec.startSlot, sec.endSlot, sec.numOps, sec.gridRequirement,
               sec.matmulM, sec.matmulN, sec.matmulK);
    } else if (sec.type == KernelSectionType::FUSED_ATTENTION) {
      DSP_DIAG(SEGMENT, "Section %d: %-15s slots[%d-%d]  %d ops, grid=%d, B=%d H=%d seqQ=%d seqKV=%d headDim=%d",
               (int)i, typeName, sec.startSlot, sec.endSlot, sec.numOps, sec.gridRequirement,
               sec.batchSize, sec.numHeads, sec.seqQ, sec.seqK, sec.headDim);
    } else {
      DSP_DIAG(SEGMENT, "Section %d: %-15s slots[%d-%d]  %d ops, grid=%d",
               (int)i, typeName, sec.startSlot, sec.endSlot, sec.numOps, sec.gridRequirement);
    }
  }
  DSP_DIAG(SEGMENT, "Max section grid: %d, Cooperative launch: %s",
           maxSectionGrid, cooperativeLaunch ? "YES" : "NO");
}

// ─── Diagnostics: arg mapping dump ──────────────────────────────────────────

void TritonIRBuilder::dumpArgMapping(const std::vector<TritonKernelArg>& args,
                                      int startSlot, int endSlot,
                                      int eliminatedCount) {
  auto& env = Environment::getInstance();
  const bool dumpEnabled = env.tritonDumpArgs() || env.tritonVerbose();
  if (!dumpEnabled) return;

  DSP_DIAG(SEGMENT, "=== Arg Mapping: seg[%d-%d] ===", startSlot, endSlot);
  for (size_t i = 0; i < args.size(); i++) {
    auto& arg = args[i];
    std::ostringstream shapeStr;
    for (size_t d = 0; d < arg.shape.size(); d++) {
      if (d > 0) shapeStr << ",";
      shapeStr << (long long)arg.shape[d];
    }
    DSP_DIAG(SEGMENT, "Arg %3d: slot %4d %s dtype=%d shape=[%s]",
             (int)i, arg.slotIndex, arg.isOutput ? "OUT" : "IN ", (int)arg.dtype,
             shapeStr.str().c_str());
  }
  DSP_DIAG(SEGMENT, "Eliminated: %d internal intermediates, Total args: %d%s",
           eliminatedCount, (int)args.size(),
           args.size() > 200 ? " (indirect)" : " (direct)");
}

// ─── Section emitter implementations ────────────────────────────────────────

void TritonIRBuilder::emitAttentionSection(mlir::OpBuilder& builder, mlir::Location loc,
                                            mlir::Value pid, const KernelSection& section,
                                            mlir::Value qPtr, mlir::Value kPtr,
                                            mlir::Value vPtr, mlir::Value outPtr) {
  DSP_DIAG(JIT, "emitAttentionSection: batch=%d heads=%d seqQ=%d seqK=%d headDim=%d",
           section.batchSize, section.numHeads, section.seqQ, section.seqK, section.headDim);
  (void)pid;
  // Delegate to the existing emitFusedAttentionKernel, which creates its own
  // GetProgramIdOp. For the sectioned kernel, this is called within an scf.if
  // guard so only blocks in the attention section's pid range execute it.
  // Note: emitFusedAttentionKernel uses its own pid0/pid1 from GetProgramIdOp.
  // In the cooperative kernel, we remap pid to the attention section's range.
  auto attnTile = chooseFusedAttentionTileConfig(
      std::max(1, section.batchSize),
      std::max(1, section.numHeads),
      std::max(1, section.seqQ),
      std::max(1, section.seqK),
      std::max(1, section.headDim));
  int blockM = attnTile.blockM;
  int blockN = attnTile.blockN;
  emitFusedAttentionKernel(builder, loc, qPtr, kPtr, vPtr, outPtr,
                            section.batchSize, section.numHeads,
                            section.numKvHeads > 0 ? section.numKvHeads : section.numHeads,
                            section.seqQ, section.seqK,
                            section.headDim, section.attentionScale,
                            blockM, blockN,
                            section.attnQIsBSHD, section.attnKIsBSHD,
                            section.attnIsCausal,
                            mlir::Value(), std::vector<LongType>(),
                            mlir::Value(), mlir::Value(), 0, 0);
}

void TritonIRBuilder::emitSplitSection(mlir::OpBuilder& builder, mlir::Location loc,
                                        mlir::Value pid, int blockSize,
                                        mlir::Value inputPtr,
                                        const std::vector<mlir::Value>& outputPtrs,
                                        int axis, int numSplits,
                                        const std::vector<LongType>& inputShape,
                                        const std::vector<LongType>& inputStrides,
                                        const std::vector<std::vector<LongType>>& outputShapes,
                                        const std::vector<std::vector<LongType>>& outputStrides,
                                        int nElements) {
  // Split input along `axis` into numSplits equal chunks, as
  // generic/transforms/split.cpp requires (the axis extent divides evenly).
  // Each chunk s gets a slice: begin[axis]=s*chunkAlongAxis, end[axis]=(s+1)*chunkAlongAxis.
  auto fail = [&](const std::string& why) {
    std::string msg = "emitSplitSection: " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  int rank = static_cast<int>(inputShape.size());
  if (numSplits <= 0 || rank == 0) fail("needs a positive split count and an input of rank >= 1");
  if (static_cast<int>(outputPtrs.size()) != numSplits || static_cast<int>(outputShapes.size()) != numSplits ||
      static_cast<int>(outputStrides.size()) != numSplits)
    fail("has " + std::to_string(outputPtrs.size()) + " outputs for " + std::to_string(numSplits) + " splits");
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) fail("axis " + std::to_string(axis) + " outside rank " + std::to_string(rank));
  if (shapeElements(inputShape) != nElements) fail("section length differs from the input length");

  int axisSize = static_cast<int>(inputShape[axis]);
  if (axisSize % numSplits != 0)
    fail("axis extent " + std::to_string(axisSize) + " is not divisible by " + std::to_string(numSplits));
  int chunkAlongAxis = axisSize / numSplits;

  // Compute per-chunk output size
  int chunkTotalElements = 1;
  for (int d = 0; d < rank; d++) {
    chunkTotalElements *= (d == axis) ? chunkAlongAxis : static_cast<int>(inputShape[d]);
  }

  for (int s = 0; s < numSplits; s++) {
    // Build begins/ends: only the axis dimension differs
    std::vector<int> begins(rank, 0);
    std::vector<int> ends;
    for (int d = 0; d < rank; d++) ends.push_back(static_cast<int>(inputShape[d]));
    begins[axis] = s * chunkAlongAxis;
    ends[axis] = (s + 1) * chunkAlongAxis;
    std::vector<int> strides(rank, 1);
    emitSliceSection(builder, loc, pid, blockSize, inputPtr, outputPtrs[s],
                     begins, ends, strides, inputShape, inputStrides,
                     outputShapes[s], outputStrides[s], chunkTotalElements);
  }
}

// ─── RoPE ────────────────────────────────────────────────────────────────────
//
// rope and fused_rope (helpers::fusedRoPE and helpers::fusedRoPECached) rotate
// pairs of elements in the leading rotary part of every head:
//   out1 = x1*cos(theta) - x2*sin(theta)    out2 = x1*sin(theta) + x2*cos(theta)
// The input and output are [B, S, H, D] or [B, S, D]. ropeType 1 pairs
// (2i, 2i+1); every other ropeType pairs (i, i + rotateDims/2). cos/sin come
// either from tables indexed by (batch, sequence, pair) or from
//   theta = (pos + s)*freqScale / freqBase^(2*pair/rotateDims)
// with pos read from a rank-0 input or taken from the positionOffset iArg.

namespace {

bool ropePositionDtypeSupported(DataType dtype) {
  switch (dtype) {
    case DataType::INT8:
    case DataType::INT16:
    case DataType::INT32:
    case DataType::INT64:
    case DataType::UINT8:
    case DataType::UINT16:
    case DataType::UINT32:
    case DataType::UINT64:
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FLOAT32:
    case DataType::DOUBLE:
      return true;
    default:
      return false;
  }
}

}  // namespace

TritonIRBuilder::RoPEEmission TritonIRBuilder::resolveRoPE(
    const NativeSlot& slot, int slotIndex, const std::function<RoPEOperand(int)>& operand) {
  auto describe = [](const std::vector<LongType>& shape) {
    std::string text = "[";
    for (size_t d = 0; d < shape.size(); d++) {
      if (d > 0) text += ",";
      text += std::to_string(shape[d]);
    }
    return text + "]";
  };
  auto reject = [&](const std::string& why) {
    std::string msg = "TritonIRBuilder: " + slot.ident.opName + " at slot " + std::to_string(slotIndex) + " " + why;
    THROW_EXCEPTION(msg.c_str());
  };

  // rope_bp and fused_rope_bp apply the inverse rotation to a gradient; they
  // are not this op.
  const std::string op = tritonOpKey(slot);
  const bool fused = op == "fused_rope";
  if (!fused && op != "rope") reject("is not a forward rope or fused_rope");
  if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1) {
    reject("has " + std::to_string(slot.wiring.numInputs) + " inputs and " +
           std::to_string(slot.wiring.numOutputs) + " outputs");
  }

  RoPEEmission rope;
  rope.input = operand(slot.wiring.inputSourceIndices[0]);
  const RoPEOperand output = operand(slot.wiring.outputSlotIndices[0]);
  if (!rope.input.known || !output.known) reject("has an unresolved input or output");
  const auto& shape = rope.input.shape;
  const int rank = static_cast<int>(shape.size());
  if (rank != 3 && rank != 4) reject("input " + describe(shape) + " is not [B, S, D] or [B, S, H, D]");
  if (output.shape != shape || output.dtype != rope.input.dtype) {
    reject("output " + describe(output.shape) + " " + DataTypeUtils::asString(output.dtype) +
           " does not match input " + describe(shape) + " " + DataTypeUtils::asString(rope.input.dtype));
  }
  const LongType total = shapeElements(shape);
  if (rope.input.empty || total <= 0 || total > static_cast<LongType>(std::numeric_limits<int32_t>::max())) {
    reject("has " + std::to_string(total) + " elements, outside i32 lane addressing");
  }
  rope.batch = static_cast<int>(shape[0]);
  rope.seqLen = static_cast<int>(shape[1]);
  rope.numHeads = rank == 4 ? static_cast<int>(shape[2]) : 1;
  rope.headDim = static_cast<int>(shape[rank - 1]);

  auto iArg = [&](int i, LongType fallback) -> LongType {
    return (slot.args.iArgs != nullptr && i < slot.args.numIArgs) ? slot.args.iArgs[i] : fallback;
  };
  auto tArg = [&](int i, double fallback) -> float {
    return static_cast<float>((slot.args.tArgs != nullptr && i < slot.args.numTArgs) ? slot.args.tArgs[i] : fallback);
  };
  rope.interleaved = static_cast<int>(iArg(0, 0)) == 1;

  if (fused && slot.wiring.numInputs >= 3) {
    // fusedRoPECached rotates the whole head with halfDim = D/2 pairs; an odd
    // head leaves its last element unwritten there.
    rope.cached = true;
    if (rope.input.dtype != DataType::FLOAT32 && rope.input.dtype != DataType::HALF) {
      reject("has a " + DataTypeUtils::asString(rope.input.dtype) + " input; cached tables rotate FLOAT32 or HALF");
    }
    if (rope.headDim % 2 != 0) reject("has an odd head dimension " + std::to_string(rope.headDim));
    rope.rotateDims = rope.headDim;
    const LongType half = rope.headDim / 2;
    auto resolveTable = [&](int inputIndex, const char* name, RoPEOperand& table, LongType (&strides)[3]) {
      table = operand(slot.wiring.inputSourceIndices[inputIndex]);
      if (!table.known || !table.ptr || !table.readable || table.empty) {
        reject(std::string(name) + " table is not a readable kernel input");
      }
      if (table.dtype != DataType::FLOAT32 && table.dtype != DataType::HALF) {
        reject(std::string(name) + " table is " + DataTypeUtils::asString(table.dtype) + ", not FLOAT32 or HALF");
      }
      const auto& tableShape = table.shape;
      const auto physical = table.strides.empty() ? rowMajorStrides(tableShape) : table.strides;
      if (physical.size() != tableShape.size()) reject(std::string(name) + " table strides do not match its rank");
      // The native kernel addresses table[b*st0 + s*st1 + pair*st2] with these
      // strides per table rank.
      std::vector<LongType> required;
      switch (tableShape.size()) {
        case 2:
          strides[0] = 0; strides[1] = physical[0]; strides[2] = physical[1];
          required = {rope.seqLen, half};
          break;
        case 3:
          strides[0] = physical[0]; strides[1] = physical[1]; strides[2] = physical[2];
          required = {rope.batch, rope.seqLen, half};
          break;
        case 4:
          strides[0] = physical[0]; strides[1] = physical[1]; strides[2] = physical[3];
          required = {rope.batch, rope.seqLen, 1, half};
          break;
        default:
          reject(std::string(name) + " table " + describe(tableShape) + " is not rank 2, 3 or 4");
      }
      for (size_t d = 0; d < required.size(); d++) {
        if (tableShape[d] < required[d]) {
          reject(std::string(name) + " table " + describe(tableShape) + " does not cover " + describe(required));
        }
      }
      const LongType span = (rope.batch - 1) * std::abs(strides[0]) + (rope.seqLen - 1) * std::abs(strides[1]) +
                            (half - 1) * std::abs(strides[2]);
      if (span > static_cast<LongType>(std::numeric_limits<int32_t>::max())) {
        reject(std::string(name) + " table spans " + std::to_string(span) + " elements, beyond i32 addressing");
      }
    };
    resolveTable(1, "cos", rope.cos, rope.cosStrides);
    resolveTable(2, "sin", rope.sin, rope.sinStrides);
    if (rope.sin.dtype != rope.cos.dtype) reject("has cos and sin tables of different dtypes");
    return rope;
  }

  if (rope.input.dtype != DataType::FLOAT32 && rope.input.dtype != DataType::HALF &&
      rope.input.dtype != DataType::BFLOAT16) {
    reject("has a " + DataTypeUtils::asString(rope.input.dtype) + " input; RoPE rotates FLOAT32, HALF or BFLOAT16");
  }
  const int requestedDims = static_cast<int>(iArg(2, 0));
  rope.rotateDims = (requestedDims > 0 && requestedDims < rope.headDim) ? requestedDims : rope.headDim;
  // A fully rotated odd head leaves the native kernel's last element unwritten.
  if (rope.rotateDims == rope.headDim && rope.headDim % 2 != 0 && rope.headDim >= 3) {
    reject("fully rotates an odd head dimension " + std::to_string(rope.headDim));
  }
  rope.freqBase = tArg(0, 10000.0);
  rope.freqScale = tArg(1, 1.0);

  // fused_rope reads a rank-0 second input as the position. Any other second
  // input is a cache tensor it ignores in favour of the positionOffset iArg,
  // which is also what rope always uses.
  if (fused && slot.wiring.numInputs == 2) {
    RoPEOperand position = operand(slot.wiring.inputSourceIndices[1]);
    if (!position.known) reject("has an unresolved second input");
    if (position.shape.empty()) {
      if (position.empty || !position.ptr || !position.readable) {
        reject("position is not a readable kernel input");
      }
      if (!ropePositionDtypeSupported(position.dtype)) {
        reject("position is " + DataTypeUtils::asString(position.dtype));
      }
      rope.position = position;
      return rope;
    }
  }
  rope.positionOffset = iArg(1, 0);
  return rope;
}

mlir::Value TritonIRBuilder::emitRoPE(mlir::OpBuilder& builder, mlir::Location loc, const RoPEEmission& rope,
                                      mlir::Value logicalOffsets, mlir::Value laneMask,
                                      mlir::Value inputSSA, bool gatherPartner, int blockSize) {
  auto f32Type = builder.getF32Type();
  auto i64Type = builder.getI64Type();
  auto f32Tensor = mlir::RankedTensorType::get({blockSize}, f32Type);
  auto i32Tensor = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
  auto i64Tensor = mlir::RankedTensorType::get({blockSize}, i64Type);
  auto storageType = getMLIRType(builder, rope.input.dtype);

  auto splatI32 = [&](LongType value) {
    return splatConstantI32(builder, loc, i32Tensor, static_cast<int>(value));
  };
  auto splatF32 = [&](float value) { return splatConstantF32(builder, loc, f32Tensor, value); };
  // The native kernel reads its input from and writes its output to memory of
  // the storage dtype and computes in f32.
  auto roundToStorage = [&](mlir::Value value) -> mlir::Value {
    if (storageType == f32Type) return value;
    return castTo(builder, loc, castTo(builder, loc, value, storageType), f32Type);
  };
  auto loadOperand = [&](const RoPEOperand& operand, mlir::Value elementOffsets,
                         mlir::Value loadMask) -> mlir::Value {
    auto ptrType = mlir::cast<mlir::triton::PointerType>(operand.ptr.getType());
    if (ptrType.getPointeeType() != getMLIRType(builder, operand.dtype)) {
      THROW_EXCEPTION("TritonIRBuilder: RoPE operand argument does not hold the operand's dtype");
    }
    auto ptrTensor = mlir::RankedTensorType::get({blockSize}, ptrType);
    auto base = builder.create<mlir::triton::SplatOp>(loc, ptrTensor, operand.ptr);
    auto ptrs = builder.create<mlir::triton::AddPtrOp>(loc, ptrTensor, base, elementOffsets);
    mlir::Value loaded = builder.create<mlir::triton::LoadOp>(
        loc, ptrs.getResult(), loadMask, mlir::Value(), mlir::triton::CacheModifier::NONE,
        mlir::triton::EvictionPolicy::NORMAL, false);
    return castTo(builder, loc, loaded, f32Type);
  };

  mlir::Value data;
  if (inputSSA) {
    data = castTo(builder, loc, inputSSA, f32Type);
  } else {
    if (!rope.input.readable || !rope.input.ptr) {
      THROW_EXCEPTION("TritonIRBuilder: RoPE input is neither in SSA nor readable");
    }
    data = loadOperand(rope.input,
                       emitOperandOffset(builder, loc, logicalOffsets, rope.input.shape, rope.input.strides),
                       laneMask);
  }
  data = roundToStorage(data);

  const int halfRotate = rope.rotateDims / 2;
  if (halfRotate == 0) return data;

  // Coordinates of every lane's logical row-major index in [B, S, H, D].
  mlir::Value d = builder.create<mlir::arith::RemUIOp>(loc, logicalOffsets, splatI32(rope.headDim));
  mlir::Value row = builder.create<mlir::arith::DivUIOp>(loc, logicalOffsets, splatI32(rope.headDim));
  mlir::Value seqRow = row;
  if (rope.numHeads > 1) seqRow = builder.create<mlir::arith::DivUIOp>(loc, row, splatI32(rope.numHeads));
  mlir::Value s = builder.create<mlir::arith::RemUIOp>(loc, seqRow, splatI32(rope.seqLen));
  mlir::Value b = builder.create<mlir::arith::DivUIOp>(loc, seqRow, splatI32(rope.seqLen));

  mlir::Value inRotary = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, d,
                                                             splatI32(2 * halfRotate));
  mlir::Value active = builder.create<mlir::arith::AndIOp>(loc, inRotary, laneMask);

  // Pair index and the lane offset of each element's partner.
  mlir::Value isSecond;
  mlir::Value pairIdx;
  mlir::Value delta;
  if (rope.interleaved) {
    auto two = splatI32(2);
    pairIdx = builder.create<mlir::arith::DivUIOp>(loc, d, two);
    isSecond = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
                                                   builder.create<mlir::arith::RemUIOp>(loc, d, two), splatI32(1));
    delta = builder.create<mlir::arith::SelectOp>(loc, isSecond, splatI32(-1), splatI32(1));
  } else {
    auto half = splatI32(halfRotate);
    isSecond = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::uge, d, half);
    pairIdx = builder.create<mlir::arith::SelectOp>(loc, isSecond,
                                                    builder.create<mlir::arith::SubIOp>(loc, d, half), d);
    delta = builder.create<mlir::arith::SelectOp>(loc, isSecond, splatI32(-halfRotate), half);
  }
  mlir::Value partnerDelta = builder.create<mlir::arith::SelectOp>(loc, active, delta, splatI32(0));

  mlir::Value partner;
  if (gatherPartner) {
    if (!inputSSA) THROW_EXCEPTION("TritonIRBuilder: RoPE partner gather needs the input in SSA");
    auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32Tensor, 0, blockSize);
    auto partnerLane = builder.create<mlir::arith::AddIOp>(loc, range, partnerDelta);
    partner = builder.create<mlir::triton::GatherOp>(loc, data, partnerLane, static_cast<uint32_t>(0)).getResult();
  } else {
    if (!rope.input.readable || !rope.input.ptr) {
      THROW_EXCEPTION("TritonIRBuilder: RoPE partner load needs a readable input");
    }
    auto partnerLogical = builder.create<mlir::arith::AddIOp>(loc, logicalOffsets, partnerDelta);
    partner = roundToStorage(loadOperand(
        rope.input, emitOperandOffset(builder, loc, partnerLogical, rope.input.shape, rope.input.strides), active));
  }

  mlir::Value cosTheta;
  mlir::Value sinTheta;
  if (rope.cached) {
    auto tableOffsets = [&](const LongType (&strides)[3]) -> mlir::Value {
      mlir::Value offset;
      auto addTerm = [&](mlir::Value coord, LongType extent, LongType stride) {
        if (extent <= 1 || stride == 0) return;
        mlir::Value term = coord;
        if (stride != 1) term = builder.create<mlir::arith::MulIOp>(loc, coord, splatI32(stride));
        offset = offset ? builder.create<mlir::arith::AddIOp>(loc, offset, term).getResult() : term;
      };
      addTerm(pairIdx, halfRotate, strides[2]);
      addTerm(s, rope.seqLen, strides[1]);
      addTerm(b, rope.batch, strides[0]);
      return offset ? offset : splatI32(0);
    };
    cosTheta = loadOperand(rope.cos, tableOffsets(rope.cosStrides), active);
    sinTheta = loadOperand(rope.sin, tableOffsets(rope.sinStrides), active);
  } else {
    mlir::Value base;
    if (rope.position.ptr) {
      // positionPtr[0] converted to LongType, as the native kernel does.
      auto positionPtrType = mlir::cast<mlir::triton::PointerType>(rope.position.ptr.getType());
      if (positionPtrType.getPointeeType() != getMLIRType(builder, rope.position.dtype)) {
        THROW_EXCEPTION("TritonIRBuilder: RoPE position argument does not hold the position's dtype");
      }
      mlir::Value loaded = builder.create<mlir::triton::LoadOp>(
          loc, rope.position.ptr, mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
      switch (rope.position.dtype) {
        case DataType::HALF:
        case DataType::BFLOAT16:
          loaded = castTo(builder, loc, loaded, f32Type);
          [[fallthrough]];
        case DataType::FLOAT32:
        case DataType::DOUBLE:
          base = builder.create<mlir::arith::FPToSIOp>(loc, i64Type, loaded);
          break;
        case DataType::UINT8:
        case DataType::UINT16:
        case DataType::UINT32:
          base = builder.create<mlir::arith::ExtUIOp>(loc, i64Type, loaded);
          break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
          base = builder.create<mlir::arith::ExtSIOp>(loc, i64Type, loaded);
          break;
        default:
          base = loaded;
          break;
      }
    } else {
      base = builder.create<mlir::arith::ConstantIntOp>(loc, rope.positionOffset, 64);
    }
    // pos = position + s in i64, converted once to f32 like static_cast<AccT>(pos).
    auto baseSplat = builder.create<mlir::triton::SplatOp>(loc, i64Tensor, base);
    auto s64 = builder.create<mlir::arith::ExtUIOp>(loc, i64Tensor, s);
    auto pos = builder.create<mlir::arith::AddIOp>(loc, baseSplat, s64);
    mlir::Value posF32 = builder.create<mlir::arith::SIToFPOp>(loc, f32Tensor, pos);

    // theta = (pos * freqScale) / powf(freqBase, (2 * pair) / rotateDims), in
    // the native CUDA kernel's operation order and rounding.
    auto posTimesScale = builder.create<mlir::arith::MulFOp>(loc, posF32, splatF32(rope.freqScale));
    auto pairF32 = builder.create<mlir::arith::SIToFPOp>(loc, f32Tensor, pairIdx);
    auto exponentNumerator = builder.create<mlir::arith::MulFOp>(loc, pairF32, splatF32(2.0f));
    auto exponent = emitNativeCudaDiv(builder, loc, exponentNumerator,
                                      splatF32(static_cast<float>(rope.rotateDims)));
    auto denominator = emitNativeCudaPow(builder, loc, splatF32(rope.freqBase), exponent);
    auto theta = emitNativeCudaDiv(builder, loc, posTimesScale, denominator);
    cosTheta = emitNativeCudaCos(builder, loc, theta);
    sinTheta = emitNativeCudaSin(builder, loc, theta);
  }

  // out1 = x1*cos - x2*sin and out2 = x1*sin + x2*cos, contracted as the
  // native kernel is compiled.
  auto xFirst = builder.create<mlir::arith::SelectOp>(loc, isSecond, partner, data);
  auto xSecond = builder.create<mlir::arith::SelectOp>(loc, isSecond, data, partner);
  auto secondSin = emitNativeCudaMulRn(builder, loc, xSecond, sinTheta);
  auto firstOut = emitNativeCudaFmaRn(builder, loc, xFirst, cosTheta,
                                      builder.create<mlir::arith::NegFOp>(loc, secondSin));
  auto secondCos = emitNativeCudaMulRn(builder, loc, xSecond, cosTheta);
  auto secondOut = emitNativeCudaFmaRn(builder, loc, xFirst, sinTheta, secondCos);
  auto rotated = builder.create<mlir::arith::SelectOp>(loc, isSecond, secondOut, firstOut);
  mlir::Value result = builder.create<mlir::arith::SelectOp>(loc, active, rotated, data);
  return roundToStorage(result);
}

// ─── ScatterNd section emitter ──────────────────────────────────────────────
// The contract of ops/declarable/generic/transforms/scatter_nd{,_update}.cpp:
//   indices [..., K]  each row is one index tuple into the first K output
//                     axes; a rank-1 [K] array is a single tuple
//   updates           indices.shape[:-1] ++ output.shape[K:]
//   scatter_nd        (indices, updates, shape): zeros, updates added
//   scatter_nd_update (input, indices, updates): the input, updates copied,
//                     the last update of a repeated tuple wins
// A tuple outside the output is skipped, as helpers::scatterND does.
//
// Each lane owns one output element and folds in, in update order, every
// update whose tuple names it. No lane writes an element another lane owns,
// so there is no copy phase for a scatter phase to race against.
void TritonIRBuilder::emitScatterNdSection(mlir::OpBuilder& builder, mlir::Location loc,
                                            mlir::Value pid, int blockSize,
                                            mlir::Value dataPtr, mlir::Value indicesPtr,
                                            mlir::Value updatesPtr, mlir::Value outputPtr,
                                            const std::vector<LongType>& dataShape,
                                            const std::vector<LongType>& dataStrides,
                                            const std::vector<LongType>& indicesShape,
                                            const std::vector<LongType>& indicesStrides,
                                            const std::vector<LongType>& updatesShape,
                                            const std::vector<LongType>& updatesStrides,
                                            const std::vector<LongType>& outputShape,
                                            const std::vector<LongType>& outputStrides,
                                            bool accumulate,
                                            int nElements) {
  auto fail = [](const std::string& why) {
    std::string msg = "TritonIRBuilder: scatter_nd section " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  const int outRank = static_cast<int>(outputShape.size());
  const int indRank = static_cast<int>(indicesShape.size());
  if (indRank < 1) fail("needs indices of rank >= 1");
  const LongType indexDepth = indicesShape.back();
  if (indexDepth < 1 || indexDepth > outRank) {
    fail("index depth " + std::to_string(indexDepth) + " does not address output rank " + std::to_string(outRank));
  }
  LongType numUpdates = 1;
  for (int d = 0; d < indRank - 1; d++) numUpdates *= indicesShape[d];
  // Empty indices: native writes zeros (scatter_nd) or a copy of the input
  // (scatter_nd_update). The update loop below then runs zero times and every
  // lane stores its initial value, which is exactly that.
  std::vector<LongType> expectedUpdates(indicesShape.begin(), indicesShape.end() - 1);
  expectedUpdates.insert(expectedUpdates.end(), outputShape.begin() + indexDepth, outputShape.end());
  if (updatesShape != expectedUpdates) fail("updates shape is not indices.shape[:-1] ++ output.shape[K:]");
  LongType outputLength = 1;
  for (LongType extent : outputShape) outputLength *= extent;
  if (outputLength != nElements) fail("output length does not match the section length");
  if (!accumulate && (!dataPtr || dataShape != outputShape)) fail("update needs an input of the output shape");
  LongType sliceSize = 1;
  for (int d = static_cast<int>(indexDepth); d < outRank; d++) sliceSize *= outputShape[d];
  const LongType i32Max = static_cast<LongType>(std::numeric_limits<int32_t>::max());
  if (numUpdates * sliceSize > i32Max || numUpdates * indexDepth > i32Max) {
    fail("operands exceed i32 section addressing");
  }

  auto i32Type = builder.getI32Type();
  auto i64Type = builder.getI64Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto splatI32 = [&](LongType value) -> mlir::Value {
    return splatConstantI32(builder, loc, i32TensorType, static_cast<int>(value));
  };

  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto idxPtrType = mlir::cast<mlir::triton::PointerType>(indicesPtr.getType());
  auto updPtrType = mlir::cast<mlir::triton::PointerType>(updatesPtr.getType());
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto idxPtrTensorType = mlir::RankedTensorType::get({blockSize}, idxPtrType);
  auto updPtrTensorType = mlir::RankedTensorType::get({blockSize}, updPtrType);
  auto outElemType = outPtrType.getPointeeType();
  if (accumulate && outElemType.isInteger(1)) fail("cannot accumulate into a bool output");
  // Low-precision float sums accumulate in f32 and round once at the store.
  mlir::Type carryType = outElemType;
  if (accumulate && mlir::isa<mlir::FloatType>(outElemType) && getFloatBitWidth(outElemType) < 32) {
    carryType = builder.getF32Type();
  }
  auto carryTensorType = mlir::RankedTensorType::get({blockSize}, carryType);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  mlir::Value offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);
  mlir::Value laneMask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatI32(nElements));

  // Output element = (tuple over the first K axes, position in the slice).
  mlir::Value lead = offsets;
  mlir::Value slicePos = splatI32(0);
  if (sliceSize > 1) {
    lead = builder.create<mlir::arith::DivUIOp>(loc, offsets, splatI32(sliceSize));
    slicePos = builder.create<mlir::arith::RemUIOp>(loc, offsets, splatI32(sliceSize));
  }
  // Tuple coordinates are compared as i64, so no index value is truncated
  // into range.
  std::vector<mlir::Value> coords(indexDepth);
  for (int d = static_cast<int>(indexDepth) - 1; d >= 0; d--) {
    auto extent = splatI32(outputShape[d]);
    mlir::Value coord = builder.create<mlir::arith::RemUIOp>(loc, lead, extent);
    coords[d] = castTo(builder, loc, coord, i64Type);
    if (d > 0) lead = builder.create<mlir::arith::DivUIOp>(loc, lead, extent);
  }

  mlir::Value init;
  if (accumulate) {
    auto zero = builder.create<mlir::arith::ConstantOp>(loc, carryType, builder.getZeroAttr(carryType));
    init = builder.create<mlir::triton::SplatOp>(loc, carryTensorType, zero);
  } else {
    auto dataPtrType = mlir::cast<mlir::triton::PointerType>(dataPtr.getType());
    auto dataPtrTensorType = mlir::RankedTensorType::get({blockSize}, dataPtrType);
    auto dataAddr = emitOperandOffset(builder, loc, offsets, dataShape, dataStrides);
    auto dataPtrs = builder.create<mlir::triton::AddPtrOp>(loc, dataPtrTensorType,
        builder.create<mlir::triton::SplatOp>(loc, dataPtrTensorType, dataPtr), dataAddr);
    auto dataLoaded = builder.create<mlir::triton::LoadOp>(loc, dataPtrs.getResult(), laneMask, mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
    init = castTo(builder, loc, dataLoaded, carryType);
  }

  auto splatIdxPtr = builder.create<mlir::triton::SplatOp>(loc, idxPtrTensorType, indicesPtr);
  auto splatUpdPtr = builder.create<mlir::triton::SplatOp>(loc, updPtrTensorType, updatesPtr);
  auto uStart = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
  auto uEnd = builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int>(numUpdates), 32);
  auto uStep = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
  auto forOp = builder.create<mlir::scf::ForOp>(loc, uStart, uEnd, uStep, mlir::ValueRange{init});
  builder.setInsertionPointToStart(forOp.getBody());
  auto splatU = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, forOp.getInductionVar());
  mlir::Value carried = forOp.getBody()->getArgument(1);

  // Does update u's tuple name this lane's element? Every lane reads the
  // same tuple, and a tuple outside the output matches no lane.
  mlir::Value match = laneMask;
  mlir::Value tupleBase = builder.create<mlir::arith::MulIOp>(loc, splatU, splatI32(indexDepth));
  for (int k = 0; k < static_cast<int>(indexDepth); k++) {
    mlir::Value logicalIdx = tupleBase;
    if (k > 0) logicalIdx = builder.create<mlir::arith::AddIOp>(loc, tupleBase, splatI32(k));
    auto idxAddr = emitOperandOffset(builder, loc, logicalIdx, indicesShape, indicesStrides);
    auto idxPtrs = builder.create<mlir::triton::AddPtrOp>(loc, idxPtrTensorType, splatIdxPtr, idxAddr);
    auto idxLoaded = builder.create<mlir::triton::LoadOp>(loc, idxPtrs.getResult(), laneMask, mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
    auto sameCoord = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
        castTo(builder, loc, idxLoaded, i64Type), coords[k]);
    match = builder.create<mlir::arith::AndIOp>(loc, match, sameCoord);
  }

  mlir::Value updLogical = builder.create<mlir::arith::MulIOp>(loc, splatU, splatI32(sliceSize));
  updLogical = builder.create<mlir::arith::AddIOp>(loc, updLogical, slicePos);
  auto updAddr = emitOperandOffset(builder, loc, updLogical, updatesShape, updatesStrides);
  auto updPtrs = builder.create<mlir::triton::AddPtrOp>(loc, updPtrTensorType, splatUpdPtr, updAddr);
  auto updLoaded = builder.create<mlir::triton::LoadOp>(loc, updPtrs.getResult(), match, mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
  mlir::Value update = castTo(builder, loc, updLoaded, carryType);
  if (accumulate) {
    update = mlir::isa<mlir::FloatType>(carryType)
        ? static_cast<mlir::Value>(builder.create<mlir::arith::AddFOp>(loc, carried, update))
        : static_cast<mlir::Value>(builder.create<mlir::arith::AddIOp>(loc, carried, update));
  }
  mlir::Value next = builder.create<mlir::arith::SelectOp>(loc, match, update, carried);
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{next});
  builder.setInsertionPointAfter(forOp);

  auto outAddr = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType,
      builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr), outAddr);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, castTo(builder, loc, forOp.getResult(0), outElemType),
                                         laneMask, mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── Convolution section emitter ─────────────────────────────────────────────
// The contract of ops/declarable/generic/nn/convo/conv2d.cpp, as
// helpers/cuda/convolutions_conv2d.cu evaluates it:
//   input   [bS, iC, iH, iW] (NCHW) or [bS, iH, iW, iC] (NHWC)
//   weights [kH, kW, iC, oC] (wFormat 0), [oC, iC, kH, kW] (1), [oC, kH, kW, iC] (2)
//   bias    oC values, optional
//   output  [bS, oC, oH, oW] (NCHW) or [bS, oH, oW, oC] (NHWC)
//   out[b, oc, oh, ow] = bias[oc] + sum over (ic, kh, kw) of
//       input[b, ic, oh*sH - pH + kh*dH, ow*sW - pW + kw*dW] * weights[kh, kw, ic, oc]
// where a position outside the image contributes zero. The caller resolves
// SAME and causal padding into pH/pW.
//
// Each lane owns one output element, in the output's own row-major order, so
// a reload of the output lines up with the lane that stored it. Every operand
// is addressed through its own strides.
void TritonIRBuilder::emitConvolutionSection(mlir::OpBuilder& builder, mlir::Location loc,
                                              mlir::Value pid, int blockSize,
                                              mlir::Value inputPtr, mlir::Value filterPtr,
                                              mlir::Value biasPtr, mlir::Value outputPtr,
                                              const std::vector<LongType>& inputShape,
                                              const std::vector<LongType>& inputStrides,
                                              const std::vector<LongType>& filterShape,
                                              const std::vector<LongType>& filterStrides,
                                              const std::vector<LongType>& biasShape,
                                              const std::vector<LongType>& biasStrides,
                                              const std::vector<LongType>& outputShape,
                                              const std::vector<LongType>& outputStrides,
                                              bool nchw, int wFormat,
                                              int strideH, int strideW,
                                              int padH, int padW,
                                              int dilationH, int dilationW,
                                              int nElements) {
  DSP_DIAG(JIT, "emitConvolutionSection: inRank=%d filterRank=%d outRank=%d nchw=%d wFormat=%d stride=(%d,%d) "
           "pad=(%d,%d) dilation=(%d,%d) bias=%d nElem=%d",
           (int)inputShape.size(), (int)filterShape.size(), (int)outputShape.size(), nchw ? 1 : 0, wFormat,
           strideH, strideW, padH, padW, dilationH, dilationW, biasPtr ? 1 : 0, nElements);
  auto fail = [](const std::string& why) {
    std::string msg = "TritonIRBuilder: conv2d section " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  if (inputShape.size() != 4 || filterShape.size() != 4 || outputShape.size() != 4) {
    fail("needs 4D input, weights and output");
  }
  if (wFormat < 0 || wFormat > 2) fail("has unknown weights format " + std::to_string(wFormat));
  // Weight axes holding (kh, kw, ic, oc), per wFormat.
  static const int kWeightAxes[3][4] = {{0, 1, 2, 3}, {2, 3, 1, 0}, {1, 2, 3, 0}};
  const int* weightAxes = kWeightAxes[wFormat];
  const int cAxis = nchw ? 1 : 3;
  const int hAxis = nchw ? 2 : 1;
  const int wAxis = nchw ? 3 : 2;
  const LongType kernelH = filterShape[weightAxes[0]];
  const LongType kernelW = filterShape[weightAxes[1]];
  const LongType inChannels = inputShape[cAxis];
  const LongType outChannels = filterShape[weightAxes[3]];
  if (filterShape[weightAxes[2]] != inChannels) fail("weights do not match the input channels");
  if (outputShape[0] != inputShape[0] || outputShape[cAxis] != outChannels) {
    fail("output does not match the batch and the output channels");
  }
  if (shapeElements(outputShape) != nElements) fail("output length does not match the section length");
  if (biasPtr && shapeElements(biasShape) != outChannels) fail("bias does not hold one value per output channel");
  auto inAddress = operandAddressStrides(inputShape, inputStrides);
  auto filterAddress = operandAddressStrides(filterShape, filterStrides);

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto splatI32 = [&](LongType value) -> mlir::Value {
    return splatConstantI32(builder, loc, i32TensorType, static_cast<int>(value));
  };
  auto constI32 = [&](LongType value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int>(value), 32);
  };

  auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto filtPtrType = mlir::cast<mlir::triton::PointerType>(filterPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
  auto filtPtrTensorType = mlir::RankedTensorType::get({blockSize}, filtPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto inElemType = inPtrType.getPointeeType();
  auto inElemTensorType = mlir::RankedTensorType::get({blockSize}, inElemType);
  bool wideSum = inElemType.isF64() || filtPtrType.getPointeeType().isF64() || outPtrType.getPointeeType().isF64();
  if (biasPtr) {
    wideSum = wideSum || mlir::cast<mlir::triton::PointerType>(biasPtr.getType()).getPointeeType().isF64();
  }
  mlir::Type accType = wideSum ? static_cast<mlir::Type>(builder.getF64Type())
                               : static_cast<mlir::Type>(builder.getF32Type());
  auto accTensorType = mlir::RankedTensorType::get({blockSize}, accType);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  mlir::Value offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);
  mlir::Value laneMask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatI32(nElements));

  // Output coordinates of each lane. They wrap, so masked-off lanes address
  // inside every operand.
  std::vector<mlir::Value> outCoord(4);
  mlir::Value rest = offsets;
  for (int d = 3; d >= 0; d--) {
    auto extent = splatI32(outputShape[d]);
    outCoord[d] = builder.create<mlir::arith::RemUIOp>(loc, rest, extent);
    if (d > 0) rest = builder.create<mlir::arith::DivUIOp>(loc, rest, extent);
  }
  mlir::Value oc = outCoord[cAxis];
  mlir::Value hBase = builder.create<mlir::arith::SubIOp>(loc,
      builder.create<mlir::arith::MulIOp>(loc, outCoord[hAxis], splatI32(strideH)), splatI32(padH));
  mlir::Value wBase = builder.create<mlir::arith::SubIOp>(loc,
      builder.create<mlir::arith::MulIOp>(loc, outCoord[wAxis], splatI32(strideW)), splatI32(padW));
  mlir::Value inBatchBase = builder.create<mlir::arith::MulIOp>(loc, outCoord[0], splatI32(inAddress[0]));
  mlir::Value filterOcBase = builder.create<mlir::arith::MulIOp>(loc, oc, splatI32(filterAddress[weightAxes[3]]));

  auto zeroI32 = splatI32(0);
  auto imageH = splatI32(inputShape[hAxis]);
  auto imageW = splatI32(inputShape[wAxis]);
  auto inZero = builder.create<mlir::triton::SplatOp>(loc, inElemTensorType,
      builder.create<mlir::arith::ConstantOp>(loc, inElemType, builder.getZeroAttr(inElemType)));
  auto splatInPtr = builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr);
  auto splatFilterPtr = builder.create<mlir::triton::SplatOp>(loc, filtPtrTensorType, filterPtr);
  auto accInit = builder.create<mlir::triton::SplatOp>(loc, accTensorType,
      builder.create<mlir::arith::ConstantOp>(loc, accType, builder.getZeroAttr(accType)));

  // Sum over ic, then kh, then kw.
  auto loopStart = constI32(0);
  auto loopStep = constI32(1);
  auto icLoop = builder.create<mlir::scf::ForOp>(loc, loopStart, constI32(inChannels), loopStep,
                                                 mlir::ValueRange{accInit});
  builder.setInsertionPointToStart(icLoop.getBody());
  mlir::Value ic = icLoop.getInductionVar();
  mlir::Value inChannelBase = builder.create<mlir::arith::AddIOp>(loc, inBatchBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, ic, constI32(inAddress[cAxis]))));
  mlir::Value filterChannelBase = builder.create<mlir::arith::AddIOp>(loc, filterOcBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, ic, constI32(filterAddress[weightAxes[2]]))));

  auto khLoop = builder.create<mlir::scf::ForOp>(loc, loopStart, constI32(kernelH), loopStep,
                                                 mlir::ValueRange{icLoop.getBody()->getArgument(1)});
  builder.setInsertionPointToStart(khLoop.getBody());
  mlir::Value kh = khLoop.getInductionVar();
  mlir::Value hIn = builder.create<mlir::arith::AddIOp>(loc, hBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kh, constI32(dilationH))));
  mlir::Value rowInside = builder.create<mlir::arith::AndIOp>(loc,
      builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, hIn, zeroI32),
      builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, hIn, imageH));
  mlir::Value inRowBase = builder.create<mlir::arith::AddIOp>(loc, inChannelBase,
      builder.create<mlir::arith::MulIOp>(loc, hIn, splatI32(inAddress[hAxis])));
  mlir::Value filterRowBase = builder.create<mlir::arith::AddIOp>(loc, filterChannelBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kh, constI32(filterAddress[weightAxes[0]]))));

  auto kwLoop = builder.create<mlir::scf::ForOp>(loc, loopStart, constI32(kernelW), loopStep,
                                                 mlir::ValueRange{khLoop.getBody()->getArgument(1)});
  builder.setInsertionPointToStart(kwLoop.getBody());
  mlir::Value kw = kwLoop.getInductionVar();
  mlir::Value carried = kwLoop.getBody()->getArgument(1);
  mlir::Value wIn = builder.create<mlir::arith::AddIOp>(loc, wBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kw, constI32(dilationW))));
  mlir::Value inside = builder.create<mlir::arith::AndIOp>(loc, rowInside,
      builder.create<mlir::arith::AndIOp>(loc,
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, wIn, zeroI32),
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, wIn, imageW)));
  mlir::Value inMask = builder.create<mlir::arith::AndIOp>(loc, inside, laneMask);
  mlir::Value inOffset = builder.create<mlir::arith::AddIOp>(loc, inRowBase,
      builder.create<mlir::arith::MulIOp>(loc, wIn, splatI32(inAddress[wAxis])));
  auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType, splatInPtr, inOffset);
  auto inLoaded = builder.create<mlir::triton::LoadOp>(loc, inPtrs.getResult(), inMask, inZero.getResult(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
  mlir::Value filterOffset = builder.create<mlir::arith::AddIOp>(loc, filterRowBase,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kw, constI32(filterAddress[weightAxes[1]]))));
  auto filterPtrs = builder.create<mlir::triton::AddPtrOp>(loc, filtPtrTensorType, splatFilterPtr, filterOffset);
  auto filterLoaded = builder.create<mlir::triton::LoadOp>(loc, filterPtrs.getResult(), laneMask, mlir::Value(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
  mlir::Value product = builder.create<mlir::arith::MulFOp>(loc,
      castTo(builder, loc, inLoaded, accType), castTo(builder, loc, filterLoaded, accType));
  mlir::Value summed = builder.create<mlir::arith::AddFOp>(loc, carried, product);
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{summed});

  builder.setInsertionPointAfter(kwLoop);
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kwLoop.getResult(0)});
  builder.setInsertionPointAfter(khLoop);
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{khLoop.getResult(0)});
  builder.setInsertionPointAfter(icLoop);
  mlir::Value result = icLoop.getResult(0);

  if (biasPtr) {
    auto biasPtrType = mlir::cast<mlir::triton::PointerType>(biasPtr.getType());
    auto biasPtrTensorType = mlir::RankedTensorType::get({blockSize}, biasPtrType);
    auto biasOffset = emitOperandOffset(builder, loc, oc, biasShape, biasStrides);
    auto biasPtrs = builder.create<mlir::triton::AddPtrOp>(loc, biasPtrTensorType,
        builder.create<mlir::triton::SplatOp>(loc, biasPtrTensorType, biasPtr), biasOffset);
    auto biasLoaded = builder.create<mlir::triton::LoadOp>(loc, biasPtrs.getResult(), laneMask, mlir::Value(),
        mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
    result = builder.create<mlir::arith::AddFOp>(loc, result, castTo(builder, loc, biasLoaded, accType));
  }

  auto outOffset = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType,
      builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr), outOffset);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, castTo(builder, loc, result, outPtrType.getPointeeType()),
                                         laneMask, mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── im2col section emitter ──────────────────────────────────────────────────
// The contract of ops/declarable/generic/nn/convo/im2col.cpp, as
// helpers/cuda/im2col.cu evaluates it:
//   image   [bS, iC, iH, iW]
//   columns [bS, iC, kH, kW, oH, oW]
//   columns[b, c, kr, kc, oh, ow] = image[b, c, kr*dH + oh*sH - pH, kc*dW + ow*sW - pW]
// with the pad value (T_ARG(0), default 0) wherever that position is outside
// the image. The kernel extents are the columns' own dimensions 2 and 3.
void TritonIRBuilder::emitIm2colSection(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value pid, int blockSize,
                                         mlir::Value inputPtr, mlir::Value outputPtr,
                                         const std::vector<LongType>& inputShape,
                                         const std::vector<LongType>& inputStrides,
                                         const std::vector<LongType>& outputShape,
                                         const std::vector<LongType>& outputStrides,
                                         int sH, int sW,
                                         int pH, int pW,
                                         int dH, int dW,
                                         double padValue,
                                         int nElements) {
  auto fail = [](const std::string& why) {
    std::string msg = "TritonIRBuilder: im2col section " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  if (inputShape.size() != 4 || outputShape.size() != 6) fail("needs a 4D image and 6D columns");
  if (outputShape[0] != inputShape[0] || outputShape[1] != inputShape[1]) {
    fail("columns do not match the image batch and channels");
  }
  if (shapeElements(outputShape) != nElements) fail("output length does not match the section length");
  auto inAddress = operandAddressStrides(inputShape, inputStrides);

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto splatI32 = [&](LongType value) -> mlir::Value {
    return splatConstantI32(builder, loc, i32TensorType, static_cast<int>(value));
  };
  auto inPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto inPtrTensorType = mlir::RankedTensorType::get({blockSize}, inPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto inElemType = inPtrType.getPointeeType();
  auto inElemTensorType = mlir::RankedTensorType::get({blockSize}, inElemType);

  mlir::TypedAttr padAttr;
  if (mlir::isa<mlir::FloatType>(inElemType)) {
    padAttr = builder.getFloatAttr(inElemType, padValue);
  } else if (padValue == 0.0) {
    padAttr = mlir::cast<mlir::TypedAttr>(builder.getZeroAttr(inElemType));
  } else {
    fail("has a nonzero pad value for a non-float image");
  }
  auto padSplat = builder.create<mlir::triton::SplatOp>(loc, inElemTensorType,
      builder.create<mlir::arith::ConstantOp>(loc, inElemType, padAttr));

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  mlir::Value offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);
  mlir::Value laneMask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatI32(nElements));

  // (b, c, kr, kc, oh, ow) of each lane; the coordinates wrap.
  std::vector<mlir::Value> coord(6);
  mlir::Value rest = offsets;
  for (int d = 5; d >= 0; d--) {
    auto extent = splatI32(outputShape[d]);
    coord[d] = builder.create<mlir::arith::RemUIOp>(loc, rest, extent);
    if (d > 0) rest = builder.create<mlir::arith::DivUIOp>(loc, rest, extent);
  }
  mlir::Value imRow = builder.create<mlir::arith::SubIOp>(loc,
      builder.create<mlir::arith::AddIOp>(loc,
          builder.create<mlir::arith::MulIOp>(loc, coord[2], splatI32(dH)),
          builder.create<mlir::arith::MulIOp>(loc, coord[4], splatI32(sH))),
      splatI32(pH));
  mlir::Value imCol = builder.create<mlir::arith::SubIOp>(loc,
      builder.create<mlir::arith::AddIOp>(loc,
          builder.create<mlir::arith::MulIOp>(loc, coord[3], splatI32(dW)),
          builder.create<mlir::arith::MulIOp>(loc, coord[5], splatI32(sW))),
      splatI32(pW));
  auto zeroI32 = splatI32(0);
  mlir::Value inside = builder.create<mlir::arith::AndIOp>(loc,
      builder.create<mlir::arith::AndIOp>(loc,
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, imRow, zeroI32),
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, imRow, splatI32(inputShape[2]))),
      builder.create<mlir::arith::AndIOp>(loc,
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, imCol, zeroI32),
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, imCol, splatI32(inputShape[3]))));
  mlir::Value inMask = builder.create<mlir::arith::AndIOp>(loc, inside, laneMask);

  mlir::Value inOffset = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::AddIOp>(loc,
          builder.create<mlir::arith::MulIOp>(loc, coord[0], splatI32(inAddress[0])),
          builder.create<mlir::arith::MulIOp>(loc, coord[1], splatI32(inAddress[1]))),
      builder.create<mlir::arith::AddIOp>(loc,
          builder.create<mlir::arith::MulIOp>(loc, imRow, splatI32(inAddress[2])),
          builder.create<mlir::arith::MulIOp>(loc, imCol, splatI32(inAddress[3]))));
  auto inPtrs = builder.create<mlir::triton::AddPtrOp>(loc, inPtrTensorType,
      builder.create<mlir::triton::SplatOp>(loc, inPtrTensorType, inputPtr), inOffset);
  auto inLoaded = builder.create<mlir::triton::LoadOp>(loc, inPtrs.getResult(), inMask, padSplat.getResult(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);

  auto outOffset = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType,
      builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr), outOffset);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs, castTo(builder, loc, inLoaded, outPtrType.getPointeeType()),
                                         laneMask, mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

// ─── col2im section emitter ──────────────────────────────────────────────────
// The contract of ops/declarable/generic/nn/convo/col2im.cpp (and of
// im2col_bp, which calls the same helper), as helpers/cuda/col2im.cu
// evaluates it:
//   columns [bS, iC, kH, kW, oH, oW]
//   image   [bS, iC, iH, iW]
//   image[b, c, h, w] = sum of columns[b, c, kr, kc, oh, ow] over every
//       (kr, kc, oh, ow) with kr*dH + oh*sH == h + pH and kc*dW + ow*sW == w + pW
// The kernel extents are the columns' own dimensions 2 and 3.
void TritonIRBuilder::emitCol2imSection(mlir::OpBuilder& builder, mlir::Location loc,
                                         mlir::Value pid, int blockSize,
                                         mlir::Value inputPtr, mlir::Value outputPtr,
                                         const std::vector<LongType>& inputShape,
                                         const std::vector<LongType>& inputStrides,
                                         const std::vector<LongType>& outputShape,
                                         const std::vector<LongType>& outputStrides,
                                         int sH, int sW,
                                         int pH, int pW,
                                         int dH, int dW,
                                         int nElements) {
  auto fail = [](const std::string& why) {
    std::string msg = "TritonIRBuilder: col2im section " + why;
    THROW_EXCEPTION(msg.c_str());
  };
  if (inputShape.size() != 6 || outputShape.size() != 4) fail("needs 6D columns and a 4D image");
  if (inputShape[0] != outputShape[0] || inputShape[1] != outputShape[1]) {
    fail("columns do not match the image batch and channels");
  }
  if (sH < 1 || sW < 1 || dH < 1 || dW < 1) fail("needs positive strides and dilations");
  if (shapeElements(outputShape) != nElements) fail("output length does not match the section length");
  auto colAddress = operandAddressStrides(inputShape, inputStrides);

  auto i32Type = builder.getI32Type();
  auto i32TensorType = mlir::RankedTensorType::get({blockSize}, i32Type);
  auto splatI32 = [&](LongType value) -> mlir::Value {
    return splatConstantI32(builder, loc, i32TensorType, static_cast<int>(value));
  };
  auto constI32 = [&](LongType value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int>(value), 32);
  };
  auto colPtrType = mlir::cast<mlir::triton::PointerType>(inputPtr.getType());
  auto outPtrType = mlir::cast<mlir::triton::PointerType>(outputPtr.getType());
  auto colPtrTensorType = mlir::RankedTensorType::get({blockSize}, colPtrType);
  auto outPtrTensorType = mlir::RankedTensorType::get({blockSize}, outPtrType);
  auto colElemType = colPtrType.getPointeeType();
  auto colElemTensorType = mlir::RankedTensorType::get({blockSize}, colElemType);
  if (colElemType.isInteger(1)) fail("cannot sum bool columns");
  // Floats sum in f32 (f64 for f64); integers sum in their own type.
  mlir::Type accType = colElemType;
  if (mlir::isa<mlir::FloatType>(colElemType) && !colElemType.isF64()) accType = builder.getF32Type();
  bool floatSum = mlir::isa<mlir::FloatType>(accType);
  auto accTensorType = mlir::RankedTensorType::get({blockSize}, accType);

  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, 32);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, pid, blockSizeConst);
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32TensorType, 0, blockSize);
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, offsetBase);
  mlir::Value offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, range);
  mlir::Value laneMask = builder.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt, offsets, splatI32(nElements));

  // (b, c, h, w) of each lane; the coordinates wrap.
  std::vector<mlir::Value> coord(4);
  mlir::Value rest = offsets;
  for (int d = 3; d >= 0; d--) {
    auto extent = splatI32(outputShape[d]);
    coord[d] = builder.create<mlir::arith::RemUIOp>(loc, rest, extent);
    if (d > 0) rest = builder.create<mlir::arith::DivUIOp>(loc, rest, extent);
  }
  mlir::Value paddedH = builder.create<mlir::arith::AddIOp>(loc, coord[2], splatI32(pH));
  mlir::Value paddedW = builder.create<mlir::arith::AddIOp>(loc, coord[3], splatI32(pW));
  mlir::Value imageBase = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::MulIOp>(loc, coord[0], splatI32(colAddress[0])),
      builder.create<mlir::arith::MulIOp>(loc, coord[1], splatI32(colAddress[1])));

  auto zeroI32 = splatI32(0);
  auto strideHSplat = splatI32(sH);
  auto strideWSplat = splatI32(sW);
  auto colsH = splatI32(inputShape[4]);
  auto colsW = splatI32(inputShape[5]);
  auto colZero = builder.create<mlir::triton::SplatOp>(loc, colElemTensorType,
      builder.create<mlir::arith::ConstantOp>(loc, colElemType, builder.getZeroAttr(colElemType)));
  auto splatColPtr = builder.create<mlir::triton::SplatOp>(loc, colPtrTensorType, inputPtr);
  auto accInit = builder.create<mlir::triton::SplatOp>(loc, accTensorType,
      builder.create<mlir::arith::ConstantOp>(loc, accType, builder.getZeroAttr(accType)));

  // A kernel row kr reaches output row oh = (h + pH - kr*dH) / sH when that
  // is a whole row index inside the columns.
  auto loopStart = constI32(0);
  auto loopStep = constI32(1);
  auto krLoop = builder.create<mlir::scf::ForOp>(loc, loopStart, constI32(inputShape[2]), loopStep,
                                                 mlir::ValueRange{accInit});
  builder.setInsertionPointToStart(krLoop.getBody());
  mlir::Value kr = krLoop.getInductionVar();
  mlir::Value rowSpan = builder.create<mlir::arith::SubIOp>(loc, paddedH,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kr, constI32(dH))));
  mlir::Value colRow = builder.create<mlir::arith::DivSIOp>(loc, rowSpan, strideHSplat);
  mlir::Value rowHit = builder.create<mlir::arith::AndIOp>(loc,
      builder.create<mlir::arith::AndIOp>(loc,
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, rowSpan, zeroI32),
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
              builder.create<mlir::arith::RemSIOp>(loc, rowSpan, strideHSplat), zeroI32)),
      builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, colRow, colsH));
  mlir::Value rowBase = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::AddIOp>(loc, imageBase,
          builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
              builder.create<mlir::arith::MulIOp>(loc, kr, constI32(colAddress[2])))),
      builder.create<mlir::arith::MulIOp>(loc, colRow, splatI32(colAddress[4])));

  auto kcLoop = builder.create<mlir::scf::ForOp>(loc, loopStart, constI32(inputShape[3]), loopStep,
                                                 mlir::ValueRange{krLoop.getBody()->getArgument(1)});
  builder.setInsertionPointToStart(kcLoop.getBody());
  mlir::Value kc = kcLoop.getInductionVar();
  mlir::Value carried = kcLoop.getBody()->getArgument(1);
  mlir::Value colSpan = builder.create<mlir::arith::SubIOp>(loc, paddedW,
      builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
          builder.create<mlir::arith::MulIOp>(loc, kc, constI32(dW))));
  mlir::Value colCol = builder.create<mlir::arith::DivSIOp>(loc, colSpan, strideWSplat);
  mlir::Value colHit = builder.create<mlir::arith::AndIOp>(loc,
      builder.create<mlir::arith::AndIOp>(loc,
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, colSpan, zeroI32),
          builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq,
              builder.create<mlir::arith::RemSIOp>(loc, colSpan, strideWSplat), zeroI32)),
      builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, colCol, colsW));
  mlir::Value hit = builder.create<mlir::arith::AndIOp>(loc,
      builder.create<mlir::arith::AndIOp>(loc, rowHit, colHit), laneMask);
  mlir::Value colOffset = builder.create<mlir::arith::AddIOp>(loc,
      builder.create<mlir::arith::AddIOp>(loc, rowBase,
          builder.create<mlir::triton::SplatOp>(loc, i32TensorType,
              builder.create<mlir::arith::MulIOp>(loc, kc, constI32(colAddress[3])))),
      builder.create<mlir::arith::MulIOp>(loc, colCol, splatI32(colAddress[5])));
  auto colPtrs = builder.create<mlir::triton::AddPtrOp>(loc, colPtrTensorType, splatColPtr, colOffset);
  auto colLoaded = builder.create<mlir::triton::LoadOp>(loc, colPtrs.getResult(), hit, colZero.getResult(),
      mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, false);
  mlir::Value term = castTo(builder, loc, colLoaded, accType);
  mlir::Value summed = floatSum
      ? static_cast<mlir::Value>(builder.create<mlir::arith::AddFOp>(loc, carried, term))
      : static_cast<mlir::Value>(builder.create<mlir::arith::AddIOp>(loc, carried, term));
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{summed});

  builder.setInsertionPointAfter(kcLoop);
  builder.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{kcLoop.getResult(0)});
  builder.setInsertionPointAfter(krLoop);

  auto outOffset = emitOperandOffset(builder, loc, offsets, outputShape, outputStrides);
  auto outPtrs = builder.create<mlir::triton::AddPtrOp>(loc, outPtrTensorType,
      builder.create<mlir::triton::SplatOp>(loc, outPtrTensorType, outputPtr), outOffset);
  builder.create<mlir::triton::StoreOp>(loc, outPtrs,
                                         castTo(builder, loc, krLoop.getResult(0), outPtrType.getPointeeType()),
                                         laneMask, mlir::triton::CacheModifier::NONE,
                                         mlir::triton::EvictionPolicy::NORMAL);
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
