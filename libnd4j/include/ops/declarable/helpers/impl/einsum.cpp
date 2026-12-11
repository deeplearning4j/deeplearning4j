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

#include <ops/declarable/helpers/einsum.h>
#include <ops/declarable/DeclarableOp.h>

#include <array/ArrayOptions.h>
#include <array/NDArrayFactory.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/ShapeUtils.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// resolveEinsumEquation (the ellipsis decode einsum() below and every lane's
// kernelspec::EinsumContract share) lives in impl/einsum_shape.cpp: it is
// equation-text metadata, so every chip -- Vulkan included -- links it
// without linking this file's native einsum math.

// ==================== Shared intra-operand diagonal extraction ====================
//
// numpy einsum semantics (and therefore native's own contract, einsum_shape.h's
// einsumOutputShape): a label repeated within ONE operand's own subscript names a
// diagonal over the axes carrying that label. This must be resolved BEFORE any
// permute/contract/batch/sum classification, because every downstream classifier
// (einsumSingleInput's sum/permute path, einsumTwoInputs's batch/contract/free
// classification) assumes each label appears at most once per operand subscript --
// std::string::find(label) only ever returns the first occurrence, which silently
// under-sizes any permutation vector built from a subscript with repeats (a
// repeated label would produce a permutation one entry
// shorter than the operand's actual rank).
//
// Returns `operand` itself (unchanged, not owned by the caller any differently than
// before) when `sub` has no repeated label. Otherwise allocates and returns a new,
// owned NDArray holding the diagonal-reduced values, and sets `reducedSub` to the
// distinct labels in first-occurrence order (fixing the reduced array's axis order,
// matching numpy/native's own first-occurrence label bookkeeping). Callers must
// compare the returned pointer against the input operand pointer to know whether to
// free it.
//
// Copies through the
// operand's OWN storage type T, never through a lossy `double` round-trip --
// INT64/UINT64 values beyond 2^53 are exact here, matching the repo's
// accumulator convention (BUILD_SINGLE_SELECTOR dispatch, mirroring
// choose.cpp's processCondition_). `reduced` is always constructed with
// `operand->dataType()` (see call site below), so T is the same type on both
// the read (operand->e<T>) and the write (reduced->p<T>) side.
template <typename T>
static void takeIntraOperandDiagonalTyped_(NDArray* operand, NDArray* reduced,
                                            const std::vector<std::vector<int>>& axisGroups,
                                            const std::vector<LongType>& reducedShape) {
  const int reducedRank = (int)axisGroups.size();
  LongType totalReduced = 1;
  for (int i = 0; i < reducedRank; i++) totalReduced *= reducedShape[i];

  std::vector<LongType> reducedCoords(reducedRank);
  std::vector<LongType> origCoords(operand->rankOf());
  for (LongType flat = 0; flat < totalReduced; flat++) {
    LongType rem = flat;
    for (int i = reducedRank - 1; i >= 0; i--) {
      reducedCoords[i] = rem % reducedShape[i];
      rem /= reducedShape[i];
    }
    for (int g = 0; g < reducedRank; g++)
      for (int origAxis : axisGroups[g]) origCoords[origAxis] = reducedCoords[g];

    T value;
    switch ((int)origCoords.size()) {
      case 1: value = operand->e<T>(origCoords[0]); break;
      case 2: value = operand->e<T>(origCoords[0], origCoords[1]); break;
      case 3: value = operand->e<T>(origCoords[0], origCoords[1], origCoords[2]); break;
      case 4: value = operand->e<T>(origCoords[0], origCoords[1], origCoords[2], origCoords[3]); break;
      default:
        THROW_EXCEPTION("EINSUM: operand rank greater than 4 is not supported for diagonal extraction");
    }

    switch (reducedRank) {
      case 1: reduced->p<T>(reducedCoords[0], value); break;
      case 2: reduced->p<T>(reducedCoords[0], reducedCoords[1], value); break;
      case 3: reduced->p<T>(reducedCoords[0], reducedCoords[1], reducedCoords[2], value); break;
      case 4:
        reduced->p<T>(reducedCoords[0], reducedCoords[1], reducedCoords[2], reducedCoords[3], value);
        break;
      default:
        THROW_EXCEPTION("EINSUM: diagonal extraction producing rank greater than 4 is not supported");
    }
  }
}
BUILD_SINGLE_TEMPLATE(void takeIntraOperandDiagonalTyped_,
                      (NDArray* operand, NDArray* reduced, const std::vector<std::vector<int>>& axisGroups,
                          const std::vector<LongType>& reducedShape),
                      SD_COMMON_TYPES);

static NDArray* takeIntraOperandDiagonal(LaunchContext* context, const std::string& sub, NDArray* operand,
                                          std::string& reducedSub) {
  std::map<char, std::vector<int>> labelPositions;
  for (int i = 0; i < (int)sub.size(); i++) {
    labelPositions[sub[i]].push_back(i);
  }

  bool hasRepeated = false;
  for (auto& kv : labelPositions) {
    if (kv.second.size() > 1) {
      hasRepeated = true;
      break;
    }
  }

  if (!hasRepeated) {
    reducedSub = sub;
    return operand;
  }

  if ((int)sub.size() > 4)
    THROW_EXCEPTION(
        "EINSUM: diagonal extraction over an operand with rank greater than 4 is not supported "
        "(the native NDArray accessor API caps explicit per-axis coordinates at 4)");

  // Distinct labels, first-occurrence order, each paired with every original axis
  // that carries it.
  reducedSub.clear();
  std::vector<std::vector<int>> axisGroups;
  std::set<char> seen;
  for (char c : sub) {
    if (seen.count(c)) continue;
    seen.insert(c);
    reducedSub += c;
    axisGroups.push_back(labelPositions[c]);
  }
  const int reducedRank = (int)axisGroups.size();
  if (reducedRank > 4)
    THROW_EXCEPTION("EINSUM: diagonal extraction producing rank greater than 4 is not supported");

  std::vector<LongType> reducedShape(reducedRank);
  for (int i = 0; i < reducedRank; i++) {
    LongType n = operand->sizeAt(axisGroups[i][0]);
    for (size_t k = 1; k < axisGroups[i].size(); k++) {
      if (operand->sizeAt(axisGroups[i][k]) != n)
        THROW_EXCEPTION("EINSUM: repeated label has inconsistent axis sizes within one operand");
    }
    reducedShape[i] = n;
  }

  auto* reduced = NDArrayFactory::create_('c', reducedShape, operand->dataType(), context);

  // Copy through the
  // OPERAND'S OWN storage type, never through `double` -- a double round-trip
  // silently loses precision for INT64/UINT64 values whose magnitude exceeds
  // 2^53, which is a native correctness bug, not a documentable hazard.
  // `reduced` was constructed with `operand->dataType()` above, so reading
  // and writing through the SAME template parameter T is always exact for
  // every dtype native's own DECLARE_TYPES(einsum) allows (ALL_FLOATS |
  // ALL_INTS).
  BUILD_SINGLE_SELECTOR(operand->dataType(), takeIntraOperandDiagonalTyped_,
                        (operand, reduced, axisGroups, reducedShape), SD_COMMON_TYPES);

  return reduced;
}

// ==================== Single-Input Einsum ====================

static void einsumSingleInput(LaunchContext* context, const std::string& inputSub,
                               const std::string& outputSub, NDArray& input, NDArray& output) {
  // Take any intra-operand diagonal first (numpy einsum semantics), THEN run the
  // existing sum/permute classification on the diagonal-reduced subscript. This
  // subsumes the old "ii->"/"ii->i" special cases as ordinary instances of the
  // general reduce+permute path below: "ii->" reduces the diagonal's one remaining
  // axis away entirely (trace); "ii->i" has the diagonal's axis already equal to the
  // output, so no further reduce/permute is needed.
  std::string reducedSub;
  NDArray* diagInput = takeIntraOperandDiagonal(context, inputSub, &input, reducedSub);
  const bool ownsDiag = (diagInput != &input);

  std::set<char> outputLabels(outputSub.begin(), outputSub.end());
  std::vector<int> sumAxes;
  std::string remainingLabels;
  for (int i = 0; i < (int)reducedSub.size(); i++) {
    if (outputLabels.count(reducedSub[i]) == 0) {
      sumAxes.push_back(i);
    } else {
      remainingLabels += reducedSub[i];
    }
  }

  NDArray* current = diagInput;
  NDArray* reduced = nullptr;

  if (!sumAxes.empty()) {
    std::vector<LongType> sumAxesLong(sumAxes.begin(), sumAxes.end());
    reduced = current->reduceAlongDimension(reduce::Sum, &sumAxesLong, false);
    current = reduced;
  } else {
    remainingLabels = reducedSub;
  }

  if (remainingLabels != outputSub && !outputSub.empty()) {
    std::vector<LongType> permutation;
    for (char c : outputSub) {
      auto pos = remainingLabels.find(c);
      if (pos == std::string::npos)
        THROW_EXCEPTION("EINSUM: output label not found after reduction");
      permutation.push_back((LongType)pos);
    }
    auto permuted = current->permute(permutation, false, false);
    output.assign(permuted);
    delete permuted;
  } else {
    output.assign(current);
  }

  if (reduced != nullptr) delete reduced;
  if (ownsDiag) delete diagInput;
}

// Build a zero-copy broadcast VIEW over the leading
// `numBatchAxes` axes of an already-reshaped, 'c'-order-contiguous operand,
// so a numpy/ONNX ellipsis size-1-vs-N batch dimension is honored via stride
// 0 instead of ever materializing a tiled copy. Only the leading batch axes
// may broadcast here -- free/contract axes are never broadcastable in einsum
// and are required (by the caller) to already equal targetShape exactly.
// Uses the ShapeDescriptor-based NDArray constructor, which (unlike the raw
// shapeInfo-pointer constructor) performs no buffer-size-vs-declared-shape
// validation: a stride-0 broadcast view is intentionally "larger" than its
// physical backing buffer, and both the CPU and CUDA batched-GEMM kernels in
// MmulHelper address every batch element through a stride-aware
// COORDS2INDEX, so a stride-0 axis is read correctly (every batch index maps
// to the same single slice) without any kernel change.
static NDArray* broadcastViewOverLeadingAxes(NDArray* src, int numBatchAxes,
                                              const std::vector<LongType>& targetShape) {
  const int rank = src->rankOf();
  std::vector<LongType> strides(rank);
  LongType running = 1;
  for (int i = rank - 1; i >= 0; --i) {
    strides[i] = running;
    running *= src->sizeAt(i);
  }
  for (int i = 0; i < numBatchAxes; ++i) {
    if (src->sizeAt(i) == 1 && targetShape[i] != 1) {
      strides[i] = 0;
    } else if (src->sizeAt(i) != targetShape[i]) {
      THROW_EXCEPTION("EINSUM: internal broadcast shape mismatch while building batch view");
    }
  }
  ShapeDescriptor descriptor(src->dataType(), 'c', targetShape, strides);
  return new NDArray(src->dataBuffer(), &descriptor, src->getContext(), src->offset());
}

// ==================== Two-Input Einsum ====================

static void einsumTwoInputs(LaunchContext* context, const std::string& subAIn, const std::string& subBIn,
                             const std::string& subOut, NDArray& AIn, NDArray& BIn, NDArray& output) {
  // Take any intra-operand diagonal independently on each operand first (numpy
  // einsum semantics -- see takeIntraOperandDiagonal's doc). Once this runs, subA/subB
  // are guaranteed duplicate-free, so every std::string::find(label) below (batch/
  // contract/free classification, permA/permB construction) is safe again: the
  // without this reduction, a repeated label reaching this
  // first-occurrence-only classification unreduced would corrupt it.
  std::string subA, subB;
  NDArray* diagA = takeIntraOperandDiagonal(context, subAIn, &AIn, subA);
  NDArray* diagB = takeIntraOperandDiagonal(context, subBIn, &BIn, subB);
  const bool ownsDiagA = (diagA != &AIn);
  const bool ownsDiagB = (diagB != &BIn);
  NDArray& A = *diagA;
  NDArray& B = *diagB;

  // Build label-to-size map
  std::map<char, LongType> labelSize;
  for (int i = 0; i < (int)subA.size(); i++) labelSize[subA[i]] = A.sizeAt(i);
  for (int i = 0; i < (int)subB.size(); i++) labelSize[subB[i]] = B.sizeAt(i);

  std::set<char> aSet(subA.begin(), subA.end());
  std::set<char> bSet(subB.begin(), subB.end());
  std::set<char> outSet(subOut.begin(), subOut.end());

  // Classify labels: batch (in A,B,output), contract (in A,B, not output),
  // freeA (in A and output, not B), freeB (in B and output, not A)
  std::vector<char> batchLabels, contractLabels, freeALabels, freeBLabels;
  std::set<char> classified;

  for (char c : subA) {
    if (classified.count(c)) continue;
    classified.insert(c);
    if (bSet.count(c) && outSet.count(c)) batchLabels.push_back(c);
    else if (bSet.count(c) && !outSet.count(c)) contractLabels.push_back(c);
    else if (!bSet.count(c) && outSet.count(c)) freeALabels.push_back(c);
  }
  for (char c : subB) {
    if (classified.count(c)) continue;
    classified.insert(c);
    if (!aSet.count(c) && outSet.count(c)) freeBLabels.push_back(c);
  }

  // A batch label (shared by A, B, and the output --
  // i.e. an ellipsis-broadcast axis) may legitimately have a different
  // physical size on each operand when one side is size-1 (numpy/ONNX
  // broadcasting). `labelSize` above was built by a plain per-operand
  // overwrite, so for a batch label it currently holds whichever operand's
  // size was written last -- not the true broadcast extent. Fix it up here
  // using each operand's own true per-label size (labelSizeA/labelSizeB),
  // which the reshape step below also needs so a size-1 operand gets a
  // stride-0 broadcast view rather than being reshaped into a size it does
  // not physically have. Contract labels (summed, not carried to the output)
  // are never broadcastable in numpy/ONNX einsum and must match exactly.
  std::map<char, LongType> labelSizeA, labelSizeB;
  for (int i = 0; i < (int)subA.size(); i++) labelSizeA[subA[i]] = A.sizeAt(i);
  for (int i = 0; i < (int)subB.size(); i++) labelSizeB[subB[i]] = B.sizeAt(i);
  for (char c : batchLabels) {
    const LongType sizeA = labelSizeA[c];
    const LongType sizeB = labelSizeB[c];
    if (sizeA == sizeB) {
      labelSize[c] = sizeA;
    } else if (sizeA == 1 || sizeB == 1) {
      labelSize[c] = std::max(sizeA, sizeB);
    } else {
      THROW_EXCEPTION((std::string("EINSUM: batch label '") + c + "' has mismatched sizes " +
                        std::to_string(sizeA) + " vs " + std::to_string(sizeB) +
                        " across operands and neither is 1")
                           .c_str());
    }
  }
  for (char c : contractLabels) {
    if (labelSizeA[c] != labelSizeB[c]) {
      THROW_EXCEPTION((std::string("EINSUM: contracted label '") + c + "' must have equal size on both operands (got " +
                        std::to_string(labelSizeA[c]) + " vs " + std::to_string(labelSizeB[c]) + ")")
                           .c_str());
    }
  }

  // Build permutations: A → [batch, freeA, contract], B → [batch, contract, freeB]
  std::vector<LongType> permA, permB;
  for (char c : batchLabels) permA.push_back((LongType)subA.find(c));
  for (char c : freeALabels) permA.push_back((LongType)subA.find(c));
  for (char c : contractLabels) permA.push_back((LongType)subA.find(c));

  for (char c : batchLabels) permB.push_back((LongType)subB.find(c));
  for (char c : contractLabels) permB.push_back((LongType)subB.find(c));
  for (char c : freeBLabels) permB.push_back((LongType)subB.find(c));

  // Apply permutations
  bool identityA = true, identityB = true;
  for (int i = 0; i < (int)permA.size(); i++) if (permA[i] != i) { identityA = false; break; }
  for (int i = 0; i < (int)permB.size(); i++) if (permB[i] != i) { identityB = false; break; }

  NDArray *workA, *workB;
  NDArray *toDeleteA = nullptr, *toDeleteB = nullptr;
  if (identityA) {
    workA = &A;
  } else {
    toDeleteA = A.permute(permA, false, false);
    // dup() already returns an owned, populated NDArray*; take it directly. Wrapping it
    // in `new NDArray(...)` would allocate independent uninitialized storage instead of
    // the contiguous permuted copy.
    workA = toDeleteA->dup('c');
    delete toDeleteA;
    toDeleteA = workA;
  }
  if (identityB) {
    workB = &B;
  } else {
    toDeleteB = B.permute(permB, false, false);
    // Same fix as workA above.
    workB = toDeleteB->dup('c');
    delete toDeleteB;
    toDeleteB = workB;
  }

  // Compute product sizes
  LongType freeAProd = 1, freeBProd = 1, contractProd = 1;
  for (char c : freeALabels) freeAProd *= labelSize[c];
  for (char c : freeBLabels) freeBProd *= labelSize[c];
  for (char c : contractLabels) contractProd *= labelSize[c];

  // Reshape for matmul. Each batch label keeps its OWN axis here instead of
  // being collapsed into one combined product: a size-1-vs-N broadcast on
  // just one of several batch labels cannot be expressed via a single
  // uniform stride on one flattened axis, so collapsing first and trying to
  // broadcast afterward would be wrong whenever more than one batch label is
  // present and only some of them need to broadcast. Each operand is
  // reshaped using its OWN true per-label batch sizes (labelSizeA/
  // labelSizeB) -- never the broadcast target -- so the reshape always
  // matches that operand's real element count; any axis whose own size is 1
  // but the broadcast target is larger is then given a stride-0 view below.
  bool hasBatch = !batchLabels.empty();
  NDArray *reshA, *reshB;
  // A broadcast view borrows its source's DataBuffer (the ShapeDescriptor constructor never
  // takes ownership), so each source stays alive until the matmul reading through it is done.
  NDArray *broadcastSrcA = nullptr, *broadcastSrcB = nullptr;
  std::vector<LongType> shapeA, shapeB;
  if (hasBatch) {
    for (char c : batchLabels) shapeA.push_back(labelSizeA[c]);
    shapeA.push_back(freeAProd);
    shapeA.push_back(contractProd);
    for (char c : batchLabels) shapeB.push_back(labelSizeB[c]);
    shapeB.push_back(contractProd);
    shapeB.push_back(freeBProd);
  } else {
    shapeA = {freeAProd, contractProd};
    shapeB = {contractProd, freeBProd};
  }
  reshA = workA->reshape('c', shapeA);
  reshB = workB->reshape('c', shapeB);

  if (hasBatch) {
    const int numBatchAxes = (int)batchLabels.size();
    bool needsBroadcastA = false, needsBroadcastB = false;
    for (char c : batchLabels) {
      if (labelSizeA[c] != labelSize[c]) needsBroadcastA = true;
      if (labelSizeB[c] != labelSize[c]) needsBroadcastB = true;
    }
    if (needsBroadcastA) {
      std::vector<LongType> targetShapeA;
      for (char c : batchLabels) targetShapeA.push_back(labelSize[c]);
      targetShapeA.push_back(freeAProd);
      targetShapeA.push_back(contractProd);
      broadcastSrcA = reshA;
      reshA = broadcastViewOverLeadingAxes(broadcastSrcA, numBatchAxes, targetShapeA);
    }
    if (needsBroadcastB) {
      std::vector<LongType> targetShapeB;
      for (char c : batchLabels) targetShapeB.push_back(labelSize[c]);
      targetShapeB.push_back(contractProd);
      targetShapeB.push_back(freeBProd);
      broadcastSrcB = reshB;
      reshB = broadcastViewOverLeadingAxes(broadcastSrcB, numBatchAxes, targetShapeB);
    }
  }

  // Matrix multiply (MmulHelper::mmul handles 2D and arbitrary-rank batched
  // dims; a stride-0 broadcast view's reported shape already equals the
  // broadcast extent, so no special-casing is needed here). Allocate mmulResult
  // with output's dtype so narrow-input -> wider-output contractions (e.g.
  // HALF x HALF -> FLOAT32) round once directly into output's dtype rather than
  // double-rounding through the narrow input join type.
  std::vector<LongType> mmulShape;
  if (hasBatch) {
    for (char c : batchLabels) mmulShape.push_back(labelSize[c]);
  }
  mmulShape.push_back(freeAProd);
  mmulShape.push_back(freeBProd);
  auto* mmulResult = new NDArray('c', mmulShape, output.dataType(), context);
  MmulHelper::mmul(reshA, reshB, mmulResult);

  delete reshA;
  delete reshB;
  delete broadcastSrcA;
  delete broadcastSrcB;
  if (toDeleteA) delete toDeleteA;
  if (toDeleteB) delete toDeleteB;

  // Build result label order: [batch, freeA, freeB]
  std::vector<LongType> resultFullShape;
  std::string resultLabels;
  for (char c : batchLabels) { resultFullShape.push_back(labelSize[c]); resultLabels += c; }
  for (char c : freeALabels) { resultFullShape.push_back(labelSize[c]); resultLabels += c; }
  for (char c : freeBLabels) { resultFullShape.push_back(labelSize[c]); resultLabels += c; }

  if (resultFullShape.empty()) {
    // Scalar output (e.g., dot product "i,i->")
    output.p(0, mmulResult->e<double>(0));
  } else {
    auto* reshapedResult = mmulResult->reshape('c', resultFullShape);
    if (resultLabels == subOut) {
      output.assign(reshapedResult);
    } else {
      // Permute to output order
      std::vector<LongType> outPerm;
      for (char c : subOut) {
        outPerm.push_back((LongType)resultLabels.find(c));
      }
      auto* finalResult = reshapedResult->permute(outPerm, false, false);
      output.assign(finalResult);
      delete finalResult;
    }
    delete reshapedResult;
  }

  delete mmulResult;
  if (ownsDiagA) delete diagA;
  if (ownsDiagB) delete diagB;
}

// ==================== Main Entry Point ====================

void einsum(LaunchContext* context, const std::string& equation,
            const std::vector<NDArray*>& inputs, NDArray& output) {
  // This is native's own ground-truth entry point
  // (every lane's shared template is proven bit-exact against this
  // function) -- it must resolve "..." via the real operand ranks through
  // the SAME canonical resolver every lane now uses, never the
  // ellipsis-blind parseEinsumEquation directly.
  std::vector<int> operandRanks;
  operandRanks.reserve(inputs.size());
  for (auto* input : inputs) operandRanks.push_back(input != nullptr ? input->rankOf() : 0);
  auto eq = resolveEinsumEquation(equation, operandRanks);

  if (eq.inputSubs.size() != inputs.size())
    THROW_EXCEPTION("EINSUM: equation input count does not match number of arrays provided");
  if (inputs.empty())
    THROW_EXCEPTION("EINSUM: at least one input required");

  if (inputs.size() == 1) {
    einsumSingleInput(context, eq.inputSubs[0], eq.outputSub, *inputs[0], output);
  } else if (inputs.size() == 2) {
    einsumTwoInputs(context, eq.inputSubs[0], eq.inputSubs[1], eq.outputSub,
                    *inputs[0], *inputs[1], output);
  } else {
    // N-input: pairwise left-to-right reduction
    std::string subA = eq.inputSubs[0];
    std::string subB = eq.inputSubs[1];

    std::set<char> neededLabels;
    for (char c : eq.outputSub) neededLabels.insert(c);
    for (size_t i = 2; i < eq.inputSubs.size(); i++) {
      for (char c : eq.inputSubs[i]) neededLabels.insert(c);
    }

    std::string intermediateSub;
    std::set<char> seen;
    for (char c : subA) {
      if (neededLabels.count(c) && !seen.count(c)) {
        intermediateSub += c;
        seen.insert(c);
      }
    }
    for (char c : subB) {
      if (neededLabels.count(c) && !seen.count(c)) {
        intermediateSub += c;
        seen.insert(c);
      }
    }

    // A label's true size is the numpy/ONNX
    // broadcast (max, size-1-tolerant) extent across every operand that
    // carries it -- not "whichever operand was scanned last," which silently
    // picked the wrong size whenever an ellipsis batch label broadcasts size
    // 1 against N across operands. Both intermediateShape sites below (the
    // first pairwise step and every subsequent one in the N-ary chain) read
    // this same corrected map, since a label's resolved size is invariant
    // for the whole equation.
    std::map<char, LongType> labelSizes;
    for (size_t i = 0; i < eq.inputSubs.size(); i++) {
      for (size_t j = 0; j < eq.inputSubs[i].size(); j++) {
        const char c = eq.inputSubs[i][j];
        const LongType sz = inputs[i]->sizeAt((int)j);
        auto it = labelSizes.find(c);
        if (it == labelSizes.end() || it->second == 1) {
          labelSizes[c] = sz;
        } else if (sz != 1 && it->second != sz) {
          THROW_EXCEPTION((std::string("EINSUM: label '") + c + "' has mismatched dimension sizes " +
                            std::to_string(it->second) + " vs " + std::to_string(sz) +
                            " across operands and neither is 1")
                               .c_str());
        }
      }
    }

    std::vector<LongType> intermediateShape;
    for (char c : intermediateSub) {
      intermediateShape.push_back(labelSizes[c]);
    }

    auto intermediate = NDArrayFactory::create_('c', intermediateShape, inputs[0]->dataType(), context);
    einsumTwoInputs(context, subA, subB, intermediateSub, *inputs[0], *inputs[1], *intermediate);

    for (size_t i = 2; i < inputs.size(); i++) {
      subA = intermediateSub;
      subB = eq.inputSubs[i];

      if (i == inputs.size() - 1) {
        einsumTwoInputs(context, subA, subB, eq.outputSub, *intermediate, *inputs[i], output);
        delete intermediate;
      } else {
        neededLabels.clear();
        for (char c : eq.outputSub) neededLabels.insert(c);
        for (size_t k = i + 1; k < eq.inputSubs.size(); k++) {
          for (char c : eq.inputSubs[k]) neededLabels.insert(c);
        }

        intermediateSub.clear();
        seen.clear();
        for (char c : subA) {
          if (neededLabels.count(c) && !seen.count(c)) {
            intermediateSub += c;
            seen.insert(c);
          }
        }
        for (char c : subB) {
          if (neededLabels.count(c) && !seen.count(c)) {
            intermediateSub += c;
            seen.insert(c);
          }
        }

        intermediateShape.clear();
        for (char c : intermediateSub) {
          intermediateShape.push_back(labelSizes[c]);
        }

        auto newIntermediate = NDArrayFactory::create_('c', intermediateShape, inputs[0]->dataType(), context);
        einsumTwoInputs(context, subA, subB, intermediateSub, *intermediate, *inputs[i], *newIntermediate);
        delete intermediate;
        intermediate = newIntermediate;
      }
    }
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
