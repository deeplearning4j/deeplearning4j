/*******************************************************************************
 * Copyright (c) 2021 Deeplearning4j Contributors
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 *******************************************************************************/
//
// @author AbdelRauf (original CPU impl)
// @author CUDA port
//
#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <math/platformmath.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/ctc.h>
#include <system/op_boilerplate.h>

#include <cmath>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// ============================================================================
// Device-side math: the CTC region's one log-sum-exp (kernelspec/CtcContract.h), shared with the CPU helpers
// ============================================================================

template <typename T>
SD_DEVICE SD_INLINE T d_negative_infinity() {
  return kernelspec::ctcNegativeInfinity<T>();
}

template <typename T>
SD_DEVICE SD_INLINE T d_log_sum_exp(T x1, T x2) {
  return kernelspec::ctcLogSumExp<T>(x1, x2);
}

template <typename T>
SD_DEVICE SD_INLINE T d_log_sum_exp3(T arg1, T arg2, T arg3) {
  return kernelspec::ctcLogSumExp3<T>(arg1, arg2, arg3);
}

// ============================================================================
// Device-side CTC forward pass for a single batch element
// Returns -log(P(labels|logits)), i.e. the CTC loss
// ============================================================================

template <typename Type, typename IndexType>
SD_DEVICE Type ctcForwardDevice(
    Type* alphaPtr,           // workspace [lenT * lenSB], pre-filled with negInf
    const Type* logP,         // logits pointer for this batch: &logits[b, 0, 0]
    LongType incP,            // stride along time dim (logits.stridesOf()[1])
    const IndexType* lbl,     // label pointer for this batch: &labels[b, 0]
    LongType elwiseP,         // stride along class dim (logits.stridesOf()[2])
    LongType elwiseS,         // stride along label dim (labels.stridesOf()[1])
    LongType lenSB,           // 2*lenS + 1
    LongType lenT,            // actual input length for this batch
    int blankIndex) {

  Type negInf = d_negative_infinity<Type>();
  LongType incA = lenSB;  // alpha row stride = lenSB (contiguous workspace)

  // Initialize alpha at t=0
  alphaPtr[0] = logP[blankIndex * elwiseP];
  alphaPtr[1] = logP[lbl[0] * elwiseP];
  // rest already negInf

  Type* alphaPrevPtr = alphaPtr;
  alphaPtr += incA;
  logP += incP;

  LongType startX = lenSB - 2 * lenT;

  for (LongType t = 1; t < lenT; t++) {
    LongType s = startX + 2 * t;
    if (s < 0) s = 0;

    for (; s < lenSB; s++) {
      LongType ind = s / 2;
      IndexType currentInd = (s % 2 == 0) ? (IndexType)blankIndex : lbl[ind * elwiseS];

      Type alphaS = alphaPrevPtr[s];
      Type alphaS_1 = s > 0 ? alphaPrevPtr[s - 1] : negInf;
      Type currentProb = logP[currentInd * elwiseP];

      if (s > 1 && currentInd != (IndexType)blankIndex &&
          currentInd != lbl[(ind - 1) * elwiseS]) {
        Type alphaS_2 = alphaPrevPtr[s - 2];
        alphaPtr[s] = d_log_sum_exp3<Type>(alphaS, alphaS_1, alphaS_2) + currentProb;
      } else {
        alphaPtr[s] = d_log_sum_exp<Type>(alphaS, alphaS_1) + currentProb;
      }
    }

    alphaPrevPtr = alphaPtr;
    logP += incP;
    alphaPtr += incA;
  }

  Type logP0 = alphaPrevPtr[lenSB - 1];
  Type logP1 = alphaPrevPtr[lenSB - 2];
  return -d_log_sum_exp<Type>(logP0, logP1);
}

// ============================================================================
// Device-side CTC backward + gradient for a single batch element
// ============================================================================

template <typename Type, typename IndexType>
SD_DEVICE void ctcBackwardAndGradDevice(
    Type forwardLogLoss,
    Type* alphaPtr,           // alpha workspace [lenT * lenSB]
    Type* bettaPtr,           // beta workspace [lenT * lenSB], pre-filled with negInf
    const Type* logP,         // logits pointer for this batch
    LongType incP,
    Type* gradPtr,            // gradient pointer for this batch [lenT * lenK]
    LongType incG,
    const IndexType* lbl,
    LongType elwiseP,
    LongType elwiseS,
    LongType elwiseG,
    LongType lenS,
    LongType lenT,
    LongType lenK,
    int blankIndex) {

  Type negInf = d_negative_infinity<Type>();
  LongType lenSB = 2 * lenS + 1;
  LongType incA = lenSB;

  const Type* origLogP = logP;
  Type* origAlphaPtr = alphaPtr;
  Type* origBettaPtr = bettaPtr;

  // Move to last frame
  bettaPtr += (lenT - 1) * incA;
  logP += (lenT - 1) * incP;

  // Initialize beta at t=lenT-1
  bettaPtr[lenSB - 1] = logP[blankIndex * elwiseP];
  IndexType lblIndex = lbl[(lenS - 1) * elwiseS];
  bettaPtr[lenSB - 2] = logP[lblIndex * elwiseP];

  Type* bettaPrevPtr = bettaPtr;
  bettaPtr -= incA;
  logP -= incP;

  // Backward pass
  for (LongType t = lenT - 2; t >= 0; t--) {
    LongType end = 2 * t + 2;
    if (end > lenSB - 1) end = lenSB - 1;

    for (LongType s = end; s >= 0; s--) {
      LongType ind = s / 2;
      IndexType currentInd = (s % 2 == 0) ? (IndexType)blankIndex : lbl[ind * elwiseS];

      Type bettaS = bettaPrevPtr[s];
      Type bettaS_1 = s < lenSB - 1 ? bettaPrevPtr[s + 1] : negInf;
      Type currentProb = logP[currentInd * elwiseP];

      if (s < lenSB - 2 && currentInd != (IndexType)blankIndex &&
          currentInd != lbl[(ind + 1) * elwiseS]) {
        Type bettaS_2 = bettaPrevPtr[s + 2];
        bettaPtr[s] = d_log_sum_exp3<Type>(bettaS, bettaS_1, bettaS_2) + currentProb;
      } else {
        bettaPtr[s] = d_log_sum_exp<Type>(bettaS, bettaS_1) + currentProb;
      }
    }

    bettaPrevPtr = bettaPtr;
    bettaPtr -= incA;
    logP -= incP;
  }

  // Compute gradients: alpha*beta combination
  bettaPtr = origBettaPtr;
  logP = origLogP;
  alphaPtr = origAlphaPtr;

  for (LongType t = 0; t < lenT; t++) {
    // Accumulate alpha*beta for each label index
    for (LongType s = 0; s < lenSB; s++) {
      LongType ind = s / 2;
      IndexType currentInd = (s % 2 == 0) ? (IndexType)blankIndex : lbl[ind * elwiseS];
      Type alphaBettaS = alphaPtr[s] + bettaPtr[s];

      Type& currentGrad = gradPtr[currentInd * elwiseG];
      if (currentGrad == negInf) {
        currentGrad = alphaBettaS;
      } else {
        currentGrad = d_log_sum_exp<Type>(currentGrad, alphaBettaS);
      }
    }

    // Finalize gradient for this time step: sd_exp, as the CPU helper's finalize (helpers/cpu/ctcLoss.cpp) and the
    // central lattice program (CtcLatticeTemplates.h clampedExp) -- the exponent clamped to [-88, 88] and a HALF
    // result capped at 65504, never +infinity. The unclamped p_exp this called overflowed a HALF gradient from an
    // exponent of 11.09, a regime the CPU helper never produced.
    for (LongType k = 0; k < lenK; k++) {
      Type currentProb = logP[k * elwiseP];
      Type& currentGrad = gradPtr[k * elwiseG];
      Type p2 = math::sd_exp<Type, Type>(currentGrad + forwardLogLoss - currentProb);
      currentGrad = math::sd_exp<Type, Type>(currentProb) - p2;
    }

    gradPtr += incG;
    bettaPtr += incA;
    alphaPtr += incA;
    logP += incP;
  }
}

// ============================================================================
// One batch element (one thread): effective lengths, forward, backward + gradient
// ============================================================================

template <typename Type, typename IndexType>
SD_DEVICE void ctcLossSample(
    LongType batchIndex,
    const Type* logP,            // logits [batch, maxT, K]
    const IndexType* lblPtr,     // labels [batch, maxS]
    const IndexType* lenTPtr,    // input lengths [batch]
    const IndexType* lenSPtr,    // label lengths [batch]
    Type* logLossPtr,            // output losses [batch] (can be null)
    Type* gradPtr,               // output gradients [batch, maxT, K] (can be null)
    Type* workspace,             // alpha/beta workspace
    LongType batchP,             // logits batch stride
    LongType incP,               // logits time stride
    LongType elwiseP,            // logits class stride
    LongType batchLbl,           // labels batch stride
    LongType elwiseS,            // labels element stride
    LongType elwiseT,            // inputLengths element stride
    LongType elwiseSLen,         // labelLengths element stride
    LongType elwiseLL,           // logLoss element stride
    LongType batchG,             // gradient batch stride
    LongType incG,               // gradient time stride
    LongType elwiseG,            // gradient class stride
    LongType maxLenT,
    LongType maxLenS,
    LongType lenK,
    int blankIndex,
    bool hasLoss,
    bool hasGrad,
    LongType workspacePerBatch)  // workspace size per batch element
{
  Type negInf = d_negative_infinity<Type>();

  // The CTC region's effective lengths (kernelspec/CtcContract.h)
  const kernelspec::CtcLengths lengths = kernelspec::ctcEffectiveLengths(
      static_cast<LongType>(lenTPtr[batchIndex * elwiseT]), static_cast<LongType>(lenSPtr[batchIndex * elwiseSLen]),
      maxLenT, maxLenS);
  Type* batchGradPtr = hasGrad ? gradPtr + batchIndex * batchG : nullptr;
  // Gradient frames t >= frames (every frame of an empty sample) are zero: the loss does not depend on them.
  if (hasGrad) {
    for (LongType t = lengths.empty ? 0 : lengths.frames; t < maxLenT; t++)
      for (LongType k = 0; k < lenK; k++) batchGradPtr[t * incG + k * elwiseG] = static_cast<Type>(0);
  }

  if (lengths.empty) {
    if (hasLoss) logLossPtr[batchIndex * elwiseLL] = negInf;
    return;
  }
  const LongType lenT = lengths.frames;
  const LongType lenS = lengths.labels;

  LongType lenSB = 2 * lenS + 1;

  // Point to this batch's logits and labels
  const Type* batchLogP = logP + batchIndex * batchP;
  const IndexType* batchLblPtr = lblPtr + batchIndex * batchLbl;

  // Point to this batch's workspace: need 2*lenT*lenSB for alpha+beta (or 1x for forward only)
  // Workspace layout: [alpha: lenT*lenSB] [beta: lenT*lenSB]
  Type* batchWorkspace = workspace + batchIndex * workspacePerBatch;
  Type* alphaWs = batchWorkspace;
  Type* betaWs = batchWorkspace + lenT * lenSB;

  // Initialize workspace with negInf
  LongType wsSize = hasGrad ? 2 * lenT * lenSB : lenT * lenSB;
  for (LongType i = 0; i < wsSize; i++) {
    batchWorkspace[i] = negInf;
  }

  // Forward pass
  Type logLoss = ctcForwardDevice<Type, IndexType>(
      alphaWs, batchLogP, incP, batchLblPtr, elwiseP, elwiseS, lenSB, lenT, blankIndex);

  if (hasLoss) {
    logLossPtr[batchIndex * elwiseLL] = logLoss;
  }

  // Backward + gradient if needed
  if (hasGrad) {
    // Initialize gradients with negInf
    Type* tempGrad = batchGradPtr;
    for (LongType t = 0; t < lenT; t++) {
      for (LongType k = 0; k < lenK; k++) {
        tempGrad[k * elwiseG] = negInf;
      }
      tempGrad += incG;
    }

    ctcBackwardAndGradDevice<Type, IndexType>(
        logLoss, alphaWs, betaWs, batchLogP, incP,
        batchGradPtr, incG, batchLblPtr,
        elwiseP, elwiseS, elwiseG,
        lenS, lenT, lenK, blankIndex);
  }
}

// ============================================================================
// CUDA kernel: one thread per batch element, grid-stride over the batch (getLaunchDims("ctc_loss"))
// ============================================================================

template <typename Type, typename IndexType>
SD_KERNEL void ctcLossKernel(const Type* logP, const IndexType* lblPtr, const IndexType* lenTPtr,
                             const IndexType* lenSPtr, Type* logLossPtr, Type* gradPtr, Type* workspace,
                             LongType batchP, LongType incP, LongType elwiseP, LongType batchLbl, LongType elwiseS,
                             LongType elwiseT, LongType elwiseSLen, LongType elwiseLL, LongType batchG, LongType incG,
                             LongType elwiseG, LongType maxLenT, LongType maxLenS, LongType lenK, int blankIndex,
                             LongType lenBatch, bool hasLoss, bool hasGrad, LongType workspacePerBatch) {
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType batchIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; batchIndex < lenBatch;
       batchIndex += step)
    ctcLossSample<Type, IndexType>(batchIndex, logP, lblPtr, lenTPtr, lenSPtr, logLossPtr, gradPtr, workspace, batchP,
                                   incP, elwiseP, batchLbl, elwiseS, elwiseT, elwiseSLen, elwiseLL, batchG, incG,
                                   elwiseG, maxLenT, maxLenS, lenK, blankIndex, hasLoss, hasGrad, workspacePerBatch);
}

// The launch for `lenBatch` samples from the "ctc_loss" caps: never more threads than samples, never more blocks
// than the threads cover. The caps come from the environment, so they are validated here.
static dim3 ctcLossLaunchDims(LongType lenBatch) {
  const dim3 caps = getLaunchDims("ctc_loss");
  if (caps.x < 1 || caps.y < 1 || caps.y > 1024)
    THROW_EXCEPTION("ctcLoss: GRID_SIZE_CTC_LOSS must be >= 1 and BLOCK_SIZE_CTC_LOSS in [1, 1024]");
  const LongType threads = lenBatch < static_cast<LongType>(caps.y) ? lenBatch : static_cast<LongType>(caps.y);
  const LongType blocksNeeded = (lenBatch + threads - 1) / threads;
  const LongType blocks = blocksNeeded < static_cast<LongType>(caps.x) ? blocksNeeded : static_cast<LongType>(caps.x);
  return dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0);
}

// ============================================================================
// Host-side dispatch
// ============================================================================

template <typename Type, typename IndexType>
void ctc_loss_(NDArray& logits, NDArray& targetLabels, NDArray& logitsLengths,
               NDArray& targetLabelLengths, NDArray& logLosses, NDArray& gradients,
               sd::LongType rawBlankIndex) {

  auto lenBatch = logits.shapeOf()[0];
  auto maxLenT = logits.shapeOf()[1];
  auto lenK = logits.shapeOf()[2];
  auto maxLenS = targetLabels.shapeOf()[1];

  auto batchP = logits.stridesOf()[0];
  auto incP = logits.stridesOf()[1];
  auto elwiseP = logits.stridesOf()[2];

  auto batchLbl = targetLabels.stridesOf()[0];
  auto elwiseS = targetLabels.stridesOf()[1];

  auto elwiseSLen = targetLabelLengths.stridesOf()[0];
  auto elwiseT = logitsLengths.stridesOf()[0];

  // The CTC region's one blank rule (blankIndex == lenK was admitted and read class lenK, out of bounds), applied to
  // the 64-bit argument before it is narrowed: the result lies in [0, lenK), so the int is exact
  const int blankIndex = static_cast<int>(kernelspec::normalizeCtcBlankIndex(rawBlankIndex, lenK));

  bool hasLoss = !logLosses.isEmpty();
  bool hasGrad = !gradients.isEmpty();

  LongType elwiseLL = 0;
  if (hasLoss) elwiseLL = logLosses.stridesOf()[0];

  LongType batchG = 0, incG = 0, elwiseG = 0;
  if (hasGrad) {
    batchG = gradients.stridesOf()[0];
    incG = gradients.stridesOf()[1];
    elwiseG = gradients.stridesOf()[2];
  }

  // Workspace: per batch element, need alpha[maxT * maxSB] + beta[maxT * maxSB]
  LongType maxLenSB = 2 * maxLenS + 1;
  LongType workspacePerBatch = hasGrad ? 2 * maxLenT * maxLenSB : maxLenT * maxLenSB;

  // Allocate workspace on device
  auto context = logits.getContext();
  auto stream = context->getCudaStream();

  // Allocated (and zero-filled) on the kernel's context so every use is ordered on one stream.
  auto workspaceArr = NDArrayFactory::create<Type>('c', {lenBatch * workspacePerBatch}, context);

  // Prepare arrays for special use (sync host->device as needed)
  if (hasLoss && hasGrad) {
    NDArray::prepareSpecialUse({&logLosses, &gradients}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  } else if (hasLoss) {
    NDArray::prepareSpecialUse({&logLosses}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  } else if (hasGrad) {
    NDArray::prepareSpecialUse({&gradients}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  }

  // One thread per batch element, grid-stride (an empty batch launches nothing: it has no loss and no gradient).
  if (lenBatch > 0) {
    const dim3 dims = ctcLossLaunchDims(lenBatch);
    ctcLossKernel<Type, IndexType><<<dims.x, dims.y, 0, *stream>>>(
        reinterpret_cast<const Type*>(logits.specialBuffer()),
        reinterpret_cast<const IndexType*>(targetLabels.specialBuffer()),
        reinterpret_cast<const IndexType*>(logitsLengths.specialBuffer()),
        reinterpret_cast<const IndexType*>(targetLabelLengths.specialBuffer()),
        hasLoss ? reinterpret_cast<Type*>(logLosses.specialBuffer()) : nullptr,
        hasGrad ? reinterpret_cast<Type*>(gradients.specialBuffer()) : nullptr,
        reinterpret_cast<Type*>(workspaceArr->specialBuffer()),  // workspace on device
        batchP, incP, elwiseP, batchLbl, elwiseS, elwiseT, elwiseSLen, elwiseLL, batchG, incG, elwiseG, maxLenT,
        maxLenS, lenK, blankIndex, lenBatch, hasLoss, hasGrad, workspacePerBatch);
    sd::DebugHelper::checkErrorCode(stream, "ctcLossKernel failed");
  }

  // Register special use (mark device buffers as updated)
  if (hasLoss && hasGrad) {
    NDArray::registerSpecialUse({&logLosses, &gradients}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  } else if (hasLoss) {
    NDArray::registerSpecialUse({&logLosses}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  } else if (hasGrad) {
    NDArray::registerSpecialUse({&gradients}, {&logits, &targetLabels, &logitsLengths, &targetLabelLengths});
  }

  // ctcLossKernel may still be using the workspace: free it on the stream the kernel was queued on.
  MmulHelper::deleteTemporary(workspaceArr);
}

// ============================================================================
// Entry point
// ============================================================================

void ctcLoss(graph::Context& block, NDArray& logitsInput, NDArray& targetLabels,
             NDArray& logitsLengths, NDArray& targetLabelLengths, NDArray& logLosses,
             NDArray& gradients, sd::LongType blankIndex) {
  // The kernel reads targetLabels and both length arrays at one shared index type: the widest of the
  // three (ctcWidestIndexType), so whichever of the three happens to be the narrowest is the one
  // converted - never the labels unconditionally, which would silently truncate a wider length array.
  const DataType indexType =
      ctcWidestIndexType(targetLabels.dataType(), logitsLengths.dataType(), targetLabelLengths.dataType());
  NDArray* labels = targetLabels.dataType() == indexType ? &targetLabels : targetLabels.cast(indexType);
  NDArray* inputLengths = logitsLengths.dataType() == indexType ? &logitsLengths : logitsLengths.cast(indexType);
  NDArray* labelLengths =
      targetLabelLengths.dataType() == indexType ? &targetLabelLengths : targetLabelLengths.cast(indexType);
  BUILD_DOUBLE_SELECTOR(logitsInput.dataType(), indexType, ctc_loss_,
                        (logitsInput, *labels, *inputLengths, *labelLengths, logLosses, gradients, blankIndex),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  // a converted length/label array is read by the kernel: free it stream-ordered
  if (labels != &targetLabels) MmulHelper::deleteTemporary(labels);
  if (inputLengths != &logitsLengths) MmulHelper::deleteTemporary(inputLengths);
  if (labelLengths != &targetLabelLengths) MmulHelper::deleteTemporary(labelLengths);
}

BUILD_DOUBLE_TEMPLATE(void ctc_loss_,
                      (NDArray& logits, NDArray& targetLabels, NDArray& logitsLengths,
                       NDArray& targetLabelLengths, NDArray& logLosses, NDArray& gradients, sd::LongType rawBlankIndex),
                      SD_FLOAT_TYPES, SD_INDEXING_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
