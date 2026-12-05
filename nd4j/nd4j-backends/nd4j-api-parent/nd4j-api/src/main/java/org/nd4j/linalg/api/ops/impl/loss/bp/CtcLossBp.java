/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.loss.bp;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class CtcLossBp extends DynamicCustomOp {


    public CtcLossBp(SameDiff sameDiff, SDVariable targetLabels,SDVariable logitInputs,SDVariable targetLabelLengths,SDVariable logitInputLengths,long blankIndex){
        super(sameDiff,new SDVariable[]{targetLabels,logitInputs,targetLabelLengths,logitInputLengths});
        addIArgument(blankIndex);
    }

    public CtcLossBp(){ }

    @Override
    public String opName() {
        return "ctc_loss_grad";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        // ctc_loss_grad has one native output: dLogits, with the logits' dtype. The label and length
        // cotangents are returned by doDiff below and retain their input dtypes; they are not outputs
        // of this op.
        return Collections.singletonList(inputDataTypes.get(1));
    }

    /** The joint floating compute domain of a storage dtype and an incoming cotangent dtype:
     * DOUBLE when either side is DOUBLE (never narrowing a DOUBLE input), otherwise FLOAT -
     * which covers HALF/BFLOAT16 storage and any float cotangent at FP32, above every lattice
     * member's storage width. */
    private static DataType jointFloating(DataType storage, DataType cotangent) {
        if (storage == DataType.DOUBLE || cotangent == DataType.DOUBLE) {
            return DataType.DOUBLE;
        }
        return DataType.FLOAT;
    }

    /** The CTC lattice's -infinity identity (log(0): "no path reaches this state"), matching
     * native's ctcNegativeInfinity&lt;T&gt;() for every float dtype, HALF and BFLOAT16 included. */
    private static SDVariable negativeInfinity(SameDiff sd, DataType dtype) {
        return sd.constant(Nd4j.scalar(dtype, Double.NEGATIVE_INFINITY));
    }

    /** combined = logSumExp(vals); tanAcc = sum_i exp(vals[i]-combined)*tans[i], the JVP of
     * logSumExp. When combined is itself the lattice's negInf identity, every vals[i] is also
     * negInf, so the subtraction point is anchored at 0 instead of combined there, avoiding an
     * inf-minus-inf NaN (native's ctcLogSumExp3 substitutes 0 for top for the same reason). */
    private static SDVariable[] combineTerms(SameDiff sd, DataType dtype, SDVariable[] vals, SDVariable[] tans) {
        SDVariable stacked = sd.stack(0, vals);
        SDVariable combined = sd.math().logSumExp(stacked, 0);
        SDVariable negInf = negativeInfinity(sd, dtype);
        SDVariable subtractionPoint = sd.where(sd.zerosLike(combined), combined, combined.eq(negInf));
        SDVariable tanAcc = null;
        for (int i = 0; i < vals.length; i++) {
            SDVariable w = sd.math().exp(vals[i].sub(subtractionPoint));
            SDVariable term = w.mul(tans[i]);
            tanAcc = (tanAcc == null) ? term : tanAcc.add(term);
        }
        return new SDVariable[]{combined, tanAcc};
    }

    /** Dynamic shape tensor built from scalar SDVariables, for {@code reshape(SDVariable)} calls
     * where a dimension is runtime-only (ARRAY input or an unbound placeholder extent) and cannot be
     * read as a Java long. */
    private static SDVariable shapeOf(SameDiff sd, SDVariable... dims) {
        if (dims.length == 1) {
            return dims[0].castTo(DataType.INT64).reshape(1);
        }
        SDVariable[] parts = new SDVariable[dims.length];
        for (int i = 0; i < dims.length; i++) {
            parts[i] = dims[i].castTo(DataType.INT64).reshape(1);
        }
        return sd.concat(0, parts);
    }

    /** Reshape a [B]-shaped vector into a [B,1] column for broadcasting against [B,S']/[B,K] rows. */
    private static SDVariable col(SameDiff sd, SDVariable rank1, SDVariable bSz) {
        return rank1.reshape(shapeOf(sd, bSz, sd.constant(Nd4j.scalar(1L))));
    }

    /** output[:,i] = row[:,i-k] for i>=k, else padValue: shift away from index 0 along axis 1,
     * discarding whatever shifts off the far end. Axis-1 extent is read via {@code sizeAt} on every
     * call so this works whether that extent is a Java long or runtime-only. */
    private static SDVariable shiftRight(SameDiff sd, SDVariable row, int k, double padValue) {
        SDVariable n = sd.sizeAt(row, 1).castTo(DataType.INT64);
        SDVariable kVar = sd.constant(Nd4j.scalar((long) k));
        SDVariable zeroVar = sd.constant(Nd4j.scalar(0L));
        SDVariable head = row.get(SDIndex.all(), SDIndex.interval(zeroVar, n.sub(kVar)));
        SDVariable pad = sd.zerosLike(row.get(SDIndex.all(), SDIndex.interval(zeroVar, kVar))).add(padValue);
        return sd.concat(1, pad, head);
    }

    /** output[:,i] = row[:,i+k] for i<n-k, else padValue - the mirror of {@link #shiftRight}. */
    private static SDVariable shiftLeft(SameDiff sd, SDVariable row, int k, double padValue) {
        SDVariable n = sd.sizeAt(row, 1).castTo(DataType.INT64);
        SDVariable kVar = sd.constant(Nd4j.scalar((long) k));
        SDVariable zeroVar = sd.constant(Nd4j.scalar(0L));
        SDVariable tail = row.get(SDIndex.all(), SDIndex.interval(kVar, n));
        SDVariable pad = sd.zerosLike(row.get(SDIndex.all(), SDIndex.interval(zeroVar, kVar))).add(padValue);
        return sd.concat(1, tail, pad);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable targetLabels = arg(0);
        SDVariable logitInputs = arg(1);
        SDVariable targetLabelLengths = arg(2);
        SDVariable logitInputLengths = arg(3);
        SDVariable uLogits = grad.get(0);

        long blankIndex = getIArgument(0).longValue();
        DataType dtype = logitInputs.dataType();
        // The cotangent of logitInputs arrives through SameDiff's gradient machinery and may
        // legitimately carry a wider float width than the primal storage (e.g. a FLOAT cotangent
        // for HALF logits). The whole lattice (alpha/beta sweeps, TensorArrays, logit gathers,
        // both cotangents) is built in the joint floating domain of the storage dtype and that
        // incoming cotangent - minimum FLOAT, DOUBLE when anything is DOUBLE - so no mixed-width
        // op ever feeds a HALF/FLOAT-typed list state; dLogits is cast back to the declared
        // storage dtype at the end, and every label/length zero-cotangent keeps its own input
        // dtype. INT64 loop metadata stays INT64.
        DataType computeDtype = jointFloating(dtype, uLogits.dataType());
        SDVariable negInf = negativeInfinity(sameDiff, computeDtype);

        // Dynamic extents and TensorArray loop positions are INT64 metadata;
        // keep their boundary literals INT64 independently of logits/label storage.
        SDVariable zeroIdx = sameDiff.constant(Nd4j.scalar(0L));
        SDVariable oneIdx = sameDiff.constant(Nd4j.scalar(1L));
        SDVariable negOneIdx = sameDiff.constant(Nd4j.scalar(-1L));

        SDVariable zero64 = sameDiff.constant(Nd4j.scalar(0L));
        SDVariable one64 = sameDiff.constant(Nd4j.scalar(1L));
        SDVariable two64 = sameDiff.constant(Nd4j.scalar(2L));

        // Every extent below is read dynamically (sizeAt), never via getShape()/getArr(): an
        // ARRAY-typed logitInputs (any upstream op's output) or a placeholder with an unbound time
        // dimension builds exactly this same graph, regardless of the actual B/T/L.
        SDVariable Bsz = sameDiff.sizeAt(logitInputs, 0).castTo(DataType.INT64);
        SDVariable Tmax = sameDiff.sizeAt(logitInputs, 1);
        SDVariable Lsz = sameDiff.sizeAt(targetLabels, 1).castTo(DataType.INT64);
        SDVariable sPrime = Lsz.mul(two64).add(one64).castTo(DataType.INT64);

        SDVariable batchIdxCol = sameDiff.range(zero64, Bsz, one64, DataType.INT64).reshape(shapeOf(sameDiff, Bsz, one64)); // [B,1]

        // Per-element effective lengths, matching kernelspec::ctcEffectiveLengths (CtcContract.h)
        // exactly: frames=min(rawFrames,T), labels=min(rawLabels,L), empty=frames<=0||labels<=0, and
        // (only when not empty) labels is further capped to frames, applied unconditionally here,
        // harmless when empty since valid/tMask zero the whole gradient row for that element
        // regardless of the capped value used for indexing. [B,1] columns hold one value per batch
        // element, so every (t,s) position for every row is computed at once. Every value here meets
        // the lattice (alpha/beta/prob) below, so it is built in the same joint floating compute
        // domain as the lattice, never a narrower width: a narrower operand meeting the lattice is
        // a mixed-type op that silently truncates.
        SDVariable TmaxD = Tmax.castTo(computeDtype);
        SDVariable LszD = Lsz.castTo(computeDtype);
        SDVariable rawFrames = logitInputLengths.reshape(shapeOf(sameDiff, Bsz, one64)).castTo(computeDtype);
        SDVariable rawLabels = targetLabelLengths.reshape(shapeOf(sameDiff, Bsz, one64)).castTo(computeDtype);
        SDVariable frames = sameDiff.min(rawFrames, TmaxD);
        SDVariable labelsEff = sameDiff.min(sameDiff.min(rawLabels, LszD), frames);
        SDVariable labelsEffSafe = sameDiff.max(labelsEff, sameDiff.zerosLike(labelsEff));
        SDVariable valid = frames.gt(0.0).castTo(computeDtype).mul(labelsEff.gt(0.0).castTo(computeDtype));      // [B,1]

        SDVariable twiceLabelsSafe = labelsEffSafe.mul(2.0);
        SDVariable lastLabelPosRaw = twiceLabelsSafe.sub(1.0);
        SDVariable blankPosIdx = twiceLabelsSafe.castTo(DataType.INT64);                           // [B,1]
        SDVariable lastLabelPosIdx = sameDiff.max(lastLabelPosRaw, sameDiff.zerosLike(lastLabelPosRaw)).castTo(DataType.INT64); // [B,1]
        SDVariable batchIdxFlat = batchIdxCol.reshape(shapeOf(sameDiff, Bsz));                     // [B]
        SDVariable blankPosIdxFlat = blankPosIdx.reshape(shapeOf(sameDiff, Bsz));                  // [B]
        SDVariable lastLabelPosIdxFlat = lastLabelPosIdx.reshape(shapeOf(sameDiff, Bsz));          // [B]
        SDVariable gatherIdxLastLabel = sameDiff.stack(1, batchIdxFlat, lastLabelPosIdxFlat);       // [B,2]

        // sPosVec[b,s] = s, broadcast over the batch, so isBlankPos/isLastLabelPos/isFirstTwo are
        // each a single vectorized comparison against the position index. Built in the joint
        // compute domain, since these masks meet lattice values (alphaSeed, boundaryVal, ...) and
        // the where() x/y branches require equal types on both sides.
        SDVariable sPosRow = sameDiff.range(zero64, sPrime, one64, DataType.INT64)
                .reshape(shapeOf(sameDiff, one64, sPrime)).castTo(computeDtype);                     // [1,S']
        SDVariable sPosVec = sameDiff.tile(sPosRow, shapeOf(sameDiff, Bsz, one64));                 // [B,S']
        SDVariable zerosBS = sPosVec.mul(0.0);
        SDVariable negInfBS = zerosBS.add(negInf);
        SDVariable isBlankPos = sPosVec.eq(blankPosIdx.castTo(computeDtype)).castTo(computeDtype);              // [B,S']
        SDVariable isLastLabelPos = sPosVec.eq(lastLabelPosIdx.castTo(computeDtype)).castTo(computeDtype);      // [B,S']
        SDVariable isFirstTwo = sPosVec.lt(2.0).castTo(computeDtype);                                  // [B,S']

        // indVecFull[b,s] = blankIndex at even s, targetLabels[b,(s-1)/2] at odd s: built once by
        // interleaving a constant-blankIndex [B,L] block with the labels themselves (stack on a new
        // axis then reshape, giving the blank/label/blank/label interleaving the extended-label axis
        // requires) and appending the trailing blank at s=2L. This feeds gatherIdxLogits, so it stays
        // INT64 (an index, not a lattice value) regardless of dtype.
        SDVariable labelsD = targetLabels.castTo(computeDtype);                                    // [B,L]
        // The CTC region's one blank rule (kernelspec::normalizeCtcBlankIndex, applied by native to the full
        // 64-bit argument): a blank in [0, K) is that class, anything else the last class K - 1. K is read
        // dynamically like every other extent here; an in-range blank is exact in the compute dtype (>= FLOAT,
        // K < 2^24), and an out-of-range one only selects the K - 1 branch, so the blend never mixes a huge value in.
        SDVariable classesD = sameDiff.sizeAt(logitInputs, 2).castTo(computeDtype);
        SDVariable rawBlankD = sameDiff.constant(Nd4j.scalar((double) blankIndex)).castTo(computeDtype);
        SDVariable blankInRange = rawBlankD.gte(0.0).castTo(computeDtype)
                .mul(classesD.gt(rawBlankD).castTo(computeDtype));
        SDVariable blankD = blankInRange.mul(rawBlankD).add(blankInRange.rsub(1.0).mul(classesD.sub(1.0)));
        SDVariable blankBroadcastL = sameDiff.zerosLike(labelsD).add(blankD);                      // [B,L]
        SDVariable interleavedBL = sameDiff.stack(2, blankBroadcastL, labelsD)
                .reshape(shapeOf(sameDiff, Bsz, Lsz.mul(two64)));                                  // [B,2L]
        SDVariable finalBlankCol = sameDiff.zerosLike(batchIdxCol).castTo(computeDtype).add(blankD); // [B,1]
        SDVariable indVecFull = sameDiff.concat(1, interleavedBL, finalBlankCol).castTo(DataType.INT64);  // [B,S']
        SDVariable batchIdxFull = sameDiff.tile(batchIdxCol, shapeOf(sameDiff, one64, sPrime));    // [B,S']
        SDVariable gatherIdxLogits = sameDiff.stack(2, batchIdxFull, indVecFull);                  // [B,S',2]

        // Lattice logit frames and the incoming cotangent read at the joint compute dtype (the
        // casts lift BOTH storage and cotangent widths up; nothing is ever narrowed).
        SDVariable computeLogits = logitInputs.castTo(computeDtype);
        SDVariable computeCotangent = uLogits.castTo(computeDtype);

        // skipAlpha/skipBeta[b,s]: only odd (label) positions can ever allow the s-2 (two-back) term
        // in their recursion - native's "currentLabel != blankIndex && currentLabel != neighborLabel"
        // rule, vectorized over the L label positions then interleaved into the S' axis the same way
        // as indVecFull above. Built in the joint compute domain: these masks multiply shifted
        // lattice values.
        SDVariable onesL = sameDiff.onesLike(labelsD);
        SDVariable notFirstL = shiftRight(sameDiff, onesL, 1, 0.0);
        SDVariable notLastL = shiftLeft(sameDiff, onesL, 1, 0.0);
        SDVariable labelsPrevL = shiftRight(sameDiff, labelsD, 1, -1.0);
        SDVariable labelsNextL = shiftLeft(sameDiff, labelsD, 1, -1.0);
        SDVariable neqBlankL = labelsD.neq(blankD).castTo(computeDtype);
        SDVariable skipAlphaOddL = neqBlankL.mul(labelsD.neq(labelsPrevL).castTo(computeDtype)).mul(notFirstL); // [B,L]
        SDVariable skipBetaOddL = neqBlankL.mul(labelsD.neq(labelsNextL).castTo(computeDtype)).mul(notLastL);   // [B,L]
        SDVariable zerosL = sameDiff.zerosLike(labelsD);
        SDVariable skipAlphaFull = sameDiff.concat(1,
                sameDiff.stack(2, zerosL, skipAlphaOddL).reshape(shapeOf(sameDiff, Bsz, Lsz.mul(two64))),
                sameDiff.zerosLike(finalBlankCol));                                                 // [B,S']
        SDVariable skipBetaFull = sameDiff.concat(1,
                sameDiff.stack(2, zerosL, skipBetaOddL).reshape(shapeOf(sameDiff, Bsz, Lsz.mul(two64))),
                sameDiff.zerosLike(finalBlankCol));                                                 // [B,S']

        // A dynamic point index through SDVariable.get builds begin/end slice tensors, with its
        // point+1 endpoint promoted to DOUBLE and concatenated with INT64 bounds for ALL axes.
        // Gather expresses the same frame selection directly and preserves the INT64 index type.
        SDVariable logPt0 = sameDiff.gather(computeLogits, zeroIdx, 1); // [B,K]
        SDVariable uBt0 = sameDiff.gather(computeCotangent, zeroIdx, 1);       // [B,K]
        SDVariable zerosBK = sameDiff.zerosLike(logPt0);
        SDVariable prob0 = sameDiff.gatherNd(logPt0, gatherIdxLogits);                              // [B,S']
        SDVariable probTan0 = sameDiff.gatherNd(uBt0, gatherIdxLogits);                             // [B,S']

        // t=0 seed: alpha[0][s]=prob[0][s] for s in {0,1}, else negInf - the first two lattice
        // positions are the only ones reachable after a single frame, a structural fact of the
        // lattice, not a function of the data at any other position. This is NOT folded into the
        // uniform recursion below (unlike beta's boundary, nothing later unconditionally overwrites
        // it): a uniform-recursion seed would leak a spurious nonzero second-order tangent into any
        // lattice with a repeated label, where multiple unreachable positions tie at the sentinel
        // value and the tie-breaking weights stop being exactly zero. where(), not a mask multiply,
        // because the negInf branch is an actual infinity and a 0 * infinity mask multiply is NaN.
        SDVariable alphaSeed = sameDiff.where(prob0, negInfBS, isFirstTwo);
        SDVariable alphaTanSeed = isFirstTwo.mul(probTan0);

        TensorArray taAlpha = sameDiff.tensorArray(computeDtype);
        TensorArray taAlphaTan = sameDiff.tensorArray(computeDtype);
        SDVariable alphaFlow0 = new TensorArrayWrite(sameDiff, new SDVariable[]{taAlpha.getVar(), zeroIdx, alphaSeed, taAlpha.getVar()}).outputVariable();
        SDVariable alphaTanFlow0 = new TensorArrayWrite(sameDiff, new SDVariable[]{taAlphaTan.getVar(), zeroIdx, alphaTanSeed, taAlphaTan.getVar()}).outputVariable();

        SDVariable[] alphaLoopOut = sameDiff.whileLoop(
                new SDVariable[]{oneIdx, alphaSeed, alphaTanSeed, alphaFlow0, alphaTanFlow0},
                (s, vars) -> vars[0].lt(Tmax),
                (s, vars) -> {
                    SDVariable t = vars[0];
                    SDVariable alphaPrev = vars[1];
                    SDVariable alphaTanPrev = vars[2];

                    SDVariable logPt = s.gather(computeLogits, t, 1);
                    SDVariable uBt = s.gather(computeCotangent, t, 1);
                    SDVariable prob = s.gatherNd(logPt, gatherIdxLogits);
                    SDVariable probTan = s.gatherNd(uBt, gatherIdxLogits);

                    // Uniform 3-term recursion for every s at once: shiftRight's padding supplies
                    // negInf for the branches at s==0/s==1, and the skip mask (built once, above)
                    // encodes the neighbor-label comparison for every s simultaneously. aS2 is
                    // selected through where(), not a mask multiply: the skip branch is negInf, and a
                    // 0 * infinity mask multiply would be NaN at every allowed (skip=1) position.
                    SDVariable aS1 = shiftRight(s, alphaPrev, 1, Double.NEGATIVE_INFINITY);
                    SDVariable aS2Shifted = shiftRight(s, alphaPrev, 2, Double.NEGATIVE_INFINITY);
                    SDVariable aS2 = s.where(aS2Shifted, negInfBS, skipAlphaFull);
                    SDVariable aS1Tan = shiftRight(s, alphaTanPrev, 1, 0.0);
                    SDVariable aS2Tan = shiftRight(s, alphaTanPrev, 2, 0.0).mul(skipAlphaFull);

                    SDVariable[] combined = combineTerms(s, computeDtype,
                            new SDVariable[]{alphaPrev, aS1, aS2},
                            new SDVariable[]{alphaTanPrev, aS1Tan, aS2Tan});
                    SDVariable alphaCur = combined[0].add(prob);
                    SDVariable alphaTanCur = combined[1].add(probTan);

                    SDVariable newAFlow = new TensorArrayWrite(s, new SDVariable[]{taAlpha.getVar(), t, alphaCur, vars[3]}).outputVariable();
                    SDVariable newATanFlow = new TensorArrayWrite(s, new SDVariable[]{taAlphaTan.getVar(), t, alphaTanCur, vars[4]}).outputVariable();
                    return new SDVariable[]{t.add(1), alphaCur, alphaTanCur, newAFlow, newATanFlow};
                });
        SDVariable alphaAll = taAlpha.stack(alphaLoopOut[3]);        // [Tmax,B,S']
        SDVariable alphaTanAll = taAlphaTan.stack(alphaLoopOut[4]);  // [Tmax,B,S']

        // Native reads the final loss at (t=frames_b-1, s=2*labels_b / 2*labels_b-1): a 3-depth
        // gatherNd (time, batch, s-position) reads that position directly out of the stacked alpha
        // array. Clamped to >=0 so an empty element (frames_b<=0) cannot produce a negative index;
        // its value is discarded anyway since valid/tMask zero that row's gradient.
        SDVariable framesMinus1Flat = sameDiff.max(frames.sub(1.0), sameDiff.zerosLike(frames))
                .castTo(DataType.INT64).reshape(shapeOf(sameDiff, Bsz));                           // [B]
        SDVariable gatherIdxFinalBlank = sameDiff.stack(1, framesMinus1Flat, batchIdxFlat, blankPosIdxFlat);         // [B,3]
        SDVariable gatherIdxFinalLastLabel = sameDiff.stack(1, framesMinus1Flat, batchIdxFlat, lastLabelPosIdxFlat); // [B,3]
        SDVariable finalBlankVal = sameDiff.gatherNd(alphaAll, gatherIdxFinalBlank);                // [B]
        SDVariable finalBlankTanVal = sameDiff.gatherNd(alphaTanAll, gatherIdxFinalBlank);          // [B]
        SDVariable finalLastLabelVal = sameDiff.gatherNd(alphaAll, gatherIdxFinalLastLabel);        // [B]
        SDVariable finalLastLabelTanVal = sameDiff.gatherNd(alphaTanAll, gatherIdxFinalLastLabel);  // [B]
        SDVariable[] finalCombine = combineTerms(sameDiff, computeDtype,
                new SDVariable[]{finalBlankVal, finalLastLabelVal},
                new SDVariable[]{finalBlankTanVal, finalLastLabelTanVal});
        SDVariable lossB = col(sameDiff, finalCombine[0], Bsz).mul(-1.0);     // [B,1]
        SDVariable lossBTan = col(sameDiff, finalCombine[1], Bsz).mul(-1.0); // [B,1]

        // Backward recursion (beta) fused with the gradient readout: beta[t] only needs beta at t+1,
        // carried rather than materialized (the per-element boundary injection a few lines below
        // unconditionally overwrites every element's own true boundary row, regardless of what the
        // carried recursion produces there before that point), while the gradient at t needs alpha[t]
        // read back from the sweep above - random access into the already-materialized/stacked array.
        TensorArray taGrad = sameDiff.tensorArray(computeDtype);
        SDVariable[] betaLoopOut = sameDiff.whileLoop(
                new SDVariable[]{Tmax.sub(1), negInfBS, zerosBS, taGrad.getVar()},
                (s, vars) -> vars[0].gt(negOneIdx),
                (s, vars) -> {
                    SDVariable t = vars[0];
                    SDVariable betaNext = vars[1];
                    SDVariable betaTanNext = vars[2];

                    SDVariable logPt = s.gather(computeLogits, t, 1);
                    SDVariable uBt = s.gather(computeCotangent, t, 1);
                    SDVariable prob = s.gatherNd(logPt, gatherIdxLogits);
                    SDVariable probTan = s.gatherNd(uBt, gatherIdxLogits);

                    SDVariable bS1 = shiftLeft(s, betaNext, 1, Double.NEGATIVE_INFINITY);
                    SDVariable bS2Shifted = shiftLeft(s, betaNext, 2, Double.NEGATIVE_INFINITY);
                    SDVariable bS2 = s.where(bS2Shifted, negInfBS, skipBetaFull);
                    SDVariable bS1Tan = shiftLeft(s, betaTanNext, 1, 0.0);
                    SDVariable bS2Tan = shiftLeft(s, betaTanNext, 2, 0.0).mul(skipBetaFull);

                    SDVariable[] combined = combineTerms(s, computeDtype,
                            new SDVariable[]{betaNext, bS1, bS2},
                            new SDVariable[]{betaTanNext, bS1Tan, bS2Tan});
                    SDVariable fromNextVal = combined[0].add(prob);
                    SDVariable fromNextTan = combined[1].add(probTan);

                    // Per-element dynamic boundary re-anchor (native's t=frames_b-1 injection),
                    // vectorized: the boundary frame discards the recursion above entirely in favor
                    // of the two legitimate per-element boundary values and negInf everywhere else;
                    // positions beyond the per-element lenSB_b never match isBlankPos/isLastLabelPos
                    // there, so they collapse to negInf at the boundary and the recursion keeps them
                    // suppressed at every earlier valid t. betaCur/betaTanCur select through where(),
                    // not isLast.mul(...).add(notLast.mul(...)): fromNextVal can itself be negInf
                    // (e.g. the loop's first, virtual-seed iteration), and a notLast=0 mask multiply
                    // against it at isLast positions would be a 0 * infinity NaN.
                    SDVariable isLast = t.castTo(computeDtype).eq(frames.sub(1.0)).castTo(computeDtype);   // [B,1]

                    SDVariable probBlankHere = prob.get(SDIndex.all(), SDIndex.point(0, true));          // [B,1]
                    SDVariable probBlankTanHere = probTan.get(SDIndex.all(), SDIndex.point(0, true));    // [B,1]
                    SDVariable probLastLabelHere = col(s, s.gatherNd(prob, gatherIdxLastLabel), Bsz);     // [B,1]
                    SDVariable probLastLabelTanHere = col(s, s.gatherNd(probTan, gatherIdxLastLabel), Bsz); // [B,1]

                    // Nested where(), not a 3-way mask-and-add blend: the fallback branch is negInf,
                    // and a 0 * infinity mask multiply at either legitimate position would be NaN.
                    SDVariable boundaryVal = s.where(probBlankHere,
                            s.where(probLastLabelHere, negInfBS, isLastLabelPos),
                            isBlankPos);
                    SDVariable boundaryTan = isBlankPos.mul(probBlankTanHere)
                            .add(isLastLabelPos.mul(probLastLabelTanHere));

                    SDVariable betaCur = s.where(boundaryVal, fromNextVal, isLast);
                    SDVariable betaTanCur = s.where(boundaryTan, fromNextTan, isLast);

                    SDVariable alphaAtT = s.gather(alphaAll, t, 0);       // [B,S']
                    SDVariable alphaTanAtT = s.gather(alphaTanAll, t, 0); // [B,S']
                    SDVariable abRow = s.math().exp(alphaAtT.add(betaCur));
                    SDVariable abTanRow = abRow.mul(alphaTanAtT.add(betaTanCur));

                    SDVariable occLinear = s.scatterNdAdd(zerosBK, gatherIdxLogits, abRow);        // [B,K]
                    SDVariable occTanLinear = s.scatterNdAdd(zerosBK, gatherIdxLogits, abTanRow);  // [B,K]
                    SDVariable occ = s.math().log(occLinear);

                    SDVariable tMaskT = t.castTo(computeDtype).lt(frames).castTo(computeDtype).mul(valid); // [B,1]

                    // g2.mul(occTanLinear.div(occLinear)) would divide 0/0 (NaN) for any class absent
                    // from this batch element's label set (scatterNdAdd never writes that output
                    // slot), and for every class during a padded/invalid frame. g2's own occLinear
                    // factor cancels algebraically (g2=exp(log(occLinear)+lossB-logPt)=
                    // occLinear*exp(lossB-logPt)), so computing exp(lossB-logPt)*occTanLinear directly
                    // avoids the division (and the NaN) entirely.
                    // CTC's posterior and tangent are exactly zero for zero-mass classes.
                    // Native log floors zero to epsilon, so preserve that identity explicitly,
                    // retaining log-domain evaluation for positive mass. Select zeros rather
                    // than multiplying a mask by a potentially infinite raw contribution.
                    SDVariable hasMass = occLinear.gt(0.0);
                    SDVariable g2Raw = s.math().exp(occ.add(lossB).sub(logPt));
                    SDVariable g2OccTanRaw = s.math().exp(lossB.sub(logPt)).mul(occTanLinear);
                    SDVariable g2 = s.where(g2Raw, s.zerosLike(g2Raw), hasMass);
                    SDVariable g2OccTan = s.where(g2OccTanRaw, s.zerosLike(g2OccTanRaw), hasMass);
                    SDVariable term1 = s.math().exp(logPt).mul(uBt);
                    SDVariable term2 = g2OccTan.add(g2.mul(lossBTan.sub(uBt)));
                    SDVariable gRow = term1.sub(term2).mul(tMaskT);     // [B,K]

                    SDVariable newGFlow = new TensorArrayWrite(s, new SDVariable[]{taGrad.getVar(), t, gRow, vars[3]}).outputVariable();
                    return new SDVariable[]{t.sub(1), betaCur, betaTanCur, newGFlow};
                });
        SDVariable gradAll = taGrad.stack(betaLoopOut[3]);              // [Tmax,B,K]
        // dLogits keeps the declared logits storage dtype (calculateOutputDataTypes: the logits'
        // dtype) - the joint compute domain above is internal only, cast away exactly once here.
        SDVariable outLogits = sameDiff.permute(gradAll, 1, 0, 2).castTo(dtype);      // [B,Tmax,K]

        List<SDVariable> result = new ArrayList<>();
        result.add(sameDiff.zerosLike(targetLabels));
        result.add(outLogits);
        result.add(sameDiff.zerosLike(targetLabelLengths));
        result.add(sameDiff.zerosLike(logitInputLengths));
        return result;
    }

}
