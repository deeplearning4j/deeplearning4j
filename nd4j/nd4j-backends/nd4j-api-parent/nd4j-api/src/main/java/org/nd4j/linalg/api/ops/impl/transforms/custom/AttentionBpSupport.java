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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Shared BSHD/GQA/causal-mask plumbing for {@link FlashAttentionBp} and
 * {@link GroupedQueryAttentionBp}'s second-order gradients. Both ops delegate to the same
 * native {@code FlashAttentionHelper::backward4D}, which works in BHSD head-major layout
 * (permOrder {0,2,1,3}, self-inverse) and tiles key/value heads block-contiguously
 * (head h reads kv head h/headsPerKvHead) before the batched matmuls. All extents here are
 * graph values (scalar SDVariables, e.g. from {@code sizeAt}) rather than Java longs, since
 * callers' own inputs may be ARRAY-typed outputs of earlier layers whose shapes are unknown
 * at graph-construction time; a caller with a genuinely static extent (an iArg/op-config
 * value) just wraps it once via {@code sameDiff.constant(Nd4j.scalar(...))}.
 */
final class AttentionBpSupport {

    private AttentionBpSupport() {
    }

    /** BSHD [batch,seq,heads,dim] -> BHSD [batch,heads,seq,dim]. Self-inverse. */
    static SDVariable bshdToBhsd(SDVariable bshd) {
        return bshd.permute(0, 2, 1, 3);
    }

    /** BHSD [batch,heads,seq,dim] -> BSHD [batch,seq,heads,dim]. Self-inverse. */
    static SDVariable bhsdToBshd(SDVariable bhsd) {
        return bhsd.permute(0, 2, 1, 3);
    }

    /**
     * Block-contiguous head repeat: [batch,numKvHeads,seq,dim] -> [batch,numHeads,seq,dim]
     * where output head h reads input head h/headsPerKvHead (matches the native tile of
     * reps={1,1,headsPerKvHead,1,1} on a [batch,numKvHeads,1,seq,dim] reshape). All of
     * batch/numKvHeads/headsPerKvHead/seq/dim are scalar SDVariables; the repeat is always
     * built via the general tile path (no headsPerKvHead==1 short-circuit), since that
     * comparison can no longer be made at graph-construction time once the extent is dynamic -
     * a repeat factor of 1 is a correct no-op through this same path either way.
     */
    static SDVariable gqaRepeat(SameDiff sameDiff, SDVariable kvHeadMajor, SDVariable batch, SDVariable numKvHeads,
                                 SDVariable headsPerKvHead, SDVariable seq, SDVariable dim) {
        SDVariable oneVec = sameDiff.constant(Nd4j.createFromArray(1L));
        SDVariable batchVec = sameDiff.reshape(batch, 1);
        SDVariable numKvHeadsVec = sameDiff.reshape(numKvHeads, 1);
        SDVariable headsPerKvHeadVec = sameDiff.reshape(headsPerKvHead, 1);
        SDVariable seqVec = sameDiff.reshape(seq, 1);
        SDVariable dimVec = sameDiff.reshape(dim, 1);
        SDVariable numHeadsVec = sameDiff.reshape(numKvHeads.mul(headsPerKvHead).castTo(DataType.INT64), 1);

        SDVariable reshaped = kvHeadMajor.reshape(sameDiff.concat(0, batchVec, numKvHeadsVec, oneVec, seqVec, dimVec));
        SDVariable repeatVec = sameDiff.concat(0, oneVec, oneVec, headsPerKvHeadVec, oneVec, oneVec);
        SDVariable tiled = sameDiff.tile(reshaped, repeatVec);
        return tiled.reshape(sameDiff.concat(0, batchVec, numHeadsVec, seqVec, dimVec));
    }

    /**
     * The exact dual of {@link #gqaRepeat}: sums the repeated head-group axis back down,
     * [batch,numHeads,seq,dim] -> [batch,numKvHeads,seq,dim]. This is the adjoint of a repeat
     * (broadcast) and is also literally what the native backward does to collapse per-query-head
     * dK/dV back onto their shared kv head.
     */
    static SDVariable gqaUnRepeatSum(SameDiff sameDiff, SDVariable headMajorExpanded, SDVariable batch,
                                      SDVariable numKvHeads, SDVariable headsPerKvHead, SDVariable seq, SDVariable dim) {
        SDVariable batchVec = sameDiff.reshape(batch, 1);
        SDVariable numKvHeadsVec = sameDiff.reshape(numKvHeads, 1);
        SDVariable headsPerKvHeadVec = sameDiff.reshape(headsPerKvHead, 1);
        SDVariable seqVec = sameDiff.reshape(seq, 1);
        SDVariable dimVec = sameDiff.reshape(dim, 1);
        SDVariable reshaped = headMajorExpanded.reshape(
                sameDiff.concat(0, batchVec, numKvHeadsVec, headsPerKvHeadVec, seqVec, dimVec));
        return reshaped.sum(false, 2);
    }

    /**
     * Additive causal bias [seqQ,seqKV]: 0 where key <= query + max(0,seqKV-seqQ) (allowed),
     * a large negative value otherwise. Matches the native right-aligned causal window; no row
     * is ever fully excluded (row 0 always keeps at least key index max(0,seqKV-seqQ) sees col 0),
     * so softmax never produces NaN here. seqQ/seqKV are scalar SDVariables, so the mask is built
     * from dynamic row/column index ranges and a broadcast comparison rather than {@code tri}
     * (which only accepts static ints and so cannot size itself from an ARRAY-typed input).
     */
    static SDVariable causalBias(SameDiff sameDiff, DataType dataType, SDVariable seqQ, SDVariable seqKV) {
        SDVariable seqQF = seqQ.castTo(dataType);
        SDVariable seqKVF = seqKV.castTo(dataType);
        SDVariable zero = sameDiff.constant(Nd4j.scalar(dataType, 0.0));
        SDVariable one = sameDiff.constant(Nd4j.scalar(dataType, 1.0));
        SDVariable causalOffset = sameDiff.math().max(zero, seqKVF.sub(seqQF));
        SDVariable rowIdx = sameDiff.expandDims(sameDiff.range(zero, seqQF, one, dataType), 1);   // [seqQ,1]
        SDVariable colIdx = sameDiff.expandDims(sameDiff.range(zero, seqKVF, one, dataType), 0);  // [1,seqKV]
        SDVariable allowed = rowIdx.add(causalOffset).gte(colIdx).castTo(dataType);                // [seqQ,seqKV]
        return allowed.rsub(1.0).mul(-3.4028235e+38);
    }
}
