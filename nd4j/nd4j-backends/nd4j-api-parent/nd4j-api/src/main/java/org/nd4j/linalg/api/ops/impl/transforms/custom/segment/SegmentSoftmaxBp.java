/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.transforms.custom.segment;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentSumBp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Backward pass for {@link SegmentSoftmax}.
 *
 * <p>C++ op name: {@code segment_softmax_bp}
 */
public class SegmentSoftmaxBp extends DynamicCustomOp {

    public SegmentSoftmaxBp() {}

    public SegmentSoftmaxBp(SameDiff sd,
                              SDVariable logits,
                              SDVariable segmentIds,
                              SDVariable fwdOut,
                              SDVariable gradOut,
                              long K) {
        super(sd, new SDVariable[]{logits, segmentIds, fwdOut, gradOut}, false);
        addIArgument(K);
    }

    @Override
    public String opName() { return "segment_softmax_bp"; }

    @Override
    public int getNumOutputs() { return 1; }

    /**
     * Native: dLogits[i,f] = out[i,f] * (gradOut[i,f] - dot_s), dot_s = segment_sum(gradOut*out)[s]
     * broadcast back to row i; {@code logits} is never read (only {@code out}=fwdOut and
     * {@code gradOut} are). This is the exact per-segment analogue of SoftmaxBp's own JVP (its
     * {@code sum_axis(..., dim)} replaced by a segment_sum broadcast via segmentIds), so the
     * second-order derivation mirrors SoftmaxBp's doDiff term for term: with D = segment_sum(out*
     * gradOut) broadcast (the same quantity the forward formula above uses) and T =
     * segment_sum(g*out) broadcast for the upstream gradient g, dL/dGradOut = out*(g-T) and
     * dL/dFwdOut = g*(gradOut-D) - gradOut*T. {@code logits} and {@code segmentIds} get no gradient
     * (unread / index-typed).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable logits = arg(0);
        SDVariable segmentIds = arg(1);
        SDVariable out = arg(2);
        SDVariable gradOut = arg(3);
        SDVariable g = i_v.get(0);

        SDVariable segSumOutGradOut = new SegmentSum(sameDiff, out.mul(gradOut), segmentIds).outputVariable();
        SDVariable d = new SegmentSumBp(sameDiff, out, segmentIds, segSumOutGradOut).outputVariables()[0];

        SDVariable segSumGOut = new SegmentSum(sameDiff, g.mul(out), segmentIds).outputVariable();
        SDVariable t = new SegmentSumBp(sameDiff, out, segmentIds, segSumGOut).outputVariables()[0];

        SDVariable dLogits = sameDiff.zerosLike(logits);
        SDVariable dSegmentIds = sameDiff.zerosLike(segmentIds);
        SDVariable dOut = g.mul(gradOut.sub(d)).sub(gradOut.mul(t));
        SDVariable dGradOut = out.mul(g.sub(t));

        return Arrays.asList(dLogits, dSegmentIds, dOut, dGradOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Collections.singletonList(dataTypes.get(0));
    }
}
