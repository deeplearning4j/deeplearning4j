/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * The row-index chain the CSR semiring gradients build ({@code CsrSpmvSemiring.doDiff}): every nonzero position is
 * mapped to its row from the row pointers alone, so the whole chain reads constants only, and its result indexes a
 * gather of the upstream gradient. Each execution of one graph (warm-up, capture, replay) must produce the same row
 * indices and the same routed gradient, whether or not the chain's intermediates are requested.
 */
public class CsrRowIndexPlanReplayTest extends BaseNd4jTestWithBackends {
    private static final int EXECUTIONS = 4;
    private static final long ROWS = 2;

    @Override
    public char ordering() {
        return 'c';
    }

    private static SameDiff rowIndexGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.createFromArray(new double[]{2.0, 3.0}));
        SDVariable dY = sd.var("dY", Nd4j.createFromArray(new double[]{5.0, 7.0}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 1, 2}));
        SDVariable positions = sd.range(sd.constant(Nd4j.scalar(0L)), sd.sizeAt(values, 0),
                sd.constant(Nd4j.scalar(1L)), rowPtr.dataType()).reshape(-1, 1).rename("positions");
        SDVariable rowEnds = sd.gather(rowPtr, sd.range(1, ROWS + 1, 1, rowPtr.dataType()), 0)
                .reshape(1, -1).rename("rowEnds");
        SDVariable rowIndices = positions.gte(rowEnds).castTo(DataType.INT64).sum(1).rename("rowIndices");
        sd.gather(dY, rowIndices, 0).mul(values).rename("routed");
        return sd;
    }

    @Test
    public void routedGradientIsStableAcrossExecutions() {
        SameDiff sd = rowIndexGraph();
        for (int execution = 0; execution < EXECUTIONS; execution++) {
            Map<String, INDArray> out = sd.output(Collections.<String, INDArray>emptyMap(), "routed");
            assertArrayEquals(new double[]{10.0, 21.0}, out.get("routed").dup().data().asDouble(), 0.0,
                    "routed gradient, execution " + execution);
        }
    }

    @Test
    public void rowIndexChainIsStableAcrossExecutions() {
        SameDiff sd = rowIndexGraph();
        for (int execution = 0; execution < EXECUTIONS; execution++) {
            Map<String, INDArray> out = sd.output(Collections.<String, INDArray>emptyMap(),
                    "positions", "rowEnds", "rowIndices", "routed");
            assertArrayEquals(new long[]{0, 1}, out.get("positions").dup().data().asLong(),
                    "positions, execution " + execution);
            assertArrayEquals(new long[]{1, 2}, out.get("rowEnds").dup().data().asLong(),
                    "rowEnds, execution " + execution);
            assertArrayEquals(new long[]{0, 1}, out.get("rowIndices").dup().data().asLong(),
                    "rowIndices, execution " + execution);
            assertArrayEquals(new double[]{10.0, 21.0}, out.get("routed").dup().data().asDouble(), 0.0,
                    "routed gradient, execution " + execution);
        }
    }
}
