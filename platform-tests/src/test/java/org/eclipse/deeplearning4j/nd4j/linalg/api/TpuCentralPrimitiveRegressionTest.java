/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Real-device regressions for the shared programs, not a source/admission census. */
@Tag(TagNames.TPU)
public class TpuCentralPrimitiveRegressionTest {
    private enum Function {
        SINH, COSH, ERF, ERFC
    }

    @ParameterizedTest
    @EnumSource(Function.class)
    void sharedTranscendentalsExecuteAndReplay(Function function) throws Exception {
        requireTpu();
        float[] values = {-2.0f, -1.0f, -0.5f, -0.0f, 0.5f, 1.0f, 2.0f};
        Map<String, INDArray> feed = Collections.singletonMap("input", Nd4j.createFromArray(values));
        // The lane is held to native's value for the same graph (ADR-0184 decision 5): native's bits, or the bound
        // the central catalog declares for the row on the StableHLO engine.
        SameDiff nativeGraph = transcendentalGraph(function);
        nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        INDArray expected = nativeGraph.output(feed, "output").get("output").dup();
        SameDiff graph = transcendentalGraph(function);
        graph.setGraphExecutionMode(GraphExecutionMode.TPU);
        for (int replay = 0; replay < 5; ++replay) {
            INDArray actual = graph.output(feed, "output").get("output");
            assertEquals(DataType.FLOAT, actual.dataType());
            assertEquals(values.length, actual.length());
            KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.TPU,
                    Collections.singletonList(function.name().toLowerCase(Locale.ROOT)),
                    function + " replay " + replay + " vs native SLOT_BY_SLOT", expected, actual);
            if (function == Function.SINH || function == Function.ERF)
                assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(actual.getFloat(3)),
                        "The shared function must retain the sign of zero");
        }
        assertTpuReplay(graph);
    }

    private static SameDiff transcendentalGraph(Function function) {
        SameDiff graph = SameDiff.create();
        SDVariable input = graph.placeHolder("input", DataType.FLOAT, 7);
        switch (function) {
            case SINH: graph.math().sinh("output", input); break;
            case COSH: graph.math().cosh("output", input); break;
            case ERF: graph.math().erf("output", input); break;
            case ERFC: graph.math().erfc("output", input); break;
            default: throw new AssertionError(function);
        }
        graph.setOutputs("output");
        return graph;
    }

    @Test
    void matmulEpilogueScalarsAreBoundOnEveryReplay() throws Exception {
        requireTpu();
        SameDiff graph = scaledMatmul(2.5, 1.5);
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("y", Nd4j.createFromArray(1.0f, 0.0f, 0.0f, 1.0f).reshape(2, 2));
        for (int replay = 1; replay <= 5; ++replay) {
            inputs.put("x", Nd4j.createFromArray((float) replay, 2.0f, 3.0f, 4.0f).reshape(2, 2));
            INDArray actual = graph.output(inputs, "output").get("output");
            float[] expected = {2.5f * replay, 5.0f, 7.5f, 10.0f};
            for (int i = 0; i < expected.length; ++i)
                assertEquals(expected[i], actual.getFloat(i), 0.0f,
                        "alpha/beta must use the central fresh-output epilogue, replay " + replay);
        }
        assertTpuReplay(graph);
    }

    @Test
    void overflowingBetaIsNotSimplifiedToZero() throws Exception {
        requireTpu();
        SameDiff graph = scaledMatmul(1.0, 1e300);
        INDArray identity = Nd4j.createFromArray(1.0f, 0.0f, 0.0f, 1.0f).reshape(2, 2);
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", identity);
        inputs.put("y", identity);
        for (int replay = 0; replay < 5; ++replay) {
            INDArray actual = graph.output(inputs, "output").get("output");
            for (int i = 0; i < 4; ++i)
                assertTrue(Float.isNaN(actual.getFloat(i)),
                        "AccT(beta) is infinity, so beta * fresh +0 is NaN, element " + i);
        }
        assertTpuReplay(graph);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16"})
    void orderedReductionKeepsFloatAccumulator(DataType storage) throws Exception {
        requireTpu();
        float large = storage == DataType.HALF ? 2048.0f : 256.0f;
        INDArray data = Nd4j.createFromArray(large, 1.0f, 1.0f, -large, 1.0f, 1.0f, 1.0f, 1.0f,
                1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f).castTo(storage).reshape(2, 8);
        SameDiff graph = SameDiff.create();
        graph.placeHolder("input", storage, 2, 8).sum("output", 1);
        graph.setOutputs("output");
        graph.setGraphExecutionMode(GraphExecutionMode.TPU);
        for (int replay = 0; replay < 5; ++replay) {
            INDArray actual = graph.output(Collections.singletonMap("input", data), "output").get("output");
            assertEquals(storage, actual.dataType());
            assertEquals(2, actual.length());
            assertEquals(6.0, actual.getDouble(0), 0.0, "Do not fold in the narrow storage type");
            assertEquals(36.0, actual.getDouble(1), 0.0);
        }
        assertTpuReplay(graph);
    }

    @Test
    void eagerMatmulReadsCallerSuppliedOutputForBeta() {
        requireTpu();
        INDArray x = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f).reshape(2, 2);
        INDArray identity = Nd4j.createFromArray(1.0f, 0.0f, 0.0f, 1.0f).reshape(2, 2);
        INDArray output = Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f).reshape(2, 2);
        Nd4j.getExecutioner().exec(new Mmul(x, identity, output, 2.0, 0.5, MMulTranspose.allFalse()));
        float[] first = {7.0f, 14.0f, 21.0f, 28.0f};
        for (int i = 0; i < first.length; ++i)
            assertEquals(first[i], output.getFloat(i), 0.0f, "beta must read the actual supplied C");
        Nd4j.getExecutioner().exec(new Mmul(x, identity, output, 2.0, 0.5, MMulTranspose.allFalse()));
        float[] second = {5.5f, 11.0f, 16.5f, 22.0f};
        for (int i = 0; i < second.length; ++i)
            assertEquals(second[i], output.getFloat(i), 0.0f, "eager beta must read the current C on each call");
    }

    private SameDiff scaledMatmul(double alpha, double beta) {
        SameDiff graph = SameDiff.create();
        SDVariable x = graph.placeHolder("x", DataType.FLOAT, 2, 2);
        SDVariable y = graph.placeHolder("y", DataType.FLOAT, 2, 2);
        SDVariable output = new Mmul(graph, x, y, alpha, beta, false, false).outputVariable();
        graph.updateVariableNameAndReference(output, "output");
        graph.setOutputs("output");
        graph.setGraphExecutionMode(GraphExecutionMode.TPU);
        return graph;
    }

    private void assertTpuReplay(SameDiff graph) {
        assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("TPU"),
                "Must compile the central program on TPU, not supply or host execution");
        DspPlanAssertions.assertSegmentReplayCountAtLeast(graph, 0, 2, "central StableHLO primitives");
    }

    private void requireTpu() {
        Nd4jBackend backend = RegisteredBackends.require("org.nd4j.linalg.jtpu.JTpuBackend",
                "Run with the nd4j-tpu artifact and the test-tpu profile");
        assumeTrue(backend.canRun(), "No addressable TPU PJRT device is available");
    }
}
