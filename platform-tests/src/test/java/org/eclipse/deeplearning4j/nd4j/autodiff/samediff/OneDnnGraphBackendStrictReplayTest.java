/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Tag(TagNames.FULL_CI)
@DisplayName("Strict oneDNN Graph backend")
class OneDnnGraphBackendStrictReplayTest {

    private SameDiff reference;
    private SameDiff oneDnn;

    @BeforeEach
    void setUp() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "strict oneDNN tests require the CPU/native backend");
        assumeTrue(Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN"),
                "strict oneDNN tests require a build with the oneDNN Graph API");
        Nd4j.getRandom().setSeed(12345);
    }

    @AfterEach
    void tearDown() {
        if (oneDnn != null) oneDnn.close();
        if (reference != null) reference.close();
    }

    private static SameDiff graph(GraphExecutionMode mode, INDArray weights, INDArray bias) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
        SDVariable weight = sd.var("weight", weights);
        SDVariable biasVariable = sd.var("bias", bias);
        SDVariable product = sd.mmul("product", input, weight);
        SDVariable biased = product.add("biased", biasVariable);
        sd.nn().relu("out", biased, 0.0);
        sd.setOutputs("out");
        sd.setGraphExecutionMode(mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static Map<String, INDArray> inputs(INDArray input) {
        Map<String, INDArray> values = new LinkedHashMap<>();
        values.put("input", input);
        return values;
    }

    @Test
    @DisplayName("canonical descriptor emitters preserve slot parity and own the segment")
    void strictOneDnnMatchesSlotBySlotAcrossChangingInputs() {
        INDArray weights = Nd4j.create(new float[]{
                0.10f, -0.20f, 0.30f,
                0.40f, 0.50f, -0.60f,
                -0.70f, 0.80f, 0.90f,
                1.00f, -1.10f, 1.20f
        }, 4, 3);
        INDArray bias = Nd4j.create(new float[]{0.25f, -0.50f, 0.75f}, 1, 3);
        reference = graph(GraphExecutionMode.SLOT_BY_SLOT, weights.dup(), bias.dup());
        oneDnn = graph(GraphExecutionMode.ONEDNN, weights.dup(), bias.dup());

        INDArray input = Nd4j.create(DataType.FLOAT, 2, 4);
        for (int step = 0; step < 8; step++) {
            input.assign((step + 1) * 0.125);
            INDArray expected = reference.output(inputs(input), "out").get("out");
            INDArray actual = oneDnn.output(inputs(input), "out").get("out");
            KernelCatalogComparison.assertContractionBound(LaneUnderTest.ONEDNN_GRAPH, DataType.FLOAT,
                    "oneDNN mismatch at step " + step + " expected=" + expected + " actual=" + actual,
                    input, weights, 1.0, expected, actual, bias.broadcast(2, 3));
        }

        DspHandle handle = oneDnn.dsp();
        assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled");
        assertTrue(handle.graphExecutionMode() == GraphExecutionMode.ONEDNN,
                "native mode 20 did not round-trip: " + handle.graphExecutionMode());
        assertTrue(handle.numSegments() > 0, "strict oneDNN plan has no segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OneDNN"),
                "segment was not owned by OneDNN: " + handle.segmentCompiledBackend(0));
        String audit = handle.segmentCompilationAudit(0);
        assertTrue(audit.contains("\"opName\":\"matmul\",\"wasCompiled\":true"), audit);
        assertTrue(audit.contains("\"opName\":\"add\",\"wasCompiled\":true"), audit);
        // oneDNN fuses a Maximum that follows an in-partition producer as a post-op evaluating
        // acc > 0 ? acc : 0, which differs from native relu on NaN and signed zero. The delegation lane
        // (ADR-0184) neither supplies relu as a native region nor runs it natively: it opens a new oneDNN
        // graph island at the relu, whose input is then a partition input, so the relu compiles to a
        // partition of its own and matches native on every NaN and tie.
        assertTrue(audit.contains("\"opName\":\"relu\",\"wasCompiled\":true"), audit);
        assertFalse(audit.contains("\"wasCompiled\":false"), audit);
        assertFalse(audit.contains("NativeSlotRegion"), audit);
        assertFalse(audit.contains("\"isNativeHandled\":true"), audit);
    }

    private static SameDiff alphaBetaMatmulGraph(GraphExecutionMode mode, INDArray weights, INDArray bias,
                                                  double alpha, double beta) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
        SDVariable weight = sd.var("weight", weights);
        SDVariable biasVariable = sd.var("bias", bias);
        // alpha (when finite) is ALWAYS admissible through the composed epilogue
        // (OneDnnGraphEmitterCatalog.cpp's matmulArgsPrecheck: "alpha itself needs no
        // further precheck decision... it is always admissible through the composed
        // epilogue") -- MatMul -> Multiply(alpha), never a NativeSlotRegion supply, for
        // any finite alpha. See strictOneDnnComposesAlphaScaledMatmulInsideOwnedSegment
        // below, which exercises exactly this path.
        SDVariable product = new Mmul(sd, input, weight, alpha, beta, false, false).outputVariable();
        product.add("out", biasVariable);
        sd.setOutputs("out");
        sd.setGraphExecutionMode(mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        float[] expectedData = expected.dup().data().asFloat();
        float[] actualData = actual.dup().data().asFloat();
        assertTrue(expectedData.length == actualData.length,
                context + ": length mismatch expected=" + expectedData.length + " actual=" + actualData.length);
        for (int i = 0; i < expectedData.length; i++) {
            int expectedBits = Float.floatToRawIntBits(expectedData[i]);
            int actualBits = Float.floatToRawIntBits(actualData[i]);
            assertTrue(expectedBits == actualBits,
                    context + ": element " + i + " not bit-identical: expected=" + expectedData[i]
                            + " (0x" + Integer.toHexString(expectedBits) + ") actual=" + actualData[i]
                            + " (0x" + Integer.toHexString(actualBits) + ")");
        }
    }

    /**
     * An alpha-scaled matmul composes into the owned oneDNN Graph segment rather than being
     * admitted as a plan-owned {@code NativeSlotRegion} supply.
     * {@code OneDnnGraphEmitterCatalog.cpp}'s {@code matmulArgsPrecheck} admits any
     * finite alpha unconditionally ("alpha itself needs no further precheck decision...
     * it is always admissible through the composed epilogue"): {@code OneDnnGraphBackend.cpp}'s
     * {@code buildGraph} composes it as {@code MatMul -> Multiply(alpha)}, a second oneDNN
     * Graph op fused into the same partition, never a native supply. The add consuming the
     * matmul's output stays mapped/emitted by this same segment, so the segment as a whole
     * is still owned by OneDNN.
     *
     * <p>Because the slot is composed rather than supplied, correctness is checked against a
     * measured bound rather than raw-bit equality against the {@code SLOT_BY_SLOT} baseline:
     * ADR-0141 classifies matmul as CONTRACT ("matmul contract, epilogue MAP"), which allows a
     * measured bound for its epilogue rather than requiring proven bit-exactness, exactly
     * like {@code OneDnnGraphKernelExprLaneParityTest#matmulAlphaEpilogueComposesWithMeasuredBound}
     * (same file family, single-shot variant of this per-step replay check). The audit
     * assertions mirror that test's pattern: no {@code "wasCompiled":false} entry
     * (the slot stayed compiled, not a fallback) and no {@code NativeSlotRegion} entry (the
     * slot composed into the oneDNN graph, it did not fall back to a native supply).
     */
    @Test
    @DisplayName("alpha-scaled matmul composes into the owned segment, it is not supplied (explicit ONEDNN)")
    void strictOneDnnComposesAlphaScaledMatmulInsideOwnedSegment() {
        INDArray weights = Nd4j.create(new float[]{
                0.10f, -0.20f, 0.30f,
                0.40f, 0.50f, -0.60f,
                -0.70f, 0.80f, 0.90f,
                1.00f, -1.10f, 1.20f
        }, 4, 3);
        INDArray bias = Nd4j.create(new float[]{0.25f, -0.50f, 0.75f}, 1, 3);
        double alpha = 2.0;
        double beta = 0.0;

        reference = alphaBetaMatmulGraph(GraphExecutionMode.SLOT_BY_SLOT, weights.dup(), bias.dup(), alpha, beta);
        oneDnn = alphaBetaMatmulGraph(GraphExecutionMode.ONEDNN, weights.dup(), bias.dup(), alpha, beta);

        INDArray input = Nd4j.create(DataType.FLOAT, 2, 4);
        INDArray expected = null;
        INDArray actual = null;
        for (int step = 0; step < 8; step++) {
            input.assign((step + 1) * 0.125);
            expected = reference.output(inputs(input), "out").get("out");
            actual = oneDnn.output(inputs(input), "out").get("out");
            // The vendor matmul folds K in its own order: the oneDNN Graph lane's DECLARED contraction ULP
            // (ADR-0184 decision 5) is the one special case (the product scaled by alpha, plus the bias addend).
            KernelCatalogComparison.assertContractionBound(LaneUnderTest.ONEDNN_GRAPH, DataType.FLOAT,
                    "alpha-scaled matmul against the SLOT_BY_SLOT baseline at step " + step, input, weights, alpha,
                    expected, actual, bias.broadcast(2, 3));
        }

        DspHandle handle = oneDnn.dsp();
        assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled");
        assertTrue(handle.numSegments() > 0, "strict oneDNN plan has no segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OneDNN"),
                "segment was not owned by OneDNN: " + handle.segmentCompiledBackend(0));
        String audit = handle.segmentCompilationAudit(0);
        assertFalse(audit.contains("\"wasCompiled\":false"),
                "alpha-scaled matmul fell back to native execution instead of composing into the "
                        + "oneDNN graph. Audit: " + audit);
        assertFalse(audit.contains("NativeSlotRegion"),
                "alpha-scaled matmul executed as a NativeSlotRegion instead of the composed oneDNN "
                        + "partition -- matmulArgsPrecheck's alpha admission did not take effect. Audit: "
                        + audit);
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    /**
     * oneDNN Graph's Reduce* ops fold values and return no position ({@code ExprOp::REDUCE_POSITION} is explicitly
     * rejected on the oneDNN Graph lane, while {@code mean} is now admitted via {@code TensorOp::REDUCE}).
     * ADR-0184: a delegation lane supplies no native region and runs no op natively, so under the strict
     * {@code GraphExecutionMode.ONEDNN} (unsupported ranges fail closed rather than switching backends) the plan
     * fails with a lowering error naming no fallback, and under AUTO the central dispatcher runs the op on another
     * lane or as the native op, in a segment of its own.
     */
    @Test
    @DisplayName("argmax (a position-returning reduction off the oneDNN Graph op list) fails closed under strict ONEDNN")
    void strictOneDnnFailsClosedForAReductionOffTheVendorList() {
        oneDnn = SameDiff.create();
        SDVariable input = oneDnn.placeHolder("input", DataType.FLOAT, 2, 4);
        oneDnn.argmax("out", input, 1);
        oneDnn.setOutputs("out");
        oneDnn.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
        oneDnn.setDspAutoCompileEnabled(true);
        oneDnn.setDspNativeAutoCompileEnabled(true);
        INDArray value = Nd4j.createFromArray(new float[][]{{1f, 3f, 2f, 0f}, {4f, 2f, 5f, 1f}});

        RuntimeException failure = assertThrows(RuntimeException.class, () -> {
            for (int execution = 0; execution < 4; execution++) oneDnn.output(inputs(value), "out");
        }, "strict ONEDNN must fail closed for a reduction the lane does not list, never run it natively");
        String message = failureMessage(failure);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit")
                        || message.contains("position"),
                "the failure must identify the missing lowering, not an unrelated error: " + message);
    }

    @Test
    @DisplayName("argmax (a position-returning reduction off the oneDNN Graph op list) runs on another lane under AUTO, never as a supply")
    void autoRunsAReductionOffTheVendorListOutsideOneDnn() {
        oneDnn = SameDiff.create();
        SDVariable input = oneDnn.placeHolder("input", DataType.FLOAT, 2, 4);
        oneDnn.argmax("out", input, 1);
        oneDnn.setOutputs("out");
        oneDnn.setGraphExecutionMode(GraphExecutionMode.AUTO);
        oneDnn.setDspAutoCompileEnabled(true);
        oneDnn.setDspNativeAutoCompileEnabled(true);
        INDArray value = Nd4j.createFromArray(new float[][]{{1f, 3f, 2f, 0f}, {4f, 2f, 5f, 1f}});
        INDArray expected = Nd4j.createFromArray(new long[]{1L, 2L});

        INDArray out = null;
        for (int execution = 0; execution < 4; execution++) {
            out = oneDnn.output(inputs(value), "out").get("out");
        }
        KernelCatalogComparison.assertBitExact("argmax value is wrong: expected=" + expected + " actual=" + out, out, expected);

        DspHandle handle = oneDnn.dsp();
        for (int s = 0; s < handle.numSegments(); s++) {
            String backend = handle.segmentCompiledBackend(s);
            assertFalse(backend != null && backend.contains("OneDNN"),
                    "the oneDNN Graph lane does not list argmax, so it must not own segment " + s + ": " + backend);
            String audit = handle.segmentCompilationAudit(s);
            assertFalse(audit != null && audit.contains("OneDNN") && audit.contains("\"isNativeHandled\":true"),
                    "a delegation lane supplies no native region: " + audit);
        }
    }

    @Test
    @DisplayName("segment invalidation clears and rebuilds the owned oneDNN artifact")
    void strictOneDnnRebuildsAfterPublicInvalidation() {
        INDArray weights = Nd4j.ones(DataType.FLOAT, 4, 3).muli(0.25);
        INDArray bias = Nd4j.ones(DataType.FLOAT, 1, 3).muli(0.5);
        oneDnn = graph(GraphExecutionMode.ONEDNN, weights, bias);
        INDArray input = Nd4j.ones(DataType.FLOAT, 2, 4);
        INDArray before = null;
        for (int execution = 0; execution < 6; execution++) {
            before = oneDnn.output(inputs(input), "out").get("out").dup();
        }

        DspHandle handle = oneDnn.dsp();
        handle.invalidateSegmentCache(0);
        // The call that first recompiles after invalidate only warms up and compiles the
        // segment (NativeDynamicShapePlan_segments.cpp's invocationSatisfiedByWarmup); it does
        // not itself run the rebuilt lane. Settle on a call proven to have actually executed
        // the rebuilt segment before comparing its output against the pre-invalidate baseline.
        INDArray after = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> oneDnn.output(inputs(input), "out").get("out"),
                "strictOneDnnRebuildsAfterPublicInvalidation");
        KernelCatalogComparison.assertBitExact("rebuild changed result: before=" + before + " after=" + after, before, after);
        assertTrue(handle.segmentCompiledBackend(0).contains("OneDNN"),
                "segment was not rebuilt by OneDNN");
    }

    @Test
    @DisplayName("same-shape plans do not share mutable oneDNN artifacts")
    void strictOneDnnArtifactsArePlanOwned() {
        INDArray firstWeights = Nd4j.ones(DataType.FLOAT, 4, 3).muli(0.1);
        INDArray secondWeights = Nd4j.ones(DataType.FLOAT, 4, 3).muli(0.9);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 3);
        oneDnn = graph(GraphExecutionMode.ONEDNN, firstWeights, bias.dup());
        SameDiff second = graph(GraphExecutionMode.ONEDNN, secondWeights, bias.dup());
        try {
            INDArray input = Nd4j.ones(DataType.FLOAT, 2, 4);
            double firstSum = 0.0;
            double secondSum = 0.0;
            for (int execution = 0; execution < 8; execution++) {
                firstSum = oneDnn.output(inputs(input), "out").get("out")
                        .sumNumber().doubleValue();
                secondSum = second.output(inputs(input), "out").get("out")
                        .sumNumber().doubleValue();
            }
            assertTrue(Math.abs(firstSum - secondSum) > 1.0,
                    "same-shape plans cross-hit mutable state: " + firstSum + " vs " + secondSum);
            assertTrue(oneDnn.dsp().segmentCompiledBackend(0).contains("OneDNN"));
            assertTrue(second.dsp().segmentCompiledBackend(0).contains("OneDNN"));
        } finally {
            second.close();
        }
    }

    private static SameDiff mixedDtypeMappedRangeGraph(GraphExecutionMode mode) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
        SDVariable weight = sd.var("weight", Nd4j.ones(DataType.FLOAT, 4, 3).muli(0.2));
        SDVariable bias = sd.var("bias", Nd4j.ones(DataType.FLOAT, 1, 3).muli(0.1));
        SDVariable product = sd.mmul("product", input, weight);
        SDVariable biased = product.add("biased", bias);
        sd.nn().relu(biased, 0.0).rename("mapped");

        SDVariable longInput = sd.placeHolder("longInput", DataType.INT64, 2, 4);
        sd.math().add(longInput, longInput).rename("int64Out");

        SDVariable doubleInput = sd.placeHolder("doubleInput", DataType.DOUBLE, 2, 4);
        sd.math().sqrt(doubleInput).rename("doubleOut");

        sd.setOutputs("mapped", "int64Out", "doubleOut");
        sd.setGraphExecutionMode(mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static Map<String, INDArray> mixedDtypeInputs() {
        Map<String, INDArray> values = new LinkedHashMap<>();
        values.put("input", Nd4j.ones(DataType.FLOAT, 2, 4));
        values.put("longInput",
                Nd4j.createFromArray(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L).reshape(2, 4).castTo(DataType.INT64));
        values.put("doubleInput", Nd4j.ones(DataType.DOUBLE, 2, 4).muli(4.0));
        return values;
    }

    /**
     * oneDNN Graph has no 64-bit integer or double data type: an INT64 slot and a DOUBLE slot are not on this
     * lane's vendor op list at all (bindTypes declines the compute type), and ADR-0184 forbids a delegation lane to
     * carry them as a native region. Under the strict {@code GraphExecutionMode.ONEDNN} (unsupported ranges fail
     * closed rather than switching backends) a plan holding such a slot therefore fails with a lowering error --
     * and never reaches {@code makeLT}'s {@code data_type::undef} throw, because the slot is declined before any
     * graph is built.
     */
    @Test
    @DisplayName("INT64 and DOUBLE slots are off the oneDNN Graph op list: a plan holding one fails closed (strict)")
    void strictOneDnnFailsClosedForUnrepresentableDtypes() {
        oneDnn = mixedDtypeMappedRangeGraph(GraphExecutionMode.ONEDNN);
        Map<String, INDArray> values = mixedDtypeInputs();
        RuntimeException failure = assertThrows(RuntimeException.class, () -> {
            for (int execution = 0; execution < 4; execution++)
                oneDnn.output(values, "mapped", "int64Out", "doubleOut");
        }, "strict ONEDNN must fail closed for an INT64 / DOUBLE slot, never supply it natively");
        String message = failureMessage(failure);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                "the failure must identify the missing lowering, not an unrelated error: " + message);
    }

    /**
     * The same graph under AUTO: the FLOAT chain stays on the oneDNN Graph lane where it is admitted, and the
     * INT64 and DOUBLE slots run on another lane or as the native op, in segments of their own -- results
     * correct, and no segment of the plan carries a native region supplied by the oneDNN lane.
     */
    @Test
    @DisplayName("INT64 and DOUBLE slots run outside the oneDNN Graph lane under AUTO, never as a supply")
    void autoRunsUnrepresentableDtypesOutsideTheOneDnnLane() {
        oneDnn = mixedDtypeMappedRangeGraph(GraphExecutionMode.AUTO);
        Map<String, INDArray> values = mixedDtypeInputs();
        INDArray expectedInt64 = values.get("longInput").mul(2);
        INDArray expectedDouble = Nd4j.ones(DataType.DOUBLE, 2, 4).muli(2.0);
        for (int execution = 0; execution < 4; execution++) {
            Map<String, INDArray> out = oneDnn.output(values, "mapped", "int64Out", "doubleOut");
            assertTrue(out.get("mapped").sumNumber().doubleValue() > 0.0, "mapped output is degenerate");
            assertArrayEquals(expectedInt64.data().asLong(), out.get("int64Out").data().asLong(),
                    "INT64 slot result wrong: " + out.get("int64Out"));
            KernelCatalogComparison.assertBitExact("DOUBLE slot result wrong: " + out.get("doubleOut"), out.get("doubleOut"), expectedDouble);
        }
        DspHandle handle = oneDnn.dsp();
        for (int s = 0; s < handle.numSegments(); s++) {
            String backend = handle.segmentCompiledBackend(s);
            String audit = handle.segmentCompilationAudit(s);
            if (backend != null && backend.contains("OneDNN")) {
                assertFalse(audit.contains("\"isNativeHandled\":true") || audit.contains("NativeSlotRegion"),
                        "a delegation lane supplies no native region (segment " + s + "): " + audit);
            }
        }
    }
}
