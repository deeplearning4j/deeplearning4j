/*
 * Copyright (c) 2026 Eclipse Foundation
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CPU-MLIR lane has two expansions of one primitive declaration
 * (CpuKernelExprMetadata.h): the compiler-free metadata tables production admission reads,
 * and the compiler tables that emit. Every CPU-MLIR segment analysis in a compiler build runs
 * both admissions on the same rows (cpuCompilerAdmissionDrift, CpuIRBuilder.cpp
 * dispatchCpuSegment) and fails closed on any disagreement with "CPU-MLIR admission drift".
 *
 * <p>Each case pins its segments to the CPU-MLIR backend, so the analysis is guaranteed to run.
 * The test asserts no drift was reported, then the lane-ran verdict the case expects: an
 * admitted row is compiled by "MLIR CPU JIT" and matches helpers-off native bit for bit. The
 * prefix-scan case is the regression the metadata lane's Value/Index type space caused
 * (admitScan declined every scan in both builds).
 */
@Tag("dsp")
class CpuMlirMetadataCompilerAdmissionParityTest {
    private static final String MLIR = "MLIR CPU JIT";
    private static final String DRIFT = "CPU-MLIR admission drift";

    interface Graph {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable y);
    }

    static final class Case {
        final String name;
        final long[] shapeX;
        final long[] shapeY;
        final Graph build;

        Case(String name, long[] shapeX, long[] shapeY, Graph build) {
            this.name = name;
            this.shapeX = shapeX;
            this.shapeY = shapeY;
            this.build = build;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<Case> cases() {
        List<Case> result = new ArrayList<>();
        result.add(new Case("MAP add", new long[] {4, 6}, new long[] {4, 6}, (sd, x, y) -> x.add(y)));
        result.add(new Case("CAST float->double", new long[] {4, 6}, null, (sd, x, y) -> x.castTo(DataType.DOUBLE)));
        result.add(new Case("REDUCE sum axis 1", new long[] {4, 6}, null, (sd, x, y) -> x.sum(1L)));
        result.add(new Case("SCAN cumsum axis 1", new long[] {4, 6}, null,
                (sd, x, y) -> sd.cumsum(x, false, false, 1L)));
        result.add(new Case("MATMUL [4,6]x[6,5]", new long[] {4, 6}, new long[] {6, 5}, (sd, x, y) -> x.mmul(y)));
        return result.stream();
    }

    private static INDArray input(long[] shape, int seed) {
        INDArray values = Nd4j.linspace(DataType.FLOAT, 1.0 + seed, 1.0, shape[0] * shape[1]);
        return values.reshape('c', shape).divi(8.0f).dup('c');
    }

    private static Map<String, INDArray> placeholders(Case c) {
        Map<String, INDArray> result = new HashMap<>();
        result.put("x", input(c.shapeX, 0));
        if (c.shapeY != null) result.put("y", input(c.shapeY, 3));
        return result;
    }

    private static String graph(SameDiff sd, Case c) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, c.shapeX);
        SDVariable y = c.shapeY == null ? null : sd.placeHolder("y", DataType.FLOAT, c.shapeY);
        SDVariable out = c.build.apply(sd, x, y);
        sd.setOutputs(out.name());
        return out.name();
    }

    private static INDArray nativeReference(Case c, Map<String, INDArray> in) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            String out = graph(sd, c);
            return sd.output(in, out).get(out).dup('c');
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static String messages(Throwable failure) {
        StringBuilder text = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) text.append(t).append('\n');
        return text.toString();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void metadataAndCompilerTablesGiveTheSameVerdict(Case c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Map<String, INDArray> in = placeholders(c);
        INDArray expected = nativeReference(c, in);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            String out = graph(sd, c);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(in, out);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before the CPU-MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR);
                handle.invalidateSegmentCache(i);
            }

            INDArray actual = null;
            String failure = "";
            try {
                actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(in, out).get(out), c + ": compile on CPU-MLIR");
            } catch (RuntimeException e) {
                failure = messages(e);
            }
            StringBuilder audits = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) audits.append(handle.segmentCompilationAudit(i)).append('\n');

            // The parity verdict: the two table sets never disagreed on any analyzed range.
            assertFalse(failure.contains(DRIFT) || audits.toString().contains(DRIFT),
                    c + ": metadata and compiler tables disagree. " + failure + audits);

            // Every case here is admitted by both table sets, so the lane must have run it.
            assertEquals("", failure, c + ": CPU-MLIR declined or failed. Audit: " + audits);
            boolean compiledByMlir = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (backend != null && backend.contains(MLIR)) compiledByMlir = true;
            }
            assertTrue(compiledByMlir, c + ": no segment compiled by " + MLIR + ". Audit: " + audits);
            assertTrue(!audits.toString().contains("\"wasCompiled\":false"),
                    c + ": an op ran outside the CPU-MLIR kernel. Audit: " + audits);
            assertEquals(0, handle.lastExecSegmentsFailed(), c + ": compiled segment failed");

            assertEquals(expected.dataType(), actual.dataType(), c + ": dtype");
            assertArrayEquals(expected.shape(), actual.shape(), c + ": shape");
            // FLOAT and DOUBLE widen exactly to double, so equal doubles are equal bits.
            assertArrayEquals(expected.dup('c').data().asDouble(), actual.dup('c').data().asDouble(),
                    c + ": values (exact)");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
