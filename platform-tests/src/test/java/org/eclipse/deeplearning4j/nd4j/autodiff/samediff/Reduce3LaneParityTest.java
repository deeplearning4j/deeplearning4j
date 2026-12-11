/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0.
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
 * OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.reduce3.EqualsWithEps;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of the 8 LEGACY_REDUCE3 rows (reduce3Pair, ADR-0141 extension) across
 * every DSP KernelExpr lane that admits a two-data-stream reduction, against the eager
 * native reduce3 execution path (DSP and helpers both disabled).
 *
 * <p>Each op is driven by its own typed SameDiff op class -- {@link ManhattanDistance},
 * {@link EuclideanDistance}, {@link CosineSimilarity}, {@link Dot}, {@link EqualsWithEps},
 * {@link CosineDistance}, {@link JaccardDistance}, {@link HammingDistance} (native's
 * SimpleHammingDistance) -- never a raw-string {@code DynamicCustomOp.builder} call. Every
 * case exercises both of {@code KernelSpecOpTable.cpp}'s reduce3 signatures:
 * {@code reduce3FloatSignature} (x, y share one float type, SAME_AS_INPUT0 output) via the
 * FLOAT/DOUBLE cases, and {@code reduce3AggregateSignature} (x, y share one integer or bool
 * type, OUTPUT_AGGREGATE to an independent float output) via the INT32/BOOL cases -- over
 * FULL, per-row and per-column reduction axes, plus dedicated empty-storage and NaN-bearing
 * cases.
 *
 * <p>"MLIR CPU JIT" is forced on the CPU backend and "PTX"/"NVRTC" are forced on the CUDA
 * backend via {@link BackendPlanManager#setSegmentBackendOverride}, the same explicit-only
 * override idiom {@code MomentsCompiledLaneParityTest} uses for the sibling extras-bearing
 * MOMENTS reduction family -- {@link #CANDIDATE_LANES} lists every lane this class knows
 * about, and {@link #laneAppliesToActiveBackend} skips (never fails) a case whose lane does
 * not target the backend under test. Vulkan auto-selects its own lane instead of taking a
 * forced segment-backend override, so it is only checked for a compiled plan.
 */
class Reduce3LaneParityTest {

    private enum Op { MANHATTAN, EUCLIDEAN, COSINE_SIMILARITY, DOT, EQUALS_WITH_EPS, COSINE_DISTANCE, JACCARD, HAMMING }

    private enum Dims { FULL, ROW, COL }

    private static final List<String> CANDIDATE_LANES = List.of("MLIR CPU JIT", "PTX Template", "NVRTC");

    @FunctionalInterface
    private interface RowGraph {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y, long[] dims);
    }

    private static RowGraph graphFor(Op op) {
        switch (op) {
            case MANHATTAN: return (sd, x, y, dims) -> new ManhattanDistance(sd, x, y, dims).outputVariable();
            case EUCLIDEAN: return (sd, x, y, dims) -> new EuclideanDistance(sd, x, y, dims).outputVariable();
            case COSINE_SIMILARITY: return (sd, x, y, dims) -> new CosineSimilarity(sd, x, y, dims).outputVariable();
            case DOT: return (sd, x, y, dims) -> new Dot(sd, x, y, dims).outputVariable();
            case EQUALS_WITH_EPS: return (sd, x, y, dims) -> new EqualsWithEps(sd, x, y, dims).outputVariable();
            case COSINE_DISTANCE: return (sd, x, y, dims) -> new CosineDistance(sd, x, y, dims).outputVariable();
            case JACCARD: return (sd, x, y, dims) -> new JaccardDistance(sd, x, y, dims).outputVariable();
            case HAMMING: return (sd, x, y, dims) -> new HammingDistance(sd, x, y, dims).outputVariable();
            default: throw new IllegalStateException("unhandled op " + op);
        }
    }

    private static long[] axesFor(Dims dims) {
        switch (dims) {
            case FULL: return new long[0];
            case ROW: return new long[]{1};
            case COL: return new long[]{0};
            default: throw new IllegalStateException("unhandled dims " + dims);
        }
    }

    private static boolean laneAppliesToActiveBackend(String lane) {
        boolean cuda = Nd4j.backends().isCudaAvailable();
        if (lane.equals("MLIR CPU JIT")) return !cuda;
        return cuda; // PTX, NVRTC
    }

    /** The native identity string each row's {@code addTraits()}/compile audit reports under. */
    private static String opNameFor(Op op) {
        switch (op) {
            case MANHATTAN: return "manhattan";
            case EUCLIDEAN: return "euclidean";
            case COSINE_SIMILARITY: return "cosinesimilarity";
            case DOT: return "dot";
            case EQUALS_WITH_EPS: return "equals_with_eps";
            case COSINE_DISTANCE: return "cosinedistance";
            case JACCARD: return "jaccarddistance";
            case HAMMING: return "hammingdistance";
            default: throw new IllegalStateException("unhandled op " + op);
        }
    }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (Op op : Op.values()) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.INT32, DataType.BOOL}) {
                for (Dims dims : Dims.values()) {
                    for (String lane : CANDIDATE_LANES) {
                        cases.add(Arguments.of(op, dtype, dims, lane, 4L, 37L));
                    }
                }
            }
        }
        return cases.build();
    }

    static Stream<Arguments> opsAndLanes() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (Op op : Op.values())
            for (String lane : CANDIDATE_LANES)
                cases.add(Arguments.of(op, lane));
        return cases.build();
    }

    private static SameDiff graph(Op op, DataType dtype, Dims dims, long rows, long cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, rows, cols);
        SDVariable y = sd.placeHolder("y", dtype, rows, cols);
        SDVariable out = graphFor(op).build(sd, x, y, axesFor(dims));
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * x, y pairs that mix exact ties, near-ties (within EqualsWithEps's default epsilon) and
     * clearly distinct elements, over both the float and the integer/bool domain -- a row
     * whose indicator-style accumulator (EqualsWithEps's PROD fold, HammingDistance's
     * SUM-of-mismatch fold) only ever saw one branch would not actually exercise the combine
     * shapes that {@code decodeCombineMonoid}, {@code validateSignature}, and
     * {@code KernelSpec::validate} are responsible for validating. {@code withNaN} overrides
     * the float case with a NaN-bearing pattern
     * instead (only meaningful for FLOAT/DOUBLE).
     */
    private static INDArray[] operands(DataType dtype, long rows, long cols, boolean withNaN) {
        INDArray x = Nd4j.create(dtype, rows, cols);
        INDArray y = Nd4j.create(dtype, rows, cols);
        long n = rows * cols;
        for (long i = 0; i < n; ++i) {
            if (withNaN) {
                double xv = (i % 5 == 0) ? Double.NaN : 1.0 + i * 0.1;
                double yv = (i % 7 == 0) ? Double.NaN : xv;
                x.putScalar(i, xv);
                y.putScalar(i, yv);
            } else if (dtype.isFPType()) {
                double xv = 1.0 + (i % 13) * 0.0625;
                double yv = (i % 4 == 0) ? xv : (i % 4 == 1) ? xv + 1e-7 : xv + 0.75 + (i % 5) * 0.1;
                x.putScalar(i, xv);
                y.putScalar(i, yv);
            } else if (dtype == DataType.BOOL) {
                x.putScalar(i, i % 2 == 0 ? 1.0 : 0.0);
                y.putScalar(i, i % 3 == 0 ? 1.0 : 0.0);
            } else {
                x.putScalar(i, (double) (i % 7));
                y.putScalar(i, (double) ((i % 4 == 0) ? (i % 7) : (i % 5)));
            }
        }
        return new INDArray[]{x, y};
    }

    private static void equalBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertArrayEquals(expected.shape(), actual.shape(), context);
        if (expected.isEmpty()) {
            assertTrue(actual.isEmpty(), context);
            return; // Empty arrays have no buffer bytes, not even a zero-byte backing pointer.
        }
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            assertArrayEquals(e.data().asBytes(), a.data().asBytes(), context);
        }
    }

    private void runCase(Op op, DataType dtype, Dims dims, String lane, long rows, long cols, boolean withNaN,
                          String context) {
        Environment env = Nd4j.getEnvironment();
        boolean oldHelpers = env.helpersAllowed();
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean vulkan = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        try {
            INDArray[] xy = operands(dtype, rows, cols, withNaN);
            try (INDArray x = xy[0]; INDArray y = xy[1]) {
                Map<String, INDArray> feeds = Map.of("x", x, "y", y);

                InferenceSession.setDynamicShapePlanEnabled(false);
                env.allowHelpers(false);
                INDArray expected;
                try (SameDiff eager = graph(op, dtype, dims, rows, cols)) {
                    expected = eager.output(feeds, "out").get("out").dup();
                }
                try {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    env.allowHelpers(true);
                    try (SameDiff sd = graph(op, dtype, dims, rows, cols)) {
                        sd.setDspAutoCompileEnabled(true);
                        sd.setDspNativeAutoCompileEnabled(true);
                        sd.output(feeds, "out");
                        DspHandle handle = sd.dsp();
                        DspPlanCompilation.requireCompiled(handle, context);
                        if (!vulkan) {
                            DspPlanCompilation.requireSegmentBackend(handle, lane);
                            for (int s = 0; s < handle.numSegments(); ++s) {
                                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, lane);
                                handle.invalidateSegmentCache(s);
                            }
                        }
                        for (int replay = 0; replay < 3; ++replay) {
                            Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                                    () -> sd.output(feeds, "out"), context);
                            equalBits(expected, out.get("out"), context + " replay=" + replay);
                        }
                        if (!expected.isEmpty()) {
                            boolean found = false;
                            String opName = opNameFor(op);
                            for (int s = 0; s < handle.numSegments(); ++s) {
                                String audit = handle.segmentCompilationAudit(s);
                                String compiledBackend = handle.segmentCompiledBackend(s);
                                if (compiledBackend != null && compiledBackend.contains(vulkan ? "Vulkan" : lane)
                                        && audit != null && audit.contains("\"opName\":\"" + opName + "\",\"wasCompiled\":true")) {
                                    found = true;
                                }
                            }
                            assertTrue(found, opName + " never compiled: " + context);
                        }
                    }
                } finally {
                    expected.close();
                }
            }
        } finally {
            env.allowHelpers(oldHelpers);
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }

    @ParameterizedTest(name = "{0} {1} {2} lane={3} shape={4}x{5}")
    @MethodSource("cases")
    void reduce3LaneParity(Op op, DataType dtype, Dims dims, String lane, long rows, long cols) {
        assumeTrue(laneAppliesToActiveBackend(lane),
                lane + " does not target backend " + DspPlanCompilation.backendName());
        runCase(op, dtype, dims, lane, rows, cols, false,
                op + " " + dtype + " " + dims + " lane=" + lane + " " + rows + "x" + cols);
    }

    @ParameterizedTest(name = "{0} empty cols=0 lane={1}")
    @MethodSource("opsAndLanes")
    void reduce3LaneParityEmpty(Op op, String lane) {
        assumeTrue(laneAppliesToActiveBackend(lane),
                lane + " does not target backend " + DspPlanCompilation.backendName());
        runCase(op, DataType.FLOAT, Dims.FULL, lane, 3L, 0L, false, op + " empty cols=0 lane=" + lane);
    }

    @ParameterizedTest(name = "{0} NaN-bearing lane={1}")
    @MethodSource("opsAndLanes")
    void reduce3LaneParityNaN(Op op, String lane) {
        assumeTrue(laneAppliesToActiveBackend(lane),
                lane + " does not target backend " + DspPlanCompilation.backendName());
        runCase(op, DataType.FLOAT, Dims.FULL, lane, 2L, 9L, true, op + " NaN-bearing lane=" + lane);
    }
}
