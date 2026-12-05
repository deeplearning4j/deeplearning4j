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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.autodiff.samediff.dsp;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * OpenVINO in-island cast perf gate.
 *
 * <p>Every graph is {@code [preOp ->] cast(pair.dst) -> postOp}, built so the cast under test is
 * interior to a single OpenVINO segment rather than sitting at a segment boundary. {@code preOp}
 * is a scalar {@code add} on the source dtype; {@code postOp} is a scalar {@code add} (when the
 * destination is already FLOAT) or a cast back to FLOAT (otherwise), so every case ends on a
 * uniform FLOAT output for raw-bit comparison. One exception: for the {@code LONG -> FLOAT} pair,
 * {@code preOp} is omitted — OpenVINO's admission policy categorically declines LONG-dtype
 * arithmetic regardless of runtime values (it truncates INT64 to INT32 internally; see
 * {@code DspOpenVinoIntegerPrecisionTest#testInt64AddCrossing2pow31}), which would force a segment
 * boundary immediately before the cast and defeat the "interior" requirement. Omitting it keeps
 * the LONG placeholder feeding the cast directly, with only {@code postOp} fused alongside it.
 *
 * <p>For each (pair, shape), three things are established:
 * <ol>
 *   <li>the cast's OpenVINO disposition — MAP (compiled into the OpenVINO graph,
 *       {@code kernelspec::castProgram} resolves to {@code NARROW} and lowers through
 *       {@code ovCastStorage}) or DECLINED (the lane's vendor op list states no exact convert for it, so
 *       the slot runs outside the OpenVINO island: OpenVINO is a delegation lane, ADR-0184, and holds no
 *       native region inside one). Every pair with a FLOAT or UINT32 source is expected to be MAP, UINT32
 *       included (its two-range float conversion and high/low-half real conversion are measured exact) — a
 *       DECLINED verdict there is a feature gap in the OV lane, not an accepted outcome. The
 *       {@code LONG -> FLOAT} pair is expected to be DECLINED: the OpenVINO CPU plugin narrows an INT64
 *       graph input to INT32, so admission cannot promise an exact convert for a LONG placeholder whose
 *       values are unknown at compile time (the inputs here happen to fit INT32; the contract may not depend
 *       on that). Its output must still match the native oracle bit for bit;</li>
 *   <li>raw-bit equality of the DSP/OpenVINO output against a native, helpers-off oracle;</li>
 *   <li>for MAP cases, that the in-island (DSP/AUTO, OpenVINO-owned) median wall-clock time is at
 *       most {@link #MAX_RATIO_MAPPED}x the native eager (SLOT_BY_SLOT) median, and that the whole
 *       chain stayed inside exactly one OpenVINO-owned segment.</li>
 * </ol>
 */
@Tag("dsp")
class DspOpenVinoCastSegmentPerfGateTest {

    private static final int WARMUP_ITERATIONS = 10;
    private static final int TIMED_ITERATIONS = 30;
    private static final double MAX_RATIO_MAPPED = 1.10;

    private static final Pattern CAST_MAPPED = Pattern.compile("\"opName\":\"cast\",\"wasCompiled\":true");
    private static final Pattern CAST_NOT_COMPILED = Pattern.compile("\"opName\":\"cast\",\"wasCompiled\":false");

    enum Shape {
        VEC_4096(new long[]{4096}),
        MATRIX_1x11008(new long[]{1, 11008}),
        VEC_16M(new long[]{16_000_000});

        final long[] dims;

        Shape(long[] dims) {
            this.dims = dims;
        }

        @Override
        public String toString() {
            return Arrays.toString(dims);
        }
    }

    static final class Pair {
        final DataType src;
        final DataType dst;

        Pair(DataType src, DataType dst) {
            this.src = src;
            this.dst = dst;
        }

        @Override
        public String toString() {
            return src + "->" + dst;
        }
    }

    private static final Pair[] PAIRS = {
            new Pair(DataType.FLOAT, DataType.INT32),
            new Pair(DataType.FLOAT, DataType.INT8),
            new Pair(DataType.FLOAT, DataType.UINT8),
            new Pair(DataType.FLOAT, DataType.BOOL),
            new Pair(DataType.FLOAT, DataType.HALF),
            new Pair(DataType.FLOAT, DataType.BFLOAT16),
            new Pair(DataType.FLOAT, DataType.UINT32),
            new Pair(DataType.UINT32, DataType.FLOAT),
            new Pair(DataType.LONG, DataType.FLOAT),
    };

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (Shape s : Shape.values()) {
            for (Pair p : PAIRS) {
                out.add(Arguments.of(p, s));
            }
        }
        return out.stream();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @ParameterizedTest(name = "{0} shape={1}")
    @MethodSource("cases")
    void ovInIslandCastKeepsNativeThroughput(Pair pair, Shape shape) {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "this gate measures the OpenVINO CPU lane against native CPU ops");
        assumeTrue(!Nd4j.backends().isCudaAvailable(),
                "the OpenVINO lane is only selected under AUTO when CUDA is unavailable");

        String ctx = pair + " shape=" + shape;
        Map<String, INDArray> inputs = inputsFor(pair, shape, 0x0F5EEDL + shape.ordinal());

        INDArray expected = runNativeOracleHelpersOff(graphFor(pair, shape), inputs);

        SameDiff dsp = graphFor(pair, shape);
        SameDiff eager = graphFor(pair, shape);
        try {
            dsp.setDspAutoCompileEnabled(true);
            dsp.setDspNativeAutoCompileEnabled(true);
            dsp.setGraphExecutionMode(GraphExecutionMode.AUTO);
            eager.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);

            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                runDsp(dsp, inputs);
                runEager(eager, inputs);
            }

            INDArray actual = runDsp(dsp, inputs);
            assertRawBitEqualFloat(ctx, expected, actual);

            DspHandle handle = dsp.dsp();
            boolean mapped = castDisposition(ctx, handle);

            double[] eagerMs = new double[TIMED_ITERATIONS];
            double[] dspMs = new double[TIMED_ITERATIONS];
            for (int i = 0; i < TIMED_ITERATIONS; i++) {
                long t0 = System.nanoTime();
                runEager(eager, inputs);
                eagerMs[i] = (System.nanoTime() - t0) / 1.0e6;

                long t1 = System.nanoTime();
                runDsp(dsp, inputs);
                dspMs[i] = (System.nanoTime() - t1) / 1.0e6;
            }
            Arrays.sort(eagerMs);
            Arrays.sort(dspMs);
            double eagerMedian = eagerMs[TIMED_ITERATIONS / 2];
            double dspMedian = dspMs[TIMED_ITERATIONS / 2];
            double ratio = dspMedian / eagerMedian;

            System.out.printf(
                    "DspOpenVinoCastSegmentPerfGateTest %-24s disposition=%-7s ovMedianMs=%10.5f nativeMedianMs=%10.5f ratio=%.3f%n",
                    ctx, mapped ? "MAP" : "DECLINED", dspMedian, eagerMedian, ratio);

            if (pair.src == DataType.LONG) {
                assertFalse(mapped, ctx + ": OpenVINO compiled a cast from an INT64 placeholder, which its CPU "
                        + "plugin narrows to INT32 at the graph input; that convert is not exact for every "
                        + "value the placeholder can hold");
            } else if (mapped) {
                DspPlanAssertions.assertSegmentCount(dsp, 1,
                        ctx + ": the cast chain must stay inside one segment");
                String owner = handle.segmentCompiledBackend(0);
                assertTrue(owner != null && owner.contains("OpenVINO"),
                        ctx + ": segment 0 must be owned by OpenVINO, got " + owner);
                assertTrue(ratio <= MAX_RATIO_MAPPED,
                        ctx + ": in-island OpenVINO cast is " + ratio + "x native (limit " + MAX_RATIO_MAPPED
                                + "x): " + dspMedian + "ms vs " + eagerMedian + "ms");
            } else {
                // castProgram/ovCastStorage claim an exact NARROW program for every
                // destination from a FLOAT or UINT32 source, so a DECLINED verdict is a
                // feature gap in the OV lane.
                fail(ctx + ": OpenVINO declined this cast instead of compiling an exact convert. "
                        + "Native reference timing: " + dspMedian + "ms vs " + eagerMedian + "ms. Plan: "
                        + planAudits(handle));
            }
        } finally {
            dsp.close();
            eager.close();
        }
    }

    // ── Graph / input construction ─────────────────────────────────────────

    private static SameDiff graphFor(Pair pair, Shape shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", pair.src, shape.dims);
        SDVariable preCast;
        if (pair.src == DataType.LONG) {
            // OpenVINO declines LONG-dtype arithmetic categorically (truncates to INT32
            // internally); skip the pre-op so the cast still fuses with its post-op instead
            // of being forced behind a native segment boundary.
            preCast = x;
        } else {
            SDVariable addConst = sd.constant("addConst", pair.src, 1.0);
            preCast = x.add("afterAdd", addConst);
        }
        SDVariable castOut = preCast.castTo("castOut", pair.dst);
        SDVariable y;
        if (pair.dst == DataType.FLOAT) {
            SDVariable addConst2 = sd.constant("addConst2", DataType.FLOAT, 2.0);
            y = castOut.add("y", addConst2);
        } else {
            y = castOut.castTo("y", DataType.FLOAT);
        }
        sd.setOutputs("y");
        return sd;
    }

    private static Map<String, INDArray> inputsFor(Pair pair, Shape shape, long seed) {
        Nd4j.getRandom().setSeed(seed);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray x;
        if (pair.src == DataType.LONG) {
            x = Nd4j.rand(DataType.DOUBLE, shape.dims).subi(0.5).muli(2.0e9).castTo(DataType.LONG);
        } else if (pair.src == DataType.UINT32) {
            // [0, 4e9): half the values sit at or above 2^31.
            x = Nd4j.rand(DataType.DOUBLE, shape.dims).muli(4.0e9).castTo(DataType.UINT32);
        } else if (pair.dst == DataType.UINT32) {
            // [-1e9, 5e9): negatives saturate to 0, [2^31, 2^32) converts exactly, and
            // past 2^32 saturates to UINT32_MAX.
            x = Nd4j.rand(DataType.FLOAT, shape.dims).muli(6.0e9).subi(1.0e9);
        } else {
            x = Nd4j.rand(DataType.FLOAT, shape.dims).subi(0.5).muli(2000.0);
        }
        inputs.put("x", x);
        return inputs;
    }

    // ── Execution helpers ───────────────────────────────────────────────────

    private static INDArray runNativeOracleHelpersOff(SameDiff sd, Map<String, INDArray> inputs) {
        Environment env = Nd4j.getEnvironment();
        boolean previouslyAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, "y").get("y").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.allowHelpers(previouslyAllowed);
            sd.close();
        }
    }

    private static void runEager(SameDiff sd, Map<String, INDArray> inputs) {
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            sd.output(inputs, "y");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    private static INDArray runDsp(SameDiff sd, Map<String, INDArray> inputs) {
        return sd.output(inputs, "y").get("y");
    }

    // ── Assertions ────────────────────────────────────────────────────────

    private static void assertRawBitEqualFloat(String context, INDArray expected, INDArray actual) {
        assertTrue(expected.equalShapes(actual),
                context + ": shape mismatch expected=" + Arrays.toString(expected.shape())
                        + " actual=" + Arrays.toString(actual.shape()));
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                fail(String.format("%s: element %d raw bits differ: expected=%s (0x%08x) actual=%s (0x%08x)",
                        context, i, e[i], Float.floatToIntBits(e[i]), a[i], Float.floatToIntBits(a[i])));
            }
        }
    }

    /**
     * @return true if the cast was compiled into the OpenVINO graph (MAP); false if the lane declined it and the
     *         cast runs outside the island (DECLINED). OpenVINO is a delegation lane (ADR-0184) and holds no native
     *         region: the central range admission refuses a range as soon as one member is declined, so a declined
     *         cast is never a member of a segment OpenVINO owns, and an OpenVINO-owned segment never lists the
     *         cast as an op it did not compile. The cast is either compiled there or absent from the lane's audits
     *         (a plan whose only OpenVINO-owned segments hold other ops, or none at all, is a DECLINED verdict).
     */
    private static boolean castDisposition(String context, DspHandle handle) {
        assertTrue(handle.numSegments() > 0, context + ": no DSP segment was compiled");
        boolean mapped = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            String owner = handle.segmentCompiledBackend(i);
            if (owner == null || !owner.contains("OpenVINO")) {
                continue;
            }
            String audit = handle.segmentCompilationAudit(i);
            if (audit == null) {
                continue;
            }
            assertFalse(CAST_NOT_COMPILED.matcher(audit).find(), context + ": OpenVINO-owned segment " + i
                    + " lists the cast as an op it did not compile, which a delegation lane (no native region inside "
                    + "its island) never does. Audit: " + audit);
            mapped |= CAST_MAPPED.matcher(audit).find();
        }
        return mapped;
    }

    /** Every segment's owner and compilation audit, for a failure message that must show what the plan did. */
    private static String planAudits(DspHandle handle) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            out.append("segment ").append(i).append(" owner=").append(handle.segmentCompiledBackend(i))
                    .append(" audit=").append(handle.segmentCompilationAudit(i)).append('\n');
        }
        return out.toString();
    }
}
