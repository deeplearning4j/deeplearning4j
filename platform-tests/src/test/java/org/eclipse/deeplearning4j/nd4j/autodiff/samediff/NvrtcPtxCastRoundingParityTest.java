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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Bit-exact CAST rounding-mode parity between the NVRTC and PTX KernelExpr lanes and native, for
 * every float-family source/dest pair ({@code FLOAT32, DOUBLE, HALF, BFLOAT16}) at boundary values
 * where rounding mode is observable: round-to-nearest-even ties, {@code NaN}, signed zero, and
 * narrowing overflow to infinity.
 *
 * <p>Oracle: {@link #nativeCast} runs the same {@code cast} op eagerly with DSP and helpers off.
 * {@link #boundaryDoubles()} sweeps FLOAT32 bit patterns around 1.0f and HALF's max finite
 * magnitude (65504) instead of hand-deriving "the" tie value. {@link #rawBits} compares raw bits:
 * {@code Float/Double.*ToRawBits} for FLOAT32/DOUBLE; a {@code bitcast}-to-INT16 reinterpret for
 * HALF/BFLOAT16, which have no Java primitive accessor.
 *
 * <p>Integer source/dest pairs are not covered here: neither lane has an integer operand model
 * ({@code nvWiden} has no integer case; PTX has no integer register class).
 */
@Tag("dsp")
class NvrtcPtxCastRoundingParityTest {

    private static final int REPORTED_MISMATCHES = 8;

    /**
     * Harness self-check, independent of any lane: verifies {@link #rawBits}'s HALF/BFLOAT16
     * decode (bitcast to INT16) against known constants (HALF 1.0=0x3C00, -0.0=0x8000,
     * 65504=0x7BFF; BF16 1.0=0x3F80, -0.0=0x8000) so a decode bug fails here, not as a confusing
     * lane mismatch in {@link #castIsBitExactAgainstNative}.
     */
    @Test
    void rawBitsDecodeIsCorrectForKnownConstants() {
        INDArray half = Nd4j.create(new double[]{1.0, -0.0, 65504.0}).reshape(3).castTo(DataType.HALF);
        assertEquals(0x3C00L, rawBits(half, DataType.HALF, 0), "HALF 1.0 raw bits");
        assertEquals(0x8000L, rawBits(half, DataType.HALF, 1), "HALF -0.0 raw bits");
        assertEquals(0x7BFFL, rawBits(half, DataType.HALF, 2), "HALF 65504.0 (max finite) raw bits");

        INDArray bf16 = Nd4j.create(new double[]{1.0, -0.0}).reshape(2).castTo(DataType.BFLOAT16);
        assertEquals(0x3F80L, rawBits(bf16, DataType.BFLOAT16, 0), "BFLOAT16 1.0 raw bits");
        assertEquals(0x8000L, rawBits(bf16, DataType.BFLOAT16, 1), "BFLOAT16 -0.0 raw bits");

        // FLOAT32/DOUBLE decode through Float/Double.*ToRawIntBits/LongBits directly (no bitcast
        // involved), but check them too so a regression in rawBits' own dtype switch is caught
        // here rather than misread as a lane failure in castIsBitExactAgainstNative.
        INDArray f32 = Nd4j.create(new double[]{1.0, -0.0}).reshape(2).castTo(DataType.FLOAT);
        assertEquals(0x3F800000L, rawBits(f32, DataType.FLOAT, 0), "FLOAT32 1.0 raw bits");
        assertEquals(0x80000000L, rawBits(f32, DataType.FLOAT, 1), "FLOAT32 -0.0 raw bits");

        INDArray f64 = Nd4j.create(new double[]{1.0, -0.0}).reshape(2).castTo(DataType.DOUBLE);
        assertEquals(0x3FF0000000000000L, rawBits(f64, DataType.DOUBLE, 0), "DOUBLE 1.0 raw bits");
        assertEquals(0x8000000000000000L, rawBits(f64, DataType.DOUBLE, 1), "DOUBLE -0.0 raw bits");
    }

    /** Every dtype this test treats as a source and destination; {@code cast} between any two. */
    private static final DataType[] FLOAT_FAMILY = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16
    };

    static final class CastCase {
        final DataType source;
        final DataType dest;

        CastCase(DataType source, DataType dest) {
            this.source = source;
            this.dest = dest;
        }

        @Override
        public String toString() {
            return source + "->" + dest;
        }
    }

    private static List<CastCase> castCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType source : FLOAT_FAMILY) {
            for (DataType dest : FLOAT_FAMILY) {
                if (source != dest) {
                    cases.add(new CastCase(source, dest));
                }
            }
        }
        return cases;
    }

    /** One (lane, cast pair) case per {@link LaneUnderTest} x {@link #castCases()} entry. */
    static Stream<Arguments> laneCastCases() {
        List<Arguments> args = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.legacyHandListLanes()) {
            for (CastCase c : castCases()) {
                args.add(Arguments.of(lane, c));
            }
        }
        return args.stream();
    }

    /**
     * Named boundary values (zero, signed zero, NaN, +-infinity, HALF's finite range edge and
     * just beyond it, DOUBLE/FLOAT32 extremes) plus two dense sweeps of consecutive FLOAT32 bit
     * patterns -- one around 1.0f, one around HALF's max finite magnitude (65504) -- so exact
     * round-to-nearest-even ties and their immediate neighbors on both sides are covered
     * empirically. See the class javadoc for why ties are swept rather than hand-derived.
     */
    private static double[] boundaryDoubles() {
        List<Double> values = new ArrayList<>();
        values.add(0.0);
        values.add(-0.0);
        values.add(Double.NaN);
        values.add(Double.POSITIVE_INFINITY);
        values.add(Double.NEGATIVE_INFINITY);
        values.add(1.0);
        values.add(-1.0);
        values.add((double) Float.MAX_VALUE);
        values.add(-(double) Float.MAX_VALUE);
        values.add((double) Float.MIN_VALUE);   // smallest positive FLOAT32 subnormal
        values.add((double) Float.MIN_NORMAL);  // smallest positive FLOAT32 normal
        values.add(65504.0);                    // HALF's max finite magnitude, exactly
        values.add(-65504.0);
        values.add(70000.0);                    // beyond HALF's range -> must narrow to +-Infinity
        values.add(-70000.0);
        values.add(1e30);                       // beyond HALF's range; within BFLOAT16's (same
        values.add(-1e30);                      // exponent range as FLOAT32), so only a precision
                                                 // loss there, not an overflow

        int oneBits = Float.floatToIntBits(1.0f);
        for (int i = -1024; i <= 1024; i++) {
            values.add((double) Float.intBitsToFloat(oneBits + i));
        }
        int halfMaxBits = Float.floatToIntBits(65504.0f);
        for (int i = -512; i <= 512; i++) {
            values.add((double) Float.intBitsToFloat(halfMaxBits + i));
        }

        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("laneCastCases")
    void castIsBitExactAgainstNative(LaneUnderTest lane, CastCase c) {
        lane.requireRunnable();

        double[] boundaries = boundaryDoubles();
        int n = boundaries.length;

        // Trusted, non-DSP float-to-float narrow: "the representable value at/near this
        // boundary in c.source," not the operation under test.
        INDArray source = Nd4j.create(boundaries).reshape(n).castTo(c.source);

        INDArray expected = nativeCast(c, source);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            INDArray actual = sd.output(inputs(source), "out").get("out");

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), c + "/" + lane + " must compile, not silently decline");
            assertTrue(handle.lastExecSegmentsFailed() == 0, c + "/" + lane + ": segment execution failed");

            assertBitExact(lane, c, boundaries, expected, actual);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private static void buildCastGraph(SameDiff sd, CastCase c, long n) {
        SDVariable x = sd.placeHolder("x", c.source, n);
        sd.castTo(x, c.dest).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        return placeholders;
    }

    /** Eager, no-DSP, helpers-off native CAST -- the oracle this test and the lane are measured against. */
    private static INDArray nativeCast(CastCase c, INDArray source) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildCastGraph(reference, c, source.length());
            return reference.output(inputs(source), "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Raw bit pattern of element {@code i} of {@code array} (declared dtype {@code dtype}), as a
     * sign-extension-safe {@code long}. FLOAT32/DOUBLE use the direct Java bit-reinterpretation
     * primitives; HALF/BFLOAT16 have none, so the whole array is bitcast once to INT16 (a
     * same-width reinterpret via the unrelated {@code bitcast} op, not the {@code cast} op this
     * test is actually about) and read back masked to 16 bits.
     */
    private static long rawBits(INDArray array, DataType dtype, int i) {
        switch (dtype) {
            case FLOAT:
                return Float.floatToRawIntBits(array.getFloat(i)) & 0xFFFFFFFFL;
            case DOUBLE:
                return Double.doubleToRawLongBits(array.getDouble(i));
            case HALF:
            case BFLOAT16: {
                INDArray asInt16 = Nd4j.exec(new BitCast(array, DataType.INT16))[0];
                return asInt16.getInt(i) & 0xFFFFL;
            }
            default:
                throw new IllegalArgumentException("rawBits: unsupported dtype " + dtype);
        }
    }

    private static void assertBitExact(LaneUnderTest lane, CastCase c, double[] boundaries,
                                         INDArray expected, INDArray actual) {
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < boundaries.length; i++) {
            long e = rawBits(expected, c.dest, i);
            long a = rawBits(actual, c.dest, i);
            // A float-to-float cast is VALUE_COMPUTE (ADR-0154 Rule 1, 2026-11-28 cast ruling): a NaN converts to a
            // NaN of any payload and sign; every other word is exact.
            if (!KernelCatalogComparison.storageWordsAgree(c.dest, e, a)) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] input=").append(boundaries[i])
                            .append(" native=0x").append(Long.toHexString(e))
                            .append(" ").append(lane.tag).append("=0x").append(Long.toHexString(a));
                }
            }
        }
        if (mismatches > 0) {
            fail(c + "/" + lane + ": lane is not bit-exact with native CAST in " + mismatches + "/"
                    + boundaries.length + " elements:" + report);
        }
    }
}
