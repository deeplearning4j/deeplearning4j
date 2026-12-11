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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159 §3w: an eager delegation call the vendor serves only through an exact widening, or only as its bare
 * contraction plus the storage-precision epilogue split, must still be native's result. Each case:
 * <ul>
 *     <li>runs the op with helpers off (native) and on;</li>
 *     <li>requires the backend's delegation helper to have run (oneDNN on nd4j-native, the CUDA engine's cuDNN
 *     rows on nd4j-cuda), so a native run cannot pass;</li>
 *     <li>for a split call, requires the {@code COVERAGE_DELEGATION_WIDENED} evidence the commit records
 *     (decision 2);</li>
 *     <li>compares raw bits, signed zeros included. A NaN matches any NaN
 *     ({@link KernelCatalogComparison#storageWordsAgree}): every op here is VALUE_COMPUTE (ADR-0154 Rule 1,
 *     2026-11-28), so a NaN's payload and sign are free.</li>
 * </ul>
 * The operands are chosen so every FLOAT32 intermediate (each product, the K-sum, alpha * acc, beta * C and their
 * sum) is exact, so the comparison is free of summation order and bit-exact on both backends. The rounding-sensitive
 * beta * C cases are bit-exact where native evaluates beta * C itself (nd4j-native's usualGemm: HALF, BFLOAT16). Where
 * a vendor GEMM computes it (nd4j-native FLOAT32 through BLAS sgemm, every nd4j-cuda type through cuBLAS; decision
 * 9 (a)), they are held to {@link MatmulContractionBound#boundWithVendorBetaTerm}: beta * C as one more summand of
 * the vendor's fold.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class ExactWideningDelegationParityTest {

    private static final Pattern WIDENED =
            Pattern.compile("^COVERAGE_DELEGATION_WIDENED (\\S+) (\\S+) count=(\\d+) (.*)$", Pattern.MULTILINE);
    /** The servedBoundary text of a split call (RowDispatch.cpp finishWideningAdapter). */
    private static final String SPLIT = "storage-precision epilogue after the vendor contraction";

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** The engine the backend's eager delegation helpers register on. */
    private static String delegationEngine() {
        return Nd4j.getEnvironment().isCPU() ? HelperEngineTiming.ONEDNN : HelperEngineTiming.CUDA;
    }

    private static void assumeDelegationVendor() {
        String vendor = Nd4j.getEnvironment().isCPU() ? "HAVE_ONEDNN" : "HAVE_CUDNN";
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), vendor), vendor + " is not compiled in");
    }

    /** served boundary -> committed calls, for {@code op} (COVERAGE_DELEGATION_WIDENED). */
    private static Map<String, Long> widened(String op) {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(op);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);
        Map<String, Long> out = new HashMap<>();
        Matcher line = WIDENED.matcher(report);
        while (line.find())
            if (line.group(2).equals(op)) out.merge(line.group(4), Long.parseLong(line.group(3)), Long::sum);
        return out;
    }

    /** One helpers-on run: its result, whether the delegation helper ran, and the boundaries it committed. */
    private static final class Served {
        INDArray out;
        boolean ran;
        final Map<String, Long> boundaries = new HashMap<>();
    }

    private static Served served(String op, Supplier<INDArray> body) {
        Map<String, Long> before = widened(op);
        Served run = new Served();
        run.ran = HelperEngineTiming.helperRanOn(op, delegationEngine(), () -> run.out = withHelpers(true, body));
        for (Map.Entry<String, Long> entry : widened(op).entrySet()) {
            long added = entry.getValue() - before.getOrDefault(entry.getKey(), 0L);
            if (added > 0) run.boundaries.put(entry.getKey(), added);
        }
        return run;
    }

    /** The stored bits of every element: 16-bit floats through INT16, FLOAT through INT32, DOUBLE through INT64. */
    private static long[] rawBits(INDArray array) {
        INDArray dense = array.dup('c');
        switch (dense.dataType()) {
            case HALF:
            case BFLOAT16:
                return Nd4j.exec(new BitCast(dense, DataType.INT16))[0].data().asLong();
            case FLOAT:
                return Nd4j.exec(new BitCast(dense, DataType.INT32))[0].data().asLong();
            case DOUBLE:
                return Nd4j.exec(new BitCast(dense, DataType.INT64))[0].data().asLong();
            default:
                return dense.data().asLong();
        }
    }

    private static void assertBitExact(String what, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        long[] e = rawBits(expected);
        long[] a = rawBits(actual);
        for (int i = 0; i < e.length; i++)
            assertTrue(KernelCatalogComparison.storageWordsAgree(expected.dataType(), e[i], a[i]),
                    what + " @ " + i + ": native bits=0x" + Long.toHexString(e[i]) + " ("
                    + expected.getDouble(i) + "), helper bits=0x" + Long.toHexString(a[i]) + " (" + actual.getDouble(i) + ")");
    }

    private static void assertSplit(String what, Served run) {
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        assertTrue(run.boundaries.keySet().stream().anyMatch(served -> served.contains(SPLIT)),
                what + ": no call committed through the storage-precision split: " + run.boundaries);
    }

    /**
     * {@code a * (1 + 2^-6)} for small integers a: representable in HALF and BFLOAT16 (at most 7 fraction bits),
     * and every product, K-sum and beta-scaled term of them is exact in FLOAT32.
     */
    private static INDArray exactOperand(DataType type, long rows, long cols, int seed) {
        double[] values = new double[(int) (rows * cols)];
        for (int i = 0; i < values.length; i++) values[i] = (((i * 5 + seed) % 7) - 3) * (1.0 + 0x1p-6);
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(type);
    }

    private static INDArray xwPlusB(INDArray x, INDArray w, INDArray b) {
        return Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x, w, b).build())[0].dup();
    }

    /** matmul with its caller-supplied output {@code z} (the eager GEMM's prior C when beta != 0). */
    private static INDArray matmulInto(INDArray x, INDArray w, INDArray z, double alpha, double beta) {
        Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(x, w).addOutputs(z)
                .addFloatingPointArguments(alpha, beta).build());
        return z.dup();
    }

    // ───────────── the discriminator: native rounds twice, a fused epilogue once ─────────────

    static Stream<Arguments> discriminators() {
        // x = w = 1 + u, b = u / 2 (u = the dtype's ulp at 1). The K = 1 product is 1 + 2u + u^2. Native stores it
        // (1 + 2u) and adds b: 1 + 2u + u/2, a tie that rounds to the even 1 + 2u. A single rounding of
        // 1 + 2u + u/2 + u^2 lies above the tie and gives 1 + 3u.
        return Stream.of(Arguments.of(DataType.HALF, 0x1p-10), Arguments.of(DataType.BFLOAT16, 0x1p-7));
    }

    @ParameterizedTest(name = "xw_plus_b {0} rounds twice like native")
    @MethodSource("discriminators")
    void xwPlusBRoundsTwiceLikeNative(DataType type, double ulp) {
        assumeDelegationVendor();
        INDArray x = Nd4j.createFromArray(new double[][]{{1.0 + ulp}}).castTo(type);
        INDArray w = Nd4j.createFromArray(new double[][]{{1.0 + ulp}}).castTo(type);
        INDArray b = Nd4j.createFromArray(new double[]{ulp / 2}).castTo(type);
        String what = "xw_plus_b " + type + " discriminator";
        INDArray nativeOut = withHelpers(false, () -> xwPlusB(x, w, b));
        assertEquals(1.0 + 2 * ulp, nativeOut.getDouble(0), 0.0, what + ": native is not the double rounding");
        Served run = served("xw_plus_b", () -> xwPlusB(x, w, b));
        assertSplit(what, run);
        assertBitExact(what, nativeOut, run.out);
    }

    @ParameterizedTest(name = "matmul {0} beta=1 rounds like native")
    @MethodSource("discriminators")
    void matmulPriorOutputRoundsLikeNative(DataType type, double ulp) {
        assumeDelegationVendor();
        // T(acc + C), with acc = 1 + 2u + u^2 and C = u/2 in the storage. Native: AccT(1 + 2u + u^2 + u/2) stored
        // once: 1 + 3u. A vendor that stored acc first (1 + 2u) and then added C would give the tie, 1 + 2u.
        INDArray x = Nd4j.createFromArray(new double[][]{{1.0 + ulp}}).castTo(type);
        INDArray w = Nd4j.createFromArray(new double[][]{{1.0 + ulp}}).castTo(type);
        INDArray c = Nd4j.createFromArray(new double[][]{{ulp / 2}}).castTo(type);
        String what = "matmul " + type + " beta=1 discriminator";
        INDArray nativeOut = withHelpers(false, () -> matmulInto(x, w, c.dup(), 1.0, 1.0));
        Served run = served("matmul", () -> matmulInto(x, w, c.dup(), 1.0, 1.0));
        assertSplit(what, run);
        assertBitExact(what, nativeOut, run.out);
    }

    // ───────────── xw_plus_b and matmul across the widened dtypes ─────────────

    static Stream<Arguments> widenedDtypes() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16), Arguments.of(DataType.FLOAT));
    }

    @ParameterizedTest(name = "xw_plus_b {0} is native through the split")
    @MethodSource("widenedDtypes")
    void xwPlusBIsNativeThroughTheSplit(DataType type) {
        assumeDelegationVendor();
        INDArray x = exactOperand(type, 4, 5, 1);
        INDArray w = exactOperand(type, 5, 3, 2);
        INDArray b = exactOperand(type, 1, 3, 3).reshape(3);
        String what = "xw_plus_b " + type;
        INDArray nativeOut = withHelpers(false, () -> xwPlusB(x, w, b));
        Served run = served("xw_plus_b", () -> xwPlusB(x, w, b));
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        if (type != DataType.FLOAT) assertSplit(what, run);
        assertBitExact(what, nativeOut, run.out);
    }

    @ParameterizedTest(name = "xw_plus_b {0} with a FLOAT bias is native")
    @MethodSource("discriminators")
    void xwPlusBMismatchedBiasIsNative(DataType type, double ulp) {
        assumeDelegationVendor();
        INDArray x = exactOperand(type, 4, 5, 1);
        INDArray w = exactOperand(type, 5, 3, 2);
        INDArray b = Nd4j.createFromArray(new double[]{ulp / 2, -3 * ulp, 0.75}).castTo(DataType.FLOAT);
        String what = "xw_plus_b " + type + " with a FLOAT bias";
        INDArray nativeOut = withHelpers(false, () -> xwPlusB(x, w, b));
        Served run = served("xw_plus_b", () -> xwPlusB(x, w, b));
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        assertBitExact(what, nativeOut, run.out);
    }

    static Stream<Arguments> priorOutputCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
            for (double alpha : new double[]{1.0, 0.5, 3.0})
                for (double beta : new double[]{0.5, -1.0, 1.0})
                    out.add(Arguments.of(type, alpha, beta));
        return out.stream();
    }

    @ParameterizedTest(name = "matmul {0} alpha={1} beta={2} C!=0 is native")
    @MethodSource("priorOutputCases")
    void matmulPriorOutputIsNative(DataType type, double alpha, double beta) {
        assumeDelegationVendor();
        INDArray x = exactOperand(type, 4, 5, 1);
        INDArray w = exactOperand(type, 5, 3, 2);
        INDArray c = exactOperand(type, 4, 3, 4);
        assertTrue(c.castTo(DataType.DOUBLE).amaxNumber().doubleValue() > 0, "C must be non-zero");
        String what = "matmul " + type + " alpha=" + alpha + " beta=" + beta;
        INDArray nativeOut = withHelpers(false, () -> matmulInto(x, w, c.dup(), alpha, beta));
        Served run = served("matmul", () -> matmulInto(x, w, c.dup(), alpha, beta));
        assertSplit(what, run);
        assertBitExact(what, nativeOut, run.out);
    }

    @ParameterizedTest(name = "matmul {0} beta=-1 writing over its own left operand is native")
    @MethodSource("widenedDtypes")
    void matmulInPlacePriorOutputIsNative(DataType type) {
        assumeDelegationVendor();
        // z IS x: the prior C the epilogue reads is the left operand the contraction reads, and the output the
        // store overwrites. Every read of it comes before the first write.
        INDArray w = exactOperand(type, 4, 4, 2);
        INDArray seed = exactOperand(type, 4, 4, 5);
        String what = "matmul " + type + " beta=-1 in place";
        INDArray nativeOut = withHelpers(false, () -> {
            INDArray x = seed.dup();
            return matmulInto(x, w, x, 1.0, -1.0);
        });
        Served run = served("matmul", () -> {
            INDArray x = seed.dup();
            return matmulInto(x, w, x, 1.0, -1.0);
        });
        assertSplit(what, run);
        assertBitExact(what, nativeOut, run.out);
    }

    @ParameterizedTest(name = "matmul {0} alpha=2 over a negative-zero product stores +0 like native")
    @MethodSource("widenedDtypes")
    void matmulAlphaOverNegativeZeroStoresPositiveZero(DataType type) {
        assumeDelegationVendor();
        // K = 1, x * w = -1 * 0 = -0. Native seeds the sum at +0 and adds the betaTerm +0, so it stores +0. A vendor
        // product returned as -0 and scaled by alpha stays -0 unless the central store adds native's +0.
        INDArray x = Nd4j.createFromArray(new double[][]{{-1.0}, {2.0}}).castTo(type);
        INDArray w = Nd4j.createFromArray(new double[][]{{0.0, -0.0}}).castTo(type);
        String what = "matmul " + type + " alpha=2 over -0";
        INDArray nativeOut = withHelpers(false, () -> matmulInto(x, w, Nd4j.zeros(type, 2, 2), 2.0, 0.0));
        Served run = served("matmul", () -> matmulInto(x, w, Nd4j.zeros(type, 2, 2), 2.0, 0.0));
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        assertBitExact(what, nativeOut, run.out);
    }

    // ───────────── beta * C where it rounds: native on nd4j-native, the shared bound where cuBLAS computes it ─────────────

    @ParameterizedTest(name = "matmul {0} beta={1} rounding beta*C")
    @MethodSource("roundingBetas")
    void matmulRoundingPriorOutput(DataType type, double beta) {
        assumeDelegationVendor();
        // K = 1 (no summation order), operands whose products and beta * C round.
        INDArray x = Nd4j.createFromArray(new float[][]{{1.1f}, {-3.7f}, {0.3f}}).castTo(type);
        INDArray w = Nd4j.createFromArray(new float[][]{{0.7f, -1.9f, 2.3f}}).castTo(type);
        INDArray c = Nd4j.createFromArray(new float[][]{{0.1f, 5.3f, -2.2f}, {7.7f, -0.9f, 1.3f}, {-4.1f, 3.3f, 0.6f}})
                .castTo(type);
        String what = "matmul " + type + " alpha=1.5 beta=" + beta;
        INDArray nativeOut = withHelpers(false, () -> matmulInto(x, w, c.dup(), 1.5, beta));
        Served run = served("matmul", () -> matmulInto(x, w, c.dup(), 1.5, beta));
        assertSplit(what, run);
        // Native evaluates beta * C itself only in usualGemm: nd4j-native's types no BLAS computes.
        boolean nativeEvaluatesBetaC = Nd4j.getEnvironment().isCPU() && type != DataType.FLOAT;
        if (nativeEvaluatesBetaC) {
            assertBitExact(what, nativeOut, run.out);
            return;
        }
        // A vendor GEMM computed native's beta * C (BLAS sgemm, cuBLAS), possibly folding it into its K accumulation:
        // the shared envelope with beta * C as one more summand (decision 9 (a)).
        INDArray betaPrior = c.castTo(DataType.DOUBLE).mul(beta);
        INDArray bound = withHelpers(false, () -> MatmulContractionBound.boundWithVendorBetaTerm(x, w, false, false,
                false, 1.5, MatmulContractionBound.unitRoundoff(type), betaPrior));
        MatmulContractionBound.assertWithin(what, nativeOut, run.out, bound);
    }

    static Stream<Arguments> roundingBetas() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
            for (double beta : new double[]{0.5, -1.0, 1.0, 0.3})
                out.add(Arguments.of(type, beta));
        return out.stream();
    }

    // ───────────── an integer operand read as native reads it ─────────────

    static Stream<Arguments> integerOperands() {
        return Stream.of(Arguments.of(DataType.INT), Arguments.of(DataType.LONG));
    }

    @ParameterizedTest(name = "matmul {0} x FLOAT reads the integer as static_cast<float>")
    @MethodSource("integerOperands")
    void matmulIntegerOperandIsReadAsNative(DataType type) {
        assumeDelegationVendor();
        // 2^24 + 1 is the first integer FLOAT32 rounds; the INT64 extremes round to +-2^63. Native reads each with
        // static_cast<float>, and so does the staging conversion.
        long[] values = type == DataType.LONG
                ? new long[]{(1L << 24) + 1, -((1L << 24) + 1), Long.MAX_VALUE, Long.MIN_VALUE}
                : new long[]{(1L << 24) + 1, -((1L << 24) + 1), Integer.MAX_VALUE, Integer.MIN_VALUE};
        INDArray x = Nd4j.createFromArray(values).reshape(4, 1).castTo(type);
        INDArray w = Nd4j.createFromArray(new float[][]{{1.0f, -0.5f}});
        String what = "matmul " + type + " x FLOAT";
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(x, w).build())[0].dup());
        Served run = served("matmul",
                () -> Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(x, w).build())[0].dup());
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        assertBitExact(what, nativeOut, run.out);
    }

    // ───────────── a NaN stays a NaN through a widened select region ─────────────

    static Stream<Arguments> nanPayloads() {
        // qNaN with a payload, a signalling NaN, a negative qNaN with a payload, then ordinary values.
        return Stream.of(
                Arguments.of(DataType.HALF, new short[]{0x7E01, 0x7C01, (short) 0xFE55, 0x3C00, (short) 0xBC00, 0x0000}),
                Arguments.of(DataType.BFLOAT16,
                        new short[]{0x7FC1, 0x7F81, (short) 0xFFD5, 0x3F80, (short) 0xBF80, 0x0000}));
    }

    @ParameterizedTest(name = "relu {0} keeps each NaN's own bits")
    @MethodSource("nanPayloads")
    void reluKeepsNanPayloads(DataType type, short[] bits) {
        assumeDelegationVendor();
        INDArray x = Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), type))[0];
        String what = "relu " + type + " NaN payloads";
        Supplier<INDArray> relu = () -> Nd4j.exec(DynamicCustomOp.builder("relu").addInputs(x)
                .addFloatingPointArguments(0.0).build())[0].dup();
        INDArray nativeOut = withHelpers(false, relu);
        Served run = served("relu", relu);
        assertTrue(run.ran, what + ": the " + delegationEngine() + " delegation helper did not run");
        INDArray actual = Nd4j.getEnvironment().isCPU()
                ? KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", "relu", what, new INDArray[]{x},
                        VendorEdgeContract.CallParams.clamp(type, 0.0, Double.POSITIVE_INFINITY), nativeOut, run.out, null)
                : run.out;
        assertBitExact(what, nativeOut, actual);
    }

    @Test
    void widenedCallsStateTheirBoundary() {
        assumeDelegationVendor();
        // The evidence line itself: after a split call, the report states the op, its API and the boundary.
        INDArray x = exactOperand(DataType.HALF, 2, 3, 1);
        INDArray w = exactOperand(DataType.HALF, 3, 2, 2);
        INDArray b = exactOperand(DataType.HALF, 1, 2, 3).reshape(2);
        Served run = served("xw_plus_b", () -> xwPlusB(x, w, b));
        assertSplit("xw_plus_b HALF evidence", run);
        for (String boundary : run.boundaries.keySet())
            assertFalse(boundary.isEmpty(), "a COVERAGE_DELEGATION_WIDENED line states no boundary");
    }
}
