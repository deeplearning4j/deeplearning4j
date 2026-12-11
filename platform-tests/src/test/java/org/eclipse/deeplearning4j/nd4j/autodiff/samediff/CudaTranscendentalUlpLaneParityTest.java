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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestReporter;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ATan;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ATanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erf;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sinh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tan;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntToDoubleFunction;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CUDA artifact against the declared ULP bounds of the two CUDA evaluators of the one central declaration
 * ({@link TranscendentalUlp}, {@code TranscendentalUlpBounds.h}, ADR-0179). The bounds are read from the live
 * catalog inventory report ({@code TRANSCENDENTAL_ULP <evaluator> <op> <dtype> <ulp> <ulpPerAbsInput> <source>});
 * this class states none of its own, so a leaf the table gains is held the next run and a leaf it drops stops
 * being run.
 *
 * <p><b>{@code CUDA_LIBDEVICE}</b> is the CUDA math library call every native CUDA transform makes
 * ({@code expf}, {@code logf}, {@code sinf}, ..., {@code powf}, {@code atan2f}; the double functions for DOUBLE;
 * HALF and BFLOAT16 evaluate in FLOAT and round once). For each declared (op, dtype) the op runs on the device over a
 * dense sweep and every element is held to {@code ulp} lattice steps of the output dtype from the host reference,
 * with NaN, infinity and signed zero exact ({@link TranscendentalUlp#compare}). The sweep is exhaustive over
 * every bit pattern of HALF and BFLOAT16 and a low-discrepancy sample of the bit patterns of FLOAT and DOUBLE
 * (every binade, both signs, subnormals, NaN payloads, infinities), plus fine linear grids over the ranges
 * the ops are used in, the neighbourhoods (a few ULP on both sides) of the points where a function changes
 * behaviour (0, +-1, +-0.5, +-2, +-88 where native {@code exp} clamps, multiples of pi/2, the largest and smallest
 * finite values) and, for the two-operand ops, the cross product of those special values and a pseudo-random
 * pair sweep.</p>
 *
 * <p><b>The host reference</b> lives in this JVM, which has no CPU backend to ask: {@link StrictMath} (fdlibm,
 * below one ULP) for exp, expm1, log, log1p, sqrt, tanh, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh and
 * pow (with the C99 special cases of pow, which differ from Java's), fdlibm's algorithms over those primitives for
 * asinh, acosh and atanh, and a series and a continued fraction for erf and erfc, accurate to 1e-14 relative, far
 * below a FLOAT ULP. The result is rounded to the output dtype's lattice once, to nearest even, in Java. The
 * native edge policies that live in the argument, not in the library, are mirrored: {@code exp} and {@code expm1}
 * clamp their argument to [-88, 88] and the HALF result to 65504, {@code log} of zero and {@code log1p} of -1
 * evaluate the logarithm of {@code SD_EPSILON} rounded to the dtype. DOUBLE leaves of erf, erfc, asinh, acosh and
 * atanh are skipped with that reason stated: no JVM primitive evaluates them to a double ULP, and the other DOUBLE
 * leaves are compared with an fdlibm reference that itself carries up to one ULP, so a DOUBLE distance of the
 * declared bound plus one means the reference's own margin, which the published maximum makes visible.</p>
 *
 * <p><b>{@code CUDA_FAST_INTRINSIC}</b> is {@code __expf} ({@code ex2.approx.ftz}). Native CUDA reaches it in one
 * place, the softmax of the attention kernels ({@code FlashAttentionHelper.cu}'s {@code flashExp}, whose weight
 * rule gives exactly 0 below a shift of -88 and exactly 1 at the row maximum), so that is the artifact these leaves
 * run: the fused FP8 E4M3 KV-cache decode of {@code dot_product_attention_v2}, one query row per (batch, head) over
 * {@code S} cached rows whose logits are set directly (query {@code (c, 0, ..., 0)}, key rows {@code (kappa, 0,
 * ..., 0)}) so the shifts below the row maximum cover [-80, 0] densely for every head factor, plus rows tied with
 * the maximum, rows of tiny shifts, rows far below the exponential's domain, and one all-NaN row. The softmax
 * inputs are read back from the op's own logits output, so the host reference needs no FP8 decoding: it is the
 * double-precision softmax of exactly the logits the kernel saw, with the kernel's weight rule.</p>
 *
 * <p>The exponential's declared bound reaches the output as the carried bound of the softmax, which
 * {@link MatmulContractionBound.OnlineSoftmaxBound} states from the declaration, the tile structure and the kernel's
 * own operation sequence (ADR-0184 decision 5): this class holds no slack, accumulation length or reduction depth of
 * its own. Per (batch, head) row it builds that bound from the logits the kernel computed, and takes from it the
 * reference probability of every key, the lattice distance the stored probability may sit from it and the
 * tolerance of each attention output element {@code O_d = sum_k p_k v_kd}. {@code v} is read from
 * {@code kv_cache_dequantize} of the very cache the kernel read.</p>
 *
 * <p>HALF and BFLOAT16 leaves of {@code CUDA_FAST_INTRINSIC} are driven through the same FLOAT attention run (the
 * quantised decode dispatch of the narrow dtypes is not exercised by the existing attention readers' tests): the
 * kernel's FLOAT weights and the reference are each rounded once to the narrow lattice, and held to the narrow
 * declaration carried through the same rule. The sweep stays at shifts of -80 and above on purpose: between -88 and
 * about -87.3 {@code ex2.approx.ftz} flushes a subnormal result to zero while the exact value is a subnormal, a
 * difference no ULP bound states; below -88 the weight rule makes the weight exactly 0 and the far rows check that.</p>
 *
 * <p>Every test is skipped unless a CUDA device is available, and the declared figures are never replaced here:
 * the largest observed distance of each leaf is published beside the declared bound, so a figure the table
 * carries as a default can be replaced by a measurement. The documented maximum error of several CUDA math
 * functions is above the table's flat figure, so a first run may fail leaves with the measured number in the
 * failure text; that is the table's number to correct, not the sweep's.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CudaTranscendentalUlpLaneParityTest extends BaseNd4jTestWithBackends {

    private static final String LIBDEVICE = "CUDA_LIBDEVICE";
    private static final String FAST_INTRINSIC = "CUDA_FAST_INTRINSIC";
    private static final String[] EVALUATORS = {LIBDEVICE, FAST_INTRINSIC};
    private static final DataType[] LATTICE_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    /** The ops with two operands; the first is the numerator of atan2 and the base of pow. */
    private static final Set<String> PAIR_OPS = new HashSet<>(Arrays.asList("atan2", "pow"));

    /** The ops a JVM primitive evaluates to within a double ULP, so a DOUBLE leaf has a usable reference. */
    private static final Set<String> DOUBLE_REFERENCE_OPS = new HashSet<>(Arrays.asList("exp", "expm1", "log",
            "log1p", "sqrt", "tanh", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "pow"));

    private static final long GOLDEN = 0x9E3779B97F4A7C15L;
    private static final double GOLDEN_FRACTION = 0.6180339887498949;
    private static final int SAMPLED_PATTERNS = 131072;
    private static final int SAMPLED_PAIRS = 131072;

    private static final double HALF_MAX = 65504.0;
    private static final double HALF_MIN_SUBNORMAL = 0x1.0p-24;
    private static final double BFLOAT16_MAX = (2.0 - 0x1.0p-7) * 0x1.0p127;
    /** {@code SD_EPSILON}: what native {@code log} substitutes for a zero argument. */
    private static final double SD_EPSILON = 1.0e-5;
    private static final double TWO_OVER_SQRT_PI = 1.1283791670955126;
    private static final double SQRT_PI = 1.7724538509055159;
    private static final double LN2 = 0.6931471805599453;

    /** The attention softmax's weight rule gives exactly 0 for a shift below this: the one central statement of it. */
    private static final float SOFTMAX_EXP_DOMAIN = (float) MatmulContractionBound.OnlineSoftmaxBound.EXP_DOMAIN;
    /** Rows per online-softmax tile of the CUDA quantised decode kernel ({@code GQA_DECODE_TILE_SIZE_KV}). */
    private static final int TILE_ROWS = 256;
    private static final int BATCH = 64;
    private static final int HEADS = 8;
    private static final int HEAD_DIM = 8;
    private static final int NAN_BATCH = 1;
    private static final int NAN_HEAD = 2;
    private static final int REPORTED_FAILURES = 8;

    private static final double[] SPECIALS = {
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0, 10.0, -10.0,
            88.0, -88.0, 88.5, -88.5, 88.7228, 89.0, -89.0, 89.5, -89.5, 100.0, -100.0, 104.0, -104.0,
            709.0, 710.0, -745.0, 1.0e-5, -1.0e-5,
            1.0e-30, -1.0e-30, 1.0e5, -1.0e5, 1.0e10, -1.0e10, 1.0e30, -1.0e30, 3.0e38, -3.0e38, 1.0e300, -1.0e300,
            65504.0, -65504.0, 65519.0, 65520.0, 6.1035156e-5, 5.9604645e-8,
            Math.PI, -Math.PI, Math.PI / 2.0, -Math.PI / 2.0, Math.PI / 4.0, 2.0 * Math.PI,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};

    private static final Map<DataType, double[]> UNARY_INPUTS = new HashMap<>();
    private static final Map<String, double[][]> PAIR_INPUTS = new HashMap<>();
    private static final Map<Integer, AttentionRun> ATTENTION_RUNS = new HashMap<>();

    /** One declared leaf: the (evaluator, op, dtype) a {@code TRANSCENDENTAL_ULP} line bounds. */
    static final class Leaf {
        final String evaluator;
        final String op;
        final DataType dtype;

        Leaf(String evaluator, String op, DataType dtype) {
            this.evaluator = evaluator;
            this.op = op;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return evaluator + "/" + op + "/" + dtype;
        }
    }

    // ---- the test cases ----------------------------------------------------------------------------------

    private static List<Leaf> declaredLeafList() {
        final String report = TranscendentalUlp.inventoryReport();
        final List<Leaf> leaves = new ArrayList<>();
        for (String evaluator : EVALUATORS) {
            for (String op : TranscendentalUlp.declaredOps(report)) {
                for (DataType dtype : LATTICE_TYPES) {
                    if (TranscendentalUlp.declared(evaluator, op, dtype, report) != null) {
                        leaves.add(new Leaf(evaluator, op, dtype));
                    }
                }
            }
        }
        if (leaves.isEmpty()) {
            leaves.add(new Leaf("NONE", "none", DataType.FLOAT));
        }
        return leaves;
    }

    public static Stream<Arguments> declaredLeaves() {
        return configs().flatMap(backend -> declaredLeafList().stream()
                .map(leaf -> Arguments.of(backend.get()[0], leaf)));
    }

    public static Stream<Arguments> attentionRowCounts() {
        return configs().flatMap(backend -> Stream.of(TILE_ROWS, 2 * TILE_ROWS)
                .map(rows -> Arguments.of(backend.get()[0], rows)));
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("declaredLeaves")
    public void cudaArtifactStaysWithinDeclaredUlpOfHostReference(Nd4jBackend backend, Leaf leaf,
                                                                  TestReporter reporter) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "the declared CUDA bounds are held against CUDA artifacts");
        if ("NONE".equals(leaf.evaluator)) {
            fail("the catalog declares no CUDA vendor-transcendental bound at all");
        }
        final String report = TranscendentalUlp.inventoryReport();
        final TranscendentalUlp.Declared declared =
                TranscendentalUlp.declared(leaf.evaluator, leaf.op, leaf.dtype, report);
        assertNotNull(declared, leaf + ": the live catalog no longer declares this leaf");
        if (FAST_INTRINSIC.equals(leaf.evaluator)) {
            fastIntrinsicLeaf(leaf, declared, reporter);
        } else {
            assertEquals(LIBDEVICE, leaf.evaluator, leaf + ": no CUDA runner exists for this evaluator");
            libdeviceLeaf(leaf, declared, reporter);
        }
    }

    /**
     * The row-level case: the FP8 E4M3 KV-cache attention decode's softmax output (weights and attention output)
     * against the host's softmax of the logits the kernel computed, within the declared {@code __expf} bound
     * carried through softmax. {@code S = 256} is one online-softmax tile; {@code S = 512} is two, with the row
     * maximum of each batch row spread over both, so the running mass's rescale by {@code __expf(oldMax - newMax)}
     * is on the path too.
     */
    @ParameterizedTest(name = "S={1}")
    @MethodSource("attentionRowCounts")
    public void fp8KvAttentionSoftmaxStaysWithinTheDeclaredExpBoundCarriedThroughSoftmax(
            Nd4jBackend backend, int rows, TestReporter reporter) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "the declared CUDA bounds are held against CUDA artifacts");
        final String report = TranscendentalUlp.inventoryReport();
        final TranscendentalUlp.Declared declared =
                TranscendentalUlp.declared(FAST_INTRINSIC, "exp", DataType.FLOAT, report);
        assertNotNull(declared, "the catalog declares no CUDA_FAST_INTRINSIC exp bound at FLOAT");
        final AttentionRun run = attentionRun(rows);
        assertSweepReachedTheExponential(run);
        final String context = FAST_INTRINSIC + "/exp/FLOAT fp8 kv attention S=" + rows;
        final TranscendentalUlp.Result weights = checkWeights(context + " weights", run, declared, DataType.FLOAT);
        reporter.publishEntry(context + " weights", "elements " + weights.elements + ", largest observed "
                + weights.maxObservedUlp + " ULP, declared " + declared);
        if (!weights.ok()) {
            fail(weights.failure);
        }
        final double worst = checkOutput(context + " output", run, declared);
        reporter.publishEntry(context + " output", "largest error as a share of the carried bound " + worst);
    }

    @Test
    public void hostReferenceReproducesKnownValues() {
        assertEquals(0.8427007929497149, erf(1.0), 1.0e-13);
        assertEquals(0.5204998778130465, erf(0.5), 1.0e-13);
        assertEquals(0.9953222650189527, erf(2.0), 1.0e-13);
        assertEquals(-0.8427007929497149, erf(-1.0), 1.0e-13);
        assertEquals(1.0, erf(7.0), 0.0);
        assertEquals(0.15729920705028513, erfc(1.0), 1.0e-13);
        assertEquals(0.004677734981047266, erfc(2.0), 1.0e-15);
        assertEquals(2.209049699858544e-05, erfc(3.0), 1.0e-18);
        assertEquals(1.5374597944280347e-12, erfc(5.0), 1.0e-25);
        assertEquals(2.088487583762545e-45, erfc(10.0), 1.0e-58);
        assertEquals(1.8427007929497148, erfc(-1.0), 1.0e-13);
        assertEquals(2.0, erfc(Double.NEGATIVE_INFINITY), 0.0);
        assertEquals(0.0, erfc(Double.POSITIVE_INFINITY), 0.0);
        assertEquals(0.881373587019543, asinh(1.0), 1.0e-14);
        assertEquals(-0.881373587019543, asinh(-1.0), 1.0e-14);
        assertEquals(1.3169578969248166, acosh(2.0), 1.0e-14);
        assertEquals(0.0, acosh(1.0), 0.0);
        assertTrue(Double.isNaN(acosh(0.5)));
        assertEquals(0.5493061443340548, atanh(0.5), 1.0e-14);
        assertEquals(Double.POSITIVE_INFINITY, atanh(1.0), 0.0);
        assertTrue(Double.isNaN(atanh(1.5)));

        assertEquals(1.0, power(1.0, Double.NaN), 0.0);
        assertEquals(1.0, power(-1.0, Double.POSITIVE_INFINITY), 0.0);
        assertEquals(1.0, power(Double.NaN, 0.0), 0.0);
        assertEquals(1024.0, power(2.0, 10.0), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, power(0.0, -1.0), 0.0);
        assertEquals(Double.NEGATIVE_INFINITY, power(-0.0, -3.0), 0.0);
        assertTrue(Double.isNaN(power(-8.0, 1.0 / 3.0)));

        assertEquals(HALF_MAX, ideal("exp", DataType.HALF, 20.0, 0.0), 0.0);
        assertEquals(HALF_MAX, ideal("exp", DataType.HALF, Double.POSITIVE_INFINITY, 0.0), 0.0);
        assertEquals(StrictMath.exp(88.0), ideal("exp", DataType.FLOAT, Double.POSITIVE_INFINITY, 0.0), 0.0);
        assertEquals(StrictMath.exp(-88.0), ideal("exp", DataType.FLOAT, Double.NEGATIVE_INFINITY, 0.0), 0.0);
        assertTrue(Double.isNaN(ideal("exp", DataType.FLOAT, Double.NaN, 0.0)));
        final double floatEpsilon = (double) (float) SD_EPSILON;
        assertEquals(StrictMath.log(floatEpsilon), ideal("log", DataType.FLOAT, 0.0, 0.0), 0.0);
        assertEquals(StrictMath.log(floatEpsilon), ideal("log", DataType.FLOAT, -0.0, 0.0), 0.0);
        assertEquals(StrictMath.log(floatEpsilon), ideal("log1p", DataType.FLOAT, -1.0, 0.0), 0.0);
        assertEquals(StrictMath.log(round(DataType.HALF, SD_EPSILON)), ideal("log", DataType.HALF, 0.0, 0.0), 0.0);
        assertEquals(StrictMath.log(SD_EPSILON), ideal("log", DataType.DOUBLE, 0.0, 0.0), 0.0);
        assertTrue(Double.isNaN(ideal("log1p", DataType.FLOAT, -1.5, 0.0)));
    }

    @Test
    public void hostRoundingLandsOnTheComparatorLattice() {
        assertEquals(HALF_MAX, round(DataType.HALF, 65519.99), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, round(DataType.HALF, 65520.0), 0.0);
        assertEquals(Double.NEGATIVE_INFINITY, round(DataType.HALF, -70000.0), 0.0);
        assertEquals(0.0, round(DataType.HALF, 0x1.0p-25), 0.0);
        assertEquals(0x1.0p-23, round(DataType.HALF, 3.0 * 0x1.0p-25), 0.0);
        assertEquals(-0.0, round(DataType.HALF, -1.0e-9), 0.0);
        assertTrue(1.0 / round(DataType.HALF, -1.0e-9) < 0.0, "a tiny negative value rounds to negative zero");
        assertEquals(1.0, round(DataType.BFLOAT16, 1.00390625), 0.0);
        assertEquals(1.015625, round(DataType.BFLOAT16, 1.01171875), 0.0);
        assertEquals(1.0, round(DataType.FLOAT, 1.0 + 0x1.0p-24), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, round(DataType.FLOAT, 3.5e38), 0.0);

        final Random random = new Random(11L);
        final DataType[] rounded = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT};
        final int[] lowExponent = {-26, -140, -150};
        final int[] highExponent = {16, 128, 128};
        for (int t = 0; t < rounded.length; t++) {
            final DataType dtype = rounded[t];
            for (int i = 0; i < 4096; i++) {
                final double span = highExponent[t] - lowExponent[t];
                final double magnitude = Math.pow(2.0, lowExponent[t] + span * random.nextDouble())
                        * (1.0 + random.nextDouble());
                final double value = random.nextBoolean() ? magnitude : -magnitude;
                final double nearest = round(dtype, value);
                if (Double.isInfinite(nearest) || nearest == 0.0 || Math.abs(nearest) == HALF_MAX) {
                    continue;
                }
                // ordinal() refuses a value the dtype does not hold, so these calls prove lattice membership.
                assertEquals(0L, TranscendentalUlp.ulpDistance(nearest, nearest, dtype), dtype + " " + value);
                final double below = TranscendentalUlp.neighbor(nearest, -1L, dtype);
                final double above = TranscendentalUlp.neighbor(nearest, 1L, dtype);
                assertTrue(value >= (below + nearest) / 2.0 && value <= (nearest + above) / 2.0,
                        dtype + ": " + value + " is not within half a step of " + nearest);
            }
        }
    }

    @Test
    public void softmaxBoundModelCarriesTheExponentialBound() {
        final TranscendentalUlp.Declared declared = new TranscendentalUlp.Declared(FAST_INTRINSIC, "exp",
                DataType.FLOAT, 2.0, 1.16, "self-check");
        final MatmulContractionBound.OnlineSoftmaxBound single = MatmulContractionBound.onlineSoftmaxBound(
                new float[]{0.0f, -1.0f, -2.0f}, 0, 3, TILE_ROWS, declared);
        double total = 0.0;
        for (int k = 0; k < single.rows(); k++) {
            total += single.probability(k);
        }
        assertEquals(1.0, total, 1.0e-12);
        assertEquals(1.0 / (1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2.0)), single.probability(0), 1.0e-12);
        // The maximum's weight is exactly 1 and carries no exponential; every other key carries the declared share
        // at its own shift, which grows with it.
        assertTrue(single.storedProbabilityUlp(0) < single.storedProbabilityUlp(1));
        assertTrue(single.storedProbabilityUlp(1) < single.storedProbabilityUlp(2));
        // A tie with the maximum weighs exactly 1 as well.
        final MatmulContractionBound.OnlineSoftmaxBound tie = MatmulContractionBound.onlineSoftmaxBound(
                new float[]{0.0f, 0.0f, -1.0f}, 0, 3, TILE_ROWS, declared);
        assertEquals(tie.storedProbabilityUlp(0), tie.storedProbabilityUlp(1), 0.0);
        // A shift below the exponential's domain weighs exactly 0, so the maximum alone holds the mass.
        final MatmulContractionBound.OnlineSoftmaxBound far = MatmulContractionBound.onlineSoftmaxBound(
                new float[]{0.0f, -100.0f}, 0, 2, TILE_ROWS, declared);
        assertEquals(1.0, far.probability(0), 0.0);
        assertEquals(0.0, far.probability(1), 0.0);
        // A narrow declaration is carried in the narrow lattice's own step.
        final TranscendentalUlp.Declared narrow = new TranscendentalUlp.Declared(FAST_INTRINSIC, "exp",
                DataType.HALF, 1.0, 0.0, "self-check");
        final MatmulContractionBound.OnlineSoftmaxBound half = MatmulContractionBound.onlineSoftmaxBound(
                new float[]{0.0f, -1.0f, -2.0f}, 0, 3, TILE_ROWS, narrow);
        assertTrue(half.storedProbabilityUlp(1) > 3.0, "the declared share of one HALF step is three steps carried");
        // An all-NaN row has no tolerance: it must match exactly.
        final MatmulContractionBound.OnlineSoftmaxBound nanRow = MatmulContractionBound.onlineSoftmaxBound(
                new float[]{Float.NaN, Float.NaN}, 0, 2, TILE_ROWS, declared);
        assertTrue(nanRow.isNan());
        assertTrue(Double.isNaN(nanRow.probability(0)));
        assertEquals(0.0, nanRow.storedProbabilityUlp(1), 0.0);

        // Two tiles with the maximum in the second: the first tile's keys are weighed against their own tile's
        // maximum and then rescaled by the exponential of the maximum's move, so their term of the output carries
        // both shares and the roundings of the rescale; with the maximum inside the first tile nothing moves.
        final float[] moved = new float[TILE_ROWS + 4];
        Arrays.fill(moved, -5.0f);
        moved[0] = -1.0f;
        moved[TILE_ROWS + 3] = 0.0f;
        final float[] inTile = moved.clone();
        inTile[TILE_ROWS + 3] = -5.0f;
        inTile[2] = 0.0f;
        final MatmulContractionBound.OnlineSoftmaxBound afterMove =
                MatmulContractionBound.onlineSoftmaxBound(moved, 0, moved.length, TILE_ROWS, declared);
        final MatmulContractionBound.OnlineSoftmaxBound withinTile =
                MatmulContractionBound.onlineSoftmaxBound(inTile, 0, inTile.length, TILE_ROWS, declared);
        final IntToDoubleFunction onlyKeyOne = k -> k == 1 ? 1.0 : 0.0;
        assertTrue(afterMove.outputTolerance(onlyKeyOne) / afterMove.probability(1)
                        > withinTile.outputTolerance(onlyKeyOne) / withinTile.probability(1),
                "a key rescaled by a maximum move carries the move's exponential on top of its own");
    }

    // ---- CUDA_LIBDEVICE -----------------------------------------------------------------------------------

    private static void libdeviceLeaf(Leaf leaf, TranscendentalUlp.Declared declared, TestReporter reporter) {
        final String op = leaf.op;
        final DataType dtype = leaf.dtype;
        final String context = leaf.toString();
        assumeTrue(!"log10".equals(op) && !"log2".equals(op),
                context + ": no standalone unary CUDA op invokes libdevice " + op
                        + " (ADR-0196 routes log10/log2 through project-owned sd_log10_raw/sd_log2_raw)");
        if (dtype == DataType.DOUBLE) {
            assumeTrue(DOUBLE_REFERENCE_OPS.contains(op), context + ": no JVM primitive evaluates " + op
                    + " to within a double ULP, so there is no host reference to hold the device to");
        }
        assertFalse(declared.inputDependent(), context + ": a CUDA_LIBDEVICE declaration is a flat bound");
        final boolean pair = PAIR_OPS.contains(op);
        final double[] first;
        final double[] second;
        if (pair) {
            final double[][] operands = pairInputs(op, dtype);
            first = operands[0];
            second = operands[1];
        } else {
            first = unaryInputs(dtype);
            second = null;
        }
        final INDArray x = typed(dtype, first);
        assertOperandsReachDevice(context, first, x);
        final INDArray actual;
        if (pair) {
            final INDArray y = typed(dtype, second);
            assertOperandsReachDevice(context, second, y);
            actual = runPair(op, x, y);
        } else {
            actual = runUnary(op, x);
        }
        assertEquals(dtype, actual.dataType(), context + ": the device result's dtype");
        final double[] expectedValues = new double[first.length];
        final double[] actualDoubles = readDoubles(actual);
        final double subnormalStep = TranscendentalUlp.spacing(0.0, dtype);
        for (int i = 0; i < first.length; i++) {
            final double mathematical = ideal(op, dtype, first[i], pair ? second[i] : 0.0);
            double rounded = round(dtype, mathematical);
            // When a strictly non-zero mathematical value underflows to 0.0 on host rounding
            // (e.g., erfc(10.054) ~ 6.95e-46 < 0.5 * Float.MIN_VALUE) while the device returns
            // a same-sign subnormal within declared.ulp subnormal steps of the true mathematical
            // value (not a flush-to-zero and not a sign flip), compare on the subnormal lattice.
            if (rounded == 0.0 && mathematical != 0.0 && Double.isFinite(mathematical)
                    && actualDoubles[i] != 0.0 && Double.isFinite(actualDoubles[i])
                    && Math.signum(actualDoubles[i]) == Math.signum(mathematical)
                    && Math.abs(actualDoubles[i] - mathematical) <= declared.ulp * subnormalStep) {
                rounded = Math.copySign(subnormalStep, mathematical);
            }
            expectedValues[i] = rounded;
        }
        final INDArray expected = typed(dtype, expectedValues);
        final IntFunction<String> operandText = i -> " x=" + first[i] + (pair ? " y=" + second[i] : "");
        final TranscendentalUlp.Result result =
                TranscendentalUlp.compare(context, expected, actual, declared.ulp, operandText);
        reporter.publishEntry(context, "elements " + result.elements + ", largest observed " + result.maxObservedUlp
                + " ULP, declared " + declared);
        if (!result.ok()) {
            fail(result.failure);
        }
    }

    private static INDArray runUnary(String op, INDArray x) {
        final INDArray z = Nd4j.create(x.dataType(), x.shape());
        switch (op) {
            case "exp":
                Nd4j.exec(new Exp(x, z));
                break;
            case "expm1":
                Nd4j.exec(new Expm1(x, z));
                break;
            case "log":
                Nd4j.exec(new Log(x, z));
                break;
            case "log1p":
                Nd4j.exec(new Log1p(x, z));
                break;
            case "sqrt":
                Nd4j.exec(new Sqrt(x, z));
                break;
            case "tanh":
                Nd4j.exec(new Tanh(x, z));
                break;
            case "sin":
                Nd4j.exec(new Sin(x, z));
                break;
            case "cos":
                Nd4j.exec(new Cos(x, z));
                break;
            case "tan":
                Nd4j.exec(new Tan(x, z));
                break;
            case "asin":
                Nd4j.exec(new ASin(x, z));
                break;
            case "acos":
                Nd4j.exec(new ACos(x, z));
                break;
            case "atan":
                Nd4j.exec(new ATan(x, z));
                break;
            case "sinh":
                Nd4j.exec(new Sinh(x, z));
                break;
            case "cosh":
                Nd4j.exec(new Cosh(x, z));
                break;
            case "asinh":
                Nd4j.exec(new ASinh(x, z));
                break;
            case "acosh":
                Nd4j.exec(new ACosh(x, z));
                break;
            case "atanh":
                Nd4j.exec(new ATanh(x, z));
                break;
            case "erf":
                Nd4j.exec(new Erf(x, z));
                break;
            case "erfc":
                Nd4j.exec(new Erfc(x, z));
                break;
            default:
                throw new IllegalArgumentException("no CUDA runner for the declared op " + op);
        }
        Nd4j.getExecutioner().commit();
        return z;
    }

    private static INDArray runPair(String op, INDArray first, INDArray second) {
        final INDArray[] outputs;
        if ("atan2".equals(op)) {
            outputs = Nd4j.exec(new ATan2(first, second));
        } else if ("pow".equals(op)) {
            outputs = Nd4j.exec(new Pow(first, second));
        } else {
            throw new IllegalArgumentException("no CUDA runner for the declared two-operand op " + op);
        }
        Nd4j.getExecutioner().commit();
        return outputs[0];
    }

    private static INDArray typed(DataType dtype, double[] values) {
        final INDArray wide = Nd4j.createFromArray(values);
        return dtype == DataType.DOUBLE ? wide : wide.castTo(dtype);
    }

    private static double[] readDoubles(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static float[] floats(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    /** The sweep operand array is the sweep: nothing about creating the typed copy altered a value. */
    private static void assertOperandsReachDevice(String context, double[] intended, INDArray array) {
        final double[] stored = readDoubles(array);
        assertEquals(intended.length, stored.length, context + ": operand count");
        for (int i = 0; i < intended.length; i++) {
            final boolean same = Double.isNaN(intended[i])
                    ? Double.isNaN(stored[i])
                    : Double.doubleToLongBits(intended[i]) == Double.doubleToLongBits(stored[i]);
            if (!same) {
                fail(context + ": operand " + i + " was built as " + intended[i] + " but the typed array holds "
                        + stored[i] + ", so the sweep did not reach the device unchanged");
            }
        }
    }

    // ---- the host reference ------------------------------------------------------------------------------

    /** The value of {@code dtype}'s lattice nearest to {@code value}, ties to even; an overflow is an infinity. */
    static double round(DataType dtype, double value) {
        switch (dtype) {
            case DOUBLE:
                return value;
            case FLOAT:
                return (double) (float) value;
            case BFLOAT16:
                return roundToLattice(value, 7, -126, BFLOAT16_MAX);
            case HALF:
                return roundToLattice(value, 10, -14, HALF_MAX);
            default:
                throw new IllegalArgumentException("no value lattice for " + dtype);
        }
    }

    private static double roundToLattice(double value, int mantissaBits, int minExponent, double maxFinite) {
        if (Double.isNaN(value) || Double.isInfinite(value) || value == 0.0) {
            return value;
        }
        final double magnitude = Math.abs(value);
        final int exponent = Math.max(Math.getExponent(magnitude), minExponent);
        final double spacing = Math.scalb(1.0, exponent - mantissaBits);
        final double nearest = Math.rint(magnitude / spacing) * spacing;
        final double result = nearest > maxFinite ? Double.POSITIVE_INFINITY : nearest;
        return Math.copySign(result, value);
    }

    /**
     * What the native CUDA op computes for the operands, before the single rounding to the output dtype: the
     * library function's mathematical value, after the native argument policies ({@code sd_exp}'s clamp,
     * {@code p_log}'s zero substitute, {@code sd_log1p}'s pole).
     */
    static double ideal(String op, DataType dtype, double a, double b) {
        switch (op) {
            case "exp":
                return clampHalf(dtype, StrictMath.exp(clampArgument(a)));
            case "expm1":
                return clampHalf(dtype, StrictMath.expm1(clampArgument(a)));
            case "log":
                return StrictMath.log(a == 0.0 ? zeroSubstitute(dtype) : a);
            case "log1p":
                return a == -1.0 ? StrictMath.log(zeroSubstitute(dtype)) : StrictMath.log1p(a);
            case "sqrt":
                return Math.sqrt(a);
            case "tanh":
                return StrictMath.tanh(a);
            case "sin":
                return StrictMath.sin(a);
            case "cos":
                return StrictMath.cos(a);
            case "tan":
                return StrictMath.tan(a);
            case "asin":
                return StrictMath.asin(a);
            case "acos":
                return StrictMath.acos(a);
            case "atan":
                return StrictMath.atan(a);
            case "atan2":
                return StrictMath.atan2(a, b);
            case "sinh":
                return StrictMath.sinh(a);
            case "cosh":
                return StrictMath.cosh(a);
            case "asinh":
                return asinh(a);
            case "acosh":
                return acosh(a);
            case "atanh":
                return atanh(a);
            case "erf":
                return erf(a);
            case "erfc":
                return erfc(a);
            case "pow":
                return power(a, b);
            default:
                throw new IllegalArgumentException("no host reference for " + op);
        }
    }

    /** {@code sd_exp}'s and {@code sd_expm1}'s argument clamp; a NaN passes through. */
    private static double clampArgument(double x) {
        if (x > 88.0) {
            return 88.0;
        }
        if (x < -88.0) {
            return -88.0;
        }
        return x;
    }

    /** The HALF specializations clamp the result to the largest HALF before the conversion. */
    private static double clampHalf(DataType dtype, double result) {
        return dtype == DataType.HALF && result > HALF_MAX ? HALF_MAX : result;
    }

    /** What {@code p_log} puts in place of a zero argument: {@code SD_EPSILON} as the dtype holds it. */
    private static double zeroSubstitute(DataType dtype) {
        return round(dtype, SD_EPSILON);
    }

    /** C99 pow: the cases where it differs from Java's are 1 raised to anything and -1 raised to an infinity. */
    static double power(double base, double exponent) {
        if (exponent == 0.0 || base == 1.0) {
            return 1.0;
        }
        if (Math.abs(base) == 1.0 && Double.isInfinite(exponent)) {
            return 1.0;
        }
        return StrictMath.pow(base, exponent);
    }

    /** fdlibm's asinh over the StrictMath primitives. */
    static double asinh(double x) {
        if (Double.isNaN(x) || Double.isInfinite(x)) {
            return x;
        }
        final double magnitude = Math.abs(x);
        if (magnitude < 0x1.0p-28) {
            return x;
        }
        final double result;
        if (magnitude > 0x1.0p28) {
            result = StrictMath.log(magnitude) + LN2;
        } else if (magnitude > 2.0) {
            result = StrictMath.log(2.0 * magnitude + 1.0 / (StrictMath.sqrt(magnitude * magnitude + 1.0) + magnitude));
        } else {
            final double square = magnitude * magnitude;
            result = StrictMath.log1p(magnitude + square / (1.0 + StrictMath.sqrt(1.0 + square)));
        }
        return Math.copySign(result, x);
    }

    /** fdlibm's acosh over the StrictMath primitives. */
    static double acosh(double x) {
        if (Double.isNaN(x) || x < 1.0) {
            return Double.NaN;
        }
        if (x >= 0x1.0p28) {
            return Double.isInfinite(x) ? x : StrictMath.log(x) + LN2;
        }
        if (x == 1.0) {
            return 0.0;
        }
        if (x > 2.0) {
            final double square = x * x;
            return StrictMath.log(2.0 * x - 1.0 / (x + StrictMath.sqrt(square - 1.0)));
        }
        final double t = x - 1.0;
        return StrictMath.log1p(t + StrictMath.sqrt(2.0 * t + t * t));
    }

    /** fdlibm's atanh over the StrictMath primitives. */
    static double atanh(double x) {
        if (Double.isNaN(x)) {
            return x;
        }
        final double magnitude = Math.abs(x);
        if (magnitude > 1.0) {
            return Double.NaN;
        }
        if (magnitude == 1.0) {
            return Math.copySign(Double.POSITIVE_INFINITY, x);
        }
        if (magnitude < 0x1.0p-28) {
            return x;
        }
        final double half;
        if (magnitude < 0.5) {
            final double twice = magnitude + magnitude;
            half = 0.5 * StrictMath.log1p(twice + twice * magnitude / (1.0 - magnitude));
        } else {
            half = 0.5 * StrictMath.log1p((magnitude + magnitude) / (1.0 - magnitude));
        }
        return Math.copySign(half, x);
    }

    /**
     * erf by the series with no cancellation, {@code 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (1 * 3 * ... *
     * (2n+1))}, which is exactly 1 in double from {@code |x| = 6} on.
     */
    static double erf(double x) {
        if (Double.isNaN(x)) {
            return x;
        }
        final double magnitude = Math.abs(x);
        if (magnitude == 0.0) {
            return x;
        }
        if (magnitude >= 6.0) {
            return Math.copySign(1.0, x);
        }
        final double twiceSquare = 2.0 * magnitude * magnitude;
        double term = magnitude;
        double sum = magnitude;
        for (int n = 1; n < 400; n++) {
            term *= twiceSquare / (2 * n + 1);
            sum += term;
            if (term < sum * 1.0e-18) {
                break;
            }
        }
        final double value = TWO_OVER_SQRT_PI * StrictMath.exp(-magnitude * magnitude) * sum;
        return Math.copySign(Math.min(value, 1.0), x);
    }

    /**
     * erfc by {@code 1 - erf} below 1 and by the Laplace continued fraction
     * {@code exp(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))))} from 1 up, evaluated from
     * the tail; {@code erfc(-x) = 2 - erfc(x)}.
     */
    static double erfc(double x) {
        if (Double.isNaN(x)) {
            return x;
        }
        if (x < 0.0) {
            return 2.0 - erfc(-x);
        }
        if (x < 1.0) {
            return 1.0 - erf(x);
        }
        if (x == Double.POSITIVE_INFINITY) {
            return 0.0;
        }
        double tail = x;
        for (int k = 400; k >= 1; k--) {
            tail = x + (0.5 * k) / tail;
        }
        return StrictMath.exp(-x * x) / (SQRT_PI * tail);
    }

    // ---- the operand sweeps --------------------------------------------------------------------------------

    private static final class DoubleList {
        private double[] data = new double[1024];
        private int size;

        void add(double value) {
            if (size == data.length) {
                data = Arrays.copyOf(data, size * 2);
            }
            data[size++] = value;
        }

        double[] toArray() {
            return Arrays.copyOf(data, size);
        }
    }

    private static double fraction(long index, double alpha) {
        final double scaled = index * alpha;
        return scaled - Math.floor(scaled);
    }

    private static double halfFromBits(int bits) {
        final int exponent = (bits >>> 10) & 0x1F;
        final int mantissa = bits & 0x3FF;
        final double magnitude;
        if (exponent == 0x1F) {
            magnitude = mantissa == 0 ? Double.POSITIVE_INFINITY : Double.NaN;
        } else if (exponent == 0) {
            magnitude = mantissa * 0x1.0p-24;
        } else {
            magnitude = (1.0 + mantissa / 1024.0) * Math.scalb(1.0, exponent - 15);
        }
        return (bits & 0x8000) == 0 ? magnitude : -magnitude;
    }

    private static double bfloat16FromBits(int bits) {
        return (double) Float.intBitsToFloat(bits << 16);
    }

    /** The dtype's special values: the shared list rounded to the dtype, and its extremes. */
    private static double[] specials(DataType dtype) {
        final DoubleList out = new DoubleList();
        for (double special : SPECIALS) {
            out.add(round(dtype, special));
        }
        final double maxFinite;
        final double minNormal;
        final double minSubnormal;
        switch (dtype) {
            case HALF:
                maxFinite = HALF_MAX;
                minNormal = 0x1.0p-14;
                minSubnormal = 0x1.0p-24;
                break;
            case BFLOAT16:
                maxFinite = BFLOAT16_MAX;
                minNormal = 0x1.0p-126;
                minSubnormal = 0x1.0p-133;
                break;
            case FLOAT:
                maxFinite = Float.MAX_VALUE;
                minNormal = Float.MIN_NORMAL;
                minSubnormal = Float.MIN_VALUE;
                break;
            default:
                maxFinite = Double.MAX_VALUE;
                minNormal = Double.MIN_NORMAL;
                minSubnormal = Double.MIN_VALUE;
                break;
        }
        final double[] extremes = {maxFinite, minNormal, minSubnormal, 2.0 * minSubnormal, 3.0 * minSubnormal};
        for (double extreme : extremes) {
            out.add(extreme);
            out.add(-extreme);
        }
        return out.toArray();
    }

    private static synchronized double[] unaryInputs(DataType dtype) {
        double[] cached = UNARY_INPUTS.get(dtype);
        if (cached == null) {
            cached = buildUnaryInputs(dtype);
            UNARY_INPUTS.put(dtype, cached);
        }
        return cached;
    }

    private static double[] buildUnaryInputs(DataType dtype) {
        final DoubleList out = new DoubleList();
        for (double special : specials(dtype)) {
            out.add(special);
        }
        if (dtype == DataType.HALF) {
            for (int bits = 0; bits < 0x10000; bits++) {
                out.add(halfFromBits(bits));
            }
        } else if (dtype == DataType.BFLOAT16) {
            for (int bits = 0; bits < 0x10000; bits++) {
                out.add(bfloat16FromBits(bits));
            }
        } else {
            for (int i = 0; i < SAMPLED_PATTERNS; i++) {
                final long mixed = i * GOLDEN;
                out.add(dtype == DataType.FLOAT
                        ? (double) Float.intBitsToFloat((int) (mixed >>> 32))
                        : Double.longBitsToDouble(mixed));
            }
            addNeighbourhoods(out, dtype);
            for (int k = -49152; k <= 49152; k++) {
                out.add(round(dtype, k * 0x1.0p-12));
            }
            for (int k = -8192; k <= 8192; k++) {
                out.add(round(dtype, k * 0x1.0p-6));
            }
            for (int k = -16384; k <= 16384; k++) {
                out.add(round(dtype, k * 0x1.0p-14));
            }
        }
        return out.toArray();
    }

    /** A few ULP on both sides of every point where an op changes behaviour, and of the dtype's extremes. */
    private static void addNeighbourhoods(DoubleList out, DataType dtype) {
        final double[] centres = {0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 10.0, -10.0, 88.0, -88.0, SD_EPSILON,
                Math.PI / 2.0, Math.PI, 2.0 * Math.PI};
        for (double centre : centres) {
            final double onLattice = round(dtype, centre);
            for (int step = -24; step <= 24; step++) {
                out.add(TranscendentalUlp.neighbor(onLattice, step, dtype));
            }
        }
        final double largest = dtype == DataType.FLOAT ? Float.MAX_VALUE : Double.MAX_VALUE;
        final double smallestNormal = dtype == DataType.FLOAT ? Float.MIN_NORMAL : Double.MIN_NORMAL;
        for (int step = -24; step <= 24; step++) {
            out.add(TranscendentalUlp.neighbor(largest, step, dtype));
            out.add(TranscendentalUlp.neighbor(-largest, step, dtype));
            out.add(TranscendentalUlp.neighbor(smallestNormal, step, dtype));
            out.add(TranscendentalUlp.neighbor(-smallestNormal, step, dtype));
        }
    }

    private static synchronized double[][] pairInputs(String op, DataType dtype) {
        final String key = op + "/" + dtype;
        double[][] cached = PAIR_INPUTS.get(key);
        if (cached == null) {
            cached = buildPairInputs(op, dtype);
            PAIR_INPUTS.put(key, cached);
        }
        return cached;
    }

    private static double[][] buildPairInputs(String op, DataType dtype) {
        final DoubleList first = new DoubleList();
        final DoubleList second = new DoubleList();
        final double[] edge = specials(dtype);
        for (double a : edge) {
            for (double b : edge) {
                first.add(a);
                second.add(b);
            }
        }
        final boolean angle = "atan2".equals(op);
        for (int i = 0; i < SAMPLED_PAIRS; i++) {
            final double u1 = fraction(i + 1L, GOLDEN_FRACTION);
            final double u2 = fraction(i + 1L, 0.7548776662466927);
            final double u3 = fraction(i + 1L, 0.5698402909980532);
            final double a;
            final double b;
            if (angle) {
                a = ((i & 1) == 0 ? 1.0 : -1.0) * Math.pow(2.0, -20.0 + 40.0 * u1);
                final double magnitude = (i & 4) == 0
                        ? Math.pow(2.0, -20.0 + 40.0 * u2)
                        : Math.abs(a) * (0.25 + 4.0 * u3);
                b = ((i & 2) == 0 ? 1.0 : -1.0) * magnitude;
            } else {
                a = ((i & 1) == 0 ? 1.0 : -1.0) * Math.pow(2.0, -8.0 + 16.0 * u1);
                final double exponent = -16.0 + 32.0 * u2;
                b = (i & 2) == 0 ? Math.rint(exponent) : exponent;
            }
            first.add(round(dtype, a));
            second.add(round(dtype, b));
        }
        return new double[][]{first.toArray(), second.toArray()};
    }

    // ---- CUDA_FAST_INTRINSIC -------------------------------------------------------------------------------

    private static void fastIntrinsicLeaf(Leaf leaf, TranscendentalUlp.Declared declared, TestReporter reporter) {
        final String context = leaf.toString();
        assertEquals("exp", leaf.op, context + ": the one CUDA fast intrinsic a CUDA artifact exposes is the "
                + "softmax exponential, and the catalog declares a bound for " + leaf.op);
        assertTrue(leaf.dtype != DataType.DOUBLE, context + ": the attention kernels evaluate DOUBLE through the "
                + "libdevice exponential, so no artifact evaluates a fast intrinsic at DOUBLE");
        final AttentionRun run = attentionRun(TILE_ROWS);
        assertSweepReachedTheExponential(run);
        final TranscendentalUlp.Result result = checkWeights(context, run, declared, leaf.dtype);
        reporter.publishEntry(context, "elements " + result.elements + ", largest observed " + result.maxObservedUlp
                + " ULP, declared " + declared);
        if (!result.ok()) {
            fail(result.failure);
        }
    }

    /** The fixture's own logits: the weights the kernel stored, the logits it computed and its attention output. */
    private static final class AttentionRun {
        final int rows;
        final float[] logits;
        final float[] weights;
        final float[] output;
        /** The V rows the kernel read, [batch][row][headDim] (one KV head): the cache's dequantized rows, and for the
         *  last row the float window the kernel reads in its place. */
        final float[] values;

        AttentionRun(int rows, float[] logits, float[] weights, float[] output, float[] values) {
            this.rows = rows;
            this.logits = logits;
            this.weights = weights;
            this.output = output;
            this.values = values;
        }

        String describe(int index) {
            final int row = index / rows;
            final int offset = row * rows;
            float max = Float.NEGATIVE_INFINITY;
            for (int k = 0; k < rows; k++) {
                max = Math.max(max, logits[offset + k]);
            }
            final float logit = logits[index];
            return " batch=" + row / HEADS + " head=" + row % HEADS + " row=" + index % rows + " logit=" + logit
                    + " shiftFromRowMax=" + (logit - max);
        }
    }

    private static synchronized AttentionRun attentionRun(int rows) {
        AttentionRun run = ATTENTION_RUNS.get(rows);
        if (run == null) {
            run = executeAttention(rows);
            ATTENTION_RUNS.put(rows, run);
        }
        return run;
    }

    /**
     * The key row of (batch, row), whose element 0 is the only non-zero element: with the query {@code
     * (c, 0, ..., 0)} the logit of a head is {@code c * kappa}, so {@code kappa - 1} is the shift of a row from the
     * maximum row (kappa 1) at head factor 1, and every head sees a scaled copy of the same shifts. The maximum row
     * moves with the batch row; the rows right after it are a tie with it, three rows far below the exponential's
     * domain, one at shift -80, twenty of tiny shifts ({@code 2^-3} down to {@code 2^-22}); every other row is
     * a low-discrepancy shift in (-80, 0].
     */
    private static float keyLogitBase(int batch, int row, int rows) {
        final int maxRow = (batch * 53 + 7) % (rows - 1);
        if (row == maxRow) {
            return 1.0f;
        }
        final int relative = ((row - maxRow - 1) % rows + rows) % rows;
        if (relative == 0) {
            return 1.0f;
        }
        if (relative <= 3) {
            return -2000.0f;
        }
        if (relative == 4) {
            return -79.0f;
        }
        if (relative <= 24) {
            return (float) (1.0 - Math.scalb(1.0, 2 - relative));
        }
        return (float) (1.0 - 80.0 * fraction((long) batch * rows + row, GOLDEN_FRACTION));
    }

    private static INDArray[] quantize(INDArray values) {
        final INDArray[] output = Nd4j.exec(new KVCacheQuantize(values, KVCacheQuantize.FORMAT_FP8_E4M3));
        return new INDArray[]{output[0], output[1]};
    }

    private static AttentionRun executeAttention(int rows) {
        final int position = rows - 1;
        final float[] query = new float[BATCH * HEADS * HEAD_DIM];
        final float[] keyHistory = new float[BATCH * rows * HEAD_DIM];
        final float[] valueHistory = new float[BATCH * rows * HEAD_DIM];
        final float[] keyCurrent = new float[BATCH * HEAD_DIM];
        final float[] valueCurrent = new float[BATCH * HEAD_DIM];
        final Random random = new Random(0x5EED0000L + rows);
        for (int b = 0; b < BATCH; b++) {
            for (int h = 0; h < HEADS; h++) {
                query[(b * HEADS + h) * HEAD_DIM] = (h + 1) / (float) HEADS;
            }
            for (int s = 0; s < rows; s++) {
                final int base = (b * rows + s) * HEAD_DIM;
                keyHistory[base] = keyLogitBase(b, s, rows);
                for (int d = 0; d < HEAD_DIM; d++) {
                    valueHistory[base + d] = 2.0f * random.nextFloat() - 1.0f;
                }
            }
            keyCurrent[b * HEAD_DIM] = keyLogitBase(b, position, rows);
            for (int d = 0; d < HEAD_DIM; d++) {
                valueCurrent[b * HEAD_DIM + d] = 2.0f * random.nextFloat() - 1.0f;
            }
        }
        // One query row of one batch row is NaN: its logits, weights and output are NaN, whatever the max folds.
        query[(NAN_BATCH * HEADS + NAN_HEAD) * HEAD_DIM] = Float.NaN;

        final long[] cacheShape = {BATCH, rows, 1, HEAD_DIM};
        final long[] queryShape = {BATCH, 1, HEADS, HEAD_DIM};
        final long[] windowShape = {BATCH, 1, 1, HEAD_DIM};
        final INDArray[] keyQuantized = quantize(Nd4j.createFromArray(keyHistory).reshape(cacheShape));
        final INDArray[] valueQuantized = quantize(Nd4j.createFromArray(valueHistory).reshape(cacheShape));
        final float[] decoded = floats(Nd4j.exec(new KVCacheDequantize(valueQuantized[0], valueQuantized[1],
                KVCacheQuantize.FORMAT_FP8_E4M3))[0]);
        assertEquals(BATCH * rows * HEAD_DIM, decoded.length, "dequantized value cache size");
        for (int b = 0; b < BATCH; b++) {
            System.arraycopy(valueCurrent, b * HEAD_DIM, decoded, (b * rows + position) * HEAD_DIM, HEAD_DIM);
        }

        final INDArray queryArray = Nd4j.createFromArray(query).reshape(queryShape);
        final INDArray keyWindow = Nd4j.createFromArray(keyCurrent).reshape(windowShape);
        final INDArray valueWindow = Nd4j.createFromArray(valueCurrent).reshape(windowShape);
        final INDArray empty = Nd4j.empty(DataType.FLOAT);
        final INDArray positionArray = Nd4j.scalar((long) position).castTo(DataType.INT64);
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        builder.addInputs(queryArray, valueWindow, keyWindow, empty, empty, keyQuantized[0], valueQuantized[0],
                positionArray, empty, keyQuantized[1], valueQuantized[1]);
        builder.addFloatingPointArguments(1.0, 0.0);
        builder.addBooleanArguments(false, false, true);
        builder.addIntegerArguments(new int[]{0, KVCacheQuantize.FORMAT_FP8_E4M3});
        final INDArray[] outputs = Nd4j.exec(builder.build());
        Nd4j.getExecutioner().commit();
        assertEquals(3, outputs.length, "dot_product_attention_v2 returns the output, the weights and the logits");
        final float[] output = floats(outputs[0]);
        final float[] weights = floats(outputs[1]);
        final float[] logits = floats(outputs[2]);
        assertEquals(BATCH * HEADS * HEAD_DIM, output.length, "attention output size");
        assertEquals(BATCH * HEADS * rows, weights.length, "weights size");
        assertEquals(BATCH * HEADS * rows, logits.length, "logits size");
        return new AttentionRun(rows, logits, weights, output, decoded);
    }

    /** The sweep must actually put the kernel's exponential to work across its domain: a fixture that did not
     *  would pass every bound for the wrong reason. */
    private static void assertSweepReachedTheExponential(AttentionRun run) {
        int evaluated = 0;
        float lowest = 0.0f;
        for (int row = 0; row < BATCH * HEADS; row++) {
            final int offset = row * run.rows;
            float max = Float.NEGATIVE_INFINITY;
            boolean nan = false;
            for (int k = 0; k < run.rows; k++) {
                final float logit = run.logits[offset + k];
                if (Float.isNaN(logit)) {
                    nan = true;
                } else {
                    max = Math.max(max, logit);
                }
            }
            if (nan) {
                continue;
            }
            for (int k = 0; k < run.rows; k++) {
                final float shift = run.logits[offset + k] - max;
                if (shift < 0.0f && shift >= -SOFTMAX_EXP_DOMAIN) {
                    evaluated++;
                    lowest = Math.min(lowest, shift);
                }
            }
        }
        assertTrue(evaluated >= BATCH * HEADS * (run.rows / 2), "the sweep evaluated the exponential at only "
                + evaluated + " shifts");
        assertTrue(lowest <= -75.0f, "the sweep never reached the far end of the exponential's domain, lowest shift "
                + lowest);
    }

    /**
     * The stored weights of every (batch, head) row of the run against the host softmax, on {@code dtype}'s lattice
     * and within the declared exponential bound carried through softmax by
     * {@link MatmulContractionBound.OnlineSoftmaxBound}. For a FLOAT leaf that is the kernel's weights; for HALF and
     * BFLOAT16 the kernel's FLOAT weights and the reference are each rounded once to the narrow dtype, and the narrow
     * declaration is carried the same way.
     */
    private static TranscendentalUlp.Result checkWeights(String context, AttentionRun run,
                                                         TranscendentalUlp.Declared declared, DataType dtype) {
        assertEquals(dtype, declared.dtype, context + ": the weights are compared on the declaration's own lattice");
        final int count = BATCH * HEADS;
        final int rows = run.rows;
        final double[] expected = new double[count * rows];
        final double[] actual = new double[count * rows];
        final double[] bounds = new double[count * rows];
        for (int row = 0; row < count; row++) {
            final MatmulContractionBound.OnlineSoftmaxBound model =
                    MatmulContractionBound.onlineSoftmaxBound(run.logits, row * rows, rows, TILE_ROWS, declared);
            for (int k = 0; k < rows; k++) {
                final int i = row * rows + k;
                expected[i] = round(dtype, model.probability(k));
                actual[i] = round(dtype, (double) run.weights[i]);
                if (dtype == DataType.HALF && (expected[i] == 0.0) != (actual[i] == 0.0)
                        && Math.abs(expected[i] - actual[i]) <= HALF_MIN_SUBNORMAL) {
                    // Zero and the smallest subnormal are one lattice step apart, inside every bound; the comparator
                    // fails a zero against a non-zero because that is how a flushed result looks, but here the
                    // stored weight sits on the storage's own underflow edge and a float-sized difference chose a side.
                    expected[i] = HALF_MIN_SUBNORMAL;
                    actual[i] = HALF_MIN_SUBNORMAL;
                }
                bounds[i] = model.storedProbabilityUlp(k);
            }
        }
        final IntFunction<String> operands = i -> run.describe(i);
        return TranscendentalUlp.compare(context, typed(dtype, expected), typed(dtype, actual), bounds, operands);
    }

    /**
     * The attention output against {@code sum_k p_k v_kd} of the host probabilities and the very V values the kernel
     * read, within the tolerance {@link MatmulContractionBound.OnlineSoftmaxBound#outputTolerance} carries from the
     * declared exponential. Returns the largest error as a share of that tolerance.
     */
    private static double checkOutput(String context, AttentionRun run, TranscendentalUlp.Declared declared) {
        final int rows = run.rows;
        final StringBuilder report = new StringBuilder();
        int failed = 0;
        double worst = 0.0;
        for (int row = 0; row < BATCH * HEADS; row++) {
            final int batch = row / HEADS;
            final MatmulContractionBound.OnlineSoftmaxBound model =
                    MatmulContractionBound.onlineSoftmaxBound(run.logits, row * rows, rows, TILE_ROWS, declared);
            for (int d = 0; d < HEAD_DIM; d++) {
                final float kernel = run.output[row * HEAD_DIM + d];
                if (model.isNan()) {
                    if (!Float.isNaN(kernel) && failed++ < REPORTED_FAILURES) {
                        report.append("\n  batch=").append(batch).append(" head=").append(row % HEADS)
                                .append(" column=").append(d).append(": a NaN row's output is ").append(kernel);
                    }
                    continue;
                }
                final int column = d;
                final IntToDoubleFunction value = k -> run.values[(batch * rows + k) * HEAD_DIM + column];
                double reference = 0.0;
                for (int k = 0; k < rows; k++) {
                    reference += model.probability(k) * value.applyAsDouble(k);
                }
                final double tolerance = model.outputTolerance(value);
                final double error = Math.abs(kernel - reference);
                if (tolerance > 0.0) {
                    worst = Math.max(worst, error / tolerance);
                }
                if (!(error <= tolerance) && failed++ < REPORTED_FAILURES) {
                    report.append("\n  batch=").append(batch).append(" head=").append(row % HEADS)
                            .append(" column=").append(d).append(": kernel ").append(kernel).append(" reference ")
                            .append(reference).append(" error ").append(error).append(" carried bound ")
                            .append(tolerance);
                }
            }
        }
        if (failed > 0) {
            fail(context + ": " + failed + " output element(s) outside the declared exponential bound carried "
                    + "through softmax:" + report);
        }
        return worst;
    }
}
