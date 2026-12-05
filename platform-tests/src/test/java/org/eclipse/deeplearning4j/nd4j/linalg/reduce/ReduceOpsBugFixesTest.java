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

package org.eclipse.deeplearning4j.nd4j.linalg.reduce;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression coverage for a batch of native (libnd4j) reduce-op bug fixes:
 *
 * <ul>
 *   <li>empty-input Mean yields NaN (numpy semantics), both full and partial (TAD) reduction;</li>
 *   <li>Max's identity for integer types is the true min, not a negated infinityOrMax (which
 *       wraps for unsigned types and is off-by-one for signed types);</li>
 *   <li>Norm1/AMean/NormFrobenius/NormP over an integer type's MIN take |x| after widening, so
 *       |MIN| does not wrap back to MIN;</li>
 *   <li>argmax/argmin/argamax/argamin index-reduce identities do not seed "current" from the
 *       raw (possibly NaN or negative) first element;</li>
 *   <li>arg* op axis precedence agrees between exec and the shape function (iArgs win over a
 *       second tensor input whenever iArgs are non-empty);</li>
 *   <li>norm's p-norm mode does not null-deref on a missing extraParams buffer;</li>
 *   <li>reduce_logsumexp works on integer input instead of throwing inside a SameOps dtype
 *       check;</li>
 *   <li>reduce_prod on integer input returns an integer result (it is a SAME-mode reduction).</li>
 *   <li>reduce_logsumexp on an empty input yields -inf everywhere instead of crashing inside
 *       TransformLoops on a null buffer;</li>
 *   <li>reduce_variance/reduce_stdev normalize negative iArgs axes (e.g. {-1}) before building a
 *       TAD pack, instead of handing the raw negative value to ConstantTadHelper;</li>
 *   <li>reduce_variance with keepDims + biasCorrected produces the correct Bessel-corrected
 *       (n-1 denominator) result via the native path, not the oneDNN platform helper's
 *       population-variance-only, precision-losing E[x^2]-E[x]^2 shortcut;</li>
 *   <li>SummaryStatsData's Welford variance() / varianceBiasCorrected() return a deterministic
 *       NaN whenever the accumulated mean is non-finite (an input element was +-inf or NaN),
 *       regardless of where in the merge order that element landed.</li>
 *   <li>reduce_prod_bp/cumprod_bp compute the backward pass as prod(x)/x resp. a divide-by-x
 *       scan step, so a zero anywhere in the reduction group/scan produced NaN (0/0) or Inf
 *       (nonzero/0) instead of the true (finite) gradient; both now use a division-free
 *       exclusive-prefix*exclusive-suffix product (reduce_prod_bp) or prefix-product times a
 *       dedicated backward affine recurrence (cumprod_bp), exact for any number of zeros.</li>
 * </ul>
 */
@NativeTag
public class ReduceOpsBugFixesTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    // ---- empty-input Mean => NaN everywhere -----------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyMeanFullReductionIsNaN(Nd4jBackend backend) {
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.FLOAT16, DataType.BFLOAT16}) {
            INDArray empty = Nd4j.create(dt, 0);
            assertTrue(empty.isEmpty(), "array should be empty for " + dt);
            double mean = empty.meanNumber().doubleValue();
            assertTrue(Double.isNaN(mean),
                    "full-reduction mean of an empty " + dt + " array must be NaN (numpy semantics), was " + mean);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyMeanPartialReductionIsNaN(Nd4jBackend backend) {
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.FLOAT16, DataType.BFLOAT16}) {
            INDArray x = Nd4j.create(dt, 2, 0, 3);
            INDArray reduced = x.mean(false, 1);
            assertArrayEquals(new long[]{2, 3}, reduced.shape(), "reduced shape for " + dt);
            assertFalse(reduced.isEmpty(), "output of a partial reduction over a non-empty dim must not be empty for " + dt);
            double[] vals = reduced.castTo(DataType.DOUBLE).data().asDouble();
            for (double v : vals) {
                assertTrue(Double.isNaN(v),
                        "partial (TAD) reduction mean of an empty-along-axis " + dt + " array must be NaN everywhere, got " + v);
            }
        }
    }

    // ---- Max identity for integer types ----------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxOfAllZeroUint8SliceIsZero(Nd4jBackend backend) {
        // Old bug: Max's integer identity was -infinityOrMax<uint8_t>() = -255, which wraps to
        // 1 under unsigned arithmetic, so Max over an all-zero uint8 slice incorrectly returned
        // 1 instead of 0 (the true minimum, and the correct answer here).
        INDArray x = Nd4j.create(DataType.UINT8, 4).assign(0);
        assertEquals(0, x.maxNumber().intValue());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxOfAllMinInt32SliceIsMin(Nd4jBackend backend) {
        // Old bug: Max's integer identity was -infinityOrMax<int32_t>() = -(INT32_MAX) =
        // INT32_MIN + 1, off by one from the true minimum, so Max over a slice that is
        // entirely INT32_MIN incorrectly returned INT32_MIN + 1 instead of INT32_MIN.
        INDArray x = Nd4j.create(DataType.INT32, 4).assign(Integer.MIN_VALUE);
        assertEquals(Integer.MIN_VALUE, x.maxNumber().intValue());
    }

    // ---- abs-based reductions over an integer type's MIN -------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAbsReductionsOfIntegerMinDoNotWrap(Nd4jBackend backend) {
        // Old bug: Norm1/AMean/NormFrobenius/NormP took |x| in the input's own storage type
        // before widening, and |MIN| does not fit there (abs of INT8 -128 wraps back to -128),
        // so norm1 of [-128, 1] came out -127 and the p-norm took a cube root of a negative
        // sum. ops.h now widens to InterType before abs.
        DataType[] types = {DataType.INT8, DataType.INT16, DataType.INT32};
        int[] mins = {Byte.MIN_VALUE, Short.MIN_VALUE, Integer.MIN_VALUE};
        for (int t = 0; t < types.length; t++) {
            INDArray x = Nd4j.createFromArray(new int[][]{{mins[t], 1}}).castTo(types[t]);
            double magnitude = -(double) mins[t];
            String context = types[t] + " [" + mins[t] + ", 1]";
            double tolerance = magnitude * 1e-6;

            assertEquals(magnitude + 1.0, x.norm1Number().doubleValue(), tolerance, "norm1 " + context);
            assertEquals((magnitude + 1.0) / 2.0, x.ameanNumber().doubleValue(), tolerance, "amean " + context);

            INDArray frobenius = Nd4j.scalar(DataType.FLOAT, 0.0f);
            Nd4j.exec(DynamicCustomOp.builder("norm")
                    .addInputs(x)
                    .addOutputs(frobenius)
                    .addFloatingPointArguments(0.0)
                    .build());
            assertEquals(Math.sqrt(magnitude * magnitude + 1.0), frobenius.getDouble(0), tolerance,
                    "frobenius " + context);

            INDArray pNorm = Nd4j.scalar(DataType.FLOAT, 0.0f);
            Nd4j.exec(DynamicCustomOp.builder("norm")
                    .addInputs(x)
                    .addOutputs(pNorm)
                    .addFloatingPointArguments(5.0, 3.0)
                    .build());
            assertEquals(Math.cbrt(magnitude * magnitude * magnitude + 1.0), pNorm.getDouble(0), tolerance,
                    "p=3 norm " + context);
        }
    }

    // ---- argmax/argmin/argamin seeding -------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgMaxNaNAtIndexZeroIsSkipped(Nd4jBackend backend) {
        // Old bug: seeding "current" with the raw x[0] (NaN) meant every later
        // "candidate > current" compared against NaN, which IEEE754 always evaluates false,
        // so argmax was permanently stuck at index 0 whenever x[0] was NaN.
        INDArray x = Nd4j.createFromArray(new double[]{Double.NaN, 1.0, 5.0, 3.0}).castTo(DataType.FLOAT);
        long idx = Nd4j.argMax(x).getLong(0);
        assertNotEquals(0L, idx, "argmax must not be stuck at the NaN seed index");
        assertEquals(2L, idx, "argmax should find 5.0 (the true max of the non-NaN values) at index 2");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgMinNaNAtIndexZeroIsSkipped(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[]{Double.NaN, 1.0, 5.0, 3.0}).castTo(DataType.FLOAT);
        long idx = Nd4j.argMin(x).getLong(0);
        assertNotEquals(0L, idx, "argmin must not be stuck at the NaN seed index");
        assertEquals(1L, idx, "argmin should find 1.0 (the true min of the non-NaN values) at index 1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgAminNegativeFirstElementIsNotStuckAtZero(Nd4jBackend backend) {
        // Old bug: seeding "current" with the raw (possibly negative) x[0] = -5.0 made every
        // later "abs(candidate) < current" comparison false (abs() is never negative), so
        // argamin was permanently stuck at index 0 whenever x[0] < 0.
        INDArray x = Nd4j.createFromArray(new double[]{-5.0, 1.0, 2.0, -0.5}).castTo(DataType.FLOAT);
        INDArray result = Nd4j.exec(new ArgAmin(new INDArray[]{x}, new long[]{0}))[0];
        long idx = result.getLong(0);
        assertNotEquals(0L, idx, "argamin must not be stuck at index 0 just because x[0] < 0");
        assertEquals(3L, idx, "argamin should find -0.5 (smallest absolute value) at index 3");
    }

    // ---- arg* op axis precedence: iArgs win over a second tensor input ---------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgMaxAxisPrecedenceIArgsWinOverInputTensor(Nd4jBackend backend) {
        // iArgs say axis=0; the second tensor input says axis=1. Before the fix, exec let
        // iArgs win while the shape function let the second input win, so a call like this
        // either threw a shape mismatch or wrote axis-0-shaped results into an axis-1-shaped
        // buffer. Both must now agree: iArgs wins, so the result must be the axis-0 reduction.
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 5, 3}, {4, 2, 6}}).castTo(DataType.FLOAT);
        INDArray axisTensor = Nd4j.createFromArray(new long[]{1});
        INDArray result = Nd4j.exec(new ArgMax(new INDArray[]{x, axisTensor}, null, false, 0L))[0];
        assertArrayEquals(new long[]{3}, result.shape());
        assertArrayEquals(new long[]{1, 0, 1}, result.castTo(DataType.INT64).data().asLong());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgMinAxisPrecedenceIArgsWinOverInputTensor(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 5, 3}, {4, 2, 6}}).castTo(DataType.FLOAT);
        INDArray axisTensor = Nd4j.createFromArray(new long[]{1});
        INDArray result = Nd4j.exec(new ArgMin(new INDArray[]{x, axisTensor}, null, false, 0L))[0];
        assertArrayEquals(new long[]{3}, result.shape());
        assertArrayEquals(new long[]{0, 1, 0}, result.castTo(DataType.INT64).data().asLong());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgAmaxAxisPrecedenceIArgsWinOverInputTensor(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 5, 3}, {4, 2, 6}}).castTo(DataType.FLOAT);
        INDArray axisTensor = Nd4j.createFromArray(new long[]{1});
        INDArray result = Nd4j.exec(new ArgAmax(new INDArray[]{x, axisTensor}, null, false, 0L))[0];
        assertArrayEquals(new long[]{3}, result.shape());
        assertArrayEquals(new long[]{1, 0, 1}, result.castTo(DataType.INT64).data().asLong());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgAminAxisPrecedenceIArgsWinOverInputTensor(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 5, 3}, {4, 2, 6}}).castTo(DataType.FLOAT);
        INDArray axisTensor = Nd4j.createFromArray(new long[]{1});
        INDArray result = Nd4j.exec(new ArgAmin(new INDArray[]{x, axisTensor}, null, false, 0L))[0];
        assertArrayEquals(new long[]{3}, result.shape());
        assertArrayEquals(new long[]{0, 1, 0}, result.castTo(DataType.INT64).data().asLong());
    }

    // ---- norm: p-norm mode ------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNormPModeComputesPNorm(Nd4jBackend backend) {
        // Old bug: the REQUIRE_TRUE check inspected iArgs (the reduction axes) instead of
        // TArguments, so it never actually validated that the exponent p was present, and
        // NormP ran with a null extraParams buffer, null-dereferencing when the kernel read
        // params[0]/extraParams[0]. mode=5 selects the default (p-norm) branch in norm.cpp's
        // switch (modes 0-4 are fro/euclidean/1/2/inf); T_ARG(1) is the exponent p=3.
        INDArray x = Nd4j.createFromArray(new double[]{1, 2, 3, 4}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("norm")
                .addInputs(x)
                .addIntegerArguments(0)
                .addFloatingPointArguments(5.0, 3.0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        double pNorm = result[0].getDouble(0);
        double expected = Math.pow(Math.pow(1, 3) + Math.pow(2, 3) + Math.pow(3, 3) + Math.pow(4, 3), 1.0 / 3.0);
        assertEquals(expected, pNorm, 1e-3);
    }

    // ---- reduce_logsumexp over integer input -------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceLogSumExpOnIntegerInput(Nd4jBackend backend) {
        // Old bug: DECLARE_TYPES allows ALL_INTS input, but the exec body unconditionally fed
        // the (integer) input into reduceNumber(reduce::Max, ...), a SameOps reduction that
        // requires target dtype == operand dtype; the target is always a float scalar, so this
        // threw for any integer input despite the op's own declared type contract allowing it.
        INDArray x = Nd4j.createFromArray(new int[]{1, 2, 3});
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_logsumexp")
                .addInputs(x)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertTrue(result[0].dataType().isFPType(), "reduce_logsumexp output must be floating point");
        double expected = Math.log(Math.exp(1) + Math.exp(2) + Math.exp(3));
        assertEquals(expected, result[0].getDouble(0), 1e-3);
    }

    // ---- reduce_prod over integer input stays integer (SAME-mode reduction) -----------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceProdOnIntegerInputStaysInteger(Nd4jBackend backend) {
        // Old bug: DECLARE_TYPES declared ALL_FLOATS output while the shape function (which
        // passes no explicit dtype to evalReduceShapeInfo) returns the input's own dtype --
        // reduce::Prod is a SAME reduction per REDUCE_SAME_OPS in legacy_ops.h -- so the
        // declared output types contradicted the actual shape-function contract for any
        // integer input.
        INDArray x = Nd4j.createFromArray(new int[]{2, 3, 4});
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_prod")
                .addInputs(x)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertEquals(DataType.INT32, result[0].dataType());
        assertEquals(24, result[0].getInt(0));
    }

    // ---- reduce_logsumexp on empty input => -inf everywhere --------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceLogSumExpEmptyInputIsNegativeInfinity(Nd4jBackend backend) {
        // Old bug: the max/exp/log pipeline assumed a non-null, non-empty input buffer and
        // crashed with "TransformLoops::loopTransform: Input x buffer was null!" on an empty
        // input. log(sum(exp(.))) over an empty set is log(0) = -inf for every surviving output
        // element (TF semantics, matches the two-pass MLX reference).
        INDArray x = Nd4j.create(DataType.FLOAT, 0, 4);
        assertTrue(x.isEmpty());
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_logsumexp")
                .addInputs(x)
                .addIntegerArguments(0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new long[]{4}, result[0].shape());
        assertFalse(result[0].isEmpty());
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertEquals(Double.NEGATIVE_INFINITY, v, "reduce_logsumexp over an empty axis must yield -inf");
        }
    }

    // ---- reduce_variance/reduce_stdev: negative iArgs must reduce along the correct axis ----

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceNegativeIArgReducesCorrectAxis(Nd4jBackend backend) {
        // Old bug: dimensions = *block.getIArguments() was never normalized when no second
        // tensor input was present, so the raw -1 flowed straight into
        // ConstantTadHelper::tadForDimensions() (which only range-checks a *local* shifted copy,
        // then builds the TAD pack from the original un-normalized vector), silently reducing
        // along the wrong axis. x[i] = i over shape {3,4,5}: each contiguous run of 5 along the
        // last axis is 5 consecutive integers, whose population variance is always 2.0
        // regardless of the run's starting offset.
        INDArray x = arange0to59().reshape('c', 3, 4, 5);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_variance")
                .addInputs(x)
                .addIntegerArguments(-1)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new long[]{3, 4}, result[0].shape());
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertEquals(2.0, v, 1e-6, "reduce_variance with iArgs={-1} must reduce along the last axis");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceStDevNegativeIArgReducesCorrectAxis(Nd4jBackend backend) {
        // Same root bug as testReduceVarianceNegativeIArgReducesCorrectAxis, but for reduce_stdev
        // (helpers::standardDeviation(), which has the identical raw-dimensions call site).
        INDArray x = arange0to59().reshape('c', 3, 4, 5);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_stdev")
                .addInputs(x)
                .addIntegerArguments(-1)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new long[]{3, 4}, result[0].shape());
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertEquals(Math.sqrt(2.0), v, 1e-6, "reduce_stdev with iArgs={-1} must reduce along the last axis");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceKeepDimsBiasCorrected(Nd4jBackend backend) {
        // Exercises the keepDims + biasCorrected combination: the oneDNN platform helper
        // intercepts every FLOAT32 call with matching input/output rank (i.e. every
        // keepDims=true call) but ignores biasCorrected entirely (always population
        // variance) and computes E[x^2]-E[x]^2, which both gives the wrong answer here and loses
        // precision to cancellation versus native Welford even when biasCorrected is false, so
        // this combination must route through the native path instead.
        // x[i] = i over shape {3,4,5}, reduced over axes {0,2} (keeping axis 1, size 4): for each
        // of the 4 output slots the 15 contributing values are {0..4, 20..24, 40..44} (shifted by
        // a constant that depends only on the kept index, so every slot has the same variance).
        // mean=22, sum of squared deviations = 2010+10+2010 = 4030, biasCorrected => /(15-1) =
        // 4030/14 = 287.857142857...
        INDArray x = arange0to59().reshape('c', 3, 4, 5);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_variance")
                .addInputs(x)
                .addIntegerArguments(0, 2)
                .addFloatingPointArguments(1.0, 1.0) // T_ARG(0)=keepDims, T_ARG(1)=biasCorrected
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new long[]{1, 4, 1}, result[0].shape());
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            // The output is FLOAT: 4030/14 rounds to 287.8571472 there.
            assertEquals(4030.0 / 14.0, v, 1e-4,
                    "reduce_variance with keepDims+biasCorrected must use the Bessel-corrected native result");
        }
    }

    private static INDArray arange0to59() {
        double[] flat = new double[60];
        for (int i = 0; i < 60; i++) flat[i] = i;
        return Nd4j.createFromArray(flat).castTo(DataType.FLOAT);
    }

    // ---- SummaryStatsData Welford variance: +-inf must give a deterministic NaN -----------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceWithPositiveInfinityEarlyIsNaN(Nd4jBackend backend) {
        // Old bug: the Welford merge made the running mean become +inf once the +inf element was
        // merged in; a *later* merge step then computed mean - mean = inf - inf = NaN, but if the
        // +inf element was instead among the last couple of merges, the result stayed +inf
        // instead of NaN -- an order-dependent result. numpy/TF and the two-pass definition all
        // agree variance of data containing +-inf is NaN (inf - inf is undefined) regardless of
        // position. This case puts +inf early (index 1 of 5).
        INDArray x = Nd4j.createFromArray(new double[]{1, Double.POSITIVE_INFINITY, 2, 3, 4}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_variance").addInputs(x).build();
        INDArray[] result = Nd4j.exec(op);
        assertTrue(Double.isNaN(result[0].getDouble(0)),
                "variance of a row containing +inf must be NaN regardless of the inf element's position");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceWithPositiveInfinityLateIsNaN(Nd4jBackend backend) {
        // Same as testReduceVarianceWithPositiveInfinityEarlyIsNaN, but with +inf late (index 3
        // of 5): the Welford merge must produce NaN independent of merge order, not only when
        // the inf element lands early.
        INDArray x = Nd4j.createFromArray(new double[]{1, 2, 3, Double.POSITIVE_INFINITY, 4}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_variance").addInputs(x).build();
        INDArray[] result = Nd4j.exec(op);
        assertTrue(Double.isNaN(result[0].getDouble(0)),
                "variance of a row containing +inf must be NaN regardless of the inf element's position");
    }

    // ---- reduce_prod_bp / cumprod_bp: zero-safe backward, 0/1/2 zeros in the group ----------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceProdBpFullArrayNoZeros(Nd4jBackend backend) {
        // Baseline: no zero in the group, so the old prod(x)/x formula and the new
        // exclusive-prefix*exclusive-suffix formula agree. x=[2,5,3], gradAtOutput=2.0:
        // P = [prod excl 0, excl 1, excl 2] = [15, 6, 10], gradI = gradAtOutput*P.
        INDArray x = Nd4j.createFromArray(new double[]{2, 5, 3}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.scalar(DataType.FLOAT, 2.0);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_prod_bp").addInputs(x, gradAtOutput).build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new double[]{30, 12, 20}, result[0].castTo(DataType.DOUBLE).data().asDouble(), 1e-6,
                "reduce_prod_bp with no zeros");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceProdBpFullArrayOneZeroIsFiniteNotNaN(Nd4jBackend backend) {
        // Old bug: gradI = prod(x)/x; prod([2,0,3])=0, so gradI = [0/2, 0/0, 0/3] = [0, NaN, 0].
        // The true gradient only drops the DIVIDED-OUT element from each position's own product,
        // never the full product: P = [prod excl 0, excl 1, excl 2] = [0*3, 2*3, 2*0] = [0, 6, 0],
        // gradI = gradAtOutput*P with gradAtOutput=2.0 => [0, 12, 0] (finite everywhere).
        INDArray x = Nd4j.createFromArray(new double[]{2, 0, 3}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.scalar(DataType.FLOAT, 2.0);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_prod_bp").addInputs(x, gradAtOutput).build();
        INDArray[] result = Nd4j.exec(op);
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertFalse(Double.isNaN(v) || Double.isInfinite(v), "reduce_prod_bp with one zero must be finite, got " + v);
        }
        assertArrayEquals(new double[]{0, 12, 0}, vals, 1e-6, "reduce_prod_bp with one zero");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceProdBpFullArrayTwoZerosIsFiniteNotNaN(Nd4jBackend backend) {
        // Old bug: prod([0,5,0,2])=0, gradI=[0/0,0/5,0/0,0/2]=[NaN,0,NaN,0]. True gradient:
        // excluding only one position always leaves the other zero behind, so every P[k]=0 and
        // gradI is exactly zero everywhere, regardless of gradAtOutput.
        INDArray x = Nd4j.createFromArray(new double[]{0, 5, 0, 2}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.scalar(DataType.FLOAT, 3.0);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_prod_bp").addInputs(x, gradAtOutput).build();
        INDArray[] result = Nd4j.exec(op);
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertFalse(Double.isNaN(v) || Double.isInfinite(v), "reduce_prod_bp with two zeros must be finite, got " + v);
        }
        assertArrayEquals(new double[]{0, 0, 0, 0}, vals, 1e-6, "reduce_prod_bp with two zeros");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceProdBpAxisOneZeroPerRowKeepDimsFalse(Nd4jBackend backend) {
        // Partial (TAD) reduction, one zero per row, axis=1, keepDims=false: each row's gradient
        // is independent, so this also exercises that the zero-safety is per-group, not global.
        // Row0 x=[2,0,3] => P=[0,6,0]; row1 x=[0,5,2] => P=[10,0,0]; gradAtOutput=[1,1].
        INDArray x = Nd4j.createFromArray(new double[][]{{2, 0, 3}, {0, 5, 2}}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.createFromArray(new double[]{1, 1}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("reduce_prod_bp")
                .addInputs(x, gradAtOutput)
                .addIntegerArguments(1)
                .addBooleanArguments(false)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new long[]{2, 3}, result[0].shape());
        assertArrayEquals(new double[]{0, 6, 0, 10, 0, 0}, result[0].castTo(DataType.DOUBLE).data().asDouble(), 1e-6,
                "reduce_prod_bp per-row zero-safety, axis=1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCumprodBpNoZeros(Nd4jBackend backend) {
        // Baseline (no zero): x=[2,5,3], gradAtOutput=[1,2,3], exclusive=false, reverse=false.
        // Hand-derived from y=cumprod(x)'s own Jacobian (dy_i/dx_m), cross-checked against the
        // prefix-product * backward-affine-recurrence formula cumprod_bp now uses: [56, 22, 30].
        INDArray x = Nd4j.createFromArray(new double[]{2, 5, 3}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.createFromArray(new double[]{1, 2, 3}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("cumprod_bp")
                .addInputs(x, gradAtOutput)
                .addIntegerArguments(0, 0, 0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        assertArrayEquals(new double[]{56, 22, 30}, result[0].castTo(DataType.DOUBLE).data().asDouble(), 1e-6,
                "cumprod_bp with no zeros");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCumprodBpOneZeroIsFiniteNotNaN(Nd4jBackend backend) {
        // Old bug: cumprod_bp's backward divided by x at the (exclusive,!reverse) cumsum step, so
        // a zero anywhere in the scan produced NaN/Inf. x=[2,0,3], gradAtOutput=[1,2,3],
        // exclusive=false, reverse=false: hand-derived from y=cumprod(x)'s Jacobian, cross-checked
        // against the prefix-product * backward-affine-recurrence formula: [1, 22, 0].
        INDArray x = Nd4j.createFromArray(new double[]{2, 0, 3}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.createFromArray(new double[]{1, 2, 3}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("cumprod_bp")
                .addInputs(x, gradAtOutput)
                .addIntegerArguments(0, 0, 0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertFalse(Double.isNaN(v) || Double.isInfinite(v), "cumprod_bp with one zero must be finite, got " + v);
        }
        assertArrayEquals(new double[]{1, 22, 0}, vals, 1e-6, "cumprod_bp with one zero");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCumprodBpTwoZerosIsFiniteNotNaN(Nd4jBackend backend) {
        // x=[2,0,3,0], gradAtOutput=[1,1,1,1], exclusive=false, reverse=false: hand-derived from
        // y=cumprod(x)'s Jacobian, cross-checked against the prefix-product *
        // backward-affine-recurrence formula: [1, 8, 0, 0].
        INDArray x = Nd4j.createFromArray(new double[]{2, 0, 3, 0}).castTo(DataType.FLOAT);
        INDArray gradAtOutput = Nd4j.createFromArray(new double[]{1, 1, 1, 1}).castTo(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("cumprod_bp")
                .addInputs(x, gradAtOutput)
                .addIntegerArguments(0, 0, 0)
                .build();
        INDArray[] result = Nd4j.exec(op);
        double[] vals = result[0].castTo(DataType.DOUBLE).data().asDouble();
        for (double v : vals) {
            assertFalse(Double.isNaN(v) || Double.isInfinite(v), "cumprod_bp with two zeros must be finite, got " + v);
        }
        assertArrayEquals(new double[]{1, 8, 0, 0}, vals, 1e-6, "cumprod_bp with two zeros");
    }
}
