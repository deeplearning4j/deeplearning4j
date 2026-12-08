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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Square;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.DoublePredicate;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity for the Apple Accelerate delegation backend (ADR-0155, ADR-0159, ADR-0184). The backend's op list is the ops
 * Accelerate computes with ONE vDSP / vForce / BLAS / BNNS / LAPACK function (platform/accelerate/accelerateOps.cpp);
 * every other op has no Accelerate row and the central dispatcher runs it natively. Every case runs the op with
 * helpers on and off and checks:
 * <ul>
 *     <li>admission: op timing proves the helper ran exactly when its row admits the call -- for reduce_sum,
 *     reduce_mean, reduce_norm1 and reduce_norm2 a full reduction (every axis folded) to a true scalar, FLOAT32 or
 *     DOUBLE -- and never otherwise. reduce_prod, reduce_max, reduce_min, reduce_norm_max, reduce_logsumexp,
 *     reduce_variance, reduce_stdev and moments have no single Accelerate function that computes them, so they have
 *     no row ({@link #reductionsWithoutAVendorFunctionRunNative}, {@link #accelerateVarianceAndStdevHaveNoRow});</li>
 *     <li>values: the helper matches helpers-off native bit for bit, a sum's fold order included (parity is
 *     bit-exact, ADR-0184 decision 5): a vendor reduction that associates differently from native's fold is a
 *     parity defect of that helper, which this comparison reports and does not absorb. The only declared
 *     exceptions are the central ones: a vendor contraction (matmul, conv2d_bp) is held to
 *     {@link MatmulContractionBound}, a vendor transcendental to the central TranscendentalUlp bound
 *     ({@code KernelCatalogComparison.assertDelegationMatchesNative}).</li>
 * </ul>
 * This test is gated on {@code Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ACCELERATE")}
 * and is always skipped on this project's Linux CI/dev hosts, which never compile Apple's Accelerate framework in
 * (there is no {@code <Accelerate/Accelerate.h>} outside macOS). It exists so a macOS build with
 * {@code -Dlibnd4j.helper=accelerate} (or equivalent) exercises the same parity contract the oneDNN test proves on
 * Linux, and so the Accelerate row table is not silently uncovered.
 * <p>
 * The ELEMENTWISE/1 activation rows are the three Accelerate computes with one function: {@code relu} (vDSP_vthr),
 * {@code relu6} / {@code clipbyvalue} (the CLAMP row, vDSP_vclip over the call's own bounds: the literal bounds of a
 * static clamp or the bound operands of a runtime-bound one) and {@code tanh} (vvtanh). {@code relu} and a static
 * clamp ({@code relu6}, a tArg-bound {@code clipbyvalue}) run the vendor kernel on every call, whatever its values
 * (NaN, signed zeros, infinities and subnormals included); the case comparison decides whether that result equals
 * native's, and no helper-side domain check declines a call.
 * {@link #derivedAccelerateClampFamilyRunsOnTheOrdinarySweep} holds the delegated calls to bit-exact parity,
 * {@link #derivedAccelerateClampFamilyRunsOnTheEdgeGrid} runs the edge grid through the vendor under the same
 * comparison, and {@link #derivedAccelerateStaticClampRunsOverTheCallsOwnBounds} holds a static clamp to
 * the bounds the call names (relu6 with a threshold, a tArg-bound clipbyvalue), never relu6's [0, 6].
 * {@code clipbyvalue}'s runtime-bound CLAMP runs the whole edge grid (the native fix-up recomputes NaN per the
 * descriptor's clampNan, the +-0 tie at a zero bound and the subnormals), so
 * {@link #derivedAccelerateRuntimeBoundClipByValueIsBitExactOnTheWholeGrid} holds it to bit-exact parity, zero bounds
 * included, and {@link #derivedAccelerateRuntimeBoundClipByValueDeclinesAPairThatIsNoClamp} holds an inverted bound
 * pair (no clamp at all) to the decline.
 * {@code tanh} runs vvtanh on every call, and {@link #accelerateTanhRunsWithinUlpBound} holds it to its declared ULP
 * bound (vvtanh is not proven bit-exact against native's libm).
 * <p>
 * {@code sigmoid}, {@code silu}, {@code elu}, {@code selu}, {@code softplus}, {@code hardsigmoid}, {@code softsign} and
 * {@code lrelu}, their gradients, softmax / softmax_bp, layer_norm, layer_norm_bp, batchnorm, cumsum, cumprod, concat,
 * pad and tile would each be a chain of vendor calls finished by native code on Accelerate (or no vendor call at
 * all), so none has a row (ADR-0184):
 * {@link #activationsWithoutAVendorFunctionRunNative}, {@link #activationGradientsHaveNoRowAndRunNative},
 * {@link #accelerateSoftmaxAndItsGradientHaveNoRowAndRunNative},
 * {@link #accelerateCumulativeScansHaveNoRowAndRunNative} and
 * {@link #normalizationAndStructureOpsHaveNoRowAndRunNative} hold each to "no Accelerate helper ran, and the result
 * is native's", and {@link #eagerDelegationCensusStatesAccelerateElementwiseRows} checks the census. Like the REDUCE/1
 * coverage above, none of this is exercised against real Accelerate output on this (Linux) host; every numeric
 * assertion degenerates to a tautology (helpers-on equals helpers-off, both resolving to native) when
 * {@code HAVE_ACCELERATE} is unset.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class AccelerateDerivedDelegationParityTest {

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

    private static boolean accelerateCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ACCELERATE");
    }

    private static INDArray input(DataType type, long[] shape, String op) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            // Products stay near 1 so a long reduce_prod neither overflows nor flushes to zero.
            values[i] = op.equals("reduce_prod") ? 1.0 + ((i % 7) - 3) * 0.01 : ((i * 37) % 101) / 17.0 - 2.9;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray reduce(String op, boolean helpers, INDArray x, int[] axes, boolean keepDims) {
        return withHelpers(helpers, () -> {
            INDArray axesArray = axes.length == 0 ? Nd4j.empty(DataType.INT) : Nd4j.createFromArray(axes);
            DynamicCustomOp reduce = DynamicCustomOp.builder(op)
                    .addInputs(x, axesArray)
                    .addBooleanArguments(keepDims)
                    .build();
            return Nd4j.exec(reduce)[0].dup();
        });
    }

    /**
     * Runs {@code body} with native op timing and returns whether an ACCELERATE-engine helper executed for
     * {@code op}. Engine-specific on purpose: on a host without Accelerate an MLIR or oneDNN helper can run the same
     * op, and an engine-blind probe credited it as "the derived Accelerate helper ran".
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ACCELERATE, body);
    }

    /** Full-reduction cases: every axis folded, keepDims=false, FLOAT32 and DOUBLE. */
    static Stream<Arguments> fullReductionCases() {
        List<Arguments> out = new ArrayList<>();
        long[] rank2 = {6, 9};
        long[] rank3 = {3, 4, 16};
        // reduce_prod is not here: vDSP has no product reduction (the deleted helper was a host loop), so it has no
        // row. reduce_norm1 / reduce_norm2 have their own full-reduction cases below (normCases).
        for (String op : new String[]{"reduce_sum", "reduce_mean"}) {
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                out.add(Arguments.of(op, type, rank2, new int[]{0, 1}));
                out.add(Arguments.of(op, type, rank3, new int[]{0, 1, 2}));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} shape={2}")
    @MethodSource("fullReductionCases")
    void derivedAccelerateReduceMatchesNative(String op, DataType type, long[] shape, int[] axes) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        INDArray x = input(type, shape, op);
        INDArray nativeResult = reduce(op, false, x, axes, false);
        INDArray helperResult = reduce(op, true, x, axes, false);
        boolean admitted = helperRan(op, () -> reduce(op, true, x, axes, false));

        assertTrue(admitted, op + " " + type + " " + Arrays.toString(shape)
                + ": a full reduction to a scalar must admit the derived Accelerate helper");
        assertBitExact(nativeResult, helperResult, op + " " + type);
    }

    /** A non-scalar keepDims result must decline, for every REDUCE/1 row Accelerate lists (sum, mean, norm1, norm2). */
    @Test
    void derivedAccelerateReduceDeclinesOnNonScalarKeepDims() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        INDArray x = input(DataType.FLOAT, new long[]{6, 9}, "reduce_sum");
        // keepDims=true over every axis keeps rank 2 ({1,1}), which is not a true scalar: the same domain
        // boundary the deleted hand-written PLATFORM_CHECKs enforced (AccelerateReducePrimitive::capability()
        // requires z->isScalar() unconditionally for every REDUCE/1 entry it serves).
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_norm1", "reduce_norm2"}) {
            boolean ran = helperRan(op, () -> reduce(op, true, x, new int[]{0, 1}, true));
            assertFalse(ran, op + ": a keepDims=true full reduction is not a scalar and must decline the derived helper");
        }
    }

    /**
     * reduce_prod, reduce_max, reduce_min, reduce_norm_max and reduce_logsumexp have no Accelerate row (ADR-0184): vDSP
     * has no product reduction, vDSP_maxv / vDSP_minv document no NaN position (so the central first-NaN-wins rule of
     * ADR-0182 would need a native scan over the vendor's answer), cblas_i?amax returns an index rather than the
     * max-magnitude value, and logsumexp was five chained vendor calls. The Accelerate helper must therefore never run
     * for them and the result is native's, bit for bit -- including the central rule for reduce_max / reduce_min that the
     * first NaN wins with its exact bits and an all-NaN slice yields NaN.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("noRowReductionCases")
    void reductionsWithoutAVendorFunctionRunNative(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray finite = input(type, new long[]{6, 9}, op);
        INDArray nanInside = Nd4j.createFromArray(1.0, Double.NaN, -3.5, 7.25, Double.NaN, 0.0, -2.0).castTo(type);
        INDArray allNaN = Nd4j.createFromArray(Double.NaN, Double.NaN, Double.NaN).castTo(type);
        for (INDArray x : new INDArray[]{finite, nanInside, allNaN}) {
            int[] axes = x.rank() == 2 ? new int[]{0, 1} : new int[]{0};
            String what = op + " " + type + " " + Arrays.toString(x.shape());
            INDArray nativeOut = reduce(op, false, x, axes, false);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, axes, false));
            assertFalse(ran, what + ": Accelerate has no single function for this reduction, so no row may take it");
            assertBitExact(nativeOut, helperOut[0], what);
        }
    }

    static Stream<Arguments> noRowReductionCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"reduce_prod", "reduce_max", "reduce_min", "reduce_norm_max", "reduce_logsumexp"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    /**
     * reduce_norm1 (cblas_?asum, SUM/ABS-premap/IDENTITY-finalize) and reduce_norm2 (cblas_?nrm2, SUM/SQUARE-premap/
     * SQRT-finalize) are both BLAS Level-1 entries, not vDSP -- their summation order is the vendor's own, and
     * the result is held to native's bits like reduce_sum/mean/prod above: a different fold is a parity defect of
     * the helper, not a tolerance of this test.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("normCases")
    void derivedAccelerateNormMatchesNative(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        long[] shape = {6, 9};
        INDArray x = input(type, shape, op);
        INDArray nativeOut = reduce(op, false, x, new int[]{0, 1}, false);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, new int[]{0, 1}, false));
        assertTrue(ran, op + " " + type + ": a full reduction to a scalar must admit the derived Accelerate helper");
        assertBitExact(nativeOut, helperOut[0], op + " " + type);
    }

    static Stream<Arguments> normCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"reduce_norm1", "reduce_norm2"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    static Stream<Arguments> floatAndDouble() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    /**
     * reduce_variance/reduce_stdev have no Accelerate row (ADR-0184): vDSP has no Chan/Welford one-pass (n, mean, M2)
     * running fold for MOMENTS, only a two-pass "mean, then sum of squared deviations" association that chains several
     * vendor calls and rounds differently from native's online fold, and MOMENTS carries no association-error-bound
     * exception (unlike SUM). The Accelerate helper never runs, so both paths are native's and agree bit for bit.
     */
    @ParameterizedTest(name = "{0} biasCorrected={1}")
    @MethodSource("varianceStdevCases")
    void accelerateVarianceAndStdevHaveNoRow(String op, boolean biasCorrected) {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        INDArray x = input(DataType.FLOAT, new long[]{6, 9}, op);
        INDArray nativeOut = withHelpers(false, () -> reduceVariance(op, x, biasCorrected));
        boolean[] ran = new boolean[1];
        INDArray helperOut = withHelpers(true, () -> {
            INDArray[] out = new INDArray[1];
            ran[0] = helperRan(op, () -> out[0] = reduceVariance(op, x, biasCorrected));
            return out[0];
        });
        assertFalse(ran[0], op + " biasCorrected=" + biasCorrected
                + ": Accelerate has no single function for the MOMENTS fold, so no row may take this call");
        assertBitExact(nativeOut, helperOut,
                op + " biasCorrected=" + biasCorrected + ": both paths run native, so they must agree exactly");
    }

    private static INDArray reduceVariance(String op, INDArray x, boolean biasCorrected) {
        DynamicCustomOp reduce = DynamicCustomOp.builder(op)
                .addInputs(x, Nd4j.createFromArray(0, 1))
                .addBooleanArguments(false, biasCorrected)
                .build();
        return Nd4j.exec(reduce)[0].dup();
    }

    static Stream<Arguments> varianceStdevCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"reduce_variance", "reduce_stdev"})
            for (boolean biasCorrected : new boolean[]{false, true})
                out.add(Arguments.of(op, biasCorrected));
        return out.stream();
    }

    /**
     * legacy_sort is the accelerate.order ORDER/1 row (sortRegionMapping, AccelerateSortPrimitive): rank-1,
     * FULL_SORT only. vDSP_vsort documents no NaN-ordering rule, so run() places the NaNs at native's
     * OrderComparator end itself (ascending: last; descending: first; NaNs in their original order) and sorts only
     * the NaN-free run with vDSP (ADR-0201 Decision 4: no host NaN proof gates the call). Every operand must match
     * native exactly: a sort has no association/rounding to bound.
     */
    @ParameterizedTest(name = "{0} descending={1}")
    @MethodSource("legacySortCases")
    void derivedAccelerateLegacySortMatchesNativeWhenNanFree(DataType type, boolean descending) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        double[] raw = {5.0, -2.0, 9.0, 0.0, 3.5, -7.25, 1.0, 42.0, -0.5};
        INDArray x = Nd4j.createFromArray(raw).castTo(type);
        INDArray nativeOut = legacySort(false, x, descending);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("legacy_sort", () -> helperOut[0] = legacySort(true, x, descending));
        assertTrue(ran, "legacy_sort " + type + " descending=" + descending
                + ": a NaN-free rank-1 operand must admit the derived Accelerate helper");
        assertArrayEquals(nativeOut.castTo(DataType.DOUBLE).data().asDouble(),
                helperOut[0].castTo(DataType.DOUBLE).data().asDouble(),
                "legacy_sort " + type + " descending=" + descending + ": a sort has no rounding to bound");
    }

    @ParameterizedTest(name = "{0} descending={1} with NaN")
    @MethodSource("legacySortCases")
    void derivedAccelerateLegacySortPlacesNaNAsNative(DataType type, boolean descending) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        double nan = Double.NaN;
        for (double[] raw : new double[][]{
                {5.0, nan, -2.0, 9.0, nan, 0.0, -0.5},
                {nan, nan, nan},
                {nan, 1.0}}) {
            INDArray x = Nd4j.createFromArray(raw).castTo(type);
            String what = "legacy_sort " + type + " descending=" + descending + " " + Arrays.toString(raw);
            INDArray nativeOut = legacySort(false, x, descending);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("legacy_sort", () -> helperOut[0] = legacySort(true, x, descending));
            assertTrue(ran, what + ": a NaN-holding rank-1 operand must run the derived Accelerate helper");
            assertArrayEquals(nativeOut.castTo(DataType.DOUBLE).data().asDouble(),
                    helperOut[0].castTo(DataType.DOUBLE).data().asDouble(),
                    what + ": NaN placement and order must equal native's OrderComparator");
        }
    }

    /**
     * Native legacy_sort is a stable sort over legacySortComesBefore (helpers/top_k.h): +0 and -0 compare equal, so
     * they keep their original order in BOTH directions. vDSP_vsort states no stability, so run() rewrites the sorted
     * run's zero block in the operand's original sign order. Raw bits: -0 vs +0 is invisible to a value compare.
     */
    @ParameterizedTest(name = "{0} descending={1} signed zeros")
    @MethodSource("legacySortCases")
    void derivedAccelerateLegacySortKeepsSignedZeroOrder(DataType type, boolean descending) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");

        double nan = Double.NaN;
        for (double[] raw : new double[][]{
                {0.0, -0.0},
                {-0.0, 0.0},
                {1.0, -0.0, -1.0, 0.0, -0.0, 2.0, 0.0, -0.0},
                {0.0, 0.0, -0.0, -0.0, 0.0, -0.0},
                {0.0, nan, -0.0, 0.5, -0.0, nan, 0.0, -3.0}}) {
            INDArray x = Nd4j.createFromArray(raw).castTo(type);
            String what = "legacy_sort " + type + " descending=" + descending + " " + Arrays.toString(raw);
            INDArray nativeOut = legacySort(false, x, descending);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("legacy_sort", () -> helperOut[0] = legacySort(true, x, descending));
            assertTrue(ran, what + ": a rank-1 operand must run the derived Accelerate helper");

            long[] nativeBits = rawBits(nativeOut);
            assertArrayEquals(zeroSigns(rawBits(x)), zeroSigns(nativeBits),
                    what + ": native keeps +0/-0 in original order (stable tie-break)");
            assertArrayEquals(nativeBits, rawBits(helperOut[0]),
                    what + ": every element, +0/-0 included, must equal native bit for bit");
        }
    }

    private static long[] rawBits(INDArray a) {
        double[] values = a.castTo(DataType.DOUBLE).data().asDouble();
        long[] bits = new long[values.length];
        for (int i = 0; i < values.length; i++) bits[i] = Double.doubleToRawLongBits(values[i]);
        return bits;
    }

    /** The sign bit of every zero, in order: the tie sequence a stable sort must preserve. */
    private static boolean[] zeroSigns(long[] bits) {
        int count = 0;
        for (long b : bits) if ((b & Long.MAX_VALUE) == 0L) count++;
        boolean[] signs = new boolean[count];
        int k = 0;
        for (long b : bits) if ((b & Long.MAX_VALUE) == 0L) signs[k++] = b < 0;
        return signs;
    }

    /**
     * The exact in-place alias (x == z) through AccelerateActivationPrimitive: kernelspec::packedOperandsDisjointOrIdentical
     * (DelegationBackend.h, ADR-0201 DWU-1.2) admits it, and the RELU fix-up reads the pre-vendor operand, so relu in
     * place must equal the out-of-place native result bit for bit (NaN for NaN).
     */
    @ParameterizedTest(name = "relu {0} in place")
    @MethodSource("inPlaceTypes")
    void derivedAccelerateReluInPlaceEqualsNative(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("relu")
                .addInputs(activationInput(type)).addFloatingPointArguments(0.0).build())[0].dup());
        INDArray x = activationInput(type);
        boolean ran = helperRan("relu", () -> withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("relu")
                .addInputs(x).addOutputs(x).addFloatingPointArguments(0.0).build())));
        assertTrue(ran, "relu " + type + " in place: the Accelerate activation helper did not run on the exact alias");
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = x.castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            String where = "relu " + type + " in place @ " + i + ": native=" + e[i] + " Accelerate=" + a[i];
            assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), where);
            if (!Double.isNaN(e[i]))
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]), where);
        }
    }

    static Stream<Arguments> inPlaceTypes() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    private static INDArray legacySort(boolean helpers, INDArray x, boolean descending) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp sort = DynamicCustomOp.builder("legacy_sort")
                    .addInputs(x)
                    .addBooleanArguments(descending)
                    .build();
            return Nd4j.exec(sort)[0].dup();
        });
    }

    static Stream<Arguments> legacySortCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
            for (boolean descending : new boolean[]{false, true})
                out.add(Arguments.of(type, descending));
        return out.stream();
    }

    /**
     * moments has no DECLARE_PLATFORM/PLATFORM_IMPL pair on ENGINE_ACCELERATE at all (accelerateUtils.h; the
     * former statistical_reductions.cpp hand pair -- vDSP_meanv for the mean, then the two-pass
     * vDSP_vsadd/vDSP_vsq/vDSP_sve "subtract mean, square, sum" association for variance -- is deleted because
     * that association rounds differently from native's online Chan/Welford (n, mean, M2) MOMENTS fold, the same
     * reason {@link #accelerateVarianceAndStdevHaveNoRow} gives reduce_variance/reduce_stdev no row).
     * Like those two, moments has no delegation row: it is a reduceOutputs multi-output REDUCTION row with no
     * REDUCE/1 projection of its own (RowDispatch.h:572-576), so it always runs native regardless of the helper
     * switch. Toggling helpers must therefore be a complete no-op: the
     * Accelerate-engine helper must never be invoked, and the output must be bit-exact identical (both paths run
     * the identical native code), for both FLOAT32 and DOUBLE and for both a whole-array reduction and a
     * one-axis (partial) reduction.
     */
    @ParameterizedTest(name = "{0} axes={1}")
    @MethodSource("momentsCases")
    void derivedAccelerateMomentsNeverDelegatesAndMatchesNative(DataType type, int[] axes) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(type, new long[]{6, 9}, "moments");
        INDArray[] nativeOut = withHelpers(false, () -> moments(x, axes));
        boolean[] ran = new boolean[1];
        INDArray[][] helperOutHolder = new INDArray[1][];
        withHelpers(true, () -> {
            ran[0] = helperRan("moments", () -> helperOutHolder[0] = moments(x, axes));
            return null;
        });
        INDArray[] helperOut = helperOutHolder[0];
        assertFalse(ran[0], "moments " + type + " axes=" + Arrays.toString(axes)
                + ": no Accelerate PLATFORM_IMPL exists for moments, so the helper must never run");
        assertArrayEquals(nativeOut[0].castTo(DataType.DOUBLE).data().asDouble(),
                helperOut[0].castTo(DataType.DOUBLE).data().asDouble(),
                "moments " + type + " axes=" + Arrays.toString(axes)
                        + ": mean must be bit-exact (both paths run native)");
        assertArrayEquals(nativeOut[1].castTo(DataType.DOUBLE).data().asDouble(),
                helperOut[1].castTo(DataType.DOUBLE).data().asDouble(),
                "moments " + type + " axes=" + Arrays.toString(axes)
                        + ": variance must be bit-exact (both paths run native)");
    }

    private static INDArray[] moments(INDArray x, int[] axes) {
        DynamicCustomOp moments = DynamicCustomOp.builder("moments")
                .addInputs(x, Nd4j.createFromArray(axes))
                .build();
        return Nd4j.exec(moments);
    }

    static Stream<Arguments> momentsCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, new int[]{0, 1}));
            out.add(Arguments.of(type, new int[]{0}));
        }
        return out.stream();
    }

    @Test
    void eagerDelegationCensusStatesAccelerateDerivedAndExcludedRows() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        // The REDUCE/1 rows are the four whole-buffer reductions Accelerate computes with one function: vDSP_sve
        // (reduce_sum), vDSP_meanv (reduce_mean), cblas_?asum (reduce_norm1) and cblas_?nrm2 (reduce_norm2).
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_norm1", "reduce_norm2"})
            assertEquals("DERIVED", states.get("accelerate_reduce_eager " + op), op + ": " + states);
        // No row and no hand-written pair means no census entry at all (ADR-0184): each of these would be several
        // vendor calls, or a native scan around one (reduce_prod, reduce_max/min, reduce_norm_max,
        // reduce_logsumexp, reduce_variance/reduce_stdev).
        for (String op : new String[]{"reduce_prod", "reduce_max", "reduce_min", "reduce_norm_max",
                "reduce_logsumexp", "reduce_variance", "reduce_stdev"})
            assertNull(states.get("accelerate_reduce_eager " + op), op + " must have no Accelerate row: " + states);
        // moments has no Accelerate platform helper at all (its former hand pair, statistical_reductions.cpp, is
        // deleted): it is a reduceOutputs multi-output REDUCTION row with no REDUCE/1 projection of its own
        // (RowDispatch.h:572-576). registerDerivedDelegationHelpers only calls recordCensus() when
        // sampleResolvesMapping() resolves a row (DerivedDelegationHelper.cpp:1079-1092, the DERIVED path) or
        // when a resolved row already has a hand-written helper (DerivedDelegationHelper.cpp:1106-1114, the
        // HAND_WRITTEN path); moments never resolves (DerivedDelegationHelper.cpp:1081, the `!resolved` branch),
        // so recordCensus() is never reached for it at all -- it has neither state, and the census map has no
        // key for it.
        assertNull(states.get("accelerate_reduce_eager moments"),
                "moments must have NO census entry at all -- neither DERIVED nor HAND_WRITTEN, since "
                        + "sampleResolvesMapping() never resolves a reduceOutputs multi-output row and it now "
                        + "carries no hand-written helper either: " + states);
        // legacy_sort is the ORDER/1 accelerate.order row (sortRegionMapping, addOrderRows); its former
        // utilities.cpp hand pair is deleted.
        assertEquals("DERIVED", states.get("accelerate_order_eager legacy_sort"), "legacy_sort: " + states);
    }

    // ───────────────────────── ELEMENTWISE/1: relu / relu6 / clipbyvalue / tanh (and the activations with no row) ───

    /** NaN (both signs), signed zeros, subnormals, infinities, the relu6 upper-bound tie, and an ordinary sweep. */
    private static INDArray activationInput(DataType type) {
        return activationInput(type, v -> true);
    }

    /** {@link #activationInput(DataType)} restricted to the elements {@code keep} admits. */
    private static INDArray activationInput(DataType type, DoublePredicate keep) {
        List<Double> values = new ArrayList<>(Arrays.asList(
                Double.NaN, -Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                (double) Float.MIN_VALUE, (double) -Float.MIN_VALUE, (double) Float.MIN_NORMAL,
                (double) -Float.MIN_NORMAL, 1.0, -1.0, 6.0, -6.0, 2.5, -1.5));
        for (int i = 0; i < 37; i++) values.add(((i * 37) % 97) / 8.0 - 6.0);
        double[] raw = values.stream().filter(keep::test).mapToDouble(Double::doubleValue).toArray();
        return Nd4j.createFromArray(raw).castTo(type);
    }

    /**
     * The ordinary sweep of {@link #activationInput} (multiples of 0.125 from -6 to 6, zero included) restricted to
     * the elements {@code keep} admits. Every element is finite and either zero or normal; the ordinary-sweep cases of
     * relu and relu6 pass {@code v -> v != 0.0} as {@code keep}.
     */
    private static INDArray ordinarySweep(DataType type, DoublePredicate keep) {
        List<Double> values = new ArrayList<>();
        for (int i = 0; i < 97; i++) {
            double v = ((i * 37) % 97) / 8.0 - 6.0;
            if (keep.test(v)) values.add(v);
        }
        double[] raw = values.stream().mapToDouble(Double::doubleValue).toArray();
        return Nd4j.createFromArray(raw).castTo(type);
    }

    private static INDArray activation(String op, boolean helpers, INDArray x, double... tArgs) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x);
            if (tArgs.length > 0) {
                Double[] boxed = new Double[tArgs.length];
                for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
                builder.addFloatingPointArguments(boxed);
            }
            return Nd4j.exec(builder.build())[0].dup();
        });
    }

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    static Stream<Arguments> clampFamilyCases() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    /**
     * relu (threshold 0) and relu6 (CLAMP(threshold, 6)) run vDSP_vthr / vDSP_vclip on the whole edge grid: NaN,
     * signed zeros, infinities and subnormals included. With Accelerate compiled in the helper takes every call, and the
     * vendor result is held to native by the same bit-exact comparison as the ordinary sweep
     * ({@link #derivedAccelerateClampFamilyRunsOnTheOrdinarySweep}). Helpers on must equal helpers off bit for bit
     * (on a host without Accelerate both are native, so that comparison alone is a tautology there).
     */
    @ParameterizedTest(name = "relu/relu6 {0}")
    @MethodSource("clampFamilyCases")
    void derivedAccelerateClampFamilyRunsOnTheEdgeGrid(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        for (String op : new String[]{"relu", "relu6"}) {
            INDArray nativeOut = activation(op, false, x, 0.0);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x, 0.0));
            assertBitExact(nativeOut, helperOut[0], op + " " + type);
            if (accelerateCompiledIn())
                assertTrue(ran, op + " " + type + ": the vDSP row must be delegated on every call, edge grid included");
        }
    }

    /**
     * On the ordinary sweep without its zero (every element finite, normal and nonzero) relu and relu6 are delegated to
     * vDSP, and the vendor result equals native bit for bit -- including relu6's upper-bound tie at x = 6.
     */
    @ParameterizedTest(name = "relu/relu6 {0}")
    @MethodSource("clampFamilyCases")
    void derivedAccelerateClampFamilyRunsOnTheOrdinarySweep(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = ordinarySweep(type, v -> v != 0.0);
        for (String op : new String[]{"relu", "relu6"}) {
            INDArray nativeOut = activation(op, false, x, 0.0);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x, 0.0));
            assertBitExact(nativeOut, helperOut[0], op + " " + type);
            if (accelerateCompiledIn())
                assertTrue(ran, op + " " + type + ": the vDSP row must be delegated on the ordinary sweep");
        }
    }

    /** The (op, type, tArgs) cases of the activations Accelerate has no single function for (no row). */
    static Stream<Arguments> noRowActivationCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of("sigmoid", type, new double[0]));
            out.add(Arguments.of("silu", type, new double[0]));
            out.add(Arguments.of("elu", type, new double[]{1.0}));
            out.add(Arguments.of("selu", type, new double[0]));
            out.add(Arguments.of("softplus", type, new double[0]));
            out.add(Arguments.of("hardsigmoid", type, new double[0]));
            out.add(Arguments.of("softsign", type, new double[0]));
            // lrelu: the default alpha, alpha = 0 (0 * +-inf = NaN must not leak where native returns x),
            // alpha > 1 and alpha < 0.
            for (double alpha : new double[]{0.01, 0.0, 1.5, -0.5})
                out.add(Arguments.of("lrelu", type, new double[]{alpha}));
        }
        return out.stream();
    }

    /**
     * sigmoid, silu, elu, selu, softplus, hardsigmoid, softsign and lrelu have no Accelerate row (ADR-0184): each would
     * chain several vDSP / vForce calls (an exp, an add, a divide, a select) and finish in a native loop, never one
     * vendor function, so the central dispatcher runs them natively. The Accelerate helper must never run for them,
     * and the result is native's bit for bit over the whole NaN / signed-zero / subnormal / infinity edge grid.
     */
    @ParameterizedTest(name = "{0} {1} {2} has no Accelerate row")
    @MethodSource("noRowActivationCases")
    void activationsWithoutAVendorFunctionRunNative(String op, DataType type, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        String what = op + " " + type + " " + Arrays.toString(tArgs);

        INDArray nativeOut = activation(op, false, x, tArgs);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x, tArgs));
        assertFalse(ran, what + ": Accelerate has no single function for this activation, so no row may take it");
        assertBitExact(nativeOut, helperOut[0], what);
    }

    /** clipbyvalue's runtime-bound (ONNX) form: x, min and max as three inputs and no tArgs. */
    private static INDArray clipByValueRuntimeBounds(boolean helpers, INDArray x, double low, double high) {
        return withHelpers(helpers, () -> {
            INDArray min = Nd4j.scalar(x.dataType(), low);
            INDArray max = Nd4j.scalar(x.dataType(), high);
            return Nd4j.exec(DynamicCustomOp.builder("clipbyvalue").addInputs(x, min, max).build())[0].dup();
        });
    }

    /**
     * clipbyvalue's runtime-bound form is the CLAMP row with value-baked bound operands: ONE vDSP_vclip over the two
     * bounds read from them, completed by the native fix-up at NaN, at the +-0 tie when a bound is zero and at the
     * subnormals. The call runs on the whole edge grid -- NaN, signed zeros, infinities and subnormals included -- and
     * equals native bit for bit; the zero-bound pairs ([0, 0], [-1, 0], [0, 3]) pin the tie.
     */
    @ParameterizedTest(name = "clipbyvalue runtime bounds {0}")
    @MethodSource("clampFamilyCases")
    void derivedAccelerateRuntimeBoundClipByValueIsBitExactOnTheWholeGrid(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        for (double[] bounds : new double[][]{{-2.0, 3.0}, {0.5, 4.0}, {-5.0, -1.0}, {0.0, 0.0}, {-1.0, 0.0},
                {0.0, 3.0}}) {
            String what = "clipbyvalue " + type + " runtime bounds " + Arrays.toString(bounds);
            INDArray nativeOut = clipByValueRuntimeBounds(false, x, bounds[0], bounds[1]);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("clipbyvalue",
                    () -> helperOut[0] = clipByValueRuntimeBounds(true, x, bounds[0], bounds[1]));
            assertBitExact(nativeOut, helperOut[0], what);
            if (accelerateCompiledIn())
                assertTrue(ran, what + ": the runtime-bound CLAMP must be delegated on the whole grid");
        }
    }

    static Stream<Arguments> unclampableRuntimeBounds() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, 1.0, -1.0));  // an inverted pair: native's compare chain is then no clamp
        }
        return out.stream();
    }

    /**
     * Runtime bounds are known only at call time, where classification cannot check them: an inverted pair is no clamp
     * vDSP_vclip and native agree on (a function no vendor clamp computes). kernelspec::resolveValueBakedClamp declines
     * it before the vendor runs (the decline oneDNN's ELEMENTWISE CLAMP applies too), so the native op computes the
     * call and the result is native's bit for bit. A clamp to [0, 0] is one clamp and runs, its +0/-0 tie completed
     * by the native fix-up ({@link #derivedAccelerateRuntimeBoundClipByValueIsBitExactOnTheWholeGrid}). The operand is
     * an ordinary sweep value, so the pair alone is what declines.
     */
    @ParameterizedTest(name = "clipbyvalue {0} runtime bounds lo={1} hi={2} decline")
    @MethodSource("unclampableRuntimeBounds")
    void derivedAccelerateRuntimeBoundClipByValueDeclinesAPairThatIsNoClamp(DataType type, double low, double high) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = ordinarySweep(type, v -> v != 0.0);
        String what = "clipbyvalue " + type + " runtime bounds lo=" + low + " hi=" + high;

        INDArray nativeOut = clipByValueRuntimeBounds(false, x, low, high);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("clipbyvalue", () -> helperOut[0] = clipByValueRuntimeBounds(true, x, low, high));
        assertFalse(ran, what + ": a bound pair that is no clamp must decline before the vendor runs");
        assertBitExact(nativeOut, helperOut[0], what);
    }

    static Stream<Arguments> staticClampCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            // relu6 = CLAMP(threshold, 6): a nonzero threshold is a clamp to [threshold, 6], never to [0, 6].
            out.add(Arguments.of("relu6", type, new double[]{1.5}));
            out.add(Arguments.of("relu6", type, new double[]{-1.0}));
            // clipbyvalue's tArg form (left, right): a clamp to the literal bounds the call names.
            out.add(Arguments.of("clipbyvalue", type, new double[]{-2.0, 3.0}));
            out.add(Arguments.of("clipbyvalue", type, new double[]{0.5, 4.0}));
            out.add(Arguments.of("clipbyvalue", type, new double[]{-5.0, -1.0}));
            // relu(x, t) = max(x, t) with t != +0: the one-sided clamp [t, +inf] on vDSP_vclip.
            out.add(Arguments.of("relu", type, new double[]{-1.5}));
            out.add(Arguments.of("relu", type, new double[]{0.5}));
            out.add(Arguments.of("relu", type, new double[]{-0.0}));
        }
        return out.stream();
    }

    /**
     * A static clamp is ONE vDSP_vclip over the literal bounds the call names -- relu6's [threshold, 6], a tArg-bound
     * clipbyvalue's [left, right] -- never over constants of the row (the row once clamped every static call to
     * [0, 6]). The ordinary sweep (finite, normal, nonzero) and the edge grid (NaN, signed zeros, infinities,
     * subnormals) both run on the vendor clamp, and each result equals native bit for bit, bound ties included.
     */
    @ParameterizedTest(name = "{0} {1} {2} static clamp runs over the call's own bounds")
    @MethodSource("staticClampCases")
    void derivedAccelerateStaticClampRunsOverTheCallsOwnBounds(String op, DataType type, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        String what = op + " " + type + " " + Arrays.toString(tArgs);

        INDArray inside = ordinarySweep(type, v -> v != 0.0);
        INDArray nativeInside = activation(op, false, inside, tArgs);
        INDArray[] helperInside = new INDArray[1];
        boolean ranInside = helperRan(op, () -> helperInside[0] = activation(op, true, inside, tArgs));
        assertBitExact(nativeInside, helperInside[0], what + " on the ordinary sweep");
        if (accelerateCompiledIn())
            assertTrue(ranInside, what + ": a static clamp on the ordinary sweep must be delegated");

        INDArray grid = activationInput(type);
        INDArray nativeGrid = activation(op, false, grid, tArgs);
        INDArray[] helperGrid = new INDArray[1];
        boolean ranGrid = helperRan(op, () -> helperGrid[0] = activation(op, true, grid, tArgs));
        assertBitExact(nativeGrid, helperGrid[0], what + " on the edge grid");
        if (accelerateCompiledIn()) assertTrue(ranGrid, what + ": a static clamp on the edge grid must be delegated too");
    }

    /**
     * tanh's ELEMENTWISE/1 row runs vvtanh on every call, the edge grid included: it stays within its declared bound of
     * native (the central TranscendentalUlp), and the census reports it DERIVED.
     */
    @ParameterizedTest(name = "tanh {0} runs within its declared bound")
    @MethodSource("floatAndDouble")
    void accelerateTanhRunsWithinUlpBound(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");
        INDArray x = activationInput(type);
        String what = "tanh " + type;

        INDArray nativeOut = activation("tanh", false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("tanh", () -> helperOut[0] = activation("tanh", true, x));
        assertTrue(ran, what + ": the derived Accelerate ELEMENTWISE helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(HelperEngineTiming.ACCELERATE, "tanh", what, nativeOut,
                helperOut[0]);

        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) states.putIfAbsent(census.group(1) + " " + census.group(3), census.group(4));
        assertEquals("DERIVED", states.get("accelerate_elementwise_eager tanh"), what + ": " + states);
    }

    // ───── UNARY_MATH: vForce/vDSP edge elements run on the vendor and are completed natively ─────

    /**
     * Every vForce/vDSP row runs the vendor on every call, so the vendor also computes the edge elements: NaN, +inf and
     * -inf, subnormals, native's +/-88 exp clamp, log's epsilon at 0, out-of-domain inputs, half-integer rint ties and
     * square underflow/overflow. The native fix-up recomputes those edge elements, so they equal native bit for bit.
     * Each case runs the op on the edge grid with helpers off (native) and on (the helper), asserts the two results
     * bit-exact, and, when HAVE_ACCELERATE is compiled in, asserts the Accelerate helper ran. exp, log, expm1, log1p,
     * asin, acos and atanh go through their Transforms methods; acosh, rint and square run their legacy transform op
     * classes (ACosh, Rint, Square) on a copy of the input.
     */
    static Stream<Arguments> unaryEdgeCases() {
        List<Arguments> out = new ArrayList<>();
        double inf = Double.POSITIVE_INFINITY;
        double ninf = Double.NEGATIVE_INFINITY;
        double nan = Double.NaN;
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            double sub = type == DataType.FLOAT ? Float.MIN_VALUE : Double.MIN_VALUE;
            out.add(Arguments.of("exp", type, new double[]{88, -88, 89, -89, -87, -86, inf, ninf, nan, 0, -0.0, sub, 1.5}));
            out.add(Arguments.of("log", type, new double[]{0, -0.0, sub, -1.5, inf, nan, 1, 2.5}));
            out.add(Arguments.of("expm1", type, new double[]{0, -0.0, sub, 88, 89, -87, nan, 0.5}));
            out.add(Arguments.of("log1p", type, new double[]{0, -0.0, sub, -0.995, -1, -1.5, nan, 0.5}));
            out.add(Arguments.of("asin", type, new double[]{1, -1, 1.5, -1.5, 0, nan, 0.25}));
            out.add(Arguments.of("acos", type, new double[]{1, -1, 1.5, -1.5, 0, nan, 0.25}));
            out.add(Arguments.of("atanh", type, new double[]{1, -1, 0.5, nan}));
            out.add(Arguments.of("acosh", type, new double[]{0.5, 1, 2, nan}));
            out.add(Arguments.of("rint", type, new double[]{0.5, 1.5, -2.5, 2.25, nan}));
            out.add(Arguments.of("square", type, new double[]{sub, 1e-30, 1e30, nan, 3}));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} edge grid equals native")
    @MethodSource("unaryEdgeCases")
    void unaryEdgeElementsAreCompletedNatively(String op, DataType type, double[] edges) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(edges).castTo(type);
        String what = op + " edge grid " + type;

        INDArray nativeOut = unaryTransform(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = HelperEngineTiming.legacyHelperRanOn(
                HelperEngineTiming.ACCELERATE, () -> helperOut[0] = unaryTransform(op, true, x));
        assertBitExact(nativeOut, helperOut[0], what);
        if (accelerateCompiledIn()) assertTrue(ran, what + ": the Accelerate helper did not run on the edge grid");
    }

    private static INDArray unaryTransform(String op, boolean helpers, INDArray x) {
        switch (op) {
            case "exp":
                return withHelpers(helpers, () -> Transforms.exp(x, true));
            case "log":
                return withHelpers(helpers, () -> Transforms.log(x, true));
            case "expm1":
                return withHelpers(helpers, () -> Transforms.expm1(x, true));
            case "log1p":
                return withHelpers(helpers, () -> Transforms.log1p(x, true));
            case "asin":
                return withHelpers(helpers, () -> Transforms.asin(x, true));
            case "acos":
                return withHelpers(helpers, () -> Transforms.acos(x, true));
            case "atanh":
                return withHelpers(helpers, () -> Transforms.atanh(x, true));
            case "acosh":
                return withHelpers(helpers, () -> Nd4j.exec(new ACosh(x.dup())));
            case "rint":
                return withHelpers(helpers, () -> Nd4j.exec(new Rint(x.dup())));
            case "square":
                return withHelpers(helpers, () -> Nd4j.exec(new Square(x.dup())));
            default:
                throw new IllegalArgumentException("no unary edge transform for " + op);
        }
    }

    /**
     * Full census of the {@code accelerate_elementwise_eager} family: relu/relu6/clipbyvalue/tanh are DERIVED (one
     * vDSP_vthr / vDSP_vclip / vvtanh row each). sigmoid/elu/silu/selu/softplus/hardsigmoid/softsign/lrelu have no row
     * and no hand-written pair (elementwise.cpp, which hand-wrote them, is deleted), so the census has no entry for them.
     */
    @Test
    void eagerDelegationCensusStatesAccelerateElementwiseRows() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        for (String op : new String[]{"relu", "relu6", "clipbyvalue", "tanh"})
            assertEquals("DERIVED", states.get("accelerate_elementwise_eager " + op), op + ": " + states);
        for (String op : new String[]{"sigmoid", "elu", "silu", "selu", "softplus", "hardsigmoid", "softsign",
                "lrelu"})
            assertNull(states.get("accelerate_elementwise_eager " + op),
                    op + " must have no Accelerate row (ADR-0184): " + states);
    }

    // ───────────── ADR-0159 Section 3a delegation rows (ADR-0184: one Accelerate function per row) ─────────────
    //
    // accelerateOps.cpp / acceleratePrimitives.cpp replace activationsDerived.cpp/reductionsDerived.cpp's
    // per-family DelegationMappedExecutor subclasses with ONE declarative DelegatedOp list, and add new
    // ELEMENTWISE_BINARY/1 (add/subtract/multiply/divide/Pow) coverage.
    // These cases are a lighter-weight counterpart to the op-timing/census checks above: a bare
    // helpers-on-vs-off numeric comparison, since this file has no evidence yet of the composed-builder
    // DELEGATE route's own op-timing/census key format (it registers through registerDelegationBackend,
    // not the eager registerDerivedDelegationHelpers path the "accelerate_elementwise_eager" census
    // family above belongs to). The ops Accelerate has no row for (softmax, softmax_bp, the cumulative scans and
    // the activation gradients) have their own "no row" cases below; the FILL/1 (fill) row is not exercised
    // here yet.

    static Stream<Arguments> binaryArithmeticCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"add", "subtract", "multiply", "divide"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    private static INDArray binaryOperand(DataType type, long length, double shift) {
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 17.0 - 2.9 + shift;
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static INDArray binary(String op, boolean helpers, INDArray x, INDArray y) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x, y).build())[0].dup());
    }

    /**
     * add/subtract/multiply/divide (ELEMENTWISE_BINARY/1, exact): helpers
     * on must equal helpers off bit-for-bit over a plain finite sweep (no zero divisor, so divide is
     * well-defined either way).
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("binaryArithmeticCases")
    void derivedAccelerateBinaryArithmeticIsExact(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = binaryOperand(type, 23, 5.0);   // kept away from zero: safe divisor too
        INDArray y = binaryOperand(type, 23, 11.0);
        INDArray nativeOut = binary(op, false, x, y);
        INDArray helperOut = binary(op, true, x, y);
        assertBitExact(nativeOut, helperOut, op + " " + type);
    }

    // ───────────── maximum / minimum: vdsp_max / vdsp_min ELEMENTWISE_BINARY/1 rows ─────────────
    //
    // The former hand-written PLATFORM_IMPL/PLATFORM_CHECK(maximum|minimum, ENGINE_ACCELERATE) pairs are now
    // derived rows. vDSP_vmax/vDSP_vmin's NaN/tie rule is undocumented; native's sd_max/sd_min return the SECOND
    // operand on a NaN and on a +0/-0 tie. The row runs on every call and its native fix-up recomputes every NaN,
    // +-0-pair and subnormal element with sd_max/sd_min, so the result is native's bit for bit.

    static Stream<Arguments> pickCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"maximum", "minimum"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    /**
     * NaN on either side, +0/-0 ties in both orders, infinities, an exact tie, and ordinary values. With Accelerate
     * compiled in the row runs the vendor on every one of them, the NaN/infinity call and the signed-zero ties included,
     * and each result is compared with native's bit for bit through the existing helper.
     */
    @ParameterizedTest(name = "{0} {1} pick edges run on the vendor and match native bit-for-bit")
    @MethodSource("pickCases")
    void derivedAcceleratePickEdgesRunOnTheVendor(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(new double[]{Double.NaN, 1.0, 0.0, -0.0, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, 2.0, -3.0}).castTo(type);
        INDArray y = Nd4j.createFromArray(new double[]{1.0, Double.NaN, -0.0, 0.0, 1.0, 5.0, 2.0, -4.0}).castTo(type);
        INDArray[] edgeOut = new INDArray[1];
        boolean edgesRan = helperRan(op, () -> edgeOut[0] = binary(op, true, x, y));
        assertBitExact(binary(op, false, x, y), edgeOut[0], op + " " + type + " pick edges");
        if (accelerateCompiledIn())
            assertTrue(edgesRan,
                    op + " " + type + ": the vdsp pick row must run on a call holding NaN and infinities");
        // Zero ties alone (no NaN): the row runs on them as well.
        INDArray zx = Nd4j.createFromArray(new double[]{0.0, -0.0, 1.5, 0.0}).castTo(type);
        INDArray zy = Nd4j.createFromArray(new double[]{-0.0, 0.0, -1.5, 0.0}).castTo(type);
        INDArray[] tieOut = new INDArray[1];
        boolean tiesRan = helperRan(op, () -> tieOut[0] = binary(op, true, zx, zy));
        assertBitExact(binary(op, false, zx, zy), tieOut[0], op + " " + type + " signed-zero ties");
        if (accelerateCompiledIn())
            assertTrue(tiesRan,
                    op + " " + type + ": the vdsp pick row must run on a call holding a +0/-0 tie");
    }

    /** Finite, zero-free operands: the row is admitted (when Accelerate is compiled in) and exact. */
    @ParameterizedTest(name = "{0} {1} finite zero-free operands are delegated and exact")
    @MethodSource("pickCases")
    void derivedAcceleratePickRunsOnFiniteZeroFreeOperands(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = binaryOperand(type, 23, 5.0);
        INDArray y = binaryOperand(type, 23, 6.0).neg();
        INDArray nativeOut = binary(op, false, x, y);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = binary(op, true, x, y));
        assertBitExact(nativeOut, helperOut[0], op + " " + type + " finite");
        if (accelerateCompiledIn())
            assertTrue(ran, op + " " + type + ": the vdsp pick row should be admitted for finite, zero-free operands");
    }

    // ───────────────── activation gradients elu_bp/selu_bp/softplus_bp/softsign_bp: no Accelerate row ─────────────

    /** Upstream gradient for {@link #activationInput}: finite, signed, never zero. */
    private static INDArray gradientOperand(DataType type, long length) {
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 13) % 29) / 7.0 - 2.05;
        return Nd4j.createFromArray(values).castTo(type);
    }

    /** gradI = op(x, gradO); {@code aliasGradO} writes gradI into a copy of gradO that is also the gradO input. */
    private static INDArray gradient(String op, boolean helpers, INDArray x, INDArray gradO, boolean aliasGradO,
                                     double... tArgs) {
        return withHelpers(helpers, () -> {
            INDArray xIn = x.dup();
            INDArray gIn = gradO.dup();
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(xIn, gIn);
            if (aliasGradO) builder.addOutputs(gIn);
            if (tArgs.length > 0) {
                Double[] boxed = new Double[tArgs.length];
                for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
                builder.addFloatingPointArguments(boxed);
            }
            INDArray[] out = Nd4j.exec(builder.build());
            return (aliasGradO ? gIn : out[0]).dup();
        });
    }

    static Stream<Arguments> noRowGradientCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of("elu_bp", type, new double[]{0.7}));
            out.add(Arguments.of("selu_bp", type, new double[0]));
            out.add(Arguments.of("softplus_bp", type, new double[0]));
            out.add(Arguments.of("softsign_bp", type, new double[0]));
        }
        return out.stream();
    }

    /**
     * elu_bp, selu_bp, softplus_bp and softsign_bp have no Accelerate row (ADR-0184): each gradient was a vendor exp /
     * abs / add / square / divide chain finished by a native gradO multiply, never one vendor function. The Accelerate
     * helper must never run for them, and the result is native's bit for bit, including when gradI aliases gradO.
     */
    @ParameterizedTest(name = "{0} {1} has no Accelerate row")
    @MethodSource("noRowGradientCases")
    void activationGradientsHaveNoRowAndRunNative(String op, DataType type, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        INDArray gradO = gradientOperand(type, x.length());
        for (boolean alias : new boolean[]{false, true}) {
            String what = op + " " + type + " alias=" + alias;
            INDArray nativeOut = gradient(op, false, x, gradO, alias, tArgs);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan(op, () -> helperOut[0] = gradient(op, true, x, gradO, alias, tArgs));
            assertFalse(ran, what + ": Accelerate has no single function for this gradient, so no row may take it");
            assertBitExact(nativeOut, helperOut[0], what);
        }
    }

    // ─── softmax / softmax_bp: no Accelerate row (formerly accelerate.norm vdsp_softmax / vdsp_softmax_bp) ──────
    // Every normalized axis, not only the last, is checked: the deleted primitive walked one column with stride
    // `inner`, so the axis-0 and middle-axis cases are the ones that would show a partial row taking a call.

    static Stream<Arguments> softmaxAxisCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, new long[]{7}, 0));
            out.add(Arguments.of(type, new long[]{4, 6}, 1));
            out.add(Arguments.of(type, new long[]{4, 6}, 0));
            out.add(Arguments.of(type, new long[]{2, 3, 5}, 1));
            out.add(Arguments.of(type, new long[]{2, 3, 5}, 2));
        }
        return out.stream();
    }

    private static INDArray softmax(boolean helpers, INDArray x, int axis) {
        return withHelpers(helpers, () -> Nd4j.exec(new SoftMax(x.dup(), axis))[0].dup());
    }

    /** alias 0: fresh gradI; 1: gradI is the gradO input; 2: gradI is the softmax-output input. */
    private static INDArray softmaxBp(boolean helpers, INDArray x, INDArray gradO, INDArray s, int axis,
                                      int alias) {
        return withHelpers(helpers, () -> {
            INDArray gIn = gradO.dup();
            INDArray sIn = s.dup();
            INDArray target = alias == 1 ? gIn : alias == 2 ? sIn : null;
            INDArray[] out = Nd4j.exec(new SoftmaxBp(x.dup(), gIn, target, sIn, axis));
            return (target != null ? target : out[0]).dup();
        });
    }

    /**
     * softmax and softmax_bp have no Accelerate row (ADR-0184): the deleted rows were a vDSP_maxv, a vDSP_vsadd shift,
     * vForce exp, vDSP_sve and a vDSP_vsdiv per column (and a vDSP_dotpr chain for the gradient), several vendor
     * calls assembling one result. The Accelerate helper must never run for either, on any normalized axis, and the
     * result is native's bit for bit -- every alias form of softmax_bp included (gradI fresh, gradI as the gradO input,
     * gradI as the softmax-output input).
     */
    @ParameterizedTest(name = "softmax/softmax_bp {0} shape={1} axis={2} have no Accelerate row")
    @MethodSource("softmaxAxisCases")
    void accelerateSoftmaxAndItsGradientHaveNoRowAndRunNative(DataType type, long[] shape, int axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(type, shape, "softmax");
        String what = "softmax " + type + " " + Arrays.toString(shape) + " axis=" + axis;
        INDArray nativeOut = softmax(false, x, axis);
        INDArray[] helperOut = new INDArray[1];
        boolean softmaxRan = helperRan("softmax", () -> helperOut[0] = softmax(true, x, axis));
        assertFalse(softmaxRan, what + ": Accelerate has no softmax function, so no row may take it");
        assertBitExact(nativeOut, helperOut[0], what);

        INDArray s = nativeOut;
        INDArray gradO = gradientOperand(type, x.length()).reshape(shape);
        for (int alias = 0; alias < 3; alias++) {
            final int form = alias;
            String bpWhat = "softmax_bp " + type + " " + Arrays.toString(shape) + " axis=" + axis + " alias=" + alias;
            INDArray nativeBp = softmaxBp(false, x, gradO, s, axis, form);
            INDArray[] helperBp = new INDArray[1];
            boolean ran = helperRan("softmax_bp", () -> helperBp[0] = softmaxBp(true, x, gradO, s, axis, form));
            assertFalse(ran, bpWhat + ": Accelerate has no softmax gradient function, so no row may take it");
            assertBitExact(nativeBp, helperBp[0], bpWhat);
        }
    }

    static Stream<Arguments> cumulativeCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"cumsum", "cumprod"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    private static INDArray cumulative(String op, boolean helpers, INDArray x, boolean exclusive, boolean reverse) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x)
                .addIntegerArguments(exclusive ? 1 : 0, reverse ? 1 : 0).build())[0].dup());
    }

    /**
     * cumsum/cumprod (PREFIX_SCAN/1) have no Accelerate row (ADR-0184): the deleted cumulative.cpp was a hand loop
     * with no vendor call at all (vDSP has no prefix scan that matches native's exclusive / reverse forms), so a
     * "delegated" cumulative scan ran nothing from Accelerate. The Accelerate helper must never run for them, and the
     * result is native's bit for bit for every exclusive/reverse combination.
     */
    @ParameterizedTest(name = "{0} {1} has no Accelerate row")
    @MethodSource("cumulativeCases")
    void accelerateCumulativeScansHaveNoRowAndRunNative(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = binaryOperand(type, 17, op.equals("cumprod") ? 3.0 : 0.3);  // cumprod: stay away from 0
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                String what = op + " " + type + " exclusive=" + exclusive + " reverse=" + reverse;
                INDArray nativeOut = cumulative(op, false, x, exclusive, reverse);
                INDArray[] helperOut = new INDArray[1];
                boolean ran = helperRan(op, () -> helperOut[0] = cumulative(op, true, x, exclusive, reverse));
                assertFalse(ran, what + ": Accelerate has no prefix-scan function, so no row may take it");
                assertBitExact(nativeOut, helperOut[0], what);
            }
        }
    }

    static Stream<Arguments> noRowNormalizationAndStructureCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"layer_norm", "layer_norm_bp", "batchnorm", "concat", "pad", "tile"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    /**
     * One call of each op whose Accelerate form was a chain of vendor calls. x is [4, 6]: the channel axis is its last
     * axis (layer_norm's default channels-first reading names axis 1, which is also the normalized axis of the
     * two-dimensional input) and every output is copied out before the helper switch is restored.
     */
    private static INDArray[] noRowNormalizationAndStructureCall(String op, boolean helpers, DataType type) {
        INDArray x = input(type, new long[]{4, 6}, op);
        INDArray gain = Nd4j.createFromArray(1.1, 0.8, 1.3, 0.95, 1.05, 0.7).castTo(type);
        INDArray bias = Nd4j.createFromArray(0.1, -0.2, 0.05, 0.3, -0.15, 0.25).castTo(type);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op);
        switch (op) {
            case "layer_norm":
                builder.addInputs(x, gain, bias).addIntegerArguments(1);
                break;
            case "layer_norm_bp":
                builder.addInputs(x, gain, bias, gradientOperand(type, x.length()).reshape(4, 6))
                        .addIntegerArguments(1);
                break;
            case "batchnorm":
                builder.addInputs(x, Nd4j.createFromArray(0.2, -0.1, 0.05, 0.3, -0.25, 0.15).castTo(type),
                                Nd4j.createFromArray(0.8, 1.1, 0.9, 1.4, 1.2, 0.7).castTo(type), gain, bias)
                        .addIntegerArguments(1, 1, 1).addFloatingPointArguments(1e-5);
                break;
            case "concat":
                builder.addInputs(x, input(type, new long[]{4, 3}, op)).addIntegerArguments(1);
                break;
            case "pad":
                builder.addInputs(x, Nd4j.createFromArray(new int[]{1, 1, 2, 0}).reshape(2, 2).castTo(DataType.INT32))
                        .addIntegerArguments(0).addFloatingPointArguments(7.0);
                break;
            case "tile":
                builder.addInputs(x).addIntegerArguments(2, 3);
                break;
            default:
                throw new IllegalArgumentException(op);
        }
        DynamicCustomOp call = builder.build();
        return withHelpers(helpers, () -> {
            INDArray[] outputs = Nd4j.exec(call);
            INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; i++) copies[i] = outputs[i].dup();
            return copies;
        });
    }

    /**
     * layer_norm, layer_norm_bp, batchnorm, concat, pad and tile have no Accelerate row (ADR-0184). The deleted bodies
     * were sequences of several vDSP / cblas calls per row (the normalizations: a mean, a shift, a square, a scale, a
     * multiply, an add) or a vDSP fill / copy per operand or repetition (pad, tile, concat): several vendor calls
     * assembling one result, and vDSP has no single function for any of them. The Accelerate helper must never run for
     * them, and every output is native's bit for bit.
     */
    @ParameterizedTest(name = "{0} {1} has no Accelerate row")
    @MethodSource("noRowNormalizationAndStructureCases")
    void normalizationAndStructureOpsHaveNoRowAndRunNative(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        String what = op + " " + type;
        INDArray[] nativeOut = noRowNormalizationAndStructureCall(op, false, type);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan(op, () -> helperOut[0] = noRowNormalizationAndStructureCall(op, true, type));
        assertFalse(ran, what + ": Accelerate has no single function for this op, so no row may take it");
        assertEquals(nativeOut.length, helperOut[0].length, what + ": output count");
        for (int i = 0; i < nativeOut.length; i++)
            assertBitExact(nativeOut[i], helperOut[0][i], what + " output " + i);
    }

    /**
     * Pow (ELEMENTWISE_BINARY/1, approximate -- vvpowf/vvpow is not proven bit-exact against native's
     * libm pow): the row runs on every call and is checked to its declared ULP bound, as tanh is (no census assertion,
     * for the reason the section header above explains).
     */
    @ParameterizedTest(name = "pow {0}")
    @MethodSource("clampFamilyCases")
    void derivedAcceleratePowRunsWithinUlpBound(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = binaryOperand(type, 19, 4.0);   // positive base: avoid native/vendor NaN-domain divergence
        INDArray y = binaryOperand(type, 19, 0.2).div(5.0);  // small positive exponents
        INDArray nativeOut = binary("Pow", false, x, y);
        INDArray helperOut = binary("Pow", true, x, y);
        KernelCatalogComparison.assertDelegationMatchesNative(HelperEngineTiming.ACCELERATE, "pow", "pow " + type,
                nativeOut, helperOut);
    }

    // ───────────── CONTRACT/1 matmul (bare GEMM, contract-presentation rank 2/3) ─────────────
    //
    // cblas_sgemm/dgemm is an exact-arithmetic row (like
    // add/subtract/multiply/divide above), but its inner-product accumulation order is BLAS-internal
    // and not guaranteed to match whatever order native's own matmul reduces in. A vendor-ordered contraction
    // is the one case ADR-0184 decision 5 leaves to MatmulContractionBound's declared per-element bound.

    private static INDArray matmulRun(boolean helpers, INDArray a, INDArray b, boolean transA, boolean transB) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b)
                .addIntegerArguments(transA ? 1 : 0, transB ? 1 : 0, 0, 0).build())[0].dup());
    }

    private static void assertMatmulWithinContractionBound(INDArray a, INDArray b, boolean transA, boolean transB,
                                                           INDArray expected, INDArray actual, String what) {
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.bound(a, b, transA, transB,
                false, 1.0, MatmulContractionBound.unitRoundoff(expected.dataType())));
    }

    static Stream<Arguments> matmulCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
            for (boolean transA : new boolean[]{false, true})
                for (boolean transB : new boolean[]{false, true})
                    out.add(Arguments.of(type, transA, transB));
        return out.stream();
    }

    /**
     * Plain 2D case (contract-presentation batch == 1): logical [M,K] x [K,N] (M=4, K=3, N=5); a
     * transposed operand is stored as [K,M] / [N,K], the same "presented already transposed in
     * storage" convention AccelerateMatmulPrimitive's capability() documents.
     */
    @ParameterizedTest(name = "matmul 2D {0} transA={1} transB={2}")
    @MethodSource("matmulCases")
    void derivedAccelerateMatmul2DIsClose(DataType type, boolean transA, boolean transB) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray a = binaryOperand(type, 12, 3.0).reshape(transA ? new long[]{3, 4} : new long[]{4, 3});
        INDArray b = binaryOperand(type, 15, 1.0).reshape(transB ? new long[]{5, 3} : new long[]{3, 5});
        INDArray nativeOut = matmulRun(false, a, b, transA, transB);
        INDArray helperOut = matmulRun(true, a, b, transA, transB);
        assertMatmulWithinContractionBound(a, b, transA, transB, nativeOut, helperOut,
                "matmul2D " + type + " transA=" + transA + " transB=" + transB);
    }

    /** Symmetric batch (contract-presentation rank 3, both operands fully batched): [B,M,K] x [B,K,N]. */
    @ParameterizedTest(name = "matmul batched {0}")
    @MethodSource("clampFamilyCases")
    void derivedAccelerateMatmulBatchedIsClose(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray a = binaryOperand(type, 2 * 4 * 3, 3.0).reshape(2, 4, 3);
        INDArray b = binaryOperand(type, 2 * 3 * 5, 1.0).reshape(2, 3, 5);
        INDArray nativeOut = matmulRun(false, a, b, false, false);
        INDArray helperOut = matmulRun(true, a, b, false, false);
        assertMatmulWithinContractionBound(a, b, false, false, nativeOut, helperOut, "matmulBatched " + type);
    }

    // ───────────────────────── argmax / argmin: REDUCE index rows (ADR-0159 G16) ─────────────────────────
    //
    // The hand PLATFORM_IMPL(argmax/argmin, ENGINE_ACCELERATE) (comparison.cpp) is deleted. accelerateOps.cpp's
    // addIndexReduceRows() registers indexReduceRegionMapping rows (storage FLOAT32/DOUBLE x declared index type
    // INT64/INT32) on the composed "Accelerate" device, each binding its result through denseAs(INT64): the core
    // presents a one-element INT64 scratch and casts it into the op's index dtype on commit.
    // AccelerateIndexReducePrimitive::capability() asks the central reduceMonoidLegality with vDSP_maxvi/minvi's
    // semantics {nan: UNPROVEN, tie: FIRST}; the NaN rule is discharged per call only by a host proof that the
    // operand holds no NaN. Expected: a full reduction of NaN-free input admits (ties included, first wins); any
    // NaN, or a reduction over fewer than all axes, declines to native. On a host without HAVE_ACCELERATE every
    // case is skipped.

    private static INDArray indexReduce(String op, boolean helpers, INDArray x, Integer axis, DataType indexType) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x)
                    .addBooleanArguments(false);
            if (axis != null) builder.addIntegerArguments(axis.intValue());
            DynamicCustomOp call = builder.build();
            if (indexType != null) call.addDArgument(indexType);
            return Nd4j.exec(call)[0].dup();
        });
    }

    /** Native's fold over a flat slice: strict improvement on a -inf/+inf seed at position 0 (indexReductions.hpp). */
    private static long referenceIndex(double[] values, boolean max) {
        double current = max ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
        long position = 0;
        for (int k = 0; k < values.length; k++) {
            if (max ? values[k] > current : values[k] < current) {
                current = values[k];
                position = k;
            }
        }
        return position;
    }

    /** NaN-free full-reduction inputs: interior ties, a tie at the ends, all -inf, all +inf, and signed zeros. */
    static Stream<Arguments> accelerateIndexAdmitCases() {
        double inf = Double.POSITIVE_INFINITY;
        double[][] inputs = {
                {1, 3, 3, 2, 3, 0, -1, 0, -1},
                {5, -2, 4, 5, -2, 1},
                {-inf, -inf, -inf, -inf},
                {inf, inf, inf},
                {0.0, -0.0, 0.0, -0.0}};
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                for (DataType indexType : new DataType[]{null, DataType.INT32})
                    for (int i = 0; i < inputs.length; i++)
                        out.add(Arguments.of(op, type, indexType, i, inputs[i]));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} dArg={2} input#{3} admits")
    @MethodSource("accelerateIndexAdmitCases")
    void accelerateIndexReduceAdmitsNaNFreeFullReduction(String op, DataType type, DataType indexType, int index,
                                                           double[] values) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        INDArray x = Nd4j.createFromArray(values).reshape(1, values.length).castTo(type);
        String what = op + " " + type + " dArg=" + indexType + " " + Arrays.toString(values);
        DataType expectedType = indexType == null ? DataType.INT64 : indexType;

        INDArray nativeOut = indexReduce(op, false, x, null, indexType);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, null, indexType));
        assertTrue(ran, what + ": the derived Accelerate index-reduce row did not admit a NaN-free full reduction");

        assertEquals(expectedType, nativeOut.dataType(), what + ": native index dtype");
        assertEquals(expectedType, helperOut[0].dataType(), what + ": helper index dtype (the core's translation)");
        long expected = referenceIndex(values, op.equals("argmax"));
        assertEquals(expected, nativeOut.getLong(0), what + ": native disagrees with the first-tie fold");
        assertEquals(expected, helperOut[0].getLong(0), what + ": vDSP disagrees with native");
    }

    static Stream<Arguments> accelerateIndexNaNCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                for (String label : new String[]{"NaN mixed", "all NaN", "NaN after the extreme"})
                    out.add(Arguments.of(op, type, label));
        return out.stream();
    }

    /**
     * ADR-0201 Decision 4: a NaN-holding full reduction no longer declines on a host proof. run() implements
     * ADR-0182's NaN-first (the first NaN in the operand's linear order wins; vDSP picks only a NaN-free operand), so
     * the helper runs and equals native.
     */
    @ParameterizedTest(name = "{0} {1} {2} is NaN-first")
    @MethodSource("accelerateIndexNaNCases")
    void accelerateIndexReduceIsNaNFirst(String op, DataType type, String label) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        double nan = Double.NaN;
        double[] values = label.equals("all NaN")
                ? new double[]{nan, nan, nan, nan, nan, nan}
                : label.equals("NaN mixed")
                ? new double[]{nan, 2, 5, 5, nan, -4}
                : new double[]{9, -9, nan, 1, nan, 0};
        INDArray x = Nd4j.createFromArray(values).reshape(2, 3).castTo(type);
        String what = op + " " + type + " " + label;
        long expected = 0;
        while (expected < values.length && !Double.isNaN(values[(int) expected])) expected++;

        INDArray nativeOut = indexReduce(op, false, x, null, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, null, null));
        assertTrue(ran, what + ": the derived Accelerate index-reduce row must run on a NaN operand");
        assertEquals(expected, nativeOut.getLong(0), what + ": native disagrees with the NaN-first fold");
        assertEquals(expected, helperOut[0].getLong(0), what + ": vDSP + NaN-first disagrees with native");
    }

    static Stream<Arguments> accelerateIndexDeclineCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type, "axis 1 (not every axis)", 1));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} declines")
    @MethodSource("accelerateIndexDeclineCases")
    void accelerateIndexReduceDeclinesPartialReduction(String op, DataType type, String label, Integer axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        double[][] values = new double[][]{{1, 3, 3}, {2, 2, 0}};
        INDArray x = Nd4j.createFromArray(values).castTo(type);
        String what = op + " " + type + " " + label;

        INDArray nativeOut = indexReduce(op, false, x, axis, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, axis, null));
        assertFalse(ran, what + ": the derived Accelerate index-reduce row ran outside its proven domain");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        assertArrayEquals(nativeOut.data().asLong(), helperOut[0].data().asLong(), what + ": helpers-on vs native");
    }

    @Test
    void accelerateIndexReduceRowsAreDerived() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        // HAND_WRITTEN means a hand PLATFORM_IMPL came back and shadows the row; absent means registration
        // rejected it (e.g. delegateUniform's index-result guard, or a missing "accelerate.index_reduce" api).
        for (String op : new String[]{"argmax", "argmin"})
            assertEquals("DERIVED", states.get("Accelerate " + op), op + ": " + states);
    }

    private static INDArray[] conv2dBp(boolean helpers, INDArray input, INDArray weights, INDArray gradO, int kh,
                                       int kw) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d_bp")
                .addInputs(input, weights, gradO)
                .addIntegerArguments(kh, kw, 1, 1, 0, 0, 1, 1, 0, 0, 1)
                .build()));
    }

    /**
     * conv2d_bp's gradI/gradW outputs through the new accelerateUtils::bnnsConvolutionBackward
     * (BNNSFilterApplyBackwardBatch on the SAME BNNSFilter layout conv2d's own forward
     * bnnsConvolutionForward builds): weights [oC, iC, kH, kW] (wFormat 1, isNCHW), matching the
     * MPS conv2d parity test's own convention. accelerateUtils has no minimum-work floor for
     * convolution (unlike the cblas GEMM / MPS helpers), so any admitted shape engages it.
     */
    @Test
    void conv2dBpMatchesNativeGradients() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "the Accelerate eager census needs HAVE_ACCELERATE");
        final long batch = 4, inChannels = 32, outChannels = 32, inH = 16, inW = 16, k = 3;
        final long outH = inH - k + 1, outW = inW - k + 1;
        INDArray input = Nd4j.rand(DataType.FLOAT, batch, inChannels, inH, inW);
        INDArray weights = Nd4j.rand(DataType.FLOAT, outChannels, inChannels, k, k);
        INDArray gradO = Nd4j.rand(DataType.FLOAT, batch, outChannels, outH, outW);
        INDArray[] nativeOut = conv2dBp(false, input, weights, gradO, (int) k, (int) k);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran =
                helperRan("conv2d_bp", () -> helperOut[0] = conv2dBp(true, input, weights, gradO, (int) k, (int) k));
        assertTrue(ran, "conv2d_bp should engage the Accelerate BNNS backward helper");
        // Both gradients are contractions (gradI sums outChannels*kH*kW products, gradW batch*outH*outW); the
        // magnitude each bound is built from is the same op run natively over the operands' absolute values.
        INDArray[] magnitude = conv2dBp(false, Transforms.abs(input, true), Transforms.abs(weights, true),
                Transforms.abs(gradO, true), (int) k, (int) k);
        final double unitRoundoff = MatmulContractionBound.unitRoundoff(DataType.FLOAT);
        MatmulContractionBound.assertWithin("Accelerate conv2d_bp gradI must match native", nativeOut[0],
                helperOut[0][0], MatmulContractionBound.boundFromMagnitude(magnitude[0], outChannels * k * k,
                        unitRoundoff));
        MatmulContractionBound.assertWithin("Accelerate conv2d_bp gradW must match native", nativeOut[1],
                helperOut[0][1], MatmulContractionBound.boundFromMagnitude(magnitude[1], batch * outH * outW,
                        unitRoundoff));
    }

    @Test
    void accelerateConv2dBpRowIsDerived() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(accelerateCompiledIn(), "needs HAVE_ACCELERATE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            states.put(key, census.group(4));
        }
        assertEquals("DERIVED", states.get("Accelerate conv2d_bp"), "conv2d_bp: " + states);
    }
}
