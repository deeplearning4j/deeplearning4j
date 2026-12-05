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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link VendorEdgeContract} on a synthetic catalog report: every kind accepts what VendorEdgeFacts.h's
 * vendorEdgeAccepts accepts and nothing outside its band. No native call; the live facts are the C2.. drafts'.
 */
public class VendorEdgeContractTest {

    private static final String REPORT = String.join("\n",
            "COVERAGE_DELEGATION_EDGE dev relu NAN_NOT_PROPAGATED -Infinity Infinity 1 1 0 INPUT0 ANY 0 src-nan",
            "COVERAGE_DELEGATION_EDGE dev relu SIGNED_ZERO -1e-30 1e-30 1 1 0 INPUT0 ANY 0 src-zero",
            "COVERAGE_DELEGATION_EDGE dev exp FLUSH_TO_ZERO -Infinity -86.98 1 0 0 INPUT0 ANY 1e-37 src-flush",
            "COVERAGE_DELEGATION_EDGE dev exp OVERFLOW_CAP 88 Infinity 1 1 0 INPUT0 ANY 1.6e38 src-cap",
            "COVERAGE_DELEGATION_EDGE dev softplus ABSOLUTE -Infinity -0.34 1 0 0 INPUT0 ANY 4 src-abs",
            "COVERAGE_DELEGATION_EDGE dev sigmoid_bp ABSOLUTE 0 Infinity 1 1 1 INPUT0 ANY 2 src-abs-g",
            "COVERAGE_DELEGATION_EDGE dev sigmoid_bp NONFINITE_GRADIENT 17.33 Infinity 1 1 1 INPUT0 ANY 0 src-g",
            "COVERAGE_DELEGATION_EDGE dev hardsigmoid_bp BOUNDARY_PICK 2.5 2.5 1 1 1 INPUT0 ANY 0.2 src-pick",
            "COVERAGE_DELEGATION_EDGE dev lrelu PARAMETER_ROUNDING -Infinity 0 1 0 0 INPUT0 ANY 1 src-alpha",
            "COVERAGE_DELEGATION_EDGE dev matmul_relu NAN_NOT_PROPAGATED -Infinity Infinity 1 1 0 NATIVE_OUTPUT ANY 0 src-out-nan",
            "COVERAGE_DELEGATION_EDGE dev matmul_relu SIGNED_ZERO 0 0 1 1 0 NATIVE_OUTPUT ANY 0 src-out-zero",
            "COVERAGE_DELEGATION_EDGE dev sdpa NONFINITE_ROW_MAX -Infinity Infinity 1 1 0 ROW_MAX ANY 0 src-row-max",
            "COVERAGE_DELEGATION_EDGE dev abs FLUSH_TO_ZERO -Infinity Infinity 1 1 0 INPUT0 BFLOAT16 1.1754943508222875E-38 src-bf16-store",
            "COVERAGE_DELEGATION_EDGE other relu SIGNED_ZERO -1 1 1 1 0 INPUT0 ANY 0 src-other",
            "COVERAGE_DELEGATION_EDGE dev clamp_bp BOUNDARY_PICK CLAMP_LOW CLAMP_LOW 1 1 1 INPUT0 ANY 1 src-lo-tie",
            "COVERAGE_DELEGATION_EDGE dev lrelu_bp BOUNDARY_PICK 0 0 1 1 1 INPUT0 ANY ACTIVATION_ALPHA src-alpha-tie",
            "COVERAGE_DELEGATION_EDGE dev relu6 CLAMP_NAN_PICK -Infinity Infinity 1 1 0 INPUT0 ANY CLAMP_LOW src-nan-lo",
            "COVERAGE_DELEGATION_EDGE dev prelu NONFINITE_OPERAND -Infinity Infinity 1 1 0 INPUT1 ANY 0 src-alpha-inf",
            "COVERAGE_DELEGATION_EDGE dev matmul_clamp CLAMP_NAN_PICK -Infinity Infinity 1 1 0 PRE_ACTIVATION ANY CLAMP_LOW src-pre-nan-lo",
            "COVERAGE_DELEGATION_EDGE dev swish FLUSHED_FACTOR -Infinity Infinity 1 1 0 INPUT0 ANY 4.6e-38 src-swish-flush",
            "COVERAGE_DELEGATION_EDGE dev softplus_bp FLUSHED_FACTOR -Infinity -86 1 1 1 INPUT0 ANY 4.6e-38 src-bp-flush");

    private static VendorEdgeContract.Fact only(String row) {
        final List<VendorEdgeContract.Fact> facts = VendorEdgeContract.facts("dev", row, REPORT);
        assertEquals(1, facts.size(), row + ": one fact");
        return facts.get(0);
    }

    @Test
    public void factsAreReadPerDeviceAndRow() {
        assertEquals(2, VendorEdgeContract.facts("dev", "relu", REPORT).size());
        assertEquals(2, VendorEdgeContract.facts("dev", "exp", REPORT).size());
        assertEquals(1, VendorEdgeContract.facts("other", "relu", REPORT).size());
        assertTrue(VendorEdgeContract.facts("dev", "tanh", REPORT).isEmpty());
        final VendorEdgeContract.Fact flush = VendorEdgeContract.facts("dev", "exp", REPORT).get(0);
        assertEquals(VendorEdgeContract.Kind.FLUSH_TO_ZERO, flush.kind);
        assertEquals(Double.NEGATIVE_INFINITY, flush.bandLo);
        assertEquals(-86.98, flush.bandHi);
        assertTrue(flush.loInclusive);
        assertFalse(flush.hiInclusive);
        assertFalse(flush.gradient);
        assertEquals(VendorEdgeContract.Operand.INPUT0, flush.operand);
        assertNull(flush.storage, "ANY reads as every storage");
        assertEquals(1e-37, flush.figure);
        assertEquals("src-flush", flush.source);
        final List<VendorEdgeContract.Fact> region = VendorEdgeContract.facts("dev", "matmul_relu", REPORT);
        assertEquals(2, region.size());
        assertEquals(VendorEdgeContract.Operand.NATIVE_OUTPUT, region.get(0).operand);
        assertEquals(VendorEdgeContract.Operand.ROW_MAX, only("sdpa").operand);
    }

    @Test
    public void nativeOutputFactsReadNativesResult() {
        final List<VendorEdgeContract.Fact> region = VendorEdgeContract.facts("dev", "matmul_relu", REPORT);
        final double noOperand = Double.NaN;
        // relu over a NaN matmul element: native keeps the NaN, the vendor's max picks +0.
        assertSame(region.get(0), VendorEdgeContract.acceptedBy(region, DataType.FLOAT, noOperand, Double.NaN,
                Double.NaN, Double.NaN, 0.0));
        // relu over a -0 matmul element: native keeps -0, the vendor's max returns +0.
        assertSame(region.get(1), VendorEdgeContract.acceptedBy(region, DataType.FLOAT, noOperand, Double.NaN,
                Double.NaN, -0.0, 0.0));
        assertNull(VendorEdgeContract.acceptedBy(region, DataType.FLOAT, noOperand, Double.NaN, Double.NaN, 1.0, 0.0),
                "a nonzero native value is outside the zero band");
        assertNull(VendorEdgeContract.acceptedBy(region, DataType.FLOAT, noOperand, Double.NaN, Double.NaN, 0.0, 1e-45),
                "a nonzero vendor value is no signed zero");
    }

    @Test
    public void aStorageScopedFactHoldsOnlyForItsStorage() {
        final VendorEdgeContract.Fact store = only("abs");
        assertEquals(DataType.BFLOAT16, store.storage);
        final double subnormal = Math.scalb(1.0, -130);
        assertTrue(VendorEdgeContract.accepts(store, DataType.BFLOAT16, subnormal, Double.NaN, subnormal, 0.0));
        assertFalse(VendorEdgeContract.accepts(store, DataType.FLOAT, subnormal, Double.NaN, subnormal, 0.0),
                "a FLOAT32 flush is not the bf16 store's");
        assertFalse(VendorEdgeContract.accepts(store, DataType.BFLOAT16, 1.0, Double.NaN, 1.0, 0.0),
                "a normal result is never flushed");
    }

    @Test
    public void nonfiniteRowMaxReadsOnlyTheLineMaximum() {
        final VendorEdgeContract.Fact row = only("sdpa");
        assertTrue(VendorEdgeContract.accepts(row, DataType.FLOAT, Double.POSITIVE_INFINITY, Double.NaN, 1.0,
                Double.NaN));
        assertTrue(VendorEdgeContract.accepts(row, DataType.FLOAT, Double.NaN, Double.NaN, 1.0, Double.NaN));
        assertFalse(VendorEdgeContract.accepts(row, DataType.FLOAT, 3.0, Double.NaN, 1.0, Double.NaN),
                "a finite line maximum");
        assertEquals(Double.POSITIVE_INFINITY,
                VendorEdgeContract.operandValue(row, 7.0, Double.POSITIVE_INFINITY, 1.0));
    }

    @Test
    public void nanNotPropagatedReadsOnlyANanOperand() {
        final VendorEdgeContract.Fact nan = VendorEdgeContract.facts("dev", "relu", REPORT).get(0);
        assertTrue(VendorEdgeContract.accepts(nan, DataType.FLOAT, Double.NaN, Double.NaN, Double.NaN, 0.0));
        assertFalse(VendorEdgeContract.accepts(nan, DataType.FLOAT, 1.0, Double.NaN, Double.NaN, 0.0));
    }

    @Test
    public void signedZeroAcceptsOnlyTwoZerosInsideTheBand() {
        final VendorEdgeContract.Fact zero = VendorEdgeContract.facts("dev", "relu", REPORT).get(1);
        assertTrue(VendorEdgeContract.accepts(zero, DataType.FLOAT, -0.0, Double.NaN, -0.0, 0.0));
        assertFalse(VendorEdgeContract.accepts(zero, DataType.FLOAT, -0.0, Double.NaN, -0.0, 1e-45));
        assertFalse(VendorEdgeContract.accepts(zero, DataType.FLOAT, -2.0, Double.NaN, -0.0, 0.0), "outside the band");
    }

    @Test
    public void flushToZeroAcceptsAZeroOnlyUnderTheFigure() {
        final VendorEdgeContract.Fact flush = VendorEdgeContract.facts("dev", "exp", REPORT).get(0);
        assertTrue(VendorEdgeContract.accepts(flush, DataType.FLOAT, -87.0, Double.NaN, 1.6458115e-38, 0.0));
        assertFalse(VendorEdgeContract.accepts(flush, DataType.FLOAT, -87.0, Double.NaN, 1.6458115e-38, 1e-38),
                "a nonzero vendor value is not a flush");
        assertFalse(VendorEdgeContract.accepts(flush, DataType.FLOAT, -86.0, Double.NaN, 4.4e-38, 0.0),
                "the band's open end");
    }

    @Test
    public void flushedFactorAcceptsAZeroOnlyWhereNativesFactorIsUnderTheFigure() {
        final VendorEdgeContract.Fact swish = only("swish");
        // swish at k = 1, x = -1e30: native's factor is sd_exp's clamped 1 / (1 + e^88), the vendor's logistic is 0.
        assertTrue(VendorEdgeContract.accepts(swish, DataType.FLOAT, -1e30, Double.NaN, -6.0546014e-9, -0.0));
        assertFalse(VendorEdgeContract.accepts(swish, DataType.FLOAT, -1e30, Double.NaN, -6.0546014e-9, -1e-9),
                "a nonzero vendor value is no flushed factor");
        assertFalse(VendorEdgeContract.accepts(swish, DataType.FLOAT, -1.0, Double.NaN, -0.26894143, 0.0),
                "native's factor at x = -1 is far above the figure");
        // An infinite x times the flushed zero is NaN where native's product is the infinity.
        assertTrue(VendorEdgeContract.accepts(swish, DataType.FLOAT, Double.NEGATIVE_INFINITY, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.NaN));
        assertFalse(VendorEdgeContract.accepts(swish, DataType.FLOAT, Double.POSITIVE_INFINITY, Double.NaN,
                Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY), "an unflushed infinity is the comparator's own");
        assertFalse(VendorEdgeContract.accepts(swish, DataType.FLOAT, Double.NaN, Double.NaN, Double.NaN, 0.0),
                "NaN is never inside a band");

        final VendorEdgeContract.Fact bp = only("softplus_bp");
        // softplus_bp at x = -100, dLdz = 1e30: native's 1e30 / (1 + e^88), the vendor's 1e30 * 0.
        assertTrue(VendorEdgeContract.accepts(bp, DataType.FLOAT, -100.0, 1e30, 6.0546014e-9, 0.0));
        assertFalse(VendorEdgeContract.accepts(bp, DataType.FLOAT, -100.0, Double.POSITIVE_INFINITY,
                Double.POSITIVE_INFINITY, Double.NaN), "a non-finite gradient is NONFINITE_GRADIENT's");
        assertFalse(VendorEdgeContract.accepts(bp, DataType.FLOAT, -50.0, 1.0, 1.9287499e-22, 0.0),
                "outside the band");
    }

    @Test
    public void overflowCapAcceptsOneSignBeyondTheFigure() {
        final VendorEdgeContract.Fact cap = VendorEdgeContract.facts("dev", "exp", REPORT).get(1);
        assertTrue(VendorEdgeContract.accepts(cap, DataType.FLOAT, 88.5, Double.NaN, 1.6516363e38,
                Double.POSITIVE_INFINITY));
        assertFalse(VendorEdgeContract.accepts(cap, DataType.FLOAT, 88.5, Double.NaN, 1.6516363e38,
                Double.NEGATIVE_INFINITY));
        assertFalse(VendorEdgeContract.accepts(cap, DataType.FLOAT, 87.0, Double.NaN, 6e37, 7e37), "below the band");
    }

    @Test
    public void absoluteScalesWithTheOperandAndTheGradient() {
        final VendorEdgeContract.Fact abs = only("softplus");
        final double unit = Math.scalb(1.0, -23);
        assertTrue(VendorEdgeContract.accepts(abs, DataType.FLOAT, -20.0, Double.NaN, 2.06e-9, 0.0),
                "4 * 2^-23 * 20 covers a cancelled tail");
        assertFalse(VendorEdgeContract.accepts(abs, DataType.FLOAT, -1.0, Double.NaN, 0.3132617, 0.3132617 + 8 * unit));
        final VendorEdgeContract.Fact grad = VendorEdgeContract.facts("dev", "sigmoid_bp", REPORT).get(0);
        assertTrue(VendorEdgeContract.accepts(grad, DataType.FLOAT, 20.0, 0.5, 1.03e-9, 0.0));
        assertFalse(VendorEdgeContract.accepts(grad, DataType.FLOAT, 20.0, 1e-9, 1e-9, 0.5), "scaled by |g|");
        assertFalse(VendorEdgeContract.accepts(grad, DataType.FLOAT, 20.0, Double.POSITIVE_INFINITY, 1.0, 0.0));
    }

    @Test
    public void nonfiniteGradientAndBoundaryPickReadTheGradient() {
        final VendorEdgeContract.Fact g = VendorEdgeContract.facts("dev", "sigmoid_bp", REPORT).get(1);
        assertTrue(VendorEdgeContract.accepts(g, DataType.FLOAT, 20.0, Double.POSITIVE_INFINITY,
                Double.POSITIVE_INFINITY, Double.NaN));
        assertFalse(VendorEdgeContract.accepts(g, DataType.FLOAT, 20.0, 1.0, 1e-9, Double.NaN));
        final VendorEdgeContract.Fact pick = only("hardsigmoid_bp");
        assertTrue(VendorEdgeContract.accepts(pick, DataType.FLOAT, 2.5, 3.0, 0.6000000238418579, 0.0));
        assertTrue(VendorEdgeContract.accepts(pick, DataType.FLOAT, 2.5, 3.0, 0.0, 0.6000000238418579));
        assertFalse(VendorEdgeContract.accepts(pick, DataType.FLOAT, 2.5, 3.0, 0.0, 0.5));
        assertFalse(VendorEdgeContract.accepts(pick, DataType.FLOAT, 2.4, 3.0, 0.6, 0.0), "outside the endpoint");
    }

    @Test
    public void parameterRoundingIsRelativeToTheStorageUnit() {
        final VendorEdgeContract.Fact alpha = only("lrelu");
        assertTrue(VendorEdgeContract.accepts(alpha, DataType.BFLOAT16, -3.0, Double.NaN, -0.030029297, -0.03));
        assertFalse(VendorEdgeContract.accepts(alpha, DataType.BFLOAT16, -3.0, Double.NaN, -0.03, -0.04));
        assertFalse(VendorEdgeContract.accepts(alpha, DataType.BFLOAT16, 3.0, Double.NaN, 3.0, 3.1), "outside the band");
    }

    @Test
    public void aParameterFactAcceptsOnlyAtTheCallsOwnParameters() {
        final VendorEdgeContract.Fact tie = only("clamp_bp");
        assertEquals(VendorEdgeContract.Param.CLAMP_LOW, tie.bandLoParam);
        assertEquals(VendorEdgeContract.Param.CLAMP_LOW, tie.bandHiParam);
        assertEquals(VendorEdgeContract.Param.VALUE, tie.figureParam);
        assertTrue(VendorEdgeContract.unresolved(tie));
        assertFalse(VendorEdgeContract.accepts(tie, DataType.FLOAT, -1.0, 0.5, 0.5, 0.0),
                "an unresolved fact accepts nothing");
        assertNull(VendorEdgeContract.resolve(tie, VendorEdgeContract.CallParams.NONE),
                "a call without bounds does not resolve a bound fact");
        final VendorEdgeContract.Fact atLow = VendorEdgeContract.resolve(tie,
                VendorEdgeContract.CallParams.clamp(DataType.FLOAT, -1.0, 1.0));
        assertFalse(VendorEdgeContract.unresolved(atLow));
        assertEquals(-1.0, atLow.bandLo);
        assertEquals(-1.0, atLow.bandHi);
        // hardtanh_bp at x == lo: native's closed interval passes g, the vendor's (lo, hi] gives 0.
        assertTrue(VendorEdgeContract.accepts(atLow, DataType.FLOAT, -1.0, 0.5, 0.5, 0.0));
        assertFalse(VendorEdgeContract.accepts(atLow, DataType.FLOAT, -0.5, 0.5, 0.5, 0.0), "inside the interval");
        // The bound as the call's storage holds it: HALF rounds 0.1 to 0.0999755859375.
        final VendorEdgeContract.Fact half = VendorEdgeContract.resolve(tie,
                VendorEdgeContract.CallParams.clamp(DataType.HALF, 0.1, 1.0));
        assertEquals(0.0999755859375, half.bandLo);
        assertTrue(VendorEdgeContract.accepts(half, DataType.HALF, 0.0999755859375, 0.5, 0.5, 0.0));
    }

    @Test
    public void anAlphaFigureIsTheCallsAlphaTimesTheGradient() {
        final VendorEdgeContract.Fact tie = only("lrelu_bp");
        assertEquals(VendorEdgeContract.Param.ACTIVATION_ALPHA, tie.figureParam);
        final VendorEdgeContract.Fact resolved = VendorEdgeContract.resolve(tie, VendorEdgeContract.CallParams.alpha(0.01));
        final double alpha = (double) (float) 0.01;
        assertEquals(alpha, resolved.figure);
        // lrelu_bp at x = 0: native passes g, the vendor's (s > 0 ? 1 : alpha) * g gives alpha * g.
        assertTrue(VendorEdgeContract.accepts(resolved, DataType.FLOAT, 0.0, 2.0, 2.0, alpha * 2.0));
        assertTrue(VendorEdgeContract.accepts(resolved, DataType.FLOAT, -0.0, 2.0, 2.0, alpha * 2.0));
        assertFalse(VendorEdgeContract.accepts(resolved, DataType.FLOAT, 0.0, 2.0, 2.0, 1.0), "not alpha * g");
        assertFalse(VendorEdgeContract.accepts(resolved, DataType.FLOAT, 0.5, 2.0, 2.0, alpha * 2.0), "x != 0");
        assertNull(VendorEdgeContract.resolve(tie, VendorEdgeContract.CallParams.clamp(DataType.FLOAT, 0.0, 6.0)),
                "a call without an alpha");
    }

    @Test
    public void clampNanPickAcceptsOnlyTheCallsBound() {
        final VendorEdgeContract.Fact pick = VendorEdgeContract.resolve(only("relu6"),
                VendorEdgeContract.CallParams.clamp(DataType.FLOAT, 0.0, 6.0));
        assertEquals(0.0, pick.figure);
        // relu6 over NaN: native's HIGH_BOUND gives 6, the vendor's clip max(NaN, 0) gives 0.
        assertTrue(VendorEdgeContract.accepts(pick, DataType.FLOAT, Double.NaN, Double.NaN, 6.0, 0.0));
        assertFalse(VendorEdgeContract.accepts(pick, DataType.FLOAT, Double.NaN, Double.NaN, 0.0, 6.0),
                "the vendor picks the low bound, never the high one");
        assertFalse(VendorEdgeContract.accepts(pick, DataType.FLOAT, Double.NaN, Double.NaN, 6.0, Double.NaN));
        assertFalse(VendorEdgeContract.accepts(pick, DataType.FLOAT, 3.0, Double.NaN, 3.0, 0.0), "a number x");
    }

    @Test
    public void nonfiniteOperandReadsTheBroadcastSecondOperand() {
        final List<VendorEdgeContract.Fact> prelu = VendorEdgeContract.facts("dev", "prelu", REPORT);
        assertEquals(VendorEdgeContract.Operand.INPUT1, prelu.get(0).operand);
        // prelu at x = 2 with alpha = +inf: native returns x, the vendor's max(0, x) + alpha * min(0, x) is NaN.
        assertSame(prelu.get(0), VendorEdgeContract.acceptedBy(prelu, DataType.FLOAT, 2.0, Double.POSITIVE_INFINITY,
                Double.NaN, Double.NaN, 2.0, Double.NaN));
        assertNull(VendorEdgeContract.acceptedBy(prelu, DataType.FLOAT, 2.0, 0.25, Double.NaN, Double.NaN, 2.0,
                Double.NaN), "a finite alpha");
        assertNull(VendorEdgeContract.acceptedBy(prelu, DataType.FLOAT, 2.0, Double.NaN, Double.NaN, 2.0, Double.NaN),
                "a caller without the second operand applies no INPUT1 fact");
        // alpha [4] and [3, 1] broadcast over a [3, 4] output, right-aligned.
        final INDArray row = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f);
        final double[] byColumn = KernelCatalogComparison.broadcastEdgeOperand(new INDArray[]{null, row}, 1,
                new long[]{3, 4});
        assertEquals(12, byColumn.length);
        assertEquals(3.0, byColumn[6]);
        final INDArray column = Nd4j.createFromArray(new float[][]{{10f}, {20f}, {30f}});
        final double[] byRow = KernelCatalogComparison.broadcastEdgeOperand(new INDArray[]{null, column}, 1,
                new long[]{3, 4});
        assertEquals(20.0, byRow[6]);
        assertNull(KernelCatalogComparison.broadcastEdgeOperand(new INDArray[]{null, Nd4j.create(DataType.FLOAT, 5)},
                1, new long[]{3, 4}), "an extent that is neither 1 nor the output's");
    }

    @Test
    public void preActivationFactReadsOnlyTheHeldPreActivation() {
        final VendorEdgeContract.Fact declared = only("matmul_clamp");
        assertEquals(VendorEdgeContract.Operand.PRE_ACTIVATION, declared.operand);
        final List<VendorEdgeContract.Fact> pick = List.of(VendorEdgeContract.resolve(declared,
                VendorEdgeContract.CallParams.clamp(DataType.FLOAT, 0.0, 6.0)));
        // relu6 over a NaN matmul element: native's HIGH_BOUND output is 6, the vendor's clip gives the low bound 0.
        assertSame(pick.get(0), VendorEdgeContract.acceptedBy(pick, DataType.FLOAT, Double.NaN, Double.NaN,
                Double.NaN, Double.NaN, Double.NaN, 6.0, 0.0));
        assertNull(VendorEdgeContract.acceptedBy(pick, DataType.FLOAT, Double.NaN, Double.NaN, Double.NaN,
                Double.NaN, 7.0, 6.0, 0.0), "a finite pre-activation clamped to 6 is no NaN pick");
        assertNull(VendorEdgeContract.acceptedBy(pick, DataType.FLOAT, Double.NaN, Double.NaN, Double.NaN,
                Double.NaN, 6.0, 0.0), "a caller without the pre-activation applies no PRE_ACTIVATION fact");
        assertNull(VendorEdgeContract.acceptedBy(pick, DataType.FLOAT, Double.NaN, Double.NaN, Double.NaN, 6.0, 0.0),
                "nor does one without the second operand");
    }

    @Test
    public void declarableOpCallParamsAreTheDescriptorsOwn() {
        final VendorEdgeContract.CallParams relu6 =
                VendorEdgeContract.CallParams.ofDeclarableOp("relu6", DataType.FLOAT, new Double[]{0.0}, null);
        assertEquals(0.0, relu6.clampLow);
        assertEquals(6.0, relu6.clampHigh);
        final VendorEdgeContract.CallParams threshold =
                VendorEdgeContract.CallParams.ofDeclarableOp("relu", DataType.HALF, new double[]{-1.5}, null);
        assertEquals(-1.5, threshold.clampLow);
        assertEquals(Double.POSITIVE_INFINITY, threshold.clampHigh);
        final VendorEdgeContract.CallParams tensorBounds = VendorEdgeContract.CallParams.ofDeclarableOp("clipbyvalue",
                DataType.HALF, new double[0], new INDArray[]{Nd4j.create(DataType.HALF, 3),
                        Nd4j.scalar(DataType.FLOAT, 0.1f), Nd4j.scalar(DataType.FLOAT, 1.0f)});
        assertEquals(0.0999755859375, tensorBounds.clampLow, "the bound as the call's storage holds it");
        assertEquals((double) (float) 0.01,
                VendorEdgeContract.CallParams.ofDeclarableOp("lrelu_bp", DataType.FLOAT, new Double[0], null)
                        .activationAlpha, "lrelu's default alpha");
        assertTrue(Double.isNaN(VendorEdgeContract.CallParams.ofDeclarableOp("tanh", DataType.FLOAT, new Double[0],
                null).clampLow));
    }

    @Test
    public void acceptedByReturnsTheFirstAcceptingFact() {
        final List<VendorEdgeContract.Fact> relu = VendorEdgeContract.facts("dev", "relu", REPORT);
        assertSame(relu.get(1),
                VendorEdgeContract.acceptedBy(relu, DataType.FLOAT, 0.0, Double.NaN, Double.NaN, -0.0, 0.0));
        assertNull(VendorEdgeContract.acceptedBy(relu, DataType.FLOAT, 1.0, Double.NaN, Double.NaN, 1.0, 2.0));
    }
}
