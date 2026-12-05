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

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.custom.TriuBp;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.DotBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MinBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm1Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm2Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.NormMaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.PowBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.ProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SquaredNormBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.VarianceBp;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNormBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for every backward (Bp) op in the reduce family (impl/reduce/bp,
 * reduce/custom/BatchMmulBp, transforms/clip/ClipByNormBp, broadcast/BiasAddGrad, custom/TriuBp) whose
 * {@code doDiff} was implemented for grad-of-grad support. For each op, builds
 * {@code loss = sum(bpOp(...) * w)} (or the multi-output equivalent) in double precision and verifies
 * the analytic {@code doDiff} against GradCheckUtil's numerical second derivative. Input values are
 * fixed and chosen to stay clear of every op's non-smooth points (reduction ties, zero elements,
 * x&lt;=0 for Pow/log, the clip-norm threshold) so numerical finite differences never straddle a kink.
 * Each case is independently runnable via its own {@code @MethodSource} row.
 */
public class SecondOrderGradientTestReduce extends BaseNd4jTestWithBackends {

    // Row-wise distinct values (no ties in value or absolute value) so Max/Min/NormMax's argmax
    // selection, and Prod/CumProd's division by x, stay clear of their kinks.
    private static final double[][] X2D = {
            {0.6, -0.4, 0.9, -0.3},
            {1.1, -0.8, 0.5, 0.7},
            {-0.5, 1.3, -0.9, 0.4}
    };
    private static final double[][] Y2D = {
            {0.7, 1.2, -0.6, 0.3},
            {-0.4, 0.9, 1.1, -0.7},
            {0.5, -0.3, 0.8, 1.0}
    };
    private static final double[][] W2D = {
            {0.3, 0.2, -0.4, 0.5},
            {-0.3, 0.6, 0.1, -0.2},
            {0.4, -0.5, 0.3, 0.2}
    };
    private static final double[][] W2D_B = {
            {0.2, -0.3, 0.4, 0.1},
            {0.5, -0.1, 0.3, -0.4},
            {-0.2, 0.4, -0.5, 0.3}
    };
    private static final double[] G3 = {0.5, -0.6, 0.4};
    private static final double[][] G3x1 = {{0.5}, {-0.6}, {0.4}};
    private static final double[] W3 = {0.4, -0.3, 0.5};

    // All-positive so log(x) (needed by PowBp's second derivative) stays finite everywhere.
    private static final double[][] X_POS = {
            {0.6, 1.4, 0.9, 2.1},
            {1.1, 0.8, 1.5, 0.7},
            {1.8, 1.3, 2.2, 0.5}
    };
    private static final double[][] Y_POW = {
            {2.0, 1.5, -1.2, 0.8},
            {0.5, 2.3, -0.7, 1.9},
            {1.1, -1.5, 0.6, 2.0}
    };
    private static final double[][] DLDZ_POW = {
            {0.4, -0.3, 0.5, -0.6},
            {0.3, -0.4, 0.6, -0.5},
            {-0.4, 0.5, -0.3, 0.4}
    };

    private static final double[] XCUM = {0.8, 1.2, -0.6, 0.5};
    private static final double[] GCUM = {0.3, -0.4, 0.5, -0.2};
    private static final double[] WCUM = {0.2, -0.5, 0.4, -0.3};

    private static final double[][] GCLIP = {
            {0.4, -0.3, 0.2, 0.5},
            {-0.2, 0.4, -0.5, 0.3},
            {0.3, -0.4, 0.2, -0.3}
    };

    private static final double[][] XTRIU = {
            {0.6, -0.4, 0.9, -0.3},
            {1.1, -0.8, 0.5, 0.7},
            {-0.5, 1.3, -0.9, 0.4},
            {0.8, -0.2, 0.6, -0.7}
    };
    private static final double[][] GTRIU = {
            {0.3, -0.5, 0.4, -0.2},
            {-0.4, 0.6, -0.3, 0.5},
            {0.2, -0.3, 0.5, -0.4},
            {-0.5, 0.4, -0.2, 0.3}
    };

    private static final double[] BIAS4 = {0.1, -0.2, 0.3, -0.1};

    // One zero per row/one zero overall, placed away from the tie-prone indices X2D/XCUM already
    // avoid, so ProdBp/CumProdBp's zero-safe path is exercised without creating Max/Min/NormMax ties.
    private static final double[][] X2D_ONE_ZERO = {
            {0.6, 0.0, 0.9, -0.3},
            {1.1, -0.8, 0.0, 0.7},
            {-0.5, 1.3, -0.9, 0.0}
    };
    private static final double[] XCUM_ONE_ZERO = {0.8, 0.0, -0.6, 0.5};
    // Two zeros (non-adjacent, surrounding a nonzero at index 2) and three zeros (only index 0
    // nonzero) in the same scanned axis -- CumProdBp.doDiff's dL/dx (CumProdBpScan-based G/H
    // recurrences) must stay exact however many zeros chain together, not just at a single one.
    private static final double[] XCUM_TWO_ZERO = {0.8, 0.0, -0.6, 0.0};
    private static final double[] XCUM_THREE_ZERO = {0.8, 0.0, 0.0, 0.0};

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("secondOrderOps")
    public void testSecondOrderGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for " + opName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;

        OpCase(String name, Supplier<SameDiff> builder) {
            this.name = name;
            this.builder = builder;
        }
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();

        cases.add(new OpCase("SumBp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new SumBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MeanBp_axis1_keepDimsTrue", SecondOrderGradientTestReduce::buildMeanBpKeepDimsTrue));
        cases.add(new OpCase("ProdBp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new ProdBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MaxBp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new MaxBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MinBp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new MinBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("Norm1Bp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new Norm1Bp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("Norm2Bp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new Norm2Bp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("NormMaxBp_axis1_keepDimsFalse", () ->
                buildReduce1Out((sd, x, g) -> new NormMaxBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("SquaredNormBp_axis1_keepDimsTrue", SecondOrderGradientTestReduce::buildSquaredNormBpKeepDimsTrue));
        cases.add(new OpCase("VarianceBp_axis1_biasCorrected", () ->
                buildReduce1Out((sd, x, g) -> new VarianceBp(sd, x, g, true, false, 1L).outputVariable())));
        cases.add(new OpCase("StandardDeviationBp_axis1", () ->
                buildReduce1Out((sd, x, g) -> new StandardDeviationBp(sd, x, g, false, false, 1L).outputVariable())));
        cases.add(new OpCase("DotBp_axis1_keepDimsFalse", SecondOrderGradientTestReduce::buildDotBp));
        cases.add(new OpCase("CumSumBp_exclusiveFalse_reverseFalse", () ->
                buildCum1Out((sd, x, g) -> new CumSumBp(sd, x, g, false, false, 0L).outputVariable())));
        cases.add(new OpCase("CumProdBp_exclusiveFalse_reverseFalse", () ->
                buildCum1Out((sd, x, g) -> new CumProdBp(sd, x, g, false, false, 0L).outputVariable())));
        cases.add(new OpCase("PowBp", SecondOrderGradientTestReduce::buildPowBp));
        cases.add(new OpCase("ClipByNormBp_regime2_axis1", SecondOrderGradientTestReduce::buildClipByNormBp));
        cases.add(new OpCase("TriuBp_diag0", SecondOrderGradientTestReduce::buildTriuBp));
        cases.add(new OpCase("BiasAddGrad_nchwFalse", SecondOrderGradientTestReduce::buildBiasAddGrad));
        cases.add(new OpCase("BatchMmulBp_scalarAlpha", () -> buildBatchMmulBp(false)));
        cases.add(new OpCase("BatchMmulBp_perBatchAlpha", () -> buildBatchMmulBp(true)));
        cases.add(new OpCase("BatchMmulBp_arrayInput", () -> buildBatchMmulBpArrayInput()));

        // Zero-safety: ProdBp/CumProdBp's doDiff must not divide by x, so a zero in the
        // reduction group/scan must not produce NaN/Inf (reduce_prod_bp/cumprod_bp's own bug).
        cases.add(new OpCase("ProdBp_axis1_zeroElement", () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", Nd4j.create(X2D_ONE_ZERO));
            SDVariable g = sd.var("g", Nd4j.create(G3));
            SDVariable out = new ProdBp(sd, x, g, false, 1L).outputVariable();
            SDVariable w = sd.var("w", Nd4j.create(W2D));
            SDVariable loss = out.mul(w).sum();
            loss.markAsLoss();
            return sd;
        }));
        cases.add(new OpCase("CumProdBp_zeroElement", () -> buildCum1Out(
                (sd, x, g) -> new CumProdBp(sd, x, g, false, false, 0L).outputVariable(), XCUM_ONE_ZERO)));

        // CumProdBp.doDiff's dL/dx x 1/2/3 zeros in the scanned axis x every exclusive/reverse
        // combo (exclusiveFalse_reverseFalse x one zero is CumProdBp_zeroElement above already).
        // The G/H adjoint recurrences (CumProdBpScan) chain through however many zeros are
        // present, so this is the exactness claim item 3 required evidence for, not just a
        // single-zero spot check.
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                if (!exclusive && !reverse) {
                    continue;
                }
                final boolean ex = exclusive;
                final boolean rev = reverse;
                cases.add(new OpCase("CumProdBp_oneZero_exclusive" + ex + "_reverse" + rev, () -> buildCum1Out(
                        (sd, x, g) -> new CumProdBp(sd, x, g, ex, rev, 0L).outputVariable(), XCUM_ONE_ZERO)));
            }
        }
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                final boolean ex = exclusive;
                final boolean rev = reverse;
                cases.add(new OpCase("CumProdBp_twoZero_exclusive" + ex + "_reverse" + rev, () -> buildCum1Out(
                        (sd, x, g) -> new CumProdBp(sd, x, g, ex, rev, 0L).outputVariable(), XCUM_TWO_ZERO)));
                cases.add(new OpCase("CumProdBp_threeZero_exclusive" + ex + "_reverse" + rev, () -> buildCum1Out(
                        (sd, x, g) -> new CumProdBp(sd, x, g, ex, rev, 0L).outputVariable(), XCUM_THREE_ZERO)));
            }
        }

        // ClipByNormBp regime 1 (norm <= clip: identity pass-through, no clipping triggered) -
        // every X2D row norm is ~1.2-1.7, so a clip threshold of 5.0 keeps every row under it
        // (regime 2, norm > clip, is already covered by buildClipByNormBp's threshold of 1.0).
        cases.add(new OpCase("ClipByNormBp_regime1_axis1", () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", Nd4j.create(X2D));
            SDVariable g = sd.var("g", Nd4j.create(GCLIP));
            SDVariable out = new ClipByNormBp(sd, x, g, 5.0, 1L).outputVariable();
            SDVariable w = sd.var("w", Nd4j.create(W2D));
            SDVariable loss = out.mul(w).sum();
            loss.markAsLoss();
            return sd;
        }));

        // CumSumBp/CumProdBp x exclusive x reverse, all 4 combinations (exclusiveFalse_reverseFalse
        // is already covered above).
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                if (!exclusive && !reverse) {
                    continue;
                }
                final boolean ex = exclusive;
                final boolean rev = reverse;
                cases.add(new OpCase("CumSumBp_exclusive" + ex + "_reverse" + rev, () -> buildCum1Out(
                        (sd, x, g) -> new CumSumBp(sd, x, g, ex, rev, 0L).outputVariable())));
                cases.add(new OpCase("CumProdBp_exclusive" + ex + "_reverse" + rev, () -> buildCum1Out(
                        (sd, x, g) -> new CumProdBp(sd, x, g, ex, rev, 0L).outputVariable())));
            }
        }

        // Dynamic axes (SDVariable dimensions, resolved at runtime instead of a static long[]),
        // keepDims true and false, for every reduce Bp that has a dynamic-axes constructor.
        addDynamicAxesCases(cases, "SumBp", (sd, x, g, kd, dims) -> new SumBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "MeanBp", (sd, x, g, kd, dims) -> new MeanBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "ProdBp", (sd, x, g, kd, dims) -> new ProdBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "MaxBp", (sd, x, g, kd, dims) -> new MaxBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "MinBp", (sd, x, g, kd, dims) -> new MinBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "Norm1Bp", (sd, x, g, kd, dims) -> new Norm1Bp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "Norm2Bp", (sd, x, g, kd, dims) -> new Norm2Bp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "NormMaxBp", (sd, x, g, kd, dims) -> new NormMaxBp(sd, x, g, kd, dims).outputVariable());
        addDynamicAxesCases(cases, "SquaredNormBp", (sd, x, g, kd, dims) -> new SquaredNormBp(sd, x, g, kd, dims).outputVariable());

        // ARRAY-type inputs (origInput/gradAtOutput computed from a leaf, i.e. SDVariable.getShape()
        // returns null) for every reduce Bp that takes the (sd,x,g,keepDims,long...) static-axes
        // shape, so a doDiff that accidentally read a static shape/extent would fail loudly here.
        cases.add(new OpCase("SumBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new SumBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MeanBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new MeanBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("ProdBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new ProdBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MaxBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new MaxBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("MinBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new MinBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("Norm1Bp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new Norm1Bp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("Norm2Bp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new Norm2Bp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("NormMaxBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new NormMaxBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("SquaredNormBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new SquaredNormBp(sd, x, g, false, 1L).outputVariable())));
        cases.add(new OpCase("VarianceBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new VarianceBp(sd, x, g, true, false, 1L).outputVariable())));
        cases.add(new OpCase("StandardDeviationBp_arrayInput", () -> buildArrayInputReduce1Out(
                (sd, x, g) -> new StandardDeviationBp(sd, x, g, false, false, 1L).outputVariable())));
        cases.add(new OpCase("CumSumBp_arrayInput", () -> buildArrayInputCum1Out(
                (sd, x, g) -> new CumSumBp(sd, x, g, false, false, 0L).outputVariable())));
        cases.add(new OpCase("CumProdBp_arrayInput", () -> buildArrayInputCum1Out(
                (sd, x, g) -> new CumProdBp(sd, x, g, false, false, 0L).outputVariable())));

        return cases;
    }

    private interface Reduce2In1Out {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable g);
    }

    /**
     * Shared builder for the (sd, x[3,4], gradAtOutput[3], ...) -> 1 output[3,4] reduce Bp ops.
     */
    private static SameDiff buildReduce1Out(Reduce2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable g = sd.var("g", Nd4j.create(G3));
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMeanBpKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable g = sd.var("g", Nd4j.create(G3x1));
        SDVariable out = new MeanBp(sd, x, g, true, 1L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSquaredNormBpKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable g = sd.var("g", Nd4j.create(G3x1));
        SDVariable out = new SquaredNormBp(sd, x, g, true, 1L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDotBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable y = sd.var("y", Nd4j.create(Y2D));
        SDVariable g = sd.var("g", Nd4j.create(G3));
        List<SDVariable> outs = new DotBp(sd, x, y, g, false, 1L).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W2D));
        SDVariable w2 = sd.var("w2", Nd4j.create(W2D_B));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private interface Cum2In1Out {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable g);
    }

    /**
     * Shared builder for the (sd, x[4], gradAtOutput[4]) -> 1 output[4] cumulative-scan Bp ops
     * (no reduction: gradAtOutput has x's full shape).
     */
    private static SameDiff buildCum1Out(Cum2In1Out opFn) {
        return buildCum1Out(opFn, XCUM);
    }

    private static SameDiff buildCum1Out(Cum2In1Out opFn, double[] xValues) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(xValues));
        SDVariable g = sd.var("g", Nd4j.create(GCUM));
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(WCUM));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private interface DynamicAxesReduceOp {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable g, boolean keepDims, SDVariable dims);
    }

    private static SameDiff buildDynamicAxesReduce1Out(DynamicAxesReduceOp opFn, boolean keepDims) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable dims = sd.constant(Nd4j.createFromArray(1L));
        SDVariable g = sd.var("g", keepDims ? Nd4j.create(G3x1) : Nd4j.create(G3));
        SDVariable out = opFn.apply(sd, x, g, keepDims, dims);
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static void addDynamicAxesCases(List<OpCase> cases, String opName, DynamicAxesReduceOp opFn) {
        cases.add(new OpCase(opName + "_dynamicAxes_keepDimsFalse", () -> buildDynamicAxesReduce1Out(opFn, false)));
        cases.add(new OpCase(opName + "_dynamicAxes_keepDimsTrue", () -> buildDynamicAxesReduce1Out(opFn, true)));
    }

    /**
     * {@code x}/{@code g} are the ARRAY-typed ({@code SDVariable.getShape() == null}) output of an
     * identity op on a leaf, instead of the leaf itself, so a doDiff that accidentally read a
     * static shape/extent off {@code arg(0)}/{@code arg(1)} would fail here instead of only working
     * by accident on leaf inputs.
     */
    private static SameDiff buildArrayInputReduce1Out(Reduce2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable xLeaf = sd.var("xLeaf", Nd4j.create(X2D));
        SDVariable x = xLeaf.add(0.0);
        SDVariable gLeaf = sd.var("gLeaf", Nd4j.create(G3));
        SDVariable g = gLeaf.add(0.0);
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildArrayInputCum1Out(Cum2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable xLeaf = sd.var("xLeaf", Nd4j.create(XCUM));
        SDVariable x = xLeaf.add(0.0);
        SDVariable gLeaf = sd.var("gLeaf", Nd4j.create(GCUM));
        SDVariable g = gLeaf.add(0.0);
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(WCUM));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPowBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X_POS));
        SDVariable y = sd.var("y", Nd4j.create(Y_POW));
        SDVariable dLdz = sd.var("dLdz", Nd4j.create(DLDZ_POW));
        List<SDVariable> outs = new PowBp(sd, x, y, dLdz).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W2D));
        SDVariable w2 = sd.var("w2", Nd4j.create(W2D_B));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildClipByNormBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X2D));
        SDVariable g = sd.var("g", Nd4j.create(GCLIP));
        SDVariable out = new ClipByNormBp(sd, x, g, 1.0, 1L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W2D));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTriuBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(XTRIU));
        SDVariable g = sd.var("g", Nd4j.create(GTRIU));
        SDVariable out = new TriuBp(sd, x, g, 0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(XTRIU).mul(0.3));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBiasAddGrad() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.create(X2D));
        SDVariable bias = sd.var("bias", Nd4j.create(BIAS4));
        SDVariable gradient = sd.var("gradient", Nd4j.create(GCLIP));
        List<SDVariable> outs = new BiasAddGrad(sd, input, bias, gradient, false).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W2D));
        SDVariable w2 = sd.var("w2", Nd4j.create(BIAS4).mul(-0.4));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBatchMmulBp(boolean perBatchAlpha) {
        SameDiff sd = SameDiff.create();
        SDVariable a0 = sd.var("a0", Nd4j.create(new double[][]{{0.6, -0.3}, {0.4, 0.8}}));
        SDVariable a1 = sd.var("a1", Nd4j.create(new double[][]{{1.1, 0.5}, {-0.4, 0.7}}));
        SDVariable b0 = sd.var("b0", Nd4j.create(new double[][]{{0.5, 0.9}, {-0.6, 0.3}}));
        SDVariable b1 = sd.var("b1", Nd4j.create(new double[][]{{0.8, -0.5}, {0.4, 1.0}}));
        SDVariable eps0 = sd.var("eps0", Nd4j.create(new double[][]{{0.3, -0.2}, {0.4, 0.1}}));
        SDVariable eps1 = sd.var("eps1", Nd4j.create(new double[][]{{-0.3, 0.5}, {0.2, -0.4}}));
        SDVariable alpha = perBatchAlpha
                ? sd.var("alpha", Nd4j.create(new double[]{1.2, 0.8}))
                : sd.var("alpha", Nd4j.scalar(1.5));
        SDVariable beta = sd.var("beta", Nd4j.scalar(0.3));

        BatchMmulBp bmm = new BatchMmulBp(sd, alpha, beta,
                new SDVariable[]{a0, a1}, new SDVariable[]{b0, b1}, new SDVariable[]{eps0, eps1},
                false, false);
        List<SDVariable> outs = bmm.outputs();

        SDVariable wAlpha = sd.var("wAlpha", perBatchAlpha
                ? Nd4j.create(new double[]{0.4, -0.3}) : Nd4j.scalar(0.4));
        SDVariable wBeta = sd.var("wBeta", Nd4j.scalar(-0.2));
        SDVariable wA0 = sd.var("wA0", Nd4j.create(new double[][]{{0.2, -0.4}, {0.3, 0.5}}));
        SDVariable wA1 = sd.var("wA1", Nd4j.create(new double[][]{{-0.3, 0.2}, {0.5, -0.4}}));
        SDVariable wB0 = sd.var("wB0", Nd4j.create(new double[][]{{0.4, 0.3}, {-0.2, 0.5}}));
        SDVariable wB1 = sd.var("wB1", Nd4j.create(new double[][]{{-0.5, 0.4}, {0.3, -0.2}}));

        SDVariable loss = outs.get(0).mul(wAlpha).sum()
                .add(outs.get(1).mul(wBeta).sum())
                .add(outs.get(2).mul(wA0).sum())
                .add(outs.get(3).mul(wA1).sum())
                .add(outs.get(4).mul(wB0).sum())
                .add(outs.get(5).mul(wB1).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Same scalar-alpha case as {@link #buildBatchMmulBp}, but every BatchMmulBp input is the
     * ARRAY-typed output of an identity op on a leaf rather than the leaf itself ({@code
     * SDVariable.getShape() == null} for all of them, alpha included). {@code BatchMmulBp.doDiff}
     * never reads a static shape at all -- gradAlpha is assembled via {@code multiply_bp}'s own
     * broadcast-to-original-shape reduction (MulOp(alpha, onesBatch).doDiff) -- so this case
     * exercises that reduction with alpha's static shape genuinely unavailable, not just null-safe.
     */
    private static SameDiff buildBatchMmulBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable a0 = sd.var("a0Leaf", Nd4j.create(new double[][]{{0.6, -0.3}, {0.4, 0.8}})).add(0.0);
        SDVariable a1 = sd.var("a1Leaf", Nd4j.create(new double[][]{{1.1, 0.5}, {-0.4, 0.7}})).add(0.0);
        SDVariable b0 = sd.var("b0Leaf", Nd4j.create(new double[][]{{0.5, 0.9}, {-0.6, 0.3}})).add(0.0);
        SDVariable b1 = sd.var("b1Leaf", Nd4j.create(new double[][]{{0.8, -0.5}, {0.4, 1.0}})).add(0.0);
        SDVariable eps0 = sd.var("eps0Leaf", Nd4j.create(new double[][]{{0.3, -0.2}, {0.4, 0.1}})).add(0.0);
        SDVariable eps1 = sd.var("eps1Leaf", Nd4j.create(new double[][]{{-0.3, 0.5}, {0.2, -0.4}})).add(0.0);
        SDVariable alpha = sd.var("alphaLeaf", Nd4j.scalar(1.5)).add(0.0);
        SDVariable beta = sd.var("betaLeaf", Nd4j.scalar(0.3)).add(0.0);

        BatchMmulBp bmm = new BatchMmulBp(sd, alpha, beta,
                new SDVariable[]{a0, a1}, new SDVariable[]{b0, b1}, new SDVariable[]{eps0, eps1},
                false, false);
        List<SDVariable> outs = bmm.outputs();

        SDVariable wAlpha = sd.var("wAlpha", Nd4j.scalar(0.4));
        SDVariable wBeta = sd.var("wBeta", Nd4j.scalar(-0.2));
        SDVariable wA0 = sd.var("wA0", Nd4j.create(new double[][]{{0.2, -0.4}, {0.3, 0.5}}));
        SDVariable wA1 = sd.var("wA1", Nd4j.create(new double[][]{{-0.3, 0.2}, {0.5, -0.4}}));
        SDVariable wB0 = sd.var("wB0", Nd4j.create(new double[][]{{0.4, 0.3}, {-0.2, 0.5}}));
        SDVariable wB1 = sd.var("wB1", Nd4j.create(new double[][]{{-0.5, 0.4}, {0.3, -0.2}}));

        SDVariable loss = outs.get(0).mul(wAlpha).sum()
                .add(outs.get(1).mul(wBeta).sum())
                .add(outs.get(2).mul(wA0).sum())
                .add(outs.get(3).mul(wA1).sum())
                .add(outs.get(4).mul(wB0).sum())
                .add(outs.get(5).mul(wB1).sum());
        loss.markAsLoss();
        return sd;
    }
}
