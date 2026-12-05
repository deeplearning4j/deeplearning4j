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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GetRowsBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquareBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MinimumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PadInputBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinearBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.MishDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SwishDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanhDerivative;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for the normalization and activation-derivative Bp/Derivative
 * ops implemented for the "so-norm-act" family: {@code transforms/custom}'s LayerNormBp,
 * FusedLayerNormBp, RmsNormBp, RmsNormLinearBp, FusedRmsNormSwiGLUBp, StandardizeBp, SiLUBp,
 * CReluBp, MaximumBp, MinimumBp, MeanSquareBp, ReverseBp, PadInputBp, GetRowsBp, RoPEBp,
 * FusedRoPEBp; and {@code transforms/strict}'s GELUDerivative, MishDerivative,
 * PreciseGELUDerivative, SigmoidDerivative, SwishDerivative, TanDerivative and TanhDerivative.
 * For each op, builds {@code loss = sum(bpOp(...) * w)} (or
 * the multi-output equivalent) and verifies the analytic {@code doDiff} against GradCheckUtil's
 * numerical second derivative. Input values are fixed and chosen to stay clear of every op's
 * non-smooth kink points (0, equal pairs for Maximum/Minimum) so numerical finite differences
 * never straddle a kink. Each case is independently runnable via its own {@code @MethodSource}
 * row.
 */
public class SecondOrderGradientTestNormAct extends BaseNd4jTestWithBackends {

    private static final double[] X = {0.4, -0.6, 0.8, -0.3};
    private static final double[] Y = {0.7, 1.3, -0.6, 2.1};
    private static final double[] G = {0.5, 0.7, -0.4, 0.6};
    private static final double[] W = {0.3, 0.9, -0.5, 0.2};
    private static final double[] ALPHA_TENSOR = {0.25, 0.15, 0.35, 0.45};

    // Raw placeholder feeds for the ARRAY-input variants: x = tanh(xPh) etc. is the output of
    // an op (VariableType.ARRAY, like a real model's layer outputs), not a VARIABLE/CONSTANT
    // carrying its own data -- SDVariable.getShape() returns null for those, so a doDiff that
    // reads a Java-side shape would NPE here instead of using sizeAt/shape graph values.
    private static final double[] X_PH = {0.5, -0.8, 1.1, -0.4};
    private static final double[] Y_PH = {-0.9, 0.6, 0.2, -1.2};
    private static final double[] G_PH = {0.3, -0.5, 0.9, -0.7};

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
    public void testSecondOrderGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder,
                                         Supplier<Map<String, INDArray>> placeholders) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, placeholders.get()), "Second-order gradient check failed for " + opName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder, c.placeholders)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;
        final Supplier<Map<String, INDArray>> placeholders;

        OpCase(String name, Supplier<SameDiff> builder) {
            this(name, builder, () -> null);
        }

        OpCase(String name, Supplier<SameDiff> builder, Supplier<Map<String, INDArray>> placeholders) {
            this.name = name;
            this.builder = builder;
            this.placeholders = placeholders;
        }
    }

    private static Map<String, INDArray> placeholders(Object... nameValuePairs) {
        Map<String, INDArray> m = new HashMap<>();
        for (int i = 0; i < nameValuePairs.length; i += 2) {
            m.put((String) nameValuePairs[i], Nd4j.create((double[]) nameValuePairs[i + 1]));
        }
        return m;
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();

        // transforms/strict: unary derivative ops (f'(x) directly) via their single-
        // SDVariable constructors.
        cases.add(new OpCase("TanhDerivative", () -> build1In1Out((sd, x) -> new TanhDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("TanDerivative", () -> build1In1Out((sd, x) -> new TanDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("SigmoidDerivative", () -> build1In1Out((sd, x) -> new SigmoidDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("SwishDerivative", () -> build1In1Out((sd, x) -> new SwishDerivative(sd, x).outputVariable())));
        cases.add(new OpCase("MishDerivative", () -> build1In1Out((sd, x) -> new MishDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("GELUDerivative", () -> build1In1Out((sd, x) -> new GELUDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("PreciseGELUDerivative", () -> build1In1Out((sd, x) -> new PreciseGELUDerivative(sd, x, false, true).outputVariable())));

        // The 2-input (x, gradOut) forms live on distinct, correctly-dispatched
        // DynamicCustomOps: gradient.SigmoidDerivative (opName sigmoid_bp), gradient.
        // TanhDerivative (tanh_bp), and silu_bp for swish at beta=1. Fully qualified since
        // the single-input strict classes of the same simple name are imported above.
        cases.add(new OpCase("SigmoidDerivative_gradientBp", () -> build2In1Out((sd, x, g) ->
                new org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative(sd, x, g).outputVariable())));
        cases.add(new OpCase("SwishDerivative_viaSiLUBp", () -> build2In1Out((sd, x, g) ->
                new SiLUBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("TanhDerivative_gradientBp", () -> build2In1Out((sd, x, g) ->
                new org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative(sd, x, g).outputVariable())));

        // 2 inputs (x, gradOut), 1 output, same shape throughout.
        cases.add(new OpCase("SiLUBp", () -> build2In1Out((sd, x, g) -> new SiLUBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("RmsNormBp_noGamma", () -> build2In1Out((sd, x, g) -> new RmsNormBp(sd, x, g, 1e-5).outputVariable())));

        // 3 inputs, 2 outputs.
        cases.add(new OpCase("MaximumBp", () -> build3In2Out((sd, x, y, z) -> new MaximumBp(sd, x, y, z).outputs())));
        cases.add(new OpCase("MinimumBp", () -> build3In2Out((sd, x, y, z) -> new MinimumBp(sd, x, y, z).outputs())));
        cases.add(new OpCase("RmsNormBp_withGamma_rank1", () -> build3In2Out((sd, x, y, z) -> new RmsNormBp(sd, x, y, z, 1e-5).outputs())));

        // ARRAY-input variants, one per op (not per case/variant): every bp-op input is the
        // ARRAY-typed output of tanh(placeholder) rather than a VARIABLE carrying its own
        // data, matching a real model where these are layer outputs -- SDVariable.getShape()
        // returns null for ARRAY, so a doDiff reading a Java-side shape would NPE here.
        cases.add(new OpCase("TanhDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new TanhDerivative(sd, x, false).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("TanDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new TanDerivative(sd, x, false).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("SigmoidDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new SigmoidDerivative(sd, x, false).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("SwishDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new SwishDerivative(sd, x).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("MishDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new MishDerivative(sd, x, false).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("GELUDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new GELUDerivative(sd, x, false).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("PreciseGELUDerivative_arrayInput",
                () -> build1In1OutArray((sd, x) -> new PreciseGELUDerivative(sd, x, false, true).outputVariable()),
                () -> placeholders("xPh", X_PH)));
        cases.add(new OpCase("SiLUBp_arrayInput",
                () -> build2In1OutArray((sd, x, g) -> new SiLUBp(sd, x, g).outputVariable()),
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("RmsNormBp_arrayInput",
                () -> build2In1OutArray((sd, x, g) -> new RmsNormBp(sd, x, g, 1e-5).outputVariable()),
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("MaximumBp_arrayInput",
                () -> build3In2OutArray((sd, x, y, z) -> new MaximumBp(sd, x, y, z).outputs()),
                () -> placeholders("xPh", X_PH, "yPh", Y_PH, "zPh", G_PH)));
        cases.add(new OpCase("MinimumBp_arrayInput",
                () -> build3In2OutArray((sd, x, y, z) -> new MinimumBp(sd, x, y, z).outputs()),
                () -> placeholders("xPh", X_PH, "yPh", Y_PH, "zPh", G_PH)));

        // Unique shapes / extra args: custom builders.
        cases.add(new OpCase("ReverseBp", SecondOrderGradientTestNormAct::buildReverseBp));
        cases.add(new OpCase("StandardizeBp", SecondOrderGradientTestNormAct::buildStandardizeBp));
        cases.add(new OpCase("CReluBp", SecondOrderGradientTestNormAct::buildCReluBp));
        cases.add(new OpCase("MeanSquareBp", SecondOrderGradientTestNormAct::buildMeanSquareBp));
        cases.add(new OpCase("GetRowsBp", SecondOrderGradientTestNormAct::buildGetRowsBp));
        cases.add(new OpCase("PadInputBp", SecondOrderGradientTestNormAct::buildPadInputBp));
        cases.add(new OpCase("RoPEBp", SecondOrderGradientTestNormAct::buildRoPEBp));
        cases.add(new OpCase("FusedRoPEBp", SecondOrderGradientTestNormAct::buildFusedRoPEBp));
        cases.add(new OpCase("RmsNormBp_withGamma_rank2", SecondOrderGradientTestNormAct::buildRmsNormBpWithGammaRank2));
        cases.add(new OpCase("LayerNormBp_noBias", SecondOrderGradientTestNormAct::buildLayerNormBpNoBias));
        cases.add(new OpCase("LayerNormBp_withBias", SecondOrderGradientTestNormAct::buildLayerNormBpWithBias));
        cases.add(new OpCase("FusedLayerNormBp_noBias", SecondOrderGradientTestNormAct::buildFusedLayerNormBpNoBias));
        cases.add(new OpCase("FusedLayerNormBp_withBias", SecondOrderGradientTestNormAct::buildFusedLayerNormBpWithBias));
        cases.add(new OpCase("RmsNormLinearBp", SecondOrderGradientTestNormAct::buildRmsNormLinearBp));
        cases.add(new OpCase("FusedRmsNormSwiGLUBp", SecondOrderGradientTestNormAct::buildFusedRmsNormSwiGLUBp));

        // ARRAY-input variants for the remaining ops (one per op; bespoke shapes/extra args
        // mean these can't go through the three generic *Array builders above). indices
        // inputs (GetRowsBp, PadInputBp) stay sd.constant -- they are non-differentiable
        // integer index arrays, not part of what GradCheckUtil perturbs, so ARRAY-vs-CONSTANT
        // is not a meaningful distinction for them; only the floating-point inputs change.
        cases.add(new OpCase("ReverseBp_arrayInput", SecondOrderGradientTestNormAct::buildReverseBpArray,
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("StandardizeBp_arrayInput", SecondOrderGradientTestNormAct::buildStandardizeBpArray,
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("CReluBp_arrayInput", SecondOrderGradientTestNormAct::buildCReluBpArray,
                () -> placeholders("xPh", X_PH, "gPh",
                        new double[]{0.3, -0.5, 0.9, -0.7, 0.5, -0.8, 1.1, -0.4})));
        cases.add(new OpCase("MeanSquareBp_arrayInput", SecondOrderGradientTestNormAct::buildMeanSquareBpArray,
                () -> placeholders("xPh", X_PH, "gPh", new double[]{0.6})));
        cases.add(new OpCase("GetRowsBp_arrayInput", SecondOrderGradientTestNormAct::buildGetRowsBpArray,
                () -> placeholders("gradOutputPh", new double[]{0.4, -0.6, 0.8, -0.3})));
        cases.add(new OpCase("PadInputBp_arrayInput", SecondOrderGradientTestNormAct::buildPadInputBpArray,
                () -> placeholders("gradPaddedPh", new double[]{0.4, -0.6, 0.8, -0.3, 0.5, 0.7, -0.4, 0.6})));
        cases.add(new OpCase("RoPEBp_arrayInput", SecondOrderGradientTestNormAct::buildRoPEBpArray,
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("FusedRoPEBp_arrayInput", SecondOrderGradientTestNormAct::buildFusedRoPEBpArray,
                () -> placeholders("xPh", X_PH, "gPh", G_PH)));
        cases.add(new OpCase("LayerNormBp_arrayInput", SecondOrderGradientTestNormAct::buildLayerNormBpArray,
                () -> placeholders("xPh", new double[]{0.4, -0.6, 0.8, -0.3, 0.5, -0.7},
                        "gradientPh", new double[]{0.5, 0.7, -0.4, 0.6, -0.2, 0.3})));
        cases.add(new OpCase("FusedLayerNormBp_arrayInput", SecondOrderGradientTestNormAct::buildFusedLayerNormBpArray,
                () -> placeholders("xPh", new double[]{0.4, -0.6, 0.8, -0.3, 0.5, -0.7},
                        "gradOutPh", new double[]{0.5, 0.7, -0.4, 0.6, -0.2, 0.3})));
        cases.add(new OpCase("RmsNormLinearBp_arrayInput", SecondOrderGradientTestNormAct::buildRmsNormLinearBpArray,
                () -> placeholders("xPh", new double[]{0.4, -0.6, 0.8, -0.3, 0.5, -0.7},
                        "gradOutPh", new double[]{0.5, 0.7, -0.4, 0.6})));
        cases.add(new OpCase("FusedRmsNormSwiGLUBp_arrayInput", SecondOrderGradientTestNormAct::buildFusedRmsNormSwiGLUBpArray,
                () -> placeholders("xPh", new double[]{0.4, -0.6, 0.8, -0.3, 0.5, -0.7},
                        "gradOutPh", new double[]{0.5, 0.7, -0.4, 0.6})));

        for (int mode : new int[]{0, 1}) {
            for (int dims : new int[]{2, 4}) {
                cases.add(new OpCase("RoPE_forward_mode" + mode + "_dims" + dims,
                        () -> buildRoPEVariant(false, false, mode, dims)));
                cases.add(new OpCase("FusedRoPE_forward_mode" + mode + "_dims" + dims,
                        () -> buildRoPEVariant(true, false, mode, dims)));
                cases.add(new OpCase("RoPEBp_mode" + mode + "_dims" + dims,
                        () -> buildRoPEVariant(false, true, mode, dims)));
                cases.add(new OpCase("FusedRoPEBp_mode" + mode + "_dims" + dims,
                        () -> buildRoPEVariant(true, true, mode, dims)));
            }
        }
        return cases;
    }

    private interface Op2In1Out {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable g);
    }

    private interface Op3In2Out {
        List<SDVariable> apply(SameDiff sd, SDVariable x, SDVariable y, SDVariable z);
    }

    private static SameDiff build1In1Out(BiFunction<SameDiff, SDVariable, SDVariable> opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable out = opFn.apply(sd, x);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build2In1Out(Op2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(G));
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build3In2Out(Op3In2Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable y = sd.var("y", Nd4j.create(Y));
        SDVariable z = sd.var("z", Nd4j.create(G));
        List<SDVariable> outs = opFn.apply(sd, x, y, z);
        SDVariable w1 = sd.var("w1", Nd4j.create(W));
        SDVariable w2 = sd.var("w2", Nd4j.create(ALPHA_TENSOR));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    // ARRAY-input (placeholder -> tanh) siblings of the three generic builders above: same
    // op wiring, but every input is the ARRAY-typed output of an op rather than a VARIABLE
    // carrying its own data, so the doDiff must derive shapes dynamically.

    private static SameDiff build1In1OutArray(BiFunction<SameDiff, SDVariable, SDVariable> opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable xPh = sd.placeHolder("xPh", DataType.DOUBLE, -1);
        SDVariable x = sd.math().tanh(xPh);
        SDVariable out = opFn.apply(sd, x);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build2In1OutArray(Op2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable xPh = sd.placeHolder("xPh", DataType.DOUBLE, -1);
        SDVariable gPh = sd.placeHolder("gPh", DataType.DOUBLE, -1);
        SDVariable x = sd.math().tanh(xPh);
        SDVariable g = sd.math().tanh(gPh);
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build3In2OutArray(Op3In2Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable xPh = sd.placeHolder("xPh", DataType.DOUBLE, -1);
        SDVariable yPh = sd.placeHolder("yPh", DataType.DOUBLE, -1);
        SDVariable zPh = sd.placeHolder("zPh", DataType.DOUBLE, -1);
        SDVariable x = sd.math().tanh(xPh);
        SDVariable y = sd.math().tanh(yPh);
        SDVariable z = sd.math().tanh(zPh);
        List<SDVariable> outs = opFn.apply(sd, x, y, z);
        SDVariable w1 = sd.var("w1", Nd4j.create(W));
        SDVariable w2 = sd.var("w2", Nd4j.create(ALPHA_TENSOR));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildReverseBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(G));
        SDVariable out = new ReverseBp(sd, x, g, 0L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStandardizeBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(G));
        SDVariable out = new StandardizeBp(sd, x, g, 0L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCReluBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3, 0.9, -0.5, 0.2}));
        SDVariable out = new CReluBp(sd, x, g).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMeanSquareBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(new double[]{0.6}));
        SDVariable out = new MeanSquareBp(sd, x, g, true).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGetRowsBp() {
        SameDiff sd = SameDiff.create();
        SDVariable gradOutput = sd.var("gradOutput", Nd4j.create(new double[][]{{0.4, -0.6}, {0.8, -0.3}}));
        SDVariable indices = sd.constant("indices", Nd4j.createFromArray(1L, 0L));
        SDVariable out = new GetRowsBp(sd, gradOutput, indices, 3L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{0.3, 0.9}, {-0.5, 0.2}, {0.5, 0.7}}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPadInputBp() {
        SameDiff sd = SameDiff.create();
        SDVariable gradPadded = sd.var("gradPadded", Nd4j.create(
                new double[][][]{{{0.4, -0.6}, {0.8, -0.3}}, {{0.5, 0.7}, {-0.4, 0.6}}}));
        SDVariable indices = sd.constant("indices", Nd4j.createFromArray(0L, 2L, 3L));
        SDVariable out = new PadInputBp(sd, gradPadded, indices).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{0.3, 0.9}, {-0.5, 0.2}, {0.1, -0.2}}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRoPEBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X).reshape(1, 1, 1, 4));
        SDVariable g = sd.var("g", Nd4j.create(G).reshape(1, 1, 1, 4));
        SDVariable out = new RoPEBp(sd, x, g, 0, 2, 0, 10000.0, 1.0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W).reshape(1, 1, 1, 4));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedRoPEBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X).reshape(1, 1, 1, 4));
        SDVariable g = sd.var("g", Nd4j.create(G).reshape(1, 1, 1, 4));
        SDVariable out = new FusedRoPEBp(sd, x, g, 0, 2, 10000.0, 1.0, 0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W).reshape(1, 1, 1, 4));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRoPEVariant(boolean fused, boolean backward, int mode, int dims) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X).reshape(1, 1, 1, 4));
        SDVariable out;
        if (backward) {
            SDVariable g = sd.var("g", Nd4j.create(G).reshape(1, 1, 1, 4));
            out = fused
                    ? new FusedRoPEBp(sd, x, g, mode, 2, 10000.0, 1.0, dims).outputVariable()
                    : new RoPEBp(sd, x, g, mode, 2, dims, 10000.0, 1.0).outputVariable();
        } else {
            out = fused
                    ? new FusedRoPE(sd, x, mode, 2, 10000.0, 1.0, dims).outputVariable()
                    : new RoPE(sd, x, mode, 2, dims, 10000.0, 1.0).outputVariable();
        }
        SDVariable w = sd.var("w", Nd4j.create(W).reshape(1, 1, 1, 4));
        out.mul(w).sum().markAsLoss();
        return sd;
    }

    private static SameDiff buildRmsNormBpWithGammaRank2() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable dy = sd.var("dy", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        SDVariable gamma = sd.var("gamma", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        List<SDVariable> outs = new RmsNormBp(sd, x, dy, gamma, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLayerNormBpNoBias() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        List<SDVariable> outs = new LayerNormBp(sd, x, gain, gradient, false, 1L).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLayerNormBpWithBias() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable bias = sd.var("bias", Nd4j.create(new double[]{0.1, -0.2, 0.15}));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        List<SDVariable> outs = new LayerNormBp(sd, x, gain, bias, gradient, false, 1L).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[]{-0.3, 0.5, 0.2}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedLayerNormBpNoBias() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        List<SDVariable> outs = new FusedLayerNormBp(sd, x, gain, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedLayerNormBpWithBias() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        SDVariable bias = sd.var("bias", Nd4j.create(new double[]{0.1, -0.2, 0.15}));
        List<SDVariable> outs = new FusedLayerNormBp(sd, x, gain, gradOut, bias, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[]{-0.3, 0.5, 0.2}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRmsNormLinearBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gamma = sd.var("gamma", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable w = sd.var("W", Nd4j.create(new double[][]{{0.2, 0.4}, {-0.3, 0.5}, {0.6, -0.1}}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[][]{{0.5, 0.7}, {-0.4, 0.6}}));
        List<SDVariable> outs = new RmsNormLinearBp(sd, x, gamma, w, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedRmsNormSwiGLUBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable gamma = sd.var("gamma", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable wGate = sd.var("wGate", Nd4j.create(new double[][]{{0.2, 0.4}, {-0.3, 0.5}, {0.6, -0.1}}));
        SDVariable wUp = sd.var("wUp", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[][]{{0.5, 0.7}, {-0.4, 0.6}}));
        List<SDVariable> outs = new FusedRmsNormSwiGLUBp(sd, x, gamma, wGate, wUp, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable w4 = sd.var("w4", Nd4j.create(new double[][]{{-0.2, 0.3}, {0.5, -0.4}, {0.1, 0.6}}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum())
                .add(outs.get(2).mul(w3).sum()).add(outs.get(3).mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildReverseBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1));
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1));
        SDVariable out = new ReverseBp(sd, x, g, 0L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStandardizeBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1));
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1));
        SDVariable out = new StandardizeBp(sd, x, g, 0L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCReluBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1));
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1));
        SDVariable out = new CReluBp(sd, x, g).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMeanSquareBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1));
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1));
        SDVariable out = new MeanSquareBp(sd, x, g, true).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGetRowsBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable gradOutput = sd.math().tanh(sd.placeHolder("gradOutputPh", DataType.DOUBLE, -1)).reshape(2, 2);
        SDVariable indices = sd.constant("indices", Nd4j.createFromArray(1L, 0L));
        SDVariable out = new GetRowsBp(sd, gradOutput, indices, 3L).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{0.3, 0.9}, {-0.5, 0.2}, {0.5, 0.7}}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPadInputBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable gradPadded = sd.math().tanh(sd.placeHolder("gradPaddedPh", DataType.DOUBLE, -1)).reshape(2, 2, 2);
        SDVariable indices = sd.constant("indices", Nd4j.createFromArray(0L, 2L, 3L));
        SDVariable out = new PadInputBp(sd, gradPadded, indices).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{0.3, 0.9}, {-0.5, 0.2}, {0.1, -0.2}}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRoPEBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(1, 1, 1, 4);
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1)).reshape(1, 1, 1, 4);
        SDVariable out = new RoPEBp(sd, x, g, 0, 2, 0, 10000.0, 1.0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W).reshape(1, 1, 1, 4));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedRoPEBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(1, 1, 1, 4);
        SDVariable g = sd.math().tanh(sd.placeHolder("gPh", DataType.DOUBLE, -1)).reshape(1, 1, 1, 4);
        SDVariable out = new FusedRoPEBp(sd, x, g, 0, 2, 10000.0, 1.0, 0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(W).reshape(1, 1, 1, 4));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLayerNormBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(2, 3);
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable gradient = sd.math().tanh(sd.placeHolder("gradientPh", DataType.DOUBLE, -1)).reshape(2, 3);
        List<SDVariable> outs = new LayerNormBp(sd, x, gain, gradient, false, 1L).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedLayerNormBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(2, 3);
        SDVariable gain = sd.var("gain", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable gradOut = sd.math().tanh(sd.placeHolder("gradOutPh", DataType.DOUBLE, -1)).reshape(2, 3);
        List<SDVariable> outs = new FusedLayerNormBp(sd, x, gain, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRmsNormLinearBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(2, 3);
        SDVariable gamma = sd.var("gamma", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable w = sd.var("W", Nd4j.create(new double[][]{{0.2, 0.4}, {-0.3, 0.5}, {0.6, -0.1}}));
        SDVariable gradOut = sd.math().tanh(sd.placeHolder("gradOutPh", DataType.DOUBLE, -1)).reshape(2, 2);
        List<SDVariable> outs = new RmsNormLinearBp(sd, x, gamma, w, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedRmsNormSwiGLUBpArray() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.math().tanh(sd.placeHolder("xPh", DataType.DOUBLE, -1)).reshape(2, 3);
        SDVariable gamma = sd.var("gamma", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable wGate = sd.var("wGate", Nd4j.create(new double[][]{{0.2, 0.4}, {-0.3, 0.5}, {0.6, -0.1}}));
        SDVariable wUp = sd.var("wUp", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable gradOut = sd.math().tanh(sd.placeHolder("gradOutPh", DataType.DOUBLE, -1)).reshape(2, 2);
        List<SDVariable> outs = new FusedRmsNormSwiGLUBp(sd, x, gamma, wGate, wUp, gradOut, 1e-5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[][]{{0.1, -0.2}, {0.4, 0.3}, {-0.5, 0.6}}));
        SDVariable w4 = sd.var("w4", Nd4j.create(new double[][]{{-0.2, 0.3}, {0.5, -0.4}, {0.1, 0.6}}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum())
                .add(outs.get(2).mul(w3).sum()).add(outs.get(3).mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }
}
