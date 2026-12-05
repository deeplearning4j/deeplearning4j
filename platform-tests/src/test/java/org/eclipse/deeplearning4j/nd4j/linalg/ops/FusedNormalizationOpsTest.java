package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Correctness of the fused normalization ops against double-precision
 * references and central finite differences:
 * - fused_layer_norm and fused_layer_norm_bp
 * - rms_norm_bp
 * - fused_rms_norm_swiglu and fused_rms_norm_swiglu_bp
 * - fused_bias_dropout_residual, whose mask must be the dropout op's mask
 *
 * Every op is checked across mixed storage dtypes, C/F order, offset and
 * stepped views (whose parents are NaN-filled, so a kernel that ignores the
 * view geometry reads NaN), caller-provided view outputs, aliasing and empty
 * operands. The fused SwiGLU forward must also match the unfused
 * rms_norm_linear + silu_and_mul graph bit for bit.
 */
@Slf4j
public class FusedNormalizationOpsTest {

    private static final double EPS = 1e-5;
    private static final double FD_STEP = 1e-5;
    private static final double FD_ABSOLUTE = 1e-6;
    private static final double FD_RELATIVE = 1e-5;
    private static final String[] LAYOUTS = {"c", "f", "offsetView", "steppedView"};

    private static final long SWIGLU_INTERMEDIATE = 12;

    // {input, gain, bias}
    private static final DataType[][] LAYER_NORM_DTYPES = {
            {DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE},
            {DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
            {DataType.FLOAT, DataType.BFLOAT16, DataType.FLOAT},
            {DataType.HALF, DataType.FLOAT, DataType.HALF},
            {DataType.BFLOAT16, DataType.BFLOAT16, DataType.BFLOAT16},
            {DataType.FLOAT, DataType.DOUBLE, DataType.HALF}};

    // {input, gamma, wGate and wUp}
    private static final DataType[][] SWIGLU_DTYPES = {
            {DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE},
            {DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
            {DataType.FLOAT, DataType.BFLOAT16, DataType.HALF},
            {DataType.HALF, DataType.HALF, DataType.HALF},
            {DataType.BFLOAT16, DataType.FLOAT, DataType.BFLOAT16},
            {DataType.HALF, DataType.FLOAT, DataType.DOUBLE}};

    // ═══════════════════════════════════════════════════════════════════════
    //  fused_layer_norm
    // ═══════════════════════════════════════════════════════════════════════

    static Stream<Arguments> fusedLayerNormForwardCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{9}, {4, 9}, {2, 3, 9}};
        for (long[] shape : shapes) {
            for (DataType[] types : LAYER_NORM_DTYPES) {
                for (boolean withBias : new boolean[]{true, false}) {
                    for (String layout : LAYOUTS) {
                        String name = Arrays.toString(shape) + " x=" + types[0] + " gain=" + types[1]
                                + (withBias ? " bias=" + types[2] : " noBias") + " " + layout;
                        cases.add(Arguments.of(name, shape, types, withBias, layout));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("fusedLayerNormForwardCases")
    public void fusedLayerNormForwardMatchesReference(String name, long[] shape, DataType[] types, boolean withBias,
                                                      String layout) {
        long rowLen = shape[shape.length - 1];
        // Shifted so every row has a nonzero mean.
        INDArray x = values(1, types[0], -1.0, 1.6, shape);
        INDArray gain = values(2, types[1], 0.5, 1.5, rowLen);
        INDArray bias = withBias ? values(3, types[2], -0.5, 0.5, rowLen) : null;

        INDArray output = unwritten(types[0], layout, shape);
        Nd4j.exec(new FusedLayerNorm(layout(x, types[0], layout), layout(gain, types[1], layout),
                bias == null ? null : layout(bias, types[2], layout), output, EPS));

        assertEquals(types[0], output.dataType());
        double[] expected = layerNormReference(doubles(x), (int) rowLen, doubles(gain),
                bias == null ? null : doubles(bias), EPS);
        double tolerance = tolerance(types[0]);
        assertClose(name, expected, doubles(output), tolerance, tolerance);

        // The row math reads logical coordinates, so the layout must not change a single bit.
        INDArray contiguous = Nd4j.exec(new FusedLayerNorm(layout(x, types[0], "c"), layout(gain, types[1], "c"),
                bias == null ? null : layout(bias, types[2], "c"), null, EPS))[0];
        assertArrayEquals(doubles(contiguous), doubles(output), name + ": the layout changed the result bits");
    }

    @Test
    public void fusedLayerNormForwardInPlace() {
        INDArray x = values(4, DataType.FLOAT, -1.0, 1.6, 3, 7);
        INDArray gain = values(5, DataType.FLOAT, 0.5, 1.5, 7).castTo(DataType.FLOAT);
        INDArray bias = values(6, DataType.FLOAT, -0.5, 0.5, 7).castTo(DataType.FLOAT);
        INDArray expected = Nd4j.exec(new FusedLayerNorm(x.castTo(DataType.FLOAT), gain, bias, null, EPS))[0];
        for (String layout : new String[]{"c", "steppedView"}) {
            INDArray inPlace = layout(x, DataType.FLOAT, layout);
            Nd4j.exec(new FusedLayerNorm(inPlace, gain, bias, inPlace, EPS));
            assertArrayEquals(doubles(expected), doubles(inPlace), layout + ": in-place result differs");
        }
    }

    static Stream<Arguments> fusedLayerNormBackwardCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{9}, {4, 9}, {2, 3, 9}};
        for (long[] shape : shapes) {
            for (boolean withBias : new boolean[]{true, false}) {
                for (String layout : LAYOUTS) {
                    String name = Arrays.toString(shape) + (withBias ? " bias " : " noBias ") + layout;
                    cases.add(Arguments.of(name, shape, withBias, layout));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("fusedLayerNormBackwardCases")
    public void fusedLayerNormBackwardMatchesFiniteDifferences(String name, long[] shape, boolean withBias,
                                                               String layout) {
        long rowLen = shape[shape.length - 1];
        double[][] operands = {
                doubles(values(11, DataType.DOUBLE, -1.0, 1.6, shape)),
                doubles(values(12, DataType.DOUBLE, 0.5, 1.5, rowLen)),
                withBias ? doubles(values(13, DataType.DOUBLE, -0.5, 0.5, rowLen)) : null};
        long[][] shapes = {shape, {rowLen}, {rowLen}};
        double[] weights = doubles(values(14, DataType.DOUBLE, -1.0, 1.0, shape));
        ForwardFn forward = ops -> Nd4j.exec(new FusedLayerNorm(ops[0], ops[1], ops[2], null, EPS))[0];

        INDArray[] laid = laidOut(operands, shapes, layout);
        INDArray gradInput = unwritten(DataType.DOUBLE, layout, shape);
        INDArray gradGain = unwritten(DataType.DOUBLE, layout, rowLen);
        INDArray gradBias = withBias ? unwritten(DataType.DOUBLE, layout, rowLen) : null;
        Nd4j.exec(new FusedLayerNormBp(laid[0], laid[1], layout(asArray(weights, shape), DataType.DOUBLE, layout),
                laid[2], gradInput, gradGain, gradBias, EPS));

        assertGradient(name + " input", forward, operands, shapes, 0, weights, gradInput);
        assertGradient(name + " gain", forward, operands, shapes, 1, weights, gradGain);
        if (withBias) {
            assertGradient(name + " bias", forward, operands, shapes, 2, weights, gradBias);
        }
    }

    @Test
    public void fusedLayerNormBackwardMixedDtypes() {
        long[] shape = {3, 2, 8};
        INDArray x = values(21, DataType.FLOAT, -1.0, 1.6, shape);
        INDArray gain = values(22, DataType.BFLOAT16, 0.5, 1.5, 8);
        INDArray bias = values(23, DataType.FLOAT, -0.5, 0.5, 8);
        INDArray gradOut = values(24, DataType.FLOAT, -1.0, 1.0, shape);

        INDArray gradInput = Nd4j.create(DataType.FLOAT, shape);
        INDArray gradGain = Nd4j.create(DataType.BFLOAT16, 8);
        INDArray gradBias = Nd4j.create(DataType.FLOAT, 8);
        Nd4j.exec(new FusedLayerNormBp(x.castTo(DataType.FLOAT), gain.castTo(DataType.BFLOAT16),
                gradOut.castTo(DataType.FLOAT), bias.castTo(DataType.FLOAT), gradInput, gradGain, gradBias, EPS));

        // The same (already rounded) values in DOUBLE are the reference.
        INDArray refInput = Nd4j.create(DataType.DOUBLE, shape);
        INDArray refGain = Nd4j.create(DataType.DOUBLE, 8);
        INDArray refBias = Nd4j.create(DataType.DOUBLE, 8);
        Nd4j.exec(new FusedLayerNormBp(x, gain, gradOut, bias, refInput, refGain, refBias, EPS));

        assertEquals(DataType.FLOAT, gradInput.dataType());
        assertEquals(DataType.BFLOAT16, gradGain.dataType());
        assertEquals(DataType.FLOAT, gradBias.dataType());
        assertClose("gradInput", doubles(refInput), doubles(gradInput), 1e-4, 1e-4);
        assertClose("gradGain", doubles(refGain), doubles(gradGain),
                tolerance(DataType.BFLOAT16), tolerance(DataType.BFLOAT16));
        assertClose("gradBias", doubles(refBias), doubles(gradBias), 1e-4, 1e-4);
    }

    @Test
    public void fusedLayerNormBackwardGradientMayAliasItsInputs() {
        long[] shape = {4, 9};
        INDArray x = values(31, DataType.DOUBLE, -1.0, 1.6, shape);
        INDArray gain = values(32, DataType.DOUBLE, 0.5, 1.5, 9);
        INDArray bias = values(33, DataType.DOUBLE, -0.5, 0.5, 9);
        INDArray gradOut = values(34, DataType.DOUBLE, -1.0, 1.0, shape);

        INDArray expected = Nd4j.create(DataType.DOUBLE, shape);
        INDArray expectedGain = Nd4j.create(DataType.DOUBLE, 9);
        INDArray expectedBias = Nd4j.create(DataType.DOUBLE, 9);
        Nd4j.exec(new FusedLayerNormBp(x, gain, gradOut, bias, expected, expectedGain, expectedBias, EPS));

        INDArray aliasGradOut = gradOut.dup();
        INDArray gainGrad = Nd4j.create(DataType.DOUBLE, 9);
        INDArray biasGrad = Nd4j.create(DataType.DOUBLE, 9);
        Nd4j.exec(new FusedLayerNormBp(x, gain, aliasGradOut, bias, aliasGradOut, gainGrad, biasGrad, EPS));
        assertArrayEquals(doubles(expected), doubles(aliasGradOut), "gradInput aliasing gradOut");
        assertArrayEquals(doubles(expectedGain), doubles(gainGrad), "gradGain with gradInput aliasing gradOut");
        assertArrayEquals(doubles(expectedBias), doubles(biasGrad), "gradBias with gradInput aliasing gradOut");

        INDArray aliasInput = x.dup();
        Nd4j.exec(new FusedLayerNormBp(aliasInput, gain, gradOut, bias, aliasInput, gainGrad, biasGrad, EPS));
        assertArrayEquals(doubles(expected), doubles(aliasInput), "gradInput aliasing input");
        assertArrayEquals(doubles(expectedGain), doubles(gainGrad), "gradGain with gradInput aliasing input");
        assertArrayEquals(doubles(expectedBias), doubles(biasGrad), "gradBias with gradInput aliasing input");
    }

    @Test
    public void fusedLayerNormEmptyInput() {
        INDArray x = Nd4j.create(DataType.FLOAT, 0, 5);
        INDArray gain = Nd4j.ones(DataType.FLOAT, 5);
        INDArray bias = Nd4j.ones(DataType.FLOAT, 5);

        INDArray output = Nd4j.exec(new FusedLayerNorm(x, gain, bias, null, EPS))[0];
        assertTrue(output.isEmpty());
        assertArrayEquals(new long[]{0, 5}, output.shape());

        INDArray gradInput = Nd4j.create(DataType.FLOAT, 0, 5);
        INDArray gradGain = Nd4j.ones(DataType.FLOAT, 5);
        INDArray gradBias = Nd4j.ones(DataType.FLOAT, 5);
        Nd4j.exec(new FusedLayerNormBp(x, gain, Nd4j.create(DataType.FLOAT, 0, 5), bias, gradInput, gradGain,
                gradBias, EPS));
        assertEquals(Nd4j.zeros(DataType.FLOAT, 5), gradGain, "no row contributes to the gain gradient");
        assertEquals(Nd4j.zeros(DataType.FLOAT, 5), gradBias, "no row contributes to the bias gradient");
    }

    @Test
    public void fusedLayerNormSameDiffGradientsMatchBackwardOp() {
        long[] shape = {2, 3, 8};
        INDArray x = values(35, DataType.FLOAT, -1.0, 1.6, shape).castTo(DataType.FLOAT);
        INDArray gain = values(36, DataType.BFLOAT16, 0.5, 1.5, 8).castTo(DataType.BFLOAT16);
        INDArray bias = values(37, DataType.FLOAT, -0.5, 0.5, 8).castTo(DataType.FLOAT);
        INDArray lossWeights = values(38, DataType.FLOAT, -1.0, 1.0, shape).castTo(DataType.FLOAT);

        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.var("x", x.dup());
        SDVariable gainVar = sd.var("gain", gain.dup());
        SDVariable biasVar = sd.var("bias", bias.dup());
        SDVariable out = new FusedLayerNorm(sd, xVar, gainVar, biasVar, EPS).outputVariable();
        SDVariable loss = out.mul(sd.constant("lossWeights", lossWeights.dup())).sum();
        sd.setLossVariables(loss.name());
        Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "gain", "bias");

        INDArray gradInput = Nd4j.create(DataType.FLOAT, shape);
        INDArray gradGain = Nd4j.create(DataType.BFLOAT16, 8);
        INDArray gradBias = Nd4j.create(DataType.FLOAT, 8);
        Nd4j.exec(new FusedLayerNormBp(x, gain, lossWeights, bias, gradInput, gradGain, gradBias, EPS));

        assertSameDiffGradient("x", gradInput, grads.get("x"));
        assertSameDiffGradient("gain", gradGain, grads.get("gain"));
        assertSameDiffGradient("bias", gradBias, grads.get("bias"));
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  rms_norm_bp
    // ═══════════════════════════════════════════════════════════════════════

    static Stream<Arguments> rmsNormBackwardCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{7}, {3, 5}, {2, 3, 5}};
        for (long[] shape : shapes) {
            for (boolean withGamma : new boolean[]{true, false}) {
                for (String layout : LAYOUTS) {
                    String name = Arrays.toString(shape) + (withGamma ? " gamma " : " noGamma ") + layout;
                    cases.add(Arguments.of(name, shape, withGamma, layout));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rmsNormBackwardCases")
    public void rmsNormBackwardMatchesFiniteDifferences(String name, long[] shape, boolean withGamma, String layout) {
        long rowLen = shape[shape.length - 1];
        double[][] operands = {
                doubles(values(41, DataType.DOUBLE, -1.0, 1.0, shape)),
                withGamma ? doubles(values(42, DataType.DOUBLE, 0.5, 1.5, rowLen)) : null};
        long[][] shapes = {shape, {rowLen}};
        double[] weights = doubles(values(43, DataType.DOUBLE, -1.0, 1.0, shape));
        ForwardFn forward = ops -> Nd4j.exec(new RmsNorm(ops[0], ops[1], null, EPS))[0];

        INDArray[] laid = laidOut(operands, shapes, layout);
        INDArray gradIn = unwritten(DataType.DOUBLE, layout, shape);
        INDArray gradGamma = withGamma ? unwritten(DataType.DOUBLE, layout, rowLen) : null;
        Nd4j.exec(new RmsNormBp(laid[0], layout(asArray(weights, shape), DataType.DOUBLE, layout), laid[1], gradIn,
                gradGamma, EPS));

        assertGradient(name + " input", forward, operands, shapes, 0, weights, gradIn);
        if (withGamma) {
            assertGradient(name + " gamma", forward, operands, shapes, 1, weights, gradGamma);
        }
    }

    @Test
    public void rmsNormBackwardMixedDtypes() {
        // {input and gradOut, gamma}
        DataType[][] mixes = {
                {DataType.FLOAT, DataType.DOUBLE},
                {DataType.HALF, DataType.BFLOAT16},
                {DataType.BFLOAT16, DataType.FLOAT},
                {DataType.DOUBLE, DataType.HALF}};
        long[] shape = {2, 3, 6};
        for (DataType[] mix : mixes) {
            String label = "input=" + mix[0] + " gamma=" + mix[1];
            INDArray x = values(51, mix[0], -1.0, 1.0, shape);
            INDArray gamma = values(52, mix[1], 0.5, 1.5, 6);
            INDArray gradOut = values(53, mix[0], -1.0, 1.0, shape);

            INDArray gradIn = Nd4j.create(mix[0], shape);
            INDArray gradGamma = Nd4j.create(mix[1], 6);
            Nd4j.exec(new RmsNormBp(x.castTo(mix[0]), gradOut.castTo(mix[0]), gamma.castTo(mix[1]), gradIn, gradGamma,
                    EPS));

            INDArray refIn = Nd4j.create(DataType.DOUBLE, shape);
            INDArray refGamma = Nd4j.create(DataType.DOUBLE, 6);
            Nd4j.exec(new RmsNormBp(x, gradOut, gamma, refIn, refGamma, EPS));

            // The arithmetic runs in FLOAT (DOUBLE with a DOUBLE operand); only the stores round.
            assertClose(label + " gradIn", doubles(refIn), doubles(gradIn), tolerance(mix[0]), tolerance(mix[0]));
            assertClose(label + " gradGamma", doubles(refGamma), doubles(gradGamma), tolerance(mix[1]),
                    tolerance(mix[1]));
        }
    }

    @Test
    public void rmsNormBackwardGradientsMayAliasInputs() {
        long[] shape = {3, 8};
        INDArray x = values(61, DataType.DOUBLE, -1.0, 1.0, shape);
        INDArray gamma = values(62, DataType.DOUBLE, 0.5, 1.5, 8);
        INDArray gradOut = values(63, DataType.DOUBLE, -1.0, 1.0, shape);

        INDArray expectedIn = Nd4j.create(DataType.DOUBLE, shape);
        INDArray expectedGamma = Nd4j.create(DataType.DOUBLE, 8);
        Nd4j.exec(new RmsNormBp(x, gradOut, gamma, expectedIn, expectedGamma, EPS));

        INDArray aliasInput = x.dup();
        INDArray aliasGamma = gamma.dup();
        Nd4j.exec(new RmsNormBp(aliasInput, gradOut, aliasGamma, aliasInput, aliasGamma, EPS));
        assertArrayEquals(doubles(expectedIn), doubles(aliasInput), "gradIn aliasing input");
        assertArrayEquals(doubles(expectedGamma), doubles(aliasGamma), "gradGamma aliasing gamma");
    }

    @Test
    public void rmsNormBackwardEmptyInputZeroesGammaGradient() {
        INDArray gradIn = Nd4j.create(DataType.FLOAT, 0, 5);
        INDArray gradGamma = Nd4j.ones(DataType.FLOAT, 5);
        Nd4j.exec(new RmsNormBp(Nd4j.create(DataType.FLOAT, 0, 5), Nd4j.create(DataType.FLOAT, 0, 5),
                Nd4j.ones(DataType.FLOAT, 5), gradIn, gradGamma, EPS));
        assertEquals(Nd4j.zeros(DataType.FLOAT, 5), gradGamma, "no row contributes to the gamma gradient");
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  fused_rms_norm_swiglu
    // ═══════════════════════════════════════════════════════════════════════

    static Stream<Arguments> fusedSwiGLUForwardCases() {
        List<Arguments> cases = new ArrayList<>();
        // [1, H] is the single-row decode shape (the CUDA fused rms_norm_linear kernel).
        long[][] shapes = {{1, 16}, {3, 16}, {2, 3, 16}, {2, 2, 3, 16}};
        for (long[] shape : shapes) {
            for (DataType[] types : SWIGLU_DTYPES) {
                for (String layout : LAYOUTS) {
                    for (String weightLayout : new String[]{"c", "f", "steppedView"}) {
                        String name = Arrays.toString(shape) + " x=" + types[0] + " gamma=" + types[1] + " w="
                                + types[2] + " " + layout + " weights=" + weightLayout;
                        cases.add(Arguments.of(name, shape, types, layout, weightLayout));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("fusedSwiGLUForwardCases")
    public void fusedSwiGLUForwardMatchesReference(String name, long[] shape, DataType[] types, String layout,
                                                   String weightLayout) {
        long hidden = shape[shape.length - 1];
        long[] outShape = projectedShape(shape, SWIGLU_INTERMEDIATE);
        INDArray x = values(71, types[0], -1.0, 1.0, shape);
        INDArray gamma = values(72, types[1], 0.5, 1.5, hidden);
        INDArray wGate = values(73, types[2], -0.5, 0.5, hidden, SWIGLU_INTERMEDIATE);
        INDArray wUp = values(74, types[2], -0.5, 0.5, hidden, SWIGLU_INTERMEDIATE);

        INDArray output = unwritten(types[0], layout, outShape);
        Nd4j.exec(new FusedRmsNormSwiGLU(layout(x, types[0], layout), layout(gamma, types[1], weightLayout),
                layout(wGate, types[2], weightLayout), layout(wUp, types[2], weightLayout), output, EPS));

        assertEquals(types[0], output.dataType());
        double[] expected = swigluReference(doubles(x), (int) hidden, doubles(gamma), doubles(wGate), doubles(wUp),
                (int) SWIGLU_INTERMEDIATE, EPS);
        // The projections round to the input dtype before the activation, as the unfused graph does.
        double tolerance = 2 * tolerance(types[0]);
        assertClose(name, expected, doubles(output), tolerance, tolerance);

        if (layout.equals("c") && weightLayout.equals("c")) {
            // fused_rms_norm_swiglu is rms_norm_linear twice followed by silu_and_mul.
            INDArray xs = x.castTo(types[0]);
            INDArray g = gamma.castTo(types[1]);
            INDArray gate = Nd4j.exec(new RmsNormLinear(xs, g, wGate.castTo(types[2]), null, EPS))[0];
            INDArray up = Nd4j.exec(new RmsNormLinear(xs, g, wUp.castTo(types[2]), null, EPS))[0];
            INDArray unfused = Nd4j.exec(new SiluAndMul(gate, up))[0];
            assertArrayEquals(outShape, unfused.shape());
            assertArrayEquals(doubles(unfused), doubles(output), name + ": fused and unfused graphs differ");
        }
    }

    static Stream<Arguments> fusedSwiGLUBackwardCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{3, 6}, {2, 3, 6}, {2, 1, 3, 6}};
        for (long[] shape : shapes) {
            for (int i = 0; i < LAYOUTS.length; i++) {
                String layout = LAYOUTS[i];
                String weightLayout = LAYOUTS[(i + 2) % LAYOUTS.length];
                String name = Arrays.toString(shape) + " " + layout + " weights=" + weightLayout;
                cases.add(Arguments.of(name, shape, layout, weightLayout));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("fusedSwiGLUBackwardCases")
    public void fusedSwiGLUBackwardMatchesFiniteDifferences(String name, long[] shape, String layout,
                                                            String weightLayout) {
        long hidden = shape[shape.length - 1];
        long intermediate = 5;
        long[] outShape = projectedShape(shape, intermediate);
        double[][] operands = {
                doubles(values(81, DataType.DOUBLE, -1.0, 1.0, shape)),
                doubles(values(82, DataType.DOUBLE, 0.5, 1.5, hidden)),
                doubles(values(83, DataType.DOUBLE, -0.8, 0.8, hidden, intermediate)),
                doubles(values(84, DataType.DOUBLE, -0.8, 0.8, hidden, intermediate))};
        long[][] shapes = {shape, {hidden}, {hidden, intermediate}, {hidden, intermediate}};
        double[] weights = doubles(values(85, DataType.DOUBLE, -1.0, 1.0, outShape));
        ForwardFn forward = ops -> Nd4j.exec(new FusedRmsNormSwiGLU(ops[0], ops[1], ops[2], ops[3], null, EPS))[0];

        INDArray x = layout(asArray(operands[0], shapes[0]), DataType.DOUBLE, layout);
        INDArray gamma = layout(asArray(operands[1], shapes[1]), DataType.DOUBLE, weightLayout);
        INDArray wGate = layout(asArray(operands[2], shapes[2]), DataType.DOUBLE, weightLayout);
        INDArray wUp = layout(asArray(operands[3], shapes[3]), DataType.DOUBLE, weightLayout);
        INDArray gradInput = unwritten(DataType.DOUBLE, layout, shape);
        INDArray gradGamma = unwritten(DataType.DOUBLE, weightLayout, hidden);
        INDArray gradWGate = unwritten(DataType.DOUBLE, weightLayout, hidden, intermediate);
        INDArray gradWUp = unwritten(DataType.DOUBLE, weightLayout, hidden, intermediate);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp,
                layout(asArray(weights, outShape), DataType.DOUBLE, layout),
                gradInput, gradGamma, gradWGate, gradWUp, EPS));

        assertGradient(name + " input", forward, operands, shapes, 0, weights, gradInput);
        assertGradient(name + " gamma", forward, operands, shapes, 1, weights, gradGamma);
        assertGradient(name + " wGate", forward, operands, shapes, 2, weights, gradWGate);
        assertGradient(name + " wUp", forward, operands, shapes, 3, weights, gradWUp);
    }

    @Test
    public void fusedSwiGLUBackwardMixedDtypes() {
        long[] shape = {2, 3, 8};
        long[] outShape = projectedShape(shape, 6);
        INDArray x = values(91, DataType.FLOAT, -1.0, 1.0, shape);
        INDArray gamma = values(92, DataType.BFLOAT16, 0.5, 1.5, 8);
        INDArray wGate = values(93, DataType.HALF, -0.5, 0.5, 8, 6);
        INDArray wUp = values(94, DataType.HALF, -0.5, 0.5, 8, 6);
        INDArray gradOut = values(95, DataType.FLOAT, -1.0, 1.0, outShape);

        INDArray gradInput = Nd4j.create(DataType.FLOAT, shape);
        INDArray gradGamma = Nd4j.create(DataType.BFLOAT16, 8);
        INDArray gradWGate = Nd4j.create(DataType.HALF, 8, 6);
        INDArray gradWUp = Nd4j.create(DataType.HALF, 8, 6);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x.castTo(DataType.FLOAT), gamma.castTo(DataType.BFLOAT16),
                wGate.castTo(DataType.HALF), wUp.castTo(DataType.HALF), gradOut.castTo(DataType.FLOAT),
                gradInput, gradGamma, gradWGate, gradWUp, EPS));

        INDArray refInput = Nd4j.create(DataType.DOUBLE, shape);
        INDArray refGamma = Nd4j.create(DataType.DOUBLE, 8);
        INDArray refWGate = Nd4j.create(DataType.DOUBLE, 8, 6);
        INDArray refWUp = Nd4j.create(DataType.DOUBLE, 8, 6);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp, gradOut, refInput, refGamma, refWGate, refWUp, EPS));

        // Each gradient keeps its operand's dtype; the arithmetic runs in FLOAT.
        List<DataType> inferred = new FusedRmsNormSwiGLUBp().calculateOutputDataTypes(Arrays.asList(
                DataType.FLOAT, DataType.BFLOAT16, DataType.HALF, DataType.HALF, DataType.FLOAT));
        assertEquals(Arrays.asList(DataType.FLOAT, DataType.BFLOAT16, DataType.HALF, DataType.HALF), inferred);
        assertClose("gradInput", doubles(refInput), doubles(gradInput), 1e-4, 1e-4);
        assertClose("gradGamma", doubles(refGamma), doubles(gradGamma),
                tolerance(DataType.BFLOAT16), tolerance(DataType.BFLOAT16));
        assertClose("gradWGate", doubles(refWGate), doubles(gradWGate),
                tolerance(DataType.HALF), tolerance(DataType.HALF));
        assertClose("gradWUp", doubles(refWUp), doubles(gradWUp), tolerance(DataType.HALF), tolerance(DataType.HALF));
    }

    @Test
    public void fusedSwiGLUBackwardGradientsMayAliasOperands() {
        long[] shape = {3, 8};
        INDArray x = values(101, DataType.DOUBLE, -1.0, 1.0, shape);
        INDArray gamma = values(102, DataType.DOUBLE, 0.5, 1.5, 8);
        INDArray wGate = values(103, DataType.DOUBLE, -0.5, 0.5, 8, 6);
        INDArray wUp = values(104, DataType.DOUBLE, -0.5, 0.5, 8, 6);
        INDArray gradOut = values(105, DataType.DOUBLE, -1.0, 1.0, 3, 6);

        INDArray[] expected = {Nd4j.create(DataType.DOUBLE, shape), Nd4j.create(DataType.DOUBLE, 8),
                Nd4j.create(DataType.DOUBLE, 8, 6), Nd4j.create(DataType.DOUBLE, 8, 6)};
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp, gradOut,
                expected[0], expected[1], expected[2], expected[3], EPS));

        INDArray[] aliases = {x.dup(), gamma.dup(), wGate.dup(), wUp.dup()};
        Nd4j.exec(new FusedRmsNormSwiGLUBp(aliases[0], aliases[1], aliases[2], aliases[3], gradOut,
                aliases[0], aliases[1], aliases[2], aliases[3], EPS));
        String[] names = {"gradInput", "gradGamma", "gradWGate", "gradWUp"};
        for (int i = 0; i < names.length; i++) {
            assertArrayEquals(doubles(expected[i]), doubles(aliases[i]), names[i] + " aliasing its operand");
        }
    }

    @Test
    public void fusedSwiGLUEmptyRows() {
        INDArray x = Nd4j.create(DataType.FLOAT, 0, 8);
        INDArray gamma = Nd4j.ones(DataType.FLOAT, 8);
        INDArray wGate = values(111, DataType.FLOAT, -0.5, 0.5, 8, 6).castTo(DataType.FLOAT);
        INDArray wUp = values(112, DataType.FLOAT, -0.5, 0.5, 8, 6).castTo(DataType.FLOAT);

        INDArray output = Nd4j.exec(new FusedRmsNormSwiGLU(x, gamma, wGate, wUp, null, EPS))[0];
        assertTrue(output.isEmpty());
        assertEquals(DataType.FLOAT, output.dataType());
        assertArrayEquals(new long[]{0, 6}, output.shape());

        INDArray gradInput = Nd4j.create(DataType.FLOAT, 0, 8);
        INDArray gradGamma = Nd4j.ones(DataType.FLOAT, 8);
        INDArray gradWGate = Nd4j.ones(DataType.FLOAT, 8, 6);
        INDArray gradWUp = Nd4j.ones(DataType.FLOAT, 8, 6);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp, Nd4j.create(DataType.FLOAT, 0, 6),
                gradInput, gradGamma, gradWGate, gradWUp, EPS));
        assertEquals(Nd4j.zeros(DataType.FLOAT, 8), gradGamma, "no row contributes to the gamma gradient");
        assertEquals(Nd4j.zeros(DataType.FLOAT, 8, 6), gradWGate, "no row contributes to the wGate gradient");
        assertEquals(Nd4j.zeros(DataType.FLOAT, 8, 6), gradWUp, "no row contributes to the wUp gradient");
    }

    @Test
    public void fusedSwiGLUZeroHiddenWidthProjectsToZero() {
        // Each projection contracts over zero features, so the output is a full array of zeros.
        INDArray output = Nd4j.exec(new FusedRmsNormSwiGLU(Nd4j.create(DataType.FLOAT, 3, 0),
                Nd4j.create(DataType.FLOAT, 0), Nd4j.create(DataType.FLOAT, 0, 6), Nd4j.create(DataType.FLOAT, 0, 6),
                null, EPS))[0];
        assertFalse(output.isEmpty());
        assertArrayEquals(new long[]{3, 6}, output.shape());
        assertEquals(Nd4j.zeros(DataType.FLOAT, 3, 6), output);
    }

    @Test
    public void fusedSwiGLUZeroIntermediateWidthHasZeroGradients() {
        INDArray x = values(121, DataType.FLOAT, -1.0, 1.0, 3, 8).castTo(DataType.FLOAT);
        INDArray gamma = values(122, DataType.FLOAT, 0.5, 1.5, 8).castTo(DataType.FLOAT);
        INDArray wGate = Nd4j.create(DataType.FLOAT, 8, 0);
        INDArray wUp = Nd4j.create(DataType.FLOAT, 8, 0);

        INDArray output = Nd4j.exec(new FusedRmsNormSwiGLU(x, gamma, wGate, wUp, null, EPS))[0];
        assertTrue(output.isEmpty());
        assertArrayEquals(new long[]{3, 0}, output.shape());

        // The (empty) output does not depend on the input or gamma.
        INDArray gradInput = Nd4j.valueArrayOf(new long[]{3, 8}, Double.NaN, DataType.FLOAT);
        INDArray gradGamma = Nd4j.valueArrayOf(new long[]{8}, Double.NaN, DataType.FLOAT);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp, Nd4j.create(DataType.FLOAT, 3, 0), gradInput,
                gradGamma, Nd4j.create(DataType.FLOAT, 8, 0), Nd4j.create(DataType.FLOAT, 8, 0), EPS));
        assertEquals(Nd4j.zeros(DataType.FLOAT, 3, 8), gradInput);
        assertEquals(Nd4j.zeros(DataType.FLOAT, 8), gradGamma);
    }

    @Test
    public void fusedSwiGLUSameDiffGradientsMatchBackwardOp() {
        long[] shape = {2, 3, 8};
        long[] outShape = projectedShape(shape, 6);
        INDArray x = values(131, DataType.FLOAT, -1.0, 1.0, shape).castTo(DataType.FLOAT);
        INDArray gamma = values(132, DataType.BFLOAT16, 0.5, 1.5, 8).castTo(DataType.BFLOAT16);
        INDArray wGate = values(133, DataType.HALF, -0.5, 0.5, 8, 6).castTo(DataType.HALF);
        INDArray wUp = values(134, DataType.HALF, -0.5, 0.5, 8, 6).castTo(DataType.HALF);
        INDArray lossWeights = values(135, DataType.FLOAT, -1.0, 1.0, outShape).castTo(DataType.FLOAT);

        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.var("x", x.dup());
        SDVariable gammaVar = sd.var("gamma", gamma.dup());
        SDVariable wGateVar = sd.var("wGate", wGate.dup());
        SDVariable wUpVar = sd.var("wUp", wUp.dup());
        SDVariable out = new FusedRmsNormSwiGLU(sd, xVar, gammaVar, wGateVar, wUpVar, EPS).outputVariable();
        SDVariable loss = out.mul(sd.constant("lossWeights", lossWeights.dup())).sum();
        sd.setLossVariables(loss.name());
        Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x", "gamma", "wGate", "wUp");

        INDArray gradInput = Nd4j.create(DataType.FLOAT, shape);
        INDArray gradGamma = Nd4j.create(DataType.BFLOAT16, 8);
        INDArray gradWGate = Nd4j.create(DataType.HALF, 8, 6);
        INDArray gradWUp = Nd4j.create(DataType.HALF, 8, 6);
        Nd4j.exec(new FusedRmsNormSwiGLUBp(x, gamma, wGate, wUp, lossWeights, gradInput, gradGamma, gradWGate,
                gradWUp, EPS));

        assertSameDiffGradient("x", gradInput, grads.get("x"));
        assertSameDiffGradient("gamma", gradGamma, grads.get("gamma"));
        assertSameDiffGradient("wGate", gradWGate, grads.get("wGate"));
        assertSameDiffGradient("wUp", gradWUp, grads.get("wUp"));
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  fused_bias_dropout_residual
    // ═══════════════════════════════════════════════════════════════════════

    private static final DataType[] BIAS_DROPOUT_DTYPES = {
            DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    static Stream<Arguments> biasDropoutResidualCases() {
        List<Arguments> cases = new ArrayList<>();
        long[][] shapes = {{8}, {4, 8}, {2, 3, 8}};
        // {dropout probability, training}: the first two apply no dropout.
        double[][] modes = {{0.0, 1}, {0.3, 0}, {0.5, 1}, {0.25, 1}};
        for (long[] shape : shapes) {
            for (DataType dtype : BIAS_DROPOUT_DTYPES) {
                for (double[] mode : modes) {
                    for (String layout : LAYOUTS) {
                        boolean training = mode[1] != 0;
                        String name = Arrays.toString(shape) + " " + dtype + " p=" + mode[0]
                                + (training ? " training " : " inference ") + layout;
                        cases.add(Arguments.of(name, shape, dtype, mode[0], training, layout));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("biasDropoutResidualCases")
    public void fusedBiasDropoutResidualMatchesReference(String name, long[] shape, DataType dtype, double p,
                                                         boolean training, String layout) {
        long features = shape[shape.length - 1];
        long seed = 1234;
        // input + bias lies in [1.5, 3) and the residual in [-0.5, 0.5): a kept element never equals its residual.
        INDArray x = values(161, dtype, 1.0, 2.0, shape);
        INDArray bias = values(162, dtype, 0.5, 1.0, features);
        INDArray residual = values(163, dtype, -0.5, 0.5, shape);
        boolean dropout = training && p > 0;
        boolean[] keep = dropout ? dropoutMask(shape, seed, p) : null;

        INDArray output = unwritten(dtype, layout, shape);
        Nd4j.exec(new FusedBiasDropoutResidual(layout(x, dtype, layout), layout(bias, dtype, layout),
                layout(residual, dtype, layout), output, p, seed, training));

        assertEquals(dtype, output.dataType());
        double[] expected = biasDropoutResidualReference(doubles(x), doubles(bias), doubles(residual), keep, 1.0 - p,
                dtype);
        double[] actual = doubles(output);
        if (!dropout || p == 0.5) {
            // Without dropout or with the power-of-two scale 2, every step is exact or rounds once,
            // so no evaluation order or multiply-add contraction can change a bit.
            assertArrayEquals(expected, actual, name);
        } else {
            double tolerance = tolerance(dtype);
            assertClose(name, expected, actual, tolerance, tolerance);
        }

        // The mask is drawn by logical index, so the layout must not change a single bit.
        INDArray contiguous = Nd4j.exec(new FusedBiasDropoutResidual(layout(x, dtype, "c"), layout(bias, dtype, "c"),
                layout(residual, dtype, "c"), null, p, seed, training))[0];
        assertArrayEquals(doubles(contiguous), actual, name + ": the layout changed the result bits");
    }

    /**
     * The fused op draws the dropout op's mask: the same seed and keep probability
     * 1 - p drop the same elements for any operand layout and any thread split, a
     * run is reproducible and another seed draws another mask.
     */
    @Test
    public void fusedBiasDropoutResidualDrawsTheDropoutMask() {
        double p = 0.5;
        long seed = 42;
        // The second shape is large enough to be split across threads.
        for (long[] shape : new long[][]{{4, 3, 16}, {32, 512}}) {
            long features = shape[shape.length - 1];
            INDArray x = values(171, DataType.FLOAT, 1.0, 2.0, shape);
            INDArray bias = values(172, DataType.FLOAT, 0.5, 1.0, features);
            INDArray residual = values(173, DataType.FLOAT, -0.5, 0.5, shape);
            double[] r = doubles(residual);
            boolean[] keep = dropoutMask(shape, seed, p);
            int dropped = 0;
            for (boolean kept : keep) {
                dropped += kept ? 0 : 1;
            }
            String shapeName = Arrays.toString(shape);
            assertTrue(dropped > 0 && dropped < keep.length,
                    shapeName + ": the mask must drop some elements and keep others, dropped " + dropped);

            double[] first = null;
            for (String layout : LAYOUTS) {
                INDArray output = unwritten(DataType.FLOAT, layout, shape);
                Nd4j.exec(new FusedBiasDropoutResidual(layout(x, DataType.FLOAT, layout),
                        layout(bias, DataType.FLOAT, layout), layout(residual, DataType.FLOAT, layout), output, p,
                        seed, true));
                double[] actual = doubles(output);
                String what = shapeName + " " + layout;
                for (int i = 0; i < keep.length; i++) {
                    if (keep[i]) {
                        assertTrue(actual[i] >= 1.0, what + "[" + i + "]: a kept element reduced to " + actual[i]);
                    } else {
                        assertEquals(r[i], actual[i], 0.0, what + "[" + i + "]: a dropped element must equal its residual");
                    }
                }
                if (first == null) {
                    first = actual;
                } else {
                    assertArrayEquals(first, actual, what + ": the layout changed the mask or the values");
                }
            }

            INDArray again = Nd4j.exec(new FusedBiasDropoutResidual(x.castTo(DataType.FLOAT),
                    bias.castTo(DataType.FLOAT), residual.castTo(DataType.FLOAT), null, p, seed, true))[0];
            assertArrayEquals(first, doubles(again), shapeName + ": the same seed must draw the same mask");
            INDArray otherSeed = Nd4j.exec(new FusedBiasDropoutResidual(x.castTo(DataType.FLOAT),
                    bias.castTo(DataType.FLOAT), residual.castTo(DataType.FLOAT), null, p, seed + 1, true))[0];
            assertFalse(Arrays.equals(first, doubles(otherSeed)), shapeName + ": another seed must draw another mask");
        }
    }

    @Test
    public void fusedBiasDropoutResidualDropsEverythingAtProbabilityOne() {
        INDArray x = values(181, DataType.FLOAT, 1.0, 2.0, 3, 8).castTo(DataType.FLOAT);
        INDArray bias = values(182, DataType.FLOAT, 0.5, 1.0, 8).castTo(DataType.FLOAT);
        INDArray residual = values(183, DataType.FLOAT, -0.5, 0.5, 3, 8).castTo(DataType.FLOAT);
        INDArray output = Nd4j.exec(new FusedBiasDropoutResidual(x, bias, residual, null, 1.0, 9, true))[0];
        assertArrayEquals(doubles(residual), doubles(output), "p = 1 must leave only the residual");
    }

    /** Every operand is read before the element is stored, so the output may be the input or the residual. */
    @Test
    public void fusedBiasDropoutResidualOutputMayAliasAnOperand() {
        long[] shape = {3, 8};
        INDArray x = values(191, DataType.FLOAT, 1.0, 2.0, shape);
        INDArray bias = values(192, DataType.FLOAT, 0.5, 1.0, 8).castTo(DataType.FLOAT);
        INDArray residual = values(193, DataType.FLOAT, -0.5, 0.5, shape);
        for (boolean training : new boolean[]{false, true}) {
            INDArray expected = Nd4j.exec(new FusedBiasDropoutResidual(x.castTo(DataType.FLOAT), bias,
                    residual.castTo(DataType.FLOAT), null, 0.5, 5, training))[0];
            for (String layout : new String[]{"c", "steppedView"}) {
                String what = layout + (training ? " training" : " inference");
                INDArray input = layout(x, DataType.FLOAT, layout);
                Nd4j.exec(new FusedBiasDropoutResidual(input, bias, layout(residual, DataType.FLOAT, layout), input,
                        0.5, 5, training));
                assertArrayEquals(doubles(expected), doubles(input), what + ": output aliasing the input differs");

                INDArray res = layout(residual, DataType.FLOAT, layout);
                Nd4j.exec(new FusedBiasDropoutResidual(layout(x, DataType.FLOAT, layout), bias, res, res, 0.5, 5,
                        training));
                assertArrayEquals(doubles(expected), doubles(res), what + ": output aliasing the residual differs");
            }
        }
    }

    @Test
    public void fusedBiasDropoutResidualEmptyInput() {
        INDArray x = Nd4j.create(DataType.FLOAT, 0, 8);
        INDArray bias = Nd4j.ones(DataType.FLOAT, 8);
        INDArray residual = Nd4j.create(DataType.FLOAT, 0, 8);
        INDArray output = Nd4j.exec(new FusedBiasDropoutResidual(x, bias, residual, null, 0.5, 3, true))[0];
        assertTrue(output.isEmpty());
        assertEquals(DataType.FLOAT, output.dataType());
        assertArrayEquals(new long[]{0, 8}, output.shape());
    }

    @Test
    public void fusedBiasDropoutResidualRejectsOperandsOutsideTheContract() {
        INDArray x = Nd4j.ones(DataType.FLOAT, 3, 8);
        INDArray bias = Nd4j.ones(DataType.FLOAT, 8);
        INDArray residual = Nd4j.ones(DataType.FLOAT, 3, 8);
        assertBiasDropoutRejected("bias of the wrong length", x, Nd4j.ones(DataType.FLOAT, 7), residual, null, 0.0);
        assertBiasDropoutRejected("matrix bias", x, Nd4j.ones(DataType.FLOAT, 1, 8), residual, null, 0.0);
        assertBiasDropoutRejected("residual of another shape", x, bias, Nd4j.ones(DataType.FLOAT, 8, 3), null, 0.0);
        assertBiasDropoutRejected("broadcast residual", x, bias, Nd4j.ones(DataType.FLOAT, 1, 8), null, 0.0);
        assertBiasDropoutRejected("bias of another dtype", x, Nd4j.ones(DataType.DOUBLE, 8), residual, null, 0.0);
        assertBiasDropoutRejected("residual of another dtype", x, bias, Nd4j.ones(DataType.HALF, 3, 8), null, 0.0);
        // an output of another float type receives the value rounded once (FusedLlmOpsLayoutTest); not an integer one
        assertBiasDropoutRejected("integer output", x, bias, residual, Nd4j.create(DataType.INT32, 3, 8), 0.0);
        assertBiasDropoutRejected("output of another shape", x, bias, residual, Nd4j.create(DataType.FLOAT, 8, 3),
                0.0);
        assertBiasDropoutRejected("negative probability", x, bias, residual, null, -0.25);
        assertBiasDropoutRejected("probability above one", x, bias, residual, null, 1.5);
        assertBiasDropoutRejected("scalar input", Nd4j.scalar(1.0f), Nd4j.ones(DataType.FLOAT, 1), Nd4j.scalar(1.0f),
                null, 0.0);
    }

    private static void assertBiasDropoutRejected(String what, INDArray x, INDArray bias, INDArray residual,
                                                  INDArray output, double p) {
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new FusedBiasDropoutResidual(x, bias, residual, output, p, 0, true)),
                what + " must be rejected");
    }

    /** The keep mask the dropout op draws for {@code shape} with drop probability p (keep 1 - p) and {@code seed}. */
    private static boolean[] dropoutMask(long[] shape, long seed, double p) {
        INDArray ones = Nd4j.ones(DataType.DOUBLE, shape);
        INDArray mask = Nd4j.exec(new CustomDropOut(new INDArray[]{ones}, true, seed, p))[1];
        double[] values = doubles(mask);
        boolean[] keep = new boolean[values.length];
        for (int i = 0; i < values.length; i++) {
            assertTrue(values[i] == 0.0 || values[i] == 1.0, "the dropout mask must be binary, got " + values[i]);
            keep[i] = values[i] == 1.0;
        }
        return keep;
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  rms_norm_linear_bp and mean_square_bp
    // ═══════════════════════════════════════════════════════════════════════

    static Stream<Arguments> rmsNormLinearBackwardCases() {
        return Stream.of(
                Arguments.of("rank 2", new long[]{4, 8}),
                Arguments.of("rank 3", new long[]{2, 3, 8}),
                Arguments.of("rank 4", new long[]{2, 2, 3, 8}));
    }

    /**
     * rms_norm_linear's backward in double: scaled = x * rsqrt(mean(x^2) + eps) * gamma and y = scaled @ w for every
     * leading position of x, with dW and dGamma summed over all of them. Returns {dX, dGamma, dW}.
     */
    private static double[][] rmsNormLinearBackwardReference(double[] x, double[] gamma, double[] w, double[] gradOut,
                                                             int k, int n, double eps) {
        int rows = x.length / k;
        double[] dX = new double[x.length];
        double[] dGamma = new double[k];
        double[] dW = new double[k * n];
        for (int m = 0; m < rows; m++) {
            double meanSquare = 0.0;
            for (int i = 0; i < k; i++) {
                meanSquare += x[m * k + i] * x[m * k + i];
            }
            meanSquare /= k;
            double rsqrt = 1.0 / Math.sqrt(meanSquare + eps);
            double[] normalized = new double[k];
            double[] dNormalized = new double[k];
            double meanProduct = 0.0;
            for (int i = 0; i < k; i++) {
                normalized[i] = x[m * k + i] * rsqrt;
                double dScaled = 0.0;
                for (int j = 0; j < n; j++) {
                    dScaled += gradOut[m * n + j] * w[i * n + j];
                    dW[i * n + j] += normalized[i] * gamma[i] * gradOut[m * n + j];
                }
                dGamma[i] += dScaled * normalized[i];
                dNormalized[i] = dScaled * gamma[i];
                meanProduct += dNormalized[i] * normalized[i];
            }
            meanProduct /= k;
            for (int i = 0; i < k; i++) {
                dX[m * k + i] = rsqrt * (dNormalized[i] - normalized[i] * meanProduct);
            }
        }
        return new double[][]{dX, dGamma, dW};
    }

    /**
     * The forward accepts any rank >= 2 input; the backward's dW is [K, N] whatever the rank, so it contracts over every
     * leading position (flattened first: two rank-3 operands multiply as a batch, whose [B, K, N] result cannot be written
     * into dW).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("rmsNormLinearBackwardCases")
    public void rmsNormLinearBackwardOfEveryRank(String name, long[] shape) {
        long k = shape[shape.length - 1];
        long n = 5;
        INDArray x = values(231, DataType.DOUBLE, -1.0, 1.0, shape);
        INDArray gamma = values(232, DataType.DOUBLE, 0.5, 1.5, k);
        INDArray w = values(233, DataType.DOUBLE, -0.5, 0.5, k, n);
        INDArray gradOut = values(234, DataType.DOUBLE, -1.0, 1.0, projectedShape(shape, n));

        INDArray[] grads = Nd4j.exec(DynamicCustomOp.builder("rms_norm_linear_bp")
                .addInputs(x, gamma, w, gradOut)
                .addFloatingPointArguments(EPS)
                .build());

        assertEquals(3, grads.length, name + ": output count");
        assertArrayEquals(shape, grads[0].shape(), name + ": dX shape");
        assertArrayEquals(new long[]{k}, grads[1].shape(), name + ": dGamma shape");
        assertArrayEquals(new long[]{k, n}, grads[2].shape(), name + ": dW shape");
        double[][] expected = rmsNormLinearBackwardReference(doubles(x), doubles(gamma), doubles(w), doubles(gradOut),
                (int) k, (int) n, EPS);
        String[] names = {"dX", "dGamma", "dW"};
        for (int i = 0; i < names.length; i++) {
            assertClose(name + " " + names[i], expected[i], doubles(grads[i]), 1e-10, 1e-10);
        }
    }

    static Stream<Arguments> meanSquareBackwardCases() {
        List<Arguments> cases = new ArrayList<>();
        // a square input is the case a gradient of the reduced shape broadcast against the wrong axis without a
        // shape error; 7 is a feature count whose reciprocal rounds differently in FLOAT and DOUBLE
        long[][] shapes = {{7}, {3, 3}, {4, 7}, {2, 3, 7}};
        for (long[] shape : shapes) {
            for (boolean keepDims : new boolean[]{true, false}) {
                cases.add(Arguments.of(Arrays.toString(shape) + (keepDims ? " keepDims" : " reduced"), shape,
                        keepDims));
            }
        }
        return cases.stream();
    }

    /**
     * mean_square_bp: d mean(x^2) / dx = 2x / n times the incoming gradient of the row. The incoming gradient has the
     * forward output's shape, which lacks the reduced axis without keepDims (a rank 1 input reduces to [1] either way).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("meanSquareBackwardCases")
    public void meanSquareBackwardOfBothKeepDimsForms(String name, long[] shape, boolean keepDims) {
        int n = (int) shape[shape.length - 1];
        long[] gradShape = shape.length == 1 ? new long[]{1}
                : keepDims ? projectedShape(shape, 1) : Arrays.copyOf(shape, shape.length - 1);
        INDArray x = values(241, DataType.DOUBLE, -1.0, 1.0, shape);
        INDArray gradOut = values(242, DataType.DOUBLE, -1.0, 1.0, gradShape);

        INDArray gradIn = Nd4j.exec(DynamicCustomOp.builder("mean_square_bp")
                .addInputs(x, gradOut)
                .addIntegerArguments(keepDims ? 1 : 0)
                .build())[0];

        assertEquals(DataType.DOUBLE, gradIn.dataType(), name + ": dtype");
        assertArrayEquals(shape, gradIn.shape(), name + ": shape");
        double[] xs = doubles(x);
        double[] gs = doubles(gradOut);
        double[] expected = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            expected[i] = 2.0 * xs[i] / n * gs[i / n];
        }
        // a DOUBLE derivative scaled by 2/n in float is off by ~4e-8 relative
        assertClose(name, expected, doubles(gradIn), 1e-12, 1e-12);
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  Op-allocated outputs
    // ═══════════════════════════════════════════════════════════════════════

    static Stream<String> layouts() {
        return Arrays.stream(LAYOUTS);
    }

    /**
     * An output the op allocates owns a fresh dense buffer, so its strides must
     * be dense whatever the layout of the operands: strides copied from a view
     * operand would address past the end of the allocation.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("layouts")
    public void opAllocatedOutputsAreDenseForAnyOperandLayout(String layout) {
        long[] shape = {2, 3, 8};
        long[] outShape = projectedShape(shape, 6);
        INDArray x = values(141, DataType.FLOAT, -1.0, 1.6, shape);
        INDArray gain = values(142, DataType.FLOAT, 0.5, 1.5, 8);
        INDArray bias = values(143, DataType.FLOAT, -0.5, 0.5, 8);
        INDArray gradOut = values(144, DataType.FLOAT, -1.0, 1.0, shape);
        INDArray wGate = values(145, DataType.FLOAT, -0.5, 0.5, 8, 6);
        INDArray wUp = values(146, DataType.FLOAT, -0.5, 0.5, 8, 6);
        INDArray swigluGradOut = values(147, DataType.FLOAT, -1.0, 1.0, outShape);

        assertOpAllocated("rms_norm", layout, ops -> new RmsNorm(ops[0], ops[1], null, EPS), x, gain);
        assertOpAllocated("rms_norm_bp", layout, ops -> new RmsNormBp(ops[0], ops[1], ops[2], null, null, EPS),
                x, gradOut, gain);
        assertOpAllocated("fused_layer_norm", layout, ops -> new FusedLayerNorm(ops[0], ops[1], ops[2], null, EPS),
                x, gain, bias);
        assertOpAllocated("fused_layer_norm_bp", layout,
                ops -> new FusedLayerNormBp(ops[0], ops[1], ops[2], ops[3], null, null, null, EPS),
                x, gain, gradOut, bias);
        // The forward hands the weights to BLAS as they are laid out: c-order weights take the
        // NoTrans/NoTrans GEMM and f-order ones the transposed-B GEMM, whose kernels sum in different
        // orders. Bit identity across weight layouts is the ordered (reproducible) mmul contract, not
        // BLAS's, so the values agree to FLOAT rounding. The backward copies every operand to c order
        // first and stays bit-exact.
        assertOpAllocated("fused_rms_norm_swiglu", layout, tolerance(DataType.FLOAT),
                ops -> new FusedRmsNormSwiGLU(ops[0], ops[1], ops[2], ops[3], null, EPS), x, gain, wGate, wUp);
        assertOpAllocated("fused_rms_norm_swiglu_bp", layout,
                ops -> new FusedRmsNormSwiGLUBp(ops[0], ops[1], ops[2], ops[3], ops[4], null, null, null, null, EPS),
                x, gain, wGate, wUp, swigluGradOut);
    }

    /** Ops whose output takes the shape of an operand must not inherit that operand's view strides. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("layouts")
    public void shapePreservingOpsAllocateDenseOutputsForAnyOperandLayout(String layout) {
        long[] shape = {3, 8};
        INDArray x = values(151, DataType.FLOAT, -1.0, 1.0, shape);
        INDArray y = values(152, DataType.FLOAT, -1.0, 1.0, shape);
        INDArray bias = values(153, DataType.FLOAT, -0.5, 0.5, 8);

        assertOpAllocated("silu_and_mul", layout, ops -> new SiluAndMul(ops[0], ops[1]), x, y);
        assertOpAllocated("fused_bias_dropout_residual", layout,
                ops -> new FusedBiasDropoutResidual(ops[0], ops[1], ops[2], 0.0, false), x, bias, y);
    }

    @FunctionalInterface
    private interface OpFactory {
        DynamicCustomOp create(INDArray[] operands);
    }

    /**
     * Runs the op on c-order operands and on operands in {@code layout}, both
     * times letting it allocate its outputs, and requires dense outputs with
     * identical bits.
     */
    private static void assertOpAllocated(String op, String layout, OpFactory factory, INDArray... exact) {
        assertOpAllocated(op, layout, 0.0, factory, exact);
    }

    /** As above; a nonzero {@code tolerance} bounds the value difference instead of requiring identical bits. */
    private static void assertOpAllocated(String op, String layout, double tolerance, OpFactory factory,
                                          INDArray... exact) {
        INDArray[] contiguous = new INDArray[exact.length];
        INDArray[] laid = new INDArray[exact.length];
        for (int i = 0; i < exact.length; i++) {
            contiguous[i] = layout(exact[i], DataType.FLOAT, "c");
            laid[i] = layout(exact[i], DataType.FLOAT, layout);
        }
        INDArray[] expected = Nd4j.exec(factory.create(contiguous));
        INDArray[] actual = Nd4j.exec(factory.create(laid));
        assertEquals(expected.length, actual.length, op + ": output count");
        for (int i = 0; i < actual.length; i++) {
            String what = op + " output " + i + " (" + layout + " operands)";
            assertEquals(expected[i].dataType(), actual[i].dataType(), what + ": dtype");
            assertArrayEquals(expected[i].shape(), actual[i].shape(), what + ": shape");
            assertDense(what, actual[i]);
            if (tolerance == 0.0) {
                assertArrayEquals(doubles(expected[i]), doubles(actual[i]), what + ": values");
            } else {
                assertClose(what, doubles(expected[i]), doubles(actual[i]), tolerance, tolerance);
            }
        }
    }

    private static void assertDense(String what, INDArray array) {
        long[] shape = array.shape();
        long[] stride = array.stride();
        assertEquals(0, array.offset(), what + ": offset");
        boolean cOrder = true;
        long cStride = 1;
        for (int d = shape.length - 1; d >= 0; d--) {
            cOrder &= shape[d] == 1 || stride[d] == cStride;
            cStride *= shape[d];
        }
        boolean fOrder = true;
        long fStride = 1;
        for (int d = 0; d < shape.length; d++) {
            fOrder &= shape[d] == 1 || stride[d] == fStride;
            fStride *= shape[d];
        }
        assertTrue(cOrder || fOrder, what + ": strides " + Arrays.toString(stride) + " are not dense for shape "
                + Arrays.toString(shape));
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  References
    // ═══════════════════════════════════════════════════════════════════════

    private static double[] layerNormReference(double[] x, int rowLen, double[] gain, double[] bias, double eps) {
        double[] out = new double[x.length];
        for (int base = 0; base < x.length; base += rowLen) {
            double mean = 0;
            for (int i = 0; i < rowLen; i++) {
                mean += x[base + i];
            }
            mean /= rowLen;
            double variance = 0;
            for (int i = 0; i < rowLen; i++) {
                double centered = x[base + i] - mean;
                variance += centered * centered;
            }
            double invStd = 1.0 / Math.sqrt(variance / rowLen + eps);
            for (int i = 0; i < rowLen; i++) {
                double normalized = (x[base + i] - mean) * invStd * gain[i];
                out[base + i] = bias != null ? normalized + bias[i] : normalized;
            }
        }
        return out;
    }

    private static double[] swigluReference(double[] x, int hidden, double[] gamma, double[] wGate, double[] wUp,
                                            int intermediate, double eps) {
        int rows = x.length / hidden;
        double[] out = new double[rows * intermediate];
        double[] normalized = new double[hidden];
        for (int row = 0; row < rows; row++) {
            double sumSquares = 0;
            for (int i = 0; i < hidden; i++) {
                sumSquares += x[row * hidden + i] * x[row * hidden + i];
            }
            double inverseRms = 1.0 / Math.sqrt(sumSquares / hidden + eps);
            for (int i = 0; i < hidden; i++) {
                normalized[i] = x[row * hidden + i] * inverseRms * gamma[i];
            }
            for (int j = 0; j < intermediate; j++) {
                double gate = 0;
                double up = 0;
                for (int i = 0; i < hidden; i++) {
                    gate += normalized[i] * wGate[i * intermediate + j];
                    up += normalized[i] * wUp[i * intermediate + j];
                }
                out[row * intermediate + j] = gate / (1.0 + Math.exp(-gate)) * up;
            }
        }
        return out;
    }

    /**
     * dropout(x + bias) + residual as the native op evaluates it: the sum and the
     * dropout scaling in the accumulation type (DOUBLE for DOUBLE storage, FLOAT
     * otherwise), then one rounding to the storage type. {@code keep} is null
     * without dropout.
     */
    private static double[] biasDropoutResidualReference(double[] x, double[] bias, double[] residual,
                                                         boolean[] keep, double keepProb, DataType dtype) {
        int features = bias.length;
        if (dtype == DataType.DOUBLE) {
            double scale = keep == null ? 1.0 : 1.0 / keepProb;
            double[] out = new double[x.length];
            for (int i = 0; i < x.length; i++) {
                double value = x[i] + bias[i % features];
                if (keep != null) {
                    value = keep[i] ? value * scale : 0.0;
                }
                out[i] = value + residual[i];
            }
            return out;
        }
        float scale = (float) (keep == null ? 1.0 : 1.0 / keepProb);
        float[] accumulated = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            float value = (float) x[i] + (float) bias[i % features];
            if (keep != null) {
                value = keep[i] ? value * scale : 0.0f;
            }
            accumulated[i] = value + (float) residual[i];
        }
        // The storage rounding goes through the native cast, the same conversion the kernel's store uses.
        return doubles(Nd4j.createFromArray(accumulated).castTo(dtype));
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  Finite differences
    // ═══════════════════════════════════════════════════════════════════════

    @FunctionalInterface
    private interface ForwardFn {
        INDArray apply(INDArray[] operands);
    }

    /** Central-difference gradient of sum(forward(operands) * weights) with respect to operands[which]. */
    private static double[] numericGradient(ForwardFn forward, double[][] operands, long[][] shapes, int which,
                                            double[] weights) {
        double[] target = operands[which];
        double[] gradient = new double[target.length];
        for (int i = 0; i < target.length; i++) {
            double original = target[i];
            target[i] = original + FD_STEP;
            double plus = weightedSum(forward.apply(contiguous(operands, shapes)), weights);
            target[i] = original - FD_STEP;
            double minus = weightedSum(forward.apply(contiguous(operands, shapes)), weights);
            target[i] = original;
            gradient[i] = (plus - minus) / (2 * FD_STEP);
        }
        return gradient;
    }

    private static void assertGradient(String what, ForwardFn forward, double[][] operands, long[][] shapes,
                                       int which, double[] weights, INDArray analytic) {
        assertClose(what, numericGradient(forward, operands, shapes, which, weights), doubles(analytic),
                FD_ABSOLUTE, FD_RELATIVE);
    }

    private static double weightedSum(INDArray output, double[] weights) {
        double[] values = doubles(output);
        assertEquals(weights.length, values.length);
        double sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum += values[i] * weights[i];
        }
        return sum;
    }

    private static INDArray[] contiguous(double[][] operands, long[][] shapes) {
        INDArray[] arrays = new INDArray[operands.length];
        for (int i = 0; i < operands.length; i++) {
            arrays[i] = operands[i] == null ? null : asArray(operands[i], shapes[i]);
        }
        return arrays;
    }

    // ═══════════════════════════════════════════════════════════════════════
    //  Operands, layouts and comparisons
    // ═══════════════════════════════════════════════════════════════════════

    /** Deterministic values in [low, high), rounded through {@code storage}, as a c-order DOUBLE array. */
    private static INDArray values(long seed, DataType storage, double low, double high, long... shape) {
        Random random = new Random(seed);
        double[] data = new double[(int) lengthOf(shape)];
        for (int i = 0; i < data.length; i++) {
            data[i] = low + (high - low) * random.nextDouble();
        }
        return asArray(data, shape).castTo(storage).castTo(DataType.DOUBLE);
    }

    private static INDArray asArray(double[] data, long[] shape) {
        return Nd4j.create(data.clone(), shape, DataType.DOUBLE);
    }

    private static long lengthOf(long[] shape) {
        long length = 1;
        for (long dim : shape) {
            length *= dim;
        }
        return length;
    }

    private static long[] projectedShape(long[] shape, long lastDim) {
        long[] projected = shape.clone();
        projected[projected.length - 1] = lastDim;
        return projected;
    }

    /** The logical values of {@code exact} stored as {@code dtype} in the requested layout. */
    private static INDArray layout(INDArray exact, DataType dtype, String layout) {
        INDArray typed = exact.castTo(dtype);
        switch (layout) {
            case "c":
                return typed.dup('c');
            case "f":
                return typed.dup('f');
            case "offsetView":
                return embed(typed, 1, 1);
            case "steppedView":
                return embed(typed, 1, 2);
            default:
                throw new IllegalArgumentException("Unknown layout " + layout);
        }
    }

    /**
     * Writes {@code typed} into a view of a NaN-filled parent. The view starts at
     * {@code offset} and steps by {@code stride} along every axis, so a kernel
     * that ignores the view geometry reads NaN.
     */
    private static INDArray embed(INDArray typed, long offset, long stride) {
        long[] shape = typed.shape();
        long[] parentShape = new long[shape.length];
        INDArrayIndex[] indices = new INDArrayIndex[shape.length];
        for (int d = 0; d < shape.length; d++) {
            parentShape[d] = offset + stride * shape[d] + 1;
            indices[d] = NDArrayIndex.interval(offset, stride, offset + stride * shape[d], false);
        }
        INDArray parent = Nd4j.valueArrayOf(parentShape, Double.NaN, typed.dataType());
        INDArray view = parent.get(indices);
        assertTrue(view.isView(), "the layout must be a view of its parent");
        assertArrayEquals(shape, view.shape());
        view.assign(typed);
        return view;
    }

    private static INDArray[] laidOut(double[][] operands, long[][] shapes, String layout) {
        INDArray[] arrays = new INDArray[operands.length];
        for (int i = 0; i < operands.length; i++) {
            arrays[i] = operands[i] == null ? null : layout(asArray(operands[i], shapes[i]), DataType.DOUBLE, layout);
        }
        return arrays;
    }

    /** A NaN-filled array in the requested layout, so an element the op does not write is caught. */
    private static INDArray unwritten(DataType dtype, String layout, long... shape) {
        return layout(Nd4j.valueArrayOf(shape, Double.NaN, DataType.DOUBLE), dtype, layout);
    }

    private static double[] doubles(INDArray array) {
        return array.dup('c').castTo(DataType.DOUBLE).data().asDouble();
    }

    private static double tolerance(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return 1e-12;
            case FLOAT:
                return 2e-5;
            case HALF:
                return 4e-3;
            case BFLOAT16:
                return 3e-2;
            default:
                throw new IllegalArgumentException("Not a floating dtype: " + dtype);
        }
    }

    private static void assertClose(String what, double[] expected, double[] actual, double absolute,
                                    double relative) {
        assertEquals(expected.length, actual.length, what + ": length");
        for (int i = 0; i < expected.length; i++) {
            double bound = absolute + relative * Math.abs(expected[i]);
            double error = Math.abs(actual[i] - expected[i]);
            assertTrue(error <= bound, what + "[" + i + "]: expected " + expected[i] + " but was " + actual[i]
                    + " (error " + error + ", bound " + bound + ")");
        }
    }

    private static void assertSameDiffGradient(String variable, INDArray expected, INDArray actual) {
        assertNotNull(actual, "SameDiff produced no gradient for " + variable);
        assertEquals(expected.dataType(), actual.dataType(), variable + " gradient dtype");
        assertArrayEquals(expected.shape(), actual.shape(), variable + " gradient shape");
        double tolerance = tolerance(expected.dataType());
        assertClose("SameDiff gradient " + variable, doubles(expected), doubles(actual), tolerance, tolerance);
    }
}
