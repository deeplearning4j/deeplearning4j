/*
 *  ******************************************************************************
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  * See the NOTICE file distributed with this work for additional information.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.DrawBoundingBoxes;
import org.nd4j.linalg.api.ops.custom.LinearCopy;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Dilation2D;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MirrorPad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Percentile;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * First- and second-order numerical checks of structured VJPs (gathers, selections, raw copies and
 * fused activations), with fixtures kept away from ties, kinks and rounding boundaries.
 */
public class SecondOrderGradientTestStructured extends BaseNd4jTestWithBackends {
    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
        Nd4j.getRandom().setSeed(12345);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @Override
    public char ordering() {
        return 'c';
    }

    private static Stream<Arguments> cases() {
        List<String> cases = Arrays.asList("remainder", "linearCopy", "linearCopyTruncating", "mirrorPadReflect",
                "mirrorPadSymmetric", "percentileAxis", "percentileAll", "drawBoundingBoxes", "dilation2dValid",
                "dilation2dSame", "siluAndMul", "geluAndMul", "geluAndMulTanh", "squaredRelu");
        return BACKENDS.stream().flatMap(backend -> cases.stream().map(name -> Arguments.of(backend, name)));
    }

    @ParameterizedTest(name = "firstOrder_{1}")
    @MethodSource("cases")
    public void testFirstOrderGradient(Nd4jBackend backend, String name) {
        Fixture f = fixture(name);
        SDVariable loss = anchor(f);
        for (SDVariable output : f.op.outputVariables()) {
            loss = loss.add(output.mul(weights(f.sd, output)).sum());
        }
        f.sd.setLossVariables(loss);
        assertTrue(GradCheckUtil.checkGradients(f.sd, null), name);
    }

    @ParameterizedTest(name = "secondOrder_{1}")
    @MethodSource("cases")
    public void testSecondOrderGradient(Nd4jBackend backend, String name) {
        Fixture f = fixture(name);
        List<SDVariable> upstreams = new ArrayList<>();
        for (SDVariable output : f.op.outputVariables()) {
            SDVariable gradOut = f.sd.var("gradOut" + upstreams.size(), weights(f.sd, output).eval());
            f.anchors.add(gradOut);
            upstreams.add(gradOut);
        }
        List<SDVariable> gradients = f.op.doDiff(upstreams);
        assertEquals(f.op.args().length, gradients.size(), name);
        SDVariable loss = anchor(f);
        for (int i = 0; i < gradients.size(); i++) {
            SDVariable gradient = gradients.get(i);
            assertNotNull(gradient, name + " input " + i);
            if (hasZeroGradient(name, i)) {
                assertEquals(0.0, gradient.castTo(DataType.DOUBLE).eval().normmaxNumber().doubleValue(), name);
            }
            loss = loss.add(gradient.castTo(DataType.DOUBLE).mul(weights(f.sd, gradient)).sum());
        }
        f.sd.setLossVariables(loss);
        assertTrue(GradCheckUtil.checkGradients(f.sd, null), name);
    }

    /** Integer controls, and box coordinates (piecewise-constant pixel coverage), have zero gradient. */
    private static boolean hasZeroGradient(String name, int input) {
        switch (name) {
            case "linearCopy":
            case "linearCopyTruncating":
            case "mirrorPadReflect":
            case "mirrorPadSymmetric":
            case "drawBoundingBoxes":
                return input == 1;
            default:
                return false;
        }
    }

    // A separate smooth term keeps every variable on the differentiated path.
    private static SDVariable anchor(Fixture f) {
        SDVariable loss = f.anchors.get(0).mul(f.anchors.get(0)).sum().mul(0.125);
        for (int i = 1; i < f.anchors.size(); i++) {
            SDVariable v = f.anchors.get(i);
            loss = loss.add(v.mul(v).sum().mul(0.125));
        }
        return loss;
    }

    private static SDVariable weights(SameDiff sd, SDVariable like) {
        SDVariable sequence = sd.range(sd.constant(1L), like.length().add(1L), sd.constant(1L), DataType.INT64);
        return sd.reshape(sequence.castTo(DataType.DOUBLE).mul(0.2), sd.shape(like));
    }

    private static final class Fixture {
        final SameDiff sd = SameDiff.create();
        final List<SDVariable> anchors = new ArrayList<>();
        DifferentialFunction op;

        SDVariable variable(String name, INDArray values) {
            SDVariable v = sd.var(name, values);
            anchors.add(v);
            return v;
        }

        SDVariable variable(String name, double... values) {
            return variable(name, Nd4j.createFromArray(values));
        }
    }

    private static Fixture fixture(String name) {
        Fixture f = new Fixture();
        SameDiff sd = f.sd;
        switch (name) {
            case "remainder":
                // x/y = 0.43, 2.4, 2.36: every quotient is away from the half-integers where n jumps.
                f.op = new RemainderOp(sd, f.variable("x", 0.3, 1.2, 2.6), f.variable("y", 0.7, 0.5, 1.1));
                break;
            case "linearCopy":
            case "linearCopyTruncating": {
                SDVariable x = f.variable("x", Nd4j.createFromArray(0.3, -1.2, 2.6, 0.9, -0.4, 1.7).reshape(2, 3));
                long[] shape = name.equals("linearCopy") ? new long[]{3, 2} : new long[]{2, 2};
                f.op = new LinearCopy(sd, x, sd.constant(Nd4j.createFromArray(shape)));
                break;
            }
            case "mirrorPadReflect":
            case "mirrorPadSymmetric": {
                SDVariable x = f.variable("x", Nd4j.createFromArray(0.3, -1.2, 2.6, 0.9, -0.4, 1.7).reshape(2, 3));
                SDVariable paddings = sd.constant(Nd4j.createFromArray(new int[][]{{1, 1}, {2, 1}}));
                f.op = new MirrorPad(sd, x, paddings, name.endsWith("Symmetric"));
                break;
            }
            case "percentileAxis":
                f.op = new Percentile(sd, f.variable("x",
                        Nd4j.createFromArray(0.3, -1.2, 2.6, 0.9, -0.4, 1.7, 3.1, 0.05).reshape(2, 4)), 50.0, 2.0, 1);
                break;
            case "percentileAll":
                f.op = new Percentile(sd, f.variable("x",
                        Nd4j.createFromArray(0.3, -1.2, 2.6, 0.9, -0.4, 1.7, 3.1, 0.05).reshape(2, 4)), 30.0, 0.0);
                break;
            case "drawBoundingBoxes": {
                // draw_bounding_boxes accepts DOUBLE: the helper carries box coordinates and
                // colors at double and casts the output per element, so this case runs at the
                // same precision as every other fixture and keeps GradCheck's strict defaults.
                SDVariable images = f.variable("images", Nd4j.rand(DataType.DOUBLE, 1, 4, 5, 3));
                SDVariable boxes = sd.constant("boxes", Nd4j.createFromArray(
                        0.0, 0.0, 0.5, 0.6, 0.3, 0.2, 0.95, 0.9).reshape(1, 2, 4));
                SDVariable colors = f.variable("colors", Nd4j.createFromArray(
                        0.15, 0.35, 0.55, 0.75, 0.25, 0.45).reshape(2, 3));
                f.op = new DrawBoundingBoxes(sd, images, boxes, colors);
                break;
            }
            case "dilation2dValid":
            case "dilation2dSame": {
                SDVariable x = f.variable("x", Nd4j.rand(DataType.DOUBLE, 1, 4, 4, 2));
                SDVariable w = f.variable("w", Nd4j.rand(DataType.DOUBLE, 2, 2, 2));
                f.op = new Dilation2D(sd, x, w, new int[]{1, 1}, new int[]{1, 1}, name.endsWith("Same"));
                break;
            }
            case "siluAndMul":
                f.op = new SiluAndMul(sd, f.variable("gate", 0.3, -1.2, 2.6), f.variable("up", 0.8, 1.1, -0.7));
                break;
            case "geluAndMul":
            case "geluAndMulTanh":
                f.op = new GeluAndMul(sd, f.variable("gate", 0.3, -1.2, 2.6), f.variable("up", 0.8, 1.1, -0.7),
                        name.endsWith("Tanh"));
                break;
            case "squaredRelu":
                f.op = new SquaredReLU(sd, f.variable("x", 0.3, -1.2, 2.6, -0.4));
                break;
            default:
                throw new IllegalArgumentException(name);
        }
        return f;
    }
}
