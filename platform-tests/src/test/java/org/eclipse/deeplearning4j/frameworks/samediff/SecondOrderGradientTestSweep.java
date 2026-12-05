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
import org.nd4j.linalg.api.ops.custom.AdjustContrast;
import org.nd4j.linalg.api.ops.custom.AdjustHue;
import org.nd4j.linalg.api.ops.custom.AdjustSaturation;
import org.nd4j.linalg.api.ops.custom.BarnesEdgeForces;
import org.nd4j.linalg.api.ops.custom.BarnesHutGains;
import org.nd4j.linalg.api.ops.custom.BarnesHutSymmetrize;
import org.nd4j.linalg.api.ops.custom.KnnMinDistance;
import org.nd4j.linalg.api.ops.custom.Lu;
import org.nd4j.linalg.api.ops.custom.SpTreeCell;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.custom.CompareAndBitpack;
import org.nd4j.linalg.api.ops.custom.Digamma;
import org.nd4j.linalg.api.ops.custom.HsvToRgb;
import org.nd4j.linalg.api.ops.custom.Lstsq;
import org.nd4j.linalg.api.ops.custom.RgbToGrayscale;
import org.nd4j.linalg.api.ops.custom.RgbToHsv;
import org.nd4j.linalg.api.ops.custom.RgbToYiq;
import org.nd4j.linalg.api.ops.custom.RgbToYuv;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.custom.ToggleBits;
import org.nd4j.linalg.api.ops.custom.YiqToRgb;
import org.nd4j.linalg.api.ops.custom.YuvToRgb;
import org.nd4j.linalg.api.ops.custom.Lgamma;
import org.nd4j.linalg.api.ops.custom.LinearSolve;
import org.nd4j.linalg.api.ops.custom.Logdet;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.custom.WinPart;
import org.nd4j.linalg.api.ops.custom.WinUnpart;
import org.nd4j.linalg.api.ops.impl.shape.BroadcastDynamicShape;
import org.nd4j.linalg.api.ops.impl.transforms.Assert;
import org.nd4j.linalg.api.ops.impl.transforms.BinCount;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.Eps;
import org.nd4j.linalg.api.ops.impl.transforms.same.OneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.same.TimesOneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SetRange;
import org.nd4j.linalg.api.ops.impl.transforms.Histogram;
import org.nd4j.linalg.api.ops.impl.transforms.HistogramFixedWidth;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitsHammingDistance;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ParallelConcat;
import org.nd4j.linalg.api.ops.impl.transforms.NthElement;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseAnd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseOr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseXor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNumericTensor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistributionEx;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Numerical checks of forward VJPs and their derivatives, away from selection boundaries. */
public class SecondOrderGradientTestSweep extends BaseNd4jTestWithBackends {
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

    private static Stream<Arguments> sweepCases() {
        List<String> cases = Arrays.asList("nthElement", "nthElementReverse", "unique", "uniqueWithCounts",
                "listDiff", "binCountWeighted", "binCountClipped", "binCountUnweighted", "histogramFixedWidth", "inTopK",
                "isNumericTensor", "assert", "broadcastDynamicShape", "shiftBits", "rShiftBits",
                "cyclicShiftBits", "cyclicRShiftBits", "bitwiseAnd", "bitwiseOr", "bitwiseXor",
                "choice", "binomialDistributionEx", "digamma", "lgamma", "polygamma", "tri",
                "solve", "solveAdjoint", "triangularLower", "triangularUpper", "triangularLowerAdjoint",
                "triangularUpperAdjoint", "logdet", "matrixBandPart", "matrixBandPartDynamic", "winPart", "winUnpart",
                "adjustContrast", "adjustContrastFixed", "adjustHue", "adjustSaturation", "adjustSaturationClipped",
                "barnesHutGains", "compareAndBitpack", "toggleBits", "bitcast", "bitcastDouble",
                "leastSquares", "leastSquaresQR", "leastSquaresRegularized", "rgbToGrayscale", "rgbToYiq",
                "rgbToYuv", "yiqToRgb", "yuvToRgb", "rgbToHsv", "hsvToRgb0", "hsvToRgb1",
                "hsvToRgb2", "hsvToRgb3", "hsvToRgb4", "hsvToRgb5", "spTreeCell", "knnMinDistance",
                "lu", "luPivoted", "barnesEdgeForces", "barnesHutSymmetrize", "histogram", "bitsHammingDistance", "parallelConcat",
                "rollLinear", "rollTensorAxes", "rollIntegerAxes", "eps", "oneMinus", "timesOneMinus", "setRange", "setRangeWide");
        return BACKENDS.stream().flatMap(backend -> cases.stream().map(name -> Arguments.of(backend, name)));
    }

    @ParameterizedTest(name = "firstOrder_{1}")
    @MethodSource("sweepCases")
    public void testFirstOrderGradient(Nd4jBackend backend, String name) {
        Fixture f = fixture(name);
        SDVariable loss = anchor(f);
        boolean hasFloatingOutput = false;
        for (SDVariable output : f.op.outputVariables()) {
            if (output.dataType().isFPType()) {
                hasFloatingOutput = true;
                loss = loss.add(output.mul(weights(f.sd, output)).sum());
            }
        }
        if (!hasFloatingOutput) {
            // SameDiff only traverses floating outputs; exercise the zero VJP contract directly.
            List<SDVariable> gradients = f.op.doDiff(Collections.nCopies(f.op.outputVariables().length, null));
            assertEquals(f.op.args().length, gradients.size());
            for (SDVariable gradient : gradients) {
                assertEquals(0.0, gradient.castTo(DataType.DOUBLE).eval().normmaxNumber().doubleValue(), name);
                loss = loss.add(gradient.castTo(DataType.DOUBLE).sum());
            }
        }
        f.sd.setLossVariables(loss);
        assertTrue(GradCheckUtil.checkGradients(f.sd, null), name);
    }

    @ParameterizedTest(name = "secondOrder_{1}")
    @MethodSource("sweepCases")
    public void testSecondOrderGradient(Nd4jBackend backend, String name) {
        Fixture f = fixture(name);
        List<SDVariable> upstreams = new ArrayList<>();
        for (SDVariable output : f.op.outputVariables()) {
            if (output.dataType().isFPType()) {
                SDVariable gradOut = f.sd.var("gradOut" + upstreams.size(), weights(f.sd, output).eval());
                f.anchors.add(gradOut);
                upstreams.add(gradOut);
            } else {
                upstreams.add(null);
            }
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

    private static Stream<Arguments> selectedCases() {
        return BACKENDS.stream().flatMap(backend -> Stream.of("nthElement", "nthElementReverse", "unique",
                "uniqueWithCounts", "listDiff", "binCountWeighted", "binCountClipped")
                .map(name -> Arguments.of(backend, name)));
    }

    @ParameterizedTest(name = "selectedValues_{1}")
    @MethodSource("selectedCases")
    public void testSelectedValues(Nd4jBackend backend, String name) {
        Fixture f = fixture(name);
        List<SDVariable> upstreams = new ArrayList<>();
        for (SDVariable output : f.op.outputVariables()) {
            upstreams.add(output.dataType().isFPType() ? weights(f.sd, output) : null);
        }
        List<SDVariable> gradients = f.op.doDiff(upstreams);
        double[] expected;
        int input = 0;
        switch (name) {
            case "nthElement":
                expected = new double[]{0.0, 0.2, 0.0};
                break;
            case "nthElementReverse":
                expected = new double[]{0.0, 0.0, 0.2};
                break;
            case "binCountWeighted":
                expected = new double[]{0.2, 0.6, 0.6};
                input = 1;
                break;
            case "binCountClipped":
                expected = new double[]{0.2, 0.0, 0.0};
                input = 1;
                break;
            default:
                expected = new double[]{0.2, 0.4, 0.6};
        }
        assertTrue(gradients.get(input).eval().equalsWithEps(Nd4j.createFromArray(expected), 1e-10), name);
    }

    private static boolean hasZeroGradient(String name, int input) {
        switch (name) {
            case "nthElement":
            case "nthElementReverse":
            case "listDiff":
                return input == 1;
            case "binCountWeighted":
            case "binCountClipped":
                return input == 0;
            case "barnesEdgeForces":
            case "barnesHutSymmetrize":
                return input < 2;
            case "rollTensorAxes":
                return input > 0;
            case "barnesHutGains":
                return input > 0;
            case "polygamma":
                return input == 0;
            case "matrixBandPartDynamic":
                return input > 0;
            case "unique":
            case "uniqueWithCounts":
            case "digamma":
            case "lgamma":
            case "solve":
            case "solveAdjoint":
            case "triangularLower":
            case "triangularUpper":
            case "triangularLowerAdjoint":
            case "triangularUpperAdjoint":
            case "logdet":
            case "matrixBandPart":
            case "winPart":
            case "winUnpart":
            case "knnMinDistance":
            case "parallelConcat":
            case "rollLinear":
            case "rollIntegerAxes":
            case "oneMinus":
            case "timesOneMinus":
            case "setRange":
            case "setRangeWide":
            case "lu":
            case "luPivoted":
            case "adjustContrast":
            case "adjustContrastFixed":
            case "adjustHue":
            case "adjustSaturation":
            case "adjustSaturationClipped":
            case "bitcastDouble":
            case "leastSquares":
            case "leastSquaresQR":
            case "leastSquaresRegularized":
            case "rgbToGrayscale":
            case "rgbToYiq":
            case "rgbToYuv":
            case "yiqToRgb":
            case "yuvToRgb":
            case "rgbToHsv":
            case "hsvToRgb0":
            case "hsvToRgb1":
            case "hsvToRgb2":
            case "hsvToRgb3":
            case "hsvToRgb4":
            case "hsvToRgb5":
                return false;
            default:
                return true;
        }
    }

    // A separate smooth term keeps floating sources on the differentiated path even when an
    // op has only boolean/integer outputs. It does not alter that op's numerical derivative.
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

        SDVariable variable(String name, double... values) {
            SDVariable v = sd.var(name, Nd4j.createFromArray(values));
            anchors.add(v);
            return v;
        }
    }

    private static Fixture fixture(String name) {
        Fixture f = new Fixture();
        SameDiff sd = f.sd;
        SDVariable x = f.variable("x", 0.3, 1.2, 2.6);
        switch (name) {
            case "oneMinus":
                f.op = new OneMinus(sd, x, false);
                break;
            case "timesOneMinus":
                f.op = new TimesOneMinus(sd, x, false);
                break;
            case "setRange":
            case "setRangeWide":
                f.op = new SetRange(sd, x, false, name.endsWith("Wide") ? -1.0 : 0.0, name.endsWith("Wide") ? 2.0 : 1.0);
                break;
            case "eps":
                f.op = new Eps(sd, x, f.variable("other", 0.8, 1.1, 3.0), new Object[]{1e-6});
                break;
            case "rollLinear":
                f.op = new Roll(sd, x, 2);
                break;
            case "rollTensorAxes":
                f.op = new Roll(sd, x.reshape(1, 3), sd.constant(Nd4j.createFromArray(1L)),
                        sd.constant(Nd4j.createFromArray(-1L)));
                break;
            case "rollIntegerAxes":
                Roll roll = new Roll(sd, f.variable("matrix", 0.2, 0.7, 0.4, 0.9, 0.3, 0.6).reshape(2, 3));
                roll.addIArgument(1, 0, 1);
                f.op = roll;
                break;
            case "histogram":
                f.op = new Histogram(sd, x, 3);
                break;
            case "bitsHammingDistance":
                f.op = new BitsHammingDistance(sd, x.castTo(DataType.INT64), sd.constant(Nd4j.createFromArray(1L, 2L, 3L)));
                break;
            case "parallelConcat":
                f.op = new ParallelConcat(sd, x.reshape(1, 3), f.variable("right", 0.6, 0.9, -0.4).reshape(1, 3));
                break;
            case "spTreeCell":
                f.op = new SpTreeCell(sd, f.variable("corner", 0.0, 0.0, 0.0), f.variable("width", 4.0, 4.0, 4.0), x, 3);
                break;
            case "knnMinDistance":
                f.op = new KnnMinDistance(sd, x, f.variable("low", 0.5, 0.5, 0.5),
                        f.variable("high", 2.0, 2.0, 2.0));
                break;
            case "lu":
            case "luPivoted":
                f.op = new Lu(sd, name.endsWith("Pivoted")
                        ? f.variable("matrix", 0.4, 1.3, 3.2, 2.1).reshape(2, 2)
                        : f.variable("matrix", 3.1, 0.2, 0.4, 2.2).reshape(2, 2));
                break;
            case "barnesEdgeForces":
                f.op = new BarnesEdgeForces(sd, sd.constant(Nd4j.createFromArray(0, 1, 2)),
                        sd.constant(Nd4j.createFromArray(1, 0)), f.variable("values", 0.6, 0.8),
                        f.variable("positions", 0.2, -0.1, 0.9, 0.6).reshape(2, 2), 2);
                break;
            case "barnesHutSymmetrize":
                f.op = new BarnesHutSymmetrize(sd, sd.constant(Nd4j.createFromArray(0, 1, 2)),
                        sd.constant(Nd4j.createFromArray(1, 0)), f.variable("values", 0.6, 0.8), 2);
                break;
            case "adjustContrast":
            case "adjustContrastFixed":
                SDVariable contrastInput = f.variable("image", 0.2, 0.7, 0.4, 0.9, 0.3, 0.6).reshape(1, 2, 3);
                f.op = name.equals("adjustContrast") ? new AdjustContrast(sd, contrastInput, f.variable("factor", 0.7))
                        : new AdjustContrast(sd, contrastInput, 0.7);
                break;
            case "adjustHue":
                f.op = new AdjustHue(sd, f.variable("image", 0.2, 0.7, 0.4, 0.9, 0.3, 0.6).reshape(1, 2, 3),
                        f.variable("delta", 0.07));
                break;
            case "adjustSaturation":
            case "adjustSaturationClipped":
                f.op = new AdjustSaturation(sd, f.variable("image", 0.2, 0.7, 0.4, 0.9, 0.3, 0.6).reshape(1, 2, 3),
                        f.variable("factor", name.endsWith("Clipped") ? 2.0 : 0.8));
                break;
            case "barnesHutGains":
                f.op = new BarnesHutGains(sd, x, f.variable("grad", -0.6, 0.7, -0.8),
                        f.variable("epsilon", 0.4, 0.3, -0.9));
                break;
            case "compareAndBitpack":
                f.op = new CompareAndBitpack(sd, f.variable("values", 0.2, 0.7, 0.3, 0.9, 1.3, -0.4, 0.1, 1.1),
                        f.variable("threshold", 0.5));
                break;
            case "toggleBits":
                f.op = new ToggleBits(sd, x.castTo(DataType.INT64));
                break;
            case "bitcast":
            case "bitcastDouble":
                f.op = new BitCast(sd, x, name.equals("bitcast") ? DataType.INT64 : DataType.DOUBLE);
                break;
            case "leastSquares":
            case "leastSquaresQR":
            case "leastSquaresRegularized":
                f.op = new Lstsq(sd, f.variable("matrix", 1.2, 0.1, -0.3, 1.4, 0.4, 0.6).reshape(3, 2),
                        f.variable("rhs", 0.7, -0.2, 1.1).reshape(3, 1),
                        name.endsWith("Regularized") ? 0.2 : 0.0, !name.endsWith("QR"));
                break;
            case "rgbToGrayscale":
                f.op = new RgbToGrayscale(sd, x.reshape(1, 1, 3));
                break;
            case "rgbToYiq":
                f.op = new RgbToYiq(sd, x.reshape(1, 1, 3));
                break;
            case "rgbToYuv":
                f.op = new RgbToYuv(sd, x.reshape(1, 1, 3));
                break;
            case "yiqToRgb":
                f.op = new YiqToRgb(sd, x.reshape(1, 1, 3));
                break;
            case "yuvToRgb":
                f.op = new YuvToRgb(sd, x.reshape(1, 1, 3));
                break;
            case "rgbToHsv":
                f.op = new RgbToHsv(sd, x.reshape(1, 1, 3));
                break;
            case "hsvToRgb0":
            case "hsvToRgb1":
            case "hsvToRgb2":
            case "hsvToRgb3":
            case "hsvToRgb4":
            case "hsvToRgb5":
                int sector = name.charAt(name.length() - 1) - '0';
                f.op = new HsvToRgb(sd, f.variable("hsv", (sector + 0.4) / 6.0, 0.7, 0.8).reshape(1, 1, 3));
                break;
            case "digamma":
                f.op = new Digamma(sd, x);
                break;
            case "lgamma":
                f.op = new Lgamma(sd, x);
                break;
            case "polygamma":
                f.op = new Polygamma(sd, sd.constant(Nd4j.createFromArray(1.0, 2.0, 3.0)), x);
                break;
            case "tri":
                f.op = new Tri(sd, DataType.DOUBLE, 2, 3, 0);
                break;
            case "solve":
            case "solveAdjoint":
                f.op = new LinearSolve(sd, f.variable("matrix", 3.1, 0.2, -0.4, 2.2).reshape(2, 2),
                        f.variable("rhs", 0.7, -0.2, 1.1, 0.6).reshape(2, 2), name.endsWith("Adjoint"));
                break;
            case "triangularLower":
            case "triangularUpper":
            case "triangularLowerAdjoint":
            case "triangularUpperAdjoint":
                f.op = new TriangularSolve(sd, f.variable("matrix", 3.1, 0.2, -0.4, 2.2).reshape(2, 2),
                        f.variable("rhs", 0.7, -0.2, 1.1, 0.6).reshape(2, 2),
                        name.contains("Lower"), name.endsWith("Adjoint"));
                break;
            case "logdet":
                f.op = new Logdet(sd, f.variable("matrix", 3.1, 0.2, 0.4, 2.2).reshape(2, 2));
                break;
            case "matrixBandPart":
                f.op = new MatrixBandPart(sd, f.variable("matrix", 0.3, 0.5, 0.8, 1.1).reshape(2, 2), -1, 0);
                break;
            case "matrixBandPartDynamic":
                f.op = new MatrixBandPart(sd, f.variable("matrix", 0.3, 0.5, 0.8, 1.1).reshape(2, 2),
                        sd.constant(-1L), sd.constant(0L));
                break;
            case "winPart":
                f.op = new WinPart(sd, f.variable("image", 0.3, 0.5, 0.8, 1.1, 1.4, 1.7, 2.1, 2.4)
                        .reshape(1, 2, 4, 1), 2);
                break;
            case "winUnpart":
                f.op = new WinUnpart(sd, f.variable("windows", 0.3, 0.5, 0.8, 1.1, 1.4, 1.7, 2.1, 2.4)
                        .reshape(2, 2, 2, 1), 2, 2, 4);
                break;
            case "nthElement":
            case "nthElementReverse":
                boolean reverse = name.equals("nthElementReverse");
                f.op = new NthElement(sd, x, sd.constant(reverse ? 0 : 1), reverse);
                break;
            case "unique":
                f.op = new Unique(sd, x);
                break;
            case "uniqueWithCounts":
                f.op = new UniqueWithCounts(sd, x);
                break;
            case "listDiff":
                // Disjoint sets avoid the equality boundary where the output length changes.
                f.op = new ListDiff(sd, x, f.variable("excluded", 7.5));
                break;
            case "binCountWeighted":
                f.op = new BinCount(sd, sd.constant(Nd4j.createFromArray(0, 2, 2)), x, null, null, DataType.DOUBLE);
                break;
            case "binCountClipped":
                f.op = new BinCount(sd, sd.constant(Nd4j.createFromArray(0, 2, 2)), x, 2, 2, DataType.DOUBLE);
                break;
            case "binCountUnweighted":
                f.op = new BinCount(sd, x.castTo(DataType.INT), null, null, null, DataType.INT);
                break;
            case "histogramFixedWidth":
                f.op = new HistogramFixedWidth(sd, x, sd.constant(Nd4j.createFromArray(0.0, 4.0)), sd.constant(4));
                break;
            case "inTopK":
                f.op = new InTopK(sd, x.reshape(1, 3), sd.constant(Nd4j.createFromArray(2)), 2);
                break;
            case "isNumericTensor":
                f.op = new IsNumericTensor(sd, x);
                break;
            case "assert":
                f.op = new Assert(sd, x.sum().gt(0.0));
                break;
            case "broadcastDynamicShape":
                f.op = new BroadcastDynamicShape(sd, x.castTo(DataType.INT).add(1), sd.constant(Nd4j.createFromArray(1, 1, 1)));
                break;
            case "shiftBits":
                f.op = new ShiftBits(sd, x.castTo(DataType.INT), sd.constant(1));
                break;
            case "rShiftBits":
                f.op = new RShiftBits(sd, x.castTo(DataType.INT), sd.constant(1));
                break;
            case "cyclicShiftBits":
                f.op = new CyclicShiftBits(sd, x.castTo(DataType.INT), sd.constant(1));
                break;
            case "cyclicRShiftBits":
                f.op = new CyclicRShiftBits(sd, x.castTo(DataType.INT), sd.constant(1));
                break;
            case "bitwiseAnd":
                f.op = new BitwiseAnd(sd, x.castTo(DataType.INT), sd.constant(3));
                break;
            case "bitwiseOr":
                f.op = new BitwiseOr(sd, x.castTo(DataType.INT), sd.constant(3));
                break;
            case "bitwiseXor":
                f.op = new BitwiseXor(sd, x.castTo(DataType.INT), sd.constant(3));
                break;
            case "choice":
                // The categorical sampler's trainable distribution parameters are probabilities.
                f.op = new Choice(sd, sd.constant(Nd4j.createFromArray(0.3, 1.2, 2.6)),
                        f.variable("probabilities", 0.2, 0.3, 0.5));
                break;
            case "binomialDistributionEx":
                SDVariable probabilities = f.variable("probabilities", 0.2, 0.4, 0.6);
                f.op = new BinomialDistributionEx(sd, x, probabilities, 3);
                break;
            default:
                throw new IllegalArgumentException(name);
        }
        return f;
    }
}
