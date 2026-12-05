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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2dDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3dBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Gradient and output dtypes of the nn/ convolution, upsampling and recurrent ops whose shape functions used to copy
 * one operand's type into a floating-only output, so that an integer operand failed output validation:
 * conv2d_bp, conv2d_input_bp, depthwise_conv2d_bp, sconv2d_bp, deconv2d_bp, upsampling2d_bp, upsampling3d_bp, sru_bp
 * and lstmLayer_bp. Gradient dtypes widen only: a gradient keeps the type its rule gave (gradO's for the convolution
 * and upsampling gradients, x's for sru_bp, its own operand's for lstmLayer_bp) whenever that type is floating; only a
 * non-floating one becomes the joined floating type of the op's value operands (sru_bp: sru's own value-input join),
 * and native converts the non-floating operands to it. Also covered: the forwards depthwise_conv2d, sconv2d and
 * deconv2d, whose integer pair gave an integer output that their floating-only mask rejected; they now admit it, as
 * conv2d does.
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryTriple}: for every Java class, calculateOutputDataTypes equals the dtype the
 *   native shape function gives each output, for every triple of operand dtypes (operand 0 the first, operand 1 the
 *   second, every other operand the third; lstmLayer_bp's sequence lengths keep INT64). Shape functions only.</li>
 *   <li>{@link #integerOperandsExecute}: every op runs on INT32 operands. A gradient has the default floating type
 *   (sru_bp: FLOAT32) and equals, bit for bit, the same op on the operands cast to it. A forward's integer pair gives
 *   an INT32 output equal to the DOUBLE computation cast to INT32. lstmLayer_bp's sequence-length gradient is zero.</li>
 *   <li>{@link #mixedFloatCallsKeepTheirTypes}: every backward op runs on FLOAT operands with one HALF (gradO; sru_bp:
 *   x; lstmLayer_bp: Wx) and keeps the dtypes it had: every gradient HALF, lstmLayer_bp's Wx gradient HALF and the
 *   rest FLOAT. A joined-type rule would have made them FLOAT.</li>
 * </ul>
 * Native only: on the oneDNN Graph lanes an integer gradO is a typed decline, which this test does not reach.
 *
 * <p>Expected before the fix: RED (integer operands rejected; Java and native disagreed on mixed floating types).
 * With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class NnGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    /** Builds the op's Java class over graph placeholders, one per operand. */
    private interface JavaOp {
        DynamicCustomOp build(SameDiff sd, SDVariable[] in);
    }

    private static final class Op {
        final String name;
        final long[][] shapes;
        final boolean forward;
        /** The gradients' type on INT32 operands (backward ops). */
        final DataType integerGradient;
        /** The position of an operand that is an index or a shape, not a value; -1 when there is none. */
        final int indexAt;
        final INDArray index;
        /** Null for an op without a Java class (conv2d_input_bp), which then states its own I-arguments. */
        final JavaOp java;
        final long[] iArgs;
        /**
         * The mixed-precision case: the operand made HALF while every other value operand is FLOAT (-1: none), and
         * whether every output then is HALF (otherwise only the output at that position, the rest FLOAT).
         */
        int mixedHalfAt = -1;
        boolean mixedAllHalf;

        Op mixed(int halfAt, boolean allHalf) {
            this.mixedHalfAt = halfAt;
            this.mixedAllHalf = allHalf;
            return this;
        }

        Op(String name, long[][] shapes, boolean forward, DataType integerGradient, int indexAt, INDArray index,
           JavaOp java, long[] iArgs) {
            this.name = name;
            this.shapes = shapes;
            this.forward = forward;
            this.integerGradient = integerGradient;
            this.indexAt = indexAt;
            this.index = index;
            this.java = java;
            this.iArgs = iArgs;
        }
    }

    /** An op's Java instance and the arguments the native call takes from it. */
    private static final class Built {
        final DynamicCustomOp java;
        final long[] iArgs;
        final double[] tArgs;
        final boolean[] bArgs;

        Built(DynamicCustomOp java, long[] iArgs, double[] tArgs, boolean[] bArgs) {
            this.java = java;
            this.iArgs = iArgs;
            this.tArgs = tArgs;
            this.bArgs = bArgs;
        }
    }

    private static Conv2DConfig conv() {
        return Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).build();
    }

    private static DeConv2DConfig deconv() {
        return DeConv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1).build();
    }

    private static LSTMLayerConfig lstm() {
        return LSTMLayerConfig.builder().lstmdataformat(LSTMDataFormat.TNS).directionMode(LSTMDirectionMode.FWD)
                .gateAct(LSTMActivations.SIGMOID).cellAct(LSTMActivations.TANH).outAct(LSTMActivations.TANH)
                .retFullSequence(true).retLastH(true).retLastC(true).cellClip(0).build();
    }

    private static Op forward(String name, long[][] shapes, JavaOp java) {
        return new Op(name, shapes, true, null, -1, null, java, null);
    }

    private static Op backward(String name, long[][] shapes, DataType integerGradient, JavaOp java) {
        return new Op(name, shapes, false, integerGradient, -1, null, java, null);
    }

    // NCHW data [1, 2, 4, 4], kernel 2x2, stride 1, no padding (oH = oW = 3). conv2d weights [kH, kW, iC, oC] with oC 3;
    // depthwise weights [kH, kW, iC, mC] with mC 3 (6 output channels); deconv2d weights [kH, kW, oC, iC] with oC 3
    // (oH = oW = 5). sru: bS 2, K 3, N 4. lstmLayer: TNS, T 4, bS 2, nIn 3, nOut 2, with a bias and sequence lengths.
    private static List<Op> ops() {
        DataType defaultFloat = Nd4j.defaultFloatingPointType();
        return Arrays.asList(
                forward("conv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {3}},
                        (sd, in) -> new Conv2D(sd, in[0], in[1], in[2], conv())),
                backward("conv2d_bp", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {3}, {1, 3, 3, 3}}, defaultFloat,
                        (sd, in) -> new Conv2DDerivative(sd, in, conv())).mixed(3, true),
                new Op("conv2d_input_bp", new long[][] {{4}, {2, 2, 2, 3}, {1, 3, 3, 3}}, false, defaultFloat, 0,
                        Nd4j.createFromArray(1, 2, 4, 4), null, new long[] {2, 2, 1, 1, 0, 0, 1, 1, 0}).mixed(2, true),
                forward("depthwise_conv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}},
                        (sd, in) -> new DepthwiseConv2D(sd, in[0], in[1], in[2], conv())),
                backward("depthwise_conv2d_bp", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}, {1, 6, 3, 3}},
                        defaultFloat, (sd, in) -> new DepthwiseConv2DBp(sd, in[0], in[1], in[2], in[3], conv())).mixed(3, true),
                forward("sconv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}},
                        (sd, in) -> new SConv2D(sd, in[0], in[1], null, in[2], conv())),
                backward("sconv2d_bp", new long[][] {{1, 2, 4, 4}, {1, 6, 3, 3}, {2, 2, 2, 3}, {6}}, defaultFloat,
                        (sd, in) -> new SConv2DDerivative(sd, in, conv())).mixed(1, true),
                forward("deconv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 3, 2}, {3}},
                        (sd, in) -> new DeConv2D(sd, in[0], in[1], in[2], deconv())),
                backward("deconv2d_bp", new long[][] {{1, 2, 4, 4}, {2, 2, 3, 2}, {3}, {1, 3, 5, 5}}, defaultFloat,
                        (sd, in) -> new DeConv2DDerivative(sd, in, deconv())).mixed(3, true),
                backward("upsampling2d_bp", new long[][] {{1, 2, 2, 2}, {1, 2, 4, 4}}, defaultFloat,
                        (sd, in) -> new Upsampling2dDerivative(sd, in[0], in[1], true)).mixed(1, true),
                backward("upsampling3d_bp", new long[][] {{1, 2, 2, 2, 2}, {1, 2, 4, 4, 4}}, defaultFloat,
                        (sd, in) -> new Upsampling3dBp(sd, in[0], in[1], true)).mixed(1, true),
                backward("sru_bp", new long[][] {{2, 3, 4}, {9, 3}, {6}, {2, 3}, {2, 3, 4}, {2, 3}, {2, 3, 4}},
                        DataType.FLOAT,
                        (sd, in) -> new SRUBp(sd, in[0], in[1], in[2], in[3], in[4], in[5], in[6])).mixed(0, true),
                new Op("lstmLayer_bp", new long[][] {{4, 2, 3}, {3, 8}, {2, 8}, {8}, {2}, {4, 2, 2}, {2, 2}, {2, 2}},
                        false, defaultFloat, 4, Nd4j.createFromArray(4L, 3L),
                        (sd, in) -> new LSTMLayerBp(sd, in[0], null, null, in[4],
                                LSTMLayerWeights.builder().weights(in[1]).rWeights(in[2]).bias(in[3]).build(), lstm(),
                                in[5], in[6], in[7]),
                        null).mixed(1, false));
    }

    private static Built build(Op op) {
        if (op.java == null) return new Built(null, op.iArgs, new double[0], new boolean[0]);
        SameDiff sd = SameDiff.create();
        SDVariable[] in = new SDVariable[op.shapes.length];
        for (int i = 0; i < in.length; i++)
            in[i] = sd.placeHolder("in" + i, i == op.indexAt ? op.index.dataType() : DataType.FLOAT, op.shapes[i]);
        DynamicCustomOp java = op.java.build(sd, in);
        return new Built(java, java.iArgs(), java.tArgs(), java.bArgs());
    }

    private static DynamicCustomOp nativeOp(String name, INDArray[] operands, Built built) {
        Double[] tArgs = new Double[built.tArgs.length];
        for (int i = 0; i < tArgs.length; i++) tArgs[i] = built.tArgs[i];
        return DynamicCustomOp.builder(name).addInputs(operands).addIntegerArguments(built.iArgs)
                .addFloatingPointArguments(tArgs).addBooleanArguments(built.bArgs).build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNativeOverEveryTriple(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            if (op.java == null) continue;
            Built built = build(op);
            // One array per (operand position, dtype), reused by every triple.
            INDArray[][] arrays = new INDArray[op.shapes.length][TYPES.length];
            for (int i = 0; i < op.shapes.length; i++) {
                if (i == op.indexAt) continue;
                for (int t = 0; t < TYPES.length; t++) arrays[i][t] = Nd4j.create(TYPES[t], op.shapes[i]);
            }
            for (int a = 0; a < TYPES.length; a++) {
                for (int b = 0; b < TYPES.length; b++) {
                    for (int c = 0; c < TYPES.length; c++) checkTriple(op, built, arrays, a, b, c, failures);
                }
            }
        }
        report(failures, "Java/native output dtype disagreements");
    }

    private static void checkTriple(Op op, Built built, INDArray[][] arrays, int a, int b, int c,
                                    List<String> failures) {
        int n = op.shapes.length;
        INDArray[] operands = new INDArray[n];
        List<DataType> types = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (i == op.indexAt) {
                operands[i] = op.index;
            } else {
                operands[i] = arrays[i][i == 0 ? a : i == 1 ? b : c];
            }
            types.add(operands[i].dataType());
        }
        String context = op.name + " " + types;
        List<DataBuffer> nativeShapes;
        try {
            nativeShapes = Nd4j.getExecutioner().calculateOutputShape(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(context + ": native shape function threw " + firstLine(e));
            return;
        }
        List<DataType> javaTypes;
        try {
            javaTypes = built.java.calculateOutputDataTypes(types);
        } catch (RuntimeException e) {
            failures.add(context + ": Java calculateOutputDataTypes threw " + firstLine(e));
            return;
        }
        if (javaTypes.size() != nativeShapes.size()) {
            failures.add(context + ": Java has " + javaTypes.size() + " outputs, native " + nativeShapes.size());
            return;
        }
        for (int k = 0; k < javaTypes.size(); k++) {
            DataType nativeType = Shape.dataType(nativeShapes.get(k).asLong());
            if (javaTypes.get(k) != nativeType)
                failures.add(context + ": output " + k + " Java " + javaTypes.get(k) + ", native " + nativeType);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerOperandsExecute(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) checkIntegerCall(op, build(op), failures);
        report(failures, "integer-operand failures");
    }

    /**
     * Widen only: a mixed-precision call accepted before keeps every gradient's dtype. Every value operand is FLOAT
     * but one HALF: gradO (the convolution and upsampling gradients, which every gradient follows), x (sru_bp, the
     * same), or Wx (lstmLayer_bp, whose gradient i follows operand i). The call executes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedFloatCallsKeepTheirTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            if (op.mixedHalfAt >= 0) checkMixedCall(op, build(op), failures);
        }
        report(failures, "mixed-precision dtype failures");
    }

    private static void checkMixedCall(Op op, Built built, List<String> failures) {
        Nd4j.getRandom().setSeed(12345);
        INDArray[] operands = new INDArray[op.shapes.length];
        for (int i = 0; i < operands.length; i++) {
            if (i == op.indexAt) {
                operands[i] = op.index;
                continue;
            }
            INDArray values = Nd4j.rand(DataType.FLOAT, op.shapes[i]).muli(4).subi(2);
            operands[i] = i == op.mixedHalfAt ? values.castTo(DataType.HALF) : values;
        }
        String context = op.name + " HALF operand " + op.mixedHalfAt;
        INDArray[] actual;
        try {
            actual = Nd4j.exec(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        for (int k = 0; k < actual.length; k++) {
            DataType expected = op.mixedAllHalf || k == op.mixedHalfAt ? DataType.HALF : DataType.FLOAT;
            if (actual[k].dataType() != expected)
                failures.add(context + ": output " + k + " is " + actual[k].dataType() + ", expected " + expected);
        }
    }

    private static void checkIntegerCall(Op op, Built built, List<String> failures) {
        Nd4j.getRandom().setSeed(12345);
        int n = op.shapes.length;
        // A forward's oracle computes in DOUBLE, which holds every integer sum here exactly; a backward op's oracle is
        // the same op on operands of the gradients' type, the call native makes after converting them.
        DataType oracleType = op.forward ? DataType.DOUBLE : op.integerGradient;
        DataType expected = op.forward ? DataType.INT32 : op.integerGradient;
        INDArray[] operands = new INDArray[n];
        INDArray[] oracleOperands = new INDArray[n];
        for (int i = 0; i < n; i++) {
            if (i == op.indexAt) {
                operands[i] = op.index;
                oracleOperands[i] = op.index;
                continue;
            }
            operands[i] = Nd4j.rand(DataType.FLOAT, op.shapes[i]).muli(4).subi(2).castTo(DataType.INT32);
            oracleOperands[i] = operands[i].castTo(oracleType);
        }
        INDArray[] actual;
        INDArray[] oracle;
        try {
            actual = Nd4j.exec(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(op.name + " INT32: threw " + firstLine(e));
            return;
        }
        try {
            oracle = Nd4j.exec(nativeOp(op.name, oracleOperands, built));
        } catch (RuntimeException e) {
            failures.add(op.name + " (oracle, " + oracleType + "): threw " + firstLine(e));
            return;
        }
        for (int k = 0; k < actual.length; k++) {
            if (actual[k].dataType() != expected) {
                failures.add(op.name + " INT32: output " + k + " is " + actual[k].dataType() + ", expected " + expected);
                continue;
            }
            INDArray reference = op.forward ? oracle[k].castTo(DataType.INT32) : oracle[k];
            if (!actual[k].equalsWithEps(reference, 0.0))
                failures.add(op.name + " INT32: output " + k + " differs from the " + oracleType + " call");
        }
        // lstmLayer_bp's sequence lengths are an index: their gradient, at the same position among the outputs, is zero.
        if ("lstmLayer_bp".equals(op.name) && actual.length > op.indexAt
                && actual[op.indexAt].amaxNumber().doubleValue() != 0.0)
            failures.add(op.name + " INT32: the sequence-length gradient is not zero");
    }

    private static void report(List<String> failures, String what) {
        if (failures.isEmpty()) return;
        int shown = Math.min(failures.size(), 80);
        fail(failures.size() + " " + what + " (first " + shown + "):\n" + String.join("\n", failures.subList(0, shown)));
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String head = String.valueOf(e.getMessage()).split("\n")[0];
        return root == e ? head : head + " <- " + String.valueOf(root.getMessage()).split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
