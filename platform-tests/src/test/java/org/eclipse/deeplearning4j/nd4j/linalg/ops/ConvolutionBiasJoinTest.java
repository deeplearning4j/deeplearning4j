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
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Forward convolutions (conv1d, conv2d, conv3dnew, depthwise_conv2d, sconv2d, deconv2d, deconv3d, pointwise_conv2d)
 * with a bias, or sconv2d pointwise weights, wider than the product of the data and the weights. The output used to be
 * typed by that product alone (or FLOAT32 for the quantized pair), and the body added the bias in the output's type,
 * so a wider bias was narrowed: INT32 data and weights with a FLOAT bias truncated into an INT32 output, and a FLOAT
 * bias was rounded to HALF before it was added to a HALF product.
 * <ul>
 *   <li>A floating product keeps its type (helpers::convolutionOutputType): the GraphOptimizer's default fp16 weight
 *   pass makes the weights HALF and keeps the bias FLOAT32 (QuantizationOptimizations.QuantizeConstantsToFP16), so a
 *   new output type would cascade through every optimized graph. The body computes in the wider type, adds the bias at
 *   its own precision and rounds into the output once (convolution_compute_target.h).</li>
 *   <li>A non-floating product joins every further operand, so a FLOAT bias makes the INT32 output FLOAT.</li>
 *   <li>The quantized pair keeps its FLOAT32 contract (a bias of another type is its typed rejection,
 *   QuantizedConvolutionParityTest's).</li>
 * </ul>
 * Tests:
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryTriple}: for every Java class, calculateOutputDataTypes equals the dtype the
 *   native shape function gives the output, for every triple of operand dtypes (operand 0 the first, operand 1 the
 *   second, every other operand the third). Shape functions only.</li>
 *   <li>{@link #widerOperandsWidenTheOutput}: the data and weights are integers in [-2, 1], and the bias is
 *   {@value #BIAS}, which HALF rounds to 1024. A bias narrowed before the add therefore moves every odd product sum
 *   (1025 instead of 1026, 1023 instead of 1023.5), while one added in FLOAT and rounded once does not. The output
 *   has the expected type and equals, bit for bit, the same op on the same operands cast to the compute type, rounded
 *   to the output type. Two cases per op are controls that the fix leaves unchanged.</li>
 * </ul>
 * Native only: the lane convolution schedules decline a bias whose type is not the output's, which this test does not
 * reach.
 *
 * <p>Expected before the fix: RED on "HALF product, FLOAT bias" (the narrowed bias moves the values) and on "INT32
 * product, FLOAT bias" (an INT32 output), GREEN on the rest. With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class ConvolutionBiasJoinTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    /** Every bias element: exact in FLOAT, rounded to 1024 in HALF (a tie, to even). */
    private static final double BIAS = 1024.5;

    /** Builds the op's Java class over graph placeholders, one per operand. */
    private interface JavaOp {
        DynamicCustomOp build(SameDiff sd, SDVariable[] in);
    }

    private static final class Op {
        final String name;
        final long[][] shapes;
        /** Whether the op admits integer weights, so the INT32 case applies. */
        final boolean integerWeights;
        /** Null for an op without a Java class (pointwise_conv2d), which then states its own I-arguments. */
        final JavaOp java;
        final long[] iArgs;

        Op(String name, long[][] shapes, boolean integerWeights, JavaOp java, long[] iArgs) {
            this.name = name;
            this.shapes = shapes;
            this.integerWeights = integerWeights;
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

    /**
     * An execution case: every operand's type, the output's expected type, and the type the op computes in before its
     * one rounding into the output.
     */
    private static final class Case {
        final String label;
        final DataType[] types;
        final DataType expected;
        final DataType compute;

        Case(String label, DataType[] types, DataType expected, DataType compute) {
            this.label = label;
            this.types = types;
            this.expected = expected;
            this.compute = compute;
        }
    }

    private static Conv2DConfig conv() {
        return Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).build();
    }

    private static DeConv2DConfig deconv() {
        return DeConv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1).build();
    }

    private static Conv1DConfig conv1d() {
        return Conv1DConfig.builder().k(2).s(1).p(0).d(1).paddingMode(PaddingMode.VALID)
                .dataFormat(Conv1DConfig.NCW).build();
    }

    private static Conv3DConfig conv3d() {
        return Conv3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).biasUsed(true).dataFormat(Conv3DConfig.NCDHW).build();
    }

    private static DeConv3DConfig deconv3d() {
        return DeConv3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .dataFormat(DeConv3DConfig.NCDHW).build();
    }

    // NCHW data [1, 2, 4, 4], kernel 2x2, stride 1, no padding, as the KernelSpec samples; each with a bias of one
    // element per output channel. conv2d weights [kH, kW, iC, oC] (oC 3); depthwise [kH, kW, iC, mC] (mC 3, 6 output
    // channels); sconv2d depthwise weights as depthwise, pointwise [1, 1, 6, 4] (4 output channels); deconv2d
    // [kH, kW, oC, iC] (oC 3); pointwise_conv2d [1, 1, iC, oC]. conv1d NCW [1, 2, 5] with [kW, iC, oC] = [2, 2, 3].
    // conv3dnew NCDHW [1, 2, 3, 3, 3] with [kD, kH, kW, iC, oC]; deconv3d with [kD, kH, kW, oC, iC].
    private static List<Op> ops() {
        return Arrays.asList(
                new Op("conv1d", new long[][] {{1, 2, 5}, {2, 2, 3}, {3}}, false,
                        (sd, in) -> new Conv1D(sd, in[0], in[1], in[2], conv1d()), null),
                new Op("conv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {3}}, true,
                        (sd, in) -> new Conv2D(sd, in[0], in[1], in[2], conv()), null),
                new Op("conv3dnew", new long[][] {{1, 2, 3, 3, 3}, {2, 2, 2, 2, 3}, {3}}, false,
                        (sd, in) -> new Conv3D(sd, in[0], in[1], in[2], conv3d()), null),
                new Op("depthwise_conv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}}, true,
                        (sd, in) -> new DepthwiseConv2D(sd, in[0], in[1], in[2], conv()), null),
                new Op("sconv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 2, 3}, {1, 1, 6, 4}, {4}}, true,
                        (sd, in) -> new SConv2D(sd, in[0], in[1], in[2], in[3], conv()), null),
                new Op("deconv2d", new long[][] {{1, 2, 4, 4}, {2, 2, 3, 2}, {3}}, true,
                        (sd, in) -> new DeConv2D(sd, in[0], in[1], in[2], deconv()), null),
                new Op("deconv3d", new long[][] {{1, 2, 3, 3, 3}, {2, 2, 2, 3, 2}, {3}}, false,
                        (sd, in) -> new DeConv3D(sd, in[0], in[1], in[2], deconv3d()), null),
                new Op("pointwise_conv2d", new long[][] {{1, 2, 4, 4}, {1, 1, 2, 3}, {3}}, true, null, new long[0]));
    }

    /** operand 0 `data`, operand 1 `weights`, every other operand `rest`. */
    private static DataType[] types(Op op, DataType data, DataType weights, DataType rest) {
        DataType[] types = new DataType[op.shapes.length];
        for (int i = 0; i < types.length; i++) types[i] = i == 0 ? data : i == 1 ? weights : rest;
        return types;
    }

    private static List<Case> cases(Op op) {
        List<Case> cases = new ArrayList<>();
        // A floating product keeps its type; the wider bias (and, for sconv2d, the wider pointwise weights) is computed
        // in FLOAT and rounded into the HALF output once.
        cases.add(new Case("HALF product, FLOAT bias", types(op, DataType.HALF, DataType.HALF, DataType.FLOAT),
                DataType.HALF, DataType.FLOAT));
        // A non-floating product joins the bias.
        if (op.integerWeights)
            cases.add(new Case("INT32 product, FLOAT bias", types(op, DataType.INT, DataType.INT, DataType.FLOAT),
                    DataType.FLOAT, DataType.FLOAT));
        if (op.name.equals("sconv2d"))
            cases.add(new Case("HALF depthwise product, FLOAT pointwise",
                    new DataType[] {DataType.HALF, DataType.HALF, DataType.FLOAT, DataType.HALF}, DataType.HALF,
                    DataType.FLOAT));
        // controls: no operand wider than the product, so the op computes in the output's own type
        cases.add(new Case("control FLOAT product, HALF bias", types(op, DataType.FLOAT, DataType.FLOAT, DataType.HALF),
                DataType.FLOAT, DataType.FLOAT));
        cases.add(new Case("control HALF throughout", types(op, DataType.HALF, DataType.HALF, DataType.HALF),
                DataType.HALF, DataType.HALF));
        return cases;
    }

    private static Built build(Op op) {
        if (op.java == null) return new Built(null, op.iArgs, new double[0], new boolean[0]);
        SameDiff sd = SameDiff.create();
        SDVariable[] in = new SDVariable[op.shapes.length];
        for (int i = 0; i < in.length; i++) in[i] = sd.placeHolder("in" + i, DataType.FLOAT, op.shapes[i]);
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
            operands[i] = arrays[i][i == 0 ? a : i == 1 ? b : c];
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
    public void widerOperandsWidenTheOutput(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            Built built = build(op);
            for (Case c : cases(op)) checkCase(op, built, c, failures);
        }
        report(failures, "convolution output dtype failures");
    }

    private static void checkCase(Op op, Built built, Case c, List<String> failures) {
        Nd4j.getRandom().setSeed(12345);
        String context = op.name + " " + c.label + " " + Arrays.toString(c.types);
        int n = op.shapes.length;
        INDArray[] operands = new INDArray[n];
        INDArray[] oracleOperands = new INDArray[n];
        for (int i = 0; i < n; i++) {
            // The data and the weights: integers in [-2, 1], exact in every type here, and so is every product and sum
            // of these shapes. The bias, the last operand: BIAS in its own type (1024 in HALF).
            INDArray values = i == n - 1
                    ? Nd4j.create(DataType.FLOAT, op.shapes[i]).assign(BIAS)
                    : Nd4j.rand(DataType.FLOAT, op.shapes[i]).muli(4).subi(2).castTo(DataType.INT);
            operands[i] = values.castTo(c.types[i]);
            // The operand as the op received it, exactly, in the compute type.
            oracleOperands[i] = operands[i].castTo(c.compute);
        }
        INDArray[] actual;
        INDArray[] oracle;
        try {
            actual = Nd4j.exec(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        try {
            oracle = Nd4j.exec(nativeOp(op.name, oracleOperands, built));
        } catch (RuntimeException e) {
            failures.add(context + " (oracle, " + c.compute + "): threw " + firstLine(e));
            return;
        }
        if (actual[0].dataType() != c.expected) {
            failures.add(context + ": output is " + actual[0].dataType() + ", expected " + c.expected);
            return;
        }
        // Computed in the compute type, rounded once to the output type.
        INDArray expected = oracle[0].castTo(c.expected);
        if (!actual[0].equalsWithEps(expected, 0.0))
            failures.add(context + ": output differs from the op computed in " + c.compute + " and rounded once to "
                    + c.expected);
    }

    private static void report(List<String> failures, String what) {
        if (failures.isEmpty()) return;
        int shown = Math.min(failures.size(), 80);
        fail(failures.size() + " " + what + " (first " + shown + "):\n"
                + String.join("\n", failures.subList(0, shown)));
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
