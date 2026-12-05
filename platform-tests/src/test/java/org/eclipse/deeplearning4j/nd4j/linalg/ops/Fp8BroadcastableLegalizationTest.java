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
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.Fp8Encoding;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Max;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Min;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * FP8 arithmetic of the broadcastable family. FP8 has no kernel in the fused, pairwise, scalar or broadcast type lists,
 * yet these ops admit it through ANY; DeclarableOp::execute's FP8 legalization widens every FP8 operand exactly to
 * FLOAT32 (the accumulator type), computes there and narrows an FP8 result once. The result is therefore
 * {@code fp8(float(x) op float(y))}, with the float functor's own pick and NaN rules and exactly one rounding.
 *
 * <p>The oracle widens the operands with the native cast (exact), runs the same op on FLOAT32 and narrows with
 * {@link Fp8Encoding}, which mirrors native's conversion independently of it. Codes compare bit for bit, NaN codes
 * included; a FLOAT output compares on its raw bits. Every layout path of the op body is reached: same-shape
 * contiguous (the fused kernel), strided views (pairwise), a scalar operand and a broadcast operand.
 *
 * <p>Expected state without DeclarableOp.cpp's Fp8BroadcastableGuard: RED, every case reporting "threw ... Unexpected
 * error with data type FLOAT8" (addContiguous_ and the pairwise/scalar/broadcast selectors have no FP8 instantiation).
 * With the guard: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8BroadcastableLegalizationTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /**
     * Scalar operand codes: 0x38 (1.0 in E4M3, 0.5 in E5M2), 0x01 (the smallest subnormal of either), 0x80 (-0) and 0xB9
     * (-1.125 in E4M3, -0.625 in E5M2).
     */
    private static final int[] SCALAR_CODES = {0x38, 0x01, 0x80, 0xB9};

    private enum Op {
        ADD, SUB, MUL, DIV, RSUB, RDIV, SQUARED_DIFFERENCE, MAX, MIN
    }

    private enum Layout {
        CONTIGUOUS, STRIDED_VIEW, SCALAR, BROADCAST
    }

    /**
     * FP8_OUT: FP8 operands into an FP8 output. FLOAT_OUT: an FP8 x and a FLOAT y into a FLOAT output.
     * FLOAT_IN_FP8_OUT: FLOAT operands into an FP8 output.
     */
    private enum Output {
        FP8_OUT, FLOAT_OUT, FLOAT_IN_FP8_OUT
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fp8ArithmeticIsFloatComputeWithOneRoundingAtTheStore(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (Op op : Op.values()) {
                for (Layout layout : Layout.values()) {
                    for (Output output : Output.values()) {
                        if (layout == Layout.SCALAR) {
                            for (int scalarCode : SCALAR_CODES)
                                checkCase(type, op, layout, output, scalarCode, failures);
                        } else {
                            checkCase(type, op, layout, output, -1, failures);
                        }
                    }
                }
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " FP8 legalization mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkCase(DataType type, Op op, Layout layout, Output output, int scalarCode,
                                  List<String> failures) {
        String context = type + " " + op + " " + layout + " " + output + (scalarCode >= 0
                ? String.format(" y=0x%02x", scalarCode) : "");
        INDArray[] operands = operands(type, layout, output, scalarCode);
        INDArray x = operands[0];
        INDArray y = operands[1];
        DataType zType = output == Output.FLOAT_OUT ? DataType.FLOAT : type;
        INDArray z;
        INDArray zBase;
        if (layout == Layout.STRIDED_VIEW) {
            zBase = Nd4j.create(zType, x.length(), 2);
            z = zBase.getColumn(0);
        } else {
            zBase = Nd4j.create(zType, x.shape());
            z = zBase;
        }
        try {
            Nd4j.exec(opOf(op, x, y, z));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }

        INDArray xf = x.dataType() == DataType.FLOAT ? x.dup() : x.castTo(DataType.FLOAT);
        INDArray yf = y.dataType() == DataType.FLOAT ? y.dup() : y.castTo(DataType.FLOAT);
        INDArray expected = Nd4j.create(DataType.FLOAT, x.shape());
        Nd4j.exec(opOf(op, xf, yf, expected));
        float[] expectedFloats = expected.reshape(expected.length()).toFloatVector();

        crossCheckFloatOracle(context, op, xf, yf, expectedFloats, failures);

        INDArray actual = z.dup().reshape(z.length());
        if (zType == DataType.FLOAT) {
            float[] actualFloats = actual.toFloatVector();
            for (int i = 0; i < expectedFloats.length; i++) {
                if (Float.floatToRawIntBits(expectedFloats[i]) != Float.floatToRawIntBits(actualFloats[i])) {
                    failures.add(String.format("%s [%d]: expected 0x%08x (%s) got 0x%08x (%s)", context, i,
                            Float.floatToRawIntBits(expectedFloats[i]), expectedFloats[i],
                            Float.floatToRawIntBits(actualFloats[i]), actualFloats[i]));
                }
            }
            return;
        }
        int[] actualCodes = codesOf(actual);
        for (int i = 0; i < expectedFloats.length; i++) {
            int expectedCode = Fp8Encoding.encode(type, (double) expectedFloats[i]) & 0xFF;
            if (expectedCode != actualCodes[i]) {
                failures.add(String.format("%s [%d]: fp8(float op) = %s -> code 0x%02x, got 0x%02x", context, i,
                        expectedFloats[i], expectedCode, actualCodes[i]));
            }
        }
        // The strided output's other column is never written.
        if (layout == Layout.STRIDED_VIEW) {
            int[] untouched = codesOf(zBase.getColumn(1).dup().reshape(x.length()));
            for (int i = 0; i < untouched.length; i++) {
                if (untouched[i] != 0) {
                    failures.add(String.format("%s: wrote outside the strided output view at row %d (code 0x%02x)",
                            context, i, untouched[i]));
                    break;
                }
            }
        }
    }

    /** Native FLOAT32 against Java float arithmetic on the decoded codes: the oracle above is not circular. */
    private static void crossCheckFloatOracle(String context, Op op, INDArray xf, INDArray yf, float[] nativeFloats,
                                              List<String> failures) {
        if (op == Op.MAX || op == Op.MIN || op == Op.SQUARED_DIFFERENCE) return;
        float[] xs = xf.reshape(xf.length()).toFloatVector();
        float[] ys = yf.reshape(yf.length()).toFloatVector();
        long[] shape = xf.shape();
        long columns = shape.length == 2 ? shape[1] : 1;
        for (int i = 0; i < nativeFloats.length; i++) {
            float a = xs[i];
            float b = ys.length == 1 ? ys[0] : ys.length == xs.length ? ys[i] : ys[(int) (i % columns)];
            float java;
            switch (op) {
                case ADD: java = a + b; break;
                case SUB: java = a - b; break;
                case MUL: java = a * b; break;
                case DIV: java = a / b; break;
                case RSUB: java = b - a; break;
                case RDIV: java = b / a; break;
                default: throw new IllegalArgumentException("unhandled " + op);
            }
            if (Float.isNaN(java) && Float.isNaN(nativeFloats[i])) continue;
            if (Float.floatToRawIntBits(java) != Float.floatToRawIntBits(nativeFloats[i])) {
                failures.add(String.format("%s [%d]: FLOAT32 oracle %s disagrees with Java float %s for %s, %s",
                        context, i, nativeFloats[i], java, a, b));
            }
        }
    }

    private static INDArray[] operands(DataType type, Layout layout, Output output, int scalarCode) {
        int[] xCodes = allCodes();
        int[] yCodes = rotated(allCodes(), 37);
        INDArray x;
        INDArray y;
        switch (layout) {
            case CONTIGUOUS:
                x = fromCodes(type, xCodes);
                y = fromCodes(type, yCodes);
                break;
            case STRIDED_VIEW: {
                // Column 0 of a [256, 2] array: a stride-2 view; column 1 holds 1.0 codes nothing may read.
                x = fromCodes(type, interleaved(xCodes, 0x38)).reshape('c', xCodes.length, 2);
                y = fromCodes(type, interleaved(yCodes, 0x38)).reshape('c', yCodes.length, 2);
                if (output == Output.FLOAT_IN_FP8_OUT) {
                    x = x.castTo(DataType.FLOAT);
                    y = y.castTo(DataType.FLOAT);
                } else if (output == Output.FLOAT_OUT) {
                    y = y.castTo(DataType.FLOAT);
                }
                return new INDArray[] {x.getColumn(0), y.getColumn(0)};
            }
            case SCALAR:
                x = fromCodes(type, xCodes);
                y = fromCodes(type, new int[] {scalarCode});
                break;
            case BROADCAST: {
                int[] row = new int[16];
                System.arraycopy(yCodes, 0, row, 0, 16);
                x = fromCodes(type, xCodes).reshape('c', 16, 16);
                y = fromCodes(type, row);
                break;
            }
            default:
                throw new IllegalArgumentException("unhandled " + layout);
        }
        if (output == Output.FLOAT_IN_FP8_OUT) {
            x = x.castTo(DataType.FLOAT);
            y = y.castTo(DataType.FLOAT);
        } else if (output == Output.FLOAT_OUT) {
            y = y.castTo(DataType.FLOAT);
        }
        return new INDArray[] {x, y};
    }

    private static CustomOp opOf(Op op, INDArray x, INDArray y, INDArray z) {
        switch (op) {
            case ADD: return new AddOp(x, y, z);
            case SUB: return new SubOp(x, y, z);
            case MUL: return new MulOp(x, y, z);
            case DIV: return new DivOp(x, y, z);
            case RSUB: return new RSubOp(x, y, z);
            case RDIV: return new RDivOp(x, y, z);
            case SQUARED_DIFFERENCE: return new SquaredDifferenceOp(x, y, z);
            case MAX: return new Max(x, y, z);
            case MIN: return new Min(x, y, z);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    /**
     * The assign op into an FP8 output from an operand of another dtype: the operand converts into the output's FP8
     * type (NDArray::cast, whose FP8 targets INC-876c799c9975 added) and the op then copies storage, so every code is
     * the conversion of the source-typed value. Both forms: one input (z = x), and two inputs with y broadcast over an
     * FP8 x of shape [2, n]. The oracle is {@link Fp8Encoding#encode} of the value the source array holds.
     *
     * <p>Expected state before the widening: RED, every case reporting "ASSIGN OP: an FP8 output copies storage and
     * needs its dtype for every operand". After: GREEN on nd4j-native and nd4j-cuda-12.9.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void assignConvertsAnOperandOfAnotherDtypeIntoAnFp8Output(Nd4jBackend backend) {
        // 500 saturates in E4M3; 3e-3 lies in E4M3's subnormal range (a normal E5M2 value); 0.3 and 1.125 are inexact
        // in E5M2.
        double[] values = {1.0, 1.125, -1.0, 0.3, 448.0, 500.0, -0.0, 3.0e-3};
        DataType[] sources = {DataType.FLOAT, DataType.HALF, DataType.DOUBLE, DataType.INT32, DataType.BOOL};
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (DataType source : sources) {
                INDArray y = Nd4j.createFromArray(values).castTo(source);
                int[] expected = new int[values.length];
                for (int i = 0; i < values.length; i++)
                    expected[i] = Fp8Encoding.encode(type, y.getDouble(i)) & 0xFF;

                String single = type + " assign(" + source + ")";
                try {
                    INDArray z = Nd4j.create(type, values.length);
                    // assign declares two inputs: assign(y, y) is the copy z = y.
                    Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(y, y).addOutputs(z).build());
                    compareCodes(single, expected, matrixCodes(z), failures);
                } catch (RuntimeException e) {
                    failures.add(single + ": threw " + firstLine(e));
                }

                String broadcast = type + " assign(" + type + "[2," + values.length + "], " + source + ")";
                try {
                    INDArray x = Nd4j.create(type, 2, values.length);
                    INDArray z = Nd4j.create(type, 2, values.length);
                    Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).addOutputs(z).build());
                    int[] rows = new int[2 * values.length];
                    for (int i = 0; i < rows.length; i++) rows[i] = expected[i % values.length];
                    compareCodes(broadcast, rows, matrixCodes(z), failures);
                } catch (RuntimeException e) {
                    failures.add(broadcast + ": threw " + firstLine(e));
                }
            }
        }
        if (!failures.isEmpty()) fail(failures.size() + " FP8 assign failures:\n" + String.join("\n", failures));
    }

    private static void compareCodes(String context, int[] expected, int[] actual, List<String> failures) {
        if (expected.length != actual.length) {
            failures.add(context + ": " + actual.length + " codes, expected " + expected.length);
            return;
        }
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i])
                failures.add(String.format("%s element %d: code 0x%02x, expected 0x%02x", context, i, actual[i],
                        expected[i]));
        }
    }

    /** Every code of an FP8 array of any rank, in C order, through a bit cast of its own shape. */
    private static int[] matrixCodes(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.shape());
        Nd4j.exec(new BitCast(fp8, DataType.INT8, bytes));
        int[] codes = bytes.reshape(bytes.length()).toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    private static int[] allCodes() {
        int[] codes = new int[256];
        for (int i = 0; i < 256; i++) codes[i] = i;
        return codes;
    }

    private static int[] rotated(int[] values, int by) {
        int[] out = new int[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[(i + by) % values.length];
        return out;
    }

    private static int[] interleaved(int[] codes, int filler) {
        int[] out = new int[codes.length * 2];
        for (int i = 0; i < codes.length; i++) {
            out[2 * i] = codes[i];
            out[2 * i + 1] = filler;
        }
        return out;
    }

    /** An FP8 array holding exactly the codes named, through a bit cast, never a conversion. */
    private static INDArray fromCodes(DataType type, int[] codes) {
        byte[] bytes = new byte[codes.length];
        for (int i = 0; i < codes.length; i++) bytes[i] = (byte) codes[i];
        INDArray array = Nd4j.create(type, codes.length);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array;
    }

    private static int[] codesOf(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(fp8, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    private static String firstLine(RuntimeException e) {
        String message = String.valueOf(e.getMessage());
        for (String line : message.split("\n")) {
            if (line.contains("Unexpected error") || line.contains("Exception")) return line.trim();
        }
        return message.split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
