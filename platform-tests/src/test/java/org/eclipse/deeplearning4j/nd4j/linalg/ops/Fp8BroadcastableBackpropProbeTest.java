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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MinimumBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.DivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.ModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RSubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SquaredDifferenceBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SubBpOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Probe: the backward ops of the broadcastable family with FP8 operands. Their descriptors admit FP8 x and y through
 * ANY and their outputs are floating (an FP8 join gives FLOAT32, DataTypeUtils::accumulatorType), so an FP8 operand
 * must give exactly the gradients the same op gives the operands widened to FLOAT32 -- the widening is exact. Every
 * case that throws or differs is listed with its first error line, so each red's root is visible before any change.
 */
@NativeTag
public class Fp8BroadcastableBackpropProbeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    private enum BpOp {
        ADD(true, false), SUB(true, false), MUL(true, false), DIV(true, false), RSUB(true, true), RDIV(true, false),
        SQUARED_DIFFERENCE(true, true), FLOOR_DIV(true, true), FLOOR_MOD(false, false), MOD(false, false),
        MAXIMUM(true, true), MINIMUM(true, true);

        /** Whether the descriptor admits an FP8 eps (floormod_bp and mod_bp take eps ALL_FLOATS only). */
        final boolean fp8Eps;
        /** Whether the op's shape fn preserves each operand's own floating dtype (widenedOperandGradientShapes). */
        final boolean preservesOperandFloatType;

        BpOp(boolean fp8Eps, boolean preservesOperandFloatType) {
            this.fp8Eps = fp8Eps;
            this.preservesOperandFloatType = preservesOperandFloatType;
        }
    }

    private enum Layout {
        SAME_SHAPE, BROADCAST
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fp8OperandsGiveTheGradientsOfTheirFloatWidening(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (BpOp op : BpOp.values()) {
                for (Layout layout : Layout.values()) {
                    for (boolean fp8Eps : new boolean[] {true, false}) {
                        if (fp8Eps && !op.fp8Eps) continue;
                        checkCase(type, op, layout, fp8Eps, failures);
                    }
                }
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 80);
            fail(failures.size() + " FP8 backward mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkCase(DataType type, BpOp op, Layout layout, boolean fp8Eps, List<String> failures) {
        String context = type + " " + op + " " + layout + (fp8Eps ? " eps=FP8" : " eps=FLOAT");
        int[] xCodes = allCodes();
        int[] yCodes = rotated(allCodes(), 37);
        int[] epsCodes = rotated(allCodes(), 101);
        INDArray x = fromCodes(type, xCodes);
        INDArray y;
        if (layout == Layout.BROADCAST) {
            int[] row = new int[16];
            System.arraycopy(yCodes, 0, row, 0, 16);
            x = x.reshape('c', 16, 16);
            y = fromCodes(type, row);
        } else {
            y = fromCodes(type, yCodes);
        }
        INDArray eps = fromCodes(type, epsCodes).reshape(x.shape());
        if (!fp8Eps) eps = eps.castTo(DataType.FLOAT);

        INDArray[] actual;
        try {
            actual = Nd4j.exec(opOf(op, x, y, eps));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        INDArray[] expected = Nd4j.exec(opOf(op, x.castTo(DataType.FLOAT), y.castTo(DataType.FLOAT),
                eps.dataType() == DataType.FLOAT ? eps : eps.castTo(DataType.FLOAT)));
        if (actual.length != expected.length) {
            failures.add(context + ": " + actual.length + " outputs, the FLOAT widening gives " + expected.length);
            return;
        }
        for (int o = 0; o < expected.length; o++) {
            INDArray expectedOut = op.preservesOperandFloatType ? expected[o].castTo(type) : expected[o];
            if (actual[o].dataType() != expectedOut.dataType() || !actual[o].equalShapes(expectedOut)) {
                failures.add(String.format("%s output %d: %s%s, the FLOAT widening gives %s%s", context, o,
                        actual[o].dataType(), Arrays.toString(actual[o].shape()), expectedOut.dataType(),
                        Arrays.toString(expectedOut.shape())));
                continue;
            }
            float[] a = actual[o].castTo(DataType.FLOAT).reshape(actual[o].length()).toFloatVector();
            float[] e = expectedOut.castTo(DataType.FLOAT).reshape(expectedOut.length()).toFloatVector();
            for (int i = 0; i < e.length; i++) {
                if (Float.floatToRawIntBits(a[i]) != Float.floatToRawIntBits(e[i])) {
                    failures.add(String.format("%s output %d [%d]: %s, the FLOAT widening gives %s", context, o, i,
                            a[i], e[i]));
                    break;
                }
            }
        }
    }

    private static DynamicCustomOp opOf(BpOp op, INDArray x, INDArray y, INDArray eps) {
        DynamicCustomOp custom;
        switch (op) {
            case ADD: custom = new AddBpOp(); break;
            case SUB: custom = new SubBpOp(); break;
            case MUL: custom = new MulBpOp(); break;
            case DIV: custom = new DivBpOp(); break;
            case RSUB: custom = new RSubBpOp(); break;
            case RDIV: custom = new RDivBpOp(); break;
            case SQUARED_DIFFERENCE: custom = new SquaredDifferenceBpOp(); break;
            case FLOOR_DIV: custom = new FloorDivBpOp(); break;
            case FLOOR_MOD: custom = new FloorModBpOp(); break;
            case MOD: custom = new ModBpOp(); break;
            case MAXIMUM: custom = new MaximumBp(); break;
            case MINIMUM: custom = new MinimumBp(); break;
            default: throw new IllegalArgumentException("unhandled " + op);
        }
        custom.addInputArgument(x, y, eps);
        return custom;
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

    /** An FP8 array holding exactly the codes named, through a bit cast, never a conversion. */
    private static INDArray fromCodes(DataType type, int[] codes) {
        byte[] bytes = new byte[codes.length];
        for (int i = 0; i < codes.length; i++) bytes[i] = (byte) codes[i];
        INDArray array = Nd4j.create(type, codes.length);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array;
    }

    private static String firstLine(RuntimeException e) {
        String message = String.valueOf(e.getMessage());
        for (String line : message.split("\n")) {
            if (line.contains("Unexpected error") || line.contains("Exception") || line.contains("Context:"))
                return line.trim();
        }
        return message.split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
