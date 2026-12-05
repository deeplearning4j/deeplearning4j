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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Gradient dtypes and values of the adapter backward ops (lora/lokr/loha/dora_matmul_bp) and xw_plus_b_bp, whose
 * gradient i is operand i's. Gradient dtypes widen only (native widened_gradient_operands.h): a gradient keeps its
 * operand's type whenever it is floating, so a mixed-precision call keeps every dtype it had (HALF data under FLOAT
 * weights: a HALF dL/dx and FLOAT weight gradients) and FP8 operands keep FP8 gradients (their FP8 legalization,
 * ADR-0166). Only the gradient of an integer operand takes the joined floating type of the operands: the type-promotion
 * join of the floating ones, or the default floating type when no operand is floating; native converts exactly the
 * non-floating operands to it before the body runs.
 *
 * <p>Each case checks every gradient's native dtype and its values, bit-equal to the same op on the operands with each
 * non-floating one cast to its gradient's type. The Java calculateOutputDataTypes agreement is
 * JoinedFloatingOutputTypeParityTest's, over every dtype triple. The FP8 cases need the FP8 legalization of these ops
 * (the activations draft, which applies first).
 *
 * <p>Expected before the fix: RED on the integer cases (an integer operand's gradient copied its operand's integer
 * type, which the floating-only outputs reject), GREEN on the floating cases. With it: GREEN on nd4j-native and
 * nd4j-cuda-12.9.
 */
@NativeTag
public class AdapterGradientDtypeTest extends BaseNd4jTestWithBackends {

    /** An op under test: its operand shapes (operand 0 is the data, the rest weights and dL/dz) and I-arguments. */
    private static final class Op {
        final String name;
        final long[][] shapes;
        final long[] iArgs;

        Op(String name, long[][] shapes, long[] iArgs) {
            this.name = name;
            this.shapes = shapes;
            this.iArgs = iArgs;
        }
    }

    /**
     * A dtype case: operand 0's type, every other operand's type, gradient 0's expected type and every other
     * gradient's expected type.
     */
    private static final class Case {
        final DataType data;
        final DataType rest;
        final DataType expectedData;
        final DataType expectedRest;

        Case(DataType data, DataType rest, DataType expectedData, DataType expectedRest) {
            this.data = data;
            this.rest = rest;
            this.expectedData = expectedData;
            this.expectedRest = expectedRest;
        }
    }

    // a floating operand (FP8 included) keeps its gradient's type and is not converted
    private static boolean admitted(DataType type) {
        return type.isFPType();
    }

    // Batch 4, in 8, out 4; rank r = 2; lokr factors (2, 2) with C [2,2], A [2,4], B [2,2] (out = f1*d1, in = f2*d2).
    private static List<Op> ops() {
        return Arrays.asList(
                new Op("xw_plus_b_bp", new long[][] {{4, 8}, {8, 4}, {4}, {4, 4}}, new long[0]),
                new Op("lora_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {4, 4}}, new long[0]),
                new Op("lokr_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 2}, {2, 4}, {2, 2}, {4, 4}},
                        new long[] {2, 2}),
                new Op("loha_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {2, 8}, {4, 2}, {4, 4}},
                        new long[0]),
                new Op("dora_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {4}, {4, 4}}, new long[0]));
    }

    private static List<Case> cases() {
        return Arrays.asList(
                new Case(DataType.INT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT),
                new Case(DataType.LONG, DataType.HALF, DataType.HALF, DataType.HALF),
                new Case(DataType.INT, DataType.INT, Nd4j.defaultFloatingPointType(), Nd4j.defaultFloatingPointType()),
                // mixed precision, accepted before: every gradient keeps its operand's type
                new Case(DataType.HALF, DataType.FLOAT, DataType.HALF, DataType.FLOAT),
                // floating data keeps its type; the integer weights and dL/dz widen to the join
                new Case(DataType.FLOAT, DataType.INT, DataType.FLOAT, DataType.FLOAT),
                // FP8 operands keep FP8 gradients (the FP8 legalization computes them)
                new Case(DataType.FLOAT8, DataType.FLOAT8, DataType.FLOAT8, DataType.FLOAT8),
                new Case(DataType.FLOAT8, DataType.DOUBLE, DataType.FLOAT8, DataType.DOUBLE));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradientsTakeTheForwardFloatingType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            for (Case c : cases()) checkCase(op, c, failures);
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 80);
            fail(failures.size() + " adapter gradient dtype failures (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkCase(Op op, Case c, List<String> failures) {
        String context = op.name + " " + c.data + "/" + c.rest;
        Nd4j.getRandom().setSeed(12345);
        INDArray[] operands = new INDArray[op.shapes.length];
        INDArray[] oracleOperands = new INDArray[op.shapes.length];
        for (int i = 0; i < op.shapes.length; i++) {
            DataType type = i == 0 ? c.data : c.rest;
            DataType widened = i == 0 ? c.expectedData : c.expectedRest;
            // Values in [-2, 2), converted to the operand type. The oracle casts a non-floating operand to the type
            // native converts it to (its gradient's), so both calls compute on the same values in the same types.
            operands[i] = Nd4j.rand(DataType.FLOAT, op.shapes[i]).muli(4).subi(2).castTo(type);
            oracleOperands[i] = admitted(type) ? operands[i] : operands[i].castTo(widened);
        }

        INDArray[] actual;
        INDArray[] oracle;
        try {
            actual = Nd4j.exec(DynamicCustomOp.builder(op.name).addInputs(operands).addIntegerArguments(op.iArgs).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        try {
            oracle = Nd4j.exec(DynamicCustomOp.builder(op.name).addInputs(oracleOperands)
                    .addIntegerArguments(op.iArgs).build());
        } catch (RuntimeException e) {
            failures.add(context + " (oracle): threw " + firstLine(e));
            return;
        }
        for (int k = 0; k < actual.length; k++) {
            DataType expected = k == 0 ? c.expectedData : c.expectedRest;
            if (actual[k].dataType() != expected) {
                failures.add(context + ": gradient " + k + " is " + actual[k].dataType() + ", expected " + expected);
                continue;
            }
            if (!actual[k].equalsWithEps(oracle[k], 0.0))
                failures.add(context + ": gradient " + k + " differs from the op on the non-floating operands cast");
        }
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
