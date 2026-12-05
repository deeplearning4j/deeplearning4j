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
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusBBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Pins the Java image of native {@code joinedFloatingOutputType} (JoinedFloatingOutputType) to native, exhaustively:
 * for every op whose Java calculateOutputDataTypes uses it, and every triple of operand dtypes (operand 0 gets the
 * first, operand 1 the second, every other operand the third: the join is n-ary and its fallback reads operand 0, so
 * triples cover every pair), each Java output dtype must equal the dtype native's shape function gives that output.
 * The FP8-only join's HALF fallback and the default floating type of all-non-floating operands are among the triples.
 * Shape functions only: nothing executes.
 */
@NativeTag
public class JoinedFloatingOutputTypeParityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    private static final class Op {
        final String name;
        final long[][] shapes;
        final long[] iArgs;
        final Supplier<DynamicCustomOp> javaOp;

        Op(String name, long[][] shapes, long[] iArgs, Supplier<DynamicCustomOp> javaOp) {
            this.name = name;
            this.shapes = shapes;
            this.iArgs = iArgs;
            this.javaOp = javaOp;
        }
    }

    // Batch 4, in 8, out 4; rank r = 2; lokr factors (2, 2) with C [2,2], A [2,4], B [2,2] (out = f1*d1, in = f2*d2).
    private static List<Op> ops() {
        long[] none = new long[0];
        long[] lokr = {2, 2};
        return Arrays.asList(
                new Op("lora_matmul", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}}, none, LoraMatMul::new),
                new Op("lokr_matmul", new long[][] {{4, 8}, {4, 8}, {2, 2}, {2, 4}, {2, 2}}, lokr, LokrMatMul::new),
                new Op("loha_matmul", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {2, 8}, {4, 2}}, none,
                        LohaMatMul::new),
                new Op("dora_matmul", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {4}}, none, DoraMatMul::new),
                new Op("lora_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {4, 4}}, none,
                        LoraMatMulBp::new),
                new Op("lokr_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 2}, {2, 4}, {2, 2}, {4, 4}}, lokr,
                        LokrMatMulBp::new),
                new Op("loha_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {2, 8}, {4, 2}, {4, 4}}, none,
                        LohaMatMulBp::new),
                new Op("dora_matmul_bp", new long[][] {{4, 8}, {4, 8}, {2, 8}, {4, 2}, {4}, {4, 4}}, none,
                        DoraMatMulBp::new),
                new Op("xw_plus_b_bp", new long[][] {{4, 8}, {8, 4}, {4}, {4, 4}}, none, XwPlusBBp::new));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaOutputTypesMatchNativeShapeFunctions(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            // One array per (operand position, dtype), reused by every triple.
            INDArray[][] arrays = new INDArray[op.shapes.length][TYPES.length];
            for (int i = 0; i < op.shapes.length; i++) {
                for (int t = 0; t < TYPES.length; t++) arrays[i][t] = Nd4j.create(TYPES[t], op.shapes[i]);
            }
            for (int a = 0; a < TYPES.length; a++) {
                for (int b = 0; b < TYPES.length; b++) {
                    for (int c = 0; c < TYPES.length; c++) checkTriple(op, arrays, a, b, c, failures);
                }
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 80);
            fail(failures.size() + " Java/native output dtype disagreements (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkTriple(Op op, INDArray[][] arrays, int a, int b, int c, List<String> failures) {
        int n = op.shapes.length;
        INDArray[] operands = new INDArray[n];
        List<DataType> types = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            int t = i == 0 ? a : i == 1 ? b : c;
            operands[i] = arrays[i][t];
            types.add(TYPES[t]);
        }
        String context = op.name + " " + types;
        List<DataBuffer> nativeShapes;
        try {
            nativeShapes = Nd4j.getExecutioner().calculateOutputShape(
                    DynamicCustomOp.builder(op.name).addInputs(operands).addIntegerArguments(op.iArgs).build());
        } catch (RuntimeException e) {
            failures.add(context + ": native shape function threw " + String.valueOf(e.getMessage()).split("\n")[0]);
            return;
        }
        List<DataType> javaTypes = op.javaOp.get().calculateOutputDataTypes(types);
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

    @Override
    public char ordering() {
        return 'c';
    }
}
