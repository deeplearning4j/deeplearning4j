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
 * {@code stack} is ANY to ANY: its output takes input 0's dtype and every other input converts into it. Each input of
 * the output's dtype is a storage copy; every other input is a numeric Assign, never its bytes read as the output type.
 * The dtypes are rotated so each one is input 0, which sets the output dtype, through all three helper paths:
 * dense C inputs (the memcpy path), transposed views (the strided Assign path) and rank-0 scalars (the scalar path).
 * Every value is an integer in -8..8, exact in every dtype, so the oracle is the stacked logical values. A string
 * input into a numeric stack is refused by name: no string to number conversion exists.
 *
 * <p>Expected before the F3 fix: wrong values on the dense and scalar paths for every mixed rotation, and a throw for
 * an FP8 output. With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class MixedDtypeStackTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.INT32, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2};
    private static final int ROWS = 2;
    private static final int COLS = 3;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyInputConvertsIntoTheFirstInputsDtype(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (int first = 0; first < TYPES.length; first++) {
            DataType[] order = rotated(first);
            String rotation = Arrays.toString(order);
            int n = order.length;

            INDArray[] dense = new INDArray[n];
            INDArray[] strided = new INDArray[n];
            INDArray[] scalars = new INDArray[n];
            float[] expectedMatrices = new float[n * ROWS * COLS];
            float[] expectedScalars = new float[n];
            for (int k = 0; k < n; k++) {
                float[][] logical = new float[ROWS][COLS];
                float[][] transposed = new float[COLS][ROWS];
                for (int r = 0; r < ROWS; r++) {
                    for (int c = 0; c < COLS; c++) {
                        float value = ((k * 7 + r * COLS + c) % 17) - 8;
                        logical[r][c] = value;
                        transposed[c][r] = value;
                        expectedMatrices[(k * ROWS + r) * COLS + c] = value;
                    }
                }
                dense[k] = Nd4j.createFromArray(logical).castTo(order[k]);
                strided[k] = Nd4j.createFromArray(transposed).castTo(order[k]).transpose();
                expectedScalars[k] = k - 3;
                scalars[k] = Nd4j.scalar((float) (k - 3)).castTo(order[k]);
            }
            check(rotation + " dense", order[0], dense, new long[] {n, ROWS, COLS}, expectedMatrices, failures);
            check(rotation + " transposed views", order[0], strided, new long[] {n, ROWS, COLS}, expectedMatrices,
                    failures);
            check(rotation + " scalars", order[0], scalars, new long[] {n}, expectedScalars, failures);
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " mixed-dtype stack failures:\n" + String.join("\n", failures));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringInputIntoNumericStackIsRefused(Nd4jBackend backend) {
        INDArray number = Nd4j.createFromArray(1.0f, 2.0f);
        INDArray text = Nd4j.create("a", "b");
        try {
            Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(number, text).addIntegerArguments(0).build());
        } catch (RuntimeException e) {
            if (!String.valueOf(e.getMessage()).contains("input 1 is a string")) {
                fail("stack [FLOAT, UTF8] threw without naming the string input: " + e.getMessage());
            }
            return;
        }
        fail("stack [FLOAT, UTF8] into a FLOAT output did not refuse the string input");
    }

    private static DataType[] rotated(int first) {
        DataType[] order = new DataType[TYPES.length];
        for (int k = 0; k < TYPES.length; k++) order[k] = TYPES[(first + k) % TYPES.length];
        return order;
    }

    private static void check(String context, DataType outputType, INDArray[] inputs, long[] shape, float[] expected,
                              List<String> failures) {
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("stack").addInputs(inputs).addIntegerArguments(0).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + String.valueOf(e.getMessage()).split("\n")[0]);
            return;
        }
        if (out.dataType() != outputType) {
            failures.add(context + ": output dtype " + out.dataType() + ", expected " + outputType);
            return;
        }
        if (!Arrays.equals(out.shape(), shape)) {
            failures.add(context + ": output shape " + Arrays.toString(out.shape()) + ", expected "
                    + Arrays.toString(shape));
            return;
        }
        float[] got = out.castTo(DataType.FLOAT).dup('c').reshape(out.length()).toFloatVector();
        if (!Arrays.equals(got, expected)) {
            failures.add(context + ": expected " + Arrays.toString(expected) + ", got " + Arrays.toString(got));
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
