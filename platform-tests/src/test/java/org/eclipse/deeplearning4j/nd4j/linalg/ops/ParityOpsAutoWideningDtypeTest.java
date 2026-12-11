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
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Witness for U3-parity_ops automatic VALUE-input widening on top of U2 (ValueInputDtypeGuard):
 * verifies integer and mixed-float operands on fake_quant_with_min_max_vars,
 * fake_quant_with_min_max_vars_per_channel, and weighted_cross_entropy_with_logits.
 */
@NativeTag
public class ParityOpsAutoWideningDtypeTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void parityOpsWidenIntegerAndMixedFloatInputs(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();

        DataType defaultFloat = Nd4j.defaultFloatingPointType();

        // 1. fake_quant_with_min_max_vars: 1-input (TArgs) INT32, 3-input INT32, and mixed-float (HALF, FLOAT, FLOAT)
        INDArray intX = Nd4j.createFromArray(new int[][] {{-2, 0, 1}, {2, 3, -1}});
        checkOp("fake_quant_with_min_max_vars",
                new INDArray[] {intX},
                new long[] {8}, new Double[] {-3.0, 3.0},
                defaultFloat, defaultFloat, failures);
        checkOp("fake_quant_with_min_max_vars",
                new INDArray[] {
                        intX,
                        Nd4j.scalar(DataType.INT, -3),
                        Nd4j.scalar(DataType.INT, 3)
                },
                new long[] {8}, new Double[0],
                defaultFloat, defaultFloat, failures);
        checkOp("fake_quant_with_min_max_vars",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{-1.5f, 0.25f, 1.0f}, {2.0f, 2.5f, -0.5f}}).castTo(DataType.HALF),
                        Nd4j.scalar(DataType.FLOAT, -3.0f),
                        Nd4j.scalar(DataType.FLOAT, 3.0f)
                },
                new long[] {8}, new Double[0],
                DataType.FLOAT, DataType.HALF, failures);

        // 2. fake_quant_with_min_max_vars_per_channel: INT32 and mixed-float (HALF, FLOAT, FLOAT)
        checkOp("fake_quant_with_min_max_vars_per_channel",
                new INDArray[] {
                        intX,
                        Nd4j.createFromArray(new int[] {-3, -2, -4}),
                        Nd4j.createFromArray(new int[] {3, 4, 4})
                },
                new long[] {8}, new Double[0],
                defaultFloat, defaultFloat, failures);
        checkOp("fake_quant_with_min_max_vars_per_channel",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{-1.5f, 0.25f, 1.0f}, {2.0f, 2.5f, -0.5f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {-3.0f, -2.0f, -4.0f}),
                        Nd4j.createFromArray(new float[] {3.0f, 4.0f, 4.0f})
                },
                new long[] {8}, new Double[0],
                DataType.FLOAT, DataType.HALF, failures);

        // 3. weighted_cross_entropy_with_logits: INT32 and mixed-float (HALF, FLOAT, FLOAT)
        checkOp("weighted_cross_entropy_with_logits",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{0, 1, 0}, {1, 0, 1}}),
                        Nd4j.createFromArray(new int[][] {{-1, 2, 0}, {1, -2, 1}}),
                        Nd4j.createFromArray(new int[] {2, 1, 3})
                },
                new long[0], new Double[0],
                defaultFloat, defaultFloat, failures);
        checkOp("weighted_cross_entropy_with_logits",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[][] {{-0.5f, 1.5f, 0.25f}, {0.75f, -1.25f, 0.5f}}),
                        Nd4j.createFromArray(new float[] {1.5f, 2.0f, 0.75f})
                },
                new long[0], new Double[0],
                DataType.FLOAT, DataType.HALF, failures);

        if (!failures.isEmpty()) {
            fail(failures.size() + " parity_ops auto-widening failures:\n" + String.join("\n", failures));
        }
    }

    private static void checkOp(String opName, INDArray[] inputs, long[] iArgs, Double[] tArgs,
                                DataType computeType, DataType expectedOutputType, List<String> failures) {
        StringBuilder label = new StringBuilder(opName).append(" [");
        for (int i = 0; i < inputs.length; i++) {
            if (i > 0) label.append(", ");
            label.append(inputs[i].dataType());
        }
        label.append("]");
        String context = label.toString();

        INDArray[] oracleInputs = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            oracleInputs[i] = inputs[i].dataType() == computeType ? inputs[i] : inputs[i].castTo(computeType);
        }

        INDArray actual;
        INDArray oracle;
        try {
            actual = Nd4j.exec(DynamicCustomOp.builder(opName)
                    .addInputs(inputs)
                    .addIntegerArguments(iArgs)
                    .addFloatingPointArguments(tArgs)
                    .build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e.getMessage());
            return;
        }
        try {
            oracle = Nd4j.exec(DynamicCustomOp.builder(opName)
                    .addInputs(oracleInputs)
                    .addIntegerArguments(iArgs)
                    .addFloatingPointArguments(tArgs)
                    .build())[0];
        } catch (RuntimeException e) {
            failures.add(context + " (oracle): threw " + e.getMessage());
            return;
        }
        if (actual.dataType() != expectedOutputType) {
            failures.add(context + ": output dtype " + actual.dataType() + ", expected " + expectedOutputType);
            return;
        }
        INDArray expected = oracle.dataType() == expectedOutputType ? oracle : oracle.castTo(expectedOutputType);
        if (!actual.equalsWithEps(expected, 1e-3)) {
            failures.add(context + ": mismatch actual=" + actual + " expected=" + expected);
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
