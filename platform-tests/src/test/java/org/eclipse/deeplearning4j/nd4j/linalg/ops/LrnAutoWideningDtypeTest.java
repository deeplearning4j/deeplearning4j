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
 * Witness for U3-lrn automatic VALUE-input widening on top of U2 (ValueInputDtypeGuard):
 * verifies integer and mixed-float operands on lrn and lrn_bp.
 */
@NativeTag
public class LrnAutoWideningDtypeTest extends BaseNd4jTestWithBackends {

    private static final Double[] LRN_TARGS = {1.0, 0.5, 0.75};
    private static final long[] LRN_IARGS = {1};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void lrnAndLrnBpWidenIntegerAndMixedFloatInputs(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();

        DataType defaultFloat = Nd4j.defaultFloatingPointType();

        // lrn on INT32 input -> default floating output matching oracle on castTo(defaultFloat)
        INDArray intInput = Nd4j.createFromArray(new int[][][][] {{{{1, 2, 3, 4}, {-1, 0, 2, -2}}}});
        checkOp("lrn", new INDArray[] {intInput}, defaultFloat, defaultFloat, failures);

        // lrn_bp on (INT32, INT32), (INT32, FLOAT), (FLOAT, INT32), (HALF, DOUBLE)
        INDArray intGradO = Nd4j.createFromArray(new int[][][][] {{{{1, -1, 2, 0}, {2, 1, -1, 3}}}});
        checkOp("lrn_bp", new INDArray[] {intInput, intGradO}, defaultFloat, defaultFloat, failures);
        checkOp("lrn_bp", new INDArray[] {intInput, intGradO.castTo(DataType.FLOAT)},
                DataType.FLOAT, DataType.FLOAT, failures);
        checkOp("lrn_bp", new INDArray[] {intInput.castTo(DataType.FLOAT), intGradO},
                DataType.FLOAT, DataType.FLOAT, failures);
        checkOp("lrn_bp", new INDArray[] {intInput.castTo(DataType.HALF), intGradO.castTo(DataType.DOUBLE)},
                DataType.DOUBLE, DataType.HALF, failures);

        if (!failures.isEmpty()) {
            fail(failures.size() + " LRN auto-widening failures:\n" + String.join("\n", failures));
        }
    }

    private static void checkOp(String opName, INDArray[] inputs, DataType computeType,
                                DataType expectedOutputType, List<String> failures) {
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
                    .addIntegerArguments(LRN_IARGS)
                    .addFloatingPointArguments(LRN_TARGS)
                    .build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e.getMessage());
            return;
        }
        try {
            oracle = Nd4j.exec(DynamicCustomOp.builder(opName)
                    .addInputs(oracleInputs)
                    .addIntegerArguments(LRN_IARGS)
                    .addFloatingPointArguments(LRN_TARGS)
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
