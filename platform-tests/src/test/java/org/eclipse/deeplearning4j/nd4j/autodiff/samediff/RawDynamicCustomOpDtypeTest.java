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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A declarable op built by name as a plain DynamicCustomOp node of a SameDiff graph (as GraphScope records every traced
 * op) declares its outputs at the types native writes them: SameDiff asks the op for its output types before it
 * creates the output variables, and a plain DynamicCustomOp answered by throwing. For each case the graph's declared
 * type equals the type of the same op run eagerly, and the evaluated graph output equals the eager one.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class RawDynamicCustomOpDtypeTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void softmaxNode(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            check(failures, "softmax", values(type), new long[0]);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** reduce_mean over the last axis; integer inputs promote to a floating type natively. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reduceMeanNode(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.INT, DataType.LONG}) {
            check(failures, "reduce_mean", values(type), new long[]{1});
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void layerNormNode(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            INDArray gain = Nd4j.createFromArray(new double[]{0.5, 1.0, 1.5}).castTo(type);
            INDArray bias = Nd4j.createFromArray(new double[]{-0.5, 0.0, 0.5}).castTo(type);
            check(failures, "layer_norm", new INDArray[]{values(type), gain, bias}, new long[]{1});
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** cast's output type is its integer argument (a DataType code), not a function of its input. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void castByIntegerArgumentNode(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType target : new DataType[]{DataType.BOOL, DataType.INT, DataType.LONG, DataType.UBYTE, DataType.HALF,
                DataType.DOUBLE}) {
            check(failures, "cast", values(DataType.FLOAT), new long[]{target.toInt()});
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** A cast node whose call names no target (no iArg, no DArg) throws naming the argument, never guessing. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void castWithoutItsTypeArgumentNamesIt(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in0", DataType.FLOAT, 2, 3);
        DynamicCustomOp node = new DynamicCustomOp("cast", sd, new SDVariable[]{in});
        RuntimeException e = assertThrows(RuntimeException.class, node::outputVariable);
        StringBuilder messages = new StringBuilder();
        for (Throwable t = e; t != null; t = t.getCause()) messages.append(t.getMessage()).append('\n');
        assertTrue(messages.toString().contains("(iArg 0)"), messages.toString());
    }

    private static void check(List<String> failures, String opName, INDArray input, long[] iArgs) {
        check(failures, opName, new INDArray[]{input}, iArgs);
    }

    private static void check(List<String> failures, String opName, INDArray[] inputs, long[] iArgs) {
        String label = opName + " " + inputs[0].dataType() + (iArgs.length > 0 ? " iArgs " + Arrays.toString(iArgs) : "");
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName).addInputs(inputs);
        if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
        INDArray eager = Nd4j.exec(builder.build())[0];

        SameDiff sd = SameDiff.create();
        SDVariable[] placeholders = new SDVariable[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            placeholders[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
        }
        SDVariable out;
        try {
            DynamicCustomOp node = new DynamicCustomOp(opName, sd, placeholders);
            if (iArgs.length > 0) node.addIArgument(iArgs);
            out = node.outputVariable();
        } catch (RuntimeException e) {
            failures.add(label + ": building the node failed: " + e);
            return;
        }
        if (out.dataType() != eager.dataType()) {
            failures.add(label + ": declared " + out.dataType() + ", native writes " + eager.dataType());
            return;
        }
        Map<String, INDArray> feed = new HashMap<>();
        for (int i = 0; i < inputs.length; i++) feed.put("in" + i, inputs[i]);
        INDArray graph = sd.outputSingle(feed, out.name());
        if (!eager.equals(graph)) {
            failures.add(label + ": graph output differs from the eager output");
        }
    }

    private static INDArray values(DataType type) {
        return Nd4j.createFromArray(new double[][]{{1, -2, 3}, {-1, 2, 4}}).castTo(type);
    }
}
