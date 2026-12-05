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
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeAvgBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeMaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MergeAddBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The merge ops' helpers (helpers/{cpu,cuda}/merge) read and write every buffer as ONE type (bufferAsT, a bare
 * reinterpret_cast), so the op layer must only ever hand them one storage. Each case mixes storage types.
 * <ul>
 *   <li>{@link #mergemaxForwardConvertsMixedInputs}: mergemax(HALF a, FLOAT b) is HALF max(a, b in HALF). Before the
 *   fix b's floats were read as halves.</li>
 *   <li>{@link #mergeaddBpMixedOutputs}: HALF, FLOAT and INT32 inputs with a FLOAT dL/dz: each gradient is dL/dz in
 *   HALF, FLOAT and FLOAT (the INT32 input's gradient widens). Before the fix floats were written into the HALF buffer
 *   (a 2x overrun) and the INT32 one.</li>
 *   <li>{@link #mergeavgBpMixedOutputs}: HALF and FLOAT inputs with a FLOAT dL/dz: dL/dz / 2 in HALF and in FLOAT.
 *   Before the fix dL/dz was rounded to HALF (output 0's type) and written as halves into the FLOAT buffer.</li>
 *   <li>{@link #mergemaxBpMixedFloatTypes}: HALF a and FLOAT b with a FLOAT dL/dz: dL/dz goes to the max input,
 *   compared in HALF as the forward compares, and is stored in that input's type.</li>
 *   <li>{@link #mergemaxBpComparesExactly}: INT32 a = 2^24 and b = 2^24 + 1 with a FLOAT dL/dz: b is the max. FLOAT
 *   would tie them (and give a, the first), so the routing must not compare in the join of the types.</li>
 *   <li>{@link #javaMatchesNative}: each bp op's Java class types its outputs as the native shape function does, over
 *   six dtypes for each of a, b and dL/dz. Before the fix Java typed every output as input 0's.</li>
 * </ul>
 */
@NativeTag
public class MergeGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final long[] SHAPE = {2, 3};

    private static INDArray floats(DataType type, float... values) {
        return Nd4j.createFromArray(values).reshape(SHAPE).castTo(type);
    }

    private static INDArray gradient() {
        return floats(DataType.FLOAT, 0.5f, 1.25f, -2.5f, 3.5f, -0.75f, 2.25f);
    }

    private static INDArray[] exec(String name, INDArray... inputs) {
        return Nd4j.exec(DynamicCustomOp.builder(name).addInputs(inputs).build());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergemaxForwardConvertsMixedInputs(Nd4jBackend backend) {
        INDArray a = floats(DataType.HALF, 1, 5, 2, 0, 3, 7);
        INDArray b = floats(DataType.FLOAT, 3, 4, 6, 1, 2, 8);
        INDArray out = exec("mergemax", a, b)[0];
        assertEquals(DataType.HALF, out.dataType(), "mergemax HALF, FLOAT");
        assertEquals(floats(DataType.HALF, 3, 5, 6, 1, 3, 8), out, "mergemax HALF, FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergeaddBpMixedOutputs(Nd4jBackend backend) {
        INDArray g = gradient();
        INDArray[] out = exec("mergeadd_bp", Nd4j.create(DataType.HALF, SHAPE), Nd4j.create(DataType.FLOAT, SHAPE),
                Nd4j.create(DataType.INT, SHAPE), g);
        DataType[] expected = {DataType.HALF, DataType.FLOAT, DataType.FLOAT};
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], out[i].dataType(), "mergeadd_bp gradient " + i);
            assertEquals(g.castTo(expected[i]), out[i], "mergeadd_bp gradient " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergeavgBpMixedOutputs(Nd4jBackend backend) {
        INDArray g = gradient();
        INDArray[] out = exec("mergeavg_bp", Nd4j.create(DataType.HALF, SHAPE), Nd4j.create(DataType.FLOAT, SHAPE), g);
        INDArray half = g.div(2);
        assertEquals(DataType.HALF, out[0].dataType(), "mergeavg_bp gradient 0");
        assertEquals(half.castTo(DataType.HALF), out[0], "mergeavg_bp gradient 0");
        assertEquals(DataType.FLOAT, out[1].dataType(), "mergeavg_bp gradient 1");
        assertEquals(half, out[1], "mergeavg_bp gradient 1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergemaxBpMixedFloatTypes(Nd4jBackend backend) {
        // The max is b, a, b, b, a, b.
        INDArray a = floats(DataType.HALF, 1, 5, 2, 0, 3, 7);
        INDArray b = floats(DataType.FLOAT, 3, 4, 6, 1, 2, 8);
        INDArray[] out = exec("mergemax_bp", a, b, gradient());
        assertEquals(DataType.HALF, out[0].dataType(), "mergemax_bp gradient 0");
        assertEquals(floats(DataType.HALF, 0, 1.25f, 0, 0, -0.75f, 0), out[0], "mergemax_bp gradient 0");
        assertEquals(DataType.FLOAT, out[1].dataType(), "mergemax_bp gradient 1");
        assertEquals(floats(DataType.FLOAT, 0.5f, 0, -2.5f, 3.5f, 0, 2.25f), out[1], "mergemax_bp gradient 1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergemaxBpComparesExactly(Nd4jBackend backend) {
        INDArray a = Nd4j.createFromArray(new int[] {16777216, 1, 1, 1, 1, 1}).reshape(SHAPE);
        INDArray b = Nd4j.createFromArray(new int[] {16777217, 0, 0, 0, 0, 0}).reshape(SHAPE);
        INDArray[] out = exec("mergemax_bp", a, b, gradient());
        assertEquals(DataType.FLOAT, out[0].dataType(), "mergemax_bp INT32 gradient 0");
        assertEquals(floats(DataType.FLOAT, 0, 1.25f, -2.5f, 3.5f, -0.75f, 2.25f), out[0], "mergemax_bp gradient 0");
        assertEquals(DataType.FLOAT, out[1].dataType(), "mergemax_bp INT32 gradient 1");
        assertEquals(floats(DataType.FLOAT, 0.5f, 0, 0, 0, 0, 0), out[1], "mergemax_bp gradient 1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNative(Nd4jBackend backend) {
        DataType[] types = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.LONG, DataType.INT, DataType.BOOL};
        List<String> failures = new ArrayList<>();
        for (String name : Arrays.asList("mergeadd_bp", "mergeavg_bp", "mergemax_bp")) {
            DynamicCustomOp java = javaOp(name);
            for (DataType aType : types) {
                for (DataType bType : types) {
                    for (DataType gType : types) {
                        String context = name + " " + aType + ", " + bType + ", dL/dz " + gType;
                        List<DataBuffer> nativeShapes;
                        try {
                            nativeShapes = Nd4j.getExecutioner().calculateOutputShape(DynamicCustomOp.builder(name)
                                    .addInputs(Nd4j.create(aType, SHAPE), Nd4j.create(bType, SHAPE),
                                            Nd4j.create(gType, SHAPE)).build());
                        } catch (RuntimeException e) {
                            failures.add(context + ": native shape function threw " + e.getMessage());
                            continue;
                        }
                        List<DataType> javaTypes = java.calculateOutputDataTypes(Arrays.asList(aType, bType, gType));
                        for (int k = 0; k < 2; k++) {
                            DataType nativeType = Shape.dataType(nativeShapes.get(k).asLong());
                            if (javaTypes.get(k) != nativeType)
                                failures.add(context + ": output " + k + " Java " + javaTypes.get(k) + ", native "
                                        + nativeType);
                        }
                    }
                }
            }
        }
        if (!failures.isEmpty())
            fail(failures.size() + " Java/native dtype disagreements:\n" + String.join("\n", failures));
    }

    private static DynamicCustomOp javaOp(String name) {
        SameDiff sd = SameDiff.create();
        SDVariable[] inputs = {sd.placeHolder("a", DataType.FLOAT, SHAPE), sd.placeHolder("b", DataType.FLOAT, SHAPE)};
        SDVariable g = sd.placeHolder("g", DataType.FLOAT, SHAPE);
        switch (name) {
            case "mergeadd_bp":
                return new MergeAddBp(sd, inputs, g);
            case "mergeavg_bp":
                return new MergeAvgBp(sd, inputs, g);
            default:
                return new MergeMaxBp(sd, inputs, g);
        }
    }
}
