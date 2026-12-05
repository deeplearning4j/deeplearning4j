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

import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNormBp;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNormBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The dtype of clipbynorm_bp's and clipbyavgnorm_bp's gradient: gradO's type (the gradient is computed in the join of
 * x's, gradO's and its own type, helpers clipByNormBp), and, widen only, the joined floating type of x and gradO for a
 * non-floating gradO (widened_gradient_operands.h). The clip value is 1.0, below the norm of x, so the clip is active.
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryPair}: each Java class equals the native shape function over the 15x15
 *   (x, gradO) dtypes. Before the fix ClipByAvgNormBp returned x's type.</li>
 *   <li>{@link #integerGradOWidens}: a FLOAT x with an INT32 gradO gives a FLOAT gradient equal to the op on gradO
 *   cast to FLOAT. Before the fix input 1 admitted floating types only.</li>
 *   <li>{@link #clipByAvgNormBpOperandForm}: ClipByAvgNormBp types the operand form (x, gradO, clip), which it
 *   rejected before, and gives a HALF x with a FLOAT gradO the FLOAT native gives.</li>
 * </ul>
 */
@NativeTag
public class ClipGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    private static final long[] SHAPE = {2, 3};
    private static final double CLIP = 1.0;
    private static final List<String> OPS = Arrays.asList("clipbynorm_bp", "clipbyavgnorm_bp");

    private static DynamicCustomOp nativeOp(String name, INDArray x, INDArray gradO) {
        return DynamicCustomOp.builder(name).addInputs(x, gradO).addFloatingPointArguments(CLIP).build();
    }

    private static DynamicCustomOp javaOp(String name) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
        SDVariable gradO = sd.placeHolder("gradO", DataType.FLOAT, SHAPE);
        return name.equals("clipbynorm_bp") ? new ClipByNormBp(sd, x, gradO, CLIP)
                : new ClipByAvgNormBp(sd, x, gradO, CLIP);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNativeOverEveryPair(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (String name : OPS) {
            DynamicCustomOp java = javaOp(name);
            for (DataType xType : TYPES) {
                for (DataType gType : TYPES) {
                    String context = name + " x " + xType + ", gradO " + gType;
                    DataType nativeType;
                    try {
                        nativeType = Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(
                                nativeOp(name, Nd4j.create(xType, SHAPE), Nd4j.create(gType, SHAPE))).get(0).asLong());
                    } catch (RuntimeException e) {
                        failures.add(context + ": native shape function threw " + e.getMessage());
                        continue;
                    }
                    DataType javaType = java.calculateOutputDataTypes(Arrays.asList(xType, gType)).get(0);
                    if (javaType != nativeType)
                        failures.add(context + ": Java " + javaType + ", native " + nativeType);
                }
            }
        }
        if (!failures.isEmpty())
            fail(failures.size() + " Java/native dtype disagreements:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerGradOWidens(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new float[][] {{1f, 2f, 3f}, {4f, 5f, 6f}});
        INDArray gradO = Nd4j.createFromArray(new int[][] {{1, -2, 3}, {0, 2, -1}});
        for (String name : OPS) {
            INDArray gradient = Nd4j.exec(nativeOp(name, x, gradO))[0];
            assertEquals(DataType.FLOAT, gradient.dataType(), name + " FLOAT x, INT32 gradO");
            assertEquals(Nd4j.exec(nativeOp(name, x, gradO.castTo(DataType.FLOAT)))[0], gradient,
                    name + " FLOAT x, INT32 gradO");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void clipByAvgNormBpOperandForm(Nd4jBackend backend) {
        DynamicCustomOp java = javaOp("clipbyavgnorm_bp");
        assertEquals(DataType.FLOAT,
                java.calculateOutputDataTypes(Arrays.asList(DataType.FLOAT, DataType.FLOAT, DataType.FLOAT)).get(0),
                "ClipByAvgNormBp (x, gradO, clip)");
        assertEquals(DataType.FLOAT,
                java.calculateOutputDataTypes(Arrays.asList(DataType.HALF, DataType.FLOAT)).get(0),
                "ClipByAvgNormBp HALF x, FLOAT gradO");
    }
}
