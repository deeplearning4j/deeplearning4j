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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.bp.TileBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * tile_bp and gather_bp dtypes.
 * <ul>
 *   <li>tile_bp's helper reads gradO as gradI's type (one T), so mixed storage was misread: {@link #tileBpHalfX},
 *   {@link #tileBpIntegerGradO} (an INT32 gradO was admitted as input 1 and its ints read as floats); an integer x
 *   was rejected: {@link #tileBpIntegerX}; and Java TileBp returned its placeholder's type:
 *   {@link #tileBpJavaMatchesNative}.</li>
 *   <li>gather_bp summed duplicate indices in the storage type (4096 HALF ones gave 2048): {@link #gatherBpHalfSum};
 *   and rejected an integer gradient, which it scatter-adds exactly: {@link #gatherBpIntegerGradient}.</li>
 * </ul>
 * tile_bp cases tile x [2, 3] by repeats (2, 1) as integer arguments: gradO [4, 3] is input 1.
 */
@NativeTag
public class TileGatherGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    private static final long[] X_SHAPE = {2, 3};
    private static final long[] GRAD_SHAPE = {4, 3};
    private static final long[] REPS = {2, 1};

    private static DynamicCustomOp tileBp(INDArray x, INDArray gradO) {
        return DynamicCustomOp.builder("tile_bp").addInputs(x, gradO).addIntegerArguments(REPS).build();
    }

    private static INDArray fractionalGradO() {
        return Nd4j.createFromArray(new float[] {0.5f, 1.25f, -2.5f, 3.5f, -0.75f, 2.25f, 1.5f, -0.25f, 4.5f, 0.125f,
                -1.5f, 2.75f}).reshape(GRAD_SHAPE);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tileBpHalfX(Nd4jBackend backend) {
        INDArray gradO = fractionalGradO();
        INDArray oracle = Nd4j.exec(tileBp(Nd4j.create(DataType.FLOAT, X_SHAPE), gradO))[0];
        INDArray gradient = Nd4j.exec(tileBp(Nd4j.create(DataType.HALF, X_SHAPE), gradO))[0];
        assertEquals(DataType.HALF, gradient.dataType(), "tile_bp HALF x, FLOAT gradO");
        assertEquals(oracle.castTo(DataType.HALF), gradient, "tile_bp HALF x, FLOAT gradO");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tileBpIntegerX(Nd4jBackend backend) {
        INDArray gradO = fractionalGradO();
        INDArray oracle = Nd4j.exec(tileBp(Nd4j.create(DataType.FLOAT, X_SHAPE), gradO))[0];
        INDArray gradient = Nd4j.exec(tileBp(Nd4j.create(DataType.INT, X_SHAPE), gradO))[0];
        assertEquals(DataType.FLOAT, gradient.dataType(), "tile_bp INT32 x, FLOAT gradO");
        assertEquals(oracle, gradient, "tile_bp INT32 x, FLOAT gradO");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tileBpIntegerGradO(Nd4jBackend backend) {
        INDArray gradO = Nd4j.createFromArray(new int[] {1, -2, 3, 4, 0, 5, -6, 7, 8, 2, -1, 9}).reshape(GRAD_SHAPE);
        INDArray x = Nd4j.create(DataType.FLOAT, X_SHAPE);
        INDArray oracle = Nd4j.exec(tileBp(x, gradO.castTo(DataType.FLOAT)))[0];
        INDArray gradient = Nd4j.exec(tileBp(x, gradO))[0];
        assertEquals(DataType.FLOAT, gradient.dataType(), "tile_bp FLOAT x, INT32 gradO");
        assertEquals(oracle, gradient, "tile_bp FLOAT x, INT32 gradO");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tileBpJavaMatchesNative(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("x", DataType.FLOAT, X_SHAPE);
        SDVariable grad = sd.placeHolder("gradO", DataType.FLOAT, GRAD_SHAPE);
        TileBp java = new TileBp(sd, in, grad, REPS);
        List<String> failures = new ArrayList<>();
        for (DataType xType : TYPES) {
            for (DataType gType : TYPES) {
                String context = "tile_bp x " + xType + ", gradO " + gType;
                DataType nativeType;
                try {
                    nativeType = Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(
                            tileBp(Nd4j.create(xType, X_SHAPE), Nd4j.create(gType, GRAD_SHAPE))).get(0).asLong());
                } catch (RuntimeException e) {
                    failures.add(context + ": native shape function threw " + e.getMessage());
                    continue;
                }
                DataType javaType = java.calculateOutputDataTypes(Arrays.asList(xType, gType)).get(0);
                if (javaType != nativeType) failures.add(context + ": Java " + javaType + ", native " + nativeType);
            }
        }
        if (!failures.isEmpty())
            fail(failures.size() + " Java/native dtype disagreements:\n" + String.join("\n", failures));
    }

    /** gather_bp of a forward gather of a [3] input along axis 0. */
    private static DynamicCustomOp gatherBp(INDArray indices, INDArray gradOut) {
        return DynamicCustomOp.builder("gather_bp").addInputs(Nd4j.createFromArray(new long[] {3}), indices, gradOut)
                .addIntegerArguments(0L).build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gatherBpHalfSum(Nd4jBackend backend) {
        // 4096 gathers of index 0, each with a gradient of 1: dL/dx[0] = 4096, exact in HALF; summed in HALF it stops
        // at 2048, where 2048 + 1 rounds back to 2048.
        INDArray indices = Nd4j.zeros(DataType.INT, 4096);
        INDArray gradOut = Nd4j.ones(DataType.HALF, 4096);
        INDArray dInput = Nd4j.exec(gatherBp(indices, gradOut))[0];
        assertEquals(DataType.HALF, dInput.dataType(), "gather_bp HALF");
        assertEquals(Nd4j.createFromArray(new float[] {4096f, 0f, 0f}).castTo(DataType.HALF), dInput,
                "gather_bp HALF duplicate-index sum");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gatherBpIntegerGradient(Nd4jBackend backend) {
        INDArray indices = Nd4j.createFromArray(new int[] {0, 2, 0, 1});
        INDArray gradOut = Nd4j.createFromArray(new int[] {5, 7, 11, 13});
        INDArray dInput = Nd4j.exec(gatherBp(indices, gradOut))[0];
        assertEquals(DataType.INT, dInput.dataType(), "gather_bp INT32");
        assertEquals(Nd4j.createFromArray(new int[] {16, 13, 7}), dInput, "gather_bp INT32 scatter-add");
    }
}
