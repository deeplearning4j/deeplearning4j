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
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBpScan;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The dtype of the scan gradients cumsum_bp, cumprod_bp and cumprod_bp_scan. Widen only (native
 * helpers/operand_gradient_type.h, Java JoinedFloatingOutputType.operandGradientOf): dL/dx keeps a floating x's type
 * (the mixed-precision contract), and otherwise takes the type-promotion join of x and dL/dz (ADR-0166). Every call
 * scans a [2, 3] x along axis 1, inclusive and forward.
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryPair}: each Java class's calculateOutputDataTypes equals the native shape
 *   function's type for x in the 15 dtypes and dL/dz in the 14 numerical ones (no gradient input admits BOOL). Before
 *   the fix CumSumBp rejected a non-floating x or dL/dz, CumProdBp a boolean x.</li>
 *   <li>{@link #cumsumBpTypes}: an INT32 x with a FLOAT dL/dz gives FLOAT; a HALF x with a FLOAT dL/dz gives HALF,
 *   the FLOAT result stored once (before the fix it threw: prefix requires one storage); INT32 with INT32 gives an
 *   exact INT32 (before the fix the floating-only output rejected it).</li>
 *   <li>{@link #cumprodBpTypes}: an INT32 x and a BOOL x with a fractional FLOAT dL/dz give FLOAT, equal to the op on
 *   x cast to FLOAT. Before the fix the body computed in FLOAT and stored into x's type: truncated, or BOOL.</li>
 *   <li>{@link #cumprodBpScanTypes}: the same for cumprod_bp_scan.</li>
 *   <li>{@link #acceptedCallsKeepXType}: same-type calls and a HALF x under a FLOAT dL/dz keep x's type.</li>
 * </ul>
 */
@NativeTag
public class ScanGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    private static final long[] SHAPE = {2, 3};
    /** exclusive = 0, reverse = 0, axis 1. */
    private static final long[] I_ARGS = {0, 0, 1};
    private static final List<String> OPS = Arrays.asList("cumsum_bp", "cumprod_bp", "cumprod_bp_scan");

    private static DynamicCustomOp nativeOp(String name, INDArray x, INDArray g) {
        return DynamicCustomOp.builder(name).addInputs(x, g).addIntegerArguments(I_ARGS).build();
    }

    private static DynamicCustomOp javaOp(String name) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
        SDVariable g = sd.placeHolder("g", DataType.FLOAT, SHAPE);
        switch (name) {
            case "cumsum_bp":
                return new CumSumBp(sd, x, g, false, false, 1L);
            case "cumprod_bp":
                return new CumProdBp(sd, x, g, false, false, 1L);
            default:
                return new CumProdBpScan(sd, x, g, false, false, 1L);
        }
    }

    private static DataType nativeType(String name, INDArray x, INDArray g) {
        return Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(nativeOp(name, x, g)).get(0).asLong());
    }

    private static INDArray fractionalGradient() {
        return Nd4j.createFromArray(new float[][] {{0.5f, 1.5f, -2.5f}, {3.5f, -0.5f, 0.25f}});
    }

    private static INDArray smallIntegers() {
        return Nd4j.createFromArray(new int[][] {{1, 2, -1}, {3, 0, 2}});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNativeOverEveryPair(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (String name : OPS) {
            DynamicCustomOp java = javaOp(name);
            for (DataType xType : TYPES) {
                for (DataType gType : TYPES) {
                    if (gType == DataType.BOOL) continue;
                    String context = name + " x " + xType + ", dL/dz " + gType;
                    DataType nativeType;
                    try {
                        nativeType = nativeType(name, Nd4j.create(xType, SHAPE), Nd4j.create(gType, SHAPE));
                    } catch (RuntimeException e) {
                        failures.add(context + ": native shape function threw " + e.getMessage());
                        continue;
                    }
                    DataType javaType;
                    try {
                        javaType = java.calculateOutputDataTypes(Arrays.asList(xType, gType)).get(0);
                    } catch (RuntimeException e) {
                        failures.add(context + ": Java calculateOutputDataTypes threw " + e.getMessage());
                        continue;
                    }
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
    public void cumsumBpTypes(Nd4jBackend backend) {
        INDArray g = fractionalGradient();
        INDArray floatOracle = Nd4j.exec(nativeOp("cumsum_bp", Nd4j.create(DataType.FLOAT, SHAPE), g))[0];

        INDArray fromInt = Nd4j.exec(nativeOp("cumsum_bp", Nd4j.create(DataType.INT, SHAPE), g))[0];
        assertEquals(DataType.FLOAT, fromInt.dataType(), "cumsum_bp INT32 x, FLOAT dL/dz");
        assertEquals(floatOracle, fromInt, "cumsum_bp INT32 x, FLOAT dL/dz");

        INDArray fromHalf = Nd4j.exec(nativeOp("cumsum_bp", Nd4j.create(DataType.HALF, SHAPE), g))[0];
        assertEquals(DataType.HALF, fromHalf.dataType(), "cumsum_bp HALF x, FLOAT dL/dz");
        assertEquals(floatOracle.castTo(DataType.HALF), fromHalf, "cumsum_bp HALF x, FLOAT dL/dz");

        INDArray intG = smallIntegers();
        INDArray intOracle = Nd4j.exec(nativeOp("cumsum_bp", Nd4j.create(DataType.FLOAT, SHAPE),
                intG.castTo(DataType.FLOAT)))[0];
        INDArray fromIntPair = Nd4j.exec(nativeOp("cumsum_bp", Nd4j.create(DataType.INT, SHAPE), intG))[0];
        assertEquals(DataType.INT, fromIntPair.dataType(), "cumsum_bp INT32 x, INT32 dL/dz");
        assertEquals(intOracle.castTo(DataType.INT), fromIntPair, "cumsum_bp INT32 x, INT32 dL/dz");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumprodBpTypes(Nd4jBackend backend) {
        checkFloatGradientOfNonFloatingX("cumprod_bp");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumprodBpScanTypes(Nd4jBackend backend) {
        checkFloatGradientOfNonFloatingX("cumprod_bp_scan");
    }

    /** INT32 and BOOL x beside a fractional FLOAT dL/dz: a FLOAT gradient equal to the op on x cast to FLOAT. */
    private static void checkFloatGradientOfNonFloatingX(String name) {
        INDArray g = fractionalGradient();
        INDArray[] xs = {smallIntegers(), Nd4j.createFromArray(new boolean[][] {{true, false, true}, {true, true, false}})};
        for (INDArray x : xs) {
            String context = name + " " + x.dataType() + " x, FLOAT dL/dz";
            INDArray gradient = Nd4j.exec(nativeOp(name, x, g))[0];
            assertEquals(DataType.FLOAT, gradient.dataType(), context);
            assertEquals(Nd4j.exec(nativeOp(name, x.castTo(DataType.FLOAT), g))[0], gradient, context);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void acceptedCallsKeepXType(Nd4jBackend backend) {
        DataType[][] pairs = {{DataType.FLOAT, DataType.FLOAT}, {DataType.DOUBLE, DataType.DOUBLE},
                {DataType.HALF, DataType.FLOAT}, {DataType.INT, DataType.INT}, {DataType.LONG, DataType.INT}};
        List<String> failures = new ArrayList<>();
        for (String name : OPS) {
            DynamicCustomOp java = javaOp(name);
            for (DataType[] pair : pairs) {
                String context = name + " x " + pair[0] + ", dL/dz " + pair[1];
                DataType nativeType = nativeType(name, Nd4j.create(pair[0], SHAPE), Nd4j.create(pair[1], SHAPE));
                DataType javaType = java.calculateOutputDataTypes(Arrays.asList(pair[0], pair[1])).get(0);
                if (nativeType != pair[0]) failures.add(context + ": native " + nativeType + ", expected " + pair[0]);
                if (javaType != pair[0]) failures.add(context + ": Java " + javaType + ", expected " + pair[0]);
            }
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
