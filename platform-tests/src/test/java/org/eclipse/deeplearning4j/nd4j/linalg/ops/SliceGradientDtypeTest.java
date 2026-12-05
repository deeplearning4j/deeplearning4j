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
import org.nd4j.linalg.api.ops.impl.shape.bp.SliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.StridedSliceBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The dtype of slice_bp's and strided_slice_bp's gradient. dL/dx is dL/dz placed into a zeroed x-shaped region, so
 * its values are dL/dz's. Widen only (native helpers/operand_gradient_type.h, Java
 * JoinedFloatingOutputType.operandGradientOf): a floating x keeps its type (the gradient of a variable has the
 * variable's type), and so does a non-floating x that holds every dL/dz value; otherwise the gradient takes the
 * type-promotion join of x and dL/dz (ADR-0166), never narrower than dL/dz. Every test runs on both ops, each with
 * the window rows 1..2 of a [4, 3] x.
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryPair}: the Java class's calculateOutputDataTypes equals the native shape
 *   function's type for every (x, dL/dz) pair of the 15 dtypes. Before the fix both Java classes returned their
 *   placeholder's type.</li>
 *   <li>{@link #integerXTakesTheFloatGradient}: an INT32 x with a FLOAT dL/dz of fractional values gives a FLOAT
 *   gradient holding them exactly. Before the fix strided_slice_bp gave INT32 and truncated every value, and slice_bp
 *   (floating-only output) rejected the call.</li>
 *   <li>{@link #narrowIntegerXTakesTheJoin}: a BYTE x with INT32 dL/dz values 1000..1005 gives an INT32 gradient.
 *   Before the fix strided_slice_bp wrapped every value and slice_bp rejected the call.</li>
 *   <li>{@link #acceptedCallsKeepXType}: HALF x with FLOAT dL/dz stays HALF, FLOAT with DOUBLE stays FLOAT, and
 *   same-type float calls keep their type; LONG with INT stays LONG.</li>
 *   <li>{@link #sliceBpTensorFormReadsDlDzAtInput3}: slice_bp with begin and size as inputs (x, begin, size, dL/dz)
 *   types the gradient from dL/dz, input 3, not from the LONG begin.</li>
 * </ul>
 */
@NativeTag
public class SliceGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    private static final long[] X_SHAPE = {4, 3};
    private static final long[] EPS_SHAPE = {2, 3};
    private static final long[] BEGIN = {1, 0};
    private static final long[] END = {3, 3};
    private static final long[] SIZE = {2, 3};
    private static final long[] STRIDES = {1, 1};

    /** One gradient op: its native call over (x, dL/dz) and its Java class over FLOAT placeholders. */
    private interface GradientOp {
        String name();

        DynamicCustomOp nativeOp(INDArray x, INDArray eps);

        DynamicCustomOp javaOp();
    }

    private static final GradientOp SLICE_BP = new GradientOp() {
        public String name() {
            return "slice_bp";
        }

        public DynamicCustomOp nativeOp(INDArray x, INDArray eps) {
            long[] iArgs = new long[2 * BEGIN.length];
            for (int i = 0; i < BEGIN.length; i++) {
                iArgs[i] = BEGIN[i];
                iArgs[BEGIN.length + i] = SIZE[i];
            }
            return DynamicCustomOp.builder("slice_bp").addInputs(x, eps).addIntegerArguments(iArgs).build();
        }

        public DynamicCustomOp javaOp() {
            SameDiff sd = SameDiff.create();
            return new SliceBp(sd, sd.placeHolder("x", DataType.FLOAT, X_SHAPE),
                    sd.placeHolder("eps", DataType.FLOAT, EPS_SHAPE), BEGIN, SIZE);
        }
    };

    private static final GradientOp STRIDED_SLICE_BP = new GradientOp() {
        public String name() {
            return "strided_slice_bp";
        }

        /** Masks 0, then begin, end and strides. */
        public DynamicCustomOp nativeOp(INDArray x, INDArray eps) {
            long[] iArgs = new long[5 + 3 * BEGIN.length];
            for (int i = 0; i < BEGIN.length; i++) {
                iArgs[5 + i] = BEGIN[i];
                iArgs[5 + BEGIN.length + i] = END[i];
                iArgs[5 + 2 * BEGIN.length + i] = STRIDES[i];
            }
            return DynamicCustomOp.builder("strided_slice_bp").addInputs(x, eps).addIntegerArguments(iArgs).build();
        }

        public DynamicCustomOp javaOp() {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, X_SHAPE);
            SDVariable eps = sd.placeHolder("eps", DataType.FLOAT, EPS_SHAPE);
            return new StridedSliceBp(sd, x, eps, BEGIN, END, STRIDES, 0, 0, 0, 0, 0);
        }
    };

    private static final List<GradientOp> OPS = Arrays.asList(SLICE_BP, STRIDED_SLICE_BP);

    private static DataType nativeType(DynamicCustomOp op) {
        return Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(op).get(0).asLong());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNativeOverEveryPair(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (GradientOp op : OPS) {
            DynamicCustomOp java = op.javaOp();
            for (DataType xType : TYPES) {
                for (DataType epsType : TYPES) {
                    String context = op.name() + " x " + xType + ", dL/dz " + epsType;
                    DataType nativeType;
                    try {
                        nativeType = nativeType(op.nativeOp(Nd4j.create(xType, X_SHAPE),
                                Nd4j.create(epsType, EPS_SHAPE)));
                    } catch (RuntimeException e) {
                        failures.add(context + ": native shape function threw " + e.getMessage());
                        continue;
                    }
                    DataType javaType = java.calculateOutputDataTypes(Arrays.asList(xType, epsType)).get(0);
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
    public void integerXTakesTheFloatGradient(Nd4jBackend backend) {
        INDArray eps = Nd4j.createFromArray(new float[][] {{0.5f, 1.5f, -2.5f}, {3.5f, -0.5f, 100.25f}});
        for (GradientOp op : OPS) {
            INDArray gradient = Nd4j.exec(op.nativeOp(Nd4j.create(DataType.INT, X_SHAPE), eps))[0];
            assertEquals(DataType.FLOAT, gradient.dataType(),
                    op.name() + " gradient dtype of an INT32 x beside a FLOAT dL/dz");
            assertEquals(expected(DataType.FLOAT, eps), gradient, op.name());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void narrowIntegerXTakesTheJoin(Nd4jBackend backend) {
        INDArray eps = Nd4j.createFromArray(new int[][] {{1000, 1001, 1002}, {1003, 1004, 1005}});
        for (GradientOp op : OPS) {
            INDArray gradient = Nd4j.exec(op.nativeOp(Nd4j.create(DataType.BYTE, X_SHAPE), eps))[0];
            assertEquals(DataType.INT, gradient.dataType(),
                    op.name() + " gradient dtype of a BYTE x beside an INT32 dL/dz");
            assertEquals(expected(DataType.INT, eps), gradient, op.name());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void acceptedCallsKeepXType(Nd4jBackend backend) {
        DataType[][] pairs = {{DataType.HALF, DataType.FLOAT}, {DataType.FLOAT, DataType.DOUBLE},
                {DataType.FLOAT, DataType.FLOAT}, {DataType.DOUBLE, DataType.DOUBLE}, {DataType.LONG, DataType.INT}};
        List<String> failures = new ArrayList<>();
        for (GradientOp op : OPS) {
            DynamicCustomOp java = op.javaOp();
            for (DataType[] pair : pairs) {
                String context = op.name() + " x " + pair[0] + ", dL/dz " + pair[1];
                DataType nativeType = nativeType(op.nativeOp(Nd4j.create(pair[0], X_SHAPE),
                        Nd4j.create(pair[1], EPS_SHAPE)));
                DataType javaType = java.calculateOutputDataTypes(Arrays.asList(pair[0], pair[1])).get(0);
                if (nativeType != pair[0]) failures.add(context + ": native " + nativeType + ", expected " + pair[0]);
                if (javaType != pair[0]) failures.add(context + ": Java " + javaType + ", expected " + pair[0]);
            }
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sliceBpTensorFormReadsDlDzAtInput3(Nd4jBackend backend) {
        INDArray x = Nd4j.create(DataType.INT, X_SHAPE);
        INDArray begin = Nd4j.createFromArray(BEGIN);
        INDArray size = Nd4j.createFromArray(SIZE);
        INDArray eps = Nd4j.createFromArray(new float[][] {{0.5f, 1.5f, -2.5f}, {3.5f, -0.5f, 100.25f}});
        INDArray gradient = Nd4j.exec(DynamicCustomOp.builder("slice_bp").addInputs(x, begin, size, eps).build())[0];
        assertEquals(DataType.FLOAT, gradient.dataType(), "slice_bp tensor form: gradient dtype from dL/dz");
        assertEquals(expected(DataType.FLOAT, eps), gradient);

        SameDiff sd = SameDiff.create();
        SliceBp java = new SliceBp(sd, sd.placeHolder("x", DataType.INT, X_SHAPE),
                sd.placeHolder("eps", DataType.FLOAT, EPS_SHAPE), sd.constant("begin", begin), sd.constant("size", size));
        assertEquals(DataType.FLOAT, java.calculateOutputDataTypes(
                Arrays.asList(DataType.INT, DataType.LONG, DataType.LONG, DataType.FLOAT)).get(0),
                "SliceBp tensor form: Java gradient dtype from dL/dz");
    }

    /** Zeros of x's shape in {@code type} with rows 1 and 2 holding dL/dz. */
    private static INDArray expected(DataType type, INDArray eps) {
        INDArray expected = Nd4j.zeros(type, X_SHAPE);
        expected.get(NDArrayIndex.interval(BEGIN[0], END[0]), NDArrayIndex.all()).assign(eps.castTo(type));
        return expected;
    }
}
