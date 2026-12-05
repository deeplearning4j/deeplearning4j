/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Red rows for INC-cbe2b78b511d: in-place to_* ops.
 *
 * <p>(a) An in-place call whose target dtype differs from the input's cannot alias the input: DeclarableOp::getZ
 * allocates a fresh output of the resolved dtype and publishes it as the context's output (DeclarableOp.cpp
 * allocatePromotedInplaceOutput / getZ; "x itself is left completely untouched"). The framework contract is therefore
 * "getZ allocates, the body fills it". On the old code every to_* body skips the copy on block.isInplace()
 * (to_*.cpp:34), so the published output is returned uninitialised.
 *
 * <p>(b) to_uint64 / to_uint32 declare INT8 / INT32 as their allowed output types while their shape functions produce
 * UINT64 / UINT32; the in-place path resolves the output dtype from the descriptor, so it picked the wrong type (and, for
 * an INT8 input to to_uint64, aliased the input instead of converting).
 *
 * <p>Inputs are small positive integers, exact in every type, so the cast is exact and a stale/uninitialised output can
 * never match by accident.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class ToDtypeInplacePromotionTest extends BaseNd4jTestWithBackends {

    private static final String[] OPS = {
            "to_double", "to_float16", "to_float32", "to_int32", "to_int64", "to_uint32", "to_uint64"};
    private static final DataType[] TARGETS = {
            DataType.DOUBLE, DataType.HALF, DataType.FLOAT, DataType.INT, DataType.LONG, DataType.UINT32,
            DataType.UINT64};
    /** to_* DECLARE_TYPES: ANY input. */
    private static final DataType[] INPUT_TYPES = {
            DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT,
            DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT,
            DataType.DOUBLE};
    private static final long[] SHAPE = {4, 5};

    public static Stream<Arguments> cases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (int o = 0; o < OPS.length; o++)
                for (DataType input : INPUT_TYPES)
                    arguments.add(Arguments.of(OPS[o] + "/from=" + input, backend, OPS[o], TARGETS[o], input));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void inPlaceConversionFillsTheTargetDtype(String name, Nd4jBackend backend, String opName, DataType target,
                                                     DataType inputType) throws Exception {
        double[] values = values(inputType);
        INDArray x = Nd4j.create(values, SHAPE, DataType.DOUBLE).castTo(inputType);
        double[] before = x.dup().castTo(DataType.DOUBLE).data().asDouble();

        CustomOp op = DynamicCustomOp.builder(opName).addInputs(x).callInplace(true).build();
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.markInplace(true);
            context.setInputArrays(x);
            Nd4j.exec(op, context);

            INDArray result;
            if (inputType == target) {
                // Same dtype: a true in-place no-op; the input itself is the result.
                result = x;
            } else {
                result = context.getOutputArrayNative(0);
                assertNotNull(result, name + ": a promoting in-place call published no output");
                // The input is never written by a promoting in-place call.
                assertValues(name + ": input", before, x.dup().castTo(DataType.DOUBLE).data().asDouble());
            }
            assertEquals(target, result.dataType(), name + ": output dtype");
            assertValues(name + ": output", values, result.dup().castTo(DataType.DOUBLE).data().asDouble());
        }
    }

    /** 1..n for numeric inputs (exact in HALF/BFLOAT16 and every integer type); alternating 0/1 for BOOL. */
    private static double[] values(DataType inputType) {
        double[] v = new double[(int) (SHAPE[0] * SHAPE[1])];
        for (int i = 0; i < v.length; i++) v[i] = inputType == DataType.BOOL ? (i % 2) : (i + 1);
        return v;
    }

    private static void assertValues(String context, double[] expected, double[] actual) {
        assertEquals(expected.length, actual.length, context + ": length");
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i] && mismatches++ < 8)
                report.append("\n  [").append(i).append("] expected=").append(expected[i]).append(" actual=")
                        .append(actual[i]);
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + expected.length + " elements differ:" + report);
    }
}
