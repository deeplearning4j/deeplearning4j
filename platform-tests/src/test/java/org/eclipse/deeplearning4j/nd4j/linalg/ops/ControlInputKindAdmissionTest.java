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
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.shape.Slice;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Inputs an op reads as numbers (ADR-0166, "Inputs read as numbers"): a string at a CONTROL, INDEX or shape-value input
 * is refused at admission with STRING_READ_AS_NUMBER, while every numeric type, BOOL and FP8 stays admitted and is read
 * by value. A position whose declared type set names a string type (split) keeps its strings. Switch is not same-mode,
 * and a same-mode output whose input holds no array is refused by name.
 *
 * <p>Expected state before the fix: RED. The string calls are admitted and throw inside the body (or the shape step)
 * without the typed reason, read_list's UTF8 index is never checked at all, Switch refuses a FLOAT32 signal under a
 * BOOL condition at output 1, and slice with no input 0 dereferences a null input. With the fix: GREEN.
 */
@NativeTag
public class ControlInputKindAdmissionTest extends BaseNd4jTestWithBackends {

    /** admitInputDataType's refusal reason (DataTypeAdmission.h), also split's body refusal. */
    private static final String STRING_READ_AS_NUMBER = "STRING_READ_AS_NUMBER";
    private static final String SAME_MODE_NO_INPUT = "has no input at its position to take its type from";

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reduceSumRefusesStringAxes(Nd4jBackend backend) {
        INDArray x = grid();
        assertRefused(() -> Nd4j.exec(DynamicCustomOp.builder("reduce_sum")
                        .addInputs(x, strings(new String[] {"1"}, 1)).addOutputs(Nd4j.create(DataType.FLOAT, 2))
                        .build()),
                "input [1]", "reduce_sum with UTF8 axes");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reduceSumAdmitsFloatAndLongAxes(Nd4jBackend backend) {
        INDArray x = grid();
        double[] expected = values(x.sum(1));
        for (INDArray axes : new INDArray[] {Nd4j.createFromArray(1.0f), Nd4j.createFromArray(1L)}) {
            INDArray out = Nd4j.create(DataType.FLOAT, 2);
            Nd4j.exec(DynamicCustomOp.builder("reduce_sum").addInputs(x, axes).addOutputs(out).build());
            assertArrayEquals(expected, values(out), 0.0, "reduce_sum along " + axes.dataType() + " axes {1}");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void embeddingLookupRefusesStringIds(Nd4jBackend backend) {
        INDArray params = grid();
        assertRefused(() -> Nd4j.exec(DynamicCustomOp.builder("embedding_lookup")
                        .addInputs(params, strings(new String[] {"1"}, 1)).addIntegerArguments(0)
                        .addOutputs(Nd4j.create(DataType.FLOAT, 1, 3)).build()),
                "input [1]", "embedding_lookup with UTF8 ids");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void broadcastToRefusesStringShape(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1.0f, 2.0f, 3.0f);
        assertRefused(() -> Nd4j.exec(DynamicCustomOp.builder("broadcast_to")
                        .addInputs(x, strings(new String[] {"2", "3"}, 2)).addOutputs(Nd4j.create(DataType.FLOAT, 2, 3))
                        .build()),
                "input [1]", "broadcast_to with a UTF8 shape");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void onehotAdmitsNonIntegerDepth(Nd4jBackend backend) {
        INDArray indices = Nd4j.createFromArray(0, 2);
        double[] expected = {1, 0, 0, 0, 0, 1};
        for (DataType depthType : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.FLOAT8}) {
            INDArray depth = Nd4j.createFromArray(3.0f).castTo(depthType);
            INDArray out = Nd4j.create(DataType.FLOAT, 2, 3);
            Nd4j.exec(DynamicCustomOp.builder("onehot").addInputs(indices, depth).addIntegerArguments(-1)
                    .addOutputs(out).build());
            assertArrayEquals(expected, values(out), 0.0, "onehot with a " + depthType + " depth of 3");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void splitKeepsStringDataAndRefusesAStringAxis(Nd4jBackend backend) {
        String[] text = {"a", "b", "c", "d", "e", "f"};
        INDArray[] parts = Nd4j.exec(DynamicCustomOp.builder("split")
                .addInputs(Nd4j.scalar(1), strings(text, 2, 3)).addIntegerArguments(3).build());
        assertEquals(3, parts.length, "split of UTF8 data along an INT32 axis input into 3");
        assertEquals("a", parts[0].getString(0), "split part 0, row 0");
        assertEquals("d", parts[0].getString(1), "split part 0, row 1");
        assertEquals("c", parts[2].getString(0), "split part 2, row 0");

        assertRefused(() -> Nd4j.exec(DynamicCustomOp.builder("split")
                        .addInputs(strings(new String[] {"1"}), grid()).addIntegerArguments(3)
                        .addOutputs(Nd4j.create(DataType.FLOAT, 2, 1), Nd4j.create(DataType.FLOAT, 2, 1),
                                Nd4j.create(DataType.FLOAT, 2, 1))
                        .build()),
                "axis input [0]", "split of FLOAT32 data along a UTF8 scalar axis");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void switchReadsItsConditionAsANumber(Nd4jBackend backend) {
        INDArray x = grid();
        INDArray out0 = Nd4j.create(DataType.FLOAT, 2, 3);
        INDArray out1 = Nd4j.create(DataType.FLOAT, 2, 3);
        Nd4j.exec(DynamicCustomOp.builder("Switch").addInputs(x, Nd4j.scalar(true)).addOutputs(out0, out1).build());
        assertArrayEquals(values(x), values(out1), 0.0, "a true BOOL condition moves the FLOAT32 signal into output 1");

        assertRefused(() -> Nd4j.exec(DynamicCustomOp.builder("Switch").addInputs(x, strings(new String[] {"1"}))
                        .addOutputs(Nd4j.create(DataType.FLOAT, 2, 3), Nd4j.create(DataType.FLOAT, 2, 3)).build()),
                "input [1]", "Switch with a UTF8 condition");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void readListReadsItsIndexAsANumber(Nd4jBackend backend) {
        for (INDArray index : new INDArray[] {Nd4j.createFromArray(0), Nd4j.createFromArray(0.0f)}) {
            INDArray row = Nd4j.createFromArray(4.0f, 5.0f, 6.0f);
            try (SameDiff sd = SameDiff.create()) {
                String read = readListGraph(sd, row, index);
                Map<String, INDArray> result = sd.output(Collections.emptyMap(), read);
                assertArrayEquals(values(row), values(result.get(read)), 0.0,
                        "read_list with a " + index.dataType() + " index 0 returns the row written at 0");
            }
        }
        INDArray row = Nd4j.createFromArray(4.0f, 5.0f, 6.0f);
        try (SameDiff sd = SameDiff.create()) {
            String read = readListGraph(sd, row, strings(new String[] {"0"}, 1));
            assertRefused(() -> sd.output(Collections.emptyMap(), read), "input [1]", "read_list with a UTF8 index");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameModeOutputWithAnAbsentInputIsRefused(Nd4jBackend backend) throws Exception {
        // slice is same-mode: output 0 takes input 0's type. Inputs 1 and 2 (begin, size) are wired, input 0 is not.
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.setInputArray(1, Nd4j.createFromArray(0));
            context.setInputArray(2, Nd4j.createFromArray(2));
            context.setOutputArray(0, Nd4j.create(DataType.FLOAT, 2));
            try {
                Nd4j.exec(new Slice(), context);
                fail("slice with no input 0 was admitted");
            } catch (RuntimeException e) {
                assertTrue(causeChainContains(e, "same-mode output [0]") && causeChainContains(e, SAME_MODE_NO_INPUT),
                        "a same-mode output with no input at its position must be refused by name, got: " + e);
            }
        }
    }

    // ---- helpers ----

    /** create_list, write_list(row at 0), read_list(index): the read's variable name. */
    private static String readListGraph(SameDiff sd, INDArray row, INDArray index) {
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable afterWrite = ta.write(ta.getVar(), 0, sd.constant(row));
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return ta.read(afterWrite, sd.constant(index)).name();
    }

    private interface Call {
        void run() throws Exception;
    }

    private static void assertRefused(Call call, String position, String what) {
        try {
            call.run();
            fail(what + " was admitted");
        } catch (Exception e) {
            assertTrue(causeChainContains(e, STRING_READ_AS_NUMBER) && causeChainContains(e, position),
                    what + " must be refused with " + STRING_READ_AS_NUMBER + " at " + position + ", got: " + e);
        }
    }

    private static INDArray grid() {
        return Nd4j.createFromArray(1.0f, -1.5f, 2.0f, 3.0f, -0.5f, 0.75f).reshape('c', 2, 3);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static INDArray strings(String[] values, long... shape) {
        long[] strides = shape.length == 0 ? new long[0] : Nd4j.getStrides(shape, 'c');
        return Nd4j.create(Nd4j.createTypedBuffer(values, DataType.UTF8), shape, strides, 0L, 'c', DataType.UTF8);
    }

    private static boolean causeChainContains(Throwable error, String text) {
        for (Throwable t = error; t != null; t = t.getCause())
            if (t.getMessage() != null && t.getMessage().contains(text)) return true;
        return false;
    }
}
