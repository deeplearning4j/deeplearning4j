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

import com.google.flatbuffers.FlatBufferBuilder;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.graph.FlatArray;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A native string write that grows a Java-allocated string array's storage reallocates it (strings::writeStrings ->
 * DataBuffer::expand frees the old primary on every backend). Every Java reader must then see the NEW strings: the
 * array's own getString, INDArray.dup(), DataBuffer.dup(), DataBuffer.asBytes() and a FlatArray round trip, for both
 * an in-place scatter_upd and a scatter_upd into a separate Java-allocated output.
 *
 * <p>The replacement strings are far longer than the originals, so the storage must grow. A reader that keeps the
 * address or byte length captured when the buffer was built reads the freed block (still holding the OLD strings, or
 * allocator metadata over its header) at the OLD length, and mismatches deterministically: no sanitizer is needed.
 *
 * <p>Expected before the fix: RED (stale/short reads; asBytes refuses UTF16/UTF32). With it: GREEN.
 */
@NativeTag
public class StringStorageGrowthReadbackTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final long[] SHAPE = {3, 2};
    private static final long[] UPDATE_SHAPE = {2, 2};
    private static final int[] ROWS = {2, 0};
    private static final String GROWTH = "-grown-well-past-the-original-allocation-é𝄞漢";

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void grownStringStorageReadsBackThroughEveryReader(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            String[] operand = shortText("o", 6);
            String[] updates = longText("u", 4);
            String[] expected = operand.clone();
            for (int e = 0; e < ROWS.length; e++) {
                expected[ROWS[e] * 2] = updates[e * 2];
                expected[ROWS[e] * 2 + 1] = updates[e * 2 + 1];
            }

            String context = type + " in-place scatter_upd, storage grown";
            INDArray inPlace = strings(operand, type, SHAPE);
            if (run(context, DynamicCustomOp.builder("scatter_upd")
                    .addInputs(inPlace, Nd4j.createFromArray(ROWS), strings(updates, type, UPDATE_SHAPE))
                    .addOutputs(inPlace).callInplace(true).build(), failures)) {
                readBack(context, inPlace, type, expected, failures);
            }

            context = type + " scatter_upd into a Java-allocated output, storage grown";
            INDArray output = strings(shortText("z", 6), type, SHAPE);
            if (run(context, DynamicCustomOp.builder("scatter_upd")
                    .addInputs(strings(operand, type, SHAPE), Nd4j.createFromArray(ROWS),
                            strings(updates, type, UPDATE_SHAPE))
                    .addOutputs(output).build(), failures)) {
                readBack(context, output, type, expected, failures);
            }
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " failures:\n" + String.join("\n", failures));
        }
    }

    private static void readBack(String context, INDArray got, DataType type, String[] expected,
                                 List<String> failures) {
        compare(context + ": getString", got, expected, failures);
        try {
            compare(context + ": INDArray.dup()", got.dup(), expected, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": INDArray.dup() threw " + reason(e));
        }
        try {
            DataBuffer copy = got.data().dup();
            compare(context + ": DataBuffer.dup()",
                    Nd4j.create(copy, SHAPE, Nd4j.getStrides(SHAPE, 'c'), 0L, 'c', type), expected, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": DataBuffer.dup() threw " + reason(e));
        }
        try {
            byte[] want = StringStorage.encode(Arrays.asList(expected), type);
            byte[] bytes = got.data().asBytes();
            if (!Arrays.equals(want, bytes)) {
                failures.add(context + ": asBytes() returned " + bytes.length + " bytes that are not the "
                        + want.length + "-byte storage of the new strings");
            }
        } catch (RuntimeException e) {
            failures.add(context + ": asBytes() threw " + reason(e));
        }
        try {
            FlatBufferBuilder builder = new FlatBufferBuilder(0);
            builder.finish(got.toFlatArray(builder));
            INDArray restored = Nd4j.createFromFlatArray(FlatArray.getRootAsFlatArray(builder.dataBuffer()));
            compare(context + ": FlatArray round trip", restored, expected, failures);
        } catch (RuntimeException e) {
            failures.add(context + ": FlatArray round trip threw " + reason(e));
        }
    }

    private static boolean run(String context, DynamicCustomOp op, List<String> failures) {
        try {
            Nd4j.exec(op);
            return true;
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e));
            return false;
        }
    }

    private static void compare(String context, INDArray got, String[] expected, List<String> failures) {
        if (got.length() != expected.length) {
            failures.add(context + ": " + got.length() + " strings, expected " + expected.length);
            return;
        }
        for (int i = 0; i < expected.length; i++) {
            String value;
            try {
                value = got.getString(i);
            } catch (RuntimeException e) {
                failures.add(context + " [" + i + "]: getString threw " + reason(e));
                return;
            }
            if (!expected[i].equals(value)) {
                failures.add(context + " [" + i + "] = \"" + value + "\", expected \"" + expected[i] + "\"");
                return;
            }
        }
    }

    private static String[] shortText(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) values[i] = prefix + i;
        return values;
    }

    private static String[] longText(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) {
            StringBuilder text = new StringBuilder(prefix).append(i);
            for (int r = 0; r < 4; r++) text.append(GROWTH);
            values[i] = text.toString();
        }
        return values;
    }

    private static INDArray strings(String[] values, DataType type, long... shape) {
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    private static String reason(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String outer = String.valueOf(e.getMessage()).split("\n")[0];
        if (root == e) return outer;
        return outer + " <- " + String.valueOf(root.getMessage()).split("\n")[0];
    }
}
