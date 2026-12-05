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

import lombok.val;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.BaseDataBuffer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A string array written to a stream and read back must hold the same strings. DataBuffer.write wrote only a header for
 * the string types and DataBuffer.read could not read one, so every stream round trip of a string array (Nd4j.write /
 * Nd4j.read, Java serialization through BaseNDArrayProxy, DataBuffer.write / DataBuffer.read) lost its contents.
 *
 * <p>For UTF8, UTF16 and UTF32, an array built in Java (with an empty string and characters outside the BMP) and an
 * array whose storage a native scatter_upd grew in place go through each round trip. The result must give the same
 * strings through getString, and its asBytes must be exactly StringStorage.encode of those strings. The DataBuffer round
 * trip reads into an existing buffer that held one string, so the storage must be installed over a different count.
 *
 * <p>Expected before the fix: RED (empty or failed reads for every type and path). With it: GREEN.
 */
@NativeTag
public class StringStorageSerializationRoundTripTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final long[] SHAPE = {3, 2};
    private static final long[] UPDATE_SHAPE = {2, 2};
    private static final int[] ROWS = {2, 0};
    private static final String GROWTH = "-grown-well-past-the-original-allocation-é𝄞漢";
    private static final String[] BUILT = {"", "a", "é𝄞漢", "plain ascii text", "tab\tand\nnewline", "z"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringArraysSurviveEveryStreamRoundTrip(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            String context = type + " built in Java";
            try {
                roundTrips(context, strings(BUILT, type, SHAPE), type, BUILT, failures);
            } catch (RuntimeException e) {
                failures.add(context + ": building the array threw " + reason(e));
            }

            String[] operand = shortText("o", 6);
            String[] updates = longText("u", 4);
            String[] expected = operand.clone();
            for (int e = 0; e < ROWS.length; e++) {
                expected[ROWS[e] * 2] = updates[e * 2];
                expected[ROWS[e] * 2 + 1] = updates[e * 2 + 1];
            }
            context = type + " grown in place by scatter_upd";
            try {
                INDArray grown = strings(operand, type, SHAPE);
                Nd4j.exec(DynamicCustomOp.builder("scatter_upd")
                        .addInputs(grown, Nd4j.createFromArray(ROWS), strings(updates, type, UPDATE_SHAPE))
                        .addOutputs(grown).callInplace(true).build());
                roundTrips(context, grown, type, expected, failures);
            } catch (RuntimeException e) {
                failures.add(context + ": scatter_upd threw " + reason(e));
            }
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " failures:\n" + String.join("\n", failures));
        }
    }

    /**
     * A string stream written before the storage format holds its header alone. Reading one must throw the named
     * pre-format error, whether more data follows (here another buffer's stream) or the stream ends: the bytes after
     * the header are never parsed as string storage.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preFormatStringStreamIsNamedNotParsed(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            for (boolean followed : new boolean[]{true, false}) {
                String context = type + " pre-format stream " + (followed ? "followed by a FLOAT buffer" : "at end of stream");
                try {
                    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                    try (DataOutputStream out = new DataOutputStream(bytes)) {
                        // What DataBuffer.write wrote for a string buffer before the format: the header, nothing else.
                        out.writeUTF(DataBuffer.AllocationMode.MIXED_DATA_TYPES.name());
                        out.writeLong(40);
                        out.writeUTF(type.name());
                        if (followed) {
                            Nd4j.createFromArray(1f, 2f, 3f).data().write(out);
                        }
                    }
                    DataBuffer target = Nd4j.createTypedBuffer(new String[]{"held before the read"}, type);
                    try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
                        val header = BaseDataBuffer.readHeader(in);
                        try {
                            target.read(in, header.getLeft(), header.getMiddle(), header.getRight());
                            failures.add(context + ": read without an error");
                        } catch (IllegalStateException e) {
                            if (!String.valueOf(e.getMessage()).startsWith("string stream without storage")) {
                                failures.add(context + ": threw an unnamed error " + reason(e));
                            }
                        }
                    }
                } catch (Exception e) {
                    failures.add(context + ": threw " + reason(e));
                }
            }
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " failures:\n" + String.join("\n", failures));
        }
    }

    private static void roundTrips(String context, INDArray source, DataType type, String[] expected,
                                   List<String> failures) {
        String path = context + ": Nd4j.write / Nd4j.read";
        try {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (DataOutputStream out = new DataOutputStream(bytes)) {
                Nd4j.write(source, out);
            }
            INDArray restored;
            try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
                restored = Nd4j.read(in);
            }
            verify(path, restored, type, expected, failures);
        } catch (Exception e) {
            failures.add(path + " threw " + reason(e));
        }

        path = context + ": Java serialization";
        try {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
                out.writeObject(source);
            }
            Object restored;
            try (ObjectInputStream in = new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
                restored = in.readObject();
            }
            if (!(restored instanceof INDArray)) {
                failures.add(path + " restored a " + (restored == null ? "null" : restored.getClass().getName()));
            } else {
                verify(path, (INDArray) restored, type, expected, failures);
            }
        } catch (Exception e) {
            failures.add(path + " threw " + reason(e));
        }

        path = context + ": DataBuffer.write, DataBuffer.read into a one-string buffer";
        try {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (DataOutputStream out = new DataOutputStream(bytes)) {
                source.data().write(out);
            }
            DataBuffer target = Nd4j.createTypedBuffer(new String[]{"held before the read"}, type);
            try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
                val header = BaseDataBuffer.readHeader(in);
                target.read(in, header.getLeft(), header.getMiddle(), header.getRight());
            }
            verify(path, Nd4j.create(target, SHAPE, Nd4j.getStrides(SHAPE, 'c'), 0L, 'c', type), type, expected,
                    failures);
        } catch (Exception e) {
            failures.add(path + " threw " + reason(e));
        }
    }

    private static void verify(String context, INDArray got, DataType type, String[] expected,
                               List<String> failures) {
        if (got.dataType() != type) {
            failures.add(context + ": restored a " + got.dataType() + " array, expected " + type);
            return;
        }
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
        try {
            byte[] want = StringStorage.encode(Arrays.asList(expected), type);
            byte[] bytes = got.data().asBytes();
            if (!Arrays.equals(want, bytes)) {
                failures.add(context + ": asBytes() returned " + bytes.length + " bytes that are not the "
                        + want.length + "-byte storage of the expected strings");
            }
        } catch (RuntimeException e) {
            failures.add(context + ": asBytes() threw " + reason(e));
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
        if (root == e) return e.getClass().getSimpleName() + ": " + outer;
        return e.getClass().getSimpleName() + ": " + outer + " <- " + root.getClass().getSimpleName() + ": "
                + String.valueOf(root.getMessage()).split("\n")[0];
    }
}
