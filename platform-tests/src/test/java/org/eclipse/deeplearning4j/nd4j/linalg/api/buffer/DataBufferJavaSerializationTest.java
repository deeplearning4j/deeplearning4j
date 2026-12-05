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
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A DataBuffer written with ObjectOutputStream and read back with ObjectInputStream must be the same buffer type with
 * the same contents, usable as backend storage. VulkanDataBuffer held its runtime, native libraries and affinity
 * manager in non-transient final fields and every backend held its owner device (DeviceDescriptor, not Serializable)
 * in a non-transient field, so writing threw NotSerializableException, and a Vulkan buffer read back would have had no
 * handles to allocate or write through.
 *
 * <p>Each source buffer first has its owner device bound (HybridDataBuffer.getOwnerDevice), the state routing leaves
 * on any buffer an op has used. A FLOAT buffer must then round trip to the same values and feed an op; a UTF8 buffer
 * must round trip to the same strings (getString) and the same storage (asBytes == StringStorage.encode).
 *
 * <p>Expected before the fix: RED (NotSerializableException). With it: GREEN.
 */
@NativeTag
public class DataBufferJavaSerializationTest extends BaseNd4jTestWithBackends {

    private static final float[] FLOATS = {1.5f, -2f, 3.25f, 0f, 7f};
    private static final String[] STRINGS = {"", "a", "é𝄞漢", "plain ascii text"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floatAndStringBuffersRoundTripThroughObjectStreams(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();

        try {
            DataBuffer source = Nd4j.createBuffer(FLOATS);
            bindOwnerDevice(source);
            DataBuffer restored = roundTrip(source);
            if (sameKind("FLOAT", source, restored, DataType.FLOAT, failures)) {
                float[] values = restored.asFloat();
                if (!Arrays.equals(FLOATS, values)) {
                    failures.add("FLOAT: restored " + Arrays.toString(values) + ", expected " + Arrays.toString(FLOATS));
                } else {
                    // The restored buffer must work as backend storage: an op reads it into a new array.
                    INDArray plusOne = Nd4j.create(restored, new long[]{FLOATS.length}, new long[]{1}, 0L, 'c',
                            DataType.FLOAT).add(1.0);
                    float[] got = plusOne.toFloatVector();
                    for (int i = 0; i < FLOATS.length; i++) {
                        if (got[i] != FLOATS[i] + 1f) {
                            failures.add("FLOAT: add(1) on the restored buffer gave " + Arrays.toString(got));
                            break;
                        }
                    }
                }
            }
        } catch (Exception e) {
            failures.add("FLOAT: threw " + reason(e));
        }

        try {
            DataBuffer source = Nd4j.createTypedBuffer(STRINGS, DataType.UTF8);
            bindOwnerDevice(source);
            DataBuffer restored = roundTrip(source);
            if (sameKind("UTF8", source, restored, DataType.UTF8, failures)) {
                byte[] want = StringStorage.encode(Arrays.asList(STRINGS), DataType.UTF8);
                byte[] bytes = restored.asBytes();
                if (!Arrays.equals(want, bytes)) {
                    failures.add("UTF8: asBytes() returned " + bytes.length + " bytes that are not the " + want.length
                            + "-byte storage of the strings");
                }
                INDArray strings = Nd4j.create(restored, new long[]{STRINGS.length}, new long[]{1}, 0L, 'c',
                        DataType.UTF8);
                for (int i = 0; i < STRINGS.length; i++) {
                    String value = strings.getString(i);
                    if (!STRINGS[i].equals(value)) {
                        failures.add("UTF8 [" + i + "] = \"" + value + "\", expected \"" + STRINGS[i] + "\"");
                        break;
                    }
                }
            }
        } catch (Exception e) {
            failures.add("UTF8: threw " + reason(e));
        }

        if (!failures.isEmpty()) {
            fail(failures.size() + " failures:\n" + String.join("\n", failures));
        }
    }

    /** Binds the owner device, as routing does for any buffer an op has used: DeviceDescriptor is not Serializable. */
    private static void bindOwnerDevice(DataBuffer buffer) {
        if (buffer instanceof HybridDataBuffer) {
            ((HybridDataBuffer) buffer).getOwnerDevice();
        }
    }

    private static boolean sameKind(String context, DataBuffer source, DataBuffer restored, DataType type,
                                    List<String> failures) {
        if (restored == null) {
            failures.add(context + ": restored null");
            return false;
        }
        if (restored.getClass() != source.getClass()) {
            failures.add(context + ": restored a " + restored.getClass().getName() + " from a "
                    + source.getClass().getName());
            return false;
        }
        if (restored.dataType() != type) {
            failures.add(context + ": restored a " + restored.dataType() + " buffer");
            return false;
        }
        return true;
    }

    private static DataBuffer roundTrip(DataBuffer source) throws IOException, ClassNotFoundException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
            out.writeObject(source);
        }
        try (ObjectInputStream in = new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
            return (DataBuffer) in.readObject();
        }
    }

    private static String reason(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String outer = e.getClass().getSimpleName() + ": " + String.valueOf(e.getMessage()).split("\n")[0];
        if (root == e) return outer;
        return outer + " <- " + root.getClass().getSimpleName() + ": " + String.valueOf(root.getMessage()).split("\n")[0];
    }
}
