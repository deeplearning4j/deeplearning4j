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
import org.nd4j.linalg.api.buffer.StringStorage;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A string buffer made from a ByteBuffer holding StringStorage (the offset header, then the payload) keeps its word
 * count, so every string reads back through the array and through the executioner. Bytes past the payload end the
 * header records are not part of the storage, and storage whose offsets are not a string layout is refused.
 *
 * <p>Expected before the fix: RED. createBuffer(ByteBuffer, UTF*, n) kept no word count (getString threw or read
 * nothing; UTF16/UTF32 were not even allocated), and the CPU executioner's getString returned "" for every buffer.
 * With it: GREEN.
 */
@NativeTag
public class StringByteBufferStorageTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final List<String> TEXT = Arrays.asList("héllo", "", "𝄞 clef", "last\u0000nul",
            "漢字");

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void byteBufferStringStorageKeepsEveryString(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            byte[] storage = StringStorage.encode(TEXT, type);
            check(type + " createBuffer", type, storage, 0, false, failures);
            check(type + " createBufferCpuOnly", type, storage, 0, true, failures);
            check(type + " createBuffer with trailing bytes", type, storage, 16, false, failures);

            // Offset 2 below offset 1: not a string layout.
            byte[] corrupt = storage.clone();
            ByteBuffer.wrap(corrupt).order(ByteOrder.nativeOrder()).putLong(2 * Long.BYTES, -8L);
            try {
                Nd4j.createBuffer(direct(corrupt, 0), type, TEXT.size());
                failures.add(type + " decreasing offsets: was accepted");
            } catch (RuntimeException expected) {
                // refused
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " ByteBuffer string storage mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static ByteBuffer direct(byte[] storage, int trailing) {
        ByteBuffer buffer = ByteBuffer.allocateDirect(storage.length + trailing).order(ByteOrder.nativeOrder());
        buffer.put(storage);
        for (int i = 0; i < trailing; i++) {
            buffer.put((byte) 0x5A);
        }
        buffer.rewind();
        return buffer;
    }

    private static void check(String context, DataType type, byte[] storage, int trailing, boolean cpuOnly,
                              List<String> failures) {
        DataBuffer buffer;
        INDArray array;
        try {
            ByteBuffer bytes = direct(storage, trailing);
            buffer = cpuOnly ? Nd4j.createBufferCpuOnly(bytes, type, TEXT.size())
                    : Nd4j.createBuffer(bytes, type, TEXT.size());
            long[] shape = {TEXT.size()};
            array = Nd4j.create(buffer, shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e);
            return;
        }
        if (array.dataType() != type) {
            failures.add(context + ": " + array.dataType() + ", expected " + type);
            return;
        }
        for (int i = 0; i < TEXT.size(); i++) {
            String want = TEXT.get(i);
            try {
                String viaArray = array.getString(i);
                String viaExecutioner = Nd4j.getExecutioner().getString(buffer, i);
                if (!want.equals(viaArray)) {
                    failures.add(context + " [" + i + "] getString: expected \"" + want + "\", got \"" + viaArray + "\"");
                }
                if (!want.equals(viaExecutioner)) {
                    failures.add(context + " [" + i + "] executioner getString: expected \"" + want + "\", got \""
                            + viaExecutioner + "\"");
                }
            } catch (RuntimeException e) {
                failures.add(context + " [" + i + "]: threw " + e);
                return;
            }
        }
    }
}
