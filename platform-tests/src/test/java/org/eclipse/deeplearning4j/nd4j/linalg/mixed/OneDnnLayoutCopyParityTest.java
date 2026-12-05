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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Flatten2D;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Slice;
import org.nd4j.linalg.api.ops.impl.shape.Split;
import org.nd4j.linalg.api.ops.impl.shape.SplitV;
import org.nd4j.linalg.api.ops.impl.shape.Squeeze;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.shape.Unstack;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Helpers-on against helpers-off parity of the oneDNN LAYOUT/1 rows (onednnLayoutPrimitives.cpp) at every storage
 * type they register: every fixed-width element (onednnOps.cpp copyStorages). A layout copy computes nothing, so the
 * oneDNN row's output must hold the native op's bytes exactly. The inputs carry the bit patterns a reorder through
 * f32 would change: -0, denormals, signalling NaNs with payloads, 32-bit integers above 2^24, 64-bit integers above
 * 2^53, and every byte value. Each case also proves through op timing that the oneDNN row took the call, so a row
 * that declined cannot pass by running native twice.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class OneDnnLayoutCopyParityTest {

    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL};

    /** Bit patterns per element width (bytes 1, 2, 4, 8); written little-endian, the low {@code width} bytes. */
    private static final long[] WORDS_2 = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x7E00, 0x7D55, 0x7C01, 0xFE01,
            0x7C00, 0xFC00, 0x7FFF, 0x7F81, 0xFFC1, 0x007F, 0x3C00};
    private static final long[] WORDS_4 = {0x00000000L, 0x80000000L, 0x00000001L, 0x80000001L, 0x007FFFFFL,
            0x7FC00000L, 0x7FA00001L, 0x7F800001L, 0xFFC00001L, 0x7F800000L, 0xFF800000L, 0x01000001L, 0xFEFFFFFFL,
            0x7FFFFFFFL, 0x7FFFFFC1L, 0x3F800000L};
    private static final long[] WORDS_8 = {0x0L, 0x8000000000000000L, 0x1L, 0x8000000000000001L,
            0x000FFFFFFFFFFFFFL, 0x7FF8000000000000L, 0x7FF4000000000001L, 0x7FF0000000000001L, 0xFFF8000000000001L,
            0x7FF0000000000000L, 0x0020000000000001L, 0xFFDFFFFFFFFFFFFFL, 0x7FFFFFFFFFFFFFFFL, 0x3FF0000000000000L};

    /** One LAYOUT/1 call: the declarable op op timing names, and whether its row admits only dense operands. */
    enum Call {
        TRANSPOSE("transpose", false),
        PERMUTE("permute", false),
        SQUEEZE("squeeze", true),
        FLATTEN_2D("flatten_2d", true),
        SLICE("slice", false),
        STRIDED_SLICE("strided_slice", false),
        CONCAT("concat", false),
        SPLIT("split", false),
        SPLIT_V("split_v", false),
        UNSTACK("unstack", false);

        final String op;
        final boolean denseOnly;

        Call(String op, boolean denseOnly) {
            this.op = op;
            this.denseOnly = denseOnly;
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (Call call : Call.values())
            for (DataType type : TYPES)
                for (boolean view : new boolean[]{false, true})
                    if (!view || !call.denseOnly) out.add(Arguments.of(call, type, view));
        return out.stream();
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** A fresh C-order array of {@code shape} whose elements cycle through the width's bit patterns from {@code phase}. */
    private static INDArray specials(DataType type, long[] shape, int phase) {
        INDArray array = Nd4j.create(type, shape);
        int width = type.width();
        ByteBuffer bytes = array.data().asNio();
        for (long i = 0; i < array.length(); i++) {
            long word = word(type, (int) ((i + phase) % 256));
            for (int b = 0; b < width; b++) bytes.put((int) (i * width + b), (byte) (word >>> (8 * b)));
        }
        return array;
    }

    private static long word(DataType type, int index) {
        if (type == DataType.BOOL) return index & 1;
        switch (type.width()) {
            case 1: return (index * 37L + 128) & 0xFF;
            case 2: return WORDS_2[index % WORDS_2.length];
            case 4: return WORDS_4[index % WORDS_4.length];
            default: return WORDS_8[index % WORDS_8.length];
        }
    }

    /** The call's input: shape [4, 6, 8] (SQUEEZE: [4, 1, 48]), dense, or a transposed view of a [8, 6, 4] array. */
    private static INDArray input(Call call, DataType type, boolean view, int phase) {
        if (call == Call.SQUEEZE) return specials(type, new long[]{4, 1, 48}, phase);
        if (!view) return specials(type, new long[]{4, 6, 8}, phase);
        return specials(type, new long[]{8, 6, 4}, phase).permute(2, 1, 0);
    }

    private static INDArray[] run(Call call, INDArray x, INDArray second) {
        CustomOp op;
        switch (call) {
            case TRANSPOSE: op = new Transpose(x); break;
            case PERMUTE: op = new Permute(x, 2, 0, 1); break;
            case SQUEEZE: op = new Squeeze(x, 1); break;
            case FLATTEN_2D: op = new Flatten2D(x, 1); break;
            case SLICE: op = new Slice(x, new int[]{1, 2, 3}, 2, 3, 4); break;
            case STRIDED_SLICE:
                op = new StridedSlice(x, new long[]{0, 1, 1}, new long[]{4, 6, 8}, new long[]{2, 2, 3}, 0, 0, 0, 0, 0);
                break;
            case CONCAT: op = new Concat(new INDArray[]{x, second}, 1); break;
            case SPLIT: op = new Split(x, 2, 2); break;
            case SPLIT_V: op = new SplitV(x, Nd4j.createFromArray(3, 5), 2, 2); break;
            case UNSTACK: {
                INDArray[] outputs = new INDArray[(int) x.size(0)];
                for (int i = 0; i < outputs.length; i++) outputs[i] = Nd4j.create(x.dataType(), x.size(1), x.size(2));
                op = new Unstack(x, outputs, 0);
                break;
            }
            default: throw new IllegalArgumentException(call.name());
        }
        INDArray[] outputs = Nd4j.exec(op);
        INDArray[] copies = new INDArray[outputs.length];
        for (int i = 0; i < outputs.length; i++) copies[i] = outputs[i].dup('c');
        return copies;
    }

    private static byte[] raw(INDArray array) {
        byte[] bytes = new byte[Math.toIntExact(array.length() * array.dataType().width())];
        array.data().asNio().duplicate().get(bytes);
        return bytes;
    }

    @ParameterizedTest(name = "{0}/{1}/view={2}")
    @MethodSource("cases")
    void oneDnnLayoutCopyMatchesNativeBitForBit(Call call, DataType type, boolean view) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "the oneDNN LAYOUT/1 rows are CPU rows");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"), "HAVE_ONEDNN");
        INDArray x = input(call, type, view, 0);
        INDArray second = input(call, type, view, 5);

        INDArray[] expected = withHelpers(false, () -> run(call, x, second));
        INDArray[][] actual = new INDArray[1][];
        boolean ran = withHelpers(true, () -> HelperEngineTiming.helperRanOn(call.op, HelperEngineTiming.ONEDNN,
                () -> actual[0] = run(call, x, second)));
        String context = call + "/" + type + "/view=" + view;
        assertTrue(ran, context + ": the oneDNN LAYOUT/1 row did not take the call");

        assertEquals(expected.length, actual[0].length, context + ": output count");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i].dataType(), actual[0][i].dataType(), context + ": output " + i + " dtype");
            assertArrayEquals(expected[i].shape(), actual[0][i].shape(), context + ": output " + i + " shape");
            assertArrayEquals(raw(expected[i]), raw(actual[0][i]),
                    context + ": output " + i + " bytes differ from helpers-off native");
        }
    }
}
