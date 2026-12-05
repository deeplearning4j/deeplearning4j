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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Unit 2c (ADR 0198).
 * <ul>
 *   <li>toFlatArray / createFromFlatArray round trip of string views in UTF8/16/32. isView() is false for strings, so
 *   before 2c a view serialized its parent's whole storage under its own shape and read back the parent's first
 *   strings (getRow(1), stepped columns) or a misread header (getRow(0)).</li>
 *   <li>The reshape op with order 'f' (-102, as a leading integer argument and with a shape input) on strings and on
 *   numbers, against the Java F-order expectation: output C-order element o is the input element at o's F-order
 *   position. Before 2c its body's assign paired every non-aliased output in C order. Order 'c' (-99) is unchanged.</li>
 * </ul>
 * Expected: RED before the 2c fix; GREEN with 2b + 2c on nd4j-native.
 */
@NativeTag
public class StringSerializationAndReshapeOrderTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    private static final long[] SHAPE = {3, 4};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringViewsRoundTripThroughFlatArray(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            INDArray base = strings(type);
            roundTrip(type + " whole [3,4]", base, TEXT, failures);
            roundTrip(type + " getRow(0)", base.getRow(0), new String[] {at(0, 0), at(0, 1), at(0, 2), at(0, 3)},
                    failures);
            roundTrip(type + " getRow(1)", base.getRow(1), new String[] {at(1, 0), at(1, 1), at(1, 2), at(1, 3)},
                    failures);
            roundTrip(type + " get(all, interval(0,2,4))",
                    base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 4)),
                    new String[] {at(0, 0), at(0, 2), at(1, 0), at(1, 2), at(2, 0), at(2, 2)}, failures);
            roundTrip(type + " get(interval(1,3), interval(1,3))",
                    base.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 3)),
                    new String[] {at(1, 1), at(1, 2), at(2, 1), at(2, 2)}, failures);
        }
        report("string flat-array round trip", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reshapeOpTraversesItsOrder(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        long[][][] cases = {
                {{3, 4}, {4, 3}},
                {{2, 6}, {3, 2, 2}},
                {{12}, {3, 4}},
                {{2, 3, 2}, {6, 2}},
        };
        for (long[][] shapes : cases) {
            long[] in = shapes[0];
            long[] out = shapes[1];
            String shapesText = Arrays.toString(in) + "->" + Arrays.toString(out);
            int[] fSource = fOrderSource(in, out);
            int[] cSource = new int[fSource.length];
            for (int o = 0; o < cSource.length; o++) cSource[o] = o;
            for (DataType type : STRING_TYPES) {
                String[] fExpected = new String[fSource.length];
                String[] cExpected = new String[fSource.length];
                for (int o = 0; o < fSource.length; o++) {
                    fExpected[o] = TEXT[fSource[o]];
                    cExpected[o] = TEXT[cSource[o]];
                }
                INDArray x = strings(type, in);
                checkStrings(type + " reshape 'f' iArgs " + shapesText, reshapeWithIArgs(x, -102, out), out, fExpected,
                        failures);
                checkStrings(type + " reshape 'f' shape input " + shapesText, reshapeWithShapeInput(x, -102, out), out,
                        fExpected, failures);
                checkStrings(type + " reshape 'c' iArgs " + shapesText, reshapeWithIArgs(x, -99, out), out, cExpected,
                        failures);
            }
            INDArray numbers = Nd4j.createFromArray(indices(fSource.length)).reshape(in);
            checkNumbers("FLOAT reshape 'f' iArgs " + shapesText, reshapeWithIArgs(numbers, -102, out), out, fSource,
                    failures);
            checkNumbers("FLOAT reshape 'f' shape input " + shapesText, reshapeWithShapeInput(numbers, -102, out), out,
                    fSource, failures);
            checkNumbers("FLOAT reshape 'c' iArgs " + shapesText, reshapeWithIArgs(numbers, -99, out), out, cSource,
                    failures);
        }
        report("reshape order", failures);
    }

    private interface Producer {
        INDArray get();
    }

    private static Producer reshapeWithIArgs(INDArray x, long order, long[] shape) {
        long[] args = new long[shape.length + 1];
        args[0] = order;
        System.arraycopy(shape, 0, args, 1, shape.length);
        return () -> Nd4j.exec(DynamicCustomOp.builder("reshape").addInputs(x).addIntegerArguments(args).build())[0];
    }

    private static Producer reshapeWithShapeInput(INDArray x, long order, long[] shape) {
        return () -> Nd4j.exec(DynamicCustomOp.builder("reshape").addInputs(x, Nd4j.createFromArray(shape))
                .addIntegerArguments(order).build())[0];
    }

    /** Output C-order element o is the input element at o's F-order position; returns that element's C index. */
    private static int[] fOrderSource(long[] in, long[] out) {
        int count = 1;
        for (long e : out) count *= (int) e;
        long[] inCStride = new long[in.length];
        for (int d = in.length - 1, s = 1; d >= 0; d--) {
            inCStride[d] = s;
            s *= (int) in[d];
        }
        int[] source = new int[count];
        for (int o = 0; o < count; o++) {
            long rest = o;
            long position = 0;
            long[] coordinates = new long[out.length];
            for (int d = out.length - 1; d >= 0; d--) {
                coordinates[d] = rest % out[d];
                rest /= out[d];
            }
            for (int d = out.length - 1; d >= 0; d--) position = position * out[d] + coordinates[d];
            long slot = 0;
            for (int d = 0; d < in.length; d++) {
                slot += (position % in[d]) * inCStride[d];
                position /= in[d];
            }
            source[o] = (int) slot;
        }
        return source;
    }

    private static float[] indices(int n) {
        float[] values = new float[n];
        for (int i = 0; i < n; i++) values[i] = i;
        return values;
    }

    private static String at(int r, int c) {
        return TEXT[r * 4 + c];
    }

    private static INDArray strings(DataType type) {
        return strings(type, SHAPE);
    }

    private static INDArray strings(DataType type, long[] shape) {
        return Nd4j.create(Nd4j.createTypedBuffer(TEXT, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    private static void roundTrip(String context, INDArray array, String[] expected, List<String> failures) {
        INDArray restored;
        try {
            FlatBufferBuilder builder = new FlatBufferBuilder(0);
            int offset = array.toFlatArray(builder);
            builder.finish(offset);
            restored = Nd4j.createFromFlatArray(FlatArray.getRootAsFlatArray(builder.dataBuffer()));
        } catch (RuntimeException e) {
            failures.add(context + ": round trip threw " + firstLine(e));
            return;
        }
        if (restored.dataType() != array.dataType()) {
            failures.add(context + ": dtype " + restored.dataType() + ", expected " + array.dataType());
            return;
        }
        checkStrings(context, () -> restored, array.shape(), expected, failures);
    }

    private static void checkStrings(String context, Producer producer, long[] shape, String[] expected,
                                     List<String> failures) {
        INDArray out;
        try {
            out = producer.get();
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        if (!Arrays.equals(shape, out.shape())) {
            failures.add(context + ": shape " + Arrays.toString(out.shape()) + ", expected " + Arrays.toString(shape));
            return;
        }
        for (int o = 0; o < expected.length; o++) {
            String got = out.getString(o);
            if (!expected[o].equals(got)) {
                failures.add(context + ": element " + o + " expected '" + expected[o] + "' got '" + got + "'");
                return;
            }
        }
    }

    private static void checkNumbers(String context, Producer producer, long[] shape, int[] expected,
                                     List<String> failures) {
        INDArray out;
        try {
            out = producer.get();
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        if (!Arrays.equals(shape, out.shape())) {
            failures.add(context + ": shape " + Arrays.toString(out.shape()) + ", expected " + Arrays.toString(shape));
            return;
        }
        float[] got = out.dup('c').reshape('c', new long[] {out.length()}).toFloatVector();
        for (int o = 0; o < expected.length; o++) {
            if (got[o] != expected[o]) {
                failures.add(context + ": element " + o + " expected " + expected[o] + " got " + got[o]);
                return;
            }
        }
    }

    private static void report(String what, List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " " + what + " mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String message = String.valueOf(root.getMessage());
        int newline = message.indexOf('\n');
        return root.getClass().getSimpleName() + ": " + (newline < 0 ? message : message.substring(0, newline));
    }
}
