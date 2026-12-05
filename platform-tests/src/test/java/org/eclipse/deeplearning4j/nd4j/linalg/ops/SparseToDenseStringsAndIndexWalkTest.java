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
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * compat_sparse_to_dense (TF SparseToDense): indices hold one coordinate tuple per sparse value, values one value per
 * tuple or a scalar every tuple takes, a later tuple replaces an earlier one naming the same element, every other
 * element takes the default (an empty string / zero without one), and an out-of-range coordinate is an error. The oracle
 * is the same scatter in Java over the dense C-order element list.
 *
 * <p>Expected before the fix: RED. Every string case is wrong (the string branch never advanced its offsets -- every
 * header entry after the first was 0 -- nor its index tuple); the scalar-value cases place only the first index; the
 * out-of-range cases do not throw (the coordinate was never checked). With it: GREEN on nd4j-native.
 */
@NativeTag
public class SparseToDenseStringsAndIndexWalkTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};
    private static final long[] SHAPE = {3, 4};
    /** Tuples in no particular order, with (0,1) named twice: the later value wins. */
    private static final long[][] TUPLES = {{0, 1}, {2, 3}, {1, 0}, {0, 1}, {2, 0}};
    private static final String[] VALUES = {"héllo", "𝄞", "", "last\u0000nul", "漢"};
    private static final String DEFAULT = "dflt€";

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sparseToDensePlacesEveryValueAndRejectsOutOfRangeIndices(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            checkStrings(type + " strings with default", type, VALUES, DEFAULT, failures);
            checkStrings(type + " strings without default", type, VALUES, null, failures);
            checkStrings(type + " scalar string for every tuple", type, new String[] {"über"}, DEFAULT, failures);
        }
        checkNumeric("FLOAT with default", DataType.FLOAT, new double[] {1.5, -2.25, 0.0, 7.0, 3.5}, 9.0, failures);
        checkNumeric("INT32 without default", DataType.INT, new double[] {4, 5, 6, 7, 8}, null, failures);
        checkNumeric("DOUBLE scalar value for every tuple", DataType.DOUBLE, new double[] {2.5}, -1.0, failures);
        checkRejected("row past the extent", new long[][] {{0, 1}, {3, 0}}, failures);
        checkRejected("negative column", new long[][] {{0, -1}}, failures);
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " sparse_to_dense mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static INDArray indices(long[][] tuples) {
        return Nd4j.createFromArray(tuples);
    }

    private static INDArray strings(String[] values, DataType type, long... shape) {
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    /** Dense C-order element of tuple t, value taken from values[t] (or values[0] when there is one). */
    private static int[] sources(long[][] tuples, int numValues) {
        int[] source = new int[(int) (SHAPE[0] * SHAPE[1])];
        Arrays.fill(source, -1);
        for (int t = 0; t < tuples.length; t++) {
            int flat = (int) (tuples[t][0] * SHAPE[1] + tuples[t][1]);
            source[flat] = numValues == 1 ? 0 : t;
        }
        return source;
    }

    private static void checkStrings(String context, DataType type, String[] values, String def, List<String> failures) {
        INDArray valueArray = values.length == 1 ? strings(values, type) : strings(values, type, values.length);
        INDArray[] inputs = def == null
                ? new INDArray[] {indices(TUPLES), Nd4j.createFromArray(SHAPE), valueArray}
                : new INDArray[] {indices(TUPLES), Nd4j.createFromArray(SHAPE), valueArray, strings(new String[] {def}, type)};
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("compat_sparse_to_dense").addInputs(inputs).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        if (out.dataType() != type || !Arrays.equals(out.shape(), SHAPE)) {
            failures.add(context + ": " + out.dataType() + Arrays.toString(out.shape()) + ", expected " + type
                    + Arrays.toString(SHAPE));
            return;
        }
        int[] source = sources(TUPLES, values.length);
        for (int e = 0; e < source.length; e++) {
            String want = source[e] < 0 ? (def == null ? "" : def) : values[source[e]];
            String got;
            try {
                got = out.getString(e);
            } catch (RuntimeException ex) {
                failures.add(context + " [" + e + "]: getString threw " + firstLine(ex));
                return;
            }
            if (!want.equals(got)) failures.add(context + " [" + e + "]: expected " + quoted(want) + ", got " + quoted(got));
        }
    }

    private static void checkNumeric(String context, DataType type, double[] values, Double def, List<String> failures) {
        INDArray valueArray = values.length == 1 ? Nd4j.scalar(values[0]).castTo(type)
                : Nd4j.createFromArray(values).castTo(type);
        INDArray[] inputs = def == null
                ? new INDArray[] {indices(TUPLES), Nd4j.createFromArray(SHAPE), valueArray}
                : new INDArray[] {indices(TUPLES), Nd4j.createFromArray(SHAPE), valueArray,
                        Nd4j.scalar(def.doubleValue()).castTo(type)};
        INDArray out;
        try {
            out = Nd4j.exec(DynamicCustomOp.builder("compat_sparse_to_dense").addInputs(inputs).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        int[] source = sources(TUPLES, values.length);
        double[] got = out.castTo(DataType.DOUBLE).dup('c').reshape(out.length()).toDoubleVector();
        for (int e = 0; e < source.length; e++) {
            double want = source[e] < 0 ? (def == null ? 0.0 : def) : values[source[e]];
            if (e < got.length && Double.compare(want, got[e]) != 0)
                failures.add(context + " [" + e + "]: expected " + want + ", got " + got[e]);
        }
        if (got.length != source.length) failures.add(context + ": " + got.length + " elements, expected " + source.length);
    }

    private static void checkRejected(String context, long[][] tuples, List<String> failures) {
        double[] values = new double[tuples.length];
        Arrays.fill(values, 1.0);
        try {
            Nd4j.exec(DynamicCustomOp.builder("compat_sparse_to_dense")
                    .addInputs(indices(tuples), Nd4j.createFromArray(SHAPE), Nd4j.createFromArray(values)).build());
            failures.add(context + ": an out-of-range index was accepted");
        } catch (RuntimeException expected) {
            // the walk rejects the coordinate before writing
        }
    }

    private static String quoted(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch < 0x20 || ch > 0x7e) sb.append(String.format("\\u%04x", (int) ch));
            else sb.append(ch);
        }
        return sb.append('"').toString();
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String message = String.valueOf(root.getMessage());
        int newline = message.indexOf('\n');
        return root.getClass().getSimpleName() + ": " + (newline < 0 ? message : message.substring(0, newline));
    }
}
