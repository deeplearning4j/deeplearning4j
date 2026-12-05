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
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * ADR 0198: string storage is dense 'c' at offset 0, slot i = C index i = memory position i.
 * <ul>
 *   <li>Java views of a string array (getRow, get(interval/point/stepped interval), slice, tensorAlongDimension,
 *   reshape('f'), a transposed view) read their own strings in every UTF dtype. Before 2b getString ignored the view's
 *   offset and strides and returned the parent's elements 0..n-1; reshape('f') wrote nothing (its reversed-axes
 *   permute is a string copy since unit 2).</li>
 *   <li>An 'f' request keeps every string: create(strings, shape, 'f') and dup('f') read the same logical strings and
 *   are admitted by native ops; copies of views are dense and admitted.</li>
 *   <li>A Java string view at an offset or in 'f' strides (flagged or not) that reaches a native op is refused. Before
 *   2b the unflagged dense-'f' transposed view was admitted and read untransposed.</li>
 * </ul>
 * Expected: RED before the 2b fix; GREEN with it on nd4j-native.
 */
@NativeTag
public class StringViewStorageContractTest extends BaseNd4jTestWithBackends {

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
    public void javaStringViewsReadTheirOwnStrings(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            INDArray base = strings(type);
            check(type + " getRow(1)", base.getRow(1), null,
                    new String[] {at(1, 0), at(1, 1), at(1, 2), at(1, 3)}, failures);
            check(type + " get(interval(1,3), interval(1,3))",
                    base.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 3)), new long[] {2, 2},
                    new String[] {at(1, 1), at(1, 2), at(2, 1), at(2, 2)}, failures);
            check(type + " get(all, point(2))", base.get(NDArrayIndex.all(), NDArrayIndex.point(2)), null,
                    new String[] {at(0, 2), at(1, 2), at(2, 2)}, failures);
            check(type + " get(all, interval(0,2,4))", base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 4)),
                    new long[] {3, 2}, new String[] {at(0, 0), at(0, 2), at(1, 0), at(1, 2), at(2, 0), at(2, 2)},
                    failures);
            check(type + " slice(2)", base.slice(2), null,
                    new String[] {at(2, 0), at(2, 1), at(2, 2), at(2, 3)}, failures);
            check(type + " tensorAlongDimension(1, 0)", base.tensorAlongDimension(1, 0), null,
                    new String[] {at(0, 1), at(1, 1), at(2, 1)}, failures);
            check(type + " transposed view", transposedView(base, false), new long[] {4, 3}, transposed(), failures);
            try {
                check(type + " reshape('f', 4, 3)", base.reshape('f', 4, 3), new long[] {4, 3}, fReshaped(),
                        failures);
            } catch (RuntimeException e) {
                failures.add(type + " reshape('f', 4, 3): threw " + firstLine(e));
            }

            // Copies of views and of 'f' requests own dense storage that native ops admit and read exactly.
            admitted(type + " getRow(1).dup()", base.getRow(1).dup(),
                    new String[] {at(1, 0), at(1, 1), at(1, 2), at(1, 3)}, failures);
            admitted(type + " transposed view .dup()", transposedView(base, true).dup(), transposed(), failures);
            admitted(type + " dup('f')", base.dup('f'), TEXT, failures);
            if (!base.equals(base.dup()))
                failures.add(type + " equals: a string array differs from its own copy");
        }
        report("string view read", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fOrderStringRequestsKeepEveryString(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray requested = Nd4j.create(Arrays.asList(TEXT), SHAPE, 'f');
        check("create(strings, [3,4], 'f')", requested, SHAPE, TEXT, failures);
        admitted("create(strings, [3,4], 'f')", requested, TEXT, failures);
        report("string 'f' request", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringViewsReachingNativeOpsAreRefused(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            INDArray base = strings(type);
            refused(type + " getRow(1) (offset 4)", base.getRow(1), failures);
            refused(type + " get(all, interval(0,2,4)) (stepped)",
                    base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 4)), failures);
            refused(type + " unflagged dense-'f' transposed view", transposedView(base, false), failures);
            refused(type + " flagged transposed view", transposedView(base, true), failures);
        }
        report("string view refusal", failures);
    }

    /** Element (r, c) of the dense [3, 4] array of TEXT. */
    private static String at(int r, int c) {
        return TEXT[r * 4 + c];
    }

    private static INDArray strings(DataType type) {
        return Nd4j.create(Nd4j.createTypedBuffer(TEXT, type), SHAPE, Nd4j.getStrides(SHAPE, 'c'), 0L, 'c', type);
    }

    /** [4, 3] in strides [1, 4] over base's storage: element (i, j) is base element (j, i). */
    private static INDArray transposedView(INDArray base, boolean flagged) {
        return flagged
                ? Nd4j.create(base.data(), new long[] {4, 3}, new long[] {1, 4}, 0L, 'f', true)
                : Nd4j.create(base.data(), new long[] {4, 3}, new long[] {1, 4}, 0L, 'f', base.dataType());
    }

    private static String[] transposed() {
        String[] out = new String[12];
        for (int o = 0; o < 12; o++) out[o] = at(o % 3, o / 3);
        return out;
    }

    /** reshape('f', 4, 3): output element (i, j) is base's element at F-order position i + 4 j, base (k % 3, k / 3). */
    private static String[] fReshaped() {
        String[] out = new String[12];
        for (int o = 0; o < 12; o++) {
            int k = (o / 3) + 4 * (o % 3);
            out[o] = at(k % 3, k / 3);
        }
        return out;
    }

    private static void check(String context, INDArray array, long[] shape, String[] expected, List<String> failures) {
        if (shape != null && !Arrays.equals(shape, array.shape())) {
            failures.add(context + ": shape " + Arrays.toString(array.shape()) + ", expected " + Arrays.toString(shape));
            return;
        }
        if (array.length() != expected.length) {
            failures.add(context + ": length " + array.length() + ", expected " + expected.length);
            return;
        }
        for (int o = 0; o < expected.length; o++) {
            String got;
            try {
                got = array.getString(o);
            } catch (RuntimeException e) {
                failures.add(context + ": element " + o + " threw " + firstLine(e));
                return;
            }
            if (!expected[o].equals(got)) {
                failures.add(context + ": element " + o + " expected '" + expected[o] + "' got '" + got + "'");
                return;
            }
        }
    }

    /** A native op takes the array and returns the same strings. */
    private static void admitted(String context, INDArray array, String[] expected, List<String> failures) {
        if (array.offset() != 0 || array.ordering() != 'c')
            failures.add(context + ": not dense 'c' storage (offset " + array.offset() + ", ordering "
                    + array.ordering() + ", strides " + Arrays.toString(array.stride()) + ")");
        INDArray copied;
        try {
            copied = Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(array).build())[0];
        } catch (RuntimeException e) {
            failures.add(context + ": refused by a native op: " + firstLine(e));
            return;
        }
        check(context + " through identity", copied, array.shape(), expected, failures);
    }

    private static void refused(String context, INDArray view, List<String> failures) {
        try {
            INDArray copied = Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(view).build())[0];
            failures.add(context + ": admitted by a native op (element 1 read as '" + copied.getString(1) + "')");
        } catch (RuntimeException e) {
            if (!messages(e).contains("string view"))
                failures.add(context + ": refused for another reason: " + firstLine(e));
        }
    }

    private static void report(String what, List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " " + what + " mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static String messages(Throwable e) {
        StringBuilder all = new StringBuilder();
        for (Throwable t = e; t != null; t = t.getCause() == t ? null : t.getCause()) {
            all.append(t.getMessage()).append('\n');
        }
        all.append(Nd4j.getNativeOps().lastErrorMessage());
        return all.toString();
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String message = String.valueOf(root.getMessage());
        int newline = message.indexOf('\n');
        return root.getClass().getSimpleName() + ": " + (newline < 0 ? message : message.substring(0, newline));
    }
}
