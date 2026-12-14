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

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * String storage is an offset header of length + 1 LongType entries, then the payload; header slot i holds C-order
 * element i. Two contracts of the native string storage:
 *
 * <p>(1) A string array allocated fresh from a shapeInfo (the constructor prepareOutputs allocates every op output with,
 * DeclarableOp.cpp) is a valid all-empty-strings array: its whole header lies inside the allocation and reads zero,
 * so every element reads "" before anything is written. Before the fix the allocation was n * sizeOf(UTF) = n * 4
 * bytes, so header slots n/2 .. n lay past its end (an ASAN heap-buffer-overflow in NDArray::e, garbage otherwise).
 * NDArray::e(i) itself copied sizeOfT() raw bytes for a string element.
 *
 * <p>(2) Every movement op that copies a whole string array or a slice of one moves every string exactly, in every
 * UTF dtype: identity, reshape, expand_dims, squeeze, permute/transpose by the identity permutation, scatter_update
 * with no indices (its seed copy) and strided_slice (contiguous, stepped and reversed). Before the fix these took
 * NDArray::copyDataForAssign's fixed-width paths (memcpy of lengthOf() * 4 bytes), squeeze's copyBufferFrom or
 * strided_slice's memcpy/Assign transform, which copy part of the header as if it were the strings. The oracle is the
 * same op on a FLOAT array holding each element's index.
 *
 * <p>Expected: RED before the unit (1) fix; GREEN with it on nd4j-native (run under -Dtest.prefix=asan as well).
 */
@NativeTag
public class FreshStringStorageTest extends BaseNd4jTestWithBackends {

    private static final DataType[] STRING_TYPES = {DataType.UTF8, DataType.UTF16, DataType.UTF32};

    private static final String[] TEXT = {"alpha", "", "héllo", "漢字", "nul\u0000mid",
            "𝄞 clef", "z", "", "ü", "€uro", "😀", "end"};

    /** The generated JavaCPP binding of sd::NDArray, one per backend; the first that loads is the active one. */
    private static final String[] NATIVE_ARRAY_BINDINGS = {
            "org.nd4j.linalg.cpu.nativecpu.bindings.Nd4jCpu$NDArray",
            "org.nd4j.linalg.jcublas.bindings.Nd4jCuda$NDArray",
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan$NDArray"};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void freshNativeStringArraysReadAllEmpty(Nd4jBackend backend) throws Exception {
        Class<?> arrayClass = nativeArrayClass();
        Constructor<?> fromShapeInfo = arrayClass.getConstructor(long[].class, int.class);
        Method element = arrayClass.getMethod("e", long.class);
        Method buffer = arrayClass.getMethod("buffer");
        Method lengthOf = arrayClass.getMethod("lengthOf");
        Method isString = arrayClass.getMethod("isS");
        List<String> failures = new ArrayList<>();
        long[][] shapes = {{64}, {8, 8}, {4, 4, 4}};
        for (DataType type : STRING_TYPES) {
            for (long[] shape : shapes) {
                String context = type + " " + Arrays.toString(shape);
                long[] shapeInfo = Nd4j.getShapeInfoProvider().createShapeInformation(shape, 'c', type).getSecond();
                Pointer fresh = (Pointer) fromShapeInfo.newInstance(shapeInfo, type.toInt());
                try {
                    long n = (Long) lengthOf.invoke(fresh);
                    if (n != 64 || !((Boolean) isString.invoke(fresh))) {
                        failures.add(context + ": fresh array has length " + n + ", isS " + isString.invoke(fresh));
                        continue;
                    }
                    // Every element read natively (header slots i and i + 1) before any write: the empty string.
                    for (long i = 0; i < n; i++) {
                        Pointer scalar = (Pointer) element.invoke(fresh, i);
                        try {
                            LongPointer header = new LongPointer((Pointer) buffer.invoke(scalar));
                            long start = header.get(0);
                            long end = header.get(1);
                            if (start != 0 || end != 0) {
                                failures.add(context + ": element " + i + " reads offsets [" + start + ", " + end
                                        + "), not the empty string");
                            }
                        } finally {
                            scalar.close();
                        }
                    }
                    // The whole header, n + 1 entries, is zero: all elements empty, a zero-length payload.
                    LongPointer header = new LongPointer((Pointer) buffer.invoke(fresh));
                    for (long k = 0; k <= n; k++) {
                        if (header.get(k) != 0) {
                            failures.add(context + ": header entry " + k + " is " + header.get(k) + ", not 0");
                            break;
                        }
                    }
                } finally {
                    fresh.close();
                }
            }
        }
        report("fresh string storage", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringMovementOpsMoveEveryStringExactly(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : STRING_TYPES) {
            check(type, "identity", new long[] {3, 4},
                    (in, out) -> op("identity", out, in).build(), failures);
            check(type, "reshape [3,4]->[4,3]", new long[] {3, 4},
                    (in, out) -> op("reshape", out, in, Nd4j.createFromArray(4L, 3L)).build(), failures);
            check(type, "reshape [3,4]->[12]", new long[] {3, 4},
                    (in, out) -> op("reshape", out, in, Nd4j.createFromArray(12L)).build(), failures);
            check(type, "expand_dims axis 1", new long[] {3, 4},
                    (in, out) -> op("expand_dims", out, in).addIntegerArguments(1).build(), failures);
            check(type, "squeeze [3,1,4] axis 1", new long[] {3, 1, 4},
                    (in, out) -> op("squeeze", out, in).addIntegerArguments(1).build(), failures);
            check(type, "squeeze [1,12]", new long[] {1, 12},
                    (in, out) -> op("squeeze", out, in).build(), failures);
            check(type, "transpose perm [0,1]", new long[] {3, 4},
                    (in, out) -> op("transpose", out, in).addIntegerArguments(0, 1).build(), failures);
            check(type, "permute perm [0,1,2]", new long[] {2, 3, 2},
                    (in, out) -> op("permute", out, in).addIntegerArguments(0, 1, 2).build(), failures);
            check(type, "scatter_update no indices", new long[] {3, 4},
                    (in, out) -> op("scatter_update", out, in, updatesLike(in, 1, 4))
                            .addIntegerArguments(6, 1, 1, 0).build(), failures);
            // strided_slice IArgs: begin_mask, ellipsis_mask, end_mask, new_axis_mask, shrink_axis_mask, begin, end,
            // strides.
            check(type, "strided_slice rows 1..3", new long[] {3, 4},
                    (in, out) -> op("strided_slice", out, in)
                            .addIntegerArguments(0, 0, 0, 0, 0, 1, 0, 3, 4, 1, 1).build(), failures);
            check(type, "strided_slice rows step 2, columns reversed", new long[] {3, 4},
                    (in, out) -> op("strided_slice", out, in)
                            .addIntegerArguments(2, 0, 2, 0, 0, 0, 0, 3, 0, 2, -1).build(), failures);
            check(type, "strided_slice [2,3,2] middle", new long[] {2, 3, 2},
                    (in, out) -> op("strided_slice", out, in)
                            .addIntegerArguments(0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 2, 1, 1, 1).build(), failures);
        }
        report("string movement", failures);
    }

    private interface OpCall {
        DynamicCustomOp build(INDArray input, INDArray output);
    }

    private static DynamicCustomOp.DynamicCustomOpsBuilder op(String name, INDArray output, INDArray... inputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(name).addInputs(inputs);
        return output == null ? builder : builder.addOutputs(output);
    }

    /** scatter_update's updates must have the operand's dtype: strings for a string operand, zeros otherwise. */
    private static INDArray updatesLike(INDArray operand, long... shape) {
        int count = 1;
        for (long e : shape) count *= (int) e;
        if (operand.isS()) return strings(blanks("u", count), shape, operand.dataType());
        return Nd4j.zeros(operand.dataType(), shape);
    }

    /**
     * Runs `call` on a FLOAT array of element indices (its output names, per C-order output element, the input element
     * it holds) and on the string array of TEXT in `type` into a stale string output of that shape; every output string
     * must be the indexed input string.
     */
    private static void check(DataType type, String name, long[] inputShape, OpCall call, List<String> failures) {
        String context = type + " " + name;
        int count = 1;
        for (long e : inputShape) count *= (int) e;
        float[] indices = new float[count];
        for (int i = 0; i < count; i++) indices[i] = i;
        INDArray indexInput = Nd4j.createFromArray(indices).reshape('c', inputShape);
        INDArray indexOutput;
        try {
            indexOutput = Nd4j.exec(call.build(indexInput, null))[0];
        } catch (RuntimeException e) {
            failures.add(context + ": the FLOAT index oracle threw " + firstLine(e));
            return;
        }
        // A long[] keeps reshape(char, long...): a bare long binds reshape(long rows, long columns), 'c' -> 99.
        float[] index = indexOutput.dup('c').reshape('c', new long[] {indexOutput.length()}).toFloatVector();
        String[] text = new String[count];
        for (int i = 0; i < count; i++) text[i] = TEXT[i % TEXT.length];
        INDArray input = strings(text, inputShape, type);
        INDArray output = strings(blanks("stale", index.length), indexOutput.shape(), type);
        try {
            Nd4j.exec(call.build(input, output));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        for (int j = 0; j < index.length; j++) {
            String expected = text[(int) index[j]];
            String got = output.getString(j);
            if (!expected.equals(got)) {
                failures.add(context + ": element " + j + " expected '" + expected + "' got '" + got + "'");
            }
        }
        for (int i = 0; i < count; i++) {
            if (!text[i].equals(input.getString(i))) {
                failures.add(context + ": input element " + i + " changed to '" + input.getString(i) + "'");
                break;
            }
        }
    }

    private static INDArray strings(String[] values, long[] shape, DataType type) {
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, Nd4j.getStrides(shape, 'c'), 0L, 'c', type);
    }

    private static String[] blanks(String prefix, int n) {
        String[] values = new String[n];
        for (int i = 0; i < n; i++) values[i] = prefix + i;
        return values;
    }

    private static Class<?> nativeArrayClass() {
        for (String name : NATIVE_ARRAY_BINDINGS) {
            try {
                return Class.forName(name);
            } catch (ClassNotFoundException e) {
                // not this backend's binding
            }
        }
        fail("No sd::NDArray JavaCPP binding on the classpath (looked for " + String.join(", ", NATIVE_ARRAY_BINDINGS)
                + "): add this backend's binding row");
        return null;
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
