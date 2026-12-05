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
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * dynamic_partition and dynamic_stitch move elements, so every storage type is a pure copy: FP8 bit for bit (every
 * code, NaN payloads included), BOOL, and every integer and float. A data array of another dtype than its destination
 * is converted into it, never read as the destination's bytes, and an index of any integer type selects the same
 * partition or row on every backend.
 *
 * <p>Expected before the widening: the FP8 and BOOL cases fail (selector / output admission), the mixed-dtype cases
 * read reinterpreted bytes, and on CUDA the INT8 / UINT16 indices and mixed index lists fail. With it: GREEN on
 * nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class DynamicPartitionStitchDtypeTest extends BaseNd4jTestWithBackends {

    private static final int PARTS = 3;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyFp8CodeRoundTripsBitExact(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[] {DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            byte[] bytes = new byte[256];
            for (int i = 0; i < 256; i++) bytes[i] = (byte) i;
            INDArray codes = Nd4j.create(type, 256);
            Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, codes));
            int[] partitionOf = new int[256];
            for (int i = 0; i < 256; i++) partitionOf[i] = i % PARTS;
            INDArray indices = Nd4j.createFromArray(partitionOf);

            INDArray[] parts;
            try {
                parts = Nd4j.exec(DynamicCustomOp.builder("dynamic_partition").addInputs(codes, indices)
                        .addIntegerArguments(PARTS).build());
            } catch (RuntimeException e) {
                failures.add(type + " dynamic_partition threw " + firstLine(e));
                continue;
            }
            INDArray[] rowLists = new INDArray[PARTS];
            for (int p = 0; p < PARTS; p++) {
                int[] rows = rowsOf(partitionOf, p);
                rowLists[p] = Nd4j.createFromArray(rows);
                byte[] expected = new byte[rows.length];
                for (int k = 0; k < rows.length; k++) expected[k] = bytes[rows[k]];
                if (parts[p].dataType() != type) failures.add(type + " partition " + p + " has dtype " + parts[p].dataType());
                else if (!Arrays.equals(codesOf(parts[p]), expected))
                    failures.add(type + " partition " + p + ": codes " + Arrays.toString(codesOf(parts[p])) + ", expected "
                            + Arrays.toString(expected));
            }
            INDArray[] stitchInputs = new INDArray[2 * PARTS];
            for (int p = 0; p < PARTS; p++) {
                stitchInputs[p] = rowLists[p];
                stitchInputs[PARTS + p] = parts[p];
            }
            try {
                INDArray stitched = Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch").addInputs(stitchInputs).build())[0];
                if (stitched.dataType() != type) failures.add(type + " stitch has dtype " + stitched.dataType());
                else if (!Arrays.equals(codesOf(stitched), bytes))
                    failures.add(type + " stitch did not restore every code bit for bit");
            } catch (RuntimeException e) {
                failures.add(type + " dynamic_stitch threw " + firstLine(e));
            }
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void boolPartitionAndStitch(Nd4jBackend backend) {
        boolean[] values = {true, false, false, true, true, true, false, false, true};
        int[] partitionOf = new int[values.length];
        for (int i = 0; i < values.length; i++) partitionOf[i] = i % PARTS;
        INDArray data = Nd4j.createFromArray(values);
        INDArray[] parts = Nd4j.exec(DynamicCustomOp.builder("dynamic_partition")
                .addInputs(data, Nd4j.createFromArray(partitionOf)).addIntegerArguments(PARTS).build());
        List<String> failures = new ArrayList<>();
        INDArray[] stitchInputs = new INDArray[2 * PARTS];
        for (int p = 0; p < PARTS; p++) {
            int[] rows = rowsOf(partitionOf, p);
            double[] expected = new double[rows.length];
            for (int k = 0; k < rows.length; k++) expected[k] = values[rows[k]] ? 1 : 0;
            check("BOOL partition " + p, DataType.BOOL, parts[p], expected, failures);
            stitchInputs[p] = Nd4j.createFromArray(rows);
            stitchInputs[PARTS + p] = parts[p];
        }
        double[] all = new double[values.length];
        for (int i = 0; i < values.length; i++) all[i] = values[i] ? 1 : 0;
        check("BOOL stitch", DataType.BOOL,
                Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch").addInputs(stitchInputs).build())[0], all, failures);
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedDataDtypesConvert(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        // a FLOAT partition into an INT32 and a FLOAT output
        INDArray data = Nd4j.createFromArray(1f, -2f, 3f, -4f, 5f, -6f);
        INDArray indices = Nd4j.createFromArray(0, 1, 0, 1, 0, 1);
        INDArray out0 = Nd4j.create(DataType.INT32, 3);
        INDArray out1 = Nd4j.create(DataType.FLOAT, 3);
        try {
            Nd4j.exec(DynamicCustomOp.builder("dynamic_partition").addInputs(data, indices).addOutputs(out0, out1)
                    .addIntegerArguments(2).build());
            check("FLOAT -> INT32 partition 0", DataType.INT32, out0, new double[] {1, 3, 5}, failures);
            check("FLOAT -> FLOAT partition 1", DataType.FLOAT, out1, new double[] {-2, -4, -6}, failures);
        } catch (RuntimeException e) {
            failures.add("mixed dynamic_partition threw " + firstLine(e));
        }
        // a stitch of FLOAT and INT32 data into the FLOAT output (data input 0's dtype)
        try {
            INDArray stitched = Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch")
                    .addInputs(Nd4j.createFromArray(0, 2), Nd4j.createFromArray(1, 3),
                            Nd4j.createFromArray(10f, 30f), Nd4j.createFromArray(20, 40))
                    .build())[0];
            check("[FLOAT, INT32] stitch", DataType.FLOAT, stitched, new double[] {10, 20, 30, 40}, failures);
        } catch (RuntimeException e) {
            failures.add("mixed dynamic_stitch threw " + firstLine(e));
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyIntegerIndexDtype(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray data = Nd4j.createFromArray(1f, 2f, 3f, 4f);
        for (DataType indexType : new DataType[] {DataType.INT8, DataType.UINT16}) {
            INDArray indices = Nd4j.createFromArray(1, 0, 1, 0).castTo(indexType);
            try {
                INDArray[] parts = Nd4j.exec(DynamicCustomOp.builder("dynamic_partition").addInputs(data, indices)
                        .addIntegerArguments(2).build());
                check(indexType + " indices partition 0", DataType.FLOAT, parts[0], new double[] {2, 4}, failures);
                check(indexType + " indices partition 1", DataType.FLOAT, parts[1], new double[] {1, 3}, failures);
            } catch (RuntimeException e) {
                failures.add(indexType + " indices dynamic_partition threw " + firstLine(e));
            }
        }
        try {
            INDArray stitched = Nd4j.exec(DynamicCustomOp.builder("dynamic_stitch")
                    .addInputs(Nd4j.createFromArray(0, 2), Nd4j.createFromArray(1L, 3L),
                            Nd4j.createFromArray(10f, 30f), Nd4j.createFromArray(20f, 40f))
                    .build())[0];
            check("INT32 + INT64 index lists stitch", DataType.FLOAT, stitched, new double[] {10, 20, 30, 40}, failures);
        } catch (RuntimeException e) {
            failures.add("INT32 + INT64 index lists dynamic_stitch threw " + firstLine(e));
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    /** The positions in the data of the slices of partition {@code p}, in order. */
    private static int[] rowsOf(int[] partitionOf, int p) {
        int count = 0;
        for (int partition : partitionOf) if (partition == p) count++;
        int[] rows = new int[count];
        int k = 0;
        for (int i = 0; i < partitionOf.length; i++) if (partitionOf[i] == p) rows[k++] = i;
        return rows;
    }

    private static byte[] codesOf(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(fp8.dup('c').reshape(fp8.length()), DataType.INT8, bytes));
        int[] signedCodes = bytes.toIntVector();
        byte[] codes = new byte[signedCodes.length];
        for (int i = 0; i < signedCodes.length; i++) codes[i] = (byte) signedCodes[i];
        return codes;
    }

    private static void check(String context, DataType type, INDArray out, double[] expected, List<String> failures) {
        if (out.dataType() != type) {
            failures.add(context + ": dtype " + out.dataType() + ", expected " + type);
            return;
        }
        double[] got = out.castTo(DataType.DOUBLE).dup('c').reshape(out.length()).toDoubleVector();
        if (!Arrays.equals(got, expected))
            failures.add(context + ": " + Arrays.toString(got) + ", expected " + Arrays.toString(expected));
    }

    private static String firstLine(RuntimeException e) {
        return String.valueOf(e.getMessage()).split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
