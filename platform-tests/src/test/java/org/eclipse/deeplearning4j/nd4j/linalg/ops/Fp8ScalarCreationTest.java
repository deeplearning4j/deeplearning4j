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
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Nd4j.scalar(DataType, Number) and Nd4j.valueArrayOf for both FP8 formats. Nd4j.scalar used to list FLOAT8 but not
 * FLOAT8_E5M2, so every E5M2 scalar (and every valueArrayOf / assign(Number) through ScalarSet) threw "Unsupported
 * data type used: FLOAT8_E5M2". The oracle is the native FLOAT32 -> FP8 conversion (castTo), compared as codes, so the
 * Java encoder and float8.h must agree on rounding, -0 and the canonical NaN.
 *
 * <p>Expected state before the fix: RED for FLOAT8_E5M2 (threw), GREEN for FLOAT8. After: GREEN on nd4j-native and
 * nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8ScalarCreationTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};
    private static final double[] VALUES = {0.0, -0.0, 0.5, 1.5, -3.25, 448.0, 1.0e-3, -6.0e-5, Double.NaN};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarAndValueArrayOfEncodeBothFp8Formats(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (double value : VALUES) {
                String context = type + " " + value;
                INDArray scalar;
                try {
                    scalar = Nd4j.scalar(type, value);
                } catch (RuntimeException e) {
                    failures.add(context + ": Nd4j.scalar threw " + e.getMessage());
                    continue;
                }
                if (scalar.dataType() != type) {
                    failures.add(context + ": Nd4j.scalar dtype " + scalar.dataType());
                    continue;
                }
                int expected = codesOf(Nd4j.scalar(DataType.FLOAT, (float) value).castTo(type))[0];
                int actual = codesOf(scalar)[0];
                if (actual != expected)
                    failures.add(String.format("%s: Nd4j.scalar code 0x%02x, native cast 0x%02x", context, actual, expected));
            }
            String context = type + " valueArrayOf 1.5";
            try {
                INDArray full = Nd4j.valueArrayOf(new long[] {3, 4}, 1.5, type);
                int expected = codesOf(Nd4j.scalar(DataType.FLOAT, 1.5f).castTo(type))[0];
                if (full.dataType() != type) failures.add(context + ": dtype " + full.dataType());
                int[] codes = codesOf(full);
                for (int i = 0; i < codes.length; i++) {
                    if (codes[i] != expected)
                        failures.add(String.format("%s [%d]: code 0x%02x, expected 0x%02x", context, i, codes[i], expected));
                }
            } catch (RuntimeException e) {
                failures.add(context + ": threw " + e.getMessage());
            }
        }
        if (!failures.isEmpty()) fail(failures.size() + " FP8 scalar creation failures:\n" + String.join("\n", failures));
    }

    /** The byte codes of an FP8 array in C order, through a bit cast, never a conversion. */
    private static int[] codesOf(INDArray fp8) {
        INDArray flat = fp8.dup('c').reshape(fp8.length());
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(flat, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
