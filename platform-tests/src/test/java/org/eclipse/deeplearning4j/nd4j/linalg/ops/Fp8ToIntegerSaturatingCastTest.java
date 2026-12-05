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
 * FP8 to integer follows the saturating float rule (ADR-0166, FP8 to integer; types/saturating_cast.h): the FP8 value
 * widens exactly to float, then NaN becomes 0, the value truncates toward zero, and +-inf or any magnitude past the
 * target saturates to the target's bound. Every code of both formats is converted into INT8, INT16, INT32, INT64 and
 * UINT8 through the two native entry points: castTo of a dense array (assign.cpp's dense convertGeneric, i.e.
 * TypeCast::convertElement) and an assign from a transposed view (the strided sd_cast). The oracle decodes each code in
 * Java.
 *
 * <p>Expected before the IsNarrowFloatStorage branch: RED on the NaN, infinity and out-of-range codes (a raw float to
 * integer static_cast). With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8ToIntegerSaturatingCastTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};
    private static final DataType[] TARGETS = {DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyFp8CodeSaturatesIntoEveryIntegerTarget(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            INDArray codes = allCodes(type);
            for (DataType target : TARGETS) {
                check(type + " -> " + target + " castTo (dense)", type, target, () -> codes.castTo(target), false,
                        failures);
                check(type + " -> " + target + " assign from a transposed view (strided)", type, target, () -> {
                    INDArray view = codes.reshape('c', 16, 16).transpose();
                    INDArray out = Nd4j.create(target, new long[] {16, 16}, 'c');
                    out.assign(view);
                    return out;
                }, true, failures);
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " FP8 -> integer mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private interface Conversion {
        INDArray run();
    }

    private static void check(String context, DataType type, DataType target, Conversion conversion, boolean transposed,
                              List<String> failures) {
        INDArray out;
        try {
            out = conversion.run();
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + String.valueOf(e.getMessage()).split("\n")[0]);
            return;
        }
        long[] got = out.castTo(DataType.INT64).dup('c').reshape(out.length()).toLongVector();
        int mismatches = 0;
        for (int r = 0; r < 16; r++) {
            for (int c = 0; c < 16; c++) {
                // The transposed case reads code (c, r) of the [16, 16] code matrix into output (r, c).
                int code = transposed ? c * 16 + r : r * 16 + c;
                int at = r * 16 + c;
                long want = saturate(decode(type, code), target);
                if (got[at] != want && mismatches++ < 8) {
                    failures.add(String.format("%s code 0x%02x: expected %d, got %d", context, code, want, got[at]));
                }
            }
        }
        if (mismatches > 8) failures.add(context + ": " + mismatches + " mismatched codes in total");
    }

    /** The 256 codes 0x00..0xFF, in order, as a [256] array of `type`, written through a bit cast. */
    private static INDArray allCodes(DataType type) {
        byte[] bytes = new byte[256];
        for (int code = 0; code < 256; code++) bytes[code] = (byte) code;
        INDArray array = Nd4j.create(type, 256);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array;
    }

    /** The value of an FP8 code: e4m3fn (no infinity, NaN = S.1111.111) or e5m2 (IEEE-like, bias 15). */
    private static double decode(DataType type, int code) {
        double sign = (code & 0x80) != 0 ? -1.0 : 1.0;
        if (type == DataType.FLOAT8) {
            int exponent = (code >> 3) & 0xF;
            int mantissa = code & 0x7;
            if (exponent == 15 && mantissa == 7) return Double.NaN;
            if (exponent == 0) return sign * (mantissa / 8.0) * Math.pow(2, -6);
            return sign * (1.0 + mantissa / 8.0) * Math.pow(2, exponent - 7);
        }
        int exponent = (code >> 2) & 0x1F;
        int mantissa = code & 0x3;
        if (exponent == 31) return mantissa == 0 ? sign * Double.POSITIVE_INFINITY : Double.NaN;
        if (exponent == 0) return sign * (mantissa / 4.0) * Math.pow(2, -14);
        return sign * (1.0 + mantissa / 4.0) * Math.pow(2, exponent - 15);
    }

    /** The saturating rule: NaN -> 0, truncate toward zero, clamp to the target's range (+-inf saturate). */
    private static long saturate(double value, DataType target) {
        if (Double.isNaN(value)) return 0;
        long lower;
        long upper;
        // DataType.INT8/INT16/INT32/UINT8 are static aliases of BYTE/SHORT/INT/UBYTE, not enum constants.
        switch (target) {
            case BYTE: lower = Byte.MIN_VALUE; upper = Byte.MAX_VALUE; break;
            case SHORT: lower = Short.MIN_VALUE; upper = Short.MAX_VALUE; break;
            case INT: lower = Integer.MIN_VALUE; upper = Integer.MAX_VALUE; break;
            case UBYTE: lower = 0; upper = 255; break;
            default: lower = Long.MIN_VALUE; upper = Long.MAX_VALUE; break;
        }
        if (value <= lower) return lower;
        if (value >= upper) return upper;
        return (long) value;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
