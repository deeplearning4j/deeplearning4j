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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * fused_norm_quantize's codes type (D_ARG(0)) is admitted by ONE selection, symmetricGridAccumulator
 * (helpers/symmetric_grid_bound.h), which the shape function, the op, native's symmetricQuantize and a RowGraph's
 * typeMaximum binding all make. It refuses only a type with no symmetric grid (UTF8/16/32, BOOL, every unsigned type);
 * a signed integer or floating type whose maximum the input's FLOAT32 accumulator does not hold exactly (INT32, INT64,
 * DOUBLE) quantizes in a DOUBLE accumulator instead, while the rows still normalize in the input's own accumulator.
 * Before, the shape function sized any D_ARG(0), so the coverage census (which asks the shape function and the
 * descriptor) keyed calls the op then refused (COVERAGE_CALL_FORM_DARGS ... F32>UTF8), and the op refused INT32/INT64
 * codes under HALF/BF16/FLOAT inputs where it could have widened.
 */
public class FusedNormQuantizeCodesContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT32_ACCUMULATED = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT};

    // Two rows whose RMSNorm is exact in every floating type: row 0 has mean square 4 (rms 2), row 1 mean square 16
    // (rms 4), so with epsilon 0 and a power-of-two gamma every normalized value is x / rms * gamma, exactly.
    private static final double[][] ROWS = {{1, -1, 1, -1, 1, -1, 1, 5}, {-2, 2, -2, 2, -2, 2, -2, -10}};
    private static final double[] RMS = {2, 4};
    // A HALF scale of the largest normalized value over INT32's qmax (640 / (2^31 - 1)) stays above HALF's smallest
    // subnormal, so the HALF cells quantize onto a nonzero scale where the grid allows one.
    private static final double GAMMA = 256;

    @Override
    public char ordering() {
        return 'c';
    }

    private static DynamicCustomOp call(DataType input, DataType codes) {
        INDArray x = Nd4j.linspace(-3.0, 3.0, 2 * 8, DataType.DOUBLE).reshape(2, 8).castTo(input);
        INDArray gamma = Nd4j.ones(DataType.DOUBLE, 8).castTo(input);
        DynamicCustomOp op = DynamicCustomOp.builder("fused_norm_quantize").addInputs(x, gamma).build();
        op.addDArgument(codes);
        return op;
    }

    private static INDArray[] runExact(DataType input, DataType codes) {
        INDArray x = Nd4j.createFromArray(ROWS).castTo(input);
        INDArray gamma = Nd4j.ones(DataType.DOUBLE, 8).muli(GAMMA).castTo(input);
        DynamicCustomOp op = DynamicCustomOp.builder("fused_norm_quantize")
                .addInputs(x, gamma)
                .addFloatingPointArguments(0.0)
                .build();
        op.addDArgument(codes);
        return Nd4j.exec(op);
    }

    private static double qmax(DataType codes) {
        switch (codes) {
            case INT:
                return 2147483647.0;
            case LONG:
                // DataTypeUtils::max(INT64): the largest double below 2^63, the bound a DOUBLE input's INT64 codes clamp
                // to as well.
                return Math.nextDown(0x1p63);
            case DOUBLE:
                return Double.MAX_VALUE;
            default:
                throw new IllegalArgumentException("no oracle bound for " + codes);
        }
    }

    private static void assertRuns(DataType input, DataType codes, List<String> failures) {
        try {
            INDArray[] out = Nd4j.exec(call(input, codes));
            if (out[0].dataType() != codes)
                failures.add(input + "/" + codes + ": codes written at " + out[0].dataType());
        } catch (RuntimeException e) {
            failures.add(input + "/" + codes + ": refused a codes type native quantizes onto: " + e.getMessage());
        }
    }

    private static void assertShapeFunctionRefuses(DataType input, DataType codes, List<String> failures) {
        try {
            call(input, codes).calculateOutputShape();
            failures.add(input + "/" + codes + ": the shape function sized a codes type the op refuses");
        } catch (RuntimeException expected) {
            // The shape function's own REQUIRE: the call never reaches an output the op would refuse.
        }
    }

    @Test
    public void shapeFunctionAndOpAdmitTheSameCodesTypes() {
        List<String> failures = new ArrayList<>();
        // Every signed integer and floating code type runs under every input: a FLOAT32 accumulator (HALF / BFLOAT16 /
        // FLOAT inputs) quantizes INT32, INT64 and DOUBLE codes in DOUBLE.
        DataType[] admitted = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT8,
                DataType.FLOAT8_E5M2, DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG};
        for (DataType input : new DataType[] {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (DataType codes : admitted)
                assertRuns(input, codes, failures);
        }
        // No symmetric grid at all, under every accumulator: refused by the shape function itself.
        for (DataType input : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            for (DataType codes : new DataType[] {DataType.UTF8, DataType.UTF16, DataType.UTF32, DataType.BOOL,
                    DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64})
                assertShapeFunctionRefuses(input, codes, failures);
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    /**
     * The widened cells against a DOUBLE-input oracle, on rows whose normalization is exact in every floating type.
     * (a) The returned scale is the DOUBLE-input run's scale rounded into the input's type: the scale's arithmetic
     * (max|row| / qmax) runs in the DOUBLE quantize accumulator, and only its store rounds. (b) Every code is
     * rint(clamp(normed / scale, -qmax, qmax)) in double over the RETURNED scale (the value native divides by, read back
     * from the scales' type), and +0 where that scale is 0, so code * scale reconstructs the row with the scale the
     * caller holds. Native's quantize step is IEEE double arithmetic in these cells (reproducible::divide, sd_rint), the
     * oracle's own, so both equalities are exact.
     */
    @Test
    public void widenedCodesMatchADoubleOracle() {
        List<String> failures = new ArrayList<>();
        for (DataType codes : new DataType[] {DataType.INT, DataType.LONG, DataType.DOUBLE}) {
            INDArray[] oracle = runExact(DataType.DOUBLE, codes);
            final double bound = qmax(codes);
            final boolean integral = codes != DataType.DOUBLE;
            for (DataType input : FLOAT32_ACCUMULATED) {
                INDArray[] out = runExact(input, codes);
                String cell = input + "/" + codes;
                if (out[0].dataType() != codes || out[1].dataType() != input) {
                    failures.add(cell + ": wrote codes " + out[0].dataType() + " and scales " + out[1].dataType());
                    continue;
                }
                INDArray oracleScales = oracle[1].castTo(input);
                for (int r = 0; r < ROWS.length; r++) {
                    double scale = out[1].getDouble(r);
                    if (Double.doubleToLongBits(scale) != Double.doubleToLongBits(oracleScales.getDouble(r)))
                        failures.add(cell + " row " + r + ": scale " + scale + ", the DOUBLE run's scale as " + input
                                + " is " + oracleScales.getDouble(r));
                    for (int i = 0; i < ROWS[r].length; i++) {
                        double normed = ROWS[r][i] / RMS[r] * GAMMA;
                        double expected = 0.0;
                        if (scale != 0.0) {
                            double scaled = normed / scale;
                            double clamped = scaled > bound ? bound : (scaled < -bound ? -bound : scaled);
                            expected = integral ? Math.rint(clamped) : clamped;
                        }
                        if (integral) {
                            long got = out[0].getLong(r, i);
                            if (got != (long) expected)
                                failures.add(cell + " [" + r + "," + i + "]: code " + got + ", oracle " + (long) expected);
                        } else {
                            double got = out[0].getDouble(r, i);
                            if (Double.doubleToLongBits(got) != Double.doubleToLongBits(expected))
                                failures.add(cell + " [" + r + "," + i + "]: code " + got + ", oracle " + expected);
                        }
                    }
                }
            }
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @Test
    public void defaultCodesAreInt8() {
        DynamicCustomOp op = DynamicCustomOp.builder("fused_norm_quantize")
                .addInputs(Nd4j.linspace(-3.0, 3.0, 16, DataType.DOUBLE).reshape(2, 8).castTo(DataType.FLOAT),
                        Nd4j.ones(DataType.FLOAT, 8))
                .build();
        INDArray[] out = Nd4j.exec(op);
        assertEquals(DataType.BYTE, out[0].dataType());
        assertTrue(out[1].isR());
    }
}
