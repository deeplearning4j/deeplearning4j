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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0196's 16-bit gate: every code of HALF, BFLOAT16, FLOAT8 (E4M3) and FLOAT8_E5M2 through
 * {@code reduce_float/ShannonEntropy} on every lane, bit-exact against the native legacy reduction.
 *
 * <p>Native evaluates {@code sd_log2<X, InterType>} (ops.h ShannonEntropy) with InterType =
 * {@code AggregateType<Z>::type}, which is FLOAT for every 16-bit and FP8 storage (op_types.h), so
 * its logarithm is the project's binary32 leaf at FLOAT compute -- the row's
 * {@code log2Equation(x, LogEvaluation::COMPUTE)} on every lane. Each input is {@code [codes, 1]}
 * reduced over its unit axis, so output element i is {@code -(x_i * log2(x_i))} for exactly one code:
 * the whole code space of the type is checked, element by element, in one call. A lane must write
 * native's every byte; no difference is allowed.
 *
 * <p>The gate is at the row's compute type on purpose. Rounding the binary32 leaf to HALF is not
 * the binary64 leaf rounded once: the offline exhaustion (project script
 * {@code log-inbase-16bit-gate}) found five HALF log10 codes -- 0.2362060546875, 0.2490234375,
 * 126.0625, 2976 and 11496 -- whose binary32 logarithm is exactly a HALF midpoint, and every BF16,
 * FP8 and HALF log2 code agree. No native op evaluates a 16-bit logarithm in binary64 and narrows it
 * (a DOUBLE-compute row, such as a_weighting, narrows once from the binary64 leaf), so the lanes are
 * judged against the evaluation native actually performs.
 */
class ShannonEntropyExhaustiveCodeLaneParityTest {

    private static final String ROW = "reduce_float/ShannonEntropy";

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : Arrays.asList(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT8,
                    DataType.FLOAT8_E5M2))
                cases.add(Arguments.of(lane, dtype));
        return cases.stream();
    }

    /** The unsigned integer type of the same width, whose values are the codes. */
    private static DataType codeType(DataType dtype) {
        return dtype == DataType.FLOAT8 || dtype == DataType.FLOAT8_E5M2 ? DataType.UINT8 : DataType.UINT16;
    }

    /** {@code [codes, 1]} of {@code dtype} holding every code once, in order, built by {@link BitCast} from the
     *  integer codes so no conversion chooses the bytes under test. */
    private static INDArray everyCode(DataType dtype) {
        int count = dtype.width() == 1 ? 1 << 8 : 1 << 16;
        int[] codes = new int[count];
        for (int i = 0; i < count; ++i) codes[i] = i;
        INDArray integers = Nd4j.createFromArray(codes).castTo(codeType(dtype)).reshape(count, 1);
        INDArray out = Nd4j.create(dtype, count, 1);
        Nd4j.exec(new BitCast(integers, dtype, out));
        return out;
    }

    /** {@code array}'s element bytes in logical C order, read as codes so a NaN payload is compared too. */
    private static byte[] storageBytes(INDArray array) {
        DataType type = array.dataType();
        DataType codes = type.width() == 1 ? DataType.UINT8 : type.width() == 2 ? DataType.UINT16
                : type.width() == 4 ? DataType.UINT32 : DataType.UINT64;
        INDArray out = Nd4j.create(codes, array.shape());
        Nd4j.exec(new BitCast(array, codes, out));
        return out.data().asBytes();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    @Tag("fast")
    void everyCodeMatchesNative(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        String context = lane + "/" + ROW + "/" + dtype;
        String verdict = lane.coverageVerdict(ROW, dtype);
        Assumptions.assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict), context
                + ": the lane does not take this row, the native op runs it (" + lane.coverageCause(ROW, dtype) + ")");
        INDArray operand = everyCode(dtype);
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", dtype, operand.shape());
            SDVariable entropy = sd.math().shannonEntropy(x, false, 1);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray expected = operand.dup().shannonEntropy(1);
            byte[] expectedBytes = storageBytes(expected);
            // Pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile): no other backend's
            // admission or emission probe runs on, or decides, this lane's case.
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int iteration = 0; iteration < 3; ++iteration) {
                INDArray actual;
                try {
                    actual = sd.output(Collections.singletonMap("x", operand.dup()), entropy.name()).get(entropy.name());
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context);
                }
                if (iteration == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    Assertions.assertTrue(declines.isEmpty(), context + ": the lane declined a pinned segment: "
                            + declines);
                }
                Assertions.assertEquals(expected.dataType(), actual.dataType(), context + ": result type");
                Assertions.assertArrayEquals(expected.shape(), actual.shape(), context + ": result shape");
                byte[] actualBytes = storageBytes(actual);
                int width = expected.dataType().width();
                List<String> differing = new ArrayList<>();
                int differ = 0;
                for (int element = 0; element * width < expectedBytes.length; ++element) {
                    boolean same = true;
                    for (int b = 0; b < width; ++b)
                        same &= expectedBytes[element * width + b] == actualBytes[element * width + b];
                    if (same) continue;
                    ++differ;
                    if (differing.size() < 16)
                        differing.add("code 0x" + Integer.toHexString(element) + " (" + operand.getDouble(element, 0)
                                + "): native " + expected.getDouble(element) + ", lane " + actual.getDouble(element));
                }
                Assertions.assertEquals(0, differ, context + " at execution " + iteration + ": " + differ
                        + " codes differ from native, first " + differing);
            }
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }
}
