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
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.random.impl.Range;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Pins the shared native-exact arithmetic contract every compiled lane must agree with for
 * {@code range} (kernelspec's {@code ArithmeticSequenceContract},
 * {@code CONSTANT_GENERATION}/{@code IOTA}/{@code ARITHMETIC_SEQUENCE}): the per-element formula
 * is {@code helpers/range.h}'s {@code rangeElementValue<T>} -- {@code start + (T)i * delta} for
 * every integer/HALF/BFLOAT16 output type, and the same expression computed with the multiply and
 * add kept as two separate roundings (never fused into one FMA) for FLOAT/DOUBLE -- and the
 * element count is the exact TF/numpy {@code ceil((limit-start)/delta)} from
 * {@code rangeLengthInteger}/{@code rangeLengthFloat}.
 *
 * <p>Each case below exercises a boundary that every compiled lowering lane must match against
 * the shared contract:
 * <ul>
 *   <li>A UINT32 output whose values straddle 2^31 -- OpenVINO's {@code v4::Range} accumulates its
 *       count as i32 internally regardless of declared output type and silently saturates there,
 *       and Triton's old float32-only accumulator could not exactly hold an integer past 2^24.</li>
 *   <li>A fractional {@code tArgs} step cast down into an INT32 output via an explicit
 *       {@code D_ARG(0)} override -- native casts the tensor-sourced value INTO the output dtype
 *       (truncating, not rounding) <em>before</em> computing; a lane that computes in the step's
 *       own float type and casts the result afterward disagrees whenever that cast truncates.</li>
 *   <li>HALF and BFLOAT16 outputs with values chosen to be exactly representable in both formats,
 *       confirming those narrow float storage types produce a plan at all.</li>
 *   <li>A FLOAT32 output with more than 2^24 elements -- past that length, consecutive integer
 *       index values are not all exactly representable in float32, which is exactly the
 *       boundary an f32-only {@code rangeStartAndDelta} accumulator in Triton cannot cross.</li>
 *   <li>The tensor-input ({@code INPUT_VARIABLE}) arity form with a negative, fractional delta,
 *       and that same arity form's empty-range ({@code start == limit}) early return.</li>
 * </ul>
 *
 * <p>The final case drives {@code range} through SameDiff/DSP with Triton compilation forced on
 * (CUDA only; skipped elsewhere) and compares against the same native oracle used by every other
 * case here, so the contract is checked end-to-end through whichever compiled lane DSP actually
 * selects, not only through the bypassed-lowering native op. "End-to-end" above means through
 * DSP's own lane selection, not a forced {@code GraphExecutionMode} -- only
 * {@code tritonCompileAll} is set, biasing DSP toward Triton without dictating its lifecycle.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@NativeTag
public class RangeArithmeticSequenceParityTest extends BaseNd4jTestWithBackends {

    private static INDArray execIntArgsRange(long start, long limit, long delta, DataType outType) {
        DynamicCustomOp op = DynamicCustomOp.builder("range")
                .addIntegerArguments(start, limit, delta)
                .build();
        op.addDArgument(outType);
        List<DataBuffer> shapes = op.calculateOutputShape();
        INDArray output = Nd4j.createFromDescriptor(shapes.get(0));
        op.setOutputArgument(0, output);
        Nd4j.exec(op);
        return output;
    }

    private static INDArray execTArgsRange(double start, double limit, double delta, DataType outType) {
        Range op = new Range(start, limit, delta, outType);
        List<DataBuffer> shapes = op.calculateOutputShape();
        INDArray output = Nd4j.createFromDescriptor(shapes.get(0));
        op.setOutputArgument(0, output);
        Nd4j.exec(op);
        return output;
    }

    private static INDArray execTensorInputRange(INDArray start, INDArray limit, INDArray delta, DataType outType) {
        Range op = new Range(start, limit, delta, outType);
        List<DataBuffer> shapes = op.calculateOutputShape();
        INDArray output = Nd4j.createFromDescriptor(shapes.get(0));
        op.setOutputArgument(0, output);
        Nd4j.exec(op);
        return output;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("UINT32 output straddling 2^31 matches start + i*delta exactly")
    public void uint32OutputBeyond2Pow31MatchesNativeArithmetic(Nd4jBackend backend) {
        // iArgs alone never select UINT32 (only INT32/INT64), so this requires the D_ARG(0)
        // override path (range.cpp's DECLARE_SHAPE_FN: hasDArg short-circuits the auto-select).
        long start = 2147483646L; // 2^31 - 2
        long limit = 2147483651L; // 2^31 + 3
        INDArray output = execIntArgsRange(start, limit, 1L, DataType.UINT32);
        assertEquals(DataType.UINT32, output.dataType());
        long[] actual = output.dup().data().asLong();
        long[] expected = {2147483646L, 2147483647L, 2147483648L, 2147483649L, 2147483650L};
        assertEquals(expected.length, actual.length, "element count must be the exact ceil-division length");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], "index " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("fractional tArgs step truncates (not rounds) into an INT32 output via D_ARG override")
    public void fractionalStepTruncatesIntoIntegerOutputViaDArgOverride(Nd4jBackend backend) {
        // start=0.0, limit=10.0, delta=2.5: rangeLengthFloat is computed from the ORIGINAL
        // floating values (ceil(10/2.5)=4, exact), but the per-element values are computed by
        // casting start/delta INTO the overridden INT32 output type first -- a truncating cast
        // (0.0 -> 0, 2.5 -> 2), never round-to-nearest -- and only then applying start + i*delta.
        INDArray output = execTArgsRange(0.0, 10.0, 2.5, DataType.INT32);
        assertEquals(DataType.INT32, output.dataType());
        long[] actual = output.dup().data().asLong();
        long[] expected = {0L, 2L, 4L, 6L};
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], "index " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("HALF output matches start + i*delta for exactly-representable integers")
    public void halfOutputMatchesNativeArithmeticForExactIntegers(Nd4jBackend backend) {
        // Values stay well under 2048 (HALF's exact-integer ceiling), so neither of HALF's two
        // separate roundings (the multiply, then the add -- helpers/range.h's non-FMA-blocked
        // generic branch, since HALF is not float/double) can introduce any error here: this
        // pins that the HALF output plan exists and produces the right dtype and values at all.
        INDArray output = execIntArgsRange(0L, 2000L, 400L, DataType.HALF);
        assertEquals(DataType.HALF, output.dataType());
        float[] actual = output.dup().data().asFloat();
        float[] expected = {0f, 400f, 800f, 1200f, 1600f};
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 0.0f, "index " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("BFLOAT16 output matches start + i*delta for exactly-representable integers")
    public void bfloat16OutputMatchesNativeArithmeticForExactIntegers(Nd4jBackend backend) {
        // BFLOAT16 has only 8 significant bits (exact integers up to 256); every value below
        // stays well inside that range.
        INDArray output = execIntArgsRange(0L, 50L, 10L, DataType.BFLOAT16);
        assertEquals(DataType.BFLOAT16, output.dataType());
        float[] actual = output.dup().data().asFloat();
        float[] expected = {0f, 10f, 20f, 30f, 40f};
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 0.0f, "index " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("FLOAT32 output past 2^24 elements matches a correctly-rounded index cast at every spot checked")
    public void float32OutputBeyond2Pow24ElementsMatchesIndexCastExactly(Nd4jBackend backend) {
        // start=0, delta=1: rangeElementValue<float> reduces to (float) i exactly (multiplying by
        // 1.0f and adding 0.0f are both no-ops in IEEE754), so the expected value at every index
        // is simply a correctly-rounded long-to-float narrowing conversion -- which Java's (float)
        // cast performs identically to the native static_cast<float>(int64_t) conversion. Past
        // 2^24 elements, consecutive integers stop being exactly representable in float32; this is
        // exactly the boundary Triton's old f32-accumulator-only rangeStartAndDelta could not
        // cross, and the point of this case is that the lane/native formula must still agree there.
        final long twoPow24 = 1L << 24;
        final long length = twoPow24 + 50L;
        INDArray output = execIntArgsRange(0L, length, 1L, DataType.FLOAT);
        assertEquals(DataType.FLOAT, output.dataType());
        assertEquals(length, output.length());
        long[] spotChecks = {0L, 1L, twoPow24 - 2L, twoPow24 - 1L, twoPow24, twoPow24 + 1L, length - 2L, length - 1L};
        for (long idx : spotChecks) {
            float expected = (float) idx;
            float actual = output.getFloat(idx);
            assertEquals(expected, actual, 0.0f, "index " + idx);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tensor-input (INPUT_VARIABLE) arity form matches native arithmetic for a negative fractional delta")
    public void tensorInputFormWithNegativeDeltaMatchesNativeArithmetic(Nd4jBackend backend) {
        try (INDArray start = Nd4j.scalar(DataType.FLOAT, 10.0);
             INDArray limit = Nd4j.scalar(DataType.FLOAT, 0.0);
             INDArray delta = Nd4j.scalar(DataType.FLOAT, -2.5)) {
            INDArray output = execTensorInputRange(start, limit, delta, DataType.FLOAT);
            assertEquals(DataType.FLOAT, output.dataType());
            float[] actual = output.dup().data().asFloat();
            float[] expected = {10.0f, 7.5f, 5.0f, 2.5f};
            assertEquals(expected.length, actual.length);
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i], actual[i], 0.0f, "index " + i);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tensor-input arity form's start==limit produces an empty output in the input's own dtype")
    public void emptyRangeFromTensorInputsPreservesInputDtype(Nd4jBackend backend) {
        try (INDArray start = Nd4j.scalar(DataType.FLOAT, 5.0);
             INDArray limit = Nd4j.scalar(DataType.FLOAT, 5.0);
             INDArray delta = Nd4j.scalar(DataType.FLOAT, 1.0)) {
            INDArray output = execTensorInputRange(start, limit, delta, DataType.FLOAT);
            assertEquals(0, output.length(), "start==limit must come back empty");
            assertEquals(DataType.FLOAT, output.dataType());
        }
    }

    @Tag("dsp")
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("SameDiff/DSP execution of range (Triton compilation forced on, CUDA only) matches the native oracle")
    public void dspExecutedRangeMatchesNativeOracle(Nd4jBackend backend) {
        if (!Nd4j.backends().isCudaAvailable()) {
            return; // Triton only exists on the CUDA backend; nothing to force here otherwise.
        }
        Environment environment = Nd4j.getEnvironment();
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        boolean compileAllWasSet = environment.tritonCompileAll();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonCompileAll(true);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable generated = sd.range(0.0, 1000.0, 3.0, DataType.FLOAT);
                generated.add("rangeOut", 0.0);
                INDArray actual = sd.outputSingle(Collections.emptyMap(), "rangeOut");

                INDArray oracle = execTArgsRange(0.0, 1000.0, 3.0, DataType.FLOAT);
                assertEquals(oracle.length(), actual.length());
                for (long i = 0; i < oracle.length(); i++) {
                    assertEquals(oracle.getFloat(i), actual.getFloat(i), 1e-4f, "index " + i);
                }
            }
        } finally {
            environment.setTritonCompileAll(compileAllWasSet);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }
}
