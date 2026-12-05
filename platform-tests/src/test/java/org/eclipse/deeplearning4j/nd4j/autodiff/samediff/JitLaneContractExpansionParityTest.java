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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The NVRTC and PTX JIT lanes ({@code JitSimtLane.h}) take TensorOp::CONTRACT as an EXPAND token:
 * a MATMUL row's K-contraction is folded by the shared streamed contraction template
 * ({@code KernelTemplates.h}'s {@code admitStreamedContract}/{@code emitStreamedContract}) from the
 * lane's own CHUNK/LOOP/MAP tokens and its expanded REDUCE, never by a lane-local dot. Before this,
 * the JIT lanes rejected CONTRACT outright and every matmul on a forced NVRTC/PTX plan ran native.
 *
 * <p>Each case forces the lane, asserts the matmul slot was compiled into a lane segment that froze
 * and replayed ({@link LaneUnderTest#assertEmittedInLane}), and checks the result against the
 * native eager reference:
 * <ul>
 *   <li>{@code SERIAL_FMA} arithmetic (Mmul iArg 3): native's ascending, per-step fma recurrence is
 *       the contract, so the lane must match it bit for bit on random data;</li>
 *   <li>{@code LEGACY} arithmetic on integer-valued operands: every partial sum is exactly
 *       representable, so the result is bit-exact whatever association native's GEMM uses;</li>
 *   <li>{@code LEGACY} arithmetic on random data: within the shared forward-error bound
 *       ({@link MatmulContractionBound}).</li>
 * </ul>
 * K = 37 is odd and larger than the central contract tile cap (32), so the K loop runs several
 * rounds; M and N are not powers of two. Both an untransposed and a transposed-B operand layout run.
 */
@Tag("dsp")
class JitLaneContractExpansionParityTest {

    private static final int M = 5;
    private static final int K = 37;
    private static final int N = 7;
    /** Warmup, freeze/compile, then the call that executes the lane's compiled artifact. */
    private static final int LANE_CALLS = 3;

    enum Values { RANDOM, INTEGER }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX}) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                for (boolean transposeB : new boolean[]{false, true}) {
                    cases.add(Arguments.of(lane, dtype, Mmul.Arithmetic.SERIAL_FMA, Values.RANDOM, transposeB));
                    cases.add(Arguments.of(lane, dtype, Mmul.Arithmetic.LEGACY, Values.INTEGER, transposeB));
                    cases.add(Arguments.of(lane, dtype, Mmul.Arithmetic.LEGACY, Values.RANDOM, transposeB));
                }
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0} {1} {2} {3} transposeB={4}")
    @MethodSource("cases")
    void matmulContractExpandsOnJitLane(LaneUnderTest lane, DataType dtype, Mmul.Arithmetic arithmetic,
                                        Values values, boolean transposeB) {
        lane.requireRunnable();
        String ctx = lane + ":" + dtype + ":" + arithmetic + ":" + values + ":transposeB=" + transposeB;

        long[] xShape = {M, K};
        long[] yShape = transposeB ? new long[]{N, K} : new long[]{K, N};
        long[] outShape = {M, N};

        Nd4j.getRandom().setSeed(2026103000L + (ctx.hashCode() & 0x7fffffffL));
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", operand(values, dtype, xShape));
        inputs.put("y", operand(values, dtype, yShape));

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = graph(dtype, arithmetic, transposeB, xShape, yShape)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            assertArrayEquals(outShape, expected.shape(), ctx + ": native output shape");

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graph(dtype, arithmetic, transposeB, xShape, yShape)) {
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                INDArray actual = null;
                for (int call = 0; call < LANE_CALLS; call++) {
                    actual = sd.output(inputs, "out").get("out").dup();
                    assertEquals(expected.dataType(), actual.dataType(), ctx + ": dtype at call " + call);
                    assertArrayEquals(outShape, actual.shape(), ctx + ": shape at call " + call);
                    if (arithmetic == Mmul.Arithmetic.SERIAL_FMA || values == Values.INTEGER) {
                        assertBitExact(ctx + " call " + call, expected, actual);
                    } else {
                        MatmulContractionBound.assertWithin(ctx + " call " + call, expected, actual,
                                MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), false, transposeB,
                                        false, 1.0, MatmulContractionBound.unitRoundoff(dtype)));
                    }
                }

                DspHandle handle = sd.dsp();
                lane.assertEmittedInLane(handle, sd.getVariableOutputOp("out").opName(),
                        DspDiagnostics.getJsonReport(), ctx);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    private static INDArray operand(Values values, DataType dtype, long[] shape) {
        if (values == Values.INTEGER) {
            // Integers in [-4, 4]: with K = 37 every product and partial sum stays far below 2^24,
            // so any summation order is exact in FLOAT and DOUBLE alike.
            return Nd4j.getRandom().nextInt(9, shape).castTo(dtype).subi(4);
        }
        return Nd4j.rand(dtype, shape).subi(0.5);
    }

    private static SameDiff graph(DataType dtype, Mmul.Arithmetic arithmetic, boolean transposeB, long[] xShape,
                                  long[] yShape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, xShape);
        SDVariable y = sd.placeHolder("y", dtype, yShape);
        MMulTranspose transpose = MMulTranspose.builder().transposeA(false).transposeB(transposeB)
                .transposeResult(false).build();
        new Mmul(sd, x, y, transpose, arithmetic).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(e.length, a.length, context + ": length");
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                    context + ": element " + i + " expected=" + e[i] + " actual=" + a[i] + " (bit-exact mismatch)");
        }
    }
}
