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
package org.nd4j.autodiff.samediff.dsp;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.dsp.TritonCpuLaneAssertions.assertRanInTritonCpu;

/**
 * A RUNTIME_STATE-bound row on the CPU Triton lane (TritonCpuGraphBackend, graph/gpu/).
 * {@code sd.random().uniform(...)} is {@code RowProgramKind::RANDOM_GENERATION}
 * (RowDispatchSelect.cpp's {@code describeRuntimeState}): its one GENERATOR operand is admitted
 * onto {@code kEngineTriton} as a single-member range (tritonRangeRejection: "a chained range
 * carries no runtime state" only rules out fusing it with neighbors, never admission of the row by
 * itself) and emitted generically through the family-templated RANDOM_GENERATION stage hooks
 * (RandomStageHooks.h), the same family dispatch every expression lane -- not just Triton -- uses.
 *
 * <p>Before this test's fix, {@code TritonCpuGraphBackend} still declined that one admitted,
 * emitted row at compile time ({@code cpuRuntimeStateRejection}, since removed) because nothing
 * downstream could bind its RUNTIME_STATE argument to real bytes: a decline there is correct
 * per ADR-0141 (an admitted range that cannot build THROWs, it never silently falls back), but it
 * meant the CPU Triton lane could never actually execute a stateful row. This test exercises the
 * real fix: {@code obtainProgram} now records the admitted row's {@code RowDispatch} on its
 * compiled stage ({@code CompiledStage::runtimeStateMember}), and {@code executeSegment} stages
 * that row's generator bytes per invocation through the same shared, host-side
 * {@code kernelspec::RuntimeStateStaging} policy {@code MlirCpuGraphBackend::executeSegment}
 * already uses (RuntimeStateStaging.h) -- not GPU's device-resident lease (GpuRuntimeStateBinding.h
 * is CUDA-only).
 *
 * <p>Correctness here means exact parity with the eager (DSP-disabled) stream from the same
 * {@code Nd4j.getRandom().setSeed(SEED)} point: the central RUNTIME_STATE ABI
 * (RowDispatch.h section 2b) defines one meaning for a draw's bytes and its advance, so a
 * correctly-bound Triton CPU row must draw bit-identical samples to native, not merely
 * statistically-plausible ones. {@code isTritonAvailable()} is the single gate (Triton is
 * multi-backend; this test runs for real only where {@code TritonCpuGraphBackend}'s own
 * backend-init self-check has passed).
 */
class TritonCpuRuntimeStateBindingTest {

    private static final long SEED = 20261031L;
    private static final long[] SHAPE = {4, 6};

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getEnvironment().isCPU() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static Supplier<SameDiff> graphBuilder() {
        return () -> {
            SameDiff sd = SameDiff.create();
            sd.random().uniform("draw", 0.0, 1.0, DataType.FLOAT, SHAPE);
            return sd;
        };
    }

    private static float[] drawOnce(SameDiff sd) {
        INDArray out = sd.output(Collections.<String, INDArray>emptyMap(), "draw").get("draw");
        assertNotNull(out, "draw");
        return out.dup().data().asFloat();
    }

    /** Two eager (DSP-disabled) draws from {@code setSeed(SEED)}, for parity against the Triton CPU plan. */
    private static float[][] eagerDraws() {
        SameDiff eager = graphBuilder().get();
        eager.setDspAutoCompileEnabled(false);
        eager.setDspNativeAutoCompileEnabled(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            Nd4j.getRandom().setSeed(SEED);
            float[] step1 = drawOnce(eager);
            float[] step2 = drawOnce(eager);
            return new float[][]{step1, step2};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    @Test
    void uniformDrawBindsAndExecutesOnTritonCpu() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            SameDiff sd = graphBuilder().get();
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            // Warm up: build/compile the plan before the seeded comparison below. Mirrors
            // TritonCpuLaneCorrectnessTest's own warm-up loop.
            for (int i = 0; i < 4; i++) drawOnce(sd);
            assertRanInTritonCpu(sd, "uniform draw (RUNTIME_STATE row)");

            Nd4j.getRandom().setSeed(SEED);
            float[] tritonStep1 = drawOnce(sd);
            float[] tritonStep2 = drawOnce(sd);
            assertRanInTritonCpu(sd, "uniform draw (RUNTIME_STATE row), seeded steps");

            assertFalse(Arrays.equals(tritonStep1, tritonStep2),
                    "two consecutive seeded draws on Triton CPU must not repeat the same sample "
                            + "(the generator must advance between executions)");

            float[][] eager = eagerDraws();
            assertArrayEquals(eager[0], tritonStep1,
                    "Triton CPU's first seeded draw must bit-exactly match the eager stream's first draw "
                            + "(RuntimeStateStaging must bind the same generator bytes native reads)");
            assertArrayEquals(eager[1], tritonStep2,
                    "Triton CPU's second seeded draw must bit-exactly match the eager stream's second draw "
                            + "(the generator must advance identically on both paths)");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }
}
