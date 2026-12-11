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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A Triton kernel whose compiled shared-memory footprint exceeds CUDA's 48 KiB static per-block
 * default launches only after it opts in through
 * {@code kernelspec::requestCudaDynamicSharedMemory} (DeviceProfile.cpp; called from
 * TritonGraphBackend_binary.cpp's module load and TritonGraphBackend_kernel.cu's launch via
 * {@code configureCudaKernelSharedMemory}). Without the opt-in, {@code cuLaunchKernel} returns
 * CUDA_ERROR_INVALID_VALUE and the segment fails.
 *
 * <p>The proof is observed, never assumed: every Triton binary this test's plans compile or load
 * reports its {@code sharedMemBytes} in a DSP_DIAG COMPILE/JIT event ("TTIR->PTX compile DONE",
 * "PTX cache load DONE" or "override load DONE", each carrying {@code smem=N}). The test fails
 * unless at least one of those binaries needs more than 48 KiB, so it cannot pass vacuously on a
 * run where Triton happened to pick small tiles. Each plan must also have compiled the matmul into
 * a Triton segment that froze and replayed with no failed segment, and its result must agree with
 * native: bit-exact under SERIAL_FMA (the ordered recurrence is the contract), within the shared
 * forward-error bound under LEGACY arithmetic.
 *
 * <p>No compile option is overridden: warps and stages are whatever the lane chooses. FLOAT
 * operands with K far above the contract tile give the K loop several multi-buffered rounds, and
 * wide M/N give the dot large operand tiles.
 */
@Tag("dsp")
class TritonDynamicSharedMemoryOptInTest {

    private static final long STATIC_SHARED_LIMIT = 48L * 1024L;
    private static final int LANE_CALLS = 3;
    private static final Pattern SHARED_BYTES = Pattern.compile(
            "TritonGraphBackend: (?:TTIR->PTX compile DONE|PTX cache load DONE|override load DONE) "
                    + "\\[(\\d+)-(\\d+)\\][^\"]*?smem=(\\d+)\\)");

    private boolean previousCompileAll;
    private String previousIncludeTypes;

    @BeforeEach
    void setUp() {
        Environment env = Nd4j.getEnvironment();
        previousCompileAll = env.tritonCompileAll();
        previousIncludeTypes = env.tritonIncludeTypes();
        // GraphExecutionMode.TRITON keeps a MATMUL section native unless it is explicitly included
        // (SectionTypeConfig: MATMUL compiledByDefault=false), as DspMatmulBetaLaneCompositionTest
        // documents; the lane under test is the Triton matmul emission itself.
        env.setTritonCompileAll(true);
        env.setTritonIncludeTypes("MATMUL");
    }

    @AfterEach
    void tearDown() {
        Environment env = Nd4j.getEnvironment();
        env.setTritonCompileAll(previousCompileAll);
        env.setTritonIncludeTypes(previousIncludeTypes);
    }

    @Test
    void tritonKernelAbove48KiBSharedMemoryLaunchesAndMatchesNative() {
        assumeTrue(!Nd4j.getEnvironment().isCPU(), "CUDA dynamic shared memory opt-in requires GPU");
        LaneUnderTest lane = LaneUnderTest.TRITON;
        lane.requireRunnable();

        // {M, K, N}: wide output tiles and a long K axis across FLOAT and DOUBLE.
        long[][] shapes = {{256, 1024, 256}, {512, 2048, 512}, {128, 4096, 1024}};
        List<Long> observed = new ArrayList<>();
        for (long[] shape : shapes) {
            for (Mmul.Arithmetic arithmetic : new Mmul.Arithmetic[]{Mmul.Arithmetic.LEGACY, Mmul.Arithmetic.SERIAL_FMA}) {
                observed.addAll(runCase(lane, DataType.FLOAT, shape[0], shape[1], shape[2], arithmetic));
            }
        }
        observed.addAll(runCase(lane, DataType.DOUBLE, 128, 1024, 128, Mmul.Arithmetic.SERIAL_FMA));
        Environment env = Nd4j.getEnvironment();
        int previousNumStages = env.tritonNumStages();
        try {
            // Request 5-stage software pipelining on DOUBLE tiled matmul so Triton's compiled
            // shared-memory allocation strictly exceeds CUDA's 48 KiB static default and exercises
            // kernelspec::requestCudaDynamicSharedMemory + configureCudaKernelSharedMemory.
            env.setTritonNumStages(5);
            observed.addAll(runCase(lane, DataType.DOUBLE, 128, 1024, 128, Mmul.Arithmetic.LEGACY));
        } finally {
            env.setTritonNumStages(previousNumStages);
        }
        assertTrue(observed.stream().anyMatch(bytes -> bytes > STATIC_SHARED_LIMIT),
                "no Triton binary in this run needed more than 48 KiB of shared memory, so the dynamic "
                        + "shared-memory opt-in was never exercised; observed sharedMemBytes=" + observed);
    }

    private static List<Long> runCase(LaneUnderTest lane, DataType dtype, long m, long k, long n, Mmul.Arithmetic arithmetic) {
        String ctx = "TRITON " + dtype + " " + arithmetic + " M=" + m + " K=" + k + " N=" + n;
        Nd4j.getRandom().setSeed(2026103001L + (ctx.hashCode() & 0x7fffffffL));
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(dtype, m, k).subi(0.5));
        inputs.put("y", Nd4j.rand(dtype, k, n).subi(0.5));

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.JIT);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = graph(dtype, arithmetic, m, k, n)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graph(dtype, arithmetic, m, k, n)) {
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                for (int call = 0; call < LANE_CALLS; call++) {
                    INDArray actual = sd.output(inputs, "out").get("out").dup();
                    assertArrayEquals(expected.shape(), actual.shape(), ctx + ": shape at call " + call);
                    assertEquals(expected.dataType(), actual.dataType(), ctx + ": dtype at call " + call);
                    if (arithmetic == Mmul.Arithmetic.SERIAL_FMA) {
                        assertArrayEquals(bits(expected), bits(actual), ctx + ": SERIAL_FMA must match native "
                                + "bit for bit at call " + call);
                    } else {
                        MatmulContractionBound.assertWithin(ctx + " call " + call, expected, actual,
                                MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), 1.0));
                    }
                }
                DspHandle handle = sd.dsp();
                lane.assertEmittedInLane(handle, sd.getVariableOutputOp("out").opName(), null, ctx);
            }
            return sharedBytes(DspDiagnostics.getJsonReport());
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    private static List<Long> sharedBytes(String diagnosticJson) {
        List<Long> result = new ArrayList<>();
        if (diagnosticJson == null) return result;
        Matcher matcher = SHARED_BYTES.matcher(diagnosticJson);
        while (matcher.find()) result.add(Long.parseLong(matcher.group(3)));
        return result;
    }

    private static SameDiff graph(DataType dtype, Mmul.Arithmetic arithmetic, long m, long k, long n) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, m, k);
        SDVariable y = sd.placeHolder("y", dtype, k, n);
        new Mmul(sd, x, y, MMulTranspose.allFalse(), arithmetic).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static long[] bits(INDArray array) {
        if (array.dataType() == DataType.DOUBLE) {
            double[] values = array.dup('c').data().asDouble();
            long[] result = new long[values.length];
            for (int i = 0; i < values.length; i++) result[i] = Double.doubleToRawLongBits(values[i]);
            return result;
        }
        float[] values = array.dup('c').data().asFloat();
        long[] result = new long[values.length];
        for (int i = 0; i < values.length; i++) result[i] = Float.floatToRawIntBits(values[i]);
        return result;
    }
}
