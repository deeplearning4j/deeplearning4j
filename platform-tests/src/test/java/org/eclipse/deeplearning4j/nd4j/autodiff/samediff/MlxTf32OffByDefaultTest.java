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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0184 decision 5 on the MLX lane: the translation sets every numeric knob its vendor exposes, and TF32 is on only
 * by the user's explicit opt-in. MLX reads {@code MLX_ENABLE_TF32} once per process and defaults it ON, which routes a
 * float32 GEMM to TF32 tensor cores on its CUDA backend and to the tensor-op path on its Metal backend. The lane
 * writes {@code Environment.mlxTf32Enabled()} (default false) into that variable before MLX's first evaluation
 * (MlxNumerics.cpp), so a float32 contraction on the MLX lane must come back as exact float32.
 *
 * <p>The known-answer fixture: {@code left = 1 + 2^-12} and {@code right = 1}, both [128, 128]. Every prefix sum
 * {@code m * (1 + 2^-12)} has at most 20 significant bits, so any correct float32 GEMM, in any summation order,
 * returns exactly {@code 128 + 2^-5 = 128.03125}. A GEMM that reads its operands at TF32 (10 explicit mantissa bits;
 * {@code 2^-12} is below half of the {@code 2^-10} spacing at 1.0, so truncation and rounding both give 1.0) returns
 * exactly {@code 128.0}. {@link #fixtureTellsTf32FromFloat32} proves the two readings differ on any host.
 *
 * <p>The TF32 reading exists only on a TF32-capable GPU class (MLX's CUDA backend on Ampere and newer, MLX's Metal
 * tensor-op path). On MLX's CPU backend and on older GPUs the contraction is exact float32 either way, so this test
 * can only fail on TF32 where TF32 can happen; it never fails on a host that cannot run it.
 */
@Tag("dsp")
class MlxTf32OffByDefaultTest {

    private static final String MLX = "MLX Apple Silicon";
    private static final int EXTENT = 128;
    /** 1 + 2^-12. */
    private static final float LEFT = 1.0f + 0x1.0p-12f;
    private static final float RIGHT = 1.0f;
    /** EXTENT * (1 + 2^-12) = 128 + 2^-5, exact in float32 whatever the summation order. */
    private static final float EXACT_FLOAT32 = 128.03125f;
    /** The same product with LEFT read at TF32, where it is 1.0. */
    private static final float TF32_READING = 128.0f;
    private static final Pattern LEADING_INT = Pattern.compile("^\\s*([+-]?\\d+)");

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /** The operand a TF32 tensor core reads: the float rounded to 10 explicit mantissa bits, ties to even. */
    private static float tf32(float value) {
        final int dropped = 13;
        final int dropMask = (1 << dropped) - 1;
        int bits = Float.floatToRawIntBits(value);
        int low = bits & dropMask;
        int kept = bits & ~dropMask;
        int half = 1 << (dropped - 1);
        if (low > half || (low == half && (kept & (1 << dropped)) != 0)) kept += 1 << dropped;
        return Float.intBitsToFloat(kept);
    }

    /** One element of the fixture's GEMM with float32 fused accumulation, its operands read as given. */
    private static float fixtureElement(boolean tf32Operands) {
        float left = tf32Operands ? tf32(LEFT) : LEFT;
        float right = tf32Operands ? tf32(RIGHT) : RIGHT;
        float accumulator = 0.0f;
        for (int k = 0; k < EXTENT; k++) accumulator = Math.fma(left, right, accumulator);
        return accumulator;
    }

    /** Whether the process was started with an explicit TF32 opt-in, through ND4J's option or MLX's own variable. */
    private static boolean explicitTf32OptIn() {
        if (Nd4j.getEnvironment().mlxTf32Enabled()) return true;
        String raw = System.getenv("MLX_ENABLE_TF32");
        if (raw == null) return false;
        Matcher matcher = LEADING_INT.matcher(raw);
        return matcher.find() && Integer.parseInt(matcher.group(1)) != 0;
    }

    private static SameDiff graph(long extent) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, extent, extent);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, extent, extent);
        new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> fixtureInputs() {
        long[] shape = {EXTENT, EXTENT};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.valueArrayOf(shape, (double) LEFT, DataType.FLOAT));
        inputs.put("y", Nd4j.valueArrayOf(shape, (double) RIGHT, DataType.FLOAT));
        return inputs;
    }

    /** Whether the MLX lane is compiled into this binary and host: a plain rank-2 matmul is a shape it always admits. */
    private static boolean laneAvailableOnThisHost() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(4)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probe = new LinkedHashMap<>();
            probe.put("x", Nd4j.rand(DataType.FLOAT, 4, 4));
            probe.put("y", Nd4j.rand(DataType.FLOAT, 4, 4));
            sd.output(probe, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /** The fixture's matmul compiled and executed by the MLX lane, proven by the segment's compiled backend. */
    private static INDArray runOnMlxLane() {
        Map<String, INDArray> inputs = fixtureInputs();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(EXTENT)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "MLX float32 fixture warm-up");
            handle.setBackendPriority(MLX);
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
            handle.invalidateSegmentCache(0);

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out").dup(),
                    "MLX float32 fixture settle after override");
            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    "the fixture's matmul was not compiled by " + MLX + ", was " + compiled);
            return actual;
        }
    }

    /** The fixture separates the two readings on every host, so a TF32 result is distinguishable from float32. */
    @Test
    void fixtureTellsTf32FromFloat32() {
        assertEquals(EXTENT * (1.0 + 0x1.0p-12), (double) EXACT_FLOAT32, 0.0,
                "EXACT_FLOAT32 is the exact value of the product, representable in float32");
        assertEquals(1.0f, tf32(LEFT), "TF32 reads 1 + 2^-12 as 1.0");
        assertEquals(EXACT_FLOAT32, fixtureElement(false), "float32 fused accumulation is exact");
        assertEquals(TF32_READING, fixtureElement(true), "TF32 operands lose the 2^-12 term in every product");
        assertNotEquals(fixtureElement(false), fixtureElement(true), "the fixture must tell TF32 from float32");
    }

    /** TF32 is an opt-in: the option reads false unless the process was started with one. */
    @Test
    void mlxTf32OptionIsOffByDefault() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        assumeFalse(explicitTf32OptIn(), "TF32 was requested explicitly; the default-off contract does not apply");
        assertFalse(Nd4j.getEnvironment().mlxTf32Enabled(),
                "mlxTf32Enabled must be false unless ND4J_MLX_TF32 / setMlxTf32Enabled(true) asked for TF32");
    }

    /**
     * The effective state: with no opt-in, a float32 contraction on the MLX lane is exact float32 in every element.
     * MLX's own default would make it TF32 on a capable GPU, where every element would read {@link #TF32_READING}.
     */
    @Test
    void float32MatmulOnTheMlxLaneIsExactFloat32() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        assumeFalse(explicitTf32OptIn(), "TF32 was requested explicitly; the default-off contract does not apply");

        INDArray actual = runOnMlxLane();
        assertEquals(EXTENT, actual.size(0), "result rows");
        assertEquals(EXTENT, actual.size(1), "result columns");
        float[] values = actual.dup().data().asFloat();
        assertEquals((long) EXTENT * EXTENT, values.length, "result length");
        int wrong = 0;
        int firstWrong = -1;
        for (int i = 0; i < values.length; i++) {
            if (Float.floatToIntBits(values[i]) == Float.floatToIntBits(EXACT_FLOAT32)) continue;
            if (wrong++ == 0) firstWrong = i;
        }
        if (wrong > 0) {
            fail(String.format("%d of %d elements are not the exact float32 product %s; element %d is %s%s", wrong,
                    values.length, EXACT_FLOAT32, firstWrong, values[firstWrong],
                    values[firstWrong] == TF32_READING ? " = the TF32 reading: MLX runs float32 GEMMs at TF32" : ""));
        }
    }
}
