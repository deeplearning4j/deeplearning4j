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
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * MLX kernel-expr lane parity for the Phase 1 (element-wise) and Phase 2 (reduction,
 * normalization) op families documented on {@code MlxGraphBackend} -- the Linux CPU/CUDA
 * bootstrap counterpart to {@link DspMatmulVectorAndBatchLaneTest}, which already covers
 * matmul. Each case builds a graph admitting the MLX lane and proves the compiled segment's
 * actual output, not merely its shape, matches helpers-off native eager bit for bit.
 *
 * <p>{@link #laneAvailableOnThisHost()} probes a plain contiguous add through the shared DSP
 * plan compiler exactly like {@link DspMatmulVectorAndBatchLaneTest#laneAvailableOnThisHost},
 * so the skip here is a genuine build/host capability gap (MLX not compiled into this binary,
 * or {@code MlxGraphBackend::isAvailable()} returning false for this device) rather than a
 * stand-in for a real admission decision.
 *
 * <p>The MLX backend's registry identifier is the fixed string {@code "MLX Apple Silicon"}
 * regardless of the host it actually runs on (Metal, Linux CPU or CUDA) -- see
 * {@code MlxGraphBackend::name()} and the matching note on {@link DspMatmulVectorAndBatchLaneTest}'s
 * {@code MLX} constant; only {@code MlxGraphBackend}'s own diagnostics report the real backend.
 */
@Tag("dsp")
class MlxElementwiseReduceNormLaneTest {

    private static final String MLX = "MLX Apple Silicon";

    enum Case {
        /** Phase 1: element-wise binary add, same-shape operands, no broadcast. */
        ELEMENTWISE_ADD,
        /** Phase 2: reduction along a non-trailing-only axis of a rank-2 input. */
        REDUCE_SUM_AXIS1,
        /** Phase 2: normalization (softmax) along the trailing axis of a rank-2 input. */
        SOFTMAX_AXIS1,
        ELEMENTWISE_EXP,
        REDUCE_SUM_ALL,
        REDUCE_MEAN_AXIS1,
        REDUCE_NORM1_AXIS1,
        REDUCE_NORM2_AXIS1,
        REDUCE_SQNORM_AXIS1,
        REDUCE_PROD_AXIS1,
        RMS_NORM
    }

    private static final long[] PROBE_SHAPE = {4, 4};
    private static final long[] SHAPE = {4, 6};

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

    private static SameDiff graphFor(Case c) {
        SameDiff sd = SameDiff.create();
        switch (c) {
            case ELEMENTWISE_ADD: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                SDVariable y = sd.placeHolder("y", DataType.FLOAT, SHAPE);
                x.add(y).rename("out");
                break;
            }
            case REDUCE_SUM_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.sum(1).rename("out");
                break;
            }
            case SOFTMAX_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.nn().softmax(x, 1).rename("out");
                break;
            }
            case ELEMENTWISE_EXP: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.math().exp(x).rename("out");
                break;
            }
            case REDUCE_SUM_ALL: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.sum().rename("out");
                break;
            }
            case REDUCE_MEAN_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.mean(1).rename("out");
                break;
            }
            case REDUCE_NORM1_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.norm1(1).rename("out");
                break;
            }
            case REDUCE_NORM2_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.norm2(1).rename("out");
                break;
            }
            case REDUCE_SQNORM_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.math().squaredNorm(x, 1).rename("out");
                break;
            }
            case REDUCE_PROD_AXIS1: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                x.prod(1).rename("out");
                break;
            }
            case RMS_NORM: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.nn().rmsNorm(x, 1e-5).rename("out");
                break;
            }
            default:
                throw new IllegalArgumentException("unhandled case " + c);
        }
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputsFor(Case c, long[] shape, long seed) {
        Nd4j.getRandom().setSeed(seed);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.FLOAT, shape).subi(0.5));
        if (c == Case.ELEMENTWISE_ADD) {
            inputs.put("y", Nd4j.rand(DataType.FLOAT, shape).subi(0.5));
        }
        return inputs;
    }

    private static INDArray eager(Case c, Map<String, INDArray> inputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFor(c)) {
            return sd.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * Whether MLX's one fixed, process-lifetime default device
     * ({@code mx::default_device().type}, resolved once at MLX startup from
     * {@code gpu::is_available()}) is its CPU/no_gpu backend rather than a GPU one, for this
     * test's own top-level EXP EMIT-vs-SUPPLY assertion. There is no direct native accessor for
     * this exposed to Java (MlxGraphBackend::name() always reports the fixed string
     * "MLX Apple Silicon" regardless of host, per this class's own javadoc), so this mirrors
     * {@link #mlxDoubleOnMetalIsLegalizedAndMatchesNative}'s own os/arch Apple-Silicon
     * probe (Metal is always MLX's GPU device there) plus this suite's established
     * {@code Nd4j.getBackend()} convention (e.g. {@code OneDnnGraphKernelExprLaneParityTest}) for
     * detecting the CUDA artifact, whose build enables {@code MLX_BUILD_CUDA=ON}
     * (Dependencies.cmake:3850) and therefore an MLX GPU (CUDA backend) device whenever a CUDA
     * device is actually available at runtime -- the same condition that lets this artifact's own
     * tests run against a real GPU at all. Every other host (this project's CPU-chip artifact,
     * where {@code MLX_BUILD_CUDA=OFF} and {@code MLX_BUILD_METAL=OFF}, Dependencies.cmake:3816)
     * has no MLX GPU backend compiled in at all, so {@code mx::default_device()} is unconditionally
     * its CPU backend.
     */
    private static boolean mlxDeviceIsCpu() {
        String os = System.getProperty("os.name", "");
        String arch = System.getProperty("os.arch", "");
        boolean appleSilicon = os.toLowerCase().contains("mac")
                && (arch.equalsIgnoreCase("aarch64") || arch.equalsIgnoreCase("arm64"));
        if (appleSilicon) return false;
        return !Nd4j.getBackend().getClass().getSimpleName().toLowerCase().contains("jcublas");
    }

    private static int[] bits(INDArray array) {
        float[] values = array.dup().data().asFloat();
        int[] out = new int[values.length];
        for (int i = 0; i < values.length; i++) out[i] = Float.floatToRawIntBits(values[i]);
        return out;
    }

    /**
     * Whether the MLX lane is compiled into this binary and reports available for a plain
     * contiguous element-wise add, independent of this test's specific op families. Mirrors
     * {@link DspMatmulVectorAndBatchLaneTest#laneAvailableOnThisHost}.
     */
    private static boolean laneAvailableOnThisHost() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, PROBE_SHAPE);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, PROBE_SHAPE);
            x.add(y).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probeInputs = new LinkedHashMap<>();
            probeInputs.put("x", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            probeInputs.put("y", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            sd.output(probeInputs, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Case.class)
    void mlxLowersElementwiseReduceAndNormalization(Case c) {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        Map<String, INDArray> inputs = inputsFor(c, SHAPE, 777);
        INDArray expected = eager(c, inputs);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, MLX + " " + c + " warm-up");

            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
            handle.invalidateSegmentCache(0);

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out"),
                    MLX + " " + c + " settle after override");

            assertArrayEquals(expected.shape(), actual.shape(), MLX + " " + c + ": output shape");
            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    MLX + " " + c + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
            assertArrayEquals(bits(expected), bits(actual),
                    MLX + " " + c + ": not bit-exact with helpers-off native. expected=" + expected
                            + " actual=" + actual);

            // mlxExact: SUPPLY must be visible inside the MLX-owned segment,
            // rather than falsely claiming the vendor emitted native-exact math --
            // but only for the cases this lane actually still routes through a
            // CPU-island native supplier: on an MLX GPU device, the top-level EXP
            // of ELEMENTWISE_EXP / SOFTMAX_AXIS1 (a nativeWholeSlotRow() unrelated
            // to reduction folding). On MLX's CPU device the lane maps EXP (with
            // SIN/COS/ERF/ERFC) to the exact native libm leaf MlxLibmPrimitive
            // (MlxKernelExprLane.cpp's mx::Device::cpu branch, kexprLibmUnary), so
            // a top-level exp is compiled in-lane there, bit-exact by
            // construction, and carries no supplier entry. A trivial-order plain
            // SUM/PROD-monoid reduction -- REDUCE_SUM_AXIS1/ALL, REDUCE_MEAN_AXIS1,
            // REDUCE_NORM1/NORM2/SQNORM_AXIS1, REDUCE_PROD_AXIS1 -- lowers in-lane
            // on EVERY MLX device through the ordered fold region
            // (MlxKernelRegion.h, reached from MlxKernelExprLane.cpp's
            // reduceKept): native's round-to-nearest sequential association,
            // unrolled up to the region's unroll bound, MLX's own sequential scan
            // beyond it on the CPU backend (backend/cpu/scan.cpp folds one
            // element at a time) and a one-thread-per-slice kernel beyond it on a
            // GPU stream, where MLX's own scan would regroup the line. RMS_NORM's
            // sum of squares and SOFTMAX_AXIS1's MAX and SUM passes carry native's
            // non-trivial row-block order (rowBlockFold's identity-initialized
            // lanes/group tree), so they EXPAND through the central halving fold
            // over the row PADded to the next power of two (TensorOp::PAD)
            // instead of the scan. Only the top-level EXP cases therefore depend
            // on the device (mlxDeviceIsCpu(), below). The bit-exactness
            // assertion above already proves whichever path ran is correct; this
            // assertion only needs to assert the truth of which path ran, not
            // force every host onto the same path.
            String audit = handle.segmentCompilationAudit(0);
            boolean foldsInLane = c == Case.REDUCE_SUM_AXIS1 || c == Case.REDUCE_SUM_ALL
                    || c == Case.REDUCE_MEAN_AXIS1 || c == Case.REDUCE_NORM1_AXIS1 || c == Case.REDUCE_NORM2_AXIS1
                    || c == Case.REDUCE_SQNORM_AXIS1 || c == Case.REDUCE_PROD_AXIS1 || c == Case.RMS_NORM;
            boolean emitsFloatingFold = c == Case.ELEMENTWISE_ADD || foldsInLane
                    || (mlxDeviceIsCpu() && (c == Case.SOFTMAX_AXIS1 || c == Case.ELEMENTWISE_EXP));
            if (emitsFloatingFold) {
                assertTrue(audit != null && audit.contains("\"wasCompiled\":true"), audit);
            } else {
                assertTrue(audit != null && audit.contains("\"isNativeHandled\":true")
                                && audit.contains("SUPPLY"),
                        MLX + " " + c + ": missing CPU-island supplier audit: " + audit);
            }

            // A native graph node must consume fresh inputs on the same plan;
            // constructing/evaluating it during compilation would fail here.
            Map<String, INDArray> freshInputs = inputsFor(c, SHAPE, 991);
            if (c == Case.SOFTMAX_AXIS1 || c == Case.ELEMENTWISE_EXP) {
                // Includes expf subnormal outputs and values outside MLX's
                // polynomial core, without changing the expected native path.
                float[] probes = {0.0f, -90.0f, -100.0f, -104.0f, -1.0f, 1.0f};
                for (int i = 0; i < probes.length; ++i) freshInputs.get("x").putScalar(i, probes[i]);
            }
            INDArray freshExpected = eager(c, freshInputs);
            INDArray freshActual = sd.output(freshInputs, "out").get("out");
            assertArrayEquals(bits(freshExpected), bits(freshActual),
                    MLX + " " + c + ": same-plan fresh-input replay is not bit-exact");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    // ── mlxOperands-inc20-patch: inc20 Case A/B/C regression coverage ─────────────────────

    private static INDArray castArray(double[] values, DataType targetType, long... shape) {
        try (INDArray wide = Nd4j.createFromArray(values.clone())) {
            INDArray cast = wide.castTo(targetType);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    private static INDArray longArray(long[] values, DataType targetType, long... shape) {
        try (INDArray wide = Nd4j.createFromArray(values.clone())) {
            INDArray cast = wide.castTo(targetType);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    private static INDArray boolArray(boolean[] values, long... shape) {
        try (INDArray flat = Nd4j.createFromArray(values.clone())) {
            return flat.reshape(shape).dup();
        }
    }

    /**
     * mlxOperands inc20 Case A: MlxIRBuilder.cpp's empty-operand bridging must construct a
     * typed zero-size MLX array for a structurally valid empty CONCAT input
     * ({@code DeclarableOp::emptyHandling() == EMPTY_EXECUTE}), not reject it as a missing
     * operand (DspLifecycleValidationTest#testStaticKvLargePrefillDecode's failure: "MLX slot 7
     * (op 'concat'): input 0 ... has no MLX value"). Reproduces that shape class -- a dynamic
     * placeholder whose concat axis starts at extent 0 -- on a minimal two-placeholder concat,
     * then replays the SAME compiled plan with the dynamic extent grown (the decode-step
     * equivalent of appending to a KV cache) to prove the bridge is not a one-shot special case.
     */
    @Test
    void mlxConcatBridgesEmptyThenGrownOperand() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        final long[] growShape = {1, 3, -1, 2};

        Map<String, INDArray> emptyInputs = new LinkedHashMap<>();
        emptyInputs.put("a", Nd4j.create(DataType.FLOAT, 1, 3, 0, 2));
        emptyInputs.put("b", Nd4j.rand(DataType.FLOAT, 1, 3, 2, 2).subi(0.5));

        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        INDArray expectedEmpty;
        try (SameDiff eagerSd = SameDiff.create()) {
            SDVariable ea = eagerSd.placeHolder("a", DataType.FLOAT, growShape);
            SDVariable eb = eagerSd.placeHolder("b", DataType.FLOAT, growShape);
            eagerSd.concat("out", 2, ea, eb);
            eagerSd.setOutputs("out");
            expectedEmpty = eagerSd.output(emptyInputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }

        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, growShape);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, growShape);
            sd.concat("out", 2, a, b);
            sd.setOutputs("out");

            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(emptyInputs, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, MLX + " concat empty-operand warm-up");
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
            handle.invalidateSegmentCache(0);

            INDArray actualEmpty = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(emptyInputs, "out").get("out"),
                    MLX + " concat empty-operand settle after override");
            assertArrayEquals(expectedEmpty.shape(), actualEmpty.shape(), MLX + ": empty-concat output shape");
            assertArrayEquals(bits(expectedEmpty), bits(actualEmpty),
                    MLX + ": empty-concat not bit-exact with helpers-off native. expected=" + expectedEmpty
                            + " actual=" + actualEmpty);
            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    MLX + ": empty-concat segment 0 was not compiled by " + MLX + ", was " + compiled);

            Map<String, INDArray> grownInputs = new LinkedHashMap<>();
            grownInputs.put("a", Nd4j.rand(DataType.FLOAT, 1, 3, 2, 2).subi(0.5));
            grownInputs.put("b", Nd4j.rand(DataType.FLOAT, 1, 3, 2, 2).subi(0.5));
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expectedGrown;
            try (SameDiff eagerSd = SameDiff.create()) {
                SDVariable ea = eagerSd.placeHolder("a", DataType.FLOAT, growShape);
                SDVariable eb = eagerSd.placeHolder("b", DataType.FLOAT, growShape);
                eagerSd.concat("out", 2, ea, eb);
                eagerSd.setOutputs("out");
                expectedGrown = eagerSd.output(grownInputs, "out").get("out").dup();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(true);
            }
            INDArray actualGrown = sd.output(grownInputs, "out").get("out");
            assertArrayEquals(expectedGrown.shape(), actualGrown.shape(), MLX + ": grown-concat output shape");
            assertArrayEquals(bits(expectedGrown), bits(actualGrown),
                    MLX + ": grown-extent replay on the same plan is not bit-exact. expected=" + expectedGrown
                            + " actual=" + actualGrown);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    private static SDVariable reduceOutputVariable(SameDiff sd, SDVariable x, String monoid) {
        switch (monoid) {
            case "sum": return new Sum(sd, x, false, new long[]{0}).outputVariable();
            case "max": return new Max(sd, x, false, new long[]{0}).outputVariable();
            case "prod": return new Prod(sd, x, false, new long[]{0}).outputVariable();
            default: throw new IllegalArgumentException("unhandled monoid " + monoid);
        }
    }

    private static INDArray runEagerSingle(SameDiff sd, Map<String, INDArray> inputs, String outputName) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputName).get(outputName).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static INDArray runMlxPinnedSingle(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                                String outputName) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, outputName);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
        handle.invalidateSegmentCache(0);

        return DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs, outputName).get(outputName),
                testName + " settle after override");
    }

    /** Raw-bit (exact) integer comparison -- tolerance would mask wraparound/rounding defects. */
    private static void assertIntegerExact(String testName, INDArray expected, INDArray actual) {
        assertNotNull(actual, testName + ": missing actual output");
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        INDArray expFlat = expected.dup().reshape(-1);
        INDArray actFlat = actual.dup().reshape(-1);
        long n = expFlat.length();
        for (long j = 0; j < n; j++) {
            long expVal = expFlat.getLong(j);
            long actVal = actFlat.getLong(j);
            if (expVal != actVal) {
                fail(String.format("%s element %d: expected=%d actual=%d (dtype=%s)",
                        testName, j, expVal, actVal, expected.dataType()));
            }
        }
    }

    private static void checkIntegerReduceExact(String testName, DataType dtype, String monoid, INDArray xValue) {
        long[] shape = xValue.shape();
        SameDiff eagerSd = SameDiff.create();
        reduceOutputVariable(eagerSd, eagerSd.placeHolder("x", dtype, shape), monoid).rename("out");
        eagerSd.setOutputs("out");

        SameDiff sd = SameDiff.create();
        reduceOutputVariable(sd, sd.placeHolder("x", dtype, shape), monoid).rename("out");
        sd.setOutputs("out");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", xValue);

        INDArray expected = runEagerSingle(eagerSd, inputs, "out");
        eagerSd.close();
        INDArray actual = runMlxPinnedSingle(testName, sd, inputs, "out");
        assertIntegerExact(testName, expected, actual);
        sd.close();
    }

    /**
     * mlxOperands inc20 Case B: an integer or BOOL reduction's accumulator (lane.compute /
     * lane.integral) must drive the shared REDUCE template's WIDEN token into the resolved
     * integer/BOOL storage type instead of the {@code MlxExprLane} struct's FLOAT32 default --
     * a same-mode integer SUM/PROD/MAX/MIN must stay exact past float32's 24-bit mantissa (and
     * float64's 53-bit mantissa for 64-bit types), and PROD must keep native's exact 32-bit
     * wraparound rather than silently promoting through a wider/float accumulator. Generalizes
     * the raw-bit mismatches OpenVinoIntegerBoolReductionParityTest's run measured
     * ("expected=1623456789 actual=1623456768 (dtype=INT)",
     * "expected=-40916091468672 actual=-40916089831424 (dtype=LONG)") onto the MLX lane, which
     * (unlike OpenVINO) really does have a native integer accumulator and must use it.
     */
    @Test
    void mlxReducesIntegerExactlyBeyondFloatPrecisionAndWraps() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        // Sum is exactly 1_623_456_789 -- unrepresentable as a float32 integer past 2^24.
        checkIntegerReduceExact("INT32 sum beyond 2^24", DataType.INT32, "sum",
                castArray(new double[]{900_000_001, 400_000_002, 300_000_003, 23_456_783}, DataType.INT32, 4));
        // Each addend is < 2^53 (exact as a double literal); their exact int64 sum exceeds 2^53,
        // where a float64 accumulator would round to a different adjacent integer.
        checkIntegerReduceExact("INT64 sum beyond 2^53", DataType.LONG, "sum",
                longArray(new long[]{4_503_599_627_370_501L, 4_503_599_627_370_500L, 1_000_000_000_000L},
                        DataType.LONG, 3));
        // A single winning element beyond 2^53 (built from an exact long literal, never a double
        // literal, since 2^53+1 itself is not representable as a double) must pass through
        // MAX untouched.
        checkIntegerReduceExact("UINT64 max beyond 2^53", DataType.UINT64, "max",
                longArray(new long[]{9_007_199_254_740_995L, 3L, 9_007_199_254_740_994L}, DataType.UINT64, 3));
        // 100000^3 = 1e15 overflows INT32 twice; native's exact 32-bit wraparound must be
        // reproduced bit for bit, not sanitized through a wider or floating accumulator.
        checkIntegerReduceExact("INT32 prod wraps like native", DataType.INT32, "prod",
                castArray(new double[]{100_000, 100_000, 100_000}, DataType.INT32, 3));

        checkIntegerReduceExact("BOOL sum resolves to the OR monoid", DataType.BOOL, "sum",
                boolArray(new boolean[]{false, false, false, false, true, false}, 6));
        checkIntegerReduceExact("BOOL prod resolves to the AND monoid", DataType.BOOL, "prod",
                boolArray(new boolean[]{true, true, true, false, true, true}, 6));
    }

    private static SameDiff doubleArithmeticGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 17);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 17);
        SDVariable z = sd.placeHolder("z", DataType.DOUBLE, 17);
        x.mul(y).add(z).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static SameDiff doubleMaxReductionGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 512);
        new Max(sd, x, false, new long[]{0}).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * ADR-0141 "admission == build": whichever lane AUTO resolves this DOUBLE segment to -- MLX
     * (native f64 on a device that has it, the exact soft binary64 of its FP64_SOFT_EXACT
     * legalization on one that does not, ADR-0184), another backend, or native eager -- must
     * compute the exact native result. It must never admit the segment to MLX and then throw, or
     * silently compute a narrowed (FLOAT32-rounded) wrong answer, at build/execute time. Runs
     * through ordinary AUTO resolution (mirrors CpuMlirParallelLoweringTest's DEFAULT AUTO
     * warmup before its MLIR pin), not an explicit MLX pin, because the defect this reproduces
     * is specifically that AUTO let MLX admit a segment it could not honor.
     */
    private static void assertDoubleSegmentHonest(String testName, Map<String, INDArray> inputs, boolean arithmetic) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        INDArray expected;
        try (SameDiff eagerSd = arithmetic ? doubleArithmeticGraph() : doubleMaxReductionGraph()) {
            expected = eagerSd.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }

        try (SameDiff sd = arithmetic ? doubleArithmeticGraph() : doubleMaxReductionGraph()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray actual;
            try {
                actual = sd.output(inputs, "out").get("out");
            } catch (RuntimeException autoFailure) {
                fail(testName + ": AUTO resolution must never throw for an admitted DOUBLE segment "
                        + "(admit-then-throw violates ADR-0141 admission == build): " + autoFailure);
                return;
            }
            assertArrayEquals(expected.shape(), actual.shape(), testName + ": AUTO output shape");
            INDArray expFlat = expected.dup().reshape(-1);
            INDArray actFlat = actual.dup().reshape(-1);
            long n = expFlat.length();
            for (long j = 0; j < n; j++) {
                double exp = expFlat.getDouble(j);
                double act = actFlat.getDouble(j);
                if (Double.doubleToLongBits(exp) != Double.doubleToLongBits(act)) {
                    fail(String.format(
                            "%s element %d: AUTO computed a wrong result (expected=%.20g actual=%.20g); "
                                    + "either MLX silently rounded this DOUBLE segment through FLOAT32 "
                                    + "or another lane did", testName, j, exp, act));
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    @Test
    void mlxHonestlyAdmitsOrDeclinesDoubleArithmetic() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        Map<String, INDArray> mulAddInputs = new LinkedHashMap<>();
        Nd4j.getRandom().setSeed(12345);
        mulAddInputs.put("x", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));
        mulAddInputs.put("y", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));
        mulAddInputs.put("z", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));
        assertDoubleSegmentHonest("DOUBLE x*y+z arithmetic", mulAddInputs, true);

        Map<String, INDArray> reduceInputs = new LinkedHashMap<>();
        Nd4j.getRandom().setSeed(54321);
        reduceInputs.put("x", Nd4j.rand(DataType.DOUBLE, 512).subi(0.5));
        assertDoubleSegmentHonest("DOUBLE max reduction", reduceInputs, false);
    }

    /**
     * On Apple Silicon (MLX's primary device is Metal, which has no f64 --
     * {@code buildMlxDeviceProfile}'s {@code fp64 = false} under {@code __APPLE__}) a DOUBLE row
     * is ADMITTED BY MLX and computed exactly: the lane's {@code FP64_SOFT_EXACT} legalization
     * (ADR-0184) holds a DOUBLE as its 64-bit IEEE pattern and runs every operation as the integer
     * sequence of the one central soft binary64 ({@code kernelspec/SoftFloat64.h}), viewing the
     * pattern as and from float64 at the region boundary. The segment is admitted, built and run
     * on the one Metal device -- it is never moved to another stream and nothing is narrowed -- so
     * its result is bit-identical to helpers-off native eager. Pins the segment to MLX explicitly
     * ({@link #runMlxPinnedSingle}), not AUTO, so {@code segmentCompiledBackend} names this lane
     * rather than whatever else AUTO might have preferred, and reads the same
     * {@code compilationAudit} JSON every other MLX audit assertion in this file already reads
     * ({@link org.nd4j.autodiff.samediff.execution.DspHandle#segmentCompilationAudit}): the
     * segment's ops are compiled in the lane, with no native supplier.
     *
     * <p>On a non-Apple host (the same {@code os.name}/{@code os.arch} platform probe
     * {@code MetalBackendSmokeTest#metalEnvironmentPlatformCheck} uses) MLX's primary device is
     * either its own CPU/no_gpu backend or its CUDA backend, both of which report real
     * {@code fp64 = true}, so the soft binary64 lowering this test runs is not the one that
     * executes there. This SKIPs with that reason instead of asserting a lowering the host never
     * runs; the soft binary64's arithmetic is held to native on every host by the catalog
     * self-check and its admission under the Metal profile by the coverage census
     * ({@link DeviceTypeLegalizationTest}), and
     * {@link #mlxHonestlyAdmitsOrDeclinesDoubleArithmetic} remains the host-independent DOUBLE
     * correctness invariant everywhere.
     */
    @Test
    void mlxDoubleOnMetalIsLegalizedAndMatchesNative() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        String os = System.getProperty("os.name", "");
        String arch = System.getProperty("os.arch", "");
        boolean appleSilicon = os.toLowerCase().contains("mac")
                && (arch.equalsIgnoreCase("aarch64") || arch.equalsIgnoreCase("arm64"));
        assumeTrue(appleSilicon,
                "not running on Apple Silicon (os=" + os + ", arch=" + arch + "); MLX's primary device "
                        + "here has native f64, so the FP64_SOFT_EXACT lowering this test runs does not execute -- "
                        + "the soft binary64 is held to native by the catalog self-check and the Metal profile's "
                        + "admission by the coverage census (DeviceTypeLegalizationTest), and "
                        + "mlxHonestlyAdmitsOrDeclinesDoubleArithmetic is the host-independent DOUBLE invariant");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        Nd4j.getRandom().setSeed(98765);
        inputs.put("x", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));
        inputs.put("y", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));
        inputs.put("z", Nd4j.rand(DataType.DOUBLE, 17).subi(0.5));

        try (SameDiff eagerSd = doubleArithmeticGraph()) {
            INDArray expected = runEagerSingle(eagerSd, inputs, "out");

            try (SameDiff sd = doubleArithmeticGraph()) {
                INDArray actual = runMlxPinnedSingle("DOUBLE-on-Metal x*y+z", sd, inputs, "out");

                DspHandle handle = sd.dsp();
                String compiled = handle.segmentCompiledBackend(0);
                assertTrue(compiled != null && compiled.contains(MLX),
                        MLX + ": DOUBLE segment 0 was not compiled by " + MLX + ", was " + compiled);

                assertArrayEquals(expected.shape(), actual.shape(), MLX + ": DOUBLE output shape");
                INDArray expFlat = expected.dup().reshape(-1);
                INDArray actFlat = actual.dup().reshape(-1);
                long n = expFlat.length();
                for (long j = 0; j < n; j++) {
                    double exp = expFlat.getDouble(j);
                    double act = actFlat.getDouble(j);
                    assertEquals(Double.doubleToLongBits(exp), Double.doubleToLongBits(act),
                            MLX + " DOUBLE element " + j + ": not bit-exact with helpers-off native "
                                    + "(expected=" + exp + " actual=" + act + ")");
                }

                String audit = handle.segmentCompilationAudit(0);
                assertTrue(audit != null && audit.contains("\"wasCompiled\":true")
                                && !audit.contains("\"isNativeHandled\":true"),
                        MLX + ": the DOUBLE segment on Apple Silicon must be compiled in the lane by the exact "
                                + "soft binary64, with no native supplier; audit=" + audit);
            }
        }
    }

    // ── shared NaN-mask predicate regression (ADR-0141) ──────

    /**
     * {@code reduceKept}'s ARGMAX/ARGMIN monoid (MlxKernelExprLane.cpp) used to build "mask the
     * reduced values to a +-infinity identity where NaN, pick, then first-non-NaN tiebreak"
     * <em>unconditionally</em> -- even for an integer dtype that can never carry NaN -- while its
     * own MAX/MIN branch a few lines above already asked the right question
     * ({@code isFloatingCompute}) and skipped the mask for an integer {@code mapped}. Masking an
     * integer array anyway requires MLX to build a float {@code +-inf}/{@code where} and run the
     * comparison in float32, which is exact for integers only up to 2^24: two genuinely distinct
     * int64 values straddling that boundary (16777216 = 2^24, exactly representable; 16777217 =
     * 2^24+1, NOT exactly representable -- rounds to the even neighbor 16777216) could silently
     * collide and flip the argmax to the wrong index. The fix routes both branches through the
     * one shared predicate ({@code kernelspec::reduceMonoidNanMaskApplies} in KernelTemplates.h)
     * and gives ARGMAX/ARGMIN a raw, un-masked {@code mx::argmax}/{@code mx::argmin} early-return
     * for any dtype that predicate says has no NaN to mask -- exact in the array's own storage
     * type, no float promotion, for every int64 value.
     *
     * <p>Mirrors {@code OpenVinoIntegerBoolReductionParityTest
     * #testArgMaxArgMinInt64AboveFloat32ExactBoundAdmittedAndCorrect}'s identical scenario (same
     * ground truth, same array), which runs unconditionally on this host since it does not depend
     * on this lane's availability. Skips (via {@link #laneAvailableOnThisHost()}) rather than
     * fails when MLX is not compiled into this binary/host, with the OpenVINO sibling test as the
     * host-independent coverage for the same bug class in that case.
     */
    @Test
    void mlxArgMaxArgMinInt64AboveFloat32ExactBoundAdmittedAndCorrect() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here -- "
                        + "UNVERIFIED-ON-HOST for the ARGMAX/ARGMIN NaN-mask regression this guards "
                        + "(see OpenVinoIntegerBoolReductionParityTest's sibling test for the "
                        + "host-independent coverage of the same int64-above-2^24 scenario)");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // row0: distinct values straddling float32's exact-integer boundary, no tie.
        // row1: an explicit tie AT the boundary value, plus a small, far-away minimum.
        inputs.put("x", castArray(new double[]{
                16777216.0, 16777217.0, 5.0, 3.0,
                16777217.0, 16777216.0, 20.0, 16777217.0
        }, DataType.INT64, 2, 4));

        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        Map<String, INDArray> expected = new LinkedHashMap<>();
        try (SameDiff eagerSd = SameDiff.create()) {
            SDVariable x = eagerSd.placeHolder("x", DataType.INT64, 2, 4);
            eagerSd.argmax("am", x, 1L);
            eagerSd.argmin("amn", x, 1L);
            eagerSd.setOutputs("am", "amn");
            Map<String, INDArray> raw = eagerSd.output(inputs, "am", "amn");
            expected.put("am", raw.get("am").dup());
            expected.put("amn", raw.get("amn").dup());
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }

        // Ground truth (identical to the OpenVINO sibling test): row0's true max is 16777217
        // (index 1), strictly greater than 16777216 (index 0) -- a float32-domain comparison that
        // rounded both to 16777216 would instead see a tie and could return index 0. row0's true
        // min is 3 (index 3). row1 ties at 16777217 across index 0 and index 3, so argmax must
        // pick the FIRST occurrence (index 0); row1's true min is 20 (index 2).
        assertEquals(1L, expected.get("am").getLong(0),
                "row0 argmax: true max is 16777217 at index 1, not a tie with 16777216 at index 0");
        assertEquals(3L, expected.get("amn").getLong(0), "row0 argmin: true min is 3 at index 3");
        assertEquals(0L, expected.get("am").getLong(1), "row1 argmax: tied at 16777217, must pick first index 0");
        assertEquals(2L, expected.get("amn").getLong(1), "row1 argmin: true min is 20 at index 2");

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.INT64, 2, 4);
            sd.argmax("am", x, 1L);
            sd.argmin("amn", x, 1L);
            sd.setOutputs("am", "amn");

            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "am", "amn");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, MLX + " argmax/argmin int64 warm-up");
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
            handle.invalidateSegmentCache(0);

            Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "am", "amn"),
                    MLX + " argmax/argmin int64 settle after override");

            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    MLX + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
            assertIntegerExact(MLX + " am", expected.get("am"), actual.get("am"));
            assertIntegerExact(MLX + " amn", expected.get("amn"), actual.get("amn"));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    /**
     * FMOD edge-case matrix on the MLX lane ({@code MlxKernelExprLane.cpp}'s kexprFmod: the sign of
     * {@code a} restored onto MLX's float remainder of {@code |a|} and {@code |b|}, which on two
     * non-negative operands is the platform's own exact fmod). Each column is where a non-exact
     * remainder first diverges from native fmod: subnormal dividend, subnormal pair, a subnormal
     * divisor under a normal dividend (a huge quotient), +0 and -0 dividends, +-inf divisors
     * (fmod(x, +-inf) = x), an infinite dividend, a zero divisor and a NaN operand (all NaN), a large
     * normal quotient, and an exact negative multiple whose result is -0. Compared to helpers-off
     * native eager bit for bit (any NaN matches any NaN). Skips where MLX is not
     * built into this binary, as every other test in this class does.
     */
    @Test
    void mlxFmodEdgeCaseMatrixMatchesNativeBitForBit() {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here -- "
                        + "UNVERIFIED-ON-HOST for the FMOD edge-case matrix");
        float sub = Float.MIN_VALUE;
        float[] x = {3f * sub, 3f * sub, 1f, 0f, -0f, 7.25f, -7.25f, Float.POSITIVE_INFINITY, 5.5f, Float.NaN,
                3.0e30f, -4f};
        float[] y = {7f, 2f * sub, 3f * sub, 3f, 3f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 4f, 0f, 1f,
                7f, 2f};
        long[] shape = {1, x.length};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(x).reshape(shape));
        inputs.put("y", Nd4j.createFromArray(y).reshape(shape));

        INDArray expected;
        try (SameDiff eagerSd = fmodGraph(shape)) {
            expected = runEagerSingle(eagerSd, inputs, "out");
        }
        try (SameDiff sd = fmodGraph(shape)) {
            INDArray actual = runMlxPinnedSingle(MLX + " fmod edge cases", sd, inputs, "out");
            String compiled = sd.dsp().segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    MLX + ": the FMOD segment was not compiled by " + MLX + ", was " + compiled);
            float[] e = expected.dup().data().asFloat();
            float[] a = actual.dup().data().asFloat();
            assertEquals(e.length, a.length, MLX + " fmod: length");
            for (int i = 0; i < e.length; i++) {
                if (Float.isNaN(e[i])) {
                    assertTrue(Float.isNaN(a[i]), MLX + " fmod column " + i + ": expected NaN, got " + a[i]);
                } else {
                    assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                            MLX + " fmod column " + i + " (x=" + x[i] + ", y=" + y[i] + "): expected " + e[i]
                                    + ", got " + a[i]);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    private static SameDiff fmodGraph(long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, shape);
        new FModOp(sd, x, y).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    // ── igamma/igammac: MlxKernelExprLane.cpp's mlxExprTable takes both on every MLX device.
    // A GPU-classified table composes them through the shared ExprOp::BOUNDED_LOOP
    // series/continued-fraction loop, built by the loop region (MlxKernelRegion.h): one
    // custom kernel with one thread per element, the loop body printed from the central
    // ExprGraph, a per-iteration early exit and the committed state of the last executed
    // iteration as the result, so the cost is the iterations an element runs and not a
    // static 2000-iteration unroll. The CPU-classified table supplies BOUNDED_LOOP and both
    // ops instead (KernelExpr.h's host-lane contract): the slot runs native igamma/igammac
    // as an MlxNativeSlotRegion inside the MLX graph. Either way the segment is compiled by
    // MLX, which is what this test pins; MlxOrderedRegionParityTest holds the GPU-class loop
    // region to the declared-bound comparison. ──

    private static SameDiff igammaGraph(boolean complementary, long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, shape);
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable out = complementary ? new Igammac(sd, a, x).outputVariable() : new Igamma(sd, a, x).outputVariable();
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * igamma(a, x) / igammac(a, x) forced onto the MLX lane, covering the series/continued-
     * fraction crossover (x == a) native's own sd_igamma/sd_igammac branch on, plus tiny/huge
     * "a", x at 0, well below/above "a", and a huge/NaN/Inf "x" -- the same edge-value intent as
     * {@code SpecialMathLaneParityTest}'s IGAMMA_A/IGAMMA_X, reused here so the MLX-forced path is
     * exercised end to end (segment compiled by MLX, not merely "some lane admitted it somewhere
     * in the JVM"). Compared to helpers-off native eager as every parity comparison is: native's
     * bits, or the bound the central catalog declares for the row on the MLX engine ({@link
     * KernelCatalogComparison#assertLaneMatchesNative}); composeIgamma/composeIgammac
     * (KernelExprMath.cpp) reproduce native's iteration cap and break. Skips where MLX is not built
     * into this binary, as every other test in this class does.
     */
    @ParameterizedTest(name = "igammac={0}")
    @ValueSource(booleans = {false, true})
    void mlxIgammaFamilyMatchesNative(boolean complementary) {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here -- "
                        + "UNVERIFIED-ON-HOST for the igamma/igammac BOUNDED_LOOP composition");

        float[] av = {1e-3f, 0.5f, 1.0f, 1.0f, 2.0f, 2.0f, 5.0f, 5.0f, 50.0f, 1e6f, 1.0f, 1.0f};
        float[] xv = {0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 2.0f, 5.0f, 50.0f, 25.0f, 1e6f, Float.POSITIVE_INFINITY, Float.NaN};
        long[] shape = {1, av.length};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("a", Nd4j.createFromArray(av).reshape(shape));
        inputs.put("x", Nd4j.createFromArray(xv).reshape(shape));

        INDArray expected;
        try (SameDiff eagerSd = igammaGraph(complementary, shape)) {
            expected = runEagerSingle(eagerSd, inputs, "out");
        }
        String name = MLX + " " + (complementary ? "igammac" : "igamma");
        try (SameDiff sd = igammaGraph(complementary, shape)) {
            INDArray actual = runMlxPinnedSingle(name, sd, inputs, "out");
            String compiled = sd.dsp().segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(MLX),
                    name + ": segment 0 was not compiled by " + MLX + ", was " + compiled);

            KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.MLX,
                    List.of(complementary ? "igammac" : "igamma"), name, expected, actual);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }
}
