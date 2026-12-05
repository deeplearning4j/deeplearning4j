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
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0141 F2: rank-1 (vector) operands and rank&gt;2 (batched) operands on the ACL, Android
 * NNAPI and MLX kernel-expr matmul lanes, with OpenVINO and the MLIR CPU JIT as composed-template
 * controls that were never part of this gap.
 *
 * <p>Every lane lowers a matmul by first canonicalizing its shapes through the single shared
 * helper {@code kernelspec::promoteMatmulVectorOperands} (MatmulContract.h/.cpp): a rank-1 left
 * or right operand is promoted to its rank-2 view (1xK or Kx1) before {@code emitContract}, and
 * the result is reshaped back afterwards. That shared helper, not a per-lane one-off, is why
 * ACL/NNAPI/MLX all admit rank-1 operands.
 *
 * <p>Batched (rank&gt;2) operands are different: ACL's {@code NEGEMM} has no batched-GEMM
 * primitive, so {@code AclKernelExprLane.cpp}'s {@code tokenContract} statement is restricted to
 * rank-2 operands and sets {@code lane.failed} rather than guess at a shape it cannot translate,
 * which the central dispatcher (RowDispatch.h) reads as a declined row before any build is
 * attempted. NNAPI's {@code ANEURALNETWORKS_BATCH_MATMUL} and MLX's
 * {@code mx::matmul} are natively batch-capable, so both admit and execute the batched case too.
 *
 * <p>Each (lane, shape) case either (a) proves the lane actually executed the segment -- not
 * merely warmed it up -- and matches helpers-off native eager within ADR-0141's CONTRACT bound
 * ({@link MatmulContractionBound}: a lane's own K-contraction may sum in another order), or (b) proves a
 * decline is truthful: {@link BackendPlanManager#setSegmentBackendOverride} must reject the
 * backend at admission (throwing, per its own contract) rather than the plan silently producing
 * wrong output or crashing later during build. A lane that is not compiled into this binary at
 * all (ACL and NNAPI are host/toolchain-gated; MLX's Linux CPU/CUDA backend is still
 * bootstrapping) is skipped via {@link #laneAvailableOnThisHost}, which probes the lane against
 * a plain contiguous rank-2 matmul -- a shape every lane admits independently of the
 * rank-1/batched gap under test -- so that skip is a genuine build/host capability gap, never a
 * stand-in for a real decline.
 */
@Tag("dsp")
class DspMatmulVectorAndBatchLaneTest {

    private static final String ACL = "ARM ACL";
    private static final String NNAPI = "Android NNAPI";
    private static final String MLX = "MLX Apple Silicon";
    private static final String OPENVINO = "OpenVINO";
    private static final String MLIR_CPU = "MLIR CPU JIT";

    enum Shape {
        RANK2_PROBE(new long[]{4, 4}, new long[]{4, 4}, new long[]{4, 4}),
        RANK1_LEFT(new long[]{16}, new long[]{16, 6}, new long[]{6}),
        RANK1_RIGHT(new long[]{8, 16}, new long[]{16}, new long[]{8}),
        BATCHED_RANK3(new long[]{3, 8, 16}, new long[]{3, 16, 6}, new long[]{3, 8, 6});

        final long[] xShape;
        final long[] yShape;
        final long[] outShape;

        Shape(long[] xShape, long[] yShape, long[] outShape) {
            this.xShape = xShape;
            this.yShape = yShape;
            this.outShape = outShape;
        }
    }

    /** Only ACL's batched-rank3 case is a genuine vendor limitation; every other combination
     *  exercised here must admit and execute. */
    private static boolean expectAdmit(String lane, Shape shape) {
        return !(ACL.equals(lane) && shape == Shape.BATCHED_RANK3);
    }

    static Stream<Arguments> aclNnapiMlxCases() {
        Shape[] shapes = {Shape.RANK1_LEFT, Shape.RANK1_RIGHT, Shape.BATCHED_RANK3};
        return Stream.of(ACL, NNAPI, MLX)
                .flatMap(lane -> Stream.of(shapes).map(shape -> Arguments.of(lane, shape)));
    }

    static Stream<Arguments> controlCases() {
        Shape[] shapes = {Shape.RANK1_LEFT, Shape.RANK1_RIGHT, Shape.BATCHED_RANK3};
        return Stream.of(OPENVINO, MLIR_CPU)
                .flatMap(lane -> Stream.of(shapes).map(shape -> Arguments.of(lane, shape)));
    }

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

    private static SameDiff graphFor(Shape shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape.xShape);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, shape.yShape);
        new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputsFor(Shape shape, long seed) {
        Nd4j.getRandom().setSeed(seed);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.FLOAT, shape.xShape).subi(0.5));
        inputs.put("y", Nd4j.rand(DataType.FLOAT, shape.yShape).subi(0.5));
        return inputs;
    }

    private static INDArray eager(Shape shape, Map<String, INDArray> inputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFor(shape)) {
            return sd.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * Whether {@code lane} is compiled into this binary at all, independent of this test's
     * rank-1/batched shapes. A plain contiguous rank-2 matmul lowers through every one
     * of these lanes regardless of rank-1/batched support, so probing it isolates a build/host
     * capability gap from a real per-shape admission decision.
     */
    private static boolean laneAvailableOnThisHost(String lane) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(Shape.RANK2_PROBE)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputsFor(Shape.RANK2_PROBE, 1), "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(lane);
            return handle.availableBackends().contains(lane);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private void runAdmitAndExecute(String lane, Shape shape) {
        Map<String, INDArray> inputs = inputsFor(shape, 777);
        INDArray expected = eager(shape, inputs);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(shape)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, lane + " " + shape + " warm-up");

            // MLIR CPU is deliberately opt-in, not an implicit production compiler tier.
            // Register it on this plan as well as in laneAvailableOnThisHost's separate probe.
            handle.setBackendPriority(lane);
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, lane);
            handle.invalidateSegmentCache(0);

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out"),
                    lane + " " + shape + " settle after override");

            assertArrayEquals(shape.outShape, actual.shape(), lane + " " + shape + ": output shape");
            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(lane),
                    lane + " " + shape + ": segment 0 was not compiled by " + lane + ", was " + compiled);
            MatmulContractionBound.assertWithin(lane + " " + shape + " vs helpers-off native", expected, actual,
                    MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), 1.0));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    private void runTruthfulDecline(String lane, Shape shape) {
        Map<String, INDArray> inputs = inputsFor(shape, 777);
        INDArray expected = eager(shape, inputs);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(shape)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = sd.output(inputs, "out").get("out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, lane + " " + shape + " warm-up");

            String naturalBackend = handle.segmentCompiledBackend(0);
            assertFalse(naturalBackend != null && naturalBackend.contains(lane),
                    lane + " " + shape + ": " + lane + " must not be able to win admission for this shape, "
                            + "compiled by " + naturalBackend);
            MatmulContractionBound.assertWithin(lane + " " + shape + ": the graceful partition away from " + lane
                            + " vs helpers-off native", expected, actual,
                    MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), 1.0));

            assertThrows(IllegalStateException.class,
                    () -> BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, lane),
                    lane + " " + shape + ": admission must decline " + lane + " up front, not only at build time");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("aclNnapiMlxCases")
    void aclNnapiMlxLowerVectorAndBatchedOperands(String lane, Shape shape) {
        assumeTrue(laneAvailableOnThisHost(lane),
                lane + " is not built into this binary/host; nothing to test here");
        if (expectAdmit(lane, shape)) {
            runAdmitAndExecute(lane, shape);
        } else {
            runTruthfulDecline(lane, shape);
        }
    }

    /** OpenVINO and the MLIR CPU JIT were never part of the rank-1/batched gap; both already
     *  admit and execute every shape below through the same shared contract. */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("controlCases")
    void controlsAlreadyLowerVectorAndBatchedOperands(String lane, Shape shape) {
        assumeTrue(laneAvailableOnThisHost(lane),
                lane + " is not built into this binary/host; nothing to test here");
        runAdmitAndExecute(lane, shape);
    }
}
