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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ADR-0141 regression gate for {@code kernelspec::StageSchedule}'s grid-stride
 * migration (libnd4j/include/graph/kernelspec/StageSchedule.h). Before this header,
 * Vulkan's {@code VulkanRowSchedule.h} grid-strided a RowDispatch stage whose row
 * count exceeded the device's portable launch grid, while Triton's
 * {@code TritonExprLane::beginKernel} (TritonKernelExprLane.cpp) instead REJECTED
 * the stage outright once its program count exceeded {@code INT32_MAX}. Both lanes
 * now compute their launch geometry from the one shared
 * {@code kernelspec::stageSchedule}; Triton's {@code beginKernel} opens a
 * program-uniform {@code scf.for} grid-stride loop over row groups exactly like
 * Vulkan's {@code VulkanSimtLane} does (VulkanOpLowerings.cpp's
 * {@code ctx_.schedule.gridStrides()}) instead of declining the stage.
 *
 * <p>{@code sum(x, axis=1)} on a {@code [ROWS, LANES_PER_ROW]} input is an ORDERED
 * ROW stage (lanes &gt; 0: one workgroup/program folds each row over
 * {@code LANES_PER_ROW} cooperating invocations) whose row-group count is exactly
 * {@code ROWS} (kernelspec::orderedRowSchedule's {@code rowsPerGroup == 1}). With
 * {@code ROWS} set past Vulkan's portable ceiling
 * ({@code kVulkanPortableMaxGroupCount}, VulkanRowSchedule.h = 65535), Vulkan's
 * {@code gridX} clamps to 65535 and {@code rowGroups (ROWS) &gt; gridX}, so this
 * exercises Vulkan's existing grid-stride loop for real. Triton's own portable
 * ceiling is {@code INT32_MAX}, so the identical shape does NOT itself force
 * Triton's new grid-stride branch — that is deliberate: running the same shape on
 * both lanes proves the shared {@code StageSchedule} refactor left Triton's
 * ordinary (non-striding) path correct while Vulkan's grid-stride path is
 * independently exercised, both checked against a native (DSP-disabled) reference.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=StageScheduleGridStrideParityTest \
 *       -Dbackend.artifactId=nd4j-vulkan \
 *       2&gt;&amp;1 | tee /tmp/stageschedule-gridstride-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("StageSchedule grid-stride row-dispatch parity (rows > the portable launch grid)")
public class StageScheduleGridStrideParityTest {

    // 70003 sits just past Vulkan's kVulkanPortableMaxGroupCount (65535,
    // VulkanRowSchedule.h) so kernelspec::orderedRowSchedule's rowGroups (== ROWS for
    // a lanes > 0 ordered-row stage) exceeds Vulkan's gridX, forcing its existing
    // workgroup-uniform scf.for grid-stride loop. Triton's own ceiling is
    // INT32_MAX, so this row count does not force Triton's analogous branch --
    // see the class javadoc.
    private static final long ROWS = 70_003;
    private static final long LANES_PER_ROW = 8;

    @BeforeEach
    void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    /** Deterministic per-seed data so a failure reproduces exactly across reruns. */
    private static double[] deterministicData(long seed) {
        Random random = new Random(seed);
        double[] data = new double[(int) (ROWS * LANES_PER_ROW)];
        for (int i = 0; i < data.length; i++) {
            data[i] = (random.nextDouble() - 0.5) * 4.0;
        }
        return data;
    }

    private static double[] reduceSumAxis1Reference(double[] flatRowMajor) {
        double[] out = new double[(int) ROWS];
        for (int r = 0; r < ROWS; r++) {
            double acc = 0.0;
            for (int k = 0; k < LANES_PER_ROW; k++) {
                acc += flatRowMajor[r * (int) LANES_PER_ROW + k];
            }
            out[r] = acc;
        }
        return out;
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = LaneUnderTest.class, names = {"VULKAN", "TRITON"})
    @DisplayName("sum(x, axis=1), x=[ROWS,LANES_PER_ROW], ROWS past Vulkan's portable grid")
    void rowDispatchStageExceedingPortableGridMatchesNative(LaneUnderTest lane) {
        lane.requireRunnable();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Environment env = Nd4j.getEnvironment();
        final boolean previousHelpers = env.helpersAllowed();
        final Runnable restoreLaneEnvironment = lane.applyEnvironment();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.JIT | DspDiagnostics.GRAPH_REPLAY);
             SameDiff candidate = SameDiff.create()) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));

            final double[] flat = deterministicData(ROWS * LANES_PER_ROW + lane.ordinal());
            final double[] expected = reduceSumAxis1Reference(flat);

            SDVariable x = candidate.placeHolder("x", DataType.FLOAT, ROWS, LANES_PER_ROW);
            x.sum("out", false, 1);
            candidate.setOutputs("out");
            candidate.setGraphExecutionMode(lane.mode);
            candidate.setDspAutoCompileEnabled(true);
            candidate.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            String context = lane + ": sum axis=1 rows=" + ROWS;
            try (INDArray input = Nd4j.create(flat, new long[]{ROWS, LANES_PER_ROW}).castTo(DataType.FLOAT)) {
                placeholders.put("x", input);
                try (INDArray actual = lane.executeInLane(candidate,
                        () -> candidate.output(placeholders, "out").get("out").dup(), context)) {
                    assertEquals(DataType.FLOAT, actual.dataType(), lane + ": output dtype");
                    assertEquals(ROWS, actual.length(), lane + ": output length");
                    final double[] actualData = actual.dup().data().asDouble();
                    for (int r = 0; r < ROWS; r++) {
                        final double allowed = 1e-2 + 1e-3 * Math.abs(expected[r]);
                        final double diff = Math.abs(expected[r] - actualData[r]);
                        if (diff > allowed) {
                            fail(lane + ": row " + r + " expected=" + expected[r] + " actual=" + actualData[r]
                                    + " difference=" + diff + " allowed=" + allowed);
                        }
                    }
                }
            }
            lane.assertEmittedInLane(candidate.dsp(), candidate.getVariableOutputOp("out").opName(),
                    DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            env.allowHelpers(previousHelpers);
            restoreLaneEnvironment.run();
        }
    }
}
