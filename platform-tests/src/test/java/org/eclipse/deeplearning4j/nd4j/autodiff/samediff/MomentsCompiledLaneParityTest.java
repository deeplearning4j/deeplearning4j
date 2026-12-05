/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0.
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
 * OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.Moments;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Both member programs must write and replay; a native-only moments slot is not a pass. */
class MomentsCompiledLaneParityTest {
    enum Axes { IARGS, INPUT, NEGATIVE_IARGS, NEGATIVE_INPUT, FULL_IARGS, FULL_INPUT, BOTH_INPUT_AND_IARGS }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
                DataType.BFLOAT16, DataType.INT32, DataType.INT64}) {
            for (Axes axes : Axes.values()) {
                for (boolean keep : new boolean[]{false, true}) {
                    cases.add(Arguments.of(dtype, axes, keep, 4L, 33L));
                }
            }
        }
        // Scalar GRID, a partial-axis row longer than one workgroup, and empty storage.
        cases.add(Arguments.of(DataType.FLOAT, Axes.FULL_IARGS, false, 1L, 131073L));
        cases.add(Arguments.of(DataType.INT64, Axes.FULL_INPUT, true, 1L, 131073L));
        cases.add(Arguments.of(DataType.FLOAT, Axes.INPUT, true, 2L, 8193L));
        cases.add(Arguments.of(DataType.FLOAT, Axes.IARGS, false, 0L, 8L));
        cases.add(Arguments.of(DataType.FLOAT, Axes.INPUT, true, 4L, 0L));
        cases.add(Arguments.of(DataType.FLOAT, Axes.FULL_INPUT, false, 1L, 0L));
        cases.add(Arguments.of(DataType.INT64, Axes.NEGATIVE_IARGS, true, 4L, 1L));
        cases.add(Arguments.of(DataType.FLOAT, Axes.INPUT, true, 1L, 131073L));
        return cases.build();
    }

    private static SameDiff graph(DataType dtype, Axes mode, boolean keep, long rows, long cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, rows, cols);
        boolean full = mode == Axes.FULL_IARGS || mode == Axes.FULL_INPUT;
        boolean negative = mode == Axes.NEGATIVE_IARGS || mode == Axes.NEGATIVE_INPUT;
        long[] axes = full ? new long[0] : new long[]{negative ? -1 : 1};
        String[] names = {"mean", "variance"};
        if (mode == Axes.INPUT || mode == Axes.NEGATIVE_INPUT || mode == Axes.FULL_INPUT
                || mode == Axes.BOTH_INPUT_AND_IARGS) {
            SDVariable axesVar = sd.constant("axes", Nd4j.createFromArray(axes));
            if (mode == Axes.BOTH_INPUT_AND_IARGS) {
                Moments op = new Moments(sd, x, axesVar, keep);
                op.addIArgument(0); // Tensor axis 1 wins in shape inference AND execution.
                SDVariable[] result = op.outputVariables();
                result[0].rename(names[0]);
                result[1].rename(names[1]);
            } else {
                sd.math().moments(names, x, axesVar, keep);
            }
        } else {
            sd.math().moments(names, x, axes, keep);
        }
        sd.setOutputs(names);
        return sd;
    }

    private static void equalBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertArrayEquals(expected.shape(), actual.shape(), context);
        if (expected.isEmpty()) {
            assertTrue(actual.isEmpty(), context);
            return; // Empty arrays have no buffer bytes, not even a zero-byte backing pointer.
        }
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            assertArrayEquals(e.data().asBytes(), a.data().asBytes(), context);
        }
    }

    @ParameterizedTest(name = "{0} {1} keep={2} shape={3}x{4}")
    @MethodSource("cases")
    void momentsBothOutputs(DataType dtype, Axes mode, boolean keep, long rows, long cols) {
        Environment env = Nd4j.getEnvironment();
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean oldHelpers = env.helpersAllowed();
        boolean vulkan = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        String lane = "MLIR CPU JIT";
        String context = dtype + " " + mode + " keep=" + keep + " " + rows + "x" + cols;
        INDArray expectedMean = null;
        INDArray expectedVariance = null;
        try (INDArray x = Nd4j.create(dtype, rows, cols)) {
            for (long i = 0; i < x.length(); ++i) {
                x.putScalar(i, dtype.isFPType() ? 10.0 + ((i * 7) % 11) * 0.0625 : 10 + i % 23);
            }
            Map<String, INDArray> feeds = Map.of("x", x);
            InferenceSession.setDynamicShapePlanEnabled(false);
            env.allowHelpers(false);
            try (SameDiff eager = graph(dtype, mode, keep, rows, cols)) {
                Map<String, INDArray> out = eager.output(feeds, "mean", "variance");
                expectedMean = out.get("mean").dup();
                expectedVariance = out.get("variance").dup();
            }
            DataType outType = dtype.isFPType() ? dtype : Nd4j.defaultFloatingPointType();
            assertEquals(outType, expectedMean.dataType(), context);
            assertEquals(outType, expectedVariance.dataType(), context);
            // This assertion is independent of the eager oracle: dropping iArg -1 would otherwise
            // make eager and compiled consistently wrong (full reduction instead of last axis).
            if (mode == Axes.NEGATIVE_IARGS || mode == Axes.NEGATIVE_INPUT || mode == Axes.BOTH_INPUT_AND_IARGS) {
                assertArrayEquals(keep ? new long[]{rows, 1} : new long[]{rows}, expectedMean.shape(), context);
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graph(dtype, mode, keep, rows, cols)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(feeds, "mean", "variance");
                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, context);
                if (!vulkan) {
                    DspPlanCompilation.requireSegmentBackend(handle, lane);
                    for (int s = 0; s < handle.numSegments(); ++s) {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, lane);
                        handle.invalidateSegmentCache(s);
                    }
                }
                for (int replay = 0; replay < 3; ++replay) {
                    Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(feeds, "mean", "variance"), context);
                    equalBits(expectedMean, out.get("mean"), context + " mean replay=" + replay);
                    equalBits(expectedVariance, out.get("variance"), context + " variance replay=" + replay);
                }
                if (!expectedMean.isEmpty()) {
                    boolean found = false;
                    for (int s = 0; s < handle.numSegments(); ++s) {
                        String audit = handle.segmentCompilationAudit(s);
                        String compiledBackend = handle.segmentCompiledBackend(s);
                        if (compiledBackend != null && compiledBackend.contains(vulkan ? "Vulkan" : lane)
                                && audit != null && audit.contains("\"opName\":\"moments\",\"wasCompiled\":true")) {
                            found = true;
                        }
                    }
                    assertTrue(found, "moments never compiled: " + context);
                }
            }
        } finally {
            if (expectedMean != null) expectedMean.close();
            if (expectedVariance != null) expectedVariance.close();
            env.allowHelpers(oldHelpers);
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }
}
