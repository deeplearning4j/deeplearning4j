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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** vkMoments: no eager-emitter oracle; independent exact bits, both outputs and cache/replay. */
@Tag("dsp")
class MomentsMultiOutputEmitterTest {
    enum Shape {
        BLOCK(4, 64, false, true), GRID_FULL(1, 131072, true, true),
        GRID_SINGLE_ROW(1, 131072, false, true),
        GRID_RAGGED(1, 131073, true, false), BLOCK_RAGGED(2, 8193, false, false);
        final long rows, cols;
        final boolean full, alternating;
        Shape(long rows, long cols, boolean full, boolean alternating) {
            this.rows = rows; this.cols = cols; this.full = full; this.alternating = alternating;
        }
    }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
                DataType.BFLOAT16, DataType.INT32, DataType.INT64}) {
            for (Shape shape : Shape.values()) {
                for (boolean tensorAxes : new boolean[]{false, true}) {
                    for (boolean keep : new boolean[]{false, true}) {
                        cases.add(Arguments.of(dtype, shape, tensorAxes, keep));
                    }
                }
            }
        }
        return cases.build();
    }

    private static SameDiff graph(DataType dtype, Shape shape, boolean tensorAxes, boolean keep) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape.rows, shape.cols);
        long[] axes = shape.full ? new long[0] : new long[]{-1};
        if (tensorAxes) {
            sd.math().moments(new String[]{"mean", "variance"}, x,
                    sd.constant("axes", Nd4j.createFromArray(axes)), keep);
        } else {
            sd.math().moments(new String[]{"mean", "variance"}, x, axes, keep);
        }
        sd.setOutputs("mean", "variance");
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static INDArray input(DataType dtype, Shape shape, int scale) {
        double[] values = new double[Math.toIntExact(shape.rows * shape.cols)];
        for (int i = 0; i < values.length; ++i) {
            values[i] = scale * (shape.alternating ? ((i & 1) == 0 ? 2.0 : 4.0) : 4.0);
        }
        try (INDArray raw = Nd4j.createFromArray(values)) {
            // dup owns the result even when castTo(DOUBLE) returns raw itself.
            if (dtype == DataType.DOUBLE) return raw.reshape('c', shape.rows, shape.cols).dup('c');
            try (INDArray typed = raw.castTo(dtype)) {
                return typed.reshape('c', shape.rows, shape.cols).dup('c');
            }
        }
    }

    private static void assertBits(DataType dtype, long[] shape, double value, INDArray actual, String context) {
        assertNotNull(actual, context);
        assertEquals(dtype, actual.dataType(), context);
        assertArrayEquals(shape, actual.shape(), context);
        try (INDArray expected = Nd4j.create(dtype, shape).assign(value); INDArray copy = actual.dup('c')) {
            assertArrayEquals(expected.data().asBytes(), copy.data().asBytes(), context);
        }
    }

    private static void assertVulkanMoments(DspHandle handle, String context) {
        DspPlanCompilation.requireCompiled(handle, context);
        boolean moments = false;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), context + " segment=" + s);
            String backend = handle.segmentCompiledBackend(s);
            String audit = handle.segmentCompilationAudit(s);
            if (backend != null && backend.contains("Vulkan") && audit != null
                    && audit.contains("\"opName\":\"moments\",\"wasCompiled\":true")) moments = true;
        }
        assertTrue(moments, context + ": neither native execution nor a compiled neighboring op proves moments EMIT");
    }

    @ParameterizedTest(name = "{0} {1} tensorAxes={2} keep={3}")
    @MethodSource("cases")
    void bothMembersOwnTheirScheduleAndReplayState(DataType dtype, Shape shape, boolean tensorAxes, boolean keep) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "this emitter/scheduler regression requires nd4j-vulkan");
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        String context = dtype + " " + shape + " tensorAxes=" + tensorAxes + " keep=" + keep;
        DataType outType = dtype.isFPType() ? dtype : Nd4j.defaultFloatingPointType();
        long[] outShape = shape.full ? (keep ? new long[]{1, 1} : new long[0])
                : (keep ? new long[]{shape.rows, 1} : new long[]{shape.rows});
        try {
            // The second graph has the same module identity, exercising cache reuse with fresh bindings.
            for (int generation = 0; generation < 2; ++generation) {
                try (INDArray first = input(dtype, shape, 1);
                     INDArray second = input(dtype, shape, 2);
                     INDArray third = input(dtype, shape, 4);
                     SameDiff sd = graph(dtype, shape, tensorAxes, keep)) {
                    INDArray[] inputs = {first, second, third};
                    for (int replay = 0; replay < 3; ++replay) {
                        int scale = 1 << replay;
                        // Fresh allocation AND changed data; retain inputs until the plan is closed.
                        Map<String, INDArray> feeds = Map.of("x", inputs[replay]);
                        sd.output(feeds, "mean", "variance");
                        DspHandle handle = sd.dsp();
                        Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                                () -> sd.output(feeds, "mean", "variance"), context);
                        // Alternating powers-of-two samples: every native GPU thread sees a constant;
                        // the shared native tree merges equal-count 2s and 4s exactly (mean=3,var=1).
                        // Ragged cases use constant samples, independently giving mean=4,var=0.
                        double mean = scale * (shape.alternating ? 3.0 : 4.0);
                        double variance = shape.alternating ? (double) scale * scale : 0.0;
                        String phase = context + " generation=" + generation + " replay=" + replay;
                        assertBits(outType, outShape, mean, actual.get("mean"), phase + " mean");
                        assertBits(outType, outShape, variance, actual.get("variance"), phase + " variance");
                        assertVulkanMoments(handle, phase);
                    }
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }
}
