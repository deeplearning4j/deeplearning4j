/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * MLIR CPU JIT concat and tile against eager execution of the same graph. Both are indexed
 * by logical coordinate, so concat on a
 * non-leading axis (axis 1 and axis 2 of rank-3 inputs, negative axis, three inputs) and tile
 * with repeats on non-leading axes must interleave exactly as eager does -- a flat
 * append / flat repeat of the buffers would produce the right length with the wrong layout.
 *
 * <p>Each data-movement op is fed by exact element-wise producers in the same segment, and the
 * results are compared bit for bit: concat and tile are pure copies.
 */
@Tag("dsp")
class MlirCpuConcatTileParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final int ITERATIONS = 3;

    static final class DataMovementCase {
        final String name;
        final long[][] inputShapes;
        final long[] expectedShape;
        final BiFunction<SameDiff, SDVariable[], SDVariable> op;

        DataMovementCase(String name, long[][] inputShapes, long[] expectedShape,
                         BiFunction<SameDiff, SDVariable[], SDVariable> op) {
            this.name = name;
            this.inputShapes = inputShapes;
            this.expectedShape = expectedShape;
            this.op = op;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<DataMovementCase> cases() {
        return Stream.of(
                new DataMovementCase("concat_axis1_rank3",
                        new long[][]{{2, 3, 4}, {2, 5, 4}}, new long[]{2, 8, 4},
                        (sd, in) -> sd.concat("out", 1, in)),
                new DataMovementCase("concat_axis2_rank3",
                        new long[][]{{2, 3, 4}, {2, 3, 6}}, new long[]{2, 3, 10},
                        (sd, in) -> sd.concat("out", 2, in)),
                new DataMovementCase("concat_negative_axis_three_inputs",
                        new long[][]{{2, 3, 4}, {2, 3, 1}, {2, 3, 2}}, new long[]{2, 3, 7},
                        (sd, in) -> sd.concat("out", -1, in)),
                new DataMovementCase("concat_axis0_rank3",
                        new long[][]{{1, 3, 4}, {2, 3, 4}}, new long[]{3, 3, 4},
                        (sd, in) -> sd.concat("out", 0, in)),
                new DataMovementCase("tile_repeats_1_2_3",
                        new long[][]{{2, 3, 4}}, new long[]{2, 6, 12},
                        (sd, in) -> sd.tile("out", in[0], 1, 2, 3)),
                new DataMovementCase("tile_repeats_2_1_2",
                        new long[][]{{2, 3, 4}}, new long[]{4, 3, 8},
                        (sd, in) -> sd.tile("out", in[0], 2, 1, 2)),
                new DataMovementCase("tile_repeats_1_1_3",
                        new long[][]{{2, 3, 4}}, new long[]{2, 3, 12},
                        (sd, in) -> sd.tile("out", in[0], 1, 1, 3)));
    }

    private static String inputName(int i) {
        return "in" + i;
    }

    private static SameDiff graph(DataMovementCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable[] produced = new SDVariable[c.inputShapes.length];
        for (int i = 0; i < c.inputShapes.length; i++) {
            SDVariable x = sd.placeHolder(inputName(i), DataType.FLOAT, c.inputShapes[i]);
            // Exact element-wise producers fused into the data-movement op's segment.
            produced[i] = x.mul("scaled" + i, 1.5 + i).add("shifted" + i, 0.25 * (i + 1));
        }
        c.op.apply(sd, produced);
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputs(DataMovementCase c, int iteration) {
        Map<String, INDArray> placeholders = new HashMap<>();
        for (int i = 0; i < c.inputShapes.length; i++) {
            long[] shape = c.inputShapes[i];
            int n = (int) Arrays.stream(shape).reduce(1L, (a, b) -> a * b);
            float[] values = new float[n];
            for (int k = 0; k < n; k++) {
                // Every element distinct within and across inputs, so any misplaced copy shows.
                values[k] = 100.0f * (i + 1) + k + 0.125f * iteration;
            }
            placeholders.put(inputName(i), Nd4j.createFromArray(values).reshape(shape));
        }
        return placeholders;
    }

    private static INDArray eager(DataMovementCase c, Map<String, INDArray> in) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graph(c)) {
            return sd.output(in, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertMatchesEager(DataMovementCase c, INDArray expected, INDArray actual, String when) {
        assertArrayEquals(c.expectedShape, expected.shape(), c.name + ": eager shape " + when);
        assertArrayEquals(expected.shape(), actual.shape(), c.name + ": compiled shape " + when);
        assertEquals(DataType.FLOAT, actual.dataType(), c.name + ": compiled dtype " + when);
        // Pure copies of exact element-wise results: bitwise equality.
        assertArrayEquals(expected.dup('c').data().asFloat(), actual.dup('c').data().asFloat(),
                c.name + ": values " + when);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void compiledDataMovementMatchesEager(DataMovementCase c) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> first = inputs(c, 0);
            INDArray warm = sd.output(first, "out").get("out").dup();
            assertMatchesEager(c, eager(c, first), warm, "before backend override");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c.name + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            // Route every segment through the MLIR CPU JIT and rebuild it.
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Absorb that call here so
            // every iteration below (including iteration 0) is a genuine post-override run.
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(first, "out").get("out"),
                    c.name + " settle after MLIR override");

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                Map<String, INDArray> in = inputs(c, iteration);
                INDArray actual = sd.output(in, "out").get("out");
                assertMatchesEager(c, eager(c, in), actual, "at iteration " + iteration);
            }

            // Same-rank concat (axis from iArg 0) and tile (repeats from iArgs) over FLOAT32 dense
            // operands are admitted for the CPU MLIR lane, so the segment must be compiled by it
            // rather than declined to a fallback.
            boolean compiledByMlir = false;
            List<String> backends = new ArrayList<>();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.add(i + "=" + backend);
                if (backend != null && backend.contains(MLIR_CPU)) compiledByMlir = true;
            }
            assertTrue(compiledByMlir, c.name + ": the data-movement segment must be compiled by " + MLIR_CPU
                    + ", not executed by a fallback. Segments: " + backends);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
