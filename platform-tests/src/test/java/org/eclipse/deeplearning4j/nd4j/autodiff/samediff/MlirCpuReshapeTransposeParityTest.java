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
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * reshape / flatten / transpose / permute routed through the MLIR CPU JIT (CpuIRBuilder) against
 * eager execution. Every element of the input is distinct (plus a NaN and a -0.0) so a wrong
 * element order, a wrong permutation or a value-changing copy shows up bit for bit.
 *
 * <p>Each case must be compiled by the MLIR CPU JIT once the backend override is set: every
 * segment reports it, and the values equal eager's exactly (the lowerings are pure copies).
 */
@Tag("dsp")
class MlirCpuReshapeTransposeParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final long[] SHAPE = {2, 3, 4};

    static final class ShapeCase {
        final String name;
        final BiFunction<SameDiff, SDVariable, SDVariable> op;

        ShapeCase(String name, BiFunction<SameDiff, SDVariable, SDVariable> op) {
            this.name = name;
            this.op = op;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<ShapeCase> cases() {
        return Stream.of(
                new ShapeCase("reshape_c_rank3_to_rank2",
                        (sd, x) -> sd.updateVariableNameAndReference(
                                new Reshape(sd, x, new long[] {6, 4}, 'c').outputVariable(), "out")),
                new ShapeCase("reshape_f_rank3_to_rank3",
                        (sd, x) -> sd.updateVariableNameAndReference(
                                new Reshape(sd, x, new long[] {4, 3, 2}, 'f').outputVariable(), "out")),
                new ShapeCase("flatten_c", (sd, x) -> sd.flatten("out", new SDVariable[] {x}, "c")),
                new ShapeCase("flatten_f", (sd, x) -> sd.flatten("out", new SDVariable[] {x}, "f")),
                new ShapeCase("transpose_rank3_no_permutation", (sd, x) -> sd.transpose("out", x)),
                new ShapeCase("permute_explicit", (sd, x) -> sd.permute("out", x, 1, 2, 0)));
    }

    private static SameDiff graph(ShapeCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, SHAPE);
        // Multiplying by one keeps NaN and -0.0; the shape op reads a segment-produced array.
        c.op.apply(sd, a.mul("pa", 1.0));
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputs() {
        float[] values = new float[24];
        for (int i = 0; i < values.length; i++) values[i] = i + 0.25f * (i % 3) - 7.0f;
        values[5] = Float.NaN;
        values[17] = -0.0f;
        return Map.of("a", Nd4j.createFromArray(values).reshape(SHAPE));
    }

    private static INDArray eager(ShapeCase c, Map<String, INDArray> in) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graph(c)) {
            return sd.output(in, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertMatchesEager(ShapeCase c, INDArray expected, INDArray actual, String when) {
        assertArrayEquals(expected.shape(), actual.shape(), c.name + ": shape " + when);
        assertEquals(expected.dataType(), actual.dataType(), c.name + ": dtype " + when);
        // Logical C-order element sequence, bitwise (NaN as NaN, -0.0 distinct from +0.0).
        assertArrayEquals(expected.dup('c').data().asFloat(), actual.dup('c').data().asFloat(),
                c.name + ": values " + when);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void compiledShapeOpMatchesEager(ShapeCase c) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> in = inputs();
            INDArray expected = eager(c, in);
            // Pin every op of this graph to MLIR CPU JIT via the ADR-0167 routing policy so
            // all layout-keyed native plans created as input layout changes (C -> F -> stepped)
            // inherit the MLIR CPU JIT pin instead of falling through the singleton floor to OpenVINO.
            try (LaneUnderTest.LanePin pin = LaneUnderTest.CPU_MLIR.pinBeforeFirstCompile(sd, c.name)) {
                INDArray warm = sd.output(in, "out").get("out").dup();
                assertMatchesEager(c, expected, warm, "after MLIR warmup");

                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, "warm-up under MLIR pin");
                DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

                // Absorb the compiling warmup call so every iteration below is a genuine compiled run.
                DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(in, "out").get("out"),
                        c.name + " settle under MLIR pin");

                // All three arrays have the same extents and values but different
                // physical layouts. Revisit each layout without invalidating the
                // segment cache, so shape-only cache reuse cannot pass this test.
                try (INDArray fortran = in.get("a").dup('f');
                     INDArray backing = Nd4j.zeros(DataType.FLOAT, 2, 3, 4, 2);
                     INDArray stepped = backing.tensorAlongDimension(1, 0, 1, 2)) {
                    stepped.assign(in.get("a"));
                    INDArray[] layouts = {in.get("a"), fortran, stepped};
                    List<String> backends = new ArrayList<>();
                    for (int iteration = 0; iteration < 9; iteration++) {
                        Map<String, INDArray> live = Map.of("a", layouts[iteration % layouts.length]);
                        INDArray actual = sd.output(live, "out").get("out");
                        backends.clear();
                        for (int i = 0; i < handle.numSegments(); i++) backends.add(i + "=" + handle.segmentCompiledBackend(i));
                        assertMatchesEager(c, expected, actual, "at iteration " + iteration + ", segments " + backends);
                        for (int i = 0; i < handle.numSegments(); i++) {
                            String compiled = handle.segmentCompiledBackend(i);
                            assertTrue(compiled != null && compiled.contains(MLIR_CPU),
                                    c.name + ": segment " + i + " was not compiled by " + MLIR_CPU
                                            + " at iteration " + iteration + ", segments " + backends);
                        }
                    }
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    // Two placeholders feeding one segment: out = reshape(a * 1 + b).
    private static SameDiff aliasGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, SHAPE);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, SHAPE);
        SDVariable sum = a.mul("pa", 1.0).add("sum", b);
        sd.updateVariableNameAndReference(new Reshape(sd, sum, new long[] {6, 4}, 'c').outputVariable(), "out");
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray eagerAlias(Map<String, INDArray> in) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = aliasGraph()) {
            return sd.output(in, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * The compiled kernel is specialised to its argument binding: layouts plus which arguments share
     * storage and at what byte distance. The three bindings below have identical layouts (all are
     * [2,3,4] row slices of a [rows,3,4] backing array) and differ only in storage relation - the
     * same array twice, two overlapping slices 12 elements apart, two disjoint slices. Cycling
     * through them without invalidating the cache must keep every result equal to eager.
     */
    @Test
    void compiledKernelFollowsArgumentAliasing() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        float[] values = new float[48];
        for (int i = 0; i < values.length; i++) values[i] = i * 0.5f - 11.0f;
        values[7] = Float.NaN;
        values[30] = -0.0f;
        try (SameDiff sd = aliasGraph();
             INDArray overlapBacking = Nd4j.createFromArray(Arrays.copyOf(values, 36)).reshape(3, 3, 4);
             INDArray disjointBacking = Nd4j.createFromArray(values).reshape(4, 3, 4)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray low = overlapBacking.get(NDArrayIndex.interval(0, 2), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray high = overlapBacking.get(NDArrayIndex.interval(1, 3), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray first = disjointBacking.get(NDArrayIndex.interval(0, 2), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray second = disjointBacking.get(NDArrayIndex.interval(2, 4), NDArrayIndex.all(), NDArrayIndex.all());
            List<String> names = List.of("same array", "overlapping slices", "disjoint slices");
            List<Map<String, INDArray>> bindings = List.of(
                    Map.of("a", low, "b", low),
                    Map.of("a", low, "b", high),
                    Map.of("a", first, "b", second));
            List<INDArray> expected = new ArrayList<>();
            for (Map<String, INDArray> binding : bindings) expected.add(eagerAlias(binding));

            ShapeCase label = new ShapeCase("aliasing", null);
            assertMatchesEager(label, expected.get(2), sd.output(bindings.get(2), "out").get("out").dup(),
                    "before backend override");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Absorb that call here so
            // every iteration below (including iteration 0) is a genuine post-override run.
            DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(bindings.get(0), "out").get("out"), "aliasing settle after MLIR override");

            List<String> backends = new ArrayList<>();
            for (int iteration = 0; iteration < 9; iteration++) {
                int which = iteration % bindings.size();
                INDArray actual = sd.output(bindings.get(which), "out").get("out");
                backends.clear();
                for (int i = 0; i < handle.numSegments(); i++) backends.add(i + "=" + handle.segmentCompiledBackend(i));
                String when = names.get(which) + " at iteration " + iteration + ", segments " + backends;
                assertMatchesEager(label, expected.get(which), actual, when);
                for (int i = 0; i < handle.numSegments(); i++) {
                    String compiled = handle.segmentCompiledBackend(i);
                    assertTrue(compiled != null && compiled.contains(MLIR_CPU),
                            "segment " + i + " was not compiled by " + MLIR_CPU + " for " + when);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
