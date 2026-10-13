/*
 *  ******************************************************************************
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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.SlotState;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.BroadcastDynamicShape;
import org.nd4j.linalg.api.ops.impl.shape.ReductionShape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Frozen constant invariant tests — verifies the single-pass slot classification
 * and buffer safety guarantees:
 *
 * <ol>
 *   <li><b>Frozen buffer validity</b> — every frozen slot must have a non-null,
 *       non-closed DataBuffer at freeze time and at every subsequent execution.
 *       The native code throws FROZEN_BUFFER_INVALID / FREEZE_NULL_OUTPUT if
 *       violated.</li>
 *   <li><b>Variable-input propagation</b> — ops that read from variable inputs
 *       (placeholders, recurrent state) must NOT be frozen, regardless of whether
 *       their warmup outputs happened to match.</li>
 *   <li><b>Data-dependent op stability</b> — data-dependent ops with ALL frozen
 *       constant inputs ARE correctly frozen (dependsOnExternal handles this).
 *       Data-dependent ops with variable inputs are NOT frozen.</li>
 *   <li><b>Output determinism</b> — frozen slots produce identical output across
 *       multiple executions. Non-frozen slots produce correct (not stale) output
 *       when inputs change.</li>
 * </ol>
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests && mvn test \
 *       -Dtest=DspFrozenConstantInvariantTest \
 *       2>&1 | tee /tmp/frozen-invariant.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@Tag(TagNames.FULL_CI)
@DisplayName("DSP frozen constant invariant tests")
public class DspFrozenConstantInvariantTest {

    private SameDiff sd;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        if (sd != null) {
            try { sd.close(); } catch (Throwable t) { /* ignore */ }
            sd = null;
        }
    }

    // ── Test 1: Constant-only graph freezes everything ──────────────────────

    @ParameterizedTest(name = "constantOnlyGraph_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testConstantOnlyGraphFreezesAll(GraphExecutionMode mode) {
        // Graph: constant W * constant B = output (all inputs are weights/constants)
        // Every op should be frozen after warmup.
        sd = SameDiff.create();
        SDVariable w = sd.constant("W", Nd4j.randn(DataType.FLOAT, 4, 4));
        SDVariable b = sd.constant("B", Nd4j.randn(DataType.FLOAT, 1, 4));
        SDVariable out = sd.math().add("output", sd.mmul("mm", w, w), b);

        sd.setGraphExecutionMode(mode);

        // Warmup: 3 executions to get past freeze detection
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray result1 = null, result2 = null, result3 = null;
        for (int i = 0; i < 3; i++) {
            Map<String, INDArray> results = sd.output(inputs, "output");
            if (i == 0) result1 = results.get("output").dup();
            if (i == 1) result2 = results.get("output").dup();
            if (i == 2) result3 = results.get("output").dup();
        }

        // All executions must produce identical output (constant graph)
        assertNotNull(result1);
        assertNotNull(result2);
        assertNotNull(result3);
        assertEquals(result1, result2, "Constant graph: exec 1 != exec 2");
        assertEquals(result2, result3, "Constant graph: exec 2 != exec 3");
    }

    // ── Test 2: Variable inputs prevent freezing ────────────────────────────

    @ParameterizedTest(name = "variableInputNotFrozen_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testVariableInputPreventsFreezing(GraphExecutionMode mode) {
        // Graph: placeholder X * constant W = output
        // The matmul depends on X (variable), so it must NOT be frozen.
        // Changing X must produce different output.
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("X", DataType.FLOAT, -1, 4);
        SDVariable w = sd.constant("W", Nd4j.eye(4).castTo(DataType.FLOAT));
        SDVariable out = sd.mmul("output", x, w);

        sd.setGraphExecutionMode(mode);

        // Execute with input A
        INDArray inputA = Nd4j.ones(DataType.FLOAT, 2, 4);
        Map<String, INDArray> mapA = new LinkedHashMap<>();
        mapA.put("X", inputA);

        // Warmup
        for (int i = 0; i < 3; i++) sd.output(mapA, "output");
        INDArray resultA = sd.output(mapA, "output").get("output").dup();

        // Execute with input B (different values)
        INDArray inputB = Nd4j.ones(DataType.FLOAT, 2, 4).mul(5.0);
        Map<String, INDArray> mapB = new LinkedHashMap<>();
        mapB.put("X", inputB);
        INDArray resultB = sd.output(mapB, "output").get("output").dup();

        // Results MUST differ — if they're equal, the matmul was incorrectly frozen
        assertNotEquals(resultA, resultB,
            "Variable-input op produced same output for different inputs — " +
            "it was incorrectly frozen. Mode=" + mode);

        // Verify correctness: X * I = X
        assertEquals(inputA, resultA, "output != inputA (identity matmul)");
        assertEquals(inputB, resultB, "output != inputB (identity matmul)");
    }

    // ── Test 3: Data-dependent op with constant inputs IS frozen ────────────

    @ParameterizedTest(name = "dataDepConstInputFrozen_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testDataDepWithConstantInputsIsFrozen(GraphExecutionMode mode) {
        // Graph: concat of two constants along axis 0
        // Even though concat is data-dependent, all inputs are constants.
        // dependsOnExternal is false for all inputs → safe to freeze.
        // Output must be identical across all executions.
        sd = SameDiff.create();
        SDVariable a = sd.constant("A", Nd4j.ones(DataType.FLOAT, 2, 3));
        SDVariable b = sd.constant("B", Nd4j.ones(DataType.FLOAT, 2, 3).mul(2));
        SDVariable out = sd.concat("output", 0, a, b);

        sd.setGraphExecutionMode(mode);

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray result1 = null, result2 = null;
        for (int i = 0; i < 4; i++) {
            Map<String, INDArray> results = sd.output(inputs, "output");
            if (i == 1) result1 = results.get("output").dup();
            if (i == 3) result2 = results.get("output").dup();
        }

        assertNotNull(result1);
        assertNotNull(result2);
        assertEquals(result1, result2,
            "Data-dep op with constant inputs should produce identical output across " +
            "all executions (should be frozen). Mode=" + mode);
    }

    // ── Test 4: Data-dependent op with variable inputs is NOT frozen ────────

    @ParameterizedTest(name = "dataDepVariableInputLive_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testDataDepWithVariableInputIsLive(GraphExecutionMode mode) {
        // Graph: concat(placeholder X, constant B) along axis 0
        // X changes per step → concat output must change.
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("X", DataType.FLOAT, 2, 3);
        SDVariable b = sd.constant("B", Nd4j.ones(DataType.FLOAT, 2, 3).mul(2));
        SDVariable out = sd.concat("output", 0, x, b);

        sd.setGraphExecutionMode(mode);

        INDArray inputA = Nd4j.ones(DataType.FLOAT, 2, 3);
        Map<String, INDArray> mapA = new LinkedHashMap<>();
        mapA.put("X", inputA);

        // Warmup
        for (int i = 0; i < 3; i++) sd.output(mapA, "output");
        INDArray resultA = sd.output(mapA, "output").get("output").dup();

        // Change input
        INDArray inputB = Nd4j.ones(DataType.FLOAT, 2, 3).mul(99);
        Map<String, INDArray> mapB = new LinkedHashMap<>();
        mapB.put("X", inputB);
        INDArray resultB = sd.output(mapB, "output").get("output").dup();

        assertNotEquals(resultA, resultB,
            "Data-dep op with variable input produced same output for different inputs — " +
            "it was incorrectly frozen. Mode=" + mode);
    }

    // ── Test 5: Frozen output consistency across many executions ─────────────

    @Test
    @DisplayName("Frozen outputs remain bit-identical over 10 executions")
    public void testFrozenOutputBitIdentical() {
        // Constant-only graph: output must be bit-identical every execution.
        sd = SameDiff.create();
        SDVariable w = sd.constant("W", Nd4j.randn(DataType.FLOAT, 8, 8));
        SDVariable out = sd.mmul("output", w, w);

        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray reference = null;
        for (int i = 0; i < 10; i++) {
            Map<String, INDArray> results = sd.output(inputs, "output");
            INDArray current = results.get("output").dup();
            if (i == 0) {
                reference = current;
            } else {
                assertEquals(reference, current,
                    "Frozen output changed at execution " + i + " — buffer was corrupted");
            }
        }
    }

    /**
     * A cast's inputs being constant does not make its output buffer immutable:
     * a later layer may have reused that buffer before freeze detection runs.
     * Skipping both casts on the next call then feeds the later layer's weights
     * to the earlier layer. Requesting intermediate outputs would pin them and
     * hide precisely the lifetime/reuse pattern under test.
     */
    @ParameterizedTest(name = "distinctBfloat16WeightCasts_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testDistinctBfloat16WeightCastsSurviveBufferReuse(GraphExecutionMode mode) {
        final int layers = 6;
        final int width = 8;
        float[][] weights = new float[layers][width * width];
        Map<String, float[]> castWeights = new LinkedHashMap<>();
        sd = SameDiff.create();
        SDVariable current = sd.placeHolder("X", DataType.FLOAT, width, width);
        for (int layer = 0; layer < layers; layer++) {
            // Dyadic values are exactly representable in BF16, so the reference
            // needs neither a SameDiff execution nor an ND4J cast/matmul.
            for (int row = 0; row < width; row++) {
                weights[layer][row * width + row] = 0.5f + layer / 16.0f;
                weights[layer][row * width + (row + layer + 1) % width] = (layer + 1) / 32.0f;
            }
            SDVariable weight;
            try (INDArray source = Nd4j.createFromArray(weights[layer]).reshape(width, width)) {
                weight = sd.constant("weight_" + layer, source.castTo(DataType.BFLOAT16));
            }
            String castName = "weight_float_" + layer;
            SDVariable cast = weight.castTo(castName, DataType.FLOAT);
            castWeights.put(castName, weights[layer]);
            if (layer > 0) {
                // Prevent the memory-aware scheduler from hoisting all casts.
                // This orders execution only: the cast's DATA input remains
                // exclusively the BF16 constant, hence eligible for freezing.
                cast.addControlDependency(current);
            }
            current = sd.mmul("project_" + layer, current, cast);
            // Three live ops separate the last weight read from the next cast,
            // leaving several same-shape allocation/reuse opportunities.
            current = current.add("shift_" + layer, 0.25)
                    .mul("scale_" + layer, 0.5)
                    .sub(layer == layers - 1 ? "output" : "layer_" + layer, 0.0625);
        }
        // No GraphOptimizer/saveOptimized call: BF16 -> FLOAT must stay an op.
        sd.setOutputs("output");
        sd.setGraphExecutionMode(mode);
        DspHandle handle = new DspHandle(sd);

        for (int execution = 0; execution < 10; execution++) {
            float[] values = new float[width * width];
            double[] expected = new double[values.length];
            for (int i = 0; i < values.length; i++) {
                // First two calls use identical input to isolate the immediate
                // freeze bug; later calls also catch incorrectly frozen live ops.
                values[i] = ((i % 11) - 5) / 16.0f + Math.max(0, execution - 1) / 32.0f;
                expected[i] = values[i];
            }
            for (int layer = 0; layer < layers; layer++) {
                double[] next = new double[expected.length];
                for (int row = 0; row < width; row++) {
                    for (int col = 0; col < width; col++) {
                        double sum = 0;
                        for (int k = 0; k < width; k++) {
                            sum += expected[row * width + k] * weights[layer][k * width + col];
                        }
                        next[row * width + col] = (sum + 0.25) * 0.5 - 0.0625;
                    }
                }
                expected = next;
            }
            String context = "mode=" + mode + ", execution=" + execution;
            try (INDArray input = Nd4j.createFromArray(values).reshape(width, width)) {
                INDArray actual = sd.output(Map.of("X", input), "output").get("output");
                assertNotNull(actual, context);
                assertEquals(DataType.FLOAT, actual.dataType(), context);
                assertArrayEquals(new long[]{width, width}, actual.shape(), context);
                try (INDArray snapshot = actual.dup('c')) {
                    float[] observed = snapshot.data().asFloat();
                    for (int i = 0; i < expected.length; i++) {
                        assertEquals(expected[i], observed[i], 1e-5, context + ", element=" + i);
                    }
                }
            }

            assertTrue(handle.isCompiled(), "Must exercise native DSP: " + context);
            assertEquals(layers, handle.allSlotsForOp("cast").size(),
                    "Constant casts must not be folded away: " + context);
            DynamicShapeSlot[] slots = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                    .getCurrentPlan().getSlots();
            int previousCastSlot = -1;
            for (int slotIndex : handle.allSlotsForOp("cast")) {
                if (previousCastSlot >= 0) {
                    assertTrue(slotIndex - previousCastSlot >= 5,
                            "Cast lifetimes must remain separated: " + context);
                }
                previousCastSlot = slotIndex;
                DynamicShapeSlot slot = slots[slotIndex];
                assertArrayEquals(new byte[]{DynamicShapeSlot.SOURCE_CONSTANT},
                        slot.getInputSourceTypes(), "Cast must retain its constant data input: " + context);
                float[] ownWeights = castWeights.get(slot.getOutputVarNames()[0]);
                assertNotNull(ownWeights, "Unexpected cast slot: " + context);
                // Shared/reused outputs may correctly remain live. Only a cast
                // actually marked FROZEN_CONSTANT promises to retain its values.
                if (handle.slotState(slotIndex) == SlotState.FROZEN_CONSTANT.getNativeCode()) {
                    try (INDArray frozen = handle.getSlotOutput(slot.getOutputSlotIndices()[0])) {
                        assertNotNull(frozen, "Missing frozen cast output: " + context);
                        assertEquals(DataType.FLOAT, frozen.dataType(), context);
                        assertArrayEquals(ownWeights, frozen.data().asFloat(), 0.0f,
                                "Frozen cast retained another layer's weights: "
                                        + slot.getOutputVarNames()[0] + ", " + context);
                    }
                }
            }
        }
    }

    // Metadata outputs describe shapes, but their VALUES can depend on live controls.
    // Keep every input/output extent fixed across the freeze transition so a shape-key
    // change cannot mask a stale FROZEN_CONSTANT or a captured host decision.
    static Stream<GraphExecutionMode> metadataExecutionModes() {
        return DspSlotLifecycleAuditTest.executionModes().stream();
    }

    @ParameterizedTest(name = "broadcastMetadataValuesLive_{0}")
    @MethodSource("metadataExecutionModes")
    public void testBroadcastMetadataValuesStayLiveAtFixedShape(GraphExecutionMode mode) {
        sd = SameDiff.create();
        SDVariable shape = sd.placeHolder("shape_values", DataType.INT, 2);
        SDVariable other = sd.constant("other_shape", Nd4j.createFromArray(1, 3));
        SDVariable metadata = new BroadcastDynamicShape(sd, shape, other).outputVariable();
        SDVariable constantShape = sd.constant("constant_shape", Nd4j.createFromArray(2, 1));
        SDVariable constantMetadata = new BroadcastDynamicShape(sd, constantShape, other).outputVariable();
        DspHandle handle = configureMetadataGraph(metadata, constantMetadata, shape, mode);

        int[][] values = {{2, 1}, {4, 1}, {2, 1}};
        long[][] expected = {{2, 3}, {4, 3}, {2, 3}};
        long warmedPlanAddress = 0;
        try (INDArray input = Nd4j.createFromArray(2, 1)) {
            Map<String, INDArray> inputs = Map.of("shape_values", input);
            for (int state = 0; state < values.length; state++) {
                input.putScalar(0, values[state][0]);
                input.putScalar(1, values[state][1]);
                for (int repetition = 0; repetition < 6; repetition++) {
                    String context = "broadcast, mode=" + mode + ", state=" + state
                            + ", repetition=" + repetition;
                    assertMetadataOutputs(inputs, DataType.INT, expected[state], new long[]{2, 3},
                            2, context);
                    assertTrue(handle.isCompiled(), "Must exercise native DSP: " + context);
                    if (state > 0) {
                        assertEquals(warmedPlanAddress, handle.getNativePlanHandle().address(),
                                "Same-shaped controls must reuse the frozen plan: " + context);
                    } else if (repetition == 5) {
                        warmedPlanAddress = handle.getNativePlanHandle().address();
                    }
                }
                assertMetadataFreezeClassification(handle, mode, "broadcast_dynamic_shape",
                        "broadcast, mode=" + mode + ", state=" + state);
            }
        }
        assertMetadataReplayProgress(handle, mode);
    }

    @ParameterizedTest(name = "reductionMetadataValuesLive_{0}")
    @MethodSource("metadataExecutionModes")
    public void testReductionMetadataValuesStayLiveAtFixedShape(GraphExecutionMode mode) {
        sd = SameDiff.create();
        SDVariable shape = sd.placeHolder("shape_values", DataType.LONG, 3);
        SDVariable axis = sd.placeHolder("axis_values", DataType.LONG, 1);
        SDVariable metadata = new ReductionShape(sd, shape, axis, false).outputVariable();
        SDVariable constantShape = sd.constant("constant_shape", Nd4j.createFromArray(2L, 3L, 4L));
        SDVariable constantAxis = sd.constant("constant_axis", Nd4j.createFromArray(0L));
        SDVariable constantMetadata = new ReductionShape(sd, constantShape, constantAxis, false)
                .outputVariable();
        DspHandle handle = configureMetadataGraph(metadata, constantMetadata, shape, mode);

        long[][] values = {{2, 3, 4}, {2, 3, 4}, {5, 3, 7}, {5, 6, 7}, {2, 3, 4}};
        long[] axes = {0, 1, 1, 0, 0};
        long[][] expected = {{3, 4}, {2, 4}, {5, 7}, {6, 7}, {3, 4}};
        long warmedPlanAddress = 0;
        try (INDArray input = Nd4j.createFromArray(2L, 3L, 4L);
             INDArray axisInput = Nd4j.createFromArray(0L)) {
            Map<String, INDArray> inputs = Map.of("shape_values", input, "axis_values", axisInput);
            for (int state = 0; state < values.length; state++) {
                for (int i = 0; i < values[state].length; i++) {
                    input.putScalar(i, values[state][i]);
                }
                axisInput.putScalar(0, axes[state]);
                for (int repetition = 0; repetition < 6; repetition++) {
                    String context = "reduction, mode=" + mode + ", state=" + state
                            + ", repetition=" + repetition;
                    assertMetadataOutputs(inputs, DataType.LONG, expected[state], new long[]{3, 4},
                            3, context);
                    assertTrue(handle.isCompiled(), "Must exercise native DSP: " + context);
                    if (state > 0) {
                        assertEquals(warmedPlanAddress, handle.getNativePlanHandle().address(),
                                "Same-shaped controls must reuse the frozen plan: " + context);
                    } else if (repetition == 5) {
                        warmedPlanAddress = handle.getNativePlanHandle().address();
                    }
                }
                assertMetadataFreezeClassification(handle, mode, "evaluate_reduction_shape",
                        "reduction, mode=" + mode + ", state=" + state);
            }
        }
        assertMetadataReplayProgress(handle, mode);
    }

    private DspHandle configureMetadataGraph(SDVariable metadata, SDVariable constantMetadata,
                                             SDVariable input, GraphExecutionMode mode) {
        metadata.rename("metadata");
        constantMetadata.rename("constant_metadata");
        SDVariable inputShape = sd.shape("input_shape", input);
        inputShape.add("input_shape_consumer", sd.constant("one", Nd4j.createFromArray(1L)));
        // Consume metadata as VALUES in device math, not as a reshape control. The
        // identity matmul supplies real replay work downstream of the live host gap.
        SDVariable column = sd.reshape("metadata_column", metadata.castTo("metadata_float", DataType.FLOAT),
                2, 1);
        sd.mmul("output", sd.constant("identity", Nd4j.eye(2).castTo(DataType.FLOAT)), column);
        sd.setOutputs("metadata", "constant_metadata", "input_shape", "input_shape_consumer", "output");
        sd.setGraphExecutionMode(mode);
        return new DspHandle(sd);
    }

    private void assertMetadataOutputs(Map<String, INDArray> inputs, DataType metadataType,
                                       long[] expected, long[] constantExpected, int inputLength,
                                       String context) {
        Map<String, INDArray> outputs = sd.output(inputs, "metadata", "constant_metadata",
                "input_shape", "input_shape_consumer", "output");
        assertIntegerMetadata(outputs.get("metadata"), metadataType, expected, context);
        assertIntegerMetadata(outputs.get("constant_metadata"), metadataType, constantExpected, context);
        assertIntegerMetadata(outputs.get("input_shape"), DataType.LONG, new long[]{inputLength}, context);
        assertIntegerMetadata(outputs.get("input_shape_consumer"), DataType.LONG,
                new long[]{inputLength + 1}, context);
        INDArray consumer = outputs.get("output");
        assertNotNull(consumer, context);
        assertEquals(DataType.FLOAT, consumer.dataType(), context);
        assertArrayEquals(new long[]{2, 1}, consumer.shape(), context);
        try (INDArray snapshot = consumer.dup('c')) {
            assertArrayEquals(new float[]{expected[0], expected[1]}, snapshot.data().asFloat(), 0.0f,
                    "Downstream replay must consume current metadata values: " + context);
        }
    }

    private void assertIntegerMetadata(INDArray actual, DataType type, long[] expected, String context) {
        assertNotNull(actual, context);
        assertEquals(type, actual.dataType(), context);
        assertArrayEquals(new long[]{expected.length}, actual.shape(), context);
        try (INDArray snapshot = actual.dup('c')) {
            assertArrayEquals(expected, snapshot.data().asLong(), "Exact metadata values: " + context);
        }
    }

    private void assertMetadataFreezeClassification(DspHandle handle, GraphExecutionMode mode,
                                                    String opName, String context) {
        assertEquals(2, handle.allSlotsForOp(opName).size(),
                "Live and constant-only metadata ops must both remain in the plan: " + context);
        assertFrozenOutput(handle, "metadata", false, context);
        assertFrozenOutput(handle, "metadata_float", false, context);
        assertFrozenOutput(handle, "output", false, context);
        // The explicit SLOT_BY_SLOT reference never advances to shape freezing.
        // Every other supported mode must freeze only the invariant branches.
        boolean freezesConstants = mode != GraphExecutionMode.SLOT_BY_SLOT;
        if (freezesConstants) {
            assertTrue(handle.frozenExecCount() > 1,
                    "Each control state must execute repeatedly after freeze: " + context);
        }
        assertFrozenOutput(handle, "constant_metadata", freezesConstants, context);
        assertFrozenOutput(handle, "input_shape", freezesConstants, context);
        assertFrozenOutput(handle, "input_shape_consumer", freezesConstants, context);
        DynamicShapeSlot[] slots = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                .getCurrentPlan().getSlots();
        for (int slotIndex : handle.allSlotsForOp(opName)) {
            assertFalse(slots[slotIndex].isOutputShapeDependsOnInputValues(),
                    "Fixed-length metadata must not be made live by false shape-value hashing: " + context);
        }
    }

    private void assertFrozenOutput(DspHandle handle, String variable, boolean frozen, String context) {
        DynamicShapeSlot[] slots = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                .getCurrentPlan().getSlots();
        for (int slotIndex = 0; slotIndex < slots.length; slotIndex++) {
            for (String output : slots[slotIndex].getOutputVarNames()) {
                if (variable.equals(output)) {
                    int state = handle.slotState(slotIndex);
                    if (frozen) {
                        assertEquals(SlotState.FROZEN_CONSTANT.getNativeCode(), state,
                                variable + " must retain constant-only freezing: " + context);
                    } else {
                        assertNotEquals(SlotState.FROZEN_CONSTANT.getNativeCode(), state,
                                variable + " must remain live in this controlled mode: " + context);
                    }
                    return;
                }
            }
        }
        fail("Missing output slot " + variable + ": " + context);
    }

    private void assertMetadataReplayProgress(DspHandle handle, GraphExecutionMode mode) {
        if (mode == GraphExecutionMode.SLOT_BY_SLOT) {
            assertFalse(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(),
                    "Explicit slot-by-slot reference must remain unfrozen: " + mode);
        } else {
            assertTrue(handle.frozenExecCount() > 1, "Must execute repeatedly after freeze: " + mode);
        }
        if (Nd4j.backends().isCudaAvailable() && mode == GraphExecutionMode.CUDA_GRAPHS) {
            assertTrue(handle.numCapturedGraphSegments() > 0, "Must capture downstream math: " + mode);
            assertTrue(handle.totalGraphReplays() > 0, "Must replay downstream math: " + mode);
        }
    }

    // ── Test 6: Mixed graph — constants frozen, variables live ──────────────

    @ParameterizedTest(name = "mixedGraph_{0}")
    @EnumSource(value = GraphExecutionMode.class,
                names = {"SLOT_BY_SLOT", "AUTO", "CUDA_GRAPHS"})
    public void testMixedGraphCorrectness(GraphExecutionMode mode) {
        // Graph: output = (W * W) + X
        // W * W is constant → should be frozen.
        // + X depends on placeholder X → should be live.
        // Changing X must change output, but W * W component stays the same.
        sd = SameDiff.create();
        SDVariable w = sd.constant("W", Nd4j.eye(4).castTo(DataType.FLOAT).mul(2));
        SDVariable ww = sd.mmul("WW", w, w);
        SDVariable x = sd.placeHolder("X", DataType.FLOAT, 4, 4);
        SDVariable out = sd.math().add("output", ww, x);

        sd.setGraphExecutionMode(mode);

        INDArray inputA = Nd4j.zeros(DataType.FLOAT, 4, 4);
        Map<String, INDArray> mapA = new LinkedHashMap<>();
        mapA.put("X", inputA);

        // Warmup
        for (int i = 0; i < 3; i++) sd.output(mapA, "output");
        INDArray resultA = sd.output(mapA, "output").get("output").dup();

        // W * W = (2I)(2I) = 4I, so output = 4I + 0 = 4I
        INDArray expected4I = Nd4j.eye(4).castTo(DataType.FLOAT).mul(4);
        assertEquals(expected4I, resultA, "Mixed graph: output != 4I + 0 with mode=" + mode);

        // Change X to ones
        INDArray inputB = Nd4j.ones(DataType.FLOAT, 4, 4);
        Map<String, INDArray> mapB = new LinkedHashMap<>();
        mapB.put("X", inputB);
        INDArray resultB = sd.output(mapB, "output").get("output").dup();

        // output = 4I + ones
        INDArray expected4IplusOnes = expected4I.add(inputB);
        assertEquals(expected4IplusOnes, resultB, "Mixed graph: output != 4I + ones with mode=" + mode);

        assertNotEquals(resultA, resultB,
            "Mixed graph produced same output for different X — live ops were frozen. Mode=" + mode);
    }
}
