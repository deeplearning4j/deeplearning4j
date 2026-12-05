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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.execution;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner.PlacementPlan;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner.PlacementStrategy;
import org.nd4j.autodiff.samediff.execution.DeviceKey;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.ModelMemoryEstimator;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Extended tests for {@link DevicePlacementPlanner} and its output data model.
 * Tests use mock plans built from {@link DynamicShapeSlot} builders.
 *
 * Complements the existing {@link org.eclipse.deeplearning4j.nd4j.linalg.DevicePlacementPlannerTest}
 * with additional edge cases and validation.
 */
@DisplayName("DevicePlacementPlanner extended tests")
public class DevicePlacementPlannerExtendedTest {

    // ─── Helpers ──────────────────────────────────────────────────────────────

    private static DynamicShapeSlot slot(String opName, int stepIndex, int targetDeviceId,
                                          int[] inputSourceIndices, byte[] inputSourceTypes,
                                          String[] inputVarNames, int[] outputSlotIndices,
                                          String[] outputVarNames) {
        return DynamicShapeSlot.builder()
                .opName(opName)
                .stepIndex(stepIndex)
                .targetDeviceId(targetDeviceId)
                .inputSourceIndices(inputSourceIndices)
                .inputSourceTypes(inputSourceTypes)
                .inputVarNames(inputVarNames)
                .outputSlotIndices(outputSlotIndices)
                .outputVarNames(outputVarNames)
                .build();
    }

    private static DynamicShapePlan makePlan(DynamicShapeSlot[] slots) {
        int[][] releaseAtStep = new int[slots.length][];
        for (int i = 0; i < slots.length; i++) releaseAtStep[i] = new int[0];
        return new DynamicShapePlan(
                slots, slots.length, releaseAtStep,
                null, new String[0], new byte[0],
                new LinkedHashSet<>(), Map.of(),
                false, null, null, null, null, null, null
        );
    }

    // ─── PlacementPlan data model ────────────────────────────────────────────

    @Test
    @DisplayName("PlacementPlan: valid plan returns true")
    void testPlacementPlanValid() {
        PlacementPlan plan = new PlacementPlan(
                new int[]{0, 0, 1},
                Map.of("w1", 0, "w2", 1),
                PlacementStrategy.CUSTOM,
                Map.of(0, 1000L, 1, 500L),
                true
        );
        assertTrue(plan.isValid());
        assertEquals(PlacementStrategy.CUSTOM, plan.getStrategy());
        assertEquals(3, plan.getSlotDeviceIds().length);
        assertEquals(2, plan.getConstantDeviceIds().size());
        assertEquals(2, plan.getDeviceMemoryEstimates().size());
    }

    @Test
    @DisplayName("PlacementPlan: invalid plan returns false")
    void testPlacementPlanInvalid() {
        PlacementPlan plan = new PlacementPlan(
                new int[0],
                Map.of(),
                PlacementStrategy.SINGLE_DEVICE,
                Map.of(),
                false
        );
        assertFalse(plan.isValid());
    }

    @Test
    @DisplayName("PlacementPlan: toString includes strategy")
    void testPlacementPlanToString() {
        PlacementPlan plan = new PlacementPlan(
                new int[]{0, 1}, Map.of(),
                PlacementStrategy.CUSTOM, Map.of(0, 100L, 1, 200L),
                true
        );
        String s = plan.toString();
        assertTrue(s.contains("CUSTOM"));
    }

    // ─── DeviceKey ────────────────────────────────────────────────────────────

    @Test
    @DisplayName("DeviceKey: compatible — same CUDA type and arch")
    void testDeviceKeyCompatible() {
        DeviceKey k1 = new DeviceKey(DeviceKey.DeviceType.CUDA, 0, 86);
        DeviceKey k2 = new DeviceKey(DeviceKey.DeviceType.CUDA, 1, 86);
        assertTrue(k1.isCompatibleWith(k2));
    }

    @Test
    @DisplayName("DeviceKey: not compatible with different type")
    void testDeviceKeyNotCompatible() {
        DeviceKey k1 = new DeviceKey(DeviceKey.DeviceType.CUDA, 0, 86);
        DeviceKey k2 = new DeviceKey(DeviceKey.DeviceType.CPU, 0);
        assertFalse(k1.isCompatibleWith(k2));
    }

    @Test
    @DisplayName("DeviceKey: not compatible with different arch (sm_86 vs sm_89)")
    void testDeviceKeyNotCompatibleDiffArch() {
        DeviceKey k1 = new DeviceKey(DeviceKey.DeviceType.CUDA, 0, 86);
        DeviceKey k2 = new DeviceKey(DeviceKey.DeviceType.CUDA, 0, 89);
        assertFalse(k1.isCompatibleWith(k2));
    }

    @Test
    @DisplayName("DeviceKey: CPU keys compatible regardless of index")
    void testDeviceKeyCpuCompatible() {
        assertTrue(DeviceKey.cpu(0).isCompatibleWith(DeviceKey.cpu(3)));
    }

    @Test
    @DisplayName("DeviceKey: toString includes arch when present")
    void testDeviceKeyToString() {
        assertEquals("CUDA:2:sm_86", new DeviceKey(DeviceKey.DeviceType.CUDA, 2, 86).toString());
        assertEquals("CPU:0", new DeviceKey(DeviceKey.DeviceType.CPU, 0).toString());
    }

    @Test
    @DisplayName("DeviceKey: ordinal/type mapping")
    void testDeviceKeyOrdinal() {
        assertEquals(DeviceKey.DeviceType.CPU.ordinal(),
                new DeviceKey(DeviceKey.DeviceType.CPU, 0).typeOrdinal());
        // int-ordinal constructor maps the ordinal back to the DeviceType
        assertEquals(DeviceKey.DeviceType.OPENCL,
                new DeviceKey(DeviceKey.DeviceType.OPENCL.ordinal(), 0).type);
    }

    // ─── SINGLE_DEVICE strategy ───────────────────────────────────────────────

    @Test
    @DisplayName("SINGLE_DEVICE: all slots on device 0")
    void testSingleDevicePlacement() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[5];
        for (int i = 0; i < 5; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[]{-1}, new byte[]{0}, new String[]{"in_" + i},
                    new int[]{i}, new String[]{"out_" + i});
        }
        DynamicShapePlan plan = makePlan(slots);

        SameDiff sd = SameDiff.create();
        PlacementPlan placement = DevicePlacementPlanner.plan(plan, sd, PlacementStrategy.SINGLE_DEVICE);

        assertNotNull(placement);
        assertTrue(placement.isValid());
        assertEquals(PlacementStrategy.SINGLE_DEVICE, placement.getStrategy());
        assertArrayEquals(new int[]{0, 0, 0, 0, 0}, placement.getSlotDeviceIds());
    }

    @Test
    @DisplayName("SINGLE_DEVICE: empty plan returns valid plan")
    void testSingleDeviceEmptyPlan() {
        DynamicShapePlan plan = makePlan(new DynamicShapeSlot[0]);
        SameDiff sd = SameDiff.create();
        PlacementPlan placement = DevicePlacementPlanner.plan(plan, sd, PlacementStrategy.SINGLE_DEVICE);

        assertNotNull(placement);
        assertEquals(0, placement.getSlotDeviceIds().length);
    }

    // ─── Strategy names ───────────────────────────────────────────────────────

    @Test
    @DisplayName("fromProperty: unset selects SINGLE_DEVICE, names are case-insensitive")
    void testStrategyFromProperty() {
        assertEquals(PlacementStrategy.SINGLE_DEVICE, PlacementStrategy.fromProperty(null));
        assertEquals(PlacementStrategy.SINGLE_DEVICE, PlacementStrategy.fromProperty("  "));
        assertEquals(PlacementStrategy.SINGLE_DEVICE, PlacementStrategy.fromProperty("SINGLE_DEVICE"));
        assertEquals(PlacementStrategy.CUSTOM, PlacementStrategy.fromProperty("custom"));
    }

    @Test
    @DisplayName("fromProperty: removed and unknown strategies are rejected by name")
    void testStrategyFromPropertyRejectsRemovedStrategies() {
        // Memory-driven placement is DynamicShapePlan.assignDevices(), not a planner strategy:
        // naming a removed strategy must fail loudly instead of selecting something else.
        for (String removed : new String[]{"MEMORY_FIT", "PIPELINE_PARALLEL"}) {
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> PlacementStrategy.fromProperty(removed));
            assertTrue(e.getMessage().contains(removed) && e.getMessage().contains("removed"),
                    "rejection should name the removed strategy: " + e.getMessage());
        }
        IllegalArgumentException unknown = assertThrows(IllegalArgumentException.class,
                () -> PlacementStrategy.fromProperty("NOT_A_STRATEGY"));
        assertTrue(unknown.getMessage().contains("NOT_A_STRATEGY"),
                "rejection should name the unknown strategy: " + unknown.getMessage());
    }

    // ─── Explicit placement is authoritative ─────────────────────────────────

    private static void assertSlotProducingIsOn(DynamicShapePlan plan, String outputName, int device) {
        for (DynamicShapeSlot slot : plan.getSlots()) {
            String[] names = slot.getOutputVarNames();
            if (names != null && Arrays.asList(names).contains(outputName)) {
                assertEquals(device, slot.getTargetDeviceId(),
                        "slot producing '" + outputName + "' must stay on its explicit device: "
                                + plan.getDeviceAssignmentSummary());
                return;
            }
        }
        fail("no slot produces '" + outputName + "'");
    }

    /**
     * Automatic placement runs on every plan: {@code InferenceSession} calls
     * {@code plan.assignDevices(...)} right after compile, and
     * {@code SameDiff.reassignDynamicShapePlanDevices()} calls {@code plan.reassignDevices(...)},
     * which first resets every slot to -1. Neither may revise devices the caller chose.
     */
    @Test
    @DisplayName("applyPlan: automatic assignment and reassignment keep an explicit placement")
    void testExplicitPlacementSurvivesAutomaticPlacement() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[4];
        for (int i = 0; i < 4; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[0], new byte[0], new String[0],
                    new int[]{i}, new String[]{"out_" + i});
        }
        DynamicShapePlan plan = makePlan(slots);
        assertFalse(plan.isExplicitPlacement(), "a freshly compiled plan is not explicitly placed");

        int[] assignments = {0, 1, 0, 1};
        DevicePlacementPlanner.applyPlan(plan, new PlacementPlan(
                assignments, Map.of(), PlacementStrategy.CUSTOM, Map.of(0, 8L, 1, 8L), true));

        assertTrue(plan.isExplicitPlacement(), "applyPlan must mark the plan explicitly placed");
        assertEquals(2, plan.getNumDistinctDevices());

        plan.assignDevices();
        plan.assignDevices(true);
        plan.reassignDevices();
        plan.reassignDevices(true);

        for (int i = 0; i < 4; i++) {
            assertEquals(assignments[i], slots[i].getTargetDeviceId(),
                    "automatic placement revised explicitly placed slot " + i);
        }
        assertTrue(plan.isExplicitPlacement());
    }

    /**
     * The production path: {@code sd.setPlacementStrategy(CUSTOM)} must decide where the plan
     * {@code sd.output()} executes actually runs, on a host with more than one device.
     */
    @Test
    @DisplayName("CUSTOM placement reaches the plan SameDiff executes on a multi-device host")
    void testCustomPlacementIsHonoredBySameDiffOutput() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "an explicit two-device placement requires 2+ devices");

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 4);
        INDArray w1Values = Nd4j.rand(DataType.FLOAT, 4, 8);
        INDArray w2Values = Nd4j.rand(DataType.FLOAT, 8, 4);
        SDVariable hidden = sd.mmul("hidden", in, sd.var("w1", w1Values));
        sd.mmul("output", hidden, sd.var("w2", w2Values));

        sd.setPlacementStrategy(PlacementStrategy.CUSTOM);
        sd.setCustomDevicePlacement(Map.of("hidden", 0, "output", 1));

        DynamicShapePlan plan = sd.compileDynamicShapePlan("output");
        assertTrue(plan.isExplicitPlacement(), "the compiled plan must carry the explicit placement");
        assertSlotProducingIsOn(plan, "hidden", 0);
        assertSlotProducingIsOn(plan, "output", 1);

        INDArray input = Nd4j.rand(DataType.FLOAT, 2, 4);
        INDArray expected = input.mmul(w1Values).mmul(w2Values);
        INDArray actual = sd.outputSingle(Map.of("in", input), "output");
        assertTrue(expected.equalsWithEps(actual, 1e-4),
                "explicitly placed plan produced a different result: expected " + expected + " but was " + actual);

        // Executing and rebalancing must leave the caller's devices in place.
        sd.reassignDynamicShapePlanDevices();
        assertSlotProducingIsOn(plan, "hidden", 0);
        assertSlotProducingIsOn(plan, "output", 1);
    }

    // ─── applyPlan ────────────────────────────────────────────────────────────

    @Test
    @DisplayName("applyPlan: sets targetDeviceId on all slots")
    void testApplyPlanSetsDeviceIds() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[4];
        for (int i = 0; i < 4; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[0], new byte[0], new String[0],
                    new int[]{i}, new String[]{"out_" + i});
        }
        DynamicShapePlan plan = makePlan(slots);

        int[] assignments = {0, 1, 0, 1};
        Map<Integer, Long> estimates = new HashMap<>();
        estimates.put(0, 1000L);
        estimates.put(1, 500L);
        PlacementPlan placement = new PlacementPlan(
                assignments, Map.of(), PlacementStrategy.CUSTOM, estimates, true);

        DevicePlacementPlanner.applyPlan(plan, placement);

        for (int i = 0; i < 4; i++) {
            assertEquals(assignments[i], slots[i].getTargetDeviceId(),
                    "Slot " + i + " should have device " + assignments[i]);
        }
    }

    @Test
    @DisplayName("applyPlan: invalid plan does not change slots")
    void testApplyPlanInvalidNoChange() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[3];
        for (int i = 0; i < 3; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[0], new byte[0], new String[0],
                    new int[]{i}, new String[]{"out_" + i});
        }
        DynamicShapePlan plan = makePlan(slots);

        PlacementPlan invalid = new PlacementPlan(
                new int[0], Map.of(), PlacementStrategy.SINGLE_DEVICE, Map.of(), false);
        DevicePlacementPlanner.applyPlan(plan, invalid);

        for (DynamicShapeSlot slot : slots) {
            assertEquals(-1, slot.getTargetDeviceId(), "Slot should remain at default (-1)");
        }
        assertFalse(plan.isExplicitPlacement(), "an invalid placement must not mark the plan explicitly placed");
    }

    @Test
    @DisplayName("applyPlan: null placement is safe")
    void testApplyPlanNullIsSafe() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[2];
        for (int i = 0; i < 2; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[0], new byte[0], new String[0],
                    new int[]{i}, new String[]{"out_" + i});
        }
        DynamicShapePlan plan = makePlan(slots);

        // Should not throw NPE
        DevicePlacementPlanner.applyPlan(plan, null);
    }

    // ─── Custom placement ────────────────────────────────────────────────────

    @Test
    @DisplayName("planCustom: maps variables to specified devices")
    void testPlanCustomMapping() {
        SameDiff sd = SameDiff.create();
        SDVariable w1 = sd.var("w1", Nd4j.randn(DataType.FLOAT, 4, 8));
        SDVariable w2 = sd.var("w2", Nd4j.randn(DataType.FLOAT, 8, 4));
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 4);
        SDVariable h = sd.mmul("hidden", in, w1);
        SDVariable out = sd.mmul("output", h, w2);

        DynamicShapeSlot[] slots = new DynamicShapeSlot[]{
                DynamicShapeSlot.builder()
                        .opName("mmul")
                        .outputVarNames(new String[]{"hidden"})
                        .inputVarNames(new String[]{"in", "w1"})
                        .outputSlotIndices(new int[]{0})
                        .inputSourceIndices(new int[]{-1, -2})
                        .inputSourceTypes(new byte[]{2, 0})
                        .stepIndex(0)
                        .build(),
                DynamicShapeSlot.builder()
                        .opName("mmul")
                        .outputVarNames(new String[]{"output"})
                        .inputVarNames(new String[]{"hidden", "w2"})
                        .outputSlotIndices(new int[]{1})
                        .inputSourceIndices(new int[]{0, -3})
                        .inputSourceTypes(new byte[]{3, 0})
                        .stepIndex(1)
                        .build()
        };
        DynamicShapePlan plan = makePlan(slots);

        Map<String, Integer> customMap = new HashMap<>();
        customMap.put("hidden", 0);
        customMap.put("output", 1);

        PlacementPlan placement = DevicePlacementPlanner.planCustom(plan, sd, customMap);

        assertNotNull(placement);
        assertTrue(placement.isValid());
        assertEquals(PlacementStrategy.CUSTOM, placement.getStrategy());
        assertEquals(2, placement.getSlotDeviceIds().length);
        // "hidden" is slot 0's output → slot 0 should be on device 0
        assertEquals(0, placement.getSlotDeviceIds()[0]);
        // "output" is slot 1's output → slot 1 should be on device 1
        assertEquals(1, placement.getSlotDeviceIds()[1]);
    }

    @Test
    @DisplayName("planCustom: unmapped variables use default device")
    void testPlanCustomUnmappedUsesDefault() {
        SameDiff sd = SameDiff.create();
        DynamicShapeSlot[] slots = new DynamicShapeSlot[]{
                DynamicShapeSlot.builder()
                        .opName("mmul")
                        .outputVarNames(new String[]{"out"})
                        .inputVarNames(new String[]{})
                        .outputSlotIndices(new int[]{0})
                        .inputSourceIndices(new int[0])
                        .inputSourceTypes(new byte[0])
                        .stepIndex(0)
                        .build()
        };
        DynamicShapePlan plan = makePlan(slots);

        Map<String, Integer> customMap = new HashMap<>();
        customMap.put("unrelated_var", 1);

        PlacementPlan placement = DevicePlacementPlanner.planCustom(plan, sd, customMap);

        assertNotNull(placement);
        assertTrue(placement.isValid());
        // No matching variables → slot falls back to default device (0)
        assertEquals(0, placement.getSlotDeviceIds()[0]);
    }

    @Test
    @DisplayName("planCustom: empty mapping falls back to single device")
    void testPlanCustomEmptyMapFallback() {
        SameDiff sd = SameDiff.create();
        DynamicShapeSlot[] slots = new DynamicShapeSlot[]{
                DynamicShapeSlot.builder()
                        .opName("mmul")
                        .outputVarNames(new String[]{"out"})
                        .inputVarNames(new String[]{})
                        .outputSlotIndices(new int[]{0})
                        .inputSourceIndices(new int[0])
                        .inputSourceTypes(new byte[0])
                        .stepIndex(0)
                        .build()
        };
        DynamicShapePlan plan = makePlan(slots);

        PlacementPlan placement = DevicePlacementPlanner.planCustom(plan, sd, Map.of());

        assertNotNull(placement);
        assertTrue(placement.isValid());
        assertEquals(0, placement.getSlotDeviceIds()[0]);
    }

    // ─── ModelMemoryEstimator ────────────────────────────────────────────────

    @Test
    @DisplayName("ModelMemoryEstimator: constant weight size")
    void testModelMemoryEstimatorConstants() {
        SameDiff sd = SameDiff.create();
        INDArray w1 = Nd4j.randn(DataType.FLOAT, 100, 200);
        INDArray w2 = Nd4j.randn(DataType.FLOAT, 200, 50);
        sd.constant("w1", w1);
        sd.constant("w2", w2);
        sd.placeHolder("input", DataType.FLOAT, -1, 100);

        long weightMem = ModelMemoryEstimator.estimateWeightMemory(sd);
        // 100*200*4 + 200*50*4 = 80000 + 40000 = 120000
        assertEquals(120000L, weightMem);
    }

    @Test
    @DisplayName("ModelMemoryEstimator: all variable types")
    void testModelMemoryEstimatorAllTypes() {
        SameDiff sd = SameDiff.create();
        INDArray w1 = Nd4j.randn(DataType.FLOAT, 10, 20);
        sd.constant("const1", w1);
        sd.placeHolder("ph1", DataType.FLOAT, -1, 10);

        var estimates = ModelMemoryEstimator.estimateAll(sd);
        assertFalse(estimates.isEmpty());

        var constEstimate = estimates.stream()
                .filter(e -> e.getVariableName().equals("const1"))
                .findFirst().orElse(null);
        assertNotNull(constEstimate);
        assertTrue(constEstimate.isConstant());
        assertFalse(constEstimate.isActivation());
        assertEquals(10 * 20 * 4, constEstimate.getEstimatedBytes());

        var phEstimate = estimates.stream()
                .filter(e -> e.getVariableName().equals("ph1"))
                .findFirst().orElse(null);
        assertNotNull(phEstimate);
        assertFalse(phEstimate.isConstant());
        assertTrue(phEstimate.isActivation());
    }

    @Test
    @DisplayName("ModelMemoryEstimator: peak activation memory")
    void testPeakActivationEstimate() {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[4];
        for (int i = 0; i < 4; i++) {
            slots[i] = slot("op_" + i, i, -1,
                    new int[0], new byte[0], new String[0],
                    new int[]{i}, new String[]{"out_" + i});
        }
        // Release slot 0 after step 1, slots 1-3 after step 3
        int[][] releaseAtStep = {{}, {0}, {}, {1, 2, 3}};
        int numOutputSlots = 4;
        DynamicShapePlan plan = new DynamicShapePlan(
                slots, numOutputSlots, releaseAtStep,
                null, new String[0], new byte[0],
                new LinkedHashSet<>(), Map.of(),
                false, null, null, null, null, null, null
        );

        long peak = ModelMemoryEstimator.estimatePeakMemory(plan, 0, 4);
        assertTrue(peak > 0, "Peak memory should be positive");
    }

    // ─── SameDiff placement fields ────────────────────────────────────────────

    @Test
    @DisplayName("SameDiff: placement strategy setter/getter")
    void testSameDiffPlacementFields() {
        SameDiff sd = SameDiff.create();

        assertNull(sd.getPlacementStrategy());
        sd.setPlacementStrategy(PlacementStrategy.CUSTOM);
        assertEquals(PlacementStrategy.CUSTOM, sd.getPlacementStrategy());

        assertNull(sd.getCustomDevicePlacement());
        Map<String, Integer> custom = Map.of("var1", 0, "var2", 1);
        sd.setCustomDevicePlacement(custom);
        assertEquals(custom, sd.getCustomDevicePlacement());
    }
}