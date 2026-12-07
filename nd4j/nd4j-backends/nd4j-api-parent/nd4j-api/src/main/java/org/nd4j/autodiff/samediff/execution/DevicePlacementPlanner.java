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

package org.nd4j.autodiff.samediff.execution;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.framework.device.DevicePinPolicy;
import org.nd4j.linalg.framework.device.DevicePinning;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Explicit device placement for DSP execution: the caller, not the framework, decides which
 * device each slot of a compiled {@link DynamicShapePlan} runs on.
 *
 * <p>Off by default. Without it, {@link DynamicShapePlan#assignDevices()} places every plan
 * automatically from the devices' free memory: a plan that fits one device stays there and a
 * plan that does not is split across devices. Enable explicit placement with
 * {@code sd.setPlacementStrategy(strategy)} or {@code -Dnd4j.placement.enabled=true}.</p>
 *
 * <p>An explicit placement is authoritative. {@link #applyPlan} records it on the plan
 * ({@link DynamicShapePlan#applyExplicitPlacement(int[])}), and automatic placement then
 * leaves the plan's slots where the caller put them.</p>
 *
 * @see DynamicShapePlan#assignDevices()
 * @see DynamicShapePlanExecutor
 */
@Slf4j
public class DevicePlacementPlanner {

    /**
     * Explicit device placement strategy.
     *
     * <p>Memory-driven placement is not a strategy here: it is what
     * {@link DynamicShapePlan#assignDevices()} does for every plan that has no explicit
     * placement. The former {@code MEMORY_FIT} and {@code PIPELINE_PARALLEL} strategies were
     * removed in its favor; {@link #fromProperty(String)} rejects those names.</p>
     */
    public enum PlacementStrategy {
        /** All ops on one device ({@code nd4j.placement.defaultDevice}, default 0). Zero cross-device transfers. */
        SINGLE_DEVICE,
        /** User provides explicit variable name → device ID mapping. */
        CUSTOM;

        /**
         * Resolve the value of {@code nd4j.placement.strategy}.
         *
         * @param name strategy name, case-insensitive; null or blank selects {@link #SINGLE_DEVICE}
         * @return the named strategy
         * @throws IllegalArgumentException for a removed or unknown strategy name
         */
        public static PlacementStrategy fromProperty(String name) {
            if (name == null || name.trim().isEmpty()) return SINGLE_DEVICE;
            String normalized = name.trim().toUpperCase(Locale.ROOT);
            if ("MEMORY_FIT".equals(normalized) || "PIPELINE_PARALLEL".equals(normalized)) {
                throw new IllegalArgumentException("Placement strategy " + normalized + " was removed. "
                        + "Automatic placement already keeps a plan that fits on one device and splits one "
                        + "that does not: leave " + ND4JSystemProperties.PLACEMENT_ENABLED + " unset to use it, "
                        + "and call SameDiff.setForceMultiGpuSharding(true) to force a split. "
                        + "Explicit strategies: " + Arrays.toString(values()));
            }
            try {
                return valueOf(normalized);
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("Unknown placement strategy '" + name + "'. Expected one of "
                        + Arrays.toString(values()), e);
            }
        }
    }

    /**
     * Result of device placement planning.
     */
    @Data
    @AllArgsConstructor
    public static class PlacementPlan {
        /** Per-slot device assignment. Index = slot index, value = device ID. */
        private final int[] slotDeviceIds;
        /** Where to pre-replicate constants. Key = variable name, value = device ID. */
        private final Map<String, Integer> constantDeviceIds;
        /** Which strategy produced this plan. */
        private final PlacementStrategy strategy;
        /** Estimated bytes per device after placement. */
        private final Map<Integer, Long> deviceMemoryEstimates;
        /** False if the planner fell back to single device due to errors or insufficient info. */
        private final boolean valid;
    }

    /**
     * Plan device placement for a compiled DSP plan.
     *
     * @param plan     compiled DSP plan
     * @param sd       the SameDiff model
     * @param strategy placement strategy to use
     * @return placement plan with per-slot device assignments
     */
    public static PlacementPlan plan(DynamicShapePlan plan, SameDiff sd, PlacementStrategy strategy) {
        if (strategy == null) strategy = PlacementStrategy.SINGLE_DEVICE;

        DynamicShapeSlot[] slots = plan.getSlots();
        if (slots == null || slots.length == 0) {
            return singleDevicePlan(0, 0, strategy);
        }

        int defaultDevice = Integer.getInteger(ND4JSystemProperties.PLACEMENT_DEFAULT_DEVICE, 0);
        boolean logDecisions = Boolean.getBoolean(ND4JSystemProperties.PLACEMENT_LOG_DECISIONS);

        switch (strategy) {
            case SINGLE_DEVICE:
                return planSingleDevice(plan, sd, defaultDevice, logDecisions);
            case CUSTOM:
                Map<String, Integer> customMap = sd.getCustomDevicePlacement();
                if (customMap == null || customMap.isEmpty()) {
                    log.warn("CUSTOM placement strategy but no custom mapping provided; falling back to SINGLE_DEVICE");
                    return planSingleDevice(plan, sd, defaultDevice, logDecisions);
                }
                return planCustom(plan, sd, customMap);
            default:
                return planSingleDevice(plan, sd, defaultDevice, logDecisions);
        }
    }

    /**
     * Plan with explicit variable-to-device mapping.
     *
     * @param plan           compiled DSP plan
     * @param sd             the SameDiff model
     * @param variableToDevice mapping of variable names to device IDs
     * @return placement plan
     */
    public static PlacementPlan planCustom(DynamicShapePlan plan, SameDiff sd,
                                           Map<String, Integer> variableToDevice) {
        DynamicShapeSlot[] slots = plan.getSlots();
        int numSlots = slots != null ? slots.length : 0;
        int[] slotDevices = new int[numSlots];
        int defaultDevice = Integer.getInteger(ND4JSystemProperties.PLACEMENT_DEFAULT_DEVICE, 0);
        Map<Integer, Long> deviceEstimates = new HashMap<>();

        for (int i = 0; i < numSlots; i++) {
            DynamicShapeSlot slot = slots[i];
            int device = defaultDevice;

            // Check output variable names for custom mapping, then per-model variable pins
            String[] outputNames = slot.getOutputVarNames();
            if (outputNames != null) {
                for (String name : outputNames) {
                    if (variableToDevice.containsKey(name)) {
                        device = variableToDevice.get(name);
                        break;
                    }
                    Integer pinned = resolvePinnedDevice(sd, name);
                    if (pinned != null) {
                        device = pinned;
                        break;
                    }
                }
            }

            // Also check input variable names
            String[] inputNames = slot.getInputVarNames();
            if (inputNames != null && device == defaultDevice) {
                for (String name : inputNames) {
                    if (variableToDevice.containsKey(name)) {
                        device = variableToDevice.get(name);
                        break;
                    }
                    Integer pinned = resolvePinnedDevice(sd, name);
                    if (pinned != null) {
                        device = pinned;
                        break;
                    }
                }
            }

            slotDevices[i] = device;
            deviceEstimates.merge(device, 4L, Long::sum); // minimal estimate
        }

        // Build constant device map
        Map<String, Integer> constantDevices = buildConstantDeviceMap(sd, variableToDevice, defaultDevice);

        return new PlacementPlan(slotDevices, constantDevices, PlacementStrategy.CUSTOM, deviceEstimates, true);
    }

    /**
     * Apply a placement plan to a DSP plan: set {@code targetDeviceId} on each slot and mark
     * the plan explicitly placed, so automatic placement keeps these devices.
     *
     * @param plan      the DSP plan to modify
     * @param placement the placement plan to apply
     */
    public static void applyPlan(DynamicShapePlan plan, PlacementPlan placement) {
        if (placement == null || !placement.isValid()) return;

        DynamicShapeSlot[] slots = plan.getSlots();
        int[] slotDevices = placement.getSlotDeviceIds();
        if (slots == null || slotDevices == null) return;

        plan.applyExplicitPlacement(slotDevices);

        if (log.isDebugEnabled()) {
            log.debug("Applied {} placement: {} slots across {} devices",
                    placement.getStrategy(), Math.min(slots.length, slotDevices.length),
                    placement.getDeviceMemoryEstimates().size());
        }
    }

    // ---- Private strategy implementations ----

    private static PlacementPlan planSingleDevice(DynamicShapePlan plan, SameDiff sd,
                                                   int deviceId, boolean logDecisions) {
        DynamicShapeSlot[] slots = plan.getSlots();
        int numSlots = slots.length;
        int[] slotDevices = new int[numSlots];
        for (int i = 0; i < numSlots; i++) {
            slotDevices[i] = deviceId;
        }

        long totalMem = ModelMemoryEstimator.estimateWeightMemory(sd);
        Map<Integer, Long> deviceEstimates = new HashMap<>();
        deviceEstimates.put(deviceId, totalMem);

        Map<String, Integer> constantDevices = new HashMap<>();
        for (SDVariable var : sd.variables()) {
            if (var.getVariableType() == VariableType.CONSTANT || var.getVariableType() == VariableType.VARIABLE) {
                Integer pinned = resolvePinnedDevice(sd, var.name());
                constantDevices.put(var.name(), pinned != null ? pinned : deviceId);
            }
        }

        if (logDecisions) {
            log.info("SINGLE_DEVICE placement: all {} slots on device {}, weight memory: {}MB",
                    numSlots, deviceId, totalMem / (1024 * 1024));
        }

        return new PlacementPlan(slotDevices, constantDevices, PlacementStrategy.SINGLE_DEVICE, deviceEstimates, true);
    }

    private static Map<String, Integer> buildConstantDeviceMap(SameDiff sd,
                                                                Map<String, Integer> variableToDevice,
                                                                int defaultDevice) {
        Map<String, Integer> constantDevices = new HashMap<>();
        for (SDVariable var : sd.variables()) {
            if (var.getVariableType() == VariableType.CONSTANT || var.getVariableType() == VariableType.VARIABLE) {
                Integer device = variableToDevice.get(var.name());
                if (device == null) {
                    device = resolvePinnedDevice(sd, var.name());
                }
                constantDevices.put(var.name(), device != null ? device : defaultDevice);
            }
        }
        return constantDevices;
    }

    private static Integer resolvePinnedDevice(SameDiff sd, String varName) {
        if (sd == null || varName == null) {
            return null;
        }
        DevicePinning pin = sd.getVariablePinning(varName);
        if (pin == null || pin.getPolicy() == null) {
            return null;
        }
        if (pin.getPolicy() == DevicePinPolicy.EXPLICIT && pin.getExplicitDeviceId() >= 0) {
            return pin.getExplicitDeviceId();
        }
        if (pin.getPolicy() == DevicePinPolicy.STICKY) {
            INDArray arr = sd.peekArrForVarName(varName);
            if (arr != null) {
                Integer dev = Nd4j.getAffinityManager().getDeviceForArray(arr);
                if (dev != null && dev >= 0) {
                    return dev;
                }
            }
        }
        return null;
    }

    private static PlacementPlan singleDevicePlan(int numSlots, int deviceId, PlacementStrategy strategy) {
        int[] slotDevices = new int[numSlots];
        for (int i = 0; i < numSlots; i++) slotDevices[i] = deviceId;
        Map<Integer, Long> estimates = new HashMap<>();
        estimates.put(deviceId, 0L);
        return new PlacementPlan(slotDevices, new HashMap<>(), strategy, estimates, true);
    }

    private DevicePlacementPlanner() {
        // Utility class
    }
}
