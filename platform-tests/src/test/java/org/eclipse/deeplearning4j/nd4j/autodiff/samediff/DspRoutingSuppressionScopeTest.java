/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutorTestAccess;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Every native DSP entry suppresses DeviceAwareOpExecutioner input re-routing from
 * external-input resolution through readback, and hands the caller back its own marker.
 *
 * <p>Inside a plan, placement belongs to the plan: a DeviceAware migrate of a plan-internal
 * buffer fights the plan's allocator and target-device caps. The public decode entry and the
 * test-access entry used to skip the suppression that only execute() applied, and execute()
 * cleared an enclosing caller's marker on the way out.</p>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@TestInstance(TestInstance.Lifecycle.PER_METHOD)
public class DspRoutingSuppressionScopeTest extends DspExtInputTestSupport {

    private static final int IN_DIM = 16;
    private static final int OUT_DIM = 8;

    private SameDiff sd;

    @AfterEach
    void cleanup() {
        DeviceAwareOpExecutioner.setDspRoutingSuppressed(false);
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    /** One native DSP entry point. */
    @FunctionalInterface
    private interface NativeEntry {
        Map<String, INDArray> run(DynamicShapePlanExecutor executor, DynamicShapePlan plan,
                                  Map<String, INDArray> placeholders);
    }

    /** Placeholder map that records the thread's routing-suppression state at every lookup. */
    private static final class RecordingPlaceholders extends LinkedHashMap<String, INDArray> {
        private final List<Boolean> suppressedAtLookup = new ArrayList<>();

        @Override
        public INDArray get(Object key) {
            suppressedAtLookup.add(DeviceAwareOpExecutioner.isDspRoutingSuppressed());
            return super.get(key);
        }

        @Override
        public boolean containsKey(Object key) {
            suppressedAtLookup.add(DeviceAwareOpExecutioner.isDspRoutingSuppressed());
            return super.containsKey(key);
        }
    }

    static Stream<Arguments> nativeEntries() {
        return Stream.of(
                Arguments.of("executeSteadyState",
                        (NativeEntry) (executor, plan, ph) -> executor.executeSteadyState(plan, ph)),
                Arguments.of("TestAccess.executeNative",
                        (NativeEntry) DynamicShapePlanExecutorTestAccess::executeNative),
                Arguments.of("execute",
                        (NativeEntry) (executor, plan, ph) -> executor.execute(plan, ph)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("nativeEntries")
    void nativeEntrySuppressesRoutingAndRestoresTheCallerMarker(String name, NativeEntry entry) {
        Nd4j.getRandom().setSeed(7);
        INDArray w = Transforms.abs(Nd4j.randn(DataType.FLOAT, IN_DIM, OUT_DIM)).addi(0.1f);
        INDArray b = Nd4j.rand(DataType.FLOAT, 1, OUT_DIM);
        INDArray x = Nd4j.rand(DataType.FLOAT, 1, IN_DIM);
        INDArray expected = x.mmul(w).addiRowVector(b);
        sd = buildSinglePlaceholder(IN_DIM, OUT_DIM, w, b);
        configureMode(sd, GraphExecutionMode.AUTO);
        warmup(sd, singlePh("x", x), "out", 12);

        DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
        assertNotNull(executor, "warmup must run through the DSP executor");
        DynamicShapePlan plan = executor.getCurrentPlan();
        assertNotNull(plan, "warmup must leave the executor configured with its plan");

        for (boolean callerSuppressed : new boolean[]{false, true}) {
            String label = name + (callerSuppressed ? " under a caller's suppression" : "");
            DeviceAwareOpExecutioner.setDspRoutingSuppressed(callerSuppressed);
            try {
                RecordingPlaceholders placeholders = new RecordingPlaceholders();
                placeholders.put("x", x);
                Map<String, INDArray> outputs = entry.run(executor, plan, placeholders);
                try {
                    assertFalse(placeholders.suppressedAtLookup.isEmpty(),
                            label + " never resolved its placeholder");
                    assertFalse(placeholders.suppressedAtLookup.contains(Boolean.FALSE),
                            label + " resolved its placeholder with DeviceAware re-routing enabled: "
                                    + placeholders.suppressedAtLookup);
                    assertEquals(callerSuppressed, DeviceAwareOpExecutioner.isDspRoutingSuppressed(),
                            label + " must hand the caller back its own suppression marker");
                    assertTrue(expected.equalsWithEps(outputs.get("out"), 1e-4),
                            label + ": expected " + expected + " but got " + outputs.get("out"));
                } finally {
                    outputs.values().forEach(SameDiffMemoryUtils::safeClose);
                }
            } finally {
                DeviceAwareOpExecutioner.setDspRoutingSuppressed(false);
            }
        }
        log.info("[ROUTING_SUPPRESSION] {} suppressed placeholder resolution and restored the caller marker", name);
    }
}
