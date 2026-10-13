/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Sampled-token contract on the Vulkan decode loop ({@code VulkanDecodeTokenSampler} inside the
 * shared autoregressive_decode controller): a row with no unmasked column yields token id
 * {@code V}, and the loop treats it as the TERMINAL no-candidate signal - the CUDA reference's
 * {@code REQUIRE_TRUE} - before the id reaches the output buffer, a stop matcher,
 * {@code input_ids} or a gather. CPU/CUDA mirror:
 * {@code org.eclipse.deeplearning4j.llm.generation.TestSampledTokenNoCandidateTerminal}.
 *
 * <p>Typed ops come from {@link MultiBackendNativeOpsHolder#getOpsForDeviceType}; the suite
 * fails (not skips) when the active backend is not Vulkan.</p>
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan decode loop: fully masked row is the no-candidate terminal")
public class VulkanNoCandidateTerminalTest {
    private static final int BASE_TARGET_POSITION = 1;
    private static final int CACHE = 16;
    private static final int PROMPT_TOKEN = 1;
    private static final String NO_CANDIDATE = "Every logit in the row is masked";

    private static NativeOps nativeOps;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertNotNull(nativeOps, "No Vulkan NativeOps binding is registered; this suite must run on the Vulkan backend");
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "No Vulkan device enumerated; this suite must run on a Vulkan device");
        selection.activate();
    }

    @ParameterizedTest(name = "greedy, fully masked {0} row")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void greedyFullyMaskedRowIsTerminal(DataType dtype) {
        float[] row = new float[257];  // more than one 256-wide workgroup chunk
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dtype));
        row[200] = Float.NEGATIVE_INFINITY;
        assertNoCandidateTerminal(row, dtype, Case.greedy(),
                "Vulkan greedy over a fully masked " + dtype + " row must be the no-candidate terminal");
    }

    @ParameterizedTest(name = "sampling, fully masked {0} row")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void samplingFullyMaskedRowIsTerminal(DataType dtype) {
        float[] row = new float[300];
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dtype));
        assertNoCandidateTerminal(row, dtype, Case.sampling(),
                "Vulkan sampling over a fully masked " + dtype + " row must be the no-candidate terminal");
    }

    /** On-device stop suppression (decode-policy IArg tail) masks the only unmasked column. */
    @Test
    public void stopSuppressionLeavingNoCandidateIsTerminalGreedy() {
        float[] row = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 5.0f, Float.NEGATIVE_INFINITY};
        Case c = Case.greedy();
        c.stopIds = Set.of(2);
        c.minNewTokens = 2;
        assertNoCandidateTerminal(row, DataType.FLOAT, c,
                "Vulkan: suppressing the only unmasked (stop) column must be the no-candidate terminal");
    }

    @Test
    public void stopSuppressionLeavingNoCandidateIsTerminalSampling() {
        float[] row = {Float.NEGATIVE_INFINITY, 4.0f, Float.NEGATIVE_INFINITY, 4.0f};
        Case c = Case.sampling();
        c.stopIds = Set.of(1, 3);
        c.minNewTokens = 3;
        assertNoCandidateTerminal(row, DataType.FLOAT, c,
                "Vulkan: suppressing every unmasked (stop) column must be the no-candidate terminal");
    }

    /** Control: one value just above the dtype sentinel is a candidate and is selected. */
    @ParameterizedTest(name = "just above the {0} sentinel is a candidate")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void valueJustAboveSentinelIsSelected(DataType dtype) {
        float justAbove;
        switch (dtype) {
            case HALF: justAbove = -65472.0f; break;
            case BFLOAT16: justAbove = Float.intBitsToFloat(0xFF7E0000); break;
            default: justAbove = -Float.MAX_VALUE; break;
        }
        assertFalse(SampledTokenContract.isMasked(justAbove, dtype), "fixture: value must be unmasked");
        float[] row = new float[5];
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dtype));
        row[4] = justAbove;
        Case c = Case.greedy();
        c.maxNewTokens = 1;
        long[] tokens = runDecode(row, dtype, c);
        assertEquals(1, tokens.length);
        assertEquals(4, tokens[0], "the only unmasked " + dtype + " column must be selected");
    }

    private static final class Case {
        int maxNewTokens = 4;
        double temperature;
        int topK;
        int minNewTokens;
        long seed = 11L;
        Set<Integer> stopIds = Collections.emptySet();

        static Case greedy() { return new Case(); }

        static Case sampling() {
            Case c = new Case();
            c.temperature = 1.0;
            c.topK = 2;
            return c;
        }
    }

    private static void assertNoCandidateTerminal(float[] row, DataType dtype, Case c, String message) {
        RuntimeException thrown = assertThrows(RuntimeException.class, () -> runDecode(row, dtype, c), message);
        StringBuilder text = new StringBuilder();
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            text.append(cause.getMessage()).append(" | ");
        }
        assertTrue(text.toString().contains(NO_CANDIDATE), message + " - wrong failure: " + text);
    }

    private static long[] runDecode(float[] row, DataType dtype, Case c) {
        try (Plan plan = new Plan(row, dtype);
             INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
             INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
             INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_TARGET_POSITION, DataType.INT64)) {
            AutoregressiveDecode op = new AutoregressiveDecode(
                    embeddings, table, plan.input("ids"), plan.input("mask"), positions,
                    null, plan.executor.getNativePlanHandle(), plan.executor.getCachedOpContext(),
                    plan.executor.getCurrentPlan().getExternalInputKeys().length, plan.outputs.size(),
                    -1, -1, plan.ext("mask"), -1, plan.ext("ids"), plan.out("logits"),
                    -1, plan.ext("position"), plan.ext("cache_position"),
                    new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                    c.maxNewTokens, -1, 0, BASE_TARGET_POSITION,
                    c.temperature, c.topK, 0.0, 1.0, c.stopIds);
            op.withSamplingPolicy(0.0, 0.0, 0.0, c.minNewTokens, 0, c.seed);
            INDArray[] result = Nd4j.getExecutioner().exec(op);
            try {
                int count = (int) result[1].getLong(0);
                long[] tokens = new long[count];
                for (int s = 0; s < count; s++) tokens[s] = result[0].getLong(s);
                return tokens;
            } finally {
                for (INDArray array : result) array.close();
            }
        }
    }

    /** W=1 scalar target; logits are COMPUTED in {@code dtype} ({@code ids * 0 + constant}). */
    private static final class Plan implements AutoCloseable {
        private final SameDiff graph = SameDiff.create();
        private final Map<String, INDArray> inputs = new LinkedHashMap<>();
        private final List<String> outputs = new ArrayList<>();
        private final DynamicShapePlanExecutor executor;

        private Plan(float[] row, DataType dtype) {
            SDVariable ids = placeholder("ids", Nd4j.valueArrayOf(new long[]{1, 1}, PROMPT_TOKEN, DataType.INT64));
            output(ids.add("ids_echo", 1));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, 1, CACHE}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int k = 0; k < BASE_TARGET_POSITION; k++) mask.putScalar(new long[]{0, 0, 0, k}, 0);
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            SDVariable zero = ids.castTo(dtype).mul(0).reshape(1, 1, 1);
            SDVariable raw = zero.add(graph.constant(Nd4j.create(row.clone(), new long[]{1, 1, row.length}, dtype)));
            output(graph.reshape("logits", raw, 1, 1, row.length));
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) graph.output(inputs, outputs.toArray(new String[0]));
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertNotNull(executor.getNativePlanHandle());
            assertFalse(executor.getNativePlanHandle().isNull());
        }

        private SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            return graph.placeHolder(name, value.dataType(), value.shape());
        }
        private void output(SDVariable value) { outputs.add(value.name()); }
        private INDArray input(String name) { return inputs.get(name); }
        private int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "missing input " + name);
            return index;
        }
        private int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "missing output " + name);
            return index;
        }
        @Override public void close() { graph.close(); }
    }
}
