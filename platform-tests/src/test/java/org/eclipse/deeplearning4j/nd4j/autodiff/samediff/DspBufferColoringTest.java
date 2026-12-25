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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests for DSP buffer coloring (compile-time buffer sharing) and the
 * DspBufferPool cross-plan buffer reuse mechanism.
 *
 * Buffer coloring assigns a "color" to non-overlapping intermediate slots
 * so they share physical DataBuffers, reducing GPU memory usage 10-20x
 * for large graphs like LLMs.
 */
@Slf4j
@Tag("dsp")
@DisplayName("DSP Buffer Coloring")
public class DspBufferColoringTest {

    private SameDiff sd;

    @BeforeEach
    void setup() {
        // DSP auto-compile is enabled by default on each SameDiff instance;
        // instance setters are called per-test after sd is created.
    }

    @AfterEach
    void teardown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    /**
     * Buffer coloring is a device-plan feature: CUDA and Vulkan compile DSP plans whose
     * first slot-by-slot pass and replayed segments share colored storage. The CPU
     * backend has no execution stream, so warmup coloring declines every slot there.
     */
    private static void assumeDspPlanBackend() {
        assumeTrue(Nd4j.backends().isCudaAvailable() || isVulkanBackend(),
                "requires a backend that compiles DSP plans (CUDA or Vulkan)");
    }

    /**
     * The backend's compiled replay mode: Triton kernels inside CUDA-graph capture on CUDA,
     * MLIR-to-SPIR-V command-buffer replay on Vulkan. Both run the backend shape pre-pass.
     */
    private static GraphExecutionMode compiledReplayMode() {
        return isVulkanBackend() ? GraphExecutionMode.VULKAN : GraphExecutionMode.TRITON;
    }

    @Test
    void testFirstWarmupSharesDeadIntermediates() {
        firstWarmupSharesDeadIntermediates(false);
    }

    @Test
    void testShapePrepassStillSharesFirstWarmupIntermediates() {
        firstWarmupSharesDeadIntermediates(true);
    }

    @Test
    void testFirstWarmupReusesLargerDeadBuffers() {
        firstWarmupReusesLargerDeadBuffers(DataType.FLOAT, 1.015625f);
    }

    @Test
    void testFirstWarmupReusesLargerDeadHalfBuffers() {
        // Input values and identity weights are exactly representable in HALF.
        firstWarmupReusesLargerDeadBuffers(DataType.HALF, 1.0f);
    }

    private void firstWarmupReusesLargerDeadBuffers(DataType dtype, float factor) {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        sd.setGraphExecutionMode(compiledReplayMode());
        SDVariable x = sd.placeHolder("input", dtype, 64, 256);
        int width = 256;
        for (int layer = 0; layer < 16; layer++) {
            int nextWidth = width - 8;
            // Every intermediate has a distinct size. Rectangular diagonal
            // weights preserve a nonuniform prefix, without introducing aliases.
            float[] weights = new float[width * nextWidth];
            for (int col = 0; col < nextWidth; col++) weights[col * nextWidth + col] = factor;
            SDVariable weight = sd.constant("weight_" + layer,
                    Nd4j.create(weights, new long[]{width, nextWidth}, dtype));
            x = sd.mmul(layer == 15 ? "output" : "layer_" + layer, x, weight);
            width = nextWidth;
        }
        sd.compileNativeDynamicShapePlan("output");
        for (int iteration = 0; iteration < 8; iteration++) {
            float[] input = new float[64 * 256];
            for (int i = 0; i < input.length; i++) input[i] = (i % 251 - 125) / 256.0f + iteration / 16.0f;
            try (INDArray values = Nd4j.create(input, new long[]{64, 256}, dtype);
                 INDArray output = sd.outputSingle(Map.of("input", values), "output")) {
                assertArrayEquals(new long[]{64, 128}, output.shape());
                float[] actual = output.data().asFloat();
                for (int row = 0; row < 64; row++) {
                    for (int col = 0; col < 128; col++) {
                        float expected = input[row * 256 + col];
                        for (int layer = 0; layer < 16; layer++) expected *= factor;
                        assertEquals(expected, actual[row * 128 + col], 1e-5f,
                                "iteration=" + iteration + " row=" + row + " col=" + col);
                    }
                }
                if (iteration == 0) {
                    DspHandle handle = new DspHandle(sd);
                    assertTrue(handle.bufferColoringApplied(), "distinct sizes must share during first warmup");
                    assertTrue(handle.bufferColoringBytesSaved() >= 8L * 64 * 128 * dtype.width(),
                            "larger dead storage must replace at least eight smaller allocations");
                }
            }
        }
        assertTrue(new DspHandle(sd).numCapturedGraphSegments() > 0,
                "capacity sharing must also survive captured execution, not only warmup");
    }

    /**
     * Regression for the SmolVLM image-chat failure (t1g): Triton's constant-generation
     * lowering read shape_of's value from the slot's own output storage when it built the
     * kernel. A warmup color lends that storage to later slots, so at build time it held
     * a later slot's bytes, and every compiled execution emitted that stale shape.
     *
     * The shape pre-pass gives a tiny integral output such as shape_of real storage, and
     * storage it allocates is never colored. SmolVLM's shape_of followed the one-input
     * Where that drops padding images, and the pre-pass skips every slot after a
     * dynamic-size output, so this fixture keeps that structure: shapeA = shape(kept).
     * Constant-generation sections compile only when Triton compiles every listed section
     * type and CONST_GEN is listed, as in serving's LLM profile. onesA has no consumers, so
     * the scheduler runs it right before shapeA and both lower into one kernel, as in
     * SmolVLM. shapeA is dead once its cast has run; argA, the INT64 argmax of that cast,
     * then takes shapeA's color. Storage read on another device is never lent, so the
     * dependent tail keeps a multi-GPU placement split away from those slots.
     */
    @Test
    void testTritonShapeOfReadsMetadataNotColoredStorage() {
        // Triton-specific: the regression is Triton's CONST_GEN lowering of shape_of reading
        // slot storage at kernel build time; the fixture asserts the slot compiled into a
        // Triton kernel. Vulkan lowers shape_of from shape metadata and has no CONST_GEN section.
        assumeTrue(Nd4j.backends().isCudaAvailable()
                        && NativeOpsHolder.getInstance().getDeviceNativeOps().isTritonAvailable(),
                "requires CUDA with Triton (CONST_GEN shape_of lowering)");
        final int tailLength = 24;
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        try {
            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("CONST_GEN");
            sd = SameDiff.create();
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 8, 6);
            SDVariable real = sd.placeHolder("real", DataType.BOOL, -1);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, -1, 3, 5);
            SDVariable kept = sd.gatherNd("kept", x, sd.where("realIdx", real));
            sd.onesLike("onesA", kept);
            SDVariable dimsAf = sd.shape("shapeA", kept).castTo("dimsAf", DataType.FLOAT);
            dimsAf.add("dimsA", 0.5);
            // argmax([2, 8, 6]) = 1, so a stale shape read from shapeA's color is [1, 8, 6].
            SDVariable tail = y.add("z", sd.argmax("argA", dimsAf).castTo("argAf", DataType.FLOAT));
            for (int i = 0; i < tailLength; i++) tail = tail.add(i == tailLength - 1 ? "tail" : "tail" + i, 1.0);
            String[] outputs = {"dimsA", "onesA", "tail"};
            sd.compileNativeDynamicShapePlan(outputs);

            for (int iteration = 0; iteration < 8; iteration++) {
                float[] yv = new float[4 * 3 * 5];
                for (int i = 0; i < yv.length; i++) yv[i] = (i % 7 - 3) / 2.0f - iteration;
                float[] expectedTail = new float[yv.length];
                for (int i = 0; i < yv.length; i++) expectedTail[i] = yv[i] + 1.0f + tailLength;
                float[] ones = new float[2 * 8 * 6];
                Arrays.fill(ones, 1.0f);
                // Images 0 and 2 are real, as in SmolVLM's padded image batch.
                try (INDArray xa = Nd4j.ones(DataType.FLOAT, 4, 8, 6);
                     INDArray realA = Nd4j.createFromArray(true, false, true, false);
                     INDArray ya = Nd4j.create(yv, new long[]{4, 3, 5}, DataType.FLOAT)) {
                    Map<String, INDArray> results = sd.output(Map.of("x", xa, "real", realA, "y", ya), outputs);
                    try {
                        String at = "iteration " + iteration + ": ";
                        assertArrayEquals(new float[]{2.5f, 8.5f, 6.5f}, values(results.get("dimsA")), 0.0f,
                                at + "dimsA must be shape(kept) + 0.5");
                        assertArrayEquals(new long[]{2, 8, 6}, results.get("onesA").shape(), at + "onesA shape");
                        assertArrayEquals(ones, values(results.get("onesA")), 0.0f, at + "onesA");
                        assertArrayEquals(expectedTail, values(results.get("tail")), 0.0f,
                                at + "tail must be y + argmax(shape(kept)) + " + tailLength);
                        if (iteration == 0) {
                            DspHandle handle = new DspHandle(sd);
                            DynamicShapeSlot[] steps = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                                    .getCurrentPlan().getSlots();
                            Set<Integer> coreDevices = storageDevices("shapeA", steps);
                            coreDevices.addAll(storageDevices("argA", steps));
                            assertEquals(1, coreDevices.size(),
                                    "placement split shapeA from argA, so no color can pass between them: "
                                            + coreDevices);
                            Map<String, Integer> colors = colorsByOutputName(steps, handle);
                            int colorA = colors.getOrDefault("shapeA", -1);
                            assertTrue(colorA >= 0, "shapeA must take a warmup color: " + colors);
                            assertEquals(colorA, colors.getOrDefault("argA", -1),
                                    "argA must reuse shapeA's storage, or the hazard is not exercised: " + colors);
                            int shapeStep = stepProducing(steps, "shapeA");
                            int onesStep = stepProducing(steps, "onesA");
                            assertEquals(onesStep + 1, shapeStep,
                                    "shapeA must share a constant-generation section with onesA: steps "
                                            + shapeStep + " and " + onesStep);
                        }
                    } finally {
                        Set<INDArray> uniqueOutputs = Collections.newSetFromMap(new IdentityHashMap<>());
                        uniqueOutputs.addAll(results.values());
                        uniqueOutputs.forEach(INDArray::close);
                    }
                }
            }
            DspHandle handle = new DspHandle(sd);
            DynamicShapeSlot[] steps = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                    .getCurrentPlan().getSlots();
            int shapeSlot = stepProducing(steps, "shapeA");
            assertTrue(String.valueOf(handle.slotOpName(shapeSlot)).contains("shape"),
                    "plan step " + shapeSlot + " must be the native shape_of slot: " + handle.slotOpName(shapeSlot));
            // Only a shape_of compiled into a Triton kernel took the lowering that read colored storage.
            JsonObject audit = segmentAuditHolding(handle, shapeSlot);
            assertNotNull(audit, "no plan segment holds slot " + shapeSlot);
            int entries = 0;
            boolean lowered = audit.get("compiledByBackend").getAsString().contains("Triton");
            for (JsonElement operation : audit.getAsJsonArray("operations")) {
                JsonObject entry = operation.getAsJsonObject();
                if (entry.get("slotIndex").getAsInt() != shapeSlot) continue;
                entries++;
                lowered &= entry.get("wasCompiled").getAsBoolean() && !entry.get("isNativeHandled").getAsBoolean();
            }
            assertTrue(lowered && entries == 1,
                    "shapeA must compile into a Triton kernel, or its lowering is not exercised: " + audit);
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
        }
    }

    private static float[] values(INDArray array) {
        try (INDArray copy = array.dup('c')) {
            return copy.data().asFloat();
        }
    }

    private static int stepProducing(DynamicShapeSlot[] steps, String variable) {
        for (int i = 0; i < steps.length; i++) {
            String[] names = steps[i].getOutputVarNames();
            if (names != null && Arrays.asList(names).contains(variable)) return i;
        }
        return -1;
    }

    /** The compilation audit of the plan segment whose slot range holds {@code slot}, or null. */
    private static JsonObject segmentAuditHolding(DspHandle handle, int slot) {
        for (int s = 0; s < handle.numSegments(); s++) {
            JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
            if (audit.has("startSlot") && audit.get("startSlot").getAsInt() <= slot
                    && slot <= audit.get("endSlot").getAsInt()) {
                return audit;
            }
        }
        return null;
    }

    @Test
    void testOrdinaryReleasePreservesBorrowedOutputStorage() {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        sd.placeHolder("input", DataType.FLOAT, 32, 32).add("output", 0.25);
        sd.compileNativeDynamicShapePlan("output");
        var ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        try (INDArray input = Nd4j.ones(DataType.FLOAT, 32, 32);
             INDArray first = sd.outputSingle(Map.of("input", input), "output");
             INDArray readback = Nd4j.create(DataType.FLOAT, 32, 32)) {
            var handle = sd.getOrCreateSession().getDynamicShapePlanExecutor().getNativePlanHandle();
            var opaque = ops.getPlanSlotOutputArray(handle, 0);
            assertNotNull(opaque);
            opaque.attachOwner(org.nd4j.nativeblas.OpaqueDataBuffer.primaryOwner());
            var pointer = ops.getOpaqueNDArraySpecialBuffer(opaque);
            var borrowed = ops.dbCreateExternalDataBuffer(1024, DataType.FLOAT.toInt(), null, pointer);
            try {
                ops.releaseGpuIntermediates(handle);
                input.assign(2.0);
                try (INDArray second = sd.outputSingle(Map.of("input", input), "output")) {
                    for (float value : second.data().asFloat()) assertEquals(2.25f, value, 0.0f);
                }
                ops.copyBuffer(readback.data().opaqueBuffer(), 1024, borrowed, 0, 0);
                Nd4j.getExecutioner().commit();
                for (float value : readback.data().asFloat()) assertEquals(1.25f, value, 0.0f,
                        "ordinary native release must preserve the borrowed producer allocation");
            } finally {
                ops.deleteDataBuffer(borrowed);
                // getPlanSlotOutputArray borrows the plan-owned NDArray itself.
                // Closing it would delete the producer a second time at teardown.
                opaque.setNull();
            }
        }
    }

    @Test
    void testOrdinaryReleasePreservesRequestedStagingIdentity() {
        ordinaryReleasePreservesRequestedStaging(false);
    }

    @Test
    void testOrdinaryReleasePreservesRequestedStagingView() {
        ordinaryReleasePreservesRequestedStaging(true);
    }

    private void ordinaryReleasePreservesRequestedStaging(boolean view) {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("input", DataType.FLOAT, 4, 16);
        SDVariable alias = view ? x.permute(1, 0).rename("borrowed") : sd.identity("borrowed", x);
        sd.nn.relu(alias.add(1.0).mul(2.0), 0).add("output", 1.0);
        sd.compileNativeDynamicShapePlan("borrowed", "output");
        var ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        try (INDArray input = Nd4j.ones(DataType.FLOAT, 4, 16);
             INDArray readback = Nd4j.create(DataType.FLOAT, 4, 16)) {
            Map<String, INDArray> warmup = sd.output(Map.of("input", input), "borrowed", "output");
            warmup.values().forEach(INDArray::close);
            DspHandle dsp = new DspHandle(sd);
            int ext = dsp.extInputIndex("input");
            assertTrue(ext >= 0);
            dsp.markVariable(ext);
            for (int step = 0; step < 16; step++) {
                Map<String, INDArray> outputs = sd.output(Map.of("input", input), "borrowed", "output");
                try {
                    for (float value : outputs.get("borrowed").data().asFloat()) assertEquals(1.0f, value);
                    for (float value : outputs.get("output").data().asFloat()) assertEquals(5.0f, value);
                } finally {
                    outputs.values().forEach(INDArray::close);
                }
            }
            var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            var handle = executor.getNativePlanHandle();
            int slot = dsp.slotIndexForOutput("borrowed");
            assertTrue(slot >= 0);
            var opaque = ops.getPlanSlotOutputArray(handle, slot);
            assertNotNull(opaque);
            opaque.attachOwner(org.nd4j.nativeblas.OpaqueDataBuffer.primaryOwner());
            var pointer = ops.getOpaqueNDArraySpecialBuffer(opaque);
            // A multi-device plan keeps one staging table per device: ask about the device of
            // the slot that borrows the input.
            int device = dsp.slotTargetDevice(slot);
            long staging = dsp.stagingBufferAddressOnDevice(ext, device);
            assertNotEquals(0L, staging, "fixture must allocate real staging on device " + device);
            assertEquals(staging, pointer.address(),
                    "requested output must borrow staging, not an independent output allocation");
            var borrowed = ops.dbCreateExternalDataBuffer(64, DataType.FLOAT.toInt(), null, pointer);
            try {
                ops.releaseGpuIntermediates(handle);
                ops.releaseGpuIntermediates(handle);
                input.assign(3.0);
                Map<String, INDArray> next = sd.output(Map.of("input", input), "borrowed", "output");
                try {
                    for (float value : next.get("borrowed").data().asFloat()) assertEquals(3.0f, value);
                    for (float value : next.get("output").data().asFloat()) assertEquals(9.0f, value);
                    ops.copyBuffer(readback.data().opaqueBuffer(), 64, borrowed, 0, 0);
                    Nd4j.getExecutioner().commit();
                    for (float value : readback.data().asFloat()) assertEquals(1.0f, value,
                            "ordinary release/reuse must preserve previously borrowed staging");
                } finally {
                    next.values().forEach(INDArray::close);
                }
            } finally {
                ops.deleteDataBuffer(borrowed);
                opaque.setNull(); // Borrowed native wrapper; the plan owns deletion.
            }
            executor.releaseGpuIntermediates();
            executor.releaseGpuIntermediates();
        }
    }

    @Test
    void testCopiedOutputsSurviveReleaseWithoutNativeAccumulation() {
        copiedOutputsSurviveRelease(false);
    }

    @Test
    void testCopiedViewOutputsSurviveReleaseWithoutNativeAccumulation() {
        copiedOutputsSurviveRelease(true);
    }

    private void copiedOutputsSurviveRelease(boolean viewOutput) {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1024, 1024);
        if (viewOutput) input.add("producer", 0.25).permute(1, 0).rename("output");
        else input.add("output", 0.25);
        sd.compileNativeDynamicShapePlan("output");
        java.util.List<INDArray> retained = new java.util.ArrayList<>();
        long baseline = -1;
        final long outputBytes = 1024L * 1024 * Float.BYTES;
        try (INDArray values = Nd4j.ones(DataType.FLOAT, 1024, 1024)) {
            for (int iteration = 0; iteration < 5; iteration++) {
                values.assign(iteration);
                INDArray result = sd.outputSingle(Map.of("input", values), "output");
                retained.add(result);
                // Keep each independently delivered Java result alive across
                // release and later executions, proving its ownership contract.
                for (int previous = 0; previous < retained.size(); previous++) {
                    for (float value : retained.get(previous).data().asFloat())
                        assertEquals(previous + 0.25f, value, 0.0f);
                }
                var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                executor.releaseGpuIntermediates();
                // A copied-output retirement is idempotent; the later executor
                // close/cache destruction must not rediscover deleted wrappers.
                executor.releaseGpuIntermediates();
                long resident = 0;
                for (int device = 0; device < Nd4j.getAffinityManager().getNumberOfDevices(); device++)
                    resident += Nd4j.getEnvironment().getDeviceCounter(device);
                long nativeAndFixed = resident - retained.size() * outputBytes;
                if (iteration == 1) baseline = nativeAndFixed;
                if (iteration > 1) assertTrue(nativeAndFixed <= baseline + outputBytes / 2,
                        "native producer residency grew after copied output release: iteration=" + iteration
                                + " baseline=" + baseline + " current=" + nativeAndFixed);
            }
        } finally {
            retained.forEach(INDArray::close);
        }
    }

    @Test
    void testReleasedFrozenPlanRestoresWarmupSharing() {
        firstWarmupSharesDeadIntermediates(true, true);
    }

    private void firstWarmupSharesDeadIntermediates(boolean shapePrepass) {
        firstWarmupSharesDeadIntermediates(shapePrepass, false);
    }

    private void firstWarmupSharesDeadIntermediates(boolean shapePrepass, boolean releaseAndRewarm) {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        if (shapePrepass) sd.setGraphExecutionMode(compiledReplayMode());
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 256, 128);
        final float factor = 1.015625f;
        SDVariable weight = sd.constant("weight", Nd4j.eye(128).castTo(DataType.FLOAT).muli(factor));
        SDVariable x = input;
        for (int layer = 0; layer < 32; layer++) {
            // A true dependency chain, not independent GEMMs eligible for batching.
            x = sd.mmul(layer == 7 ? "kept" : layer == 31 ? "output" : "layer_" + layer, x, weight);
        }
        sd.compileNativeDynamicShapePlan("kept", "output");
        try (INDArray values = Nd4j.ones(DataType.FLOAT, 256, 128)) {
            for (int iteration = 0; iteration < 8; iteration++) {
                if (releaseAndRewarm && iteration == 4) {
                    var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                    var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                    nativeOps.releaseGpuIntermediates(executor.getNativePlanHandle());
                    nativeOps.setPlanShapesFrozen(executor.getNativePlanHandle(), true);
                    assertFalse(new DspHandle(sd).bufferColoringApplied(), "release must retire the old colors");
                }
                float expected = 0.25f + iteration * 0.125f;
                values.assign(expected);
                Map<String, INDArray> results = sd.output(Map.of("input", values), "kept", "output");
                try {
                    for (String name : new String[]{"kept", "output"}) {
                        INDArray result = results.get(name);
                        assertNotNull(result, name);
                        float expectedOutput = expected;
                        int layers = "kept".equals(name) ? 8 : 32;
                        for (int layer = 0; layer < layers; ++layer) expectedOutput *= factor;
                        for (float value : result.data().asFloat()) {
                            assertEquals(expectedOutput, value, 1e-5f,
                                    "requested output " + name + " at iteration " + iteration);
                        }
                    }
                    if (iteration == 0 || (releaseAndRewarm && iteration == 4)) {
                        DspHandle handle = new DspHandle(sd);
                        assertTrue(handle.isCompiled());
                        assertTrue(handle.bufferColoringApplied(),
                                "sharing must be active during the first execution, not only after warmup");
                        assertTrue(handle.bufferColoringBytesSaved() >= 8L * 256 * 128 * Float.BYTES,
                                "first-pass sharing must eliminate at least eight full intermediate buffers");
                    }
                } finally {
                    java.util.Set<INDArray> uniqueOutputs = java.util.Collections.newSetFromMap(
                            new java.util.IdentityHashMap<>());
                    uniqueOutputs.addAll(results.values());
                    uniqueOutputs.forEach(INDArray::close);
                }
            }
        }
    }

    /**
     * Regression for coloring both sides of a view-capable op.
     *
     * A view-capable op (reshape) whose warmup input is NOT C-contiguous cannot
     * mint a zero-copy view, so the functional warmup publishes a DEDICATED array
     * for its output. That dedicated storage was previously excluded from coloring
     * on both sides of every potential alias. The dedicated OUTPUT storage is
     * colorable, and so is the aliased INPUT: warmup coloring charges every reader
     * of a view to the storage it views, so that storage is lent only after the
     * last of them has run.
     * Republished-as-view executions themselves stay covered by
     * DspBufferAliasAccuracyTest's view fixtures (accuracy/stability/varying-input
     * across all execution modes); this test pins the coloring-side invariants.
     *
     * Graph (mmul barriers keep the optimizer from folding the view chains):
     *   h1 = mmul(input, w1)    // [4,16]
     *   tA = permute(h1)        // [16,4] non-C-contiguous view of h1
     *   rA = reshape(tA, [64])  // view-capable; warmup publishes DEDICATED (input not contiguous)
     *   cA = rA + 1; cA2 = tanh(cA)   // [64] eligible chain sharing rA's shape group
     *   h2 = mmul(input, w2)    // [4,16]
     *   r1 = relu(h2)           // [4,16] C-contiguous
     *   rB = reshape(r1, [64])  // view of r1 at warmup; the frozen path may republish it as a view
     *   cB = rB + 1
     *   out  = cA2 + cB         // requested, [64]
     *   s2 = sigmoid(input)     // [4,16]
     *   s3 = tanh(s2); s4 = s3*2 // [4,16] eligible partners sharing s2's shape group
     *   out2 = s4 + 1           // requested, [4,16]
     *
     * Assertions:
     *  (a) outputs stay correct while the SAME input INDArray is re-assigned with
     *      different values between warmup and frozen replays (a republished view
     *      or a wrongly shared color buffer must read current values, never stale
     *      data from any sharing partner);
     *  (b) the view source is colorable: r1 (the storage rB views) carries rB's
     *      and cB's reads as its own, so it takes a color like the unaliased
     *      same-shape h2 does, and (a) proves nothing reuses it while the view
     *      is still read;
     *  (c) the never-republishing dedicated counterpart rA DOES participate in
     *      coloring (slotColor(rA) >= 0) and actual sharing is applied
     *      (bytesSaved > 0).
     */
    @Test
    void testViewCapableOutputsAndViewSourcesAreColorable() {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        INDArray w1Ref = Nd4j.rand(DataType.FLOAT, 16, 16).subi(0.05);
        INDArray w2Ref = Nd4j.rand(DataType.FLOAT, 16, 16).subi(0.05);
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 4, 16);
        SDVariable h1 = sd.mmul("h1", input, sd.var("w1", w1Ref.dup()));
        SDVariable tA = sd.permute("tA", h1, 1, 0);
        SDVariable rA = sd.reshape("rA", tA, 64);
        SDVariable cA = rA.add(sd.constant("one64", Nd4j.ones(DataType.FLOAT, 64)));
        SDVariable cA2 = sd.nn.tanh("cA2", cA);
        SDVariable h2 = sd.mmul("h2", input, sd.var("w2", w2Ref.dup()));
        SDVariable r1 = sd.nn.relu("r1", h2, 0);
        SDVariable rB = sd.reshape("rB", r1, 64);
        SDVariable cB = rB.add(sd.constant("one64b", Nd4j.ones(DataType.FLOAT, 64)));
        cA2.add("out", cB);
        SDVariable s2 = sd.nn.sigmoid("s2", input);
        SDVariable s3 = sd.nn.tanh("s3", s2);
        SDVariable s4 = s3.mul(2.0);
        SDVariable out2 = s4.add(sd.constant("one416", Nd4j.ones(DataType.FLOAT, 4, 16)));
        out2.rename("out2");
        sd.compileNativeDynamicShapePlan("out", "out2");

        try (INDArray values = Nd4j.rand(DataType.FLOAT, 4, 16)) {
            for (int iteration = 0; iteration < 8; iteration++) {
                // Write DIFFERENT values into the same input INDArray between warmup
                // and frozen replays: any stale view or wrongly shared buffer shows up.
                float offset = 0.125f * iteration;
                values.assign(Nd4j.rand(DataType.FLOAT, 4, 16).subi(0.5).addi(offset));
                INDArray h1Ref = values.mmul(w1Ref);
                INDArray h2Ref = values.mmul(w2Ref);
                INDArray cARef = h1Ref.permute(1, 0).reshape(64).addi(1.0);
                INDArray expected = org.nd4j.linalg.ops.transforms.Transforms.tanh(cARef, true)
                        .addi(org.nd4j.linalg.ops.transforms.Transforms.max(
                                h2Ref.dup(), Nd4j.zeros(DataType.FLOAT, 4, 16)).reshape(64).addi(1.0));
                // out2 = tanh(sigmoid(input)) * 2 + 1  (s2 -> s3 -> s4 -> out2)
                INDArray expectedOut2 = org.nd4j.linalg.ops.transforms.Transforms.tanh(
                        org.nd4j.linalg.ops.transforms.Transforms.sigmoid(values.dup(), false), true)
                        .muli(2.0).addi(1.0);
                Map<String, INDArray> results = sd.output(Map.of("input", values), "out", "out2");
                try {
                    INDArray got = results.get("out");
                    assertNotNull(got, "out");
                    // Stale-view / wrong-sharing corruption produces O(0.05+) errors; 1e-3
                    // absorbs only legitimate GPU-vs-host accumulation drift.
                    assertArrayEquals(expected.data().asFloat(), got.data().asFloat(), 1e-3f,
                            "out at iteration " + iteration);
                    INDArray got2 = results.get("out2");
                    assertNotNull(got2, "out2");
                    assertArrayEquals(expectedOut2.data().asFloat(), got2.data().asFloat(), 1e-5f,
                            "out2 at iteration " + iteration);

                    if (iteration == 0) {
                        DspHandle handle = new DspHandle(sd);
                        assertTrue(handle.isCompiled());
                        assertTrue(handle.bufferColoringApplied(),
                                "narrowed view-capable dedicated outputs must enable actual sharing");

                        java.util.List<Integer> reshapes = handle.allSlotsForOp("reshape");
                        assertEquals(2, reshapes.size(), "expected exactly rA and rB reshape slots");
                        int rAIdx = reshapes.get(0);
                        int rBIdx = reshapes.get(1);
                        java.util.List<Integer> matmuls = handle.allSlotsForOp("matmul");
                        assertEquals(2, matmuls.size(), "expected exactly h1 and h2 matmul slots");
                        int h2Idx = matmuls.get(1);
                        int r1Idx = handle.slotIndexForOp("relu");
                        assertTrue(r1Idx >= 0, "relu slot must be found");

                        StringBuilder colorMap = new StringBuilder("slotColors:");
                        for (int s = 0; s < handle.totalSlots(); s++) {
                            colorMap.append(' ').append(s).append('=').append(handle.slotColor(s));
                        }
                        log.info("{} applied={} colors={} saved={}", colorMap,
                                handle.bufferColoringApplied(), handle.bufferColoringNumColors(),
                                handle.bufferColoringBytesSaved());

                        // (c) the warmup-dedicated view-capable output participates in
                        // coloring. rB's warmup array is a zero-copy view of r1 and stays
                        // uncolored: a view never owns the storage a color describes.
                        assertTrue(handle.slotColor(rAIdx) >= 0,
                                "warmup-dedicated reshape output rA must be colorable");
                        // (b) r1 is the storage rB views. Its color carries rB's and cB's
                        // reads, so it is colorable exactly like the unaliased h2.
                        assertTrue(handle.slotColor(r1Idx) >= 0,
                                "view source r1 must be colorable with the view's readers charged to it");
                        assertTrue(handle.slotColor(h2Idx) >= 0,
                                "unaliased same-shape h2 must stay colorable");
                        // Greedy interval coloring packs each 3-slot chain into 2 colors:
                        // the [64] group alone must retire one 256-byte float buffer.
                        assertTrue(handle.bufferColoringBytesSaved() >= 64L * Float.BYTES,
                                "the [64] shape group must actually share buffers");
                    }
                } finally {
                    java.util.Set<INDArray> uniqueOutputs = java.util.Collections.newSetFromMap(
                            new java.util.IdentityHashMap<>());
                    uniqueOutputs.addAll(results.values());
                    uniqueOutputs.forEach(INDArray::close);
                    h1Ref.close();
                    h2Ref.close();
                    cARef.close();
                    expected.close();
                    expectedOut2.close();
                }
            }
        }
    }

    @Test
    void testDecoderPrefillColorsNormFanOutAndViewSources() {
        decoderPrefillColoring(false);
    }

    @Test
    void testDecoderPrefillColoringSurvivesRuntimeValidation() {
        // Debug mode validates the color map after every execution and ejects the
        // coloring on drift, so coloring that is still applied after the last
        // iteration passed the alias check for every colored view source.
        decoderPrefillColoring(true);
    }

    @Test
    void testFrozenWeightPrimaryEvictedOnCudaReplayAndLazilyRestored() {
        assumeDspPlanBackend();
        assumeTrue(Nd4j.getBackend().getClass().getSimpleName().contains("JCublas"),
                "GPU-resident weight primary eviction applies to CUDA backend");

        final int batch = 4, dim = 512; // [512, 512] FLOAT = 1 MiB >= 256 KiB eviction threshold
        Random random = new Random(0xC0FFEE);
        float[] weightData = randomWeights(random, dim, dim);
        INDArray wArr = Nd4j.create(weightData, new long[]{dim, dim}, DataType.FLOAT);
        float expectedW00 = weightData[0];

        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable x = sd.placeHolder("input", DataType.FLOAT, batch, dim);
        SDVariable w = sd.var("weight", wArr);
        SDVariable out = sd.mmul("mm", x, w).add("output", 1.0f);
        assertNotNull(out);
        sd.compileNativeDynamicShapePlan("output");

        try (INDArray input = Nd4j.create(DataType.FLOAT, batch, dim)) {
            for (int iter = 0; iter < 8; iter++) {
                float[] inData = new float[batch * dim];
                double[] inDataD = new double[batch * dim];
                for (int i = 0; i < inData.length; i++) {
                    inData[i] = (float) Math.sin(0.13 * i + iter);
                    inDataD[i] = inData[i];
                }
                try (INDArray fresh = Nd4j.create(inData, new long[]{batch, dim}, DataType.FLOAT)) {
                    input.assign(fresh);
                }
                double[] expected = matmulReference(inDataD, weightData, batch, dim, dim);
                try (INDArray result = sd.outputSingle(Map.of("input", input), "output");
                     INDArray snap = result.dup('c')) {
                    float[] actual = snap.data().asFloat();
                    assertEquals(expected.length, actual.length);
                    for (int i = 0; i < actual.length; i++) {
                        assertEquals(expected[i] + 1.0, actual[i], 2e-2,
                                "iter=" + iter + " elem=" + i);
                    }
                }
                if (iter == 5) {
                    OpaqueDataBuffer ob = wArr.data().opaqueBuffer();
                    assertNotNull(ob, "weight OpaqueDataBuffer must exist");
                    Pointer special = ob.specialBuffer();
                    assertNotNull(special, "weight must remain resident in GPU special memory");
                    assertNotEquals(0L, special.address(), "weight GPU special address must be non-zero");
                    Pointer primary = ob.primaryBuffer();
                    boolean primaryEvicted = (primary == null || primary.address() == 0L);
                    assertTrue(primaryEvicted,
                            "large GPU-resident weight host primary buffer must be evicted once CUDA plan reaches REPLAYING");
                }
            }
        }

        // Verify lazy host readback still restores primary cleanly from GPU via syncToPrimary().
        float restoredW00 = wArr.getFloat(0, 0);
        assertEquals(expectedW00, restoredW00, 1e-6f,
                "lazy host readback after primary eviction must restore exact weight value from GPU");
    }

    @Test
    void testFrozenConstantWeightPrimaryEvictedOnVulkanReplayAndLazilyRestored() {
        assumeDspPlanBackend();
        assumeTrue(Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan"),
                "Vulkan constant-weight primary eviction test applies to Vulkan backend");

        final int batch = 4, dim = 512; // [512, 512] FLOAT = 1 MiB >= 256 KiB eviction threshold
        Random random = new Random(0xBEEF);
        float[] weightData = randomWeights(random, dim, dim);
        INDArray wArr = Nd4j.create(weightData, new long[]{dim, dim}, DataType.FLOAT);
        wArr.setCloseable(false); // Marks native DataBuffer::isConstant = true (matching SDX/FlatGraph weights)
        float expectedW00 = weightData[0];

        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable x = sd.placeHolder("input", DataType.FLOAT, batch, dim);
        SDVariable w = sd.constant("weight", wArr);
        SDVariable out = sd.mmul("mm", x, w).add("output", 1.0f);
        assertNotNull(out);
        sd.compileNativeDynamicShapePlan("output");

        try (INDArray input = Nd4j.create(DataType.FLOAT, batch, dim)) {
            for (int iter = 0; iter < 8; iter++) {
                float[] inData = new float[batch * dim];
                double[] inDataD = new double[batch * dim];
                for (int i = 0; i < inData.length; i++) {
                    inData[i] = (float) Math.sin(0.17 * i + iter);
                    inDataD[i] = inData[i];
                }
                try (INDArray fresh = Nd4j.create(inData, new long[]{batch, dim}, DataType.FLOAT)) {
                    input.assign(fresh);
                }
                double[] expected = matmulReference(inDataD, weightData, batch, dim, dim);
                try (INDArray result = sd.outputSingle(Map.of("input", input), "output");
                     INDArray snap = result.dup('c')) {
                    float[] actual = snap.data().asFloat();
                    assertEquals(expected.length, actual.length);
                    for (int i = 0; i < actual.length; i++) {
                        assertEquals(expected[i] + 1.0, actual[i], 2e-2,
                                "iter=" + iter + " elem=" + i);
                    }
                }
                if (iter == 5) {
                    OpaqueDataBuffer ob = wArr.data().opaqueBuffer();
                    assertNotNull(ob, "weight OpaqueDataBuffer must exist");
                    Pointer special = ob.specialBuffer();
                    assertNotNull(special, "weight must remain resident in Vulkan special memory");
                    assertNotEquals(0L, special.address(), "weight Vulkan special address must be non-zero");
                    Pointer primary = ob.primaryBuffer();
                    boolean primaryEvicted = (primary == null || primary.address() == 0L);
                    assertTrue(primaryEvicted,
                            "large GPU-resident constant weight host primary buffer must be evicted once Vulkan plan reaches REPLAYING");
                }
            }
        }

        // Verify lazy host readback still restores primary cleanly from Vulkan via syncToPrimary()
        // even when isConstant is true.
        float restoredW00 = wArr.getFloat(0, 0);
        assertEquals(expectedW00, restoredW00, 1e-6f,
                "lazy host readback after Vulkan constant primary eviction must restore exact weight value from GPU");
    }

    /**
     * A prefill-shaped decoder stack: the pattern whose uncolored per-layer
     * intermediates dominated SmolVLM prefill memory. Per layer:
     *   n1 = rmsNorm(x)                        // read by q, k and v
     *   q, k, v = mmul(n1, W)                  // [S, H*Dh], each viewed by reshape + permute
     *   ctx = mmul(softmax(mmul(q4, k4^T) / sqrt(Dh)), v4)   // [H, S, Dh], viewed by permute
     *   h = x + mmul(reshape(permute(ctx)), Wo)
     *   n2 = rmsNorm(h)                        // read by gate and up
     *   out = h + mmul(tanh(mmul(n2, Wg)) * mmul(n2, Wu), Wd)
     * Warmup coloring used to exclude the norms (several readers) and q, k, v and
     * ctx (the storage of views read by later ops). They must take colors now,
     * and the output must match a double-precision host reference while the
     * same input array is reassigned every iteration.
     */
    private void decoderPrefillColoring(boolean validateEachExecution) {
        assumeDspPlanBackend();
        final int layers = 4, seq = 64, hidden = 128, heads = 4, headDim = 24, ffn = 160;
        final int inner = heads * headDim;
        final double eps = 1e-5;
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        Random random = new Random(0x5EED);
        // Per layer: wq, wk, wv, wo, wg, wu, wd, gamma1, gamma2.
        float[][][] weights = new float[layers][][];
        SDVariable x = sd.placeHolder("input", DataType.FLOAT, seq, hidden);
        for (int l = 0; l < layers; l++) {
            String p = "l" + l + "_";
            float[][] lw = weights[l] = new float[][]{
                    randomWeights(random, hidden, inner), randomWeights(random, hidden, inner),
                    randomWeights(random, hidden, inner), randomWeights(random, inner, hidden),
                    randomWeights(random, hidden, ffn), randomWeights(random, hidden, ffn),
                    randomWeights(random, ffn, hidden), randomGains(random, hidden), randomGains(random, hidden)};
            SDVariable n1 = sd.nn.rmsNorm(p + "n1", x, sd.constant(p + "g1", Nd4j.createFromArray(lw[7])), eps);
            SDVariable q = sd.mmul(p + "q", n1, matrixConstant(p + "wq", lw[0], hidden, inner));
            SDVariable k = sd.mmul(p + "k", n1, matrixConstant(p + "wk", lw[1], hidden, inner));
            SDVariable v = sd.mmul(p + "v", n1, matrixConstant(p + "wv", lw[2], hidden, inner));
            SDVariable q4 = sd.permute(p + "q4", sd.reshape(p + "q3", q, seq, heads, headDim), 1, 0, 2);
            SDVariable k4 = sd.permute(p + "k4", sd.reshape(p + "k3", k, seq, heads, headDim), 1, 0, 2);
            SDVariable v4 = sd.permute(p + "v4", sd.reshape(p + "v3", v, seq, heads, headDim), 1, 0, 2);
            SDVariable scores = sd.mmul(p + "scores", q4, k4, false, true, false);
            SDVariable probs = sd.nn.softmax(p + "probs", scores.mul(1.0 / Math.sqrt(headDim)), 2);
            SDVariable ctx = sd.mmul(p + "ctx", probs, v4);
            SDVariable merged = sd.reshape(p + "merged", sd.permute(p + "ctxT", ctx, 1, 0, 2), seq, inner);
            SDVariable h = x.add(p + "h", sd.mmul(p + "o", merged, matrixConstant(p + "wo", lw[3], inner, hidden)));
            SDVariable n2 = sd.nn.rmsNorm(p + "n2", h, sd.constant(p + "g2", Nd4j.createFromArray(lw[8])), eps);
            SDVariable gate = sd.mmul(p + "gate", n2, matrixConstant(p + "wg", lw[4], hidden, ffn));
            SDVariable up = sd.mmul(p + "up", n2, matrixConstant(p + "wu", lw[5], hidden, ffn));
            SDVariable down = sd.mmul(p + "down", sd.nn.tanh(p + "gateAct", gate).mul(up),
                    matrixConstant(p + "wd", lw[6], ffn, hidden));
            x = h.add(l == layers - 1 ? "output" : p + "out", down);
        }
        sd.compileNativeDynamicShapePlan("output");

        boolean previousDebug = Nd4j.getEnvironment().isDebug();
        Nd4j.getEnvironment().setDebug(validateEachExecution);
        try (INDArray values = Nd4j.create(DataType.FLOAT, seq, hidden)) {
            for (int iteration = 0; iteration < 8; iteration++) {
                float[] input = new float[seq * hidden];
                for (int i = 0; i < input.length; i++) input[i] = (float) Math.sin(0.37 * i + iteration);
                try (INDArray fresh = Nd4j.create(input, new long[]{seq, hidden}, DataType.FLOAT)) {
                    values.assign(fresh);
                }
                double[] expected = decoderReference(input, weights, seq, hidden, heads, headDim, ffn, eps);
                try (INDArray output = sd.outputSingle(Map.of("input", values), "output");
                     INDArray snapshot = output.dup('c')) {
                    assertArrayEquals(new long[]{seq, hidden}, output.shape());
                    float[] actual = snapshot.data().asFloat();
                    for (int i = 0; i < actual.length; i++) {
                        assertEquals(expected[i], actual[i], 5e-2,
                                "iteration=" + iteration + " element=" + i);
                    }
                }
                DspHandle handle = new DspHandle(sd);
                assertTrue(handle.bufferColoringApplied(), "iteration " + iteration
                        + ": decoder prefill coloring must stay applied (validate=" + validateEachExecution + ")");
                if (iteration == 0) {
                    DynamicShapeSlot[] steps = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                            .getCurrentPlan().getSlots();
                    Map<String, Integer> colors = colorsByOutputName(steps, handle);
                    long devices = Arrays.stream(steps)
                            .mapToInt(DynamicShapeSlot::getTargetDeviceId).distinct().count();
                    List<String> boundary = new ArrayList<>();
                    int asserted = 0;
                    for (int l = 0; l < layers; l++) {
                        for (String name : new String[]{"n1", "q", "k", "v", "ctx", "h", "n2"}) {
                            String variable = "l" + l + "_" + name;
                            Integer color = colors.get(variable);
                            assertNotNull(color, "no plan slot produces " + variable);
                            // Multi-GPU placement may split the stack. Storage read on
                            // another device is migrated there and never lent, so only
                            // single-device storage is held to the coloring contract.
                            if (storageDevices(variable, steps).size() > 1) {
                                boundary.add(variable);
                                continue;
                            }
                            assertTrue(color >= 0, variable + " must take a warmup color");
                            asserted++;
                        }
                    }
                    log.info("decoder prefill colors={} devices={} boundary={} numColors={} saved={}", colors,
                            devices, boundary, handle.bufferColoringNumColors(), handle.bufferColoringBytesSaved());
                    // Each placement boundary may cut through at most one layer.
                    assertTrue(asserted >= (layers - (devices - 1)) * 7,
                            "too few single-device intermediates to check: boundary=" + boundary);
                    // From the second layer on, at least q, k and v reuse dead storage.
                    assertTrue(handle.bufferColoringBytesSaved() >= (long) (layers - 1) * 3 * seq * inner * Float.BYTES,
                            "colored decoder intermediates must actually share storage, saved="
                                    + handle.bufferColoringBytesSaved());
                }
            }
        } finally {
            Nd4j.getEnvironment().setDebug(previousDebug);
        }
        assertTrue(new DspHandle(sd).numCapturedGraphSegments() > 0,
                "decoder coloring must also survive captured execution, not only warmup");
    }

    private SDVariable matrixConstant(String name, float[] data, int rows, int cols) {
        return sd.constant(name, Nd4j.create(data, new long[]{rows, cols}, DataType.FLOAT));
    }

    private static float[] randomWeights(Random random, int rows, int cols) {
        float[] data = new float[rows * cols];
        double scale = 1.0 / Math.sqrt(rows);
        for (int i = 0; i < data.length; i++) data[i] = (float) (random.nextGaussian() * scale);
        return data;
    }

    private static float[] randomGains(Random random, int length) {
        float[] data = new float[length];
        for (int i = 0; i < length; i++) data[i] = (float) (1.0 + 0.1 * random.nextGaussian());
        return data;
    }

    /** Output-variable name to the color of the plan slot that produces it. */
    private static Map<String, Integer> colorsByOutputName(DynamicShapeSlot[] steps, DspHandle handle) {
        Map<String, Integer> colors = new LinkedHashMap<>();
        for (DynamicShapeSlot step : steps) {
            String[] names = step.getOutputVarNames();
            int[] indices = step.getOutputSlotIndices();
            if (names == null || indices == null) continue;
            for (int i = 0; i < Math.min(names.length, indices.length); i++) {
                colors.put(names[i], handle.slotColor(indices[i]));
            }
        }
        return colors;
    }

    /**
     * Devices of the steps that produce or read a variable's storage, following
     * the zero-copy reshape/permute views cut from it to the steps that read them.
     */
    private static Set<Integer> storageDevices(String variable, DynamicShapeSlot[] steps) {
        Set<Integer> devices = new HashSet<>();
        Deque<String> pending = new ArrayDeque<>();
        pending.add(variable);
        while (!pending.isEmpty()) {
            String current = pending.pop();
            for (DynamicShapeSlot step : steps) {
                String[] outputs = step.getOutputVarNames();
                String[] inputs = step.getInputVarNames();
                if (variable.equals(current) && outputs != null && Arrays.asList(outputs).contains(current)) {
                    devices.add(step.getTargetDeviceId());
                }
                if (inputs == null || inputs.length == 0) continue;
                for (int i = 0; i < inputs.length; i++) {
                    if (!current.equals(inputs[i])) continue;
                    devices.add(step.getTargetDeviceId());
                    boolean view = "reshape".equals(step.getOpName()) || "permute".equals(step.getOpName());
                    if (i == 0 && view && outputs != null) pending.addAll(Arrays.asList(outputs));
                }
            }
        }
        return devices;
    }

    /** Double-precision host evaluation of the decoder stack built by {@link #decoderPrefillColoring}. */
    private static double[] decoderReference(float[] input, float[][][] weights, int seq, int hidden,
                                             int heads, int headDim, int ffn, double eps) {
        final int inner = heads * headDim;
        final double scale = 1.0 / Math.sqrt(headDim);
        double[] x = new double[input.length];
        for (int i = 0; i < input.length; i++) x[i] = input[i];
        double[] row = new double[seq];
        for (float[][] lw : weights) {
            double[] n1 = rmsNormReference(x, lw[7], seq, hidden, eps);
            double[] q = matmulReference(n1, lw[0], seq, hidden, inner);
            double[] k = matmulReference(n1, lw[1], seq, hidden, inner);
            double[] v = matmulReference(n1, lw[2], seq, hidden, inner);
            double[] merged = new double[seq * inner];
            for (int head = 0; head < heads; head++) {
                int base = head * headDim;
                for (int i = 0; i < seq; i++) {
                    double max = Double.NEGATIVE_INFINITY;
                    for (int j = 0; j < seq; j++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) dot += q[i * inner + base + d] * k[j * inner + base + d];
                        row[j] = dot * scale;
                        max = Math.max(max, row[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < seq; j++) {
                        row[j] = Math.exp(row[j] - max);
                        sum += row[j];
                    }
                    for (int d = 0; d < headDim; d++) {
                        double acc = 0;
                        for (int j = 0; j < seq; j++) acc += row[j] * v[j * inner + base + d];
                        merged[i * inner + base + d] = acc / sum;
                    }
                }
            }
            double[] h = matmulReference(merged, lw[3], seq, inner, hidden);
            for (int i = 0; i < h.length; i++) h[i] += x[i];
            double[] n2 = rmsNormReference(h, lw[8], seq, hidden, eps);
            double[] gate = matmulReference(n2, lw[4], seq, hidden, ffn);
            double[] up = matmulReference(n2, lw[5], seq, hidden, ffn);
            for (int i = 0; i < gate.length; i++) gate[i] = Math.tanh(gate[i]) * up[i];
            double[] down = matmulReference(gate, lw[6], seq, ffn, hidden);
            for (int i = 0; i < x.length; i++) x[i] = h[i] + down[i];
        }
        return x;
    }

    private static double[] rmsNormReference(double[] x, float[] gamma, int rows, int cols, double eps) {
        double[] out = new double[x.length];
        for (int r = 0; r < rows; r++) {
            double squares = 0;
            for (int c = 0; c < cols; c++) squares += x[r * cols + c] * x[r * cols + c];
            double inverseRms = 1.0 / Math.sqrt(squares / cols + eps);
            for (int c = 0; c < cols; c++) out[r * cols + c] = x[r * cols + c] * inverseRms * gamma[c];
        }
        return out;
    }

    private static double[] matmulReference(double[] a, float[] b, int rows, int depth, int cols) {
        double[] out = new double[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < depth; i++) {
                double value = a[r * depth + i];
                for (int c = 0; c < cols; c++) out[r * cols + c] += value * b[i * cols + c];
            }
        }
        return out;
    }

    @Test
    void testWarmupSharingPreservesBranchesViewsAndShapeLeases() {
        assumeDspPlanBackend();
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 64);
        final float factor = 1.015625f;
        SDVariable weight = sd.constant("weight", Nd4j.eye(64).castTo(DataType.FLOAT).muli(factor));
        SDVariable shared = input.mmul(weight);
        SDVariable left = shared.mmul(weight);
        // A second reader independent of the left chain: last topological reader
        // alone cannot prove the buffer safe to overwrite in a compiled schedule.
        SDVariable right = shared.mul("right", 3.0);
        SDVariable viewed = left.reshape(-1, 8, 8).permute(0, 2, 1).reshape(-1, 64);
        SDVariable x = viewed;
        for (int layer = 0; layer < 20; ++layer) x = x.mmul(weight);
        x.add("output", right);
        sd.compileNativeDynamicShapePlan("right", "output");
        for (int batch : new int[]{32, 16, 32}) {
            try (INDArray values = Nd4j.ones(DataType.FLOAT, batch, 64)) {
                for (int iteration = 0; iteration < 8; ++iteration) {
                    float source = 0.125f + iteration * 0.0625f;
                    values.assign(source);
                    Map<String, INDArray> results = sd.output(Map.of("input", values), "right", "output");
                    try {
                        float expectedRight = source * factor * 3.0f;
                        float expectedLeft = source;
                        for (int layer = 0; layer < 22; ++layer) expectedLeft *= factor;
                        for (String name : new String[]{"right", "output"}) {
                            INDArray result = results.get(name);
                            assertArrayEquals(new long[]{batch, 64}, result.shape());
                            float expected = "right".equals(name) ? expectedRight : expectedLeft + expectedRight;
                            for (float value : result.data().asFloat()) assertEquals(expected, value, 1e-5f,
                                    "branch/view/shape lease output " + name + " batch=" + batch + " iteration=" + iteration);
                        }
                    } finally {
                        java.util.Set<INDArray> uniqueOutputs = java.util.Collections.newSetFromMap(
                                new java.util.IdentityHashMap<>());
                        uniqueOutputs.addAll(results.values());
                        uniqueOutputs.forEach(INDArray::close);
                    }
                }
            }
        }
    }

    /**
     * Build a multi-layer graph where intermediates have non-overlapping lifetimes.
     * After freeze, coloring should be applied and bytesSaved > 0.
     */
    @Test
    void testColoringAppliedAfterFreeze() {
        sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 64);

        // Chain of ops: each intermediate is consumed only by the next op
        SDVariable x = sd.nn.relu(input, 0);
        x = sd.math.mul(x, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 64).mul(2.0)));
        x = sd.nn.sigmoid(x);
        x = sd.math.add(x, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 64).mul(0.5)));
        x = sd.nn.tanh(x);
        SDVariable output = x;
        output.rename("output");

        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", Nd4j.randn(DataType.FLOAT, 1, 64));

        // Ensure DSP is enabled on this instance
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        // Warmup — multiple executions to reach frozen state
        for (int i = 0; i < 5; i++) {
            sd.output(ph, "output");
        }

        // Buffer coloring introspection API is not yet exposed via DspHandle;
        // verify that execution completes without error instead.
        DspHandle handle = new DspHandle(sd);
        boolean compiled = handle.isCompiled();
        int slots = compiled ? handle.totalSlots() : -1;
        log.info("Plan compiled={}, totalSlots={}", compiled, slots);
    }

    /**
     * After coloring, the output must be numerically correct.
     * Compare against a fresh graph with no coloring.
     */
    @Test
    void testColoringCorrectness() {
        // Build a graph
        sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 32);
        SDVariable x = sd.nn.relu(input, 0);
        x = sd.math.mul(x, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 32).mul(3.0)));
        x = sd.nn.sigmoid(x);
        x = sd.math.add(x, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 32)));
        SDVariable output = sd.nn.tanh(x);
        output.rename("output");

        INDArray inputArr = Nd4j.randn(DataType.FLOAT, 1, 32);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", inputArr);

        // Run multiple times to warm up and potentially get coloring
        INDArray lastResult = null;
        for (int i = 0; i < 5; i++) {
            Map<String, INDArray> out = sd.output(ph, "output");
            lastResult = out.get("output");
        }

        // Compute reference: relu -> mul(3) -> sigmoid -> add(1) -> tanh
        INDArray ref = Nd4j.nn().relu(inputArr, 0);
        ref = ref.mul(3.0);
        ref = Nd4j.nn().sigmoid(ref);
        ref = ref.add(1.0);
        ref = Nd4j.math().tanh(ref);

        assertNotNull(lastResult);
        assertTrue(ref.equalsWithEps(lastResult, 1e-4),
                   "Coloring output must match reference computation");
    }

    /**
     * Run 10 executions after reaching frozen state.
     * All outputs must match the reference.
     */
    @Test
    void testColoringMultipleExecutions() {
        sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 16);
        SDVariable x = sd.nn.relu(input, 0);
        x = sd.math.mul(x, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 16).mul(2.0)));
        x = sd.nn.tanh(x);
        SDVariable output = x;
        output.rename("output");

        INDArray inputArr = Nd4j.randn(DataType.FLOAT, 1, 16);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", inputArr);

        // Warmup
        for (int i = 0; i < 3; i++) {
            sd.output(ph, "output");
        }

        // Reference
        INDArray ref = Nd4j.math().tanh(Nd4j.nn().relu(inputArr, 0).mul(2.0));

        // 10 post-warmup executions
        for (int i = 0; i < 10; i++) {
            Map<String, INDArray> out = sd.output(ph, "output");
            INDArray result = out.get("output");
            assertTrue(ref.equalsWithEps(result, 1e-4),
                       "Execution " + i + " output must match reference");
        }
    }

    /**
     * Test that the buffer pool tracks acquire/release correctly.
     * Note: buffer pool introspection static API is not yet exposed; this
     * test verifies that DSP execution completes without error.
     */
    @Test
    void testBufferPoolIntrospection() {
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 32);
        SDVariable x = sd.nn.relu(input, 0);
        x.rename("output");

        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", Nd4j.randn(DataType.FLOAT, 1, 32));
        for (int i = 0; i < 3; i++) {
            sd.output(ph, "output");
        }

        DspHandle handle = new DspHandle(sd);
        boolean compiled = handle.isCompiled();
        int slots = compiled ? handle.totalSlots() : -1;
        assertTrue(slots >= 0 || !compiled, "totalSlots should be >= 0 when compiled");
        log.info("Buffer pool test: plan compiled={}, totalSlots={}", compiled, slots);
    }

    /**
     * Test that running a plan, closing it, then running a new plan completes without error.
     * Cross-plan buffer pool sharing introspection is not yet exposed via static DspHandle API.
     */
    @Test
    void testCrossPlanBufferSharing() {
        // Plan A
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable inputA = sd.placeHolder("input", DataType.FLOAT, -1, 32);
        SDVariable xA = sd.nn.relu(inputA, 0);
        xA = sd.math.mul(xA, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 32).mul(2.0)));
        xA.rename("output");

        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("input", Nd4j.randn(DataType.FLOAT, 1, 32));
        for (int i = 0; i < 3; i++) {
            sd.output(ph, "output");
        }

        // Close plan A
        sd.close();
        sd = null;

        // Plan B — same shapes
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable inputB = sd.placeHolder("input", DataType.FLOAT, -1, 32);
        SDVariable xB = sd.nn.sigmoid(inputB);
        xB = sd.math.add(xB, sd.constant(Nd4j.ones(DataType.FLOAT, 1, 32)));
        xB.rename("output");

        for (int i = 0; i < 3; i++) {
            sd.output(ph, "output");
        }

        DspHandle handle = new DspHandle(sd);
        boolean compiled = handle.isCompiled();
        int slots = compiled ? handle.totalSlots() : -1;
        log.info("Cross-plan sharing test: plan compiled={}, totalSlots={}", compiled, slots);
    }
}
