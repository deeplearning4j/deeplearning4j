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

package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceRoutingConfiguration;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.factory.BackendManager;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * End-to-end verification of CPU spillover as a 3rd/secondary device with data locality
 * across eager ops, host-only allocation spillover, and DynamicShapePlan (DSP) execution
 * on both CUDA+CPU and Vulkan+CPU backends.
 */
public class CpuSpilloverLocalityExecutionTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean isPrimaryGpuBackend() {
        AffinityManager affinity = Nd4j.getAffinityManager();
        if (affinity == null || affinity.getNumberOfDevices() <= 0) {
            return false;
        }
        int dev = affinity.getDeviceForCurrentThread();
        return affinity.getDeviceType(dev).isGpu();
    }

    private static void requireGpuWithCpuSpillover() {
        assumeTrue(isPrimaryGpuBackend(), "Test requires a GPU primary backend (CUDA or Vulkan)");
        BackendManager.getInstance().autoInitialize();
        assumeTrue(
                DeviceAwareOpExecutioner.isCpuExecutionAvailable(),
                "Test requires secondary CPU backend (nd4j-native) on classpath (use -Pwith-cpu-spillover)");
    }

    private static DeviceDescriptor ownerOf(INDArray arr) {
        if (arr == null || arr.data() == null) {
            return null;
        }
        return arr.data().isHybrid() ? arr.data().asHybrid().getOwnerDevice() : DeviceDescriptor.cpu();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void startupRegistersCpuFallbackAndIncludesVulkanPriority(Nd4jBackend backend) {
        assertTrue(DeviceRoutingConfiguration.current().getPreferredDeviceTypes().contains(DeviceType.VULKAN_GPU),
                "DeviceRoutingConfiguration preferredDeviceTypes must include VULKAN_GPU");
        assertTrue(DeviceRoutingConfiguration.current().getPreferredDeviceTypes().contains(DeviceType.CPU),
                "DeviceRoutingConfiguration preferredDeviceTypes must include CPU");

        requireGpuWithCpuSpillover();

        DeviceAwareOpExecutioner exec =
                DeviceAwareOpExecutioner.getInstance();
        assertNotNull(exec, "DeviceAwareOpExecutioner must be installed");
        assertTrue(exec.hasBackendFor(DeviceType.CPU),
                "Secondary CPU executioner must be registered even on multi-GPU systems");
        assertTrue(exec.isMultiBackendEnabled(),
                "Multi-backend execution must be enabled when GPU + CPU backends are present");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void hostOnlySpilloverAllocationReportsCpuLocalityAndRunsLocallyOnCpu(Nd4jBackend backend) {
        requireGpuWithCpuSpillover();

        DeviceAwareOpExecutioner exec =
                DeviceAwareOpExecutioner.getInstance();
        int numGpus = Nd4j.getAffinityManager().getNumberOfDevices();
        int rows = 128;
        int cols = 128;
        long tensorBytes = (long) rows * cols * Float.BYTES; // 64 KB

        // Reference values computed normally on GPU (explicitly close intermediates so
        // async GC cannot reclaim them mid-scope and shift device headroom under the cap).
        INDArray refA = Nd4j.linspace(DataType.FLOAT, 1.0, 2.0, rows * cols).reshape(rows, cols);
        INDArray refB = Nd4j.linspace(DataType.FLOAT, 0.5, 1.5, rows * cols).reshape(rows, cols);
        INDArray refAdd = refA.add(refB);
        INDArray refMul = refAdd.mul(2.0f);
        INDArray refC = refMul.sub(1.0f);
        float[] expected = refC.toFloatVector();
        refA.close();
        refB.close();
        refAdd.close();
        refMul.close();
        refC.close();

        long beforeCpuOps = exec.getCpuSpilloverExecutionCount();
        INDArray spilledResult;

        try (SimulatedMultiGpuMemoryScope scope = SimulatedMultiGpuMemoryScope.capture()) {
            // Cap every GPU tightly below tensorBytes so allocations spill to CPU host-only buffers
            for (int d = 0; d < numGpus; d++) {
                scope.capDeviceHeadroom(d, tensorBytes / 4);
            }

            INDArray a = Nd4j.linspace(DataType.FLOAT, 1.0, 2.0, rows * cols).reshape(rows, cols);
            INDArray b = Nd4j.linspace(DataType.FLOAT, 0.5, 1.5, rows * cols).reshape(rows, cols);
            try {
                assertEquals(DeviceType.CPU, ownerOf(a).getDeviceType(),
                        "Spilled allocation 'a' must report CPU ownerDevice for data locality");
                assertEquals(DeviceType.CPU, ownerOf(b).getDeviceType(),
                        "Spilled allocation 'b' must report CPU ownerDevice for data locality");

                INDArray sum = a.add(b);
                assertEquals(DeviceType.CPU, ownerOf(sum).getDeviceType(),
                        "Output of CPU-local add must remain owned by CPU");

                INDArray scaled = sum.mul(2.0f);
                assertEquals(DeviceType.CPU, ownerOf(scaled).getDeviceType(),
                        "Chained op consuming CPU-resident array must remain on CPU (data locality)");

                spilledResult = scaled.sub(1.0f);
                assertEquals(DeviceType.CPU, ownerOf(spilledResult).getDeviceType(),
                        "Final chained CPU spillover output must remain owned by CPU");

                sum.close();
                scaled.close();
            } finally {
                a.close();
                b.close();
            }
        }

        long afterCpuOps = exec.getCpuSpilloverExecutionCount();
        assertTrue(afterCpuOps >= beforeCpuOps + 3,
                "Expected at least 3 ops to execute on secondary CPU executioner, got delta="
                        + (afterCpuOps - beforeCpuOps));

        float[] actual = spilledResult.toFloatVector();
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 1e-4f, "Mismatch at index " + i);
        }

        // Now caps are lifted: verify consuming the CPU-spilled array in a GPU op syncs H2D cleanly
        INDArray gpuOnes = Nd4j.ones(DataType.FLOAT, rows, cols);
        INDArray gpuOut = gpuOnes.add(spilledResult);
        try {
            float[] gpuActual = gpuOut.toFloatVector();
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i] + 1.0f, gpuActual[i], 1e-4f, "GPU H2D sync mismatch at " + i);
            }
        } finally {
            gpuOnes.close();
            gpuOut.close();
            spilledResult.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void capacityDrivenCustomOpSpillsToCpuAndPreservesLocality(Nd4jBackend backend) {
        requireGpuWithCpuSpillover();

        DeviceAwareOpExecutioner exec =
                DeviceAwareOpExecutioner.getInstance();
        int numGpus = Nd4j.getAffinityManager().getNumberOfDevices();
        int m = 64;
        int k = 64;
        int n = 64;
        long matBytes = (long) m * n * Float.BYTES; // 16 KB

        // Inputs live on GPU initially (note: linspace(dtype, start, step, count) uses step size)
        INDArray a = Nd4j.linspace(DataType.FLOAT, -0.5, 0.0005, m * k).reshape(m, k);
        INDArray b = Nd4j.linspace(DataType.FLOAT, 0.1, 0.0003, k * n).reshape(k, n);
        INDArray refMatmul = Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b).build())[0];
        INDArray refFollowUp = refMatmul.add(0.5f);
        float[] expectedMatmul = refMatmul.toFloatVector();
        float[] expectedFollowUp = refFollowUp.toFloatVector();
        refMatmul.close();
        refFollowUp.close();

        assertTrue(ownerOf(a).getDeviceType().isGpu(), "Input 'a' should start on GPU");
        assertTrue(ownerOf(b).getDeviceType().isGpu(), "Input 'b' should start on GPU");

        long beforeCpuOps = exec.getCpuSpilloverExecutionCount();
        try (SimulatedMultiGpuMemoryScope scope = SimulatedMultiGpuMemoryScope.capture()) {
            // Cap every GPU below matBytes so MatMulOp cannot allocate output on any GPU -> spills to CPU
            for (int d = 0; d < numGpus; d++) {
                scope.capDeviceHeadroom(d, matBytes / 4);
            }

            INDArray spilledOut = Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b).build())[0];
            try {
                assertEquals(DeviceType.CPU, ownerOf(spilledOut).getDeviceType(),
                        "Capacity-spilled CustomOp output must be owned by CPU");

                long afterMatmul = exec.getCpuSpilloverExecutionCount();
                assertTrue(afterMatmul > beforeCpuOps,
                        "MatMulOp must have executed on secondary CPU executioner");

                // Follow-up op consuming spilledOut must stay on CPU with data locality
                INDArray followUp = spilledOut.add(0.5f);
                try {
                    assertEquals(DeviceType.CPU, ownerOf(followUp).getDeviceType(),
                            "Follow-up op on CPU-resident matmul output must stay on CPU");
                    assertTrue(exec.getCpuSpilloverExecutionCount() > afterMatmul,
                            "Follow-up op must execute on secondary CPU executioner");

                    float[] actualMatmul = spilledOut.toFloatVector();
                    float[] actualFollowUp = followUp.toFloatVector();
                    for (int i = 0; i < expectedMatmul.length; i++) {
                        assertEquals(expectedMatmul[i], actualMatmul[i], 1e-3f, "MatMul mismatch at " + i);
                        assertEquals(expectedFollowUp[i], actualFollowUp[i], 1e-3f, "FollowUp mismatch at " + i);
                    }
                } finally {
                    followUp.close();
                }
            } finally {
                spilledOut.close();
            }
        } finally {
            a.close();
            b.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dspMultiLayerSpillsOverflowTailToCpuWithExactParity(Nd4jBackend backend) {
        requireGpuWithCpuSpillover();

        int batch = 16;
        int dim = 64;
        long weightBytes = (long) dim * dim * Float.BYTES; // 16 KB per layer weight

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable w1 = sd.var("w1", Nd4j.linspace(DataType.FLOAT, -0.2, 0.0001, dim * dim).reshape(dim, dim));
        SDVariable b1 = sd.var("b1", Nd4j.linspace(DataType.FLOAT, 0.01, 0.002, dim));
        SDVariable w2 = sd.var("w2", Nd4j.linspace(DataType.FLOAT, -0.15, 0.0001, dim * dim).reshape(dim, dim));
        SDVariable b2 = sd.var("b2", Nd4j.linspace(DataType.FLOAT, -0.05, 0.002, dim));
        SDVariable w3 = sd.var("w3", Nd4j.linspace(DataType.FLOAT, 0.05, 0.0001, dim * dim).reshape(dim, dim));
        SDVariable b3 = sd.var("b3", Nd4j.linspace(DataType.FLOAT, 0.02, 0.001, dim));

        SDVariable h1 = sd.nn.relu(x.mmul(w1).add(b1), 0.0);
        SDVariable h2 = sd.nn.relu(h1.mmul(w2).add(b2), 0.0);
        SDVariable out = h2.mmul(w3).add("out", b3);

        INDArray input1 = Nd4j.linspace(DataType.FLOAT, -0.5, 0.001, batch * dim).reshape(batch, dim);
        INDArray input2 = Nd4j.linspace(DataType.FLOAT, 0.2, 0.001, batch * dim).reshape(batch, dim);

        // Compute uncapped GPU reference outputs for two distinct inputs
        Map<String, INDArray> refMap1 = sd.output(Collections.singletonMap("x", input1), "out");
        Map<String, INDArray> refMap2 = sd.output(Collections.singletonMap("x", input2), "out");
        float[] ref1 = refMap1.get("out").toFloatVector();
        float[] ref2 = refMap2.get("out").toFloatVector();
        refMap1.get("out").close();
        refMap2.get("out").close();

        // Compile a DynamicShapePlan and assign a tight GPU budget that fits only the first layer
        // so the overflow tail layers spill onto CPU_SPILLOVER_DEVICE_ID (-2).
        ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(Collections.singleton("out"));
        DynamicShapePlan plan = DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton("out"));
        assertNotNull(plan);

        Map<Integer, Long> spilloverBudgets = new LinkedHashMap<>();
        spilloverBudgets.put(0, weightBytes + (long) batch * dim * Float.BYTES);
        spilloverBudgets.put(DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID,
                DeviceMemoryManager.getInstance().getAvailableMemory(DeviceDescriptor.cpu()));
        plan.assignDevices(spilloverBudgets, false);

        assertTrue(plan.hasCpuSpilloverSlots(),
                "DSP plan must spill overflow tail slots onto CPU_SPILLOVER_DEVICE_ID");
        assertFalse(plan.isAllCpuSpillover(),
                "Early slots fitting GPU 0 budget must remain on GPU 0 (not all spilled to CPU)");

        int gpuSlots = 0;
        int cpuSlots = 0;
        for (DynamicShapeSlot slot : plan.getSlots()) {
            if (slot.getTargetDeviceId() == DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID) {
                cpuSlots++;
            } else {
                gpuSlots++;
            }
        }
        assertTrue(gpuSlots > 0 && cpuSlots > 0,
                "Expected hybrid GPU+CPU split, got gpuSlots=" + gpuSlots + ", cpuSlots=" + cpuSlots);

        try (DynamicShapePlanExecutor executor = new DynamicShapePlanExecutor(sd, new ArrayCacheMemoryMgr())) {
            // Execute multiple times to verify both GPU sub-plan reuse/replay and CPU sub-plan caching
            Map<String, INDArray> res1 = executor.execute(plan, Collections.singletonMap("x", input1));
            Map<String, INDArray> res2 = executor.execute(plan, Collections.singletonMap("x", input2));
            try {
                assertTrue(executor.getGpuSpilloverStageExecutionCount() >= 2,
                        "GPU sub-plan stages must execute natively");
                assertTrue(executor.getCpuSpilloverStageExecutionCount() >= 2,
                        "CPU spillover sub-plan stages must execute on libnd4jcpu");

                INDArray spilledOut1 = res1.get("out");
                INDArray spilledOut2 = res2.get("out");
                assertEquals(DeviceType.CPU, ownerOf(spilledOut1).getDeviceType(),
                        "Output produced by CPU spillover tail stage must stay CPU-owned for data locality");
                assertEquals(DeviceType.CPU, ownerOf(spilledOut2).getDeviceType(),
                        "Second invocation output must stay CPU-owned");

                float[] act1 = spilledOut1.toFloatVector();
                float[] act2 = spilledOut2.toFloatVector();
                assertEquals(ref1.length, act1.length);
                for (int i = 0; i < ref1.length; i++) {
                    assertEquals(ref1[i], act1[i], 1e-3f, "Step 1 DSP spillover mismatch at " + i);
                    assertEquals(ref2[i], act2[i], 1e-3f, "Step 2 DSP spillover mismatch at " + i);
                }
            } finally {
                if (res1.get("out") != null) res1.get("out").close();
                if (res2.get("out") != null) res2.get("out").close();
            }
        } finally {
            plan.close();
            input1.close();
            input2.close();
            sd.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dspCpuResidentWeightLocalityPlacesConsumerOnCpu(Nd4jBackend backend) {
        requireGpuWithCpuSpillover();

        int batch = 8;
        int dim = 32;

        // Allocate w1 on GPU and w2 as a CPU-spilled host-only weight
        INDArray w1Arr = Nd4j.linspace(DataType.FLOAT, -0.3, 0.0005, dim * dim).reshape(dim, dim);
        INDArray w2Arr;
        try (OpaqueDataBuffer.CpuSpilloverScope ignored = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
            w2Arr = Nd4j.linspace(DataType.FLOAT, 0.1, 0.0005, dim * dim).reshape(dim, dim);
        }
        assertTrue(ownerOf(w1Arr).getDeviceType().isGpu(), "w1 should reside on GPU");
        assertEquals(DeviceType.CPU, ownerOf(w2Arr).getDeviceType(), "w2 should reside on CPU");

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable w1 = sd.var("w1", w1Arr);
        SDVariable w2 = sd.var("w2", w2Arr);
        SDVariable h = sd.nn.relu(x.mmul(w1), 0.0);
        SDVariable out = h.mmul("out", w2);

        INDArray input = Nd4j.linspace(DataType.FLOAT, -0.5, 0.004, batch * dim).reshape(batch, dim);

        // Compile BEFORE running any eager GPU reference so w2 stays CPU-resident
        ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(Collections.singleton("out"));
        DynamicShapePlan plan = DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton("out"));
        try {
            // Verify compiler detected w2's CPU residency
            boolean sawCpuWeight = false;
            int[] extDevs = plan.getExternalInputDevices();
            String[] extKeys = plan.getExternalInputKeys();
            for (int i = 0; i < extKeys.length; i++) {
                if ("w2".equals(extKeys[i]) && extDevs[i] == DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID) {
                    sawCpuWeight = true;
                }
            }
            assertTrue(sawCpuWeight, "DynamicShapePlanCompiler must record CPU_SPILLOVER_DEVICE_ID for CPU-resident w2");

            // Automatic assignDevices() must detect the CPU-resident weight and place its consumer on CPU
            plan.assignDevices(false);
            assertTrue(plan.hasCpuSpilloverSlots(),
                    "assignDevices() must place consumer of CPU-resident weight on CPU_SPILLOVER_DEVICE_ID");

            float[] actual;
            try (DynamicShapePlanExecutor executor = new DynamicShapePlanExecutor(sd, new ArrayCacheMemoryMgr())) {
                Map<String, INDArray> res = executor.execute(plan, Collections.singletonMap("x", input));
                INDArray actualArr = res.get("out");
                try {
                    assertEquals(DeviceType.CPU, ownerOf(actualArr).getDeviceType(),
                            "Output of CPU-resident weight consumer must stay CPU-owned");
                    actual = actualArr.toFloatVector();
                } finally {
                    actualArr.close();
                }
            }

            // Compute exact reference eagerly and compare
            INDArray refH = input.mmul(w1Arr);
            INDArray refRelu = Nd4j.nn.relu(refH, 0.0);
            INDArray refOut = refRelu.mmul(w2Arr);
            float[] expected = refOut.toFloatVector();
            refH.close();
            refRelu.close();
            refOut.close();

            assertEquals(expected.length, actual.length);
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i], actual[i], 1e-3f, "Weight locality DSP mismatch at " + i);
            }
        } finally {
            plan.close();
            input.close();
            sd.close();
        }
    }
}
