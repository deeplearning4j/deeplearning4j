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
import org.nd4j.autodiff.samediff.array.ThreadSafeArrayHolder;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.autodiff.samediff.execution.ModelMemoryEstimator;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.framework.device.DevicePinPolicy;
import org.nd4j.linalg.framework.device.DevicePinning;
import org.nd4j.linalg.util.DeviceLocalNDArray;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Regression tests for multi-device model and plan buffer ownership and residency
 * across both CUDA and Vulkan backends.
 */
public class ModelAndPlanResidencyOwnershipTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean hasMultipleGpus() {
        AffinityManager affinity = Nd4j.getAffinityManager();
        return affinity != null && affinity.getNumberOfDevices() >= 2;
    }

    private static int nativeBufferDevice(INDArray arr) {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DataBuffer buf = arr.data();
        if (buf != null && buf.opaqueBuffer() != null) {
            int dev = ops.dbDeviceId(buf.opaqueBuffer());
            if (dev >= 0) {
                return dev;
            }
        }
        return Nd4j.getAffinityManager().getDeviceForArray(arr);
    }

    /**
     * Verifies DeviceLocalNDArray resident-device bucketing, null-safe cross-device update(),
     * and non-replicating ThreadSafeArrayHolder.removeArray() / peekAllCopies().
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDeviceLocalResidentBucketingAndCrossDeviceUpdate(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray arrOnDev1 = null;
        INDArray updateFromDev0 = null;
        try {
            // Allocate weight on GPU 1
            affinity.setDeviceForCurrentThread(1);
            arrOnDev1 = Nd4j.valueArrayOf(new long[]{8, 8}, 3.0f, DataType.FLOAT);
            assertEquals(1, nativeBufferDevice(arrOnDev1));

            // Register into DeviceLocalNDArray & ThreadSafeArrayHolder from GPU 0 thread
            affinity.setDeviceForCurrentThread(0);
            DeviceLocalNDArray dla = new DeviceLocalNDArray(arrOnDev1, true);
            List<INDArray> initialCopies = dla.allCopies();
            assertEquals(1, initialCopies.size(), "Broadcast from GPU 0 must keep single resident copy on GPU 1");
            assertEquals(1, nativeBufferDevice(initialCopies.get(0)),
                    "Resident copy must stay filed on GPU 1, not misfiled on GPU 0");

            // peekCurrentOrAny must NOT trigger cross-device replication onto GPU 0
            INDArray peeked = dla.peekCurrentOrAny();
            assertNotNull(peeked);
            assertEquals(1, dla.allCopies().size(), "peekCurrentOrAny must not trigger lazy replication");

            // Cross-device update from GPU 0 (where backingMap[0] is null) must not throw NPE
            updateFromDev0 = Nd4j.valueArrayOf(new long[]{8, 8}, 5.0f, DataType.FLOAT);
            dla.update(updateFromDev0);
            assertEquals(5.0f, dla.get().getFloat(0), 1e-4f);

            // ThreadSafeArrayHolder.removeArray from GPU 0 on a GPU-1 entry must not replicate onto GPU 0
            ThreadSafeArrayHolder holder = new ThreadSafeArrayHolder(true);
            holder.setArray("w1", arrOnDev1);
            assertEquals(1, holder.peekAllCopies("w1").size());
            INDArray removed = holder.removeArray("w1");
            assertNotNull(removed);
            assertEquals(1, nativeBufferDevice(removed),
                    "removeArray must return existing GPU-1 copy without replicating onto GPU 0");
        } finally {
            if (updateFromDev0 != null && !updateFromDev0.wasClosed()) updateFromDev0.close();
            if (arrOnDev1 != null && !arrOnDev1.wasClosed()) arrOnDev1.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }

    /**
     * Verifies InferenceSession capture-entry variable sync keeps GPU-1 weights resident on GPU 1
     * instead of cloning or migrating them onto GPU 0 when execution runs from a GPU-0 thread.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInferenceSessionCaptureSyncPreservesGpu1WeightResidency(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray w1Data = null;
        INDArray xData = null;
        try {
            affinity.setDeviceForCurrentThread(1);
            w1Data = Nd4j.valueArrayOf(new long[]{16, 16}, 0.5f, DataType.FLOAT);
            assertEquals(1, nativeBufferDevice(w1Data));

            affinity.setDeviceForCurrentThread(0);
            xData = Nd4j.ones(DataType.FLOAT, 4, 16);

            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
                SDVariable w1 = sd.var("w1", w1Data);
                SDVariable y = x.mmul("out", w1);
                sd.setOutputs("out");
                sd.setDspAutoCompileEnabled(true);

                // Run across warmup -> SHAPES_FROZEN -> capture -> replay
                for (int step = 0; step < 5; step++) {
                    Map<String, INDArray> out = sd.output(Collections.singletonMap("x", xData), "out");
                    INDArray res = out.get("out");
                    assertNotNull(res);
                    assertEquals(8.0f, res.getFloat(0), 1e-3f,
                            "Step " + step + " output must equal 16 * 0.5 = 8.0");
                }

                // Weight must STILL reside on GPU 1 (not yanked to GPU 0 by capture sync)
                List<INDArray> copies = sd.getVariablesArrays().peekAllCopies("w1");
                assertEquals(1, copies.size(),
                        "Capture sync must not trigger DeviceLocalNDArray replication of w1 onto GPU 0");
                assertEquals(1, nativeBufferDevice(copies.get(0)),
                        "w1 must remain resident on GPU 1 after DSP capture sync");
            }
        } finally {
            if (xData != null && !xData.wasClosed()) xData.close();
            if (w1Data != null && !w1Data.wasClosed()) w1Data.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }

    /**
     * Verifies HybridDataBuffer.getOwnerDevice() reconciles after native cross-device migration
     * and HybridDataBuffer.isValidOn(CPU) / ensureAvailableOn(CPU) follow native ticks on CUDA & Vulkan.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBufferOwnerDeviceAndTickValidityTrackNativeMigration(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray arr = null;
        try {
            affinity.setDeviceForCurrentThread(0);
            arr = Nd4j.zeros(DataType.FLOAT, 32);
            DataBuffer buf = arr.data();
            assumeTrue(buf instanceof HybridDataBuffer, "Requires HybridDataBuffer backend");
            HybridDataBuffer hybrid = (HybridDataBuffer) buf;

            assertEquals(0, hybrid.getOwnerDevice().getDeviceIndex());

            // Mutate on GPU so host becomes stale via native ticks
            arr.addi(7.0f);
            assertFalse(hybrid.isValidOn(DeviceDescriptor.cpu()),
                    "After GPU write, host must report invalid via native ticks");
            hybrid.ensureAvailableOn(DeviceDescriptor.cpu());
            assertTrue(hybrid.isValidOn(DeviceDescriptor.cpu()));
            assertEquals(7.0f, arr.getFloat(0), 1e-4f);

            // Migrate natively from GPU 0 to GPU 1 (the exact DataBuffer::migrate() path used by DSP STATE_HOME)
            DeviceMemoryManager.getInstance().switchDevice(1, "ModelAndPlanResidencyOwnershipTest", "migrate-to-1");
            arr.data().opaqueBuffer().migrate();
            assertEquals(1, nativeBufferDevice(arr), "Native migration must move buffer to GPU 1");
            assertEquals(1, hybrid.getOwnerDevice().getDeviceIndex(),
                    "HybridDataBuffer.getOwnerDevice() must reconcile with native device after migration");
            assertEquals(7.0f, arr.getFloat(0), 1e-4f, "Migrated values must be preserved");
        } finally {
            if (arr != null && !arr.wasClosed()) arr.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }

    /**
     * Verifies SameDiff variable pinning is isolated per SameDiff model instance so two models
     * with identical variable names never overwrite or clear each other's pins.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSameDiffVariablePinningIsPerModel(Nd4jBackend backend) {
        try (SameDiff modelA = SameDiff.create();
             SameDiff modelB = SameDiff.create()) {
            modelA.var("w", Nd4j.ones(DataType.FLOAT, 4, 4));
            modelB.var("w", Nd4j.ones(DataType.FLOAT, 4, 4));

            modelA.pinVariable("w", 0);
            modelB.pinVariable("w", 1);

            DevicePinning pinA = modelA.getVariablePinning("w");
            DevicePinning pinB = modelB.getVariablePinning("w");
            assertNotNull(pinA);
            assertNotNull(pinB);
            assertEquals(DevicePinPolicy.EXPLICIT, pinA.getPolicy());
            assertEquals(0, pinA.getExplicitDeviceId());
            assertEquals(1, pinB.getExplicitDeviceId());

            modelA.clearAllVariablePinnings();
            assertNull(modelA.getVariablePinning("w"));
            assertNotNull(modelB.getVariablePinning("w"),
                    "Clearing modelA's pinnings must not wipe modelB's pinnings");
            assertEquals(1, modelB.getVariablePinning("w").getExplicitDeviceId());
        }
    }

    /**
     * Verifies DynamicShapePlanExecutor invalidates cached cross-device constant/weight replicas
     * when a model weight is rebound via associateArrayWithVariable().
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConstantReplicaInvalidatedWhenModelWeightRebound(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray wInitial = null;
        INDArray wUpdated = null;
        INDArray xData = null;
        try {
            affinity.setDeviceForCurrentThread(1);
            wInitial = Nd4j.valueArrayOf(new long[]{8, 8}, 1.0f, DataType.FLOAT);
            wUpdated = Nd4j.valueArrayOf(new long[]{8, 8}, 3.0f, DataType.FLOAT);

            affinity.setDeviceForCurrentThread(0);
            xData = Nd4j.ones(DataType.FLOAT, 2, 8);

            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 8);
                SDVariable w = sd.var("w", wInitial);
                x.mmul("out", w);
                sd.setOutputs("out");
                sd.setDspAutoCompileEnabled(true);

                Map<String, INDArray> first = sd.output(Collections.singletonMap("x", xData), "out");
                assertEquals(8.0f, first.get("out").getFloat(0), 1e-3f);

                // Rebind weight to a new GPU-1 array with value 3.0f
                sd.associateArrayWithVariable(wUpdated, "w");
                Map<String, INDArray> second = sd.output(Collections.singletonMap("x", xData), "out");
                assertEquals(24.0f, second.get("out").getFloat(0), 1e-3f,
                        "Rebinding model weight on GPU 1 must invalidate stale GPU-0 replica");
            }
        } finally {
            if (xData != null && !xData.wasClosed()) xData.close();
            if (wUpdated != null && !wUpdated.wasClosed()) wUpdated.close();
            if (wInitial != null && !wInitial.wasClosed()) wInitial.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }

    /**
     * Verifies ModelMemoryEstimator.estimateWeightMemory() and estimateAll() inspect
     * resident GPU-1 weights via peekArrForVarName() without triggering DeviceLocalNDArray
     * cross-device replication onto GPU 0.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testModelMemoryEstimatorDoesNotReplicateGpu1Weights(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray gpu1Weight = null;
        try {
            affinity.setDeviceForCurrentThread(1);
            gpu1Weight = Nd4j.ones(DataType.FLOAT, 16, 16);
            long expectedBytes = gpu1Weight.length() * gpu1Weight.dataType().width();

            affinity.setDeviceForCurrentThread(0);
            try (SameDiff sd = SameDiff.create()) {
                sd.placeHolder("x", DataType.FLOAT, 2, 16);
                sd.var("w", gpu1Weight);

                long estimatedWeightBytes = ModelMemoryEstimator.estimateWeightMemory(sd);
                assertEquals(expectedBytes, estimatedWeightBytes,
                        "estimateWeightMemory must report exact weight bytes");

                List<ModelMemoryEstimator.MemoryEstimate> allEstimates = ModelMemoryEstimator.estimateAll(sd);
                assertFalse(allEstimates.isEmpty());
                ModelMemoryEstimator.MemoryEstimate weightEst = allEstimates.stream()
                        .filter(e -> "w".equals(e.getVariableName()))
                        .findFirst()
                        .orElse(null);
                assertNotNull(weightEst);
                assertEquals(expectedBytes, weightEst.getEstimatedBytes());

                List<INDArray> copies = sd.peekAllArrsForVarName("w");
                assertEquals(1, copies.size(),
                        "ModelMemoryEstimator must NOT replicate GPU-1 weights onto GPU 0");
                assertEquals(1, nativeBufferDevice(copies.get(0)),
                        "Resident weight copy must remain on GPU 1");
            }
        } finally {
            if (gpu1Weight != null && !gpu1Weight.wasClosed()) gpu1Weight.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }

    /**
     * Verifies per-model SameDiff.pinVariable() is enforced by both DynamicShapePlanCompiler
     * (externalInputDevices) and DevicePlacementPlanner (constantDevices).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVariablePinningHonoredByCompilerAndPlanner(Nd4jBackend backend) {
        assumeTrue(hasMultipleGpus(), "Requires >= 2 GPU devices");

        AffinityManager affinity = Nd4j.getAffinityManager();
        int origDevice = affinity.getDeviceForCurrentThread();
        INDArray gpu0Weight = null;
        try {
            affinity.setDeviceForCurrentThread(0);
            gpu0Weight = Nd4j.ones(DataType.FLOAT, 8, 8);

            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 8);
                SDVariable w = sd.var("w", gpu0Weight);
                x.mmul("out", w);
                sd.setOutputs("out");

                // Explicitly pin weight "w" to GPU 1 even though its array was allocated on GPU 0
                sd.pinVariable("w", 1);

                List<String> outputs = Collections.singletonList("out");
                ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(outputs);
                try (DynamicShapePlan plan = DynamicShapePlanCompiler.compile(
                        sd, dag, Collections.singleton("out"))) {
                    assertNotNull(plan);
                    String[] extKeys = plan.getExternalInputKeys();
                    int[] extDevices = plan.getExternalInputDevices();
                    assertNotNull(extKeys);
                    assertNotNull(extDevices);
                    int wIdx = -1;
                    for (int i = 0; i < extKeys.length; i++) {
                        if ("w".equals(extKeys[i])) {
                            wIdx = i;
                            break;
                        }
                    }
                    assertTrue(wIdx >= 0, "External inputs must contain variable 'w'");
                    assertEquals(1, extDevices[wIdx],
                            "DynamicShapePlanCompiler must record explicit pinned device 1 for 'w'");

                    DevicePlacementPlanner.PlacementPlan placement = DevicePlacementPlanner.plan(
                            plan, sd, DevicePlacementPlanner.PlacementStrategy.SINGLE_DEVICE);
                    assertEquals(Integer.valueOf(1), placement.getConstantDeviceIds().get("w"),
                            "DevicePlacementPlanner must honor explicit variable pinning for 'w'");
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }
        } finally {
            if (gpu0Weight != null && !gpu0Weight.wasClosed()) gpu0Weight.close();
            affinity.setDeviceForCurrentThread(origDevice);
        }
    }
}
