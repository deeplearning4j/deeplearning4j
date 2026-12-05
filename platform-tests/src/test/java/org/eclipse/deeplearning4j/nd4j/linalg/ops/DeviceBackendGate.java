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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Backend gates of the kernel status record witnesses (KvWindowAdmissionTest, AttentionCacheWindowRefusalTest,
 * GatherDeviceIndexRecordTest, ScatterDeviceIndexRecordTest and the other KV/attention refusal tests of this package).
 *
 * <p>Gate on the batch's backend, never on the class of {@code Nd4j.getExecutioner()}: with two or more backends on
 * the test classpath the executioner is a DeviceAwareOpExecutioner around the primary, so a class-name gate never
 * names CUDA and every CUDA case skipped. The backend is Nd4j's loaded backend, set once at initialization, and its
 * id names the batch: {@code "cuda"} for {@code -Dbackend.artifactId=nd4j-cuda-*} (JCublasBackend) and
 * {@code "zluda"} for nd4j-zluda (JZludaBackend, its own backend over the CUDA ABI, not a classifier of the CUDA
 * one).</p>
 *
 * <p>A case that needs a backend runs on that backend's batch and FAILS there when the backend cannot run it,
 * including a capability that target lacks today (an open gap stays visible); it is skipped only on the other
 * batches.</p>
 */
final class DeviceBackendGate {

    /** The id the CUDA backend reports (JCublasBackend.getBackendId()). */
    private static final String CUDA_BACKEND_ID = "cuda";
    /** The id the ZLUDA backend reports (JZludaBackend.getBackendId()): the CUDA ABI over HIP. */
    private static final String ZLUDA_BACKEND_ID = "zluda";
    /** The id the Vulkan backend reports (VulkanBackend.getBackendId()). */
    private static final String VULKAN_BACKEND_ID = "vulkan";

    private DeviceBackendGate() {
    }

    /** The id of the batch's backend (Nd4jBackend.getBackendId()). */
    static String backendId() {
        return Nd4j.getBackend().getBackendId();
    }

    /** This batch runs a CUDA-ABI backend: CUDA, or ZLUDA (the CUDA ABI over HIP). */
    static boolean cudaAbiBatch() {
        final String id = backendId();
        return CUDA_BACKEND_ID.equals(id) || ZLUDA_BACKEND_ID.equals(id);
    }

    /** This batch runs ZLUDA. */
    static boolean zludaBatch() {
        return ZLUDA_BACKEND_ID.equals(backendId());
    }

    /** This batch runs Vulkan. */
    static boolean vulkanBatch() {
        return VULKAN_BACKEND_ID.equals(backendId());
    }

    /**
     * CPU throws a refusal at the call; a CUDA-ABI backend records one (ZLUDA compiles the CUDA record), and so does
     * Vulkan (its per-device record, claimed by the SPIR-V lane). The Level Zero record lands with its CrossWorkgroup
     * atomic scope.
     */
    static boolean recordingBackend() {
        return Nd4j.getEnvironment().isCPU() || cudaAbiBatch() || vulkanBatch();
    }

    /** A case that needs a Vulkan device. Skipped on another batch; on a Vulkan batch it runs, failing with none. */
    static void requireVulkan(String reason) {
        assumeTrue(vulkanBatch(), reason + ": not a Vulkan batch (backend " + backendId() + ")");
        assertTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 0,
                reason + ": the vulkan batch has no usable device");
    }

    /**
     * A case that needs a CUDA-ABI device. Skipped on a batch of another backend; on a CUDA or ZLUDA batch it runs,
     * and fails when the batch has no usable device.
     */
    static void requireCudaAbi(String reason) {
        assumeTrue(cudaAbiBatch(), reason + ": not a CUDA-ABI batch (backend " + backendId() + ")");
        assertTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 0,
                reason + ": the " + backendId() + " batch has no usable device");
    }

    /**
     * A case that needs DSP CUDA-graph capture and replay: every CUDA-ABI batch records and replays (ZLUDA through
     * its CUDA translation), so it runs on CUDA and ZLUDA and fails there without a device; skipped on the others.
     * A graph call a target does not translate fails at its own status check, in the row.
     */
    static void requireCudaGraphReplay(String reason) {
        requireCudaAbi(reason);
    }

    /**
     * A case for a backend that refuses at the call (CPU) or records the refusal (a CUDA-ABI device, see
     * requireCudaAbi, or a Vulkan device, see requireVulkan). Skipped on any other backend with {@code reason}.
     */
    static void requireRecordingBackend(String reason) {
        if (Nd4j.getEnvironment().isCPU()) return;
        if (vulkanBatch()) {
            requireVulkan(reason);
            return;
        }
        requireCudaAbi(reason);
    }
}
