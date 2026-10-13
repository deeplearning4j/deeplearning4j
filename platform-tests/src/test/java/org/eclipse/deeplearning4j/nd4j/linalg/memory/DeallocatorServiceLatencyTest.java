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
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.memory;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.memory.MemoryManager;
import org.nd4j.linalg.api.memory.deallocation.DeallocatableReference;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

/**
 * The deallocator workers must keep draining their queues whatever the auto-GC window is.
 * Worker 0 used to sleep for the whole window whenever its queue was empty, and
 * InferenceSession sets the window to Integer.MAX_VALUE while a graph executes, so every
 * buffer collected after such a sleep began stayed allocated for the rest of the process.
 */
@Slf4j
@NativeTag
@Tag(TagNames.WORKSPACES)
public class DeallocatorServiceLatencyTest extends BaseNd4jTestWithBackends {

    private static final int ARRAYS_PER_ROUND = 1000;
    // Worker 0 slept for the default 5 s window between drains, so the rounds outlast one such
    // sleep: by then the worker has re-read the window and gone to sleep for Integer.MAX_VALUE.
    private static final long CHURN_MS = 6_000L;
    private static final long DRAIN_DEADLINE_MS = 3_000L;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCollectedBuffersDrainWhileAutoGcSuppressed(Nd4jBackend backend) throws Exception {
        assumeFalse(Boolean.getBoolean(ND4JSystemProperties.NO_ARRAY_GC)
                        || Boolean.getBoolean("org.bytedeco.javacpp.nopointergc"),
                "automatic deallocation is disabled");

        AffinityManager affinityManager = Nd4j.getAffinityManager();
        int originalDevice = affinityManager.getDeviceForCurrentThread();
        // Worker 0 drains device 0. With several devices only device-0 buffers reach it.
        boolean switchDevice = originalDevice != 0
                && affinityManager.getAvailableDeviceIds().contains(0);
        MemoryManager memoryManager = Nd4j.getMemoryManager();
        int savedWindow = memoryManager.getAutoGcWindow();
        if (switchDevice) {
            affinityManager.setDeviceForCurrentThread(0);
        }
        memoryManager.setAutoGcWindow(Integer.MAX_VALUE);
        try {
            long churnEnd = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(CHURN_MS);
            int rounds = 0;
            do {
                long[] ids = allocateAndDrop(ARRAYS_PER_ROUND);
                int remaining = awaitDrained(ids, DRAIN_DEADLINE_MS);
                assertEquals(0, remaining, "round " + rounds + " on device "
                        + affinityManager.getDeviceForCurrentThread() + ": " + remaining + " of "
                        + ids.length + " collected buffers were still registered after "
                        + DRAIN_DEADLINE_MS + " ms");
                rounds++;
            } while (System.nanoTime() < churnEnd);
            log.info("{} rounds of {} buffers drained on device {}", rounds, ARRAYS_PER_ROUND,
                    affinityManager.getDeviceForCurrentThread());
        } finally {
            memoryManager.setAutoGcWindow(savedWindow);
            if (switchDevice) {
                affinityManager.setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /**
     * Returns the deallocator ids of buffers that nothing references once this method returns.
     */
    private static long[] allocateAndDrop(int count) {
        Map<Long, DeallocatableReference> references =
                Nd4j.getDeallocatorService().getReferenceMap();
        long[] ids = new long[count];
        for (int i = 0; i < count; i++) {
            INDArray array = Nd4j.create(DataType.FLOAT, 32, 32);
            array.addi(1.0f);
            ids[i] = array.data().opaqueBuffer().getDeallocator().getUniqueId();
            assertTrue(references.containsKey(ids[i]),
                    "buffer " + ids[i] + " was never registered with the DeallocatorService");
        }
        return ids;
    }

    /**
     * Requests collections until every id has left the reference map or the deadline passes.
     * A buffer that an op wrapped is released in two stages (wrapper first, buffer on a later
     * collection), hence the repeated System.gc().
     *
     * @return how many ids were still registered at the deadline
     */
    private static int awaitDrained(long[] ids, long deadlineMs) throws InterruptedException {
        Map<Long, DeallocatableReference> references =
                Nd4j.getDeallocatorService().getReferenceMap();
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(deadlineMs);
        int remaining;
        do {
            System.gc();
            Thread.sleep(50);
            remaining = 0;
            for (long id : ids) {
                if (references.containsKey(id)) {
                    remaining++;
                }
            }
        } while (remaining > 0 && System.nanoTime() < deadline);
        return remaining;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
