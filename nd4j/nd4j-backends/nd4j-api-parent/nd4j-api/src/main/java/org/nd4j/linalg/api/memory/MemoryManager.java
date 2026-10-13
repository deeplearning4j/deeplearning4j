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

package org.nd4j.linalg.api.memory;

import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.memory.enums.MemoryKind;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;

public interface MemoryManager {

    MemoryWorkspace getCurrentWorkspace();

    void setCurrentWorkspace(MemoryWorkspace workspace);

    /**
     * PLEASE NOTE: This method is under development yet. Do not use it.
     */
    void notifyScopeEntered();

    /**
     * PLEASE NOTE: This method is under development yet. Do not use it.
     */
    void notifyScopeLeft();

    /**
     * This method calls for GC, and if frequency is met - System.gc() will be called
     */
    void invokeGcOccasionally();

    /**
     * This method calls for GC.
     */
    void invokeGc();

    /**
     * This method enables/disables periodic GC
     *
     * @param enabled
     */
    void togglePeriodicGc(boolean enabled);

    /**
     * This method enables/disables calculation of average time spent within loops
     *
     * Default: false
     *
     * @param enabled
     */
    void toggleAveraging(boolean enabled);

    /**
     * This method returns true, if periodic GC is active. False otherwise.
     *
     * @return
     */
    boolean isPeriodicGcActive();

    /**
     * This method returns time (in milliseconds) of the las System.gc() call
     *
     * @return
     */
    long getLastGcTime();

    /**
     * Sets manual GC invocation frequency. If you set it to 5, only 1/5 of calls will result in GC invocation
     * If 0 is used as frequency, it'll disable all manual invocation hooks.
     *
     * default value: 5
     * @param frequency
     */
    void setOccasionalGcFrequency(int frequency);

    /**
     * This method returns
     * @return
     */
    int getOccasionalGcFrequency();

    /**
     * This method returns average time between invokeGCOccasionally() calls
     * @return
     */
    int getAverageLoopTime();

    /**
     * This method enables/disables periodic System.gc() calls.
     * Set to 0 to disable this option.
     *
     * @param windowMillis minimal time milliseconds between calls.
     */
    void setAutoGcWindow(int windowMillis);

    /**
     * This method reutrns
     */
    int getAutoGcWindow();

    /**
     * This method returns pointer to allocated memory
     *
     * PLEASE NOTE: Cache options depend on specific implementations
     *
     * @param bytes
     */
    Pointer allocate(long bytes, MemoryKind kind, boolean initialize);


    /**
     * This method releases previously allocated memory chunk
     *
     * @param pointer
     * @param kind
     */
    void release(Pointer pointer, MemoryKind kind);

    /**
     * This method detaches off-heap memory from passed INDArray instances, and optionally stores them in cache for future reuse
     * PLEASE NOTE: Cache options depend on specific implementations
     *
     * @param arrays
     */
    void collect(INDArray... arrays);


    /**
     * This method purges all cached memory chunks
     * 
     */
    void purgeCaches();

    /**
     * This method does memcpy  from source buffer to destination buffer
     *
     * PLEASE NOTE: This method is NOT safe.
     *
     * @param dstBuffer
     * @param srcBuffer
     */
    void memcpy(DataBuffer dstBuffer, DataBuffer srcBuffer);


    /**
     * This method fills given INDArray with zeroes.
     *
     * PLEASE NOTE: Can't be efficiently used on views, .assign(0.0) will be used instead
     *
     * @param array
     */
    void memset(INDArray array);

    /**
     * This method temporary opens block out of any workspace scope.
     *
     * PLEASE NOTE: Do not forget to close this block.
     *
     * @return
     */
    MemoryWorkspace scopeOutOfWorkspaces();

    /**
     *  This method returns per-device bandwidth use for memory transfers
     */
    Map<Integer, Long> getBandwidthUse();

    /**
     * This method returns number of bytes allocated on specified device
     * @param deviceId
     * @return
     */
    long allocatedMemory(Integer deviceId);

    /**
     * This method releases Context (if current backend has one, sure)
     */
    void releaseCurrentContext();

    /**
     * Acquires the current thread's device execution context exactly as the backend does
     * before launching an op: native stream pointers and the BLAS library handle (cuBLAS on
     * CUDA) are re-fetched from the native launch context for the thread's current device.
     *
     * @throws UnsupportedOperationException on backends without per-thread device execution
     *         contexts (only available on the CUDA backend)
     */
    default void acquireCurrentDeviceContext() {
        throw new UnsupportedOperationException(
                "acquireCurrentDeviceContext is only available on the CUDA backend (" + getClass().getName() + ")");
    }

    /**
     * Number of Java wrapper objects the backend has created for the native BLAS library
     * handle (cuBLAS on CUDA) of the given device. The backend re-fetches the native handle
     * on every context acquisition for cross-device safety but must reuse its wrapper while
     * the native handle is unchanged, so this count only grows when the native handle really
     * changes (first use, device/context switch, or cached-context reset).
     *
     * @param deviceId device to query
     * @return cumulative wrapper creations for {@code deviceId}; 0 if none were created yet
     * @throws UnsupportedOperationException on backends without a BLAS handle per device
     *         (only available on the CUDA backend)
     */
    default long getBlasHandleWrapperCreations(int deviceId) {
        throw new UnsupportedOperationException(
                "getBlasHandleWrapperCreations is only available on the CUDA backend (" + getClass().getName() + ")");
    }

    /**
     * Get the deallocator service.
     * @return deallocator service
     */
    org.nd4j.linalg.api.memory.deallocation.DeallocatorService getDeallocatorService();

    /**
     * Calls GC if heap memory is pressured (above threshold).
     */
    void gcIfHeapPressured();

    /**
     * Get the periodic GC frequency.
     * @return frequency value
     */
    int getFrequency();

    /**
     * Set the periodic GC frequency.
     * @param frequency the frequency value
     */
    void setFrequency(int frequency);

    /**
     * Start periodic GC.
     */
    void startPeriodicGc();

    /**
     * Stop periodic GC.
     */
    void stopPeriodicGc();
}
