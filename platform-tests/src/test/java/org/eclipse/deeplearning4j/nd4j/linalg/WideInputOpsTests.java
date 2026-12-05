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

package org.eclipse.deeplearning4j.nd4j.linalg;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Stack;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Ops whose operand count is unbounded, run with more than 16 inputs: the count a Vulkan recorded op was once
 * capped at regardless of the device. One op call must bind every input. Concat and stack record ONE module over
 * all operands, so on a Vulkan device whose queried storage-buffer limit
 * (min(maxPerStageDescriptorStorageBuffers, maxDescriptorSetStorageBuffers)) is below the binding count, admission
 * must reject them and name that limit; otherwise they must be exact. Batched kv_scatter splits whole
 * (static, present) pairs past the device limit, so it is always exact. On Vulkan every successful call is ONE
 * eager descriptor pass on the calling thread.
 */
@NativeTag
public class WideInputOpsTests extends BaseNd4jTestWithBackends {

    private static final String DEVICE_LIMIT_REASON = "storage-buffer descriptor limit";

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcatManyInputs(Nd4jBackend backend) {
        final int count = 24;
        final int rows = 2;
        final int cols = 3;
        INDArray[] inputs = new INDArray[count];
        float[] expected = new float[count * rows * cols];
        for (int a = 0; a < count; a++) {
            float[] data = new float[rows * cols];
            for (int i = 0; i < rows * cols; i++) {
                data[i] = a * 100 + i + 1;
                expected[a * rows * cols + i] = data[i];
            }
            inputs[a] = Nd4j.createFromArray(data).reshape('c', rows, cols);
        }
        final int bindings = count + 1;
        if (deviceRejects(bindings)) {
            assertRejectedByDeviceLimit(() -> Nd4j.exec(new Concat(0, inputs)), "concat of " + count + " inputs");
            return;
        }
        long passesBefore = callingThreadEagerPasses();
        INDArray result = Nd4j.exec(new Concat(0, inputs))[0];
        assertSingleEagerPass(passesBefore, "concat of " + count + " inputs");
        assertArrayEquals(new long[] {(long) count * rows, cols}, result.shape(), "concat shape");
        assertArrayEquals(expected, result.dup('c').data().asFloat(), 0.0f, "concat of " + count + " inputs");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStackManyInputs(Nd4jBackend backend) {
        final int count = 24;
        final int width = 3;
        INDArray[] inputs = new INDArray[count];
        float[] expected = new float[count * width];
        for (int a = 0; a < count; a++) {
            float[] data = new float[width];
            for (int e = 0; e < width; e++) {
                data[e] = a * 100 + e + 1;
                expected[a * width + e] = data[e];
            }
            inputs[a] = Nd4j.createFromArray(data);
        }
        final int bindings = count + 1;
        if (deviceRejects(bindings)) {
            assertRejectedByDeviceLimit(() -> Nd4j.exec(new Stack(inputs, 0)), "stack of " + count + " inputs");
            return;
        }
        long passesBefore = callingThreadEagerPasses();
        INDArray result = Nd4j.exec(new Stack(inputs, 0))[0];
        assertSingleEagerPass(passesBefore, "stack of " + count + " inputs");
        assertArrayEquals(new long[] {count, width}, result.shape(), "stack shape");
        assertArrayEquals(expected, result.dup('c').data().asFloat(), 0.0f, "stack of " + count + " inputs");
    }

    /**
     * Batched kv_scatter over 10 (static, present) pairs - 20 inputs - in ONE call: every static buffer gets its
     * own present's last position written at cachePos, and every other position is untouched.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchedKvScatterManyPairs(Nd4jBackend backend) {
        final int pairs = 10;
        final int heads = 2;
        final int maxKvLen = 5;
        final int seqLen = 4;
        final int dim = 3;
        final int cachePos = 2;
        INDArray[] statics = new INDArray[pairs];
        INDArray[] presents = new INDArray[pairs];
        float[][] staticData = new float[pairs][];
        float[][] presentData = new float[pairs][];
        for (int p = 0; p < pairs; p++) {
            staticData[p] = new float[heads * maxKvLen * dim];
            for (int i = 0; i < staticData[p].length; i++) {
                staticData[p][i] = -(p * 1000 + i + 1);
            }
            presentData[p] = new float[heads * seqLen * dim];
            for (int i = 0; i < presentData[p].length; i++) {
                presentData[p][i] = p * 1000 + i + 1;
            }
            statics[p] = Nd4j.createFromArray(staticData[p]).reshape('c', 1, heads, maxKvLen, dim);
            presents[p] = Nd4j.createFromArray(presentData[p]).reshape('c', 1, heads, seqLen, dim);
        }

        long passesBefore = callingThreadEagerPasses();
        Nd4j.exec(new KvScatter(statics, presents, cachePos));
        assertSingleEagerPass(passesBefore, "batched kv_scatter of " + pairs + " pairs");

        for (int p = 0; p < pairs; p++) {
            float[] actual = statics[p].dup('c').data().asFloat();
            for (int h = 0; h < heads; h++) {
                for (int s = 0; s < maxKvLen; s++) {
                    for (int d = 0; d < dim; d++) {
                        int staticIndex = (h * maxKvLen + s) * dim + d;
                        float expected = s == cachePos
                                ? presentData[p][(h * seqLen + (seqLen - 1)) * dim + d]
                                : staticData[p][staticIndex];
                        assertEquals(expected, actual[staticIndex], 0.0f,
                                "pair " + p + " static (0, " + h + ", " + s + ", " + d + ")");
                    }
                }
            }
        }
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    /**
     * True on Vulkan when the device's queried storage-buffer limit is known and below {@code bindings}: one
     * module cannot bind that many operands there, and admission must say so instead of computing.
     */
    private static boolean deviceRejects(int bindings) {
        if (!isVulkanBackend()) {
            return false;
        }
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int limit = NativeOpsHolder.getInstance().getVulkanNativeOps().vulkanGetMaxStorageBuffersPerDispatch(device);
        return limit >= 0 && limit < bindings;
    }

    private static void assertRejectedByDeviceLimit(Runnable op, String label) {
        Throwable thrown = assertThrows(Exception.class, op::run, label + " must be rejected by the device limit");
        StringBuilder messages = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            messages.append(t.getMessage()).append(" | ");
            if (t.getCause() == t) {
                break;
            }
        }
        assertTrue(messages.toString().contains(DEVICE_LIMIT_REASON),
                label + " must name the device's " + DEVICE_LIMIT_REASON + ", got: " + messages);
    }

    /** Eager descriptor passes this thread has run on Vulkan; -1 on every other backend. */
    private static long callingThreadEagerPasses() {
        if (!isVulkanBackend()) {
            return -1;
        }
        long passes = NativeOpsHolder.getInstance().getVulkanNativeOps().vulkanGetEagerReplayCount();
        assertTrue(passes >= 0, "Vulkan eager pass counter must be readable, got " + passes);
        return passes;
    }

    /** On Vulkan, asserts exactly one eager descriptor pass ran since {@code before}. */
    private static void assertSingleEagerPass(long before, String label) {
        if (!isVulkanBackend()) {
            return;
        }
        assertEquals(before + 1, callingThreadEagerPasses(), label + " must run as ONE Vulkan eager pass");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
