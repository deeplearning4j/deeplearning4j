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

package org.eclipse.deeplearning4j.nd4j.linalg.indexing;

import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.activations.impl.ActivationSoftmax;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.lossfunctions.impl.LossMCXENT;
import org.nd4j.common.tests.tags.NativeTag;

import static org.junit.jupiter.api.Assertions.*;

@NativeTag
public class CompareAndSetIsolationTest extends BaseNd4jTestWithBackends {

    @Test
    public void testCompareAndSetExtraArgsPointerInitializedForFloat() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        CompareAndSet op = new CompareAndSet(Nd4j.create(new float[]{0.1f, 0.2f, 0.3f}), 1.0, Conditions.lessThan(0.2));

        DataBuffer extraArgs = op.extraArgsDataBuff(DataType.FLOAT);
        assertNotNull(extraArgs);
        assertNotNull(extraArgs.pointer(), "pointer() should be initialized");
        assertTrue(extraArgs.pointer().address() != 0L, "pointer() address should be initialized");
        assertNotNull(extraArgs.addressPointer(), "addressPointer() should be initialized");
        assertTrue(extraArgs.addressPointer().address() != 0L, "addressPointer() should be initialized");
    }

    @Test
    public void testCompareAndSetExtraArgsPointerInitializedForDouble() {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        CompareAndSet op = new CompareAndSet(Nd4j.create(new double[]{1.0, 2.0, 0.0, 4.0, 5.0}), 3.0, Conditions.lessThan(2.0));

        DataBuffer extraArgs = op.extraArgsDataBuff(DataType.DOUBLE);
        assertNotNull(extraArgs);
        assertNotNull(extraArgs.pointer(), "pointer() should be initialized");
        assertTrue(extraArgs.pointer().address() != 0L, "pointer() address should be initialized");
        assertNotNull(extraArgs.addressPointer(), "addressPointer() should be initialized");
        assertTrue(extraArgs.addressPointer().address() != 0L, "addressPointer() should be initialized");
    }

    /**
     * The executioner resolves CompareAndSet's extra args from the same cached
     * {@link CompareAndSet#extraArgsDataBuff(DataType)} buffer, but which pointer of it reaches native
     * code is backend specific:
     * <ul>
     *   <li>CPU passes the realized host {@link DataBuffer#pointer()} straight to JNI (and throws when it
     *       is uninitialized), so it must carry its element count.</li>
     *   <li>CUDA passes the device (special) pointer of the constant buffer, which
     *       {@link DataBuffer#platformAddress()} exposes; the host primary is a separate allocation.</li>
     *   <li>Vulkan passes {@link DataBuffer#addressPointer()}, i.e. the host view.</li>
     * </ul>
     * Every backend materializes a host copy of the constant, so the host pointer is asserted
     * everywhere. The op is then executed: the compare/set values only take effect if the marshalled
     * extra args were read correctly.
     */
    @Test
    public void testNativeExecutionerResolvesCompareAndSetExtraArgsPointerForFloat() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        INDArray x = Nd4j.create(new float[]{1.0e-7f, 0.8f, 0.2f}, new long[]{1, 3}, DataType.FLOAT);
        CompareAndSet op = new CompareAndSet(x, 1.0e-6, Conditions.lessThan(1.0e-6));

        assertExecutionerExtraArgsPointer(op.extraArgsDataBuff(DataType.FLOAT));

        Nd4j.getExecutioner().exec(op);

        assertEquals(1.0e-6f, x.getFloat(0), 1.0e-7f);
        assertEquals(0.8f, x.getFloat(1), 1.0e-7f);
        assertEquals(0.2f, x.getFloat(2), 1.0e-7f);
    }

    @Test
    public void testNativeExecutionerResolvesCompareAndSetExtraArgsPointerForDouble() {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        INDArray x = Nd4j.create(new double[]{1.0, 2.0, 0.0, 4.0, 5.0}, new long[]{1, 5}, DataType.DOUBLE);
        CompareAndSet op = new CompareAndSet(x, 3.0, Conditions.lessThan(2.0));

        assertExecutionerExtraArgsPointer(op.extraArgsDataBuff(DataType.DOUBLE));

        Nd4j.getExecutioner().exec(op);

        assertEquals(Nd4j.create(new double[]{3.0, 2.0, 3.0, 4.0, 5.0}, new long[]{1, 5}, DataType.DOUBLE), x);
    }

    /** Asserts the pointer the active executioner hands to native code for these extra args. */
    private static void assertExecutionerExtraArgsPointer(DataBuffer extraArgs) {
        assertNotNull(extraArgs, "CompareAndSet must materialize an extra-args buffer");
        Pointer host = extraArgs.pointer();
        assertNotNull(host, "Extra args must have a host pointer");
        assertTrue(host.address() != 0L, "Extra args host pointer must be non-zero");
        OpExecutioner.ExecutionerType type = Nd4j.getExecutioner().type();
        switch (type) {
            case NATIVE_CPU:
                // NativeOpExecutioner.getPointerForExtraArgs hands this host pointer straight to JNI.
                assertTrue(host.limit() > 0, "Extra args pointer should retain element count metadata for JNI marshalling");
                break;
            case CUDA:
                // CudaExecutioner passes AtomicAllocator.getPointer(buffer), i.e. dbSpecialBuffer: the
                // replicated device copy of the constant, exposed generically as platformAddress().
                long special = assertDoesNotThrow(() -> extraArgs.platformAddress(),
                        "CUDA extra args must have a special (device) buffer");
                assertTrue(special != 0L, "CUDA extra args special pointer must be non-zero");
                assertNotEquals(host.address(), special,
                        "CUDA must pass the replicated special buffer, not the host primary");
                break;
            case VULKAN:
                // VulkanExecutioner passes addressPointer(), the host view.
                assertNotNull(extraArgs.addressPointer(), "Vulkan extra args addressPointer() must exist");
                assertEquals(host.address(), extraArgs.addressPointer().address(),
                        "Vulkan extra args addressPointer() must be the host view");
                break;
            default:
                // Other executioners: the host pointer asserted above is the shared requirement.
                break;
        }
    }

    @Test
    public void testCompareAndSetExecutesForDouble() {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        INDArray array = Nd4j.create(new double[]{1.0, 2.0, 0.0, 4.0, 5.0});
        INDArray expected = Nd4j.create(new double[]{3.0, 2.0, 3.0, 4.0, 5.0});

        Nd4j.getExecutioner().exec(new CompareAndSet(array, 3.0, Conditions.lessThan(2.0)));

        assertEquals(expected, array);
    }

    /**
     * Verify that CompareAndSet (opNum=13 in TRANSFORM_SAME) produces the correct output
     * when executed through the standard executioner API with a FloatPointer-backed extraArgs.
     *
     * <p>This test uses the high-level executioner path to ensure the extraArgs pointer is
     * correctly resolved for the current backend (CPU or CUDA). Directly constructing a
     * raw FloatPointer and passing it to execTransformSame would only work on CPU because
     * the CUDA kernel requires a device-side pointer for extraParams; the executioner's
     * getPointerForExtraArgs / AtomicAllocator handles this backend-specific resolution.</p>
     *
     * Input: [1.0e-7, 0.8, 0.2], condition: less-than 1.0e-6, set-value: 1.0e-6
     * Expected: element 0 (1.0e-7 < 1.0e-6) → 1.0e-6; elements 1 and 2 unchanged.
     */
    @Test
    public void testDirectNativeCompareAndSetExecWithFloatPointer() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        INDArray x = Nd4j.create(new float[]{1.0e-7f, 0.8f, 0.2f}, new long[]{1, 3}, DataType.FLOAT);
        INDArray z = x.dup();

        // Use CompareAndSet op with LESS_THAN (mode index 2): compare=1e-6, set=1e-6, eps=1e-5
        // This matches what the original test was constructing manually in extraArgs[0..3].
        Nd4j.getExecutioner().exec(new CompareAndSet(z, 1.0e-6, Conditions.lessThan(1.0e-6)));

        assertEquals(1.0e-6f, z.getFloat(0), 1.0e-7f);
        assertEquals(0.8f, z.getFloat(1), 1.0e-7f);
        assertEquals(0.2f, z.getFloat(2), 1.0e-7f);
    }

    @Test
    public void testLossMcxentSoftmaxClippingExecutesForFloat() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        INDArray labels = Nd4j.create(new float[]{1.0f, 0.0f, 0.0f}, new long[]{1, 3}, DataType.FLOAT);
        INDArray preOutput = Nd4j.create(new float[]{-120.0f, 5.0f, 2.0f}, new long[]{1, 3}, DataType.FLOAT);

        LossMCXENT loss = new LossMCXENT();
        double score = loss.computeScore(labels, preOutput, new ActivationSoftmax(), null, false);

        assertTrue(Double.isFinite(score), "LossMCXENT score should be finite for float softmax clipping");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
