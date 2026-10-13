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
package org.eclipse.deeplearning4j.nd4j.backends;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * INT64 (LONG) reductions and copies on the Vulkan device path.
 *
 * <p>REDUCE_SAME Sum/ASum/Max/AMax/Min/AMin/Prod and the identity copies (SCALAR CopyPws,
 * PAIRWISE CopyPws/Copy2, BROADCAST CopyPws) admit 64-bit integer operands when the device
 * enables shaderInt64. Every case here is an eager device dispatch with no host fallback;
 * {@code INDArray#equalsWithEps} itself reduces a LONG cast on the device, which is the path
 * multi-device sharding tests use to compare results.</p>
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan INT64 reductions and identity copies")
public class VulkanInt64ReductionTest {

    private static final String VULKAN_BINDINGS_CLASS =
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";

    /** Exceeds Integer.MAX_VALUE so a 32-bit accumulator or copy would be detected. */
    private static final long WIDE = 3_000_000_000L;

    @BeforeAll
    static void requireVulkan() {
        // Initialize the ND4J backend first: NativeOpsHolder resolves the backend's native
        // ops class, which only exists once the backend has been loaded.
        Nd4j.getBackend();
        assumeTrue(VULKAN_BINDINGS_CLASS.equals(
                        NativeOpsHolder.getInstance().getDeviceNativeOps().getClass().getName()),
                "INT64 device reductions are asserted on the Vulkan backend");
    }

    private static INDArray longs2x4() {
        return Nd4j.createFromArray(new long[]{1, 2, 3, 4, 5, 6, 7, 8}).reshape(2, 4);
    }

    @Test
    public void testFullSumKeepsLongDtypeAndValue() {
        INDArray sum = longs2x4().sum();
        assertEquals(DataType.LONG, sum.dataType());
        assertEquals(36L, sum.getLong(0));
        assertEquals(36L, longs2x4().sumNumber().longValue());
    }

    @Test
    public void testDimensionalSums() {
        INDArray x = longs2x4();
        INDArray rows = x.sum(1);
        assertEquals(DataType.LONG, rows.dataType());
        assertArrayEquals(new long[]{10, 26}, rows.toLongVector());
        assertArrayEquals(new long[]{6, 8, 10, 12}, x.sum(0).toLongVector());
    }

    @Test
    public void testSumAccumulatesBeyondInt32() {
        INDArray wide = Nd4j.createFromArray(new long[]{WIDE, WIDE, WIDE, 1L});
        assertEquals(3 * WIDE + 1L, wide.sumNumber().longValue());
        INDArray wide2d = Nd4j.createFromArray(new long[]{WIDE, WIDE, 1L, 2L}).reshape(2, 2);
        assertArrayEquals(new long[]{2 * WIDE, 3L}, wide2d.sum(1).toLongVector());
    }

    @Test
    public void testMaxMinProdAndAbsoluteReductions() {
        INDArray x = longs2x4();
        assertEquals(8L, x.maxNumber().longValue());
        assertEquals(1L, x.minNumber().longValue());
        assertArrayEquals(new long[]{4, 8}, x.max(1).toLongVector());
        assertArrayEquals(new long[]{1, 2, 3, 4}, x.min(0).toLongVector());
        INDArray small = Nd4j.createFromArray(new long[]{1, 2, 3, 4, 5, 6});
        assertEquals(720L, small.prodNumber().longValue());
        INDArray signed = Nd4j.createFromArray(new long[]{-WIDE, 2L, -3L});
        assertEquals(WIDE, signed.amaxNumber().longValue());
        assertEquals(2L, signed.aminNumber().longValue());
    }

    @Test
    public void testBooleanCastToLongThenSum() {
        INDArray f = Nd4j.rand(DataType.FLOAT, 8, 32);
        float[] host = f.data().asFloat();
        long expected = 0;
        for (float v : host) {
            if (v < 0.5f) expected++;
        }
        INDArray asLong = f.lt(0.5).castTo(DataType.LONG);
        assertEquals(DataType.LONG, asLong.dataType());
        assertEquals(expected, asLong.sumNumber().longValue());
    }

    @Test
    public void testEqualsWithEpsReducesOnDevice() {
        INDArray f = Nd4j.rand(DataType.FLOAT, 8, 32);
        assertTrue(f.equalsWithEps(f.dup(), 1e-5));
        INDArray other = f.dup();
        other.putScalar(3, other.getFloat(3) + 1.0f);
        assertTrue(!f.equalsWithEps(other, 1e-5));
    }

    @Test
    public void testLongAssignAndCopies() {
        INDArray z = Nd4j.zeros(DataType.LONG, 4);
        z.assign(WIDE);
        assertArrayEquals(new long[]{WIDE, WIDE, WIDE, WIDE}, z.toLongVector());

        INDArray source = Nd4j.createFromArray(new long[]{WIDE, 2L, 3L, WIDE + 4L}).reshape(2, 2);
        INDArray copy = Nd4j.zeros(DataType.LONG, 2, 2);
        copy.assign(source);
        assertArrayEquals(source.toLongVector(), copy.toLongVector());

        // Strided view copied to dense storage.
        INDArray transposedDup = source.transpose().dup();
        assertArrayEquals(new long[]{WIDE, 3L, 2L, WIDE + 4L},
                transposedDup.reshape(4).toLongVector());

        // Row-vector broadcast copy into a matrix.
        INDArray row = Nd4j.createFromArray(new long[]{WIDE, 7L});
        INDArray target = Nd4j.zeros(DataType.LONG, 3, 2);
        target.assign(row.reshape(1, 2).broadcast(3, 2));
        assertArrayEquals(new long[]{WIDE, 7L, WIDE, 7L, WIDE, 7L},
                target.reshape(6).toLongVector());
    }
}
