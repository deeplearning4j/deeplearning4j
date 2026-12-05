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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.execution.input.Operands;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Collections of arrays that mean the arrays themselves, not their values. INDArray.equals compares values within
 * Nd4j.EPS_THRESHOLD through device ops and throws when either array is closed; INDArray.hashCode runs a native hash of
 * the contents. A collection that finds, removes or hashes its arrays through those either takes the wrong array or
 * fails on a closed one.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class ArrayIdentityCollectionsTest extends BaseNd4jTestWithBackends {

    /**
     * The reuse cache evicts its oldest array to make room. That array's buffer may have been closed while it waited in
     * the cache (a shared buffer force-closed through a view, or freed by the deallocator); allocate skips such arrays,
     * and eviction must drop it without comparing its values. The cache is per thread, so this runs on a new thread,
     * and the static cache settings are restored afterwards.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cacheEvictionOfAClosedArray(Nd4jBackend backend) throws InterruptedException {
        AtomicLong savedMax = ArrayCacheMemoryMgr.getMaxCacheBytes();
        AtomicLong savedSize = ArrayCacheMemoryMgr.getCurrentCacheSize();
        boolean savedEnabled = ArrayCacheMemoryMgr.isCacheEnabled();
        AtomicReference<Throwable> failure = new AtomicReference<>();
        try {
            // room for two FLOAT[4] arrays (16 bytes each)
            ArrayCacheMemoryMgr.setCurrentCacheSize(new AtomicLong(0));
            ArrayCacheMemoryMgr.setMaxCacheBytes(new AtomicLong(32));
            ArrayCacheMemoryMgr.setEnableCache(true);

            Thread worker = new Thread(() -> {
                try {
                    ArrayCacheMemoryMgr mgr = new ArrayCacheMemoryMgr();
                    INDArray oldest = Nd4j.create(DataType.FLOAT, 4);
                    INDArray second = Nd4j.create(DataType.FLOAT, 4);
                    INDArray third = Nd4j.create(DataType.FLOAT, 4);
                    long oldestId = oldest.getId();
                    long secondId = second.getId();
                    long thirdId = third.getId();

                    mgr.release(oldest);
                    mgr.release(second);
                    oldest.close();
                    // no room for third: oldest is evicted
                    mgr.release(third);

                    Set<Long> cached = ArrayCacheMemoryMgr.getLruCache();
                    assertFalse(cached.contains(oldestId), "the evicted array is still cached");
                    assertTrue(cached.contains(secondId), "the second array was dropped");
                    assertTrue(cached.contains(thirdId), "the third array was not cached");
                    assertEquals(32, ArrayCacheMemoryMgr.getCurrentCacheSize().get(), "cached bytes");
                    ArrayCacheMemoryMgr.clearCacheState();
                    second.close();
                    third.close();
                } catch (Throwable t) {
                    failure.set(t);
                }
            });
            worker.start();
            worker.join();
        } finally {
            ArrayCacheMemoryMgr.setMaxCacheBytes(savedMax);
            ArrayCacheMemoryMgr.setCurrentCacheSize(savedSize);
            ArrayCacheMemoryMgr.setEnableCache(savedEnabled);
        }
        if (failure.get() != null) {
            throw new AssertionError("eviction of a closed cached array failed", failure.get());
        }
    }

    /**
     * Operands.asCollection lists its pairs in order of addition, each with its own array, without hashing the arrays'
     * contents: two arrays of equal values both stay, and a closed array is listed rather than failing.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void operandsCollectionKeepsOrderAndIdentity(Nd4jBackend backend) {
        INDArray a = Nd4j.zeros(DataType.FLOAT, 2);
        INDArray b = Nd4j.zeros(DataType.FLOAT, 2);
        INDArray closed = Nd4j.create(DataType.FLOAT, 2);
        closed.close();
        Operands operands = new Operands().addArgument("a", a).addArgument("b", b).addArgument("closed", closed);

        Collection<Pair<Operands.NodeDescriptor, INDArray>> pairs = operands.asCollection();
        List<String> names = new ArrayList<>();
        List<INDArray> arrays = new ArrayList<>();
        for (Pair<Operands.NodeDescriptor, INDArray> pair : pairs) {
            names.add(pair.getFirst().getName());
            arrays.add(pair.getSecond());
        }
        assertEquals(Arrays.asList("a", "b", "closed"), names, "pairs in order of addition");
        assertSame(a, arrays.get(0), "a's array");
        assertSame(b, arrays.get(1), "b's array, equal in value to a's");
        assertSame(closed, arrays.get(2), "the closed array");
    }
}
