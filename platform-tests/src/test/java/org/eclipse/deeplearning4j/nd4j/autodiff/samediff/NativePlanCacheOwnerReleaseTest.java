/*
 *  ******************************************************************************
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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The release of a graph's native plan cache. {@code freeAbandonedNativePlanCache} returns 1 once the cache is gone
 * and 0 when a plan or lease survived its teardown (a borrower outlived the owner); then the cache must be kept, still
 * counted, and released again by the DeallocatorService's retry. {@code freeNativePlanCache} returns 0 when a live
 * borrower's lease keeps the cache and -1 when its teardown failed; a failure is raised, never taken for a lease.
 */
public class NativePlanCacheOwnerReleaseTest {

    private static final String REFUSAL = "injected: a lease survived the teardown";
    private static final String TEARDOWN_FAILURE = "injected: plan teardown failed";

    @Test
    void abandonedCacheIsDestroyed() {
        NativeOps ops = Nd4j.getNativeOps();
        Pointer cache = ops.createNativePlanCache();
        assertNotNull(cache);
        assertEquals(1, ops.freeAbandonedNativePlanCache(cache), ops.lastErrorMessage());
        assertEquals(1, ops.freeAbandonedNativePlanCache(null), "a null cache is already gone");
    }

    @Test
    void unleasedCacheIsDestroyed() {
        NativeOps ops = Nd4j.getNativeOps();
        Pointer cache = ops.createNativePlanCache();
        assertNotNull(cache);
        assertEquals(1, ops.freeNativePlanCache(cache), ops.lastErrorMessage());
        assertEquals(1, ops.freeNativePlanCache(null), "a null cache is already gone");
    }

    @Test
    void failedFreeIsRaisedAndKeepsTheCache() {
        AtomicBoolean fail = new AtomicBoolean(true);
        NativePlanCacheOwner owner = NativePlanCacheOwner.create(
                injecting(Nd4j.getNativeOps(), fail, "freeNativePlanCache", -1, TEARDOWN_FAILURE));
        Pointer cache = owner.cache();
        assertNotNull(cache);
        int before = NativePlanCacheOwner.frozenCacheCount();
        owner.markHoldsFrozenPlan();

        IllegalStateException failure = assertThrows(IllegalStateException.class, owner::free);
        assertTrue(failure.getMessage().contains(TEARDOWN_FAILURE), failure.getMessage());
        assertSame(cache, owner.cache(), "a failed teardown must keep the cache");
        assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(), "a kept cache keeps its frozen count");

        fail.set(false);
        assertTrue(owner.free(), "the retry destroys the cache");
        assertNull(owner.cache());
        assertEquals(before, NativePlanCacheOwner.frozenCacheCount(), "the destroyed cache leaves the count");
    }

    @Test
    void leasedFreeIsRefusedWithoutFailure() {
        AtomicBoolean lease = new AtomicBoolean(true);
        NativePlanCacheOwner owner = NativePlanCacheOwner.create(
                injecting(Nd4j.getNativeOps(), lease, "freeNativePlanCache", 0, REFUSAL));
        Pointer cache = owner.cache();
        assertNotNull(cache);

        assertFalse(owner.free(), "a leased cache is kept for its collection-time release");
        assertSame(cache, owner.cache());

        lease.set(false);
        assertTrue(owner.free());
        assertNull(owner.cache());
    }

    @Test
    void refusedReleaseKeepsTheCacheForRetry() {
        AtomicBoolean refuse = new AtomicBoolean(true);
        NativePlanCacheOwner owner = NativePlanCacheOwner.create(
                injecting(Nd4j.getNativeOps(), refuse, "freeAbandonedNativePlanCache", 0, REFUSAL));
        Pointer cache = owner.cache();
        assertNotNull(cache);
        int before = NativePlanCacheOwner.frozenCacheCount();
        owner.markHoldsFrozenPlan();
        assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount());

        IllegalStateException failure = assertThrows(IllegalStateException.class,
                () -> owner.deallocator().deallocate());
        assertTrue(failure.getMessage().contains(REFUSAL), failure.getMessage());
        assertSame(cache, owner.cache(), "a refused release must keep the cache");
        assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(),
                "a kept cache keeps its frozen count");

        refuse.set(false);
        owner.deallocator().deallocate();
        assertNull(owner.cache(), "the retry destroys the cache");
        assertEquals(before, NativePlanCacheOwner.frozenCacheCount(), "the destroyed cache leaves the count");
    }

    /**
     * The real native ops, except that while {@code active} is set {@code freeMethod} returns {@code result} without
     * freeing anything and the last error message is {@code message}.
     */
    private static NativeOps injecting(NativeOps real, AtomicBoolean active, String freeMethod, int result,
                                       String message) {
        return (NativeOps) Proxy.newProxyInstance(NativeOps.class.getClassLoader(), new Class<?>[]{NativeOps.class},
                (proxy, method, args) -> {
                    if (active.get() && method.getName().equals(freeMethod)) {
                        return result;
                    }
                    if (active.get() && method.getName().equals("lastErrorMessage")) {
                        return message;
                    }
                    try {
                        return method.invoke(real, args);
                    } catch (InvocationTargetException e) {
                        throw e.getCause();
                    }
                });
    }
}
