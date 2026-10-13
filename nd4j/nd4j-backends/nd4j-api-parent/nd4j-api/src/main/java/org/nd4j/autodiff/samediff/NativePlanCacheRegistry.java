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
package org.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;

import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

/**
 * Process-wide registry of the {@link SameDiff} instances that own a native DSP plan cache.
 *
 * <p>The native plan caches have no global native registry: each one is owned by exactly one
 * SameDiff ({@link SameDiff#getOrCreateNativePlanCache()}) and freed by it. A device-lifecycle
 * event (a Vulkan suspend for Android onPause, or recovery from a lost device) must drop every
 * compiled plan first, because compiled plans hold device-resident buffers (frozen weights,
 * replay handles, workspaces) that the backend teardown invalidates. {@link #clearAll()} runs
 * the existing per-instance invalidation entry point,
 * {@link SameDiff#clearDynamicShapePlanCache()}, on every registered instance: it closes the
 * instance's inference sessions (unpinning their executor plan handles) and clears its native
 * plan cache. Plans recompile lazily on the next execution.</p>
 *
 * <p>References are weak and compared by identity (SameDiff overrides equals/hashCode), so the
 * registry never keeps a graph alive and never conflates two structurally equal graphs.</p>
 */
@Slf4j
public final class NativePlanCacheRegistry {

    private static final List<WeakReference<SameDiff>> OWNERS = new ArrayList<>();

    private NativePlanCacheRegistry() {
    }

    /** Record that {@code sameDiff} now owns a native plan cache. Idempotent. */
    static void register(SameDiff sameDiff) {
        if (sameDiff == null) return;
        synchronized (OWNERS) {
            Iterator<WeakReference<SameDiff>> it = OWNERS.iterator();
            while (it.hasNext()) {
                SameDiff existing = it.next().get();
                if (existing == null) {
                    it.remove();
                } else if (existing == sameDiff) {
                    return;
                }
            }
            OWNERS.add(new WeakReference<>(sameDiff));
        }
    }

    /** Record that {@code sameDiff} freed its native plan cache. */
    static void unregister(SameDiff sameDiff) {
        if (sameDiff == null) return;
        synchronized (OWNERS) {
            Iterator<WeakReference<SameDiff>> it = OWNERS.iterator();
            while (it.hasNext()) {
                SameDiff existing = it.next().get();
                if (existing == null || existing == sameDiff) {
                    it.remove();
                }
            }
        }
    }

    /** Number of live SameDiff instances that currently own a native plan cache. */
    public static int liveOwnerCount() {
        synchronized (OWNERS) {
            return snapshotLocked().size();
        }
    }

    /**
     * Drop every compiled DSP plan of every live SameDiff instance through
     * {@link SameDiff#clearDynamicShapePlanCache()}. The native plan caches themselves stay
     * allocated (empty) and refill on the next execution.
     *
     * <p>A failure to clear one instance is collected and rethrown after every other instance
     * was cleared: a plan that could not be released may still pin device memory, so a
     * device-lifecycle caller must not proceed as if the caches were empty.</p>
     *
     * @return the number of instances cleared
     * @throws IllegalStateException if any instance failed to clear; its message names every
     *                               failing instance with its error (first failure as cause,
     *                               the others suppressed)
     */
    public static int clearAll() {
        List<SameDiff> owners;
        synchronized (OWNERS) {
            owners = snapshotLocked();
        }
        int cleared = 0;
        List<RuntimeException> failures = new ArrayList<>();
        StringBuilder detail = new StringBuilder();
        for (SameDiff sameDiff : owners) {
            try {
                sameDiff.clearDynamicShapePlanCache();
                cleared++;
            } catch (RuntimeException e) {
                failures.add(e);
                detail.append("\n  SameDiff@").append(Integer.toHexString(System.identityHashCode(sameDiff)))
                        .append(": ").append(e.getClass().getSimpleName()).append(": ").append(e.getMessage());
            }
        }
        if (!failures.isEmpty()) {
            IllegalStateException failure = new IllegalStateException("Clearing the native DSP plan caches failed for "
                    + failures.size() + " of " + owners.size() + " SameDiff instance(s):" + detail, failures.get(0));
            for (int i = 1; i < failures.size(); i++) {
                failure.addSuppressed(failures.get(i));
            }
            throw failure;
        }
        log.debug("Cleared the DSP plan caches of {} SameDiff instance(s)", cleared);
        return cleared;
    }

    private static List<SameDiff> snapshotLocked() {
        List<SameDiff> live = new ArrayList<>(OWNERS.size());
        Iterator<WeakReference<SameDiff>> it = OWNERS.iterator();
        while (it.hasNext()) {
            SameDiff sameDiff = it.next().get();
            if (sameDiff == null) {
                it.remove();
            } else {
                live.add(sameDiff);
            }
        }
        return live;
    }
}
