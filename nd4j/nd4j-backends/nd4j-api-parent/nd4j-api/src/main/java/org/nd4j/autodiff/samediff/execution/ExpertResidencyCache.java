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

package org.nd4j.autodiff.samediff.execution;

import lombok.Getter;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Fluid Subgraph Residency (FSR) cache for Mixture-of-Experts (MoE) layers
 * larger than device memory.
 *
 * <p>Implements the exact-residency contract:
 * <ul>
 *   <li><b>Persistent expert-to-slot address map:</b> experts live in fixed
 *       resident slots across tokens; moving bytes changes physical slot
 *       addresses, never arithmetic, routing, or token selection.</li>
 *   <li><b>Whole-window union leases:</b> every expert in a multi-token window's
 *       routing union is leased BEFORE any eviction runs, guaranteeing that
 *       active demand (including hits occurring later in the union) can never
 *       be evicted out from under execution.</li>
 *   <li><b>CLOCK second-chance eviction:</b> hits set a second-chance bit;
 *       only unleased slots with reference bit cleared are evictable.</li>
 *   <li><b>Bounded next-layer prefetch:</b> speculative forecasts only use
 *       unleased evictable capacity, yield to demand, leave map entries invalid
 *       on load failure, and never alter authoritative routing.</li>
 *   <li><b>Locality profiler:</b> records complete routing observations
 *       (hits + misses) to report live expert union size, cold bytes read, and
 *       whether the observed working set fits the slot budget.</li>
 * </ul>
 */
public class ExpertResidencyCache {

    /** Callback that loads one expert's payload into the assigned resident slot. */
    public interface ExpertLoader {
        /**
         * Load {@code expertKey} into physical {@code slotIndex}.
         * Returns {@code true} only after all components (gate/up/down + scales)
         * succeeded; returning {@code false} leaves the slot unpublished.
         */
        boolean loadIntoSlot(long expertKey, int slotIndex);
    }

    @Getter
    public static final class WindowLease implements AutoCloseable {
        private final ExpertResidencyCache owner;
        private final int[] slotIndices;
        private final long[] expertKeys;
        private final int hits;
        private final int misses;
        private boolean released = false;

        WindowLease(ExpertResidencyCache owner,
                    long[] expertKeys,
                    int[] slotIndices,
                    int hits,
                    int misses) {
            this.owner = owner;
            this.expertKeys = expertKeys;
            this.slotIndices = slotIndices;
            this.hits = hits;
            this.misses = misses;
        }

        public int slotForExpert(long expertKey) {
            for (int i = 0; i < expertKeys.length; i++) {
                if (expertKeys[i] == expertKey) {
                    return slotIndices[i];
                }
            }
            return -1;
        }

        @Override
        public void close() {
            if (!released) {
                released = true;
                owner.releaseSlots(slotIndices);
            }
        }
    }

    @Getter
    public static final class LocalityReport {
        private final int capacitySlots;
        private final long bytesPerExpert;
        private final int observedUniqueExperts;
        private final long totalDemandHits;
        private final long totalDemandMisses;
        private final long prefetchHits;
        private final long prefetchLoads;
        private final long prefetchWasted;
        private final long coldBytesRead;
        private final boolean unionFitsBudget;

        LocalityReport(int capacitySlots,
                       long bytesPerExpert,
                       int observedUniqueExperts,
                       long totalDemandHits,
                       long totalDemandMisses,
                       long prefetchHits,
                       long prefetchLoads,
                       long prefetchWasted,
                       long coldBytesRead,
                       boolean unionFitsBudget) {
            this.capacitySlots = capacitySlots;
            this.bytesPerExpert = bytesPerExpert;
            this.observedUniqueExperts = observedUniqueExperts;
            this.totalDemandHits = totalDemandHits;
            this.totalDemandMisses = totalDemandMisses;
            this.prefetchHits = prefetchHits;
            this.prefetchLoads = prefetchLoads;
            this.prefetchWasted = prefetchWasted;
            this.coldBytesRead = coldBytesRead;
            this.unionFitsBudget = unionFitsBudget;
        }
    }

    private static final class SlotEntry {
        boolean valid = false;
        long expertKey = -1L;
        boolean secondChance = false;
        int leaseCount = 0;
        boolean loadedByPrefetch = false;
        boolean touchedByDemand = false;
    }

    private final int capacitySlots;
    private final long bytesPerExpert;
    private final SlotEntry[] slots;
    private final Map<Long, Integer> expertToSlot = new HashMap<>();
    private final Set<Long> observedUnion = new HashSet<>();
    private int clockHand = 0;

    private long demandHits = 0L;
    private long demandMisses = 0L;
    private long prefetchLoads = 0L;
    private long prefetchHits = 0L;
    private long prefetchWasted = 0L;
    private long coldBytesRead = 0L;

    public ExpertResidencyCache(int capacitySlots, long bytesPerExpert) {
        if (capacitySlots <= 0) {
            throw new IllegalArgumentException("capacitySlots must be positive");
        }
        if (bytesPerExpert <= 0L) {
            throw new IllegalArgumentException("bytesPerExpert must be positive");
        }
        this.capacitySlots = capacitySlots;
        this.bytesPerExpert = bytesPerExpert;
        this.slots = new SlotEntry[capacitySlots];
        for (int i = 0; i < capacitySlots; i++) {
            this.slots[i] = new SlotEntry();
        }
    }

    /** Pack {@code (layerIdx, expertIdx)} into a single 64-bit expert key. */
    public static long expertKey(int layerIdx, int expertIdx) {
        return (((long) layerIdx) << 32) | (expertIdx & 0xFFFFFFFFL);
    }

    /**
     * Acquire leases for the complete deduplicated union of experts required
     * by the current execution window. Protects ALL hits before selecting any
     * CLOCK eviction victims for misses.
     */
    public synchronized WindowLease acquireWindow(long[] requiredExperts, ExpertLoader loader) {
        Objects.requireNonNull(requiredExperts, "requiredExperts");
        Objects.requireNonNull(loader, "loader");

        Set<Long> uniqueSet = new LinkedHashSet<>();
        for (long key : requiredExperts) {
            uniqueSet.add(key);
            observedUnion.add(key);
        }
        if (uniqueSet.size() > capacitySlots) {
            throw new IllegalStateException(
                    "Active window expert union (" + uniqueSet.size()
                            + ") exceeds resident pool capacity (" + capacitySlots + ")");
        }

        long[] unique = new long[uniqueSet.size()];
        int[] assignedSlots = new int[unique.length];
        Arrays.fill(assignedSlots, -1);
        int idx = 0;
        for (long key : uniqueSet) {
            unique[idx++] = key;
        }

        int hits = 0;
        int misses = 0;

        // Pass 1: protect every resident hit FIRST so later hits in the same
        // union can never be evicted while resolving earlier misses.
        for (int i = 0; i < unique.length; i++) {
            Integer existing = expertToSlot.get(unique[i]);
            if (existing != null) {
                SlotEntry slot = slots[existing];
                slot.leaseCount++;
                slot.secondChance = true;
                if (slot.loadedByPrefetch && !slot.touchedByDemand) {
                    prefetchHits++;
                }
                slot.touchedByDemand = true;
                assignedSlots[i] = existing;
                hits++;
                demandHits++;
            }
        }

        // Pass 2: admit misses via CLOCK eviction; on any load failure, release
        // all acquired leases and keep failed map entries invalid.
        try {
            for (int i = 0; i < unique.length; i++) {
                if (assignedSlots[i] >= 0) continue;
                int victimIdx = selectVictimSlotLocked();
                if (victimIdx < 0) {
                    throw new IllegalStateException("No evictable slot available for expert " + unique[i]);
                }
                evictSlotLocked(victimIdx);
                SlotEntry slot = slots[victimIdx];
                // Reserve lease during load so concurrent/nested calls cannot steal it.
                slot.leaseCount++;
                assignedSlots[i] = victimIdx;

                boolean ok = loader.loadIntoSlot(unique[i], victimIdx);
                if (!ok) {
                    slot.valid = false;
                    slot.expertKey = -1L;
                    throw new RuntimeException("Expert load failed for key=" + unique[i] + " slot=" + victimIdx);
                }
                slot.valid = true;
                slot.expertKey = unique[i];
                slot.secondChance = true;
                slot.loadedByPrefetch = false;
                slot.touchedByDemand = true;
                expertToSlot.put(unique[i], victimIdx);
                misses++;
                demandMisses++;
                coldBytesRead += bytesPerExpert;
            }
        } catch (RuntimeException e) {
            for (int slotIdx : assignedSlots) {
                if (slotIdx >= 0 && slots[slotIdx].leaseCount > 0) {
                    slots[slotIdx].leaseCount--;
                }
            }
            throw e;
        }

        return new WindowLease(this, unique, assignedSlots, hits, misses);
    }

    /**
     * Speculatively prefetch forecasted next-layer experts into unleased slots.
     * Yields immediately when no unleased slot is available; failed loads leave
     * their slot unpublished and never throw.
     *
     * @return number of forecasted experts newly loaded into the cache
     */
    public synchronized int prefetchForecast(long[] forecastedExperts, int maxToLoad, ExpertLoader loader) {
        if (forecastedExperts == null || maxToLoad <= 0 || loader == null) {
            return 0;
        }
        int loaded = 0;
        for (long key : forecastedExperts) {
            if (loaded >= maxToLoad) break;
            if (expertToSlot.containsKey(key)) continue;

            int victimIdx = selectVictimSlotLocked();
            if (victimIdx < 0) break; // Yield capacity to active demand leases

            evictSlotLocked(victimIdx);
            SlotEntry slot = slots[victimIdx];
            boolean ok;
            try {
                ok = loader.loadIntoSlot(key, victimIdx);
            } catch (RuntimeException ignored) {
                ok = false;
            }
            if (!ok) {
                slot.valid = false;
                slot.expertKey = -1L;
                continue;
            }
            slot.valid = true;
            slot.expertKey = key;
            slot.secondChance = false; // Prefetched entries do not get a free second chance until demanded
            slot.loadedByPrefetch = true;
            slot.touchedByDemand = false;
            expertToSlot.put(key, victimIdx);
            prefetchLoads++;
            coldBytesRead += bytesPerExpert;
            loaded++;
        }
        return loaded;
    }

    synchronized void releaseSlots(int[] slotIndices) {
        for (int idx : slotIndices) {
            if (idx >= 0 && idx < capacitySlots && slots[idx].leaseCount > 0) {
                slots[idx].leaseCount--;
            }
        }
    }

    public synchronized boolean isResident(long expertKey) {
        return expertToSlot.containsKey(expertKey);
    }

    public synchronized int lookupSlot(long expertKey) {
        Integer s = expertToSlot.get(expertKey);
        return s != null ? s : -1;
    }

    public synchronized Set<Long> residentExperts() {
        return Collections.unmodifiableSet(new HashSet<>(expertToSlot.keySet()));
    }

    public synchronized LocalityReport localityReport() {
        boolean fits = !observedUnion.isEmpty() && observedUnion.size() <= capacitySlots;
        return new LocalityReport(
                capacitySlots,
                bytesPerExpert,
                observedUnion.size(),
                demandHits,
                demandMisses,
                prefetchHits,
                prefetchLoads,
                prefetchWasted,
                coldBytesRead,
                fits);
    }

    private int selectVictimSlotLocked() {
        // Prefer any empty unleased slot first.
        for (int i = 0; i < capacitySlots; i++) {
            int idx = (clockHand + i) % capacitySlots;
            if (!slots[idx].valid && slots[idx].leaseCount == 0) {
                clockHand = (idx + 1) % capacitySlots;
                return idx;
            }
        }
        // Two passes of CLOCK cover every unleased slot (clearing secondChance on pass 1).
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < capacitySlots; i++) {
                int idx = (clockHand + i) % capacitySlots;
                SlotEntry slot = slots[idx];
                if (slot.leaseCount > 0) continue;
                if (slot.secondChance) {
                    slot.secondChance = false;
                } else {
                    clockHand = (idx + 1) % capacitySlots;
                    return idx;
                }
            }
        }
        return -1;
    }

    private void evictSlotLocked(int slotIdx) {
        SlotEntry slot = slots[slotIdx];
        if (slot.valid) {
            if (slot.loadedByPrefetch && !slot.touchedByDemand) {
                prefetchWasted++;
            }
            expertToSlot.remove(slot.expertKey);
            slot.valid = false;
            slot.expertKey = -1L;
            slot.secondChance = false;
            slot.loadedByPrefetch = false;
            slot.touchedByDemand = false;
        }
    }
}
