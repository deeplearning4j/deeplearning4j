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
import lombok.extern.slf4j.Slf4j;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Per-unit execution-mode performance ledger and rollback journal (ADR-0103 G3).
 *
 * <p>Keyed by {@link UnitSignature} ({@code planHash, segmentIdx, opStructureHash,
 * shapeBucket, kernelVersion}). Each unit records verification status and timing
 * statistics for every {@link CandidateMode}, plus an 8-deep instant rollback
 * journal so any promoted mode can be reverted in sub-millisecond time without
 * recompilation.
 */
@Slf4j
public class ExecutionModeLedger {

    public static final int MAX_JOURNAL_DEPTH = 8;

    public enum CandidateMode {
        SLOT_BY_SLOT,
        TRITON_ISLAND,
        HAND_KERNEL,
        MERGED_CAPTURE
    }

    public enum VerificationStatus {
        UNVERIFIED,
        VERIFIED,
        FAILED
    }

    @Getter
    public static final class UnitSignature {
        private final long planHash;
        private final int segmentIdx;
        private final long opStructureHash;
        private final String shapeBucket;
        private final String kernelVersion;

        public UnitSignature(long planHash,
                             int segmentIdx,
                             long opStructureHash,
                             String shapeBucket,
                             String kernelVersion) {
            this.planHash = planHash;
            this.segmentIdx = segmentIdx;
            this.opStructureHash = opStructureHash;
            this.shapeBucket = Objects.requireNonNull(shapeBucket, "shapeBucket");
            this.kernelVersion = Objects.requireNonNull(kernelVersion, "kernelVersion");
        }

        /**
         * Buckets concrete tensor dimensions into power-of-two bands so nearby
         * shapes share empirical auction measurements while distinct regimes stay
         * separated.
         */
        public static String bucketShape(long... dims) {
            if (dims == null || dims.length == 0) {
                return "scalar";
            }
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < dims.length; i++) {
                if (i > 0) sb.append('x');
                long d = dims[i];
                if (d <= 1L) {
                    sb.append(d);
                } else {
                    long p2 = Long.highestOneBit(d - 1L) << 1;
                    sb.append(p2 > 0L ? p2 : Long.MAX_VALUE);
                }
            }
            return sb.toString();
        }

        public String toKeyString() {
            return Long.toUnsignedString(planHash, 16) + "|"
                    + segmentIdx + "|"
                    + Long.toUnsignedString(opStructureHash, 16) + "|"
                    + shapeBucket + "|"
                    + kernelVersion;
        }

        public static UnitSignature fromKeyString(String raw) {
            String[] parts = raw.split("\\|", -1);
            if (parts.length != 5) {
                throw new IllegalArgumentException("Malformed UnitSignature: " + raw);
            }
            return new UnitSignature(
                    Long.parseUnsignedLong(parts[0], 16),
                    Integer.parseInt(parts[1]),
                    Long.parseUnsignedLong(parts[2], 16),
                    parts[3],
                    parts[4]);
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof UnitSignature)) return false;
            UnitSignature that = (UnitSignature) o;
            return planHash == that.planHash
                    && segmentIdx == that.segmentIdx
                    && opStructureHash == that.opStructureHash
                    && shapeBucket.equals(that.shapeBucket)
                    && kernelVersion.equals(that.kernelVersion);
        }

        @Override
        public int hashCode() {
            return Objects.hash(planHash, segmentIdx, opStructureHash, shapeBucket, kernelVersion);
        }

        @Override
        public String toString() {
            return toKeyString();
        }
    }

    public static final class ModeRecord {
        private volatile VerificationStatus verificationStatus = VerificationStatus.UNVERIFIED;
        private volatile String failureReason;
        private volatile boolean bitExact;
        private volatile double maxAbsError;
        private final List<Double> samplesUs = new ArrayList<>();
        private final AtomicLong witnessCalls = new AtomicLong(0L);

        public synchronized VerificationStatus getVerificationStatus() {
            return verificationStatus;
        }

        public synchronized String getFailureReason() {
            return failureReason;
        }

        public synchronized boolean isBitExact() {
            return bitExact;
        }

        public synchronized double getMaxAbsError() {
            return maxAbsError;
        }

        public synchronized void markVerified(boolean bitExact, double maxAbsError) {
            this.verificationStatus = VerificationStatus.VERIFIED;
            this.bitExact = bitExact;
            this.maxAbsError = maxAbsError;
            this.failureReason = null;
        }

        public synchronized void markFailed(String reason, double maxAbsError) {
            this.verificationStatus = VerificationStatus.FAILED;
            this.bitExact = false;
            this.maxAbsError = maxAbsError;
            this.failureReason = reason;
        }

        public synchronized void recordTimingUs(double us) {
            if (Double.isFinite(us) && us >= 0.0) {
                samplesUs.add(us);
            }
        }

        public synchronized int sampleCount() {
            return samplesUs.size();
        }

        public synchronized double medianUs() {
            if (samplesUs.isEmpty()) {
                return Double.POSITIVE_INFINITY;
            }
            double[] sorted = new double[samplesUs.size()];
            for (int i = 0; i < sorted.length; i++) {
                sorted[i] = samplesUs.get(i);
            }
            Arrays.sort(sorted);
            int mid = sorted.length / 2;
            if ((sorted.length & 1) == 1) {
                return sorted[mid];
            }
            return 0.5 * (sorted[mid - 1] + sorted[mid]);
        }

        public long recordWitnessCall() {
            return witnessCalls.incrementAndGet();
        }

        public long getWitnessCalls() {
            return witnessCalls.get();
        }
    }

    @Getter
    public static final class JournalEntry {
        private final CandidateMode previousMode;
        private final double previousMedianUs;
        private final CandidateMode promotedMode;
        private final double promotedMedianUs;
        private final double gainPct;
        private final long timestampMs;

        public JournalEntry(CandidateMode previousMode,
                            double previousMedianUs,
                            CandidateMode promotedMode,
                            double promotedMedianUs,
                            double gainPct,
                            long timestampMs) {
            this.previousMode = previousMode;
            this.previousMedianUs = previousMedianUs;
            this.promotedMode = promotedMode;
            this.promotedMedianUs = promotedMedianUs;
            this.gainPct = gainPct;
            this.timestampMs = timestampMs;
        }
    }

    public static final class UnitEntry {
        private final Map<CandidateMode, ModeRecord> records = new EnumMap<>(CandidateMode.class);
        private final Deque<JournalEntry> journal = new ArrayDeque<>(MAX_JOURNAL_DEPTH);
        private CandidateMode activeMode = CandidateMode.SLOT_BY_SLOT;

        public UnitEntry() {
            for (CandidateMode m : CandidateMode.values()) {
                records.put(m, new ModeRecord());
            }
            // Golden reference is verified by definition.
            records.get(CandidateMode.SLOT_BY_SLOT).markVerified(true, 0.0);
        }

        public synchronized CandidateMode getActiveMode() {
            return activeMode;
        }

        public synchronized ModeRecord getRecord(CandidateMode mode) {
            return records.get(mode);
        }

        public synchronized void promote(CandidateMode newMode, double gainPct) {
            ModeRecord target = records.get(newMode);
            if (target.getVerificationStatus() != VerificationStatus.VERIFIED) {
                throw new IllegalStateException("Cannot promote unverified/failed mode " + newMode);
            }
            double prevUs = records.get(activeMode).medianUs();
            double nextUs = target.medianUs();
            if (journal.size() == MAX_JOURNAL_DEPTH) {
                journal.removeFirst();
            }
            journal.addLast(new JournalEntry(
                    activeMode, prevUs, newMode, nextUs, gainPct, System.currentTimeMillis()));
            activeMode = newMode;
        }

        /**
         * Reverts to the immediately previous verified mode from the journal
         * in O(1) time without recompilation.
         */
        public synchronized CandidateMode rollback() {
            if (journal.isEmpty()) {
                return activeMode;
            }
            JournalEntry last = journal.removeLast();
            activeMode = last.getPreviousMode();
            return activeMode;
        }

        public synchronized List<JournalEntry> journalSnapshot() {
            return Collections.unmodifiableList(new ArrayList<>(journal));
        }
    }

    private final ConcurrentHashMap<UnitSignature, UnitEntry> entries = new ConcurrentHashMap<>();

    public UnitEntry getOrCreate(UnitSignature signature) {
        return entries.computeIfAbsent(signature, k -> new UnitEntry());
    }

    public UnitEntry get(UnitSignature signature) {
        return entries.get(signature);
    }

    public int size() {
        return entries.size();
    }

    public void clear() {
        entries.clear();
    }

    /**
     * Remove all entries whose {@code kernelVersion} differs from {@code expectedKernelVersion}.
     */
    public int invalidateStaleKernelVersions(String expectedKernelVersion) {
        int removed = 0;
        for (UnitSignature sig : new ArrayList<>(entries.keySet())) {
            if (!sig.getKernelVersion().equals(expectedKernelVersion)) {
                if (entries.remove(sig) != null) {
                    removed++;
                }
            }
        }
        return removed;
    }

    /**
     * Atomically persist the ledger to {@code file} (tab-separated, one unit
     * and mode record per line).
     */
    public void saveToDisk(Path file) throws IOException {
        Path parent = file.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Path tmp = file.resolveSibling(file.getFileName() + ".tmp." + Thread.currentThread().getId());
        try (BufferedWriter w = Files.newBufferedWriter(tmp, StandardCharsets.UTF_8)) {
            w.write("DSP_AUCTION_LEDGER_V1\n");
            for (Map.Entry<UnitSignature, UnitEntry> e : entries.entrySet()) {
                UnitSignature sig = e.getKey();
                UnitEntry unit = e.getValue();
                synchronized (unit) {
                    w.write("ACTIVE\t" + sig.toKeyString() + "\t" + unit.getActiveMode().name() + "\n");
                    for (CandidateMode m : CandidateMode.values()) {
                        ModeRecord r = unit.getRecord(m);
                        synchronized (r) {
                            if (r.getVerificationStatus() == VerificationStatus.UNVERIFIED
                                    && r.sampleCount() == 0) {
                                continue;
                            }
                            w.write("MODE\t" + sig.toKeyString()
                                    + "\t" + m.name()
                                    + "\t" + r.getVerificationStatus().name()
                                    + "\t" + r.isBitExact()
                                    + "\t" + r.getMaxAbsError()
                                    + "\t" + r.medianUs()
                                    + "\t" + r.sampleCount()
                                    + "\t" + r.getWitnessCalls()
                                    + "\n");
                        }
                    }
                }
            }
        }
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }

    /**
     * Load a persisted ledger from {@code file}, ignoring entries whose
     * {@code kernelVersion} does not match {@code expectedKernelVersion} (when non-null).
     */
    public static ExecutionModeLedger loadFromDisk(Path file, String expectedKernelVersion) throws IOException {
        ExecutionModeLedger ledger = new ExecutionModeLedger();
        if (!Files.exists(file)) {
            return ledger;
        }
        try (BufferedReader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String header = r.readLine();
            if (!"DSP_AUCTION_LEDGER_V1".equals(header)) {
                log.warn("Ignoring incompatible execution-mode ledger header in {}: {}", file, header);
                return ledger;
            }
            Map<UnitSignature, CandidateMode> pendingActive = new ConcurrentHashMap<>();
            String line;
            while ((line = r.readLine()) != null) {
                if (line.isEmpty()) continue;
                String[] cols = line.split("\t", -1);
                if (cols.length < 3) continue;
                UnitSignature sig = UnitSignature.fromKeyString(cols[1]);
                if (expectedKernelVersion != null && !expectedKernelVersion.equals(sig.getKernelVersion())) {
                    continue;
                }
                if ("ACTIVE".equals(cols[0]) && cols.length >= 3) {
                    pendingActive.put(sig, CandidateMode.valueOf(cols[2]));
                } else if ("MODE".equals(cols[0]) && cols.length >= 9) {
                    CandidateMode mode = CandidateMode.valueOf(cols[2]);
                    VerificationStatus status = VerificationStatus.valueOf(cols[3]);
                    boolean bitExact = Boolean.parseBoolean(cols[4]);
                    double maxAbsErr = Double.parseDouble(cols[5]);
                    double medianUs = Double.parseDouble(cols[6]);
                    int samples = Integer.parseInt(cols[7]);
                    UnitEntry unit = ledger.getOrCreate(sig);
                    ModeRecord rec = unit.getRecord(mode);
                    if (status == VerificationStatus.VERIFIED) {
                        rec.markVerified(bitExact, maxAbsErr);
                    } else if (status == VerificationStatus.FAILED) {
                        rec.markFailed("persisted_failure", maxAbsErr);
                    }
                    if (Double.isFinite(medianUs) && samples > 0) {
                        rec.recordTimingUs(medianUs);
                    }
                }
            }
            for (Map.Entry<UnitSignature, CandidateMode> e : pendingActive.entrySet()) {
                UnitEntry unit = ledger.getOrCreate(e.getKey());
                CandidateMode desired = e.getValue();
                if (desired != CandidateMode.SLOT_BY_SLOT
                        && unit.getRecord(desired).getVerificationStatus() == VerificationStatus.VERIFIED) {
                    unit.promote(desired, 0.0);
                }
            }
        }
        return ledger;
    }
}
