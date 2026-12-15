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
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.CandidateMode;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.ModeRecord;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.UnitEntry;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.UnitSignature;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.VerificationStatus;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;
import java.util.Objects;

/**
 * ADR-0103 verify-then-race execution-mode auction.
 *
 * <p>Evaluates candidate execution modes against the {@link CandidateMode#SLOT_BY_SLOT}
 * golden reference using:
 * <ol>
 *   <li><b>Verify first (G2):</b> exact 0-ULP bit comparison or bounded tolerance
 *       + NaN/Inf class equality. Failing modes are quarantined as
 *       {@link VerificationStatus#FAILED} until {@code kernelVersion} changes.</li>
 *   <li><b>A-B-B-A race (G1):</b> interleaved baseline/candidate timing rounds
 *       canceling clock/thermal drift; promotion requires beating the active
 *       mode beyond a configurable noise margin (default 3%).</li>
 *   <li><b>Instant rollback:</b> promotions record a journal entry in
 *       {@link ExecutionModeLedger} so anomalies revert in O(1) time.</li>
 * </ol>
 */
@Slf4j
public class ExecutionModeAuction {

    public static final String PROP_AUCTION_ENABLED = "nd4j.dsp.auction.enabled";
    public static final double DEFAULT_NOISE_MARGIN_PCT = 3.0;
    public static final int DEFAULT_ABBA_ROUNDS = 3;

    public interface ModeRunner {
        /**
         * Execute the unit in the requested mode and return its output arrays
         * together with measured device (or wall) duration in microseconds.
         */
        RunOutcome run(CandidateMode mode);
    }

    @Getter
    public static final class RunOutcome {
        private final INDArray[] outputs;
        private final double durationUs;

        public RunOutcome(INDArray[] outputs, double durationUs) {
            this.outputs = Objects.requireNonNull(outputs, "outputs");
            this.durationUs = durationUs;
        }
    }

    @Getter
    public static final class ExactnessContract {
        private final boolean bitExactRequired;
        private final double absTol;
        private final double relTol;

        private ExactnessContract(boolean bitExactRequired, double absTol, double relTol) {
            this.bitExactRequired = bitExactRequired;
            this.absTol = absTol;
            this.relTol = relTol;
        }

        /** Strict 0-ULP bit-for-bit equality (matching Myelin exact-only promotion). */
        public static ExactnessContract bitExact() {
            return new ExactnessContract(true, 0.0, 0.0);
        }

        /** Tolerance contract enforcing NaN/±Inf class equality plus abs/rel bounds. */
        public static ExactnessContract tolerant(double absTol, double relTol) {
            return new ExactnessContract(false, absTol, relTol);
        }
    }

    @Getter
    public static final class EvaluationResult {
        private final CandidateMode candidate;
        private final boolean verified;
        private final boolean bitExact;
        private final double maxAbsError;
        private final boolean promoted;
        private final double baselineMedianUs;
        private final double candidateMedianUs;
        private final double gainPct;
        private final String detail;

        public EvaluationResult(CandidateMode candidate,
                                boolean verified,
                                boolean bitExact,
                                double maxAbsError,
                                boolean promoted,
                                double baselineMedianUs,
                                double candidateMedianUs,
                                double gainPct,
                                String detail) {
            this.candidate = candidate;
            this.verified = verified;
            this.bitExact = bitExact;
            this.maxAbsError = maxAbsError;
            this.promoted = promoted;
            this.baselineMedianUs = baselineMedianUs;
            this.candidateMedianUs = candidateMedianUs;
            this.gainPct = gainPct;
            this.detail = detail;
        }
    }

    private final ExecutionModeLedger ledger;
    private final double noiseMarginPct;
    private final int abbaRounds;

    public ExecutionModeAuction(ExecutionModeLedger ledger) {
        this(ledger, DEFAULT_NOISE_MARGIN_PCT, DEFAULT_ABBA_ROUNDS);
    }

    public ExecutionModeAuction(ExecutionModeLedger ledger, double noiseMarginPct, int abbaRounds) {
        this.ledger = Objects.requireNonNull(ledger, "ledger");
        if (noiseMarginPct < 0.0 || !Double.isFinite(noiseMarginPct)) {
            throw new IllegalArgumentException("noiseMarginPct must be finite and >= 0");
        }
        if (abbaRounds < 1) {
            throw new IllegalArgumentException("abbaRounds must be >= 1");
        }
        this.noiseMarginPct = noiseMarginPct;
        this.abbaRounds = abbaRounds;
    }

    public static boolean isEnabled() {
        return Boolean.parseBoolean(System.getProperty(PROP_AUCTION_ENABLED, "false"));
    }

    public ExecutionModeLedger getLedger() {
        return ledger;
    }

    /**
     * Select the current active mode for {@code signature} and increment its
     * witness counter.
     */
    public CandidateMode selectActiveMode(UnitSignature signature) {
        UnitEntry entry = ledger.getOrCreate(signature);
        CandidateMode mode = entry.getActiveMode();
        entry.getRecord(mode).recordWitnessCall();
        return mode;
    }

    /**
     * Verify {@code candidate} against the {@link CandidateMode#SLOT_BY_SLOT}
     * golden reference, then race it against the currently active mode using
     * interleaved A-B-B-A timing. Promotes {@code candidate} only if verified
     * and faster beyond {@link #noiseMarginPct}.
     */
    public EvaluationResult verifyAndRace(UnitSignature signature,
                                          CandidateMode candidate,
                                          ExactnessContract contract,
                                          ModeRunner runner) {
        Objects.requireNonNull(signature, "signature");
        Objects.requireNonNull(candidate, "candidate");
        Objects.requireNonNull(contract, "contract");
        Objects.requireNonNull(runner, "runner");

        UnitEntry entry = ledger.getOrCreate(signature);
        ModeRecord candRec = entry.getRecord(candidate);

        if (candRec.getVerificationStatus() == VerificationStatus.FAILED) {
            return new EvaluationResult(candidate, false, false, candRec.getMaxAbsError(), false,
                    entry.getRecord(entry.getActiveMode()).medianUs(),
                    candRec.medianUs(), 0.0,
                    "skipped_previously_failed: " + candRec.getFailureReason());
        }

        // Phase 1 (G2): Verify against SLOT_BY_SLOT golden reference.
        RunOutcome goldenRun = runner.run(CandidateMode.SLOT_BY_SLOT);
        RunOutcome candCheck = runner.run(candidate);
        VerificationOutcome check = compareOutputs(goldenRun.getOutputs(), candCheck.getOutputs(), contract);
        if (!check.passed) {
            candRec.markFailed(check.reason, check.maxAbsError);
            log.warn("DSP auction REJECTED {} for {}: {} (maxAbsErr={})",
                    candidate, signature, check.reason, check.maxAbsError);
            return new EvaluationResult(candidate, false, false, check.maxAbsError, false,
                    goldenRun.getDurationUs(), candCheck.getDurationUs(), 0.0, check.reason);
        }
        candRec.markVerified(check.bitExact, check.maxAbsError);

        CandidateMode incumbent = entry.getActiveMode();
        if (candidate == incumbent) {
            candRec.recordTimingUs(candCheck.getDurationUs());
            return new EvaluationResult(candidate, true, check.bitExact, check.maxAbsError, false,
                    candRec.medianUs(), candRec.medianUs(), 0.0, "already_active");
        }

        // Phase 2 (G1): Interleaved A-B-B-A timing rounds.
        ModeRecord incumbentRec = entry.getRecord(incumbent);
        for (int r = 0; r < abbaRounds; r++) {
            RunOutcome a1 = runner.run(incumbent);
            RunOutcome b1 = runner.run(candidate);
            RunOutcome b2 = runner.run(candidate);
            RunOutcome a2 = runner.run(incumbent);
            incumbentRec.recordTimingUs(a1.getDurationUs());
            candRec.recordTimingUs(b1.getDurationUs());
            candRec.recordTimingUs(b2.getDurationUs());
            incumbentRec.recordTimingUs(a2.getDurationUs());
        }

        double baseUs = incumbentRec.medianUs();
        double candUs = candRec.medianUs();
        double gainPct = (baseUs > 0.0 && Double.isFinite(baseUs))
                ? ((baseUs - candUs) / baseUs) * 100.0
                : 0.0;

        if (gainPct > noiseMarginPct) {
            entry.promote(candidate, gainPct);
            log.info("DSP auction PROMOTED {} over {} for {}: {:.2f}us -> {:.2f}us ({:.1f}% gain, bitExact={})",
                    candidate, incumbent, signature, baseUs, candUs, gainPct, check.bitExact);
            return new EvaluationResult(candidate, true, check.bitExact, check.maxAbsError, true,
                    baseUs, candUs, gainPct, "promoted");
        }

        return new EvaluationResult(candidate, true, check.bitExact, check.maxAbsError, false,
                baseUs, candUs, gainPct, "below_noise_margin");
    }

    /**
     * Roll back {@code signature} to its previous verified mode from the journal.
     */
    public CandidateMode rollback(UnitSignature signature) {
        UnitEntry entry = ledger.get(signature);
        if (entry == null) {
            return CandidateMode.SLOT_BY_SLOT;
        }
        return entry.rollback();
    }

    private static final class VerificationOutcome {
        final boolean passed;
        final boolean bitExact;
        final double maxAbsError;
        final String reason;

        VerificationOutcome(boolean passed, boolean bitExact, double maxAbsError, String reason) {
            this.passed = passed;
            this.bitExact = bitExact;
            this.maxAbsError = maxAbsError;
            this.reason = reason;
        }
    }

    static VerificationOutcome compareOutputs(INDArray[] expected,
                                              INDArray[] actual,
                                              ExactnessContract contract) {
        if (expected.length != actual.length) {
            return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                    "output_count_mismatch: expected " + expected.length + ", got " + actual.length);
        }
        boolean allBitExact = true;
        double maxAbs = 0.0;

        for (int k = 0; k < expected.length; k++) {
            INDArray exp = expected[k];
            INDArray act = actual[k];
            if (exp == null || act == null) {
                if (exp != act) {
                    return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                            "null_output_mismatch at index " + k);
                }
                continue;
            }
            if (exp.dataType() != act.dataType()) {
                return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                        "dtype_mismatch at index " + k + ": " + exp.dataType() + " vs " + act.dataType());
            }
            if (!Arrays.equals(exp.shape(), act.shape())) {
                return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                        "shape_mismatch at index " + k);
            }
            double[] eVals = exp.toDoubleVector();
            double[] aVals = act.toDoubleVector();
            for (int i = 0; i < eVals.length; i++) {
                double ev = eVals[i];
                double av = aVals[i];
                long eBits = Double.doubleToRawLongBits(ev);
                long aBits = Double.doubleToRawLongBits(av);
                if (eBits != aBits) {
                    allBitExact = false;
                }
                // Non-finite class equality is mandatory even under tolerant contracts.
                if (Double.isNaN(ev) || Double.isNaN(av)) {
                    if (!(Double.isNaN(ev) && Double.isNaN(av))) {
                        return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                                "nan_class_mismatch at out[" + k + "][" + i + "]");
                    }
                    continue;
                }
                if (Double.isInfinite(ev) || Double.isInfinite(av)) {
                    if (ev != av) {
                        return new VerificationOutcome(false, false, Double.POSITIVE_INFINITY,
                                "inf_class_mismatch at out[" + k + "][" + i + "]");
                    }
                    continue;
                }
                double diff = Math.abs(ev - av);
                if (diff > maxAbs) maxAbs = diff;
                if (contract.isBitExactRequired()) {
                    if (eBits != aBits) {
                        return new VerificationOutcome(false, false, diff,
                                "bit_exact_mismatch at out[" + k + "][" + i + "]: " + ev + " vs " + av);
                    }
                } else {
                    double bound = contract.getAbsTol() + contract.getRelTol() * Math.abs(ev);
                    if (diff > bound) {
                        return new VerificationOutcome(false, false, diff,
                                "tolerance_exceeded at out[" + k + "][" + i + "]: diff=" + diff + " > bound=" + bound);
                    }
                }
            }
        }
        return new VerificationOutcome(true, allBitExact, maxAbs, "ok");
    }
}
