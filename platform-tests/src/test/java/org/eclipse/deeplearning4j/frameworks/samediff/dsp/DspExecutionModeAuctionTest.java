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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.execution.ExecutionModeAuction;
import org.nd4j.autodiff.samediff.execution.ExecutionModeAuction.EvaluationResult;
import org.nd4j.autodiff.samediff.execution.ExecutionModeAuction.ExactnessContract;
import org.nd4j.autodiff.samediff.execution.ExecutionModeAuction.RunOutcome;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.CandidateMode;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.UnitSignature;
import org.nd4j.autodiff.samediff.execution.ExecutionModeLedger.VerificationStatus;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verification suite for ADR-0103 {@link ExecutionModeAuction} and
 * {@link ExecutionModeLedger}: 0-ULP verify-then-race, A-B-B-A timing,
 * failure quarantine, 8-deep rollback journal, and atomic disk persistence.
 */
@DisplayName("DSP ADR-0103 Verify-Then-Race Execution Mode Auction Tests")
public class DspExecutionModeAuctionTest {

    @Test
    @DisplayName("Bit-exact faster candidate is verified, promoted over A-B-B-A race, and rolls back in O(1)")
    void verifyPromoteAndRollback() {
        ExecutionModeLedger ledger = new ExecutionModeLedger();
        ExecutionModeAuction auction = new ExecutionModeAuction(ledger, 3.0, 3);
        UnitSignature sig = new UnitSignature(
                0x11223344L, 0, 0xAABBCCDDL, UnitSignature.bucketShape(1, 512), "kv-v1");

        try (INDArray golden = Nd4j.create(new float[]{1.0f, -2.5f, 3.25f, 4.0f});
             INDArray fastExact = Nd4j.create(new float[]{1.0f, -2.5f, 3.25f, 4.0f})) {
            EvaluationResult res = auction.verifyAndRace(
                    sig, CandidateMode.TRITON_ISLAND, ExactnessContract.bitExact(), mode -> {
                        if (mode == CandidateMode.SLOT_BY_SLOT) {
                            return new RunOutcome(new INDArray[]{golden}, 200.0);
                        }
                        return new RunOutcome(new INDArray[]{fastExact}, 110.0);
                    });
            assertTrue(res.isVerified());
            assertTrue(res.isBitExact());
            assertTrue(res.isPromoted());
            assertTrue(res.getGainPct() > 40.0);
            assertEquals(CandidateMode.TRITON_ISLAND, auction.selectActiveMode(sig));
            assertEquals(1L, ledger.get(sig).getRecord(CandidateMode.TRITON_ISLAND).getWitnessCalls());

            // Rollback reverts immediately to SLOT_BY_SLOT
            assertEquals(CandidateMode.SLOT_BY_SLOT, auction.rollback(sig));
            assertEquals(CandidateMode.SLOT_BY_SLOT, auction.selectActiveMode(sig));
        }
    }

    @Test
    @DisplayName("Drifting candidate is rejected, quarantined as FAILED, and never raced again until kernelVersion changes")
    void rejectsDriftingCandidateAndQuarantines() {
        ExecutionModeLedger ledger = new ExecutionModeLedger();
        ExecutionModeAuction auction = new ExecutionModeAuction(ledger, 3.0, 2);
        UnitSignature sig = new UnitSignature(
                0x42L, 1, 0x99L, UnitSignature.bucketShape(16, 64), "kv-v1");

        try (INDArray golden = Nd4j.create(new float[]{1.0f, 2.0f, 3.0f});
             INDArray drifting = Nd4j.create(new float[]{1.0f, 2.0f + Math.ulp(2.0f), 3.0f})) {
            EvaluationResult first = auction.verifyAndRace(
                    sig, CandidateMode.HAND_KERNEL, ExactnessContract.bitExact(), mode -> {
                        if (mode == CandidateMode.SLOT_BY_SLOT) {
                            return new RunOutcome(new INDArray[]{golden}, 100.0);
                        }
                        return new RunOutcome(new INDArray[]{drifting}, 10.0);
                    });
            assertFalse(first.isVerified());
            assertFalse(first.isPromoted());
            assertEquals(VerificationStatus.FAILED,
                    ledger.get(sig).getRecord(CandidateMode.HAND_KERNEL).getVerificationStatus());
            assertEquals(CandidateMode.SLOT_BY_SLOT, auction.selectActiveMode(sig));

            // Second attempt is skipped because FAILED is quarantined for this kernelVersion.
            EvaluationResult second = auction.verifyAndRace(
                    sig, CandidateMode.HAND_KERNEL, ExactnessContract.bitExact(), mode -> {
                        throw new AssertionError("Quarantined FAILED mode must not be executed again");
                    });
            assertFalse(second.isVerified());
            assertTrue(second.getDetail().startsWith("skipped_previously_failed"));
        }
    }

    @Test
    @DisplayName("Verified candidate within noise margin is NOT promoted")
    void doesNotPromoteWithinNoiseMargin() {
        ExecutionModeLedger ledger = new ExecutionModeLedger();
        ExecutionModeAuction auction = new ExecutionModeAuction(ledger, 5.0, 3);
        UnitSignature sig = new UnitSignature(0x55L, 0, 0x77L, "1x128", "kv-v1");

        try (INDArray vals = Nd4j.create(new float[]{0.5f, 1.5f})) {
            EvaluationResult res = auction.verifyAndRace(
                    sig, CandidateMode.MERGED_CAPTURE, ExactnessContract.bitExact(), mode -> {
                        double us = (mode == CandidateMode.SLOT_BY_SLOT) ? 100.0 : 98.0; // only 2% faster < 5%
                        return new RunOutcome(new INDArray[]{vals}, us);
                    });
            assertTrue(res.isVerified());
            assertFalse(res.isPromoted());
            assertEquals(CandidateMode.SLOT_BY_SLOT, auction.selectActiveMode(sig));
        }
    }

    @Test
    @DisplayName("Atomic disk persistence restores verified winner and drops stale kernelVersion entries")
    void diskPersistenceAndKernelVersionInvalidation(@TempDir Path tempDir) throws IOException {
        ExecutionModeLedger ledger = new ExecutionModeLedger();
        ExecutionModeAuction auction = new ExecutionModeAuction(ledger, 3.0, 2);
        UnitSignature sig = new UnitSignature(0x999L, 2, 0x888L, "1x256", "build-sha-A");

        try (INDArray vals = Nd4j.create(new float[]{3.0f, 4.0f})) {
            EvaluationResult res = auction.verifyAndRace(
                    sig, CandidateMode.MERGED_CAPTURE, ExactnessContract.bitExact(), mode ->
                            new RunOutcome(new INDArray[]{vals},
                                    mode == CandidateMode.SLOT_BY_SLOT ? 300.0 : 120.0));
            assertTrue(res.isPromoted());
        }

        Path ledgerFile = tempDir.resolve("dsp-auction-ledger.tsv");
        ledger.saveToDisk(ledgerFile);

        // Reload with matching kernelVersion: promoted winner is preserved.
        ExecutionModeLedger reloaded = ExecutionModeLedger.loadFromDisk(ledgerFile, "build-sha-A");
        assertEquals(1, reloaded.size());
        assertEquals(CandidateMode.MERGED_CAPTURE, reloaded.get(sig).getActiveMode());

        // Reload with newer kernelVersion: stale entries are invalidated cleanly.
        ExecutionModeLedger afterUpgrade = ExecutionModeLedger.loadFromDisk(ledgerFile, "build-sha-B");
        assertEquals(0, afterUpgrade.size());
    }
}
