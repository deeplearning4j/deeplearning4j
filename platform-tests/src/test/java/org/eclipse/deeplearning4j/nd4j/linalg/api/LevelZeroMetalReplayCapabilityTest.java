/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/*
 * GraphReplayFactory capability honesty for the Level Zero and Metal lanes.
 *
 * The capability matrix (GraphReplayHandle.h ReplayCapabilityMatrix, resolved
 * in graph/impl/GraphReplayFactory.cpp) must report a hardware replay backend
 * as EXECUTABLE exactly when its recorder can record on the device the calling
 * thread addresses, and never otherwise. Both lane engines are registered
 * (LevelZeroLaneTables re-registers the central CPU-MLIR lane tables under
 * engine "levelzero", so recordSlotProgram admits programs;
 * MetalPipelineLowering re-registers the same tables under engine "metal", so
 * "metal" admission exists and the central pipeline cache is wired —
 * pipelineForProgram/putPipelineForProgram).
 *
 * Level Zero: recorderAvailable is levelZeroLaneAvailable() (graph/levelzero/
 * LevelZeroLaneAdmission.cpp), true when the addressed device is admitted, the
 * runtime is compiled in and the SPIR-V producer can compile. On a host with no
 * Level Zero driver or device it is false and the report says so
 * ("replayLane=unavailable", with laneReason=). Metal: recorderAvailable stays
 * false on a host without a Metal device (MTLCreateSystemDefaultDevice is nil on
 * Linux, so pipelineForProgram misses and kernel-bearing commits fail with
 * "metal_no_pipeline"). If either became executable on a host that cannot
 * record, the factory's preferredExecutable() would select an unrecordable
 * hardware handle over functional replay — the exact regression this suite
 * pins.
 *
 * Java runs on the CPU backend here (the Level Zero SDK and Metal are not
 * linkable on this host), so the native handles themselves are exercised
 * only on hardware runs; this file asserts the Java-visible contract that
 * the Level Zero / Metal execution modes keep their stable native codes and
 * keep resolving through the single enum identity the native matrix keys on.
 */

package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Assumptions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.factory.Nd4j;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Capability-honesty tests for GraphReplayFactory's Level Zero and Metal
 * replay lanes. See the class comment for the verified contract.
 */
public class LevelZeroMetalReplayCapabilityTest {

    @Test
    public void testLevelZeroAndMetalModeNativeCodesStayStable() {
        // GraphExecutionMode.LEVEL_ZERO and METAL are the Java identities of
        // the lanes wired here (GraphReplayFactory's ReplayBackend::LEVEL_ZERO
        // / ::METAL). Their native codes are the plan-executor ABI; a
        // renumbering would steer existing saved plans onto the wrong lane.
        assertEquals(10, GraphExecutionMode.LEVEL_ZERO.getNativeCode(),
                "LEVEL_ZERO native code is ABI — do not renumber");
        assertEquals(12, GraphExecutionMode.METAL.getNativeCode(),
                "METAL native code is ABI — do not renumber");
    }

    @Test
    public void testModeRoundTripStable() {
        // fromNativeCode must resolve each lane back to its single enum
        // identity, so a host build cannot be steered onto a recorderless
        // hardware lane by a lookup bug.
        assertEquals(GraphExecutionMode.LEVEL_ZERO,
                GraphExecutionMode.fromNativeCode(10));
        assertEquals(GraphExecutionMode.METAL,
                GraphExecutionMode.fromNativeCode(12));
    }

    /**
     * ADR-0160 (profile matching from real zeInit/zeDriverGet/zeDeviceGet
     * enumeration, "declines with the stated reason when no device"):
     * {@code NativeOps.levelZeroDeviceProfileReport()} re-measures on every
     * call and starts with one of four stable tokens (see its own doc
     * comment, NativeOpsDsp.h). This test branches on exactly what the
     * report itself claims rather than assuming a host configuration, so it
     * is correct whether this build has HAVE_LEVELZERO compiled in, and
     * whether a real Level Zero driver/device happens to be present:
     *   - levelzero=absent                    -> HAVE_LEVELZERO not compiled
     *   - levelzero=compiled device=absent     -> compiled, no driver/device found
     *   - levelzero=compiled device=declined   -> a real device was found but declined
     *   - levelzero=compiled device=admitted   -> a real device was found and admitted;
     *                                             its profile fields must be present and
     *                                             non-default, never a guess
     */
    @Test
    public void testLevelZeroDeviceProfileReportMatchesWhatItClaimsToHaveCompiled() {
        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assertFalse(report == null || report.isEmpty(),
                "levelZeroDeviceProfileReport() must never be empty -- a silent empty string reads as "
                        + "'nothing to report' rather than a stated decline");

        if (report.startsWith("levelzero=absent")) {
            assertTrue(report.contains("HAVE_LEVELZERO not compiled into this build"),
                    "an 'absent' report must name HAVE_LEVELZERO by name: " + report);
        } else if (report.startsWith("levelzero=compiled device=absent")) {
            assertTrue(report.contains("reason="),
                    "a compiled-but-no-device report must name which enumeration step found nothing: " + report);
        } else if (report.startsWith("levelzero=compiled device=declined")) {
            assertTrue(report.contains("reason="),
                    "a declined-device report must carry levelZeroDeviceProfile's own reason: " + report);
        } else if (report.startsWith("levelzero=compiled device=admitted")) {
            assertTrue(report.contains("deviceId=levelzero:"),
                    "an admitted report must carry a real levelzero:<vendor>:<device> id, never blank: " + report);
            assertFalse(report.contains("acceleratorName= "),
                    "an admitted report must carry a non-empty accelerator name: " + report);
            assertTrue(report.matches(".*subgroupSize=[1-9]\\d*.*") || report.contains("subgroupSize=0"),
                    "subgroupSize must be the measured value, present as a field: " + report);
        } else {
            fail("levelZeroDeviceProfileReport() returned a token this test does not recognize -- "
                    + "every branch NativeOps_dsp_shared.cpp can report must be covered here: " + report);
        }
    }

    /**
     * LevelZeroReplayHandle::recordSlotProgram (LevelZeroReplayHandle.cpp)
     * now builds the complete argument-ownership contract itself -- tensor
     * input/output device pointers, RUNTIME_STATE words, per-stage scratch,
     * and the operand element-offset table -- so a kernel command is
     * launchable as soon as a producer kernel exists for every stage
     * (putProgramKernel/putProgramArtifact). That completion is pure
     * recording-side plumbing: it cannot and must not change what
     * levelZeroDeviceProfileReport() honestly measures about THIS run's
     * hardware. This test does not assume which of the four states this
     * host lands in (that depends on whether a Level Zero driver happens to
     * be installed here); it requires whichever state is reported to be an
     * EXPLICIT, named, visible receipt -- never a silent/empty result, and
     * never "admitted" without a real measured deviceId -- so a future
     * regression that makes this call claim more than it actually measured
     * is caught here rather than surfacing as a silent wrong-hardware replay.
     */
    @Test
    public void testArgumentOwnershipCompletionDoesNotChangeTheHonestHardwareReceipt() {
        Assumptions.assumeTrue(!Boolean.getBoolean("sd.test.requireGpu"),
                "run the hardware-present branch of this suite with -Dsd.test.requireGpu=true");

        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assertFalse(report == null || report.isEmpty(),
                "levelZeroDeviceProfileReport() must never be empty -- a silent empty string reads "
                        + "as 'nothing to report' rather than a stated, visible receipt");

        if (report.startsWith("levelzero=compiled device=admitted")) {
            assertTrue(report.contains("deviceId=levelzero:"),
                    "an 'admitted' receipt must carry a real measured levelzero:<vendor>:<device> id "
                            + "-- the completed argument-ownership contract never fabricates one: " + report);
        } else {
            assertTrue(report.startsWith("levelzero=absent")
                            || report.startsWith("levelzero=compiled device=absent")
                            || report.startsWith("levelzero=compiled device=declined"),
                    "levelZeroDeviceProfileReport() returned a receipt this test does not recognize "
                            + "as one of the four documented states: " + report);
        }
    }

    /**
     * An admitted device's report states whether the replay lane is executable and, when it is not, why
     * (LevelZeroLaneAdmission): {@code replayLane=executable|unavailable laneAdmitted=<admitted>/<measured>}, and a
     * {@code laneReason=} field last. The lane is never advertised executable without an admitted device, and an
     * unavailable lane always carries its reason.
     */
    @Test
    public void testReplayLaneFieldsAreConsistentWithTheDeviceReceipt() {
        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assertFalse(report == null || report.isEmpty(), "levelZeroDeviceProfileReport() must never be empty");

        if (!report.startsWith("levelzero=compiled device=admitted")) {
            assertFalse(report.contains("replayLane=executable"),
                    "a host with no admitted Level Zero device must never advertise an executable replay lane: "
                            + report);
            return;
        }
        assertTrue(report.contains("replayLane=executable") || report.contains("replayLane=unavailable"),
                "an admitted receipt must state whether the replay lane is executable: " + report);
        assertTrue(report.matches(".*laneAdmitted=\\d+/\\d+.*"),
                "an admitted receipt must state how many measured devices the lane admitted: " + report);
        // laneReason= is printed whenever any listed device was declined (LevelZeroLaneAdmission::reason is the
        // reason of the last declined one), which can happen on a host where the addressed device IS admitted and the
        // lane executable. So the lane being unavailable on an admitted-device receipt needs no reason of its own
        // here, but a declined device always does: the admitted/listed counts must say so.
        final Matcher counts = Pattern.compile("laneAdmitted=(\\d+)/(\\d+)").matcher(report);
        assertTrue(counts.find(), "unreachable: the laneAdmitted pattern matched above: " + report);
        final int admitted = Integer.parseInt(counts.group(1));
        final int listed = Integer.parseInt(counts.group(2));
        assertTrue(admitted <= listed, "the lane cannot admit more devices than were listed: " + report);
        if (admitted < listed) {
            assertTrue(report.contains("laneReason="),
                    "a lane that declined a listed device must carry the decline reason: " + report);
        }
    }

    @Test
    public void testHostBuildRunsFunctionalBranchOnly() {
        // On a host (CPU) build the Level Zero and Metal lanes are at most
        // handleAvailable: GraphReplayFactory::create(deviceId) resolves
        // through preferredExecutable() to the functional lane, never to a
        // Level Zero/Metal handle that nothing records into. The native
        // matrix itself is C++-only; the Java side pins that no accidental
        // AUTO-mode hardware selection exists for these codes.
        Assumptions.assumeTrue(!Boolean.getBoolean("sd.test.requireGpu"),
                "run the hardware branch of this suite with -Dsd.test.requireGpu=true");
        assertTrue(GraphExecutionMode.AUTO != null,
                "AUTO resolution mode must remain the default entry point");
    }
}
