/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashMap;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Pins LevelZeroReplayHandle::refreshRuntimeStateValues' tensor-operand rebind
 * (LevelZeroReplayHandle.cpp ~1339-1465): a captured plan's mutable command
 * list must pick up a BRAND-NEW external input allocation's device pointer on
 * every replay, not the pointer that was live at recordSlotProgram() time.
 *
 * Without this test, nothing in platform-tests exercised an external input
 * whose base address actually changes between two replays of the same
 * Level Zero plan -- the only prior Level Zero coverage
 * (LevelZeroMetalReplayCapabilityTest) is capability/receipt-honesty only and
 * never replays a captured plan against a second live array.
 *
 * The lane is selected the way every device lane is: the SameDiff's graph
 * execution mode ({@link GraphExecutionMode#LEVEL_ZERO}). Level Zero is not a
 * GraphBackend, so DspHandle.setBackendPriority("Level Zero") cannot select it.
 * The test is tagged {@code levelzero} so the test-levelzero profile runs it,
 * and skips unless the native report says a Level Zero device is admitted and
 * the replay lane is executable.
 */
@Tag("dsp")
@Tag("levelzero")
class LevelZeroExternalInputRebindReplayTest {

    private static String replayBackendsReport() {
        return Nd4j.getNativeOps().levelZeroDeviceProfileReport();
    }

    private static int replays(DspHandle handle, String backend) {
        int total = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), "capture failure for segment " + s);
            if (backend.equals(handle.segmentCompiledBackend(s))) total += handle.segmentReplayCount(s);
        }
        return total;
    }

    /**
     * Replays the SAME captured plan twice: once against the array it was
     * warmed up with, once against a freshly allocated array of identical
     * shape but different values and a different device base pointer. If
     * refreshRuntimeStateValues() ever failed to rebind the mutable command
     * list's tensor argument to the second array's current
     * dataBuffer()->special(), the second replay would read through the
     * first array's stale device pointer and either reproduce the first
     * output or read freed/aliased memory -- this test's eager-vs-replay
     * comparison on the second array is exactly the check that catches that.
     */
    @Test
    void secondReplayPicksUpFreshlyAllocatedInputPointer() {
        String report = replayBackendsReport();
        assumeTrue(report.startsWith("levelzero=compiled device=admitted"),
                "requires a real admitted Level Zero device; got: " + report);
        assumeTrue(report.contains("replayLane=executable"),
                "requires the Level Zero replay lane to be executable on the addressed device; got: " + report);

        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(true);

            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 8);
            SDVariable y = x.mul(3.0).add(1.0);
            y.rename("y");
            sd.setOutputs("y");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.LEVEL_ZERO);

            double[] warmData = new double[32];
            for (int i = 0; i < warmData.length; ++i) warmData[i] = (i % 8 - 3) * 0.5;
            try (INDArray warmInput = Nd4j.create(warmData, new long[]{4, 8})) {
                Map<String, INDArray> warmFeed = new HashMap<>();
                warmFeed.put("x", warmInput);

                sd.outputSingle(warmFeed, "y");
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), "native plan must exist after the first execution");

                // Force at least two replays on the Level Zero lane before the
                // first array under test, so the plan is genuinely captured and
                // replaying (not still warming up) going into the assertions.
                for (int frame = 0; frame < 64 && replays(handle, "Level Zero") < 2; ++frame) {
                    sd.outputSingle(warmFeed, "y");
                }
                assertTrue(replays(handle, "Level Zero") >= 2,
                        "direct execution never reached Level Zero graph replay");

                long planAddress = handle.getNativePlanHandle().address();

                // First array under test: still a fresh allocation, distinct
                // from warmInput's.
                double[] firstData = new double[32];
                for (int i = 0; i < firstData.length; ++i) firstData[i] = i * 0.25 - 1.0;
                int replaysBeforeFirst = replays(handle, "Level Zero");
                try (INDArray firstInput = Nd4j.create(firstData, new long[]{4, 8})) {
                    Map<String, INDArray> firstFeed = new HashMap<>();
                    firstFeed.put("x", firstInput);
                    INDArray firstActual = sd.outputSingle(firstFeed, "y");
                    assertEquals(planAddress, sd.dsp().getNativePlanHandle().address(),
                            "a live external-input swap must never replace the captured plan");
                    assertTrue(replays(sd.dsp(), "Level Zero") > replaysBeforeFirst,
                            "the first array must still execute through graph replay");
                    double[] firstExpected = new double[firstData.length];
                    for (int i = 0; i < firstData.length; ++i) firstExpected[i] = firstData[i] * 3.0 + 1.0;
                    assertArrayEquals(firstExpected, firstActual.dup().data().asDouble(), 1e-5,
                            "first freshly-allocated array must match eager compute");

                    // Second array under test: ANOTHER brand-new allocation with
                    // identical shape but different values -- a different device
                    // base pointer than both warmInput and firstInput. This is the
                    // exact case refreshRuntimeStateValues() must re-resolve: the
                    // mutable command list was last rebound to firstInput's
                    // pointer, and must now be rebound to secondInput's.
                    double[] secondData = new double[32];
                    for (int i = 0; i < secondData.length; ++i) secondData[i] = (31 - i) * 0.1 + 2.0;
                    int replaysBeforeSecond = replays(handle, "Level Zero");
                    try (INDArray secondInput = Nd4j.create(secondData, new long[]{4, 8})) {
                        Map<String, INDArray> secondFeed = new HashMap<>();
                        secondFeed.put("x", secondInput);
                        INDArray secondActual = sd.outputSingle(secondFeed, "y");
                        assertEquals(planAddress, sd.dsp().getNativePlanHandle().address(),
                                "the second live external-input swap must still reuse the SAME captured plan");
                        assertTrue(replays(sd.dsp(), "Level Zero") > replaysBeforeSecond,
                                "the second array must still execute through graph replay, not a fresh capture");
                        double[] secondExpected = new double[secondData.length];
                        for (int i = 0; i < secondData.length; ++i) secondExpected[i] = secondData[i] * 3.0 + 1.0;
                        double[] secondActualHost = secondActual.dup().data().asDouble();
                        assertArrayEquals(secondExpected, secondActualHost, 1e-5,
                                "second freshly-allocated array's output must match ITS OWN eager compute -- "
                                        + "a stale-pointer rebind bug would instead reproduce the first array's "
                                        + "output or read through freed/aliased memory");
                        assertNotEquals(firstExpected[0], secondActualHost[0], 1e-9,
                                "sanity: the two arrays must produce genuinely different outputs");
                    }
                }
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }
}
