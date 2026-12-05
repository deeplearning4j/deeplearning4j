/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression coverage for the two NVRTC/PTX JIT-lane addressing bugs fixed in
 * {@code NvrtcKernelExprLane.h}, {@code PtxKernelExprLane.h} and {@code JitGraphBackendCommon.cu}.
 *
 * <p><b>Per-axis store/load guard.</b> {@code storeTensor}/{@code loadTensor} used to guard a
 * write/read only with the flat C-order index {@code < elements}. A decomposition drawn from a
 * different domain than the operand's own shape can pass that flat test while still landing
 * outside the operand's own per-axis extent on one axis (on a [2,4] view, coordinate (0,5) has
 * flat index 5 &lt; 8, but axis 1 is only 4 wide). {@code paddedConcatWriteIsExactAndSentinelsUntouched}
 * forces the op-under-test's own compiled write to land at a non-zero column offset inside a
 * wider, concat-assembled buffer -- a caller-visible stepped/offset view in spirit, exercised
 * through the central KernelSpec dispatcher rather than a hand-built kernel -- and checks both the
 * written region and the untouched padding (sentinels) on every replay iteration.
 *
 * <p><b>Zero-stride output admission.</b> {@code JitGraphBackendCommon.cu}'s race check skipped
 * {@code a == o}, so a broadcast (zero-stride) OUTPUT was never checked against itself: every lane
 * along the stride-0 axis would address the same element independently, a race with no
 * serialization in this JIT path. {@code zeroStrideBroadcastOutputNeverCorrupts} forces a
 * {@code broadcast_to} view into an in-place consumer and requires either a clean decline naming
 * the zero stride, or (if admission does not reach this exact shape) a provably correct result --
 * never a silently wrong one.
 */
class JitPerAxisStoreGuardRegressionTest {

    private static Stream<LaneUnderTest> cudaLanes() {
        return Stream.of(LaneUnderTest.NVRTC, LaneUnderTest.PTX);
    }

    private static String throwableText(Throwable t) {
        StringBuilder text = new StringBuilder();
        for (Throwable cur = t; cur != null; cur = cur.getCause()) {
            if (cur.getMessage() != null) {
                text.append(cur.getMessage()).append('\n');
            }
        }
        return text.toString();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cudaLanes")
    void paddedConcatWriteIsExactAndSentinelsUntouched(LaneUnderTest lane) {
        lane.requireRunnable();
        final int rows = 3, xCols = 4, leftPad = 2, rightPad = 3;
        final double leftSentinel = -7.0, rightSentinel = -9.0;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, xCols);
            SDVariable left = sd.constant(Nd4j.valueArrayOf(new long[]{rows, leftPad}, leftSentinel, DataType.FLOAT));
            SDVariable right = sd.constant(Nd4j.valueArrayOf(new long[]{rows, rightPad}, rightSentinel, DataType.FLOAT));
            // The op under test: x doubled then incremented, through the forced lane's own
            // compiled storeTensor. Concatenating it between two constant pads means its own
            // output write lands at a non-zero column offset inside a wider
            // [rows, leftPad+xCols+rightPad] buffer -- exactly the kind of offset/stepped-view
            // write whose per-axis bound the old flat `< elements` guard could miss.
            SDVariable y = x.mul(2.0).add(1.0);
            SDVariable out = sd.concat(1, left, y, right).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < 4; iteration++) {
                INDArray xValue = Nd4j.create(DataType.FLOAT, rows, xCols);
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < xCols; c++) {
                        xValue.putScalar(new long[]{r, c}, (r * xCols + c + iteration) * 0.5 - 3.0);
                    }
                }
                INDArray actual = sd.output(Map.of("x", xValue), "out").get("out");
                for (int r = 0; r < rows; r++) {
                    for (int c = 0; c < leftPad; c++) {
                        assertEquals(leftSentinel, actual.getDouble(r, c),
                                lane + " iter " + iteration + ": left pad sentinel corrupted at row " + r
                                        + " col " + c);
                    }
                    for (int c = 0; c < xCols; c++) {
                        assertEquals(xValue.getDouble(r, c) * 2.0 + 1.0, actual.getDouble(r, leftPad + c),
                                lane + " iter " + iteration + ": op-under-test value at row " + r + " col " + c);
                    }
                    for (int c = 0; c < rightPad; c++) {
                        assertEquals(rightSentinel, actual.getDouble(r, leftPad + xCols + c),
                                lane + " iter " + iteration + ": right pad sentinel corrupted at row " + r
                                        + " col " + c);
                    }
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cudaLanes")
    void zeroStrideBroadcastOutputNeverCorrupts(LaneUnderTest lane) {
        lane.requireRunnable();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4);
            SDVariable shape = sd.constant(Nd4j.createFromArray(3L, 4L));
            // broadcast_to is a view-producing op: its own output can be a zero-stride view of
            // `x` along axis 0 (size 3, stride 0). Writing into that view through a fused
            // in-place consumer is exactly the race JitGraphBackendCommon.cu's admission must
            // now decline (every row would race to write the same underlying element
            // independently) rather than silently produce a wrong or nondeterministic result.
            SDVariable broadcast = new BroadcastTo(sd, x, shape).outputVariable();
            SDVariable out = broadcast.add(1.0).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray xValue = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f).reshape(1, 4);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.EXECUTE | DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            try {
                INDArray actual = sd.output(Map.of("x", xValue), "out").get("out");
                // No admission declined the zero-stride output: the only way that is still
                // correct is if every row legitimately sees x + 1, with no cross-row corruption
                // from a race between lanes addressing the same broadcast element.
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 4; c++) {
                        assertEquals(xValue.getDouble(0, c) + 1.0, actual.getDouble(r, c),
                                lane + ": zero-stride broadcast output must never produce a wrong value (row "
                                        + r + " col " + c + ")");
                    }
                }
            } catch (Throwable declined) {
                String text = throwableText(declined) + DspDiagnostics.getJsonReport();
                assertTrue(text.contains("zero stride"),
                        lane + ": a declined zero-stride output must name the reason, not fail for an "
                                + "unrelated cause:\n" + text);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
