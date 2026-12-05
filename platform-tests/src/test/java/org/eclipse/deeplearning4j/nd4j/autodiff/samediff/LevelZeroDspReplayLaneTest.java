/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashMap;
import java.util.Map;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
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
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A SameDiff plan forced onto the Level Zero lane ({@link GraphExecutionMode#LEVEL_ZERO}) records its slots as
 * Level Zero programs, replays them, and returns native's bits.
 *
 * <p>The lane is reachable only on a host with an admitted Level Zero device (the native report states
 * {@code replayLane=executable}); on any other host every case skips with the report. On such a host the test holds
 * the lane to what a delegation-free KernelSpec lane owes: for each floating dtype and for the integer dtype the same
 * graph is executed once with DSP off (native's own result, helpers off) and once under the Level Zero lane, and the
 * outputs are compared bit for bit ({@code Double.doubleToLongBits} of every element, so a NaN or a signed zero that
 * differs is a failure). The lane's execution is proven, not assumed: at least one segment's compiled backend is
 * "Level Zero", it replayed, and no segment's capture failed.
 *
 * <p>The graph is three ops deep, elementwise with a broadcast, so the plan has a real slot range to record and the
 * result depends on every slot: {@code y = (x * 3 + c) - |x|}.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Plevelzero \
 *       -Dtest=LevelZeroDspReplayLaneTest 2&gt;&amp;1 | tee /tmp/levelzero-replay-lane.log
 * </pre>
 */
@Tag("dsp")
@Tag("levelzero")
class LevelZeroDspReplayLaneTest {

    private static final String LANE_BACKEND = "Level Zero";

    /** The dtypes of the case: the floating dtypes a Level Zero device computes natively or exactly, and INT32. */
    enum Dtype {
        FLOAT(DataType.FLOAT),
        DOUBLE(DataType.DOUBLE),
        FLOAT16(DataType.FLOAT16),
        BFLOAT16(DataType.BFLOAT16),
        INT32(DataType.INT32);

        final DataType type;

        Dtype(DataType type) {
            this.type = type;
        }
    }

    private static String report() {
        return Nd4j.getNativeOps().levelZeroDeviceProfileReport();
    }

    private static INDArray operand(DataType dtype, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] values = new double[Math.toIntExact(length)];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 7) % 29 - 14) * 0.25;
        final INDArray wide = Nd4j.createFromArray(values).reshape(shape);
        final INDArray stored = wide.castTo(dtype);
        return stored;
    }

    private static SameDiff graph(DataType dtype, long rows, long cols) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", dtype, rows, cols);
        final SDVariable c = sd.placeHolder("c", dtype, 1, cols);
        final SDVariable y = x.mul(sd.constant(Nd4j.scalar(dtype, 3))).add(c).sub(sd.math().abs(x));
        y.rename("y");
        sd.setOutputs("y");
        return sd;
    }

    /** Native's result: DSP off, helpers off, the graph run once as plain SameDiff. */
    private static double[] nativeResult(DataType dtype, INDArray x, INDArray c) {
        try (SameDiff sd = graph(dtype, x.size(0), x.size(1))) {
            final Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", x);
            feed.put("c", c);
            final INDArray out = sd.outputSingle(feed, "y");
            assertEquals(dtype, out.dataType(), "native's result must have the operands' dtype");
            return out.castTo(DataType.DOUBLE).dup().data().asDouble();
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Dtype.class)
    void planOnTheLevelZeroLaneMatchesNativeBitForBit(Dtype dtypeCase) {
        final String report = report();
        assumeTrue(report.startsWith("levelzero=compiled device=admitted"),
                "requires a real admitted Level Zero device; got: " + report);
        assumeTrue(report.contains("replayLane=executable"),
                "requires the Level Zero replay lane to be executable on the addressed device; got: " + report);

        final DataType dtype = dtypeCase.type;
        final long rows = 8;
        final long cols = 64;
        final Environment env = Nd4j.getEnvironment();
        final boolean helpers = env.helpersAllowed();
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = operand(dtype, rows, cols); INDArray c = operand(dtype, 1, cols)) {
            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            final double[] expected = nativeResult(dtype, x, c);

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graph(dtype, rows, cols)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.LEVEL_ZERO);
                final Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", x);
                feed.put("c", c);

                INDArray actual = sd.outputSingle(feed, "y");
                final DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), "the native plan must exist after the first execution");
                // Replay until the lane has replayed: the first calls compile and capture.
                for (int frame = 0; frame < 64 && laneReplays(handle) < 2; ++frame) {
                    actual = sd.outputSingle(feed, "y");
                }
                assertTrue(laneReplays(handle) >= 2,
                        dtypeCase + ": the plan never reached a Level Zero replay (segments: "
                                + describeSegments(handle) + ")");

                assertEquals(dtype, actual.dataType(), dtypeCase + ": the lane's output dtype");
                assertArrayEquals(new long[] {rows, cols}, actual.shape(), dtypeCase + ": the lane's output shape");
                final double[] observed = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
                assertEquals(expected.length, observed.length, dtypeCase + ": element count");
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(Double.doubleToLongBits(expected[i]), Double.doubleToLongBits(observed[i]),
                            dtypeCase + ": element " + i + " differs from native: native=" + expected[i]
                                    + " levelzero=" + observed[i]);
                }
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /** Total replays of the segments whose compiled backend is the Level Zero lane; asserts no capture failed. */
    private static int laneReplays(DspHandle handle) {
        int total = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), "capture failure for segment " + s);
            if (LANE_BACKEND.equals(handle.segmentCompiledBackend(s))) total += handle.segmentReplayCount(s);
        }
        return total;
    }

    private static String describeSegments(DspHandle handle) {
        final StringBuilder out = new StringBuilder();
        for (int s = 0; s < handle.numSegments(); ++s) {
            if (s > 0) out.append(", ");
            out.append(s).append('=').append(handle.segmentCompiledBackend(s)).append('/')
                    .append(handle.segmentReplayCount(s));
        }
        return out.toString();
    }
}
