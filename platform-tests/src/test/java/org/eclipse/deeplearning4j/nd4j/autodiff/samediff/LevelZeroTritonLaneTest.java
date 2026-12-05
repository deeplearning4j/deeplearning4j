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
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The Intel Triton lane on the Level Zero chip (ADR-0193): a SameDiff plan forced to
 * {@link GraphExecutionMode#TRITON} on a Level Zero artifact compiles on the "Triton GPU" backend, launches its kernels
 * on the Intel device, and returns native's bits.
 *
 * <p>Two plans, each executed once with DSP off (native's own result, helpers off) and then under the lane, compared bit
 * for bit ({@code Double.doubleToLongBits} of every element):
 * <ul>
 *   <li>{@code y = (x * 3 + c) - |x|}: elementwise with a broadcast, one window of compiled sub-kernels;</li>
 *   <li>{@code y = sin(x * 3 + c) * 2 - |x|}: library math ({@code tt.extern_elementwise}) is declined on Intel, so
 *       {@code sin} runs as a native gap between two windows -- the second window must read what the gap wrote back to
 *       host memory, and the gap must read what the first window downloaded.</li>
 * </ul>
 * The operands are multiples of 0.25 so every compiled step is exact in each dtype. That the lane ran is proven, not
 * assumed: some segment's compiled backend is "Triton GPU" and the backend's launch counter advanced.
 *
 * <p>Every case skips with the report on a host without an admitted Level Zero device or a ready Triton target.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-levelzero -Ptest-levelzero \
 *       -Dtest=LevelZeroTritonLaneTest 2&gt;&amp;1 | tee /tmp/levelzero-triton-lane.log
 * </pre>
 */
@Tag("dsp")
@Tag("levelzero")
class LevelZeroTritonLaneTest {

    private static final String LANE_BACKEND = "Triton GPU";
    private static final long ROWS = 8;
    private static final long COLS = 64;

    /** Every dtype the elementwise plan is defined for. */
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

    /** Every dtype {@code sin} is defined for. */
    enum FloatingDtype {
        FLOAT(DataType.FLOAT),
        DOUBLE(DataType.DOUBLE),
        FLOAT16(DataType.FLOAT16),
        BFLOAT16(DataType.BFLOAT16);

        final DataType type;

        FloatingDtype(DataType type) {
            this.type = type;
        }
    }

    private static void assumeLane() {
        final String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assumeTrue(report.startsWith("levelzero=compiled device=admitted"),
                "requires a real admitted Level Zero device; got: " + report);
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "requires the Triton GPU backend's Intel target to be ready; device report: " + report);
    }

    private static INDArray operand(DataType dtype, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] values = new double[Math.toIntExact(length)];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 7) % 29 - 14) * 0.25;
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }

    private static SDVariable elementwise(SameDiff sd, SDVariable x, SDVariable c, DataType dtype) {
        return x.mul(sd.constant(Nd4j.scalar(dtype, 3))).add(c).sub(sd.math().abs(x));
    }

    private static SDVariable withNativeGap(SameDiff sd, SDVariable x, SDVariable c, DataType dtype) {
        final SDVariable inner = x.mul(sd.constant(Nd4j.scalar(dtype, 3))).add(c);
        return sd.math().sin(inner).mul(sd.constant(Nd4j.scalar(dtype, 2))).sub(sd.math().abs(x));
    }

    private static SameDiff graph(DataType dtype, Body body) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        final SDVariable c = sd.placeHolder("c", dtype, 1, COLS);
        final SDVariable y = body.build(sd, x, c, dtype);
        y.rename("y");
        sd.setOutputs("y");
        return sd;
    }

    @FunctionalInterface
    interface Body {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable c, DataType dtype);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Dtype.class)
    void elementwisePlanOnTheIntelTritonLaneMatchesNativeBitForBit(Dtype dtypeCase) {
        assumeLane();
        runCase(dtypeCase.toString(), dtypeCase.type, LevelZeroTritonLaneTest::elementwise);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(FloatingDtype.class)
    void nativeGapBetweenWindowsMatchesNativeBitForBit(FloatingDtype dtypeCase) {
        assumeLane();
        runCase(dtypeCase.toString(), dtypeCase.type, LevelZeroTritonLaneTest::withNativeGap);
    }

    private static void runCase(String name, DataType dtype, Body body) {
        final Environment env = Nd4j.getEnvironment();
        final boolean helpers = env.helpersAllowed();
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray x = operand(dtype, ROWS, COLS); INDArray c = operand(dtype, 1, COLS)) {
            final Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", x);
            feed.put("c", c);

            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            final double[] expected;
            try (SameDiff sd = graph(dtype, body)) {
                final INDArray out = sd.outputSingle(feed, "y");
                assertEquals(dtype, out.dataType(), name + ": native's result must have the operands' dtype");
                expected = out.castTo(DataType.DOUBLE).dup().data().asDouble();
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graph(dtype, body)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
                final long launchesBefore = Nd4j.getNativeOps().getTritonKernelLaunchCount();

                // The first executions compile; every later one launches the compiled windows.
                INDArray actual = null;
                for (int frame = 0; frame < 4; ++frame) actual = sd.outputSingle(feed, "y");

                final DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), name + ": the native plan must exist after the first execution");
                assertTrue(ranOnLane(handle),
                        name + ": no segment compiled on " + LANE_BACKEND + " (segments: " + describe(handle) + ")");
                assertTrue(Nd4j.getNativeOps().getTritonKernelLaunchCount() > launchesBefore,
                        name + ": the Triton GPU backend launched no kernel (segments: " + describe(handle) + ")");

                assertEquals(dtype, actual.dataType(), name + ": the lane's output dtype");
                assertArrayEquals(new long[] {ROWS, COLS}, actual.shape(), name + ": the lane's output shape");
                final double[] observed = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
                assertEquals(expected.length, observed.length, name + ": element count");
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(Double.doubleToLongBits(expected[i]), Double.doubleToLongBits(observed[i]),
                            name + ": element " + i + " differs from native: native=" + expected[i]
                                    + " triton-intel=" + observed[i]);
                }
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static boolean ranOnLane(DspHandle handle) {
        for (int s = 0; s < handle.numSegments(); ++s) {
            if (LANE_BACKEND.equals(handle.segmentCompiledBackend(s))) return true;
        }
        return false;
    }

    private static String describe(DspHandle handle) {
        final StringBuilder out = new StringBuilder();
        for (int s = 0; s < handle.numSegments(); ++s) {
            if (s > 0) out.append(", ");
            out.append(s).append('=').append(handle.segmentCompiledBackend(s));
        }
        return out.toString();
    }
}
