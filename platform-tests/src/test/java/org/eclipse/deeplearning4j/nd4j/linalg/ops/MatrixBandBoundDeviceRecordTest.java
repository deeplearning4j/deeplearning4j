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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.withCudaGraphReplayEnvironment;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.recordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The band half of the index-guard rule (guard-A bundle): {@code matrix_band_part} over bound tensors (inputs 1 and
 * 2). Bounds whose host copies are current are checked on the host and refuse at the call; bounds written on the
 * device are read by the CUDA kernel on every launch, through their own dtype, and a refused one is recorded in the
 * device's kernel status record (execution/KernelStatusRecord.h, {@code KERNEL_STATUS_MATRIX_BAND_LOWER} /
 * {@code _UPPER}). Both render the op's own text, {@code matrix_band_part: lower diagonal count <b> should be negative
 * (keep all) or less than <rows>.} Neither path waits on the host.
 *
 * <ul>
 *   <li>Device-written bounds of every integer dtype are applied as given (CPU: host memory, the control).</li>
 *   <li>CUDA, eager, a device-written bound past its limit: the call returns without reading it back and the next op
 *       fails naming the bound; CPU refuses at the call.</li>
 *   <li>A UINT64 bound of 2^64 - 1 is refused as 9223372036854775807, never wrapped to -1 ("keep all").</li>
 *   <li>CUDA-graph replay of a band whose bounds are produced in the plan: each replay applies the bounds of that
 *       replay, a refused one is recorded, and a valid replay afterwards is green on the same plan.</li>
 * </ul>
 * Before the record, the op read its bound tensors with {@code e<LongType>(0)}: a host readback of a device-written
 * bound, a sync under capture, launch arguments baked at capture, and a wrapped UINT64.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class MatrixBandBoundDeviceRecordTest extends BaseNd4jTestWithBackends {

    private static final int ROWS = 4;
    private static final int COLS = 4;
    private static final DataType[] BOUND_TYPES = {DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64};

    /** The diagnostic of a refused bound (the op's host check and describeKernelStatus render the same text). */
    static String expectedBandRefusal(String side, long bound, long limit) {
        return "matrix_band_part: " + side + " diagonal count " + bound + " should be negative (keep all) or at most "
                + limit + ".";
    }

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, ROWS * COLS).reshape(ROWS, COLS);
    }

    /** The band of {@code x} the bounds keep, computed on the host. */
    static INDArray band(INDArray x, long lower, long upper) {
        final INDArray out = x.dup();
        for (int i = 0; i < ROWS; i++) {
            for (int j = 0; j < COLS; j++) {
                final boolean keep = (lower < 0 || i - j <= lower) && (upper < 0 || j - i <= upper);
                if (!keep) out.putScalar(i, j, 0.0);
            }
        }
        return out;
    }

    /** A scalar bound ({@code value >= 1}) of the given dtype written by device ops on CUDA; host memory on CPU. */
    private static INDArray deviceWrittenBound(long value, DataType type) {
        final INDArray bound = Nd4j.scalar(DataType.LONG, value - 1).castTo(type);
        bound.addi(1);
        return bound;
    }

    private static DynamicCustomOp bandOp(INDArray input, INDArray lower, INDArray upper, INDArray output) {
        return DynamicCustomOp.builder("matrix_band_part").addInputs(input, lower, upper).addOutputs(output).build();
    }

    private static String messages(Throwable thrown) {
        final StringBuilder all = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            if (t.getMessage() != null) all.append(t.getMessage()).append(" | ");
            if (t.getCause() == t) break;
        }
        return all.toString();
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void deviceWrittenBoundsOfEveryIntegerTypeAreAppliedAsGiven(Nd4jBackend backend) {
        final INDArray input = input();
        for (DataType type : BOUND_TYPES) {
            final INDArray output = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
            Nd4j.exec(bandOp(input, deviceWrittenBound(1, type), deviceWrittenBound(2, type), output));
            Nd4j.getExecutioner().commit();
            assertEquals(band(input, 1, 2), output, type + " bounds (lower 1, upper 2) read through their own dtype");
        }
        nextOp();
    }

    /**
     * TF's rule: a bound equal to its extent keeps that whole side, exactly as -1 does, for integer arguments, host
     * bound tensors and device-written bound tensors.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aBoundEqualToItsExtentKeepsThatWholeSideLikeMinusOne(Nd4jBackend backend) {
        final INDArray input = input();
        final long[][] pairs = {{ROWS, COLS}, {ROWS, 0}, {0, COLS}};
        for (long[] pair : pairs) {
            final long lowerAsMinusOne = pair[0] == ROWS ? -1 : pair[0];
            final long upperAsMinusOne = pair[1] == COLS ? -1 : pair[1];
            final INDArray expected = band(input, lowerAsMinusOne, upperAsMinusOne);
            final String context = "bounds (" + pair[0] + ", " + pair[1] + ") over " + ROWS + "x" + COLS;

            final INDArray byArgs = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
            Nd4j.exec(DynamicCustomOp.builder("matrix_band_part").addInputs(input).addOutputs(byArgs)
                    .addIntegerArguments(pair[0], pair[1]).build());
            final INDArray byHostTensors = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
            Nd4j.exec(bandOp(input, Nd4j.scalar(DataType.LONG, pair[0]), Nd4j.scalar(DataType.LONG, pair[1]),
                    byHostTensors));
            final INDArray byDeviceTensors = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
            Nd4j.exec(bandOp(input, deviceWrittenBound(Math.max(pair[0], 1), DataType.INT).subi(pair[0] == 0 ? 1 : 0),
                    deviceWrittenBound(Math.max(pair[1], 1), DataType.INT).subi(pair[1] == 0 ? 1 : 0),
                    byDeviceTensors));
            Nd4j.getExecutioner().commit();
            assertEquals(expected, byArgs, context + ", integer arguments: the same band as -1");
            assertEquals(expected, byHostTensors, context + ", host bound tensors: the same band as -1");
            assertEquals(expected, byDeviceTensors, context + ", device-written bound tensors: the same band as -1");
        }
        nextOp();
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceWrittenBoundPastItsLimitIsRecordedWithoutAHostRead(Nd4jBackend backend) {
        assumeTrue(recordingBackend(), "the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final String[] sides = {"lower", "upper"};
        for (String side : sides) {
            final boolean lowerSide = side.equals("lower");
            final long limit = lowerSide ? ROWS : COLS;
            final INDArray lower = deviceWrittenBound(lowerSide ? 5 : 1, DataType.LONG);
            final INDArray upper = deviceWrittenBound(lowerSide ? 1 : 5, DataType.LONG);
            final INDArray output = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
            final String context = "matrix_band_part, device-written " + side + " bound 5 over " + limit;
            final String expected = expectedBandRefusal(side, 5, limit);
            if (cpu) {
                final String surfaced = refusalMessage(context, true, () -> Nd4j.exec(bandOp(input, lower, upper, output)));
                assertTrue(surfaced.contains(expected), context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
                continue;
            }
            // No host read: the call itself must return, and the kernel's record fails the next op.
            assertDoesNotThrow(() -> Nd4j.exec(bandOp(input, lower, upper, output)),
                    context + ": the bound is device-resident, so the op must not read it on the host");
            Nd4j.getExecutioner().commit();
            final RuntimeException surfaced = assertThrows(RuntimeException.class, KvWindowAdmissionTest::nextOp,
                    context + ": the recorded bound must fail the next op");
            final String all = messages(surfaced);
            assertTrue(all.contains(expected), context + ": expected \"" + expected + "\" in \"" + all + "\"");
            nextOp();
        }
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aUint64BoundAboveTheSignedRangeIsRefusedNotWrapped(Nd4jBackend backend) {
        assumeTrue(recordingBackend(), "the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray probe = Nd4j.scalar(DataType.LONG, -1L).castTo(DataType.UINT64);
        assertEquals(-1L, probe.getLong(0), "the cast must keep the bits of 2^64 - 1");
        final INDArray lower = Nd4j.scalar(DataType.LONG, -1L).castTo(DataType.UINT64);
        final INDArray upper = deviceWrittenBound(1, DataType.LONG);
        final INDArray output = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
        final String context = "matrix_band_part, UINT64 lower bound 2^64 - 1";
        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(bandOp(input(), lower, upper, output)));
        final String expected = expectedBandRefusal("lower", Long.MAX_VALUE, ROWS);
        assertTrue(surfaced.contains(expected), context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        nextOp();
    }

    /**
     * DSP CUDA-graph replay of a band whose bounds are produced in the plan ({@code base + 5}): DEVICE_PRODUCED operands,
     * so no host guard reads them and the captured native kernel reads them on every replay. A replay with a new lower
     * bound applies it; a replay whose lower bound is past the rows records it, and the refusal surfaces after the plan
     * exit; a valid replay afterwards is green on the same plan.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedBandAppliesThePlanProducedBoundsOfThatReplay(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().getClass().getSimpleName().startsWith("Cuda"), "CUDA-graph replay");
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray data = input();
                final INDArray lowerBase = Nd4j.scalar(DataType.LONG, 1L - 5);
                final INDArray upperBase = Nd4j.scalar(DataType.LONG, 0L - 5);

                final SDVariable x = sd.placeHolder("data", DataType.FLOAT, ROWS, COLS);
                final SDVariable lb = sd.placeHolder("lowerBase", DataType.LONG);
                final SDVariable ub = sd.placeHolder("upperBase", DataType.LONG);
                final SDVariable five = sd.constant("five", Nd4j.scalar(DataType.LONG, 5L));
                // Produced in the plan (DEVICE_PRODUCED): no host guard can read them before the launch.
                final SDVariable lower = lb.add("lower", five);
                final SDVariable upper = ub.add("upper", five);
                new MatrixBandPart(sd, x, lower, upper).outputVariable().add("out", 0.25);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");

                final Map<String, INDArray> feeds = new HashMap<>(Map.of("data", data, "lowerBase", lowerBase,
                        "upperBase", upperBase));
                for (int warmup = 0; warmup < 12; warmup++) {
                    final INDArray out = sd.output(feeds, "out").get("out");
                    Nd4j.getExecutioner().commit();
                    assertEquals(band(data, 1, 0).add(0.25), out, "warmup " + warmup + ": lower 1, upper 0");
                    out.close();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the band must reach CUDA-graph replay with its bounds produced in the plan");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured band");

                // A later replay with lower bound 2: the captured kernel reads it.
                lowerBase.assign(2L - 5);
                final INDArray widened = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                assertEquals(band(data, 2, 0).add(0.25), widened, "replay with lower 2 applies that replay's bound");
                widened.close();

                // A later replay whose lower bound 5 is past the 4 rows.
                lowerBase.assign(5L - 5);
                final String context = "replayed band, plan-produced lower bound 5";
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedBandRefusal("lower", 5, ROWS);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

                // Valid bounds on the same plan: green, and the next op succeeds.
                lowerBase.assign(1L - 5);
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                nextOp();
                assertEquals(band(data, 1, 0).add(0.25), out, "valid replay after a recorded bound");
                out.close();
                DspPlanAssertions.assertNoCaptureFailures(sd, "band after a recorded bound");
            }
        });
    }
}
