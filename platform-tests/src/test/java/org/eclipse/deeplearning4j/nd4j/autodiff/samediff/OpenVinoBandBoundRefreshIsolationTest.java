package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Isolates OpenVinoMatrixBandPartLaneTest's EXTERNAL-bound refresh failure: with runtime bounds,
 * the storage-gather dtypes (DOUBLE/HALF/BFLOAT16/LONG/UINT64) pass the first bound pair and the
 * first change, then return the previous pair's band after the next change, while the Select
 * (FLOAT) and bitwise (INT) lowerings stay exact. One compiled island sees a fixed sequence of
 * in-place bound updates; every step is compared bit-exactly with native, and every mismatching
 * step is reported, so the pattern (which change goes stale) is visible in one run. The sequence
 * runs over every bound storage (BYTE through UINT64), and reaches each storage's own minimum and
 * (as the native guard's error) maximum: the island reads the bounds as the host's guard-normalized
 * INT32 whatever their storage width.
 *
 * <p>OpenVINO is a delegation lane (ADR-0184): the sequence is pinned to it and audited as compiled by it for every data
 * type the lane takes (its coverage verdict for the row's cell, {@link OpenVinoMatrixBandPartLaneTest#laneTakes}). A data
 * type it declines (the 64-bit integer storage: the CPU plugin executes no 8-byte Eltwise node) has its pin refused and
 * runs the very same sequence as the plan's own mode compiled it, every step still bit-exact against native.
 */
class OpenVinoBandBoundRefreshIsolationTest {
    private static final long[][] SEQUENCE = {
            {-1, 1}, {-1, 1}, {0, 0}, {-1, 1}, {0, 0}, {1, 1}, {-1, -1}, {0, 2}, {Long.MIN_VALUE, 1}, {2, 0}};

    private boolean previousDsp;

    @BeforeEach void setUp() {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase().contains("native"));
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }

    @AfterEach void tearDown() { InferenceSession.setDynamicShapePlanEnabled(previousDsp); }

    static Stream<Arguments> cases() {
        return Stream.of(DataType.FLOAT, DataType.INT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.LONG).flatMap(type -> OpenVinoMatrixBandPartLaneTest.boundTypes()
                        .map(bound -> Arguments.of(type, bound)));
    }

    /**
     * SEQUENCE in {@code bound}'s storage: a value below the storage minimum is the minimum (Long.MIN_VALUE
     * is the keep-everything extreme of every width), a negative step is dropped where the storage holds no
     * negative, and the minimum itself closes the sequence as both bounds.
     */
    private static List<long[]> sequenceFor(DataType bound) {
        long min = OpenVinoMatrixBandPartLaneTest.boundLimits(bound)[0];
        List<long[]> steps = new ArrayList<>();
        for (long[] step : SEQUENCE) {
            if (min == 0 && (step[0] < 0 || step[1] < 0)) continue;
            steps.add(new long[]{Math.max(step[0], min), Math.max(step[1], min)});
        }
        if (min < 0) {
            steps.add(new long[]{min, min});
            steps.add(new long[]{1, min});
        }
        return steps;
    }

    private static INDArray data(DataType type) {
        INDArray x = Nd4j.create(type, 2, 3, 4);
        for (int b = 0; b < 2; ++b) for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) {
            x.putScalar(new long[]{b, r, c}, b * 12 + r * 4 + c + 1);
        }
        return x;
    }

    private static void build(SameDiff sd, DataType type, long[] shape, DataType bound) {
        SDVariable x = sd.placeHolder("x", type, shape);
        SDVariable lo = sd.placeHolder("lower", bound);
        SDVariable hi = sd.placeHolder("upper", bound);
        SDVariable y = new MatrixBandPart(sd, x, lo, hi).outputVariable();
        sd.updateVariableNameAndReference(y, "out");
        sd.setOutputs("out");
    }

    private static INDArray reference(INDArray x, DataType bound, Map<String, INDArray> values) {
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            build(sd, x.dataType(), x.shape(), bound);
            return sd.output(values, "out").get("out").dup('c');
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static String firstDifference(INDArray expected, INDArray actual) {
        try (INDArray packed = actual.dup('c')) {
            if (!Arrays.equals(expected.data().asBytes(), packed.data().asBytes())) {
                return "expected=" + expected.reshape(-1) + " actual=" + packed.reshape(-1);
            }
        }
        return null;
    }

    @ParameterizedTest(name = "refresh_{0}_{1}") @MethodSource("cases")
    void boundRefreshSequence(DataType type, DataType bound) {
        List<long[]> sequence = sequenceFor(bound);
        long maximum = OpenVinoMatrixBandPartLaneTest.boundLimits(bound)[1];
        LaneUnderTest.LanePin pin = null;
        try (INDArray x = data(type); SameDiff sd = SameDiff.create();
             INDArray lo = Nd4j.scalar(bound, 0);
             INDArray hi = Nd4j.scalar(bound, 0)) {
            OpenVinoMatrixBandPartLaneTest.setBound(lo, sequence.get(0)[0]);
            OpenVinoMatrixBandPartLaneTest.setBound(hi, sequence.get(0)[1]);
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x);
            values.put("lower", lo);
            values.put("upper", hi);
            build(sd, type, x.shape(), bound);
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            String cell = type + "/" + bound;
            pin = OpenVinoMatrixBandPartLaneTest.lanePin(sd, type, cell);
            OpenVinoMatrixBandPartLaneTest.firstCall(pin, sd, values, cell);
            DspHandle handle = sd.dsp();
            OpenVinoMatrixBandPartLaneTest.selectLane(handle, type, cell);

            List<String> mismatches = new ArrayList<>();
            for (int step = 0; step < sequence.size(); ++step) {
                long[] pair = sequence.get(step);
                OpenVinoMatrixBandPartLaneTest.setBound(lo, pair[0]);
                OpenVinoMatrixBandPartLaneTest.setBound(hi, pair[1]);
                try (INDArray expected = reference(x, bound, values)) {
                    String diff = firstDifference(expected, sd.output(values, "out").get("out"));
                    if (diff != null) {
                        mismatches.add("step " + step + " (lower=" + pair[0] + ", upper=" + pair[1] + "): " + diff);
                    }
                }
            }
            OpenVinoMatrixBandPartLaneTest.laneOutcome(handle, type, cell);
            assertTrue(mismatches.isEmpty(), type + "/" + bound + ": " + mismatches.size() + "/" + sequence.size() +
                    " steps differ from native:\n" + String.join("\n", mismatches));
            // The storage maximum is at or above the extent: the guard's error, not a band.
            OpenVinoMatrixBandPartLaneTest.setBound(lo, maximum);
            OpenVinoMatrixBandPartLaneTest.setBound(hi, 0);
            Exception error = assertThrows(Exception.class, () -> sd.output(values, "out"));
            assertTrue(error.toString().contains("lower diagonal count"), error.toString());
            OpenVinoMatrixBandPartLaneTest.setBound(lo, 0);
            OpenVinoMatrixBandPartLaneTest.setBound(hi, maximum);
            error = assertThrows(Exception.class, () -> sd.output(values, "out"));
            assertTrue(error.toString().contains("upper diagonal count"), error.toString());
        } finally {
            if (pin != null) pin.close();
        }
    }
}
