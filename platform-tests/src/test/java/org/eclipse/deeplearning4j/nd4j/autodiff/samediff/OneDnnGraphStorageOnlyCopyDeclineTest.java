/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Slots on the oneDNN Graph lane whose operands include an element type oneDNN Graph has no logical_tensor
 * type for: DOUBLE, INT16, INT64, UINT16, UINT32 and UINT64. The lane is a delegation lane (ADR-0184): it is the
 * list of ops the library implements, no vendor op holds one of these types, and the lane runs no native op in
 * its place -- it supplies no native region and carries no native callback. A slot over such a type is therefore
 * declined, and the central dispatcher runs it on another lane or as the native op, in a segment of its own.
 * Each case is checked three ways:
 * <ul>
 *   <li>under the strict {@code GraphExecutionMode.ONEDNN} (an unsupported range fails closed rather than
 *   switching backends) the plan fails with a lowering error;</li>
 *   <li>pinning the segment to the lane ({@code setSegmentBackendOverride}, the production admission) is refused:
 *   the lane does not admit the slot range;</li>
 *   <li>under AUTO every output is a bit copy of the native op's output, and no segment is owned by the lane.</li>
 * </ul>
 * The rows:
 * <ul>
 *   <li>Storage-only copies: the forwards (identity, identity_n, assign, stop_gradient) and a same-type bitcast,
 *   which reaches the lane as a storage-only cast over the signed integer of its width. The lane's type binding
 *   (OneDnnGraphKernelExprLane's bindTypes) declines the storage type.</li>
 *   <li>identity_bp with an integer x beside a float gradO: the body returns gradO, which the lane binds, and
 *   never reads x, but x is an operand of the slot and the device does not hold its storage, so the slot is
 *   declined at the central device check (RowDispatchStages.cpp's operandDeviceRejection) and not answered after
 *   the walk.</li>
 * </ul>
 */
@Tag("dsp")
class OneDnnGraphStorageOnlyCopyDeclineTest {

    private static final String TARGET = "OneDNN Graph";

    /** Calls a strict plan or an AUTO plan is given to compile, replay and reach its steady state. */
    private static final int CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;

    private enum Scenario {
        /** {@code GraphExecutionMode.ONEDNN}: a range the lane does not admit fails closed. */
        STRICT_ONEDNN,
        /** Every segment pinned to the lane through the production admission. */
        PIN_TO_LANE,
        /** {@code GraphExecutionMode.AUTO}: the central dispatcher runs the declined slot outside the lane. */
        AUTO
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("identity", "identity_n", "assign", "stop_gradient", "bitcast"))
            for (DataType dtype : Arrays.asList(DataType.DOUBLE, DataType.INT16, DataType.INT64, DataType.UINT16,
                    DataType.UINT32, DataType.UINT64))
                cases.add(Arguments.of(row, dtype));
        return cases.stream();
    }

    static Stream<Arguments> unheldIntegralOperands() {
        return Stream.of(DataType.INT16, DataType.INT64, DataType.UINT16, DataType.UINT32, DataType.UINT64)
                .map(Arguments::of);
    }

    /**
     * Eight values of {@code dtype}: its extremes and sign bit, and for DOUBLE also -0, the smallest
     * denormal, NaN and both infinities. {@code salt} varies the second operand of a two-input row.
     */
    private static INDArray values(DataType dtype, int salt) {
        switch (dtype) {
            case DOUBLE:
                return Nd4j.createFromArray(-0.0, Double.MIN_VALUE, -Double.MIN_VALUE, Double.NaN,
                        Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 1.5 * salt, -2.25 * salt);
            // DataType.INT16 / INT64 are aliases of the SHORT / LONG constants, which a switch label names.
            case SHORT:
                return Nd4j.createFromArray(new short[]{Short.MIN_VALUE, -1, 0, 1, Short.MAX_VALUE,
                        (short) (12345 * salt), (short) (-12345 * salt), 7});
            case LONG:
                return Nd4j.createFromArray(new long[]{Long.MIN_VALUE, -1L, 0L, 1L, Long.MAX_VALUE,
                        (1L << 53) + 1, -(1L << 40) * salt, 7L});
            case UINT16:
                try (INDArray source = Nd4j.createFromArray(new int[]{0, 1, 65535, 32768, 12345 * salt, 2, 3, 40000})) {
                    return source.castTo(DataType.UINT16);
                }
            case UINT32:
                try (INDArray source = Nd4j.createFromArray(new long[]{0L, 1L, 4294967295L, 2147483648L,
                        123456789L * salt, 2L, 3L, 3000000000L})) {
                    return source.castTo(DataType.UINT32);
                }
            case UINT64:
                try (INDArray source = Nd4j.createFromArray(new long[]{0L, 1L, Long.MAX_VALUE, 1L << 62,
                        123456789012L * salt, 2L, 3L, 1L << 53})) {
                    return source.castTo(DataType.UINT64);
                }
            default:
                throw new IllegalArgumentException(dtype.toString());
        }
    }

    /** Eight FLOAT values: -0, the smallest denormal, NaN, both infinities and three finite values. */
    private static INDArray floatValues(int salt) {
        return Nd4j.createFromArray(new float[]{-0.0f, Float.MIN_VALUE, Float.NaN, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, 1.5f * salt, -2.25f * salt, 7f});
    }

    private static final class Call {
        final List<INDArray> inputs = new ArrayList<>();
        long[] iargs = new long[0];
    }

    private static Call call(String row, DataType dtype) {
        Call c = new Call();
        switch (row) {
            case "identity":
            case "stop_gradient":
                c.inputs.add(values(dtype, 1));
                break;
            case "identity_n":
            case "assign":
                c.inputs.add(values(dtype, 1));
                c.inputs.add(values(dtype, 2));
                break;
            case "bitcast":
                // The same type: a same-width bitcast is the storage-only forward of its storage view.
                c.inputs.add(values(dtype, 1));
                c.iargs = new long[]{dtype.toInt()};
                break;
            default:
                throw new IllegalArgumentException(row);
        }
        return c;
    }

    /** identity_bp over an integer x the body never reads, beside the float gradO it returns. */
    private static Call unheldOperandBesideBoundGradient(DataType dtype) {
        Call c = new Call();
        c.inputs.add(values(dtype, 1));
        c.inputs.add(floatValues(2));
        return c;
    }

    private static byte[] bits(INDArray array) {
        try (INDArray dense = array.dup('c')) {
            ByteBuffer buffer = dense.data().asNio();
            byte[] out = new byte[Math.toIntExact(dense.length() * dense.dataType().width())];
            for (int i = 0; i < out.length; ++i) out[i] = buffer.get(i);
            return out;
        }
    }

    // ── Storage-only copies ──────────────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    void storageOnlyCopyFailsClosedUnderStrictOneDnn(String row, DataType dtype) {
        declined(Scenario.STRICT_ONEDNN, row, call(row, dtype), row + "/" + dtype);
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    void storageOnlyCopyIsNotAdmittedWhenPinnedToTheLane(String row, DataType dtype) {
        declined(Scenario.PIN_TO_LANE, row, call(row, dtype), row + "/" + dtype);
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    void storageOnlyCopyRunsOutsideOneDnnBitExactUnderAuto(String row, DataType dtype) {
        declined(Scenario.AUTO, row, call(row, dtype), row + "/" + dtype);
    }

    // ── identity_bp with an unheld operand beside a bound gradient ───────────────────────────────────────────────

    @ParameterizedTest(name = "identity_bp/{0}")
    @MethodSource("unheldIntegralOperands")
    void unheldOperandBesideBoundGradientFailsClosedUnderStrictOneDnn(DataType dtype) {
        declined(Scenario.STRICT_ONEDNN, "identity_bp", unheldOperandBesideBoundGradient(dtype),
                "identity_bp/" + dtype);
    }

    @ParameterizedTest(name = "identity_bp/{0}")
    @MethodSource("unheldIntegralOperands")
    void unheldOperandBesideBoundGradientIsNotAdmittedWhenPinnedToTheLane(DataType dtype) {
        declined(Scenario.PIN_TO_LANE, "identity_bp", unheldOperandBesideBoundGradient(dtype),
                "identity_bp/" + dtype);
    }

    @ParameterizedTest(name = "identity_bp/{0}")
    @MethodSource("unheldIntegralOperands")
    void unheldOperandBesideBoundGradientRunsOutsideOneDnnBitExactUnderAuto(DataType dtype) {
        declined(Scenario.AUTO, "identity_bp", unheldOperandBesideBoundGradient(dtype), "identity_bp/" + dtype);
    }

    // ── Harness ──────────────────────────────────────────────────────────────────────────────────────────────────

    private static void declined(Scenario scenario, String row, Call c, String context) {
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        INDArray[] oracle = null;
        try {
            LaneUnderTest.ONEDNN_GRAPH.requireRunnable();
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            DynamicCustomOp eager = DynamicCustomOp.builder(row).addInputs(c.inputs.toArray(new INDArray[0])).build();
            eager.addIArgument(c.iargs);
            oracle = Nd4j.exec(eager);
            try (SameDiff sd = SameDiff.create()) {
                sd.setGraphExecutionMode(scenario == Scenario.STRICT_ONEDNN ? GraphExecutionMode.ONEDNN
                        : GraphExecutionMode.AUTO);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                String[] names = declare(sd, row, c, oracle, feeds);
                switch (scenario) {
                    case STRICT_ONEDNN:
                        assertFailsClosed(sd, feeds, names, context);
                        break;
                    case PIN_TO_LANE:
                        assertPinRefused(sd, feeds, names, context);
                        break;
                    default:
                        assertRunsOutsideTheLane(sd, feeds, names, oracle, context);
                        break;
                }
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            Set<INDArray> owned = Collections.newSetFromMap(new IdentityHashMap<>());
            owned.addAll(c.inputs);
            if (oracle != null) owned.addAll(Arrays.asList(oracle));
            owned.forEach(INDArray::close);
        }
    }

    /** Declares {@code row} over placeholders shaped like {@code c}'s inputs and returns its output names. */
    private static String[] declare(SameDiff sd, String row, Call c, INDArray[] oracle, Map<String, INDArray> feeds) {
        SDVariable[] args = new SDVariable[c.inputs.size()];
        for (int i = 0; i < args.length; ++i) {
            INDArray input = c.inputs.get(i);
            args[i] = sd.placeHolder("input" + i, input.dataType(), input.shape());
            feeds.put("input" + i, input);
        }
        List<DataType> outputTypes = new ArrayList<>();
        for (INDArray output : oracle) outputTypes.add(output.dataType());
        DynamicCustomOp op = new DynamicCustomOp(row, sd, args) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) { return outputTypes; }
            @Override
            public int getNumOutputs() { return outputTypes.size(); }
        };
        op.addIArgument(c.iargs);
        SDVariable[] outputs = op.outputVariables();
        String[] names = new String[outputs.length];
        for (int i = 0; i < outputs.length; ++i) names[i] = outputs[i].name();
        return names;
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    /**
     * Strict ONEDNN: the slot is off the lane's list and the lane supplies no native region for it, so no backend
     * admits its segment and the plan fails with a complete-lowering error instead of running the op natively.
     */
    private static void assertFailsClosed(SameDiff sd, Map<String, INDArray> feeds, String[] names, String context) {
        RuntimeException failure = assertThrows(RuntimeException.class, () -> {
            for (int call = 0; call < CALLS; ++call) sd.output(feeds, names);
        }, context + ": strict ONEDNN must fail closed for a slot over a type no oneDNN Graph op holds, never run "
                + "it natively");
        String message = failureMessage(failure);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                context + ": the failure must identify the missing lowering, not an unrelated error: " + message);
    }

    /** The production admission refuses a pin of every segment of the plan to the lane. */
    private static void assertPinRefused(SameDiff sd, Map<String, INDArray> feeds, String[] names, String context) {
        sd.output(feeds, names);
        DspHandle handle = sd.dsp();
        assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
        handle.setBackendPriority(TARGET);
        assertTrue(handle.numSegments() > 0, context + ": a segment is required");
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            final int index = segment;
            IllegalStateException refused = assertThrows(IllegalStateException.class,
                    () -> BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), index, TARGET),
                    context + ": segment " + segment + " holds a slot over a type no oneDNN Graph op holds, which a "
                            + "delegation lane must not admit (it supplies no native region in its place)");
            assertTrue(refused.getMessage() != null && refused.getMessage().contains("does not admit"),
                    context + ": the refusal must say the lane does not admit the slot range: " + refused.getMessage());
        }
    }

    /**
     * AUTO: the central dispatcher runs the declined slot on another lane or as the native op. Every call's output
     * is a bit copy of the native op's, and no segment is owned by oneDNN Graph.
     */
    private static void assertRunsOutsideTheLane(SameDiff sd, Map<String, INDArray> feeds, String[] names,
                                                 INDArray[] oracle, String context) {
        for (int call = 0; call < CALLS; ++call) {
            Map<String, INDArray> actual = sd.output(feeds, names);
            for (int i = 0; i < oracle.length; ++i)
                assertArrayEquals(bits(oracle[i]), bits(actual.get(names[i])),
                        context + ": call " + call + " output " + i + " is not a bit copy of native");
        }
        DspHandle handle = sd.dsp();
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            String backend = handle.segmentCompiledBackend(segment);
            assertFalse(backend != null && backend.contains("OneDNN"),
                    context + ": the oneDNN Graph lane holds no vendor op for this slot, so it must not own segment "
                            + segment + ": " + backend);
        }
    }
}
