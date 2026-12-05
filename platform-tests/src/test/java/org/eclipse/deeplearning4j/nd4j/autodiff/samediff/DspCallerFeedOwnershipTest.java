/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Caller-owned arrays fed to a DSP-executed graph stay open: neither the eager oracle, a DSP
 * execution on a compiled lane, the lane re-execution loop, nor SameDiff teardown may close the
 * DataBuffer of an array the caller passed in. Mirrors MiscRowsStrictLaneParityTest#strictLaneParity's
 * sequence for identity_n step by step (without the catalog census) and names the first step that
 * closed a caller array. A delegation lane (ADR-0184) refuses a slot range its vendor op list does not
 * state ({@link #pinEverySegment}): that range runs on its own path, and the caller's arrays stay open there too.
 */
@Tag("dsp")
class DspCallerFeedOwnershipTest {

    enum Probe { BOOL, FLOAT }

    private static INDArray values(DataType dtype, double... values) {
        try (INDArray source = Nd4j.createFromArray(values)) {
            INDArray converted = source.castTo(dtype);
            try { return converted.reshape(2, 4).dup('c'); }
            finally { if (converted != source) converted.close(); }
        }
    }

    private static void record(List<String> trail, String step, INDArray... callerArrays) {
        StringBuilder state = new StringBuilder(step).append(':');
        for (int i = 0; i < callerArrays.length; ++i)
            state.append(" input").append(i).append(callerArrays[i].wasClosed() ? "=CLOSED" : "=open");
        trail.add(state.toString());
    }

    private static String firstClosing(List<String> trail) {
        for (String entry : trail) if (entry.contains("CLOSED")) return entry;
        return null;
    }

    /** The words of the refusal a lane gives a pin of a slot range it declines. */
    private static final String PIN_REFUSAL = "does not admit the segment's slot range";

    /**
     * Pins every segment of {@code handle}'s plan to {@code target}. A delegation lane (ADR-0184) is the list of ops
     * a vendor library implements, and it refuses a slot range whose op that list does not state, with its own
     * reason; such a segment keeps the backend AUTO chose and runs on its own path, which the ownership contract
     * under test holds just the same. Each outcome is recorded in {@code trail}, and the refusals are returned
     * (empty when every segment was pinned). Any other failure of the pin is not a refusal and propagates.
     */
    private static List<String> pinEverySegment(DspHandle handle, String target, List<String> trail,
                                                INDArray... callerArrays) {
        List<String> refusals = new ArrayList<>();
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, target);
            } catch (IllegalStateException failure) {
                if (failure.getMessage() == null || !failure.getMessage().contains(PIN_REFUSAL)) throw failure;
                refusals.add("segment " + segment + ": " + failure.getMessage());
                record(trail, "override segment " + segment + " refused", callerArrays);
                continue;
            }
            record(trail, "override segment " + segment, callerArrays);
            handle.invalidateSegmentCache(segment);
            record(trail, "invalidate segment " + segment, callerArrays);
        }
        trail.add("lane refusals: " + refusals);
        return refusals;
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Probe.class)
    void identityNCallerFeedsStayOpen(Probe probe) {
        DataType dtype = probe == Probe.BOOL ? DataType.BOOL : DataType.FLOAT;
        LaneUnderTest lane = LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        String target = "OpenVINO";
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        List<String> trail = new ArrayList<>();
        INDArray input0 = values(dtype, 1, 2, 3, 4, 5, 6, 7, 8);
        INDArray input1 = values(dtype, 8, 7, 6, 5, 4, 3, 2, 1);
        try {
            record(trail, "created", input0, input1);
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);

            DynamicCustomOp eager = DynamicCustomOp.builder("identity_n").addInputs(input0, input1).build();
            INDArray[] oracle = Nd4j.exec(eager);
            record(trail, "eager exec", input0, input1);
            Set<INDArray> owned = Collections.newSetFromMap(new IdentityHashMap<>());
            owned.addAll(Arrays.asList(oracle));
            boolean oracleAliasesInput = owned.contains(input0) || owned.contains(input1)
                    || Arrays.stream(oracle).anyMatch(o -> o.data() == input0.data() || o.data() == input1.data());
            trail.add("eager oracle shares an input object or DataBuffer: " + oracleAliasesInput);

            try (SameDiff sd = SameDiff.create()) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                SDVariable a = sd.placeHolder("input0", dtype, 2, 4);
                SDVariable b = sd.placeHolder("input1", dtype, 2, 4);
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("input0", input0);
                feeds.put("input1", input1);
                List<DataType> outputTypes = Arrays.asList(dtype, dtype);
                DynamicCustomOp op = new DynamicCustomOp("identity_n", sd, new SDVariable[]{a, b}) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) { return outputTypes; }
                    @Override
                    public int getNumOutputs() { return outputTypes.size(); }
                };
                SDVariable[] outputs = op.outputVariables();
                String[] names = {outputs[0].name(), outputs[1].name()};

                sd.output(feeds, names);
                record(trail, "first sd.output", input0, input1);
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(target), "no " + target + " runtime in this artifact");
                handle.setBackendPriority(target);
                List<String> refusals = pinEverySegment(handle, target, trail, input0, input1);
                record(trail, "lane override + invalidate", input0, input1);
                Map<String, INDArray> actual;
                if (refusals.isEmpty()) {
                    actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(feeds, names), "identity_n/" + dtype);
                } else {
                    // The lane refused a slot range, so there is no lane execution to settle on: the plan runs on
                    // the refused range's own path, twice (the second a replay), and the feeds must stay open.
                    sd.output(feeds, names);
                    record(trail, "native first call", input0, input1);
                    actual = sd.output(feeds, names);
                }
                record(trail, "executeUntilLaneExecuted", input0, input1);
                boolean outputAliasesInput = actual.values().stream()
                        .anyMatch(o -> o == input0 || o == input1 || o.data() == input0.data() || o.data() == input1.data());
                trail.add("DSP output shares an input object or DataBuffer: " + outputAliasesInput);
                owned.forEach(INDArray::close);
                record(trail, "oracle outputs closed", input0, input1);
            }
            record(trail, "sd.close", input0, input1);
            assertTrue(firstClosing(trail) == null,
                    "a caller-owned feed was closed; first at [" + firstClosing(trail) + "]; trail=" + trail);
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            if (!input0.wasClosed()) input0.close();
            if (!input1.wasClosed()) input1.close();
            System.out.println("DspCallerFeedOwnershipTest " + probe + " trail=" + trail);
        }
    }

    enum ConstantLane { TRITON, OPENVINO }

    /**
     * Constants handed to {@code sd.constant} stay open until SameDiff teardown: the sequence of
     * MiscRowsStrictLaneParityTest#strictLaneParity for broadcast_dynamic_shape (both operands
     * constants) on a compiled lane. Records which step first closed a constant and prints the full
     * stack of any failure, so the closing site is named.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ConstantLane.class)
    void broadcastDynamicShapeConstantsStayOpen(ConstantLane which) {
        LaneUnderTest lane = which == ConstantLane.TRITON ? LaneUnderTest.TRITON : LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        String target = which == ConstantLane.OPENVINO ? "OpenVINO"
                : Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        List<String> trail = new ArrayList<>();
        INDArray input0 = Nd4j.createFromArray(3L, 1L, 4L);
        INDArray input1 = Nd4j.createFromArray(1L, 5L, 4L);
        try {
            record(trail, "created", input0, input1);
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            INDArray[] oracle = Nd4j.exec(DynamicCustomOp.builder("broadcast_dynamic_shape").addInputs(input0, input1).build());
            record(trail, "eager exec", input0, input1);
            try (SameDiff sd = SameDiff.create()) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                SDVariable a = sd.constant("input0", input0);
                SDVariable b = sd.constant("input1", input1);
                record(trail, "sd.constant", input0, input1);
                List<DataType> outputTypes = Collections.singletonList(oracle[0].dataType());
                DynamicCustomOp op = new DynamicCustomOp("broadcast_dynamic_shape", sd, new SDVariable[]{a, b}) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) { return outputTypes; }
                    @Override
                    public int getNumOutputs() { return 1; }
                };
                String[] names = {op.outputVariables()[0].name()};
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                sd.output(feeds, names);
                record(trail, "first sd.output", input0, input1);
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(target), "no " + target + " runtime in this artifact");
                handle.setBackendPriority(target);
                record(trail, "setBackendPriority", input0, input1);
                List<String> refusals = pinEverySegment(handle, target, trail, input0, input1);
                int[] call = {0};
                Supplier<Map<String, INDArray>> laneCall = () -> {
                    record(trail, "before lane call " + (++call[0]), input0, input1);
                    Map<String, INDArray> out = sd.output(feeds, names);
                    record(trail, "after lane call " + call[0], input0, input1);
                    return out;
                };
                if (refusals.isEmpty()) {
                    DspPlanCompilation.executeUntilLaneExecuted(handle, laneCall, "broadcast_dynamic_shape/" + which);
                } else {
                    // The lane refused a slot range, so there is no lane execution to settle on: the plan runs on
                    // the refused range's own path, twice (the second a replay), and the constants must stay open.
                    laneCall.get();
                    laneCall.get();
                }
            } catch (RuntimeException | AssertionError failure) {
                trail.add("FAILED: " + failure);
                failure.printStackTrace(System.out);
                throw failure;
            } finally {
                Arrays.stream(oracle).forEach(INDArray::close);
            }
            record(trail, "sd.close", input0, input1);
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            System.out.println("DspCallerFeedOwnershipTest constants " + which + " trail=" + trail);
        }
    }
}
