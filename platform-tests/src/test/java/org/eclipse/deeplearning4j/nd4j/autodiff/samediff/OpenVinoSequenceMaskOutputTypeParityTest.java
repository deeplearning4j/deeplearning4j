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
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * sequence_mask writes 0/1 into its output-dtype argument's storage: the comparison runs in the
 * lengths' integer type and the result is only converted into the output storage, so a lane that
 * holds the output type exactly (OpenVINO holds DOUBLE storage, computing f64 as f32 only in
 * arithmetic) compiles the row at every output type it holds. Covers the call the registered
 * coverage sample makes (frozen-constant lengths, width inferred) and a runtime call (placeholder
 * lengths, explicit maxlen), and states what the lane compiled (segmentCompilationAudit) in each.
 *
 * <p>OpenVINO is a delegation lane (ADR-0184): it takes the segment or refuses it whole at the pin, so each
 * call has one of two stated outcomes. A call the lane takes is compiled and executed by it and equals native.
 * A call it refuses is refused with the central admission's reason (never on profitability), runs where it is
 * admitted, equals native, and is owned by no OpenVINO segment. For the registered coverage sample the census
 * cell decides which of the two it must be.
 */
@Tag("dsp")
class OpenVinoSequenceMaskOutputTypeParityTest {

    /** The central dispatcher's refusal of a pinned segment its lane does not admit (never a profitability refusal). */
    private static final String PIN_REFUSAL = "does not admit the segment's slot range";
    /** Runs of a declined call: enough for the plan to compile and freeze, so a segment's owner is settled. */
    private static final int DECLINED_RUNS = 4;

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType output : Arrays.asList(DataType.DOUBLE, DataType.FLOAT, DataType.INT, DataType.BOOL))
            for (boolean constantLengths : new boolean[]{true, false})
                cases.add(Arguments.of(output, constantLengths));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/constantLengths={1}")
    @MethodSource("cases")
    void sequenceMaskCompilesAtHeldOutputType(DataType output, boolean constantLengths) {
        LaneUnderTest lane = LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        String target = "OpenVINO";
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        INDArray lengths = constantLengths ? Nd4j.createFromArray(1, 2, 3, 4) : Nd4j.createFromArray(0, 1, 3, 5);
        long[] iargs = constantLengths ? new long[0] : new long[]{4};
        INDArray[] oracle = null;
        List<String> audits = new ArrayList<>();
        String context = "sequence_mask/" + output + "/constantLengths=" + constantLengths;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            DynamicCustomOp eager = DynamicCustomOp.builder("sequence_mask").addInputs(lengths).build();
            eager.addIArgument(iargs);
            eager.addDArgument(output);
            oracle = Nd4j.exec(eager);
            try (SameDiff sd = SameDiff.create()) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                SDVariable arg;
                if (constantLengths) {
                    // SameDiff owns a constant's array and closes it with the graph.
                    arg = sd.constant("lengths", lengths.dup());
                } else {
                    arg = sd.placeHolder("lengths", lengths.dataType(), lengths.shape());
                    feeds.put("lengths", lengths);
                }
                List<DataType> outputTypes = Collections.singletonList(output);
                DynamicCustomOp op = new DynamicCustomOp("sequence_mask", sd, new SDVariable[]{arg}) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) { return outputTypes; }
                    @Override
                    public int getNumOutputs() { return 1; }
                };
                op.addIArgument(iargs);
                op.addDArgument(output);
                String[] names = {op.outputVariables()[0].name()};
                sd.output(feeds, names);
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(target), "no " + target + " runtime in this artifact");
                handle.setBackendPriority(target);
                String refusal = null;
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, target);
                        handle.invalidateSegmentCache(segment);
                    } catch (IllegalStateException declined) {
                        refusal = declined.getMessage();
                    }
                }
                if (constantLengths) {
                    // The registered coverage sample makes this call, so the census cell and the pin ask the same
                    // central admission and must agree (ADR-0141).
                    KernelSpecContract.CoverageCell cell =
                            KernelSpecContract.coverage("sequence_mask", lane.coverageEngineName, output);
                    if (cell != null)
                        assertEquals("CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict()), refusal == null,
                                context + ": the coverage census says " + cell.getVerdict() + " but the pin was "
                                        + (refusal == null ? "accepted" : "refused (" + refusal + ")"));
                }
                if (refusal != null) {
                    // A delegation lane (ADR-0184) takes the segment or refuses it whole, for the central admission's
                    // own reason and never on profitability; the call then runs where it is admitted and returns
                    // native's output, owned by no OpenVINO segment.
                    assertTrue(refusal.contains(PIN_REFUSAL), context + ": the pin was refused for a reason other "
                            + "than admission: " + refusal);
                    Map<String, INDArray> declinedRun = null;
                    for (int run = 0; run < DECLINED_RUNS; ++run) declinedRun = sd.output(feeds, names);
                    assertEquals(oracle[0], declinedRun.get(names[0]), context + ": declined call differs from native");
                    if (handle.isCompiled())
                        for (int segment = 0; segment < handle.numSegments(); ++segment)
                            assertFalse(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)), context
                                    + ": the lane declined this call yet owns segment " + segment);
                    return;
                }
                Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, names), context);
                for (int segment = 0; segment < handle.numSegments(); ++segment)
                    audits.add(handle.segmentCompilationAudit(segment));
                assertEquals(oracle[0], actual.get(names[0]), context + ": output differs from native");
                assertTrue(audits.stream().anyMatch(a -> a.contains("\"wasCompiled\":true")),
                        context + ": the lane must compile sequence_mask at an output type it holds; audits=" + audits);
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            lengths.close();
            if (oracle != null) Arrays.stream(oracle).forEach(INDArray::close);
            System.out.println("OpenVinoSequenceMaskOutputTypeParityTest " + context + " audits=" + audits);
        }
    }
}
