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
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Pure bit-copy rows on the oneDNN Graph lane at HALF / BFLOAT16: a forward (identity, identity_n,
 * identity_bp, assign, stop_gradient), a layout move (permute, expand_dims), a join or repeat (concat,
 * tile) and a selection (select) do no arithmetic, so every output element must carry exactly the bits
 * the native op writes -- the sign of a zero, denormals, NaN and the infinities included. Each case
 * states which ops the lane compiled (segmentCompilationAudit), so a lossy copy names its op.
 * <p>
 * oneDNN Graph is a delegation lane (ADR-0184): it lists a slot only where the library's own op is exact,
 * supplies no native region and runs no native op in its place. A forward's output is a bound input the lane
 * can only produce through a copy, and where this build measured no bit-exact bf16/f16 copy form the lane
 * declines the slot (OneDnnGraphKernelExprLane's oneDnnCopyLimitVerdict, whose text names the measured limit).
 * Per case exactly one of two outcomes is legal, and the test asserts the one the lane took:
 * <ul>
 *   <li>the lane lists the slot: pinning the segment is admitted, the segment is owned by oneDNN Graph and
 *   compiled with no native-handled op and no native region, and every output bit equals native;</li>
 *   <li>the lane declines the slot: pinning the segment is refused (naming the measured limit when the row is
 *   a forward), and the same graph under AUTO runs outside the lane with every output bit equal to native.</li>
 * </ul>
 * A declined case is never skipped: it passes only through the second outcome's checks.
 */
@Tag("dsp")
class OneDnnGraphNarrowFloatCopyParityTest {

    private static final String TARGET = "OneDNN Graph";
    private static final long[] VECTOR = {8};
    private static final long[] MATRIX = {2, 4};
    /** Calls an AUTO plan is given to compile, replay and reach its steady state. */
    private static final int CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;
    /** Rows whose output is a forwarded input, which the lane can only produce through a copy. */
    private static final Set<String> FORWARDING_ROWS = new HashSet<>(Arrays.asList("identity", "identity_n",
            "identity_bp", "assign", "stop_gradient"));
    /**
     * The wording of the lane's measured copy limit (materializeOutput's step with no measured bit-exact
     * bf16/f16 form), the reason the lane declines a forwarding slot, which the refused pin reports.
     */
    private static final String NARROW_COPY_LIMIT = "has no measured bit-exact";

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("identity", "identity_n", "identity_bp", "assign", "stop_gradient",
                "permute", "expand_dims", "concat", "tile", "select"))
            for (DataType dtype : Arrays.asList(DataType.HALF, DataType.BFLOAT16))
                cases.add(Arguments.of(row, dtype));
        return cases.stream();
    }

    /** -0, the narrow type's smallest positive denormal, its negative, NaN, +/-Inf and ordinary values. */
    private static INDArray specials(DataType dtype, float scale, long[] shape) {
        float denormal = dtype == DataType.HALF ? (float) Math.pow(2, -24) : Float.intBitsToFloat(0x00010000);
        float[] values = {-0.0f, denormal, -denormal, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                1.5f * scale, -2.25f * scale};
        try (INDArray source = Nd4j.createFromArray(values); INDArray shaped = source.reshape(shape)) {
            return shaped.castTo(dtype);
        }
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
                c.inputs.add(specials(dtype, 1f, VECTOR));
                break;
            case "identity_n":
            case "assign":
            case "concat":
            case "identity_bp":
                // identity_bp forwards its second input (gradO); its first (x) is never read.
                c.inputs.add(specials(dtype, 1f, VECTOR));
                c.inputs.add(specials(dtype, 2f, VECTOR));
                break;
            case "permute":
                c.inputs.add(specials(dtype, 1f, MATRIX));
                c.iargs = new long[]{1, 0};
                break;
            case "expand_dims":
                c.inputs.add(specials(dtype, 1f, VECTOR));
                c.iargs = new long[]{0};
                break;
            case "tile":
                c.inputs.add(specials(dtype, 1f, MATRIX));
                c.iargs = new long[]{2, 1};
                break;
            case "select": {
                c.inputs.add(Nd4j.createFromArray(true, false, true, false, true, false, true, false));
                c.inputs.add(specials(dtype, 1f, VECTOR));
                c.inputs.add(specials(dtype, 2f, VECTOR));
                break;
            }
            default:
                throw new IllegalArgumentException(row);
        }
        if (row.equals("concat")) c.iargs = new long[]{0};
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

    /** Every output element of {@code actual} carries the bits of the native op's element, named by index on a miss. */
    private static void assertBitCopy(String context, INDArray[] oracle, Map<String, INDArray> actual, String[] names,
                                      List<String> audits) {
        for (int i = 0; i < oracle.length; ++i) {
            byte[] expected = bits(oracle[i]);
            byte[] got = bits(actual.get(names[i]));
            assertEquals(expected.length, got.length, context + ": output " + i + " byte length");
            StringBuilder diff = new StringBuilder();
            for (int e = 0; e < expected.length / 2; ++e) {
                int want = (expected[2 * e] & 0xff) | (expected[2 * e + 1] & 0xff) << 8;
                int have = (got[2 * e] & 0xff) | (got[2 * e + 1] & 0xff) << 8;
                if (want != have)
                    diff.append(String.format(" [%d] native=0x%04x lane=0x%04x", e, want, have));
            }
            assertTrue(diff.length() == 0, context + ": output " + i + " is not a bit copy of native:" + diff
                    + "; audits=" + audits);
        }
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    void bitCopyRowKeepsNarrowFloatBits(String row, DataType dtype) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        lane.requireRunnable();
        String context = row + "/" + dtype;
        boolean forwarding = FORWARDING_ROWS.contains(row);
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        Call c = call(row, dtype);
        INDArray[] oracle = null;
        List<String> audits = new ArrayList<>();
        List<String> refusals = new ArrayList<>();
        String outcome = "not reached";
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            DynamicCustomOp eager = DynamicCustomOp.builder(row).addInputs(c.inputs.toArray(new INDArray[0])).build();
            eager.addIArgument(c.iargs);
            oracle = Nd4j.exec(eager);
            try (SameDiff sd = SameDiff.create()) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                String[] names = declare(sd, row, c, oracle, feeds);
                sd.output(feeds, names);
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
                handle.setBackendPriority(TARGET);
                assertTrue(handle.numSegments() > 0, context + ": a segment is required");
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, TARGET);
                        handle.invalidateSegmentCache(segment);
                    } catch (IllegalStateException declined) {
                        refusals.add(declined.getMessage());
                    }
                }
                if (refusals.isEmpty()) {
                    outcome = "listed";
                    Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(feeds, names), context);
                    for (int segment = 0; segment < handle.numSegments(); ++segment) {
                        audits.add(handle.segmentCompilationAudit(segment));
                        String backend = handle.segmentCompiledBackend(segment);
                        assertTrue(lane.ownsCompiledSegment(backend), context + ": segment " + segment
                                + " was admitted to the lane but not owned by OneDNN: " + backend + "; audits="
                                + audits);
                    }
                    String audit = String.join("\n", audits);
                    assertTrue(audit.contains("\"wasCompiled\":true"),
                            context + ": the lane listed the slot but compiled no op; audits=" + audits);
                    assertFalse(audit.contains("\"wasCompiled\":false"),
                            context + ": a listed slot was not compiled into the oneDNN graph; audits=" + audits);
                    assertFalse(audit.contains("\"isNativeHandled\":true") || audit.contains("NativeSlotRegion"),
                            context + ": a delegation lane runs no op natively and supplies no native region; audits="
                                    + audits);
                    assertBitCopy(context, oracle, actual, names, audits);
                }
            }
            if (!refusals.isEmpty()) {
                outcome = "declined";
                audits.addAll(refusals);
                for (String refusal : refusals) {
                    assertTrue(refusal != null && refusal.contains("does not admit"),
                            context + ": a pin the lane cannot take must be refused as not admitted: " + refusal);
                    // A forward's only reason to decline is the measured copy limit: its output is a bound
                    // input, and the lane never emits a lossy copy of it.
                    if (forwarding)
                        assertTrue(refusal.contains(NARROW_COPY_LIMIT), context
                                + ": the lane declined a forwarding row for a reason other than the measured copy "
                                + "limit: " + refusal);
                }
                try (SameDiff auto = SameDiff.create()) {
                    auto.setGraphExecutionMode(GraphExecutionMode.AUTO);
                    auto.setDspAutoCompileEnabled(true);
                    auto.setDspNativeAutoCompileEnabled(true);
                    Map<String, INDArray> feeds = new LinkedHashMap<>();
                    String[] names = declare(auto, row, c, oracle, feeds);
                    for (int call = 0; call < CALLS; ++call)
                        assertBitCopy(context + " call " + call, oracle, auto.output(feeds, names), names, audits);
                    DspHandle handle = auto.dsp();
                    for (int segment = 0; segment < handle.numSegments(); ++segment) {
                        String backend = handle.segmentCompiledBackend(segment);
                        assertFalse(lane.ownsCompiledSegment(backend), context + ": the lane declined this slot, so it "
                                + "must not own segment " + segment + ": " + backend);
                    }
                }
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            Set<INDArray> owned = Collections.newSetFromMap(new IdentityHashMap<>());
            owned.addAll(c.inputs);
            if (oracle != null) owned.addAll(Arrays.asList(oracle));
            owned.forEach(INDArray::close);
            System.out.println("OneDnnGraphNarrowFloatCopyParityTest " + context + " outcome=" + outcome
                    + " audits=" + audits);
        }
    }
}
