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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Describe parity of the JIT lanes for shape-control operands (ADR-0141: admission == build).
 *
 * <p>{@code batch_to_space}, {@code batch_to_space_nd}, {@code space_to_batch} and
 * {@code space_to_batch_nd} read their crop / padding operands (and, for the {@code _nd} rows, their
 * block_shape operand) as VALUES: the KernelSpec describer ({@code describeBlockRearrange}) bakes them
 * into the program and declines a slot whose operand values it cannot see ("... must be a
 * describe-time-known tensor"). All of those operands are declared shape-value inputs of their op, so
 * the plan records their values at execute entry ({@code NativeDynamicShapePlan::recordExternalInputs}:
 * a keyed external is a constant source or an external shape control, read only while its host copy is
 * current) and hands them to central admission and to the lane compile through the segment's
 * {@code GraphBackendRequest}. A compile that describes the slot from the live arrays instead of from
 * those records sees an operand whose host copy is no longer current once the plan has frozen, and
 * declines a slot central admission had admitted: NVRTC and PTX threw "admitted compilation failed",
 * Triton silently demoted the slot to native.
 *
 * <p>Each case builds {@code out = op(in0 * 1.0, control...)} -- the identity pad is a second member of
 * the lane's segment, the same graph shape every catalog cell uses -- and runs it twice: once as the
 * native reference (DSP and platform helpers off), once through DSP pinned to one JIT lane
 * ({@link LaneUnderTest#NVRTC}, {@link LaneUnderTest#PTX}, {@link LaneUnderTest#TRITON}) for
 * {@link #INVOCATIONS} calls, which takes the plan through warm-up, compile and freeze. Every call must
 * return an output bit-identical to the reference. Once the plan has run, the op must have been compiled
 * by the lane: a {@code "wasCompiled":true} audit entry and a delivery receipt on each of the
 * {@link #REQUESTED_EMITTED_INVOCATIONS} requested calls
 * ({@link LaneUnderTest#assertEmittedInLane}), no {@code "wasCompiled":false} entry for the op in any
 * segment audit, no segment failure the lane's backend recorded, and no "describe-time-known" decline
 * in the diagnostics.
 *
 * <p>Design choices, each of which keeps the case able to fail for the defect above and for no other
 * reason:
 * <ul>
 *   <li>The payload is FLOAT. Triton leaves a slot native when every operand and result of it is a
 *       small integral control tensor ({@code tritonDemoteShapeControlRuns}), which would turn an
 *       integer payload into a legitimate native slot and hide the compile this test must see.</li>
 *   <li>The control values are asymmetric and non-zero wherever the geometry allows it: an operand read
 *       as zeros (a stale host copy) bakes a different program, whose output differs from the reference.
 *       Two geometries use all-zero controls on purpose; they hold the lane to the compile, not to the
 *       value read.</li>
 *   <li>The control operands reach the plan as placeholders (INT32 and INT64) and as a graph constant
 *       ({@link ControlForm}).</li>
 *   <li>A lane is held to the op only where the live registry verdict
 *       ({@link LaneUnderTest#coverageVerdict}) admits the row at FLOAT; elsewhere the case skips and
 *       names the verdict (ADR-0141 round rules). {@link #cudaJitLanesTakeTheBlockRearrangeRows} fails
 *       when NVRTC or PTX is loaded and does not take a row, so a CUDA run cannot skip every case.</li>
 * </ul>
 */
@Tag("dsp")
class JitShapeControlDescribeParityTest {

    /** The lanes whose compile re-describes a segment's slots from the plan's request. */
    private static final LaneUnderTest[] JIT_LANES = {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON};

    /** The CUDA JIT family: loaded on every CUDA build, and the lanes the defect was reported on. */
    private static final LaneUnderTest[] CUDA_JIT_LANES = {LaneUnderTest.NVRTC, LaneUnderTest.PTX};

    private static final String[] ROWS = {"batch_to_space", "batch_to_space_nd", "space_to_batch", "space_to_batch_nd"};

    private static final DataType PAYLOAD = DataType.FLOAT;

    /** Calls before the first one the lane is required to have emitted (warm-up, compile, freeze). */
    private static final int SETUP_INVOCATIONS = 4;

    /** Calls, after the setup calls, on each of which the lane must have run the op. */
    private static final int REQUESTED_EMITTED_INVOCATIONS = 4;

    private static final int INVOCATIONS = SETUP_INVOCATIONS + REQUESTED_EMITTED_INVOCATIONS;

    /** The decline text of a describe that sees no values for a keyed operand (RowDispatchSelect.cpp). */
    private static final String UNKNOWN_CONTROL_VALUES = "describe-time-known";

    /** How the crop / padding (and block_shape) operands reach the plan. */
    enum ControlForm {
        /** A graph placeholder fed on every call, INT32. */
        PLACEHOLDER_INT32(DataType.INT32, false),
        /** A graph placeholder fed on every call, INT64. */
        PLACEHOLDER_INT64(DataType.INT64, false),
        /** A graph constant, INT32. */
        CONSTANT_INT32(DataType.INT32, true);

        final DataType dtype;
        final boolean constant;

        ControlForm(DataType dtype, boolean constant) {
            this.dtype = dtype;
            this.constant = constant;
        }
    }

    /** One call geometry of one block-rearrange row. */
    private static final class Geometry {
        final String row;
        final String name;
        final long[] dataShape;
        /** The block_size iArg of the two-input rows; 0 for the {@code _nd} rows. */
        final int blockSize;
        /** The block_shape operand of the {@code _nd} rows; null for the two-input rows. */
        final long[] blockShape;
        /** The crop ({@code batch_to_space*}) or padding ({@code space_to_batch*}) operand, [spatial dims][2]. */
        final long[][] edges;
        final long[] outShape;
        final ControlForm[] forms;

        private Geometry(String row, String name, long[] dataShape, int blockSize, long[] blockShape,
                         long[][] edges, long[] outShape, ControlForm[] forms) {
            this.row = row;
            this.name = name;
            this.dataShape = dataShape;
            this.blockSize = blockSize;
            this.blockShape = blockShape;
            this.edges = edges;
            this.outShape = outShape;
            this.forms = forms;
        }

        /** {@code batch_to_space} / {@code space_to_batch}: inputs (data, edges), iArg block_size. */
        static Geometry twoOperand(String row, String name, long[] dataShape, int blockSize, long[][] edges,
                                   long[] outShape, ControlForm... forms) {
            return new Geometry(row, name, dataShape, blockSize, null, edges, outShape, forms);
        }

        /** {@code batch_to_space_nd} / {@code space_to_batch_nd}: inputs (data, block_shape, edges). */
        static Geometry threeOperand(String row, String name, long[] dataShape, long[] blockShape,
                                     long[][] edges, long[] outShape, ControlForm... forms) {
            return new Geometry(row, name, dataShape, 0, blockShape, edges, outShape, forms);
        }

        boolean hasBlockShapeOperand() {
            return blockShape != null;
        }
    }

    private static final ControlForm[] EVERY_FORM = ControlForm.values();
    private static final ControlForm[] PLACEHOLDER_INT32_ONLY = {ControlForm.PLACEHOLDER_INT32};

    /**
     * Every geometry is valid for its native op (block sizes divide the batch / padded extents, the
     * output shape is the one the op's shape function reports) and is run through every form it lists.
     */
    private static final List<Geometry> GEOMETRIES = Arrays.asList(
            // batch_to_space: [bS*block*block, H, W, C] -> [bS, H*block - crop rows, W*block - crop cols, C]
            Geometry.twoOperand("batch_to_space", "asymmetric-crop", new long[] {4, 2, 3, 2}, 2,
                    new long[][] {{0, 1}, {1, 0}}, new long[] {1, 3, 5, 2}, EVERY_FORM),
            Geometry.twoOperand("batch_to_space", "two-batches-asymmetric-crop", new long[] {8, 2, 2, 3}, 2,
                    new long[][] {{1, 0}, {0, 2}}, new long[] {2, 3, 2, 3}, PLACEHOLDER_INT32_ONLY),
            Geometry.twoOperand("batch_to_space", "zero-crop", new long[] {4, 2, 2, 1}, 2,
                    new long[][] {{0, 0}, {0, 0}}, new long[] {1, 4, 4, 1}, PLACEHOLDER_INT32_ONLY),
            // space_to_batch: [bS, H, W, C] -> [bS*block*block, (H + pad rows)/block, (W + pad cols)/block, C]
            Geometry.twoOperand("space_to_batch", "asymmetric-padding", new long[] {1, 3, 5, 2}, 2,
                    new long[][] {{0, 1}, {1, 0}}, new long[] {4, 2, 3, 2}, EVERY_FORM),
            Geometry.twoOperand("space_to_batch", "two-batches-padded-rows", new long[] {2, 2, 2, 3}, 2,
                    new long[][] {{1, 1}, {0, 0}}, new long[] {8, 2, 1, 3}, PLACEHOLDER_INT32_ONLY),
            Geometry.twoOperand("space_to_batch", "zero-padding", new long[] {1, 4, 4, 1}, 2,
                    new long[][] {{0, 0}, {0, 0}}, new long[] {4, 2, 2, 1}, PLACEHOLDER_INT32_ONLY),
            // batch_to_space_nd: block_shape holds one block per spatial dim
            Geometry.threeOperand("batch_to_space_nd", "two-spatial-asymmetric-crop", new long[] {4, 2, 3, 2},
                    new long[] {2, 2}, new long[][] {{0, 1}, {1, 0}}, new long[] {1, 3, 5, 2}, EVERY_FORM),
            Geometry.threeOperand("batch_to_space_nd", "unequal-blocks", new long[] {6, 2, 2, 2},
                    new long[] {3, 2}, new long[][] {{1, 2}, {0, 1}}, new long[] {1, 3, 3, 2},
                    PLACEHOLDER_INT32_ONLY),
            Geometry.threeOperand("batch_to_space_nd", "one-spatial-dim", new long[] {3, 2, 2},
                    new long[] {3}, new long[][] {{1, 0}}, new long[] {1, 5, 2}, PLACEHOLDER_INT32_ONLY),
            // space_to_batch_nd
            Geometry.threeOperand("space_to_batch_nd", "two-spatial-asymmetric-padding", new long[] {1, 3, 5, 2},
                    new long[] {2, 2}, new long[][] {{0, 1}, {1, 0}}, new long[] {4, 2, 3, 2}, EVERY_FORM),
            Geometry.threeOperand("space_to_batch_nd", "unequal-blocks", new long[] {2, 3, 4, 2},
                    new long[] {2, 3}, new long[][] {{1, 0}, {0, 2}}, new long[] {12, 2, 2, 2},
                    PLACEHOLDER_INT32_ONLY),
            Geometry.threeOperand("space_to_batch_nd", "one-spatial-dim", new long[] {1, 5, 2},
                    new long[] {3}, new long[][] {{1, 0}}, new long[] {3, 2, 2}, PLACEHOLDER_INT32_ONLY));

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : JIT_LANES) {
            for (Geometry geometry : GEOMETRIES) {
                for (ControlForm form : geometry.forms) {
                    Runnable parity = () -> runCase(lane, geometry, form);
                    cases.add(Arguments.of(caseLabel(lane, geometry, form), parity));
                }
            }
        }
        return cases.stream();
    }

    /**
     * The op compiles on the JIT lane in the frozen phase, with its shape-control operands described
     * from the plan's recorded values, and produces the native reference's bits on every call.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    @Tag("fast")
    void shapeControlOperandsCompileOnTheJitLane(String label, Runnable parity) {
        parity.run();
    }

    /**
     * NVRTC and PTX are the lanes that admitted these rows centrally and then failed to compile them,
     * so on a CUDA build their tables must take every row at the payload dtype; otherwise every case
     * above would skip for them and this test would prove nothing.
     */
    @Test
    @Tag("fast")
    void cudaJitLanesTakeTheBlockRearrangeRows() {
        int checkedLanes = 0;
        for (LaneUnderTest lane : CUDA_JIT_LANES) {
            if (!lane.available()) continue;
            checkedLanes++;
            for (String row : ROWS) {
                assertTrue(lane.takes(row, PAYLOAD), lane.name() + " must take " + row + " at " + PAYLOAD
                        + ": COVERAGE verdict " + lane.coverageVerdict(row, PAYLOAD) + " ("
                        + lane.coverageCause(row, PAYLOAD) + ")");
            }
        }
        assumeTrue(checkedLanes > 0, "Requires lane NVRTC or PTX on a CUDA backend; active backend is "
                + DspPlanCompilation.backendName());
    }

    private static String caseLabel(LaneUnderTest lane, Geometry geometry, ControlForm form) {
        return lane.name() + "/" + geometry.row + "/" + geometry.name + "/" + form.name();
    }

    private static void runCase(LaneUnderTest lane, Geometry geometry, ControlForm form) {
        lane.requireRunnable();
        String verdict = lane.coverageVerdict(geometry.row, PAYLOAD);
        assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict), lane.name() + " does not take " + geometry.row
                + " at " + PAYLOAD + ": COVERAGE verdict " + verdict + " (" + lane.coverageCause(geometry.row, PAYLOAD)
                + "), so there is no compiled body to prove");
        String label = caseLabel(lane, geometry, form);
        INDArray payload = payload(geometry.dataShape);
        INDArray[] controls = controls(geometry, form);
        INDArray expected = nativeReference(geometry, form, payload, controls, label);
        runOnLane(lane, geometry, form, payload, controls, expected, label);
    }

    /** The row's op through a SameDiff graph with DSP and platform helpers off. */
    private static INDArray nativeReference(Geometry geometry, ControlForm form, INDArray payload,
                                            INDArray[] controls, String label) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            Map<String, INDArray> feeds = buildGraph(reference, geometry, form, payload, controls);
            INDArray expected = reference.output(feeds, "out").get("out").dup('c');
            assertArrayEquals(geometry.outShape, expected.shape(), label + ": native reference output shape");
            return expected;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * The same graph through DSP pinned to {@code lane}: every call is compared to the reference, and
     * after the last one the plan must be frozen with the op compiled by the lane.
     */
    private static void runOnLane(LaneUnderTest lane, Geometry geometry, ControlForm form, INDArray payload,
                                  INDArray[] controls, INDArray expected, String label) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        DspDiagnostics.Scope diagScope = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = KernelSpecLaneRowParityTest.openDiagnosticsScope(lane);

            Map<String, INDArray> feeds = buildGraph(sd, geometry, form, payload, controls);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            int emittedInvocations = 0;
            for (int call = 0; call < INVOCATIONS; call++) {
                INDArray actual = sd.output(feeds, "out").get("out");
                assertBitExact(label + " call " + call, expected, actual);
                if (call >= SETUP_INVOCATIONS && opEmittedThisInvocation(sd.dsp(), lane, geometry.row)) {
                    emittedInvocations++;
                }
            }

            DspHandle handle = sd.dsp();
            String diagnostics = DspDiagnostics.getJsonReport();
            if (diagnostics == null) diagnostics = "";
            assertTrue(handle.isCompiled(), label + ": the plan never compiled");
            assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(),
                    label + ": the plan never reached the frozen phase");
            lane.assertEmittedInLane(handle, geometry.row, diagnostics, label, emittedInvocations,
                    REQUESTED_EMITTED_INVOCATIONS);
            assertNoNativeAuditEntry(handle, geometry.row, label);
            assertNoLaneDecline(lane, diagnostics, label);
        } finally {
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    /**
     * {@code out = op(in0 * 1.0, control...)} by op name, the way the catalog harness constructs a row
     * whose registered sample it cannot express as a typed op. The control operands are placeholders or
     * constants per {@code form}; the returned map holds the feeds of every placeholder.
     */
    private static Map<String, INDArray> buildGraph(SameDiff sd, Geometry geometry, ControlForm form,
                                                    INDArray payload, INDArray[] controls) {
        Map<String, INDArray> feeds = new HashMap<>();
        SDVariable in0 = sd.placeHolder("in0", PAYLOAD, geometry.dataShape);
        feeds.put("in0", payload);

        List<SDVariable> operands = new ArrayList<>();
        operands.add(in0.mul(1.0));
        for (int i = 0; i < controls.length; i++) {
            String name = "control" + i;
            if (form.constant) {
                operands.add(sd.constant(name, controls[i].dup()));
            } else {
                operands.add(sd.placeHolder(name, controls[i].dataType(), controls[i].shape()));
                feeds.put(name, controls[i]);
            }
        }

        DynamicCustomOp op = new DynamicCustomOp(geometry.row, sd, operands.toArray(new SDVariable[0]), false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(PAYLOAD);
            }

            @Override
            public int getNumOutputs() {
                return 1;
            }
        };
        if (!geometry.hasBlockShapeOperand()) op.addIArgument(geometry.blockSize);
        op.outputVariables()[0].rename("out");
        sd.setOutputs("out");
        return feeds;
    }

    /** The row's control operands in input order after the payload: [block_shape,] crop / padding. */
    private static INDArray[] controls(Geometry geometry, ControlForm form) {
        INDArray edges = edgesOperand(geometry.edges, form.dtype);
        if (!geometry.hasBlockShapeOperand()) return new INDArray[] {edges};
        return new INDArray[] {blockShapeOperand(geometry.blockShape, form.dtype), edges};
    }

    private static INDArray blockShapeOperand(long[] values, DataType dtype) {
        if (dtype == DataType.INT64) return Nd4j.createFromArray(values);
        int[] narrowed = new int[values.length];
        for (int i = 0; i < values.length; i++) narrowed[i] = Math.toIntExact(values[i]);
        return Nd4j.createFromArray(narrowed);
    }

    private static INDArray edgesOperand(long[][] values, DataType dtype) {
        if (dtype == DataType.INT64) return Nd4j.createFromArray(values);
        int[][] narrowed = new int[values.length][];
        for (int row = 0; row < values.length; row++) {
            narrowed[row] = new int[values[row].length];
            for (int col = 0; col < values[row].length; col++) {
                narrowed[row][col] = Math.toIntExact(values[row][col]);
            }
        }
        return Nd4j.createFromArray(narrowed);
    }

    /** 1, 2, 3, ... in C order: every element distinct and exactly representable, so any misplaced or missing one shows. */
    private static INDArray payload(long[] shape) {
        long length = 1;
        for (long dim : shape) length *= dim;
        float[] values = new float[Math.toIntExact(length)];
        for (int i = 0; i < values.length; i++) values[i] = i + 1;
        return Nd4j.createFromArray(values).reshape('c', shape).dup('c');
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": output dtype");
        float[] expectedValues = expected.dup('c').data().asFloat();
        float[] actualValues = actual.dup('c').data().asFloat();
        assertEquals(expectedValues.length, actualValues.length, context + ": element count");
        for (int i = 0; i < expectedValues.length; i++) {
            assertEquals(Float.floatToRawIntBits(expectedValues[i]), Float.floatToRawIntBits(actualValues[i]),
                    context + ": element " + i + " expected " + expectedValues[i] + " but was " + actualValues[i]);
        }
    }

    /**
     * Whether the op, compiled into a segment this lane owns, was dispatched by the lane during the
     * call that just returned: the plan's per-invocation delivery receipt, the same proof
     * {@code KernelSpecLaneRowParityTest} holds every emitted row to.
     */
    private static boolean opEmittedThisInvocation(DspHandle handle, LaneUnderTest lane, String opName) {
        if (!handle.isCompiled()) return false;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String json = handle.segmentCompilationAudit(segment);
            if (json == null) continue;
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertTrue(audit.has("invocationGeneration"), "missing delivery receipt: " + audit);
            if (!audit.get("backendExecutedThisInvocation").getAsBoolean()) continue;
            assertEquals(audit.get("invocationGeneration").getAsLong(),
                    audit.get("backendExecutionGeneration").getAsLong(), audit.toString());
            if (!lane.ownsCompiledSegment(audit.get("executedByBackend").getAsString())) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject operation = element.getAsJsonObject();
                if (opName.equals(operation.get("opName").getAsString())
                        && operation.get("wasCompiled").getAsBoolean()
                        && !operation.get("isNativeHandled").getAsBoolean()
                        && operation.get("emittedExecutedThisInvocation").getAsBoolean()) {
                    return true;
                }
            }
        }
        return false;
    }

    /** No segment audit lists the op as run natively ({@code "wasCompiled":false}), whatever the reason. */
    private static void assertNoNativeAuditEntry(DspHandle handle, String opName, String context) {
        Pattern nativeEntry = Pattern.compile("\"opName\":\"" + Pattern.quote(opName) + "\",\"wasCompiled\":false");
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String audit = handle.segmentCompilationAudit(segment);
            if (audit != null && nativeEntry.matcher(audit).find()) {
                fail(context + ": " + opName + " runs native inside the lane's plan (segment " + segment + "): " + audit);
            }
        }
    }

    /**
     * The lane's backend recorded no segment failure for this run and no slot was left native for
     * want of the control values: a segment central admission accepted compiles, or the case fails.
     */
    private static void assertNoLaneDecline(LaneUnderTest lane, String diagnostics, String context) {
        Matcher failure = lane.segmentDeclinedPattern().matcher(diagnostics);
        if (failure.find()) {
            fail(context + ": " + lane.name() + " recorded a segment failure after central admission accepted it: "
                    + failure.group());
        }
        if (diagnostics.contains(UNKNOWN_CONTROL_VALUES)) {
            fail(context + ": the compile declined a shape-control operand as not " + UNKNOWN_CONTROL_VALUES
                    + " although the plan holds its recorded values: " + diagnostics);
        }
    }
}
