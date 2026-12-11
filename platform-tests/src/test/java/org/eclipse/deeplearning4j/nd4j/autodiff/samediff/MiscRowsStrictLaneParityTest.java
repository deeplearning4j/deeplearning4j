/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Strict admission and replay parity: DECLINE is a named case, never a provider filter. */
@Tag("dsp")
class MiscRowsStrictLaneParityTest {
    private static final List<String> ROWS = Arrays.asList("bitcast", "linear_copy", "identity_n", "listdiff",
            "scatter_update", "sequence_mask", "size_at", "broadcast_dynamic_shape", "softmax_bp", "legacy_shuffle");
    private static final LaneUnderTest[] LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.VULKAN,
            LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO, LaneUnderTest.MLX};
    private static final DataType[] TYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE,
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG, DataType.UBYTE, DataType.UINT16,
            DataType.UINT32, DataType.UINT64, DataType.BOOL};
    private static final Pattern PROFILE = Pattern.compile(
            "^COVERAGE_PROFILE (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)(?: ([^\\r\\n]*))?$", Pattern.MULTILINE);

    private static final class Cell {
        final LaneUnderTest lane;
        final String profile, row, verdict, reason, scenario;
        final DataType dtype;
        Cell(LaneUnderTest lane, String profile, String row, DataType dtype, String verdict, String reason,
             String scenario) {
            this.lane = lane; this.profile = profile; this.row = row; this.dtype = dtype;
            this.verdict = verdict; this.reason = reason; this.scenario = scenario;
        }
        public String toString() { return row + "/" + lane + "/" + dtype + "/" + profile + "/" + scenario; }
    }

    private static boolean declared(String row, DataType dtype) {
        if (row.equals("softmax_bp")) return dtype.isFPType();
        if (row.equals("broadcast_dynamic_shape")) return dtype != DataType.BOOL && !dtype.isFPType();
        return !row.equals("listdiff") || dtype != DataType.BOOL;
    }

    static Stream<Cell> cells() {
        // The ROWS' own sweep, which carries their COVERAGE_PROFILE cells on every lane and profile.
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(String.join(",", ROWS));
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);
        List<Cell> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : ROWS) {
                for (DataType dtype : TYPES) {
                    if (!declared(row, dtype)) continue; // outside the row's declared dtype domain, not a decline
                    // The census cell of the fixture's call: keyed rows (bitcast's newType=BYTE,
                    // size_at's default output LONG, softmax_bp's same-dtype output) emit paired
                    // "<DTYPE>><TARGET>" COVERAGE_PROFILE tokens.
                    DataType fixtureOutput = row.equals("bitcast") ? DataType.BYTE
                            : row.equals("size_at") ? DataType.LONG
                            : row.equals("softmax_bp") ? dtype
                            : null;
                    String token = fixtureOutput != null ? LaneUnderTest.coverageKeyToken(dtype, fixtureOutput)
                            : LaneUnderTest.coverageDtypeCode(dtype);
                    Matcher m = PROFILE.matcher(report);
                    boolean found = false;
                    while (m.find()) {
                        if (!lane.coverageEngineName.equals(m.group(1)) || !row.equals(m.group(3)) ||
                                !token.equals(m.group(4))) continue;
                        found = true;
                        // identity_n's pairs are independent CAST pairs: a smaller pair shares the
                        // stage of a larger one (its row clamps), and each pair binds its own dtype.
                        List<String> scenarios = row.equals("legacy_shuffle")
                                ? Arrays.asList("cycle", "tad_f_order", "one_payload", "empty_moves", "multiple_pairs")
                                : row.equals("identity_n")
                                ? Arrays.asList("native_sample", "heterogeneous_shapes", "mixed_dtypes")
                                : Collections.singletonList("native_sample");
                        for (String scenario : scenarios)
                            cells.add(new Cell(lane, m.group(2), row, dtype, m.group(5),
                                    m.group(6) == null ? "" : m.group(6), scenario));
                    }
                    if (!found) cells.add(new Cell(lane, "unregistered", row, dtype, "MISSING", "", "native_sample"));
                }
            }
        }
        return cells.stream();
    }

    private static INDArray values(DataType dtype, long[] shape, double... values) {
        return orderedValues(dtype, shape, 'c', values);
    }

    private static INDArray orderedValues(DataType dtype, long[] shape, char order, double... values) {
        try (INDArray source = Nd4j.createFromArray(values)) {
            INDArray converted = source.castTo(dtype);
            try { return converted.reshape(shape).dup(order); }
            finally { if (converted != source) converted.close(); }
        }
    }

    private static final class Fixture implements AutoCloseable {
        final List<INDArray> inputs = new ArrayList<>();
        final List<long[]> shapes = new ArrayList<>();
        final List<Boolean> constants = new ArrayList<>();
        long[] iargs = new long[0];
        DataType[] dargs = new DataType[0];
        boolean samePayload;
        void add(INDArray array, long[] shape, boolean constant) {
            inputs.add(array); shapes.add(shape); constants.add(constant);
        }
        INDArray[] arrays() { return inputs.toArray(new INDArray[0]); }
        public void close() {
            // By identity, like strictLaneParity's oracle cleanup. Stream.distinct() compares by value
            // (INDArray.equals) and the stream is lazy: the first input was closed before the next was
            // deduplicated against it, so two equal-valued inputs (BOOL native_sample: both all true)
            // made equals() throw on the already-closed one. A shared payload (legacy_shuffle
            // one_payload) is still closed exactly once.
            Set<INDArray> owned = Collections.newSetFromMap(new IdentityHashMap<>());
            owned.addAll(inputs);
            owned.forEach(INDArray::close);
        }
    }

    private static Fixture fixture(Cell c) {
        Fixture f = new Fixture();
        long[] vector = {4}, matrix = {2, 4};
        switch (c.row) {
            case "broadcast_dynamic_shape":
                f.add(values(c.dtype, new long[]{3}, 3, 1, 4), new long[]{3}, true);
                f.add(values(c.dtype, new long[]{3}, 1, 5, 4), new long[]{3}, true);
                break;
            case "sequence_mask":
                f.add(values(DataType.INT, vector, 0, 1, 3, 5), vector, false);
                f.iargs = new long[]{4}; f.dargs = new DataType[]{c.dtype};
                break;
            case "listdiff":
                f.add(values(c.dtype, vector, 1, 2, 1, 3), vector, false);
                f.add(values(c.dtype, new long[]{2}, 2, 4), new long[]{2}, false);
                break;
            case "legacy_shuffle": {
                if (c.scenario.equals("multiple_pairs")) {
                    f.add(values(c.dtype, vector, 1, 2, 3, 4), vector, false);
                    f.add(orderedValues(DataType.FLOAT, matrix, 'f', 1, 2, 3, 4, 5, 6, 7, 8), matrix, false);
                    f.add(values(c.dtype, vector, 5, 6, 7, 8), vector, false);
                    f.add(orderedValues(DataType.FLOAT, matrix, 'f', 9, 10, 11, 12, 13, 14, 15, 16), matrix, false);
                    f.add(Nd4j.createFromArray(0, 1, 4, 1, 4, 0), new long[]{6}, true);
                    f.add(Nd4j.createFromArray(0, 2, 2, 0), new long[]{4}, true);
                    f.iargs = new long[]{2, 1, 0, 1, 1};
                    break;
                }
                boolean tad = c.scenario.equals("tad_f_order");
                long[] shape = tad ? matrix : vector;
                double[] xValues = c.dtype.isFPType()
                        ? new double[]{-0.0, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}
                        : new double[]{1, 2, 3, 4};
                INDArray x = tad ? orderedValues(c.dtype, shape, 'f', 1, 2, 3, 4, 5, 6, 7, 8)
                        : values(c.dtype, shape, xValues);
                f.samePayload = c.scenario.equals("one_payload");
                INDArray z = f.samePayload ? x : tad ? orderedValues(c.dtype, shape, 'f', 9, 10, 11, 12, 13, 14, 15, 16)
                        : values(c.dtype, shape, 5, 6, 7, 8);
                f.add(x, shape, false); f.add(z, shape, false);
                int[] moves = c.scenario.equals("empty_moves") ? new int[0] : f.samePayload
                        ? new int[]{0, 1, 2, 1, 2, 0} : tad ? new int[]{0, 2, 2, 0} : new int[]{0, 1, 4, 1, 4, 0};
                f.add(Nd4j.createFromArray(moves), new long[]{moves.length}, true);
                f.iargs = new long[]{1, 1, tad ? 1 : 0};
                break;
            }
            case "identity_n":
                f.add(values(c.dtype, matrix, 1, 2, 3, 4, 5, 6, 7, 8), matrix, false);
                if (c.scenario.equals("heterogeneous_shapes")) {
                    // A three-element pair beside an eight-element one: one stage, the smaller clamped.
                    f.add(values(c.dtype, new long[]{3}, 8, 7, 6), new long[]{3}, false);
                } else if (c.scenario.equals("mixed_dtypes")) {
                    // A second pair of another dtype: each pair keeps its own storage exactly.
                    DataType other = c.dtype == DataType.FLOAT ? DataType.HALF : DataType.FLOAT;
                    f.add(values(other, new long[]{2, 2, 2}, 8, 7, 6, 5, 4, 3, 2, 1), new long[]{2, 2, 2}, false);
                } else {
                    f.add(values(c.dtype, matrix, 8, 7, 6, 5, 4, 3, 2, 1), matrix, false);
                }
                break;
            case "softmax_bp":
                f.add(values(c.dtype, matrix, 0, 1, 2, 3, 4, 5, 6, 7), matrix, false);
                f.add(values(c.dtype, matrix, 1, -2, 3, -4, 5, -6, 7, -8), matrix, false);
                f.add(values(c.dtype, matrix, .125, .25, .125, .5, .25, .25, .25, .25), matrix, false);
                f.iargs = new long[]{1};
                break;
            default:
                f.add(values(c.dtype, matrix, 1, 2, 3, 4, 5, 6, 7, 8), matrix, false);
                if (c.row.equals("scatter_update"))
                    f.add(values(c.dtype, matrix, 8, 7, 6, 5, 4, 3, 2, 1), matrix, false);
                if (c.row.equals("linear_copy")) f.add(values(DataType.INT, new long[]{2}, 4, 2), new long[]{2}, true);
                if (c.row.equals("scatter_update")) f.iargs = new long[]{6, 0, 1, 0};
                if (c.row.equals("size_at")) f.iargs = new long[]{-1};
                if (c.row.equals("bitcast")) f.iargs = new long[]{DataType.BYTE.toInt()};
        }
        return f;
    }

    private static void assertOutput(INDArray expected, INDArray actual, Cell c) {
        assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
        assertEquals(expected.rank(), actual.rank(), c + ": rank");
        for (int d = 0; d < expected.rank(); ++d) assertEquals(expected.size(d), actual.size(d), c + ": axis " + d);
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio(), ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int b = 0; b < bytes; ++b) assertEquals(eb.get(b), ab.get(b), c + ": byte " + b);
        }
    }

    private static String backend(LaneUnderTest lane) {
        return Map.of(LaneUnderTest.CPU_MLIR, "MLIR CPU JIT",
                LaneUnderTest.TRITON, Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU",
                LaneUnderTest.ONEDNN_GRAPH, "OneDNN Graph", LaneUnderTest.OPENVINO, "OpenVINO",
                LaneUnderTest.MLX, "MLX Apple Silicon", LaneUnderTest.VULKAN, "Vulkan").get(lane);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cells")
    void strictLaneParity(Cell c) {
        // A call the lane does not take runs the native op (ADR-0168, "Acceptance and coverage").
        // There is nothing to prove for it, and no decline is expected, listed or matched by its
        // reason text; the case is reported as skipped so the count stays visible.
        assumeTrue(!c.verdict.equals("DECLINE") && !c.verdict.equals("SUPPLY"),
                c + ": the lane does not take this call, the native op runs it (" + c.reason + ")");
        if (c.verdict.equals("MISSING")) c.lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", c.verdict, c + ": unreadable census verdict: " + c.reason);
        c.lane.requireRunnable();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        // The lane's own compile scope (LaneUnderTest#applyEnvironment): without it Triton keeps
        // DATA_MOVEMENT, CONSTANT_GENERATION and SHAPE_MANIPULATION rows native-ordered and the
        // emitter under test is never reached.
        Runnable restoreLane = c.lane.applyEnvironment();
        // Frozen-constant folding seals value-independent shape outputs (size_at) after warmup, so
        // their segment is never dispatched and no lane kernel runs. Lane-row parity turns it off for
        // each admitted case (ADR-0141, "Frozen-constant folding is a plan option"); set before the
        // case builds its graph, restored afterwards.
        boolean frozenConstantFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        try (Fixture f = fixture(c); SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            DynamicCustomOp eager = DynamicCustomOp.builder(c.row).addInputs(f.arrays()).build();
            eager.addIArgument(f.iargs); eager.addDArgument(f.dargs);
            INDArray[] oracle = Nd4j.exec(eager);
            try {
                List<DataType> outputTypes = new ArrayList<>();
                for (INDArray output : oracle) outputTypes.add(output.dataType());
                SDVariable[] args = new SDVariable[f.inputs.size()];
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                for (int i = 0; i < args.length; ++i) {
                    if (i == 1 && f.samePayload) { args[i] = args[0]; continue; }
                    String name = "input" + i;
                    args[i] = f.constants.get(i) ? sd.constant(name, f.inputs.get(i))
                            : sd.placeHolder(name, f.inputs.get(i).dataType(), f.shapes.get(i));
                    if (!f.constants.get(i)) feeds.put(name, f.inputs.get(i));
                }
                DynamicCustomOp op = new DynamicCustomOp(c.row, sd, args) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) { return outputTypes; }
                    @Override
                    public int getNumOutputs() { return outputTypes.size(); }
                };
                op.addIArgument(f.iargs); op.addDArgument(f.dargs);
                SDVariable[] outputs = op.outputVariables();
                String[] names = new String[outputs.length];
                for (int i = 0; i < outputs.length; ++i) names[i] = outputs[i].name();
                DspDiagnostics.clear();
                sd.output(feeds, names);
                DspHandle handle = sd.dsp();
                String target = backend(c.lane);
                assertNotNull(target, c + ": selected lane must have an explicit backend binding");
                if (c.lane != LaneUnderTest.VULKAN) {
                    assumeTrue(handle.availableBackends().contains(target),
                            c + ": typed admission checked; this artifact has no installed execution runtime for " + target);
                    handle.setBackendPriority(target);
                    for (int segment = 0; segment < handle.numSegments(); ++segment) {
                        String refusal = null;
                        try {
                            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, target);
                        } catch (IllegalStateException declined) {
                            refusal = declined.getMessage();
                        }
                        // The census cell admits the row at this dtype on its own sample; this
                        // scenario's operands are a different call. A lane that does not take it
                        // leaves it to the native op, which is not a failure.
                        assumeTrue(refusal == null,
                                c + ": the lane does not take this call, the native op runs it (" + refusal + ")");
                        handle.invalidateSegmentCache(segment);
                    }
                }
                Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, names), c.toString());
                DspPlanAssertions.assertAllSegmentsCompiledWith(sd, target, c.toString());
                assertEquals(oracle.length, outputs.length, c + ": all outputs must be requested");
                for (int i = 0; i < oracle.length; ++i) {
                    assertNotNull(actual.get(names[i]), c + ": missing output " + i);
                    assertOutput(oracle[i], actual.get(names[i]), c);
                }
                c.lane.assertEmittedInLane(handle, c.row, DspDiagnostics.getJsonReport(), c.toString());
                assertTrue(handle.numSegments() > 0, c + ": a real compiled segment is required");
                assertFalse(handle.segmentCompilationAudit(0).isEmpty(), c + ": compiled execution audit required");
            } finally {
                // By identity: Stream.distinct() compares by value, and INDArray.equals throws
                // once the first of two outputs is closed.
                Set<INDArray> owned = Collections.newSetFromMap(new IdentityHashMap<>());
                owned.addAll(Arrays.asList(oracle));
                owned.forEach(INDArray::close);
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().setDspFrozenConstantFolding(frozenConstantFolding);
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    // INDEPENDENT_COPY (RowDispatch.h, IndependentCopyStageHooks.h) has no selector yet, so it
    // cannot run through strictLaneParity's execution path above -- there is no native op name
    // to build a DynamicCustomOp fixture from. This is the structural half of its contract: the
    // row kind is declared, its hook header is wired into the registry, and the catalog
    // genuinely selects nothing for it yet.
    private static Path repoRoot() {
        Path candidate = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (candidate != null) {
            if (Files.isRegularFile(candidate.resolve("libnd4j/include/graph/kernelspec/RowDispatch.h"))) return candidate;
            candidate = candidate.getParent();
        }
        throw new IllegalStateException("INDEPENDENT_COPY row-kind checks require the repository checkout");
    }

    private static String kernelspecSource(String relative) throws IOException {
        return new String(Files.readAllBytes(repoRoot().resolve(relative)), StandardCharsets.UTF_8);
    }

    @Test
    void independentCopyRowKindIsDeclaredAndWiredButNotYetSelected() throws IOException {
        String rowDispatch = kernelspecSource("libnd4j/include/graph/kernelspec/RowDispatch.h");
        assertTrue(rowDispatch.contains("INDEPENDENT_COPY,"), "RowProgramKind must declare INDEPENDENT_COPY");
        String familyHooks = kernelspecSource("libnd4j/include/graph/kernelspec/FamilyStageHooks.h");
        assertTrue(familyHooks.contains("#include <graph/kernelspec/IndependentCopyStageHooks.h>"),
                "FamilyStageHooks.h must include IndependentCopyStageHooks.h");
        String selector = kernelspecSource("libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp");
        assertFalse(selector.contains("RowProgramKind::INDEPENDENT_COPY"),
                "no catalog row selects INDEPENDENT_COPY yet -- remove this guard once a selector lands");
    }
}
