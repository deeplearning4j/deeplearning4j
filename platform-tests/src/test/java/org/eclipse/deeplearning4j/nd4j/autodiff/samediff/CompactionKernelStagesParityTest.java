/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.TritonCacheManager;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.controlflow.Where;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK;
import org.nd4j.linalg.factory.Nd4j;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Same central staged programs, explicit native-contract answers, no warmup-as-pass.
 *
 * ADR-0144/G1: {@link #centralPrograms} is parameterized over an explicit lane in
 * addition to form/dtype, so parity is checked per lane rather than only against
 * whichever lane the backend happens to pick by default. A lane not present on the
 * running backend/build is skipped ({@code assumeTrue}, never silently treated as a
 * pass).
 *
 * <p>A lane takes the programs its own tables implement. One it declines runs the
 * native op: its values are still held to the native contract below and nothing of
 * the lane is asserted, so the case ends as an aborted assumption carrying the
 * reason the pin reports (ADR-0168 section 8). Measured for OpenVINO on CPU: it has
 * no per-position LOOP stage for in_top_k or the three-input where_np, and the
 * unique, unique_with_counts and listdiff segments are not capturable for it.
 */
class CompactionKernelStagesParityTest {

    /** null = no override (the backend's own default lane choice). */
    private static final String[] LANES = {null, "Triton GPU", "NVRTC", "PTX Template", "Vulkan", "OpenVINO",
            "MLIR CPU JIT"};

    static Stream<Arguments> cases() {
        String[] forms = {"where", "where_np", "where_np_empty", "where_np_full", "replace", "rows",
                "unique", "counts", "nanCounts", "listdiff", "in_top_k", "invalidTargets"};
        List<Arguments> args = new ArrayList<>();
        for (String form : forms)
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16})
                for (String lane : LANES)
                    args.add(Arguments.of(form, type, lane));
        return args.stream();
    }

    private static INDArray values(DataType type, double... raw) {
        try (INDArray source = Nd4j.createFromArray(raw)) {
            INDArray cast = source.castTo(type);
            try { return cast.dup('c'); }
            finally { if (cast != source) cast.close(); }
        }
    }

    /** Whether `lane` can ever be selected on the backend currently running. */
    private static boolean laneApplicable(String lane, String artifact) {
        if (lane == null) return true;
        boolean vulkan = artifact.contains("vulkan");
        boolean cuda = artifact.contains("jcublas");
        switch (lane) {
            case "Vulkan": return vulkan;
            case "Triton GPU": return cuda && TritonCacheManager.isTritonAvailable();
            case "NVRTC": return cuda;
            case "PTX Template": return cuda;
            case "OpenVINO": return !vulkan && !cuda;
            case "MLIR CPU JIT": return !vulkan && !cuda;
            default: return false;
        }
    }

    @ParameterizedTest(name = "form={0} dtype={1} lane={2}")
    @MethodSource("cases")
    void centralPrograms(String form, DataType valueType, String lane) {
        String artifact = Nd4j.getBackend().getClass().getSimpleName().toLowerCase(Locale.ROOT);
        assumeTrue(laneApplicable(lane, artifact),
                "lane " + lane + " is not available on backend " + artifact);

        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        try (SameDiff sd = SameDiff.create()) {
            DynamicCustomOp op;
            double[][] expected;
            if (form.equals("where") || form.startsWith("where_np")) {
                INDArray data;
                if (form.equals("where_np_empty")) {
                    data = Nd4j.createFromArray(false, false, false, false).reshape(2, 2);
                } else if (form.equals("where_np_full")) {
                    data = Nd4j.createFromArray(true, true, true, true).reshape(2, 2);
                } else if (form.equals("where_np")) {
                    data = Nd4j.createFromArray(false, true, true, false).reshape(2, 2);
                } else {
                    data = values(valueType, -0.0, 2.0, 3.0, 0.0).reshape(2, 2);
                }
                feeds.put("x", data);
                SDVariable x = sd.placeHolder("x", data.dataType(), data.shape());
                op = form.equals("where") ? new Where(sd, x) : new WhereNumpy(sd, x);
                if (form.equals("where")) {
                    expected = new double[][]{{0, 1, 1, 0}};
                } else if (form.equals("where_np_empty")) {
                    expected = new double[][]{{}, {}};
                } else if (form.equals("where_np_full")) {
                    expected = new double[][]{{0, 0, 1, 1}, {0, 1, 0, 1}};
                } else {
                    expected = new double[][]{{0, 1}, {1, 0}};
                }
            } else if (form.equals("replace") || form.equals("rows")) {
                boolean rows = form.equals("rows");
                INDArray mask = Nd4j.createFromArray(true, false, true, false);
                if (rows) { mask.close(); mask = Nd4j.createFromArray(true, false); }
                INDArray x = values(valueType, 1.0, 2.0, 3.0, 4.0);
                INDArray y = rows ? values(valueType, 7.0, 8.0, 9.0, 10.0).reshape(2, 2)
                                 : values(valueType, 7.0, 8.0);
                if (rows) x = x.reshape(2, 2);
                feeds.put("c", mask); feeds.put("x", x); feeds.put("y", y);
                op = new WhereNumpy(sd, sd.placeHolder("x", x.dataType(), x.shape()),
                        sd.placeHolder("y", y.dataType(), y.shape()), sd.placeHolder("c", mask.dataType(), mask.shape()));
                expected = rows ? new double[][]{{1, 2, 9, 10}} : new double[][]{{7, 2, 8, 4}};
            } else if (form.equals("unique") || form.equals("counts") || form.equals("nanCounts")) {
                boolean nan = form.equals("nanCounts");
                INDArray data = nan ? values(valueType, 3.0, Double.NaN, 3.0, Double.NaN, 1.0)
                                    : values(valueType, 3.0, 1.0, 3.0, 2.0, 1.0);
                feeds.put("x", data);
                SDVariable x = sd.placeHolder("x", data.dataType(), data.shape());
                op = form.equals("unique") ? new Unique(sd, x) : new UniqueWithCounts(sd, x);
                expected = nan ? new double[][]{{3, Double.NaN, Double.NaN, 1}, {0, 4, 0, 4, 3}, {2, 0, 0, 1}}
                        : form.equals("unique") ? new double[][]{{3, 1, 2}, {0, 1, 0, 2, 1}}
                        : new double[][]{{3, 1, 2}, {0, 1, 0, 2, 1}, {2, 2, 1}};
            } else if (form.equals("listdiff")) {
                INDArray x = values(valueType, 1.0, Double.NaN, 2.0, 1.0);
                INDArray keep = values(valueType, 1.0);
                feeds.put("x", x); feeds.put("keep", keep);
                op = new ListDiff(sd, sd.placeHolder("x", x.dataType(), x.shape()),
                        sd.placeHolder("keep", keep.dataType(), keep.shape()));
                expected = new double[][]{{Double.NaN, 2}, {1, 2}};
            } else {
                INDArray predictions = values(valueType, Double.NaN, 5.0, 5.0, 0.0, 0.0, 0.0).reshape(2, 3);
                INDArray targets = form.equals("invalidTargets") ? Nd4j.createFromArray(-1L, 99L) : Nd4j.createFromArray(1L, 1L);
                feeds.put("p", predictions); feeds.put("t", targets);
                op = new InTopK(sd, sd.placeHolder("p", predictions.dataType(), predictions.shape()),
                        sd.placeHolder("t", DataType.LONG, targets.shape()), 2);
                expected = form.equals("invalidTargets") ? new double[][]{{0, 0}} : new double[][]{{1, 1}};
            }
            SDVariable[] values = op.outputVariables();
            String[] names = new String[values.length];
            for (int i = 0; i < names.length; ++i) {
                names[i] = "out" + i;
                sd.updateVariableNameAndReference(values[i], names[i]);
            }
            sd.setOutputs(names);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(feeds, names);
            String declined = null;
            if (lane != null) {
                DspHandle handle = sd.dsp();
                handle.setBackendPriority(lane);
                assertTrue(handle.availableBackends().contains(lane),
                        "lane " + lane + " was expected to be available: " + handle.availableBackends());
                for (int s = 0; s < handle.numSegments(); ++s) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, lane);
                    } catch (IllegalStateException refusal) {
                        // The lane's own admission declines this program; the segment keeps the
                        // plan's choice and the native op runs.
                        declined = refusal.getMessage();
                        continue;
                    }
                    handle.invalidateSegmentCache(s); // initial selection only
                }
            }
            Map<String, INDArray> actual = null;
            for (int execution = 0; execution < 10; ++execution) actual = sd.output(feeds, names);
            assertEquals(expected.length, names.length, form);
            for (int o = 0; o < names.length; ++o) {
                try (INDArray dense = actual.get(names[o]).dup('c')) {
                    assertArrayEquals(expected[o], dense.toDoubleVector(), form + " output " + o + " lane=" + lane);
                }
            }
            // ADR-0144/G1: where_np's 1-input coordinate form is fixed to INT64 by
            // its own native DECLARE_SHAPE_FN regardless of lane or input dtype --
            // the honoured-dtype half of the WHERE_NP buildCompactionOutputShapeInfo
            // fix. Every output of every form above checked here is a coordinate
            // output (never the 3-input replacement/row-selection forms, which are
            // shape-fixed and carry the input's own dtype instead).
            if (form.startsWith("where_np")) {
                for (int o = 0; o < names.length; ++o) {
                    assertEquals(DataType.INT64, actual.get(names[o]).dataType(),
                            form + " output " + o + " lane=" + lane + ": where_np coordinate outputs must stay INT64");
                }
            }
            if (lane != null) {
                if (declined != null) {
                    // Nothing of the lane ran: the values above are the native op's, and the
                    // plan must still have finished every segment.
                    DspPlanAssertions.assertNoSegmentFailures(sd, form);
                }
                assumeTrue(declined == null, "lane " + lane + " does not take " + form + " at " + valueType
                        + "; the native op ran it and its values were checked: " + declined);
                DspPlanAssertions.assertAllSegmentsCompiledWith(sd, lane, form);
                DspPlanAssertions.assertNoSlotBySlotFallback(sd, form);
                // ADR-0144 admission==build regression guard: a backend admitted
                // into a segment with a data-dependent output extent (where/
                // where_np/unique/counts/nanCounts/listdiff) must actually finish
                // executing it on every call, not merely be the compiled backend
                // of record. getLastExecSegmentsFailed() is independent of DSP
                // diagnostics enablement, so this cannot be a silent no-op.
                DspPlanAssertions.assertNoSegmentFailures(sd, form);
            }
        } finally {
            for (INDArray data : feeds.values()) data.close();
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    static Stream<Arguments> edgeUniqueCases() {
        List<Arguments> args = new ArrayList<>();
        for (boolean catalogOperand : new boolean[]{false, true})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16})
                for (boolean plan : new boolean[]{false, true})
                    args.add(Arguments.of(type, plan, catalogOperand));
        return args.stream();
    }

    /**
     * Native unique keeps the first occurrence under {@code ==}: -0 equals +0, every NaN is
     * its own value (inverse index = the distinct count, ADR-0141), and a subnormal is itself,
     * never flushed to zero. Checked on the eager
     * op (no plan) and through the plan, against Java's {@code ==} over the cast values (the
     * same IEEE equality, exact for every value a narrower float widens to). The input is a
     * short edge vector, or the 4x250 operand the KernelSpec row-parity sweep feeds unique
     * (KernelCatalogConstruction.operand, iteration 0), which carries every edge value once
     * among a thousand elements.
     */
    @ParameterizedTest(name = "dtype={0} plan={1} catalogOperand={2}")
    @MethodSource("edgeUniqueCases")
    void uniqueEdgeValuesFollowNativeEquality(DataType valueType, boolean plan, boolean catalogOperand) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(plan);
        INDArray data = catalogOperand
                ? KernelCatalogConstruction.operand(valueType, KernelCatalogConstruction.ROWS,
                        KernelCatalogConstruction.COLS, 0, 0)
                : values(valueType, 0.0, -0.0, 1e-40, -1e-42, 1e-40, Double.NaN, Double.NaN, 1.0);
        try (SameDiff sd = SameDiff.create(); INDArray flat = data.dup('c').reshape(data.length())) {
            // unique flattens its input in C order
            double[] raw = flat.toDoubleVector();
            List<Double> uniques = new ArrayList<>();
            double[] indices = new double[raw.length];
            for (int i = 0; i < raw.length; ++i) {
                int found = -1;
                for (int j = 0; j < uniques.size() && found < 0; ++j)
                    if (uniques.get(j).doubleValue() == raw[i]) found = j;
                if (found < 0) {
                    found = uniques.size();
                    uniques.add(raw[i]);
                }
                indices[i] = found;
            }
            // ADR-0141's retained native contract: a NaN matches nothing, so its inverse index is
            // the distinct count (one past the last unique), never its own unique's position.
            for (int i = 0; i < raw.length; ++i)
                if (Double.isNaN(raw[i])) indices[i] = uniques.size();
            double[] expectedValues = uniques.stream().mapToDouble(Double::doubleValue).toArray();

            SDVariable x = sd.placeHolder("x", data.dataType(), data.shape());
            SDVariable[] outputs = new Unique(sd, x).outputVariables();
            sd.updateVariableNameAndReference(outputs[0], "values");
            sd.updateVariableNameAndReference(outputs[1], "indices");
            String[] names = {"values", "indices"};
            sd.setOutputs(names);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("x", data);
            String context = "unique " + valueType + " plan=" + plan + " over "
                    + (catalogOperand ? "the row-parity operand (" + raw.length + " elements, " + uniques.size()
                            + " distinct under ==)" : Arrays.toString(raw));
            for (int execution = 0; execution < (plan ? 4 : 1); ++execution) {
                Map<String, INDArray> actual = sd.output(feeds, names);
                try (INDArray v = actual.get("values").dup('c'); INDArray idx = actual.get("indices").dup('c')) {
                    assertArrayEquals(expectedValues, v.toDoubleVector(), context + " values, execution " + execution);
                    assertArrayEquals(indices, idx.toDoubleVector(), context + " indices, execution " + execution);
                }
            }
            if (plan) DspPlanAssertions.assertNoSegmentFailures(sd, context);
        } finally {
            data.close();
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    /**
     * ADR-0144/G1: a data-dependent-extent slot is excluded from CUDA-graph
     * capture/command-buffer-replay candidacy at admission (NativeSlot::
     * isCapturable()), never discovered mid-replay. Under
     * {@link GraphExecutionMode#CUDA_GRAPHS}, the where_np segment must come back
     * as a non-capturable (live) segment on every call, while an independent,
     * ordinary segment in the same plan is still captured -- proving the decline
     * is scoped to the data-dependent op, not a blanket fallback to slot-by-slot.
     */
    @Test
    void dataDependentExtentSegmentDeclinesCaptureAtAdmission() {
        String artifact = Nd4j.getBackend().getClass().getSimpleName().toLowerCase(Locale.ROOT);
        assumeTrue(artifact.contains("jcublas"), "CUDA graph capture requires the CUDA backend");
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable cond = sd.placeHolder("cond", DataType.BOOL, 2, 2);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 3);
            WhereNumpy whereNp = new WhereNumpy(sd, cond);
            SDVariable[] coords = whereNp.outputVariables();
            sd.updateVariableNameAndReference(coords[0], "coord0");
            sd.updateVariableNameAndReference(coords[1], "coord1");
            sd.math().tanh("independent", sd.mmul("mm", x, x));
            String[] names = {"coord0", "coord1", "independent"};
            sd.setOutputs(names);
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> feeds = new LinkedHashMap<>();
            INDArray condData = Nd4j.createFromArray(false, true, true, false).reshape(2, 2);
            INDArray xData = Nd4j.randn(DataType.FLOAT, 3, 3);
            feeds.put("cond", condData);
            feeds.put("x", xData);
            try {
                for (int execution = 0; execution < 5; ++execution) sd.output(feeds, names);

                DspPlanAssertions.assertNoCaptureFailures(sd, "dataDependentExtentSegmentDeclinesCaptureAtAdmission");
                DspPlanAssertions.assertNoPhaseContractViolations(sd, "dataDependentExtentSegmentDeclinesCaptureAtAdmission");
                DspDebugger.PlanReport report = DspDebugger.attach(sd).analyzePlan();
                assertTrue(report.segments.stream().anyMatch(segment -> !segment.capturable),
                        "the where_np segment must be admitted as non-capturable (declined at admission, "
                                + "ADR-0144/RowDispatchTemplates.h admitDispatch): " + report.segments);
                assertTrue(report.segments.stream().anyMatch(segment -> segment.capturable),
                        "the independent matmul/tanh chain must still be captured, proving the decline is "
                                + "scoped to the data-dependent op, not a blanket fallback: " + report.segments);
            } finally {
                for (INDArray data : feeds.values()) data.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }
}
