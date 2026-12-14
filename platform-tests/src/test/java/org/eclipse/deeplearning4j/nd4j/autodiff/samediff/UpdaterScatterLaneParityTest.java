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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.scatter.LegacyScatterUpdate;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GetRowsBp;
import org.nd4j.linalg.api.ops.impl.updaters.AdaBeliefUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaDeltaUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaMaxUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AmsGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NadamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NesterovsUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.RmsPropUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.SgdUpdater;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for the central KernelSpec rows covering the 10 optimizer
 * updaters ({@code sgd_updater}, {@code nesterovs_updater}, {@code ada_grad_updater},
 * {@code rms_prop_updater}, {@code ada_delta_updater}, {@code adam_updater},
 * {@code adabelief_updater}, {@code ada_max_updater}, {@code nadam_updater},
 * {@code ams_grad_updater}) and the 10 scatter ops ({@code scatter_add}, {@code scatter_sub},
 * {@code scatter_mul}, {@code scatter_div}, {@code scatter_max}, {@code scatter_min},
 * {@code scatter_upd}, {@code scatter_update}, {@code scatter_nd_add}, {@code scatter_nd_sub})
 * registered by {@code KernelSpecUpdaterScatterRows.h}.
 *
 * <p>Each (op, lane, dtype) case compares a DSP-disabled ("helpers-off") reference graph
 * against a DSP-enabled graph, bit-exact (raw {@code double} bits via
 * {@link Double#doubleToLongBits}) on every call. The DSP-enabled graph first runs through its
 * lifecycle (warm-up, compile, pointer-stability warm-up, capture) until the targeted lane
 * ({@code DspHandle#segmentCompiledBackend}) is replaying, bounded by
 * {@link DspPlanCompilation#DEFAULT_MAX_LANE_SETTLE_CALLS}; each of the following
 * {@link #LANE_RUNS} calls must then enter and leave that lane replaying.
 *
 * <p>Lanes that do not (yet) admit a row are skipped with a named {@link org.junit.jupiter.api.Assumptions}
 * reason, never silently passed:
 * <ul>
 *   <li>CPU-MLIR (OpenVino): consumes both row categories via
 *       {@code CpuUpdaterProgram.cpp}/
 *       {@code CpuScatterProgram.cpp}: all 10 updaters via the TArgs convention, plus the 5
 *       non-bias-corrected kinds (sgd/nesterovs/ada_grad/rms_prop/ada_delta) via the tensor-
 *       hyperparameter convention natively seen in e.g. {@code adamUpdater.cpp}'s
 *       {@code block.width() > n} branch (all 10 typed updater op classes expose an
 *       {@code SDVariable}-hyperparameter
 *       constructor overload, exercised directly below via {@code tensorHyperparameter*}); and
 *       9 of the 10 scatter rows (scatter_add/sub/mul/div/max/min/upd via the SINGLE_AXIS lane,
 *       scatter_nd_add/sub via the ND lane, both admitting the full indexDepth==0..rank
 *       coordinate sweep and HALF/BFLOAT16 widened-accumulation duplicates). {@code checkIndices}
 *       pre-write rejection is a per-replay host-side fail-closed guard
 *       ({@code checkCpuScatterIndicesOnHost} in {@code CpuScatterProgram.{h,cpp}}, wired into
 *       {@code MlirCpuGraphBackend.cpp}'s {@code executeSegment} immediately before kernel
 *       invocation) and is exercised below via
 *       {@code scatterCheckIndices*}.</li>
 *   <li>Triton x the 10 scatter ops: 9 of 10 are admitted --
 *       {@code TritonIRBuilder_internal.h}'s {@code generalScatterOperandsForSlot} gate, feeding
 *       {@code TritonIRBuilder_sections.cpp}'s generalized {@code emitScatterNdSection} (a degenerate
 *       indexDepth==1 reshape of the existing ND addressing, extended with a full REPLACE/ADD/SUB/
 *       MUL/DIV/MAX/MIN monoid switch), admits scatter_add, scatter_sub, scatter_mul, scatter_div,
 *       scatter_max, scatter_min, scatter_upd, scatter_nd_add and scatter_nd_sub. Only
 *       {@code scatter_update} (the deprecated TAD form, excluded below for an unrelated reason) is
 *       not admitted.</li>
 *   <li>{@code scatter_update} (the deprecated IArg-encoded op, distinct from {@code scatter_upd}):
 *       excluded from the (op, lane, dtype) grid above because its indices/dims are IArgs baked
 *       at graph-construction time (never a runtime placeholder, unlike every op in
 *       {@link #SCATTER_OPS}), so it does not fit that grid's shared {@code build*}/{@code
 *       run*Case} shape. {@code LegacyScatterUpdate.java} gives it a real SameDiff-level API -- see {@code legacyScatterUpdateLaneParity} below
 *       for its own dedicated (lane, updateOp, dtype) matrix, exercising CPU-MLIR
 *       ({@code CpuScatterProgram.cpp}'s {@code emitCpuScatterUpdateProgram}), Triton
 *       ({@code TritonIRBuilder_sections.cpp}'s {@code emitScatterUpdateTadSection}) and Vulkan
 *       ({@code VulkanSegmentRecorder.cpp}'s {@code buildScatterUpdate}) directly.</li>
 *   <li>The 5 non-bias-corrected updaters' tensor-hyperparameter convention
 *       ({@code CpuUpdaterProgram.cpp}'s {@code viaTensors} path). All 10 typed updater op
 *       classes ({@code SgdUpdater},
 *       {@code NesterovsUpdater}, {@code AdaGradUpdater}, {@code RmsPropUpdater},
 *       {@code AdaDeltaUpdater}, {@code AdamUpdater}, {@code AdaBeliefUpdater}, {@code AdaMaxUpdater},
 *       {@code NadamUpdater}, {@code AmsGradUpdater}) expose a constructor overload that passes
 *       lr/momentum/decay/rho/beta1/beta2/epsilon as {@code SDVariable} inputs instead of TArgs,
 *       matching each op's native {@code block.width() > n} branch exactly ({@code iteration}
 *       stays an IArg in both conventions for the 5 bias-corrected kinds). Exercised below via
 *       {@code tensorHyperparameter*}.</li>
 * </ul>
 */
class UpdaterScatterLaneParityTest {

    /**
     * Each lane pins the {@code GraphExecutionMode} it tests explicitly via {@code mode} and
     * {@code sd.setGraphExecutionMode(lane.mode)} rather than relying on AUTO plus a
     * backend-substring check: AUTO's heuristic already resolves to TRITON/VULKAN/CPU_MLIR on
     * their respective backends, but NVRTC_JIT/PTX_JIT are never AUTO's default pick, so proving
     * them requires forcing the mode explicitly, matching
     * {@code CrossMergeLaneParityTest}'s pin/prove pattern.
     */
    private enum Lane {
        TRITON(GraphExecutionMode.TRITON),
        VULKAN(GraphExecutionMode.VULKAN),
        CPU_MLIR(GraphExecutionMode.AUTO),
        NVRTC(GraphExecutionMode.NVRTC_JIT),
        PTX(GraphExecutionMode.PTX_JIT);

        final GraphExecutionMode mode;

        Lane(GraphExecutionMode mode) {
            this.mode = mode;
        }
    }

    private static final int LANE_RUNS = 4;

    private static final List<String> UPDATER_OPS = List.of(
            "sgd_updater", "nesterovs_updater", "ada_grad_updater", "rms_prop_updater", "ada_delta_updater",
            "adam_updater", "adabelief_updater", "ada_max_updater", "nadam_updater", "ams_grad_updater");

    private static final List<String> SCATTER_OPS = List.of(
            "scatter_add", "scatter_sub", "scatter_mul", "scatter_div", "scatter_max", "scatter_min",
            "scatter_upd", "scatter_update", "scatter_nd_add", "scatter_nd_sub");

    private static boolean isTritonAvailable() {
        // Vulkan is a device-only descriptor backend: segments always compile on Vulkan, never Triton.
        if (isVulkanBackend()) {
            return false;
        }
        // Triton is multi-backend (CPU builds run with -Dlibnd4j.triton=ON too); coupling this to
        // Nd4j.backends().isCudaAvailable() wrongly skips every Triton row on CPU-only builds.
        // Nd4j.getNativeOps().isTritonAvailable() is the only correct gate.
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static INDArray ramp(DataType dtype, long[] shape, double start, double step) {
        long len = 1;
        for (long d : shape) len *= d;
        double[] values = new double[(int) len];
        for (int i = 0; i < values.length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    private static void assertBitExact(String context, String label, INDArray expected, INDArray actual) {
        INDArray e = expected.castTo(DataType.DOUBLE).dup();
        INDArray a = actual.castTo(DataType.DOUBLE).dup();
        assertEquals(e.length(), a.length(), context + ": " + label + " length");
        double[] ed = e.data().asDouble();
        double[] ad = a.data().asDouble();
        for (int i = 0; i < ed.length; i++) {
            assertEquals(Double.doubleToLongBits(ed[i]), Double.doubleToLongBits(ad[i]),
                    context + ": " + label + "[" + i + "] expected=" + ed[i] + " actual=" + ad[i]);
        }
    }

    /** True once a segment is compiled by {@code backendSubstring} and replaying (not the warmup pass). */
    private static boolean compiledLaneReplaying(SameDiff sd, String backendSubstring) {
        DspHandle handle = sd.dsp();
        if (!handle.isCompiled()) return false;
        for (int i = 0; i < handle.numSegments(); i++) {
            int mode = DspPlanAssertions.getSegmentReplayMode(sd, i);
            if (mode == DspPlanAssertions.REPLAY_MODE_NONE || mode == DspPlanAssertions.REPLAY_MODE_SLOT_BY_SLOT) {
                continue;
            }
            String backend = handle.segmentCompiledBackend(i);
            if (backend != null && backend.contains(backendSubstring)) return true;
        }
        return false;
    }

    /** Each segment's compiled backend and replay mode, for failure messages. */
    private static String segmentBackends(SameDiff sd) {
        DspHandle handle = sd.dsp();
        if (!handle.isCompiled()) return "[plan not compiled]";
        List<String> segments = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            segments.add(handle.segmentCompiledBackend(i) + " replayMode=" + DspPlanAssertions.getSegmentReplayMode(sd, i));
        }
        return segments.toString();
    }

    private static final String MLIR_CPU = "MLIR CPU JIT";

    /**
     * Pins the CPU-MLIR lane via segment backend override instead of relying on bare AUTO mode
     * to heuristically resolve to it. {@code
     * GraphExecutionMode}'s own javadoc: on both CUDA and non-CUDA builds, AUTO tries Triton
     * FIRST when it is available, before any CPU graph backend (MLX/oneDNN/ACL/NNAPI/
     * ARM_HYBRID/MLIR CPU)/slot-by-slot. So {@code sd.setGraphExecutionMode(GraphExecutionMode.AUTO)}
     * alone does NOT pin the CPU-MLIR lane on a CPU build where Triton happens to be compiled
     * in -- it can silently run Triton instead, passing a {@code compiledLaneReplaying(sd,
     * "MLIR")}-style check for the wrong reason, or not at all.
     *
     * <p>Mirrors {@code CpuMlirConstantGenerationParityTest}'s {@code overrideSegmentsToMlirCpu}/
     * {@code requireSegmentBackend} pattern: warm up once (whatever backend AUTO naturally
     * compiles to), then force every segment onto {@value #MLIR_CPU} and invalidate its cache so
     * the plan's very next compile is forced through that backend specifically. {@link
     * DspPlanCompilation#requireSegmentBackend} itself {@code assumeTrue}-skips (does not fail)
     * when this plan's candidates never include {@value #MLIR_CPU} at all -- a legitimate
     * per-op/per-case admission gap, distinct from the backend-level {@code
     * cpuMlirLaneAvailable()}/environment gate callers already check before reaching here.
     */
    private static void pinCpuMlirLane(SameDiff sd, Map<String, INDArray> inputs, String[] outputs, String context) {
        sd.output(inputs, outputs); // warm-up: compiles the plan so its segments exist to override
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " (warm-up before MLIR CPU JIT override)");
        DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
        for (int i = 0; i < handle.numSegments(); i++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
            handle.invalidateSegmentCache(i);
        }
    }

    // ------------------------------------------------------------------
    // Case matrix
    // ------------------------------------------------------------------

    static Stream<Arguments> laneCases() {
        List<Arguments> out = new ArrayList<>();
        List<String> ops = new ArrayList<>(UPDATER_OPS);
        ops.addAll(SCATTER_OPS);
        for (String op : ops) {
            for (Lane lane : Lane.values()) {
                for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
                    out.add(Arguments.of(op, lane, dtype));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} lane={1} dtype={2}")
    @MethodSource("laneCases")
    void laneParity(String op, Lane lane, DataType dtype) {
        // scatter_nd_add/scatter_nd_sub on CPU-MLIR: admitted
        // (CpuScatterProgram.cpp's ND lane); falls through to the real FLOAT/DOUBLE matrix below,
        // plus the depth/HALF/BFLOAT16/empty-indices coverage added further down this class.
        if (op.equals("scatter_update")) {
            assumeTrue(false, "'scatter_update' does not fit this grid's shared build*/run*Case shape "
                    + "(its indices/dims are IArgs baked at graph-construction time, never a runtime "
                    + "placeholder); see legacyScatterUpdateLaneParity below for its own dedicated "
                    + "(lane, updateOp, dtype) matrix via LegacyScatterUpdate.java.");
            return;
        }
        // 9 of the 10 scatter ops are admitted on Triton
        // (generalScatterOperandsForSlot / the generalized emitScatterNdSection); only
        // scatter_update remains excluded, and that is already handled by the
        // op.equals("scatter_update") guard above for an unrelated reason. No Triton-specific
        // skip remains for the other 9 ops: they fall through to the real lane execution below.
        runOnLane(lane, backendSubstring -> {
            if (UPDATER_OPS.contains(op)) {
                runUpdaterCase(op, dtype, lane.mode, backendSubstring);
            } else {
                runScatterCase(op, dtype, lane.mode, backendSubstring);
            }
        });
    }

    /** Skips unless {@code lane} runs on this build; returns the compiled-backend substring that proves it ran. */
    private static String requireLane(Lane lane) {
        switch (lane) {
            case TRITON:
                assumeTrue(isTritonAvailable(), "Triton JIT is not available on this build/backend");
                return "Triton";
            case VULKAN:
                assumeTrue(isVulkanBackend(), "this run is not using the Vulkan backend/executioner");
                return "Vulkan";
            case NVRTC:
                assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA NVRTC JIT backend");
                return "NVRTC";
            case PTX:
                assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA PTX JIT backend");
                return "PTX";
            default:
                assumeTrue(cpuMlirLaneAvailable(), "CPU-MLIR lane targets the native CPU backend/executioner");
                return "MLIR";
        }
    }

    /**
     * Runs {@code body} with the compiled-backend substring {@link #requireLane} returns for
     * {@code lane}. CPU-MLIR shares a process with the native CPU helper library (oneDNN etc.); the
     * helpers-off requirement that governs the "compare raw bits vs native" half of these tests only
     * applies to the DSP-disabled reference instance, not to the compiled-lane instance -- but
     * disabling platform helpers process-wide for the duration of a CPU-MLIR case keeps both
     * instances on the exact same "no helper substitution" footing as every other CPU-MLIR consumer
     * test in this package (CpuMlirMatmulContractTest, BackpropLossLaneParityTest).
     *
     * <p>Triton's section router ({@code SectionTypeConfig.h}'s {@code shouldStayNativeOrdered})
     * compiles only ELEMENTWISE, IDENTITY and the recurrence sections unless {@code tritonCompileAll}
     * is on; without it a scatter or updater section runs as a plain native capture and never
     * reaches the Triton emitter under test (same environment as {@code LaneUnderTest.TRITON}).
     */
    private static void runOnLane(Lane lane, Consumer<String> body) {
        String backendSubstring = requireLane(lane);
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreTritonEnv = lane == Lane.TRITON ? LaneUnderTest.TRITON.applyEnvironment() : () -> { };
        if (lane == Lane.CPU_MLIR) {
            Nd4j.getEnvironment().allowHelpers(false);
        }
        try {
            body.accept(backendSubstring);
        } finally {
            if (lane == Lane.CPU_MLIR) {
                Nd4j.getEnvironment().allowHelpers(previousHelpers);
            }
            restoreTritonEnv.run();
        }
    }

    // ------------------------------------------------------------------
    // Updater graph construction + execution
    // ------------------------------------------------------------------

    private static final long GR = 4, GC = 5;

    /** Wires one updater op on {@code sd} and returns the output variable names to request. */
    private static String[] buildUpdater(SameDiff sd, String op, DataType dtype) {
        SDVariable g = sd.placeHolder("gradients", dtype, GR, GC);
        switch (op) {
            case "sgd_updater": {
                sd.training.sgdUpdater("update", g, 0.01);
                return new String[]{"update"};
            }
            case "nesterovs_updater": {
                SDVariable state = sd.placeHolder("state", dtype, GR, GC);
                sd.training.nesterovsUpdater(new String[]{"update", "stateOut"}, g, state, 0.01, 0.9);
                return new String[]{"update", "stateOut"};
            }
            case "ada_grad_updater": {
                SDVariable state = sd.placeHolder("state", dtype, GR, GC);
                sd.training.adaGradUpdater(new String[]{"update", "stateOut"}, g, state, 0.01, 1e-6);
                return new String[]{"update", "stateOut"};
            }
            case "rms_prop_updater": {
                SDVariable state = sd.placeHolder("state", dtype, GR, GC);
                sd.training.rmsPropUpdater(new String[]{"update", "stateOut"}, g, state, 0.01, 0.95, 1e-6);
                return new String[]{"update", "stateOut"};
            }
            case "ada_delta_updater": {
                SDVariable stateMsg = sd.placeHolder("stateMsg", dtype, GR, GC);
                SDVariable stateMsdx = sd.placeHolder("stateMsdx", dtype, GR, GC);
                sd.training.adaDeltaUpdater(new String[]{"update", "stateMsgOut", "stateMsdxOut"},
                        g, stateMsg, stateMsdx, 0.95, 1e-6);
                return new String[]{"update", "stateMsgOut", "stateMsdxOut"};
            }
            case "adam_updater": {
                SDVariable stateU = sd.placeHolder("stateU", dtype, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", dtype, GR, GC);
                sd.training.adamUpdater(new String[]{"update", "stateUOut", "stateMOut"},
                        g, stateU, stateM, 0.01, 0.9, 0.999, 1e-8, 3);
                return new String[]{"update", "stateUOut", "stateMOut"};
            }
            case "adabelief_updater": {
                SDVariable stateU = sd.placeHolder("stateU", dtype, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", dtype, GR, GC);
                sd.training.adaBeliefUpdater(new String[]{"update", "stateUOut", "stateMOut"},
                        g, stateU, stateM, 0.01, 0.9, 0.999, 1e-8, 3);
                return new String[]{"update", "stateUOut", "stateMOut"};
            }
            case "ada_max_updater": {
                SDVariable stateU = sd.placeHolder("stateU", dtype, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", dtype, GR, GC);
                sd.training.adaMaxUpdater(new String[]{"update", "stateUOut", "stateMOut"},
                        g, stateU, stateM, 0.01, 0.9, 0.999, 1e-8, 3);
                return new String[]{"update", "stateUOut", "stateMOut"};
            }
            case "nadam_updater": {
                SDVariable stateV = sd.placeHolder("stateV", dtype, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", dtype, GR, GC);
                sd.training.nadamUpdater(new String[]{"update", "stateVOut", "stateMOut"},
                        g, stateV, stateM, 0.01, 0.9, 0.999, 1e-8, 3);
                return new String[]{"update", "stateVOut", "stateMOut"};
            }
            case "ams_grad_updater": {
                SDVariable stateV = sd.placeHolder("stateV", dtype, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", dtype, GR, GC);
                SDVariable stateH = sd.placeHolder("stateH", dtype, GR, GC);
                sd.training.amsGradUpdater(new String[]{"update", "stateVOut", "stateMOut", "stateHOut"},
                        g, stateV, stateM, stateH, 0.01, 0.9, 0.999, 1e-8, 3);
                return new String[]{"update", "stateVOut", "stateMOut", "stateHOut"};
            }
            default:
                throw new IllegalArgumentException("unhandled updater op: " + op);
        }
    }

    private static Map<String, INDArray> updaterInputs(DataType dtype) {
        return Map.of(
                "gradients", ramp(dtype, new long[]{GR, GC}, -0.5, 0.037),
                "state", ramp(dtype, new long[]{GR, GC}, 0.1, 0.011),
                "stateMsg", ramp(dtype, new long[]{GR, GC}, 0.1, 0.011),
                "stateMsdx", ramp(dtype, new long[]{GR, GC}, 0.1, 0.013),
                "stateU", ramp(dtype, new long[]{GR, GC}, 0.1, 0.011),
                "stateM", ramp(dtype, new long[]{GR, GC}, 0.05, 0.007),
                "stateV", ramp(dtype, new long[]{GR, GC}, 0.1, 0.011),
                "stateH", ramp(dtype, new long[]{GR, GC}, 0.1, 0.009));
    }

    /**
     * The shared input maps cover every updater's state; each graph declares only its own op's
     * placeholders, and SameDiff rejects a feed for a variable the graph does not have.
     */
    private static Map<String, INDArray> feedsOf(SameDiff graph, Map<String, INDArray> inputs) {
        Map<String, INDArray> feeds = new HashMap<>();
        inputs.forEach((name, value) -> {
            if (graph.hasVariable(name)) feeds.put(name, value);
        });
        return feeds;
    }

    private static void runUpdaterCase(String op, DataType dtype, GraphExecutionMode mode, String backendSubstring) {
        runLaneCase(sd -> buildUpdater(sd, op, dtype), updaterInputs(dtype), mode, backendSubstring,
                dtype + " " + op + " [" + backendSubstring + "]");
    }

    /**
     * Builds the graph {@code build} wires (returning the outputs to request) on a DSP-disabled
     * reference and on a DSP-enabled instance pinned to {@code mode}, then asserts bit-exact outputs
     * on every one of {@link #LANE_RUNS} calls and that the {@code backendSubstring} lane compiled
     * and replayed them.
     */
    private static void runLaneCase(Function<SameDiff, String[]> build, Map<String, INDArray> inputs,
            GraphExecutionMode mode, String backendSubstring, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            String[] outputs = build.apply(reference);

            build.apply(sd);
            Map<String, INDArray> feeds = feedsOf(reference, inputs);
            sd.setGraphExecutionMode(mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // The eager reference must run with DSP disabled globally: per-instance
            // setDspAutoCompileEnabled(false)/setDspNativeAutoCompileEnabled(false) is banned
            // (AGENTS.md "Disabling DSP during prefill or any execution phase" -- it destroys
            // session/executor state the reference instance does not even use here, and is the
            // wrong tool regardless). Flip the master switch off only for this call, then back on
            // before exercising sd's lane below; the outer finally restores the true original state.
            InferenceSession.setDynamicShapePlanEnabled(false);
            Map<String, INDArray> expected = reference.output(feeds, outputs);
            InferenceSession.setDynamicShapePlanEnabled(true);
            // CPU-MLIR's bare AUTO mode (lane.mode above) is not a pin by itself -- AUTO tries
            // Triton first when available on ANY build (GraphExecutionMode's own javadoc), so a
            // CPU build with Triton compiled in would otherwise silently run Triton here instead
            // of CPU-MLIR. Force the lane via segment backend override; see pinCpuMlirLane.
            if (backendSubstring.equals("MLIR")) {
                pinCpuMlirLane(sd, feeds, outputs, context);
            }

            // The DSP lifecycle spans several calls before steady-state replay; every one of them
            // must still produce the reference output.
            int settleCalls = 0;
            while (!compiledLaneReplaying(sd, backendSubstring)) {
                assertTrue(settleCalls < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                        context + ": the " + backendSubstring + " lane was not replaying after " + settleCalls
                                + " calls; segments: " + segmentBackends(sd));
                Map<String, INDArray> actual = sd.output(feeds, outputs);
                for (String name : outputs) {
                    assertBitExact(context + " settle call " + settleCalls, name, expected.get(name), actual.get(name));
                }
                settleCalls++;
            }
            // Entered replaying and still replaying afterwards: this call's output came from the lane.
            for (int run = 0; run < LANE_RUNS; run++) {
                Map<String, INDArray> actual = sd.output(feeds, outputs);
                assertTrue(DspPlanCompilation.laneExecutedThisCall(true, compiledLaneReplaying(sd, backendSubstring)),
                        context + ": the " + backendSubstring + " lane stopped replaying on run " + run
                                + "; segments: " + segmentBackends(sd));
                for (String name : outputs) {
                    assertBitExact(context + " run " + run, name, expected.get(name), actual.get(name));
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // Scatter graph construction + execution
    // ------------------------------------------------------------------

    private static final long SR = 6, SC = 4, SK = 3;

    private static String[] buildScatter(SameDiff sd, String op, DataType dtype) {
        SDVariable ref = sd.placeHolder("ref", dtype, SR, SC);
        SDVariable updates = sd.placeHolder("updates", dtype, SK, SC);
        boolean nd = op.equals("scatter_nd_add") || op.equals("scatter_nd_sub");
        SDVariable indices = nd
                ? sd.placeHolder("indices", DataType.INT32, SK, 1)
                : sd.placeHolder("indices", DataType.INT32, SK);
        switch (op) {
            case "scatter_add": sd.scatterAdd("out", ref, indices, updates); break;
            case "scatter_sub": sd.scatterSub("out", ref, indices, updates); break;
            case "scatter_mul": sd.scatterMul("out", ref, indices, updates); break;
            case "scatter_div": sd.scatterDiv("out", ref, indices, updates); break;
            case "scatter_max": sd.scatterMax("out", ref, indices, updates); break;
            case "scatter_min": sd.scatterMin("out", ref, indices, updates); break;
            case "scatter_upd": sd.scatterUpdate("out", ref, indices, updates); break;
            case "scatter_nd_add": sd.scatterNdAdd("out", ref, indices, updates); break;
            case "scatter_nd_sub": sd.scatterNdSub("out", ref, indices, updates); break;
            default: throw new IllegalArgumentException("unhandled scatter op: " + op);
        }
        return new String[]{"out"};
    }

    private static Map<String, INDArray> scatterInputs(String op, DataType dtype) {
        boolean nd = op.equals("scatter_nd_add") || op.equals("scatter_nd_sub");
        INDArray indices = nd
                ? Nd4j.createFromArray(new int[]{0, 2, 5}).castTo(DataType.INT32).reshape(SK, 1)
                : Nd4j.createFromArray(new int[]{0, 2, 5}).castTo(DataType.INT32);
        return Map.of(
                "ref", ramp(dtype, new long[]{SR, SC}, 1.0, 0.25),
                "updates", ramp(dtype, new long[]{SK, SC}, 0.3, 0.041),
                "indices", indices);
    }

    private static void runScatterCase(String op, DataType dtype, GraphExecutionMode mode, String backendSubstring) {
        runLaneCase(sd -> buildScatter(sd, op, dtype), scatterInputs(op, dtype), mode, backendSubstring,
                dtype + " " + op + " [" + backendSubstring + "]");
    }

    // ------------------------------------------------------------------
    // ADR-0128 scenario coverage: duplicate indices, negative indices,
    // scalar updates, in-place state. Run against whichever path is active
    // (no specific lane requirement) -- these pin down native semantics the
    // central rows' own .notes() describe, independent of which lane (if any)
    // happens to execute them on this build.
    // ------------------------------------------------------------------

    @Test
    void scatterAddDuplicateIndicesFoldInAscendingOrder() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable ref = sd.placeHolder("ref", DataType.DOUBLE, 4, 2);
            SDVariable indices = sd.placeHolder("indices", DataType.INT32, 3);
            SDVariable updates = sd.placeHolder("updates", DataType.DOUBLE, 3, 2);
            sd.scatterAdd("out", ref, indices, updates);

            INDArray refData = Nd4j.createFromArray(new double[]{10, 10, 20, 20, 30, 30, 40, 40}).reshape(4, 2);
            INDArray indicesData = Nd4j.createFromArray(new int[]{1, 1, 3});
            INDArray updatesData = Nd4j.createFromArray(new double[]{1, 1, 2, 2, 3, 3}).reshape(3, 2);

            INDArray out = sd.output(Map.of("ref", refData, "indices", indicesData, "updates", updatesData), "out")
                    .get("out");
            // ADR-0128 / KernelSpecUpdaterScatterRows.h: "ADD/SUB fold from +0 in AggregateType" --
            // duplicate target row 1 accumulates BOTH contributions (ascending source-row order),
            // row 3 gets its single contribution, rows 0/2 are untouched.
            assertBitExact("scatter_add duplicate indices", "out",
                    Nd4j.createFromArray(new double[]{10, 10, 23, 23, 30, 30, 43, 43}).reshape(4, 2), out);
        }
    }

    @Test
    void scatterUpdDuplicateIndicesLastRowWins() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable ref = sd.placeHolder("ref", DataType.DOUBLE, 3, 2);
            SDVariable indices = sd.placeHolder("indices", DataType.INT32, 2);
            SDVariable updates = sd.placeHolder("updates", DataType.DOUBLE, 2, 2);
            sd.scatterUpdate("out", ref, indices, updates);

            INDArray refData = Nd4j.createFromArray(new double[]{1, 1, 2, 2, 3, 3}).reshape(3, 2);
            INDArray indicesData = Nd4j.createFromArray(new int[]{1, 1});
            INDArray updatesData = Nd4j.createFromArray(new double[]{100, 100, 200, 200}).reshape(2, 2);

            INDArray out = sd.output(Map.of("ref", refData, "indices", indicesData, "updates", updatesData), "out")
                    .get("out");
            // scatter_upd's REPLACE monoid: "last row wins" in ascending source-row order, so row 1
            // ends up holding updates[1] (200, 200), never updates[0].
            assertBitExact("scatter_upd duplicate indices", "out",
                    Nd4j.createFromArray(new double[]{1, 1, 200, 200, 3, 3}).reshape(3, 2), out);
        }
    }

    @Test
    void scatterAddNegativeIndexIsSkippedByDefault() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable ref = sd.placeHolder("ref", DataType.DOUBLE, 3, 2);
            SDVariable indices = sd.placeHolder("indices", DataType.INT32, 2);
            SDVariable updates = sd.placeHolder("updates", DataType.DOUBLE, 2, 2);
            sd.scatterAdd("out", ref, indices, updates);

            INDArray refData = Nd4j.createFromArray(new double[]{1, 1, 2, 2, 3, 3}).reshape(3, 2);
            INDArray indicesData = Nd4j.createFromArray(new int[]{-1, 0});
            INDArray updatesData = Nd4j.createFromArray(new double[]{100, 100, 5, 5}).reshape(2, 2);

            INDArray out = sd.output(Map.of("ref", refData, "indices", indicesData, "updates", updatesData), "out")
                    .get("out");
            // KernelSpecUpdaterScatterRows.h: "negative/out-of-range indices skip unless checkIndices
            // requests pre-write rejection" -- the default (checkIndices=false) call never writes the
            // index-(-1) contribution; row 0 only receives the valid (index 0) contribution.
            assertBitExact("scatter_add negative index", "out",
                    Nd4j.createFromArray(new double[]{6, 6, 2, 2, 3, 3}).reshape(3, 2), out);
        }
    }

    @Test
    void adamUpdaterStateEvolvesAcrossSequentialInPlaceApplications() {
        try (SameDiff sd = SameDiff.create()) {
            String[] outputs = buildUpdater(sd, "adam_updater", DataType.DOUBLE);
            INDArray gradients = ramp(DataType.DOUBLE, new long[]{GR, GC}, -0.5, 0.037);
            INDArray stateU = ramp(DataType.DOUBLE, new long[]{GR, GC}, 0.1, 0.011);
            INDArray stateM = ramp(DataType.DOUBLE, new long[]{GR, GC}, 0.05, 0.007);

            // Step 1: feed the initial state. Step 2: feed step 1's own state outputs back in,
            // exactly the role-matched "output i may exactly alias input i" in-place contract
            // OptimizerUpdaterContract.h documents for a real training loop.
            Map<String, INDArray> step1 = sd.output(
                    Map.of("gradients", gradients, "stateU", stateU, "stateM", stateM), outputs);
            Map<String, INDArray> step2 = sd.output(
                    Map.of("gradients", gradients, "stateU", step1.get("stateUOut"), "stateM", step1.get("stateMOut")),
                    outputs);

            assertEquals(stateU.length(), step1.get("stateUOut").length());
            boolean stateChanged = false;
            double[] s0 = stateU.castTo(DataType.DOUBLE).dup().data().asDouble();
            double[] s1 = step1.get("stateUOut").castTo(DataType.DOUBLE).dup().data().asDouble();
            double[] s2 = step2.get("stateUOut").castTo(DataType.DOUBLE).dup().data().asDouble();
            for (int i = 0; i < s0.length; i++) {
                if (s0[i] != s1[i] && s1[i] != s2[i]) stateChanged = true;
            }
            assertTrue(stateChanged, "adam_updater's stateU must evolve across sequential in-place "
                    + "applications, not stay pinned to its initial value");
        }
    }
    // ------------------------------------------------------------------
    // CPU-MLIR-specific coverage for
    // CpuScatterProgram.cpp/CpuUpdaterProgram.cpp -- HALF/BFLOAT16 scatter_add/sub widened
    // accumulation, the scatter_nd_add/sub coordinate-depth sweep, empty-indices handling, and
    // get_rows_bp (GetRowsBp.java, a typed op class with no SDVariable-level helper method,
    // exercised directly rather than via DynamicCustomOp.builder("get_rows_bp")).
    //
    // The 5 non-bias-corrected updaters'
    // tensor-hyperparameter convention (CpuUpdaterProgram.cpp's viaTensors path) is testable
    // from Java: all 10 typed updater op
    // classes (not just the 5 non-bias-corrected ones; the 5 bias-corrected ones gained the same
    // overload for symmetry and to lock in iteration-stays-an-IArg parity) expose a
    // constructor overload taking lr/momentum/decay/rho/beta1/beta2/epsilon as SDVariable inputs.
    // See tensorHyperparameterConstructorMatchesTArgsCpuMlir below.
    // ------------------------------------------------------------------

    private static final Map<String, Integer> TENSOR_HYPERPARAMETER_ARITY = Map.of(
            "sgd_updater", 1, "nesterovs_updater", 2, "ada_grad_updater", 2, "rms_prop_updater", 2,
            "ada_delta_updater", 3, "adam_updater", 3, "adabelief_updater", 3, "ada_max_updater", 3,
            "nadam_updater", 3, "ams_grad_updater", 4);

    private static String[] tensorOutputNames(String op) {
        int n = TENSOR_HYPERPARAMETER_ARITY.get(op);
        String[] names = new String[n];
        names[0] = "tensorOut";
        for (int i = 1; i < n; i++) names[i] = "tensorOut:" + i;
        return names;
    }

    private static Map<String, INDArray> tensorHyperparameterInputs() {
        return tensorHyperparameterInputs(DataType.DOUBLE, DataType.DOUBLE);
    }

    /** Gradients/state in {@code storage}; every scalar hyperparameter tensor in {@code hyperparameters}. */
    private static Map<String, INDArray> tensorHyperparameterInputs(DataType storage, DataType hyperparameters) {
        Map<String, INDArray> inputs = new HashMap<>(updaterInputs(storage));
        inputs.put("lr", Nd4j.scalar(0.01).castTo(hyperparameters));
        inputs.put("momentum", Nd4j.scalar(0.9).castTo(hyperparameters));
        inputs.put("rmsDecay", Nd4j.scalar(0.95).castTo(hyperparameters));
        inputs.put("rho", Nd4j.scalar(0.95).castTo(hyperparameters));
        inputs.put("epsilon6", Nd4j.scalar(1e-6).castTo(hyperparameters));
        inputs.put("epsilon8", Nd4j.scalar(1e-8).castTo(hyperparameters));
        inputs.put("beta1", Nd4j.scalar(0.9).castTo(hyperparameters));
        inputs.put("beta2", Nd4j.scalar(0.999).castTo(hyperparameters));
        return inputs;
    }

    /** Builds the tensor-hyperparameter-convention graph for {@code op} using the new
     * {@code SDVariable} constructor overloads, with
     * lr/momentum/decay/rho/beta1/beta2/epsilon supplied as scalar placeholder tensors instead
     * of TArgs, and the exact same fixed numeric values {@link #buildUpdater} bakes as TArgs --
     * matching each op's native {@code block.width() > n} tensor branch exactly. {@code
     * iteration} stays an IArg, never a tensor, for the 5 bias-corrected kinds, per the native
     * contract (adamUpdater.cpp et al. always read it via {@code IArg(0)}). */
    private static void buildUpdaterViaTensors(SameDiff sd, String op, DataType storage,
            DataType hyperparameters, int iteration) {
        SDVariable g = sd.placeHolder("gradients", storage, GR, GC);
        switch (op) {
            case "sgd_updater": {
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                new SgdUpdater(sd, g, lr).outputVariables("tensorOut");
                break;
            }
            case "nesterovs_updater": {
                SDVariable state = sd.placeHolder("state", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable momentum = sd.placeHolder("momentum", hyperparameters);
                new NesterovsUpdater(sd, g, state, lr, momentum).outputVariables("tensorOut");
                break;
            }
            case "ada_grad_updater": {
                SDVariable state = sd.placeHolder("state", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon6", hyperparameters);
                new AdaGradUpdater(sd, g, state, lr, epsilon).outputVariables("tensorOut");
                break;
            }
            case "rms_prop_updater": {
                SDVariable state = sd.placeHolder("state", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable decay = sd.placeHolder("rmsDecay", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon6", hyperparameters);
                new RmsPropUpdater(sd, g, state, lr, decay, epsilon).outputVariables("tensorOut");
                break;
            }
            case "ada_delta_updater": {
                SDVariable stateMsg = sd.placeHolder("stateMsg", storage, GR, GC);
                SDVariable stateMsdx = sd.placeHolder("stateMsdx", storage, GR, GC);
                SDVariable rho = sd.placeHolder("rho", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon6", hyperparameters);
                new AdaDeltaUpdater(sd, g, stateMsg, stateMsdx, rho, epsilon).outputVariables("tensorOut");
                break;
            }
            case "adam_updater": {
                SDVariable stateU = sd.placeHolder("stateU", storage, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable beta1 = sd.placeHolder("beta1", hyperparameters);
                SDVariable beta2 = sd.placeHolder("beta2", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon8", hyperparameters);
                new AdamUpdater(sd, g, stateU, stateM, lr, beta1, beta2, epsilon, iteration).outputVariables("tensorOut");
                break;
            }
            case "adabelief_updater": {
                SDVariable stateU = sd.placeHolder("stateU", storage, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable beta1 = sd.placeHolder("beta1", hyperparameters);
                SDVariable beta2 = sd.placeHolder("beta2", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon8", hyperparameters);
                new AdaBeliefUpdater(sd, g, stateU, stateM, lr, beta1, beta2, epsilon, iteration).outputVariables("tensorOut");
                break;
            }
            case "ada_max_updater": {
                SDVariable stateU = sd.placeHolder("stateU", storage, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable beta1 = sd.placeHolder("beta1", hyperparameters);
                SDVariable beta2 = sd.placeHolder("beta2", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon8", hyperparameters);
                new AdaMaxUpdater(sd, g, stateU, stateM, lr, beta1, beta2, epsilon, iteration).outputVariables("tensorOut");
                break;
            }
            case "nadam_updater": {
                SDVariable stateV = sd.placeHolder("stateV", storage, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable beta1 = sd.placeHolder("beta1", hyperparameters);
                SDVariable beta2 = sd.placeHolder("beta2", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon8", hyperparameters);
                new NadamUpdater(sd, g, stateV, stateM, lr, beta1, beta2, epsilon, iteration).outputVariables("tensorOut");
                break;
            }
            case "ams_grad_updater": {
                SDVariable stateV = sd.placeHolder("stateV", storage, GR, GC);
                SDVariable stateM = sd.placeHolder("stateM", storage, GR, GC);
                SDVariable stateH = sd.placeHolder("stateH", storage, GR, GC);
                SDVariable lr = sd.placeHolder("lr", hyperparameters);
                SDVariable beta1 = sd.placeHolder("beta1", hyperparameters);
                SDVariable beta2 = sd.placeHolder("beta2", hyperparameters);
                SDVariable epsilon = sd.placeHolder("epsilon8", hyperparameters);
                new AmsGradUpdater(sd, g, stateV, stateM, stateH, lr, beta1, beta2, epsilon, iteration).outputVariables("tensorOut");
                break;
            }
            default:
                throw new IllegalArgumentException("unhandled updater op: " + op);
        }
    }

    /** The DOUBLE / DOUBLE / iteration-3 form the TArgs-parity test compares against {@link #buildUpdater}. */
    private static void buildUpdaterViaTensors(SameDiff sd, String op) {
        buildUpdaterViaTensors(sd, op, DataType.DOUBLE, DataType.DOUBLE, 3);
    }

    private static Stream<Arguments> tensorHyperparameterUpdaterOps() {
        return Stream.of(
                Arguments.of("sgd_updater"), Arguments.of("nesterovs_updater"),
                Arguments.of("ada_grad_updater"), Arguments.of("rms_prop_updater"),
                Arguments.of("ada_delta_updater"), Arguments.of("adam_updater"),
                Arguments.of("adabelief_updater"), Arguments.of("ada_max_updater"),
                Arguments.of("nadam_updater"), Arguments.of("ams_grad_updater"));
    }

    @ParameterizedTest(name = "{0} tensor-hyperparameter constructor [CPU-MLIR]")
    @MethodSource("tensorHyperparameterUpdaterOps")
    void tensorHyperparameterConstructorMatchesTArgsCpuMlir(String op) {
        // All 10 typed updater op classes expose a
        // constructor overload taking lr/momentum/decay/rho/beta1/beta2/epsilon as SDVariable
        // inputs (iteration stays an IArg for the 5 bias-corrected kinds, matching native
        // exactly). This asserts (a) numeric parity, with DSP disabled, against the
        // already-covered TArgs convention using the identical fixed values buildUpdater() bakes,
        // and (b) CPU-MLIR DSP replay bit-exactness for the tensor form across LANE_RUNS calls --
        // the same idiom the other CPU-MLIR gap-closing tests below use.
        // Both references below must run with DSP disabled globally, not via the banned
        // per-instance setDspAutoCompileEnabled(false)/setDspNativeAutoCompileEnabled(false).
        boolean previousDspForTArgsParity = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff tArgsRef = SameDiff.create()) {
            String[] tArgsOutputs = buildUpdater(tArgsRef, op, DataType.DOUBLE);
            Map<String, INDArray> tArgsResult =
                    tArgsRef.output(feedsOf(tArgsRef, updaterInputs(DataType.DOUBLE)), tArgsOutputs);

            try (SameDiff tensorRef = SameDiff.create()) {
                buildUpdaterViaTensors(tensorRef, op);
                String[] tensorOutputs = tensorOutputNames(op);
                Map<String, INDArray> tensorResult =
                        tensorRef.output(feedsOf(tensorRef, tensorHyperparameterInputs()), tensorOutputs);

                assertEquals(tArgsOutputs.length, tensorOutputs.length, op
                        + ": tensor-hyperparameter constructor must produce the same output arity as the TArgs form");
                for (int i = 0; i < tArgsOutputs.length; i++) {
                    assertBitExact(op + " TArgs-vs-tensor-hyperparameter parity", tArgsOutputs[i],
                            tArgsResult.get(tArgsOutputs[i]), tensorResult.get(tensorOutputs[i]));
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspForTArgsParity);
        }

        runCpuMlirBitExact(sdInner -> buildUpdaterViaTensors(sdInner, op), tensorHyperparameterInputs(),
                tensorOutputNames(op), op + " tensor-hyperparameter convention [CPU-MLIR replay]");
    }

    // ------------------------------------------------------------------
    // Shared optimizer-updater contract across the compiled lanes
    // ------------------------------------------------------------------
    // CPU-MLIR, Triton and Vulkan emit updater coefficients and transitions from
    // OptimizerUpdaterContract.h; none owns its own updater math. These rows prove each lane
    // reproduces native's bits for what the contract centralised: tensor hyperparameters
    // (coefficients built in-kernel by emitOptimizerUpdaterCoefficients -- SGD included, whose
    // single tensor has the TArgs-word arity on Vulkan), FLOAT updates fed DOUBLE hyperparameter
    // tensors (native rounds each once to T), HALF / BFLOAT16 storage (coefficients computed in T,
    // as native's helpers compute them) and an iteration past the first bias-correction steps.

    // The updater program uses one shared logical coordinate for every role.
    // Independently flattening C/F tensors pairs a gradient with the wrong state.
    static Stream<Arguments> mixedUpdaterLayoutLaneCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : UPDATER_OPS) {
            for (Lane lane : CONTRACT_LANES) {
                for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
                    for (char gradientOrder : new char[]{'c', 'f'}) {
                        cases.add(Arguments.of(op, lane, dtype, gradientOrder));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} lane={1} dtype={2} gradientOrder={3}")
    @MethodSource("mixedUpdaterLayoutLaneCases")
    void mixedUpdaterLayoutLaneParity(String op, Lane lane, DataType dtype, char gradientOrder) {
        Map<String, INDArray> inputs = new HashMap<>();
        char stateOrder = gradientOrder == 'c' ? 'f' : 'c';
        for (Map.Entry<String, INDArray> entry : updaterInputs(dtype).entrySet()) {
            char order = entry.getKey().equals("gradients") ? gradientOrder : stateOrder;
            INDArray array = entry.getValue().dup(order);
            assertEquals(order, array.ordering(), "the fixture must retain mixed role layouts");
            inputs.put(entry.getKey(), array);
        }
        runOnLane(lane, backendSubstring -> runLaneCase(sd -> buildUpdater(sd, op, dtype), inputs,
                lane.mode, backendSubstring, op + " mixed C/F roles " + dtype + " gradient=" + gradientOrder));
    }

    private static final int CONTRACT_ITERATION = 11;

    private static final List<Lane> CONTRACT_LANES = List.of(Lane.CPU_MLIR, Lane.TRITON, Lane.VULKAN);

    static Stream<Arguments> tensorHyperparameterLaneCases() {
        List<DataType[]> types = List.of(
                new DataType[]{DataType.FLOAT, DataType.FLOAT},
                new DataType[]{DataType.DOUBLE, DataType.DOUBLE},
                new DataType[]{DataType.FLOAT, DataType.DOUBLE},
                new DataType[]{DataType.HALF, DataType.HALF},
                new DataType[]{DataType.HALF, DataType.FLOAT},
                new DataType[]{DataType.BFLOAT16, DataType.BFLOAT16},
                new DataType[]{DataType.BFLOAT16, DataType.FLOAT});
        List<Arguments> out = new ArrayList<>();
        for (String op : UPDATER_OPS) {
            for (Lane lane : CONTRACT_LANES) {
                for (DataType[] t : types) {
                    out.add(Arguments.of(op, lane, t[0], t[1]));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} lane={1} storage={2} hyperparameters={3} [tensor]")
    @MethodSource("tensorHyperparameterLaneCases")
    void tensorHyperparameterLaneParity(String op, Lane lane, DataType storage, DataType hyperparameters) {
        runOnLane(lane, backendSubstring -> runLaneCase(sd -> {
            buildUpdaterViaTensors(sd, op, storage, hyperparameters, CONTRACT_ITERATION);
            return tensorOutputNames(op);
        }, tensorHyperparameterInputs(storage, hyperparameters), lane.mode, backendSubstring,
                storage + " " + op + " hyperparameters=" + hyperparameters + " [" + backendSubstring + "]"));
    }

    static Stream<Arguments> halfPrecisionTArgsLaneCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : UPDATER_OPS) {
            for (Lane lane : CONTRACT_LANES) {
                for (DataType dtype : List.of(DataType.HALF, DataType.BFLOAT16)) {
                    out.add(Arguments.of(op, lane, dtype));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} lane={1} dtype={2} [TArgs]")
    @MethodSource("halfPrecisionTArgsLaneCases")
    void halfPrecisionTArgsLaneParity(String op, Lane lane, DataType dtype) {
        runOnLane(lane, backendSubstring -> runUpdaterCase(op, dtype, lane.mode, backendSubstring));
    }

    // scatter_max / scatter_min fold every row as sd_max(z, y) = z > y ? z : y and sd_min(z, y) =
    // z < y ? z : y (scatter.cpp; kernelspec::applyScatterFold's kScatterFoldMax / kScatterFoldMin on
    // every lane): a NaN on either side, or a zero of either sign against another, yields the row, and
    // repeated indices fold in index order. IEEE maximumf / minimumf propagate the NaN and order -0
    // below +0, so these inputs separate the two bit-exactly: ref row 2 takes update rows 0 then 2
    // (max: 3 vs NaN -> NaN, then 1; -0 vs +0 -> +0, then -0), ref row 0 takes update row 1
    // (NaN vs 4 -> 4; min: -0 vs +0 -> +0).
    static Stream<Arguments> orderedPickDuplicateLaneCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : List.of("scatter_max", "scatter_min")) {
            for (Lane lane : CONTRACT_LANES) {
                for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF)) {
                    out.add(Arguments.of(op, lane, dtype));
                }
            }
        }
        return out.stream();
    }

    private static Map<String, INDArray> orderedPickScatterInputs(DataType dtype) {
        double nan = Double.NaN;
        return Map.of(
                "ref", explicitValues(dtype, new long[]{SR, SC},
                        nan, 1, -0.0, 2,
                        0.5, 0.75, 1.25, 1.5,
                        3, nan, 0.0, -0.0,
                        -1, -2, -3, -4,
                        6, 7, 8, 9,
                        -6, -7, -8, -9),
                "updates", explicitValues(dtype, new long[]{SK, SC},
                        nan, 5, -0.0, 0.0,
                        4, nan, 0.0, 1,
                        1, 2, nan, -0.0),
                "indices", Nd4j.createFromArray(new int[]{2, 0, 2}));
    }

    @ParameterizedTest(name = "{0} lane={1} dtype={2} [NaN / signed-zero duplicates]")
    @MethodSource("orderedPickDuplicateLaneCases")
    void orderedPickDuplicateLaneParity(String op, Lane lane, DataType dtype) {
        runOnLane(lane, backendSubstring -> runLaneCase(sd -> buildScatter(sd, op, dtype),
                orderedPickScatterInputs(dtype), lane.mode, backendSubstring,
                dtype + " " + op + " NaN/signed-zero duplicates [" + backendSubstring + "]"));
    }

    // Coordinate order belongs to the shared position program, not
    // to each array's physical ordering. Also distinguish a direct singleton
    // update from a +0-seeded duplicate fold, and preserve unnamed -0 rows.
    private static INDArray w6ScatterLayout(INDArray array, String layout) {
        if (layout.equals("f")) return array.dup('f');
        if (layout.equals("stepped")) {
            INDArray backing = Nd4j.zeros(array.dataType(), array.size(0), 2 * array.size(1));
            INDArray view = backing.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * array.size(1)));
            view.assign(array);
            return view;
        }
        return array;
    }

    static Stream<Arguments> w6AxisAccumulationCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : List.of("scatter_add", "scatter_sub")) {
            for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)) {
                for (String layout : List.of("c", "f", "stepped")) {
                    cases.add(Arguments.of(op, dtype, layout));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "w6 axis={0} dtype={1} layout={2} [CPU positions / signed zero]")
    @MethodSource("w6AxisAccumulationCases")
    void w6AxisPositionsAndSingletonZero(String op, DataType dtype, String layout) {
        INDArray ref = explicitValues(dtype, new long[]{SR, SC},
                -0.0, -0.0, -0.0, -0.0,
                -0.0, -0.0, -0.0, -0.0,
                1, 2, 3, 4,
                -0.0, 5, 6, 7,
                8, 9, 10, 11,
                12, 13, 14, 15);
        INDArray updates = explicitValues(dtype, new long[]{SK, SC},
                2048, 0.5, -2, 3,
                -0.0, 0.0, -0.0, 0.0,
                1, 1.5, 4, -5);
        Map<String, INDArray> inputs = Map.of(
                "ref", w6ScatterLayout(ref, layout),
                "updates", w6ScatterLayout(updates, layout),
                "indices", Nd4j.createFromArray(new int[]{2, 0, 2}));
        runOnLane(Lane.CPU_MLIR, backend -> runLaneCase(sd -> buildScatter(sd, op, dtype),
                inputs, Lane.CPU_MLIR.mode, backend, "w6 " + op + " " + dtype + " " + layout));
    }

    static Stream<Arguments> w6TadPositionCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Lane lane : List.of(Lane.CPU_MLIR, Lane.NVRTC, Lane.PTX)) {
            for (int updateOp : new int[]{0, 3, 6}) {
                for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)) {
                    for (String layout : List.of("c", "f", "stepped")) {
                        cases.add(Arguments.of(lane, updateOp, dtype, layout));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "w6 TAD lane={0} op={1} dtype={2} layout={3}")
    @MethodSource("w6TadPositionCases")
    void w6SharedTadPositions(Lane lane, int updateOp, DataType dtype, String layout) {
        Map<String, INDArray> source = legacyScatterUpdateInputs(dtype, updateOp);
        Map<String, INDArray> inputs = Map.of(
                "operand", w6ScatterLayout(source.get("operand"), layout),
                "updates", w6ScatterLayout(source.get("updates"), layout));
        runOnLane(lane, backend -> runLaneCase(sd -> buildLegacyScatterUpdate(sd, dtype, updateOp),
                inputs, lane.mode, backend, "w6 TAD " + lane + " " + updateOp + " " + dtype + " " + layout));
    }

    private static boolean cpuMlirLaneAvailable() {
        return !Nd4j.backends().isCudaAvailable() && !isVulkanBackend();
    }

    /** Runs {@code build} against a DSP-disabled reference and a DSP-enabled CPU-MLIR instance,
     * asserting bit-exact outputs across {@link #LANE_RUNS} calls and that the MLIR lane actually
     * replayed -- {@link #runLaneCase} on the CPU-MLIR lane, for graphs this class's fixed {@code
     * buildUpdater}/{@code buildScatter} shapes do not cover. */
    private static void runCpuMlirBitExact(Consumer<SameDiff> build,
            Map<String, INDArray> inputs, String[] outputs, String context) {
        runOnLane(Lane.CPU_MLIR, backendSubstring -> runLaneCase(sd -> {
            build.accept(sd);
            return outputs;
        }, inputs, Lane.CPU_MLIR.mode, backendSubstring, context));
    }

    private static Stream<Arguments> scatterAddSubNativeDtypes() {
        return Stream.of(
                Arguments.of("scatter_add", DataType.HALF),
                Arguments.of("scatter_add", DataType.BFLOAT16),
                Arguments.of("scatter_sub", DataType.HALF),
                Arguments.of("scatter_sub", DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "{0} dtype={1} [CPU-MLIR half/bf16 duplicates]")
    @MethodSource("scatterAddSubNativeDtypes")
    void scatterAddSubHalfBfloat16DuplicateIndicesCpuMlir(String op, DataType dtype) {
        // item (a): native folds HALF/BFLOAT16 scatter_add/sub duplicates via
        // simdOps::AggregateType<Y>::type (a widened FLOAT32 accumulator); CpuScatterProgram.cpp
        // must reproduce the identical fold-from-zero order and single final narrow, not an
        // in-place running add at storage width (which would round every intermediate step).
        long sr = 4, sc = 3, sk = 5;
        INDArray indices = Nd4j.createFromArray(new int[]{1, 1, 3, 1, 0}).castTo(DataType.INT32);
        Map<String, INDArray> inputs = Map.of(
                "ref", ramp(dtype, new long[]{sr, sc}, 1.0, 0.5),
                "updates", ramp(dtype, new long[]{sk, sc}, 0.25, 0.125),
                "indices", indices);
        runCpuMlirBitExact(sdInner -> {
            SDVariable ref = sdInner.placeHolder("ref", dtype, sr, sc);
            SDVariable upd = sdInner.placeHolder("updates", dtype, sk, sc);
            SDVariable idx = sdInner.placeHolder("indices", DataType.INT32, sk);
            if (op.equals("scatter_add")) sdInner.scatterAdd("out", ref, idx, upd);
            else sdInner.scatterSub("out", ref, idx, upd);
        }, inputs, new String[]{"out"}, dtype + " " + op + " [CPU-MLIR half/bf16 duplicates]");
    }

    private static Stream<Arguments> scatterNdDepthSweep() {
        List<Arguments> out = new ArrayList<>();
        for (String op : List.of("scatter_nd_add", "scatter_nd_sub")) {
            for (int depth = 1; depth <= 3; depth++) {
                out.add(Arguments.of(op, depth));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} depth={1} [CPU-MLIR nd depth sweep]")
    @MethodSource("scatterNdDepthSweep")
    void scatterNdAddSubCoordinateDepthSweepCpuMlir(String op, int depth) {
        // item (b): K = indices.sizeAt(-1) is resolved at BIND time, not fixed to the depth==1
        // case buildScatter()/scatterInputs() exercise elsewhere in this class; sweep K=1..rank
        // (rank-3 ref) to cover every coordinate width CpuScatterProgram.cpp's ND lane binds.
        long[] refShape = {4, 3, 2};
        long numUpdates = 2;
        long[] sliceShape = java.util.Arrays.copyOfRange(refShape, depth, refShape.length);
        long[] updatesShape = new long[1 + sliceShape.length];
        updatesShape[0] = numUpdates;
        System.arraycopy(sliceShape, 0, updatesShape, 1, sliceShape.length);

        int[] coordData;
        if (depth == 1) coordData = new int[]{0, 2};
        else if (depth == 2) coordData = new int[]{0, 1, 2, 0};
        else coordData = new int[]{0, 1, 0, 2, 1, 1};
        INDArray indices = Nd4j.createFromArray(coordData).castTo(DataType.INT32).reshape(numUpdates, depth);

        Map<String, INDArray> inputs = Map.of(
                "ref", ramp(DataType.DOUBLE, refShape, 1.0, 0.1),
                "updates", ramp(DataType.DOUBLE, updatesShape, 0.3, 0.05),
                "indices", indices);
        runCpuMlirBitExact(sdInner -> {
            SDVariable ref = sdInner.placeHolder("ref", DataType.DOUBLE, refShape);
            SDVariable upd = sdInner.placeHolder("updates", DataType.DOUBLE, updatesShape);
            SDVariable idx = sdInner.placeHolder("indices", DataType.INT32, numUpdates, depth);
            if (op.equals("scatter_nd_add")) sdInner.scatterNdAdd("out", ref, idx, upd);
            else sdInner.scatterNdSub("out", ref, idx, upd);
        }, inputs, new String[]{"out"}, op + " depth=" + depth + " [CPU-MLIR nd depth sweep]");
    }

    private static Stream<Arguments> scatterNdEmptyIndicesOps() {
        return Stream.of(Arguments.of("scatter_nd_add"), Arguments.of("scatter_nd_sub"));
    }

    @ParameterizedTest(name = "{0} [CPU-MLIR empty indices]")
    @MethodSource("scatterNdEmptyIndicesOps")
    void scatterNdAddSubEmptyIndicesCpuMlir(String op) {
        // item (b)/(e): an empty index tensor is a legitimate zero-update no-op; verify
        // CpuScatterProgram.cpp's ND lane reproduces "output == ref" rather than crashing or
        // admitting a case it should have declined.
        long[] refShape = {3, 2};
        INDArray indices = Nd4j.createUninitialized(DataType.INT32, 0, 1);
        INDArray updates = Nd4j.createUninitialized(DataType.DOUBLE, 0, 2);
        Map<String, INDArray> inputs = Map.of(
                "ref", ramp(DataType.DOUBLE, refShape, 1.0, 0.1),
                "updates", updates,
                "indices", indices);
        runCpuMlirBitExact(sdInner -> {
            SDVariable ref = sdInner.placeHolder("ref", DataType.DOUBLE, refShape);
            SDVariable upd = sdInner.placeHolder("updates", DataType.DOUBLE, 0, 2);
            SDVariable idx = sdInner.placeHolder("indices", DataType.INT32, 0, 1);
            if (op.equals("scatter_nd_add")) sdInner.scatterNdAdd("out", ref, idx, upd);
            else sdInner.scatterNdSub("out", ref, idx, upd);
        }, inputs, new String[]{"out"}, op + " [CPU-MLIR empty indices]");
    }

    private static Stream<Arguments> getRowsBpNativeDtypes() {
        return Stream.of(
                Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE),
                Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "get_rows_bp dtype={0} duplicate indices [CPU-MLIR]")
    @MethodSource("getRowsBpNativeDtypes")
    void getRowsBpDuplicateIndicesCpuMlir(DataType dtype) {
        // get_rows_bp (indexOperand=1, dataOperand=-1,
        // updatesOperand=0, axis=0) is a zero-seed SINGLE_AXIS ADD scatter -- the backward pass
        // of a row-gather -- exercised through GetRowsBp.java rather than
        // DynamicCustomOp.builder("get_rows_bp"). Native dtypes incl. HALF/BFLOAT16 exercise the
        // same AggregateType-widened fold as item (a)'s scatter_add/sub duplicates.
        long numRows = 4, d = 3, n = 5;
        INDArray indicesData = Nd4j.createFromArray(new int[]{1, 1, 3, 1, 0}).castTo(DataType.INT32);
        Map<String, INDArray> inputs = Map.of(
                "gradOutput", ramp(dtype, new long[]{n, d}, 0.5, 0.25),
                "indices", indicesData);
        runCpuMlirBitExact(sdInner -> {
            SDVariable gradOutput = sdInner.placeHolder("gradOutput", dtype, n, d);
            SDVariable indices = sdInner.placeHolder("indices", DataType.INT32, n);
            SDVariable gradWeights = new GetRowsBp(sdInner, gradOutput, indices, numRows).outputVariable();
            sdInner.updateVariableNameAndReference(gradWeights, "out");
        }, inputs, new String[]{"out"}, "get_rows_bp dtype=" + dtype + " duplicates [CPU-MLIR]");
    }

    @Test
    void getRowsBpEmptyIndicesCpuMlir() {
        // empty indices: a legitimate zero-row gradOutput producing an all-zero gradWeights
        // (gradWeights->nullify() then an early return in llm_compat_ops.cpp's get_rows_bp).
        long numRows = 4, d = 3;
        INDArray indicesData = Nd4j.createUninitialized(DataType.INT32, 0);
        INDArray gradOutputData = Nd4j.createUninitialized(DataType.DOUBLE, 0, d);
        Map<String, INDArray> inputs = Map.of("gradOutput", gradOutputData, "indices", indicesData);
        runCpuMlirBitExact(sdInner -> {
            SDVariable gradOutput = sdInner.placeHolder("gradOutput", DataType.DOUBLE, 0, d);
            SDVariable indices = sdInner.placeHolder("indices", DataType.INT32, 0);
            SDVariable gradWeights = new GetRowsBp(sdInner, gradOutput, indices, numRows).outputVariable();
            sdInner.updateVariableNameAndReference(gradWeights, "out");
        }, inputs, new String[]{"out"}, "get_rows_bp empty indices [CPU-MLIR]");
    }

    /** Wires a checked {@code scatter_add} (lock=false, checkIndices=true) directly through the
     * typed {@code ScatterAdd} op class plus {@code addBArgument}, mirroring this class's
     * GetRowsBp precedent -- native's {@code scatter_add.cpp} defaults {@code checkIndices} to
     * false unless a second BArg explicitly enables it (see also
     * {@code VulkanKernelEmitterStrictReplayTest#scatterCheckIndicesRaisesOnCaptureAndReplay}'s
     * {@code op.addBArgument(false, true)} for the Vulkan lane's equivalent). */
    private static SDVariable buildCheckedScatterAdd(SameDiff sd, SDVariable ref, SDVariable indices,
            SDVariable updates) {
        ScatterAdd op = new ScatterAdd(sd, ref, indices, updates);
        op.addBArgument(false, true);
        SDVariable out = op.outputVariable();
        return sd.updateVariableNameAndReference(out, "out");
    }

    private static String throwableText(Throwable t) {
        StringBuilder sb = new StringBuilder();
        for (Throwable cur = t; cur != null; cur = cur.getCause()) {
            if (cur.getMessage() != null) sb.append(cur.getMessage()).append('\n');
        }
        return sb.toString();
    }

    @Test
    void scatterCheckIndicesFailsClosedCpuMlir() {
        // checkIndices is a per-replay, fail-closed
        // host guard (checkCpuScatterIndicesOnHost in CpuScatterProgram.{h,cpp}, wired into
        // MlirCpuGraphBackend.cpp's executeSegment immediately before kernel invocation, reusing
        // native's own ops::helpers::checkIndices and throwing its exact message). This asserts
        // (a) the DSP-enabled CPU-MLIR path throws the identical message native's own
        // DSP-disabled op throws for the same out-of-range indices (parity, not a
        // different/approximate error), (b) the guard re-validates on every replay --
        // LANE_RUNS-1 valid calls establish real replay, then a final bad-indices call on the
        // SAME compiled plan still fails closed rather than silently writing -- and (c) the
        // good-index path keeps producing bit-exact results across those replays, so the guard
        // costs no correctness regression on the happy path.
        assumeTrue(cpuMlirLaneAvailable(), "CPU-MLIR lane targets the native CPU backend/executioner");
        long sr = 4, sc = 3, sk = 3;
        INDArray ref = ramp(DataType.DOUBLE, new long[]{sr, sc}, 1.0, 0.5);
        INDArray updates = ramp(DataType.DOUBLE, new long[]{sk, sc}, 0.25, 0.125);
        INDArray goodIndices = Nd4j.createFromArray(new int[]{0, 2, 1}).castTo(DataType.INT32);
        // 5 and 9 are both out of ref's valid row range 0..sr-1 -- two wrong elements.
        INDArray badIndices = Nd4j.createFromArray(new int[]{5, 1, 9}).castTo(DataType.INT32);
        String expectedError = "SCATTER_ADD OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";

        // (a) DSP-disabled reference must throw the identical native message. Disabled globally,
        // not via the banned per-instance setDspAutoCompileEnabled(false)/
        // setDspNativeAutoCompileEnabled(false).
        boolean previousDspForReferenceBad = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff referenceBad = SameDiff.create()) {
            SDVariable r = referenceBad.placeHolder("ref", DataType.DOUBLE, sr, sc);
            SDVariable u = referenceBad.placeHolder("updates", DataType.DOUBLE, sk, sc);
            SDVariable idx = referenceBad.placeHolder("indices", DataType.INT32, sk);
            buildCheckedScatterAdd(referenceBad, r, idx, u);
            Map<String, INDArray> feed = Map.of("ref", ref, "updates", updates, "indices", badIndices);
            Throwable thrown = assertThrows(Throwable.class, () -> referenceBad.output(feed, "out"),
                    "DSP-disabled reference: out-of-range indices must fail closed");
            assertTrue(throwableText(thrown).contains(expectedError),
                    "DSP-disabled reference did not raise native's checkIndices message:\n" + throwableText(thrown));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspForReferenceBad);
        }

        // (b)/(c) DSP-enabled CPU-MLIR: LANE_RUNS-1 valid replays, then one failing replay on the
        // same compiled plan.
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable r = sd.placeHolder("ref", DataType.DOUBLE, sr, sc);
            SDVariable u = sd.placeHolder("updates", DataType.DOUBLE, sk, sc);
            SDVariable idx = sd.placeHolder("indices", DataType.INT32, sk);
            buildCheckedScatterAdd(sd, r, idx, u);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> goodFeed = Map.of("ref", ref, "updates", updates, "indices", goodIndices);
            // Bare AUTO is not a pin by itself -- see pinCpuMlirLane's javadoc. Force the lane via
            // segment backend override before relying on compiledLaneReplaying(sd, "MLIR") below.
            pinCpuMlirLane(sd, goodFeed, new String[]{"out"}, "scatter_add checkIndices [CPU-MLIR]");
            INDArray lastGood = null;
            for (int run = 0; run < LANE_RUNS - 1; run++) {
                INDArray result = sd.output(goodFeed, "out").get("out");
                assertNotNull(result, "run " + run + ": good-index replay produced no output");
                if (lastGood != null) {
                    assertBitExact("scatter_add checkIndices good-path replay stability", "out", lastGood, result);
                }
                lastGood = result.dup();
            }
            assertTrue(compiledLaneReplaying(sd, "MLIR"),
                    "the good-index calls above must have actually compiled and replayed on CPU-MLIR "
                            + "before the fail-closed check below is meaningful");

            Map<String, INDArray> badFeed = Map.of("ref", ref, "updates", updates, "indices", badIndices);
            Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, "out"),
                    "CPU-MLIR replay: out-of-range indices must fail closed, not silently write");
            assertTrue(throwableText(thrown).contains(expectedError),
                    "CPU-MLIR replay did not raise native's checkIndices message:\n" + throwableText(thrown));
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // ADR-0145 fast-replay gap regression: the EXTERNAL_INPUT checkIndices guard used to be
    // evaluated only inside a backend-specific refresh (Triton's refreshArgTablesForReplay) or
    // kernel re-bind (JIT/NVRTC/PTX's bindJitScatterIndex, reachable only from jitExecuteSegment),
    // both of which are themselves gated behind seg.exec.needsArgRefresh(). needsArgRefresh()
    // tracks whether a staged external input's BUFFER ADDRESS changed, not whether its VALUE did;
    // a placeholder staged into the plan's own stable buffer keeps the same address across calls
    // even when fed a brand-new value each time, so once a lane settles into real steady-state
    // replay (no further address drift), needsArgRefresh() stays false and neither backend-specific
    // check above ever runs again -- a bad index could reach the compiled/captured kernel
    // unchecked. The two tests below settle each GPU lane into MONOLITHIC/COMPOSITE replay mode
    // (DspPlanAssertions.getSegmentReplayMode), then run several EXTRA identical-shape good calls
    // past that point (STEADY_STATE_RUNS) so the arg-table generation counter truly stabilizes --
    // not just "the call right after capture", which the pre-fix code already happened to validate
    // since needsArgRefresh() starts true -- before feeding a fresh out-of-range value and
    // asserting it still fails closed with native's exact message, then that a further good call
    // on the SAME compiled plan still replays correctly (a guard violation is a REPLAY-phase
    // BAD_PARAMS that keeps the segment captured, per ADR-0145's "Plan error path"; it must not
    // tear the plan down). CPU-MLIR is excluded here -- it already has its own dedicated
    // scatterCheckIndicesFailsClosedCpuMlir above and is eager per-call (no capture/replay skip to
    // regress). Vulkan is included as a continuity check: VulkanSegmentRecorder::
    // refreshExternalInputBindings runs unconditionally on every replay (no fast-path skip), so it
    // was never affected by this bug and this test documents that it stays correct.
    // ------------------------------------------------------------------

    /** Settle calls beyond the first MONOLITHIC/COMPOSITE replay observation, to reach the true
     *  fast-replay steady state (needsArgRefresh() staying false) rather than just the first replay
     *  immediately after capture (needsArgRefresh() starts true, so that one call alone cannot
     *  distinguish the fixed behavior from the pre-fix bug). */
    private static final int STEADY_STATE_RUNS = 6;

    static Stream<Lane> gpuReplayLanes() {
        return Stream.of(Lane.TRITON, Lane.VULKAN, Lane.NVRTC, Lane.PTX);
    }

    /** True once {@code compiledLaneReplaying} reports MONOLITHIC or COMPOSITE replay mode for
     *  {@code backendSubstring} -- i.e. the two chokepoints
     *  {@code NativeDynamicShapePlan::replayMonolithicGraph}/{@code compositeReplay} this fix
     *  touches, not merely "compiled" or SLOT_BY_SLOT. */
    private static boolean settledIntoFastReplayPath(SameDiff sd, String backendSubstring) {
        return compiledLaneReplaying(sd, backendSubstring);
    }

    @ParameterizedTest(name = "lane={0}")
    @MethodSource("gpuReplayLanes")
    @DisplayName("scatter_add checkIndices still fails closed once the arg table stops refreshing (ADR-0145 fast-replay gap)")
    void scatterCheckIndicesFailsClosedOnFastReplayPath(Lane lane) {
        long sr = 4, sc = 3, sk = 3;
        INDArray ref = ramp(DataType.DOUBLE, new long[]{sr, sc}, 1.0, 0.5);
        INDArray updates = ramp(DataType.DOUBLE, new long[]{sk, sc}, 0.25, 0.125);
        INDArray goodIndices = Nd4j.createFromArray(new int[]{0, 2, 1}).castTo(DataType.INT32);
        // 5 and 9 are both out of ref's valid row range 0..sr-1 -- two wrong elements.
        INDArray badIndices = Nd4j.createFromArray(new int[]{5, 1, 9}).castTo(DataType.INT32);
        String expectedError = "SCATTER_ADD OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";

        runOnLane(lane, backendSubstring -> {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable r = sd.placeHolder("ref", DataType.DOUBLE, sr, sc);
                SDVariable u = sd.placeHolder("updates", DataType.DOUBLE, sk, sc);
                SDVariable idx = sd.placeHolder("indices", DataType.INT32, sk);
                buildCheckedScatterAdd(sd, r, idx, u);
                sd.setGraphExecutionMode(lane.mode);

                Map<String, INDArray> goodFeed = Map.of("ref", ref, "updates", updates, "indices", goodIndices);
                INDArray expected = null;
                int settleCalls = 0;
                while (!settledIntoFastReplayPath(sd, backendSubstring)) {
                    assertTrue(settleCalls < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                            "lane " + lane + ": never reached MONOLITHIC/COMPOSITE replay after "
                                    + settleCalls + " calls; segments: " + segmentBackends(sd));
                    expected = sd.output(goodFeed, "out").get("out").dup();
                    settleCalls++;
                }
                for (int i = 0; i < STEADY_STATE_RUNS; i++) {
                    INDArray result = sd.output(goodFeed, "out").get("out");
                    assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                            "lane " + lane + ": dropped out of replay mode during steady-state settle run "
                                    + i + "; segments: " + segmentBackends(sd));
                    assertBitExact("steady-state good replay " + i, "out", expected, result);
                }

                Map<String, INDArray> badFeed = Map.of("ref", ref, "updates", updates, "indices", badIndices);
                Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, "out"),
                        "lane " + lane + ": out-of-range indices on the fast-replay path must fail "
                                + "closed, not silently corrupt memory");
                assertTrue(throwableText(thrown).contains(expectedError),
                        "lane " + lane + " did not raise native's checkIndices message on the "
                                + "fast-replay path:\n" + throwableText(thrown));

                INDArray resultAfterRejection = sd.output(goodFeed, "out").get("out");
                assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                        "lane " + lane + ": plan should still be compiled/replaying on "
                                + backendSubstring + " after the rejected call; segments: "
                                + segmentBackends(sd));
                assertBitExact("good replay after rejected call", "out", expected, resultAfterRejection);
            }
        });
    }

    @ParameterizedTest(name = "lane={0}")
    @MethodSource("gpuReplayLanes")
    @DisplayName("gather checkIndices (placeholder index) still fails closed once the arg table stops refreshing (ADR-0145 fast-replay gap)")
    void gatherCheckIndicesFailsClosedOnFastReplayPath(Lane lane) {
        long rows = 6, cols = 4;
        INDArray input = ramp(DataType.DOUBLE, new long[]{rows, cols}, 1.0, 0.5);
        INDArray goodIndices = Nd4j.createFromArray(new int[]{0, 2, 5}).castTo(DataType.INT32);
        // 7 and 9 are both out of the valid row range 0..rows-1 -- two wrong elements.
        INDArray badIndices = Nd4j.createFromArray(new int[]{0, 7, 9}).castTo(DataType.INT32);
        String expectedError = "GATHER OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";

        runOnLane(lane, backendSubstring -> {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable in = sd.placeHolder("input", DataType.DOUBLE, rows, cols);
                SDVariable idx = sd.placeHolder("indices", DataType.INT32, 3);
                Gather op = new Gather(sd, in, idx, 0, false);
                op.addBArgument(true); // checkIndices = true
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
                sd.setGraphExecutionMode(lane.mode);

                Map<String, INDArray> goodFeed = Map.of("input", input, "indices", goodIndices);
                INDArray expected = null;
                int settleCalls = 0;
                while (!settledIntoFastReplayPath(sd, backendSubstring)) {
                    assertTrue(settleCalls < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                            "lane " + lane + ": never reached MONOLITHIC/COMPOSITE replay after "
                                    + settleCalls + " calls; segments: " + segmentBackends(sd));
                    expected = sd.output(goodFeed, "out").get("out").dup();
                    settleCalls++;
                }
                for (int i = 0; i < STEADY_STATE_RUNS; i++) {
                    INDArray result = sd.output(goodFeed, "out").get("out");
                    assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                            "lane " + lane + ": dropped out of replay mode during steady-state settle run "
                                    + i + "; segments: " + segmentBackends(sd));
                    assertBitExact("steady-state good replay " + i, "out", expected, result);
                }

                Map<String, INDArray> badFeed = Map.of("input", input, "indices", badIndices);
                Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, "out"),
                        "lane " + lane + ": out-of-range indices on the fast-replay path must fail "
                                + "closed, not silently corrupt memory");
                assertTrue(throwableText(thrown).contains(expectedError),
                        "lane " + lane + " did not raise native's checkIndices message on the "
                                + "fast-replay path:\n" + throwableText(thrown));

                INDArray resultAfterRejection = sd.output(goodFeed, "out").get("out");
                assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                        "lane " + lane + ": plan should still be compiled/replaying on "
                                + backendSubstring + " after the rejected call; segments: "
                                + segmentBackends(sd));
                assertBitExact("good replay after rejected call", "out", expected, resultAfterRejection);
            }
        });
    }

    @ParameterizedTest(name = "lane={0}")
    @MethodSource("gpuReplayLanes")
    @DisplayName("gather_nd checkIndices (tuple-depth-1 coordinate) still fails closed once the arg table "
            + "stops refreshing (ADR-0145 fast-replay gap)")
    void gatherNdCheckIndicesFailsClosedOnFastReplayPath(Lane lane) {
        long rows = 6, cols = 4, k = 3;
        INDArray input = ramp(DataType.DOUBLE, new long[]{rows, cols}, 1.0, 0.5);
        // Each index row is a length-1 coordinate tuple into input's leading axis -- gather_nd's
        // own indexDepth == 1 contract (KernelSpecOpTable.cpp), the same JitGatherBindings.h/
        // JitGatherProgram.h lane-primitive path as plain gather, driven by the SAME shared
        // kernelspec::planKernelExprMap/emitIndexRead<Lane> program for every lane.
        INDArray goodIndices = Nd4j.createFromArray(new int[][]{{0}, {2}, {5}}).castTo(DataType.INT32);
        // 7 and 9 are both out of the valid row range 0..rows-1 -- two wrong elements.
        INDArray badIndices = Nd4j.createFromArray(new int[][]{{0}, {7}, {9}}).castTo(DataType.INT32);
        String expectedError = "GATHER_ND OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";

        runOnLane(lane, backendSubstring -> {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable in = sd.placeHolder("input", DataType.DOUBLE, rows, cols);
                SDVariable idx = sd.placeHolder("indices", DataType.INT32, k, 1);
                GatherNd op = new GatherNd(sd, in, idx);
                op.addBArgument(true); // checkIndices = true
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
                sd.setGraphExecutionMode(lane.mode);

                Map<String, INDArray> goodFeed = Map.of("input", input, "indices", goodIndices);
                INDArray expected = null;
                int settleCalls = 0;
                while (!settledIntoFastReplayPath(sd, backendSubstring)) {
                    assertTrue(settleCalls < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                            "lane " + lane + ": never reached MONOLITHIC/COMPOSITE replay after "
                                    + settleCalls + " calls; segments: " + segmentBackends(sd));
                    expected = sd.output(goodFeed, "out").get("out").dup();
                    settleCalls++;
                }
                for (int i = 0; i < STEADY_STATE_RUNS; i++) {
                    INDArray result = sd.output(goodFeed, "out").get("out");
                    assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                            "lane " + lane + ": dropped out of replay mode during steady-state settle run "
                                    + i + "; segments: " + segmentBackends(sd));
                    assertBitExact("steady-state good replay " + i, "out", expected, result);
                }

                Map<String, INDArray> badFeed = Map.of("input", input, "indices", badIndices);
                Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, "out"),
                        "lane " + lane + ": out-of-range indices on the fast-replay path must fail "
                                + "closed, not silently corrupt memory");
                assertTrue(throwableText(thrown).contains(expectedError),
                        "lane " + lane + " did not raise native's checkIndices message on the "
                                + "fast-replay path:\n" + throwableText(thrown));

                INDArray resultAfterRejection = sd.output(goodFeed, "out").get("out");
                assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                        "lane " + lane + ": plan should still be compiled/replaying on "
                                + backendSubstring + " after the rejected call; segments: "
                                + segmentBackends(sd));
                assertBitExact("good replay after rejected call", "out", expected, resultAfterRejection);
            }
        });
    }

    @ParameterizedTest(name = "lane={0}")
    @MethodSource("gpuReplayLanes")
    @DisplayName("embedding_lookup (zero-fill out-of-range id, ADR-0128) is correct and stable once the "
            + "fast-replay path settles")
    void embeddingLookupLaneParity(Lane lane) {
        // embedding_lookup's own native op (embedding_lookup.cpp) always calls its inner gather
        // with checkIndices=false and relies purely on the gather kernel's zero-fill for an
        // out-of-range id (ADR-0128) -- it never reads its own checkIndices bArg at all, on any
        // backend. So this is a correctness/stability check for the JitGatherBindings.h/
        // JitGatherProgram.h lane-primitive path (same shared kernelspec program as gather/
        // gather_nd above), not a checkIndices-fails-closed one; that case is already covered by
        // gather/gather_nd, the two rows whose native op actually honors the bArg.
        long rows = 5, cols = 3;
        INDArray input = ramp(DataType.DOUBLE, new long[]{rows, cols}, 1.0, 0.5);
        // id 9 is out of the valid row range 0..rows-1: embedding_lookup zero-fills that row.
        INDArray ids = Nd4j.createFromArray(new int[]{0, 2, 4, 9}).castTo(DataType.INT32);
        INDArray expected = Nd4j.createFromArray(new double[][]{
                {1.0, 1.5, 2.0},
                {4.0, 4.5, 5.0},
                {7.0, 7.5, 8.0},
                {0.0, 0.0, 0.0}
        }).castTo(DataType.DOUBLE);

        runOnLane(lane, backendSubstring -> {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable in = sd.placeHolder("input", DataType.DOUBLE, rows, cols);
                SDVariable idx = sd.placeHolder("indices", DataType.INT32, 4);
                EmbeddingLookup op = new EmbeddingLookup(sd, in, idx, PartitionMode.MOD);
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
                sd.setGraphExecutionMode(lane.mode);

                Map<String, INDArray> feed = Map.of("input", input, "indices", ids);
                int settleCalls = 0;
                while (!settledIntoFastReplayPath(sd, backendSubstring)) {
                    assertTrue(settleCalls < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                            "lane " + lane + ": never reached MONOLITHIC/COMPOSITE replay after "
                                    + settleCalls + " calls; segments: " + segmentBackends(sd));
                    INDArray warm = sd.output(feed, "out").get("out");
                    assertBitExact("warm-up replay " + settleCalls, "out", expected, warm);
                    settleCalls++;
                }
                for (int i = 0; i < STEADY_STATE_RUNS; i++) {
                    INDArray result = sd.output(feed, "out").get("out");
                    assertTrue(settledIntoFastReplayPath(sd, backendSubstring),
                            "lane " + lane + ": dropped out of replay mode during steady-state settle run "
                                    + i + "; segments: " + segmentBackends(sd));
                    assertBitExact("steady-state replay " + i, "out", expected, result);
                }
            }
        });
    }

    // ------------------------------------------------------------------
    // scatter_update (deprecated IArg-encoded TAD form): per-lane parity. LegacyScatterUpdate.java
    // gives it a real SameDiff-level API, closing the gap laneParity's op.equals("scatter_update")
    // skip above documents. Its indices/dims are IArgs baked at graph-construction time
    // (LegacyScatterUpdate's own constructor), never a runtime placeholder like every other
    // scatter op in this file -- so it needs its own small case matrix rather than folding into
    // laneCases()/laneParity() above.
    //
    // Lane admission, verified against each lane's own source rather than assumed: CPU-MLIR
    // admits it via CpuScatterProgram.cpp's emitCpuScatterUpdateProgram
    // (kernelspec::emitScatterUpdateTemplate, graph/kernelspec/ScatterUpdateTemplates.h). Triton
    // admits it via TritonIRBuilder_sections.cpp's emitScatterUpdateTadSection, gated by its OWN
    // scatterUpdateTadAffordable predicate -- a different gate than the generalized ND-reshape
    // path's generalScatterOperandsForSlot, which is the gate that declines scatter_update for
    // the OTHER 9 scatter ops (see laneParity's own comment above; that decline does not apply
    // here). Vulkan admits it via VulkanSegmentRecorder.cpp's buildScatterUpdate(), which always
    // routes through the shared describeScatterUpdateTadFold contract -- there is no separate
    // non-floating hand-decoded branch.
    //
    // NVRTC/PTX rows are included below (Lane.values() auto-expands this matrix) because an
    // available lane must never be assume-skipped. JitGraphBackendCommon.cu
    // includes JitScanProgram.h and JitScatterProgram.h back to back and dispatches
    // jitGenerateScatter(...) for scatter slots the same way it dispatches jitGenerateScan(...) for
    // scan slots (JitScatterBindings.h: jitIsScatterSlot()/bindJitScatter() gate on
    // kernelspec::metaOpRow(slot)->category == KernelCategory::DATA_MOVEMENT, matching
    // scatter_update's own addTraits(OP_TRAIT_DATA_MOVEMENT) in transforms/scatter_update.cpp) --
    // the same dispatch path NvrtcKernelExprLaneParityTest/PtxKernelExprLaneParityTest already
    // prove via segmentCompiledBackend(i).contains("NVRTC"/"PTX"). If an NVRTC/PTX row fails,
    // describeScatterUpdateTadFold()/bindJitScatter() (JitScatterBindings.h) can still decline a
    // specific case via its own `reason` field; report any such decline rather than papering over
    // it with an assumeTrue(false) skip.
    // ------------------------------------------------------------------

    private static final long LR = 4, LC = 3, LK = 3;
    private static final int[] LEGACY_SCATTER_DIMS = {1};
    // Index 0 repeated (with index 2 appearing once in between): exercises the duplicate-target
    // fold chain -- emitScatterGroupApply's own read-modify-write order against real memory on
    // every duplicate entry -- the ordering question CPU-MLIR, Triton's and Vulkan's own
    // group-apply loops must all agree on.
    private static final long[] LEGACY_SCATTER_INDICES = {0, 2, 0};

    // ScatterUpdateContract.cpp's dtype gate admits every storage dtype native's
    // scatterUpdateTads instantiates (bool plus every integer/floating type, via
    // SD_COMMON_TYPES -- only string/UTF8 is declined), so every lane's own
    // applyScatterFold<Lane> instantiation (CpuScalarLane, JitScatterTextLane,
    // TritonScatterFoldLane, Vulkan's VulkanScatterLane) must fold every admitted dtype
    // identically. FLOAT/DOUBLE cover the floating lanes; HALF/BFLOAT16 cover the
    // narrower-than-compute floating lanes -- the entry-loop fold must narrow back to the real
    // 16-bit storage width after EVERY duplicate entry (row 0's two-entry chain below), not
    // once after the whole chain, to round identically to
    // helpers/cpu/scatterUpdateAndSimple.cpp's native `*target op= value`; INT32/UINT32/INT64
    // cover signed, unsigned and wide-width integer storage; BOOL covers the
    // int-promote-then-narrow lanes.
    static Stream<Arguments> legacyScatterUpdateCases() {
        List<Arguments> out = new ArrayList<>();
        for (Lane lane : Lane.values()) {
            for (int updateOp = 0; updateOp <= 6; updateOp++) {
                for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                        DataType.INT32, DataType.UINT32, DataType.INT64, DataType.BOOL)) {
                    out.add(Arguments.of(lane, updateOp, dtype));
                }
            }
        }
        return out.stream();
    }

    private static String[] buildLegacyScatterUpdate(SameDiff sd, DataType dtype, int updateOp) {
        SDVariable operand = sd.placeHolder("operand", dtype, LR, LC);
        SDVariable updates = sd.placeHolder("updates", dtype, LK, LC);
        SDVariable out = new LegacyScatterUpdate(sd, operand, updates, updateOp, LEGACY_SCATTER_DIMS,
                LEGACY_SCATTER_INDICES).outputVariable();
        return new String[]{out.name()};
    }

    private static INDArray explicitValues(DataType dtype, long[] shape, double... values) {
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    // scatterUpdateTads<T>'s fold is a raw compound assignment: `current op= value` with no
    // divide-by-zero guard for updateOp 3 (quotient, current /= value) or 5 (reverse-quotient,
    // current = value / current) on any integer-family T (BOOL included -- C++ promotes bool to
    // int before dividing). A zero divisor there is a hardware integer division trap, not a
    // guarded sd_quotient result, so every dataset below is hand-traced to keep every divisor
    // nonzero at every fold step; floating T never needs this (IEEE division by zero yields
    // Inf/NaN, not a trap), so the FLOAT/DOUBLE ramps are reused for every updateOp unchanged.
    //
    // LEGACY_SCATTER_INDICES = {0, 2, 0} groups update rows {0, 2} onto operand row 0 (applied in
    // that order: row 0's own seed, then update row 0, then update row 2) and update row 1 onto
    // operand row 2 (a single application); operand rows 1 and 3 are never targeted and pass
    // through unchanged under every updateOp.
    private static Map<String, INDArray> legacyScatterUpdateInputs(DataType dtype, int updateOp) {
        if (dtype == DataType.BOOL) {
            if (updateOp == 3) {
                // Divide: the divisor is always the "value" (update) operand. A false divisor
                // promotes to 0 and traps, and a true divisor promotes to 1, so divide is the
                // identity on the current value -- true is the only divisor BOOL can safely use,
                // which forces every fold step here to reproduce its input unchanged. That is a
                // real assertion (the divide lowering must produce that identity bit-exactly), not
                // a degenerate one, so the operand keeps its own true/false mix.
                return Map.of(
                        "operand", Nd4j.createFromArray(new boolean[]{
                                true, false, true, false, true, false, true, false, true, false, true, false})
                                .reshape(LR, LC),
                        "updates", Nd4j.createFromArray(new boolean[]{
                                true, true, true, true, true, true, true, true, true})
                                .reshape(LK, LC));
            }
            if (updateOp == 5) {
                // Reverse-divide: the divisor is the running accumulator, not the update row. Row
                // 0's chain has two entries, so BOTH the seed (first divisor) and the first
                // update (the quotient that becomes the second divisor) must promote true; row
                // 2's chain has only one entry, so only its seed needs forcing. Every other
                // value is unconstrained and alternates, so the AND-shaped result still varies.
                return Map.of(
                        "operand", Nd4j.createFromArray(new boolean[]{
                                true, true, true,       // row 0: forced true (divisor of entry 0)
                                false, true, false,     // row 1: untouched, unconstrained
                                true, true, true,       // row 2: forced true (divisor of its one entry)
                                true, false, true})      // row 3: untouched, unconstrained
                                .reshape(LR, LC),
                        "updates", Nd4j.createFromArray(new boolean[]{
                                true, true, true,        // row 0 (entry 0): forced true (next divisor)
                                true, false, true,        // row 1 (row 2's one entry): unconstrained
                                false, true, false})       // row 2 (row 0's entry 1): unconstrained
                                .reshape(LK, LC));
            }
            // add/sub/mul/rsub/assign never divide -- any truth-value mix is crash-safe.
            // Deliberately alternates so the duplicate-target fold (entries 0 and 2 both target
            // row 0) combines a true and a false row, not two identical ones.
            return Map.of(
                    "operand", Nd4j.createFromArray(new boolean[]{
                            true, false, true, false, true, false, true, false, true, false, true, false})
                            .reshape(LR, LC),
                    "updates", Nd4j.createFromArray(new boolean[]{
                            true, true, false, false, true, false, true, false, true})
                            .reshape(LK, LC));
        }
        if (dtype == DataType.INT64) {
            // Every value here exceeds 2^31 (2_147_483_648), so a lane that silently narrowed its
            // compute type to 32 bits would wrap and diverge from native's real int64 arithmetic.
            if (updateOp == 5) {
                // Reverse-divide: row 0's first entry divides a large update value by a small
                // seed, leaving a large (and therefore nonzero) quotient as the second entry's
                // divisor; row 2's single entry only needs its own (small, nonzero) seed.
                return Map.of(
                        "operand", explicitValues(dtype, new long[]{LR, LC},
                                3, 4, 5,
                                12, 13, 14,
                                6, 7, 8,
                                15, 16, 17),
                        "updates", explicitValues(dtype, new long[]{LK, LC},
                                2_147_483_900d, 2_147_483_904d, 2_147_483_910d,
                                2_147_483_999d, 2_147_483_997d, 2_147_483_995d,
                                11, 13, 17));
            }
            return Map.of(
                    "operand", explicitValues(dtype, new long[]{LR, LC},
                            2_147_483_900d, 2_147_483_901d, 2_147_483_902d,
                            2_147_483_903d, 2_147_483_904d, 2_147_483_905d,
                            2_147_483_906d, 2_147_483_907d, 2_147_483_908d,
                            2_147_483_909d, 2_147_483_910d, 2_147_483_911d),
                    "updates", explicitValues(dtype, new long[]{LK, LC}, 2, 3, 4, 5, 6, 7, 8, 9, 10));
        }
        if (dtype != DataType.FLOAT && dtype != DataType.DOUBLE
                && dtype != DataType.HALF && dtype != DataType.BFLOAT16) {
            // INT32 / UINT32.
            if (updateOp == 5) {
                // Reverse-divide: same compounding rule as the INT64 case above, scaled down so
                // it also fits UINT32's non-negative range. Row 0's first entry (90/3, 88/4,
                // 85/5) leaves a nonzero quotient (30, 22, 17) as the second entry's divisor; row
                // 2's single entry only needs its own nonzero seed.
                return Map.of(
                        "operand", explicitValues(dtype, new long[]{LR, LC},
                                3, 4, 5,
                                12, 13, 14,
                                6, 7, 8,
                                15, 16, 17),
                        "updates", explicitValues(dtype, new long[]{LK, LC},
                                90, 88, 85,
                                42, 49, 56,
                                300, 220, 170));
            }
            // The float ramp's own "updates" delta (0.3 + k*0.041) truncates to 0 for every
            // element once cast to an integer dtype, which is both a trivial add/sub and a
            // divide-by-zero for updateOp=3 -- use distinct, well-separated, non-zero integer
            // deltas instead. Safe for updateOp=3 too: every divisor here is an "updates" entry
            // (2..10), none of which are zero.
            return Map.of(
                    "operand", ramp(dtype, new long[]{LR, LC}, 5.0, 1.0),
                    "updates", ramp(dtype, new long[]{LK, LC}, 2.0, 1.0));
        }
        // FLOAT / DOUBLE / HALF / BFLOAT16: division by zero yields Inf, not a trap, so the
        // same ramp is safe for every updateOp. HALF/BFLOAT16 additionally exercise row 0's
        // two-entry duplicate chain at the narrower-than-compute storage width this op promotes
        // to FLOAT32 for (ScatterUpdateTemplates.h/TritonIRBuilder_sections.cpp), so a lane that
        // only narrowed once after the whole chain instead of after every entry would round
        // differently here than native.
        return Map.of(
                "operand", ramp(dtype, new long[]{LR, LC}, 1.0, 0.25),
                "updates", ramp(dtype, new long[]{LK, LC}, 0.3, 0.041));
    }

    @ParameterizedTest(name = "scatter_update lane={0} updateOp={1} dtype={2}")
    @MethodSource("legacyScatterUpdateCases")
    void legacyScatterUpdateLaneParity(Lane lane, int updateOp, DataType dtype) {
        runOnLane(lane, backendSubstring -> runLaneCase(sd -> buildLegacyScatterUpdate(sd, dtype, updateOp),
                legacyScatterUpdateInputs(dtype, updateOp), lane.mode, backendSubstring,
                dtype + " scatter_update updateOp=" + updateOp + " [" + backendSubstring + "]"));
    }

    // ------------------------------------------------------------------
    // Non-contiguous F-order operand/updates TAD -- pins
    // kernelspec::scatterGeneralMembership's row-major-only logical-position recovery
    // (ScatterUpdateTemplates.h) against native, on every lane. LEGACY_SCATTER_DIMS/
    // LEGACY_SCATTER_INDICES are reused unchanged (dims={1}: each TAD is one row; indices=
    // {0, 2, 0}: row 0 gets a two-entry duplicate fold, exactly like
    // legacyScatterUpdateLaneParity above) -- the only difference is that both "operand" and
    // "updates" are physically F-ordered (dup('f'), same logical shape/values as
    // legacyScatterUpdateInputs), so ScatterUpdateContract.cpp's isRowMajorContiguous declines
    // the contiguous fast path on BOTH sides and every lane must instead run the general
    // (non-contiguous) path: scatterGeneralMembership for the x-side membership/position test,
    // and the identical row-major re-linearization (emitOperandOffset on Triton, tadOffset on
    // CPU-MLIR/NVRTC-PTX) for the y-side offset.
    //
    // A prior version of scatterGeneralMembership (and of the ScatterUpdateTadFold struct that
    // fed it) carried an xFortran/yFortran flag derived from the operand's/updates' own 'c'/'f'
    // ordering and picked a column-major re-linearization weight whenever it was 'f'. Native's
    // own TAD-local position pairing (scatterUpdateAndSimple.cpp's scatterUpdateTads /
    // helpers/cuda/scatter_update.cu, both via INDEX2COORDS -- helpers/shape.h, which takes no
    // ordering flag and is always row-major, regardless of the array's real physical layout --
    // that layout is carried entirely by the separate stride array COORDS2INDEX multiplies
    // against) never varies with it, so that F-order branch silently recovered the wrong
    // within-TAD logical position whenever the operand or updates array was F-ordered. Triton
    // additionally kept its own independent inline general-path decomposition (sorting by raw,
    // possibly-negative stride and dividing with it directly) instead of driving this same
    // shared function. This case fails bit-exactness against native on any lane if either
    // regresses.
    private static Map<String, INDArray> fOrderScatterUpdateInputs(DataType dtype, int updateOp) {
        Map<String, INDArray> base = legacyScatterUpdateInputs(dtype, updateOp);
        Map<String, INDArray> fOrdered = new HashMap<>();
        base.forEach((name, value) -> fOrdered.put(name, value.dup('f')));
        return fOrdered;
    }

    static Stream<Arguments> fOrderScatterUpdateCases() {
        List<Arguments> out = new ArrayList<>();
        for (Lane lane : Lane.values()) {
            // One representative opCode (add) isolates the addressing fix from arithmetic
            // concerns already exhaustively covered, per opCode, by legacyScatterUpdateCases
            // above; FLOAT exercises the cast-up/fold/cast-down path (emitScatterEntryChain),
            // INT32 the plain-integer path, and BOOL the int-promoted path -- the same three
            // castF legs legacyScatterUpdateLaneParity's contiguous case already distinguishes.
            for (DataType dtype : List.of(DataType.FLOAT, DataType.INT32, DataType.BOOL)) {
                out.add(Arguments.of(lane, dtype));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "scatter_update F-order TAD lane={0} dtype={1}")
    @MethodSource("fOrderScatterUpdateCases")
    void legacyScatterUpdateFOrderTadLaneParity(Lane lane, DataType dtype) {
        final int updateOp = 0;
        runOnLane(lane, backendSubstring -> runLaneCase(sd -> buildLegacyScatterUpdate(sd, dtype, updateOp),
                fOrderScatterUpdateInputs(dtype, updateOp), lane.mode, backendSubstring,
                dtype + " scatter_update F-order TAD [" + backendSubstring + "]"));
    }
}
