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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBpBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmulBp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.opentest4j.TestAbortedException;

import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for the 10 PEFT (parameter-efficient fine-tuning) ops with a central KernelSpec
 * identity but no {@code MatmulExpansion} row: lora_matmul(_bp), loha_matmul(_bp),
 * lokr_matmul(_bp), dora_matmul(_bp), multi_lora_matmul(_bp). Each row is a fixed sequence of
 * CONTRACT (GEMM) steps plus ELEMENTWISE_BINARY add/multiply/divide epilogue steps (see
 * KernelSpecOpTable.cpp's own notes for each row), never a single {@code MatmulExpansion} -- so
 * none of these rows populate {@link KernelSpecLaneRowParityTest}'s {@code c.matmul} field, and
 * that generic test's own "more than 2 real contraction operands" fallback (its class javadoc's
 * "Known limitations") does not model their real multi-operand structure. No vendor implements
 * any of them as one op, so none has an eager delegation row (ADR-0184). This file is the
 * dedicated per-family coverage the KernelSpecOpTable.cpp dispatch notes call for.
 *
 * <p>Every op here chains 2-4 GEMM-shaped CONTRACTs through elementwise combine/Hadamard/
 * Kronecker/normalize steps before producing its final output(s), so -- exactly like
 * {@code matmul_bp}/{@code matmul_bp_bp} in {@link BackpropLossLaneParityTest} -- every output is
 * held to {@link MatmulContractionBound}, never raw-bit equality. Unlike the simple
 * single-CONTRACT case, each bound ({@link PeftMatmulBound}, shared with the generic
 * {@link KernelCatalogComparison} harness) is assembled by propagating an upstream GEMM's own
 * {@link MatmulContractionBound#bound} through every later step via the step's own derivative
 * (product rule for a Hadamard multiply, quotient rule for a divide, the triangle inequality for
 * an add/subtract/reduction-sum), always evaluated against an exact DOUBLE-precision reference
 * computed in this test with the SAME formula sequence the native op itself runs (confirmed
 * against each op's own generic/nn/*.cpp source, not guessed). This is the same "sum of each
 * contraction's own bound" principle {@code matmul_bp_bp}'s own test above already establishes
 * for an additive two-GEMM combine, generalized to chains and to the Hadamard/Kronecker/normalize
 * steps these ops also use.
 *
 * <p>Every case forces scaling=1.0 (the default alpha/scaling every op reads when no tArg is
 * supplied), which native's own {@code std::abs(scaling-1.0)<1e-9} branch recognizes as "no
 * extra scalar multiply" -- one fewer rounding step than the general scaling!=1 path, so this
 * bound is still a sound (if slightly generous there) upper bound for that path too.
 *
 * <p>Every KernelSpec graph-backend lane ({@link LaneUnderTest#NVRTC}, {@link LaneUnderTest#PTX},
 * {@link LaneUnderTest#TRITON}, {@link LaneUnderTest#VULKAN}) is held to parity here, pinned via
 * {@link #runLane} exactly as {@link ConvGemmLaneParityTest} pins its own {@code GEMM_LANES}.
 * NVRTC/PTX require CUDA; Triton is multi-backend ({@link LaneUnderTest#available}); Vulkan
 * requires that backend be the active executioner -- a lane the active backend cannot load skips
 * via {@link LaneUnderTest#assumptionMessage}. No lane is held to raw-bit equality for these rows.
 */
@Isolated("Changes process-wide DSP/helper switches")
class PeftMatmulLaneParityTest {

    private static Stream<DataType> dtypes() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16);
    }

    /** Every KernelSpec graph-backend lane held to parity in this file (ADR-0141), the same set
     *  {@link ConvGemmLaneParityTest}'s {@code GEMM_LANES} pins. */
    private static final LaneUnderTest[] PEFT_LANES =
            {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON, LaneUnderTest.VULKAN};

    /** dtype x {@link #PEFT_LANES} x {@code scaling in {0.5 (dyadic, exact scalar multiply),
     *  0.3 (non-dyadic, real scalar-multiply rounding)}} -- the lane matrix every new scaling
     *  test below (lora_matmul, lora_matmul_bp, loha_matmul, loha_matmul_bp) runs. */
    private static Stream<Arguments> scalingLaneCases() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16)
                .flatMap(dt -> Stream.of(PEFT_LANES)
                        .flatMap(lane -> Stream.of(0.5, 0.3).map(s -> Arguments.of(dt, lane, s))));
    }

    /** Deterministic, all-same-sign filler: avoids RNG while still varying per element. */
    private static INDArray randomish(DataType dtype, long[] shape, float base) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = base + i * 0.37f - (i % 3) * 0.11f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    private static INDArray exact(INDArray x) {
        return x.castTo(DataType.DOUBLE);
    }

    private static INDArray abs(INDArray x) {
        return Transforms.abs(x, true);
    }

    private static String[] names(SDVariable[] vars) {
        String[] n = new String[vars.length];
        for (int i = 0; i < vars.length; i++) n[i] = vars[i].name();
        return n;
    }

    private static INDArray[] fetch(SDVariable[] outs, Map<String, INDArray> out) {
        INDArray[] result = new INDArray[outs.length];
        for (int i = 0; i < outs.length; i++) result[i] = out.get(outs[i].name()).dup();
        return result;
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray[] nativeEager(Function<SameDiff, SDVariable[]> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            Map<String, INDArray> out = sd.output(Map.of(), names(outs));
            return fetch(outs, out);
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** Pins {@code build}'s graph onto {@code lane} (ADR-0141): skips via {@link
     *  LaneUnderTest#assumptionMessage} when the active backend cannot load it, applies whatever
     *  process-wide environment the lane needs to be reachable ({@link
     *  LaneUnderTest#applyEnvironment}, restored in {@code finally}), forces {@link
     *  LaneUnderTest#mode}, then runs through {@link #runPinnedLane}. */
    private static INDArray[] runLane(LaneUnderTest lane, Function<SameDiff, SDVariable[]> build, String opLabel) {
        lane.requireRunnable();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | lane.proofDiagnosticCategories())) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(lane.mode);
            return runPinnedLane(sd, outs, lane, opLabel);
        } finally {
            restoreEnvironment.run();
        }
    }

    // DELEGATE route (ADR-0141, ADR-0184): the oneDNN Graph delegation lane -- Vulkan/Triton above are
    // TRANSLATE-route lanes with an unrelated codegen path. The lane lists the ops the library implements and
    // supplies no native slot in place of one it lacks, so a graph is either lowered completely (the strict
    // GraphExecutionMode.ONEDNN runs it, every segment owned by the lane) or declined: the strict mode then fails
    // closed, and the central dispatcher runs the same graph under AUTO on another lane or natively. Each case is
    // held to the same MatmulContractionBound whichever the lane takes.

    /** A graph's outputs under oneDNN Graph, and whether the lane lowered it or declined and AUTO ran it. */
    private static final class OneDnnRun {
        /** True when the lane lowered the whole graph; false when it declined and the outputs came from AUTO. */
        final boolean lowered;
        final INDArray[] outputs;

        OneDnnRun(boolean lowered, INDArray[] outputs) {
            this.lowered = lowered;
            this.outputs = outputs;
        }

        String describe() {
            return lowered ? "lowered by the lane" : "declined by the lane, run under AUTO";
        }
    }

    private static OneDnnRun runOneDnn(Function<SameDiff, SDVariable[]> build, String opLabel) {
        // The oneDNN vendor primitives exist only in the CPU artifact built with HAVE_ONEDNN; on any
        // other backend the lane is never a candidate (multiLoraMatmulIsNotDelegatedToOneDnn's same guard).
        assumeTrue(Nd4j.getEnvironment().isCPU()
                        && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "oneDNN vendor primitives require the CPU artifact with HAVE_ONEDNN");
        RuntimeException refusal;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            try {
                return new OneDnnRun(true, runPinnedLane(sd, outs, "OneDNN", opLabel));
            } catch (TestAbortedException aborted) {
                throw aborted;
            } catch (RuntimeException failure) {
                refusal = failure;
            }
        }
        String message = failureMessage(refusal);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                opLabel + ": a graph the lane does not lower must fail closed with a lowering error, not an "
                        + "unrelated one: " + message);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            Map<String, INDArray> out = null;
            for (int call = 0; call < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS; ++call)
                out = sd.output(Map.of(), names(outs));
            return new OneDnnRun(false, fetch(outs, out));
        }
    }

    /**
     * oneDNN Graph has no logical_tensor type for DOUBLE (dnnl_graph_types.h), so no vendor op holds the operands
     * of a DOUBLE graph and the lane must decline it: the library's own dtype list decides this one dtype
     * independently of the lane's tables.
     */
    private static void assertDoubleIsDeclined(OneDnnRun run, DataType dtype, String context) {
        if (dtype == DataType.DOUBLE)
            assertFalse(run.lowered, context + ": oneDNN Graph has no f64 tensor type, so the lane cannot lower a "
                    + "DOUBLE graph");
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    /** The catalog's COVERAGE cells (verdict, cause, explanation) for opLabel's KernelSpec row. */
    private static String catalogCells(String opLabel) {
        String row = opLabel.split(" ")[0];
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
        StringBuilder cells = new StringBuilder();
        for (String line : report.split("\n")) {
            String[] fields = line.split(" ");
            if (fields.length > 2 && fields[0].equals("COVERAGE") && fields[2].equals(row))
                cells.append("\n  ").append(line);
        }
        return cells.length() == 0 ? " (no COVERAGE cells for " + row + ")" : cells.toString();
    }

    private static INDArray[] runPinnedLane(SameDiff sd, SDVariable[] outs, String lane, String opLabel) {
        sd.output(Map.of(), names(outs));
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, opLabel + " " + lane + " warmup");
        Map<String, INDArray> out;
        try {
            out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of(), names(outs)), opLabel + " " + lane);
        } catch (AssertionError e) {
            throw new AssertionError(e.getMessage() + "\nKernelSpec catalog:" + catalogCells(opLabel), e);
        }
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            assertTrue(backend != null && backend.contains(lane),
                    opLabel + ": segment " + i + " compiled by " + backend + ", expected " + lane);
        }
        return fetch(outs, out);
    }

    /**
     * {@link #runPinnedLane(SameDiff, SDVariable[], String, String)}'s KernelSpec-lane sibling:
     * {@code lane}'s own {@link LaneUnderTest#assertEmittedInLane} is the ran-in-lane proof here,
     * never a {@code segmentCompiledBackend(i).contains(...)} check -- {@link LaneUnderTest#VULKAN}
     * carries no such tag at all (see that enum's class javadoc), so a string-contains check is
     * silently vacuous for it. {@code opLabel} doubles as the audit's {@code opName} (every
     * PEFT_LANES call site below passes a bare op name, exactly {@link #catalogCells}'s own
     * {@code opLabel.split(" ")[0]} row derivation).
     */
    private static INDArray[] runPinnedLane(SameDiff sd, SDVariable[] outs, LaneUnderTest lane, String opLabel) {
        sd.output(Map.of(), names(outs));
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, opLabel + " " + lane + " warmup");
        Map<String, INDArray> out;
        try {
            out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of(), names(outs)), opLabel + " " + lane);
        } catch (AssertionError e) {
            throw new AssertionError(e.getMessage() + "\nKernelSpec catalog:" + catalogCells(opLabel), e);
        }
        lane.assertEmittedInLane(handle, opLabel.split(" ")[0], DspDiagnostics.getJsonReport(),
                opLabel + " " + lane);
        return fetch(outs, out);
    }

    // ======================================================================
    // 1. lora_matmul -- output = input@weight^T + (input@loraA^T)@loraB^T
    //    (lora_matmul.cpp:37-152, scaling=1.0, transposeWeight=true defaults)
    // ======================================================================

    private static final long LM_B = 4, LM_K = 5, LM_N = 3, LM_R = 2;

    private static SDVariable[] loraMatmulOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_N, LM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        return new LoraMatMul(sd, input, weight, loraA, loraB, 1.0).outputVariables();
    }

    @ParameterizedTest(name = "lora_matmul {0} lane={1}")
    @MethodSource("laneCases")
    void loraMatmulLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> loraMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> loraMatmulOutputs(sd, dtype), "lora_matmul");
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray bound = PeftMatmulBound.loraMatmul(input, weight, loraA, loraB, 1.0, true,
                MatmulContractionBound.unitRoundoff(dtype))[0];
        MatmulContractionBound.assertWithin("lora_matmul " + lane + " dtype=" + dtype, expected[0], actual[0], bound);
    }

    // transposeWeight=false: weight is physically [in_features,out_features] = [LM_K,LM_N]
    // (lora_matmul.cpp:63, outFeatures = weight->sizeAt(1) when !transposeWeight), so base =
    // input@weight with NO transpose (lora_matmul.cpp:91-96) -- everything else (temp1/loraOut)
    // is transposeWeight-independent. ADR-0156 v3's kLoraMatmulGraph (impl/RowGraph.cpp) reads
    // this flag as PARENT_BARG(0) into the base GEMM node's transRight iArg, so this case is the
    // dedicated coverage for that binding, not merely a repeat of the transposeWeight=true cases
    // above.
    private static SDVariable[] loraMatmulTransposeFalseOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_K, LM_N}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        return new LoraMatMul(sd, input, weight, loraA, loraB, 1.0, false).outputVariables();
    }

    @ParameterizedTest(name = "lora_matmul transposeWeight=false {1} {0}")
    @MethodSource("laneCases")
    void loraMatmulTransposeFalseLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> loraMatmulTransposeFalseOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> loraMatmulTransposeFalseOutputs(sd, dtype), "lora_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_K, LM_N}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray bound = PeftMatmulBound.loraMatmul(input, weight, loraA, loraB, 1.0, false, u)[0];
        MatmulContractionBound.assertWithin("lora_matmul transposeWeight=false " + lane + " dtype=" + dtype,
                expected[0], actual[0], bound);
    }

    // LM3_BOUTER * LM3_S == LM_B: a rank-3 [B_outer,S,K] input folds to the same [LM_B,LM_K] row
    // count the native op's leading-dimension fold produces, so randomish's flat,
    // shape-independent fill (Nd4j.createFromArray(data).reshape(shape)) makes the rank-3 input's
    // underlying buffer byte-identical to the plain rank-2 LM_B/LM_K one -- the fold is exactly a
    // 'c'-order reshape of leading dims, never a copy with reordering.
    private static final long LM3_BOUTER = 2, LM3_S = 2;

    private static SDVariable[] loraMatmulRank3Outputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM3_BOUTER, LM3_S, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_N, LM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        return new LoraMatMul(sd, input, weight, loraA, loraB, 1.0).outputVariables();
    }

    /**
     * lora_matmul admitting a rank-3 [B_outer,S,K] input (Issue 4): the native op folds it to 2D
     * [B_outer*S,K] before running the same base-GEMM + LoRA-GEMM chain rank-2 already uses, so
     * the rank-2 {@link PeftMatmulBound#loraMatmul} applies unchanged once both sides'
     * [LM3_BOUTER,LM3_S,LM_N] output is folded back to [LM_B,LM_N] for comparison.
     */
    @ParameterizedTest(name = "lora_matmul rank3 OneDNN {0}")
    @MethodSource("dtypes")
    void loraMatmulRank3OneDnnLaneParity(DataType dtype) {
        INDArray[] expected = nativeEager(sd -> loraMatmulRank3Outputs(sd, dtype));
        OneDnnRun run = runOneDnn(sd -> loraMatmulRank3Outputs(sd, dtype), "lora_matmul");
        assertDoubleIsDeclined(run, dtype, "lora_matmul rank3 OneDNN");
        INDArray[] actual = run.outputs;
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray bound = PeftMatmulBound.loraMatmul(input, weight, loraA, loraB, 1.0, true,
                MatmulContractionBound.unitRoundoff(dtype))[0];
        INDArray expectedFolded = expected[0].reshape('c', LM_B, LM_N);
        INDArray actualFolded = actual[0].reshape('c', LM_B, LM_N);
        MatmulContractionBound.assertWithin("lora_matmul rank3 OneDNN dtype=" + dtype + " (" + run.describe() + ")",
                expectedFolded, actualFolded, bound);
    }

    private static SDVariable[] loraMatmulScalingOutputs(SameDiff sd, DataType dtype, double scaling) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_N, LM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        return new LoraMatMul(sd, input, weight, loraA, loraB, scaling).outputVariables();
    }

    /**
     * lora_matmul with scaling != 1.0 (1.0 is special-cased in lora_matmul.cpp's combine step to
     * skip applyScalar(Multiply, scaling) entirely -- the case every other lora_matmul test in
     * this file already exercises). output = base + fl(scaling * L), L = (input@loraA^T)@loraB^T;
     * {@link PeftMatmulBound#loraMatmul} derives the extra rounding the explicit scalar multiply
     * introduces.
     */
    @ParameterizedTest(name = "lora_matmul scaling={2} {1} {0}")
    @MethodSource("scalingLaneCases")
    void loraMatmulScalingLaneParity(DataType dtype, LaneUnderTest lane, double scaling) {
        INDArray[] expected = nativeEager(sd -> loraMatmulScalingOutputs(sd, dtype, scaling));
        INDArray[] actual = runLane(lane, sd -> loraMatmulScalingOutputs(sd, dtype, scaling), "lora_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray bound = PeftMatmulBound.loraMatmul(input, weight, loraA, loraB, scaling, true, u)[0];
        MatmulContractionBound.assertWithin("lora_matmul scaling=" + scaling + " " + lane + " dtype=" + dtype,
                expected[0], actual[0], bound);
    }

    // ======================================================================
    // 2. lora_matmul_bp (lora_matmul.cpp:187-349):
    //    dLdInput = dLdOut@weight + (dLdOut@loraB)@loraA
    //    dLdWeight = dLdOut^T@input
    //    dLdLoraA = temp^T@input, temp = dLdOut@loraB
    //    dLdLoraB = dLdOut^T@temp1, temp1 = input@loraA^T
    // ======================================================================

    private static SDVariable[] loraMatmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_N, LM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LM_B, LM_N}, 0.5f));
        return new LoraMatMulBp(sd, input, weight, loraA, loraB, dLdOut, 1.0).outputVariables();
    }

    @ParameterizedTest(name = "lora_matmul_bp {0} lane={1}")
    @MethodSource("loraMatmulBpCases")
    void loraMatmulBpLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> loraMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> loraMatmulBpOutputs(sd, dtype), "lora_matmul_bp");
        String ctx = "lora_matmul_bp " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray dLdOut = randomish(dtype, new long[]{LM_B, LM_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.loraMatmulBackward(input, weight, loraA, loraB, dLdOut, 1.0, true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
    }

    private static Stream<Arguments> loraMatmulBpCases() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16)
                .flatMap(dt -> Stream.of(PEFT_LANES).map(lane -> Arguments.of(dt, lane)));
    }

    /** The narrow floating storages OpenVINO holds rounded through a FLOAT carrier (OpenVinoKernelExprLane.cpp's
     *  holdsRoundedOutput for every narrow float row storage). */
    private static Stream<DataType> narrowFloatDtypes() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16);
    }

    /**
     * A staged program's held-wide question is asked of the writer of each output (RowDispatchTemplates.h
     * outputStoreOf). lora_matmul's only output is stored by a reshape row-call part (kLoraMatmulGraph's last node,
     * impl/RowGraph.cpp), which narrows to its storage inside the island like any MAP output. OpenVINO holds a HALF or
     * BFLOAT16 output rounded through a FLOAT carrier, so the lane asks this question of every such output: a row-call
     * writer needs no held-wide proof, and a GEMM writer gets the contraction's proof. The row must run in the lane
     * ({@link LaneUnderTest#assertEmittedInLane}) and stay within the same {@link PeftMatmulBound} every lane is held to.
     */
    @ParameterizedTest(name = "lora_matmul OpenVINO {0}")
    @MethodSource("narrowFloatDtypes")
    void loraMatmulOpenVinoNarrowFloatParity(DataType dtype) {
        INDArray[] expected = nativeEager(sd -> loraMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(LaneUnderTest.OPENVINO, sd -> loraMatmulOutputs(sd, dtype), "lora_matmul");
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray bound = PeftMatmulBound.loraMatmul(input, weight, loraA, loraB, 1.0, true,
                MatmulContractionBound.unitRoundoff(dtype))[0];
        MatmulContractionBound.assertWithin("lora_matmul OPENVINO dtype=" + dtype, expected[0], actual[0], bound);
    }

    /**
     * lora_matmul_bp's four outputs are stored by GEMM parts and row-call parts alike (kLoraMatmulBackwardGraph):
     * both answers of outputStoreOf in one program, each output judged by its own writer, on OpenVINO's rounded
     * HALF / BFLOAT16 outputs.
     */
    @ParameterizedTest(name = "lora_matmul_bp OpenVINO {0}")
    @MethodSource("narrowFloatDtypes")
    void loraMatmulBpOpenVinoNarrowFloatParity(DataType dtype) {
        INDArray[] expected = nativeEager(sd -> loraMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(LaneUnderTest.OPENVINO, sd -> loraMatmulBpOutputs(sd, dtype), "lora_matmul_bp");
        String ctx = "lora_matmul_bp OPENVINO dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray dLdOut = randomish(dtype, new long[]{LM_B, LM_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.loraMatmulBackward(input, weight, loraA, loraB, dLdOut, 1.0, true, u);
        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
    }

    private static SDVariable[] loraMatmulBpScalingOutputs(SameDiff sd, DataType dtype, double scaling) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_N, LM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LM_B, LM_N}, 0.5f));
        return new LoraMatMulBp(sd, input, weight, loraA, loraB, dLdOut, scaling).outputVariables();
    }

    /**
     * lora_matmul_bp with scaling != 1.0: unlike the forward, lora_matmul_bp's
     * applyScalar(Multiply, scaling) on dLdInputLora2d/dLdLoraA/dLdLoraB (lora_matmul.cpp:296,309,332)
     * runs UNCONDITIONALLY (no scaling==1.0 skip there) -- but multiplying by exactly 1.0 is itself
     * an exact IEEE754 operation, so every scaling==1.0 case elsewhere in this file is unaffected;
     * only a real {@code scaling} (0.5 and the non-dyadic 0.3) needs the extra scalar-multiply
     * rounding {@link PeftMatmulBound#loraMatmulBackward} derives. dLdWeight never carries scaling
     * at all (lora_matmul.cpp never multiplies it), so its bound is exactly the unscaled dWeightBound
     * {@link #loraMatmulBpLaneParity} already uses.
     */
    @ParameterizedTest(name = "lora_matmul_bp scaling={2} {1} {0}")
    @MethodSource("scalingLaneCases")
    void loraMatmulBpScalingLaneParity(DataType dtype, LaneUnderTest lane, double scaling) {
        INDArray[] expected = nativeEager(sd -> loraMatmulBpScalingOutputs(sd, dtype, scaling));
        INDArray[] actual = runLane(lane, sd -> loraMatmulBpScalingOutputs(sd, dtype, scaling), "lora_matmul_bp");
        String ctx = "lora_matmul_bp scaling=" + scaling + " " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_N, LM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray dLdOut = randomish(dtype, new long[]{LM_B, LM_N}, 0.5f);
        INDArray[] bounds =
                PeftMatmulBound.loraMatmulBackward(input, weight, loraA, loraB, dLdOut, scaling, true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
    }

    // transposeWeight=false: weight is physically [in_features,out_features] (lora_matmul.cpp:63,
    // 214). dLdInput's BASE term reads weight^T via an explicit view-transpose
    // (lora_matmul.cpp:245-253 -- transposeY=true below). dLdWeight is NOT a transpose of the
    // transposeWeight=true GEMM's result: it is a genuinely independent GEMM with
    // swapped/guarded operands, input^T@dLdOut instead of dLdOut^T@input (lora_matmul.cpp:266-274)
    // -- (A^T@B)^T == B^T@A makes the two numerically identical, but the lane computes this branch
    // through its own guarded-operand RowGraph node, not a transpose node, so this is real
    // coverage of that swap, not a restatement of the transposeWeight=true case. The LoRA path
    // (temp/dLdInputLora/dLdLoraA/dLdLoraB) never touches weight, so those bounds are unchanged
    // from loraMatmulBpLaneParity's own (scaling=1.0 here, kept isolated from the scaling cases
    // above).
    private static SDVariable[] loraMatmulBpTransposeFalseOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LM_B, LM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LM_K, LM_N}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{LM_R, LM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{LM_N, LM_R}, 0.4f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LM_B, LM_N}, 0.5f));
        return new LoraMatMulBp(sd, input, weight, loraA, loraB, dLdOut, 1.0, false).outputVariables();
    }

    @ParameterizedTest(name = "lora_matmul_bp transposeWeight=false {1} {0}")
    @MethodSource("loraMatmulBpCases")
    void loraMatmulBpTransposeFalseLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> loraMatmulBpTransposeFalseOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> loraMatmulBpTransposeFalseOutputs(sd, dtype), "lora_matmul_bp");
        String ctx = "lora_matmul_bp transposeWeight=false " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LM_B, LM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LM_K, LM_N}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{LM_R, LM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{LM_N, LM_R}, 0.4f);
        INDArray dLdOut = randomish(dtype, new long[]{LM_B, LM_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.loraMatmulBackward(input, weight, loraA, loraB, dLdOut, 1.0, false, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
    }

    // ======================================================================
    // 3. loha_matmul -- output = input@weight^T + input@lohaDelta^T,
    //    lohaDelta = (lohaB1@lohaA1) ⊙ (lohaB2@lohaA2)  (loha_matmul.cpp:37-124)
    // ======================================================================

    private static final long LH_B = 4, LH_K = 5, LH_N = 3, LH_DIM = 2;

    private static SDVariable[] lohaMatmulOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_N, LH_K}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        return new LohaMatMul(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, 1.0).outputVariables();
    }

    @ParameterizedTest(name = "loha_matmul {0} lane={1}")
    @MethodSource("laneCases")
    void lohaMatmulLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulOutputs(sd, dtype), "loha_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_N, LH_K}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray bound =
                PeftMatmulBound.lohaMatmul(input, weight, lohaA1, lohaB1, lohaA2, lohaB2, 1.0, true, u)[0];
        MatmulContractionBound.assertWithin("loha_matmul " + lane + " dtype=" + dtype, expected[0], actual[0], bound);
    }

    // transposeWeight=false: weight is physically [in_features,out_features] = [LH_K,LH_N]
    // (loha_matmul.cpp:70-71), so base = input@weight with NO transpose. ADR-0156 v3's
    // kLohaMatmulGraph (impl/RowGraph.cpp) reads this flag into the base GEMM node's transRight
    // iArg the same way kLoraMatmulGraph does.
    private static SDVariable[] lohaMatmulTransposeFalseOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_K, LH_N}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        return new LohaMatMul(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, 1.0, false).outputVariables();
    }

    @ParameterizedTest(name = "loha_matmul transposeWeight=false {1} {0}")
    @MethodSource("laneCases")
    void lohaMatmulTransposeFalseLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulTransposeFalseOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulTransposeFalseOutputs(sd, dtype), "loha_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_K, LH_N}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray bound =
                PeftMatmulBound.lohaMatmul(input, weight, lohaA1, lohaB1, lohaA2, lohaB2, 1.0, false, u)[0];
        MatmulContractionBound.assertWithin("loha_matmul transposeWeight=false " + lane + " dtype=" + dtype,
                expected[0], actual[0], bound);
    }

    private static SDVariable[] lohaMatmulScalingOutputs(SameDiff sd, DataType dtype, double scaling) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_N, LH_K}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        return new LohaMatMul(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, scaling).outputVariables();
    }

    /**
     * loha_matmul with scaling != 1.0 -- the same applyScalar(Multiply, scaling)-skipped-at-exactly
     * -1.0 combine step as lora_matmul (loha_matmul.cpp:106-115), so {@link
     * PeftMatmulBound#lohaMatmul} applies the scalar-multiply rounding to the loha contribution
     * exactly the way {@link #loraMatmulScalingLaneParity} applies it to the lora contribution.
     */
    @ParameterizedTest(name = "loha_matmul scaling={2} {1} {0}")
    @MethodSource("scalingLaneCases")
    void lohaMatmulScalingLaneParity(DataType dtype, LaneUnderTest lane, double scaling) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulScalingOutputs(sd, dtype, scaling));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulScalingOutputs(sd, dtype, scaling), "loha_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_N, LH_K}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray bound =
                PeftMatmulBound.lohaMatmul(input, weight, lohaA1, lohaB1, lohaA2, lohaB2, scaling, true, u)[0];
        MatmulContractionBound.assertWithin("loha_matmul scaling=" + scaling + " " + lane + " dtype=" + dtype,
                expected[0], actual[0], bound);
    }

    // ======================================================================
    // 4. loha_matmul_bp (loha_matmul.cpp:149-284):
    //    dLdInput = dLdOut@weight + dLdOut@lohaDelta
    //    dLdWeight = dLdOutTimesInput, dLdOutTimesInput = dLdOut^T@input
    //    gradProd1 = dLdOutTimesInput ⊙ prod2, gradProd2 = dLdOutTimesInput ⊙ prod1
    //    dLdLohaA1 = lohaB1^T@gradProd1, dLdLohaB1 = gradProd1@lohaA1^T
    //    dLdLohaA2 = lohaB2^T@gradProd2, dLdLohaB2 = gradProd2@lohaA2^T
    // ======================================================================

    private static SDVariable[] lohaMatmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_N, LH_K}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LH_B, LH_N}, 0.7f));
        return new LohaMatMulBp(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut, 1.0).outputVariables();
    }

    @ParameterizedTest(name = "loha_matmul_bp {0} lane={1}")
    @MethodSource("laneCases")
    void lohaMatmulBpLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulBpOutputs(sd, dtype), "loha_matmul_bp");
        String ctx = "loha_matmul_bp " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_N, LH_K}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray dLdOut = randomish(dtype, new long[]{LH_B, LH_N}, 0.7f);
        INDArray[] bounds = PeftMatmulBound.lohaMatmulBackward(input, weight, lohaA1, lohaB1, lohaA2, lohaB2,
                dLdOut, 1.0, true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLohaA1)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLohaB1)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdLohaA2)", expected[4], actual[4], bounds[4]);
        MatmulContractionBound.assertWithin(ctx + " output#5 (dLdLohaB2)", expected[5], actual[5], bounds[5]);
    }

    private static Stream<Arguments> laneCases() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16)
                .flatMap(dt -> Stream.of(PEFT_LANES).map(lane -> Arguments.of(dt, lane)));
    }

    private static SDVariable[] lohaMatmulBpScalingOutputs(SameDiff sd, DataType dtype, double scaling) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_N, LH_K}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LH_B, LH_N}, 0.7f));
        return new LohaMatMulBp(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut, scaling).outputVariables();
    }

    /**
     * loha_matmul_bp with scaling != 1.0. Unlike lora_matmul_bp (where scaling is the LAST step on
     * a finished gradient, {@link #loraMatmulBpScalingLaneParity}), loha_matmul_bp's
     * applyScalar(Multiply, scaling) lands on the INTERMEDIATE gradProd1/gradProd2
     * (loha_matmul.cpp:242,244), which THEN each feed one more exact-weight GEMM
     * (dLdLohaA1=B1^T@gradProd1, dLdLohaB1=gradProd1@A1^T, symmetrically for A2/B2). So the scaled
     * quantity's own error ({@link PeftMatmulBound#lohaMatmulBackward}'s scaled-bound step on the unscaled gradProd1/2 bound) is
     * propagated through that further GEMM exactly the way {@link #lohaMatmulBpLaneParity} already
     * propagates dLdOutTimesInput's error through gradProd1/2 -- one more link added to the same
     * chain, using the scaled value (gradProd*Scaled's own exact double-precision value) as the
     * GEMM's own rounding term's operand. dLdInput's lora-style term is scaled the same (last-step)
     * way lora_matmul_bp's dLdInput is. dLdWeight is never scaled either way.
     */
    @ParameterizedTest(name = "loha_matmul_bp scaling={2} {1} {0}")
    @MethodSource("scalingLaneCases")
    void lohaMatmulBpScalingLaneParity(DataType dtype, LaneUnderTest lane, double scaling) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulBpScalingOutputs(sd, dtype, scaling));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulBpScalingOutputs(sd, dtype, scaling), "loha_matmul_bp");
        String ctx = "loha_matmul_bp scaling=" + scaling + " " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_N, LH_K}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray dLdOut = randomish(dtype, new long[]{LH_B, LH_N}, 0.7f);
        INDArray[] bounds = PeftMatmulBound.lohaMatmulBackward(input, weight, lohaA1, lohaB1, lohaA2, lohaB2,
                dLdOut, scaling, true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLohaA1)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLohaB1)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdLohaA2)", expected[4], actual[4], bounds[4]);
        MatmulContractionBound.assertWithin(ctx + " output#5 (dLdLohaB2)", expected[5], actual[5], bounds[5]);
    }

    // transposeWeight=false: weight is physically [in_features,out_features] (loha_matmul.cpp:71,
    // 174). dLdInput's BASE term uses transposeB=1 (loha_matmul.cpp:201 -- transposeY=true below).
    // dLdWeight is, unlike lora_matmul_bp, a PURE TRANSPOSE of the SAME already-computed
    // dLdOutTimesInput (loha_matmul.cpp:233-239: dLdOutTimesInputT = dLdOutTimesInput->transpose())
    // -- transpose() is an exact view/strided-copy with no floating-point rounding, so its bound is
    // exactly dotiBound's own entries at the transposed position, not a fresh GEMM bound.
    // gradProd1/gradProd2 and the four LoHa-component gradients never touch weight, so those bounds
    // (and dLdInput's own loha-term) are unchanged from lohaMatmulBpLaneParity's own.
    private static SDVariable[] lohaMatmulBpTransposeFalseOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LH_B, LH_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LH_K, LH_N}, 0.2f));
        SDVariable lohaA1 = sd.constant("lohaA1", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f));
        SDVariable lohaB1 = sd.constant("lohaB1", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f));
        SDVariable lohaA2 = sd.constant("lohaA2", randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f));
        SDVariable lohaB2 = sd.constant("lohaB2", randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LH_B, LH_N}, 0.7f));
        return new LohaMatMulBp(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut, 1.0, false)
                .outputVariables();
    }

    @ParameterizedTest(name = "loha_matmul_bp transposeWeight=false {1} {0}")
    @MethodSource("laneCases")
    void lohaMatmulBpTransposeFalseLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lohaMatmulBpTransposeFalseOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lohaMatmulBpTransposeFalseOutputs(sd, dtype), "loha_matmul_bp");
        String ctx = "loha_matmul_bp transposeWeight=false " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LH_B, LH_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LH_K, LH_N}, 0.2f);
        INDArray lohaA1 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.3f);
        INDArray lohaB1 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.4f);
        INDArray lohaA2 = randomish(dtype, new long[]{LH_DIM, LH_K}, 0.5f);
        INDArray lohaB2 = randomish(dtype, new long[]{LH_N, LH_DIM}, 0.6f);
        INDArray dLdOut = randomish(dtype, new long[]{LH_B, LH_N}, 0.7f);
        INDArray[] bounds = PeftMatmulBound.lohaMatmulBackward(input, weight, lohaA1, lohaB1, lohaA2, lohaB2,
                dLdOut, 1.0, false, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLohaA1)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLohaB1)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdLohaA2)", expected[4], actual[4], bounds[4]);
        MatmulContractionBound.assertWithin(ctx + " output#5 (dLdLohaB2)", expected[5], actual[5], bounds[5]);
    }

    // ======================================================================
    // 5. lokr_matmul -- output = input@weight^T + input@lokrDelta^T,
    //    lokrDelta = reshape(permute(reshape(lokrC,[f1,f2,1,1]) * reshape(ba,[1,1,d1,d2]),
    //                [0,2,1,3]), [outFeatures,inFeatures]), ba = lokrB@lokrA
    //    (lokr_matmul.cpp:37-135)
    // ======================================================================

    private static final long LK_B = 4, LK_F1 = 2, LK_F2 = 2, LK_D1 = 2, LK_D2 = 2, LK_DIM = 2;
    private static final long LK_N = LK_F1 * LK_D1, LK_K = LK_F2 * LK_D2;

    private static SDVariable[] lokrMatmulOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LK_B, LK_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LK_N, LK_K}, 0.2f));
        SDVariable lokrC = sd.constant("lokrC", randomish(dtype, new long[]{LK_F1, LK_F2}, 0.3f));
        SDVariable lokrA = sd.constant("lokrA", randomish(dtype, new long[]{LK_DIM, LK_D2}, 0.4f));
        SDVariable lokrB = sd.constant("lokrB", randomish(dtype, new long[]{LK_D1, LK_DIM}, 0.5f));
        return new LokrMatMul(sd, input, weight, lokrC, lokrA, lokrB, 1.0, (int) LK_F1, (int) LK_F2)
                .outputVariables();
    }

    @ParameterizedTest(name = "lokr_matmul {0} lane={1}")
    @MethodSource("laneCases")
    void lokrMatmulLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lokrMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lokrMatmulOutputs(sd, dtype), "lokr_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LK_B, LK_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LK_N, LK_K}, 0.2f);
        INDArray lokrC = randomish(dtype, new long[]{LK_F1, LK_F2}, 0.3f);
        INDArray lokrA = randomish(dtype, new long[]{LK_DIM, LK_D2}, 0.4f);
        INDArray lokrB = randomish(dtype, new long[]{LK_D1, LK_DIM}, 0.5f);
        INDArray bound = PeftMatmulBound.lokrMatmul(input, weight, lokrC, lokrA, lokrB, 1.0, true, u)[0];
        MatmulContractionBound.assertWithin("lokr_matmul " + lane + " dtype=" + dtype, expected[0], actual[0], bound);
    }

    // Second, non-square shape (N=6 != K=4 != B=5, all distinct) for forced-compiled-lane
    // coverage: lokr_matmul's own square default shape above (N=K=4) cannot by itself prove
    // the addressing generalizes off that coincidence.
    private static final long LK2_B = 5, LK2_F1 = 3, LK2_F2 = 2, LK2_D1 = 2, LK2_D2 = 2, LK2_DIM = 2;
    private static final long LK2_N = LK2_F1 * LK2_D1, LK2_K = LK2_F2 * LK2_D2;

    private static SDVariable[] lokrMatmulOutputs2(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LK2_B, LK2_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LK2_N, LK2_K}, 0.2f));
        SDVariable lokrC = sd.constant("lokrC", randomish(dtype, new long[]{LK2_F1, LK2_F2}, 0.3f));
        SDVariable lokrA = sd.constant("lokrA", randomish(dtype, new long[]{LK2_DIM, LK2_D2}, 0.4f));
        SDVariable lokrB = sd.constant("lokrB", randomish(dtype, new long[]{LK2_D1, LK2_DIM}, 0.5f));
        return new LokrMatMul(sd, input, weight, lokrC, lokrA, lokrB, 1.0, (int) LK2_F1, (int) LK2_F2)
                .outputVariables();
    }

    @ParameterizedTest(name = "lokr_matmul nonSquare {0} lane={1}")
    @MethodSource("laneCases")
    void lokrMatmulLaneParityNonSquare(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lokrMatmulOutputs2(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lokrMatmulOutputs2(sd, dtype), "lokr_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LK2_B, LK2_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LK2_N, LK2_K}, 0.2f);
        INDArray lokrC = randomish(dtype, new long[]{LK2_F1, LK2_F2}, 0.3f);
        INDArray lokrA = randomish(dtype, new long[]{LK2_DIM, LK2_D2}, 0.4f);
        INDArray lokrB = randomish(dtype, new long[]{LK2_D1, LK2_DIM}, 0.5f);
        INDArray bound = PeftMatmulBound.lokrMatmul(input, weight, lokrC, lokrA, lokrB, 1.0, true, u)[0];
        MatmulContractionBound.assertWithin("lokr_matmul nonSquare " + lane + " dtype=" + dtype, expected[0],
                actual[0], bound);
    }

    // G18/ADR-0141: lokr_matmul's two-sided-broadcast Kronecker step (cView[f1,1,f2,1] *
    // baView[1,d1,1,d2]) needs a oneDNN binary primitive mapping that admits broadcast on
    // either source (oneDNN's binary primitive documents broadcast on either source,
    // doc/primitives/binary.md), not only a FULL-left/BROADCAST-right pair. This case runs the
    // graph under the strict oneDNN mode, so whatever the lane lowers of that step is held to the
    // contraction bound here instead of only ever running through a lane Vulkan/Triton above
    // already cover; a step the lane does not list (ADR-0184) is declined and AUTO runs it.
    @ParameterizedTest(name = "lokr_matmul OneDNN {0}")
    @MethodSource("dtypes")
    void lokrMatmulOneDnnLaneParity(DataType dtype) {
        INDArray[] expected = nativeEager(sd -> lokrMatmulOutputs(sd, dtype));
        OneDnnRun run = runOneDnn(sd -> lokrMatmulOutputs(sd, dtype), "lokr_matmul");
        assertDoubleIsDeclined(run, dtype, "lokr_matmul OneDNN");
        INDArray[] actual = run.outputs;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LK_B, LK_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LK_N, LK_K}, 0.2f);
        INDArray lokrC = randomish(dtype, new long[]{LK_F1, LK_F2}, 0.3f);
        INDArray lokrA = randomish(dtype, new long[]{LK_DIM, LK_D2}, 0.4f);
        INDArray lokrB = randomish(dtype, new long[]{LK_D1, LK_DIM}, 0.5f);
        INDArray bound = PeftMatmulBound.lokrMatmul(input, weight, lokrC, lokrA, lokrB, 1.0, true, u)[0];
        MatmulContractionBound.assertWithin("lokr_matmul OneDNN dtype=" + dtype + " (" + run.describe() + ")",
                expected[0], actual[0], bound);
    }

    // ======================================================================
    // 6. lokr_matmul_bp (lokr_matmul.cpp:160-313):
    //    dLdInput = dLdOut@weight + dLdOut@lokrDelta
    //    dLdWeight = dLdOut^T@input = dLdLokrDelta (same formula, transposeWeight branch)
    //    dLdKronecker = undo-permute(reshape(dLdLokrDelta))
    //    dLdBa = sum_{f1,f2}(dLdKronecker * lokrC); dLdLokrC = sum_{d1,d2}(dLdKronecker * ba)
    //    dLdLokrB = dLdBa@lokrA^T; dLdLokrA = lokrB^T@dLdBa
    // ======================================================================

    private static SDVariable[] lokrMatmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LK_B, LK_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LK_N, LK_K}, 0.2f));
        SDVariable lokrC = sd.constant("lokrC", randomish(dtype, new long[]{LK_F1, LK_F2}, 0.3f));
        SDVariable lokrA = sd.constant("lokrA", randomish(dtype, new long[]{LK_DIM, LK_D2}, 0.4f));
        SDVariable lokrB = sd.constant("lokrB", randomish(dtype, new long[]{LK_D1, LK_DIM}, 0.5f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LK_B, LK_N}, 0.6f));
        return new LokrMatMulBp(sd, input, weight, lokrC, lokrA, lokrB, dLdOut, 1.0, (int) LK_F1, (int) LK_F2)
                .outputVariables();
    }

    @ParameterizedTest(name = "lokr_matmul_bp {0} lane={1}")
    @MethodSource("laneCases")
    void lokrMatmulBpLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lokrMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lokrMatmulBpOutputs(sd, dtype), "lokr_matmul_bp");
        String ctx = "lokr_matmul_bp " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LK_B, LK_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LK_N, LK_K}, 0.2f);
        INDArray lokrC = randomish(dtype, new long[]{LK_F1, LK_F2}, 0.3f);
        INDArray lokrA = randomish(dtype, new long[]{LK_DIM, LK_D2}, 0.4f);
        INDArray lokrB = randomish(dtype, new long[]{LK_D1, LK_DIM}, 0.5f);
        INDArray dLdOut = randomish(dtype, new long[]{LK_B, LK_N}, 0.6f);
        INDArray[] bounds = PeftMatmulBound.lokrMatmulBackward(input, weight, lokrC, lokrA, lokrB, dLdOut, 1.0,
                true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLokrC)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLokrA)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdLokrB)", expected[4], actual[4], bounds[4]);
    }

    // Second, non-square shape (reusing LK2_* from lokr_matmul's own non-square coverage above)
    // for forced-compiled-lane coverage.
    private static SDVariable[] lokrMatmulBpOutputs2(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{LK2_B, LK2_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{LK2_N, LK2_K}, 0.2f));
        SDVariable lokrC = sd.constant("lokrC", randomish(dtype, new long[]{LK2_F1, LK2_F2}, 0.3f));
        SDVariable lokrA = sd.constant("lokrA", randomish(dtype, new long[]{LK2_DIM, LK2_D2}, 0.4f));
        SDVariable lokrB = sd.constant("lokrB", randomish(dtype, new long[]{LK2_D1, LK2_DIM}, 0.5f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{LK2_B, LK2_N}, 0.6f));
        return new LokrMatMulBp(sd, input, weight, lokrC, lokrA, lokrB, dLdOut, 1.0, (int) LK2_F1, (int) LK2_F2)
                .outputVariables();
    }

    @ParameterizedTest(name = "lokr_matmul_bp nonSquare {0} lane={1}")
    @MethodSource("laneCases")
    void lokrMatmulBpLaneParityNonSquare(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> lokrMatmulBpOutputs2(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> lokrMatmulBpOutputs2(sd, dtype), "lokr_matmul_bp");
        String ctx = "lokr_matmul_bp nonSquare " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{LK2_B, LK2_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{LK2_N, LK2_K}, 0.2f);
        INDArray lokrC = randomish(dtype, new long[]{LK2_F1, LK2_F2}, 0.3f);
        INDArray lokrA = randomish(dtype, new long[]{LK2_DIM, LK2_D2}, 0.4f);
        INDArray lokrB = randomish(dtype, new long[]{LK2_D1, LK2_DIM}, 0.5f);
        INDArray dLdOut = randomish(dtype, new long[]{LK2_B, LK2_N}, 0.6f);
        INDArray[] bounds = PeftMatmulBound.lokrMatmulBackward(input, weight, lokrC, lokrA, lokrB, dLdOut, 1.0,
                true, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLokrC)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLokrA)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdLokrB)", expected[4], actual[4], bounds[4]);
    }

    // ======================================================================
    // 7. dora_matmul -- output = input@finalWeight^T, finalWeight = direction*magnitude,
    //    direction = wEff/norm, norm = sqrt(sum_k(wEff^2) + eps), wEff = weight + B@A
    //    (dora_matmul.cpp:38-128; first-order error propagation through the normalize chain)
    // ======================================================================

    private static final long DM_B = 4, DM_K = 5, DM_N = 3, DM_R = 2;
    private static final double DM_EPS = 1e-8;

    private static SDVariable[] doraMatmulOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{DM_B, DM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{DM_N, DM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{DM_R, DM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{DM_N, DM_R}, 0.4f));
        SDVariable magnitude = sd.constant("magnitude", randomish(dtype, new long[]{DM_N}, 1f));
        return new DoraMatMul(sd, input, weight, loraA, loraB, magnitude, 1.0).outputVariables();
    }

    @ParameterizedTest(name = "dora_matmul {0} lane={1}")
    @MethodSource("laneCases")
    void doraMatmulLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> doraMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> doraMatmulOutputs(sd, dtype), "dora_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{DM_B, DM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{DM_N, DM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{DM_R, DM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{DM_N, DM_R}, 0.4f);
        INDArray magnitude = randomish(dtype, new long[]{DM_N}, 1f);
        INDArray bound = PeftMatmulBound.doraMatmul(input, weight, loraA, loraB, magnitude, 1.0, DM_EPS, u)[0];
        MatmulContractionBound.assertWithin("dora_matmul " + lane + " dtype=" + dtype, expected[0], actual[0], bound);
    }

    // ======================================================================
    // 8. dora_matmul_bp (dora_matmul.cpp:149-270):
    //    dLdInput = dLdOut@finalWeight
    //    dLdOutTimesInput(doti) = dLdOut^T@input
    //    gradMagTemp = doti ⊙ direction; dLdMagnitude = sum_k(gradMagTemp)
    //    tangent = doti - direction*sum_k(gradMagTemp); gradDirection = (tangent*magnitude)/norm
    //    dLdWeight = gradDirection
    //    dLdLoraA = loraB^T@gradDirection; dLdLoraB = gradDirection@loraA^T
    // ======================================================================

    private static SDVariable[] doraMatmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{DM_B, DM_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{DM_N, DM_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{DM_R, DM_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{DM_N, DM_R}, 0.4f));
        // Rank 2 [outFeatures,1] (not rank 1 [outFeatures]): describeDoraMatmulBackward
        // (RowDispatchSelect.cpp) only admits every operand at rank 2, this file's own
        // staged-lowering convention for every other PEFT row -- a rank-1 magnitude would be
        // declined by that lowering, never reaching the staged MATMUL program this test means
        // to force/prove.
        SDVariable magnitude = sd.constant("magnitude", randomish(dtype, new long[]{DM_N, 1}, 1f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{DM_B, DM_N}, 0.5f));
        return new DoraMatMulBp(sd, input, weight, loraA, loraB, magnitude, dLdOut, 1.0, DM_EPS).outputVariables();
    }

    @ParameterizedTest(name = "dora_matmul_bp {0} lane={1}")
    @MethodSource("laneCases")
    void doraMatmulBpLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> doraMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> doraMatmulBpOutputs(sd, dtype), "dora_matmul_bp");
        String ctx = "dora_matmul_bp " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{DM_B, DM_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{DM_N, DM_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{DM_R, DM_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{DM_N, DM_R}, 0.4f);
        INDArray magnitude = randomish(dtype, new long[]{DM_N, 1}, 1f);
        INDArray dLdOut = randomish(dtype, new long[]{DM_B, DM_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.doraMatmulBackward(input, weight, loraA, loraB, magnitude, dLdOut, 1.0,
                DM_EPS, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdMagnitude)", expected[4], actual[4], bounds[4]);
    }

    // Second, distinct shape for forced-compiled-lane coverage: dora_matmul_bp's own default
    // shape above is already non-square (K=5 != N=3), this variant picks different, larger,
    // still-non-square dimensions (K=4 != N=6).
    private static final long DM2_B = 3, DM2_K = 4, DM2_N = 6, DM2_R = 3;

    private static SDVariable[] doraMatmulBpOutputs2(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{DM2_B, DM2_K}, 1f));
        SDVariable weight = sd.constant("weight", randomish(dtype, new long[]{DM2_N, DM2_K}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{DM2_R, DM2_K}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{DM2_N, DM2_R}, 0.4f));
        // Rank 2 [outFeatures,1], same reason as doraMatmulBpOutputs above.
        SDVariable magnitude = sd.constant("magnitude", randomish(dtype, new long[]{DM2_N, 1}, 1f));
        SDVariable dLdOut = sd.constant("dLdOut", randomish(dtype, new long[]{DM2_B, DM2_N}, 0.5f));
        return new DoraMatMulBp(sd, input, weight, loraA, loraB, magnitude, dLdOut, 1.0, DM_EPS).outputVariables();
    }

    @ParameterizedTest(name = "dora_matmul_bp nonSquare {0} lane={1}")
    @MethodSource("laneCases")
    void doraMatmulBpLaneParityNonSquare(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> doraMatmulBpOutputs2(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> doraMatmulBpOutputs2(sd, dtype), "dora_matmul_bp");
        String ctx = "dora_matmul_bp nonSquare " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{DM2_B, DM2_K}, 1f);
        INDArray weight = randomish(dtype, new long[]{DM2_N, DM2_K}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{DM2_R, DM2_K}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{DM2_N, DM2_R}, 0.4f);
        INDArray magnitude = randomish(dtype, new long[]{DM2_N, 1}, 1f);
        INDArray dLdOut = randomish(dtype, new long[]{DM2_B, DM2_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.doraMatmulBackward(input, weight, loraA, loraB, magnitude, dLdOut, 1.0,
                DM_EPS, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdInput)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdWeight)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLdLoraA)", expected[2], actual[2], bounds[2]);
        MatmulContractionBound.assertWithin(ctx + " output#3 (dLdLoraB)", expected[3], actual[3], bounds[3]);
        MatmulContractionBound.assertWithin(ctx + " output#4 (dLdMagnitude)", expected[4], actual[4], bounds[4]);
    }

    // ======================================================================
    // 9. multi_lora_matmul -- single adapter (numAdapters=1, batch=1) reduces to lora_matmul's
    //    own formula with an UNtransposed [in,out] base weight and UNtransposed loraA[in,r]/
    //    loraB[r,out] (multi_lora_matmul.cpp:41-110): output = input@baseWeight + (input@loraA)@loraB
    // ======================================================================

    private static final long ML_B = 1, ML_K = 5, ML_N = 3, ML_R = 2;

    private static SDVariable[] multiLoraMatmulOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{ML_B, ML_K}, 1f));
        SDVariable baseWeight = sd.constant("baseWeight", randomish(dtype, new long[]{ML_K, ML_N}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{1, ML_K, ML_R}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{1, ML_R, ML_N}, 0.4f));
        SDVariable adapterIds = sd.constant("adapterIds", Nd4j.createFromArray(new int[]{0}));
        return new MultiLoraMatmul(sd, input, baseWeight, loraA, loraB, adapterIds).outputVariables();
    }

    @ParameterizedTest(name = "multi_lora_matmul {0} lane={1}")
    @MethodSource("laneCases")
    void multiLoraMatmulLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> multiLoraMatmulOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> multiLoraMatmulOutputs(sd, dtype), "multi_lora_matmul");
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{ML_B, ML_K}, 1f);
        INDArray baseWeight = randomish(dtype, new long[]{ML_K, ML_N}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{1, ML_K, ML_R}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{1, ML_R, ML_N}, 0.4f);
        INDArray adapterIds = Nd4j.createFromArray(new int[]{0});
        INDArray bound =
                PeftMatmulBound.multiLoraMatmul(input, baseWeight, loraA, loraB, adapterIds, 1.0, u)[0];
        MatmulContractionBound.assertWithin("multi_lora_matmul " + lane + " dtype=" + dtype, expected[0], actual[0],
                bound);
    }

    /**
     * The eager oneDNN delegation (a PlatformHelper replacing the op's own body), not oneDNN Graph (whose
     * vocabulary has no Gather). multi_lora_matmul gathers a per-row adapter and runs several GEMMs, which no
     * single oneDNN op does, so delegation has no row for it (ADR-0184): with helpers on, no oneDNN helper replaces
     * the op and its result is bit-identical to the helpers-off result.
     */
    @Test
    void multiLoraMatmulIsNotDelegatedToOneDnn() {
        Environment env = Nd4j.getEnvironment();
        assumeTrue(env.isCPU() && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "oneDNN vendor primitives require the CPU artifact with HAVE_ONEDNN");
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            for (DataType indexType : new DataType[]{DataType.INT, DataType.LONG}) {
                INDArray input = Nd4j.ones(DataType.FLOAT, 4, 2);
                INDArray base = Nd4j.ones(DataType.FLOAT, 2, 3);
                INDArray a = Nd4j.createFromArray(1f, 1f, 1f, 1f, 2f, 2f, 2f, 2f).reshape(2, 2, 2);
                INDArray b = Nd4j.createFromArray(1f, 1f, 1f, 1f, 1f, 1f, 3f, 3f, 3f, 3f, 3f, 3f)
                        .reshape(2, 2, 3);
                INDArray ids = Nd4j.createFromArray(-1L, 0L, 1L, 2L).castTo(indexType);
                for (double alpha : new double[]{1.0, Double.POSITIVE_INFINITY}) {
                    env.allowHelpers(false);
                    INDArray expected = Nd4j.exec(new MultiLoraMatmul(input, base, a, b, ids, alpha))[0].dup();
                    env.allowHelpers(true);
                    INDArray[] actual = new INDArray[1];
                    boolean ran = HelperEngineTiming.helperRanOn("multi_lora_matmul", HelperEngineTiming.ONEDNN,
                            () -> actual[0] = Nd4j.exec(new MultiLoraMatmul(input, base, a, b, ids, alpha))[0].dup());
                    assertFalse(ran, "a oneDNN helper replaced multi_lora_matmul's own body, but no oneDNN op "
                            + "implements it (ADR-0184): " + indexType);
                    assertArrayEquals(expected.toFloatVector(), actual[0].toFloatVector(),
                            "helpers-on multi_lora_matmul index=" + indexType + " alpha=" + alpha);
                }
            }
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    // ======================================================================
    // 10. multi_lora_matmul_bp -- single adapter, mirrors multi_lora_matmul's own UNtransposed
    //     layout: dX = gradOut@baseWeight^T + (gradOut@loraB^T)@loraA^T,
    //     dLoraA = input^T@temp, dLoraB = temp1^T@gradOut, temp=gradOut@loraB^T,
    //     temp1=input@loraA (multi_lora_matmul.cpp:172-...)
    // ======================================================================

    private static SDVariable[] multiLoraMatmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{ML_B, ML_K}, 1f));
        SDVariable baseWeight = sd.constant("baseWeight", randomish(dtype, new long[]{ML_K, ML_N}, 0.2f));
        SDVariable loraA = sd.constant("loraA", randomish(dtype, new long[]{1, ML_K, ML_R}, 0.3f));
        SDVariable loraB = sd.constant("loraB", randomish(dtype, new long[]{1, ML_R, ML_N}, 0.4f));
        SDVariable adapterIds = sd.constant("adapterIds", Nd4j.createFromArray(new int[]{0}));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{ML_B, ML_N}, 0.5f));
        return new MultiLoraMatmulBp(sd, input, baseWeight, loraA, loraB, adapterIds, gradOut, 1.0f)
                .outputVariables();
    }

    /**
     * dX's base term mirrors {@code lora_matmul_bp}'s own dLdInput base term with baseWeight
     * UNtransposed (gradOut@baseWeight^T, since baseWeight here is [in,out] not [out,in]); its
     * LoRA term and dLoraA/dLoraB mirror {@code lora_matmul_bp}'s own temp/dLdLoraA/dLdLoraB
     * chain with loraA/loraB UNtransposed throughout, exactly as multi_lora_matmul's own forward
     * reads them untransposed (see multiLoraMatmulLaneParity above).
     */
    @ParameterizedTest(name = "multi_lora_matmul_bp {0} lane={1}")
    @MethodSource("laneCases")
    void multiLoraMatmulBpLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> multiLoraMatmulBpOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> multiLoraMatmulBpOutputs(sd, dtype), "multi_lora_matmul_bp");
        String ctx = "multi_lora_matmul_bp " + lane + " dtype=" + dtype;
        double u = MatmulContractionBound.unitRoundoff(dtype);
        INDArray input = randomish(dtype, new long[]{ML_B, ML_K}, 1f);
        INDArray baseWeight = randomish(dtype, new long[]{ML_K, ML_N}, 0.2f);
        INDArray loraA = randomish(dtype, new long[]{1, ML_K, ML_R}, 0.3f);
        INDArray loraB = randomish(dtype, new long[]{1, ML_R, ML_N}, 0.4f);
        INDArray adapterIds = Nd4j.createFromArray(new int[]{0});
        INDArray gradOut = randomish(dtype, new long[]{ML_B, ML_N}, 0.5f);
        INDArray[] bounds = PeftMatmulBound.multiLoraMatmulBackward(input, baseWeight, loraA, loraB, adapterIds,
                gradOut, 1.0, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dX)", expected[0], actual[0], bounds[0]);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLoraA)", expected[1], actual[1], bounds[1]);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dLoraB)", expected[2], actual[2], bounds[2]);
    }

    // ======================================================================
    // 10b. multi_lora_matmul(_bp) with out-of-range adapter ids on non-finite rows. Native skips
    //      a row whose id is outside [0, numAdapters) (multi_lora_matmul.cpp:63/214), so that
    //      row's output (dX) is the base term itself -- +inf here, never NaN from 0 * inf against
    //      a zero-filled adapter slice. Small integers keep every term exact in every float dtype,
    //      so each lane must equal native bit for bit (NaN and inf are distinct).
    // ======================================================================

    private static final double INF = Double.POSITIVE_INFINITY;

    private static INDArray mlArray(DataType dtype, double[] values, long... shape) {
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    private static SDVariable[] multiLoraOutOfRangeInputs(SameDiff sd, DataType dtype) {
        return new SDVariable[]{
                sd.constant("input", mlArray(dtype, new double[]{INF, 1, 2, 1, 0, 2, 2, INF, 1, 0, 1, 1}, 4, 3)),
                sd.constant("baseWeight", mlArray(dtype, new double[]{1, 2, 1, 1, 2, 1}, 3, 2)),
                sd.constant("loraA", mlArray(dtype, new double[]{1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 2, 0}, 2, 3, 2)),
                sd.constant("loraB", mlArray(dtype, new double[]{1, 1, 0, 2, 2, 0, 1, 1}, 2, 2, 2)),
                // -1 and numAdapters (2) are both out of range, on the two +inf rows.
                sd.constant("adapterIds", Nd4j.createFromArray(new int[]{-1, 0, 2, 1}))};
    }

    private static SDVariable[] multiLoraOutOfRangeOutputs(SameDiff sd, DataType dtype) {
        SDVariable[] in = multiLoraOutOfRangeInputs(sd, dtype);
        return new MultiLoraMatmul(sd, in[0], in[1], in[2], in[3], in[4]).outputVariables();
    }

    private static SDVariable[] multiLoraBpOutOfRangeOutputs(SameDiff sd, DataType dtype) {
        SDVariable[] in = multiLoraOutOfRangeInputs(sd, dtype);
        SDVariable gradOut = sd.constant("gradOut", mlArray(dtype, new double[]{INF, 1, 1, 2, 1, INF, 2, 0}, 4, 2));
        return new MultiLoraMatmulBp(sd, in[0], in[1], in[2], in[3], in[4], gradOut, 1.0f).outputVariables();
    }

    private static void assertSameValues(String ctx, INDArray expected, INDArray actual) {
        double[] e = expected.castTo(DataType.DOUBLE).toDoubleVector();
        double[] a = actual.castTo(DataType.DOUBLE).toDoubleVector();
        assertTrue(e.length == a.length, ctx + ": length " + a.length + " != native " + e.length);
        for (int i = 0; i < e.length; i++)
            assertTrue(Double.compare(e[i], a[i]) == 0, ctx + "[" + i + "]: lane " + a[i] + " != native " + e[i]);
    }

    @ParameterizedTest(name = "multi_lora_matmul out-of-range ids {0} lane={1}")
    @MethodSource("laneCases")
    void multiLoraMatmulOutOfRangeIdLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> multiLoraOutOfRangeOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> multiLoraOutOfRangeOutputs(sd, dtype), "multi_lora_matmul");
        assertSameValues("multi_lora_matmul out-of-range " + lane + " dtype=" + dtype, expected[0], actual[0]);
    }

    @ParameterizedTest(name = "multi_lora_matmul_bp out-of-range ids {0} lane={1}")
    @MethodSource("laneCases")
    void multiLoraMatmulBpOutOfRangeIdLaneParity(DataType dtype, LaneUnderTest lane) {
        INDArray[] expected = nativeEager(sd -> multiLoraBpOutOfRangeOutputs(sd, dtype));
        INDArray[] actual = runLane(lane, sd -> multiLoraBpOutOfRangeOutputs(sd, dtype), "multi_lora_matmul_bp");
        String ctx = "multi_lora_matmul_bp out-of-range " + lane + " dtype=" + dtype;
        assertSameValues(ctx + " output#0 (dX)", expected[0], actual[0]);
        assertSameValues(ctx + " output#1 (dLoraA)", expected[1], actual[1]);
        assertSameValues(ctx + " output#2 (dLoraB)", expected[2], actual[2]);
    }

    // ======================================================================
    // 11. matmul_bp_bp eps-scalar branch, x and y both vectors (Issue 3; matmul.cpp:501-527):
    //     dX = alpha*eps*gradDldy, dY = alpha*eps*gradDldx,
    //     dEps = alpha*(sum(y*gradDldx) + sum(x*gradDldy)).
    //     This branch lowers through its own ELEMENTWISE multiply/add steps plus two
    //     reduceSumStep calls (kMatmulBpBpEpsScalarVectorGraph), so this is DELEGATE-lane
    //     coverage of that branch (the general rank-2 branch is covered separately by
    //     BackpropLossLaneParityTest's matmulBpBpVulkan/matmulBpBpTriton).
    // ======================================================================

    private static final long MBB_VEC = 4;

    private static SDVariable[] matmulBpBpEpsScalarVectorOutputs(SameDiff sd, DataType dtype) {
        SDVariable x = sd.constant("x", randomish(dtype, new long[]{MBB_VEC}, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, new long[]{MBB_VEC}, 0.3f));
        SDVariable eps = sd.constant("eps", Nd4j.scalar(dtype, 0.6));
        SDVariable gradDldx = sd.constant("gradDldx", randomish(dtype, new long[]{MBB_VEC}, 0.4f));
        SDVariable gradDldy = sd.constant("gradDldy", randomish(dtype, new long[]{MBB_VEC}, 0.5f));
        return new MmulBpBp(sd, x, y, eps, gradDldx, gradDldy, MMulTranspose.builder().build(), 1.0)
                .outputVariables();
    }

    /**
     * dX and dY are plain scalar-times-vector products (no contraction, k=1 per {@link
     * MatmulContractionBound#boundFromMagnitude}); dEps is a true reduction over both vectors'
     * elementwise products, so its bound uses k=2*MBB_VEC (generous: gamma grows with k, so an
     * oversized k keeps the bound sound per boundFromMagnitude's own javadoc).
     */
    @ParameterizedTest(name = "matmul_bp_bp epsScalarVector OneDNN {0}")
    @MethodSource("dtypes")
    void matmulBpBpEpsScalarVectorOneDnnLaneParity(DataType dtype) {
        INDArray[] expected = nativeEager(sd -> matmulBpBpEpsScalarVectorOutputs(sd, dtype));
        OneDnnRun run = runOneDnn(sd -> matmulBpBpEpsScalarVectorOutputs(sd, dtype), "matmul_bp_bp");
        assertDoubleIsDeclined(run, dtype, "matmul_bp_bp epsScalarVector OneDNN");
        INDArray[] actual = run.outputs;
        String ctx = "matmul_bp_bp epsScalarVector OneDNN dtype=" + dtype + " (" + run.describe() + ")";
        double u = MatmulContractionBound.unitRoundoff(dtype);
        double alpha = 1.0, epsValue = 0.6;
        INDArray x = exact(randomish(dtype, new long[]{MBB_VEC}, 1f));
        INDArray y = exact(randomish(dtype, new long[]{MBB_VEC}, 0.3f));
        INDArray gradDldx = exact(randomish(dtype, new long[]{MBB_VEC}, 0.4f));
        INDArray gradDldy = exact(randomish(dtype, new long[]{MBB_VEC}, 0.5f));

        INDArray dXMagnitude = abs(gradDldy).muli(Math.abs(alpha * epsValue));
        INDArray dXBound = MatmulContractionBound.boundFromMagnitude(dXMagnitude, 1, u);
        INDArray dYMagnitude = abs(gradDldx).muli(Math.abs(alpha * epsValue));
        INDArray dYBound = MatmulContractionBound.boundFromMagnitude(dYMagnitude, 1, u);

        INDArray yGradDldxSum = abs(y.mul(gradDldx)).sum();
        INDArray xGradDldySum = abs(x.mul(gradDldy)).sum();
        INDArray dEpsMagnitude = yGradDldxSum.add(xGradDldySum).muli(Math.abs(alpha));
        INDArray dEpsBound = MatmulContractionBound.boundFromMagnitude(dEpsMagnitude, 2 * MBB_VEC, u);

        MatmulContractionBound.assertWithin(ctx + " output#0 (dX)", expected[0], actual[0], dXBound);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dY)", expected[1], actual[1], dYBound);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dEps)", expected[2], actual[2], dEpsBound);
    }

    // ======================================================================
    // 12. ggml_qmatmul (Issue 5): weight-only quantized GEMM. It is a "dequantize" step against
    //     the "ggml_dequantize" KernelSpecOpTable.cpp row (DATA_MOVEMENT category, ADR-0123/0127's
    //     dequantize-then-contract route) plus a base contraction -- not one vendor op, so no
    //     vendor has a delegation row for ggml_qmatmul.
    //
    //     No vendor in this tree (checked onednnOps.cpp, onednnConvolution.cpp,
    //     accelerate/linalg.cpp, accelerate/batch_ops.cpp, mps_blas.mm) registers a
    //     "ggml_dequantize" kernelspec::delegate() mapping, so a ggml_dequantize dispatch reports
    //     a NATIVE program kind (dispatch.hasProgram() false) on every lane -- an honest,
    //     traceable decline, not a crash or a silent fallback. A DELEGATE-lane (OneDNN) parity
    //     case has nothing to compare against until a vendor registers that mapping;
    //     ggml_qmatmul's native correctness (block unpacking, scale decode, the GEMM itself) is
    //     already covered end-to-end by TestGgmlQMatMul -- duplicating that coverage here would
    //     be redundant. This instead confirms the ggml_dequantize row is live in the catalog.
    // ======================================================================

    @Test
    void ggmlDequantizeRowIsRegistered() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(report.contains("ggml_dequantize"), "ggml_dequantize row missing from KernelSpec catalog inventory");
    }
}
