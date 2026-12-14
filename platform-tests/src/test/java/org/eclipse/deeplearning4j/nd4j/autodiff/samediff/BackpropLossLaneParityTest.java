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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.loss.AbsoluteDifferenceLoss;
import org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss;
import org.nd4j.linalg.api.ops.impl.loss.HingeLoss;
import org.nd4j.linalg.api.ops.impl.loss.HuberLoss;
import org.nd4j.linalg.api.ops.impl.loss.LogLoss;
import org.nd4j.linalg.api.ops.impl.loss.MeanSquaredErrorLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.AbsoluteDifferenceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HingeLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HuberLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBpBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBpScan;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm1Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GetRowsBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MinimumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.IdentityBp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for 21 backprop/loss ops that carry a central KernelSpec identity in addition
 * to Vulkan-catalog coverage: add_bp, subtract_bp, multiply_bp,
 * maximum_bp, minimum_bp, biasadd_bp, identity_bp, reverse_bp, reduce_mean_bp, reduce_norm1_bp,
 * reduce_sum_bp, softmax_bp, matmul_bp, get_rows_bp, cumsum_bp, mean_sqerr_loss,
 * mean_sqerr_loss_grad, absolute_difference_loss, absolute_difference_loss_grad,
 * distillation_kl_loss, distillation_kl_loss_grad.
 *
 * <p>Every case compares a lane's output against a helpers-off, DSP-off native reference
 * (raw bits: these ops are elementwise/broadcast/data-movement/accumulation/loss ops, not
 * transcendental libm functions, so no ULP tolerance is used -- see {@link #assertRawBitEqual}).
 * matmul_bp is a CONTRACT row instead, held to {@link MatmulContractionBound} like every other
 * matmul cell in this file.
 *
 * <p>Vulkan is exercised whenever that backend is the active executioner (assumption named
 * "Vulkan"). Triton is exercised by forcing {@link GraphExecutionMode#TRITON} and asserting at
 * least one DSP segment actually compiled on Triton (assumption named "Triton" when CUDA/Triton
 * is unavailable). CPU-MLIR is exercised in {@link GraphExecutionMode#AUTO} on a non-CUDA backend
 * (assumption named "CPU-MLIR"); AUTO is allowed to compile on the MLIR CPU lane or decline to
 * native -- either way the values must match the native reference, mirroring the established
 * {@code MlirCpuElementwiseExactnessTest} convention that a clean admission decline is not a
 * failure.
 *
 * <p>Triton has a real consumer for seventeen of the twenty-one ops: the seven that compose
 * through the shared generic MAP/broadcast KernelExpr lane (add_bp, subtract_bp, multiply_bp,
 * maximum_bp, minimum_bp, biasadd_bp, identity_bp); reduce_sum_bp, reduce_mean_bp and
 * reduce_norm1_bp (every keepDims, squeezed interior axes included: the rows' shared
 * REDUCED_AXES alignment places gradO exactly as native's keepDims reshape does, for every lane);
 * get_rows_bp (admitted as a zero-seeded scatter-ADD via generalScatterOperandsForSlot);
 * reverse_bp (the generic, non-restricted REVERSE/ROLL/PAD/BROADCAST layout-expansion branch at
 * TritonIRBuilder.cpp:597-604, {@code describeLayoutContract(...).supported()}); matmul_bp
 * (decomposed into {@code dA=CONTRACT(eps,y), dB=CONTRACT(x,eps)} by TritonIRBuilder.cpp:135-141's
 * sectioned MATMUL emitter, reusing the same {@code tt.dot} path as forward matmul/mmul/einsum);
 * and mean_sqerr_loss/mean_sqerr_loss_grad/absolute_difference_loss/absolute_difference_loss_grad
 * (TritonIRBuilder_module.cpp:3247-3268's real, wired {@code metaRow->lossReductionAuthored.present()}
 * dispatch through the same {@code describeLossReductionContract} CPU-MLIR consumes -- ADR-0141:
 * an admitted token never falls back to native, so a lane that cannot satisfy the contract fails
 * hard rather than silently declining). cumsum_bp uses the central SCAN stage schedule;
 * {@link #cumsumBpTriton} checks produced lane output rather than an obsolete decline ratchet.
 * softmax_bp is no longer blocked: TritonIRBuilder.cpp's real dispatcher ({@code isTritonMappable},
 * both overloads) now admits any {@code KernelCategory::NORMALIZATION} row with
 * {@code normExpansion != NONE || normAuthored.present()} by row alone (ADR-0141's
 * {@code tritonRowDerivedEmission} predicate, also shared by MATMUL's einsumContraction,
 * REDUCTION's lossReductionAuthored and LINEAR_SOLVE), gated on the real, live
 * {@code kernelspec::describeNormContract(...).supported()} decode -- softmax_bp's
 * {@code normAuthored({0, 2, &softmaxBpProgram})} row previously had no {@code buildOpTable()}
 * name entry and fell straight to that table's decline, disagreeing with
 * TritonKernelExprLane.cpp's {@code tritonTypedProbe} NORMALIZATION branch (~line 2937), which was
 * always a real, non-structural check (builds the row's {@code NormProgram} and calls
 * {@code kernelspec::admitNormProgram} against the fully-built {@code tritonKernelLane()}
 * singleton) -- see {@link #softmaxBpTriton} below for the real lane-pinned parity cell this
 * replaced {@code softmaxBpTritonRatchet} with.
 *
 * <p>CPU-MLIR covers the original seven plus reverse_bp (via the generic LayoutContract REVERSE
 * backward expansion -- no new CPU code needed), reduce_sum_bp, reduce_mean_bp and
 * reduce_norm1_bp (the same REDUCED_AXES cases as Triton, through the same plan), matmul_bp
 * (cpuMatmul's CpuMatmulBpProgram), get_rows_bp
 * (CpuScatterProgram.cpp's bindCpuScatter sets {@code hasData = dataOperand >= 0} generically at
 * line 149, and the only decline at line 201 is gated on {@code !hasData && !accumulate} --
 * get_rows_bp's ADD monoid accumulates, so it is admitted today, not blocked), cumsum_bp
 * (ScanContract.cpp's describeScanContract, consumed by CpuIRBuilder.cpp's own admission
 * (KernelCategory::SCAN branch) and emission (emitScanOp) alike -- proven below by
 * {@link #cumsumBpCpuMlir} pinning the MLIR CPU JIT lane explicitly across the
 * exclusive/reverse/dtype sweep), softmax_bp (normalizationAuthored)
 * and mean_sqerr_loss/mean_sqerr_loss_grad/absolute_difference_loss/
 * absolute_difference_loss_grad (lossReductionAuthored via the shared LossReductionContract)
 * carry authored KernelSpec programs AND a real CPU-MLIR consumer --
 * kernelspec::describeLossReductionContract (LossReductionContract.cpp) plus
 * CpuIRBuilder.cpp's emitLossReductionOp, wired into the REDUCTION-category emission switch --
 * proven below by {@link #meanSqErrLossCpuMlir}, {@link #meanSqErrLossCpuMlirIntegerInputs},
 * {@link #meanSqErrLossGradCpuMlir}, {@link #absoluteDifferenceLossCpuMlir},
 * {@link #absoluteDifferenceLossCpuMlirIntegerInputs}, and {@link #absoluteDifferenceLossGradCpuMlir},
 * each pinning "MLIR CPU JIT" via
 * {@link LaneUnderTest#selectForPlan} and asserting genuine lane execution via
 * {@link LaneUnderTest#assertEmittedInLane} (never AUTO's own silent-decline resolution) across
 * the full {@code LossReduce} mode axis, the FLOAT/DOUBLE dtype axis, and, for the forward rows,
 * the INT32/INT64/UINT8/BOOL-predictions/labels-mixed-with-FLOAT-weights axis (the grad rows are
 * floating-only: {@link #lossGradRejectsIntegerInputs}). No op in this file's
 * scope remains blocked on CPU-MLIR for a lane-specific reason today.
 *
 * <p>distillation_kl_loss and distillation_kl_loss_grad are row-statistics NORM rows
 * ({@code NormExpansion::DISTILLATION_KL} on a REDUCTION row, {@code DISTILLATION_KL_BP} on a FUSED_LLM
 * row; NormContract.cpp's {@code distillationProgram} / {@code distillationBackwardProgram}): each row's
 * student and teacher log-softmax statistics fold through the declared {@code distillationRowBlock()}
 * tree, the loss then folds its rows through {@code distillationLossBlock()} and gathers the hard label's
 * class term, and the gradient reads the statistics back at every element and stores the student's
 * gradient and the teacher's (the one {@code NormParamOutput::direct} parameter output). The streamed
 * lanes run those stages, and native's own CPU helper folds through the same declared trees.
 * {@link #distillationKlLossTriton}, {@link #distillationKlLossCpuMlir}, {@link #distillationKlLossGradTriton}
 * and {@link #distillationKlLossGradCpuMlir} pin the lane over the temperature/alpha/hard-label axis (no
 * labels, alpha &gt;= 1, labelled with valid and invalid class indices, alpha 0) and compare raw bits with
 * native; {@code distillationKlLossVulkan}/{@code distillationKlLossGradVulkan} run the same axis under
 * AUTO on a Vulkan backend. CentralRowGapKernelSpecLaneParityTest holds the same rows to rank-3 logits,
 * floating labels (fractional, negative and NaN), a teacher of another shape or storage type and saturated
 * softmax rows on every lane the artifact carries; a whole-space lane declines the rows with the primitive
 * it lacks. All remaining ops' lanes are skipped with an assumption naming the backend and the reason.
 */
class BackpropLossLaneParityTest {

    // ---------------------------------------------------------------------- shared dtype axis

    private static Stream<DataType> dtypes() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT);
    }

    /** Native accepts ANY predictions/labels dtype for a REDUCTION loss row (ALL_FLOATS
     *  output via DataTypeUtils::pickFloatingType); this axis proves the authored
     *  LossReductionContract rows admit the same set, with weights kept FLOAT to also
     *  exercise the mixed-dtype-inputs path (see class javadoc). */
    private static Stream<DataType> lossIntegerDtypes() {
        return Stream.of(DataType.INT32, DataType.INT64, DataType.UINT8, DataType.BOOL);
    }

    // ---------------------------------------------------------------------- deterministic data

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

    /** Deterministic, alternating-sign filler: exercises sign()-sensitive ops like norm1_bp. */
    private static INDArray signedish(DataType dtype, long[] shape, float base) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            float v = base + i * 0.37f - (i % 3) * 0.11f;
            data[i] = (i % 2 == 0) ? v : -v;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    // ---------------------------------------------------------------------- lane detection

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean tritonAvailable() {
        return !isVulkanBackend() && Nd4j.getNativeOps().isTritonAvailable();
    }

    // ---------------------------------------------------------------------- execution + compare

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

    /** AUTO-mode execution: used for Vulkan (the only backend active in that JVM) and for
     *  CPU-MLIR (AUTO may compile on the MLIR CPU lane or decline to native; both are valid). */
    private static INDArray[] runAuto(Function<SameDiff, SDVariable[]> build) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            Map<String, INDArray> out = sd.output(Map.of(), names(outs));
            return fetch(outs, out);
        }
    }

    /** Forced-Triton execution: the lane must actually have compiled on Triton. */
    private static INDArray[] runTriton(Function<SameDiff, SDVariable[]> build, String opLabel) {
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            // The first call only warms the plan up (slot-by-slot, then compile); the returned
            // outputs come from a call Triton provably executed.
            sd.output(Map.of(), names(outs));
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, opLabel + " Triton warmup");
            Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of(), names(outs)), opLabel + " Triton");
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                assertTrue(backend != null && backend.contains("Triton"),
                        opLabel + ": segment " + i + " compiled by " + backend + ", expected Triton");
            }
            return fetch(outs, out);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /**
     * Catalog-driven lane-parity runner ({@link LaneUnderTest}/{@link LaneUnderTest#assertEmittedInLane}),
     * replacing the weaker "AUTO may compile or decline, values must match" pattern above for the
     * loss-reduction rows: this asserts the lane actually ran, not merely that native fallback
     * produced the right numbers.
     *
     * <p>Runs {@code build} under {@code lane.mode}, pins the lane before the first compiling call
     * ({@link LaneUnderTest#pinBeforeFirstCompile}), then {@link LaneUnderTest#selectForPlan} (a
     * no-op for a forced-mode lane such as Vulkan; for CPU-MLIR's {@code AUTO_MODE_TAGGED_AUDIT}
     * it names "MLIR CPU JIT" in the plan's backend priority and pins every segment to it,
     * invalidating each segment's cache). {@link DspPlanCompilation#executeUntilLaneExecuted}
     * then re-executes until a call proves every segment's compiled lane -- not just the call that
     * warmed/recompiled it -- actually ran, which subsumes the separate "settle after lane pin"
     * call other tests in this class issue by hand. Every output is compared bit-exact against a
     * helpers-off, DSP-off native reference, then {@link LaneUnderTest#assertEmittedInLane}
     * dispatches on the lane's own {@code RanInLaneStrategy}: CPU-MLIR's segment-tag ("MLIR")
     * plus per-op compilation-audit scan, or Vulkan's {@code DspDiagnostics} JSON
     * {@code "vulkan_backend CAPTURE_DONE"}/{@code "REPLAY_DONE"} markers.
     *
     * <p>The op under test is read from the first output's producing op ({@code opName()}) --
     * every loss row's forward and grad op is a single KernelSpec node with one or three output
     * slots, so any output name resolves the same op.
     */
    private static void runLaneAndAssertEmitted(LaneUnderTest lane, String context,
                                                 Function<SameDiff, SDVariable[]> build) {
        INDArray[] expected = nativeEager(build);
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.FUSION
                     | DspDiagnostics.JIT | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY
                     | DspDiagnostics.FALLBACK);
             SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                try {
                    sd.output(Map.of(), names(outs));
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure,
                            LaneUnderTest.declarableRoutingKey(sd.getVariableOutputOp(outs[0].name()).opName()), context);
                }
                DspHandle handle = sd.dsp();
                List<String> declines = lane.selectForPlan(handle, context);
                assertTrue(declines.isEmpty(),
                        context + ": lane " + lane.name() + " declined every pinned segment: " + declines);

                INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, context);
                compareAll(expected, actual, context);

                String opName = sd.getVariableOutputOp(outs[0].name()).opName();
                lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String ctx) {
        assertArrayEquals(expected.shape(), actual.shape(), ctx + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), ctx + ": dtype");
        if (expected.dataType() == DataType.DOUBLE) {
            double[] e = expected.dup('c').data().asDouble();
            double[] a = actual.dup('c').data().asDouble();
            for (int i = 0; i < e.length; i++) {
                assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                        ctx + ": element " + i + " expected=" + e[i] + " actual=" + a[i]);
            }
        } else {
            float[] e = expected.dup('c').data().asFloat();
            float[] a = actual.dup('c').data().asFloat();
            for (int i = 0; i < e.length; i++) {
                assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]),
                        ctx + ": element " + i + " expected=" + e[i] + " actual=" + a[i]);
            }
        }
    }

    private static void compareAll(INDArray[] expected, INDArray[] actual, String ctx) {
        assertEquals(expected.length, actual.length, ctx + ": output count");
        for (int i = 0; i < expected.length; i++) {
            assertRawBitEqual(expected[i], actual[i], ctx + " output#" + i);
        }
    }

    // ======================================================================
    // 1. add_bp
    // ======================================================================

    private static final long[][][] BROADCAST_SHAPES = {{{2, 3}, {2, 3}}, {{2, 3}, {3}}};

    private static SDVariable[] addBpOutputs(SameDiff sd, DataType dtype, long[] xShape, long[] yShape) {
        SDVariable x = sd.constant("x", randomish(dtype, xShape, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, yShape, 10f));
        SDVariable eps = sd.constant("eps", randomish(dtype, xShape, 0.5f));
        return new AddBpOp(sd, x, y, eps).outputVariables();
    }

    @ParameterizedTest(name = "add_bp Vulkan {0}")
    @MethodSource("dtypes")
    void addBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for add_bp");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "add_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "add_bp Triton {0}")
    @MethodSource("dtypes")
    void addBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runTriton(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]), "add_bp");
            compareAll(expected, actual, "add_bp Triton dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "add_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void addBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> addBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "add_bp CPU-MLIR dtype=" + dtype);
        }
    }

    // ======================================================================
    // 2. subtract_bp
    // ======================================================================

    private static SDVariable[] subtractBpOutputs(SameDiff sd, DataType dtype, long[] xShape, long[] yShape) {
        SDVariable x = sd.constant("x", randomish(dtype, xShape, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, yShape, 10f));
        SDVariable eps = sd.constant("eps", randomish(dtype, xShape, 0.5f));
        return new SubBpOp(sd, x, y, eps).outputVariables();
    }

    @ParameterizedTest(name = "subtract_bp Vulkan {0}")
    @MethodSource("dtypes")
    void subtractBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for subtract_bp");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "subtract_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "subtract_bp Triton {0}")
    @MethodSource("dtypes")
    void subtractBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runTriton(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]), "subtract_bp");
            compareAll(expected, actual, "subtract_bp Triton dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "subtract_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void subtractBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> subtractBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "subtract_bp CPU-MLIR dtype=" + dtype);
        }
    }

    // ======================================================================
    // 3. multiply_bp
    // ======================================================================

    private static SDVariable[] multiplyBpOutputs(SameDiff sd, DataType dtype, long[] xShape, long[] yShape) {
        SDVariable x = sd.constant("x", randomish(dtype, xShape, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, yShape, 2f));
        SDVariable eps = sd.constant("eps", randomish(dtype, xShape, 0.5f));
        return new MulBpOp(sd, x, y, eps).outputVariables();
    }

    @ParameterizedTest(name = "multiply_bp Vulkan {0}")
    @MethodSource("dtypes")
    void multiplyBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for multiply_bp");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "multiply_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "multiply_bp Triton {0}")
    @MethodSource("dtypes")
    void multiplyBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runTriton(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]), "multiply_bp");
            compareAll(expected, actual, "multiply_bp Triton dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "multiply_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void multiplyBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[] expected = nativeEager(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]));
            INDArray[] actual = runAuto(sd -> multiplyBpOutputs(sd, dtype, shapes[0], shapes[1]));
            compareAll(expected, actual, "multiply_bp CPU-MLIR dtype=" + dtype);
        }
    }

    // ======================================================================
    // 4. maximum_bp (includes the tie case: equal elements split the gradient)
    // ======================================================================

    private static final float[] MAX_MIN_X = {1f, 5f, 3f, -2f, 0.5f, 7f};
    private static final float[] MAX_MIN_Y_DISTINCT = {2f, 1f, 3f, -5f, 0.5f, 1f};

    private static SDVariable[] maximumBpOutputs(SameDiff sd, DataType dtype, boolean tie) {
        float[] yData = tie ? MAX_MIN_X.clone() : MAX_MIN_Y_DISTINCT;
        SDVariable x = sd.constant("x", Nd4j.createFromArray(MAX_MIN_X.clone()).reshape(2, 3).castTo(dtype));
        SDVariable y = sd.constant("y", Nd4j.createFromArray(yData.clone()).reshape(2, 3).castTo(dtype));
        SDVariable grad = sd.constant("grad", randomish(dtype, new long[]{2, 3}, 1f));
        return new MaximumBp(sd, x, y, grad).outputVariables();
    }

    @ParameterizedTest(name = "maximum_bp Vulkan {0}")
    @MethodSource("dtypes")
    void maximumBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maximum_bp");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> maximumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runAuto(sd -> maximumBpOutputs(sd, dtype, tie));
            compareAll(expected, actual, "maximum_bp Vulkan dtype=" + dtype + " tie=" + tie);
        }
    }

    @ParameterizedTest(name = "maximum_bp Triton {0}")
    @MethodSource("dtypes")
    void maximumBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> maximumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runTriton(sd -> maximumBpOutputs(sd, dtype, tie), "maximum_bp");
            compareAll(expected, actual, "maximum_bp Triton dtype=" + dtype + " tie=" + tie);
        }
    }

    @ParameterizedTest(name = "maximum_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void maximumBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> maximumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runAuto(sd -> maximumBpOutputs(sd, dtype, tie));
            compareAll(expected, actual, "maximum_bp CPU-MLIR dtype=" + dtype + " tie=" + tie);
        }
    }

    // ======================================================================
    // 5. minimum_bp (includes the tie case)
    // ======================================================================

    private static SDVariable[] minimumBpOutputs(SameDiff sd, DataType dtype, boolean tie) {
        float[] yData = tie ? MAX_MIN_X.clone() : MAX_MIN_Y_DISTINCT;
        SDVariable x = sd.constant("x", Nd4j.createFromArray(MAX_MIN_X.clone()).reshape(2, 3).castTo(dtype));
        SDVariable y = sd.constant("y", Nd4j.createFromArray(yData.clone()).reshape(2, 3).castTo(dtype));
        SDVariable grad = sd.constant("grad", randomish(dtype, new long[]{2, 3}, 1f));
        return new MinimumBp(sd, x, y, grad).outputVariables();
    }

    @ParameterizedTest(name = "minimum_bp Vulkan {0}")
    @MethodSource("dtypes")
    void minimumBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for minimum_bp");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> minimumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runAuto(sd -> minimumBpOutputs(sd, dtype, tie));
            compareAll(expected, actual, "minimum_bp Vulkan dtype=" + dtype + " tie=" + tie);
        }
    }

    @ParameterizedTest(name = "minimum_bp Triton {0}")
    @MethodSource("dtypes")
    void minimumBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> minimumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runTriton(sd -> minimumBpOutputs(sd, dtype, tie), "minimum_bp");
            compareAll(expected, actual, "minimum_bp Triton dtype=" + dtype + " tie=" + tie);
        }
    }

    @ParameterizedTest(name = "minimum_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void minimumBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (boolean tie : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> minimumBpOutputs(sd, dtype, tie));
            INDArray[] actual = runAuto(sd -> minimumBpOutputs(sd, dtype, tie));
            compareAll(expected, actual, "minimum_bp CPU-MLIR dtype=" + dtype + " tie=" + tie);
        }
    }

    // ======================================================================
    // 6. biasadd_bp
    // ======================================================================

    private static SDVariable[] biasAddBpOutputs(SameDiff sd, DataType dtype, boolean nchw) {
        long[] inShape = nchw ? new long[]{2, 4, 3} : new long[]{2, 3, 4};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{4}, 0.2f));
        SDVariable grad = sd.constant("grad", randomish(dtype, inShape, 0.7f));
        return new BiasAddGrad(sd, input, bias, grad, nchw).outputs().toArray(new SDVariable[0]);
    }

    @ParameterizedTest(name = "biasadd_bp Vulkan {0}")
    @MethodSource("dtypes")
    void biasAddBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for biasadd_bp");
        for (boolean nchw : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> biasAddBpOutputs(sd, dtype, nchw));
            INDArray[] actual = runAuto(sd -> biasAddBpOutputs(sd, dtype, nchw));
            compareAll(expected, actual, "biasadd_bp Vulkan dtype=" + dtype + " nchw=" + nchw);
        }
    }

    @ParameterizedTest(name = "biasadd_bp Triton {0}")
    @MethodSource("dtypes")
    void biasAddBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (boolean nchw : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> biasAddBpOutputs(sd, dtype, nchw));
            INDArray[] actual = runTriton(sd -> biasAddBpOutputs(sd, dtype, nchw), "biasadd_bp");
            compareAll(expected, actual, "biasadd_bp Triton dtype=" + dtype + " nchw=" + nchw);
        }
    }

    @ParameterizedTest(name = "biasadd_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void biasAddBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (boolean nchw : new boolean[]{false, true}) {
            INDArray[] expected = nativeEager(sd -> biasAddBpOutputs(sd, dtype, nchw));
            INDArray[] actual = runAuto(sd -> biasAddBpOutputs(sd, dtype, nchw));
            compareAll(expected, actual, "biasadd_bp CPU-MLIR dtype=" + dtype + " nchw=" + nchw);
        }
    }

    // ======================================================================
    // 7. identity_bp
    // ======================================================================

    private static SDVariable[] identityBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable gradO = sd.constant("gradO", randomish(dtype, new long[]{2, 3}, 0.3f));
        return new IdentityBp(sd, input, gradO).outputVariables();
    }

    @ParameterizedTest(name = "identity_bp Vulkan {0}")
    @MethodSource("dtypes")
    void identityBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for identity_bp");
        INDArray[] expected = nativeEager(sd -> identityBpOutputs(sd, dtype));
        INDArray[] actual = runAuto(sd -> identityBpOutputs(sd, dtype));
        compareAll(expected, actual, "identity_bp Vulkan dtype=" + dtype);
    }

    @ParameterizedTest(name = "identity_bp Triton {0}")
    @MethodSource("dtypes")
    void identityBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> identityBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> identityBpOutputs(sd, dtype), "identity_bp");
        compareAll(expected, actual, "identity_bp Triton dtype=" + dtype);
    }

    @ParameterizedTest(name = "identity_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void identityBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        INDArray[] expected = nativeEager(sd -> identityBpOutputs(sd, dtype));
        INDArray[] actual = runAuto(sd -> identityBpOutputs(sd, dtype));
        compareAll(expected, actual, "identity_bp CPU-MLIR dtype=" + dtype);
    }

    // ======================================================================
    // 8. reverse_bp (Vulkan only -- structural; flags = axis sets)
    // ======================================================================

    private static SDVariable[] reverseBpOutputs(SameDiff sd, DataType dtype, long[] dims) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable grad = sd.constant("grad", randomish(dtype, new long[]{2, 3}, 0.4f));
        return new ReverseBp(sd, input, grad, dims).outputVariables();
    }

    @ParameterizedTest(name = "reverse_bp Vulkan {0}")
    @MethodSource("dtypes")
    void reverseBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for reverse_bp");
        for (long[] dims : new long[][]{{0}, {1}, {0, 1}}) {
            INDArray[] expected = nativeEager(sd -> reverseBpOutputs(sd, dtype, dims));
            INDArray[] actual = runAuto(sd -> reverseBpOutputs(sd, dtype, dims));
            compareAll(expected, actual, "reverse_bp Vulkan dtype=" + dtype + " dims=" + Arrays.toString(dims));
        }
    }

    /**
     * reverse_bp's KernelSpecOpTable.cpp row is {@code DATA_MOVEMENT} category with
     * {@code LayoutExpansion::REVERSE}. TritonIRBuilder.cpp's per-slot admission dispatcher
     * ({@code canLowerSlot}) resolves {@code metaLayoutExpansion(slot)} independent of
     * category, then admits {@code REVERSE | ROLL | PAD | BROADCAST} generically via
     * {@code kernelspec::describeLayoutContract(...).supported()} -- the exact same shared
     * function {@link #reverseBpCpuMlir} below exercises for CPU-MLIR, with no extra
     * Triton-specific restriction on that branch (contrast the BAND_MASK branch just above it,
     * which does add device-sync-specific Triton-only declines).
     *
     * <p>Per-slot admission is necessary but not sufficient: every AFFINE (non-INDIRECT)
     * {@code DATA_MOVEMENT} row's {@code LayoutExpansion} is also routed to a
     * {@code KernelSectionType} by {@code affineDataMovementSectionType}
     * (SectionTypeConfig.h). {@code CONCAT/STACK/SPLIT/SPLIT_V/TILE/REPEAT/SLICE} get their own
     * section types; every other family -- including {@code REVERSE/ROLL/PAD/BROADCAST/WINDOW}
     * -- falls through to {@code SHAPE_MANIPULATION}, which {@code SECTION_TYPE_CONFIGS} marks
     * {@code alwaysNativeOrdered=true} (the same bucket {@code reshape}/{@code permute} use,
     * where staying native is a deliberate zero-copy-view optimization, not a limitation).
     * {@code shouldStayNativeOrdered} checks {@code alwaysNativeOrdered} before it even looks at
     * {@code compileAll}, so {@link #runTriton} alone -- which only flips
     * {@code setTritonCompileAll(true)} -- can never route a {@code SHAPE_MANIPULATION} section
     * through Triton. The real, working lowering for {@code REVERSE/ROLL/PAD/BROADCAST/WINDOW}
     * (TritonIRBuilder_module.cpp's {@code SHAPE_MANIPULATION} case, the {@code indexMathRow}
     * branch) says so explicitly at its own call site: "Reached only through an includedTypes
     * opt-in." Exactly like {@code CONST_GEN} (also {@code alwaysNativeOrdered=true} by design,
     * opted into by the OPTIMAL config's explicit include list), a caller must name the section
     * in {@code tritonIncludeTypes} to light it up. This test supplies that opt-in directly
     * ({@code SHAPE_MANIP}, {@code SECTION_TYPE_CONFIGS}' short display name for
     * {@code KernelSectionType::SHAPE_MANIPULATION}) instead of asserting against a decline that
     * {@code canLowerSlot} never actually produces.
     */
    @ParameterizedTest(name = "reverse_bp Triton {0}")
    @MethodSource("dtypes")
    void reverseBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        String previousIncludeTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        String includeTypes = previousIncludeTypes == null || previousIncludeTypes.isEmpty()
                ? "DATA_MOVEMENT" : previousIncludeTypes + ",DATA_MOVEMENT";
        Nd4j.getEnvironment().setTritonIncludeTypes(includeTypes);
        try {
            for (long[] dims : new long[][]{{0}, {1}, {0, 1}}) {
                INDArray[] expected = nativeEager(sd -> reverseBpOutputs(sd, dtype, dims));
                INDArray[] actual = runTriton(sd -> reverseBpOutputs(sd, dtype, dims), "reverse_bp");
                compareAll(expected, actual, "reverse_bp Triton dtype=" + dtype + " dims=" + Arrays.toString(dims));
            }
        } finally {
            Nd4j.getEnvironment().setTritonIncludeTypes(previousIncludeTypes == null ? "" : previousIncludeTypes);
        }
    }

    /**
     * reverse_bp's CPU-MLIR path needs no new code: its KernelSpec row is already fully
     * expressed via LayoutExpansion::REVERSE (LayoutContract.cpp's {@code backward = lower ==
     * "reverse_bp"} branch), and CPU's emitLayoutOp/describeLayoutContract consumption is
     * shared, generic infrastructure with no op-name decoders of its own. The
     * CPU-MLIR lane is pinned EXPLICITLY via
     * BackendPlanManager.setSegmentBackendOverride(..., "MLIR CPU JIT") -- never AUTO, which
     * could pass by silently falling back to native -- and every segment is asserted to have
     * actually replayed on that backend before comparing raw bits against a DSP-off,
     * helpers-off native reference (nativeEager()).
     */
    @ParameterizedTest(name = "reverse_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void reverseBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (long[] dims : new long[][]{{0}, {1}, {0, 1}}) {
            INDArray[] expected = nativeEager(sd -> reverseBpOutputs(sd, dtype, dims));
            boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable[] outs = reverseBpOutputs(sd, dtype, dims);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(Map.of(), names(outs));
                DspHandle handle = sd.dsp();
                String ctx = "reverse_bp CPU-MLIR dtype=" + dtype + " dims=" + Arrays.toString(dims);
                DspPlanCompilation.requireCompiled(handle, ctx);
                assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
                handle.setBackendPriority("MLIR CPU JIT");
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                    handle.invalidateSegmentCache(s);
                }
                INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                            ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
                }
                compareAll(expected, actual, ctx);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
            }
        }
    }

    // ======================================================================
    // 9-11. reduce_sum_bp / reduce_mean_bp / reduce_norm1_bp
    // ======================================================================

    /**
     * One reduction-gradient call: x's shape, the reduced axes (none = every axis) and keepDims.
     * Every lane reads gradO through the rows' shared REDUCED_AXES alignment
     * (KernelExprEmitter.cpp's alignKernelExprOperands): a kept or one-element gradO broadcasts,
     * a squeezed one is reshaped to the keepDims shape exactly as native reshapes it. The
     * interior case reduces [3, 3, 3] over axis 1 to a [3, 3] gradO, which a trailing broadcast
     * would read along axes (1, 2) -- equal extents, so only the values show the misplacement.
     */
    private static final class ReduceBpCase {
        final long[] inputShape;
        final long[] axes;
        final boolean keepDims;

        ReduceBpCase(long[] inputShape, long[] axes, boolean keepDims) {
            this.inputShape = inputShape;
            this.axes = axes;
            this.keepDims = keepDims;
        }

        long[] gradShape() {
            List<Long> shape = new ArrayList<>();
            for (int d = 0; d < inputShape.length; d++) {
                boolean reduced = axes.length == 0;
                for (long axis : axes) reduced |= axis == d;
                if (!reduced) shape.add(inputShape[d]);
                else if (keepDims) shape.add(1L);
            }
            return shape.stream().mapToLong(Long::longValue).toArray();
        }

        @Override
        public String toString() {
            return "x=" + Arrays.toString(inputShape) + " axes=" + Arrays.toString(axes) + " keepDims=" + keepDims;
        }
    }

    private static final List<ReduceBpCase> REDUCE_BP_CASES = List.of(
            new ReduceBpCase(new long[]{2, 3}, new long[]{1}, false),
            new ReduceBpCase(new long[]{2, 3}, new long[]{1}, true),
            new ReduceBpCase(new long[]{3, 3, 3}, new long[]{1}, false),
            new ReduceBpCase(new long[]{2, 3}, new long[0], false));

    /** A full reduction without keepDims leaves a rank-0 gradO. */
    private static SDVariable reduceBpGrad(SameDiff sd, DataType dtype, ReduceBpCase c) {
        long[] shape = c.gradShape();
        return sd.constant("grad", shape.length == 0 ? Nd4j.scalar(dtype, 0.5f) : randomish(dtype, shape, 0.5f));
    }

    private static SDVariable[] reduceSumBpOutputs(SameDiff sd, DataType dtype, ReduceBpCase c) {
        SDVariable input = sd.constant("input", randomish(dtype, c.inputShape, 1f));
        return new SumBp(sd, input, reduceBpGrad(sd, dtype, c), c.keepDims, c.axes).outputVariables();
    }

    private static SDVariable[] reduceMeanBpOutputs(SameDiff sd, DataType dtype, ReduceBpCase c) {
        SDVariable input = sd.constant("input", randomish(dtype, c.inputShape, 1f));
        return new MeanBp(sd, input, reduceBpGrad(sd, dtype, c), c.keepDims, c.axes).outputVariables();
    }

    /** Signed input exercises norm1_bp's sign(). */
    private static SDVariable[] reduceNorm1BpOutputs(SameDiff sd, DataType dtype, ReduceBpCase c) {
        SDVariable input = sd.constant("input", signedish(dtype, c.inputShape, 1f));
        return new Norm1Bp(sd, input, reduceBpGrad(sd, dtype, c), c.keepDims, c.axes).outputVariables();
    }

    private interface ReduceBpBuilder {
        SDVariable[] build(SameDiff sd, DataType dtype, ReduceBpCase c);
    }

    private static void reduceBpVulkan(String op, ReduceBpBuilder builder, DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for " + op);
        for (ReduceBpCase c : REDUCE_BP_CASES) {
            INDArray[] expected = nativeEager(sd -> builder.build(sd, dtype, c));
            INDArray[] actual = runAuto(sd -> builder.build(sd, dtype, c));
            compareAll(expected, actual, op + " Vulkan dtype=" + dtype + " " + c);
        }
    }

    private static void reduceBpTriton(String op, ReduceBpBuilder builder, DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (ReduceBpCase c : REDUCE_BP_CASES) {
            INDArray[] expected = nativeEager(sd -> builder.build(sd, dtype, c));
            INDArray[] actual = runTriton(sd -> builder.build(sd, dtype, c), op);
            compareAll(expected, actual, op + " Triton dtype=" + dtype + " " + c);
        }
    }

    /**
     * The CPU-MLIR lane pinned EXPLICITLY via BackendPlanManager.setSegmentBackendOverride(...,
     * "MLIR CPU JIT") -- never AUTO -- with every segment asserted to have actually replayed on
     * that backend before comparing raw bits against a DSP-off, helpers-off native reference
     * (nativeEager()).
     */
    private static void reduceBpCpuMlir(String op, ReduceBpBuilder builder, DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (ReduceBpCase c : REDUCE_BP_CASES) {
            INDArray[] expected = nativeEager(sd -> builder.build(sd, dtype, c));
            boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable[] outs = builder.build(sd, dtype, c);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(Map.of(), names(outs));
                DspHandle handle = sd.dsp();
                String ctx = op + " CPU-MLIR dtype=" + dtype + " " + c;
                DspPlanCompilation.requireCompiled(handle, ctx);
                assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
                handle.setBackendPriority("MLIR CPU JIT");
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                    handle.invalidateSegmentCache(s);
                }
                INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                            ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
                }
                compareAll(expected, actual, ctx);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
            }
        }
    }

    @ParameterizedTest(name = "reduce_sum_bp Vulkan {0}")
    @MethodSource("dtypes")
    void reduceSumBpVulkan(DataType dtype) {
        reduceBpVulkan("reduce_sum_bp", BackpropLossLaneParityTest::reduceSumBpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_sum_bp Triton {0}")
    @MethodSource("dtypes")
    void reduceSumBpTriton(DataType dtype) {
        reduceBpTriton("reduce_sum_bp", BackpropLossLaneParityTest::reduceSumBpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_sum_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void reduceSumBpCpuMlir(DataType dtype) {
        reduceBpCpuMlir("reduce_sum_bp", BackpropLossLaneParityTest::reduceSumBpOutputs, dtype);
    }

    /** gradO.length/input.length stored in gradI's type, times gradO, for every gradO shape. */
    @ParameterizedTest(name = "reduce_mean_bp Vulkan {0}")
    @MethodSource("dtypes")
    void reduceMeanBpVulkan(DataType dtype) {
        reduceBpVulkan("reduce_mean_bp", BackpropLossLaneParityTest::reduceMeanBpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_mean_bp Triton {0}")
    @MethodSource("dtypes")
    void reduceMeanBpTriton(DataType dtype) {
        reduceBpTriton("reduce_mean_bp", BackpropLossLaneParityTest::reduceMeanBpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_mean_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void reduceMeanBpCpuMlir(DataType dtype) {
        reduceBpCpuMlir("reduce_mean_bp", BackpropLossLaneParityTest::reduceMeanBpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_norm1_bp Vulkan {0}")
    @MethodSource("dtypes")
    void reduceNorm1BpVulkan(DataType dtype) {
        reduceBpVulkan("reduce_norm1_bp", BackpropLossLaneParityTest::reduceNorm1BpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_norm1_bp Triton {0}")
    @MethodSource("dtypes")
    void reduceNorm1BpTriton(DataType dtype) {
        reduceBpTriton("reduce_norm1_bp", BackpropLossLaneParityTest::reduceNorm1BpOutputs, dtype);
    }

    @ParameterizedTest(name = "reduce_norm1_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void reduceNorm1BpCpuMlir(DataType dtype) {
        reduceBpCpuMlir("reduce_norm1_bp", BackpropLossLaneParityTest::reduceNorm1BpOutputs, dtype);
    }

    // ======================================================================
    // 12. softmax_bp (Vulkan only)
    // ======================================================================

    private static SDVariable[] softmaxBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", signedish(dtype, new long[]{2, 3}, 1f));
        SDVariable grad = sd.constant("grad", randomish(dtype, new long[]{2, 3}, 0.3f));
        SDVariable softmaxOut = sd.nn().softmax("softmaxOut", input, 1);
        return new SoftmaxBp(sd, input, grad, softmaxOut, 1).outputVariables();
    }

    @ParameterizedTest(name = "softmax_bp Vulkan {0}")
    @MethodSource("dtypes")
    void softmaxBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for softmax_bp");
        INDArray[] expected = nativeEager(sd -> softmaxBpOutputs(sd, dtype));
        INDArray[] actual = runAuto(sd -> softmaxBpOutputs(sd, dtype));
        compareAll(expected, actual, "softmax_bp Vulkan dtype=" + dtype);
    }

    /**
     * softmax_bp DOES have a real Triton consumer now. TritonKernelExprLane.cpp's
     * {@code tritonTypedProbe} NORMALIZATION branch (~line 2937) was always a real check, not a
     * structural stub: it builds the row's {@code NormProgram} (softmax_bp's
     * {@code normAuthored({0, 2, &softmaxBpProgram})}, NormContract.cpp) and calls
     * {@code kernelspec::admitNormProgram} against the real, fully-built {@code tritonKernelLane()}
     * singleton -- the same lane the NORMALIZATION section emitter (TritonKernelExprLane.cpp's
     * {@code emitKernelExprNorm}) dispatches through. TritonIRBuilder.cpp's real admission
     * dispatcher ({@code isTritonMappable}, both overloads) previously fell through every
     * category branch for a NORMALIZATION row with no {@code buildOpTable()} name entry --
     * softmax_bp has none -- straight to the name-table decline, disagreeing with that coverage
     * probe's EMIT verdict (ADR-0141: post-admission failure is a hard error). Both overloads now
     * admit any row with {@code normExpansion != NONE || normAuthored.present()} by row alone
     * (the shared {@code tritonRowDerivedEmission} predicate, also used by MATMUL's
     * einsumContraction, REDUCTION's lossReductionAuthored and LINEAR_SOLVE), gated on the same
     * live {@code kernelspec::describeNormContract(...).supported()} decode the emitter itself
     * binds against, and {@code hasTritonEmissionEntry} (TritonIRBuilder_module.cpp) calls the
     * identical predicate so emission can never disagree with admission about this row.
     */
    @ParameterizedTest(name = "softmax_bp Triton {0}")
    @MethodSource("dtypes")
    void softmaxBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> softmaxBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> softmaxBpOutputs(sd, dtype), "softmax_bp");
        compareAll(expected, actual, "softmax_bp Triton dtype=" + dtype);
    }

    /**
     * softmax_bp's KernelSpecOpTable.cpp row is {@code normAuthored({0, 2, &softmaxBpProgram})}
     * (NormContract.h). NormContract.cpp's {@code normProgramOf} (the generic dispatcher every
     * lane's norm admission calls) returns {@code row.normAuthored.build(numParams)} whenever
     * {@code row.normAuthored.present()} -- never an op-name switch. CPU-MLIR's
     * {@code cpuNormLowersReason} (CpuKernelExprLane.cpp) calls exactly this to pre-filter
     * admission, and {@code emitCpuKernelExprNorm} (same file) is the real, generic emitter that
     * walks the resulting {@code NormProgram} via {@code admitStreamedNormPasses} -- confirmed
     * wired at a real (non-probe) call site, CpuIRBuilder.cpp's NORMALIZATION-category emission
     * switch (~line 2406). The CPU-MLIR lane is pinned EXPLICITLY via
     * BackendPlanManager.setSegmentBackendOverride(..., "MLIR CPU JIT") -- never AUTO -- and
     * every segment is asserted to have actually replayed on that backend before comparing raw
     * bits against a DSP-off, helpers-off native reference (nativeEager()).
     */
    @ParameterizedTest(name = "softmax_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void softmaxBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        INDArray[] expected = nativeEager(sd -> softmaxBpOutputs(sd, dtype));
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = softmaxBpOutputs(sd, dtype);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(Map.of(), names(outs));
            DspHandle handle = sd.dsp();
            String ctx = "softmax_bp CPU-MLIR dtype=" + dtype;
            DspPlanCompilation.requireCompiled(handle, ctx);
            assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
            handle.setBackendPriority("MLIR CPU JIT");
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                handle.invalidateSegmentCache(s);
            }
            INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
            for (int s = 0; s < handle.numSegments(); ++s) {
                assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                        ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
            }
            compareAll(expected, actual, ctx);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    // ======================================================================
    // 13. matmul_bp (two forward GEMM parts on every lane: Vulkan, Triton, CPU-MLIR)
    // ======================================================================

    private static SDVariable[] matmulBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable x = sd.constant("x", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, new long[]{3, 4}, 0.2f));
        SDVariable eps = sd.constant("eps", randomish(dtype, new long[]{2, 4}, 0.5f));
        return new MmulBp(sd, x, y, eps).outputVariables();
    }

    @ParameterizedTest(name = "matmul_bp Vulkan {0}")
    @MethodSource("dtypes")
    void matmulBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for matmul_bp");
        INDArray[] expected = nativeEager(sd -> matmulBpOutputs(sd, dtype));
        INDArray[] actual = runAuto(sd -> matmulBpOutputs(sd, dtype));
        compareAll(expected, actual, "matmul_bp Vulkan dtype=" + dtype);
    }

    /**
     * matmul_bp's {@code matmulBackwardPair} row dispatches as two forward GEMM parts
     * (RowDispatch::matmulParts) -- dA=CONTRACT(eps,y), dB=CONTRACT(x,eps) -- each emitted by
     * Triton's ordinary forward-matmul path. Because this is a CONTRACT/MATMUL row (unlike every
     * raw-bit-compared elementwise/broadcast row above), it is held to
     * {@link MatmulContractionBound}, not raw-bit equality, exactly as {@code
     * matmulBpCpuMlirTransposeSweep} below holds CPU-MLIR: native contracts through BLAS gemm,
     * whose K association is the library's own per transpose layout.
     */
    @ParameterizedTest(name = "matmul_bp Triton {0}")
    @MethodSource("dtypes")
    void matmulBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> matmulBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> matmulBpOutputs(sd, dtype), "matmul_bp");
        String ctx = "matmul_bp Triton dtype=" + dtype;
        double unitRoundoff = MatmulContractionBound.unitRoundoff(dtype);
        INDArray x = randomish(dtype, new long[]{2, 3}, 1f);
        INDArray y = randomish(dtype, new long[]{3, 4}, 0.2f);
        INDArray eps = randomish(dtype, new long[]{2, 4}, 0.5f);
        // dLdx = eps @ y^T (contracts over n=4); dLdy = x^T @ eps (contracts over m=2) -- the
        // same dA=CONTRACT(eps,y)/dB=CONTRACT(x,eps) decomposition the class javadoc above cites.
        INDArray dxBound = MatmulContractionBound.bound(eps, y, false, true, false, 1.0, unitRoundoff);
        INDArray dyBound = MatmulContractionBound.bound(x, eps, true, false, false, 1.0, unitRoundoff);
        MatmulContractionBound.assertWithin(ctx + " output#0 (dLdx)", expected[0], actual[0], dxBound);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dLdy)", expected[1], actual[1], dyBound);
    }

    // ======================================================================
    // 13b. matmul_bp_bp (second-order gradient of matmul_bp; general/equal-rank
    //      branch only -- matmul.cpp's recursive matmulBp.execute(...) D-group +
    //      E-group decomposition, declining the eps-scalar branch exactly as
    //      this row's own notes in KernelSpecOpTable.cpp record)
    // ======================================================================

    private static SDVariable[] matmulBpBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable x = sd.constant("x", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, new long[]{3, 4}, 0.2f));
        SDVariable eps = sd.constant("eps", randomish(dtype, new long[]{2, 4}, 0.5f));
        SDVariable gradDldx = sd.constant("gradDldx", randomish(dtype, new long[]{2, 3}, 0.3f));
        SDVariable gradDldy = sd.constant("gradDldy", randomish(dtype, new long[]{3, 4}, 0.7f));
        return new MmulBpBp(sd, x, y, eps, gradDldx, gradDldy, MMulTranspose.builder().build(), 1.0).outputVariables();
    }

    @ParameterizedTest(name = "matmul_bp_bp Vulkan {0}")
    @MethodSource("dtypes")
    void matmulBpBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for matmul_bp_bp");
        INDArray[] expected = nativeEager(sd -> matmulBpBpOutputs(sd, dtype));
        INDArray[] actual = runAuto(sd -> matmulBpBpOutputs(sd, dtype));
        compareAll(expected, actual, "matmul_bp_bp Vulkan dtype=" + dtype);
    }

    /**
     * matmul_bp_bp's general/equal-rank branch (matmul.cpp:582-725) decomposes into a D-group
     * recursive matmul_bp call (dEps partial = gradDldx @ y, dY = gradDldx^T @ eps) and an
     * E-group recursive matmul_bp call (dX = eps @ gradDldy^T, dEps partial = x @ gradDldy),
     * with dEps = (D-group's dEps) + (E-group's dEps) -- verified term-by-term against
     * matmul.cpp's own transpose-flag threading for this untransposed rank-2 case. dX and dY are
     * each a single CONTRACT, held to {@link MatmulContractionBound} directly; dEps is a SUM of
     * two independent CONTRACTs, so its bound is the sum of each contraction's own bound (sound
     * by the triangle inequality on their respective rounding errors), not a single matmul's
     * bound.
     */
    @ParameterizedTest(name = "matmul_bp_bp Triton {0}")
    @MethodSource("dtypes")
    void matmulBpBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> matmulBpBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> matmulBpBpOutputs(sd, dtype), "matmul_bp_bp");
        String ctx = "matmul_bp_bp Triton dtype=" + dtype;
        double unitRoundoff = MatmulContractionBound.unitRoundoff(dtype);
        INDArray x = randomish(dtype, new long[]{2, 3}, 1f);
        INDArray y = randomish(dtype, new long[]{3, 4}, 0.2f);
        INDArray eps = randomish(dtype, new long[]{2, 4}, 0.5f);
        INDArray gradDldx = randomish(dtype, new long[]{2, 3}, 0.3f);
        INDArray gradDldy = randomish(dtype, new long[]{3, 4}, 0.7f);
        INDArray dxBound = MatmulContractionBound.bound(eps, gradDldy, false, true, false, 1.0, unitRoundoff);
        INDArray dyBound = MatmulContractionBound.bound(gradDldx, eps, true, false, false, 1.0, unitRoundoff);
        INDArray dEpsBoundD = MatmulContractionBound.bound(gradDldx, y, false, false, false, 1.0, unitRoundoff);
        INDArray dEpsBoundE = MatmulContractionBound.bound(x, gradDldy, false, false, false, 1.0, unitRoundoff);
        INDArray dEpsBound = dEpsBoundD.add(dEpsBoundE);
        MatmulContractionBound.assertWithin(ctx + " output#0 (dX)", expected[0], actual[0], dxBound);
        MatmulContractionBound.assertWithin(ctx + " output#1 (dY)", expected[1], actual[1], dyBound);
        MatmulContractionBound.assertWithin(ctx + " output#2 (dEps)", expected[2], actual[2], dEpsBound);
    }

    private static SDVariable[] matmulBpTransposeOutputs(SameDiff sd, DataType dtype, boolean transA,
                                                           boolean transB, boolean transZ) {
        long m = 2, k = 3, n = 4;
        long[] xShape = transA ? new long[]{k, m} : new long[]{m, k};
        long[] yShape = transB ? new long[]{n, k} : new long[]{k, n};
        long[] epsShape = transZ ? new long[]{n, m} : new long[]{m, n};
        SDVariable x = sd.constant("x", randomish(dtype, xShape, 1f));
        SDVariable y = sd.constant("y", randomish(dtype, yShape, 0.2f));
        SDVariable eps = sd.constant("eps", randomish(dtype, epsShape, 0.5f));
        MMulTranspose mt = MMulTranspose.builder().transposeA(transA).transposeB(transB)
                .transposeResult(transZ).build();
        return new MmulBp(sd, x, y, eps, mt).outputVariables();
    }

    private static Stream<Arguments> matmulBpTransposeSweep() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
            for (boolean transA : new boolean[]{false, true}) {
                for (boolean transB : new boolean[]{false, true}) {
                    for (boolean transZ : new boolean[]{false, true}) {
                        out.add(Arguments.of(dtype, transA, transB, transZ));
                    }
                }
            }
        }
        return out.stream();
    }

    /**
     * matmul_bp's row dispatch is two forward GEMMs (RowDispatch::matmulParts, built by
     * describeMatmulBackward from describeMatmulBackwardProgram): each part is the dispatch a
     * forward matmul slot with the part's transA/transB/transZ and alpha produces, so every lane
     * admits and emits it exactly as forward matmul, with no transpose copy. This sweeps every
     * transA/transB/transZ combination (8) x {DOUBLE, FLOAT} (2) = 16 cases with the CPU-MLIR lane
     * pinned EXPLICITLY via BackendPlanManager.setSegmentBackendOverride(..., "MLIR CPU JIT") --
     * never AUTO, which could pass by silently falling back to native -- asserts every segment
     * actually replayed on that backend, and holds each output to {@link MatmulContractionBound}
     * against a DSP-off, helpers-off native reference (nativeEager()).
     */
    @ParameterizedTest(name = "matmul_bp CPU-MLIR dtype={0} transA={1} transB={2} transZ={3}")
    @MethodSource("matmulBpTransposeSweep")
    void matmulBpCpuMlirTransposeSweep(DataType dtype, boolean transA, boolean transB, boolean transZ) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        INDArray[] expected = nativeEager(sd -> matmulBpTransposeOutputs(sd, dtype, transA, transB, transZ));
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = matmulBpTransposeOutputs(sd, dtype, transA, transB, transZ);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(Map.of(), names(outs));
            DspHandle handle = sd.dsp();
            String ctx = "matmul_bp CPU-MLIR dtype=" + dtype + " transA=" + transA + " transB=" + transB
                    + " transZ=" + transZ;
            DspPlanCompilation.requireCompiled(handle, ctx);
            assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
            handle.setBackendPriority("MLIR CPU JIT");
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                handle.invalidateSegmentCache(s);
            }
            INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
            for (int s = 0; s < handle.numSegments(); ++s) {
                assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                        ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
            }
            // Each part is the forward GEMM native's matmul_bp runs (matmul.cpp): dLdx =
            // matmul(eps, y, transZ, !transB, transA), dLdy = matmul(x, eps, !transA, transZ, transB).
            // Native contracts both through BLAS gemm, whose K association is the library's own per
            // transpose layout, so each part is held to the forward contraction bound.
            double unitRoundoff = MatmulContractionBound.unitRoundoff(dtype);
            long m = 2, k = 3, n = 4;
            INDArray x = randomish(dtype, transA ? new long[]{k, m} : new long[]{m, k}, 1f);
            INDArray y = randomish(dtype, transB ? new long[]{n, k} : new long[]{k, n}, 0.2f);
            INDArray eps = randomish(dtype, transZ ? new long[]{n, m} : new long[]{m, n}, 0.5f);
            INDArray dxBound = MatmulContractionBound.bound(eps, y, transZ, !transB, transA, 1.0, unitRoundoff);
            INDArray dyBound = MatmulContractionBound.bound(x, eps, !transA, transZ, transB, 1.0, unitRoundoff);
            MatmulContractionBound.assertWithin(ctx + " output#0 (dLdx)", expected[0], actual[0], dxBound);
            MatmulContractionBound.assertWithin(ctx + " output#1 (dLdy)", expected[1], actual[1], dyBound);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    // ======================================================================
    // 14. get_rows_bp (Vulkan only; duplicate indices exercise scatter-add accumulation)
    // ======================================================================

    private static SDVariable[] getRowsBpOutputs(SameDiff sd, DataType dtype, DataType indexDtype) {
        SDVariable gradOutput = sd.constant("gradOutput", randomish(dtype, new long[]{4, 3}, 1f));
        INDArray idx = Nd4j.createFromArray(new int[]{0, 2, 0, 1}).castTo(indexDtype);
        SDVariable indices = sd.constant("indices", idx);
        return new GetRowsBp(sd, gradOutput, indices, 3).outputVariables();
    }

    @ParameterizedTest(name = "get_rows_bp Vulkan {0}")
    @MethodSource("dtypes")
    void getRowsBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for get_rows_bp");
        for (DataType indexDtype : new DataType[]{DataType.INT32, DataType.INT64}) {
            INDArray[] expected = nativeEager(sd -> getRowsBpOutputs(sd, dtype, indexDtype));
            INDArray[] actual = runAuto(sd -> getRowsBpOutputs(sd, dtype, indexDtype));
            compareAll(expected, actual, "get_rows_bp Vulkan dtype=" + dtype + " indexDtype=" + indexDtype);
        }
    }

    @ParameterizedTest(name = "get_rows_bp Triton {0}")
    @MethodSource("dtypes")
    void getRowsBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (DataType indexDtype : new DataType[]{DataType.INT32, DataType.INT64}) {
            INDArray[] expected = nativeEager(sd -> getRowsBpOutputs(sd, dtype, indexDtype));
            INDArray[] actual = runTriton(sd -> getRowsBpOutputs(sd, dtype, indexDtype), "get_rows_bp");
            compareAll(expected, actual, "get_rows_bp Triton dtype=" + dtype + " indexDtype=" + indexDtype);
        }
    }

    /**
     * get_rows_bp's KernelSpecOpTable.cpp row is a zero-seed ({@code dataOperand=-1}) SCATTER/ADD
     * IndexMovement -- the exact shape CpuScatterProgram.cpp's {@code bindCpuScatter} already
     * handles generically: {@code out.hasData = movement.dataOperand >= 0;} is false here, and
     * the admission check ({@code if (!out.hasData && !out.accumulate)}) only declines a
     * zero-seed row with a non-accumulating monoid (REPLACE/MUL/DIV/MAX/MIN) -- get_rows_bp's
     * monoid is ADD, so it passes. The emission side
     * ({@code binding.hasData ? inputMemrefs[dataIdx] : mlir::Value()}) builds the same
     * fresh-zero-seeded output scatter_nd's own ND lane uses, parameterized by depth/hasData, not
     * by op name (CpuScatterProgram.h's header doc). CpuIRBuilder.cpp's DATA_MOVEMENT admission
     * branch routes any row with {@code sourceCoordKind == INDIRECT && indexMovement.direction ==
     * SCATTER} through this shared contract before the generic LayoutContract branch, independent
     * of op name. The CPU-MLIR lane is pinned EXPLICITLY via
     * BackendPlanManager.setSegmentBackendOverride(..., "MLIR CPU JIT") -- never AUTO -- and
     * every segment is asserted to have actually replayed on that backend before comparing raw
     * bits against a DSP-off, helpers-off native reference (nativeEager()).
     */
    @ParameterizedTest(name = "get_rows_bp CPU-MLIR {0}")
    @MethodSource("dtypes")
    void getRowsBpCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (DataType indexDtype : new DataType[]{DataType.INT32, DataType.INT64}) {
            INDArray[] expected = nativeEager(sd -> getRowsBpOutputs(sd, dtype, indexDtype));
            boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable[] outs = getRowsBpOutputs(sd, dtype, indexDtype);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(Map.of(), names(outs));
                DspHandle handle = sd.dsp();
                String ctx = "get_rows_bp CPU-MLIR dtype=" + dtype + " indexDtype=" + indexDtype;
                DspPlanCompilation.requireCompiled(handle, ctx);
                assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
                handle.setBackendPriority("MLIR CPU JIT");
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                    handle.invalidateSegmentCache(s);
                }
                INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                            ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
                }
                compareAll(expected, actual, ctx);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
            }
        }
    }

    // ======================================================================
    // 15. cumsum_bp (Vulkan only; flags = exclusive x reverse)
    // ======================================================================

    private static SDVariable[] cumsumBpOutputs(SameDiff sd, DataType dtype, boolean exclusive, boolean reverse) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{5}, 1f));
        SDVariable grad = sd.constant("grad", randomish(dtype, new long[]{5}, 0.3f));
        return new CumSumBp(sd, input, grad, exclusive, reverse, 0).outputVariables();
    }

    @ParameterizedTest(name = "cumsum_bp Vulkan {0}")
    @MethodSource("dtypes")
    void cumsumBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for cumsum_bp");
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                INDArray[] expected = nativeEager(sd -> cumsumBpOutputs(sd, dtype, exclusive, reverse));
                INDArray[] actual = runAuto(sd -> cumsumBpOutputs(sd, dtype, exclusive, reverse));
                compareAll(expected, actual, "cumsum_bp Vulkan dtype=" + dtype
                        + " exclusive=" + exclusive + " reverse=" + reverse);
            }
        }
    }

    /** Central SCAN producing walk, with actual lane emission required by runTriton. */
    @ParameterizedTest(name = "cumsum_bp Triton {0} exclusive={1} reverse={2}")
    @MethodSource("cumsumBpCpuMlirSweep")
    void cumsumBpTriton(DataType dtype, boolean exclusive, boolean reverse) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> cumsumBpOutputs(sd, dtype, exclusive, reverse));
        INDArray[] actual = runTriton(sd -> cumsumBpOutputs(sd, dtype, exclusive, reverse), "cumsum_bp");
        compareAll(expected, actual, "cumsum_bp Triton dtype=" + dtype
                + " exclusive=" + exclusive + " reverse=" + reverse);
    }

    private static Stream<Arguments> cumprodDerivativeStages() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            for (int length : new int[]{17, 257, 4099}) {
                for (boolean exclusive : new boolean[]{false, true}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        cases.add(Arguments.of(dtype, length, exclusive, reverse));
                    }
                }
            }
        }
        return cases.stream();
    }

    private static SDVariable[] cumprodBpOutputs(SameDiff sd, DataType dtype, int length,
                                                boolean exclusive, boolean reverse) {
        // +/-1 keeps both products finite across partial segments and several
        // native tiles; nonuniform integral eps exposes carry/direction errors
        // without changing the raw-bit native comparison's numerical contract.
        double[] values = new double[2 * length];
        double[] upstream = new double[2 * length];
        for (int i = 0; i < values.length; i++) {
            values[i] = i % 5 == 0 ? -1.0 : 1.0;
            upstream[i] = 1 + i % 3;
        }
        SDVariable input = sd.constant("input", Nd4j.createFromArray(values).castTo(dtype).reshape(2, length));
        SDVariable eps = sd.constant("eps", Nd4j.createFromArray(upstream).castTo(dtype).reshape(2, length));
        return new CumProdBp(sd, input, eps, exclusive, reverse, 1).outputVariables();
    }

    @ParameterizedTest(name = "cumprod_bp central Triton {0} length={1} exclusive={2} reverse={3}")
    @MethodSource("cumprodDerivativeStages")
    void cumprodBpTriton(DataType dtype, int length, boolean exclusive, boolean reverse) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> cumprodBpOutputs(sd, dtype, length, exclusive, reverse));
        INDArray[] actual = runTriton(sd -> cumprodBpOutputs(sd, dtype, length, exclusive, reverse), "cumprod_bp");
        compareAll(expected, actual, "cumprod_bp Triton dtype=" + dtype + " length=" + length
                + " exclusive=" + exclusive + " reverse=" + reverse);
    }

    @ParameterizedTest(name = "cumprod_bp central Vulkan {0} length={1} exclusive={2} reverse={3}")
    @MethodSource("cumprodDerivativeStages")
    void cumprodBpVulkan(DataType dtype, int length, boolean exclusive, boolean reverse) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for cumprod_bp");
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN, "cumprod_bp Vulkan dtype=" + dtype + " length=" + length
                        + " exclusive=" + exclusive + " reverse=" + reverse,
                sd -> cumprodBpOutputs(sd, dtype, length, exclusive, reverse));
    }

    @ParameterizedTest(name = "cumprod_bp central CPU-MLIR {0} length={1} exclusive={2} reverse={3}")
    @MethodSource("cumprodDerivativeStages")
    void cumprodBpCpuMlir(DataType dtype, int length, boolean exclusive, boolean reverse) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: native CPU backend required");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "cumprod_bp CPU dtype=" + dtype + " length=" + length
                        + " exclusive=" + exclusive + " reverse=" + reverse,
                sd -> cumprodBpOutputs(sd, dtype, length, exclusive, reverse));
    }

    // ======================================================================
    // 15c. cumprod_bp_scan (the raw S term of cumprod_bp's own P*S factoring,
    // WITHOUT the multiply by P; flags = exclusive x reverse; zeros and a
    // scalar second input included)
    // ======================================================================

    /**
     * Plain Java loop of helpers/prefix.h's cumprodBpScan recurrence (shared by no
     * production code path): per line, walking scan order backward (high->low when
     * !reverse, low->high when reverse — matching helpers/cpu/prefix.cpp and
     * helpers/cuda/prefix.cu), S[start] = g'[start], S[k] = g'[k] + x[next] * S[next],
     * where g'[k] is g[k] when !exclusive else g[next] (0 when k has no next in scan
     * order). This oracle is independent of the native helper AND of every compiled lane.
     */
    private static double[] cumprodBpScanOracle(double[] x, double[] g, boolean exclusive, boolean reverse) {
        int n = x.length;
        double[] s = new double[n];
        int first = reverse ? 0 : n - 1;
        int step = reverse ? 1 : -1;
        double sNext = 0.0;
        for (int e = first; e >= 0 && e < n; e += step) {
            int next = e - step;
            boolean haveNext = next >= 0 && next < n;
            double gPrime = !exclusive ? g[e] : (haveNext ? g[next] : 0.0);
            double sHere = haveNext ? gPrime + x[next] * sNext : gPrime;
            s[e] = sHere;
            sNext = sHere;
        }
        return s;
    }

    /**
     * One cumprod_bp_scan case: x [2, len] with {@code zerosInLine} exact 0.0 values per
     * scan line (the op never divides, so zeros are exact, not NaN), and gradOut either
     * position-for-position ({@code scalarGrad == false}) or a single 1-element array
     * broadcast against every output position ({@code scalarGrad == true}). Returns the op's
     * single output; the expected values come from {@link #cumprodBpScanOracle}.
     */
    private static SDVariable[] cumprodBpScanOutputs(SameDiff sd, DataType dtype, int len,
                                                     boolean exclusive, boolean reverse,
                                                     int zerosInLine, boolean scalarGrad) {
        double[] x = new double[2 * len];
        double[] g = new double[2 * len];
        for (int i = 0; i < x.length; i++) {
            // +/-1 body values keep every partial product finite; zero placements are
            // spread so a line holds 0, 1 or 2 of them and every direction sees them at
            // both ends of its scan order.
            x[i] = (i / len) % 2 == 0 && i % len >= len - zerosInLine ? 0.0
                    : (i % 4 == 0 ? -1.0 : 1.0);
            g[i] = 1 + i % 3;
        }
        SDVariable input = sd.constant("input", Nd4j.createFromArray(x).castTo(dtype).reshape(2, len));
        SDVariable grad = scalarGrad
                ? sd.constant("grad", Nd4j.createFromArray(new double[]{2.5}).castTo(dtype))
                : sd.constant("grad", Nd4j.createFromArray(g).castTo(dtype).reshape(2, len));
        return new CumProdBpScan(sd, input, grad, exclusive, reverse, 1).outputVariables();
    }

    private static INDArray cumprodBpScanExpected(DataType dtype, int len, boolean exclusive,
                                                  boolean reverse, int zerosInLine, boolean scalarGrad) {
        double[] x = new double[2 * len];
        double[] g = new double[2 * len];
        for (int i = 0; i < x.length; i++) {
            x[i] = (i / len) % 2 == 0 && i % len >= len - zerosInLine ? 0.0
                    : (i % 4 == 0 ? -1.0 : 1.0);
            g[i] = 1 + i % 3;
        }
        double[] expected = new double[2 * len];
        for (int line = 0; line < 2; line++) {
            double[] lx = Arrays.copyOfRange(x, line * len, (line + 1) * len);
            double[] lg = new double[len];
            if (scalarGrad) {
                Arrays.fill(lg, 2.5);
            } else {
                lg = Arrays.copyOfRange(g, line * len, (line + 1) * len);
            }
            double[] ls = cumprodBpScanOracle(lx, lg, exclusive, reverse);
            System.arraycopy(ls, 0, expected, line * len, len);
        }
        return Nd4j.createFromArray(expected).castTo(dtype).reshape(2, len);
    }

    private static Stream<Arguments> cumprodBpScanCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            for (int len : new int[]{17, 257}) {
                for (boolean exclusive : new boolean[]{false, true}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        for (int zeros : new int[]{0, 1, 2}) {
                            cases.add(Arguments.of(dtype, len, exclusive, reverse, zeros, false));
                        }
                        cases.add(Arguments.of(dtype, len, exclusive, reverse, 0, true));
                    }
                }
            }
        }
        return cases.stream();
    }

    private static String cumprodBpScanContext(DataType dtype, int len, boolean exclusive,
                                               boolean reverse, int zerosInLine, boolean scalarGrad) {
        return "cumprod_bp_scan dtype=" + dtype + " len=" + len + " exclusive=" + exclusive
                + " reverse=" + reverse + " zerosInLine=" + zerosInLine
                + " scalarGrad=" + scalarGrad;
    }

    /** Central SCAN walk on Triton, lane emission asserted by runTriton's own compile check. */
    @ParameterizedTest(name = "cumprod_bp_scan Triton {0} len={1} exclusive={2} reverse={3} zeros={4} scalarGrad={5}")
    @MethodSource("cumprodBpScanCases")
    void cumprodBpScanTriton(DataType dtype, int len, boolean exclusive, boolean reverse,
                             int zerosInLine, boolean scalarGrad) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        String ctx = cumprodBpScanContext(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray expected = cumprodBpScanExpected(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray[] actual = runTriton(
                sd -> cumprodBpScanOutputs(sd, dtype, len, exclusive, reverse, zerosInLine, scalarGrad),
                "cumprod_bp_scan");
        assertEquals(1, actual.length, ctx + ": output count");
        assertRawBitEqual(expected, actual[0], ctx);
    }

    @ParameterizedTest(name = "cumprod_bp_scan Vulkan {0} len={1} exclusive={2} reverse={3} zeros={4} scalarGrad={5}")
    @MethodSource("cumprodBpScanCases")
    void cumprodBpScanVulkan(DataType dtype, int len, boolean exclusive, boolean reverse,
                             int zerosInLine, boolean scalarGrad) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for cumprod_bp_scan");
        String ctx = cumprodBpScanContext(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray expected = cumprodBpScanExpected(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray[] actual = runAuto(
                sd -> cumprodBpScanOutputs(sd, dtype, len, exclusive, reverse, zerosInLine, scalarGrad));
        assertEquals(1, actual.length, ctx + ": output count");
        assertRawBitEqual(expected, actual[0], ctx);
    }

    @ParameterizedTest(name = "cumprod_bp_scan CPU-MLIR {0} len={1} exclusive={2} reverse={3} zeros={4} scalarGrad={5}")
    @MethodSource("cumprodBpScanCases")
    void cumprodBpScanCpuMlir(DataType dtype, int len, boolean exclusive, boolean reverse,
                              int zerosInLine, boolean scalarGrad) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: native CPU backend required");
        String ctx = cumprodBpScanContext(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray expected = cumprodBpScanExpected(dtype, len, exclusive, reverse, zerosInLine, scalarGrad);
        INDArray[] actual = runAuto(
                sd -> cumprodBpScanOutputs(sd, dtype, len, exclusive, reverse, zerosInLine, scalarGrad));
        assertEquals(1, actual.length, ctx + ": output count");
        assertRawBitEqual(expected, actual[0], ctx);
    }

    private static Stream<Arguments> cumsumBpCpuMlirSweep() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    out.add(Arguments.of(dtype, exclusive, reverse));
                }
            }
        }
        return out.stream();
    }

    /**
     * cumsum_bp's CPU-MLIR path composes through the shared SCAN contract
     * (kernelspec::describeScanContract, ScanContract.cpp) and CpuIRBuilder.cpp's emitScanOp
     * (KernelCategory::SCAN admission branch plus emission case) -- a real, already-wired
     * consumer, not a structural-only row.
     * This sweeps every exclusive/reverse combination (4) x {DOUBLE, FLOAT} (2) = 8 cases with
     * the CPU-MLIR lane pinned EXPLICITLY via
     * BackendPlanManager.setSegmentBackendOverride(..., "MLIR CPU JIT") -- never AUTO, which
     * could pass by silently falling back to native -- and asserts every segment actually
     * compiled on that backend before comparing raw bits against a DSP-off, helpers-off native
     * reference (nativeEager(), which itself save/restores
     * InferenceSession.setDynamicShapePlanEnabled(false) and Environment.allowHelpers(false)).
     * Mirrors {@link #matmulBpCpuMlirTransposeSweep}'s established pin-lane-then-compare pattern.
     */
    @ParameterizedTest(name = "cumsum_bp CPU-MLIR dtype={0} exclusive={1} reverse={2}")
    @MethodSource("cumsumBpCpuMlirSweep")
    void cumsumBpCpuMlir(DataType dtype, boolean exclusive, boolean reverse) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        INDArray[] expected = nativeEager(sd -> cumsumBpOutputs(sd, dtype, exclusive, reverse));
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = cumsumBpOutputs(sd, dtype, exclusive, reverse);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(Map.of(), names(outs));
            DspHandle handle = sd.dsp();
            String ctx = "cumsum_bp CPU-MLIR dtype=" + dtype + " exclusive=" + exclusive + " reverse=" + reverse;
            DspPlanCompilation.requireCompiled(handle, ctx);
            assertTrue(handle.numSegments() > 0, ctx + ": no compiled segments");
            handle.setBackendPriority("MLIR CPU JIT");
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                handle.invalidateSegmentCache(s);
            }
            INDArray[] actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> fetch(outs, sd.output(Map.of(), names(outs))), 5, ctx);
            for (int s = 0; s < handle.numSegments(); ++s) {
                assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"),
                        ctx + ": segment " + s + " did not compile on the MLIR CPU JIT lane");
            }
            compareAll(expected, actual, ctx);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    // ======================================================================
    // 16. mean_sqerr_loss (Vulkan only; every LossReduce mode)
    // ======================================================================

    private static final float[] MSE_WEIGHTS = {1f, 0f, 1.5f, 1f, 0f, 2f};

    private static SDVariable[] mseLossOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable loss = new MeanSquaredErrorLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "mean_sqerr_loss Vulkan {0}")
    @MethodSource("dtypes")
    void meanSqErrLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for mean_sqerr_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN, "mean_sqerr_loss Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossOutputs(sd, dtype, reduce));
        }
    }

    /**
     * mean_sqerr_loss's KernelSpecOpTable.cpp row carries
     * {@code .lossReductionAuthored({0, 1, 2, &meanSqErrLossProgram})}. TritonIRBuilder.cpp's
     * real admission gate deliberately lets any loss row with no name-table entry bypass the
     * immediate by-name rejection ("bpNormLoss item 1": admission must be row-derived, never an
     * op-name lookup), deferring the real decision to
     * TritonIRBuilder_module.cpp's {@code buildModule}/{@code buildSectionedModule}, which checks
     * {@code metaRow->lossReductionAuthored.present()} and, when true, builds the row's
     * {@code LossReductionContract} (describeLossReductionContract) and emits it -- a real,
     * wired dispatch (ADR-0141: "an admitted token never falls back to native" on failure, never
     * a silent decline). Pins Triton explicitly via {@link LaneUnderTest#TRITON} (forced
     * {@code GraphExecutionMode.TRITON}) and asserts genuine lane execution via
     * {@link LaneUnderTest#assertEmittedInLane} before comparing bit-exact against
     * nativeEager(), exactly like {@link #meanSqErrLossCpuMlir} does for CPU-MLIR's own
     * authored-program consumer.
     */
    @ParameterizedTest(name = "mean_sqerr_loss Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void meanSqErrLossTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "mean_sqerr_loss Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /**
     * mean_sqerr_loss's CPU-MLIR path composes through the shared LossReductionContract
     * (kernelspec::describeLossReductionContract, LossReductionContract.cpp) and
     * CpuIRBuilder.cpp's emitLossReductionOp -- a real consumer, not a structural-only row.
     * Pins "MLIR CPU JIT" explicitly via
     * {@link LaneUnderTest#selectForPlan} (never AUTO's own silent-decline resolution) and asserts
     * the op was actually emitted in that lane via {@link LaneUnderTest#assertEmittedInLane}
     * before comparing bit-exact against nativeEager().
     */
    @ParameterizedTest(name = "mean_sqerr_loss CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void meanSqErrLossCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "mean_sqerr_loss CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> mseLossOutputs(sd, dtype, reduce));
    }

    private static Stream<Arguments> meanSqErrLossCpuMlirCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
            for (LossReduce reduce : LossReduce.values()) {
                out.add(Arguments.of(dtype, reduce));
            }
        }
        return out.stream();
    }

    // ======================================================================
    // 16c. mean_sqerr_loss, GRID-threshold count (order.blocks > 1 on every device-block
    // lane): LOSS_REDUCTION's declared order (KernelTemplates.h's nativeLossOrder) resolves
    // kernelspec::resolveReduceBlock(reduceKernelBlock(), count, GRID), the SAME call native
    // CUDA's getReduceDims (execution/cuda/LaunchDims.cu) makes for a plain reduceNumber --
    // reduceKernelBlock()'s 256-thread tier makes ANY count > 256 a real multi-block grid
    // (block.blocks == ceil(count / 256), capped at 512, ReduceBlock.cpp). 1024 elements
    // (32x32) gives blocks == 4, comfortably past that boundary, where LossStageHooks.h's
    // familyStages now splits the pass-fold into kernel_templates::appendFoldStages' per-pass
    // publish KernelStages plus a merge KernelStage -- the SAME split reduceStagesOf already
    // gives a plain REDUCE row's GRID fold -- instead of admitStreamedLossReduction declining
    // the row outright. MEAN_BY_NONZERO_WEIGHT_COUNT additionally forces the weighted-sum pass
    // AND the nonzero-weight-count pass (P == 2) through that same multi-block split together,
    // covering the merge's "run the output epilogue once on the merged scalars, never once per
    // block" requirement for both passes at once.
    // ======================================================================

    private static final long[] MSE_GRID_SHAPE = {32, 32};

    /** Deterministic weights with a real zero every 7th element, so
     *  MEAN_BY_NONZERO_WEIGHT_COUNT's count(weights != 0) pass is non-trivial over a GRID-sized
     *  tensor, not just a scalar/short-row special case. */
    private static INDArray mseGridWeights(DataType dtype) {
        long n = MSE_GRID_SHAPE[0] * MSE_GRID_SHAPE[1];
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = (i % 7 == 0) ? 0f : 1f + (i % 5) * 0.25f;
        }
        return Nd4j.createFromArray(data).reshape(MSE_GRID_SHAPE).castTo(dtype);
    }

    private static SDVariable[] mseLossGridOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, MSE_GRID_SHAPE, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, MSE_GRID_SHAPE, 0.8f));
        SDVariable weights = sd.constant("weights", mseGridWeights(dtype));
        SDVariable loss = new MeanSquaredErrorLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    private static Stream<Arguments> meanSqErrLossGridCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
            for (LossReduce reduce : List.of(LossReduce.SUM, LossReduce.MEAN_BY_WEIGHT,
                    LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)) {
                out.add(Arguments.of(dtype, reduce));
            }
        }
        return out.stream();
    }

    /** Forces order.blocks > 1 on Vulkan's own device-block lane -- see the class-level comment
     *  above for the exact threshold/split this exercises. */
    @ParameterizedTest(name = "mean_sqerr_loss GRID Vulkan dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossGridCases")
    void meanSqErrLossGridVulkan(DataType dtype, LossReduce reduce) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for mean_sqerr_loss GRID");
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                "mean_sqerr_loss GRID Vulkan dtype=" + dtype + " reduce=" + reduce,
                sd -> mseLossGridOutputs(sd, dtype, reduce));
    }

    /** Forces order.blocks > 1 on the Triton/NVRTC-PTX JitSimtLane realization -- the lane class
     *  whose own gridPrograms hook (JitSimtLane.h) dispatches real concurrent GRID blocks, not
     *  merely gridPass's sequential e.loop fallback. */
    @ParameterizedTest(name = "mean_sqerr_loss GRID Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossGridCases")
    void meanSqErrLossGridTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "mean_sqerr_loss GRID Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossGridOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** Forces order.blocks > 1 on CPU-MLIR's own streamed pass-fold path (gridPass's sequential
     *  e.loop fallback, since CpuExprLane has no gridPrograms hook). */
    @ParameterizedTest(name = "mean_sqerr_loss GRID CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossGridCases")
    void meanSqErrLossGridCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "mean_sqerr_loss GRID CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> mseLossGridOutputs(sd, dtype, reduce));
    }

    // ---------------------------------------------------------------------- 16b. mean_sqerr_loss,
    // integer/bool predictions+labels mixed with FLOAT weights (every LossReduce mode)

    private static SDVariable[] mseLossOutputsMixed(SameDiff sd, DataType predLabelDtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(predLabelDtype, new long[]{2, 3}, 3f));
        SDVariable labels = sd.constant("labels", randomish(predLabelDtype, new long[]{2, 3}, 1f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(DataType.FLOAT));
        SDVariable loss = new MeanSquaredErrorLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "mean_sqerr_loss Vulkan integer predictions/labels {0}")
    @MethodSource("lossIntegerDtypes")
    void meanSqErrLossVulkanIntegerInputs(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for mean_sqerr_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "mean_sqerr_loss Vulkan predLabelDtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossOutputsMixed(sd, dtype, reduce));
        }
    }

    /** CPU-MLIR counterpart of {@link #meanSqErrLossVulkanIntegerInputs}: same
     *  LossReductionContract/emitLossReductionOp consumer, INT32/INT64/UINT8/BOOL
     *  predictions+labels mixed with FLOAT weights. */
    @ParameterizedTest(name = "mean_sqerr_loss CPU-MLIR integer predictions/labels dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirIntegerCases")
    void meanSqErrLossCpuMlirIntegerInputs(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "mean_sqerr_loss CPU-MLIR predLabelDtype=" + dtype + " reduce=" + reduce,
                sd -> mseLossOutputsMixed(sd, dtype, reduce));
    }

    private static Stream<Arguments> meanSqErrLossCpuMlirIntegerCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : lossIntegerDtypes().toArray(DataType[]::new)) {
            for (LossReduce reduce : LossReduce.values()) {
                out.add(Arguments.of(dtype, reduce));
            }
        }
        return out.stream();
    }

    // ======================================================================
    // 17. mean_sqerr_loss_grad (Vulkan only; every LossReduce mode)
    // ======================================================================

    private static SDVariable[] mseLossBpOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        return new MeanSquaredErrorLossBp(sd, reduce, predictions, weights, labels).outputVariables();
    }

    @ParameterizedTest(name = "mean_sqerr_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void meanSqErrLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for mean_sqerr_loss_grad");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "mean_sqerr_loss_grad Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossBpOutputs(sd, dtype, reduce));
        }
    }

    /**
     * mean_sqerr_loss_grad's row carries the same
     * {@code .lossReductionAuthored({0, 1, 2, &meanSqErrLossProgram, 3})} authoring as the
     * forward row (see {@link #meanSqErrLossTriton}'s javadoc for the real Triton dispatch
     * derivation) -- {@code buildModule}/{@code buildSectionedModule}'s
     * {@code metaRow->lossReductionAuthored.present()} check does not distinguish forward from
     * grad rows.
     */
    @ParameterizedTest(name = "mean_sqerr_loss_grad Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void meanSqErrLossGradTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "mean_sqerr_loss_grad Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> mseLossBpOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /**
     * mean_sqerr_loss_grad's CPU-MLIR path: same LossReductionContract/emitLossReductionOp
     * consumer as the forward row, {@code isGrad=true} selecting the dLdp/dLdw/dLdl output
     * slots.
     */
    @ParameterizedTest(name = "mean_sqerr_loss_grad CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void meanSqErrLossGradCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "mean_sqerr_loss_grad CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> mseLossBpOutputs(sd, dtype, reduce));
    }

    // ---------------------------------------------------------------------- 17b. mean_sqerr_loss_grad,
    // integer/bool predictions+labels mixed with FLOAT weights (every LossReduce mode)

    private static SDVariable[] mseLossBpOutputsMixed(SameDiff sd, DataType predLabelDtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(predLabelDtype, new long[]{2, 3}, 3f));
        SDVariable labels = sd.constant("labels", randomish(predLabelDtype, new long[]{2, 3}, 1f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(DataType.FLOAT));
        return new MeanSquaredErrorLossBp(sd, reduce, predictions, weights, labels).outputVariables();
    }

    // ======================================================================
    // 17c. absolute_difference_loss (Vulkan only; every LossReduce mode, plus
    // integer/bool predictions+labels mixed with FLOAT weights -- same
    // LossReductionContract as mean_sqerr_loss, element program swapped to
    // |diff|/sign(diff))
    // ======================================================================

    private static SDVariable[] absDiffLossOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable loss = new AbsoluteDifferenceLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "absolute_difference_loss Vulkan {0}")
    @MethodSource("dtypes")
    void absoluteDifferenceLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for absolute_difference_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "absolute_difference_loss Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> absDiffLossOutputs(sd, dtype, reduce));
        }
    }

    /**
     * absolute_difference_loss's CPU-MLIR path: same LossReductionContract/emitLossReductionOp
     * consumer as mean_sqerr_loss, element program swapped to |diff|/sign(diff).
     */
    @ParameterizedTest(name = "absolute_difference_loss CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void absoluteDifferenceLossCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "absolute_difference_loss CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> absDiffLossOutputs(sd, dtype, reduce));
    }

    private static SDVariable[] absDiffLossOutputsMixed(SameDiff sd, DataType predLabelDtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(predLabelDtype, new long[]{2, 3}, 3f));
        SDVariable labels = sd.constant("labels", randomish(predLabelDtype, new long[]{2, 3}, 1f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(DataType.FLOAT));
        SDVariable loss = new AbsoluteDifferenceLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    /** CPU-MLIR counterpart of {@link #absoluteDifferenceLossVulkanIntegerInputs}. */
    @ParameterizedTest(name = "absolute_difference_loss CPU-MLIR integer predictions/labels dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirIntegerCases")
    void absoluteDifferenceLossCpuMlirIntegerInputs(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "absolute_difference_loss CPU-MLIR predLabelDtype=" + dtype + " reduce=" + reduce,
                sd -> absDiffLossOutputsMixed(sd, dtype, reduce));
    }

    @ParameterizedTest(name = "absolute_difference_loss Vulkan integer predictions/labels {0}")
    @MethodSource("lossIntegerDtypes")
    void absoluteDifferenceLossVulkanIntegerInputs(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for absolute_difference_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "absolute_difference_loss Vulkan predLabelDtype=" + dtype + " reduce=" + reduce,
                    sd -> absDiffLossOutputsMixed(sd, dtype, reduce));
        }
    }

    /**
     * absolute_difference_loss's row carries
     * {@code .lossReductionAuthored({0, 1, 2, &absoluteDifferenceLossProgram})} -- same real
     * Triton dispatch derivation as {@link #meanSqErrLossTriton}'s javadoc, element program
     * swapped to |diff|/sign(diff).
     */
    @ParameterizedTest(name = "absolute_difference_loss Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void absoluteDifferenceLossTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "absolute_difference_loss Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> absDiffLossOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    // ======================================================================
    // 17d. absolute_difference_loss_grad (Vulkan only; every LossReduce mode, plus
    // integer/bool predictions+labels mixed with FLOAT weights)
    // ======================================================================

    private static SDVariable[] absDiffLossBpOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        return new AbsoluteDifferenceLossBp(sd, reduce, predictions, weights, labels).outputVariables();
    }

    @ParameterizedTest(name = "absolute_difference_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void absoluteDifferenceLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for absolute_difference_loss_grad");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "absolute_difference_loss_grad Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> absDiffLossBpOutputs(sd, dtype, reduce));
        }
    }

    /**
     * absolute_difference_loss_grad's row carries the same
     * {@code .lossReductionAuthored({0, 1, 2, &absoluteDifferenceLossProgram, 3})} authoring as
     * the forward row -- same real Triton dispatch derivation as
     * {@link #meanSqErrLossTriton}'s javadoc.
     */
    @ParameterizedTest(name = "absolute_difference_loss_grad Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void absoluteDifferenceLossGradTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "absolute_difference_loss_grad Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> absDiffLossBpOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /**
     * absolute_difference_loss_grad's CPU-MLIR path: same LossReductionContract/
     * emitLossReductionOp consumer as the forward row, {@code isGrad=true} selecting the
     * dLdp/dLdw/dLdl output slots.
     */
    @ParameterizedTest(name = "absolute_difference_loss_grad CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void absoluteDifferenceLossGradCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "absolute_difference_loss_grad CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> absDiffLossBpOutputs(sd, dtype, reduce));
    }

    private static SDVariable[] absDiffLossBpOutputsMixed(SameDiff sd, DataType predLabelDtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(predLabelDtype, new long[]{2, 3}, 3f));
        SDVariable labels = sd.constant("labels", randomish(predLabelDtype, new long[]{2, 3}, 1f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(DataType.FLOAT));
        return new AbsoluteDifferenceLossBp(sd, reduce, predictions, weights, labels).outputVariables();
    }

    /**
     * Unlike the forward loss rows, which widen integer/bool predictions and labels to
     * pickFloatingType before computing E, every loss grad row admits floating predictions/labels
     * only (KDT_FLOAT_TYPES; DECLARE_TYPES inputs 0/2 ALL_FLOATS, BaseLossBp's output-type check),
     * so no lane is ever offered an integer grad call: building one must fail, on every backend.
     */
    @ParameterizedTest(name = "loss grad rejects integer predictions/labels {0}")
    @MethodSource("lossIntegerDtypes")
    void lossGradRejectsIntegerInputs(DataType dtype) {
        for (LossReduce reduce : LossReduce.values()) {
            String ctx = "predLabelDtype=" + dtype + " reduce=" + reduce;
            assertThrows(IllegalStateException.class,
                    () -> mseLossBpOutputsMixed(SameDiff.create(), dtype, reduce),
                    "mean_sqerr_loss_grad accepted integer predictions/labels: " + ctx);
            assertThrows(IllegalStateException.class,
                    () -> absDiffLossBpOutputsMixed(SameDiff.create(), dtype, reduce),
                    "absolute_difference_loss_grad accepted integer predictions/labels: " + ctx);
        }
    }

    // ======================================================================
    // 17e. hinge_loss / hinge_loss_grad (CPU-MLIR + Triton + Vulkan; every LossReduce
    // mode). Vulkan now covers every lossReductionAuthored row through
    // KernelExprLossToSpirv (VulkanOpLowerings.cpp, ADR-0141) -- the earlier
    // mean_sqerr_loss/_grad-only coverage gap (a hand-written catalog recipe) is closed;
    // see hingeLossVulkan/hingeLossGradVulkan below.
    // ======================================================================

    private static final float[] HINGE_LABELS = {0f, 1f, 0f, 1f, 1f, 0f};
    private static final float[] HINGE_PREDICTIONS = {0.5f, -0.3f, 1.2f, -0.8f, 0.1f, -1.5f};

    private static SDVariable[] hingeLossOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions",
                Nd4j.createFromArray(HINGE_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable labels = sd.constant("labels", Nd4j.createFromArray(HINGE_LABELS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable loss = new HingeLoss(sd, reduce, predictions, weights, labels).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "hinge_loss CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void hingeLossCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "hinge_loss CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> hingeLossOutputs(sd, dtype, reduce));
    }

    /** hinge_loss's row carries {@code .lossReductionAuthored({0, 1, 2, &hingeLossProgram})} --
     *  same real Triton dispatch derivation as {@link #meanSqErrLossTriton}'s javadoc, element
     *  program swapped to relu(1 - z*p) with z = 2*label - 1. */
    @ParameterizedTest(name = "hinge_loss Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void hingeLossTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "hinge_loss Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> hingeLossOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    private static SDVariable[] hingeLossBpOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions",
                Nd4j.createFromArray(HINGE_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable labels = sd.constant("labels", Nd4j.createFromArray(HINGE_LABELS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        return new HingeLossBp(sd, reduce, predictions, weights, labels).outputVariables();
    }

    @ParameterizedTest(name = "hinge_loss_grad CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void hingeLossGradCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "hinge_loss_grad CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> hingeLossBpOutputs(sd, dtype, reduce));
    }

    /** hinge_loss_grad's dE/dl is asymmetric (not -dE/dp): the row supplies its own
     *  dElementDLabels (LossReductionContract.h's own doc), so this exercises
     *  LossElementKind::D_LABELS binding a row-supplied graph rather than the shared
     *  negate-dE/dp default every mean_sqerr_loss_grad/absolute_difference_loss_grad case
     *  above exercises. */
    @ParameterizedTest(name = "hinge_loss_grad Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void hingeLossGradTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "hinge_loss_grad Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> hingeLossBpOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "hinge_loss Vulkan {0}")
    @MethodSource("dtypes")
    void hingeLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for hinge_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "hinge_loss Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> hingeLossOutputs(sd, dtype, reduce));
        }
    }

    @ParameterizedTest(name = "hinge_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void hingeLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for hinge_loss_grad");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "hinge_loss_grad Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> hingeLossBpOutputs(sd, dtype, reduce));
        }
    }

    // ======================================================================
    // 17f. huber_loss / huber_loss_grad (CPU-MLIR + Triton; every LossReduce mode).
    // delta is tArg0, no default -- exercises LossReductionContract::scalars.
    // ======================================================================

    private static final double HUBER_DELTA = 1.0;

    private static SDVariable[] huberLossOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable loss = new HuberLoss(sd, reduce, predictions, weights, labels, HUBER_DELTA).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "huber_loss CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void huberLossCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "huber_loss CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> huberLossOutputs(sd, dtype, reduce));
    }

    @ParameterizedTest(name = "huber_loss Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void huberLossTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "huber_loss Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> huberLossOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    private static SDVariable[] huberLossBpOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        return new HuberLossBp(sd, reduce, predictions, weights, labels, HUBER_DELTA).outputVariables();
    }

    @ParameterizedTest(name = "huber_loss_grad CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void huberLossGradCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "huber_loss_grad CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> huberLossBpOutputs(sd, dtype, reduce));
    }

    @ParameterizedTest(name = "huber_loss_grad Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void huberLossGradTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "huber_loss_grad Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> huberLossBpOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "huber_loss Vulkan {0}")
    @MethodSource("dtypes")
    void huberLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for huber_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "huber_loss Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> huberLossOutputs(sd, dtype, reduce));
        }
    }

    @ParameterizedTest(name = "huber_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void huberLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for huber_loss_grad");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "huber_loss_grad Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> huberLossBpOutputs(sd, dtype, reduce));
        }
    }

    // ======================================================================
    // 17g. log_loss / log_loss_grad (CPU-MLIR + Triton; every LossReduce mode).
    // epsilon is tArg0, no default. Predictions kept inside (0, 1) and labels in
    // {0, 1} -- log_loss's E = -label*log(p+eps) - (1-label)*log1p(eps-p) needs
    // p+eps > 0 and 1+eps-p > 0 to stay finite, same domain native requires.
    // ======================================================================

    private static final double LOG_LOSS_EPSILON = 1e-7;
    private static final float[] LOG_LOSS_PREDICTIONS = {0.2f, 0.8f, 0.5f, 0.3f, 0.7f, 0.4f};
    private static final float[] LOG_LOSS_LABELS = {0f, 1f, 1f, 0f, 1f, 0f};

    private static SDVariable[] logLossOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions",
                Nd4j.createFromArray(LOG_LOSS_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable labels = sd.constant("labels",
                Nd4j.createFromArray(LOG_LOSS_LABELS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable loss = new LogLoss(sd, reduce, predictions, weights, labels, LOG_LOSS_EPSILON).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "log_loss CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void logLossCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "log_loss CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> logLossOutputs(sd, dtype, reduce));
    }

    /** log_loss's dE/dl is asymmetric (its own dElementDLabels), exercising LossElementKind::
     *  D_LABELS binding a row-supplied graph, same as {@link #hingeLossGradTriton}. */
    @ParameterizedTest(name = "log_loss Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void logLossTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "log_loss Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> logLossOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    private static SDVariable[] logLossBpOutputs(SameDiff sd, DataType dtype, LossReduce reduce) {
        SDVariable predictions = sd.constant("predictions",
                Nd4j.createFromArray(LOG_LOSS_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable labels = sd.constant("labels",
                Nd4j.createFromArray(LOG_LOSS_LABELS.clone()).reshape(2, 3).castTo(dtype));
        SDVariable weights = sd.constant("weights",
                Nd4j.createFromArray(MSE_WEIGHTS.clone()).reshape(2, 3).castTo(dtype));
        return new LogLossBp(sd, reduce, predictions, weights, labels, LOG_LOSS_EPSILON).outputVariables();
    }

    @ParameterizedTest(name = "log_loss_grad CPU-MLIR dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void logLossGradCpuMlir(DataType dtype, LossReduce reduce) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, "log_loss_grad CPU-MLIR dtype=" + dtype + " reduce=" + reduce,
                sd -> logLossBpOutputs(sd, dtype, reduce));
    }

    @ParameterizedTest(name = "log_loss_grad Triton dtype={0} reduce={1}")
    @MethodSource("meanSqErrLossCpuMlirCases")
    void logLossGradTriton(DataType dtype, LossReduce reduce) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, "log_loss_grad Triton dtype=" + dtype + " reduce=" + reduce,
                    sd -> logLossBpOutputs(sd, dtype, reduce));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "log_loss Vulkan {0}")
    @MethodSource("dtypes")
    void logLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for log_loss");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "log_loss Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> logLossOutputs(sd, dtype, reduce));
        }
    }

    @ParameterizedTest(name = "log_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void logLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for log_loss_grad");
        for (LossReduce reduce : LossReduce.values()) {
            runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                    "log_loss_grad Vulkan dtype=" + dtype + " reduce=" + reduce,
                    sd -> logLossBpOutputs(sd, dtype, reduce));
        }
    }

    // ======================================================================
    // 17h. LossWeightsShape axis (SCALAR / BROADCAST), CPU-MLIR + Triton, every
    // lossReductionAuthored forward row, one representative reduction mode
    // (MEAN_BY_WEIGHT: the one mode every SCALAR/BROADCAST branch in
    // lossReductionProgramOf actually differs on). Every mode is already swept
    // per row above with SAME_SHAPE weights; this isolates
    // LossReductionContract::weightsKind itself (describeLossReductionContractCore's
    // classifyWeightsShape: SCALAR = a single-element weights array, BROADCAST =
    // same rank as predictions/labels with at least one dim of size 1). A forward
    // row's one output is never sumsToWeightsShape under any weightsKind
    // (LossReductionOutput's own doc), so both lane-execute here exactly like the
    // SAME_SHAPE cases above -- this is NOT a decline test.
    // ======================================================================

    private interface LossRowOutputs {
        SDVariable[] build(SameDiff sd, DataType dtype, SDVariable weights);
    }

    private static Stream<Arguments> weightsShapeForwardRows() {
        LossRowOutputs mse = (sd, dtype, w) -> new SDVariable[]{new MeanSquaredErrorLoss(sd,
                LossReduce.MEAN_BY_WEIGHT, sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)),
                w, sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f))).outputVariable()};
        LossRowOutputs absDiff = (sd, dtype, w) -> new SDVariable[]{new AbsoluteDifferenceLoss(sd,
                LossReduce.MEAN_BY_WEIGHT, sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)),
                w, sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f))).outputVariable()};
        LossRowOutputs hinge = (sd, dtype, w) -> new SDVariable[]{new HingeLoss(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", Nd4j.createFromArray(HINGE_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype)),
                w, sd.constant("labels", Nd4j.createFromArray(HINGE_LABELS.clone()).reshape(2, 3).castTo(dtype)))
                .outputVariable()};
        LossRowOutputs huber = (sd, dtype, w) -> new SDVariable[]{new HuberLoss(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)), w,
                sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f)), HUBER_DELTA).outputVariable()};
        LossRowOutputs log = (sd, dtype, w) -> new SDVariable[]{new LogLoss(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", Nd4j.createFromArray(LOG_LOSS_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype)),
                w, sd.constant("labels", Nd4j.createFromArray(LOG_LOSS_LABELS.clone()).reshape(2, 3).castTo(dtype)),
                LOG_LOSS_EPSILON).outputVariable()};
        List<Arguments> out = new ArrayList<>();
        for (Arguments row : List.of(Arguments.of("mean_sqerr_loss", mse), Arguments.of("absolute_difference_loss", absDiff),
                Arguments.of("hinge_loss", hinge), Arguments.of("huber_loss", huber), Arguments.of("log_loss", log))) {
            Object[] args = row.get();
            for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
                out.add(Arguments.of(args[0], args[1], dtype));
            }
        }
        return out.stream();
    }

    private static SDVariable scalarWeight(SameDiff sd, DataType dtype) {
        return sd.constant("weights", Nd4j.scalar(1.5f).castTo(dtype));
    }

    private static SDVariable broadcastWeight(SameDiff sd, DataType dtype) {
        return sd.constant("weights", Nd4j.createFromArray(1f, 2f).reshape(2, 1).castTo(dtype));
    }

    @ParameterizedTest(name = "{0} CPU-MLIR SCALAR-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeScalarCpuMlir(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, opLabel + " CPU-MLIR SCALAR-weights dtype=" + dtype,
                sd -> builder.build(sd, dtype, scalarWeight(sd, dtype)));
    }

    @ParameterizedTest(name = "{0} CPU-MLIR BROADCAST-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeBroadcastCpuMlir(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, opLabel + " CPU-MLIR BROADCAST-weights dtype=" + dtype,
                sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
    }

    @ParameterizedTest(name = "{0} Triton SCALAR-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeScalarTriton(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, opLabel + " Triton SCALAR-weights dtype=" + dtype,
                    sd -> builder.build(sd, dtype, scalarWeight(sd, dtype)));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "{0} Triton BROADCAST-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeBroadcastTriton(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, opLabel + " Triton BROADCAST-weights dtype=" + dtype,
                    sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "{0} Vulkan SCALAR-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeScalarVulkan(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for " + opLabel);
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN, opLabel + " Vulkan SCALAR-weights dtype=" + dtype,
                sd -> builder.build(sd, dtype, scalarWeight(sd, dtype)));
    }

    @ParameterizedTest(name = "{0} Vulkan BROADCAST-weights dtype={2}")
    @MethodSource("weightsShapeForwardRows")
    void lossWeightsShapeBroadcastVulkan(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for " + opLabel);
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN, opLabel + " Vulkan BROADCAST-weights dtype=" + dtype,
                sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
    }

    // ======================================================================
    // 17i. dLdw under LossWeightsShape::BROADCAST, TRAILING axis only: every
    // position/chunk-at-a-time lane (CPU-MLIR, Triton, Vulkan) now folds dLdw's
    // broadcast-axis sum through kernelspec::emitLossBroadcastSegmentFold
    // (KernelTemplates.h): an outer loop over weights-index segments, each
    // segment's own inner streamed tree-reduction (termSumPass() +
    // streamedGeometry() + runStreamedPasses(), the SAME machinery pass0/pass1
    // already use for the whole-tensor fold), reusing the segment extent/axes
    // kernelExprBroadcastAxes derives. admitLossBroadcastSegmentFold is the one
    // admission authority every lane's cpuLossLowersReason/tritonLossLowersReason/
    // vulkanKernelExprLossRejection calls for a sumsToWeightsShape output; it
    // still declines a non-trailing-axis broadcast (the lane's own EXPAND-REDUCE
    // "last axis only" convention), but a trailing-axis BROADCAST weights shape
    // (the only shape these _grad rows exercise) now compiles -- not declines --
    // on every lane, and must match the helpers-off/DSP-off native reference
    // bit-for-bit, just like the forward-row BROADCAST tests above.
    // ======================================================================

    private static Stream<Arguments> weightsShapeGradRows() {
        LossRowOutputs mseGrad = (sd, dtype, w) -> new MeanSquaredErrorLossBp(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)), w,
                sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f))).outputVariables();
        LossRowOutputs absDiffGrad = (sd, dtype, w) -> new AbsoluteDifferenceLossBp(sd,
                LossReduce.MEAN_BY_WEIGHT, sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)),
                w, sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f))).outputVariables();
        LossRowOutputs hingeGrad = (sd, dtype, w) -> new HingeLossBp(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", Nd4j.createFromArray(HINGE_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype)),
                w, sd.constant("labels", Nd4j.createFromArray(HINGE_LABELS.clone()).reshape(2, 3).castTo(dtype)))
                .outputVariables();
        LossRowOutputs huberGrad = (sd, dtype, w) -> new HuberLossBp(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", randomish(dtype, new long[]{2, 3}, 1f)), w,
                sd.constant("labels", randomish(dtype, new long[]{2, 3}, 0.8f)), HUBER_DELTA).outputVariables();
        LossRowOutputs logGrad = (sd, dtype, w) -> new LogLossBp(sd, LossReduce.MEAN_BY_WEIGHT,
                sd.constant("predictions", Nd4j.createFromArray(LOG_LOSS_PREDICTIONS.clone()).reshape(2, 3).castTo(dtype)),
                w, sd.constant("labels", Nd4j.createFromArray(LOG_LOSS_LABELS.clone()).reshape(2, 3).castTo(dtype)),
                LOG_LOSS_EPSILON).outputVariables();
        List<Arguments> out = new ArrayList<>();
        for (Arguments row : List.of(Arguments.of("mean_sqerr_loss_grad", mseGrad),
                Arguments.of("absolute_difference_loss_grad", absDiffGrad), Arguments.of("hinge_loss_grad", hingeGrad),
                Arguments.of("huber_loss_grad", huberGrad), Arguments.of("log_loss_grad", logGrad))) {
            Object[] args = row.get();
            for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
                out.add(Arguments.of(args[0], args[1], dtype));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} CPU-MLIR BROADCAST-weights dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradRows")
    void lossGradBroadcastWeightsCpuMlir(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR, opLabel + " CPU-MLIR BROADCAST-weights dLdw dtype=" + dtype,
                sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
    }

    /**
     * Same row/weights-shape matrix as {@link #lossGradBroadcastWeightsCpuMlir}, forced onto the
     * Triton lane (tritonCompileAll(true)). Regression guard for both the
     * KernelSpecOpTable.cpp .reduceBlock(reduceKernelBlock()) fix (hinge_loss_grad/
     * huber_loss_grad/log_loss_grad previously hit kernel_templates::nativeLossOrder's "states no
     * reduction block to fold in" admission/build mismatch before ever reaching the
     * sumsToWeightsShape check) and the newer
     * kernelspec::emitLossBroadcastSegmentFold wiring (TritonKernelExprLane.cpp's
     * tritonLossLowersReason/emitKernelExprLoss): a trailing-axis BROADCAST weights dLdw must now
     * compile on Triton and match native bit-for-bit, not merely decline cleanly.
     */
    @ParameterizedTest(name = "{0} Triton BROADCAST-weights dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradRows")
    void lossGradBroadcastWeightsTriton(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON, opLabel + " Triton BROADCAST-weights dLdw dtype=" + dtype,
                    sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "{0} Vulkan BROADCAST-weights dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradRows")
    void lossGradBroadcastWeightsVulkan(String opLabel, LossRowOutputs builder, DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for " + opLabel);
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN, opLabel + " Vulkan BROADCAST-weights dLdw dtype=" + dtype,
                sd -> builder.build(sd, dtype, broadcastWeight(sd, dtype)));
    }

    /**
     * Standalone isolation of the mean_sqerr_loss_grad Triton dtype=FLOAT
     * reduce=MEAN_BY_WEIGHT output#1 (dL/dweights), extracted from the full
     * {@code meanSqErrLossCpuMlirCases} matrix so it can be run and iterated on alone:
     * {@code mvn test -Dtest=BackpropLossLaneParityTest#meanSqErrLossGradTritonMeanByWeightFloatIsolation}.
     * Weights are {@code MSE_WEIGHTS} reshaped to the data shape (LossWeightsShape.SAME_SHAPE),
     * never SCALAR or BROADCAST. Regression guard for the pass1 sum(E * weightsElem) raw-bit fix
     * (ReducePass::mapMaterialized, ReduceContract.cpp's reduceUpdate, LossReductionContract.cpp's
     * WEIGHTED_MEAN_BY_WEIGHTS pass1): before that fix, an FMA-contracting lane could fuse
     * pass1's multiply into its SUM accumulate, diverging from native's own separate
     * EWeighted = E.applyTrueBroadcast(Multiply, weightsBroad, ...) then
     * EWeighted.reduceNumber(Sum, ...) (meanSqErr.cpp case 2) by a few ULP -- expected GREEN now
     * that pass1 is mapMaterialized and routes its SUM step through kernelspec::materializedSum.
     */
    @Test
    void meanSqErrLossGradTritonMeanByWeightFloatIsolation() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "mean_sqerr_loss_grad Triton dtype=FLOAT reduce=MEAN_BY_WEIGHT (isolation)",
                    sd -> mseLossBpOutputs(sd, DataType.FLOAT, LossReduce.MEAN_BY_WEIGHT));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    // ======================================================================
    // 17j. dLdw under LossWeightsShape::BROADCAST, general axis sets: a leading
    // axis, a middle axis, two non-adjacent axes, and an extent (70) wide enough to
    // force a lane's multi-round/multi-chunk fold path -- kernelspec::lossBroadcastFlatOffset's
    // general addressing (KernelTemplates.h), not the earlier trailing-axis-only special case.
    // Scoped to the three randomish-based rows (mean_sqerr/absolute_difference/huber _grad):
    // their per-element formula is orthogonal to this axis-addressing fix, and hinge/log's
    // fixed-size constant arrays do not generalize to these shapes; every row shares the
    // identical addressing code path this exercises.
    // ======================================================================

    private enum AxisGeneralRow { MEAN_SQERR, ABS_DIFF, HUBER }

    private static String axisGeneralRowLabel(AxisGeneralRow row) {
        switch (row) {
            case MEAN_SQERR: return "mean_sqerr_loss_grad";
            case ABS_DIFF: return "absolute_difference_loss_grad";
            case HUBER: return "huber_loss_grad";
            default: throw new IllegalStateException("unhandled row " + row);
        }
    }

    private static SDVariable[] buildAxisGeneralRow(AxisGeneralRow row, SameDiff sd, DataType dtype,
                                                      long[] dataShape, SDVariable weights) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, dataShape, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, dataShape, 0.8f));
        switch (row) {
            case MEAN_SQERR:
                return new MeanSquaredErrorLossBp(sd, LossReduce.MEAN_BY_WEIGHT, predictions, weights, labels)
                        .outputVariables();
            case ABS_DIFF:
                return new AbsoluteDifferenceLossBp(sd, LossReduce.MEAN_BY_WEIGHT, predictions, weights, labels)
                        .outputVariables();
            case HUBER:
                return new HuberLossBp(sd, LossReduce.MEAN_BY_WEIGHT, predictions, weights, labels, HUBER_DELTA)
                        .outputVariables();
            default:
                throw new IllegalStateException("unhandled row " + row);
        }
    }

    private static long[] axisGeneralDataShape(String shapeLabel) {
        switch (shapeLabel) {
            case "LEADING": return new long[]{2, 3};
            case "MIDDLE": return new long[]{2, 3, 4};
            case "NONADJACENT": return new long[]{2, 3, 4};
            case "WIDE70": return new long[]{3, 70};
            default: throw new IllegalStateException("unhandled shape " + shapeLabel);
        }
    }

    /** LEADING: weights {1,3} (axis0 broadcast). MIDDLE: weights {2,1,4} (axis1 broadcast,
     *  axis0/axis2 kept). NONADJACENT: weights {1,3,1} (axis0 AND axis2 broadcast, non-adjacent,
     *  axis1 kept between them). WIDE70: weights {3,1} (axis1 broadcast, extent=70 -- wide
     *  enough to force a lane whose own fold width is less than 70 through its multi-round/
     *  multi-chunk path, not just a single in-register round). */
    private static SDVariable axisGeneralWeights(SameDiff sd, DataType dtype, String shapeLabel) {
        switch (shapeLabel) {
            case "LEADING":
                return sd.constant("weights", Nd4j.createFromArray(1f, 2f, 3f).reshape(1, 3).castTo(dtype));
            case "MIDDLE":
                return sd.constant("weights",
                        Nd4j.createFromArray(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f).reshape(2, 1, 4).castTo(dtype));
            case "NONADJACENT":
                return sd.constant("weights", Nd4j.createFromArray(1f, 2f, 3f).reshape(1, 3, 1).castTo(dtype));
            case "WIDE70":
                return sd.constant("weights", randomish(dtype, new long[]{3, 1}, 1f));
            default:
                throw new IllegalStateException("unhandled shape " + shapeLabel);
        }
    }

    private static Stream<Arguments> weightsShapeGradAxisGeneralRows() {
        List<Arguments> out = new ArrayList<>();
        for (AxisGeneralRow row : AxisGeneralRow.values()) {
            for (String shapeLabel : List.of("LEADING", "MIDDLE", "NONADJACENT", "WIDE70")) {
                for (DataType dtype : List.of(DataType.DOUBLE, DataType.FLOAT)) {
                    Function<SameDiff, SDVariable[]> build = sd ->
                            buildAxisGeneralRow(row, sd, dtype, axisGeneralDataShape(shapeLabel),
                                    axisGeneralWeights(sd, dtype, shapeLabel));
                    out.add(Arguments.of(axisGeneralRowLabel(row), build, dtype, shapeLabel));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} CPU-MLIR BROADCAST[{3}] dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradAxisGeneralRows")
    void lossGradBroadcastWeightsAxisGeneralCpuMlir(String opLabel, Function<SameDiff, SDVariable[]> build,
                                                     DataType dtype, String shapeLabel) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                opLabel + " CPU-MLIR BROADCAST[" + shapeLabel + "] dLdw dtype=" + dtype, build);
    }

    @ParameterizedTest(name = "{0} Triton BROADCAST[{3}] dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradAxisGeneralRows")
    void lossGradBroadcastWeightsAxisGeneralTriton(String opLabel, Function<SameDiff, SDVariable[]> build,
                                                    DataType dtype, String shapeLabel) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    opLabel + " Triton BROADCAST[" + shapeLabel + "] dLdw dtype=" + dtype, build);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "{0} Vulkan BROADCAST[{3}] dLdw raw-bit dtype={2}")
    @MethodSource("weightsShapeGradAxisGeneralRows")
    void lossGradBroadcastWeightsAxisGeneralVulkan(String opLabel, Function<SameDiff, SDVariable[]> build,
                                                    DataType dtype, String shapeLabel) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for " + opLabel);
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                opLabel + " Vulkan BROADCAST[" + shapeLabel + "] dLdw dtype=" + dtype, build);
    }

    // ======================================================================
    // 17k. dLdw under LossWeightsShape::BROADCAST, GRID-threshold row count
    // (order.blocks > 1 on the pass-fold's own whole-row order, total count >
    // 256): regression guard for the coverage gap nativeLossOrder's GRID
    // declaration (section 16c above) caused in admitLossBroadcastSegmentFold
    // -- kernelspec::nativeLossBroadcastSegmentOrder / loss_stage::
    // segmentOrderOf (KernelTemplates.h / LossStageHooks.h) now resolve the
    // segment's OWN one-block along-dimension order (native's
    // reduceAlongDimension -> execution/cuda/LaunchDims.cu's
    // getReduceAlongDimDims, keyed on the segment's own length), never the
    // row's whole-tensor GRID order -- so a long BROADCAST-weights row's dLdw
    // segment fold must still compile (not decline to native supply) even
    // though the SAME row's pass-fold now runs order.blocks > 1. 4x300 (1200
    // elements, row order.blocks == ceil(1200/256) == 5) with weights {4,1}
    // broadcasting along axis 1 gives a 300-element segment -- itself > 256,
    // so the segment's own single-block 256-thread tier grid-strides within
    // one block exactly as native's per-TAD kernel does -- long enough for
    // both the row's GRID fold and the segment's own BLOCK fold to matter at
    // once, not merely one or the other.
    // ======================================================================

    private static final long[] MSE_GRID_BROADCAST_DATA_SHAPE = {4, 300};

    private static SDVariable[] mseLossGradGridBroadcastOutputs(SameDiff sd, DataType dtype) {
        SDVariable predictions = sd.constant("predictions", randomish(dtype, MSE_GRID_BROADCAST_DATA_SHAPE, 1f));
        SDVariable labels = sd.constant("labels", randomish(dtype, MSE_GRID_BROADCAST_DATA_SHAPE, 0.8f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{4, 1}, 1f));
        return new MeanSquaredErrorLossBp(sd, LossReduce.MEAN_BY_WEIGHT, predictions, weights, labels)
                .outputVariables();
    }

    @ParameterizedTest(name = "mean_sqerr_loss_grad GRID-BROADCAST Vulkan dtype={0}")
    @MethodSource("dtypes")
    void meanSqErrLossGradGridBroadcastVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for mean_sqerr_loss_grad GRID-BROADCAST");
        runLaneAndAssertEmitted(LaneUnderTest.VULKAN,
                "mean_sqerr_loss_grad GRID-BROADCAST Vulkan dtype=" + dtype,
                sd -> mseLossGradGridBroadcastOutputs(sd, dtype));
    }

    @ParameterizedTest(name = "mean_sqerr_loss_grad GRID-BROADCAST Triton dtype={0}")
    @MethodSource("dtypes")
    void meanSqErrLossGradGridBroadcastTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                    "mean_sqerr_loss_grad GRID-BROADCAST Triton dtype=" + dtype,
                    sd -> mseLossGradGridBroadcastOutputs(sd, dtype));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    @ParameterizedTest(name = "mean_sqerr_loss_grad GRID-BROADCAST CPU-MLIR dtype={0}")
    @MethodSource("dtypes")
    void meanSqErrLossGradGridBroadcastCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                "mean_sqerr_loss_grad GRID-BROADCAST CPU-MLIR dtype=" + dtype,
                sd -> mseLossGradGridBroadcastOutputs(sd, dtype));
    }

    // ======================================================================
    // 18. distillation_kl_loss (temperature/alpha/hard-label combos; Vulkan, Triton and CPU-MLIR)
    // ======================================================================

    // {temperature, alpha, labels wired (1) or not (0)}: alpha < 1 without labels (no cross-entropy term), alpha >= 1
    // (the labels are never read, wired or not), alpha < 1 with labels (the gathered class term: two rows in range
    // and two out of it), alpha 0 (the KL scale is 0) and the labels wired and unused.
    private static final double[][] DISTILL_TEMP_ALPHA = {
            {4.0, 0.5, 0}, {2.0, 1.0, 0}, {4.0, 0.5, 1}, {1.0, 0.0, 1}, {2.0, 1.0, 1}};
    // 4 rows of 6 classes: the class count is no power of two, so the declared class fold's tail is exercised.
    private static final long[] DISTILL_SHAPE = {4, 6};
    // The 4 rows' class indices: two in range, a negative one and one equal to the class count.
    private static final long[] DISTILL_LABELS = {2, 5, -1, 6};

    private static String distillAxis(double[] ta) {
        return " temperature=" + ta[0] + " alpha=" + ta[1] + " labels=" + (ta[2] != 0);
    }

    private static SDVariable[] distillLossOutputs(SameDiff sd, DataType dtype, double[] ta) {
        SDVariable student = sd.constant("student", randomish(dtype, DISTILL_SHAPE, 1f));
        SDVariable teacher = sd.constant("teacher", randomish(dtype, DISTILL_SHAPE, 0.6f));
        SDVariable loss = ta[2] != 0
                ? new DistillationKLLoss(sd, student, teacher,
                        sd.constant("labels", Nd4j.createFromArray(DISTILL_LABELS)), ta[0], ta[1]).outputVariable()
                : new DistillationKLLoss(sd, student, teacher, ta[0], ta[1]).outputVariable();
        return new SDVariable[]{loss};
    }

    @ParameterizedTest(name = "distillation_kl_loss Vulkan {0}")
    @MethodSource("dtypes")
    void distillationKlLossVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for distillation_kl_loss");
        for (double[] ta : DISTILL_TEMP_ALPHA) {
            INDArray[] expected = nativeEager(sd -> distillLossOutputs(sd, dtype, ta));
            INDArray[] actual = runAuto(sd -> distillLossOutputs(sd, dtype, ta));
            compareAll(expected, actual, "distillation_kl_loss Vulkan dtype=" + dtype + distillAxis(ta));
        }
    }

    /**
     * distillation_kl_loss is the row-statistics NORM program {@code NormExpansion::DISTILLATION_KL}: the Triton
     * lane runs its two stages (each row's statistics through the declared class tree, then the rows fold and
     * the hard label's gathered class term) and the result is compared with native bit for bit over the
     * temperature/alpha/hard-label axis. The lane must actually have executed it
     * ({@link #runLaneAndAssertEmitted}), never a native fallback.
     */
    @ParameterizedTest(name = "distillation_kl_loss Triton {0}")
    @MethodSource("dtypes")
    void distillationKlLossTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            for (double[] ta : DISTILL_TEMP_ALPHA) {
                runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                        "distillation_kl_loss Triton dtype=" + dtype + distillAxis(ta),
                        sd -> distillLossOutputs(sd, dtype, ta));
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** CPU-MLIR counterpart of {@link #distillationKlLossTriton}: the MLIR CPU JIT lane is pinned for every
     *  segment and asserted to have executed the row. */
    @ParameterizedTest(name = "distillation_kl_loss CPU-MLIR {0}")
    @MethodSource("dtypes")
    void distillationKlLossCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (double[] ta : DISTILL_TEMP_ALPHA) {
            runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                    "distillation_kl_loss CPU-MLIR dtype=" + dtype + distillAxis(ta),
                    sd -> distillLossOutputs(sd, dtype, ta));
        }
    }

    // ======================================================================
    // 19. distillation_kl_loss_grad (temperature/alpha/hard-label combos; Vulkan, Triton and CPU-MLIR)
    // ======================================================================

    private static SDVariable[] distillLossBpOutputs(SameDiff sd, DataType dtype, double[] ta) {
        SDVariable student = sd.constant("student", randomish(dtype, DISTILL_SHAPE, 1f));
        SDVariable teacher = sd.constant("teacher", randomish(dtype, DISTILL_SHAPE, 0.6f));
        return ta[2] != 0
                ? new DistillationKLLossBp(sd, student, teacher,
                        sd.constant("labels", Nd4j.createFromArray(DISTILL_LABELS)), ta[0], ta[1]).outputVariables()
                : new DistillationKLLossBp(sd, student, teacher, ta[0], ta[1]).outputVariables();
    }

    @ParameterizedTest(name = "distillation_kl_loss_grad Vulkan {0}")
    @MethodSource("dtypes")
    void distillationKlLossGradVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for distillation_kl_loss_grad");
        for (double[] ta : DISTILL_TEMP_ALPHA) {
            INDArray[] expected = nativeEager(sd -> distillLossBpOutputs(sd, dtype, ta));
            INDArray[] actual = runAuto(sd -> distillLossBpOutputs(sd, dtype, ta));
            compareAll(expected, actual, "distillation_kl_loss_grad Vulkan dtype=" + dtype + distillAxis(ta));
        }
    }

    /**
     * distillation_kl_loss_grad is the same row-statistics program read back per element
     * ({@code NormExpansion::DISTILLATION_KL_BP}): one row stage folds each row's statistics through the declared
     * class tree and stores the student's gradient (the epilogue) and the teacher's (the one direct parameter
     * output), with the hard label's class position handed to the program as a value. Both outputs are compared
     * with native bit for bit, and the Triton lane must actually have executed the row.
     */
    @ParameterizedTest(name = "distillation_kl_loss_grad Triton {0}")
    @MethodSource("dtypes")
    void distillationKlLossGradTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            for (double[] ta : DISTILL_TEMP_ALPHA) {
                runLaneAndAssertEmitted(LaneUnderTest.TRITON,
                        "distillation_kl_loss_grad Triton dtype=" + dtype + distillAxis(ta),
                        sd -> distillLossBpOutputs(sd, dtype, ta));
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** CPU-MLIR counterpart of {@link #distillationKlLossGradTriton}. */
    @ParameterizedTest(name = "distillation_kl_loss_grad CPU-MLIR {0}")
    @MethodSource("dtypes")
    void distillationKlLossGradCpuMlir(DataType dtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(), "CPU-MLIR: targets the native CPU backend");
        for (double[] ta : DISTILL_TEMP_ALPHA) {
            runLaneAndAssertEmitted(LaneUnderTest.CPU_MLIR,
                    "distillation_kl_loss_grad CPU-MLIR dtype=" + dtype + distillAxis(ta),
                    sd -> distillLossBpOutputs(sd, dtype, ta));
        }
    }
}
