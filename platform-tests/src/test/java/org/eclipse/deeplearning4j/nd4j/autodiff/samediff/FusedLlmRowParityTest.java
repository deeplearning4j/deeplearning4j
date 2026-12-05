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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Cross-dtype / view / empty-array parity for the two {@code FUSED_LLM} KernelSpec rows
 * under ADR-0141: {@code fused_bias_dropout_residual}
 * ({@link FusedBiasDropoutResidual}, {@code ops/declarable/generic/nn/fused_llm_ops.cpp},
 * {@code helpers/cpu/fused_llm_ops.cpp}'s {@code fusedBiasDropoutResidual_}) and
 * {@code fused_rms_norm_swiglu} ({@link FusedRmsNormSwiGLU},
 * {@code helpers/impl/fused_rms_norm_swiglu.cpp}'s {@code fusedRmsNormSwiGLU}, which is itself two
 * independent {@code rmsNormLinear} calls -- each rounded to the input's storage dtype -- followed
 * by one {@code siluAndMul}).
 *
 * <p>Every case below executes the fused op directly (no SameDiff graph, no DSP plan) via
 * {@code Nd4j.exec(...)}, so it exercises whichever backend is active
 * ({@code -Dbackend.artifactId=nd4j-native}, {@code nd4j-cuda-12.9} or {@code nd4j-vulkan}) through
 * its raw op-execution path -- the exact surface {@code VulkanOpLowerings.cpp}'s
 * {@code FUSED_BIAS_DROPOUT_RESIDUAL} case and the existing
 * {@code lowerBlockFusedProjection}-based {@code FUSED_RMS_NORM_SWIGLU} case lower to on the Vulkan
 * backend, and the native CPU/CUDA helpers execute directly on the other two backends.
 *
 * <p><b>Scope note (read before extending):</b> Triton admits neither row (both
 * stay {@code KernelCategory::FUSED_LLM} with no {@code kernelExprMapProgram} body in
 * {@code KernelSpecOpTable.cpp}, so {@code TritonIRBuilder.cpp}'s {@code isTritonMappable} falls
 * through to native for both -- see {@link TritonFusedElementwiseChainParityTest}'s class javadoc,
 * which documents the identical fall-through for these same two rows). Admitting
 * {@code fused_bias_dropout_residual} specifically requires wiring a random-state argument slot
 * ({@code isRandomState}/{@code RandomUse}) through {@code TritonGraphBackend_compile.cu} /
 * {@code TritonGraphBackend_kernel.cu} -- files outside the {@code TritonIRBuilder*.cpp} surface --
 * and no existing Triton-admitted row currently exercises that path to mirror. Admitting
 * {@code fused_rms_norm_swiglu} requires a KernelSpec DSL extension: {@code ExprOp::STORAGE_ROUND}
 * (see {@code impl/KernelExpr.cpp}, {@code NvrtcKernelExprLane.h}'s {@code storage} field) rounds to
 * exactly one lane-wide dtype, but this op needs two independent rounding points (each
 * projection to the input dtype, then the final {@code silu * up} to the output dtype) inside one
 * epilogue -- a currently-unsupported shape for the existing {@code MatmulProgram} epilogue model.
 * Neither gap is implemented here.
 * This test therefore validates NUMERIC correctness of the op on every backend that already
 * executes it (all three, via native fallback) plus the new Vulkan training-mode-dropout /
 * grid-stride lowering; it does not assert Triton single-launch GPU fusion for either op.
 */
class FusedLlmRowParityTest {

    private enum DropoutMode { INFERENCE, TRAIN_SEEDED, TRAIN_SEED_ZERO }

    private static final long ROWS = 5;
    private static final long HIDDEN = 8;
    private static final long INTERMEDIATE = 6;
    private static final double EPSILON = 1e-5;
    private static final double DROPOUT_PROB = 0.3;
    private static final long FIXED_SEED = 12345L;
    private static final long CONTEXT_RESET_SEED = 777L;

    // ---------------------------------------------------------------- helpers: data construction

    private static INDArray ramp2d(DataType dtype, long rows, long cols, int phase) {
        double[] values = new double[(int) (rows * cols)];
        for (int i = 0; i < values.length; i++) {
            values[i] = ((i * 37 + phase * 13) % 23 - 11) / 6.0;
        }
        return Nd4j.createFromArray(values).castTo(dtype).reshape(rows, cols);
    }

    private static INDArray ramp1d(DataType dtype, long length, int phase) {
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = ((i * 19 + phase * 7) % 17 - 8) / 5.0;
        }
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    /** A non-zero-offset, non-contiguous (row stride &gt; column count) view over the same values. */
    private static INDArray asView2d(INDArray dense) {
        long rows = dense.size(0);
        long cols = dense.size(1);
        INDArray wide = Nd4j.create(dense.dataType(), rows, cols + 3);
        wide.put(new INDArrayIndex[]{NDArrayIndex.all(), NDArrayIndex.interval(1, cols + 1)}, dense);
        return wide.get(NDArrayIndex.all(), NDArrayIndex.interval(1, cols + 1));
    }

    /** A non-zero-offset 1-D view over the same values. */
    private static INDArray asView1d(INDArray dense) {
        long length = dense.size(0);
        INDArray wide = Nd4j.create(dense.dataType(), length + 3);
        wide.put(new INDArrayIndex[]{NDArrayIndex.interval(1, length + 1)}, dense);
        return wide.get(NDArrayIndex.interval(1, length + 1));
    }

    /** The type {@code fusedBiasDropoutResidual_} accumulates in: float for the 16-bit types, the type itself otherwise. */
    private static DataType accumulationType(DataType storage) {
        return storage == DataType.HALF || storage == DataType.BFLOAT16 ? DataType.FLOAT : storage;
    }

    // --------------------------------------------------------- fused_bias_dropout_residual: shared

    /**
     * Reference composition built from already-trusted primitive ops (broadcast add, the
     * {@code dropout} op itself, broadcast add), matching {@code fusedBiasDropoutResidual_}'s
     * formula exactly: {@code value = x + b; if (dropout) value = keep ? value * (1/keepProb) : 0;
     * z = value + r}, every step in {@link #accumulationType} and ONE round to the storage type at
     * the end (the helper's {@code Acc}, bit for bit). {@code CustomDropOut} is unscaled (ADR-0126 /
     * {@code helpers/dropout.h}), so the keep-scale is applied here explicitly, same as the native
     * helper does after its own {@code dropoutKeep} draw.
     */
    private static INDArray referenceBiasDropoutResidual(INDArray input, INDArray bias, INDArray residual,
                                                           double dropoutProb, boolean training, long seed,
                                                           DataType storage) {
        DataType acc = accumulationType(storage);
        INDArray sum = input.castTo(acc).addRowVector(bias.castTo(acc));
        boolean dropoutActive = training && dropoutProb > 0.0;
        INDArray postDropout;
        if (dropoutActive) {
            INDArray masked = Nd4j.exec(new CustomDropOut(sum, true, (int) seed, dropoutProb))[0];
            double scale = 1.0 / (1.0 - dropoutProb);
            postDropout = masked.mul(scale);
        } else {
            postDropout = sum;
        }
        return postDropout.add(residual.castTo(acc)).castTo(storage);
    }

    private static Stream<Arguments> biasDropoutResidualCases() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean view : new boolean[]{false, true}) {
                for (DropoutMode mode : DropoutMode.values()) {
                    args.add(Arguments.of(dtype, view, mode));
                }
            }
        }
        return args.stream();
    }

    /**
     * dtype x view x {inference, training seed!=0, training seed==0} matrix for
     * {@code fused_bias_dropout_residual}.
     *
     * <p>The {@code TRAIN_SEED_ZERO} case resets the context generator
     * ({@code Nd4j.getRandom().setSeed(...)}) immediately before each of the reference's
     * {@code dropout} call and the fused op's own call, so both draw from the identical starting
     * node state and therefore make the identical keep/drop decision at every element -- this is
     * the same oracle technique {@code RandomFamilyRawBitParityTest} uses for seed-0
     * context-generator coverage. Whether this op runs in the Vulkan lane is the central
     * registry's coverage verdict for the {@code fused_bias_dropout_residual} row; the seed-0 case
     * additionally depends on the shared {@code RandomGenerationContract} seed-argument plumbing.
     */
    @ParameterizedTest(name = "{0} view={1} mode={2}")
    @MethodSource("biasDropoutResidualCases")
    void fusedBiasDropoutResidualParity(DataType dtype, boolean view, DropoutMode mode) {
        boolean training = mode != DropoutMode.INFERENCE;
        long seed = mode == DropoutMode.TRAIN_SEEDED ? FIXED_SEED : 0L;
        String context = dtype + " view=" + view + " mode=" + mode;

        try (INDArray inputDense = ramp2d(dtype, ROWS, HIDDEN, 1);
             INDArray biasDense = ramp1d(dtype, HIDDEN, 2);
             INDArray residualDense = ramp2d(dtype, ROWS, HIDDEN, 3)) {
            INDArray input = view ? asView2d(inputDense) : inputDense;
            INDArray bias = view ? asView1d(biasDense) : biasDense;
            INDArray residual = view ? asView2d(residualDense) : residualDense;

            if (mode == DropoutMode.TRAIN_SEED_ZERO) Nd4j.getRandom().setSeed(CONTEXT_RESET_SEED);
            INDArray expected = referenceBiasDropoutResidual(input, bias, residual, DROPOUT_PROB, training, seed, dtype);

            if (mode == DropoutMode.TRAIN_SEED_ZERO) Nd4j.getRandom().setSeed(CONTEXT_RESET_SEED);
            INDArray actual = Nd4j.exec(
                    new FusedBiasDropoutResidual(input, bias, residual, null, DROPOUT_PROB, seed, training))[0];

            assertEquals(dtype, actual.dataType(), context + ": dtype");
            KernelCatalogComparison.assertBitExact(context, expected, actual);
        }
    }

    @Test
    void fusedBiasDropoutResidualOutputDtypeDiffersFromInput() {
        String context = "fused_bias_dropout_residual output dtype FLOAT input -> DOUBLE output";
        try (INDArray input = ramp2d(DataType.FLOAT, ROWS, HIDDEN, 1);
             INDArray bias = ramp1d(DataType.FLOAT, HIDDEN, 2);
             INDArray residual = ramp2d(DataType.FLOAT, ROWS, HIDDEN, 3);
             INDArray output = Nd4j.create(DataType.DOUBLE, ROWS, HIDDEN)) {
            // The helper computes in the INPUT type (FLOAT) and the framework widens the dense result into the
            // DOUBLE output, so the oracle is the FLOAT composition widened exactly.
            INDArray expected = referenceBiasDropoutResidual(input, bias, residual, 0.0, false, 0L, DataType.FLOAT);
            Nd4j.exec(new FusedBiasDropoutResidual(input, bias, residual, output, 0.0, 0L, false));
            assertEquals(DataType.DOUBLE, output.dataType(), context + ": dtype");
            KernelCatalogComparison.assertBitExact(context, expected.castTo(DataType.DOUBLE), output);
        }
    }

    @Test
    void fusedBiasDropoutResidualEmptyArray() {
        try (INDArray input = Nd4j.create(DataType.FLOAT, 0, HIDDEN);
             INDArray bias = ramp1d(DataType.FLOAT, HIDDEN, 2);
             INDArray residual = Nd4j.create(DataType.FLOAT, 0, HIDDEN)) {
            INDArray actual = Nd4j.exec(
                    new FusedBiasDropoutResidual(input, bias, residual, null, 0.3, 0L, true))[0];
            assertEquals(0, actual.length(), "empty-array output must stay empty");
        }
    }

    // ------------------------------------------------------------------- fused_rms_norm_swiglu

    /**
     * Reference composition matching {@code fusedRmsNormSwiGLU}'s own decomposition: {@code x*gamma}
     * normalized by {@code rrms}, contracted against {@code wGate}/{@code wUp} independently, each
     * projection rounded to {@code intermediateDtype} (the native helper always rounds to
     * {@code input->dataType()} before the activation) before {@code silu(gate) * up}.
     */
    private static INDArray referenceRmsNormSwiglu(INDArray input, INDArray gamma, INDArray wGate, INDArray wUp,
                                                     double epsilon, DataType intermediateDtype) {
        INDArray x = input.castTo(DataType.DOUBLE);
        INDArray g = gamma.castTo(DataType.DOUBLE);
        INDArray wg = wGate.castTo(DataType.DOUBLE);
        INDArray wu = wUp.castTo(DataType.DOUBLE);
        INDArray meanSq = x.mul(x).mean(true, 1);
        INDArray rrms = Transforms.pow(meanSq.add(epsilon), -0.5);
        INDArray normed = x.mulRowVector(g).mulColumnVector(rrms);
        INDArray gate = normed.mmul(wg).castTo(intermediateDtype).castTo(DataType.DOUBLE);
        INDArray up = normed.mmul(wu).castTo(intermediateDtype).castTo(DataType.DOUBLE);
        INDArray silu = Transforms.sigmoid(gate).mul(gate);
        return silu.mul(up);
    }

    private static Stream<Arguments> rmsNormSwigluCases() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean view : new boolean[]{false, true}) {
                args.add(Arguments.of(dtype, view));
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "{0} view={1}")
    @MethodSource("rmsNormSwigluCases")
    void fusedRmsNormSwigluParity(DataType dtype, boolean view) {
        String context = dtype + " view=" + view;
        try (INDArray inputDense = ramp2d(dtype, ROWS, HIDDEN, 1);
             INDArray gammaDense = ramp1d(dtype, HIDDEN, 2);
             INDArray wGateDense = ramp2d(dtype, HIDDEN, INTERMEDIATE, 3);
             INDArray wUpDense = ramp2d(dtype, HIDDEN, INTERMEDIATE, 4)) {
            INDArray input = view ? asView2d(inputDense) : inputDense;
            INDArray gamma = view ? asView1d(gammaDense) : gammaDense;
            INDArray wGate = view ? asView2d(wGateDense) : wGateDense;
            INDArray wUp = view ? asView2d(wUpDense) : wUpDense;

            INDArray expected = referenceRmsNormSwiglu(input, gamma, wGate, wUp, EPSILON, dtype);
            INDArray actual = Nd4j.exec(new FusedRmsNormSwiGLU(input, gamma, wGate, wUp, null, EPSILON))[0];

            assertEquals(dtype, actual.dataType(), context + ": dtype");
            // Two K-contractions (rmsNormLinear x2) whose order is the BLAS's: the central contraction bound. The
            // native op against a DOUBLE reference evaluates native's own exp: no vendor exp share.
            MatmulContractionBound.assertWithin(context, expected, actual,
                    MatmulContractionBound.fusedRmsNormSwigluBound(input, gamma, wGate, wUp, EPSILON,
                            MatmulContractionBound.unitRoundoff(dtype), 0.0));
        }
    }

    @Test
    void fusedRmsNormSwigluOutputDtypeDiffersFromInput() {
        String context = "fused_rms_norm_swiglu output dtype FLOAT input -> DOUBLE output";
        try (INDArray input = ramp2d(DataType.FLOAT, ROWS, HIDDEN, 1);
             INDArray gamma = ramp1d(DataType.FLOAT, HIDDEN, 2);
             INDArray wGate = ramp2d(DataType.FLOAT, HIDDEN, INTERMEDIATE, 3);
             INDArray wUp = ramp2d(DataType.FLOAT, HIDDEN, INTERMEDIATE, 4);
             INDArray output = Nd4j.create(DataType.DOUBLE, ROWS, INTERMEDIATE)) {
            INDArray expected = referenceRmsNormSwiglu(input, gamma, wGate, wUp, EPSILON, DataType.FLOAT);
            Nd4j.exec(new FusedRmsNormSwiGLU(input, gamma, wGate, wUp, output, EPSILON));
            assertEquals(DataType.DOUBLE, output.dataType(), context + ": dtype");
            // Native's own exp: no vendor exp share.
            MatmulContractionBound.assertWithin(context, expected, output,
                    MatmulContractionBound.fusedRmsNormSwigluBound(input, gamma, wGate, wUp, EPSILON,
                            MatmulContractionBound.unitRoundoff(DataType.FLOAT), 0.0));
        }
    }

    @Test
    void fusedRmsNormSwigluEmptyArray() {
        try (INDArray input = Nd4j.create(DataType.FLOAT, 0, HIDDEN);
             INDArray gamma = ramp1d(DataType.FLOAT, HIDDEN, 2);
             INDArray wGate = ramp2d(DataType.FLOAT, HIDDEN, INTERMEDIATE, 3);
             INDArray wUp = ramp2d(DataType.FLOAT, HIDDEN, INTERMEDIATE, 4)) {
            INDArray actual = Nd4j.exec(new FusedRmsNormSwiGLU(input, gamma, wGate, wUp, null, EPSILON))[0];
            assertEquals(0, actual.length(), "empty-array output must stay empty");
        }
    }
}
