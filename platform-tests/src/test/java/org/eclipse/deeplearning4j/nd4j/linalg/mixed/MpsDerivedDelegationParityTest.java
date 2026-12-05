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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * MPS counterpart of {@link DerivedDelegationHelperParityTest} (ADR-0155 Section 9). This test was written FIRST,
 * before any conversion attempt, per the ADR-0155 Section 9 pattern, so each conversion has a parity bar to clear.
 * The two GEMMs and conv2d are derived delegation rows ({@code platform/mps/mps_blas.mm}, {@code mps_conv.mm},
 * registered through {@code registerDelegationBackendProvider}); none has a hand-written {@code PLATFORM_IMPL}/
 * {@code PLATFORM_CHECK} pair left. The two attention ops have no MPS row (ADR-0184).
 * {@link #mpsEagerDelegationCensusStatesDerivedGemmAndConvRows} and
 * {@link #mpsEagerDelegationCensusListsNoAttentionRows} pin that census state.
 *
 * <p>Findings per family:
 * <ul>
 *     <li><b>matmul -&gt; CONTRACT/1 and CONTRACT_EPILOGUE/1 LINEAR</b>: converted ({@code MpsMatmulPrimitive}).
 *     The original blocker -- {@code matmulGemmProgram} always builds a one-node identity epilogue graph, so a bare
 *     GEMM never projected {@code CONTRACT/1} -- was fixed centrally by {@code reduceGraphIsBareInput}
 *     ({@code RowDispatch.cpp}); the eager {@code eagerContractMapping} / {@code eagerContractEpilogueMappings}
 *     builders (ContractRegion.h) now match real matmul calls.</li>
 *     <li><b>batched_gemm -&gt; CONTRACT_LIST/1</b>: converted ({@code MpsBatchedGemmPrimitive}, ADR-0159 G5). The
 *     operand-list convention used to hit {@code RowDispatch.cpp}'s "operand-list contractions need a central
 *     multi-region projection" decline; {@code projectContractListRegion} now projects it as the CONTRACT
 *     family's list form, served by a {@code contractListMapping} row. The two batched_gemm tests below keep the
 *     above/below-work-floor bar; {@code BatchedGemmDelegationParityTest} covers transposes, per-pair alpha/beta and
 *     the alpha == 0 decline across oneDNN, Accelerate and MPS.</li>
 *     <li><b>conv2d -&gt; CONVOLUTION/1</b>: converted ({@code MpsConvolutionPrimitive}, {@code mps_conv.mm}'s
 *     {@code mpsConvolutionRows}, registered on {@code mps.conv} alongside {@code mps.matmul}). The removed
 *     {@code PLATFORM_IMPL}/{@code PLATFORM_CHECK} pair's geometry admission is carried over verbatim into
 *     {@code capability()}/{@code run()}. The all-finite operand scan that paired with it
 *     ({@code vendordomain::vendorOperandsAllFinite}) is removed with the vendor domain scans.
 *     {@code windowRegionMapping}'s
 *     own {@code data_layout} attribute is a plain pass-through (RowDispatch.cpp's {@code windowRegionMapping},
 *     not a fixed constraint), so the per-call {@code region.channelsFirst} this primitive reads is the real call's
 *     layout, exactly as {@code AccelerateConvolutionPrimitive}'s own bridge reads it for BNNS.</li>
 *     <li><b>dot_product_attention / multi_head_dot_product_attention</b>: no MPS row. An MPSGraph attention is
 *     several graph nodes (the projection matmuls, QK^T matmul, scale multiply, softmax, PV matmul and the
 *     output-projection matmul) composed for one op, and a delegation row is one vendor op (ADR-0184). Both ops
 *     run natively on MPS, masked or not ({@link #dotProductAttentionHasNoMpsRow},
 *     {@link #dotProductAttentionMaskedCallNeverUsesMpsHelper},
 *     {@link #multiHeadDotProductAttentionHasNoMpsRow}), and the census lists neither.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class MpsDerivedDelegationParityTest {

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static boolean mpsCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_MPS");
    }

    /** Shape, dtype and every element's canonical bits of {@code actual} equal {@code expected}'s. */
    private static void assertBitExact(String what, INDArray expected, INDArray actual) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    /** {@code |arr|} as DOUBLE, which holds every storage type exactly: an operand of a contraction's magnitude. */
    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * ADR-0141's contraction bound for a vendor GEMM or convolution result: {@code actual} agrees with the native
     * {@code expected} within {@code 2 gamma_K M + 4u M}, where {@code k} bounds the products one element accumulates
     * and {@code magnitude} is {@code M = sum|x||w|}, the same native op run over the absolute operands in DOUBLE.
     * Shape and dtype must match exactly.
     */
    private static void assertWithinContraction(String what, long k, INDArray magnitude, INDArray expected,
                                                INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, k, MatmulContractionBound.unitRoundoff(expected.dataType())));
    }

    /** Runs {@code body} with native op timing and returns whether an MPS-engine helper executed for {@code op}. */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.MPS, body);
    }

    private static INDArray matmul(boolean helpers, INDArray a, INDArray b) {
        return withHelpers(helpers, () ->
                Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b).addIntegerArguments(0, 0, 0, 1).build())[0]);
    }

    /**
     * mps_blas.mm's own CHECK requires a product at least {@code kMpsMinGemmWork} (1&lt;&lt;30) multiply-adds
     * before it ever engages (memory-bound GEMMs cannot beat native once the host copy-in/copy-out and the
     * synchronous Metal wait are counted). 1100^3 ~= 1.331e9 safely clears that floor.
     */
    @Test
    void matmulAboveWorkFloorHelperOnOffParity() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final int m = 1100, k = 1100, n = 1100;
        INDArray a = Nd4j.rand(DataType.FLOAT, m, k);
        INDArray b = Nd4j.rand(DataType.FLOAT, k, n);
        INDArray nativeOut = matmul(false, a, b);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("matmul", () -> helperOut[0] = matmul(true, a, b));
        assertTrue(ran, "matmul above kMpsMinGemmWork should engage the MPS helper");
        assertWithinContraction("MPS matmul must match native above the work floor", k,
                matmul(false, absoluteDouble(a), absoluteDouble(b)), nativeOut, helperOut[0]);
    }

    /** Below {@code kMpsMinGemmWork} the hand-written CHECK declines, and native must still be exact. */
    @Test
    void matmulBelowWorkFloorNeverUsesHelper() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        INDArray a = Nd4j.rand(DataType.FLOAT, 4, 4);
        INDArray b = Nd4j.rand(DataType.FLOAT, 4, 4);
        INDArray nativeOut = matmul(false, a, b);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("matmul", () -> helperOut[0] = matmul(true, a, b));
        assertFalse(ran, "a 4x4x4 matmul is far below kMpsMinGemmWork and must stay native");
        assertBitExact("below-floor matmul", nativeOut, helperOut[0]);
    }

    private static INDArray[] batchedGemm(boolean helpers, INDArray alpha, INDArray beta, INDArray a0, INDArray a1,
                                          INDArray b0, INDArray b1) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("batched_gemm")
                .addInputs(alpha, beta, a0, a1, b0, b1)
                .addIntegerArguments(0, 0)
                .build()));
    }

    /**
     * mps_blas.mm's MpsBatchedGemmPrimitive::capability additionally requires every operand packed F-order ({@code isPackedLegacyShape}
     * + {@code ordering() == 'f'}), which {@code dup('f')} guarantees here. Sized to clear {@code kMpsMinGemmWork}
     * across the whole batch (2 * 1100^3 pairs).
     */
    @Test
    void batchedGemmAboveWorkFloorHelperOnOffParity() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final int m = 1100, k = 1100, n = 1100;
        INDArray a0 = Nd4j.rand(DataType.FLOAT, m, k).dup('f');
        INDArray a1 = Nd4j.rand(DataType.FLOAT, m, k).dup('f');
        INDArray b0 = Nd4j.rand(DataType.FLOAT, k, n).dup('f');
        INDArray b1 = Nd4j.rand(DataType.FLOAT, k, n).dup('f');
        INDArray alpha = Nd4j.scalar(DataType.FLOAT, 1.0f);
        INDArray beta = Nd4j.scalar(DataType.FLOAT, 0.0f);
        INDArray[] nativeOut = batchedGemm(false, alpha, beta, a0, a1, b0, b1);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan("batched_gemm", () -> helperOut[0] = batchedGemm(true, alpha, beta, a0, a1, b0, b1));
        assertTrue(ran, "batched_gemm above kMpsMinGemmWork should engage the MPS helper");
        INDArray[] left = {a0, a1};
        INDArray[] right = {b0, b1};
        for (int i = 0; i < 2; i++) {
            assertWithinContraction("MPS batched_gemm pair " + i + " must match native above the work floor", k,
                    matmul(false, absoluteDouble(left[i]), absoluteDouble(right[i])), nativeOut[i], helperOut[0][i]);
        }
    }

    @Test
    void batchedGemmBelowWorkFloorNeverUsesHelper() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        INDArray a0 = Nd4j.rand(DataType.FLOAT, 4, 4).dup('f');
        INDArray a1 = Nd4j.rand(DataType.FLOAT, 4, 4).dup('f');
        INDArray b0 = Nd4j.rand(DataType.FLOAT, 4, 4).dup('f');
        INDArray b1 = Nd4j.rand(DataType.FLOAT, 4, 4).dup('f');
        INDArray alpha = Nd4j.scalar(DataType.FLOAT, 1.0f);
        INDArray beta = Nd4j.scalar(DataType.FLOAT, 0.0f);
        INDArray[] nativeOut = batchedGemm(false, alpha, beta, a0, a1, b0, b1);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan("batched_gemm", () -> helperOut[0] = batchedGemm(true, alpha, beta, a0, a1, b0, b1));
        assertFalse(ran, "a 4x4x4 batched_gemm is far below kMpsMinGemmWork and must stay native");
        for (int i = 0; i < 2; i++) {
            assertBitExact("below-floor batched_gemm pair " + i, nativeOut[i], helperOut[0][i]);
        }
    }

    private static INDArray conv2d(boolean helpers, INDArray input, INDArray weights, int kh, int kw, int oh,
                                   int ow, long batch, long outChannels) {
        return withHelpers(helpers, () -> {
            INDArray output = Nd4j.createUninitialized(input.dataType(), new long[]{batch, outChannels, oh, ow}, 'c');
            DynamicCustomOp op = DynamicCustomOp.builder("conv2d")
                    .addInputs(input, weights)
                    .addOutputs(output)
                    .addIntegerArguments(kh, kw, 1, 1, 0, 0, 1, 1, 0, 0, 1)
                    .build();
            Nd4j.getExecutioner().exec(op);
            return output;
        });
    }

    /**
     * mps_conv.mm's CHECK requires {@code bS*oH*oW*oC*kH*kW*iC >= kMpsMinConvWork} (1&lt;&lt;30). bS=4, iC=oC=128,
     * iH=iW=48, k=3x3, stride 1, no padding -> oH=oW=46, work ~= 1.25e9, clearing the floor. Weight format 1
     * (OIHW): {@code [oC, iC, kH, kW]}, isNCHW=1, matching {@code ConvolutionTestsC}'s own convention.
     */
    @Test
    void conv2dAboveWorkFloorHelperOnOffParity() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 4, inChannels = 128, outChannels = 128, inH = 48, inW = 48, k = 3;
        final long outH = inH - k + 1, outW = inW - k + 1;
        INDArray input = Nd4j.rand(DataType.FLOAT, batch, inChannels, inH, inW);
        INDArray weights = Nd4j.rand(DataType.FLOAT, outChannels, inChannels, k, k);
        INDArray nativeOut = conv2d(false, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d",
                () -> helperOut[0] = conv2d(true, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels));
        assertTrue(ran, "conv2d above kMpsMinConvWork should engage the MPS helper");
        assertWithinContraction("MPS conv2d must match native above the work floor (finite operands only)",
                inChannels * k * k,
                conv2d(false, absoluteDouble(input), absoluteDouble(weights), (int) k, (int) k, (int) outH, (int) outW,
                        batch, outChannels),
                nativeOut, helperOut[0]);
    }

    @Test
    void conv2dBelowWorkFloorNeverUsesHelper() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 1, inChannels = 1, outChannels = 1, inH = 6, inW = 6, k = 3;
        final long outH = inH - k + 1, outW = inW - k + 1;
        INDArray input = Nd4j.rand(DataType.FLOAT, batch, inChannels, inH, inW);
        INDArray weights = Nd4j.rand(DataType.FLOAT, outChannels, inChannels, k, k);
        INDArray nativeOut = conv2d(false, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d",
                () -> helperOut[0] = conv2d(true, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels));
        assertFalse(ran, "a tiny conv2d is far below kMpsMinConvWork and must stay native");
        assertBitExact("below-floor conv2d", nativeOut, helperOut[0]);
    }

    /**
     * MPSGraph does not document its convolution algorithm, and a Winograd or FFT-class transform mixes neighbouring
     * inputs (0 * NaN leaks NaN into outputs whose window excludes the element; Inf - Inf turns an Inf into NaN).
     * A call above the work floor that holds a NaN in the input, or an infinity in the weights, runs on the MPS helper
     * and keeps the vendor's result (user ruling 2026-11-28). It is held to the declared vendor edge fact
     * ({@code mps_conv.mm}, ADR-0159 G12): every output native computes non-finite is non-finite on the vendor, every
     * output finite on both sides is within the contraction bound, and an output native computes finite may be
     * non-finite on the vendor only in such a call (its spread). The spread and the NaN/Inf class changes are counted
     * and printed ({@code MPS_CONV_NONFINITE_EDGE}): the measurement the declared fact is narrowed from.
     */
    @Test
    void conv2dNonFiniteOperandRunsOnTheVendorUnderItsDeclaredEdge() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 4, inChannels = 128, outChannels = 128, inH = 48, inW = 48, k = 3;
        final long outH = inH - k + 1, outW = inW - k + 1;
        for (boolean poisonInput : new boolean[]{true, false}) {
            INDArray input = Nd4j.rand(DataType.FLOAT, batch, inChannels, inH, inW);
            INDArray weights = Nd4j.rand(DataType.FLOAT, outChannels, inChannels, k, k);
            if (poisonInput) input.putScalar(new long[]{0, 0, 0, 0}, Float.NaN);
            else weights.putScalar(new long[]{0, 0, 0, 0}, Float.POSITIVE_INFINITY);
            String what = poisonInput ? "NaN in the input" : "+inf in the weights";
            INDArray nativeOut = conv2d(false, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels);
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("conv2d", () -> helperOut[0] =
                    conv2d(true, input, weights, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels));
            assertTrue(ran, "conv2d with " + what + " must run on the MPS helper");
            assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "conv2d with " + what + ": shape");
            assertEquals(nativeOut.dataType(), helperOut[0].dataType(), "conv2d with " + what + ": dtype");
            INDArray magnitude = conv2d(false, absoluteDouble(input), absoluteDouble(weights), (int) k, (int) k,
                    (int) outH, (int) outW, batch, outChannels);
            double[] bound = MatmulContractionBound.boundFromMagnitude(magnitude, inChannels * k * k,
                    MatmulContractionBound.unitRoundoff(nativeOut.dataType())).dup().data().asDouble();
            double[] expected = nativeOut.dup().data().asDouble();
            double[] actual = helperOut[0].dup().data().asDouble();
            long nativeNonFinite = 0, spread = 0, classChanged = 0, outsideBound = 0;
            String firstViolation = null;
            for (int i = 0; i < expected.length; i++) {
                final boolean nativeFinite = Double.isFinite(expected[i]);
                final boolean vendorFinite = Double.isFinite(actual[i]);
                if (!nativeFinite) {
                    nativeNonFinite++;
                    if (vendorFinite && firstViolation == null) {
                        firstViolation = "element " + i + ": native " + expected[i] + ", vendor finite " + actual[i];
                    }
                    if (!vendorFinite && Double.isNaN(expected[i]) != Double.isNaN(actual[i])) classChanged++;
                } else if (!vendorFinite) {
                    spread++;
                } else if (!(Math.abs(expected[i] - actual[i]) <= bound[i])) {
                    outsideBound++;
                    if (firstViolation == null) {
                        firstViolation = "element " + i + ": native " + expected[i] + ", vendor " + actual[i]
                                + " beyond the contraction bound " + bound[i];
                    }
                }
            }
            System.out.println("MPS_CONV_NONFINITE_EDGE operand=" + (poisonInput ? "input-nan" : "weights-inf")
                    + " elements=" + expected.length + " nativeNonFinite=" + nativeNonFinite + " spread=" + spread
                    + " classChanged=" + classChanged + " outsideBound=" + outsideBound);
            if (firstViolation != null) {
                fail("conv2d with " + what + " breaks the declared MPS non-finite edge (mps_conv.mm): "
                        + firstViolation);
            }
        }
    }

    /**
     * The MPS census state (ADR-0155 Section 6a's {@code derivedDelegationCensus()}, surfaced through
     * {@code kernelSpecCatalogReport}'s {@code COVERAGE_DELEGATION_EAGER <device> <engine> <row>
     * DERIVED|HAND_WRITTEN} lines, exactly as {@link DerivedDelegationHelperParityTest
     * #eagerDelegationCensusStatesDerivedAndHandWrittenRows} reads it for oneDNN). mps_blas.mm registers
     * {@code mps.matmul} AND (via {@code mpsConvolutionRows()}) {@code mps.conv} rows through
     * {@code registerDelegationBackendProvider} on {@code samediff::Engine::ENGINE_MPS} (value 10,
     * {@code execution/Engine.h}): matmul (CONTRACT/1), batched_gemm (CONTRACT_LIST/1) and conv2d
     * (CONVOLUTION/1) must all be DERIVED, and none may be HAND_WRITTEN. dot_product_attention and
     * multi_head_dot_product_attention have no MPS row; {@link #mpsEagerDelegationCensusListsNoAttentionRows}
     * pins their absence.
     */
    @Test
    void mpsEagerDelegationCensusStatesDerivedGemmAndConvRows() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        boolean matmulDerived = false, batchedGemmDerived = false, conv2dDerived = false;
        while (census.find()) {
            if (!"10".equals(census.group(2))) continue;
            String row = census.group(3);
            boolean derived = "DERIVED".equals(census.group(4));
            assertFalse(!derived && ("matmul".equals(row) || "batched_gemm".equals(row) || "conv2d".equals(row)),
                    "MPS " + row + " is shadowed by a hand-written helper: " + census.group(0));
            if (derived && "matmul".equals(row)) matmulDerived = true;
            if (derived && "batched_gemm".equals(row)) batchedGemmDerived = true;
            if (derived && "conv2d".equals(row)) conv2dDerived = true;
        }
        assertTrue(matmulDerived, "MPS matmul has no DERIVED census entry (mps.matmul CONTRACT/1 row)");
        assertTrue(batchedGemmDerived, "MPS batched_gemm has no DERIVED census entry (mps.matmul CONTRACT_LIST/1 row)");
        assertTrue(conv2dDerived, "MPS conv2d has no DERIVED census entry (mps.conv CONVOLUTION/1 row)");
    }

    /**
     * dot_product_attention and multi_head_dot_product_attention have no MPS row (an MPSGraph attention is several
     * graph nodes composed for one op, ADR-0184), and no hand-written MPS helper serves them either: the engine-10
     * census lists neither, DERIVED or HAND_WRITTEN.
     */
    @Test
    void mpsEagerDelegationCensusListsNoAttentionRows() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            if (!"10".equals(census.group(2))) continue;
            String row = census.group(3);
            assertFalse("dot_product_attention".equals(row) || "multi_head_dot_product_attention".equals(row),
                    "MPS lists an attention row: " + census.group(0));
        }
    }

    private static INDArray conv2dBias(boolean helpers, INDArray input, INDArray weights, INDArray bias, int kh,
                                       int kw, int oh, int ow, long batch, long outChannels) {
        return withHelpers(helpers, () -> {
            INDArray output = Nd4j.createUninitialized(input.dataType(), new long[]{batch, outChannels, oh, ow}, 'c');
            DynamicCustomOp op = DynamicCustomOp.builder("conv2d")
                    .addInputs(input, weights, bias)
                    .addOutputs(output)
                    .addIntegerArguments(kh, kw, 1, 1, 0, 0, 1, 1, 0, 0, 1)
                    .build();
            Nd4j.getExecutioner().exec(op);
            return output;
        });
    }

    /**
     * The 3-input/4-input Conv2D/Conv2DBias split registered in {@code mpsConvolutionRows()}
     * (mps_conv.mm): the bias operand is read through {@code region.roles[2]}, the SAME convention
     * AccelerateConvolutionPrimitive and cuDNN's own CONVOLUTION/1 primitive use for their bias role.
     */
    @Test
    void conv2dWithBiasAboveWorkFloorHelperOnOffParity() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 4, inChannels = 128, outChannels = 128, inH = 48, inW = 48, k = 3;
        final long outH = inH - k + 1, outW = inW - k + 1;
        INDArray input = Nd4j.rand(DataType.FLOAT, batch, inChannels, inH, inW);
        INDArray weights = Nd4j.rand(DataType.FLOAT, outChannels, inChannels, k, k);
        INDArray bias = Nd4j.rand(DataType.FLOAT, outChannels);
        INDArray nativeOut = conv2dBias(false, input, weights, bias, (int) k, (int) k, (int) outH, (int) outW, batch,
                outChannels);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] =
                conv2dBias(true, input, weights, bias, (int) k, (int) k, (int) outH, (int) outW, batch, outChannels));
        assertTrue(ran, "conv2d with bias above kMpsMinConvWork should engage the MPS helper");
        // The bias add is one more rounded term per element: the magnitude run carries |bias| in it.
        assertWithinContraction("MPS conv2d with bias must match native above the work floor",
                inChannels * k * k + 1,
                conv2dBias(false, absoluteDouble(input), absoluteDouble(weights), absoluteDouble(bias), (int) k, (int) k,
                        (int) outH, (int) outW, batch, outChannels),
                nativeOut, helperOut[0]);
    }

    private static INDArray dotProductAttention(boolean helpers, INDArray q, INDArray k, INDArray v, INDArray mask) {
        return withHelpers(helpers, () -> Nd4j.exec(new DotProductAttention(q, k, v, mask, true, false))[0]);
    }

    private static INDArray multiHeadDotProductAttention(boolean helpers, INDArray q, INDArray k, INDArray v,
                                                          INDArray wq, INDArray wk, INDArray wv, INDArray wo) {
        return withHelpers(helpers, () ->
                Nd4j.exec(new MultiHeadDotProductAttention(q, k, v, wq, wk, wv, wo, null, true))[0]);
    }

    /**
     * dot_product_attention's own optional trailing mask input is read raw as a 0/1 "keep" mask and converted to an
     * additive {@code (1 - mask) * 3.4028235e38} penalty by generic/nn/dot_product_attention.cpp:103-105. MPS has
     * no attention row at all, so a masked call runs native, whatever its size. helpers on vs off must agree (both
     * paths are native here), which is the native-vs-native invariant this masked call can still check without a
     * macOS device.
     */
    @Test
    void dotProductAttentionMaskedCallNeverUsesMpsHelper() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 4, headDim = 128, seq = 1030;
        INDArray q = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray mask = Nd4j.ones(DataType.FLOAT, batch, seq);
        mask.putScalar(new long[]{0, 0}, 0.0);  // exclude key 0 for batch 0
        INDArray nativeOut = dotProductAttention(false, q, k, v, mask);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("dot_product_attention", () -> helperOut[0] = dotProductAttention(true, q, k, v, mask));
        assertFalse(ran, "a masked dot_product_attention call must run native: MPS has no attention row");
        assertBitExact("a masked call runs native with helpers on or off, so both must agree exactly", nativeOut,
                helperOut[0]);
    }

    /**
     * An unmasked dot_product_attention of a size an MPSGraph attention would once have amortized (batch=4,
     * headDim=128, seq=1030, about 1.09e9 multiply-adds) still has no MPS row: no MPS helper runs it, and the
     * helpers-on result is the native result bit for bit.
     */
    @Test
    void dotProductAttentionHasNoMpsRow() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 4, headDim = 128, seq = 1030;
        INDArray q = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, headDim, seq);
        INDArray nativeOut = dotProductAttention(false, q, k, v, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("dot_product_attention", () -> helperOut[0] = dotProductAttention(true, q, k, v, null));
        assertFalse(ran, "dot_product_attention must run native: MPS has no attention row");
        assertBitExact("dot_product_attention with helpers on is the native result", nativeOut, helperOut[0]);
    }

    /**
     * multi_head_dot_product_attention's projected call (Q/K/V through Wq/Wk/Wv, SDPA, then Wo) is several
     * MPSGraph nodes for one op, so MPS has no row for it: no MPS helper runs it and the helpers-on result is
     * the native result bit for bit. Shapes follow that op's own shape function: queries/keys/values are
     * {@code [batch, inputDim, seq]}; Wq/Wk/Wv are {@code [numHeads, projectedSize, inputDim]}; Wo is
     * {@code [numHeads * projectedSize, outSize]}. batch=2, numHeads=8, projectedSize=64, seq=1024.
     */
    @Test
    void multiHeadDotProductAttentionHasNoMpsRow() {
        assumeTrue(mpsCompiledIn(), "MPS is not compiled in on this host");
        final long batch = 2, numHeads = 8, projectedSize = 64, inputDim = 512, outSize = 512, seq = 1024;
        INDArray q = Nd4j.rand(DataType.FLOAT, batch, inputDim, seq);
        INDArray k = Nd4j.rand(DataType.FLOAT, batch, inputDim, seq);
        INDArray v = Nd4j.rand(DataType.FLOAT, batch, inputDim, seq);
        INDArray wq = Nd4j.rand(DataType.FLOAT, numHeads, projectedSize, inputDim);
        INDArray wk = Nd4j.rand(DataType.FLOAT, numHeads, projectedSize, inputDim);
        INDArray wv = Nd4j.rand(DataType.FLOAT, numHeads, projectedSize, inputDim);
        INDArray wo = Nd4j.rand(DataType.FLOAT, numHeads * projectedSize, outSize);
        INDArray nativeOut = multiHeadDotProductAttention(false, q, k, v, wq, wk, wv, wo);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("multi_head_dot_product_attention",
                () -> helperOut[0] = multiHeadDotProductAttention(true, q, k, v, wq, wk, wv, wo));
        assertFalse(ran, "multi_head_dot_product_attention must run native: MPS has no attention row");
        assertBitExact("multi_head_dot_product_attention with helpers on is the native result", nativeOut,
                helperOut[0]);
    }
}
