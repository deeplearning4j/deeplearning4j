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

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Eig;
import org.nd4j.linalg.api.ops.custom.FusedBatchNorm;
import org.nd4j.linalg.api.ops.impl.audio.AWeighting;
import org.nd4j.linalg.api.ops.impl.audio.AudioNormalize;
import org.nd4j.linalg.api.ops.impl.audio.AudioResample;
import org.nd4j.linalg.api.ops.impl.audio.ChromaFeatures;
import org.nd4j.linalg.api.ops.impl.audio.GriffinLim;
import org.nd4j.linalg.api.ops.impl.audio.MFCC;
import org.nd4j.linalg.api.ops.impl.audio.MelFilterbank;
import org.nd4j.linalg.api.ops.impl.audio.MelSpectrogram;
import org.nd4j.linalg.api.ops.impl.audio.PitchDetection;
import org.nd4j.linalg.api.ops.impl.audio.PreEmphasis;
import org.nd4j.linalg.api.ops.impl.audio.SpectralCentroid;
import org.nd4j.linalg.api.ops.impl.audio.SpectralRolloff;
import org.nd4j.linalg.api.ops.impl.audio.WhisperMelSpectrogramOp;
import org.nd4j.linalg.api.ops.impl.audio.ZeroCrossingRate;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.api.ops.impl.image.AffineGrid;
import org.nd4j.linalg.api.ops.impl.image.ExtractImagePatches;
import org.nd4j.linalg.api.ops.impl.image.GridSample;
import org.nd4j.linalg.api.ops.impl.image.ResizeArea;
import org.nd4j.linalg.api.ops.impl.image.ResizeBilinear;
import org.nd4j.linalg.api.ops.impl.image.ResizeNearestNeighbor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2Im;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2ImBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.reduce.SufficientStatistics;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOutInverted;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarRemainder;
import org.nd4j.linalg.api.ops.impl.signal.BlackmanWindow;
import org.nd4j.linalg.api.ops.impl.signal.HammingWindow;
import org.nd4j.linalg.api.ops.impl.signal.HannWindow;
import org.nd4j.linalg.api.ops.impl.signal.STFT;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmSemiring;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvSemiring;
import org.nd4j.linalg.api.ops.impl.sparse.Semiring;
import org.nd4j.linalg.api.ops.impl.transforms.Cholesky;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogMatrixDeterminant;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiag;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Svd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta;
import org.nd4j.linalg.api.ops.impl.transforms.floating.SqrtM;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.RelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.Set;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.PowPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * First-order gradient checks for forward ops with a previously-unimplemented {@code doDiff}.
 * For each DIFFERENTIABLE op, builds {@code loss = sum(op outputs * fixed weights)} and verifies
 * the analytic {@code doDiff} against GradCheckUtil's numerical derivative. For each op that is
 * genuinely NON-DIFFERENTIABLE (or differentiable only in a restricted configuration), asserts
 * that {@code doDiff} still fails with its precise, reason-bearing message. Each case is
 * independently runnable via its own {@code @MethodSource} row.
 */
public class FirstOrderGradientTestForwardOps extends BaseNd4jTestWithBackends {

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    // ------------------------------------------------------------------ differentiable ops

    @ParameterizedTest(name = "{1}")
    @MethodSource("gradientOps")
    public void testGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder, String[] skipVariables,
                             double customEps) {
        SameDiff sd = builder.get();
        if (customEps > 0.0) {
            var skip = skipVariables == null || skipVariables.length == 0
                    ? null : new HashSet<>(Arrays.asList(skipVariables));
            assertTrue(GradCheckUtil.checkGradients(sd, null, customEps, 1e-2, 1e-4,
                    GradCheckUtil.DEFAULT_PRINT, GradCheckUtil.DEFAULT_EXIT_FIRST_FAILURE,
                    false, GradCheckUtil.DEFAULT_DEBUG_MODE, skip, null),
                    "Gradient check failed for " + opName);
        } else {
            assertTrue(GradCheckUtil.checkGradients(sd, null, skipVariables), "Gradient check failed for " + opName);
        }
    }

    private static Stream<Arguments> gradientOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder, c.skipVariables, c.customEps)));
    }

    /**
     * ModelOptNvfp4Linear's blockScale is hard-contracted to FLOAT8 (calculateOutputDataTypes's
     * Preconditions; DataType.FLOAT8.isFPType() == true, so it is not auto-excluded the way the UBYTE
     * weight bytes are). GradCheckUtil's numeric loop perturbs every checked variable in place at its
     * OWN storage dtype (GradCheckUtil.java:304/319 {@code a.putScalar(idx, orig +- eps)}), so the
     * DEFAULT_EPS=1e-5 used by the standard {@link #gradientOps()} table would round away to the
     * identical FLOAT8 bit pattern for both the +eps and -eps probe of blockScale (FLOAT8's ULP near
     * 1.0 is 0.125, far larger than 1e-5), producing a spurious numericalGrad of exactly 0 -- not a
     * bug, just finite-difference aliasing against a coarse storage dtype. ModelOptNvfp4Linear.doDiff's
     * own Javadoc establishes {@code dequantW = interleaved * blockScaleExpanded * globalScale} as an
     * ordinary product of three continuous factors with no rounding against the output, so the forward
     * function is exactly LINEAR in each of x/blockScale/globalScale individually (holding the others
     * fixed) -- a central difference is mathematically EXACT for any step size here, not just small
     * ones. blockScale is seeded with 1.0/1.5 and eps=0.25 so every +-eps probe (0.75/1.25/1.75) lands
     * on an EXACTLY-representable E4M3 value (all are dyadic fractions expressible in 3 mantissa bits),
     * so the value actually stored equals the nominal orig+-eps with zero additional rounding error,
     * keeping the standard {@code (scorePlus-scoreMinus)/(2*eps)} formula exact rather than merely
     * approximate.
     */
    @Test
    public void testModelOptNvfp4LinearGradient() {
        SameDiff sd = SameDiff.create();
        int nOut = 2;
        int k = 16;
        int numBlocks = 1;
        double[] magnitude = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        double[] magPool = {0.5, 1.0, 1.5, 2.0};
        double[] wRow0 = new double[k];
        double[] wRow1 = new double[k];
        for (int i = 0; i < k; i++) {
            wRow0[i] = (i % 2 == 0 ? 1 : -1) * magPool[i % magPool.length];
            wRow1[i] = (i % 2 == 0 ? -1 : 1) * magPool[(i + 1) % magPool.length];
        }
        double[] packedBytes = new double[nOut * (k / 2)];
        packE2m1Row(wRow0, magnitude, packedBytes, 0);
        packE2m1Row(wRow1, magnitude, packedBytes, k / 2);

        SDVariable x = sd.var("x", signal(2, k));
        SDVariable w = sd.var("w", Nd4j.createFromArray(packedBytes).castTo(DataType.UBYTE).reshape(nOut, k / 2));
        SDVariable blockScale = sd.var("blockScale",
                Nd4j.create(new double[]{1.0, 1.5}).castTo(DataType.FLOAT8).reshape(nOut, numBlocks));
        SDVariable globalScale = sd.var("globalScale", Nd4j.scalar(1.0).castTo(DataType.FLOAT));
        SDVariable out = new ModelOptNvfp4Linear(sd, x, w, blockScale, globalScale, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();

        // java.util.Set is not imported by its simple name: it collides with the existing
        // single-type import of org.nd4j.linalg.api.ops.impl.transforms.pairwise.Set (used by
        // buildSet() below), so `var` is used here instead of a java.util.Set<String> declaration.
        var skip = new HashSet<>(Collections.singletonList("w"));
        boolean ok = GradCheckUtil.checkGradients(sd, null, 0.25, GradCheckUtil.DEFAULT_MAX_REL_ERROR,
                GradCheckUtil.DEFAULT_MIN_ABS_ERROR, GradCheckUtil.DEFAULT_PRINT, GradCheckUtil.DEFAULT_EXIT_FIRST_FAILURE,
                false, GradCheckUtil.DEFAULT_DEBUG_MODE, skip, null);
        assertTrue(ok, "Gradient check failed for ModelOptNvfp4Linear");
    }

    /** Packs {@code vals.length} E2M1-representable values into {@code vals.length/2} UBYTE-range
     * (0-255) doubles written into {@code packedBytes[byteOffset..]}, two nibbles (low=even index,
     * high=odd index) per byte -- the exact inverse of ModelOptNvfp4Linear.doDiff's lowTable/highTable
     * decode (magnitude[code & 7], negated when code >= 8). */
    private static void packE2m1Row(double[] vals, double[] magnitude, double[] packedBytes, int byteOffset) {
        for (int i = 0; i < vals.length; i += 2) {
            int lowCode = e2m1Code(vals[i], magnitude);
            int highCode = e2m1Code(vals[i + 1], magnitude);
            packedBytes[byteOffset + i / 2] = lowCode | (highCode << 4);
        }
    }

    private static int e2m1Code(double v, double[] magnitude) {
        double mag = Math.abs(v);
        for (int m = 0; m < magnitude.length; m++) {
            if (Math.abs(magnitude[m] - mag) < 1e-9) {
                return (v < 0 ? 8 : 0) | m;
            }
        }
        throw new IllegalArgumentException("Value " + v + " is not E2M1-representable");
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;
        final String[] skipVariables;
        final double customEps;

        OpCase(String name, Supplier<SameDiff> builder) {
            this(name, builder, new String[0], 0.0);
        }

        OpCase(String name, Supplier<SameDiff> builder, String[] skipVariables) {
            this(name, builder, skipVariables, 0.0);
        }

        OpCase(String name, Supplier<SameDiff> builder, String[] skipVariables, double customEps) {
            this.name = name;
            this.builder = builder;
            this.skipVariables = skipVariables;
            this.customEps = customEps;
        }
    }

    /** Deterministic, nonzero, non-uniform weights for forming a scalar loss from a multi-element output. */
    private static INDArray weights(long... shape) {
        long n = 1;
        for (long s : shape) {
            n *= s;
        }
        double[] data = new double[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = 0.2 + 0.07 * ((i % 7) - 3);
        }
        return Nd4j.create(data).reshape(shape);
    }

    /**
     * {@link #weights(long...)} in the shape of an op output. SameDiff records a shape only for placeholders,
     * variables and constants ({@link SDVariable#getShape()} is null for an op output), so the output is
     * evaluated once to learn it.
     */
    private static INDArray weightsLike(SDVariable opOutput) {
        return weights(opOutput.eval().shape());
    }

    /** Deterministic, nonzero, non-uniform (signed) sample values for a generic FP input. */
    private static INDArray signal(long... shape) {
        long n = 1;
        for (long s : shape) {
            n *= s;
        }
        double[] data = new double[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = 0.3 + 0.11 * ((i % 5) - 2);
        }
        return Nd4j.create(data).reshape(shape);
    }

    /** Deterministic, strictly positive sample values (for magnitude-spectrogram-shaped inputs). */
    private static INDArray positiveSignal(long... shape) {
        long n = 1;
        for (long s : shape) {
            n *= s;
        }
        double[] data = new double[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = 0.5 + 0.1 * (i % 5);
        }
        return Nd4j.create(data).reshape(shape);
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();

        cases.add(new OpCase("AffineGrid", FirstOrderGradientTestForwardOps::buildAffineGrid));
        cases.add(new OpCase("BroadcastTo", FirstOrderGradientTestForwardOps::buildBroadcastTo));
        // GridSample: every (mode x paddingMode x alignCorners) combination the native op supports,
        // each with a genuine ARRAY-typed input AND grid (sd.identity() of a leaf, so the carefully
        // chosen out-of-range/near-edge grid values survive -- tanh would clamp them into (-1,1) and
        // defeat the point of testing padding modes at all). Supersedes the old single BILINEAR/ZEROS
        // fixture, which this sweep already contains as one of its 18 cases.
        for (GridSample.Mode gsMode : GridSample.Mode.values()) {
            for (GridSample.PaddingMode gsPad : GridSample.PaddingMode.values()) {
                for (boolean gsAlign : new boolean[]{false, true}) {
                    String gsName = "GridSample_" + gsMode + "_" + gsPad + "_align" + gsAlign;
                    cases.add(new OpCase(gsName,
                            () -> buildGridSampleCombo(gsMode, gsPad, gsAlign, DataType.DOUBLE)));
                }
            }
        }
        // Item 3: dtype consistency -- every coordinate/weight in doDiff must be built in the grid's
        // own dtype, not a hardcoded DOUBLE. BICUBIC+REFLECTION+alignCorners=true exercises the most
        // code (Keys cubic weight+derivative AND the reflection resolve), so a dtype bug anywhere in
        // either path fails this FLOAT case even if the DOUBLE cases above all pass.
        cases.add(new OpCase("GridSample_BICUBIC_REFLECTION_alignTrue_FLOAT",
                () -> buildGridSampleCombo(GridSample.Mode.BICUBIC, GridSample.PaddingMode.REFLECTION, true,
                        DataType.FLOAT), new String[0], 1e-3));
        cases.add(new OpCase("ResizeArea", FirstOrderGradientTestForwardOps::buildResizeArea));
        cases.add(new OpCase("ResizeBilinear", FirstOrderGradientTestForwardOps::buildResizeBilinear));
        cases.add(new OpCase("ResizeNearestNeighbor", FirstOrderGradientTestForwardOps::buildResizeNearestNeighbor));
        cases.add(new OpCase("ExtractImagePatches", FirstOrderGradientTestForwardOps::buildExtractImagePatches));
        cases.add(new OpCase("Svd", FirstOrderGradientTestForwardOps::buildSvd));
        cases.add(new OpCase("ReverseV2", FirstOrderGradientTestForwardOps::buildReverseV2));
        cases.add(new OpCase("Zeta", FirstOrderGradientTestForwardOps::buildZeta, new String[]{"x"}));
        cases.add(new OpCase("LogMatrixDeterminant", FirstOrderGradientTestForwardOps::buildLogMatrixDeterminant));
        cases.add(new OpCase("MatrixDiag", FirstOrderGradientTestForwardOps::buildMatrixDiag));
        cases.add(new OpCase("MatrixDiagPart", FirstOrderGradientTestForwardOps::buildMatrixDiagPart));
        cases.add(new OpCase("PowPairwise", FirstOrderGradientTestForwardOps::buildPowPairwise));
        cases.add(new OpCase("Axpy", FirstOrderGradientTestForwardOps::buildAxpy));
        cases.add(new OpCase("Eig", FirstOrderGradientTestForwardOps::buildEig));
        cases.add(new OpCase("Cholesky", FirstOrderGradientTestForwardOps::buildCholesky));
        cases.add(new OpCase("SqrtM", FirstOrderGradientTestForwardOps::buildSqrtM));
        cases.add(new OpCase("Col2Im", FirstOrderGradientTestForwardOps::buildCol2Im));
        cases.add(new OpCase("DeConv2DTF", FirstOrderGradientTestForwardOps::buildDeConv2DTF));
        cases.add(new OpCase("FusedBatchNorm", FirstOrderGradientTestForwardOps::buildFusedBatchNorm));
        cases.add(new OpCase("Set", FirstOrderGradientTestForwardOps::buildSet));
        cases.add(new OpCase("ScalarRemainder", FirstOrderGradientTestForwardOps::buildScalarRemainder));
        cases.add(new OpCase("SufficientStatistics", FirstOrderGradientTestForwardOps::buildSufficientStatistics));
        cases.add(new OpCase("RelativeError", FirstOrderGradientTestForwardOps::buildRelativeError));
        cases.add(new OpCase("CsrSpmmSemiring", FirstOrderGradientTestForwardOps::buildCsrSpmmSemiring));
        cases.add(new OpCase("CsrSpmvSemiring", FirstOrderGradientTestForwardOps::buildCsrSpmvSemiring));
        cases.add(new OpCase("STFT", FirstOrderGradientTestForwardOps::buildStft, new String[0], 1e-3));
        cases.add(new OpCase("WhisperMelSpectrogramOp", FirstOrderGradientTestForwardOps::buildWhisperMelSpectrogram));
        cases.add(new OpCase("AudioNormalize", FirstOrderGradientTestForwardOps::buildAudioNormalize));
        cases.add(new OpCase("AudioResample", FirstOrderGradientTestForwardOps::buildAudioResample));
        cases.add(new OpCase("AWeighting", FirstOrderGradientTestForwardOps::buildAWeighting));
        cases.add(new OpCase("ChromaFeatures", FirstOrderGradientTestForwardOps::buildChromaFeatures));
        cases.add(new OpCase("MelSpectrogram", FirstOrderGradientTestForwardOps::buildMelSpectrogram));
        cases.add(new OpCase("MFCC", FirstOrderGradientTestForwardOps::buildMfcc));
        cases.add(new OpCase("PreEmphasis", FirstOrderGradientTestForwardOps::buildPreEmphasis));
        cases.add(new OpCase("SpectralCentroid", FirstOrderGradientTestForwardOps::buildSpectralCentroid));

        // Piecewise-constant / a.e.-zero gradient ops (items 1-2): the true numeric gradient is ~0
        // away from the measure-zero discontinuity set, so the standard fixtures above are safe.
        cases.add(new OpCase("Rint", FirstOrderGradientTestForwardOps::buildRint));
        cases.add(new OpCase("ZeroCrossingRate", FirstOrderGradientTestForwardOps::buildZeroCrossingRate));
        cases.add(new OpCase("PitchDetection", FirstOrderGradientTestForwardOps::buildPitchDetection));
        cases.add(new OpCase("SpectralRolloff", FirstOrderGradientTestForwardOps::buildSpectralRolloff));
        cases.add(new OpCase("BinaryRelativeError", FirstOrderGradientTestForwardOps::buildBinaryRelativeError));
        cases.add(new OpCase("BinaryMinimalRelativeError", FirstOrderGradientTestForwardOps::buildBinaryMinimalRelativeError));
        cases.add(new OpCase("HannWindow", FirstOrderGradientTestForwardOps::buildHannWindow));
        cases.add(new OpCase("HammingWindow", FirstOrderGradientTestForwardOps::buildHammingWindow));
        cases.add(new OpCase("BlackmanWindow", FirstOrderGradientTestForwardOps::buildBlackmanWindow));

        // Item 3: previously-throwing configurations/ops, now implemented.
        cases.add(new OpCase("Svd(computeUv=false)", FirstOrderGradientTestForwardOps::buildSvdNoComputeUv));
        cases.add(new OpCase("ResizeNearestNeighbor(alignCorners=true,halfPixel=false)",
                FirstOrderGradientTestForwardOps::buildResizeNearestNeighborAlignCorners));
        cases.add(new OpCase("ResizeNearestNeighbor(alignCorners=false,halfPixel=true)",
                FirstOrderGradientTestForwardOps::buildResizeNearestNeighborHalfPixel));
        cases.add(new OpCase("DropOut", FirstOrderGradientTestForwardOps::buildDropOut));
        cases.add(new OpCase("DropOutInverted", FirstOrderGradientTestForwardOps::buildDropOutInverted));
        cases.add(new OpCase("AlphaDropOut", FirstOrderGradientTestForwardOps::buildAlphaDropOut));
        // weightScale ("scale") dequantizes with no rounding between it and the output (see
        // ModelOptFp8Linear.doDiff's Javadoc), so it gets a real gradient and is no longer skipped;
        // inputScale ("secondScale") stays skipped under the documented straight-through-estimator
        // convention (same Javadoc).
        cases.add(new OpCase("ModelOptFp8Linear", FirstOrderGradientTestForwardOps::buildModelOptFp8Linear,
                new String[]{"w", "secondScale"}, 0.03125));
        cases.add(new OpCase("ModelOptFp8Linear(arrayInput)",
                FirstOrderGradientTestForwardOps::buildModelOptFp8LinearArrayInput, new String[]{"w", "secondScale"}, 0.03125));
        cases.add(new OpCase("CsrSpmmSemiring(MIN_PLUS)", FirstOrderGradientTestForwardOps::buildCsrSpmmSemiringMinPlus));
        cases.add(new OpCase("CsrSpmmSemiring(MAX_PLUS)", FirstOrderGradientTestForwardOps::buildCsrSpmmSemiringMaxPlus));
        cases.add(new OpCase("CsrSpmmSemiring(MIN_TIMES)", FirstOrderGradientTestForwardOps::buildCsrSpmmSemiringMinTimes));
        cases.add(new OpCase("CsrSpmvSemiring(MIN_PLUS)", FirstOrderGradientTestForwardOps::buildCsrSpmvSemiringMinPlus));
        cases.add(new OpCase("GriffinLim", FirstOrderGradientTestForwardOps::buildGriffinLim));
        cases.add(new OpCase("DeConv3DTF", FirstOrderGradientTestForwardOps::buildDeConv3DTF));

        // ARRAY-typed (dynamic-batch) input variants for the ops whose doDiff was rewritten to
        // read sizes dynamically instead of via getShape() on an activation.
        cases.add(new OpCase("ResizeNearestNeighbor(arrayInput)",
                FirstOrderGradientTestForwardOps::buildResizeNearestNeighborArrayInput));
        cases.add(new OpCase("ResizeBilinear(arrayInput)", FirstOrderGradientTestForwardOps::buildResizeBilinearArrayInput));
        // AffineGrid: theta has no remaining getShape()/getArr() read at all (is2D is derived from
        // size's own element count instead, see AffineGrid.java's doDiff comment), so theta can now
        // be a genuine ARRAY-typed activation.
        cases.add(new OpCase("AffineGrid(arrayInput)", FirstOrderGradientTestForwardOps::buildAffineGridArrayInput));
        cases.add(new OpCase("ExtractImagePatches(arrayInput)",
                FirstOrderGradientTestForwardOps::buildExtractImagePatchesArrayInput));
        cases.add(new OpCase("ResizeArea(arrayInput)", FirstOrderGradientTestForwardOps::buildResizeAreaArrayInput));
        // Col2Im's array-input variant must use the patchKH/patchKW constructor: the 2-arg constructor's
        // doDiff fallback reads arg(0).getShape(), which is null for a genuine ARRAY-typed columns input.
        cases.add(new OpCase("Col2Im(arrayInput)", FirstOrderGradientTestForwardOps::buildCol2ImArrayInput));
        cases.add(new OpCase("Col2Im(arrayInput,SAME)", FirstOrderGradientTestForwardOps::buildCol2ImArrayInputSameMode));
        cases.add(new OpCase("Col2ImBp(secondOrder)", FirstOrderGradientTestForwardOps::buildCol2ImBpSecondOrder));
        cases.add(new OpCase("STFT(arrayInput)", FirstOrderGradientTestForwardOps::buildStftArrayInput,
                new String[0], 1e-3));
        cases.add(new OpCase("MelSpectrogram(arrayInput)", FirstOrderGradientTestForwardOps::buildMelSpectrogramArrayInput));
        cases.add(new OpCase("MFCC(arrayInput)", FirstOrderGradientTestForwardOps::buildMfccArrayInput));
        cases.add(new OpCase("WhisperMelSpectrogramOp(arrayInput)",
                FirstOrderGradientTestForwardOps::buildWhisperMelSpectrogramArrayInput));
        cases.add(new OpCase("AudioResample(arrayInput)", FirstOrderGradientTestForwardOps::buildAudioResampleArrayInput));
        // AudioResample.doDiff has no static shape read left at all (leading dims are collapsed with a
        // dynamic [-1, lastSize] reshape, see AudioResample.java's doDiff comment), so the gradient runs
        // for an ARRAY-typed activation at rank 1 and at rank 2+ alike; both cases below feed it the
        // output of tanh (a genuine ARRAY-typed activation). The loss weights are literals because an
        // op output's getShape() is null at graph-build time (ARRAY-typed variable); 8000->4000 halves
        // the sample axis (8 -> 4), so the outputs are [4] and [2, 4].
        cases.add(new OpCase("AudioResample(arrayInput,rank1)",
                FirstOrderGradientTestForwardOps::buildAudioResampleArrayInputRank1));
        cases.add(new OpCase("AudioResample(arrayInput,batched)",
                FirstOrderGradientTestForwardOps::buildAudioResampleArrayInputBatched));

        return cases;
    }

    private static SameDiff buildAffineGrid() {
        SameDiff sd = SameDiff.create();
        SDVariable theta = sd.var("theta", Nd4j.create(new double[]{1.0, 0.1, 0.05, -0.1, 0.9, 0.02}).reshape(1, 2, 3));
        SDVariable size = sd.constant("size", Nd4j.createFromArray(new int[]{1, 1, 3, 3}));
        SDVariable grid = new AffineGrid(sd, theta, size, false).outputVariable();
        SDVariable loss = grid.mul(sd.constant(weights(1, 3, 3, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBroadcastTo() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(3));
        SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new int[]{2, 3}));
        SDVariable out = new BroadcastTo(sd, input, shape).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 3))).sum();
        loss.markAsLoss();
        return sd;
    }

    /**
     * Shared fixture for every (mode x paddingMode x alignCorners) GridSample combination. The grid has
     * 3 sample points chosen to cover: an interior coordinate (no padding-mode tap ever goes out of
     * range), a near-edge coordinate (bilinear taps stay in range but bicubic's wider 4-tap window
     * does not), and a coordinate clearly outside normalized [-1, 1] (every mode's taps go out of
     * range, so zeros/border/reflection meaningfully diverge). None of the resulting unnormalized
     * coordinates (checked for both alignCorners settings) land on or near an integer or half-integer,
     * so gradcheck never perturbs across a floor/round kink. input and grid are both wrapped in
     * sd.identity() to force a genuine ARRAY-typed (shape-unknown) SDVariable without altering values --
     * tanh would clamp the deliberately out-of-range grid values into (-1, 1) and defeat the fixture.
     */
    private static SameDiff buildGridSampleCombo(GridSample.Mode mode, GridSample.PaddingMode pad,
                                                   boolean alignCorners, DataType dtype) {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(1, 1, 5, 5).castTo(dtype));
        SDVariable input = sd.identity(rawInput);
        SDVariable rawGrid = sd.var("rawGrid", Nd4j.create(new double[]{
                0.14, -0.22,
                -0.82, 0.76,
                1.64, -1.48
        }).reshape(1, 1, 3, 2).castTo(dtype));
        SDVariable grid = sd.identity(rawGrid);
        SDVariable out = new GridSample(sd, input, grid, mode, pad, alignCorners).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 1, 1, 3).castTo(dtype))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeArea() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeArea(sd, image, 2, 2, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeBilinear() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeBilinear(sd, image, 2, 2, false, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeNearestNeighbor() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeNearestNeighbor(sd, image, 2, 2, false, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildExtractImagePatches() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ExtractImagePatches(sd, image, 2, 2, 1, 1, 1, 1, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSvd() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 0.1, 0.0}, {0.1, 2.0, 0.1}, {0.0, 0.1, 1.0}}));
        List<SDVariable> outs = new Svd(sd, a, false, true).outputs();
        SDVariable loss = outs.get(0).mul(sd.constant(weights(3))).sum()
                .add(outs.get(1).mul(sd.constant(weights(3, 3))).sum())
                .add(outs.get(2).mul(sd.constant(weights(3, 3))).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildReverseV2() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(4));
        SDVariable axis = sd.constant("axis", Nd4j.createFromArray(new int[]{0}));
        SDVariable out = new ReverseV2(sd, input, axis).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildZeta() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[]{2.5, 3.0, 2.2, 2.8}));
        SDVariable q = sd.var("q", Nd4j.create(new double[]{1.0, 1.5, 0.8, 1.2}));
        SDVariable out = new Zeta(sd, x, q).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLogMatrixDeterminant() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 1.0}, {1.0, 2.0}}));
        SDVariable out = new LogMatrixDeterminant(sd, a, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMatrixDiag() {
        SameDiff sd = SameDiff.create();
        SDVariable v = sd.var("v", signal(3));
        SDVariable out = new MatrixDiag(sd, v, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(3, 3))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMatrixDiagPart() {
        SameDiff sd = SameDiff.create();
        SDVariable m = sd.var("m", signal(3, 3));
        SDVariable out = new MatrixDiagPart(sd, m, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(3))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPowPairwise() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[]{2.0, 3.0, 1.5, 2.5}));
        SDVariable y = sd.var("y", Nd4j.create(new double[]{1.3, 0.7, 2.1, 1.8}));
        SDVariable out = new PowPairwise(sd, x, y).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAxpy() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", signal(4));
        SDVariable y = sd.var("y", signal(4).add(1.0));
        SDVariable out = new Axpy(sd, x, y, 2.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildEig() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 1.0, 0.2}, {0.1, 2.0, 1.0}, {0.15, -0.2, 4.0}}));
        List<SDVariable> outs = new Eig(sd, a).outputs();
        SDVariable loss = outs.get(0).mul(sd.constant(weightsLike(outs.get(0)))).sum()
                .add(outs.get(1).mul(sd.constant(weightsLike(outs.get(1)))).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCholesky() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 1.0}, {1.0, 2.0}}));
        SDVariable out = new Cholesky(sd, a).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSqrtM() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 1.0}, {1.0, 2.0}}));
        SDVariable out = new SqrtM(sd, a).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCol2Im() {
        SameDiff sd = SameDiff.create();
        long imageH = 5, imageW = 7, kernelH = 3, kernelW = 2, stride = 1, dilation = 1;
        long outH = (imageH + 2 - (kernelH - 1) * dilation - 1) / stride + 1;
        long outW = (imageW + 2 - (kernelW - 1) * dilation - 1) / stride + 1;
        SDVariable columns = sd.var("columns", signal(1, 2, kernelH, kernelW, outH, outW));
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(imageH).kW(imageW)
                .sH(stride).sW(stride).pH(1).pW(1).dH(dilation).dW(dilation)
                .paddingMode(PaddingMode.VALID).build();
        SDVariable out = new Col2Im(sd, columns, config).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDeConv2DTF() {
        SameDiff sd = SameDiff.create();
        SDVariable gradIShape = sd.constant("gradIShape", Nd4j.createFromArray(new int[]{1, 2, 4, 4}));
        SDVariable weights = sd.var("weights", signal(2, 2, 2, 2));
        SDVariable g = sd.var("g", signal(1, 2, 3, 3));
        DeConv2DConfig config = DeConv2DConfig.builder()
                .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(false).build();
        SDVariable out = DeConv2DTF.sameDiffBuilder()
                .sameDiff(sd)
                .inputs(new SDVariable[]{gradIShape, weights, g})
                .config(config)
                .build()
                .outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFusedBatchNorm() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", signal(2, 2, 2, 2));
        SDVariable scale = sd.var("scale", Nd4j.create(new double[]{1.1, 0.9}));
        SDVariable offset = sd.var("offset", Nd4j.create(new double[]{0.05, -0.05}));
        SDVariable[] outs = new FusedBatchNorm(sd, x, scale, offset, 0, 1).outputVariables();
        SDVariable loss = outs[0].mul(sd.constant(weights(2, 2, 2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSet() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(4));
        SDVariable out = new Set(sd, input, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildScalarRemainder() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.create(new double[]{0.5, -0.7, 0.38, -0.12}));
        SDVariable out = new ScalarRemainder(sd, input, 0.3).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSufficientStatistics() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", signal(2, 3));
        SDVariable axis = sd.constant("axis", Nd4j.createFromArray(new int[]{0}));
        SDVariable[] outs = new SufficientStatistics(sd, x, axis, null).outputVariables();
        SDVariable loss = outs[1].mul(sd.constant(weightsLike(outs[1]))).sum()
                .add(outs[2].mul(sd.constant(weightsLike(outs[2]))).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRelativeError() {
        SameDiff sd = SameDiff.create();
        SDVariable d1 = sd.var("d1", Nd4j.create(new double[]{0.5, -0.3, 0.8, -0.6}));
        SDVariable d2 = sd.var("d2", Nd4j.create(new double[]{0.2, 0.4, -0.5, 0.3}));
        SDVariable out = new RelativeError(sd, d1, d2).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmmSemiring() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 1, 2}));
        SDVariable b = sd.var("b", Nd4j.create(new double[][]{{1.0, 0.5}, {0.4, 1.5}}));
        SDVariable out = new CsrSpmmSemiring(sd, values, colIdx, rowPtr, b, 2, 2, Semiring.PLUS_TIMES).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmvSemiring() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 1, 2}));
        SDVariable x = sd.var("x", Nd4j.create(new double[]{1.0, 0.5}));
        SDVariable out = new CsrSpmvSemiring(sd, values, colIdx, rowPtr, x, 2, 2, Semiring.PLUS_TIMES).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStft() {
        SameDiff sd = SameDiff.create();
        SDVariable signalVar = sd.var("signal", Nd4j.create(new double[]{0.3, -0.2, 0.5, 0.1, -0.4, 0.25}));
        SDVariable frameStep = sd.constant("frameStep", Nd4j.scalar(2));
        SDVariable window = sd.var("window", Nd4j.create(new double[]{0.5, 1.0, 1.0, 0.5}));
        SDVariable frameLength = sd.constant("frameLength", Nd4j.scalar(4));
        SDVariable out = new STFT(sd, signalVar, frameStep, window, frameLength, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildWhisperMelSpectrogram() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 4).add(1.0));
        SDVariable out = new WhisperMelSpectrogramOp(sd, input, 16000, 4, 2, 2, 1, 0.0, 8000.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAudioNormalize() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 4).add(1.0));
        SDVariable out = new AudioNormalize(sd, input, 1.0, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAudioResample() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 8).add(1.0));
        SDVariable out = new AudioResample(sd, input, 8000, 4000).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAWeighting() {
        SameDiff sd = SameDiff.create();
        SDVariable frequencies = sd.var("frequencies", Nd4j.create(new double[]{300.0, 800.0, 1500.0, 5000.0}));
        SDVariable out = new AWeighting(sd, frequencies).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildChromaFeatures() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", positiveSignal(1, 5, 2));
        SDVariable out = new ChromaFeatures(sd, input, 16000, 8, 12).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMelSpectrogram() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 4).add(1.0));
        SDVariable out = new MelSpectrogram(sd, input, 16000, 4, 2, 2, 0.0, 8000.0, 2.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMfcc() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 4).add(1.0));
        SDVariable out = new MFCC(sd, input, 16000, 4, 2, 2, 2, 0.0, 8000.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPreEmphasis() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 5));
        SDVariable out = new PreEmphasis(sd, input, 0.97).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 5))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSpectralCentroid() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", positiveSignal(1, 5, 2));
        SDVariable out = new SpectralCentroid(sd, input, 16000, 8).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildRint() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(5));
        SDVariable out = new Rint(sd, input, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(5))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildZeroCrossingRate() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 8));
        SDVariable out = new ZeroCrossingRate(sd, input, 4, 2).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPitchDetection() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(1, 8));
        SDVariable out = new PitchDetection(sd, input, 4, 2, 1, 50.0, 500.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSpectralRolloff() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", positiveSignal(1, 5, 2));
        SDVariable out = new SpectralRolloff(sd, input, 16000, 8, 0.85).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBinaryRelativeError() {
        SameDiff sd = SameDiff.create();
        SDVariable d1 = sd.var("d1", Nd4j.create(new double[]{0.5, -0.3, 0.8, -0.6}));
        SDVariable d2 = sd.var("d2", Nd4j.create(new double[]{0.2, 0.4, -0.5, 0.3}));
        SDVariable out = new BinaryRelativeError(sd, d1, d2).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBinaryMinimalRelativeError() {
        SameDiff sd = SameDiff.create();
        SDVariable d1 = sd.var("d1", Nd4j.create(new double[]{0.5, -0.3, 0.8, -0.6}));
        SDVariable d2 = sd.var("d2", Nd4j.create(new double[]{0.2, 0.4, -0.5, 0.3}));
        SDVariable out = new BinaryMinimalRelativeError(sd, d1, d2).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildHannWindow() {
        SameDiff sd = SameDiff.create();
        SDVariable size = sd.var("size", Nd4j.scalar(8.5));
        SDVariable signalVar = sd.var("signal", signal(8));
        SDVariable out = new HannWindow(sd, size.castTo(DataType.INT32)).outputVariable().castTo(DataType.DOUBLE).mul(signalVar);
        SDVariable loss = out.mul(sd.constant(weights(8))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildHammingWindow() {
        SameDiff sd = SameDiff.create();
        SDVariable size = sd.var("size", Nd4j.scalar(8.5));
        SDVariable signalVar = sd.var("signal", signal(8));
        SDVariable out = new HammingWindow(sd, size.castTo(DataType.INT32)).outputVariable().castTo(DataType.DOUBLE).mul(signalVar);
        SDVariable loss = out.mul(sd.constant(weights(8))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBlackmanWindow() {
        SameDiff sd = SameDiff.create();
        SDVariable size = sd.var("size", Nd4j.scalar(8.5));
        SDVariable signalVar = sd.var("signal", signal(8));
        SDVariable out = new BlackmanWindow(sd, size.castTo(DataType.INT32)).outputVariable().castTo(DataType.DOUBLE).mul(signalVar);
        SDVariable loss = out.mul(sd.constant(weights(8))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSvdNoComputeUv() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.create(new double[][]{{3.0, 0.1, 0.0}, {0.1, 2.0, 0.1}, {0.0, 0.1, 1.0}}));
        SDVariable s = new Svd(sd, a, false, false).outputVariable();
        SDVariable loss = s.mul(sd.constant(weights(3))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeNearestNeighborAlignCorners() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeNearestNeighbor(sd, image, 2, 2, true, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeNearestNeighborHalfPixel() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeNearestNeighbor(sd, image, 2, 2, false, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeNearestNeighborAlignCornersHalfPixel() {
        SameDiff sd = SameDiff.create();
        SDVariable image = sd.var("image", signal(1, 3, 3, 1));
        SDVariable out = new ResizeNearestNeighbor(sd, image, 2, 2, true, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeNearestNeighborArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable raw = sd.var("raw", signal(1, 3, 3, 1));
        SDVariable image = sd.math().tanh(raw);
        SDVariable out = new ResizeNearestNeighbor(sd, image, 2, 2, false, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeBilinearArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable raw = sd.var("raw", signal(1, 3, 3, 1));
        SDVariable image = sd.math().tanh(raw);
        SDVariable out = new ResizeBilinear(sd, image, 2, 2, false, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAffineGridArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawTheta = sd.var("rawTheta", Nd4j.create(new double[]{1.0, 0.1, 0.05, -0.1, 0.9, 0.02}).reshape(1, 2, 3));
        SDVariable theta = sd.math().tanh(rawTheta);
        SDVariable size = sd.constant("size", Nd4j.createFromArray(new int[]{1, 1, 3, 3}));
        SDVariable grid = new AffineGrid(sd, theta, size, false).outputVariable();
        SDVariable loss = grid.mul(sd.constant(weights(1, 3, 3, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildExtractImagePatchesArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawImage = sd.var("rawImage", signal(1, 3, 3, 1));
        SDVariable image = sd.math().tanh(rawImage);
        SDVariable out = new ExtractImagePatches(sd, image, 2, 2, 1, 1, 1, 1, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildResizeAreaArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawImage = sd.var("rawImage", signal(1, 3, 3, 1));
        SDVariable image = sd.math().tanh(rawImage);
        SDVariable out = new ResizeArea(sd, image, 2, 2, false).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(1, 2, 2, 1))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCol2ImArrayInput() {
        SameDiff sd = SameDiff.create();
        long imageH = 5, imageW = 7, kernelH = 3, kernelW = 2, stride = 1, dilation = 1;
        long outH = (imageH + 2 - (kernelH - 1) * dilation - 1) / stride + 1;
        long outW = (imageW + 2 - (kernelW - 1) * dilation - 1) / stride + 1;
        SDVariable rawColumns = sd.var("rawColumns", signal(1, 2, kernelH, kernelW, outH, outW));
        SDVariable columns = sd.math().tanh(rawColumns);
        // VALID mode: pH/pW are the real padding this op applies; paddingMode itself is not read by
        // col2im_bp's shape fn (col2im.cpp's own DECLARE_SHAPE_FN(col2im) never uses isSameMode either),
        // so VALID vs SAME only exercises that the int arg is wired through without misbehaving.
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(imageH).kW(imageW)
                .sH(stride).sW(stride).pH(1).pW(1).dH(dilation).dW(dilation)
                .paddingMode(PaddingMode.VALID).build();
        // col2im_bp reads the patch kernel height/width from columns' own runtime shape, so the
        // gradient now works through the 3-arg constructor even though columns is a genuine
        // ARRAY-typed activation (tanh's output) with no statically known shape.
        SDVariable out = new Col2Im(sd, columns, config).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCol2ImArrayInputSameMode() {
        SameDiff sd = SameDiff.create();
        long imageH = 6, imageW = 6, kernelH = 3, kernelW = 3, stride = 1, dilation = 1;
        long outH = imageH;
        long outW = imageW;
        SDVariable rawColumns = sd.var("rawColumns", signal(1, 2, kernelH, kernelW, outH, outW));
        SDVariable columns = sd.math().tanh(rawColumns);
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(imageH).kW(imageW)
                .sH(stride).sW(stride).pH(1).pW(1).dH(dilation).dW(dilation)
                .paddingMode(PaddingMode.SAME).build();
        SDVariable out = new Col2Im(sd, columns, config).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    /**
     * Second-order case: Col2ImBp is itself a first-class differentiable op (its own doDiff feeds a
     * double-backward pass through Col2Im), so it is gradchecked directly here exactly like the
     * campaign's other *Bp ops (see SecondOrderGradientTestMatmulAttention's FusedGemmSwigluBp /
     * MultiLoraMatmulBp cases) -- construct it with an explicit upstream gradOut input, build a loss
     * from its own output, and verify the analytic gradient against the numerical one.
     */
    private static SameDiff buildCol2ImBpSecondOrder() {
        SameDiff sd = SameDiff.create();
        long imageH = 5, imageW = 7, kernelH = 3, kernelW = 2, stride = 1, dilation = 1;
        long outH = (imageH + 2 - (kernelH - 1) * dilation - 1) / stride + 1;
        long outW = (imageW + 2 - (kernelW - 1) * dilation - 1) / stride + 1;
        SDVariable columns = sd.var("columns", signal(1, 2, kernelH, kernelW, outH, outW));
        SDVariable gradAtImage = sd.var("gradAtImage", signal(1, 2, imageH, imageW));
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(imageH).kW(imageW)
                .sH(stride).sW(stride).pH(1).pW(1).dH(dilation).dW(dilation)
                .paddingMode(PaddingMode.VALID).build();
        Col2ImBp op = new Col2ImBp(sd, columns, gradAtImage, config);
        SDVariable out = op.outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStftArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawSignal = sd.var("rawSignal", Nd4j.create(new double[]{0.3, -0.2, 0.5, 0.1, -0.4, 0.25}));
        SDVariable signalVar = sd.math().tanh(rawSignal);
        SDVariable frameStep = sd.constant("frameStep", Nd4j.scalar(2));
        SDVariable window = sd.var("window", Nd4j.create(new double[]{0.5, 1.0, 1.0, 0.5}));
        SDVariable frameLength = sd.constant("frameLength", Nd4j.scalar(4));
        SDVariable out = new STFT(sd, signalVar, frameStep, window, frameLength, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMelSpectrogramArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(1, 4).add(1.0));
        SDVariable input = sd.math().tanh(rawInput).add(1.5);
        SDVariable out = new MelSpectrogram(sd, input, 16000, 4, 2, 2, 0.0, 8000.0, 2.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMfccArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(1, 4).add(1.0));
        SDVariable input = sd.math().tanh(rawInput).add(1.5);
        SDVariable out = new MFCC(sd, input, 16000, 4, 2, 2, 2, 0.0, 8000.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildWhisperMelSpectrogramArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(1, 4).add(1.0));
        SDVariable input = sd.math().tanh(rawInput).add(1.5);
        SDVariable out = new WhisperMelSpectrogramOp(sd, input, 16000, 4, 2, 2, 1, 0.0, 8000.0).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAudioResampleArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(1, 8).add(1.0));
        SDVariable input = sd.math().tanh(rawInput).add(1.5);
        SDVariable out = new AudioResample(sd, input, 8000, 4000).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAudioResampleArrayInputRank1() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(8));
        SDVariable input = sd.math().tanh(rawInput);
        SDVariable out = new AudioResample(sd, input, 8000, 4000).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAudioResampleArrayInputBatched() {
        SameDiff sd = SameDiff.create();
        SDVariable rawInput = sd.var("rawInput", signal(2, 8));
        SDVariable input = sd.math().tanh(rawInput);
        SDVariable out = new AudioResample(sd, input, 8000, 4000).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildModelOptFp8LinearArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable rawX = sd.var("rawX", Nd4j.create(new double[][]{{0.3125, 0.375, 0.4375}, {0.28125, 0.34375, 0.40625}}));
        SDVariable x = sd.identity(rawX);
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{1.0, 0.0, 2.0}, {0.0, 3.0, 1.0}}).castTo(DataType.FP8));
        SDVariable scale = sd.var("scale", Nd4j.scalar(0.5).castTo(DataType.FLOAT));
        SDVariable secondScale = sd.var("secondScale", Nd4j.scalar(0.25).castTo(DataType.FLOAT));
        SDVariable out = new ModelOptFp8Linear(sd, x, w, scale, secondScale, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    // DropOut/DropOutInverted/AlphaDropOut use the legacy context-generator (seed=0-equivalent,
    // always-advancing) random path -- confirmed by grep that BaseRandomOp/DifferentialFunction have
    // no addIArgument/seed-plumbing hook, and that random_ops.h's DropOut::op/DropOutInverted::op/
    // AlphaDropOut::op read helper->relativeT<T>(idx) with no seed parameter at all. This is not a gap:
    // GradCheckUtil snapshots Nd4j.getRandom()'s state ONCE per checkGradients call (RngSnapshot,
    // GradCheckUtil.java:159/667-668) and calls rng.restore() immediately before EVERY sd.output()/
    // calculateGradients() evaluation -- both the analytic pass and every numeric finite-difference
    // pass (GradCheckUtil.java:306,320 in the per-entry numeric loop) -- so the random mask is
    // byte-for-byte identical across all of them regardless of how the op itself generates it. No
    // op-level or test-level seed argument is needed for these three ops to gradcheck deterministically.
    private static SameDiff buildDropOut() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(2, 4));
        SDVariable out = new DropOut(sd, input, 0.3).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDropOutInverted() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(2, 4));
        SDVariable out = new DropOutInverted(sd, input, 0.3).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAlphaDropOut() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", signal(2, 4));
        SDVariable out = new AlphaDropOut(sd, input, 0.3, 1.1, -1.5, 0.9).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 4))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildModelOptFp8Linear() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(new double[][]{{0.3125, 0.375, 0.4375}, {0.28125, 0.34375, 0.40625}}));
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{{1.0, 0.0, 2.0}, {0.0, 3.0, 1.0}}).castTo(DataType.FP8));
        SDVariable scale = sd.var("scale", Nd4j.scalar(0.5).castTo(DataType.FLOAT));
        SDVariable secondScale = sd.var("secondScale", Nd4j.scalar(0.25).castTo(DataType.FLOAT));
        SDVariable out = new ModelOptFp8Linear(sd, x, w, scale, secondScale, true).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmmSemiringMinPlus() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0, 1.5}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1, 0}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 2, 3}));
        SDVariable b = sd.var("b", Nd4j.create(new double[][]{{1.0, 2.0}, {0.4, 0.3}}));
        SDVariable out = new CsrSpmmSemiring(sd, values, colIdx, rowPtr, b, 2, 2, Semiring.MIN_PLUS).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmmSemiringMaxPlus() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0, 1.5}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1, 0}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 2, 3}));
        SDVariable b = sd.var("b", Nd4j.create(new double[][]{{1.0, 2.0}, {0.4, 0.3}}));
        SDVariable out = new CsrSpmmSemiring(sd, values, colIdx, rowPtr, b, 2, 2, Semiring.MAX_PLUS).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmmSemiringMinTimes() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0, 1.5}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1, 0}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 2, 3}));
        SDVariable b = sd.var("b", Nd4j.create(new double[][]{{1.0, 2.0}, {0.4, 0.3}}));
        SDVariable out = new CsrSpmmSemiring(sd, values, colIdx, rowPtr, b, 2, 2, Semiring.MIN_TIMES).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2, 2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCsrSpmvSemiringMinPlus() {
        SameDiff sd = SameDiff.create();
        SDVariable values = sd.var("values", Nd4j.create(new double[]{2.0, 3.0, 1.5}));
        SDVariable colIdx = sd.constant("colIdx", Nd4j.createFromArray(new int[]{0, 1, 0}));
        SDVariable rowPtr = sd.constant("rowPtr", Nd4j.createFromArray(new int[]{0, 2, 3}));
        SDVariable x = sd.var("x", Nd4j.create(new double[]{1.0, 2.0}));
        SDVariable out = new CsrSpmvSemiring(sd, values, colIdx, rowPtr, x, 2, 2, Semiring.MIN_PLUS).outputVariable();
        SDVariable loss = out.mul(sd.constant(weights(2))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGriffinLim() {
        SameDiff sd = SameDiff.create();
        SDVariable mag = sd.var("mag", positiveSignal(1, 3, 2));
        SDVariable out = new GriffinLim(sd, mag, 4, 2, 2).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDeConv3DTF() {
        SameDiff sd = SameDiff.create();
        SDVariable gradIShape = sd.constant("gradIShape", Nd4j.createFromArray(new int[]{1, 2, 4, 4, 4}));
        SDVariable weights = sd.var("weights", signal(2, 2, 2, 2, 2));
        SDVariable g = sd.var("g", signal(1, 2, 3, 3, 3));
        DeConv3DConfig config = DeConv3DConfig.builder()
                .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isSameMode(false).build();
        SDVariable out = new DeConv3DTF(sd, gradIShape, weights, g, config).outputVariable();
        SDVariable loss = out.mul(sd.constant(weightsLike(out))).sum();
        loss.markAsLoss();
        return sd;
    }

    // ------------------------------------------------------------------ MelFilterbank (zero inputs)

    @Test
    public void melFilterbankHasEmptyGradientList() {
        DataType before = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
        try {
            SameDiff sd = SameDiff.create();
            MelFilterbank op = new MelFilterbank(sd, 4, 8, 16000, 0.0, 8000.0);
            SDVariable dummyGrad = sd.constant(Nd4j.scalar(1.0));
            List<SDVariable> grad = op.doDiff(Collections.singletonList(dummyGrad));
            assertTrue(grad.isEmpty(), "MelFilterbank has zero SDVariable inputs; doDiff must return an empty list");
        } finally {
            Nd4j.setDataType(before);
        }
    }

}
