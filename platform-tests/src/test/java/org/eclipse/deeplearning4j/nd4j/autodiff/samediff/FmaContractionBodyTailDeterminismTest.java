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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.loss.SigmoidCrossEntropyLoss;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.MishDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELUDerivative;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Deterministic proof test for the native-kernel FMA-contraction defect found while investigating why
 * TritonKernelExprLane/NvrtcKernelExprLane/PtxKernelExprLane's admitSum() declines to fuse these five rows:
 * MishDerivative, PreciseGELUDerivative, RationalTanhDerivative (transform_strict row), rationaltanh_bp,
 * and SXELogitsSmoother (scalar row).
 *
 * <h2>Why a single repeated value at a single iteration depth is not enough</h2>
 * A test that fills one array with a single repeated value and asserts every output element
 * equals element 0 can pass even though SASS disassembly shows
 * SXELogitsSmoother's compiled kernel folding opposite operands of {@code x*(1-y) + 0.5*y} in different
 * internal code regions. Two things hide the defect in that design:
 * <ol>
 *   <li>A single (x, y) pair can round identically under both FMA pairings -- the divergence is a
 *       property of specific bit patterns, not of the formula in general -- so one repeated value is not
 *       a search over the input space at all.</li>
 *   <li>Every element sat at the exact same kind of position: with a prime length far below this op
 *       family's fixed CUDA launch geometry, every thread ran its grid-stride loop exactly once. There was
 *       no second iteration for ANY thread, so a position- or iteration-depth-dependent split could never
 *       surface no matter how many values were tried.</li>
 * </ol>
 *
 * <h2>Kernel geometry (why depth, not just length, has to vary)</h2>
 * All three kernels under test share one shape: {@code for (i = tid; i < length; i += totalThreads)} with
 * totalThreads fixed by a named {@code LaunchDims} entry, independent of the array's own length:
 * <ul>
 *   <li>{@code transformStrictSimple} / {@code TransformStrict<X>::transformCuda} (Mish/PreciseGELU/
 *       RationalTanhDerivative strict row, via {@code NativeOpExecutioner::execTransformStrict} ->
 *       {@code getLaunchDims("transformScan")}): grid=256, block=256 -> totalThreads = 65536.</li>
 *   <li>{@code elementwiseGradCuda} (rationaltanh_bp, via {@code elementwiseGrad} ->
 *       {@code getLaunchDims("pairwiseTransforms")}): grid=256, block=256 -> totalThreads = 65536.</li>
 *   <li>{@code scalarSimpleShaped} (SXELogitsSmoother, via {@code NativeOpExecutioner::execScalar} ->
 *       {@code getLaunchDims("scalarScan")}): grid=256, block=512 -> totalThreads = 131072.</li>
 * </ul>
 * (Defaults from {@code libnd4j/include/execution/cuda/LaunchDims.h}; none of the env-var overrides for
 * these keys are set here.) Because totalThreads is a large fixed constant, a thread only reaches a
 * second loop iteration once the array is longer than totalThreads, and it never reaches iteration depth
 * {@code D} unless the array is longer than {@code D * totalThreads}. A fixed N=10007 array length could
 * never reach depth 1 on either kernel family. {@link #DEPTHS} places the SAME probe values at the FINAL
 * loop iteration of an array of length {@code depth * totalThreads + K} for a spread of depths, which
 * both (a) varies how many times each thread has looped before computing the probed element and (b)
 * leaves each probed element in a genuinely ragged final wave (only {@code K} of totalThreads threads are
 * active in that last iteration), the classic grid-stride "tail" shape -- all without needing to guess the
 * exact ptxas unroll factor: sweeping depths 0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64 covers the boundary of
 * every unroll period a compiler could plausibly pick (2x, 4x, 8x, 16x, 32x, 64x), and depth 0 reproduces
 * the single-iteration case, as a baseline.
 *
 * <p>For a FIXED probe value placed at depth D in one call and depth D' in another, the input bits
 * reaching {@code OpType::op(...)} are byte-for-byte identical both times. Any difference in the output
 * bits between two depths for the same probe therefore cannot be a property of the math -- it is a
 * property of which compiled code path (iteration depth) produced it. {@link #assertBitExactAcrossDepths}
 * checks this for every probe independently, so {@link #K} distinct values (see point 1 above) are each
 * tried at every depth (see point 2 above), satisfying both halves of the gap in the original test.
 *
 * <h2>Confirming the disassembled kernel is the one that runs</h2>
 * <ul>
 *   <li><b>SXELogitsSmoother</b> has no standalone Java op wrapper; in production it only runs inside
 *       {@code sigm_cross_entropy_loss}'s label-smoothing step. Driving it
 *       through {@code SameDiff.output(...)}, i.e. through DSP graph compilation, is not guaranteed
 *       to invoke the plain legacy {@code scalarSimpleShaped<..., SXELogitsSmoother<...>>} kernel the SASS
 *       evidence was taken from. This test instead constructs {@link SigmoidCrossEntropyLoss} directly
 *       from {@code INDArray}s (its eager {@code DynamicCustomOp} constructor) and executes it via
 *       {@code Nd4j.getExecutioner().exec(op)}, bypassing SameDiff/DSP entirely -- the same legacy-op path
 *       {@code NDArray::applyScalar} uses in {@code sigmCrossEntropy.cpp}. {@code LossReduce.NONE} keeps
 *       the loss elementwise so a bit-level change in the smoothed label at one position is observable at
 *       the matching position of the returned loss array (the only y-dependent term in the numerically
 *       stable formula {@code max(x,0) - x*y_smoothed + log1p(exp(-|x|))} is the linear {@code -x*y_smoothed}
 *       term; x and weights are held constant across every position in a given call, so any positional
 *       divergence in the label-smoothing kernel propagates to the loss output). {@code Nd4j.getEnvironment()
 *       .setDebug/.setVerbose(true)} is enabled for this op so a run
 *       prints the dispatched op/shape/dtype, confirming which native call actually executed.</li>
 *   <li><b>Mish/PreciseGELU/RationalTanhDerivative (strict row)</b>: {@code NativeOpExecutioner::
 *       execTransformStrict} first calls {@code OpRegistrator::tryInvokeHelperLegacy(TRANSFORM_STRICT, ...)},
 *       which can route to a platform-specific override before falling through to the generic kernel. A
 *       repo-wide search of {@code ops/declarable/platform/*} found Mish/GELU/PreciseGELU/RationalTanh
 *       referenced only in ARM ComputeLibrary ({@code armcompute/gelu.cpp}, {@code armcomputeUtils.h}) and
 *       oneDNN ({@code mkldnn/gelu.cpp}) platform helpers -- both CPU-only engines, and both comments
 *       explicitly say they fall back to a plain scalar loop or a different approximation entirely rather
 *       than overriding these ops' native formula. No CUDA/cuDNN platform helper exists for any of the
 *       three. So on the CUDA backend {@code tryInvokeHelperLegacy} returns false and execution always
 *       falls through to {@code TransformStrict<X>::executeTransformShaped} /
 *       {@code transformStrictSimple}, the exact kernel the SASS evidence covers.</li>
 *   <li><b>rationaltanh_bp</b>: its helper ({@code helpers::rationalTanhDerivative} ->
 *       {@code elementwiseGrad}) has no {@code tryInvokeHelperLegacy}/platform-override call at all --
 *       {@code elementwiseGradCuda} is unconditionally what runs.</li>
 *   <li>{@code NativeOpExecutioner::execScalar}'s shaped overload (the one {@code NDArray::applyScalar}
 *       and this test's eager {@link SigmoidCrossEntropyLoss} path reach) likewise has no
 *       {@code tryInvokeHelperLegacy} call, so {@code scalarSimpleShaped} is unconditionally what runs.</li>
 * </ul>
 *
 * <h2>Probe values (point a)</h2>
 * Two probe sets, both built from a fixed seed for reproducibility:
 * <ul>
 *   <li>{@link #buildActivationProbesDouble()} / {@link #buildActivationProbesFloat()}: used for the four
 *       transcendental activation-derivative rows. Includes 0, -0, +-1, subnormals, near-1 (1 +- eps), and
 *       moderately large magnitudes (up to +-1000) -- large enough to be well outside the typical
 *       activation range without pushing exp()/erf() into overflow/NaN territory unrelated to FMA
 *       contraction.</li>
 *   <li>{@link #buildWideProbesDouble()} / {@link #buildWideProbesFloat()}: used for SXELogitsSmoother.
 *       Its own formula and the loss formula it feeds are both polynomial in the label (no transcendental
 *       applied to y), so truly extreme magnitudes (up to the dtype's usable range) are safe to include.</li>
 * </ul>
 *
 * <p>Run per backend (GPU runs must be serialized, not run concurrently):
 * <pre>
 * cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *   -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=FmaContractionBodyTailDeterminismTest \
 *   2&gt;&amp;1 | tee /tmp/fma-contraction-cuda.log
 *
 * cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *   -Dbackend.artifactId=nd4j-native -Dtest=FmaContractionBodyTailDeterminismTest \
 *   2&gt;&amp;1 | tee /tmp/fma-contraction-cpu.log
 * </pre>
 */
@NativeTag
public class FmaContractionBodyTailDeterminismTest extends BaseNd4jTestWithBackends {

    // >= 4096 distinct probe values; 4099 is prime, which keeps the probe
    // block's own internal layout free of accidental power-of-two alignment with the warp/block sizes
    // used below.
    private static final int K = 4099;

    private static final long FIXED_SEED = 0x5A4D41424EL;

    // Grid-stride loop launch geometry (libnd4j/include/execution/cuda/LaunchDims.h defaults; none of the
    // GRID_SIZE_*/BLOCK_SIZE_* env vars are set by this test, so these are the values actually used).
    // totalThreads = grid.x * block.x; every thread runs for (i = tid; i < length; i += totalThreads).
    private static final long TRANSFORM_STRICT_TOTAL_THREADS = 256L * 256L;  // "transformScan"
    private static final long PAIRWISE_GRAD_TOTAL_THREADS = 256L * 256L;     // "pairwiseTransforms"
    private static final long SCALAR_TOTAL_THREADS = 256L * 512L;            // "scalarScan"

    // Iteration depths to probe. Depth D means: array length = D * totalThreads + K, so the K probe
    // values occupy the FINAL loop iteration (index D) of their respective threads, in a ragged last
    // wave (only K of totalThreads threads are active in it). Depth 0 is the single-iteration case the
    // original test was limited to. The spread up to 64 covers the boundary of every unroll period
    // (2x/4x/8x/16x/32x/64x) a compiler could plausibly have chosen for this loop.
    private static final int[] DEPTHS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};

    // ---- probe construction -----------------------------------------------------------------------------

    private static double[] buildActivationProbesDouble() {
        double[] probes = new double[K];
        int idx = 0;
        double[] edges = {
                0.0, -0.0, 1.0, -1.0,
                Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_VALUE * 7,
                Double.MIN_NORMAL, -Double.MIN_NORMAL,
                1e-12, -1e-12,
                1 - 1e-12, 1 + 1e-12, -1 + 1e-12, -1 - 1e-12,
                100.0, -100.0, 1000.0, -1000.0
        };
        for (double e : edges) probes[idx++] = e;
        Random r = new Random(FIXED_SEED);
        while (idx < K) {
            double mantissa = r.nextDouble() * 2.0 - 1.0;
            int exponent = r.nextInt(12) - 8; // 1e-8 .. 1e3
            probes[idx++] = mantissa * Math.pow(10.0, exponent);
        }
        return probes;
    }

    private static float[] buildActivationProbesFloat() {
        float[] probes = new float[K];
        int idx = 0;
        float[] edges = {
                0.0f, -0.0f, 1.0f, -1.0f,
                Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_VALUE * 7,
                Float.MIN_NORMAL, -Float.MIN_NORMAL,
                1e-6f, -1e-6f,
                1 - 1e-6f, 1 + 1e-6f, -1 + 1e-6f, -1 - 1e-6f,
                100.0f, -100.0f, 1000.0f, -1000.0f
        };
        for (float e : edges) probes[idx++] = e;
        Random r = new Random(FIXED_SEED);
        while (idx < K) {
            float mantissa = r.nextFloat() * 2.0f - 1.0f;
            int exponent = r.nextInt(12) - 8;
            probes[idx++] = (float) (mantissa * Math.pow(10.0, exponent));
        }
        return probes;
    }

    private static double[] buildWideProbesDouble() {
        double[] probes = new double[K];
        int idx = 0;
        double[] edges = {
                0.0, -0.0, 1.0, -1.0,
                Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_VALUE * 7,
                Double.MIN_NORMAL, -Double.MIN_NORMAL,
                1e-300, -1e-300,
                1 - 1e-12, 1 + 1e-12, -1 + 1e-12, -1 - 1e-12,
                1e300, -1e300, Double.MAX_VALUE / 4, -Double.MAX_VALUE / 4
        };
        for (double e : edges) probes[idx++] = e;
        Random r = new Random(FIXED_SEED);
        while (idx < K) {
            double mantissa = r.nextDouble() * 2.0 - 1.0;
            int exponent = r.nextInt(41) - 20; // 1e-20 .. 1e20
            probes[idx++] = mantissa * Math.pow(10.0, exponent);
        }
        return probes;
    }

    private static float[] buildWideProbesFloat() {
        float[] probes = new float[K];
        int idx = 0;
        float[] edges = {
                0.0f, -0.0f, 1.0f, -1.0f,
                Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_VALUE * 7,
                Float.MIN_NORMAL, -Float.MIN_NORMAL,
                1e-30f, -1e-30f,
                1 - 1e-6f, 1 + 1e-6f, -1 + 1e-6f, -1 - 1e-6f,
                1e30f, -1e30f, Float.MAX_VALUE / 4, -Float.MAX_VALUE / 4
        };
        for (float e : edges) probes[idx++] = e;
        Random r = new Random(FIXED_SEED);
        while (idx < K) {
            float mantissa = r.nextFloat() * 2.0f - 1.0f;
            int exponent = r.nextInt(31) - 15; // 1e-15 .. 1e15
            probes[idx++] = (float) (mantissa * Math.pow(10.0, exponent));
        }
        return probes;
    }

    // ---- depth-sweep execution ---------------------------------------------------------------------------

    private interface UnaryExec {
        INDArray exec(INDArray x, INDArray z);
    }

    private interface BinaryGradExec {
        void exec(INDArray x, INDArray grad, INDArray out);
    }

    private static double[][] runUnaryDoubleAtDepths(double[] probes, double filler, long totalThreads,
                                                       UnaryExec execFn) {
        double[][] perDepth = new double[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * totalThreads + K;
            double[] xArr = new double[(int) length];
            Arrays.fill(xArr, filler);
            System.arraycopy(probes, 0, xArr, xArr.length - K, K);
            INDArray x = Nd4j.createFromArray(xArr);
            INDArray z = Nd4j.createUninitialized(DataType.DOUBLE, length);
            INDArray out = execFn.exec(x, z);
            double[] outArr = out.dup('c').data().asDouble();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    private static float[][] runUnaryFloatAtDepths(float[] probes, float filler, long totalThreads,
                                                     UnaryExec execFn) {
        float[][] perDepth = new float[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * totalThreads + K;
            float[] xArr = new float[(int) length];
            Arrays.fill(xArr, filler);
            System.arraycopy(probes, 0, xArr, xArr.length - K, K);
            INDArray x = Nd4j.createFromArray(xArr);
            INDArray z = Nd4j.createUninitialized(DataType.FLOAT, length);
            INDArray out = execFn.exec(x, z);
            float[] outArr = out.dup('c').data().asFloat();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    private static double[][] runBinaryGradDoubleAtDepths(double[] probes, double xFiller, double gradFiller,
                                                            long totalThreads, BinaryGradExec execFn) {
        double[][] perDepth = new double[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * totalThreads + K;
            double[] xArr = new double[(int) length];
            Arrays.fill(xArr, xFiller);
            System.arraycopy(probes, 0, xArr, xArr.length - K, K);
            double[] gradArr = new double[(int) length];
            Arrays.fill(gradArr, gradFiller);
            INDArray x = Nd4j.createFromArray(xArr);
            INDArray grad = Nd4j.createFromArray(gradArr);
            INDArray out = Nd4j.createUninitialized(DataType.DOUBLE, length);
            execFn.exec(x, grad, out);
            double[] outArr = out.dup('c').data().asDouble();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    private static float[][] runBinaryGradFloatAtDepths(float[] probes, float xFiller, float gradFiller,
                                                          long totalThreads, BinaryGradExec execFn) {
        float[][] perDepth = new float[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * totalThreads + K;
            float[] xArr = new float[(int) length];
            Arrays.fill(xArr, xFiller);
            System.arraycopy(probes, 0, xArr, xArr.length - K, K);
            float[] gradArr = new float[(int) length];
            Arrays.fill(gradArr, gradFiller);
            INDArray x = Nd4j.createFromArray(xArr);
            INDArray grad = Nd4j.createFromArray(gradArr);
            INDArray out = Nd4j.createUninitialized(DataType.FLOAT, length);
            execFn.exec(x, grad, out);
            float[] outArr = out.dup('c').data().asFloat();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    private static double[][] runSxeDoubleAtDepths(double[] probes, double logitsFiller, double labelSmoothing) {
        // Confirms which native op/shape/dtype actually dispatches -- this
        // test deliberately bypasses SameDiff/DSP (see class javadoc), so this is the check that the eager
        // legacy path was taken instead.
        Nd4j.getEnvironment().setDebug(true);
        Nd4j.getEnvironment().setVerbose(true);

        double[][] perDepth = new double[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * SCALAR_TOTAL_THREADS + K;
            double[] labelsArr = new double[(int) length];
            Arrays.fill(labelsArr, 0.5);
            System.arraycopy(probes, 0, labelsArr, labelsArr.length - K, K);
            double[] logitsArr = new double[(int) length];
            Arrays.fill(logitsArr, logitsFiller);
            double[] weightsArr = new double[(int) length];
            Arrays.fill(weightsArr, 1.0);

            INDArray labels = Nd4j.createFromArray(labelsArr);
            INDArray logits = Nd4j.createFromArray(logitsArr);
            INDArray weights = Nd4j.createFromArray(weightsArr);

            INDArray out = Nd4j.getExecutioner()
                    .exec(new SigmoidCrossEntropyLoss(labels, logits, weights, LossReduce.NONE, labelSmoothing))[0];
            double[] outArr = out.dup('c').data().asDouble();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    private static float[][] runSxeFloatAtDepths(float[] probes, float logitsFiller, double labelSmoothing) {
        // See runSxeDoubleAtDepths: confirms which native op/shape/dtype actually dispatches.
        Nd4j.getEnvironment().setDebug(true);
        Nd4j.getEnvironment().setVerbose(true);

        float[][] perDepth = new float[DEPTHS.length][];
        for (int d = 0; d < DEPTHS.length; d++) {
            long length = DEPTHS[d] * SCALAR_TOTAL_THREADS + K;
            float[] labelsArr = new float[(int) length];
            Arrays.fill(labelsArr, 0.5f);
            System.arraycopy(probes, 0, labelsArr, labelsArr.length - K, K);
            float[] logitsArr = new float[(int) length];
            Arrays.fill(logitsArr, logitsFiller);
            float[] weightsArr = new float[(int) length];
            Arrays.fill(weightsArr, 1.0f);

            INDArray labels = Nd4j.createFromArray(labelsArr);
            INDArray logits = Nd4j.createFromArray(logitsArr);
            INDArray weights = Nd4j.createFromArray(weightsArr);

            INDArray out = Nd4j.getExecutioner()
                    .exec(new SigmoidCrossEntropyLoss(labels, logits, weights, LossReduce.NONE, labelSmoothing))[0];
            float[] outArr = out.dup('c').data().asFloat();
            perDepth[d] = Arrays.copyOfRange(outArr, outArr.length - K, outArr.length);
        }
        return perDepth;
    }

    // ---- cross-depth bit-exactness assertions -------------------------------------------------------------

    private static void assertBitExactAcrossDepths(double[][] perDepth, double[] probes, String label) {
        for (int k = 0; k < probes.length; k++) {
            long ref = Double.doubleToRawLongBits(perDepth[0][k]);
            for (int d = 1; d < perDepth.length; d++) {
                long bits = Double.doubleToRawLongBits(perDepth[d][k]);
                assertEquals(ref, bits,
                        label + ": probe #" + k + " (input " + probes[k] + ", raw bits 0x"
                                + Long.toHexString(Double.doubleToRawLongBits(probes[k])) + ") produced depth-"
                                + DEPTHS[0] + " output 0x" + Long.toHexString(ref) + " (" + perDepth[0][k]
                                + ") but depth-" + DEPTHS[d] + " output 0x" + Long.toHexString(bits) + " ("
                                + perDepth[d][k] + ") for the IDENTICAL input placed at a different grid-stride"
                                + " loop iteration depth -- the native kernel's FMA-contraction choice is not"
                                + " self-consistent across loop depths.");
            }
        }
    }

    private static void assertBitExactAcrossDepths(float[][] perDepth, float[] probes, String label) {
        for (int k = 0; k < probes.length; k++) {
            int ref = Float.floatToRawIntBits(perDepth[0][k]);
            for (int d = 1; d < perDepth.length; d++) {
                int bits = Float.floatToRawIntBits(perDepth[d][k]);
                assertEquals(ref, bits,
                        label + ": probe #" + k + " (input " + probes[k] + ", raw bits 0x"
                                + Integer.toHexString(Float.floatToRawIntBits(probes[k])) + ") produced depth-"
                                + DEPTHS[0] + " output 0x" + Integer.toHexString(ref) + " (" + perDepth[0][k]
                                + ") but depth-" + DEPTHS[d] + " output 0x" + Integer.toHexString(bits) + " ("
                                + perDepth[d][k] + ") for the IDENTICAL input placed at a different grid-stride"
                                + " loop iteration depth -- the native kernel's FMA-contraction choice is not"
                                + " self-consistent across loop depths.");
            }
        }
    }

    // ---- transform_strict/MishDerivative --------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mishDerivativeBodyTailConsistencyFloat(Nd4jBackend backend) {
        float[] probes = buildActivationProbesFloat();
        float[][] perDepth = runUnaryFloatAtDepths(probes, 0.37f, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new MishDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "MishDerivative(float)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mishDerivativeBodyTailConsistencyDouble(Nd4jBackend backend) {
        double[] probes = buildActivationProbesDouble();
        double[][] perDepth = runUnaryDoubleAtDepths(probes, 0.37, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new MishDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "MishDerivative(double)");
    }

    // ---- transform_strict/PreciseGELUDerivative --------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preciseGELUDerivativeBodyTailConsistencyFloat(Nd4jBackend backend) {
        float[] probes = buildActivationProbesFloat();
        float[][] perDepth = runUnaryFloatAtDepths(probes, 0.52f, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new PreciseGELUDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "PreciseGELUDerivative(float)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preciseGELUDerivativeBodyTailConsistencyDouble(Nd4jBackend backend) {
        double[] probes = buildActivationProbesDouble();
        double[][] perDepth = runUnaryDoubleAtDepths(probes, 0.52, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new PreciseGELUDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "PreciseGELUDerivative(double)");
    }

    // ---- transform_strict/RationalTanhDerivative (legacy strict row, opName rational_tanh_derivative) --

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rationalTanhDerivativeStrictRowBodyTailConsistencyFloat(Nd4jBackend backend) {
        float[] probes = buildActivationProbesFloat();
        float[][] perDepth = runUnaryFloatAtDepths(probes, 0.61f, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new RationalTanhDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "RationalTanhDerivative strict row (float)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rationalTanhDerivativeStrictRowBodyTailConsistencyDouble(Nd4jBackend backend) {
        double[] probes = buildActivationProbesDouble();
        double[][] perDepth = runUnaryDoubleAtDepths(probes, 0.61, TRANSFORM_STRICT_TOTAL_THREADS,
                (x, z) -> Nd4j.getExecutioner().exec(new RationalTanhDerivative(x, z)));
        assertBitExactAcrossDepths(perDepth, probes, "RationalTanhDerivative strict row (double)");
    }

    // ---- rationaltanh_bp (DynamicCustomOp, shares simdOps::RationalTanhDerivative::op() with the row above,
    //      but driven through a different kernel: elementwiseGrad/elementwiseGradCuda, launch key
    //      "pairwiseTransforms" -- so it needs its own proof even though the formula is identical) ---------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rationalTanhBpBodyTailConsistencyFloat(Nd4jBackend backend) {
        float[] probes = buildActivationProbesFloat();
        float[][] perDepth = runBinaryGradFloatAtDepths(probes, 0.61f, 1.0f, PAIRWISE_GRAD_TOTAL_THREADS,
                (x, grad, out) -> Nd4j.getExecutioner().exec(new RationalTanhBp(x, grad, out)));
        assertBitExactAcrossDepths(perDepth, probes, "rationaltanh_bp (float)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rationalTanhBpBodyTailConsistencyDouble(Nd4jBackend backend) {
        double[] probes = buildActivationProbesDouble();
        double[][] perDepth = runBinaryGradDoubleAtDepths(probes, 0.61, 1.0, PAIRWISE_GRAD_TOTAL_THREADS,
                (x, grad, out) -> Nd4j.getExecutioner().exec(new RationalTanhBp(x, grad, out)));
        assertBitExactAcrossDepths(perDepth, probes, "rationaltanh_bp (double)");
    }

    // ---- scalar/SXELogitsSmoother ------------------------------------------------------------------------
    // SXELogitsSmoother has no standalone Java op wrapper -- in production it only runs as an internal label
    // -smoothing step inside sigm_cross_entropy_loss (SigmoidCrossEntropyLoss), invoked from C++ as
    // newLabels->applyScalar(scalar::SXELogitsSmoother, labelsSmoothing, newLabels). This test constructs
    // SigmoidCrossEntropyLoss eagerly from INDArrays (see class javadoc) so it runs the same legacy
    // scalarSimpleShaped<..., SXELogitsSmoother<...>> kernel the SASS evidence covers, with no SameDiff/DSP
    // involvement. LossReduce.NONE plus constant logits/weights across every position makes the per-element
    // loss output a direct, position-faithful proxy for the smoothed label at that position.

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sxeLogitsSmootherBodyTailConsistencyFloat(Nd4jBackend backend) {
        float[] probes = buildWideProbesFloat();
        float[][] perDepth = runSxeFloatAtDepths(probes, 0.3f, 0.1);
        assertBitExactAcrossDepths(perDepth, probes, "SXELogitsSmoother via sigm_cross_entropy_loss (float)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sxeLogitsSmootherBodyTailConsistencyDouble(Nd4jBackend backend) {
        double[] probes = buildWideProbesDouble();
        double[][] perDepth = runSxeDoubleAtDepths(probes, 0.3, 0.1);
        assertBitExactAcrossDepths(perDepth, probes, "SXELogitsSmoother via sigm_cross_entropy_loss (double)");
    }
}
