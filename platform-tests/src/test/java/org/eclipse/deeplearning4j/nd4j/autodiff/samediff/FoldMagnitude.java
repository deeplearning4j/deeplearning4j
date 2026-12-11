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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;

/**
 * The magnitude {@code M} the fold envelope is stated relative to, and the per-element bound it makes
 * ({@code libnd4j/include/graph/kernelspec/FoldUlpBounds.h}, ADR-0184 decision 5): {@code |native - engine| <=
 * ceiling(n, aux) * M}. The sibling of {@link MatmulContractionBound#magnitude} for a fold. {@code M} is the
 * magnitude of the TERMS a reassociation moves, never of the result: a fold that cancels leaves a result far
 * smaller than the terms it summed. Every helper returns DOUBLE, shaped like the fold's output (keepDims as
 * asked), so the bound lines up with {@code expected} and {@code actual}.
 *
 * <p>M per family (the table in FoldUlpBounds.h):
 * <pre>
 *   SUM, NORM1     sum |x_i|                       {@link #absSum}
 *   MEAN           sum |x_i| / n                   {@link #absMean}
 *   PROD           |prod x_i|                      {@link #absProduct}
 *   NORM2          sqrt(sum x_i^2)                 {@link #l2Norm}
 *   AVG_POOL       the window's mean |x|           the pooling op on |x|
 *   SOFTMAX, LRN   |result|                        {@link #magnitudeOfResult}
 *   LOGSUMEXP, LOG_SOFTMAX   1 + |result|          {@link #onePlusMagnitudeOfResult}
 *   SOFTMAX_BP     s_i (|g_i| + sum_j |g_j s_j|)   {@link #softmaxBackward}
 *   LAYER_NORM, GROUP_NORM   |gamma_i| r (mean|x| + |x_i - mu|) + |beta_i|     {@link #layerNorm}
 *   RMS_NORM       |gamma_i x_i| r + |beta_i|      {@link #rmsNorm}
 *   BATCH_NORM     |gamma_i| r |x_i - mean_i| + |beta_i|                       {@link #batchNorm}
 *   RECURRENCE     the largest single-step magnitude                            {@link #recurrenceStep}
 * </pre>
 * The normalization helpers fold the LAST axis of {@code x} (rows of {@code x.size(last)} elements), the layout
 * every norm row of the catalog takes by default.
 */
public final class FoldMagnitude {
    private FoldMagnitude() {
    }

    // ---- the bound -----------------------------------------------------------------------------------

    /**
     * The per-element bound of a {@code family} fold at output {@code dtype} whose two sides do not owe each other
     * their bits ({@link FoldUlp#oweBits}): the worst-case reassociation envelope {@code ceiling(n, aux) * M}
     * ({@link FoldUlp#ceilingCoefficient}) plus one flushed subnormal of the accumulator, {@code M} the fold's
     * {@code magnitude} shaped like the result. The envelope bounds ANY two associations of the fold at the call's
     * own {@code n}, so no figure is measured or declared per engine.
     *
     * @param n   the fold length: elements folded per output (a window for a pool or LRN, K of a recurrence)
     * @param aux the LRN beta, or the recurrence's step count; 0 for every other family
     */
    public static INDArray envelopeBound(FoldUlp.Family family, DataType dtype, INDArray magnitude, double n,
                                         double aux) {
        return envelopeBound(family, dtype, magnitude, n, aux, family.epilogueRoundings());
    }

    /** {@link #envelopeBound} at an explicit per-side epilogue rounding count ({@link
     *  FoldUlp#ceilingCoefficient(FoldUlp.Family, DataType, double, double, int)}). */
    public static INDArray envelopeBound(FoldUlp.Family family, DataType dtype, INDArray magnitude, double n,
                                         double aux, int epilogueRoundings) {
        final double ceiling = FoldUlp.ceilingCoefficient(family, dtype, n, aux, epilogueRoundings);
        if (!(ceiling > 0.0)) {
            throw new IllegalArgumentException("no fold envelope for " + family + "/" + dtype + " at n=" + n
                    + ": the dtype carries no unit or the fold is empty");
        }
        final double u = MatmulContractionBound.unitRoundoff(dtype);
        final double floor = u < MatmulContractionBound.FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;
        return magnitude.castTo(DataType.DOUBLE).dup().muli(ceiling).addi(floor);
    }

    // ---- plain folds ---------------------------------------------------------------------------------

    /** {@code sum |x_i|} over {@code dimensions}: M of SUM and NORM1. */
    public static INDArray absSum(INDArray x, boolean keepDims, long... dimensions) {
        return Transforms.abs(x.castTo(DataType.DOUBLE), true).sum(keepDims, dimensions);
    }

    /** {@code sum |x_i| / n} over {@code dimensions}: M of MEAN. */
    public static INDArray absMean(INDArray x, boolean keepDims, long... dimensions) {
        return Transforms.abs(x.castTo(DataType.DOUBLE), true).mean(keepDims, dimensions);
    }

    /** {@code |prod x_i|} over {@code dimensions}: M of PROD (valid while no partial product overflows or
     *  underflows: ADR-0180's REASSOCIATED_RANGE). */
    public static INDArray absProduct(INDArray x, boolean keepDims, long... dimensions) {
        return Transforms.abs(x.castTo(DataType.DOUBLE), true).prod(keepDims, dimensions);
    }

    /** {@code sqrt(sum x_i^2)} over {@code dimensions}: M of NORM2. */
    public static INDArray l2Norm(INDArray x, boolean keepDims, long... dimensions) {
        return x.castTo(DataType.DOUBLE).norm2(keepDims, dimensions);
    }

    /** {@code sum x_i^2} over {@code dimensions}: M of SUM_SQUARES. */
    public static INDArray sumSquares(INDArray x, boolean keepDims, long... dimensions) {
        final INDArray d = x.castTo(DataType.DOUBLE);
        return d.mul(d).sum(keepDims, dimensions);
    }

    /** {@code sum x_i^2 / n} over {@code dimensions}: M of MEAN_SQUARES. */
    public static INDArray meanSquares(INDArray x, boolean keepDims, long... dimensions) {
        final INDArray d = x.castTo(DataType.DOUBLE);
        return d.mul(d).mean(keepDims, dimensions);
    }

    /** {@code |x_i| / sqrt(sum_j x_j^2 + epsilon)} per element, over the rows of the last axis: M of L2_NORMALIZE,
     *  the result's own magnitude. */
    public static INDArray l2Normalize(INDArray x, double epsilon) {
        final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int n = (int) x.size(x.rank() - 1);
        final double[] m = new double[v.length];
        for (int row = 0; row < v.length / Math.max(n, 1); row++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) sum += v[row * n + j] * v[row * n + j];
            final double norm = Math.sqrt(sum + epsilon);
            for (int j = 0; j < n; j++) m[row * n + j] = Math.abs(v[row * n + j]) / norm;
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * The per-element facts of a layer-norm backward: the elements sharing every coordinate outside {@code normAxes}
     * form one normalized group (its mean mu, {@code r = 1 / sqrt(var + epsilon)}, m_x = mean|x|), {@code xhat = (x -
     * mu) r}, {@code a = gradOut * gain} with gain along {@code gainAxis} ({@code null}: gain 1), and the group's m_a =
     * mean|a| and m_ax = mean|a xhat|, each stated per element.
     */
    private static final class LayerNormGroups {
        final double[] dy, xhat, a, r, meanAbsX, meanAbsA, meanAbsAX;
        final int[] channel;

        LayerNormGroups(INDArray x, INDArray gain, int gainAxis, INDArray gradOut, long[] normAxes, double epsilon) {
            final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            dy = gradOut.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            final long[] shape = x.shape();
            final int rank = shape.length;
            final boolean[] normalized = new boolean[rank];
            for (long axis : normAxes) normalized[(int) axis] = true;
            int groups = 1;
            for (int d = 0; d < rank; d++) if (!normalized[d]) groups *= (int) shape[d];
            final int length = v.length;
            final int[] group = new int[length];
            channel = new int[length];
            for (int i = 0; i < length; i++) {
                long rest = i;
                int key = 0;
                int keyStride = 1;
                for (int d = rank - 1; d >= 0; d--) {
                    final int coordinate = (int) (rest % shape[d]);
                    rest /= shape[d];
                    if (!normalized[d]) {
                        key += coordinate * keyStride;
                        keyStride *= (int) shape[d];
                    }
                    if (d == gainAxis) channel[i] = coordinate;
                }
                group[i] = key;
            }
            final double[] count = new double[groups];
            final double[] mean = new double[groups];
            final double[] absX = new double[groups];
            for (int i = 0; i < length; i++) {
                count[group[i]] += 1.0;
                mean[group[i]] += v[i];
                absX[group[i]] += Math.abs(v[i]);
            }
            final double[] variance = new double[groups];
            for (int g = 0; g < groups; g++) {
                mean[g] /= Math.max(count[g], 1.0);
                absX[g] /= Math.max(count[g], 1.0);
            }
            for (int i = 0; i < length; i++) {
                final double centered = v[i] - mean[group[i]];
                variance[group[i]] += centered * centered;
            }
            final double[] groupR = new double[groups];
            for (int g = 0; g < groups; g++) groupR[g] = 1.0 / Math.sqrt(variance[g] / Math.max(count[g], 1.0) + epsilon);
            final double[] gm = parameter(gain, gainAxis >= 0 && gainAxis < rank ? (int) shape[gainAxis] : 1, 1.0);
            xhat = new double[length];
            a = new double[length];
            final double[] absA = new double[groups];
            final double[] absAX = new double[groups];
            for (int i = 0; i < length; i++) {
                xhat[i] = (v[i] - mean[group[i]]) * groupR[group[i]];
                a[i] = dy[i] * gm[channel[i]];
                absA[group[i]] += Math.abs(a[i]);
                absAX[group[i]] += Math.abs(a[i] * xhat[i]);
            }
            r = new double[length];
            meanAbsX = new double[length];
            meanAbsA = new double[length];
            meanAbsAX = new double[length];
            for (int i = 0; i < length; i++) {
                final int g = group[i];
                r[i] = groupR[g];
                meanAbsX[i] = absX[g];
                meanAbsA[i] = absA[g] / Math.max(count[g], 1.0);
                meanAbsAX[i] = absAX[g] / Math.max(count[g], 1.0);
            }
        }
    }

    /**
     * M of LAYER_NORM_BP / LAYER_NORM_BP_STORED's input gradient (FoldUlpBounds.h), per element over the normalized
     * groups of {@code normAxes}: {@code r (|a_i| + 2 m_a + r m_x m_ax + |xhat_i| (4 m_ax + r m_x m_a))}. With {@code
     * welfordVariance} (LAYER_NORM_BP_STORED: an updating variance fold, whose relative error carries kappa <= 1 + r
     * |mu|), the r-relative share {@code r (|a_i| + m_a + 3 |xhat_i| m_ax)} is multiplied by {@code (1 + r m_x)}.
     */
    public static INDArray layerNormInputGradient(INDArray x, INDArray gain, int gainAxis, INDArray gradOut,
                                                  long[] normAxes, double epsilon, boolean welfordVariance) {
        final LayerNormGroups f = new LayerNormGroups(x, gain, gainAxis, gradOut, normAxes, epsilon);
        final double[] m = new double[f.a.length];
        for (int i = 0; i < m.length; i++) {
            final double relativeShare = Math.abs(f.a[i]) + f.meanAbsA[i] + 3.0 * Math.abs(f.xhat[i]) * f.meanAbsAX[i];
            final double foldShare = f.meanAbsA[i] + f.r[i] * f.meanAbsX[i] * f.meanAbsAX[i]
                    + Math.abs(f.xhat[i]) * (f.meanAbsAX[i] + f.r[i] * f.meanAbsX[i] * f.meanAbsA[i]);
            m[i] = f.r[i] * ((welfordVariance ? 1.0 + f.r[i] * f.meanAbsX[i] : 1.0) * relativeShare + foldShare);
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * M of the layer-norm backward's gain gradient, per channel of {@code gainAxis} (FoldUlpBounds.h): {@code sum_c
     * |d| (|xhat| (2 + w r m_x) + r m_x)}, w = 1 with {@code welfordVariance}, else 0. The bias gradient's M is
     * {@link #absSum} of gradOut over every axis but {@code gainAxis}.
     */
    public static INDArray layerNormGainGradient(INDArray x, INDArray gain, int gainAxis, INDArray gradOut,
                                                 long[] normAxes, double epsilon, boolean welfordVariance) {
        final LayerNormGroups f = new LayerNormGroups(x, gain, gainAxis, gradOut, normAxes, epsilon);
        final double[] m = new double[(int) x.size(gainAxis)];
        for (int i = 0; i < f.a.length; i++) {
            final double rm = f.r[i] * f.meanAbsX[i];
            m[f.channel[i]] += Math.abs(f.dy[i]) * (Math.abs(f.xhat[i]) * (2.0 + (welfordVariance ? rm : 0.0)) + rm);
        }
        return Nd4j.createFromArray(m);
    }

    // ---- folds whose M is the result's own -----------------------------------------------------------

    /** {@code |result|} as DOUBLE: M of SOFTMAX (the row's probability) and LRN. The result is native's own value,
     *  which agrees with the exact one to within the store's rounding, far inside the ceiling's slack. */
    public static INDArray magnitudeOfResult(INDArray result) {
        return Transforms.abs(result.castTo(DataType.DOUBLE), true);
    }

    /** {@code 1 + |result|} as DOUBLE: M of LOGSUMEXP and LOG_SOFTMAX (the fold moves the log's argument by a
     *  relative share, an absolute one in the result). */
    public static INDArray onePlusMagnitudeOfResult(INDArray result) {
        return Transforms.abs(result.castTo(DataType.DOUBLE), true).addi(1.0);
    }

    // ---- normalization rows --------------------------------------------------------------------------

    /**
     * {@code |g_j| f_j^-beta + 2 alpha beta |x_j| sum_{i in M(j)} |g_i x_i| f_i^(-beta-1)} per element over the
     * rows of the last axis: M of LRN backward ({@code lrn_bp}), where {@code f_i = bias + alpha * sum_{k in W(i)} x_k^2}
     * and the two terms of {@code dx_j} (and the signed window sum {@code sum_i g_i x_i f_i^(-beta-1)}) can cancel.
     */
    public static INDArray lrnBackward(INDArray x, INDArray gradOut, long depth, double bias, double alpha,
                                       double beta) {
        final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] g = gradOut.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int n = (int) x.size(x.rank() - 1);
        final int d = (int) Math.max(0L, depth);
        final double[] m = new double[v.length];
        final double[] fPowNegBeta = new double[n];
        final double[] absT = new double[n];
        final double twoAlphaBeta = 2.0 * Math.abs(alpha * beta);
        for (int row = 0; row < v.length / Math.max(n, 1); row++) {
            final int base = row * n;
            for (int j = 0; j < n; j++) {
                double sumSq = 0.0;
                final int lo = Math.max(0, j - d);
                final int hi = Math.min(n - 1, j + d);
                for (int k = lo; k <= hi; k++) {
                    final double xk = v[base + k];
                    sumSq += xk * xk;
                }
                final double f = bias + alpha * sumSq;
                fPowNegBeta[j] = Math.pow(f, -beta);
                absT[j] = Math.abs(g[base + j] * v[base + j]) * Math.pow(f, -beta - 1.0);
            }
            for (int j = 0; j < n; j++) {
                double sumAbsT = 0.0;
                final int lo = Math.max(0, j - d);
                final int hi = Math.min(n - 1, j + d);
                for (int i = lo; i <= hi; i++) sumAbsT += absT[i];
                m[base + j] = Math.abs(g[base + j]) * fPowNegBeta[j] + twoAlphaBeta * Math.abs(v[base + j]) * sumAbsT;
            }
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * {@code s_i (|g_i| + sum_j |g_j s_j|)} per element, over the rows of the last axis: M of SOFTMAX_BP, the
     * softmax output {@code softmax} and the upstream gradient {@code gradOut} shaped alike.
     */
    public static INDArray softmaxBackward(INDArray softmax, INDArray gradOut) {
        final double[] s = softmax.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] g = gradOut.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int n = (int) softmax.size(softmax.rank() - 1);
        final double[] m = new double[s.length];
        for (int row = 0; row < s.length / Math.max(n, 1); row++) {
            double terms = 0.0;
            for (int j = 0; j < n; j++) terms += Math.abs(g[row * n + j] * s[row * n + j]);
            for (int j = 0; j < n; j++) m[row * n + j] = Math.abs(s[row * n + j]) * (Math.abs(g[row * n + j]) + terms);
        }
        return Nd4j.createFromArray(m).reshape(softmax.shape());
    }

    /**
     * {@code |gamma_i| r (mean|x| + |x_i - mu|) + |beta_i|} per element, over the rows of the last axis, {@code r =
     * 1 / sqrt(var + epsilon)}: M of LAYER_NORM and GROUP_NORM. {@code gamma} and {@code beta} are the length-n
     * parameters of the row, {@code null} for an absent one (gamma 1, beta 0).
     */
    public static INDArray layerNorm(INDArray x, INDArray gamma, INDArray beta, double epsilon) {
        final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int n = (int) x.size(x.rank() - 1);
        final double[] gm = parameter(gamma, n, 1.0);
        final double[] bt = parameter(beta, n, 0.0);
        final double[] m = new double[v.length];
        for (int row = 0; row < v.length / Math.max(n, 1); row++) {
            double mean = 0.0;
            double meanAbs = 0.0;
            for (int j = 0; j < n; j++) {
                mean += v[row * n + j];
                meanAbs += Math.abs(v[row * n + j]);
            }
            mean /= n;
            meanAbs /= n;
            double variance = 0.0;
            for (int j = 0; j < n; j++) {
                final double centered = v[row * n + j] - mean;
                variance += centered * centered;
            }
            final double r = 1.0 / Math.sqrt(variance / n + epsilon);
            for (int j = 0; j < n; j++) {
                m[row * n + j] = Math.abs(gm[j]) * r * (meanAbs + Math.abs(v[row * n + j] - mean)) + Math.abs(bt[j]);
            }
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * {@code |gamma_i x_i| r + |beta_i|} per element, over the rows of the last axis, {@code r = 1 / sqrt(mean(x^2) +
     * epsilon)}: M of RMS_NORM. {@code gamma}/{@code beta} as in {@link #layerNorm}.
     */
    public static INDArray rmsNorm(INDArray x, INDArray gamma, INDArray beta, double epsilon) {
        final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int n = (int) x.size(x.rank() - 1);
        final double[] gm = parameter(gamma, n, 1.0);
        final double[] bt = parameter(beta, n, 0.0);
        final double[] m = new double[v.length];
        for (int row = 0; row < v.length / Math.max(n, 1); row++) {
            double meanSquare = 0.0;
            for (int j = 0; j < n; j++) meanSquare += v[row * n + j] * v[row * n + j];
            final double r = 1.0 / Math.sqrt(meanSquare / n + epsilon);
            for (int j = 0; j < n; j++) m[row * n + j] = Math.abs(gm[j] * v[row * n + j]) * r + Math.abs(bt[j]);
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * {@code |gamma_c| r_c |x - mean_c| + |beta_c|} per element for {@code x} laid out with the channel last,
     * {@code r_c = 1 / sqrt(variance_c + epsilon)}: M of BATCH_NORM, whose moments are supplied (there is no fold:
     * the residual is the vendor's evaluation order of the elementwise epilogue). {@code gamma}/{@code beta} as in
     * {@link #layerNorm}.
     */
    public static INDArray batchNorm(INDArray x, INDArray mean, INDArray variance, INDArray gamma, INDArray beta,
                                     double epsilon) {
        final double[] v = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int channels = (int) x.size(x.rank() - 1);
        final double[] mu = parameter(mean, channels, 0.0);
        final double[] var = parameter(variance, channels, 1.0);
        final double[] gm = parameter(gamma, channels, 1.0);
        final double[] bt = parameter(beta, channels, 0.0);
        final double[] m = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            final int c = i % channels;
            m[i] = Math.abs(gm[c]) * Math.abs(v[i] - mu[c]) / Math.sqrt(var[c] + epsilon) + Math.abs(bt[c]);
        }
        return Nd4j.createFromArray(m).reshape(x.shape());
    }

    /**
     * The magnitude of ONE step of a dense recurrence for a carried state with {@code |h| <= 1} (the gates are in
     * [0, 1], the cell squashed by tanh): {@code max_j (sum_k |W_jk| + sum_k |U_jk| max_t |x_tk| + |b_j|)} over the
     * stacked gate rows {@code j}, as one scalar: M of RECURRENCE, the same for every output element (T steps of a
     * carried state that does not expand add, FoldUlpBounds.h). {@code recurrentWeights} is {@code [rows, hidden]},
     * {@code inputWeights} {@code [rows, features]}, {@code inputs} any layout whose last axis is the feature axis,
     * {@code bias} {@code [rows]} or {@code null}.
     */
    public static double recurrenceStep(INDArray recurrentWeights, INDArray inputWeights, INDArray inputs,
                                        INDArray bias) {
        final double[] w = recurrentWeights.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] u = inputWeights.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] x = inputs.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int rows = (int) recurrentWeights.size(0);
        final int hidden = (int) recurrentWeights.size(1);
        final int features = (int) inputWeights.size(1);
        final double[] largestInput = new double[features];
        for (int i = 0; i < x.length; i++) {
            largestInput[i % features] = Math.max(largestInput[i % features], Math.abs(x[i]));
        }
        final double[] b = bias == null ? new double[rows] : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double largest = 0.0;
        for (int j = 0; j < rows; j++) {
            double step = Math.abs(b[j]);
            for (int k = 0; k < hidden; k++) step += Math.abs(w[j * hidden + k]);
            for (int k = 0; k < features; k++) step += Math.abs(u[j * features + k]) * largestInput[k];
            largest = Math.max(largest, step);
        }
        return largest;
    }

    /** A length-{@code n} parameter as doubles, {@code fill} everywhere for an absent ({@code null}) one. */
    private static double[] parameter(INDArray parameter, int n, double fill) {
        if (parameter == null) {
            final double[] values = new double[n];
            Arrays.fill(values, fill);
            return values;
        }
        return parameter.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }
}
