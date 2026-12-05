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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BarnesEdgeForces;
import org.nd4j.linalg.api.ops.custom.BarnesHutGains;
import org.nd4j.linalg.api.ops.custom.BarnesHutSymmetrize;
import org.nd4j.linalg.api.ops.impl.audio.PreEmphasis;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.api.ops.impl.nlp.SkipGramRound;
import org.nd4j.linalg.api.ops.impl.scatter.LegacyScatterUpdate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Dilation2D;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Percentile;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Trace;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ops whose CUDA launches, kernels or CPU loops went wrong past a size or for a layout give the Java reference result
 * there: trace of 513 matrices (3 threads a block and a halving reduction that dropped the third partial), the
 * monotonicity checks at 768 elements (the same reduction, one verdict in three lost), log_softmax of a vector (256
 * blocks raced in place), percentile along leading axes (a TAD read as if dense), dilation2d with several images and
 * channels (x read at a batch and channel never set), scatter_update with repeated indices (CUDA read 64-bit indices
 * from a 32-bit copy; CPU threads raced on a repeated row), barnes_gains and skipgram (launch keys missing on CUDA:
 * every call threw) and pooling3d's backprop past half a million gradients.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class LaunchSweepSemanticsTest extends BaseNd4jTestWithBackends {

    private static INDArray uniform(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        return Nd4j.rand(type, shape).muli(hi - lo).addi(lo);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void traceOfEveryMatrix(Nd4jBackend backend) {
        for (long[] shape : new long[][]{{513, 3, 3}, {1000, 2, 5}, {3, 7, 4, 4}}) {
            INDArray x = uniform(DataType.DOUBLE, 7, -1, 1, shape);
            INDArray traces = Nd4j.exec(new Trace(x))[0];
            int rank = shape.length;
            long rows = shape[rank - 2];
            long cols = shape[rank - 1];
            long matrices = x.length() / (rows * cols);
            double[] values = x.dup('c').data().asDouble();
            double[] actual = traces.dup('c').data().asDouble();
            assertEquals(matrices, actual.length, "trace length of " + Arrays.toString(shape));
            for (long m = 0; m < matrices; m++) {
                double sum = 0;
                for (long d = 0; d < Math.min(rows, cols); d++) {
                    sum += values[(int) (m * rows * cols + d * cols + d)];
                }
                assertEquals(sum, actual[(int) m], 1e-12, "trace of matrix " + m + " of " + Arrays.toString(shape));
            }
        }
    }

    private static boolean nonDecreasing(double[] values) {
        return Nd4j.exec(new IsNonDecreasing(Nd4j.createFromArray(values).castTo(DataType.FLOAT)))[0].getDouble(0) != 0;
    }

    private static boolean strictlyIncreasing(double[] values) {
        return Nd4j.exec(new IsStrictlyIncreasing(Nd4j.createFromArray(values).castTo(DataType.FLOAT)))[0]
                .getDouble(0) != 0;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void monotonicityChecksSeeEveryPair(Nd4jBackend backend) {
        for (int length : new int[]{768, 1000, 5000}) {
            double[] increasing = new double[length];
            for (int i = 0; i < length; i++) increasing[i] = i * 0.5;
            assertTrue(nonDecreasing(increasing), "is_non_decreasing of an increasing " + length);
            assertTrue(strictlyIncreasing(increasing), "is_strictly_increasing of an increasing " + length);
            for (int at : new int[]{2, 5, length - 1}) {
                double[] decrease = increasing.clone();
                decrease[at] = decrease[at - 1] - 1;
                assertFalse(nonDecreasing(decrease), "is_non_decreasing, " + length + ", decrease at " + at);
                assertFalse(strictlyIncreasing(decrease), "is_strictly_increasing, " + length + ", decrease at " + at);
                double[] equal = increasing.clone();
                equal[at] = equal[at - 1];
                assertTrue(nonDecreasing(equal), "is_non_decreasing, " + length + ", equal pair at " + at);
                assertFalse(strictlyIncreasing(equal), "is_strictly_increasing, " + length + ", equal pair at " + at);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void logSoftmaxOfAVectorInAndOutOfPlace(Nd4jBackend backend) {
        for (int length : new int[]{2, 1000, 5000}) {
            INDArray x = uniform(DataType.FLOAT, length, -5, 5, length);
            double[] xs = x.data().asDouble();
            double max = Double.NEGATIVE_INFINITY;
            for (double v : xs) max = Math.max(max, v);
            double sum = 0;
            for (double v : xs) sum += Math.exp(v - max);
            double logSum = max + Math.log(sum);
            INDArray out = Nd4j.exec(new LogSoftMax(x, x.ulike()))[0];
            INDArray inPlace = x.dup();
            Nd4j.exec(new LogSoftMax(inPlace, inPlace));
            for (int i = 0; i < length; i++) {
                assertEquals(xs[i] - logSum, out.getDouble(i), 1e-4, "log_softmax " + length + " at " + i);
                assertEquals(xs[i] - logSum, inPlace.getDouble(i), 1e-4,
                        "log_softmax in place " + length + " at " + i);
            }
        }
    }

    /** percentile over the given axes (all when empty), as the op picks: the sorted TAD's element at a position. */
    private static double[] percentileReference(double[] values, long[] shape, int[] axes, float q,
                                                int interpolation) {
        int rank = shape.length;
        boolean[] reduced = new boolean[rank];
        if (axes.length == 0) Arrays.fill(reduced, true);
        for (int axis : axes) reduced[axis] = true;
        int outLength = 1;
        int tadLength = 1;
        for (int d = 0; d < rank; d++) {
            if (reduced[d]) tadLength *= (int) shape[d];
            else outLength *= (int) shape[d];
        }
        List<List<Double>> tads = new ArrayList<>();
        for (int o = 0; o < outLength; o++) tads.add(new ArrayList<>());
        long[] strides = new long[rank];
        strides[rank - 1] = 1;
        for (int d = rank - 2; d >= 0; d--) strides[d] = strides[d + 1] * shape[d + 1];
        for (int i = 0; i < values.length; i++) {
            long remainder = i;
            int outIndex = 0;
            for (int d = 0; d < rank; d++) {
                long coordinate = remainder / strides[d];
                remainder %= strides[d];
                if (!reduced[d]) outIndex = (int) (outIndex * shape[d] + coordinate);
            }
            tads.get(outIndex).add(values[i]);
        }
        // the op's float arithmetic: fraction = 1 - q / 100, scaled = (tadLength - 1) * fraction
        float fraction = (float) (1.0 - q / 100.0);
        float scaled = (tadLength - 1) * fraction;
        long position = interpolation == 0 ? (long) Math.ceil(scaled)
                : interpolation == 1 ? (long) Math.floor(scaled) : Math.round(scaled);
        position = tadLength - position - 1;
        double[] out = new double[outLength];
        for (int o = 0; o < outLength; o++) {
            double[] sorted = tads.get(o).stream().mapToDouble(Double::doubleValue).sorted().toArray();
            out[o] = sorted[(int) position];
        }
        return out;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void percentileAlongAnyAxes(Nd4jBackend backend) {
        long[] shape = {5, 7, 3};
        INDArray x = uniform(DataType.FLOAT, 11, -10, 10, shape);
        double[] values = x.dup('c').data().asDouble();
        float q = 30f;
        for (int[] axes : new int[][]{{0}, {1}, {2}, {0, 2}, {1, 2}, {}}) {
            for (int interpolation = 0; interpolation < 3; interpolation++) {
                INDArray out = Nd4j.exec(new Percentile(x, q, interpolation, axes))[0];
                double[] expected = percentileReference(values, shape, axes, q, interpolation);
                double[] actual = out.dup('c').data().asDouble();
                assertEquals(expected.length, actual.length, "percentile length, axes " + Arrays.toString(axes));
                for (int o = 0; o < expected.length; o++) {
                    assertEquals(expected[o], actual[o], 0.0, "percentile, axes " + Arrays.toString(axes)
                            + ", interpolation " + interpolation + ", output " + o);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dilation2dReadsEveryImageAndChannel(Nd4jBackend backend) {
        int bS = 3, iH = 9, iW = 10, iC = 4, kH = 2, kW = 3;
        INDArray x = uniform(DataType.FLOAT, 21, -1, 1, bS, iH, iW, iC);
        INDArray w = uniform(DataType.FLOAT, 22, -1, 1, kH, kW, iC);
        float[] xs = x.dup('c').data().asFloat();
        float[] ws = w.dup('c').data().asFloat();
        for (int[] rs : new int[][]{{1, 1, 1, 1, 1, 1, 1, 1}, {1, 2, 2, 1, 1, 1, 2, 1}}) {
            // VALID padding, rates then strides
            int[] rates = {rs[0], rs[1], rs[2], rs[3]};
            int[] strides = {rs[4], rs[5], rs[6], rs[7]};
            INDArray out = Nd4j.exec(new Dilation2D(x, w, strides, rates, false))[0];
            int dH = rs[1], dW = rs[2], sH = rs[5], sW = rs[6];
            int kHeff = kH + (kH - 1) * (dH - 1);
            int kWeff = kW + (kW - 1) * (dW - 1);
            int oH = (iH - kHeff + sH) / sH;
            int oW = (iW - kWeff + sW) / sW;
            assertEquals(Arrays.toString(new long[]{bS, oH, oW, iC}), Arrays.toString(out.shape()),
                    "dilation2d shape, rates and strides " + Arrays.toString(rs));
            for (int b = 0; b < bS; b++) {
                for (int oh = 0; oh < oH; oh++) {
                    for (int ow = 0; ow < oW; ow++) {
                        for (int c = 0; c < iC; c++) {
                            float max = -Float.MAX_VALUE;
                            for (int kh = 0; kh < kH; kh++) {
                                for (int kw = 0; kw < kW; kw++) {
                                    int ih = oh * sH + kh * dH;
                                    int iw = ow * sW + kw * dW;
                                    float v = xs[((b * iH + ih) * iW + iw) * iC + c] + ws[(kh * kW + kw) * iC + c];
                                    if (v > max) max = v;
                                }
                            }
                            assertEquals(max, out.getFloat(b, oh, ow, c), 0.0f, "dilation2d " + Arrays.toString(rs)
                                    + " at " + b + ", " + oh + ", " + ow + ", " + c);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scatterUpdateAppliesRepeatedIndicesInOrder(Nd4jBackend backend) {
        float[][] updateValues = new float[5][4];
        for (int k = 0; k < 5; k++) for (int c = 0; c < 4; c++) updateValues[k][c] = 4 * k + c + 1;
        INDArray updates = Nd4j.createFromArray(updateValues);
        long[] indices = {4, 0, 2, 0, 5};
        // add, reverse subtract (u - x: the order of the two updates of row 0 matters), assign (the last one stays)
        for (int op : new int[]{0, 4, 6}) {
            float[][] start = new float[6][4];
            for (int r = 0; r < 6; r++) for (int c = 0; c < 4; c++) start[r][c] = 10 * r - c;
            INDArray input = Nd4j.createFromArray(start);
            float[][] expected = new float[6][];
            for (int r = 0; r < 6; r++) expected[r] = start[r].clone();
            for (int k = 0; k < indices.length; k++) {
                float[] row = expected[(int) indices[k]];
                for (int c = 0; c < 4; c++) {
                    float u = updateValues[k][c];
                    row[c] = op == 0 ? row[c] + u : op == 4 ? u - row[c] : u;
                }
            }
            Nd4j.exec(new LegacyScatterUpdate(input, updates, op, new int[]{1}, indices));
            assertEquals(Nd4j.createFromArray(expected), input, "scatter_update op " + op);
        }

        // two thousand updates of four rows: every update of a row arrives
        int count = 2000;
        float[][] many = new float[count][64];
        long[] manyIndices = new long[count];
        float[][] sums = new float[4][64];
        for (int k = 0; k < count; k++) {
            manyIndices[k] = k % 4;
            for (int c = 0; c < 64; c++) {
                many[k][c] = k + 1;
                sums[k % 4][c] += k + 1;
            }
        }
        INDArray rows = Nd4j.zeros(DataType.FLOAT, 4, 64);
        Nd4j.exec(new LegacyScatterUpdate(rows, Nd4j.createFromArray(many), 0, new int[]{1}, manyIndices));
        assertEquals(Nd4j.createFromArray(sums), rows, "scatter_update of 2000 updates to 4 rows");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void barnesGainsOfEveryElement(Nd4jBackend backend) {
        int n = 70000;
        INDArray x = uniform(DataType.FLOAT, 31, 0, 2, n);
        INDArray grad = uniform(DataType.FLOAT, 32, -1, 1, n);
        INDArray eps = uniform(DataType.FLOAT, 33, -1, 1, n);
        INDArray out = Nd4j.exec(new BarnesHutGains(Nd4j.create(DataType.FLOAT, n), x, grad, eps))[0];
        float[] xs = x.data().asFloat();
        float[] gs = grad.data().asFloat();
        float[] es = eps.data().asFloat();
        float[] actual = out.data().asFloat();
        for (int i = 0; i < n; i++) {
            float result = Math.signum(gs[i]) != Math.signum(es[i]) ? xs[i] + 0.2f : xs[i] * 0.8f;
            if (result < 0.01) result = 0.01f;
            assertEquals(result, actual[i], 0.0f, "barnes_gains at " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void skipgramHierarchicalSoftmaxRound(Nd4jBackend backend) {
        int vocab = 10, dim = 50, expLength = 1000, target = 3;
        int[] points = {1, 5, 7};
        byte[] codes = {0, 1, 1};
        double alpha = 0.025;
        float[] expTable = new float[expLength];
        for (int i = 0; i < expLength; i++) {
            double e = Math.exp((i / (double) expLength * 2 - 1) * 6.0);
            expTable[i] = (float) (e / (e + 1));
        }
        INDArray syn0 = uniform(DataType.FLOAT, 41, -0.5, 0.5, vocab, dim);
        INDArray syn1 = uniform(DataType.FLOAT, 42, -0.5, 0.5, vocab, dim);
        float[][] s0 = syn0.toFloatMatrix();
        float[][] s1 = syn1.toFloatMatrix();

        // word2vec's hierarchical softmax step (sg_cb.cpp hSoftmax_), then the target row takes the accumulated error
        float[] neu1e = new float[dim];
        for (int r = 0; r < points.length; r++) {
            float[] row = s1[points[r]];
            double dot = 0;
            for (int e = 0; e < dim; e++) dot += s0[target][e] * row[e];
            if (dot < -6 || dot >= 6) continue;
            int idx = (int) (((float) dot + 6.0f) * ((float) expLength / 6.0f / 2.0f));
            if (idx < 0 || idx >= expLength) continue;
            float g = (1.0f - codes[r] - expTable[idx]) * (float) alpha;
            for (int e = 0; e < dim; e++) {
                neu1e[e] += g * row[e];
                row[e] += g * s0[target][e];
            }
        }
        for (int e = 0; e < dim; e++) s0[target][e] += neu1e[e];

        SkipGramRound op = SkipGramRound.builder()
                .target(Nd4j.scalar(target))
                .ngStarter(Nd4j.empty(DataType.INT32))
                .syn0(syn0)
                .syn1(syn1)
                .syn1Neg(Nd4j.empty(DataType.FLOAT))
                .expTable(Nd4j.createFromArray(expTable))
                .negTable(Nd4j.empty(DataType.FLOAT))
                .nsRounds(0)
                .indices(Nd4j.createFromArray(points))
                .codes(Nd4j.createFromArray(codes))
                .alpha(Nd4j.scalar(alpha))
                .randomValue(Nd4j.scalar(119L))
                .inferenceVector(Nd4j.empty(DataType.FLOAT))
                .preciseMode(false)
                .numWorkers(1)
                .iterations(1)
                .build();
        Nd4j.getExecutioner().exec(op);
        assertTrue(Nd4j.createFromArray(s0).equalsWithEps(syn0, 1e-5), "skipgram syn0");
        assertTrue(Nd4j.createFromArray(s1).equalsWithEps(syn1, 1e-5), "skipgram syn1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void pooling3dBackpropPastHalfAMillionGradients(Nd4jBackend backend) {
        // pooling3d's backprop launched 512 blocks of ceil(n / 512) threads: past 524288 gradients it could not
        // launch. A 1x1x1 window passes every gradient through as it is.
        long[] shape = {3, 2, 16, 128, 128};
        INDArray input = uniform(DataType.FLOAT, 51, -1, 1, shape);
        INDArray gradO = uniform(DataType.FLOAT, 52, -1, 1, shape);
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.AVG, Pooling3D.Pooling3DType.MAX}) {
            Pooling3DConfig poolConfig = Pooling3DConfig.builder()
                    .kD(1).kW(1).kH(1).sD(1).sW(1).sH(1).pD(0).pW(0).pH(0).dD(1).dW(1).dH(1)
                    .isSameMode(false)
                    .build();
            Pooling3DDerivative derivative = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{input, gradO})
                    .pooling3DConfig(poolConfig)
                    .type(type)
                    .build();
            INDArray gradI = Nd4j.exec(derivative)[0];
            assertEquals(gradO, gradI, type.toString());
        }
    }

    // ------------------------------------------------------------------------------------------------ Barnes-Hut t-SNE

    /** A directed sparse row/col/val CSR graph, as the Barnes-Hut t-SNE ops consume it. */
    private static final class Csr {
        final int[] rowP;
        final int[] colP;
        final float[] valP;

        Csr(int[] rowP, int[] colP, float[] valP) {
            this.rowP = rowP;
            this.colP = colP;
            this.valP = valP;
        }
    }

    /** A random directed k-nearest-neighbor-style graph: each of N points points at a handful of others. */
    private static Csr randomDirectedGraph(Random random, int N, int kMin, int kMax) {
        int[] degree = new int[N];
        int[][] neighbors = new int[N][];
        float[][] weights = new float[N][];
        int total = 0;
        for (int n = 0; n < N; n++) {
            int k = kMin + random.nextInt(kMax - kMin + 1);
            LinkedHashSet<Integer> picked = new LinkedHashSet<>();
            while (picked.size() < k) {
                int cand = random.nextInt(N);
                if (cand != n)
                    picked.add(cand);
            }
            neighbors[n] = new int[picked.size()];
            weights[n] = new float[picked.size()];
            int idx = 0;
            for (int c : picked) {
                neighbors[n][idx] = c;
                weights[n][idx] = 0.01f + random.nextFloat();
                idx++;
            }
            degree[n] = neighbors[n].length;
            total += degree[n];
        }
        int[] rowP = new int[N + 1];
        for (int n = 0; n < N; n++)
            rowP[n + 1] = rowP[n] + degree[n];
        int[] colP = new int[total];
        float[] valP = new float[total];
        int pos = 0;
        for (int n = 0; n < N; n++) {
            for (int j = 0; j < neighbors[n].length; j++) {
                colP[pos] = neighbors[n][j];
                valP[pos] = weights[n][j];
                pos++;
            }
        }
        return new Csr(rowP, colP, valP);
    }

    /** A faithful port of countRowsKernel + fillUpsymRow + symmetrizeKernel (BarnesHutTsne.cu). */
    private static Csr symmetrizeReference(Csr g, int N) {
        int[] rowCounts = new int[N];
        for (int n = 0; n < N; n++) {
            int begin = g.rowP[n];
            int end = g.rowP[n + 1];
            for (int i = begin; i < end; i++) {
                int colPI = g.colP[i];
                boolean present = false;
                for (int m = g.rowP[colPI]; m < g.rowP[colPI + 1]; m++) {
                    if (g.colP[m] == n) {
                        present = true;
                        break;
                    }
                }
                rowCounts[n] += 1;
                if (!present)
                    rowCounts[colPI] += 1;
            }
        }
        int[] symRowP = new int[N + 1];
        for (int n = 0; n < N + 1; n++) {
            int sum = 0;
            for (int i = 0; i < n; i++)
                sum += rowCounts[i];
            symRowP[n] = sum;
        }
        int total = symRowP[N];
        int[] symColP = new int[total];
        float[] pOutput = new float[total];
        int[] offset = new int[N];
        for (int n = 0; n < N; n++) {
            int begin = g.rowP[n];
            int bound = g.rowP[n + 1];
            for (int i = begin; i < bound; i++) {
                int colPI = g.colP[i];
                boolean present = false;
                int start = g.rowP[colPI];
                int end = g.rowP[colPI + 1];
                for (int m = start; m < end; m++) {
                    if (g.colP[m] == n) {
                        present = true;
                        if (n <= colPI) {
                            symColP[symRowP[n] + offset[n]] = colPI;
                            symColP[symRowP[colPI] + offset[colPI]] = n;
                            pOutput[symRowP[n] + offset[n]] = g.valP[i] + g.valP[m];
                            pOutput[symRowP[colPI] + offset[colPI]] = g.valP[i] + g.valP[m];
                        }
                    }
                }
                if (!present) {
                    symColP[symRowP[n] + offset[n]] = colPI;
                    symColP[symRowP[colPI] + offset[colPI]] = n;
                    pOutput[symRowP[n] + offset[n]] = g.valP[i];
                    pOutput[symRowP[colPI] + offset[colPI]] = g.valP[i];
                }
                if (!present || (present && n <= colPI)) {
                    offset[n] += 1;
                    if (colPI != n)
                        offset[colPI] += 1;
                }
            }
        }
        return new Csr(symRowP, symColP, pOutput);
    }

    /** A faithful port of edgeForcesKernel (BarnesHutTsne.cu). */
    private static float[] edgeForcesReference(Csr sym, float[] dataP, int N, int colCount) {
        float[] output = new float[N * colCount];
        for (int n = 0; n < N; n++) {
            int start = sym.rowP[n];
            int end = sym.rowP[n + 1];
            int shift = n * colCount;
            for (int i = start; i < end; i++) {
                int colPI = sym.colP[i];
                int thisShift = colPI * colCount;
                float res = 1f;
                for (int k = 0; k < colCount; k++) {
                    float d = dataP[shift + k] - dataP[thisShift + k];
                    res += d * d;
                }
                res = sym.valP[i] / res;
                for (int k = 0; k < colCount; k++)
                    output[shift + k] += (dataP[shift + k] - dataP[thisShift + k]) * res;
            }
        }
        return output;
    }

    /**
     * countRowsKernel and symmetrizeKernel each launched a single block (the former fillUpsymRow sized that
     * block's thread count to N, an invalid launch past 1024 points): every call ran on one SM regardless of N.
     * N = 2000 forces multiple blocks under the registered launch keys and exercises the row count past 1024; the
     * row offsets come from the shared device prefix scan (helpers::prefix), checked at every one of the N + 1.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void barnesSymmetrizedMatchesTheRowCountAndEdgeContract(Nd4jBackend backend) {
        int N = 2000;
        Random random = new Random(61);
        Csr graph = randomDirectedGraph(random, N, 2, 6);
        Csr expected = symmetrizeReference(graph, N);

        INDArray rowP = Nd4j.createFromArray(graph.rowP);
        INDArray colP = Nd4j.createFromArray(graph.colP);
        INDArray valP = Nd4j.createFromArray(graph.valP);
        INDArray outRows = Nd4j.createUninitialized(DataType.INT, 1, N + 1);
        BarnesHutSymmetrize symOp = new BarnesHutSymmetrize(rowP, colP, valP, N, outRows);
        Nd4j.exec(symOp);

        int[] actualRows = outRows.dup('c').data().asInt();
        int[] actualCols = symOp.getSymmetrizedCols().dup('c').data().asInt();
        float[] actualVals = symOp.getSymmetrizedValues().dup('c').data().asFloat();

        assertEquals(expected.rowP.length, actualRows.length, "symmetrized row pointer length");
        for (int n = 0; n <= N; n++)
            assertEquals(expected.rowP[n], actualRows[n], "symmetrized row pointer at " + n);
        assertEquals(expected.colP.length, actualCols.length, "symmetrized edge count");
        for (int i = 0; i < expected.colP.length; i++) {
            assertEquals(expected.colP[i], actualCols[i], "symmetrized column at " + i);
            // The native wrapper halves every symmetrized value ("*outputVals /= 2.0") on every backend.
            assertEquals(expected.valP[i] / 2.0f, actualVals[i], 1e-5f, "symmetrized value at " + i);
        }
    }

    /**
     * CUDA's symmetrize kernel reserves destination slots via atomicAdd on per-row write cursors
     * (offset[row]), so the ORDER entries land in a row must not depend on GPU thread scheduling or
     * differ run to run, even though atomicAdd itself only guarantees no entry is ever dropped or
     * duplicated. This test targets exactly the scenario where that would surface: many lower-indexed
     * rows all point at the same higher-indexed row (so that row's incoming slots are claimed by many
     * threads' atomicAdd calls racing to land first), plus a row with no outgoing edges at all (an
     * "empty" row that still receives incoming edges from others). The op runs 5 times on fresh
     * device buffers for the same input graph; every run must produce bit-identical row/col/val
     * output, and all of them must equal the sequential Java reference exactly. barnes_symmetrize
     * halves every merged/unmerged value in its native wrapper (see
     * helpers/{cpu,cuda}/BarnesHutTsne.{cpp,cu} barnes_symmetrize, "*outputVals /= 2.0"), identically
     * on every backend, so the comparison against the pre-division symmetrizeReference divides its
     * expected values by 2 to match.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void barnesSymmetrizedIsDeterministicUnderRowContention(Nd4jBackend backend) {
        int N = 64;
        int contendedRow = N - 1;
        int emptyRow = N / 2;
        int[] rowPArr = new int[N + 1];
        List<Integer> colList = new ArrayList<>();
        List<Float> valList = new ArrayList<>();
        Random random = new Random(97);
        for (int n = 0; n < N; n++) {
            rowPArr[n] = colList.size();
            if (n == emptyRow) {
                continue; // Empty-row case: no outgoing edges at all.
            }
            if (n < contendedRow) {
                // Contention case: every lower-indexed row (but the empty one) also targets the same
                // higher-indexed row, so that row's incoming slot order must stay deterministic despite the race.
                colList.add(contendedRow);
                valList.add(1.0f + n * 0.01f);
            }
            int other = (n + 7) % N;
            if (other != n && n != contendedRow) {
                colList.add(other);
                valList.add(0.1f + random.nextFloat());
            }
        }
        rowPArr[N] = colList.size();
        int[] colPArr = new int[colList.size()];
        float[] valPArr = new float[colList.size()];
        for (int i = 0; i < colList.size(); i++) {
            colPArr[i] = colList.get(i);
            valPArr[i] = valList.get(i);
        }
        Csr graph = new Csr(rowPArr, colPArr, valPArr);
        Csr expected = symmetrizeReference(graph, N);

        int[] firstRows = null;
        int[] firstCols = null;
        float[] firstVals = null;
        for (int run = 0; run < 5; run++) {
            INDArray rowP = Nd4j.createFromArray(graph.rowP);
            INDArray colP = Nd4j.createFromArray(graph.colP);
            INDArray valP = Nd4j.createFromArray(graph.valP);
            INDArray outRows = Nd4j.createUninitialized(DataType.INT, 1, N + 1);
            BarnesHutSymmetrize symOp = new BarnesHutSymmetrize(rowP, colP, valP, N, outRows);
            Nd4j.exec(symOp);

            int[] actualRows = outRows.dup('c').data().asInt();
            int[] actualCols = symOp.getSymmetrizedCols().dup('c').data().asInt();
            float[] actualVals = symOp.getSymmetrizedValues().dup('c').data().asFloat();

            assertEquals(expected.rowP.length, actualRows.length, "run " + run + ": symmetrized row pointer length");
            for (int n = 0; n <= N; n++)
                assertEquals(expected.rowP[n], actualRows[n], "run " + run + ": symmetrized row pointer at " + n);
            assertEquals(expected.colP.length, actualCols.length, "run " + run + ": symmetrized edge count");
            for (int i = 0; i < expected.colP.length; i++) {
                assertEquals(expected.colP[i], actualCols[i], "run " + run + ": symmetrized column at " + i);
                assertEquals(expected.valP[i] / 2.0f, actualVals[i], 1e-5f, "run " + run + ": symmetrized value at " + i);
            }

            if (run == 0) {
                firstRows = actualRows;
                firstCols = actualCols;
                firstVals = actualVals;
            } else {
                assertArrayEquals(firstRows, actualRows,
                        "run " + run + ": row pointer differs from run 0 (nondeterministic slot placement)");
                assertArrayEquals(firstCols, actualCols,
                        "run " + run + ": column order differs from run 0 (nondeterministic slot placement)");
                assertArrayEquals(firstVals, actualVals, 0f,
                        "run " + run + ": values differ from run 0 bit-exactly (nondeterministic slot placement)");
            }
        }
    }

    /**
     * edgeForcesKernel launched a single block of 128 threads regardless of N, so every point's attractive-force
     * accumulation ran on one SM. N = 2000 (the same scale as the symmetrized graph above) forces multiple blocks
     * under the registered launch key.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void barnesEdgeForcesMatchesTheAttractiveForceFormula(Nd4jBackend backend) {
        int N = 2000;
        int colCount = 2;
        Random random = new Random(62);
        Csr graph = randomDirectedGraph(random, N, 2, 6);
        Csr sym = symmetrizeReference(graph, N);

        float[] dataP = new float[N * colCount];
        for (int i = 0; i < dataP.length; i++)
            dataP[i] = (random.nextFloat() - 0.5f) * 10f;

        float[] expected = edgeForcesReference(sym, dataP, N, colCount);

        INDArray rowP = Nd4j.createFromArray(sym.rowP);
        INDArray colP = Nd4j.createFromArray(sym.colP);
        INDArray valP = Nd4j.createFromArray(sym.valP);
        INDArray data = Nd4j.createFromArray(dataP).reshape(N, colCount);
        INDArray output = Nd4j.exec(new BarnesEdgeForces(rowP, colP, valP, data, N, data.ulike()))[0];

        float[] actual = output.dup('c').data().asFloat();
        assertEquals(expected.length, actual.length, "edge forces length");
        for (int i = 0; i < expected.length; i++)
            assertEquals(expected[i], actual[i], 1e-3f, "edge force at " + i);
    }

    // ------------------------------------------------------------------------------------------------ max_pool_with_argmax

    /**
     * indicesFiller launched <<<256, 256, 1024>>> hardcoded; registering it as a launch key must leave its output
     * unchanged: values/indices use the pooled (not input) shape, values match the per-window max, and indices match
     * the TensorFlow MaxPoolWithArgmax flat-index contract (y*W + x)*C + c (includeBatchInIndex defaults to false).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void maxPoolWithArgmaxValuesAndIndicesMatchReferenceWindow(Nd4jBackend backend) {
        long bSize = 5, channels = 7, height = 17, width = 19;
        INDArray input = uniform(DataType.FLOAT, 63, -1, 1, bSize, channels, height, width);
        Pooling2DConfig poolConfig = Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1).build();
        INDArray[] results = Nd4j.exec(new MaxPoolWithArgmax(input, poolConfig));
        INDArray values = results[0];
        INDArray indices = results[1];

        long outH = height - 2 + 1;
        long outW = width - 2 + 1;
        assertArrayEquals(new long[]{bSize, channels, outH, outW}, values.shape(), "values shape");
        assertArrayEquals(new long[]{bSize, channels, outH, outW}, indices.shape(), "indices shape");

        for (long b = 0; b < bSize; b++) {
            for (long c = 0; c < channels; c++) {
                for (long oh = 0; oh < outH; oh++) {
                    for (long ow = 0; ow < outW; ow++) {
                        float maxVal = -Float.MAX_VALUE;
                        long maxH = oh, maxW = ow;
                        for (long kh = 0; kh < 2; kh++) {
                            for (long kw = 0; kw < 2; kw++) {
                                float v = input.getFloat(b, c, oh + kh, ow + kw);
                                if (v > maxVal) {
                                    maxVal = v;
                                    maxH = oh + kh;
                                    maxW = ow + kw;
                                }
                            }
                        }
                        long expectedIndex = (maxH * width + maxW) * channels + c;
                        assertEquals(maxVal, values.getFloat(b, c, oh, ow), 1e-5f,
                                "value at b=" + b + " c=" + c + " oh=" + oh + " ow=" + ow);
                        assertEquals(expectedIndex, indices.getLong(b, c, oh, ow),
                                "index at b=" + b + " c=" + c + " oh=" + oh + " ow=" + ow);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ pre_emphasis

    /**
     * preEmphasisKernel computes its thread id as blockIdx.x * blockDim.x + threadIdx.x and the CUDA launcher sizes
     * numBlocks dynamically from batchSize * numSamples using the "audio" launch dims (block size 256 by default).
     * A batch/sample combination whose total is not a multiple of 256 and spans many blocks must still reproduce
     * output[b][0] = input[b][0], output[b][i] = input[b][i] - coefficient * input[b][i-1] for every element,
     * proving the per-thread index and the dynamic block count agree across block boundaries.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preEmphasisMatchesFormulaAcrossManyBlocks(Nd4jBackend backend) {
        long batchSize = 3;
        long numSamples = 100003; // not a multiple of the default 256-thread block size
        double coefficient = 0.95;

        INDArray input = uniform(DataType.FLOAT, 71, -1, 1, batchSize, numSamples);
        double[] values = input.dup('c').data().asDouble();

        double[] expected = new double[(int) (batchSize * numSamples)];
        for (int b = 0; b < batchSize; b++) {
            int base = (int) (b * numSamples);
            expected[base] = values[base];
            for (int i = 1; i < numSamples; i++) {
                expected[base + i] = values[base + i] - coefficient * values[base + i - 1];
            }
        }

        INDArray output = Nd4j.exec(new PreEmphasis(input, coefficient))[0];
        double[] actual = output.dup('c').data().asDouble();

        assertEquals(expected.length, actual.length, "pre_emphasis output length");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 1e-4, "pre_emphasis value at flat index " + i
                    + " (batch " + (i / numSamples) + ", sample " + (i % numSamples) + ")");
        }
    }
}
