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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;

/**
 * Per-element error bounds of the dense linear-algebra rows' floating results, keyed by the row's
 * COVERAGE_BUILD_LINALG kind (linalgOpKindName, or {@code triangular_solve} for the TRIANGULAR_SOLVE describer's
 * LINEAR_SOLVE row). Every bound has the coordinator's constant {@code c = 2 N^2} (4206d6a2, 8ef2debf), N the larger
 * matrix dimension, {@code u} the result type's unit roundoff, and the input's conditioning computed here in double
 * from the input itself (the reference never decides how loose its own comparison is, except for the reference
 * magnitudes a forward error is relative to):
 *
 * <ul>
 *   <li>matrix_inverse: {@link LinalgInverseBound}.
 *   <li>lu, output 0 (packed L\U): {@code c u kappa_inf(A) max(||L||_inf, ||U||_inf)}, L and U the reference factors.
 *   <li>solve, output 0: {@code c u max(kappa_inf(A), kappa_1(A)) max|X|} (the larger norm covers the adjoint).
 *   <li>triangular_solve, output 0: the same over the triangle T of A the row's {@code lower} bArg selects.
 *   <li>matrix_determinant: {@code c u kappa_inf(A) |det A|}.
 *   <li>qr, output 0 (Q): {@code c u kappa_2(A)}; output 1 (R): {@code c u kappa_2(A) ||A||_F}, with
 *       {@code kappa_2(A) <= sqrt(kappa_inf(A^T A))} ({@code ||B||_2 <= ||B||_inf} for a symmetric B).
 *   <li>svd, output 0 (S): {@code c u ||A||_F} (Weyl: {@code |s_i - t_i| <= ||E||_2}); outputs 1 and 2 (U, V):
 *       {@code c u ||A||_F / gap}, gap the least distance between two singular values or to zero.
 * </ul>
 *
 * A matrix with a non-finite element has no finite bound: any finite result agrees, a NaN against a finite reference
 * still fails. Any other kind or output has no bound here ({@code null}) and keeps the caller's bit-exact rule.
 */
public final class LinalgErrorBound {

    /** The COVERAGE_BUILD_LINALG kinds bounded here besides {@link LinalgInverseBound#INVERSE}. */
    public static final String LU = "lu";
    public static final String SOLVE = "solve";
    public static final String TRIANGULAR_SOLVE = "triangular_solve";
    public static final String LSTSQ = "lstsq";
    public static final String DETERMINANT = "matrix_determinant";
    public static final String QR = "qr";
    public static final String SVD = "svd";

    private LinalgErrorBound() {
    }

    /** The bound's constant at matrix dimension {@code n}: 2 n^2. */
    static double constant(int n) {
        return 2.0 * n * n;
    }

    /** The bound formula of {@code kind}'s output {@code outputIndex}, for a failure message. */
    public static String describe(String kind, int outputIndex) {
        switch (kind) {
            case LinalgInverseBound.INVERSE: return "2 n^2 u kappa_inf(A) ||A^-1||_inf";
            case LU: return "2 n^2 u kappa_inf(A) max(||L||_inf, ||U||_inf)";
            case SOLVE: return "2 n^2 u max(kappa_inf, kappa_1)(A) max|X|";
            case TRIANGULAR_SOLVE: return "2 n^2 u max(kappa_inf, kappa_1)(T) max|X|";
            case LSTSQ: return "2 N^2 u max(kappa_inf, kappa_1)(A^T A) max|X|";
            case DETERMINANT: return "2 n^2 u kappa_inf(A) |det A|";
            case QR: return outputIndex == 0 ? "2 N^2 u kappa_2(A)" : "2 N^2 u kappa_2(A) ||A||_F";
            case SVD: return outputIndex == 0 ? "2 N^2 u ||A||_F" : "2 N^2 u ||A||_F / gap";
            default: return kind;
        }
    }

    /**
     * One bound per element of {@code reference} (output {@code outputIndex} of a {@code kind} row over
     * {@code inputs}), or {@code null} when this class states no bound for that output. {@code bArgs} is the row's
     * sample bArgs (triangular_solve's {@code lower}, native default true).
     */
    public static double[] elementBounds(String kind, int outputIndex, INDArray[] inputs, INDArray reference,
                                         double u, boolean[] bArgs) {
        if (kind == null || inputs.length == 0) return null;
        final double[] ref = reference.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        switch (kind) {
            case LinalgInverseBound.INVERSE:
                if (outputIndex != 0) return null;
                return perBatch(LinalgInverseBound.batchBounds(inputs[0], reference, u), ref.length);
            case LU:
                return outputIndex == 0 ? luBounds(Batch.of(inputs[0]), ref, u) : null;
            case SOLVE:
                return outputIndex == 0 ? solveBounds(Batch.of(inputs[0]), ref, u) : null;
            case TRIANGULAR_SOLVE: {
                if (outputIndex != 0) return null;
                final boolean lower = bArgs == null || bArgs.length == 0 || bArgs[0];
                return solveBounds(Batch.of(inputs[0]).triangle(lower), ref, u);
            }
            case LSTSQ:
                return outputIndex == 0 ? lstsqBounds(Batch.of(inputs[0]), ref, u) : null;
            case DETERMINANT:
                return outputIndex == 0 ? determinantBounds(Batch.of(inputs[0]), ref, u) : null;
            case QR:
                return outputIndex <= 1 ? qrBounds(Batch.of(inputs[0]), outputIndex, ref, u) : null;
            case SVD:
                return outputIndex <= 2 ? svdBounds(Batch.of(inputs[0]), outputIndex, ref, u) : null;
            default:
                return null;
        }
    }

    // ── per-kind bounds ─────────────────────────────────────────────────────────

    private static double[] luBounds(Batch a, double[] ref, double u) {
        a.requireSquare("lu");
        final int n = a.rows;
        final double[] perBatch = new double[a.count()];
        for (int b = 0; b < a.count(); b++) {
            final double[] l = new double[n * n];
            final double[] up = new double[n * n];
            final int offset = b * n * n;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    final double v = ref[offset + i * n + j];
                    if (i > j) l[i * n + j] = v;
                    else up[i * n + j] = v;
                }
                l[i * n + i] = 1.0;
            }
            final double factorNorm = Math.max(infinityNorm(l, n, n), infinityNorm(up, n, n));
            perBatch[b] = constant(n) * u * kappaInfinity(a.matrices[b], n) * factorNorm;
        }
        return perBatch(perBatch, ref.length);
    }

    private static double[] solveBounds(Batch a, double[] ref, double u) {
        a.requireSquare("solve");
        final int n = a.rows;
        final int count = a.count();
        final double[] perBatch = new double[count];
        final int perMatrix = count == 0 ? 0 : ref.length / count;
        for (int b = 0; b < count; b++) {
            double maxAbs = 0.0;
            for (int i = b * perMatrix; i < (b + 1) * perMatrix; i++) maxAbs = Math.max(maxAbs, Math.abs(ref[i]));
            final double kappa = Math.max(kappaInfinity(a.matrices[b], n), kappaOne(a.matrices[b], n));
            perBatch[b] = constant(n) * u * kappa * maxAbs;
        }
        return perBatch(perBatch, ref.length);
    }

    /**
     * Least-squares forward error bound (Higham Ch. 20): native solves the normal equations
     * {@code (A^T A + l2 I) X = A^T B} via Cholesky + two triangular solves (default {@code fast = true}) or
     * {@code R X = Q^T B} via QR, so the system's conditioning is governed by the Gram matrix {@code G = A^T A}.
     */
    private static double[] lstsqBounds(Batch a, double[] ref, double u) {
        final int big = Math.max(a.rows, a.cols);
        final int count = a.count();
        final double[] perBatch = new double[count];
        final int perMatrix = count == 0 ? 0 : ref.length / count;
        for (int b = 0; b < count; b++) {
            double maxAbs = 0.0;
            for (int i = b * perMatrix; i < (b + 1) * perMatrix; i++) maxAbs = Math.max(maxAbs, Math.abs(ref[i]));
            final double[] g = gram(a.matrices[b], a.rows, a.cols);
            final double kappa = Math.max(kappaInfinity(g, a.cols), kappaOne(g, a.cols));
            perBatch[b] = constant(big) * u * kappa * maxAbs;
        }
        return perBatch(perBatch, ref.length);
    }

    private static double[] determinantBounds(Batch a, double[] ref, double u) {
        a.requireSquare("matrix_determinant");
        final int n = a.rows;
        final double[] perBatch = new double[a.count()];
        for (int b = 0; b < a.count(); b++)
            perBatch[b] = constant(n) * u * kappaInfinity(a.matrices[b], n) * Math.abs(ref[b]);
        return perBatch(perBatch, ref.length);
    }

    private static double[] qrBounds(Batch a, int outputIndex, double[] ref, double u) {
        final int big = Math.max(a.rows, a.cols);
        final double[] perBatch = new double[a.count()];
        for (int b = 0; b < a.count(); b++) {
            final double[] gram = gram(a.matrices[b], a.rows, a.cols);
            final double kappa2 = Math.sqrt(kappaInfinity(gram, a.cols));
            final double scale = outputIndex == 0 ? 1.0 : frobenius(a.matrices[b]);
            perBatch[b] = constant(big) * u * kappa2 * scale;
        }
        return perBatch(perBatch, ref.length);
    }

    private static double[] svdBounds(Batch a, int outputIndex, double[] ref, double u) {
        final int big = Math.max(a.rows, a.cols);
        final double[] perBatch = new double[a.count()];
        for (int b = 0; b < a.count(); b++) {
            final double norm = frobenius(a.matrices[b]);
            double bound = constant(big) * u * norm;
            if (outputIndex > 0) {
                final double[] lambda = symmetricEigenvalues(gram(a.matrices[b], a.rows, a.cols), a.cols);
                final double[] sigma = new double[lambda.length];
                for (int i = 0; i < lambda.length; i++) sigma[i] = Math.sqrt(Math.max(lambda[i], 0.0));
                double gap = Double.POSITIVE_INFINITY;
                for (int i = 0; i < sigma.length; i++) {
                    gap = Math.min(gap, sigma[i]);
                    for (int j = i + 1; j < sigma.length; j++) gap = Math.min(gap, Math.abs(sigma[i] - sigma[j]));
                }
                bound = gap > 0.0 ? bound / gap : Double.POSITIVE_INFINITY;
            }
            perBatch[b] = bound;
        }
        return perBatch(perBatch, ref.length);
    }

    // ── matrices ────────────────────────────────────────────────────────────────

    /** A [..., rows, cols] array as its row-major batch matrices, in double. */
    private static final class Batch {
        final int rows;
        final int cols;
        final double[][] matrices;

        private Batch(int rows, int cols, double[][] matrices) {
            this.rows = rows;
            this.cols = cols;
            this.matrices = matrices;
        }

        static Batch of(INDArray array) {
            final long[] shape = array.shape();
            if (shape.length < 2)
                throw new IllegalArgumentException("a LINALG operand is a batch of matrices, got shape "
                        + Arrays.toString(shape));
            final int rows = (int) shape[shape.length - 2];
            final int cols = (int) shape[shape.length - 1];
            final double[] values = array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            final int per = rows * cols;
            final int count = per == 0 ? 0 : values.length / per;
            final double[][] matrices = new double[count][];
            for (int b = 0; b < count; b++) matrices[b] = Arrays.copyOfRange(values, b * per, (b + 1) * per);
            return new Batch(rows, cols, matrices);
        }

        int count() {
            return matrices.length;
        }

        void requireSquare(String kind) {
            if (rows != cols)
                throw new IllegalArgumentException(kind + "'s matrix operand is square, got " + rows + " x " + cols);
        }

        /** Each matrix's lower (with the diagonal) or upper triangle, the other strict triangle zeroed. */
        Batch triangle(boolean lower) {
            requireSquare("triangular_solve");
            final double[][] t = new double[matrices.length][];
            for (int b = 0; b < matrices.length; b++) {
                t[b] = matrices[b].clone();
                for (int i = 0; i < rows; i++)
                    for (int j = 0; j < cols; j++)
                        if (lower ? j > i : j < i) t[b][i * cols + j] = 0.0;
            }
            return new Batch(rows, cols, t);
        }
    }

    /** {@code perBatch[b]} for every element of batch b of a {@code length}-element output. */
    private static double[] perBatch(double[] perBatch, int length) {
        final double[] bounds = new double[length];
        final int per = perBatch.length == 0 ? 0 : length / perBatch.length;
        for (int i = 0; i < length; i++) bounds[i] = per == 0 ? Double.POSITIVE_INFINITY : perBatch[i / per];
        return bounds;
    }

    private static boolean finite(double[] m) {
        for (double v : m) if (!Double.isFinite(v)) return false;
        return true;
    }

    /** The largest absolute row sum of a row-major rows x cols matrix. */
    static double infinityNorm(double[] m, int rows, int cols) {
        double norm = 0.0;
        for (int i = 0; i < rows; i++) {
            double sum = 0.0;
            for (int j = 0; j < cols; j++) sum += Math.abs(m[i * cols + j]);
            norm = Math.max(norm, sum);
        }
        return norm;
    }

    /** The largest absolute column sum of a row-major rows x cols matrix. */
    static double oneNorm(double[] m, int rows, int cols) {
        double norm = 0.0;
        for (int j = 0; j < cols; j++) {
            double sum = 0.0;
            for (int i = 0; i < rows; i++) sum += Math.abs(m[i * cols + j]);
            norm = Math.max(norm, sum);
        }
        return norm;
    }

    static double frobenius(double[] m) {
        double sum = 0.0;
        for (double v : m) sum += v * v;
        return Math.sqrt(sum);
    }

    /** A^T A of a row-major rows x cols A: cols x cols. */
    static double[] gram(double[] a, int rows, int cols) {
        final double[] g = new double[cols * cols];
        for (int i = 0; i < cols; i++)
            for (int j = 0; j < cols; j++) {
                double sum = 0.0;
                for (int k = 0; k < rows; k++) sum += a[k * cols + i] * a[k * cols + j];
                g[i * cols + j] = sum;
            }
        return g;
    }

    /** kappa_inf(A) = ||A||_inf ||A^-1||_inf of a square n x n A; +inf when A is singular or not finite. */
    static double kappaInfinity(double[] a, int n) {
        final double[] inverse = inverse(a, n);
        if (inverse == null) return Double.POSITIVE_INFINITY;
        return infinityNorm(a, n, n) * infinityNorm(inverse, n, n);
    }

    /** kappa_1(A) = ||A||_1 ||A^-1||_1 of a square n x n A; +inf when A is singular or not finite. */
    static double kappaOne(double[] a, int n) {
        final double[] inverse = inverse(a, n);
        if (inverse == null) return Double.POSITIVE_INFINITY;
        return oneNorm(a, n, n) * oneNorm(inverse, n, n);
    }

    /** Gauss-Jordan elimination with partial pivoting in double; null when A is singular or not finite. */
    static double[] inverse(double[] a, int n) {
        if (!finite(a)) return null;
        final double[] m = a.clone();
        final double[] inv = new double[n * n];
        for (int i = 0; i < n; i++) inv[i * n + i] = 1.0;
        for (int col = 0; col < n; col++) {
            int pivot = col;
            for (int r = col + 1; r < n; r++)
                if (Math.abs(m[r * n + col]) > Math.abs(m[pivot * n + col])) pivot = r;
            if (m[pivot * n + col] == 0.0) return null;
            if (pivot != col) {
                swapRows(m, n, pivot, col);
                swapRows(inv, n, pivot, col);
            }
            final double p = m[col * n + col];
            for (int j = 0; j < n; j++) {
                m[col * n + j] /= p;
                inv[col * n + j] /= p;
            }
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                final double f = m[r * n + col];
                if (f == 0.0) continue;
                for (int j = 0; j < n; j++) {
                    m[r * n + j] -= f * m[col * n + j];
                    inv[r * n + j] -= f * inv[col * n + j];
                }
            }
        }
        return finite(inv) ? inv : null;
    }

    private static void swapRows(double[] m, int n, int a, int b) {
        for (int j = 0; j < n; j++) {
            final double t = m[a * n + j];
            m[a * n + j] = m[b * n + j];
            m[b * n + j] = t;
        }
    }

    /**
     * The eigenvalues of a symmetric n x n matrix by cyclic Jacobi rotations (A' = P^T A P zeroing a_pq, P_pp = P_qq
     * = c, P_pq = s, P_qp = -s), in double. A matrix with a non-finite element has NaN eigenvalues, whose gap is no
     * finite bound.
     */
    static double[] symmetricEigenvalues(double[] symmetric, int n) {
        final double[] a = symmetric.clone();
        if (!finite(a)) {
            final double[] nan = new double[n];
            Arrays.fill(nan, Double.NaN);
            return nan;
        }
        double total = 0.0;
        for (double v : a) total += v * v;
        for (int sweep = 0; sweep < 100 && total > 0.0; sweep++) {
            double off = 0.0;
            for (int p = 0; p < n; p++)
                for (int q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
            if (off <= 1e-30 * total) break;
            for (int p = 0; p < n; p++) {
                for (int q = p + 1; q < n; q++) {
                    final double apq = a[p * n + q];
                    if (apq == 0.0) continue;
                    final double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                    final double t = theta == 0.0 ? 1.0
                            : Math.signum(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1.0));
                    final double c = 1.0 / Math.sqrt(t * t + 1.0);
                    final double s = t * c;
                    for (int k = 0; k < n; k++) {
                        final double akp = a[k * n + p];
                        final double akq = a[k * n + q];
                        a[k * n + p] = c * akp - s * akq;
                        a[k * n + q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < n; k++) {
                        final double apk = a[p * n + k];
                        final double aqk = a[q * n + k];
                        a[p * n + k] = c * apk - s * aqk;
                        a[q * n + k] = s * apk + c * aqk;
                    }
                }
            }
        }
        final double[] eigen = new double[n];
        for (int i = 0; i < n; i++) eigen[i] = a[i * n + i];
        return eigen;
    }
}
